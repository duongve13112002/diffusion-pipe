import torch
import bitsandbytes
import bitsandbytes.functional as F
import bitsandbytes.optim.optimizer as bnb_optimizer


class AdamW8bit(bitsandbytes.optim.AdamW8bit):
    """bitsandbytes' AdamW8bit without its torch.cuda.synchronize() after every parameter.

    Its kernels run on the default stream, in the order they are given to the GPU, like PyTorch's own: nothing has to wait
    for them. Paged state (moved by the driver, outside that order) and another current stream keep the wait."""

    def _in_order(self):
        return (not self.is_paged and hasattr(bnb_optimizer, 'sync_gpu') and torch.cuda.is_initialized()
                and torch.cuda.current_stream() == torch.cuda.default_stream())

    def step(self, closure=None):
        if not self._in_order():
            return super().step(closure)
        wait = bnb_optimizer.sync_gpu
        bnb_optimizer.sync_gpu = lambda p: None
        try:
            return super().step(closure)
        finally:
            bnb_optimizer.sync_gpu = wait


class AdamW8bitKahan(AdamW8bit):
    def __init__(self, *args, stabilize=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.stabilize = stabilize

    @torch.no_grad()
    def init_state(self, group, p, gindex, pindex):
        super().init_state(group, p, gindex, pindex)
        self.state[p]['shift'] = self.get_state_buffer(p, dtype=p.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._rms = self._gradient_rms() if self.stabilize else {}
        super().step()
        return loss

    def _second_moment(self, state):
        """state2 in float32; its 8-bit form holds codes of a table, scaled by the largest value of each block of 256."""
        codes = state['state2']
        if codes.dtype != torch.uint8:
            return codes
        values = state['qmap2'][codes.flatten().int()]
        if 'absmax2' in state:
            return values.mul_(state['absmax2'].repeat_interleave(256)[:codes.numel()]).view(codes.shape)
        return values.mul_(state['max2']).view(codes.shape)

    def _gradient_rms(self):
        """StableAdamW: the root mean square of gradient / sqrt(second moment) of every parameter, read back in one go."""
        rms = {}
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                lowest = group['eps'] ** 2
                second = self._second_moment(self.state[p]).clamp(min=lowest) if self.state.get(p) else lowest  # 0 at first
                rms[p] = p.grad.pow(2).div_(second).mean().sqrt()
        return dict(zip(rms, torch.stack(list(rms.values())).tolist())) if rms else {}

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        # avoid update error from non-contiguous memory layout
        p.data = p.data.contiguous()
        p.grad = p.grad.contiguous()

        state = self.state[p]
        grad = p.grad

        config = self.get_config(gindex, pindex, group)

        state["step"] += 1
        step = state["step"]

        # bitsandbytes 0.50 dropped percentile clipping entirely and stopped putting
        # 'percentile_clipping' and 'block_wise' in get_config(). Read both defensively so
        # this optimizer keeps working on 0.49.x (where the keys exist) and on 0.50+ (where
        # gnorm_scale is always 1.0 and 8-bit state is always blockwise).
        percentile_clipping = config.get("percentile_clipping", 100)
        if percentile_clipping < 100:
            current_gnorm, clip_value, gnorm_scale = F.percentile_clipping(
                grad,
                state["gnorm_vec"],
                step,
                percentile_clipping,
            )
        else:
            gnorm_scale = 1.0

        shift = state['shift']

        lr = config['lr']
        if self.stabilize:
            lr /= max(1, self._rms[p])

        if state["state1"].dtype == torch.float:
            F.optimizer_update_32bit(
                self.optimizer_name,
                grad,
                shift,
                state["state1"],
                config["betas"][0],
                config["eps"],
                step,
                lr,
                state["state2"],
                config["betas"][1],
                config["betas"][2] if len(config["betas"]) >= 3 else 0.0,
                config.get("alpha", 0.0),
                config["weight_decay"],
                gnorm_scale,
                state["unorm_vec"] if config["max_unorm"] > 0.0 else None,
                max_unorm=config["max_unorm"],
                skip_zeros=config["skip_zeros"],
            )

        elif state["state1"].dtype == torch.uint8 and not config.get("block_wise", True):
            F.optimizer_update_8bit(
                self.optimizer_name,
                grad,
                shift,
                state["state1"],
                state["state2"],
                config["betas"][0],
                config["betas"][1],
                config["eps"],
                step,
                lr,
                state["qmap1"],
                state["qmap2"],
                state["max1"],
                state["max2"],
                state["new_max1"],
                state["new_max2"],
                config["weight_decay"],
                gnorm_scale=gnorm_scale,
                unorm_vec=state["unorm_vec"] if config["max_unorm"] > 0.0 else None,
                max_unorm=config["max_unorm"],
            )

            # swap maxes
            state["max1"], state["new_max1"] = state["new_max1"], state["max1"]
            state["max2"], state["new_max2"] = state["new_max2"], state["max2"]
        elif state["state1"].dtype == torch.uint8:
            F.optimizer_update_8bit_blockwise(
                self.optimizer_name,
                grad,
                shift,
                state["state1"],
                state["state2"],
                config["betas"][0],
                config["betas"][1],
                config["betas"][2] if len(config["betas"]) >= 3 else 0.0,
                config.get("alpha", 0.0),
                config["eps"],
                step,
                lr,
                state["qmap1"],
                state["qmap2"],
                state["absmax1"],
                state["absmax2"],
                config["weight_decay"],
                gnorm_scale=gnorm_scale,
                skip_zeros=config["skip_zeros"],
            )

        buffer = p.clone()
        p.add_(shift)
        shift.add_(buffer.sub_(p))
