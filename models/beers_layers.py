"""The Beers network cut into pipeline layers: an embedding layer (text, <time> tokens, the ViT's image tokens), one layer per
decoder block, and a final layer (the language model's norm, the pixel heads, the text loss).

Every tensor between layers is batch-first so a micro-batch can be split on dimension 0 and a stage boundary can sit
anywhere: the hidden states [B, L, D], the positions [B, 3, L], the attention mask [B, 1, L, L], and what the final layer
needs from the embedding layer (which owns the ViT and the time embedders): the ViT's patch embeddings of the noisy image,
the two time conditionings of the heads, and the text-loss labels.
"""

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from models.base import make_contiguous
from models.beers_modeling import IMG_PAD_ID, TIME_TOKEN_ID, text_rope_cos_sin, un_merge_block
from utils.common import AUTOCAST_DTYPE


def tie(out, *unused):
    """`out` with a zero-weight dependency on the floating tensors this layer does not otherwise consume. Under pipeline
    parallelism every floating tensor a stage receives must get a gradient back (DeepSpeed asserts it)."""
    for tensor in unused:
        if torch.is_tensor(tensor) and torch.is_floating_point(tensor) and tensor.requires_grad:
            out = out + tensor.reshape(-1)[:0].sum().to(out.dtype)
    return out


def anchor_to(reference, *tensors):
    """`tensors` with a zero that carries `reference`'s graph added to each that has none, so each is an output with a
    gradient path. DeepSpeed runs backward on every floating output of a pipeline stage, and an output built from frozen
    weights and data (an adapter run's embeddings, the ViT's patch embeddings, the constants of a batch without a target
    image) would raise "does not require grad" there."""
    zero = reference.reshape(-1)[:0].sum()
    out = []
    for tensor in tensors:
        out.append(tensor if tensor.requires_grad or not torch.is_floating_point(tensor) else tensor + zero.to(tensor.dtype))
    return out[0] if len(out) == 1 else tuple(out)


class InitialLayer(nn.Module):
    """input_ids, positions, mask, pixels, grid, times, ce labels, ... -> hidden states and what the final layer reads.

    same_calls: the vision tower and the time token run in a batch without pictures too, on a blank one that goes nowhere. With
    [zero] every rank has to run the same modules in the same order (stage 3 collects a module's weights from all of them, stage 2
    sends the gradients in the order they are made), and the ranks' rows of a conversations directory can be some with and some
    without pictures. The operations are the same as well: they decide when a checkpointed layer is recomputed."""

    def __init__(self, model, same_calls=False):
        super().__init__()
        self.same_calls = same_calls
        self.embed_tokens = model.lm.embed_tokens
        self.visual = model.visual
        self.time_token = model.time_token
        self.cheers_time_embeddings = model.cheers_time_embeddings
        self.cfg = model.cfg

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        ids, position, mask, pixels, grid, times, ce, gen_idx, gen_hw, gen_block = inputs
        batch = ids.shape[0]
        if torch.is_grad_enabled() and not pixels.requires_grad:
            # The data is a leaf without a graph; the outputs below are anchored to it (see anchor_to).
            pixels = pixels.detach().requires_grad_(True)
        emb = self.embed_tokens(ids)
        grid_list = grid.tolist()
        rows, vit_grid, spans = [], [], {}
        for b in range(batch):
            offset = 0
            for k, (t, h, w) in enumerate(grid_list[b]):
                n = t * h * w
                if n == 0:
                    continue
                rows.append(pixels[b, offset:offset + n])
                spans[(b, k)] = (len(vit_grid), n)
                vit_grid.append([t, h, w])
                offset += n
        patch = None
        if rows or self.same_calls:
            shown = bool(rows)
            if not shown:
                rows, vit_grid = [tie(pixels.new_zeros(4, pixels.shape[-1]), pixels)], [[1, 2, 2]]
            merged, patch = self.visual(torch.cat(rows), vit_grid)
            pad_mask = (ids == IMG_PAD_ID)[..., None]
            if int(pad_mask.sum()) != merged.shape[0] * shown:
                raise ValueError(f'{int(pad_mask.sum())} image pad tokens for {merged.shape[0] * shown} image tokens')
            emb = emb.masked_scatter(pad_mask, merged.to(emb.dtype))
        time_mask = (ids == TIME_TOKEN_ID)[..., None]
        valid = times[times >= 0]
        if valid.numel() or self.same_calls:
            if int(time_mask.sum()) != valid.numel():
                raise ValueError(f'{int(time_mask.sum())} <time> tokens for {valid.numel()} timesteps')
            emb = emb.masked_scatter(time_mask, self.time_token(valid if valid.numel() else times.new_zeros(1)).to(emb.dtype))
        width = self.cfg.head.high_embed_dim
        if gen_idx.shape[1] > 0:
            t_gen = times[torch.arange(batch, device=times.device), gen_block]
            t_low, t_high = self.cheers_time_embeddings(t_gen)
            offsets = [0]
            for entry in vit_grid:
                offsets.append(offsets[-1] + entry[0] * entry[1] * entry[2])
            feats = []
            for b in range(batch):
                index, n = spans[(b, int(gen_block[b]))]
                h, w = vit_grid[index][1:]
                feats.append(un_merge_block(patch[offsets[index]:offsets[index] + n], [[1, h, w]]))
            patch_feats = torch.stack(feats)
        else:
            t_low = t_high = emb.new_zeros(batch, self.cfg.head.adaln_dim)
            patch_feats = emb.new_zeros(batch, 0, width)
        if torch.is_grad_enabled():
            emb, patch_feats, t_low, t_high = anchor_to(pixels, emb, patch_feats, t_low, t_high)
        return make_contiguous(emb, position, mask, ce, gen_idx, gen_hw, patch_feats, t_low, t_high)


class DecoderLayer(nn.Module):
    """One block of the language model."""

    def __init__(self, layer, index, text_cfg, offloader):
        super().__init__()
        self.layer = layer
        self.index = index
        self.offloader = offloader
        self.text_cfg = text_cfg

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, position, mask, *rest = inputs
        cfg = self.text_cfg
        cos, sin = text_rope_cos_sin(position, cfg.head_dim, cfg.rope_theta, cfg.mrope_section, x.dtype)
        self.offloader.wait_for_block(self.index)
        x = self.layer(x, cos, sin, mask)
        self.offloader.submit_move_blocks_forward(self.index)
        return make_contiguous(x, position, mask, *rest)


class ExactCrossEntropy(torch.autograd.Function):
    """Sum of the cross entropies of `logits` [M, V] against `labels` [M] (no ignored labels), the same loss as
    F.cross_entropy. That one computes log(1 + s), s the other tokens' share against the label's: once s is below the
    rounding of 1 (a label about 17 ahead in float32) the loss and the label's gradient are 0 while the other tokens are
    still pushed down. Here s is summed without the 1 (arXiv 2610.31642). Keeps one tensor of the logits' size for
    backward, as F.cross_entropy does."""

    @staticmethod
    def forward(ctx, logits, labels):
        labels = labels[:, None]
        others = logits - logits.gather(1, labels)
        # Above 0 where another token is ahead of the label.
        ahead = others.amax(1, keepdim=True)
        others.sub_(ahead).exp_().scatter_(1, labels, 0)
        share = others.sum(1, keepdim=True)
        ctx.save_for_backward(others, share, ahead, labels)
        return (ahead + torch.log1p(share + torch.expm1(-ahead))).sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        others, share, ahead, labels = ctx.saved_tensors
        scale = grad / (share + torch.exp(-ahead))
        return (others * scale).scatter_(1, labels, -share * scale), None


def cross_entropy_sum(hidden, weight, labels):
    return ExactCrossEntropy.apply(nn.functional.linear(hidden, weight).float(), labels)


def chunked_cross_entropy(hidden, weight, labels, chunk):
    """Sum of the cross entropies of `hidden` [M, D] against `labels` [M] through the output projection `weight`
    [V, D], `chunk` rows at a time with the logits of a chunk recomputed in the backward pass instead of kept."""
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk):
        piece = hidden[start:start + chunk]
        labs = labels[start:start + chunk]
        if torch.is_grad_enabled() and (piece.requires_grad or weight.requires_grad):
            total = total + checkpoint(cross_entropy_sum, piece, weight, labs, use_reentrant=False)
        else:
            total = total + cross_entropy_sum(piece, weight, labs)
    return total


class FinalLayer(nn.Module):
    """The language model's final norm, then for a batch with a target image the pixel heads' x0 prediction, and for a
    batch with text labels the next-token cross entropy. Outputs (prediction [B, N, 768] or empty, summed cross entropy [1],
    number of labelled tokens [1])."""

    def __init__(self, model, lm_head_weight, ce_chunk=2048):
        super().__init__()
        self.model = [model]
        self.norm = model.lm.norm
        self.diffusion_head_low = model.diffusion_head_low
        self.diffusion_head_high = model.diffusion_head_high
        self.diffusion_head_high_post = model.diffusion_head_high_post
        self.cheers_hi_gate = model.cheers_hi_gate
        self.lm_head_weight = lm_head_weight
        self.ce_chunk = ce_chunk

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, position, mask, ce, gen_idx, gen_hw, patch_feats, t_low, t_high = inputs
        x = self.norm(x)
        batch = x.shape[0]
        selected = ce != -100
        # In one go: each read from the GPU waits until it is through with the blocks.
        count = selected.sum()
        h, w, some_text = torch.stack([*gen_hw[0], count]).tolist()
        if gen_idx.shape[1] > 0:
            tokens = torch.gather(x, 1, gen_idx[..., None].expand(-1, -1, x.shape[-1]))
            pred = self.model[0].predict_pixels(tokens, patch_feats, t_low, t_high, (h, w))
        else:
            pred = x.new_zeros(batch, 0, 768)
        if some_text:
            ce_sum = chunked_cross_entropy(x[selected], self.lm_head_weight, ce[selected], self.ce_chunk)
        else:
            # Still in the graph: a batch whose answers were all cut away (or a batch of images) has a loss that is a
            # constant otherwise, and backward would refuse it.
            ce_sum = x.reshape(-1)[:0].sum().float()
        # The loss always reads ce_sum, so what the embedding layer sent and this layer does not otherwise consume gets
        # its (zero) gradient through it, whichever kind of batch this is.
        ce_sum = tie(ce_sum, t_low, t_high, patch_feats)
        pred = tie(pred, t_low, t_high, patch_feats)
        return pred, ce_sum.reshape(1).float(), count.reshape(1).float()
