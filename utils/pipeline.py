import contextlib
import math

import torch
from torch import nn

from deepspeed.pipe import PipelineModule
from deepspeed.runtime.pipe import LayerSpec

from models.base import tie_unused
from utils.common import warn_ignored
from utils.placement import DEFAULT_PLACEMENT, check_placement, pipeline_topology

CHECKPOINTING_FRACTION = 'activation_checkpointing_fraction'


def apply_checkpointing_fraction_defaults(config):
    """The top-level activation_checkpointing_fraction: the part of each pipeline stage's checkpointable layers that stay
    checkpointed. All of them without the key."""
    given = CHECKPOINTING_FRACTION in config
    fraction = config.setdefault(CHECKPOINTING_FRACTION, 1.0)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction <= 1:
        raise ValueError(f'{CHECKPOINTING_FRACTION} must be a number from 0 (no layer is checkpointed) to 1 (all of them are), got '
                         f'{fraction!r}')
    checkpointing = config['activation_checkpointing']
    if (fraction < 1 or not checkpointing) and steps_between_micro_batches(config):
        config[CHECKPOINTING_FRACTION] = 1.0
        config['activation_checkpointing'] = checkpointing or True
        warn_ignored(f'{CHECKPOINTING_FRACTION if checkpointing else "activation_checkpointing = false"} is ignored with [optimizer] '
                     'gradient_release when several micro batches are in the pipeline at once: weights are stepped between them, and '
                     'a layer that is not checkpointed still needs the ones its forward used. Every checkpointable layer is checkpointed.')
    elif given and not checkpointing:
        warn_ignored(f'{CHECKPOINTING_FRACTION} is ignored: activation_checkpointing is off, so no layer is checkpointed.')


def steps_between_micro_batches(config):
    """Whether weights are stepped while other micro batches, which used them, still wait for their backward."""
    return bool(config['pipeline_stages'] > 1 and config.get('gradient_accumulation_steps', 1) > 1
                and config.get('optimizer', {}).get('gradient_release'))


@contextlib.contextmanager
def used_weights_kept(module):
    """What autograd saves of the trained weights of the module is a copy, so that its backward finds the ones the forward used
    after they were stepped. A checkpointed layer saves none here; the first and the last layer of a model are never checkpointed."""
    trained = {p.untyped_storage().data_ptr() for p in module.parameters() if p.requires_grad and p.numel()}

    def pack(saved):
        return saved.clone() if saved.numel() and saved.untyped_storage().data_ptr() in trained else saved
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved):
        yield


# PipelineModule partition_method doesn't support uneven partitioning
# This allow for loading more layers into selected GPU
# For example if you have 2 gpus - one with 16GB and other with 24GB normal partitioning would throw OOM
# With this implementation you can set partition_split in config so that less layers is loaded onto 16GB GPU
class ManualPipelineModule(PipelineModule):
    def __init__(self, *args, manual_partition_split=None, mark_first_stage_inputs=False,
                 placement=DEFAULT_PLACEMENT, checkpoint_fraction=1.0, keep_used_weights=False, **kwargs):
        self.keep_used_weights = keep_used_weights
        self.loop_ties = None   # utils/loop/ties.py: the weights a looped model has on several stages
        self.checkpoint_fraction = checkpoint_fraction
        self.manual_partition_split = manual_partition_split
        self.mark_first_stage_inputs = mark_first_stage_inputs
        # PipelineModule(layers, num_stages, topology, ...): the stages may come positionally.
        num_stages = kwargs.get('num_stages') or (args[1] if len(args) > 1 else None)
        topology_given = kwargs.get('topology') is not None or len(args) > 2
        if not topology_given and num_stages:
            # See utils/placement.py. The teacher's second pipeline takes the student's placement.
            topology = pipeline_topology(num_stages, torch.distributed.get_world_size(), check_placement(placement))
            if topology is not None:
                kwargs['topology'] = topology
        super().__init__(*args, **kwargs)

    def _precompute_checkpointable_values(self):
        interval = self.is_checkpointable_results_interval
        super()._precompute_checkpointable_values()
        if self.is_checkpointable_results_interval == interval:
            return
        # The last layers go without: their activations are used and freed before the first recomputation needs memory of its own,
        # and those of the first layers would be held through all of them.
        layers = [i for i, checkpointed in enumerate(self.is_checkpointable_results) if checkpointed]
        keep = math.ceil(self.checkpoint_fraction * len(layers) - 1e-9)
        for i in layers[keep:]:
            self.is_checkpointable_results[i] = False
        if keep < len(layers) and self._topo.get_coord(self.global_rank).data == 0:
            print(f'Activation checkpointing: stage {self.stage_id} recomputes {keep} of its {len(layers)} checkpointable layers; the '
                  f'last {len(layers) - keep} (from layer {self._local_start + layers[keep]}) keep their activations in VRAM')

    def forward(self, forward_input):
        # The engine's last stage asserts that every floating tensor it received got a gradient, and a middle one
        # sends them all back: a received tensor that no layer of this stage reads (an entry a layer drops from the
        # tuple, one only the first blocks read) is tied to the output with a zero weight. Tensors that do not
        # require grad (the first stage's inputs without reentrant checkpointing, anything under no_grad) are skipped.
        received = (forward_input,) if torch.is_tensor(forward_input) else tuple(forward_input)
        if self.mark_first_stage_inputs and torch.is_grad_enabled():
            # A reentrant checkpoint (torch's, or unsloth's) decides at the call whether its outputs get a graph, from
            # whether an input requires grad, and the first stage's inputs come from the data loader. Without this the first
            # layer's output has no graph, and with it everything a LoRA trains or a layer before the first
            # non-checkpointed one. DeepSpeed's pipeline engine marks them too, the engine of [zero] does not.
            for t in received:
                if torch.is_tensor(t) and torch.is_floating_point(t) and t.is_leaf and not t.requires_grad:
                    t.requires_grad_(True)
        with used_weights_kept(self) if self.keep_used_weights and torch.is_grad_enabled() else contextlib.nullcontext():
            out = tie_unused(super().forward(forward_input), *received)
        if torch.is_grad_enabled() and isinstance(out, tuple) and not self.is_last_stage():
            # The next stage sends a gradient back for every floating tensor, and this one runs backward from it: a tensor
            # that nothing trained is in (what a LoRA's frozen embedders make of a constant) would have no graph for that.
            # Another tensor of the same memory is marked: a checkpointed layer that was given this one saves other tensors when it
            # runs again and finds that its input needs a gradient now, which torch refuses.
            out = tuple(t.detach().requires_grad_(True) if torch.is_tensor(t) and torch.is_floating_point(t) and not t.requires_grad
                        else t for t in out)
        return out

    def get_tied_weights_and_groups(self):
        """What the engine sums the gradients of over the stages before it reduces and clips them."""
        return super().get_tied_weights_and_groups() + (self.loop_ties.for_gradients() if self.loop_ties is not None else [])

    def is_last_stage(self):
        return self._topo.get_coord(self.global_rank).pipe == self.num_stages - 1

    def _partition_layers(self, method='uniform'):
        if method.lower() == 'manual' and self.manual_partition_split is not None:
            num_stages = self._topo.get_dim('pipe')
            stage_id = self._topo.get_coord(self.global_rank).pipe
            num_partitions = len(self.manual_partition_split)
            assert num_partitions == num_stages - 1, f'partition_split must be length {num_stages-1} (pipeline_stages-1), was actually {num_partitions}'

            total_layers = len(self._layer_specs)
            boundaries = [0] + self.manual_partition_split + [total_layers]
            self.parts = boundaries

            # Print some information on the partitioning.
            if self.global_rank == 0:
                for stage in range(num_stages):
                    start = self.parts[stage]
                    stop = self.parts[stage + 1]
                    print(f'stage={stage} layers={stop - start}')
                    for idx, layer in enumerate(self._layer_specs[start:stop]):
                        name = str(layer)
                        if isinstance(layer, LayerSpec):
                            name = layer.typename.__name__
                        if isinstance(layer, nn.Module):
                            name = layer.__class__.__name__
                        else:
                            try:
                                name = layer.__name__
                            except AttributeError:
                                pass
                        print(f'    {idx+start:2d}: {name}')
                if self.loss_fn:
                    try:
                        print(f'  loss: {self.loss_fn.__name__}')
                    except AttributeError:
                        print(f'  loss: {self.loss_fn.__class__.__name__}')

            self._set_bounds(start=self.parts[stage_id], stop=self.parts[stage_id+1])
        else:
            super()._partition_layers(method)
