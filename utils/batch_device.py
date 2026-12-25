"""Where a batch becomes the inputs of a step: on the GPU, so that the step does not wait for the CPU to draw the noise, to
mix it with the latents and to stack and pad the text."""

import contextlib
import sys

import torch
from torch.overrides import TorchFunctionMode

from utils.common import warn_ignored

KEY = 'prepare_inputs_on'
PIN_KEY = 'dataloader_pin_memory'
# The originals: utils/preview.py puts functions of its own in the place of some for a while.
_LIKE = (torch.randn_like, torch.rand_like)
_SIZED = (torch.randn, torch.rand, torch.randint)


def apply_batch_device_config_defaults(config):
    where = config.setdefault(KEY, 'gpu')
    if where not in ('gpu', 'cpu'):
        raise ValueError(f"{KEY} must be 'gpu' or 'cpu', got {where!r}")
    pin = config.setdefault(PIN_KEY, False)
    if not isinstance(pin, bool):
        raise ValueError(f'{PIN_KEY} must be true or false, got {pin!r}')


def input_device(engine, config):
    """The GPU of the engine, or None where the batches stay on the CPU until the engine takes them."""
    device = getattr(engine, 'device', None)
    if device is None or config.get(KEY, 'gpu') == 'cpu' or not torch.cuda.is_available():
        return None
    device = torch.device(device)
    return device if device.type == 'cuda' else None


def pins_memory(config, device, workers):
    """Whether the training DataLoader copies its batches to pinned memory."""
    if not config.get(PIN_KEY, False):
        return False
    if device is not None and workers > 0:
        return True
    warn_ignored(f'{PIN_KEY} is ignored: ' + (
        'it is a thread beside the workers, and dataloader_workers is 0.' if device is not None else
        f"{KEY} = 'cpu' leaves the batches on the CPU." if config.get(KEY) == 'cpu' else 'there is no GPU.'))
    return False


def to_device(value, device):
    """The tensors of a collated batch on `device`, in the dtypes they have; everything else as it is."""
    if torch.is_tensor(value):
        return value.to(device, non_blocking=value.is_pinned())
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)([to_device(item, device) for item in value])
    return value


def tensor_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    return sum(map(tensor_bytes, value)) if isinstance(value, (list, tuple)) else 0


def spare_memory(device):
    """How many bytes of the GPU were unused at the fullest moment of the run so far."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.max_memory_allocated(device)


class WaitingInputs:
    """Where a step with gradient accumulation has its inputs: those of all of its micro batches wait while the first ones
    train, on the GPU only in memory that no step has needed. How much that is, and how much they take, is known once a batch
    with pictures of the same sizes was trained, so the first one is prepared on the CPU."""

    def __init__(self, device):
        self.device = device
        self.trained = {}  # the bytes of the last batch with these pictures; of the largest one without pictures (None)
        self.peak = self.needed = self.waiting = self.room = 0

    def place(self, pictures):
        """The device to prepare a batch with pictures of these sizes on; None: the CPU."""
        peak = torch.cuda.max_memory_allocated(self.device)
        if peak > self.peak:
            # Set by the last step, whose own inputs waited in it.
            self.peak, self.needed = peak, max(self.needed, peak - self.waiting)
        self.room = spare_memory(self.device) + peak - self.needed
        return self.device if self.trained.get(pictures, self.room + 1) <= self.room else None

    def settle(self, pictures, micro_batches, device):
        """The prepared micro batches, on the CPU when they turn out too large: captions and conversations have any length."""
        size = tensor_bytes(micro_batches)
        largest = self.trained.get(pictures, 0)
        if device is not None and size > (self.room if pictures is not None else min(self.room, largest)):
            micro_batches, device = to_device(micro_batches, 'cpu'), None
        self.waiting = 0 if device is None else size - size // len(micro_batches)
        self.trained[pictures] = size if pictures is not None else max(size, largest)
        return micro_batches


def drain(items):
    """Takes the items out of the list one after the other, each when it is asked for, so that nothing holds them after."""
    while items:
        yield items.pop(0)


class HostNoise(TorchFunctionMode):
    """Inside, random tensors for the GPU come from the CPU's generator, with the numbers they would have there: an
    evaluation and a preview seed that one, and give the same on every GPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get('generator') is None:
            if func in _LIKE:
                like = args[0] if args else kwargs.pop('input')
                device = torch.device(kwargs.pop('device', None) or like.device)
                if device.type != 'cpu':
                    # These fill the memory in the order of its strides, which empty_like keeps.
                    host = torch.empty_like(like, device='cpu', dtype=kwargs.pop('dtype', None))
                    return func(host, **kwargs).to(device)
                kwargs['device'] = device
            elif func in _SIZED and kwargs.get('device') is not None:
                device = torch.device(kwargs['device'])
                if device.type != 'cpu':
                    return func(*args, **{**kwargs, 'device': 'cpu'}).to(device)
        return func(*args, **kwargs)


@contextlib.contextmanager
def comfy_results_on(device, vae=None):
    """ComfyUI's text encoders and VAEs copy what they made to the CPU. Inside, to `device`, where it already is. vae: the
    VAE that runs inside, as the model's get_vae() gives it."""
    management = sys.modules.get('comfy.model_management')
    if device is None or management is None:
        yield
        return
    # A models.base.ModelWrapper has the VAE, or a list of them, behind it.
    vae = vars(vae).get('_model', vae) if hasattr(vae, '__dict__') else vae
    vaes = [v for v in (vae if isinstance(vae, (list, tuple)) else [vae]) if 'output_device' in getattr(v, '__dict__', {})]
    before, places = management.intermediate_device, [v.output_device for v in vaes]
    management.intermediate_device = lambda: device
    for v in vaes:
        v.output_device = device
    try:
        yield
    finally:
        management.intermediate_device = before
        for v, place in zip(vaes, places):
            v.output_device = place
