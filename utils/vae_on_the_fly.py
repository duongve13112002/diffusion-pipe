"""Latents encoded per batch during training, for a model whose latents are otherwise always cached
([model] cache_latents = false).

The DataLoader workers decode and resize the pixels, as the caching run does, and ship them as uint8
(every pixel the models' preprocessing produces is a multiple of 1/255, so nothing is lost and the batch is
four times smaller). The training process runs the model's own VAE functions -- the ones that fill the
cache, in the dtype the user's vae_dtype names -- on each batch's pixels, and the results go into the batch
as the cache's rows would have, so prepare_inputs sees the same keys, shapes and dtypes either way.

With pipeline parallelism only the first stage encodes; the others drop the VAE they were built with. A
PipelineDataLoader sends the last stage the label alone (relay = False). The rows of [rl] and [turbo] are worked
on by both, so there the encoded rows are sent.
"""

from inspect import signature

import torch
import torch.distributed as torch_dist
from torch import nn

from utils.batch_device import comfy_results_on, spare_memory, tensor_bytes, to_device
from utils.comfy_loader import resident_models
from utils.common import all_ok, warn_ignored
from utils.step_timing import phase
from utils.text_encoding import _batched, _row_own, _row_to_cpu

# Put into each sample by the dataset for VaeOnTheFly, which takes them out of the batch again before it
# reaches the model.
PIXELS_KEY = '_vae_pixels'
CONTROL_KEY = '_vae_control_pixels'
AUDIO_KEY = '_vae_audio'
KEYS = (PIXELS_KEY, CONTROL_KEY, AUDIO_KEY)
# What the first stage sends the last when it could not encode a batch, instead of the latents.
ERROR_KEY = '_vae_error'


def cache_latents_setting(model_config):
    """[model] cache_latents: true (the default) caches the latents, false encodes them each batch."""
    value = model_config.get('cache_latents', True)
    if not isinstance(value, bool):
        raise ValueError(f'cache_latents in [model] must be true or false, got {value!r}.')
    return value


def encodes_vae_in_loader(model):
    """Whether this model's latents are encoded per batch by VaeOnTheFly. A model that already reads its
    media while training (Iris, whose 'latents' are the pixels) does so without it."""
    model_config = (getattr(model, 'config', None) or {}).get('model', {})
    return (not cache_latents_setting(model_config)
            and not getattr(model, 'load_media_on_the_fly', False))


def pixels_to_uint8(tensor):
    """`tensor` (floats in 0..1) as uint8. Every pixel the models' preprocessing produces is a multiple of
    1/255, so this loses nothing; one that is not is rounded to the nearest, and said so."""
    if not torch.is_tensor(tensor) or tensor.dtype == torch.uint8:
        return tensor
    scaled = (tensor.float() * 255).round().clamp(0, 255)
    deviation = float(((scaled / 255) - tensor.float()).abs().max())
    if deviation > 1e-6:
        warn_ignored(f'cache_latents = false: this model\'s preprocessing gave pixels that are not multiples of 1/255 '
                     f'(largest difference {deviation:.2e}); they are rounded to the nearest 1/255 on their way to the VAE.')
    return scaled.to(torch.uint8)


def pixels_from_uint8(tensor, device=None):
    """What the preprocessing produced: float32 in 0..1 (the same division ToTensor does). A list of
    samples (the batch of a bucket whose images differ in size) is stacked. device: moved there first, as uint8."""
    if isinstance(tensor, (list, tuple)):
        tensor = torch.stack(list(tensor))
    if torch.is_tensor(tensor) and tensor.dtype == torch.uint8:
        if device is None:
            return tensor.float().div(255)
        # By a tensor on the GPU: CUDA multiplies by the reciprocal of a number, which rounds differently.
        return to_device(tensor, device).float().div(torch.tensor(255.0, device=device))
    return tensor


def _control_from_uint8(control, device=None):
    if control is None:
        return None
    if torch.is_tensor(control):
        return pixels_from_uint8(control, device)
    return [_control_from_uint8(c, device) for c in control]


def shapes_of(value):
    return tuple(value.shape) if torch.is_tensor(value) else tuple(map(shapes_of, value)) if value is not None else None


class VaeOnTheFly:
    """Encodes the pixels of a batch with the model's VAE.

    Images go to the VAE in groups of caching_batch_size, as caching sends them; each row is then split
    out and the rows batched as the cache's rows are. The VAE moves to the GPU at the first batch and stays
    there, in the dtype the model loaded it in (vae_dtype), whatever the training autocast is.
    """

    def __init__(self, model, caching_batch_size=1):
        self.model = model
        self.vae = model.get_vae()
        self.call_fn = model.get_loader_vae_fn(self.vae)
        self.takes_audio = 'audio' in signature(self.call_fn).parameters
        self.caching_batch_size = caching_batch_size
        self.loaded = False
        # The sizes of pixels that were encoded before.
        self.encoded_shapes = set()
        # None: this process encodes and nobody else needs the rows. ('send', rank): it encodes and sends
        # each batch's rows to the last stage. ('recv', rank): it takes them from the first stage.
        self.relay = None

    def bind(self, engine):
        """Say which stage of the pipeline this process is; the data loader calls it once with its engine.

        The first stage encodes and sends its rows to the last, which has no VAE to run; a stage in
        between pulls no batch at all. Neither of those two keeps the VAE it was built with."""
        self.relay = None
        if not getattr(engine, 'is_pipe_parallel', False):
            return
        grid = engine.grid
        if engine.is_first_stage():
            self.relay = ('send', grid.stage_to_global(engine.num_stages - 1))
            # Now rather than at the first batch: the last stage is already waiting for that batch's rows.
            error = None
            try:
                self._load()
            except Exception as e:  # noqa: BLE001
                error = e
            all_ok(error)
            return
        if engine.is_last_stage():
            self.relay = ('recv', grid.stage_to_global(0))
        all_ok(None)
        # The VAE was built with the model on every rank; this one never runs it.
        from utils.model_teacher import empty_weights
        empty_weights([self.vae])
        self.vae = self.call_fn = None

    @staticmethod
    def _object_device():
        # Only NCCL moves objects through the GPU; gloo (and a CPU run) keep them on the host.
        if torch_dist.get_backend() == 'nccl' and torch.cuda.is_available():
            return torch.device('cuda', torch.cuda.current_device())
        return None

    def _send(self, value):
        with phase('other_gpus'):
            torch_dist.send_object_list([value], dst=self.relay[1], device=self._object_device())

    def _receive(self):
        received = [None]
        with phase('other_gpus'):
            torch_dist.recv_object_list(received, src=self.relay[1], device=self._object_device())
        return received[0]

    def _load(self):
        if self.loaded:
            return
        self.loaded = True
        if isinstance(self.vae, nn.Module):
            self.vae.to('cuda')
        elif hasattr(self.vae, 'load_model_if_needed'):
            # A ComfyUI model behind a ModelWrapper; ComfyUI moves it to the GPU per call.
            self.vae.load_model_if_needed()

    @torch.no_grad()
    def __call__(self, batch, device=None, relay=True):
        """device: the GPU the batch will be prepared on, where the latents then stay; None gives them on the CPU.
        relay=False: the last stage does not ask for these rows (it gets the label they were made into)."""
        if not relay:
            stages, self.relay = self.relay, None
            try:
                return self(batch, device=device)
            finally:
                self.relay = stages
        pixels = batch.pop(PIXELS_KEY)
        control = batch.pop(CONTROL_KEY, None)
        audio = batch.pop(AUDIO_KEY, None)
        if self.relay is not None and self.relay[0] == 'recv':
            received = self._receive()
            if ERROR_KEY in received:
                raise RuntimeError(f'The first pipeline stage could not encode this batch: {received[ERROR_KEY]}')
            batch.update(received)
            return batch
        try:
            self._load()
            encoded = self._encode(pixels, control, audio, device)
        except Exception as e:  # noqa: BLE001
            if self.relay is not None:
                # The last stage is waiting for these rows: tell it, so it fails now and not at its timeout.
                self._send({ERROR_KEY: f'{type(e).__name__}: {e}'})
            raise
        if self.relay is not None:
            # With the mask: the last stage's loss needs the one of the sample these latents are of, which another
            # sample's may have replaced (SizeBucketDataset._read_media).
            self._send(to_device({**encoded, 'mask': batch.get('mask')}, 'cpu'))
        batch.update(encoded)
        return batch

    def _pixels_device(self, pixels, control, device):
        """Where these pixels become the float32 the VAE's functions take. Converted on the GPU, they lie there while the
        VAE runs, which on the CPU they do not: so only in memory that nothing has needed, the encoding of pixels of this
        size included."""
        if device is None:
            return None
        shapes = shapes_of(pixels), shapes_of(control)
        if shapes not in self.encoded_shapes:
            self.encoded_shapes.add(shapes)
            return None
        # As uint8, and four times that as float32.
        return device if 5 * (tensor_bytes(pixels) + tensor_bytes(control)) <= spare_memory(device) else None

    def _encode(self, pixels, control, audio, device=None):
        """The VAE's results for the batch, batched as the cache's rows are."""
        from utils import attention, fp8_training
        count = len(pixels)
        rows = [{} for _ in range(count)]
        audio = None if audio is None else list(audio)
        copy_row = _row_to_cpu if device is None else _row_own
        # Caching runs with PyTorch's own attention, no autocast and no fp8: the training step has all three.
        with torch.autocast('cuda', enabled=False), attention.bypass(), fp8_training.disabled(), resident_models(), \
                comfy_results_on(device, self.vae):
            for start in range(0, count, self.caching_batch_size):
                end = min(start + self.caching_batch_size, count)
                group, group_control = pixels[start:end], None if control is None else control[start:end]
                place = self._pixels_device(group, group_control, device)
                args = [pixels_from_uint8(group, place)]
                if control is not None:
                    args.append(_control_from_uint8(group_control, place))
                kwargs = {}
                if self.takes_audio:
                    kwargs['audio'] = [None] * (end - start) if audio is None else audio[start:end]
                result = self.call_fn(*args, **kwargs)
                for key, value in result.items():
                    for i in range(end - start):
                        rows[start + i][key] = copy_row(value[i])
        return {key: _batched([row[key] for row in rows]) for key in rows[0]}
