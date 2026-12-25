"""ComfyUI's memory manager for the encoders that stay loaded while a model trains.

ComfyUI calls load_models_gpu before every encode. For a model that is loaded already it moves nothing, but it still waits
for the GPU and gives PyTorch's cached memory back to the driver whenever that is more than a quarter of what is free,
which is the usual state while training: the next step then allocates it all again."""

import contextlib
import sys


def fully_loaded(patcher):
    """Whether ComfyUI holds the model entirely on its load device (no low-VRAM offload)."""
    import comfy.model_management
    return (patcher in comfy.model_management.loaded_models() and not patcher.model.model_lowvram
            and patcher.loaded_size() >= patcher.model_size()
            and patcher.current_loaded_device() == patcher.load_device)


def _nothing_to_do(mm, models, memory_required):
    """Whether the loader would find every model loaded, and the memory it makes sure of free without PyTorch's cache.

    Counted without the cache: what is cached may be in pieces too small for the encode, and then giving it back first is
    what keeps a card that is short of memory going."""
    needed = max(mm.minimum_inference_memory(), memory_required + mm.extra_reserved_memory())
    for patcher in models:
        if (mm.is_device_cpu(patcher.load_device) or patcher.is_dynamic() or patcher.model_patches_models()
                or not fully_loaded(patcher) or patcher.model.current_weight_patches_uuid != patcher.patches_uuid):
            return False
        free, cached = mm.get_free_memory(patcher.load_device, torch_free_too=True)
        if free - cached < needed:
            return False
    return True


@contextlib.contextmanager
def resident_models():
    """In here load_models_gpu returns at once when it has nothing to do; every other call runs as it is."""
    mm = sys.modules.get('comfy.model_management')
    if mm is None:
        yield
        return
    load = mm.load_models_gpu

    def load_models_gpu(models, memory_required=0, **options):
        if any(options.get(name) for name in ('force_patch_weights', 'minimum_memory_required')) \
                or not _nothing_to_do(mm, models, memory_required):
            load(models, memory_required=memory_required, **options)

    mm.load_models_gpu = load_models_gpu
    try:
        yield
    finally:
        mm.load_models_gpu = load
