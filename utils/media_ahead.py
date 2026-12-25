"""The pictures of a batch decoded side by side, for a run that reads its media while it trains (config:
media_decode_threads). PIL lets go of the GIL while it decodes and resizes, so threads of one dataloader worker do this
work at the same time, with the random draws of one worker."""

import inspect

from PIL import Image

from utils.cache_rows import in_threads
from utils.common import usable_cpu_count

# Threads that decode the pictures of a batch, the calling one included. Config: media_decode_threads.
MEDIA_DECODE_THREADS = 1


def default_decode_threads(dataloader_workers, local_world_size, cpus=None):
    """What a dataloader worker can use when every process of this machine has as many, one CPU kept for each training
    process."""
    cpus = usable_cpu_count() if cpus is None else cpus
    return max(1, min(8, (cpus // local_world_size - 1) // max(1, dataloader_workers)))


def decode_ahead(decode, items):
    """[(item, (decode(item), None) or (None, its error))] for all items, or nothing where one thread would do the same
    later."""
    if MEDIA_DECODE_THREADS <= 1 or len(items) < 2:
        return []
    # Image.open does this at its first unusual file, and a second thread that comes by meanwhile is told the file is no
    # picture.
    Image.preinit()
    Image.init()
    return list(zip(items, in_threads(decode, items, MEDIA_DECODE_THREADS)))


def accepted(function, **options):
    """Those of the options that the function has a parameter for."""
    parameters = inspect.signature(function).parameters
    return {name: value for name, value in options.items() if name in parameters}
