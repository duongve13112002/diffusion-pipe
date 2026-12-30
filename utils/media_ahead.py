"""The pictures of a batch decoded side by side, for a run that reads its media while it trains (config:
media_decode_threads). PIL lets go of the GIL while it decodes and resizes, so threads of one dataloader worker do this
work at the same time, with the random draws of one worker."""

import inspect
import math

from PIL import Image

from utils.cache_rows import in_threads
from utils.common import cpus_per_process

# Threads that decode the pictures of a batch, the calling one included. Config: media_decode_threads.
MEDIA_DECODE_THREADS = 1


def default_decode_threads(dataloader_workers, local_world_size, readers=None):
    """What a dataloader worker can use when `readers` of the processes of this machine have as many (default: all), one CPU
    kept for each training process."""
    readers = readers or local_world_size
    # A process bound to CPUs of its own has these and no others, however few of the processes read.
    cpus = max(cpus_per_process(local_world_size) - 1, cpus_per_process(readers) - math.ceil(local_world_size / readers))
    return max(1, min(8, cpus // max(1, dataloader_workers)))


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
