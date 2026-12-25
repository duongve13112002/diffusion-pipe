"""Reading rows of the tensor caches (utils/cache.py, utils/cache_profiles.py)."""

import os

import numpy as np


def read_at(file, offset, size):
    """`size` bytes of `file` (open unbuffered) from `offset`, fewer at its end, without moving its position: a process
    forked from the one that opened it shares that position."""
    buffer = np.empty(size, dtype=np.uint8)
    view = memoryview(buffer)
    done = 0
    if hasattr(os, 'preadv'):
        while done < size and (count := os.preadv(file.fileno(), [view[done:]], offset + done)):
            done += count
    else:
        # Windows, whose processes are not forked but whose threads share the file.
        with open(file.name, 'rb', buffering=0) as own:
            own.seek(offset)
            while done < size and (count := own.readinto(view[done:])):
                done += count
    return buffer[:done]
