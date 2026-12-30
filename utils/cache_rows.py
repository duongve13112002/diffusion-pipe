"""Reading rows of the tensor caches (utils/cache.py, utils/cache_profiles.py).

A row is one torch.save file inside a shard of up to 10 GB. The rows of a whole batch are read together: helper threads
wait for the volume, which answers many reads at once, and the calling thread takes the rows apart (that is Python code,
which threads would only take turns at)."""

import io
import itertools
import os
import pickle
import queue
import struct
import threading
from collections import OrderedDict

import numpy as np
import torch

from utils.embedding_dtype import decode_row

# Threads that read the rows of a batch, the calling one included. Config: cache_read_threads.
CACHE_READ_THREADS = 16
# A row larger than this is read in several pieces at once: one read after the other gets a fraction of what a network volume
# can give, and the text embeddings of a single caption may take 50 MB.
PIECE_BYTES = 4 << 20

# What this process has read so far.
bytes_read = 0


class _Helpers:
    """Threads that run what is put in `jobs`. Daemons, unlike those of a ThreadPoolExecutor, which every process joins
    before it may exit: a DataLoader worker told to stop would first finish its reads."""

    def __init__(self, count):
        self.jobs = queue.SimpleQueue()
        for _ in range(count):
            threading.Thread(target=self._run, daemon=True, name='dataset-helper').start()

    def _run(self):
        while True:
            self.jobs.get()()


# {(pid, count): _Helpers}. A forked process inherits this but not the threads, so it makes its own.
_helpers = {}


def in_threads(fn, items, threads):
    """[(fn(item), None), or (None, the error it raised)] for every item of a list, in its order. The calling thread and
    up to threads - 1 helpers take the items; it returns when all are done."""
    results = [None] * len(items)
    numbers = itertools.count()
    done = threading.Semaphore(0)

    def work():
        while (n := next(numbers)) < len(results):
            try:
                results[n] = fn(items[n]), None
            except BaseException as error:  # noqa: BLE001
                results[n] = None, error
            done.release()

    helpers = min(threads, len(items)) - 1
    if helpers > 0:
        key = (os.getpid(), threads)
        if key not in _helpers:
            _helpers[key] = _Helpers(threads - 1)
        for _ in range(helpers):
            _helpers[key].jobs.put(work)
    work()
    for _ in results:
        done.acquire()
    return results


def row_places(con):
    """(shard, offset, size) of every row of a cache, three arrays read from its SQLite tables."""
    def pairs(query):
        return np.fromiter(itertools.chain.from_iterable(con.execute(query)), dtype=np.int64).reshape(-1, 2)

    items = pairs('SELECT shard, shard_index FROM items ORDER BY rowid')
    shards = items[:, 0].astype(np.int32)
    places = np.empty_like(items)
    # The rows of a shard were written one after the other.
    starts = np.flatnonzero(np.diff(shards, prepend=-1)).tolist()
    for start, end in zip(starts, [*starts[1:], len(items)]):
        table = pairs(f'SELECT offset, size FROM shard_{shards[start]} ORDER BY rowid')
        places[start:end] = table[items[start:end, 1]]
    return shards, places[:, 0].copy(), places[:, 1].copy()


def open_shard(open_files, path, shard):
    if shard not in open_files:
        open_files[shard] = open(path / f'shard_{shard}.bin', 'rb', buffering=0)
    return open_files[shard]


def read_into(file, offset, buffer):
    """Fill `buffer` with what `file` (open unbuffered) holds from `offset`; the bytes read, fewer at its end. Does not
    move the file's position: threads share it, and so does a process forked from the one that opened it."""
    view = memoryview(buffer)
    done = 0
    if hasattr(os, 'preadv'):
        while done < len(view) and (count := os.preadv(file.fileno(), [view[done:]], offset + done)):
            done += count
    else:  # Windows
        with open(file.name, 'rb', buffering=0) as own:
            own.seek(offset)
            while done < len(view) and (count := own.readinto(view[done:])):
                done += count
    return done


def read_rows(reads):
    """The rows [(cache, index), ...], in this order. cache.locate(index) says where a row is: (file, offset, size). What
    one of them raises is raised here, the first in this order."""
    global bytes_read
    if CACHE_READ_THREADS <= 1:
        rows = []
        for cache, index in reads:
            file, offset, size = cache.locate(index)
            buffer = np.empty(size, dtype=np.uint8)
            size = read_into(file, offset, buffer)
            bytes_read += size
            rows.append(decode_row(load_row(buffer[:size])))
        return rows
    buffers, pieces = [], []
    for n, (cache, index) in enumerate(reads):
        try:
            file, offset, size = cache.locate(index)
            buffers.append(np.empty(size, dtype=np.uint8))
            pieces += [(n, file, offset, start) for start in range(0, max(size, 1), PIECE_BYTES)]
        except Exception as error:  # noqa: BLE001
            buffers.append(None)
            pieces.append((n, error, None, None))

    def read(piece):
        n, file, offset, start = piece
        if isinstance(file, Exception):
            raise file
        return read_into(file, offset + start, buffers[n][start:start + PIECE_BYTES])

    results = zip(pieces, in_threads(read, pieces, CACHE_READ_THREADS))
    rows = []
    for n, of_row in itertools.groupby(results, key=lambda result: result[0][0]):
        size = 0
        for _, (count, error) in of_row:
            if error is not None:
                raise error
            # Past the end of a file cut short every piece is empty, so this is what the row has from its start.
            size += count
        bytes_read += size
        rows.append(decode_row(load_row(buffers[n][:size])))
        buffers[n] = None  # A decoded row (int8_rot) no longer needs its bytes.
    return rows


def load_row(buffer):
    """torch.load of the bytes of a row, a writable uint8 array the tensors then share. The rows this repository writes
    are taken apart here, in a fraction of torch.load's time; whatever is not recognised as one is left to torch.load."""
    try:
        return _RowUnpickler(buffer).load()
    except Exception:  # noqa: BLE001
        return torch.load(io.BytesIO(buffer), map_location='cpu')


_STORAGE_DTYPES = {
    'FloatStorage': torch.float32, 'BFloat16Storage': torch.bfloat16, 'HalfStorage': torch.float16,
    'DoubleStorage': torch.float64, 'LongStorage': torch.int64, 'IntStorage': torch.int32, 'ShortStorage': torch.int16,
    'CharStorage': torch.int8, 'ByteStorage': torch.uint8, 'BoolStorage': torch.bool, 'UntypedStorage': torch.uint8,
}


def _rebuild_tensor(storage, dtype, offset, size, stride, requires_grad, backward_hooks, metadata):
    if requires_grad or backward_hooks or metadata:
        raise ValueError('not a plain tensor')
    data = storage[0]
    if len(data) == 0:
        return torch.empty(0, dtype=dtype).as_strided(size, stride)
    return torch.frombuffer(data, dtype=dtype).as_strided(size, stride, offset)


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad, backward_hooks, metadata=None):
    return _rebuild_tensor(storage, storage[1], offset, size, stride, requires_grad, backward_hooks, metadata)


def _rebuild_tensor_v3(storage, offset, size, stride, requires_grad, backward_hooks, dtype, metadata=None):
    return _rebuild_tensor(storage, dtype, offset, size, stride, requires_grad, backward_hooks, metadata)


class _RowUnpickler(pickle.Unpickler):
    """Reads what torch.save writes for dicts, lists and plain values around CPU tensors, and raises at anything else."""

    def __init__(self, buffer):
        self.buffer = buffer
        self.records = _zip_records(buffer)
        if 'byteorder' in self.records and self.record('byteorder').tobytes() != b'little':
            raise ValueError('another byte order')
        super().__init__(io.BytesIO(self.record('data.pkl')))

    def record(self, name):
        start, size = self.records[name]
        return self.buffer[start:start + size]

    def find_class(self, module, name):
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return _rebuild_tensor_v2
        if (module, name) == ('torch._utils', '_rebuild_tensor_v3'):
            return _rebuild_tensor_v3
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        if module in ('torch', 'torch.storage') and name in _STORAGE_DTYPES:
            return _STORAGE_DTYPES[name]
        if module == 'torch' and isinstance(dtype := getattr(torch, name, None), torch.dtype):
            return dtype
        raise ValueError(f'{module}.{name}')

    def persistent_load(self, storage):
        kind, dtype, key, location, count = storage
        data = self.record(f'data/{key}')
        if kind != 'storage' or location != 'cpu' or len(data) != count * dtype.itemsize:
            raise ValueError('not a storage of the CPU')
        return data, dtype


_END = struct.Struct('<4s4H2LH')
_ENTRY = struct.Struct('<4s6H3L5H2L')
_LOCAL = struct.Struct('<4s5H3L2H')


def _zip_records(buffer):
    """{name without the archive's folder: (start, size)} of the zip file torch.save writes: no compression, no comment, and no
    zip64 fields, which only a row of 4 GB would need."""
    signature, _, _, _, count, _, position, _ = _END.unpack_from(buffer, len(buffer) - _END.size)
    if signature != b'PK\x05\x06' or count == 0xffff or position == 0xffffffff:
        raise ValueError('not a plain zip file')
    records = {}
    for _ in range(count):
        (signature, _, _, _, compression, _, _, _, stored, size, name_length, extra_length, comment_length,
         _, _, _, offset) = _ENTRY.unpack_from(buffer, position)
        if signature != b'PK\x01\x02' or compression or stored != size or 0xffffffff in (size, offset):
            raise ValueError('not a plain record')
        name = buffer[position + _ENTRY.size:position + _ENTRY.size + name_length].tobytes().decode()
        position += _ENTRY.size + name_length + extra_length + comment_length
        local = _LOCAL.unpack_from(buffer, offset)
        start = offset + _LOCAL.size + local[-2] + local[-1]
        if local[0] != b'PK\x03\x04' or start + size > len(buffer):
            raise ValueError('a record is cut off')
        records[name.partition('/')[2]] = start, size
    return records
