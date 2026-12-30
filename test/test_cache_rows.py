"""Reading the rows of the tensor caches: utils/cache_rows.py and what the caches and the datasets do with it."""

import errno
import functools
import io
import itertools
import os
import random
import signal
import sqlite3
import struct
import threading
import time
import types
import weakref
import zipfile
from collections import Counter

import numpy as np
import pytest
import torch

from test import test_caption_filter_dropout as captions_test
from utils import cache_rows, media_ahead, stop_signal
from utils import dataset as dataset_util
from utils.cache import Cache
from utils.cache_profiles import ReadOnlyCache
from utils.embedding_dtype import encode_results


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setattr(dataset_util, 'NUM_PROC', 1)
    monkeypatch.setattr(dataset_util, 'is_main_process', lambda: True)


def make_cache(path, rows, shard_size_gb=1):
    cache = Cache(path, 'fp', shard_size_gb=shard_size_gb)
    for row in rows:
        cache.add(row)
    cache.finalize_current_shard()
    cache.con.close()
    return Cache(path, 'fp', shard_size_gb=shard_size_gb)


class ManyReads(torch.utils.data.Dataset):
    """Item i is what reading row 0 or 1 of the cache came to: 'right', 'wrong', or the error's type."""

    def __init__(self, read, expected):
        self.read, self.expected = read, expected

    def __len__(self):
        return 400

    def __getitem__(self, i):
        try:
            return 'right' if torch.equal(self.read(i % 2)['x'], self.expected[i % 2]) else 'wrong'
        except Exception as error:  # noqa: BLE001
            return type(error).__name__


def test_forked_workers_do_not_move_the_file_position_they_share(tmp_path):
    """The training process reads the empty caption's row before the workers are forked. They inherit the open file and
    share its position, so workers that seek and then read get each other's bytes."""
    rows = [{'x': torch.randn(200, 256)} for _ in range(2)]
    cache = make_cache(tmp_path, rows)
    assert torch.equal(cache[0]['x'], rows[0]['x'])
    [file] = cache.open_files.values()

    def read_in_workers(read):
        file.seek(0)
        loader = torch.utils.data.DataLoader(ManyReads(read, [row['x'] for row in rows]), batch_size=None, num_workers=2)
        return Counter(loader), file.tell()

    assert read_in_workers(cache.__getitem__) == ({'right': 400}, 0)

    def seek_and_read(i):
        size = file.seek(0, 2) // 2
        file.seek(i * size)
        return torch.load(io.BytesIO(file.read(size)))
    assert read_in_workers(seek_and_read)[1] > 0


def saved(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8).numpy()


def same(a, b):
    """Equal values of equal types and dtypes, dict keys in the same order."""
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def torch_load_calls(monkeypatch):
    calls = []
    load = torch.load
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: calls.append(1) or load(*args, **kwargs))
    return calls


DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64, torch.int64, torch.int32, torch.int16, torch.int8,
          torch.uint8, torch.bool, torch.float8_e4m3fn)


def test_rows_are_taken_apart_as_torch_load_does(monkeypatch):
    draw = random.Random(0)
    generator = torch.Generator().manual_seed(0)

    def tensor():
        shape = [draw.randrange(0, 5) for _ in range(draw.randrange(0, 4))]
        value = (torch.randn(shape, generator=generator) * 50).to(draw.choice(DTYPES))
        kind = draw.randrange(4)
        if kind == 1 and value.dim() > 1:
            return value.transpose(0, 1)
        if kind == 2 and value.dim() > 0:
            return value[1:]  # The file holds the whole storage.
        return value

    calls = torch_load_calls(monkeypatch)
    for _ in range(200):
        shared = tensor()
        row = {'a': tensor(), 'list': [tensor(), None, tensor()], 'text': 'caf\u00e9', 'spec': (None, 'x/1.png'), 'n': 3,
               'f': 0.5, 'twice': [shared, shared]}
        buffer = saved(row)
        loaded = cache_rows.load_row(buffer)
        assert not calls
        assert same(loaded, torch.load(io.BytesIO(buffer)))
        calls.clear()
        assert same(loaded, row)


def test_stored_text_and_latent_dtypes_take_the_fast_way(monkeypatch, tmp_path):
    values = {'latents': torch.randn(3, 16, 32, 32), 'text': torch.randn(3, 40, 256).to(torch.bfloat16)}
    rows = []
    for dtype in (torch.int8, torch.float8_e4m3fn):
        encoded = encode_results(values, dtype)
        rows += [{key: value[n] for key, value in encoded.items()} for n in range(3)]
    cache = make_cache(tmp_path, rows)
    calls = torch_load_calls(monkeypatch)
    loaded = cache_rows.read_rows([(cache, n) for n in range(len(rows))])
    assert not calls
    assert all(row['latents'].dtype == torch.float32 and row['text'].dtype == torch.bfloat16 for row in loaded)
    assert (loaded[0]['latents'] - values['latents'][0]).abs().max() < 0.1


@pytest.mark.parametrize('value', [torch.zeros(2, dtype=torch.complex64), torch.nn.Parameter(torch.ones(2)),
                                   torch.ones(2, requires_grad=True)])
def test_what_the_fast_way_does_not_know_goes_to_torch_load(monkeypatch, value):
    buffer = saved({'x': value})
    calls = torch_load_calls(monkeypatch)
    loaded = cache_rows.load_row(buffer)['x']
    assert calls and same(loaded, value) and loaded.requires_grad == value.requires_grad


def test_a_row_of_another_byte_order_goes_to_torch_load():
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(saved({'x': torch.arange(4, dtype=torch.int32)}))) as source:
        assert any(name.endswith('/byteorder') for name in source.namelist())
        with zipfile.ZipFile(out, 'w') as target:
            for name in source.namelist():
                target.writestr(name, b'big' if name.endswith('/byteorder') else source.read(name))
    loaded = cache_rows.load_row(np.frombuffer(bytearray(out.getvalue()), dtype=np.uint8))
    assert loaded['x'].tolist() == [n << 24 for n in range(4)]


def test_a_record_that_runs_past_the_end_of_the_row_is_refused():
    buffer = saved({'x': torch.ones(3)}).copy()
    # The sizes of data.pkl in the directory of the zip file: a reader that slices would not notice them.
    entry = buffer.tobytes().index(b'PK\x01\x02')
    buffer[entry + 20:entry + 28] = np.frombuffer(struct.pack('<2L', len(buffer), len(buffer)), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        cache_rows.load_row(buffer)


def test_a_decoded_row_lets_go_of_its_bytes(tmp_path, monkeypatch):
    cache = make_cache(tmp_path, [encode_results({'x': torch.randn(1, 64, 64)}, torch.int8) for _ in range(3)])
    buffers, held = [], []
    load_row, decode_row = cache_rows.load_row, cache_rows.decode_row

    def loading(buffer):
        held.append(sum(ref() is not None for ref in buffers))
        buffers.append(weakref.ref(buffer.base))
        return load_row(buffer)
    monkeypatch.setattr(cache_rows, 'load_row', loading)
    monkeypatch.setattr(cache_rows, 'decode_row', lambda row: decode_row(row))
    cache_rows.read_rows([(cache, n) for n in range(3)])
    assert held == [0, 0, 0]


def test_a_row_can_be_written_to_without_touching_another(tmp_path):
    cache = make_cache(tmp_path, [{'x': torch.zeros(4), 'y': torch.ones(4)}] * 2)
    first, second = cache_rows.read_rows([(cache, 0), (cache, 0)])
    first['x'] += 5
    assert second['x'].sum() == 0 and first['y'].sum() == 4 and cache[0]['x'].sum() == 0


@pytest.fixture(params=[1, 16])
def threads(request, monkeypatch):
    monkeypatch.setattr(cache_rows, 'CACHE_READ_THREADS', request.param)
    return request.param


def caches_of_both_kinds(path, rows, **settings):
    return make_cache(path, rows, **settings), ReadOnlyCache(path)


def test_every_row_of_several_shards_is_at_its_place(tmp_path, threads):
    rows = [{'n': n, 'x': torch.full((n % 7 * 50,), float(n))} for n in range(40)]
    # About 3 rows a shard.
    caches = caches_of_both_kinds(tmp_path, rows, shard_size_gb=5e-6)
    assert len(set(caches[0].item_shards)) > 5
    order = random.Random(0).sample(range(40), 40)
    for cache in caches:
        assert len(cache) == 40
        assert same(cache_rows.read_rows([(cache, n) for n in order]), [rows[n] for n in order])
        assert same([cache[n] for n in order], [rows[n] for n in order])
    # What SQLite says, row by row.
    con = sqlite3.connect(tmp_path / 'metadata.db')
    for n, (shard, index) in enumerate(con.execute('SELECT shard, shard_index FROM items ORDER BY rowid').fetchall()):
        place = con.execute(f'SELECT offset, size FROM shard_{shard} WHERE rowid = ?', (index + 1,)).fetchone()
        assert (caches[0].item_shards[n], caches[0].item_offsets[n], caches[0].item_sizes[n]) == (shard, *place)


def test_rows_added_after_a_load_and_to_an_empty_cache(tmp_path):
    cache = Cache(tmp_path, 'fp')
    assert len(cache) == 0 and cache.shard == 0
    for start in (0, 3, 6):
        for n in range(start, start + 3):
            cache.add({'x': torch.tensor(n)})
        assert len(cache) == start + 3
        cache.finalize_current_shard()
        assert [int(cache[n]['x']) for n in range(start + 3)] == list(range(start + 3))
        cache.con.close()
        cache = Cache(tmp_path, 'fp')
        assert [int(cache[n]['x']) for n in range(len(cache))] == list(range(start + 3))


@pytest.mark.parametrize('harm', ['cut off', 'gone', 'unreadable', 'past the end', 'cut off, then past the end'])
@pytest.mark.parametrize('kind', [0, 1])
def test_the_first_bad_row_of_a_batch_is_the_one_that_raises(tmp_path, monkeypatch, harm, kind):
    rows = [{'x': torch.full((300,), float(n))} for n in range(12)]
    cache = caches_of_both_kinds(tmp_path, rows, shard_size_gb=1e-6)[kind]  # One row a shard.
    wanted = [0, 5, 3, 99] if 'past the end' in harm else [0, 5, 3, 7]
    expected = IndexError if harm == 'past the end' else RuntimeError
    if 'cut off' in harm:
        for n in (5, 3):
            os.truncate(tmp_path / f'shard_{n}.bin', 700)
    if harm == 'gone':
        expected = FileNotFoundError
        for n in (5, 3):
            (tmp_path / f'shard_{n}.bin').unlink()
    if harm == 'unreadable':
        expected = OSError
        preadv = os.preadv

        def failing(descriptor, buffers, offset):
            name = os.readlink(f'/proc/self/fd/{descriptor}')
            if name.endswith(('shard_5.bin', 'shard_3.bin')):
                # The later row of the batch fails first.
                time.sleep(0.05 if name.endswith('shard_5.bin') else 0)
                raise OSError(errno.EIO, name)
            return preadv(descriptor, buffers, offset)
        monkeypatch.setattr(os, 'preadv', failing)
    messages = []
    for count, piece in ((1, 4 << 20), (16, 4 << 20), (16, 300)):
        monkeypatch.setattr(cache_rows, 'CACHE_READ_THREADS', count)
        monkeypatch.setattr(cache_rows, 'PIECE_BYTES', piece)
        assert same(cache_rows.read_rows([(cache, n) for n in (0, 7, 1)]), [rows[n] for n in (0, 7, 1)])
        with pytest.raises(expected) as raised:
            cache_rows.read_rows([(cache, n) for n in wanted])
        messages.append(str(raised.value))
    assert messages[0] == messages[1] == messages[2]
    assert harm not in ('gone', 'unreadable') or 'shard_5.bin' in messages[0]


def test_a_large_row_is_read_in_pieces_at_once(tmp_path, monkeypatch, threads):
    monkeypatch.setattr(cache_rows, 'PIECE_BYTES', 1000)
    rows = [{'x': torch.randn(1000)}, {'x': torch.randn(3)}]
    cache = make_cache(tmp_path, rows)
    size = cache.locate(0)[2]
    preadv, reads, pieces = os.preadv, [], -(-size // 1000)
    together = threading.Barrier(pieces)

    def read(file, buffers, offset):
        reads.append(len(buffers[0]))
        if threads > 1:
            together.wait(20)  # Passes when all of them are under way side by side.
        return preadv(file, buffers, offset)
    monkeypatch.setattr(os, 'preadv', read)
    before = cache_rows.bytes_read
    assert same(cache_rows.read_rows([(cache, 0)]), rows[:1])
    assert sorted(reads) == ([size] if threads == 1 else [size - 1000 * (pieces - 1)] + [1000] * (pieces - 1))
    assert cache_rows.bytes_read - before == size


def test_short_reads_are_continued(tmp_path, monkeypatch, threads):
    rows = [{'x': torch.randn(5000)} for _ in range(3)]
    cache = make_cache(tmp_path, rows)
    preadv = os.preadv
    monkeypatch.setattr(os, 'preadv', lambda file, buffers, offset: preadv(file, [buffers[0][:4096]], offset))
    assert same(cache_rows.read_rows([(cache, n) for n in range(3)]), rows)


def test_in_threads_hands_back_what_is_not_an_exception():
    class Stop(BaseException):
        pass

    def work(n):
        time.sleep(0.01)
        raise Stop(n)

    results = []
    # A helper that dies never reports its item, and the caller would wait for it for ever.
    caller = threading.Thread(target=lambda: results.extend(cache_rows.in_threads(work, list(range(6)), 3)), daemon=True)
    caller.start()
    caller.join(10)
    assert [error.args for _, error in results] == [(n,) for n in range(6)]


def test_in_threads_keeps_the_order_and_the_errors():
    def work(n):
        time.sleep(0.002 * (9 - n))
        if n % 4 == 3:
            raise ValueError(n)
        return n * n, threading.get_ident()

    for count in (1, 4):
        results = cache_rows.in_threads(work, list(range(10)), count)
        assert [None if error else value[0] for value, error in results] == [0, 1, 4, None, 16, 25, 36, None, 64, 81]
        assert [error.args for _, error in results if error] == [(3,), (7,)]
        assert (len({value[1] for value, error in results if not error}) > 1) == (count > 1)
    assert cache_rows.in_threads(work, [], 4) == []


class Rows(torch.utils.data.Dataset):
    """Item i is the sum of rows i and i + 1 of the cache, read as a batch."""

    def __init__(self, cache):
        self.cache = cache

    def __len__(self):
        return len(self.cache) - 1

    def __getitem__(self, i):
        assert os.getpid() != PARENT
        first, second = cache_rows.read_rows([(self.cache, i), (self.cache, i + 1)])
        return float(first['x'] + second['x']), os.getpid()


PARENT = os.getpid()


def test_worker_processes_make_their_own_helpers(tmp_path, monkeypatch):
    """The parent has helper threads of its own by the time it forks, which the workers do not have."""
    monkeypatch.setattr(cache_rows, 'CACHE_READ_THREADS', 4)
    cache = make_cache(tmp_path, [{'x': torch.tensor(float(n))} for n in range(41)])
    cache_rows.read_rows([(cache, 0), (cache, 1)])
    assert (os.getpid(), 4) in cache_rows._helpers
    expected = [2.0 * i + 1 for i in range(40)]
    for _ in range(2):  # A loader that is built again, as at the end of an epoch with batch fill.
        loader = torch.utils.data.DataLoader(Rows(cache), batch_size=None, num_workers=2, persistent_workers=True,
                                             worker_init_fn=stop_signal.let_worker_finish)
        for _ in range(3):
            batches = list(loader)
            assert [value for value, _ in batches] == expected and len({pid for _, pid in batches}) == 2
        processes = loader._iterator._workers
        del loader
        assert [process.exitcode for process in processes] == [0, 0]


def test_a_worker_told_to_stop_still_reads_and_then_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_rows, 'CACHE_READ_THREADS', 4)
    cache = make_cache(tmp_path, [{'x': torch.tensor(float(n))} for n in range(41)])
    loader = torch.utils.data.DataLoader(Rows(cache), batch_size=None, num_workers=1, persistent_workers=True,
                                         worker_init_fn=stop_signal.let_worker_finish)
    iterator = iter(loader)
    value, pid = next(iterator)
    os.kill(pid, signal.SIGTERM)
    assert [value, *(value for value, _ in iterator)] == [2.0 * i + 1 for i in range(40)]
    process = loader._iterator._workers[0]
    del iterator, loader
    process.join(20)
    assert process.exitcode == 0


def text_rows(batch, rank, encoder=0, empty=False, store=None):
    def one(caption):
        return torch.randn(4, 32, generator=torch.Generator().manual_seed(sum(map(ord, caption)) + encoder))
    result = {f'text_{encoder}': torch.stack([one(caption) for caption in batch['caption']])}
    if empty:
        result[f'empty_text_{encoder}'] = -result[f'text_{encoder}']
    return encode_results(result, store) if store is not None else result


def batched(path, *, reuse=False, keeps_references=False, store=None, fill=False, images=14):
    """A dataset of cached images with 3 captions each, random_per_epoch, dropout and two text encoders."""
    captions = {f'im{n}': '\n'.join(f'tag{n}, colour {c}' for c in range(3)) for n in range(images)}
    directory = captions_test.build_directory(
        path, captions, global_settings={'reuse_metadata_cache': reuse, 'multiline_captions': True},
        caption_sampling='random_per_epoch', caption_dropout_rate=0.4)
    directory.keeps_references_on_caption_dropout = keeps_references
    leaf = captions_test.prepare(directory, encoders=2,
                                 text_fn=functools.partial(text_rows, empty=keeps_references, store=store))
    batches = dataset_util.ConcatenatedBatchedDataset([leaf])
    options = {'batch_fill_strategy': 'fill' if fill else 'drop'}
    size = {None: images + 2 if fill else 4}
    batches.post_init(size, size, 0, 1, batch_fill=dataset_util.resolve_batch_fill_config(options))
    return leaf, batches


@pytest.mark.parametrize('reuse, keeps_references, store, fill, for_rl', [
    (False, False, None, False, False), (True, False, None, False, False), (True, True, None, False, False),
    (False, False, torch.int8, True, False), (True, True, torch.int8, True, True), (False, False, None, False, True)])
def test_a_batch_is_its_samples_read_one_by_one(tmp_path, monkeypatch, reuse, keeps_references, store, fill, for_rl):
    leaf, batches = batched(tmp_path, reuse=reuse, keeps_references=keeps_references, store=store, fill=fill)
    leaf.for_rl = for_rl

    def epoch(seed, one_by_one, count):
        monkeypatch.setattr(cache_rows, 'CACHE_READ_THREADS', count)
        random.seed(seed)
        if one_by_one:
            places = batches.iteration_order[:len(batches) * batches.batch_size].tolist()
            samples = [leaf[j] for _, j in places]
        else:
            samples = [sample for n in range(len(batches)) for sample in batches[n]]
            assert fill == any(dataset_util.SAMPLE_WEIGHT_KEY in sample for sample in samples)
            for sample in samples:
                sample.pop(dataset_util.SAMPLE_WEIGHT_KEY, None)
        return samples, random.getstate()

    alone = epoch(1, True, 1)
    assert len(alone[0]) >= 12
    if not for_rl:
        assert {sample['caption'] == '' for sample in alone[0]} == {True, False}
    for count in (1, 16):
        together = epoch(1, False, count)
        assert same(together[0], alone[0]) and together[1] == alone[1]
    assert not same(epoch(2, False, 16)[0], alone[0])


def test_a_batch_makes_one_read(tmp_path, monkeypatch):
    leaf, batches = batched(tmp_path)
    calls = []
    read_rows = dataset_util.read_rows
    monkeypatch.setattr(dataset_util, 'read_rows', lambda reads: calls.append(len(reads)) or read_rows(reads))
    random.seed(0)
    dropped = sum(sample['caption'] == '' for sample in batches[0])
    # Every sample's latents, and two text rows of each that keeps its caption.
    assert calls == [4 + 2 * (4 - dropped)] and 0 < dropped < 4
    [leaf[n] for n in range(4)]
    assert len(calls) == 5


def test_the_row_of_the_empty_caption_is_read_once_and_not_shared(tmp_path):
    leaf, batches = batched(tmp_path)
    leaf.caption_dropout_rate = 1.0
    empty = leaf.uncond_text_embeddings[0][0]['text_0']
    reads = Counter()
    for cache in leaf.uncond_text_embeddings:
        cache.locate = lambda index, cache=cache, locate=cache.locate: reads.update([id(cache)]) or locate(index)
    first = batches[0]
    for sample in first:
        assert torch.equal(sample['text_0'], empty)
        sample['text_0'] += 1
    assert all(torch.equal(sample['text_0'], empty) for sample in batches[1])
    assert set(reads.values()) == {1} and len(reads) == 2


@pytest.mark.parametrize('cpus, ranks, readers, workers, expected', [(32, 8, 1, 1, 8), (32, 8, 1, 4, 6), (32, 8, 2, 2, 6),
                                                                    (8, 8, 1, 4, 1), (32, 8, 8, 1, 3)])
def test_the_processes_that_read_nothing_leave_their_cpus_to_those_that_do(cpus, ranks, readers, workers, expected, monkeypatch):
    monkeypatch.setattr(media_ahead, 'cpus_per_process', lambda processes: max(1, cpus // processes))
    assert media_ahead.default_decode_threads(workers, ranks, readers) == expected


def test_a_process_bound_to_its_cpus_has_no_others(monkeypatch):
    monkeypatch.setattr(media_ahead, 'cpus_per_process', lambda processes: 4)
    assert media_ahead.default_decode_threads(1, 8, 1) == 3


@pytest.mark.parametrize('config, expected', [
    ({}, 1), ({'pipeline_stages': 2}, 2), ({'pipeline_stages': 8}, 4), ({'pipeline_stages': 8, 'model': {'cache_latents': False}}, 1),
    ({'pipeline_stages': 8, 'model': {'cache_latents': True}}, 4)])
def test_default_of_dataloader_workers(config, expected):
    assert dataset_util.default_dataloader_workers(config) == expected


@pytest.mark.parametrize('cpus, ranks, workers, expected', [(1, 1, 1, 1), (4, 1, 1, 3), (64, 8, 1, 7), (64, 8, 4, 1),
                                                           (64, 8, 0, 7), (128, 1, 1, 8), (4, 8, 1, 1)])
def test_default_of_media_decode_threads(cpus, ranks, workers, expected, monkeypatch):
    monkeypatch.setattr(media_ahead, 'cpus_per_process', lambda processes: max(1, cpus // processes))
    assert media_ahead.default_decode_threads(workers, ranks) == expected


class ThreadCounts(torch.utils.data.Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, i):
        return {'counts': torch.tensor([cache_rows.CACHE_READ_THREADS, media_ahead.MEDIA_DECODE_THREADS])}


def test_a_dataloader_worker_that_is_not_forked_has_the_thread_counts_too(monkeypatch):
    monkeypatch.setattr(cache_rows, 'CACHE_READ_THREADS', 5)
    monkeypatch.setattr(media_ahead, 'MEDIA_DECODE_THREADS', 3)
    loader = types.SimpleNamespace(dataset=ThreadCounts(), pin_memory=False, num_dataloader_workers=1, receives=False)
    dataset_util.PipelineDataLoader._create_dataloader(loader)
    loader.dataloader.multiprocessing_context = 'spawn'
    assert [batch['counts'].tolist() for batch, _, _ in loader.dataloader] == [[5, 3]]


def test_the_thread_keys(monkeypatch):
    for module, name in ((cache_rows, 'CACHE_READ_THREADS'), (media_ahead, 'MEDIA_DECODE_THREADS'),
                         (dataset_util, 'METADATA_READ_THREADS')):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(media_ahead, 'cpus_per_process', lambda processes: 32 // processes)

    def counts(**config):
        dataset_util.set_thread_counts(config, 4)
        return dataset_util.METADATA_READ_THREADS, cache_rows.CACHE_READ_THREADS, media_ahead.MEDIA_DECODE_THREADS

    assert counts() == (16, 16, 7)
    # One of the four processes reads, with four workers of (32 - 4) // 4 threads, and in the second case two of them do.
    assert counts(pipeline_stages=4) == (16, 16, 7)
    monkeypatch.setenv('WORLD_SIZE', '8')
    assert counts(pipeline_stages=4, pipeline_placement='stage_major', dataloader_workers=2) == (16, 16, 7)
    assert counts(pipeline_stages=4, pipeline_placement='node_local', dataloader_workers=8) == (16, 16, 3)
    assert counts(dataloader_workers=2) == (16, 16, 3)
    assert counts(metadata_read_threads=2, cache_read_threads=1, media_decode_threads=5) == (2, 1, 5)
    for key, value in itertools.product(('metadata_read_threads', 'cache_read_threads', 'media_decode_threads'),
                                        (0, -1, True, 2.0, '4')):
        with pytest.raises(ValueError, match=f'{key} must be a whole number of at least 1'):
            counts(**{key: value})
