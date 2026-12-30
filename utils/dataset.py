from pathlib import Path
import os.path
import random
import re
from collections import Counter, OrderedDict, defaultdict, deque
import math
import os
import hashlib
import itertools
import pickle
from queue import Empty
from datetime import timedelta
import json
import contextlib
import faulthandler
import shutil
import socket
import tarfile
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from inspect import signature
import sys
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import nn
from deepspeed.utils.logging import logger
from deepspeed import comm as dist
from utils.model_teacher import fit_trailing_dim
import datasets
from datasets.fingerprint import Hasher
from PIL import Image
import imageio
import multiprocess as mp
from multiprocess.managers import SyncManager
from multiprocess.process import parent_process
from tqdm import tqdm

from utils.common import select_local_gpu
select_local_gpu()
from comfy_api.latest import InputImpl

from utils import data_wait
from utils import startup_timing
from utils import stop_signal
from utils.batch_device import HostNoise, WaitingInputs, to_device
from utils.broken_media import MAX_BROKEN_IN_A_ROW, BrokenMedia, read_or_find_broken
from utils.common import all_ok, fsync_dir, is_file, is_main_process, VIDEO_EXTENSIONS, max_over_ranks, round_to_nearest_multiple, warn_ignored
from utils.cache import Cache
from utils import cache_rows, media_ahead
from utils.cache_rows import read_rows
from utils.media_ahead import accepted, decode_ahead
from utils.embedding_dtype import check_text_embedding_dtype, encode_results
from utils.cache_profiles import (align_legacy_metadata, IndexedTextEmbeddingDataset, RowsByImage, open_prefix_cache,
                                  tensor_profile)
import comfy.model_management as mm


def _lock_path_within_filename_limit(cls, path):
    """The lock file `datasets` takes for a dataset it builds in a cache_dir is named after the whole path of that
    directory (every '/' turned into '_'), so a long path, and above all a non-ASCII one (a folder named in
    Vietnamese is three bytes a letter), gives a name past what a file system accepts: 255 BYTES ('File name too
    long'). datasets shortens the name only when it has more than 255 characters, which counts bytes wrongly, and its
    hash() differs between processes, so two of them would take two different locks. This counts bytes and hashes
    the name the same way in every process."""
    path = os.path.abspath(os.path.expanduser(path))
    directory, name = os.path.split(path)
    limit = min(cls.MAX_FILENAME_LENGTH, os.statvfs(directory).f_namemax)
    encoded = name.encode('utf-8')
    if len(encoded) <= limit:
        return path
    tail = f'...{hashlib.sha1(encoded).hexdigest()[:20]}.lock'.encode()
    head = encoded[:limit - len(tail)].decode('utf-8', errors='ignore')
    return os.path.join(directory, head + tail.decode())


try:
    from datasets.utils._filelock import FileLock as _DatasetsFileLock
    _DatasetsFileLock.hash_filename_if_too_long = classmethod(_lock_path_within_filename_limit)
except ImportError:
    pass  # a datasets without its own lock class takes plain file names


DEBUG = False
IMAGE_SIZE_ROUND_TO_MULTIPLE = 32
# Worker count for the dataset map pools. A forked worker is nearly free, but on a spawn
# platform each one re-imports torch, deepspeed and ComfyUI, which costs far more than
# mapping a small dataset. DIFFUSION_PIPE_NUM_PROC overrides the default; 1 maps in-process.
NUM_PROC = int(os.environ.get('DIFFUSION_PIPE_NUM_PROC', 0)) or min(8, os.cpu_count())
# Batches of a table a caching worker takes in a row (see _map_and_cache).
TABLE_RUN_BATCHES = 8
ROUND_DECIMAL_DIGITS = 3
# Threads per metadata map process that read media headers and caption files. On network storage
# the scan waits on a round trip per open, and many at once make it several times faster: with
# 3 ms per open, 5000 images took 38 s on one thread and 5.4 s on 16. On a local disk the reads
# are CPU work holding the GIL and threads slow it down (1.9 s on one thread, 5.2 s on 16), so
# set 1 there. Config: metadata_read_threads.
METADATA_READ_THREADS = 16

UNCOND_FRACTION = 0.0


def default_dataloader_workers(config):
    """dataloader_workers of a config that does not say. With pipeline stages one GPU reads for all the stages, so it gets the
    workers they would have had, up to 4: each reads one batch at a time, and a step cannot be shorter than that divided by the
    number of workers. Media read while training (cache_latents = false) is decoded in threads of one worker."""
    if config.get('model', {}).get('cache_latents', True) is False:
        return 1
    return max(1, min(4, config.get('pipeline_stages', 1)))


def set_thread_counts(config, local_world_size):
    """The top-level keys metadata_read_threads, cache_read_threads and media_decode_threads of a run with
    local_world_size processes on this machine."""
    def threads(key, default):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key} must be a whole number of at least 1, got {value!r}')
        return value

    global METADATA_READ_THREADS
    METADATA_READ_THREADS = threads('metadata_read_threads', METADATA_READ_THREADS)
    cache_rows.CACHE_READ_THREADS = threads('cache_read_threads', cache_rows.CACHE_READ_THREADS)
    media_ahead.MEDIA_DECODE_THREADS = threads('media_decode_threads', media_ahead.default_decode_threads(
        config.get('dataloader_workers', default_dataloader_workers(config)), local_world_size,
        readers_of_a_node(local_world_size, int(os.environ.get('WORLD_SIZE') or local_world_size),
                          config.get('pipeline_stages', 1), config.get('pipeline_placement', DEFAULT_PLACEMENT))))


def _start_dataloader_worker(read_threads, decode_threads, worker_id):
    """worker_init_fn. A worker that is not forked (Python 3.14 starts a server for them) imports the modules anew, with the
    defaults of the thread counts."""
    cache_rows.CACHE_READ_THREADS, media_ahead.MEDIA_DECODE_THREADS = read_threads, decode_threads
    stop_signal.let_worker_finish(worker_id)
    data_wait.start_worker()


_read_pool = None


def _read_in_threads(fn, items, threads=None):
    """fn over items, in order, on threads (default METADATA_READ_THREADS) of this process."""
    global _read_pool
    threads = METADATA_READ_THREADS if threads is None else threads
    if threads <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    # One pool per process: a map worker forked from a process that had one inherits it
    # without its threads.
    if _read_pool is None or _read_pool[:2] != (os.getpid(), threads):
        _read_pool = (os.getpid(), threads, ThreadPoolExecutor(threads, thread_name_prefix='metadata-read'))
    return list(_read_pool[2].map(fn, items))


def _rows_in_threads(row_fn, threads):
    """A batched map function running row_fn, which takes and returns a batch of one row, on
    each row of the batch in threads. The rows come out in the order row_fn would give them
    one at a time. threads is passed, not read in the worker: a spawned map worker never sees
    the configured METADATA_READ_THREADS."""
    def fn(batch):
        size = len(next(iter(batch.values())))
        results = _read_in_threads(row_fn, [{key: [values[i]] for key, values in batch.items()}
                                            for i in range(size)], threads)
        out = {key: [] for key in results[0]}
        for result in results:
            for key, values in result.items():
                out[key].extend(values)
        return out
    return fn


# {(pid, key): Lock}. Keyed by pid: a forked map worker must not wait on a lock some thread of
# its parent held at the fork. dict.setdefault is atomic, so threads agree on one lock.
_process_locks = {}
# {(pid, tar path): TarFile}
_tarfiles = {}


def _process_lock(key):
    return _process_locks.setdefault((os.getpid(), key), threading.Lock())


def _shared_tarfile(path):
    """(TarFile, lock) for path, one per process. Reading a member moves the TarFile's file
    position, so the reader holds the lock. One TarFile per thread instead would keep a member
    table and a descriptor per thread for every tar."""
    lock = _process_lock(('tar', path))
    with lock:
        key = (os.getpid(), path)
        if key not in _tarfiles:
            _tarfiles[key] = tarfile.TarFile(path)
        return _tarfiles[key], lock


def _files_by_stem(directory):
    """{stem: path} of the files in directory, a later file of a stem replacing an earlier one,
    in the order Path.glob('*') lists them."""
    with os.scandir(directory) as entries:
        return {Path(entry.name).stem: directory / entry.name for entry in entries if is_file(entry)}


ABSENT_CONTROL = ''  # in control_extra_file: this sample has no file for that control_path_N (allow_missing_controls)


def sized_controls(media_loader, files, size_bucket, **options):
    """The control images of a sample as a model that sizes them itself takes them, None for an absent one. A model whose
    sizes depend on how many there are has preprocess_controls. `options` are PreprocessMediaFile's, for a model that
    takes them here as well."""
    if (together := getattr(media_loader, 'preprocess_controls', None)) is not None:
        return together([None if file == ABSENT_CONTROL else file for file in files], size_bucket,
                        **accepted(together, **options))
    options = accepted(media_loader.preprocess_control, **options)
    return [None if file == ABSENT_CONTROL else media_loader.preprocess_control(file, size_bucket, n, **options)
            for n, file in enumerate(files)]


def extra_control_paths(directory_config):
    """The directories of control_path_2, control_path_3, ... in order (a directory's further reference images,
    which a model that takes several reads). They continue control_path without gaps."""
    numbered = {}
    for key in directory_config:
        match = re.fullmatch(r'control_path_(\d+)', key)
        if match:
            if str(int(match.group(1))) != match.group(1):
                raise ValueError(f'{key}: write the number without leading zeros (control_path_{int(match.group(1))})')
            numbered[int(match.group(1))] = Path(directory_config[key])
    if not numbered:
        return []
    if 'control_path' not in directory_config:
        raise ValueError(f"control_path_{min(numbered)} needs control_path: the first reference image is control_path, "
                         f"then control_path_2, control_path_3, ...")
    missing = [n for n in range(2, max(numbered) + 1) if n not in numbered]
    if 1 in numbered or 0 in numbered or missing:
        raise ValueError('the reference images are control_path, control_path_2, control_path_3, ... without gaps '
                         f'(and no control_path_0 or control_path_1); this directory has control_path_{sorted(numbered)}')
    return [numbered[n] for n in range(2, max(numbered) + 1)]


# The [model] types whose max_control_images is not 0.
MODELS_WITH_CONTROL_IMAGES = ('flux', 'flux2', 'qwen_image', 'ideogram46', 'beers', 'p_h3_image', 'minimax_h3_image',
                              'moss_image')


def check_model_takes_control_images(directory_config, model_name):
    """For a model without control images: a directory that has them stops the run here, naming it, not in the caching
    (whose VAE function takes no second argument)."""
    given = sorted(key for key in directory_config if re.fullmatch(r'control_path(_\d+)?', key))
    if 'conversations' in directory_config or not given:
        return
    if is_table_directory(directory_config):
        found = f"the table {directory_config['table']} has reference images (control_image / control_video)"
        remedy = 'use a table without those columns'
    else:
        found = f"the directory {directory_config.get('path')} has {', '.join(given)}"
        remedy = f"remove {', '.join(given)} from this directory"
    raise ValueError(f'{found}, but {model_name} is trained without control / reference images. To train it on these '
                     f'pictures and captions alone, {remedy}. Models that take reference images: '
                     f"{', '.join(MODELS_WITH_CONTROL_IMAGES)}.")


def is_table_directory(directory_config):
    return 'table' in directory_config


def resolve_table_directory(directory_config, dataset_config):
    """Turns a [[directory]] with `table = ...` (utils/table_source.py) into the settings the rest of the
    dataset code reads: `path` is the table, and control_path / control_path_N / mask_path are set (to names
    that are not folders) when the table has reference images or masks, so the model checks that count the
    references of a directory see the table's. Done once per config: the snapshot's baseline copy of the
    config and Dataset.__init__ both call it."""
    if not is_table_directory(directory_config):
        for key in ('table_columns', 'table_max_read_memory_mb'):
            if key in directory_config:
                warn_ignored(f'{directory_config.get("path")}: {key} ignored: it applies to a [[directory]] with '
                             'table = ..., not to a folder.')
        return
    if directory_config.get('_table_resolved'):
        return
    table = directory_config['table']
    if directory_config.get('shuffle_metadata', dataset_config.get('shuffle_metadata', False)):
        warn_ignored(f'{table}: shuffle_metadata ignored: a table is cached in its row order, so it is read from '
                     'start to end; the training order is shuffled instead.')
    if not isinstance(table, str) or not table.strip():
        raise ValueError(f'table must be the path of a Parquet / Arrow file or folder, got {table!r}')
    given = [key for key in directory_config
             if key == 'path' or key in table_source.FOLDER_KEYS or re.fullmatch(r'control_path_\d+', key)]
    if given:
        raise ValueError(f'{table}: {", ".join(sorted(given))} cannot be combined with table: a table holds its '
                         'media, masks and reference images itself. Use one [[directory]] per source.')
    for key in ('online_captions', 'multiline_captions'):
        if directory_config.get(key, dataset_config.get(key, False)):
            warn_ignored(f'{table}: {key} ignored: a table keeps its captions in its caption column.')
    columns = directory_config.get('table_columns', {})
    if not isinstance(columns, dict):
        raise ValueError(f'{table}: table_columns must be a table of names (image = "img"), got {columns!r}')
    source = table_source.TableSource(table, columns)
    location = str(source.location.resolve())
    directory_config['path'] = location
    cache_file = directory_cache_root(location, directory_config, dataset_config) / 'table_controls.json'
    count = source.control_count(cache_file)
    if count >= 1:
        directory_config['control_path'] = f'{location}#control'
        for number in range(2, count + 1):
            directory_config[f'control_path_{number}'] = f'{location}#control_{number}'
    if table_source.table_file(source.files[0]).has_column(source.column(table_source.MASK_COLUMN)):
        directory_config['mask_path'] = f'{location}#mask'
    directory_config['_table_identity'] = source.identity()
    directory_config['_table_resolved'] = True


def resolve_table_directories(dataset_config):
    for directory_config in dataset_config.get('directory', []):
        resolve_table_directory(directory_config, dataset_config)


def check_control_columns(metadata_dataset, directory_dataset):
    """The metadata a directory loads must say what its config says about further reference images: a metadata cache
    from before control_path_2 was added (or removed), reused under --trust_cache, would train with the wrong number."""
    paths = getattr(directory_dataset, 'control_extra_paths', None)
    if paths is None or 'control_file' not in metadata_dataset.column_names:
        return
    has_column = 'control_extra_file' in metadata_dataset.column_names
    # every row of a directory was written by one scan: the first says how many
    found = len(metadata_dataset[0]['control_extra_file']) if has_column and len(metadata_dataset) else 0
    if has_column != bool(paths) or (has_column and found != len(paths)):
        raise RuntimeError(f"The metadata cache of {directory_dataset.path} has {found} further reference image(s) per "
                           f"sample but its config has {len(paths)} (control_path_2, ...). Run once without "
                           "--trust_cache (or with --regenerate_cache) so the metadata is scanned again.")


def text_encoder_control_files(row):
    """What a text encoder is given for a metadata row: its control image's path, or the list of all its reference
    images' paths when the directory has more than one (None without any)."""
    first = row.get('control_file')
    extras = [path for path in row.get('control_extra_file') or [] if path != ABSENT_CONTROL]
    return first if not extras else [first, *extras]


def reference_files(control_files):
    """The files in what a batch of text_encoder_control_files is, for read_or_find_broken. `control_files` is None when no
    row has any."""
    rows = [[row] if isinstance(row, (str, Path)) else row or [] for row in control_files or []]
    return [(None, str(file)) for row in rows for file in row if file and file != ABSENT_CONTROL]


def shuffle_with_seed(l, seed=None):
    rng_state = random.getstate()
    random.seed(seed)
    random.shuffle(l)
    random.setstate(rng_state)


from utils.captions import (
    CAPTIONS_JSON_FILE,
    NON_MEDIA_SUFFIXES,
    caption_matches_non_latin_requirement,
    drop_tags,
    enumerate_captions,
    has_non_latin_script,
    preprocess_caption,
    read_caption_file,
    shuffle_captions,
    split_caption_lines,
    split_tag_prefix,
    validate_caption_dropout_rate,
    validate_non_latin_caption_requirement,
)
from utils.layout_captions import LAYOUT_METADATA_VERSION, LayoutCaptionRewriter, is_layout_caption
from utils import tag_balance
from utils import table_source
from utils.text_encoding import CONTROL_FILE_KEY, IS_VIDEO_KEY, encodes_text_in_loader
from utils.vae_on_the_fly import AUDIO_KEY, CONTROL_KEY, PIXELS_KEY, encodes_vae_in_loader, pixels_to_uint8, shapes_of
from utils.placement import DEFAULT_PLACEMENT, readers_of_a_node
from utils.step_timing import batch_read, phase


def size_bucket_matching_is_current(metadata_dir, suffix):
    """Whether the legacy grouped metadata in metadata_dir was grouped by the fixed size bucket
    matching: its marker records the grouped datasets' fingerprints, which follow their content,
    so a later regrouping by a checkout without the fix no longer matches it."""
    marker = metadata_dir / f'size_bucket_matching{suffix}.json'
    keys_file = metadata_dir / f'grouping_keys{suffix}.json'
    try:
        recorded = json.loads(marker.read_text()).get('grouped')
        keys = json.loads(keys_file.read_text())
        current = {bucket_suffix(key): json.loads(
            (metadata_dir / f'grouped_metadata_{bucket_suffix(key)}{suffix}' / 'state.json').read_text())['_fingerprint']
            for key in keys}
    except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return recorded == current


def bucket_suffix(key):
    if len(key) == 2:
        # AR, frames
        return f'{key[0]:.{ROUND_DECIMAL_DIGITS}f}_{key[1]}'
    elif len(key) == 3:
        # width, height, frames
        return f'{key[0]}x{key[1]}x{key[2]}'
    elif len(key) == 4:
        # AR, width, height, frames
        return f'{key[0]:.{ROUND_DECIMAL_DIGITS}f}x{key[1]}x{key[2]}x{key[3]}'
    else:
        raise RuntimeError(f'Unexpected bucket: {key}')


def legacy_copy_tag(caption_cache_suffix):
    """Ends the name of an AR bucket's per-resolution metadata copy in a legacy cache."""
    return f'_captions{caption_cache_suffix}'


def legacy_iteration_order_names(caption_cache_suffix):
    return [f'iteration_order{caption_cache_suffix}' + ('' if mode == 'all' else f'_{mode}')
            for mode in CAPTION_SAMPLING_MODES]


def dedup_and_sort(values):
    values = set(round(x, ROUND_DECIMAL_DIGITS) for x in values)
    values = list(values)
    values.sort()
    return np.array(values)


def seed_from_hash(item):
    return int(hashlib.md5(str.encode(str(item))).hexdigest(), 16) % int(1e9)


# What to do when a size bucket's sample count is not a multiple of the global batch size.
# 'drop' predates all of this and stays the default everywhere, so an existing config trains on
# exactly the samples it trained on before.
BATCH_FILL_STRATEGIES = ('drop', 'fill')
# What to do for a bucket that cannot even fill one global batch, where repeating something is
# the only way to produce a batch at all.
UNDERSIZED_BUCKET_STRATEGIES = ('drop', 'pad_masked')

# Key ConcatenatedBatchedDataset attaches to an example to carry its loss weight to _collate.
# Leading underscore because it is internal plumbing between two methods of this file and must
# never reach prepare_inputs, which would pass it on to the model as if it were a feature.
SAMPLE_WEIGHT_KEY = '_sample_weight'

BATCH_FILL_DEFAULTS = {
    'batch_fill_strategy': 'drop',
    'fill_rotate_per_epoch': True,
    'undersized_bucket': 'pad_masked',
    'min_real_fraction': 0.25,
}


def resolve_batch_fill_config(dataset_config, defaults=None, overrides=None):
    """Read and check the four batch-fill keys, raising on anything unrecognised.

    A typo in a strategy name has to fail here rather than fall back to a default: the two
    values differ by whether data is silently dropped, and a run that quietly took the other
    branch is a run whose epoch composition nobody can reconstruct afterwards.

    Three layers, lowest first. `defaults` lets eval change a default without restating the
    table -- eval wants fill_rotate_per_epoch off, because a metric that moves between epochs
    for reasons unrelated to the model is worse than one computed on a fixed tail. Then the
    dataset config, which is where the setting belongs. Then `overrides` from the training
    config, which wins: several training configs share one dataset TOML, so without a layer
    above it there is no way to turn this on for one run without turning it on for all of them.
    """
    resolved = dict(BATCH_FILL_DEFAULTS)
    if defaults:
        resolved.update(defaults)
    for key in BATCH_FILL_DEFAULTS:
        if key in dataset_config:
            resolved[key] = dataset_config[key]
    if overrides:
        resolved.update({k: v for k, v in overrides.items() if k in BATCH_FILL_DEFAULTS})

    if resolved['batch_fill_strategy'] not in BATCH_FILL_STRATEGIES:
        raise ValueError(
            f"batch_fill_strategy must be one of {list(BATCH_FILL_STRATEGIES)}, got "
            f"{resolved['batch_fill_strategy']!r}"
        )
    if resolved['undersized_bucket'] not in UNDERSIZED_BUCKET_STRATEGIES:
        raise ValueError(
            f"undersized_bucket must be one of {list(UNDERSIZED_BUCKET_STRATEGIES)}, got "
            f"{resolved['undersized_bucket']!r}"
        )
    if not isinstance(resolved['fill_rotate_per_epoch'], bool):
        raise ValueError(
            f"fill_rotate_per_epoch must be a boolean, got {resolved['fill_rotate_per_epoch']!r}"
        )
    fraction = resolved['min_real_fraction']
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError(f'min_real_fraction must be a number, got {fraction!r}')
    if not 0 <= fraction <= 1:
        raise ValueError(f'min_real_fraction must be between 0 and 1, got {fraction}')

    rotate_was_set = ('fill_rotate_per_epoch' in dataset_config
                      or 'fill_rotate_per_epoch' in (overrides or {}))
    if resolved['batch_fill_strategy'] == 'drop' and rotate_was_set:
        if is_main_process():
            logger.warning(
                'fill_rotate_per_epoch is set but batch_fill_strategy is '
                f"{resolved['batch_fill_strategy']!r}, so it has no effect. It only rotates the "
                'samples used to fill a short final batch, and nothing is filled under drop.'
            )
    return resolved


def _column_values(dataset, column):
    """list(dataset[column]): the same Python values, read as one Arrow column. Iterating the
    lazy Column that dataset[column] returns formats the rows one at a time, 20-40 times slower,
    which a dataset of millions of rows paid on every rank at every launch. A feature that needs
    decoding (an image, say), or a dataset with an output format set (numpy, torch, ...), whose
    values are not the plain Python ones, is left to the datasets library."""
    if (dataset.format['type'] is not None
            or datasets.features.features.require_decoding(dataset.features[column])):
        return list(dataset[column])
    return dataset.select_columns([column]).with_format('arrow')[:].column(0).to_pylist()


# The digests of a dataset's columns, kept next to its Arrow files (see _memoized_digest).
DIGEST_MEMO_FILE = 'diffusion_pipe_digests.json'
DIGEST_MEMO_ENTRIES = 64


def _dataset_identity(dataset):
    """What a dataset's rows are made of, cheaply: its Arrow files (path, size, modification
    time), its row selection (indices mapping), its length and its fingerprint. The fingerprint
    tells apart views the rest cannot: select() of a contiguous range slices the table without
    an indices mapping, so two ranges of one file with the same length look alike otherwise. A
    dataset whose fingerprint is random (a transform the datasets library cannot hash) misses
    every time, which only costs the computation. None for a dataset held in memory,
    unless it records with _digest_origin the file-backed dataset it was derived from and how
    (a deterministic transform, named so the name changes when the transform does)."""
    origin = getattr(dataset, '_digest_origin', None)
    if origin is not None:
        base, transform = origin
        identity = _dataset_identity(base)
        return None if identity is None else Hasher.hash([identity, transform, dataset._fingerprint, len(dataset)])
    files = sorted({entry['filename'] for entry in dataset.cache_files})
    if not files:
        return None
    stats = []
    for name in files:
        stat = os.stat(name)
        stats.append((os.path.abspath(name), stat.st_size, stat.st_mtime_ns))
    indices = None
    if dataset._indices is not None:
        indices = hashlib.blake2b(np.ascontiguousarray(dataset._indices.column(0).to_numpy()).tobytes(),
                                  digest_size=16).hexdigest()
    return Hasher.hash([stats, indices, len(dataset), dataset._fingerprint])


def _memo_path(dataset):
    """Where a dataset's digests are kept: beside its saved data files (save_to_disk's data-*),
    not an indices file the datasets library put in its own cache."""
    origin = getattr(dataset, '_digest_origin', None)
    if origin is not None:
        return _memo_path(origin[0])
    files = sorted(entry['filename'] for entry in dataset.cache_files)
    data = [name for name in files if os.path.basename(name).startswith('data-')]
    return Path((data or files)[0]).parent / DIGEST_MEMO_FILE


def _memoized_digest(dataset, what, compute):
    """compute(), a digest of the dataset's contents, remembered next to its Arrow files under
    the dataset's identity and `what`. The fingerprints and content digests of the tensor caches
    hash whole columns, a few minutes per million rows, and every rank recomputed them at every
    launch from files that had not changed. A file rewritten since has another size or
    modification time and misses; a dataset in memory, or a volume that cannot be written, just
    computes."""
    try:
        identity = _dataset_identity(dataset)
    except OSError:
        identity = None
    if identity is None:
        return compute()
    path = _memo_path(dataset)
    key = Hasher.hash([identity, what])
    try:
        memo = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(memo, dict):
            memo = {}
    except (OSError, ValueError):
        memo = {}
    if isinstance(memo.get(key), str):
        return memo[key]
    value = compute()
    memo.pop(key, None)
    memo[key] = value
    memo = dict(list(memo.items())[-DIGEST_MEMO_ENTRIES:])
    # Ranks of several nodes can share a pid and thread id; the host tells their files apart.
    temporary = path.with_name(f'{path.name}.{socket.gethostname()}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        temporary.write_text(json.dumps(memo), encoding='utf-8')
        os.replace(temporary, path)
    except OSError:
        # Read-only or full: the next launch computes it again.
        with contextlib.suppress(OSError):
            temporary.unlink()
    return value


def _layout_caption_counts(metadata_dataset):
    """(images, images with a JSON layout caption) of a bucket's metadata. Every rank asked this
    at every launch of a layout-caption model (MOSS-Image, Ideogram 4), reading every caption;
    the answer is remembered with the metadata's files (see _memoized_digest)."""
    def compute():
        images = layout = 0
        for captions in _column_values(metadata_dataset, 'caption'):
            images += 1
            layout += any(is_layout_caption(caption) for caption in captions)
        return json.dumps([images, layout])
    return tuple(json.loads(_memoized_digest(metadata_dataset, ['layout_caption_counts', 1], compute)))


def _content_digest(dataset, column, upto=None):
    """Hash of the first `upto` values of `column`, or all of them when upto is None."""
    def compute():
        values = _column_values(dataset, column)
        return Hasher.hash(values if upto is None else values[:upto])
    return _memoized_digest(dataset, ['content_digest', column, upto], compute)


def _cache_fingerprint(dataset, new_fingerprint_args, fingerprint_columns):
    new_fingerprint_args = [] if new_fingerprint_args is None else list(new_fingerprint_args)
    if fingerprint_columns is None:
        new_fingerprint_args.append(dataset._fingerprint)
    else:
        # Fingerprint only the columns this cache's contents actually depend on. The dataset's
        # own fingerprint covers every column, captions included, so anything that rewrites the
        # caption text -- a prefix, tag dropout, a different shuffle count -- moved the latent
        # fingerprint too and re-encoded the entire dataset through a VAE that had not changed.
        columns = sorted(fingerprint_columns)

        def columns_digest():
            hasher = Hasher()
            for column in columns:
                hasher.update(column)
                # A list of the values, not dataset[column]: indexing returns a lazy Column that
                # holds a reference to its parent dataset, so hashing it drags the whole dataset
                # -- captions included -- back into the digest and defeats the entire point of
                # selecting columns.
                hasher.update(_column_values(dataset, column))
            return hasher.hexdigest()
        new_fingerprint_args.append(_memoized_digest(dataset, ['fingerprint_columns', columns], columns_digest))
    return Hasher.hash(new_fingerprint_args)


def _open_cached_prefix(dataset, cache_dir, cache_file_prefix='', new_fingerprint_args=None,
                        fingerprint_columns=None, keep_on_fingerprint_change=False, identity=None,
                        content_column=None, require_identity=False):
    """What _map_and_cache(dataset, None, ...) would read, but also from a cache that is not
    complete: the rows an interrupted run wrote (a PrefixCache), none if it wrote nothing.
    Nothing is encoded, cleared or claimed."""
    new_fingerprint = _cache_fingerprint(dataset, new_fingerprint_args, fingerprint_columns)
    if cache_file_prefix:
        cache_dir = cache_dir / cache_file_prefix.strip('_')
    return open_prefix_cache(
        cache_dir, new_fingerprint, len(dataset), keep_on_fingerprint_change=keep_on_fingerprint_change,
        identity=identity, require_identity=require_identity,
        content_digest=(lambda: _content_digest(dataset, content_column)) if content_column else None)


DEFAULT_WRITE_QUEUE_MB = 512
DEFAULT_REPORT_SECONDS = 60
_write_queue_bytes = DEFAULT_WRITE_QUEUE_MB << 20


def caching_progress_settings(config):
    """(caching_write_queue_mb, caching_report_seconds) of a training config: how many MB of
    results the caching process queues for the thread that writes them before it waits for the
    disk, and how often each GPU rank prints where its time went (0: never)."""
    values = []
    for key, default, ok, needs in (
            ('caching_write_queue_mb', DEFAULT_WRITE_QUEUE_MB, lambda v: v > 0, 'greater than 0'),
            ('caching_report_seconds', DEFAULT_REPORT_SECONDS, lambda v: v >= 0, '0 or more')):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not ok(value):
            raise ValueError(f'{key} must be a number {needs}, got {value!r}')
        values.append(value)
    return tuple(values)


def _item_bytes(item):
    if torch.is_tensor(item):
        return item.numel() * item.element_size()
    if isinstance(item, dict):
        return sum(_item_bytes(value) for value in item.values())
    if isinstance(item, (list, tuple)):
        return sum(_item_bytes(value) for value in item)
    if isinstance(item, np.ndarray):
        return item.nbytes
    if isinstance(item, (bytes, bytearray)):
        return len(item)
    return 0


class _BackgroundWriter:
    """Writes the rows of a Cache on a thread of its own, in the order they were given, so the
    process that receives the encoded rows goes on receiving while the disk is written. put()
    waits while limit_bytes of rows are queued. The rows of a Cache are a prefix of its inputs:
    rows still queued when the process dies are missing from the end, which is what any
    interrupted write leaves. Nothing else may use the cache until close() or abort()."""

    def __init__(self, cache, limit_bytes=512 << 20):
        self.cache = cache
        self.limit_bytes = limit_bytes
        self.pending = deque()
        self.queued = 0
        self.closed = False
        self.error = None
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True, name='cache-writer')
        self.thread.start()

    def _run(self):
        while True:
            with self.condition:
                while not self.pending and not self.closed:
                    self.condition.wait()
                if not self.pending:
                    return
                item, size = self.pending.popleft()
            try:
                self.cache.add(item)
            except BaseException as error:
                with self.condition:
                    self.error = error
                    self.pending.clear()
                    self.queued = 0
                    self.condition.notify_all()
                return
            with self.condition:
                self.queued -= size
                self.condition.notify_all()

    def _raise_error(self):
        if self.error is not None:
            raise RuntimeError(f'Writing the cache failed: {type(self.error).__name__}: {self.error}') from self.error

    def put(self, item):
        size = max(_item_bytes(item), 1)
        with self.condition:
            while self.queued >= self.limit_bytes and self.error is None:
                self.condition.wait()
            self._raise_error()
            self.pending.append((item, size))
            self.queued += size
            self.condition.notify_all()

    def close(self):
        """Wait until every row is written. Raises what the writing failed with."""
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()
        self._raise_error()

    def abort(self):
        """Drop the rows not yet written and stop; the row being written is finished."""
        with self.condition:
            self.pending.clear()
            self.queued = 0
            self.closed = True
            self.condition.notify_all()
        self.thread.join()


def _file_ends(dataset):
    """The row counts at which each file's rows end: one row per file for latents, a file's
    captions in a row each for text embeddings. None for a dataset that has no image_spec."""
    if 'image_spec' not in dataset.column_names:
        return None
    ends = []
    previous = None
    row = 0
    for batch in dataset.select_columns(['image_spec']).iter(batch_size=100_000):
        for image_spec in batch['image_spec']:
            image_spec = tuple(image_spec)
            if row and image_spec != previous:
                ends.append(row)
            previous = image_spec
            row += 1
    if row:
        ends.append(row)
    return np.asarray(ends, dtype=np.int64)


def _files_done(file_ends, rows):
    return int(np.searchsorted(file_ends, rows, side='right'))


def _start_manager():
    """mp.Manager(), whose process ends with this one."""
    manager = SyncManager(ctx=mp.get_context())
    manager.start(data_wait.end_with_parent, (os.getpid(),))
    return manager


def _start_map_worker(queue, parent):
    """In each worker of a pool of the caching, as it starts: its number, by which the map functions tell them apart."""
    global rank
    data_wait.end_with_parent(parent)
    rank = queue.get()


# How often the results of a pool look whether its workers still live.
POOL_POLL_SECONDS = 5


def _results_of(pool, results):
    """The results of pool.imap. A worker that is killed takes its batch along: the pool starts another worker and waits for
    the lost result for ever."""
    workers = list(pool._pool)
    while True:
        try:
            result = results.next(timeout=POOL_POLL_SECONDS)
        except StopIteration:
            return
        except mp.TimeoutError:
            if dead := [worker for worker in workers if worker.exitcode is not None]:
                # Not pool.terminate(), which waits for a lock the dead worker may hold.
                pool._terminate.cancel()
                pool._worker_handler._state = 'TERMINATE'
                pool._worker_handler.join(10)
                for worker in pool._pool:
                    worker.kill()
                raise RuntimeError(
                    f'A caching worker of {socket.gethostname()} ended with exit code {dead[0].exitcode}'
                    + (': it was killed, most likely because the machine ran out of memory (dmesg says). Lower map_num_proc '
                       f'({NUM_PROC} workers now)' if dead[0].exitcode == -9 else '')) from None
            continue
        yield result


def _map_and_cache(dataset, map_fn, cache_dir, cache_file_prefix='', new_fingerprint_args=None,
                   regenerate_cache=False, caching_batch_size=1, fingerprint_columns=None,
                   keep_on_fingerprint_change=False, identity=None, content_column=None,
                   require_identity=False):
    new_fingerprint = _cache_fingerprint(dataset, new_fingerprint_args, fingerprint_columns)
    if cache_file_prefix:
        cache_dir = cache_dir / cache_file_prefix.strip('_')

    cache = Cache(cache_dir, new_fingerprint, shard_size_gb=10,
                  keep_on_fingerprint_change=keep_on_fingerprint_change, identity=identity,
                  content_digest=_content_digest(dataset, content_column) if content_column else None,
                  require_identity=require_identity, load_only=map_fn is None)

    if map_fn is None:
        # loading directly from cache without mapping
        if content_column is not None:
            recorded = cache.recorded_content_digest()
            if (len(cache) != len(dataset)
                    or (recorded is not None and recorded != _content_digest(dataset, content_column))):
                raise RuntimeError(
                    f'Cannot load {cache_dir} without an encoder: cached rows do not match '
                    f'the current {content_column}. Rebuild this cache with its map function.'
                )
        return cache

    if regenerate_cache:
        cache.clear()

    # Cache has either been cleared if fingerprint didn't match, or has some (maybe 0) existing items in it.

    # Skip existing items
    cache_size = len(cache)
    dataset_size = len(dataset)
    if cache.reused_after_fingerprint_change and cache_size != dataset_size:
        # keep_* can only preserve an old cache when every entry still lines up with the
        # current dataset. A different count proves that is not true. In particular, selecting
        # fewer rows used to leave a larger cache here and fail at the assertion below; adding
        # rows was allowed to append, but that still trusted an unverifiable old prefix. Rebuild
        # both directions and reserve incremental continuation for an interrupted cache whose
        # fingerprint has not changed.
        logger.warning(
            f'Existing cache has {cache_size} entries but the current dataset has '
            f'{dataset_size} rows after its fingerprint changed. The old cache cannot be '
            'reused safely; regenerating it.'
        )
        cache.clear()
        cache_size = len(cache)
    if content_column is not None and cache_size:
        # The entries about to be reused were computed from the caller's input as it was when
        # this cache was last completed. The count check above has already ruled out additions
        # and removals. Editing a row in place is still unsafe: the entry would be kept and
        # silently paired with the new text.
        recorded = cache.recorded_content_digest()
        if recorded is not None and recorded != _content_digest(dataset, content_column, cache_size):
            print(
                f'[CACHE] The {content_column} these {cache_size} cached entries were built '
                'from has changed, so they no longer describe this run. Rebuilding.'
            )
            cache.clear()
            cache_size = len(cache)
    assert cache_size <= dataset_size
    if cache_size == dataset_size:
        # Record the identity here too, not only after a map. A cache that is already complete
        # never reaches the write below, so without this it never acquires a manifest at all --
        # and check_identity treats a cache with no manifest as compatible. The protection
        # would therefore stay permanently inert on exactly the installs it was written for:
        # one that already has a warm cache, changes llm_path, and gets the old encoder's
        # embeddings back with no error. The contents are complete at this point, so claiming
        # them is true; write_manifest records nothing when there is nothing to record.
        cache.write_manifest()
        return cache
    file_ends = _file_ends(dataset)
    dataset = dataset.select(range(cache_size, dataset_size), keep_in_memory=True)

    pool = None
    manager = None
    if NUM_PROC == 1:
        def wrapper(example):
            return map_fn(example, 0)
    else:
        # Let each worker process know its rank.
        manager = _start_manager()
        id_queue = manager.Queue()

        for i in range(NUM_PROC):
            id_queue.put(i)
        pool = mp.Pool(NUM_PROC, _start_map_worker, (id_queue, os.getpid()))

        def wrapper(example):
            global rank
            return map_fn(example, rank)

    # Tensor slices reference the entire memory of the original tensor, and everything would be pickled and stored
    # in cache, so we do this.
    def recursive_clone_tensors(obj):
        if torch.is_tensor(obj):
            return obj.clone()
        elif isinstance(obj, dict):
            for k, v in obj.items():
                obj[k] = recursive_clone_tensors(v)
            return obj
        elif isinstance(obj, (list, tuple)):
            return [recursive_clone_tensors(x) for x in obj]
        else:
            return obj

    def unbatch_iter(batch):
        length = len(next(iter(batch.values())))
        for i in range(length):
            result = {}
            for key in batch:
                result[key] = batch[key][i]
            yield recursive_clone_tensors(result)

    completed_batches = cache_size // caching_batch_size
    total_batches = dataset_size // caching_batch_size

    batches = dataset.iter(batch_size=caching_batch_size)
    window = None
    stop = threading.Event()
    if pool:
        # The workers keep taking batches however far this process is behind writing the rows
        # they return, and the rows wait in memory: bound how many batches are out at once.
        # A table's rows are handed to a worker several batches at a time: one batch at a time spreads the rows of a
        # Parquet row group over every worker, and each decodes the whole group for its few rows.
        table_run = TABLE_RUN_BATCHES if 'image_spec' in dataset.column_names and len(dataset) and \
            table_source.is_table_file(dataset[0]['image_spec'][0]) else 1
        window = threading.Semaphore(2 * NUM_PROC * table_run)

        def limited():
            for batch in batches:
                # The pool feeds its workers from a thread of its own, which the pool's shutdown
                # joins: after a failure here nothing releases the window, so it must give up.
                while not window.acquire(timeout=0.5):
                    if stop.is_set():
                        return
                yield batch
        map_iter = _results_of(pool, pool.imap(wrapper, limited(), chunksize=table_run))
    else:
        map_iter = map(wrapper, batches)
    # Counted in files, which is what a user asks about: a file's captions are rows of their own.
    progress = tqdm(map_iter, initial=completed_batches, total=total_batches,
                    desc=cache_file_prefix.strip('_') or None)
    if file_ends is not None:
        progress.set_postfix_str(f'{_files_done(file_ends, cache_size)}/{len(file_ends)} files')
    # Where the time goes tells what limits the speed: waiting for results means the encoder (or
    # the workers feeding it) is the limit, saving means the disk is (rows are queued for a
    # thread that writes them, and this process stops only when that queue is full).
    writer = _BackgroundWriter(cache, _write_queue_bytes)
    started = time.monotonic()
    saving = 0.0
    received = cache_size
    try:
        for batch in progress:
            if window is not None:
                window.release()
            got = time.monotonic()
            for example in unbatch_iter(batch):
                writer.put(example)
                received += 1
            now = time.monotonic()
            saving += now - got
            # Rows handed to the writer count as done: it is at most a few hundred MB behind.
            files = f'{_files_done(file_ends, received)}/{len(file_ends)} files' if file_ends is not None else ''
            elapsed = max(now - started, 1e-9)
            timing = f'saving {100 * saving / elapsed:.0f}%, waiting {100 * (1 - saving / elapsed):.0f}%'
            progress.set_postfix_str(f'{files}, {timing}' if files else timing)
        writer.close()
    except BaseException:
        stop.set()
        writer.abort()
        raise

    if pool is not None:
        pool.close()
        pool.join()
        manager.shutdown()
    cache.finalize_current_shard()
    # Written only now: the manifest describes complete contents, so a run interrupted
    # part-way leaves no claim about what this cache holds.
    cache.write_manifest()
    return cache


def _save_dataset_atomically(dataset, path, replace=False):
    """save_to_disk under a temporary name, then renamed into place, so a run killed part-way
    (or a network volume that drops a write) never leaves a directory that looks complete.
    Without replace, a copy another process published first is kept."""
    path = Path(path)
    host = socket.gethostname()  # ranks of several nodes share a volume
    _remove_dead_temporaries(path, host)
    tag = f'{host}-{os.getpid()}'
    temporary = path.with_name(f'.{path.name}.partial-{tag}')
    if temporary.exists():
        shutil.rmtree(temporary)
    dataset.save_to_disk(str(temporary))
    for file in temporary.iterdir():
        if file.is_file():
            with open(file, 'rb') as handle:
                os.fsync(handle.fileno())
    fsync_dir(temporary)
    previous = None
    if replace and path.exists():
        # A directory cannot be renamed over a non-empty one. Interrupted here, the path is
        # missing and the next run builds it again.
        previous = path.with_name(f'.{path.name}.previous-{tag}')
        os.rename(path, previous)
    try:
        os.rename(temporary, path)
    except OSError:
        if not path.exists():
            raise
        shutil.rmtree(temporary)  # another process published the same contents first
    fsync_dir(path.parent)
    if previous is not None:
        # On NFS a file still open somewhere cannot be removed (it is renamed to .nfsXXXX and
        # the directory stays non-empty). What is left is removed by a later save.
        shutil.rmtree(previous, ignore_errors=True)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_dead_temporaries(path, host):
    """Remove what an interrupted _save_dataset_atomically of path on this host left behind:
    its partial copy, or the previous copy it had moved aside. Only for processes that are
    gone; another host's are left alone (their pids mean nothing here)."""
    for leftover in path.parent.glob(f'.{path.name}.*-{host}-*'):
        kind, _, pid = leftover.name[len(path.name) + 2:].rpartition('-')
        if kind not in (f'partial-{host}', f'previous-{host}') or not pid.isdigit():
            continue
        if int(pid) != os.getpid() and not _pid_alive(int(pid)):
            shutil.rmtree(leftover, ignore_errors=True)


# Flattened-caption paths this process already rebuilt for --regenerate_cache: each text
# encoder asks for the same one, and the earlier encoder's dataset still has it open.
_regenerated_paths = set()
# False in the caching rounds of the second and later text encoders on several nodes: the first
# encoder's round rebuilt every flattened caption dataset of this caching run already.
_regenerate_flattened = True


def _flattened_captions(metadata_dataset, flatten_captions, path, regenerate=False):
    """The flattened (and rewritten) captions, kept at path. Rewriting reads every layout
    caption's image header, so it is done once, not on every rank at every launch; regenerate
    (--regenerate_cache) does it again, for images replaced under the same name."""
    regenerate = regenerate and _regenerate_flattened and str(path) not in _regenerated_paths
    if path.exists() and not regenerate:
        return datasets.load_from_disk(str(path))
    flattened = metadata_dataset.map(flatten_captions, batched=True, keep_in_memory=True,
                                     remove_columns=metadata_dataset.column_names)
    _save_dataset_atomically(flattened, path, replace=regenerate)
    if regenerate:
        _regenerated_paths.add(str(path))
    return datasets.load_from_disk(str(path))


def _has_content_digest(cache_path):
    """Whether a tensor cache recorded the digest of the inputs it encoded (ReadOnlyCache reads
    the same field). An unreadable volume raises; a manifest that does not parse claims nothing."""
    manifest = Path(cache_path) / 'cache_manifest.json'
    if not manifest.exists():
        return False
    try:
        record = json.loads(manifest.read_text(encoding='utf-8'))
    except ValueError:
        return False
    return isinstance(record, dict) and bool(record.get('content_digest'))


def _cache_text_embeddings(metadata_dataset, map_fn, i, cache_dir, regenerate_cache,
                           caching_batch_size, text_encoder_key='',
                           keep_on_fingerprint_change=False, identity=None,
                           profile_sources=None, profile_lookup_dir=None, layout_rewriter=None,
                           require_identity=False, partial=False):
    """layout_rewriter (a LayoutCaptionRewriter) rewrites each layout caption for its row's
    media and size bucket before it is encoded; the metadata must then have size_bucket set.
    partial (use_cached_embeddings_only): encode nothing, read the rows that are cached."""

    def flatten_captions(example):
        result = {key: [] for key in example}
        for i, captions in enumerate(example['caption']):
            for caption in captions:
                if layout_rewriter is not None:
                    caption = layout_rewriter(caption, example['image_spec'][i], example['size_bucket'][i],
                                              example['is_video'][i])
                result['caption'].append(caption)
                for key, value in example.items():
                    if key == 'caption':
                        continue
                    result[key].append(value[i])
        return result

    if profile_sources is not None:
        # The flattened text depends on the rewrite, so its files are named after it too.
        rewrite_tag = ('' if layout_rewriter is None else
                       '_' + Hasher.hash([layout_rewriter.cache_tag, layout_rewriter.caption_prefix]))
        flattened_captions = _flattened_captions(
            metadata_dataset, flatten_captions,
            cache_dir / f'flattened_captions_{metadata_dataset._fingerprint}{rewrite_tag}',
            regenerate=regenerate_cache and map_fn is not None)
        def donors():
            result = []
            for source, path in profile_sources():
                if len(source) and isinstance(source[0]['caption'], str):
                    result.append((source, path))
                    continue
                flattened = _flattened_captions(
                    source, flatten_captions, profile_lookup_dir / f'flattened_{source._fingerprint}{rewrite_tag}')
                if layout_rewriter is not None and not _has_content_digest(path) and any(
                        is_layout_caption(c) for captions in source['caption'] for c in captions):
                    # This donor's metadata holds the caption files' text, and the code that
                    # filled it may or may not have rewritten the layout ones before encoding.
                    # Only its recorded content digest tells which, and it has none.
                    print(f'[CACHE] {path} has layout captions and no content digest; not reusing it.')
                    continue
                result.append((flattened, path))
            return result
        te_dataset = tensor_profile(
            flattened_captions, map_fn,
            cache_dir / f'text_embeddings_{i}_{Hasher.hash([identity, text_encoder_key])}',
            sorted(flattened_captions.column_names), identity, donors, _map_and_cache,
            caching_batch_size=caching_batch_size, regenerate_cache=regenerate_cache,
            encoder_key=text_encoder_key, lookup_dir=profile_lookup_dir, partial=partial)
        return IndexedTextEmbeddingDataset(
            te_dataset, flattened_captions, cache_dir / f'caption_index_{metadata_dataset._fingerprint}.sqlite')
    if layout_rewriter is None:
        flattened_captions = metadata_dataset.map(flatten_captions, batched=True, keep_in_memory=True, remove_columns=metadata_dataset.column_names)
        # Held in memory, but a pure function of the metadata's rows: its digests are remembered
        # under the metadata's files (see _memoized_digest).
        flattened_captions._digest_origin = (metadata_dataset, 'flatten_captions')
    else:
        rewrite_tag = Hasher.hash([layout_rewriter.cache_tag, layout_rewriter.caption_prefix])
        flattened_captions = _flattened_captions(
            metadata_dataset, flatten_captions,
            cache_dir / f'flattened_captions_{metadata_dataset._fingerprint}_{rewrite_tag}',
            regenerate=regenerate_cache and map_fn is not None)
    if partial:
        te_dataset = _open_cached_prefix(
            flattened_captions, cache_dir, cache_file_prefix=f'text_embeddings_{i}_',
            new_fingerprint_args=[i, text_encoder_key] if text_encoder_key else [i],
            keep_on_fingerprint_change=keep_on_fingerprint_change, identity=identity,
            require_identity=require_identity, content_column='caption')
        return IndexedTextEmbeddingDataset(te_dataset, flattened_captions)
    te_dataset = _map_and_cache(
        flattened_captions,
        map_fn,
        cache_dir,
        cache_file_prefix=f'text_embeddings_{i}_',
        keep_on_fingerprint_change=keep_on_fingerprint_change,
        identity=identity,
        require_identity=require_identity,
        # text_encoder_key identifies which text encoder produced these embeddings, and is
        # deliberately only in this fingerprint: latents are cached separately, so swapping
        # the text encoder must not invalidate them. Models that supply no key keep their
        # original fingerprint exactly, so existing caches stay valid.
        new_fingerprint_args=[i, text_encoder_key] if text_encoder_key else [i],
        regenerate_cache=regenerate_cache,
        caching_batch_size=caching_batch_size,
        # keep_text_embedding_cache tolerates a moved fingerprint, and for this cache the
        # caption text is what the fingerprint is made of. Without this the flag's only
        # reachable effect would be to reuse embeddings of captions that no longer exist.
        content_column='caption',
    )
    assert len(te_dataset) == len(flattened_captions)
    return IndexedTextEmbeddingDataset(te_dataset, flattened_captions)


CAPTION_SAMPLING_MODES = ('all', 'random_per_epoch')

# Settings that change the caption text stored in the metadata cache, with their defaults. The
# cache lives at a fixed path and is reused under --trust_cache, so without this a run that
# flips one of them reads back captions built under the old setting: raw text with its tag
# marker intact fed straight to the text encoder, or caption_prefix applied a second time.
#
# The suffix is empty when every one of them is at its default, so caches written before these
# settings existed stay valid. That is the same rule text_encoder_cache_key follows.
CAPTION_CACHE_SETTINGS = {
    'augment_at_runtime': False,
    'prefix_tag_caption': '',
    'tag_dropout_rate': 0.0,
    'multiline_captions': False,
    'enable_remove_non_latin': False,
    # Set for a model with a layout_caption_format: its JSON captions skip the tag operations
    # and keep caption_prefix for the per-bucket rewrite.
    'layout_captions': '',
    # At most this many of an image's captions are kept (and cached); unset keeps them all.
    'max_cached_captions': None,
}


# Caption settings that predate CAPTION_CACHE_SETTINGS. They change the cached caption text
# exactly as much as the ones above, but they are deliberately NOT part of the suffix: they
# already existed when the suffix was introduced, so putting them in it would move the cache
# path of every install that uses them. They are recorded alongside the cache instead, and a
# mismatch is reported rather than silently served.
LEGACY_CAPTION_SETTINGS = {
    'caption_prefix': '',
    'cache_shuffle_num': 0,
    'cache_shuffle_delimiter': ', ',
    'skip_empty_caption': True,
}


def check_max_cached_captions(value, where):
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f'{where}: max_cached_captions must be an integer >= 1, got {value!r}. '
                         'Remove it to keep every caption.')
    return value


def check_cached_only(value, key, where):
    if not isinstance(value, bool):
        raise ValueError(f'{where}: {key} must be true or false, got {value!r}.')
    return value


def limit_captions(captions, limit, seed):
    """`limit` of `captions`, picked at random with `seed` and kept in their order; all of them
    when there are no more than `limit` (or `limit` is None)."""
    if limit is None or len(captions) <= limit:
        return captions
    # The first `limit` of one seeded shuffle, so a smaller limit keeps a subset of what a larger
    # one kept: changing the limit reuses the embeddings already cached and encodes only the new ones.
    order = random.Random(seed).sample(range(len(captions)), len(captions))
    return [captions[i] for i in sorted(order[:limit])]


def caption_cache_suffix(settings):
    non_default = {k: v for k, v in settings.items() if v != CAPTION_CACHE_SETTINGS[k]}
    if not non_default:
        return ''
    digest = hashlib.md5(json.dumps(non_default, sort_keys=True, default=str).encode()).hexdigest()
    return '_' + digest[:12]


def collapse_to_one_entry_per_image(iteration_order_list):
    """Group (image_spec, latents_idx, caption, caption_number) rows by image.

    Used by caption_sampling = 'random_per_epoch'. Instead of one entry per caption, each image
    gets a single entry carrying all of its captions and their cache indices; __getitem__ draws
    one per access. An epoch becomes len(images) rather than len(images) * len(captions), and an
    image gets a different caption on each pass.

    Every caption's embedding is still cached -- selection is an index into that cache -- so
    this costs nothing extra to cache. Keeping the caption and its index together is what lets
    __getitem__ pick both with one draw, which models that read the text as well as the cached
    embedding (HiDream) depend on.
    """
    by_image = {}
    for image_spec, latents_idx, caption, caption_number in iteration_order_list:
        key = tuple(image_spec)
        if key not in by_image:
            by_image[key] = (image_spec, latents_idx, [], [])
        by_image[key][2].append(caption)
        by_image[key][3].append(caption_number)
    return list(by_image.values())


def media_files(row):
    """Every file a metadata row is made of, as (tar, table or None, member) pairs."""
    files = [tuple(row['image_spec'])]
    for file in (row.get('mask_file'), row.get('control_file'), *(row.get('control_extra_file') or ())):
        if file and file != ABSENT_CONTROL:
            files.append((None, file))
    return files


def caching_stop(broken):
    """What stops the caching run at a file it cannot decode: every row of the dataset has its row of the cache."""
    return RuntimeError(f'{broken}. Put a readable file in its place, under the same name, and start again: what is cached '
                        'already is kept. Or remove it from the dataset and start with --regenerate_cache, which caches '
                        'everything again.')


class OnTheFlyMediaDataset:
    """Stands in for a latent cache when the media is read at __getitem__ time.

    Row i is metadata row i decoded and resized now, with the same functions and the same
    output layout the caching path would have stored: {latents, mask, image_spec, caption}.
    Two users:
    - models with load_media_on_the_fly (iris), whose 'latents' are just the pixels, so caching
      them would only duplicate the dataset on disk: encode_fn turns the pixels into them here.
    - [model] cache_latents = false (encode_fn None): the sample carries the pixels, as uint8, and
      the control images and audio the VAE function takes; utils/vae_on_the_fly.py encodes them
      in the training process, where the VAE lives. random_crop / random_flip then differ per pass.
    """

    def __init__(self, metadata_dataset, media_loader, encode_fn=None, random_crop=False, random_flip=False):
        columns = ['image_spec', 'mask_file', 'size_bucket', 'caption']
        self.edit = 'control_file' in metadata_dataset.column_names
        if self.edit:
            if encode_fn is not None:
                raise NotImplementedError('Reading media on the fly does not support control/edit datasets')
            columns += [c for c in ('control_file', 'control_extra_file') if c in metadata_dataset.column_names]
        self.metadata_dataset = metadata_dataset.select_columns(columns)
        self.media_loader = media_loader
        self.encode_fn = encode_fn
        self.preprocess_control = getattr(media_loader, 'preprocess_control', None)
        self.random_crop = random_crop
        self.random_flip = random_flip
        self.epoch = 1
        self.pixels_needed = True
        # {(row, draw): [what in_threads gave for its sample, ...]} of the batch being made (read_media_ahead).
        self.ready = {}

    def set_pixels_needed(self, needed):
        """False on the pipeline stage that receives its latents and masks from the first."""
        self.pixels_needed = needed

    @property
    def reads_media(self):
        return self.pixels_needed or self.encode_fn is not None

    @property
    def augments(self):
        return self.random_crop or self.random_flip

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.metadata_dataset)

    def __getitem__(self, idx):
        return self.sample(idx, idx)

    def _has_json_caption(self, idx, row):
        """Whether one of the captions the image can be trained with is a JSON object (a layout caption with boxes, a
        palette, a region list...). A crop or a flip would change the picture without changing what the JSON says about
        it, so that image is never augmented, whatever the model: said once."""
        flags = self.__dict__.setdefault('_json_caption_flags', {})
        flag = flags.get(idx)
        if flag is None:
            captions = row['caption']
            captions = [captions] if isinstance(captions, str) else (captions or [])
            flag = flags[idx] = any(is_layout_caption(c) for c in captions)
            if flag:
                warn_ignored('random_crop / random_flip are not applied to an image that has a JSON caption (boxes, '
                             'a color palette or any other structured description): the caption would no longer '
                             'describe the cropped or mirrored picture.')
        return flag

    def _rng(self, image_spec, draw):
        # One per (image, epoch, draw): the same on every rank and after a resume, different on every pass.
        digest = hashlib.md5(repr((tuple(image_spec), self.epoch, int(draw))).encode()).digest()
        return random.Random(int.from_bytes(digest[:8], 'little'))

    def sample(self, idx, draw):
        """Metadata row idx. `draw` is which draw of the epoch it is (an image drawn twice, as with
        num_repeats or several captions, is cropped and flipped differently each time). BrokenMedia when one of its
        files cannot be decoded."""
        if self.ready.get((idx, draw)):
            sample, error = self.ready[idx, draw].pop()
            if error is not None:
                raise error
            return sample
        row = self.metadata_dataset[int(idx)]
        if not self.reads_media:
            # Nothing of this sample is read here but its caption: the latents and the mask come from another stage.
            return {PIXELS_KEY: torch.zeros(1, dtype=torch.uint8), 'mask': None,
                    'image_spec': row['image_spec'], 'caption': row['caption']}
        return read_or_find_broken(lambda: self._sample(idx, draw, row), media_files(row),
                                   getattr(self.media_loader, 'close_tars', None))

    def _sample(self, idx, draw, row):
        rng = self._rng(row['image_spec'], draw) if self.augments and not self._has_json_caption(idx, row) else None
        options = {'as_uint8': True}
        if rng is not None and self.random_crop:
            options['centering'] = (rng.random(), rng.random())
        items = self.media_loader(row['image_spec'], row['mask_file'], row['size_bucket'],
                                  **accepted(self.media_loader, **options))
        if len(items) != 1:
            raise RuntimeError(f'Expected exactly one item from {row["image_spec"]}, got {len(items)}')
        tensor, audio, mask = items[0]
        if self.encode_fn is not None:
            latents = self.encode_fn(tensor.unsqueeze(0))['latents'][0]
            return {'latents': latents, 'mask': mask, 'image_spec': row['image_spec'], 'caption': row['caption']}
        control = self._control(row, options) if self.edit else None
        flip = rng is not None and self.random_flip and rng.random() < 0.5
        out = {PIXELS_KEY: self._ship(tensor, flip), 'mask': mask if mask is None or not flip else mask.flip(-1),
               'image_spec': row['image_spec'], 'caption': row['caption']}
        if control is not None:
            out[CONTROL_KEY] = ([None if c is None else self._ship(c, flip) for c in control] if isinstance(control, list)
                                else self._ship(control, flip))
        out[AUDIO_KEY] = audio
        return out

    @staticmethod
    def _ship(tensor, flip):
        tensor = pixels_to_uint8(tensor)
        return tensor.flip(-1) if flip else tensor

    def _control(self, row, options):
        """The control image of the row as the caching run gives it to the VAE: a list of the reference
        images when the model sizes them itself, else one tensor sized as the image."""
        size_bucket = row['size_bucket']
        files = [row['control_file']] + list(row.get('control_extra_file') or [])
        if self.preprocess_control is not None:
            return sized_controls(self.media_loader, files, size_bucket, **options)
        items = self.media_loader((None, files[0]), None, size_bucket, **accepted(self.media_loader, **options))
        assert len(items) == 1
        return items[0][0]


def shuffle_in_memory(dataset, seed):
    """dataset.shuffle(seed=seed), with the same fingerprint (the caches key on it), but without
    writing an indices cache file next to the dataset. Every rank of every node shuffles every
    bucket; on a shared volume they would write that file and rename it over each other, and over
    other nodes' memory maps of it."""
    # The fingerprint depends only on the source fingerprint and the arguments: take it from a
    # one-row stand-in, which datasets shuffles in memory anyway.
    stand_in = datasets.Dataset.from_dict({'row': [0]})
    stand_in._fingerprint = dataset._fingerprint
    fingerprint = stand_in.shuffle(seed=seed)._fingerprint
    return dataset.shuffle(seed=seed, keep_in_memory=True, new_fingerprint=fingerprint)


def agree_on_kept(masks):
    """`masks` (for each bucket, which of its samples have their cached data) as every data
    parallel rank sees them: the samples all of them have. Ranks read one cache, so they
    normally agree and this costs one gather of a hash; a node whose volume lags would otherwise
    draw other samples than the rest and desynchronise the batches. Every rank calls this once,
    with all its buckets, after every rank has loaded them: a rank that failed earlier must not
    meet the others in these collectives."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return masks
    world = torch.distributed.get_world_size()
    if world == 1:
        return masks
    # None: a bucket with nothing to restrict (empty, or neither option set).
    lengths = [-1 if mask is None else len(mask) for mask in masks]
    present = [mask for mask in masks if mask is not None]
    joined = np.concatenate(present) if present else np.zeros(0, dtype=bool)
    mine = (hashlib.md5(joined.tobytes()).hexdigest(), lengths)
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, mine, group=dist.get_world_group())
    if len({digest for digest, _ in gathered}) == 1:
        return masks
    if any(other != lengths for _, other in gathered):
        # Every rank sees the same gathered list, so every rank raises here.
        raise RuntimeError('The data parallel ranks see different datasets (bucket sizes '
                           f'{[other for _, other in gathered]}): their metadata caches differ.')
    packed = [None] * world
    torch.distributed.all_gather_object(packed, np.packbits(joined), group=dist.get_world_group())
    common = np.unpackbits(np.bitwise_and.reduce(np.stack(packed), axis=0), count=len(joined)).astype(bool)
    if is_main_process():
        print(f'WARNING: the data parallel ranks see different cached data; using the {int(common.sum())} '
              f'samples all of them have ({int(joined.sum())} on this rank).')
    agreed = iter(np.split(common, np.cumsum([len(mask) for mask in present])[:-1]))
    return [None if mask is None else next(agreed) for mask in masks]


def check_pooled_tag_balance(directory_datasets):
    """The directories that count their tags together (tag_balance_scope = "all") must have the same settings."""
    pooled = [ds for ds in directory_datasets if ds.tag_balance is not None and ds.tag_balance_scope == 'all']
    for ds in pooled[1:]:
        if ds.tag_balance != pooled[0].tag_balance:
            raise ValueError(f'tag_balance_scope = "all": {pooled[0].path} and {ds.path} have different tag_balance '
                             f'settings ({pooled[0].tag_balance} and {ds.tag_balance}); directories that count their tags '
                             'together must have the same settings, delimiter and prefix_tag_caption.')
    return pooled


def load_tag_repeats(directory_datasets):
    """The tag balance of every directory that has it: each on its own tags, and the directories with
    tag_balance_scope = "all" counted together as one dataset."""
    pooled = check_pooled_tag_balance(directory_datasets)
    for ds in directory_datasets:
        if ds.tag_balance is not None and ds.tag_balance_scope == 'directory' and ds.tag_repeat_table is None:
            ds._load_tag_repeats()
    if pooled:
        pool = [(ds, ds._tag_source()) for ds in pooled]
        for ds in pooled:
            ds._load_tag_repeats(pool)


def agree_on_tag_repeats(digests):
    """Every data parallel rank must repeat the same images, or the buckets differ in length and the batches drift
    apart. `digests`: the RepeatTable.digest() of each directory (None where it is not balanced). Normally every rank
    reads one table from the cache, so this costs one gather; a rank that sees another table raises on every rank."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    world = torch.distributed.get_world_size()
    if world == 1:
        return
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, list(digests), group=dist.get_world_group())
    if any(other != gathered[0] for other in gathered):
        raise RuntimeError('The data parallel ranks computed different tag_balance repeats: they read different source '
                           'captions or a different dataset config. Check that every node reads the same dataset and '
                           'cache volume and the same dataset.toml; if they do, delete the tag_balance/ directory of the '
                           'dataset cache (next to its source_metadata) and start again.')


# The smallest unit of a dataset. Represents a single size bucket from a single folder of images
# and captions on disk. Not batched; returns individual items.
_empty_caption_rows = weakref.WeakKeyDictionary()


def _clone_tensors(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_tensors(item) for item in value)
    return value


def empty_caption_row(cache):
    """The one row of a cache of the empty caption's embeddings, which every dropped caption takes: read once per process."""
    if cache not in _empty_caption_rows:
        _empty_caption_rows[cache] = cache[0]
    return _clone_tensors(_empty_caption_rows[cache])


def finish_samples(samples):
    """The samples started with SizeBucketDataset.start_sample, their cached rows read together. Starting them draws from
    `random`, so they are started in order, one after the other; reading and finishing them does not."""
    reads = [next(sample) for sample in samples]
    rows = iter(read_rows([read for own in reads for read in own]))
    return [sample.send(list(itertools.islice(rows, len(own)))) for sample, own in zip(samples, reads)]


def read_media_ahead(samples):
    """Decode in threads what the samples [(SizeBucketDataset, idx), ...] of a batch read first. _read_media then takes it
    from OnTheFlyMediaDataset.ready, in the order of the batch, so a broken file is replaced and counted as it is without
    threads."""
    wanted = [place for bucket, idx in samples if (place := bucket.first_media(idx)) is not None]
    for (media, *place), result in decode_ahead(lambda place: place[0].sample(*place[1:]), wanted):
        media.ready.setdefault(tuple(place), []).append(result)


class SizeBucketDataset:
    def __init__(self, metadata_dataset, directory_config, size_bucket, cache_base, directory_dataset):
        # Shuffle deterministically based on size bucket, so that two resolutions of the same aspect ratio get different
        # orders, which mixes data better when training on multiple resolutions at once.
        # tuple(): seed_from_hash hashes str(), and a grouping key read back from
        # grouping_keys.json is a list. '[64, 64, 1]' and '(64, 64, 1)' give different orders,
        # so a trusted warm load would reorder the rows, move the latent fingerprint and
        # re-encode the whole bucket. A freshly grouped key is a tuple, as it always was.
        seed = seed_from_hash(tuple(size_bucket))
        # A table's rows stay in file order, so caching its latents reads the files from start to end. Its
        # training order is shuffled instead (_build_iteration_order); the latents are read by index.
        self.in_table_order = is_table_directory(directory_config)
        if not self.in_table_order:
            metadata_dataset = shuffle_in_memory(metadata_dataset, seed)
        else:
            table_source.warn_if_interleaved(str(directory_config['path']), metadata_dataset['image_spec'])
        self.metadata_dataset = metadata_dataset
        self.directory_config = directory_config
        self.size_bucket = size_bucket
        self.path = Path(self.directory_config['path'])
        self.cache_dir = cache_base / f'cache_{bucket_suffix(size_bucket)}'
        self.captions_dict = directory_dataset.captions_dict  # optional
        # Kept so the cache identity can be reached without threading it through both
        # SizeBucketDataset construction sites.
        self.directory_dataset = directory_dataset
        check_control_columns(metadata_dataset, directory_dataset)

        if len(size_bucket) == 4:
            # rename old folder name to the new one for convenience
            old_cache_dir = cache_base / f'cache_{bucket_suffix(size_bucket[1:])}'
            if old_cache_dir.exists() and not self.cache_dir.exists():
                old_cache_dir.rename(self.cache_dir)

        os.makedirs(self.cache_dir, exist_ok=True)
        self.text_embedding_datasets = []
        self.uncond_text_embeddings = []
        self.encode_text_in_loader = directory_config.get('encode_text_in_loader', False)
        self.num_repeats = self.directory_config['num_repeats']
        self.shuffle_skip = max(directory_config.get('cache_shuffle_num', 0), 1) # Should be provided in DirectoryDataset
        # Only used on the online_captions path, where the caption is chosen at __getitem__ time
        # and so can still be augmented. On the cached path the embedding is already computed,
        # so shuffling and dropout have to happen at cache time instead (shuffle_captions).
        self.caption_sampling = directory_config.get('caption_sampling', 'all')
        self.online_shuffle = directory_config.get('cache_shuffle_num', 0) > 0 or directory_config.get('shuffle_tags', False)
        self.augment_at_runtime = directory_config.get('augment_at_runtime', False)
        self.caption_prefix = directory_config.get('caption_prefix', '')
        self.online_delimiter = directory_config.get('cache_shuffle_delimiter', ', ')
        self.prefix_tag_caption = directory_config.get('prefix_tag_caption', '')
        self.tag_dropout_rate = directory_config.get('tag_dropout_rate', 0.0)
        self.enable_remove_non_latin = directory_config.get('enable_remove_non_latin', False)
        self.caption_dropout_rate = directory_config.get('caption_dropout_rate', None)
        # Rewrites JSON layout captions for this bucket (utils/layout_captions.py); None for a
        # model without a layout_caption_format.
        self.layout_rewriter = getattr(directory_dataset, 'layout_rewriter', None)
        if self.num_repeats <= 0:
            raise ValueError(f'num_repeats must be >0, was {self.num_repeats}')

    @property
    def vae_identity_required(self):
        return getattr(self.directory_dataset, 'vae_identity_required', False)

    @property
    def vae_identity(self):
        # Reached through the directory dataset so the two SizeBucketDataset construction sites
        # do not both have to grow an argument. Absent in tests that build one standalone.
        return getattr(self.directory_dataset, 'vae_identity', '')

    @property
    def text_embedding_identity(self):
        return getattr(self.directory_dataset, 'text_embedding_identity', '')

    def cache_latents(self, map_fn, regenerate_cache=False, trust_cache=False, caching_batch_size=1):
        on_the_fly_media = getattr(self.directory_dataset, 'on_the_fly_media', None)
        if on_the_fly_media is not None:
            # Nothing to cache: rows are decoded from the media file when drawn. The iteration
            # order is still built (and cached) exactly as below, indexed by the same metadata
            # rows the decoder reads, so everything downstream is unchanged.
            print(f'media read on the fly (nothing cached): {self.size_bucket}')
            self.latent_dataset = OnTheFlyMediaDataset(
                self.metadata_dataset, *on_the_fly_media, **getattr(self.directory_dataset, 'pixel_augment', {}))
            if not getattr(self.directory_dataset, 'reading_cache_status', False):
                self._build_iteration_order(regenerate_cache, trust_cache)
            return
        cached_only = getattr(self.directory_dataset, 'use_cached_latents_only', False)
        print(f'{"reading cached latents" if cached_only else "caching latents"}: {self.size_bucket}')
        # Latents depend on the image, its mask, its control image and the size bucket -- never
        # on the caption, which is only carried alongside them. Fingerprinting the caption
        # column too meant every caption setting change wiped the whole VAE cache.
        latent_columns = [c for c in self.metadata_dataset.column_names if c != 'caption']
        sizing = getattr(self.directory_dataset, 'control_sizing', None)
        if callable(sizing):
            sizing = sizing(1 + len(self.directory_dataset.control_extra_paths), self.size_bucket)
        # Control images sized by the model differ from the ones an older cache holds: only a directory with control
        # images gets this, whatever else is in the cache identity.
        sizing_args = [f'control_sizing={sizing}'] if sizing else None
        if getattr(self.directory_dataset, 'reuse_metadata_cache', False):
            self.latent_dataset = tensor_profile(
                self.metadata_dataset, None if cached_only else map_fn,
                self.cache_dir / f'latent_profile_{Hasher.hash([self.vae_identity, sizing] if sizing else self.vae_identity)}',
                sorted(latent_columns), self.vae_identity,
                (lambda: []) if sizing else (lambda: self.directory_dataset.legacy_tensor_sources(self.size_bucket, 'latents')),
                _map_and_cache, caching_batch_size=caching_batch_size,
                regenerate_cache=regenerate_cache,
                lookup_dir=self.directory_dataset.snapshot_dir / 'tensor_lookups',
                partial=cached_only)
            trust_cache = True
        elif cached_only:
            self.latent_dataset = _open_cached_prefix(
                self.metadata_dataset, self.cache_dir, cache_file_prefix='latents_',
                new_fingerprint_args=sizing_args, fingerprint_columns=latent_columns,
                keep_on_fingerprint_change=self.directory_config.get('keep_latent_cache', False),
                identity=self.vae_identity, require_identity=self.vae_identity_required,
                content_column=('image_spec' if self.directory_config.get('require_non_latin_caption') is not None
                                else None))
        else:
            self.latent_dataset = _map_and_cache(
                self.metadata_dataset, map_fn, self.cache_dir, cache_file_prefix='latents_',
                new_fingerprint_args=sizing_args,
                regenerate_cache=regenerate_cache, caching_batch_size=caching_batch_size,
                fingerprint_columns=latent_columns,
                keep_on_fingerprint_change=self.directory_config.get('keep_latent_cache', False),
                identity=self.vae_identity, require_identity=self.vae_identity_required,
                content_column=('image_spec' if self.directory_config.get('require_non_latin_caption') is not None
                                else None))
        assert len(self.latent_dataset) == len(self.metadata_dataset), (len(self.latent_dataset), len(self.metadata_dataset))
        if not getattr(self.directory_dataset, 'reading_cache_status', False):
            self._build_iteration_order(regenerate_cache, trust_cache)

    def _build_iteration_order(self, regenerate_cache, trust_cache):
        suffix = self.directory_config.get('caption_cache_suffix', '')
        if self.caption_sampling != 'all':
            suffix += '_' + self.caption_sampling
        iteration_order_cache_dir = self.cache_dir / f'iteration_order{suffix}'

        if regenerate_cache or not iteration_order_cache_dir.exists() or not trust_cache:
            print('Building iteration order')
            image_spec_to_latents_idx = {
                tuple(image_spec): i
                for i, image_spec in enumerate(_column_values(self.metadata_dataset, 'image_spec'))
            }

            equal_num_captions = True
            num_captions = None
            for example in self.metadata_dataset.select_columns(['caption']):
                n = len(example['caption'])
                if num_captions is not None and n != num_captions:
                    equal_num_captions = False
                    break
                num_captions = n

            if equal_num_captions:
                # If all images have the same number of captions, set things up so we read (mostly) sequentially off disk. The metadata was already shuffled in the beginning.
                iteration_order_by_caption_num = [[] for _ in range(num_captions)]
                seed = 0
                for example in self.metadata_dataset.select_columns(['image_spec', 'caption']):
                    image_spec = example['image_spec']
                    # Shuffle the captions WITH their original positions. The text embedding
                    # cache is indexed by position in the unshuffled metadata order
                    # (_cache_text_embeddings flattens metadata_dataset['caption'] as it
                    # stands), so shuffling the strings alone and then using the post-shuffle
                    # position as caption_number hands back the embedding of a different
                    # caption. Harmless for a model that ignores the caption string, wrong for
                    # one that reads both -- HiDream tokenizes Llama3 from the live caption
                    # while using cached CLIP and T5 embeddings.
                    numbered = list(enumerate(example['caption']))
                    shuffle_with_seed(numbered, seed)
                    seed += 1
                    latents_idx = image_spec_to_latents_idx[tuple(image_spec)]
                    for i, (caption_number, caption) in enumerate(numbered):
                        iteration_order_by_caption_num[i].append((image_spec, latents_idx, caption, caption_number))
                iteration_order_list = []
                for number, l in enumerate(iteration_order_by_caption_num):
                    if self.in_table_order:
                        # The metadata of a table is in row order, not shuffled: shuffle here.
                        shuffle_with_seed(l, seed_from_hash((tuple(self.size_bucket), 'table_order', number)))
                    iteration_order_list.extend(l)
            else:
                iteration_order_list = []
                for example in self.metadata_dataset.select_columns(['image_spec', 'caption']):
                    image_spec = example['image_spec']
                    captions = example['caption']
                    latents_idx = image_spec_to_latents_idx[tuple(image_spec)]
                    for i, caption in enumerate(captions):
                        iteration_order_list.append((image_spec, latents_idx, caption, i))
                shuffle_with_seed(iteration_order_list, 42)

            if self.caption_sampling == 'random_per_epoch':
                iteration_order_list = collapse_to_one_entry_per_image(iteration_order_list)

            iteration_order_dict = defaultdict(list)
            for image_spec, latents_idx, caption, caption_number in iteration_order_list:
                iteration_order_dict['image_spec'].append(image_spec)
                iteration_order_dict['latents_idx'].append(latents_idx)
                if self.caption_sampling == 'random_per_epoch':
                    iteration_order_dict['captions'].append(caption)
                    iteration_order_dict['caption_numbers'].append(caption_number)
                else:
                    iteration_order_dict['caption'].append(caption)
                    iteration_order_dict['caption_number'].append(caption_number)
            iteration_order = datasets.Dataset.from_dict(iteration_order_dict)
            _save_dataset_atomically(iteration_order, iteration_order_cache_dir, replace=True)
            del iteration_order

        self.iteration_order = datasets.load_from_disk(str(iteration_order_cache_dir))
        self._apply_tag_repeats()

    def _apply_tag_repeats(self):
        """Repeat the rows of the images tag_balance repeats (utils/tag_balance.py), spread over the order. The iteration
        order on disk is not touched, and neither are the caches of latents and text embeddings, which are per image."""
        table = getattr(self.directory_dataset, 'tag_repeat_table', None)
        if table is None or len(self.iteration_order) == 0:
            return
        spec = self.metadata_dataset.select_columns(['image_spec']).with_format('arrow')[:].column(0)
        per_image = table.lookup(tag_balance.image_keys(spec))
        rows = self.iteration_order.select_columns(['latents_idx']).with_format('arrow')[:].column(0).to_numpy()
        repeats = per_image[rows]
        if (repeats == 1).all():
            return
        self.iteration_order = self.iteration_order.select(tag_balance.spread_order(repeats), keep_in_memory=True)

    def cache_text_embeddings(self, map_fn, i, regenerate_cache=False, caching_batch_size=1,
                              text_encoder_key='', keep_text_embedding_cache=False,
                              identity=None, require_identity=False):
        cached_only = getattr(self.directory_dataset, 'use_cached_embeddings_only', False)
        print(f'{"reading cached text embeddings" if cached_only else "caching text embeddings"}: {self.size_bucket}')
        te_dataset = _cache_text_embeddings(
            self.metadata_dataset, None if cached_only else map_fn, i, self.cache_dir, regenerate_cache,
            caching_batch_size, text_encoder_key,
            keep_on_fingerprint_change=keep_text_embedding_cache,
            identity=identity,
            require_identity=require_identity,
            profile_sources=((lambda: self.directory_dataset.legacy_tensor_sources(
                self.size_bucket, f'text_embeddings_{i}'))
                if getattr(self.directory_dataset, 'reuse_metadata_cache', False) else None),
            profile_lookup_dir=(self.directory_dataset.snapshot_dir / 'tensor_lookups'
                                if getattr(self.directory_dataset, 'reuse_metadata_cache', False) else None),
            layout_rewriter=self.layout_rewriter,
            partial=cached_only,
        )
        self.text_embedding_datasets.append(te_dataset)

    def cached_mask(self):
        """use_cached_latents_only / use_cached_embeddings_only: which samples have their cached
        data, once both caches are loaded; None when neither option is set or the bucket is empty.
        A sample is a row of the iteration order, or with random_per_epoch and
        use_cached_embeddings_only, one caption of a row (rows flattened), so that every rank also
        agrees on which captions a row keeps. apply_cached_mask() takes the mask back."""
        latents_only = getattr(self.directory_dataset, 'use_cached_latents_only', False)
        embeddings_only = getattr(self.directory_dataset, 'use_cached_embeddings_only', False)
        order = self.iteration_order
        if not (latents_only or embeddings_only) or len(order) == 0:
            return None
        keep = np.ones(len(order), dtype=bool)
        if latents_only:
            keep &= self.latent_dataset.available_mask()[np.asarray(order['latents_idx'], dtype=np.int64)]
        if not (embeddings_only and self.text_embedding_datasets):
            return keep
        random_per_epoch = self._caption_level_mask
        numbers_column = 'caption_numbers' if random_per_epoch else 'caption_number'
        mask = []
        row = 0
        for batch in order.select_columns(['image_spec', numbers_column]).iter(batch_size=100_000):
            specs, numbers = batch['image_spec'], batch[numbers_column]
            have = keep[row:row + len(specs)]
            row += len(specs)
            if random_per_epoch:
                have = np.repeat(have, [len(own) for own in numbers])
                specs = [spec for spec, own in zip(specs, numbers) for _ in own]
                numbers = [number for own in numbers for number in own]
            for ds in self.text_embedding_datasets:
                have = have & ds.has_text_embeddings(specs, numbers)
            mask.append(have)
        return np.concatenate(mask)

    @property
    def _caption_level_mask(self):
        return (self.caption_sampling == 'random_per_epoch' and bool(self.text_embedding_datasets)
                and getattr(self.directory_dataset, 'use_cached_embeddings_only', False))

    def apply_cached_mask(self, mask):
        """Keep the samples `mask` (cached_mask(), agreed across ranks) keeps. The iteration order
        on disk is left as it is (it is the complete one); the rows without data are dropped from
        this run's copy. Returns (kept, total) rows."""
        order = self.iteration_order
        total = len(order)
        if mask is None:
            return total, total
        if not self._caption_level_mask:
            kept_rows = np.flatnonzero(mask)
            self.iteration_order = order.select(kept_rows.tolist())
            return len(kept_rows), total
        columns = defaultdict(list)
        start = 0
        # In batches: a row read at a time costs about a millisecond each.
        for batch in order.select_columns(['image_spec', 'latents_idx', 'captions', 'caption_numbers']).iter(
                batch_size=100_000):
            for spec, latents_idx, captions, numbers in zip(
                    batch['image_spec'], batch['latents_idx'], batch['captions'], batch['caption_numbers']):
                chosen = np.flatnonzero(mask[start:start + len(captions)]).tolist()
                start += len(captions)
                if not chosen:
                    continue
                columns['image_spec'].append(spec)
                columns['latents_idx'].append(latents_idx)
                columns['captions'].append([captions[j] for j in chosen])
                columns['caption_numbers'].append([numbers[j] for j in chosen])
        assert start == len(mask), (start, len(mask))
        self.iteration_order = datasets.Dataset.from_dict(dict(columns)) if columns else order.select([])
        return len(self.iteration_order), total

    def _rewrite_layout(self, caption, image_spec):
        """A layout caption as this bucket trains it, for the paths that tokenize the caption
        string at __getitem__ time (the cached path rewrites before encoding)."""
        if self.layout_rewriter is None or not caption:
            return caption
        # (w, h, frames), also for an AR bucket's (ar, w, h, frames) naming key.
        size_bucket = tuple(self.size_bucket)[-3:]
        return self.layout_rewriter(caption, tuple(image_spec), size_bucket, size_bucket[-1] > 1)

    def add_text_embedding_dataset(self, te_dataset):
        self.text_embedding_datasets.append(te_dataset)

    @property
    def _augment_at_runtime(self):
        """Whether __getitem__ should shuffle and drop tags itself.

        Set by DirectoryDataset when the model caches no text embeddings: the caption string is
        then what gets tokenized every step, so a fresh draw per access costs nothing and beats
        the fixed variants baked in at cache time. In that case the metadata holds the captions
        raw -- marker intact -- so tag lists can still be told from prose here.

        A model that caches, or caches only some of its encoders as HiDream does, must never
        have its text re-augmented behind a frozen embedding, which is exactly what the
        text_embedding_datasets check below prevents.
        """
        return self.augment_at_runtime and not self.text_embedding_datasets

    @property
    def augments_pixels(self):
        latent_dataset = getattr(self, 'latent_dataset', None)
        return isinstance(latent_dataset, OnTheFlyMediaDataset) and latent_dataset.augments

    def set_pixels_needed(self, needed):
        latent_dataset = getattr(self, 'latent_dataset', None)
        if isinstance(latent_dataset, OnTheFlyMediaDataset):
            latent_dataset.set_pixels_needed(needed)

    def set_pixel_epoch(self, epoch):
        latent_dataset = getattr(self, 'latent_dataset', None)
        if isinstance(latent_dataset, OnTheFlyMediaDataset):
            latent_dataset.set_epoch(epoch)

    def first_media(self, idx):
        """(OnTheFlyMediaDataset, row, draw) of the picture sample idx reads first, or None when there is nothing to decode
        beside the others of its batch: a cached sample, a stage that needs no pixels, or a video, of which one at a time is
        in memory as floats."""
        media = self.latent_dataset
        if not isinstance(media, OnTheFlyMediaDataset) or not media.reads_media or self.size_bucket[-1] != 1 \
                or not accepted(media.media_loader, centering=None):
            return None
        row = self.iteration_order[idx % len(self.iteration_order)]['latents_idx']
        return None if row in self.__dict__.get('_broken_rows', ()) else (media, row, idx)

    def _read_media(self, idx, draw):
        """The iteration-order entry at idx and its media, decoded now. An entry with a file that cannot be decoded gives
        its place to the next one. The last stage of a pipeline may not know (it decodes nothing), and need not: the
        latents, the text and the mask all come from the first stage's sample."""
        known = self.__dict__.setdefault('_broken_rows', {})
        found = 0
        for step in range(len(self.iteration_order)):
            entry = self.iteration_order[(idx + step) % len(self.iteration_order)]
            row = entry['latents_idx']
            if row in known:
                continue
            try:
                return entry, self.latent_dataset.sample(row, draw)
            except BrokenMedia as broken:
                known[row] = str(broken)
                found += 1
                print(f'WARNING: {broken}. It cannot be decoded, so another sample takes its place. Replace or remove the '
                      'file.', flush=True)
                if found == MAX_BROKEN_IN_A_ROW:
                    raise RuntimeError(f'{found} samples in a row have a file that cannot be decoded, the last one '
                                       f'{broken}. Is the directory still there?') from None
        raise RuntimeError(f'{self.path}: no sample of the size bucket {self.size_bucket} can be decoded'
                           + (f', the last one tried was {list(known.values())[-1]}' if known else ''))

    # An [rl] or [turbo] run (utils/row_loader.py) takes no dropped captions, and every row with its empty caption and references.
    for_rl = False

    @property
    def has_references(self):
        return 'control_file' in self.metadata_dataset.column_names

    def __getitem__(self, idx):
        return finish_samples([self.start_sample(idx)])[0]

    def start_sample(self, idx):
        """Sample idx in two steps, so that the cached rows of a whole batch are read together: a generator that makes the
        sample's random draws, yields the rows it needs as [(cache, index), ...], is sent these rows, and yields the sample."""
        draw = idx
        idx = idx % len(self.iteration_order)

        ret = None
        if isinstance(self.latent_dataset, OnTheFlyMediaDataset):
            entry, ret = self._read_media(idx, draw)
        else:
            entry = self.iteration_order[idx]

        if self.caption_sampling == 'random_per_epoch':
            # Every caption of this image is cached; pick which one this pass uses. The same
            # index selects both the text and the cached embedding, so the two never disagree
            # -- which matters for models like HiDream that read both.
            pick = random.randrange(len(entry['captions']))
            caption_number = entry['caption_numbers'][pick]
            entry_caption = entry['captions'][pick]
        else:
            caption_number = entry['caption_number']
            entry_caption = entry['caption']

        # A directory override (including explicit zero) wins over the dataset setting. Only
        # an absent setting falls back to the legacy training-wide probability; never draw twice.
        dropout_rate = UNCOND_FRACTION if self.caption_dropout_rate is None else self.caption_dropout_rate
        if self.for_rl:
            dropout_rate = 0
        use_uncond = dropout_rate > 0 and random.random() < dropout_rate
        if use_uncond:
            caption = ''
        else:
            if self.captions_dict and not self.text_embedding_datasets:
                # A cached encoder fixes the text as well as its embedding. Reading an edited
                # live caption here would desynchronise hybrid models such as HiDream, and a
                # cache-shuffled caption index need not even exist in the raw caption list.
                tar_file, image_file = entry['image_spec']
                # Match how DirectoryDataset keys captions.json: a tar member by its full path
                # inside the archive, a plain file by basename. Using the full on-disk path for
                # both made every lookup miss on an ordinary image directory, so every caption
                # became ''.
                # os.path.basename, not a split on '/': a tar member always uses forward
                # slashes, but an on-disk path uses the platform separator, and splitting a
                # Windows path on '/' returns the whole path and misses every lookup.
                key = image_file if tar_file is not None else os.path.basename(image_file)
                if key in self.captions_dict:
                    # Metadata contains shuffle_skip variants per original caption, including
                    # on-the-fly variants. The dictionary is still the unexpanded source list.
                    raw_caption_number = caption_number // self.shuffle_skip
                    caption = self.captions_dict[key][raw_caption_number]
                    if self._augment_at_runtime:
                        caption = preprocess_caption(
                            caption,
                            delimiter=self.online_delimiter,
                            caption_prefix=self.caption_prefix,
                            prefix_tag_caption=self.prefix_tag_caption,
                            shuffle=self.online_shuffle,
                            tag_dropout_rate=self.tag_dropout_rate,
                            enable_remove_non_latin=self.enable_remove_non_latin,
                            layout_captions=self.layout_rewriter is not None,
                        )
                    else:
                        # Metadata already applied the deterministic parts, but the online
                        # dictionary holds raw captions. Strip/filter/prefix them once here.
                        caption = preprocess_caption(
                            caption,
                            caption_prefix=self.caption_prefix,
                            prefix_tag_caption=self.prefix_tag_caption,
                            enable_remove_non_latin=self.enable_remove_non_latin,
                            layout_captions=self.layout_rewriter is not None,
                        )
                    caption = self._rewrite_layout(caption, entry['image_spec'])
                else:
                    print(f'WARNING: image {key} did not have entry in captions_dict. Using empty caption.')
                    caption = ''
            elif self.text_embedding_datasets and self.layout_rewriter is not None:
                # The text the cached embeddings were encoded from: a layout caption rewritten
                # for this bucket, so a model that reads the caption too sees the same boxes.
                caption = self.text_embedding_datasets[0].get_caption(tuple(entry['image_spec']), caption_number)
            else:
                caption = entry_caption
                if self._augment_at_runtime:
                    # Nothing was cached, so this string is what the model tokenizes, every
                    # step. Augmenting per sample is free here and better than the fixed
                    # variants baked in at cache time. Models that do cache are excluded:
                    # re-augmenting text whose embedding is frozen would make the two disagree.
                    caption = preprocess_caption(
                        caption,
                        delimiter=self.online_delimiter,
                        caption_prefix=self.caption_prefix,
                        prefix_tag_caption=self.prefix_tag_caption,
                        shuffle=self.online_shuffle,
                        tag_dropout_rate=self.tag_dropout_rate,
                        enable_remove_non_latin=self.enable_remove_non_latin,
                        layout_captions=self.layout_rewriter is not None,
                    )
                if not self.text_embedding_datasets:
                    # Tokenized from this string: rewrite a layout caption for this bucket.
                    caption = self._rewrite_layout(caption, entry['image_spec'])

        # A model whose dropped caption keeps its reference images (MOSS-Image): the row holds its own empty caption's
        # embeddings, empty_<key> next to <key>.
        keeps_references = getattr(self.directory_dataset, 'keeps_references_on_caption_dropout', False)
        reads = [] if ret is not None else [(self.latent_dataset, entry['latents_idx'])]
        if keeps_references or not use_uncond:
            reads += [ds.place(tuple(entry['image_spec']), caption_number) for ds in self.text_embedding_datasets]
        rows = iter((yield reads))
        if ret is None:
            ret = next(rows)
        null = {}
        for _, uncond_ds in zip(self.text_embedding_datasets, self.uncond_text_embeddings):
            emb_dict = empty_caption_row(uncond_ds) if use_uncond and not keeps_references else next(rows)
            if keeps_references:
                empty = {key.removeprefix('empty_'): value for key, value in emb_dict.items() if key.startswith('empty_')}
                if (use_uncond or self.for_rl) and not empty:
                    raise RuntimeError(f"{self.path}: a caption is dropped and the cached text embeddings have none for the "
                                       'empty caption with its reference images. Run once with --regenerate_cache.')
                emb_dict = {key: empty.get(key, value) if use_uncond else value
                            for key, value in emb_dict.items() if not key.startswith('empty_')}
                null.update(empty)
            elif self.for_rl:
                null.update(empty_caption_row(uncond_ds))
            ret.update(emb_dict)
        ret['caption'] = caption
        if self.for_rl:
            from utils.row_loader import FILES_KEY, NAME_KEY, NULL_KEY
            row = self.metadata_dataset[int(entry['latents_idx'])]
            files = text_encoder_control_files(row)
            ret[FILES_KEY] = [str(file) for file in (files if isinstance(files, list) else [files]) if file]
            ret[NULL_KEY] = null or None
            ret[NAME_KEY] = '/'.join(str(part) for part in row['image_spec'] if part)
        if self.encode_text_in_loader:
            if use_uncond and not keeps_references:
                # As caching encodes the empty caption: not a video, no control image.
                ret[IS_VIDEO_KEY], ret[CONTROL_FILE_KEY] = False, None
            else:
                # What caching passes to the text encoder with this row's caption. The latents
                # are cached row for row with the metadata.
                row = self.metadata_dataset[int(entry['latents_idx'])]
                assert tuple(row['image_spec']) == tuple(entry['image_spec']), (row['image_spec'], entry['image_spec'])
                ret[IS_VIDEO_KEY], ret[CONTROL_FILE_KEY] = row['is_video'], text_encoder_control_files(row)
        yield ret

    def __len__(self):
        return int(len(self.iteration_order) * self.num_repeats)


# Logical concatenation of multiple SizeBucketDataset, for the same size bucket. It returns items
# as batches.
class ConcatenatedBatchedDataset:
    def __init__(self, datasets):
        self.datasets = datasets
        self.post_init_called = False
        self.batch_fill = dict(BATCH_FILL_DEFAULTS)
        self.fill_report = None

    def post_init(self, global_batch_size: dict, global_batch_size_image: dict, data_parallel_rank: int, data_parallel_world_size: int, batch_fill=None):
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_world_size = data_parallel_world_size
        if batch_fill is not None:
            self.batch_fill = batch_fill
        iteration_order = []
        size_bucket = self.datasets[0].size_bucket
        for i, ds in enumerate(self.datasets):
            assert ds.size_bucket == size_bucket
            iteration_order.extend([i]*len(ds))
        shuffle_with_seed(iteration_order, 0)
        cumulative_sums = [0] * len(self.datasets)
        for k, dataset_idx in enumerate(iteration_order):
            iteration_order[k] = (dataset_idx, cumulative_sums[dataset_idx])
            cumulative_sums[dataset_idx] += 1
        self.iteration_order = np.array(iteration_order)

        # size_bucket could be [ar, w, h, frame] or [w, h, frames]
        global_batch_size_dict = global_batch_size_image if size_bucket[-1] == 1 else global_batch_size
        if None in global_batch_size_dict:
            # single value
            self.global_batch_size = global_batch_size_dict[None]
        else:
            # per image size batch size
            bucket_size = math.sqrt(size_bucket[-2] * size_bucket[-3])
            min_diff = float('inf')
            for size, bs in global_batch_size_dict.items():
                diff = abs(size - bucket_size)
                if diff < min_diff:
                    min_diff = diff
                    self.global_batch_size = bs

        assert self.global_batch_size % self.data_parallel_world_size == 0
        # size_bucket is [w, h, frames] or [ar, w, h, frames]. Only used to name the bucket in
        # log lines and to shape a synthesised mask, never to compute a batch.
        self.size_bucket = size_bucket
        # (height, width) in pixels, matching what PreprocessMediaFile returns for a real mask.
        # Only ever the fallback in _collate -- a real mask in the batch supplies the shape --
        # and only the value matters downstream, since every model interpolates the mask to the
        # latent size before using it.
        self.mask_shape = (int(size_bucket[-2]), int(size_bucket[-3]))
        if self.batch_fill['batch_fill_strategy'] == 'fill':
            self._fill_to_multiple_of(self.global_batch_size)
        else:
            self._make_divisible_by(self.global_batch_size)
            self.sample_weights = np.ones(len(self.iteration_order), dtype=np.float32)
        self.batch_size = self.global_batch_size // self.data_parallel_world_size
        self.post_init_called = True

    @property
    def has_references(self):
        return getattr(self.datasets[0], 'has_references', False)

    def __len__(self):
        assert self.post_init_called
        return len(self.iteration_order) // self.global_batch_size

    def __getitem__(self, idx):
        assert self.post_init_called
        block_start = idx * self.global_batch_size
        start_idx = block_start + self.data_parallel_rank * self.batch_size
        end_idx = start_idx + self.batch_size
        samples = [(self.datasets[i], j) for i, j in self.iteration_order[start_idx:end_idx].tolist()]
        read_media_ahead(samples)
        try:
            examples = finish_samples([bucket.start_sample(j) for bucket, j in samples])
        finally:
            for bucket, _ in samples:
                if isinstance(bucket.latent_dataset, OnTheFlyMediaDataset):
                    bucket.latent_dataset.ready.clear()
        scale = self._batch_weight_scale(block_start)
        if scale is not None:
            for k, example in enumerate(examples):
                example[SAMPLE_WEIGHT_KEY] = scale * float(self.sample_weights[start_idx + k])
        return examples

    def _batch_weight_scale(self, block_start):
        """Loss weight for the real samples of the global batch starting at block_start.

        Computed over the WHOLE global batch, never over this rank's slice or one micro batch.
        loss.mean() divides by the element count including the zeroed padding, so the real
        samples have to be scaled back up by G/G_real to make the step behave like a smaller
        batch at the same learning rate. Deepspeed averages the micro batch losses and the data
        parallel ranks average their gradients, so one constant shared by every micro batch and
        every rank is what makes the arithmetic come out right no matter how unevenly the
        padding happens to be distributed. A per-micro-batch ratio would not.

        Returns None when every sample in the batch is real, which is every batch under 'drop'
        and every batch of a bucket that had enough data. That is deliberate: nothing is
        attached to the examples, so _collate stays on exactly the path it had before batch
        fill existed, mask = None included.
        """
        block = self.sample_weights[block_start : block_start + self.global_batch_size]
        num_real = int(np.count_nonzero(block))
        if num_real == len(block):
            return None
        if num_real == 0:
            # Never reached: a bucket with no real sample in a batch is dropped in
            # _fill_to_multiple_of. Guarded anyway, because the alternative is a division by
            # zero that surfaces as a NaN loss thousands of steps later.
            raise RuntimeError(f'size bucket {self.size_bucket} produced a global batch with no real sample')
        return len(block) / num_real

    def _make_divisible_by(self, n):
        new_length = (len(self.iteration_order) // n) * n
        self.iteration_order = self.iteration_order[:new_length]
        if new_length == 0 and is_main_process():
            logger.warning(f"size bucket {self.datasets[0].size_bucket} is being completely dropped because it doesn't have enough images")

    def _cache_row_identity(self):
        """Read each sub-dataset's latents_idx column once, for the duplicate check below.

        iteration_order is a datasets.Dataset backed by Arrow, and the fill has to ask "which
        image is this?" for potentially every entry of the bucket. Reading the column per entry
        is a million Arrow lookups on a real dataset and turns startup into minutes; reading it
        once is a list.

        list(), not the Column object, for the reason _content_digest spells out: indexing a
        datasets.Dataset hands back a lazy view holding a reference to its parent.
        """
        self._latents_idx = []
        self._caption_ids = []
        self._num_rows = []
        for ds in self.datasets:
            self._latents_idx.append(list(ds.iteration_order['latents_idx']))
            numbers = 'caption_numbers' if 'caption_numbers' in ds.iteration_order.column_names else 'caption_number'
            self._caption_ids.append([tuple(n) if isinstance(n, list) else n for n in ds.iteration_order[numbers]])
            self._num_rows.append(len(ds.iteration_order))

    def _row_id(self, entry):
        """(sub-dataset, latents_idx, caption number(s)) -- one (image, caption) pair of one SizeBucketDataset.

        j indexes SizeBucketDataset, whose __len__ is len(iteration_order) * num_repeats and
        whose __getitem__ takes idx % len(iteration_order). So the num_repeats copies of a row
        all collapse to the same row here, which is what makes a copy count as a repeat rather
        than as a new sample. The copies tag_balance adds are rows of their own, with the same
        image and caption numbers, so they are the same pair here.
        """
        dataset_idx = int(entry[0])
        row = int(entry[1]) % self._num_rows[dataset_idx]
        return (dataset_idx, self._latents_idx[dataset_idx][row], self._caption_ids[dataset_idx][row])

    def _image_id(self, entry):
        """(sub-dataset, latents_idx) -- one image.

        The sub-dataset index is not optional: several [[directory]] entries land in the same
        size bucket and latents_idx is local to each one, so image 0 of two directories would
        otherwise look like the same image.
        """
        dataset_idx, latents_idx, _ = self._row_id(entry)
        return (dataset_idx, latents_idx)

    def _fill_to_multiple_of(self, n):
        """Extend iteration_order so it is a multiple of n, instead of truncating to one.

        Only the tail is touched. The first N entries stay exactly what 'drop' would have
        produced, which is what keeps the change to the training order bounded and keeps the
        static part reproducible across epochs; the price is that a duplicate image already
        present inside the static part is left there, exactly as it is today. See
        docs/note/batch-fill-strategies.md.
        """
        self._static_iteration_order = self.iteration_order
        self._cache_row_identity()
        n_static = len(self.iteration_order)
        remainder = n_static % n

        if n_static == 0 or (n_static < n and self.batch_fill['undersized_bucket'] == 'drop'):
            self._dropped = True
            self._make_divisible_by(n)
            self.sample_weights = np.ones(len(self.iteration_order), dtype=np.float32)
            return

        self._dropped = False
        if remainder == 0:
            # Already a whole number of batches. Filling is a no-op, and saying so keeps the
            # startup report honest rather than reporting a fill of zero samples.
            self.sample_weights = np.ones(n_static, dtype=np.float32)
            self.fill_report = self._make_fill_report(n_static, 0, 0)
            return

        self._fill_tail(epoch=0)

    def _fill_tail(self, epoch):
        """Choose the entries that pad the final batch, for this epoch.

        Rebuilt from the static order every time rather than mutated in place, so calling this
        for epoch k gives the same answer whenever it is called. That is what resume needs:
        the order has to be a function of (seed, epoch), never of how many times anything has
        been drawn.
        """
        n = self.global_batch_size
        order = self._static_iteration_order
        n_static = len(order)
        remainder = n_static % n
        num_missing = n - remainder
        tail_start = n_static - remainder

        forbidden_images = set()
        used_rows = set()
        for k in range(tail_start, n_static):
            forbidden_images.add(self._image_id(order[k]))
            used_rows.add(self._row_id(order[k]))

        candidates = list(range(n_static))
        shuffle_with_seed(candidates, seed_from_hash((tuple(self.size_bucket), 'fill', epoch)))

        chosen = []
        weights = []
        # Tier 1: an image not already in this batch. A genuinely new sample.
        for k in candidates:
            if len(chosen) == num_missing:
                break
            image_id = self._image_id(order[k])
            if image_id in forbidden_images:
                continue
            chosen.append(k)
            weights.append(1.0)
            forbidden_images.add(image_id)
            used_rows.add(self._row_id(order[k]))
        # Tier 2: the same image under a different caption. Still a new (image, caption) pair,
        # so it is real compute and is not masked. Note this tier is empty by construction when
        # caption_sampling is 'random_per_epoch', because that collapses every image to one
        # row: a copy of that row would pick its caption at random at access time and there is
        # nothing guaranteeing a different one, so it belongs in tier 3, not here.
        if len(chosen) < num_missing:
            for k in candidates:
                if len(chosen) == num_missing:
                    break
                row_id = self._row_id(order[k])
                if row_id in used_rows:
                    continue
                chosen.append(k)
                weights.append(1.0)
                used_rows.add(row_id)

        num_real = remainder + len(chosen)
        # Tier 3: nothing left but an exact repeat. Masked to zero, so it costs GPU time and
        # teaches the model nothing -- which is why min_real_fraction exists to refuse a batch
        # that is mostly this.
        if len(chosen) < num_missing:
            fraction = num_real / n
            if fraction < self.batch_fill['min_real_fraction']:
                if is_main_process():
                    logger.warning(
                        f'size bucket {self.size_bucket} is being dropped: it can supply only '
                        f'{num_real} real samples for a global batch of {n} '
                        f'({fraction:.3f} < min_real_fraction {self.batch_fill["min_real_fraction"]}), '
                        f'so {n - num_real} of every batch would be masked-out padding.\n'
                        '  To keep it: lower micro_batch_size_per_gpu or '
                        'gradient_accumulation_steps, raise num_repeats, lower num_ar_buckets so '
                        'this bucket merges with a neighbour, or lower min_real_fraction.'
                    )
                self._dropped = True
                self.iteration_order = self._static_iteration_order[:0]
                self.sample_weights = np.ones(0, dtype=np.float32)
                return
            k = 0
            while len(chosen) < num_missing:
                chosen.append(candidates[k % n_static])
                weights.append(0.0)
                k += 1

        self.iteration_order = np.concatenate([order, order[chosen]])
        self.sample_weights = np.concatenate(
            [np.ones(n_static, dtype=np.float32), np.array(weights, dtype=np.float32)]
        )
        self.fill_report = self._make_fill_report(n_static, len(chosen), weights.count(0.0))

    def _make_fill_report(self, n_static, num_added, num_masked):
        n = self.global_batch_size
        return {
            'size_bucket': tuple(self.size_bucket),
            'num_samples': n_static,
            'global_batch_size': n,
            'batches_before': n_static // n,
            'batches_after': (n_static + num_added) // n,
            'num_added': num_added,
            'num_masked': num_masked,
        }

    def set_epoch(self, epoch):
        """Rotate which samples pad the final batch.

        Without this, the same `num_missing` images are seen twice in every epoch forever. On a
        large bucket that is a rounding error; on a small one it is not -- 100 samples at a
        global batch of 64 pads 28 of them, so 28% of the data is systematically oversampled.
        Only the padding moves: the static part stays put, so the change to the training order
        stays bounded by the size of the tail.
        """
        for ds in self.datasets:
            if hasattr(ds, 'set_pixel_epoch'):
                ds.set_pixel_epoch(epoch)
        if not self.post_init_called or self._is_static():
            return
        before = len(self.iteration_order)
        self._fill_tail(epoch)
        # The count of tier-1 and tier-2 candidates depends on which images and rows exist, not
        # on the order they are visited in, so the length cannot move between epochs. Asserted
        # because Dataset.post_init built its own iteration order from this length and would
        # silently index off the end if it ever did.
        assert len(self.iteration_order) == before, (len(self.iteration_order), before)

    def set_pixels_needed(self, needed):
        for ds in self.datasets:
            if hasattr(ds, 'set_pixels_needed'):
                ds.set_pixels_needed(needed)

    @property
    def augments_pixels(self):
        return any(getattr(ds, 'augments_pixels', False) for ds in self.datasets)

    def _is_static(self):
        return (
            self.batch_fill['batch_fill_strategy'] != 'fill'
            or not self.batch_fill['fill_rotate_per_epoch']
            or getattr(self, '_dropped', False)
            or self.fill_report is None
            or self.fill_report['num_added'] == 0
        )


class ARBucketDataset:
    def __init__(self, ar_frames, resolutions, metadata_dataset, directory_config, cache_base, round_to_multiple, directory_dataset):
        self.ar_frames = ar_frames
        self.resolutions = resolutions
        self.metadata_dataset = metadata_dataset
        self.directory_config = directory_config
        self.size_buckets = []
        self.path = Path(directory_config['path'])
        self.cache_base = cache_base
        self.cache_dir = cache_base / f'ar_frames_{bucket_suffix(self.ar_frames)}'
        self.round_to_multiple = round_to_multiple
        self.directory_dataset = directory_dataset
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_size_bucket_datasets(self):
        return self.size_buckets

    def cache_latents(self, map_fn, regenerate_cache=False, trust_cache=False, caching_batch_size=1):
        print(f'caching latents: {self.ar_frames}')

        for res in self.resolutions:
            area = res**2
            w = math.sqrt(area * self.ar_frames[0])
            h = area / w
            w = round_to_nearest_multiple(w, self.round_to_multiple)
            h = round_to_nearest_multiple(h, self.round_to_multiple)
            size_bucket = (w, h, self.ar_frames[1])
            # to make sure the directory has a unique name
            naming_size_bucket = (self.ar_frames[0],) + size_bucket
            mapped_path = self.cache_dir / f'metadata/metadata_{bucket_suffix(naming_size_bucket)}.arrow'
            if not getattr(self.directory_dataset, 'reuse_metadata_cache', False):
                # Per caption profile: the copy carries the captions, and the profiles of a legacy
                # directory share its cache directory. The name all profiles once shared may hold
                # another profile's captions.
                mapped_path.unlink(missing_ok=True)
                mapped_path = mapped_path.with_name(
                    f'{mapped_path.stem}{legacy_copy_tag(self.directory_config.get("caption_cache_suffix", ""))}.arrow')
            if (getattr(self.directory_dataset, 'reuse_metadata_cache', False)
                    and mapped_path.exists() and not regenerate_cache):
                metadata_with_size_bucket = datasets.Dataset.from_file(str(mapped_path))
            else:
                metadata_with_size_bucket = self.metadata_dataset.map(
                    lambda example: {'size_bucket': size_bucket},
                    cache_file_name=str(mapped_path),
                    load_from_cache_file=(not regenerate_cache and trust_cache),
                    desc='Adding size bucket')
            if getattr(self.directory_dataset, 'reuse_metadata_cache', False):
                metadata_with_size_bucket = datasets.Dataset.from_file(str(mapped_path))
            self.size_buckets.append(
                SizeBucketDataset(metadata_with_size_bucket, self.directory_config, naming_size_bucket, self.cache_base, self.directory_dataset)
            )

        for ds in self.size_buckets:
            ds.cache_latents(map_fn, regenerate_cache=regenerate_cache, trust_cache=trust_cache, caching_batch_size=caching_batch_size)

    def cache_text_embeddings(self, map_fn, i, regenerate_cache=False, caching_batch_size=1,
                              text_encoder_key='', keep_text_embedding_cache=False,
                              identity=None, require_identity=False):
        if (getattr(self.directory_dataset, 'layout_rewriter', None) is not None
                and _layout_caption_counts(self.metadata_dataset)[1]):
            # A layout caption is a different text at each resolution (its boxes follow the
            # crop), so each size bucket of this aspect ratio caches its own embeddings.
            for size_bucket_dataset in self.size_buckets:
                size_bucket_dataset.cache_text_embeddings(
                    map_fn, i, regenerate_cache=regenerate_cache, caching_batch_size=caching_batch_size,
                    text_encoder_key=text_encoder_key, keep_text_embedding_cache=keep_text_embedding_cache,
                    identity=identity, require_identity=require_identity)
            return
        cached_only = getattr(self.directory_dataset, 'use_cached_embeddings_only', False)
        print(f'{"reading cached text embeddings" if cached_only else "caching text embeddings"}: {self.ar_frames}')
        te_dataset = _cache_text_embeddings(
            self.metadata_dataset, None if cached_only else map_fn, i, self.cache_dir, regenerate_cache,
            caching_batch_size, text_encoder_key,
            keep_on_fingerprint_change=keep_text_embedding_cache,
            identity=identity,
            require_identity=require_identity,
            profile_sources=((lambda: self.directory_dataset.legacy_tensor_sources(
                self.ar_frames, f'text_embeddings_{i}'))
                if getattr(self.directory_dataset, 'reuse_metadata_cache', False) else None),
            profile_lookup_dir=(self.directory_dataset.snapshot_dir / 'tensor_lookups'
                                if getattr(self.directory_dataset, 'reuse_metadata_cache', False) else None),
            partial=cached_only,
        )
        for size_bucket_dataset in self.size_buckets:
            size_bucket_dataset.add_text_embedding_dataset(te_dataset)


# {geometry directory: the snapshot --regenerate_cache made for it in this caching run}. None
# outside a run (cache_metadata called directly): every --regenerate_cache call makes its own.
_REFRESHED_SNAPSHOTS = None

# Default for DirectoryDataset.snapshot_geometry: use the dataset's own value. None is a real
# framerate (an image model has none), so it cannot be the default.
_OWN = object()


# max_ar_crop when neither it nor num_ar_buckets is set.
DEFAULT_MAX_AR_CROP = 0.1


def ar_bucket_count(min_ar, max_ar, max_crop):
    """The fewest aspect ratio buckets, spaced evenly in log space from min_ar to max_ar, that crop
    no image by more than max_crop of its width or height. An image halfway (in log space) between
    two neighbouring buckets, whose aspect ratios differ by a factor step, loses 1 - 1/sqrt(step)
    of one side."""
    if max_ar <= min_ar:
        return 1
    largest_step = 1 / (1 - max_crop) ** 2
    # The tolerance keeps a range of exactly n - 1 largest steps at n buckets.
    return math.ceil(math.log(max_ar / min_ar) / math.log(largest_step) - 1e-9) + 1


def ar_range_settings(directory_config, dataset_config):
    """min_ar, max_ar, num_ar_buckets and max_ar_crop for enable_ar_bucket without ar_buckets.
    min_ar or max_ar None: the narrowest or widest image's, found by the metadata scan.
    num_ar_buckets None: as many as keep the crop within max_ar_crop. The bucket count is set by
    the directory when it sets num_ar_buckets or max_ar_crop, else by the top level."""
    settings = {}
    for key in ('min_ar', 'max_ar'):
        settings[key] = directory_config.get(key, dataset_config.get(key))
        if settings[key] is not None and (isinstance(settings[key], bool)
                                          or not isinstance(settings[key], (int, float)) or settings[key] <= 0):
            raise ValueError(f'{directory_config["path"]}: {key} must be a positive number, got {settings[key]!r}')
    if settings['min_ar'] is not None and settings['max_ar'] is not None and settings['min_ar'] > settings['max_ar']:
        raise ValueError(f'{directory_config["path"]}: min_ar ({settings["min_ar"]}) is above max_ar ({settings["max_ar"]})')
    level = directory_config if ('num_ar_buckets' in directory_config or 'max_ar_crop' in directory_config) \
        else dataset_config
    settings['num_ar_buckets'] = level.get('num_ar_buckets')
    settings['max_ar_crop'] = level.get('max_ar_crop')
    count = settings['num_ar_buckets']
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        raise ValueError(f'{directory_config["path"]}: num_ar_buckets must be a whole number of at least 1, got {count!r}')
    if count is None and settings['max_ar_crop'] is None:
        settings['max_ar_crop'] = DEFAULT_MAX_AR_CROP
    return settings


def check_max_ar_crop(config, where):
    """max_ar_crop sets the number of aspect ratio buckets: refused beside a setting that already
    fixes the buckets on the same level, and outside (0, 1)."""
    if 'max_ar_crop' not in config:
        return
    crop = config['max_ar_crop']
    if isinstance(crop, bool) or not isinstance(crop, (int, float)) or not 0 < crop < 1:
        raise ValueError(f'{where}: max_ar_crop must be a fraction between 0 and 1 (0.1 is 10%), got {crop!r}')
    conflicting = [key for key in ('num_ar_buckets', 'ar_buckets', 'size_buckets') if key in config]
    if conflicting:
        raise ValueError(f'{where}: max_ar_crop does not go with {", ".join(conflicting)}, which already '
                         'set the aspect ratio buckets')


def directory_setting(directory_config, dataset_config, key, why):
    """A [[directory]] setting, else the dataset's. Looked up in that order, so one set only on
    the directory needs nothing at the top level."""
    if key in directory_config:
        return directory_config[key]
    if key in dataset_config:
        return dataset_config[key]
    raise ValueError(f'{directory_config["path"]}: set {key} in the dataset config or its [[directory]] ({why})')


_ANNOUNCED_CACHE_ROOTS = set()


def directory_cache_root(path, directory_config, dataset_config):
    """Where the caches of the dataset directory `path` live, before the model's name: `<path>/cache` by default.

    `cache_path` (top level of the dataset TOML, or in a [[directory]], which wins) puts them under that folder
    instead, in a subfolder of its own per dataset directory (the directory's name and a hash of its real
    path, so two directories with the same name never share a cache)."""
    cache_path = directory_config.get('cache_path', dataset_config.get('cache_path'))
    if cache_path is None:
        if table_source.is_table_file(path) and Path(path).is_file():
            # One table file (not a folder whose name ends in .parquet / .arrow): its caches go beside it, in a folder named after it.
            return Path(path).parent / f'{Path(path).name}_cache'
        return Path(path) / 'cache'
    if not isinstance(cache_path, str) or not cache_path.strip():
        raise ValueError(f'cache_path must be a folder path (a string), got {cache_path!r}')
    # realpath: the same directory reached through a symlink or another mount spelling keeps one cache.
    absolute = os.path.realpath(os.path.expanduser(str(path)))
    key = hashlib.sha1(absolute.encode()).hexdigest()[:10]
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', os.path.basename(absolute.rstrip('/')) or 'dataset')
    return Path(os.path.abspath(os.path.expanduser(cache_path))) / f'{name}_{key}'


class DirectoryDataset:
    def __init__(self, directory_config, dataset_config, model_name, framerate=None,
                 round_to_multiple=32, skip_dataset_validation=False,
                 caches_text_embeddings=True, vae_identity='', vae_identity_required=False, on_the_fly_media=None,
                 layout_caption_format=None, encode_text_in_loader=False, control_sizing=None, augment=True, eval_dataset=False):
        resolve_table_directory(directory_config, dataset_config)
        self.is_table = is_table_directory(directory_config)
        self._set_defaults(directory_config, dataset_config)
        if self.is_table:
            # A table's metadata and caches keep its row order, so caching reads the files from start to end; the
            # training order is shuffled instead (SizeBucketDataset._build_iteration_order).
            directory_config['shuffle_metadata'] = False
        self.directory_config = directory_config
        # Each sample then carries what utils/text_encoding.py needs to encode its caption.
        self.directory_config['encode_text_in_loader'] = encode_text_in_loader
        # (media_loader, encode_fn) for a model that reads its media at __getitem__ time instead
        # of caching latents (see OnTheFlyMediaDataset). None for every other model.
        self.on_the_fly_media = on_the_fly_media
        self.caches_text_embeddings = caches_text_embeddings
        self.dataset_config = dataset_config
        read_limit = directory_config.get('table_max_read_memory_mb', dataset_config.get('table_max_read_memory_mb'))
        if self.is_table and read_limit is not None:
            table_source.TableSource(directory_config['path'], directory_config.get('table_columns', {})).check_read_memory(
                read_limit, 1 if on_the_fly_media is None else media_ahead.MEDIA_DECODE_THREADS)
        if not skip_dataset_validation:
            self.validate()
        self.model_name = model_name
        self.framerate = framerate
        self.round_to_multiple = round_to_multiple
        self.enable_ar_bucket = directory_config.get('enable_ar_bucket', dataset_config.get('enable_ar_bucket', False))
        check_max_ar_crop(dataset_config, 'dataset config')
        check_max_ar_crop(directory_config, f'[[directory]] {directory_config["path"]}')
        if 'max_ar_crop' in directory_config and not self.enable_ar_bucket:
            raise ValueError(f'[[directory]] {directory_config["path"]}: max_ar_crop needs enable_ar_bucket = true')
        # Configure directly from user-specified size buckets.
        self.size_buckets = directory_config.get('size_buckets', dataset_config.get('size_buckets', None))
        self.use_size_buckets = (self.size_buckets is not None)
        if self.use_size_buckets:
            # sort size bucket from longest frame length to shortest
            self.size_buckets.sort(key=lambda t: t[-1], reverse=True)
            self.size_buckets = np.array(self.size_buckets)
            self.size_bucket_datasets = []
        else:
            self.resolutions = self._process_user_provided_resolutions(
                directory_setting(directory_config, dataset_config, 'resolutions',
                                  'the image area(s) to train on, unless size_buckets is given')
            )
            self.resolutions = dedup_and_sort(self.resolutions)
            self.ar_bucket_datasets = []
        self.shuffle = directory_config.get('cache_shuffle_num', dataset_config.get('cache_shuffle_num', 0))
        if self.shuffle == 0 and directory_config.get('shuffle_tags', dataset_config.get('shuffle_tags', False)):
            # Legacy spelling. This fixup used to live inside _metadata_map_fn's inner function,
            # which runs later and in a worker process, so every gate computed here missed it --
            # a config saying shuffle_tags got frozen shuffling while the identical config
            # saying cache_shuffle_num = 1 got per-access shuffling.
            self.shuffle = 1
        self.shuffle_metadata = directory_config['shuffle_metadata']
        self.directory_config['cache_shuffle_num'] = self.shuffle # Make accessible if it wasn't yet, for picking one out
        self.shuffle_delimiter = directory_config.get('cache_shuffle_delimiter', dataset_config.get('cache_shuffle_delimiter', ", "))
        self.path = Path(self.directory_config['path'])
        self.mask_path = Path(self.directory_config['mask_path']) if 'mask_path' in self.directory_config else None
        self.control_path = Path(self.directory_config['control_path']) if 'control_path' in self.directory_config else None
        self.control_extra_paths = extra_control_paths(self.directory_config)
        self.allow_missing_controls = bool(self.directory_config.get('allow_missing_controls', False))
        # How the model sizes the control images it encodes (a name, e.g. 'own_size', or a function that gives it for
        # (number of control images, size bucket)); None: at the size bucket. It is part
        # of the latent fingerprint of a directory with control images, so a cache made with another sizing is rebuilt.
        self.control_sizing = control_sizing if self.control_path is not None else None
        # For testing. Default if a mask is missing.
        self.default_mask_file = Path(self.directory_config['default_mask_file']) if 'default_mask_file' in self.directory_config else None
        self.cache_root = directory_cache_root(self.path, directory_config, dataset_config)
        self.cache_dir = self.cache_root / self.model_name
        if self.cache_root != self.path / 'cache' and self.cache_root not in _ANNOUNCED_CACHE_ROOTS:
            _ANNOUNCED_CACHE_ROOTS.add(self.cache_root)
            # No process group in the tools that build datasets on their own.
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f'{self.path}: caches go to {self.cache_root} (cache_path)')
        self.require_non_latin_caption = directory_config['require_non_latin_caption']
        if self.require_non_latin_caption is not None:
            # Selection changes image rows, so isolate all row-indexed caches, not only captions.
            self.cache_dir /= f'require_non_latin_caption_{str(self.require_non_latin_caption).lower()}'
        # Recorded in the cache manifests, not in the fingerprints, so adding them invalidates
        # nothing. Empty means the model declares no identity and every cache stays valid.
        self.vae_identity = vae_identity
        # A latent cache that records no VAE is not reused (vae_dtype / latent_cache_dtype are set).
        self.vae_identity_required = vae_identity_required
        self.text_embedding_identity = ''
        self.keep_text_embedding_cache = directory_config.get(
            'keep_text_embedding_cache', dataset_config.get('keep_text_embedding_cache', False))
        # Every metadata artefact derived from the caption text carries this suffix. It is
        # empty at the default settings, so caches written before they existed stay valid.
        self.max_cached_captions = check_max_cached_captions(
            directory_config.get('max_cached_captions', dataset_config.get('max_cached_captions')),
            directory_config['path'])
        # Not in the suffix: they change which cached samples are read, not what is cached.
        self.use_cached_latents_only = check_cached_only(
            directory_config.get('use_cached_latents_only', dataset_config.get('use_cached_latents_only', False)),
            'use_cached_latents_only', directory_config['path'])
        self.use_cached_embeddings_only = check_cached_only(
            directory_config.get('use_cached_embeddings_only', dataset_config.get('use_cached_embeddings_only', False)),
            'use_cached_embeddings_only', directory_config['path'])
        if self.use_cached_latents_only and on_the_fly_media is not None:
            warn_ignored(f'{directory_config["path"]}: use_cached_latents_only is ignored: this run reads its media '
                         'when a sample is drawn and caches no latents.')
            self.use_cached_latents_only = False
        if self.use_cached_embeddings_only and not caches_text_embeddings:
            raise ValueError(f'{directory_config["path"]}: use_cached_embeddings_only does not apply: this run '
                             'encodes captions on the fly and caches no text embeddings. Remove '
                             'use_cached_embeddings_only.')
        self.caption_cache_suffix = caption_cache_suffix({
            'max_cached_captions': self.max_cached_captions,
            'augment_at_runtime': (
                not caches_text_embeddings
                and (directory_config.get('cache_shuffle_num', dataset_config.get('cache_shuffle_num', 0)) > 0
                     or directory_config.get('shuffle_tags', dataset_config.get('shuffle_tags', False))
                     or directory_config.get('tag_dropout_rate', dataset_config.get('tag_dropout_rate', 0.0)) > 0)
            ),
            'prefix_tag_caption': directory_config.get('prefix_tag_caption', dataset_config.get('prefix_tag_caption', '')),
            'tag_dropout_rate': directory_config.get('tag_dropout_rate', dataset_config.get('tag_dropout_rate', 0.0)),
            'multiline_captions': directory_config.get('multiline_captions', dataset_config.get('multiline_captions', False)),
            'enable_remove_non_latin': directory_config['enable_remove_non_latin'],
            'layout_captions': (f'v{LAYOUT_METADATA_VERSION}-{layout_caption_format}'
                                if layout_caption_format else ''),
        })
        # JSON layout captions (utils/layout_captions.py), for a model that declares a format.
        self.layout_caption_format = layout_caption_format
        self.layout_rewriter = (LayoutCaptionRewriter(layout_caption_format, directory_config['caption_prefix'])
                                if layout_caption_format else None)
        self.pixel_augment = self._pixel_augment(directory_config, dataset_config, on_the_fly_media, augment, eval_dataset)
        self.grouping_keys_json_file = self.cache_dir / f'metadata/grouping_keys{self.caption_cache_suffix}.json'
        self.skip_empty_caption = directory_config.get('skip_empty_caption', dataset_config.get('skip_empty_caption', True))
        self.multiline_captions = directory_config.get('multiline_captions', dataset_config.get('multiline_captions', False))
        self.prefix_tag_caption = directory_config.get('prefix_tag_caption', dataset_config.get('prefix_tag_caption', ''))
        self.tag_dropout_rate = directory_config.get('tag_dropout_rate', dataset_config.get('tag_dropout_rate', 0.0))
        self.enable_remove_non_latin = directory_config['enable_remove_non_latin']
        self.caption_sampling = directory_config.get('caption_sampling', dataset_config.get('caption_sampling', 'all'))
        if self.caption_sampling not in CAPTION_SAMPLING_MODES:
            raise ValueError(
                f'caption_sampling must be one of {CAPTION_SAMPLING_MODES}, got '
                f'{self.caption_sampling!r}'
            )
        # Not gated on caption_sampling: random_per_epoch draws from the cached variants, so
        # with cache_shuffle_num = 0 there is still exactly one variant to draw from and the
        # dropped tags are still gone for good.
        if self.tag_dropout_rate > 0 and self.shuffle == 0 and caches_text_embeddings:
            logger.warning(
                f'{self.path}: tag_dropout_rate={self.tag_dropout_rate} with cache_shuffle_num=0 '
                f'produces ONE frozen variant per caption, so the dropped tags are gone for good '
                f'-- that is permanent tag deletion, not augmentation. Set cache_shuffle_num > 1 '
                f'to cache several draws, or caption_sampling = "random_per_epoch" to pick a '
                f'different one each epoch.'
            )
        self.directory_config['caption_sampling'] = self.caption_sampling
        # With no cached embeddings the caption string is what gets tokenized every step, so
        # augmentation moves to __getitem__ and the metadata keeps raw captions -- markers
        # intact, so tag captions can still be told from prose there.
        self.augment_at_runtime = (
            not caches_text_embeddings and (self.shuffle > 0 or self.tag_dropout_rate > 0)
        )
        self.directory_config['augment_at_runtime'] = self.augment_at_runtime
        self.directory_config['caption_cache_suffix'] = self.caption_cache_suffix
        # SizeBucketDataset needs these at __getitem__ time for the online_captions path.
        self.directory_config['prefix_tag_caption'] = self.prefix_tag_caption
        self.directory_config['tag_dropout_rate'] = self.tag_dropout_rate
        self.directory_config['cache_shuffle_delimiter'] = self.shuffle_delimiter

        # A table's files were checked by resolve_table_directory; its mask_path and control_path name columns.
        if not self.is_table:
            if not self.path.exists() or not self.path.is_dir():
                raise RuntimeError(f'Invalid path: {self.path}')
            if self.mask_path is not None and (not self.mask_path.exists() or not self.mask_path.is_dir()):
                raise RuntimeError(f'Invalid mask_path: {self.mask_path}')
            if self.control_path is not None and (not self.control_path.exists() or not self.control_path.is_dir()):
                raise RuntimeError(f'Invalid control_path: {self.control_path}')
            for number, extra in enumerate(self.control_extra_paths, 2):
                if not extra.exists() or not extra.is_dir():
                    raise RuntimeError(f'Invalid control_path_{number}: {extra}')
        if self.default_mask_file is not None and (not self.default_mask_file.exists() or not self.default_mask_file.is_file()):
            raise RuntimeError(f'Invalid default_mask_file: {self.default_mask_file}')

        if self.use_size_buckets:
            self.ars = np.array([w / h for w, h, _ in self.size_buckets])
        elif not self.enable_ar_bucket:
            self.ars = np.array([1.0])
        elif ars := self.directory_config.get('ar_buckets', self.dataset_config.get('ar_buckets', None)):
            self.ars = self._process_user_provided_ars(ars)
        else:
            self.ar_range = ar_range_settings(self.directory_config, self.dataset_config)
            if self.ar_range['min_ar'] is None or self.ar_range['max_ar'] is None:
                # From the images: the metadata scan keeps each image's own aspect ratio, and
                # the buckets are made when it is grouped (_ar_buckets_from_images).
                self.ars = None
            else:
                self.ars = self._ars_in_range(self.ar_range['min_ar'], self.ar_range['max_ar'])
        if self.ars is not None:
            self.ars = dedup_and_sort(self.ars)
            self.log_ars = np.log(self.ars)
        if self.use_size_buckets:
            # One per size bucket, in the same order: self.ars is deduplicated and sorted. Rounded
            # as self.ars is, so buckets the old matching got right keep every answer it gave.
            self.size_bucket_log_ars = np.log([round(w / h, ROUND_DECIMAL_DIGITS) for w, h, _ in self.size_buckets])
            # Before this was fixed, size buckets were matched against self.ars, which gave the
            # right bucket only when the buckets already came in increasing, distinct aspect ratios.
            self.size_buckets_matched_before = [round(w / h, ROUND_DECIMAL_DIGITS) for w, h, _ in self.size_buckets] == self.ars.tolist()
        frame_buckets = self.directory_config.get('frame_buckets', self.dataset_config.get('frame_buckets', [1]))
        if 1 not in frame_buckets:
            # always have an image bucket for convenience
            frame_buckets.append(1)
        frame_buckets.sort()
        self.frame_buckets = np.array(frame_buckets)

        online_captions = directory_config.get('online_captions', dataset_config.get('online_captions', False))
        self.reuse_metadata_cache = directory_config['reuse_metadata_cache']
        self.tag_balance_scope = 'directory'
        self.tag_balance = self._tag_balance_settings(directory_config, dataset_config, eval_dataset)
        # True for the directories of a Dataset: it loads the repeats of the directories that pool their tags together.
        self._tag_pool_owned = False
        # tag_balance.RepeatTable of this directory's images, set by cache_metadata; the size buckets read it.
        self.tag_repeat_table = None
        if online_captions and not self.reuse_metadata_cache and not self.is_table:
            captions_json = self.path / CAPTIONS_JSON_FILE
            assert captions_json.exists()
            # encoding='utf-8' is not optional: open() defaults to the locale encoding, which
            # on Windows is a codepage that decodes UTF-8 captions into mojibake WITHOUT
            # raising. The corrupted text then reaches the cache and the text encoder.
            with open(captions_json, encoding='utf-8-sig') as f:
                self.captions_dict = json.load(f)
            if self.max_cached_captions is not None and not caches_text_embeddings:
                # The live caption is read by its number in captions.json, which counts every
                # caption, while the metadata numbers only the ones max_cached_captions kept.
                raise ValueError(f'{self.path}: max_cached_captions cannot be combined with online_captions '
                                 'when text embeddings are not cached. Remove one of them.')
        else:
            self.captions_dict = None

        self.legacy_cache_dir = self.cache_root / self.model_name
        if self.reuse_metadata_cache:
            self.geometry_dir = self.legacy_cache_dir / 'profiles' / Hasher.hash(self.snapshot_geometry())
            self.legacy_geometry_file = self.legacy_cache_dir / 'profiles' / 'legacy_geometry.json'
            self.import_legacy_geometry = True
            if self.legacy_geometry_file.exists():
                self.import_legacy_geometry = (
                    json.loads(self.legacy_geometry_file.read_text())['geometry'] == self.geometry_dir.name)
            self.snapshot_dir = self.geometry_dir
            active = self.geometry_dir / 'active_snapshot.json'
            if active.exists():
                self.snapshot_dir = self.geometry_dir / json.loads(active.read_text())['directory']
                if not self.snapshot_dir.resolve().is_relative_to(self.geometry_dir.resolve()):
                    raise ValueError('Source metadata generation must remain inside its cache root')
            self.snapshot_path = self.snapshot_dir / 'source_metadata'
            settings = {**self._legacy_caption_settings(),
                        'caption_settings': self.caption_cache_suffix,
                        'require_non_latin_caption': self.require_non_latin_caption}
            self.profile_key = Hasher.hash(settings)
            self.cache_dir = self.snapshot_dir / self.profile_key
            self.grouping_keys_json_file = self.cache_dir / 'metadata' / 'grouping_keys.json'
            self.cache_dir.joinpath('metadata').mkdir(parents=True, exist_ok=True)
            self._refresh_source = False

    def _ars_in_range(self, min_ar, max_ar):
        count = self.ar_range['num_ar_buckets'] or ar_bucket_count(min_ar, max_ar, self.ar_range['max_ar_crop'])
        return np.geomspace(min_ar, max_ar, num=count)

    def _ar_bucket_setting(self):
        """The aspect ratio buckets as the caches record them: the list, or for buckets made from
        the images the settings they are made by."""
        if self.ars is not None:
            return self.ars.tolist()
        return {'from_images': self.ar_range}

    def _ar_buckets_from_images(self, metadata_dataset):
        """For buckets made from the images: a function from an image's own aspect ratio, as the
        metadata scan keeps it, to its bucket's. The range runs from the narrowest image to the
        widest, unless min_ar or max_ar is set."""
        lowest, highest = math.inf, 0.0
        for batch in metadata_dataset.iter(batch_size=10000):
            ratios = [bucket[0] for bucket in batch['ar_bucket']]
            if ratios:
                lowest, highest = min(lowest, min(ratios)), max(highest, max(ratios))
        if highest == 0.0:
            return None
        min_ar = self.ar_range['min_ar'] or lowest
        max_ar = self.ar_range['max_ar'] or highest
        ars = dedup_and_sort(self._ars_in_range(min_ar, max(min_ar, max_ar)))
        log_ars = np.log(ars)
        # Grouping runs in the caching process only.
        crop = 1 - 1 / math.sqrt(ars[-1] / ars[0]) ** (1 / (len(ars) - 1)) if len(ars) > 1 else 0.0
        print(f'{self.path}: {len(ars)} aspect ratio buckets from {ars[0]:.3f} to {ars[-1]:.3f} '
              f'(images {lowest:.3f} to {highest:.3f}; at most {crop:.1%} of a side cropped between buckets)')
        return lambda ratio: float(ars[np.argmin(np.abs(math.log(ratio) - log_ars))])

    def snapshot_geometry(self, framerate=_OWN, round_to_multiple=_OWN):
        """The settings that decide which source metadata snapshot this directory uses. Its hash
        names the profiles/<geometry> directory. The arguments override this dataset's own
        values, for tools/inherit_metadata_cache.py to find another model's snapshot."""
        geometry = {'size_buckets': self.size_buckets.tolist() if self.use_size_buckets else None,
                'ars': self._ar_bucket_setting(), 'frames': self.frame_buckets.tolist(),
                'resolutions': self.resolutions.tolist() if not self.use_size_buckets else None,
                'round_to_multiple': self.round_to_multiple if round_to_multiple is _OWN else round_to_multiple,
                'framerate': self.framerate if framerate is _OWN else framerate,
                'mask_path': str(self.mask_path), 'control_path': str(self.control_path),
                'default_mask_file': str(self.default_mask_file), 'shuffle': self.shuffle_metadata}
        if self.is_table:
            # A table replaced or rewritten (names, sizes, times of its files) gets a snapshot of its own.
            geometry['table'] = self.directory_config['_table_identity']
        if self.control_extra_paths:
            # Only when there are some: the geometry (and so the snapshot) of every other directory stays.
            geometry['control_extra_paths'] = [str(path) for path in self.control_extra_paths]
            if self.allow_missing_controls:
                geometry['allow_missing_controls'] = True
        if self.use_size_buckets and not self.size_buckets_matched_before:
            # A snapshot of these size buckets from before the matching fix has media in the
            # wrong buckets, or none at all: make a new one.
            geometry['size_bucket_matching'] = 2
        return geometry

    def legacy_tensor_sources(self, bucket, cache_name):
        """Describe old tensor inputs without modifying their metadata or shard files."""
        bucket = tuple(bucket)
        grouping_key = (bucket[0], bucket[-1]) if len(bucket) == 4 else bucket
        prefix = f'grouped_metadata_{bucket_suffix(grouping_key)}'
        tensor_dir = (f'ar_frames_{bucket_suffix(bucket)}' if len(bucket) == 2
                      else f'cache_{bucket_suffix(bucket)}')
        sources = []
        profile_prefix = 'latent_profile_' if cache_name == 'latents' else cache_name + '_'
        for inputs in self.snapshot_dir.glob(f'*/{tensor_dir}/{profile_prefix}*/generated_*/inputs'):
            sources.append((datasets.load_from_disk(str(inputs)), inputs.parent))
        # A refreshed source may have changed bytes at unchanged filenames. Old inputs alone
        # cannot prove the old tensors still apply, so do not donate across refresh generations.
        if self.snapshot_dir != self.geometry_dir or not self.import_legacy_geometry:
            return sources
        for root in [self.legacy_cache_dir, *self.legacy_cache_dir.glob('require_non_latin_caption_*')]:
            path = root / tensor_dir / cache_name
            if not path.joinpath('metadata.db').exists():
                continue
            for candidate in root.joinpath('metadata').glob(prefix + '*'):
                if not candidate.is_dir():
                    continue
                metadata = datasets.load_from_disk(str(candidate))
                if len(bucket) == 4:
                    metadata = metadata.map(lambda row: {'size_bucket': list(bucket[1:])},
                                            keep_in_memory=True)
                if len(bucket) != 2:
                    suffix = candidate.name[len(prefix):]
                    orders = list((root / tensor_dir).glob('iteration_order' + suffix + '*'))
                    if not orders:
                        continue
                    try:
                        metadata = align_legacy_metadata(
                            metadata, orders[0], self.snapshot_dir / 'legacy_order' / tensor_dir)
                    except ValueError:
                        continue
                sources.append((metadata, path))
        return sources

    def _load_source_snapshot(self):
        if self.snapshot_path.exists():
            print(f'[CACHE] Using source metadata snapshot: {self.snapshot_path}')
            return datasets.load_from_disk(str(self.snapshot_path))
        print(f'[CACHE] No source metadata snapshot at {self.snapshot_path}: scanning {self.path} once '
              '(later runs reuse it). tools/inherit_metadata_cache.py can give this model another '
              "model's snapshot instead; run it with this same dataset config.")

        baseline_config = dict(self.directory_config)
        baseline_config.update(reuse_metadata_cache=False, require_non_latin_caption=None,
                               caption_prefix='', prefix_tag_caption='', cache_shuffle_num=0,
                               shuffle_tags=False, tag_dropout_rate=0.0, multiline_captions=False,
                               enable_remove_non_latin=False, skip_empty_caption=False,
                               online_captions=False, _snapshot_baseline=True)
        baseline = DirectoryDataset(baseline_config, self.dataset_config, self.model_name,
                                    self.framerate, self.round_to_multiple, True,
                                    caches_text_embeddings=True, augment=False)
        baseline.cache_dir = self.snapshot_dir / 'bootstrap'
        baseline.cache_dir.joinpath('metadata').mkdir(parents=True, exist_ok=True)
        intermediate = self.legacy_cache_dir / 'metadata' / 'metadata_intermediate'
        legacy = []
        # Not for a table: its metadata holds the captions, so an old intermediate of a replaced
        # table would bring back its rows. A table is new to this code; there is no old cache to keep.
        if (not self._refresh_source and self.import_legacy_geometry and not self.is_table
                and self.mask_path is None and self.control_path is None and self.default_mask_file is None):
            for candidate in self.legacy_cache_dir.joinpath('metadata').glob('grouped_metadata_*'):
                if candidate.is_dir():
                    legacy.append(datasets.load_from_disk(str(candidate)))
        if not intermediate.exists() or not legacy:
            legacy = [baseline._get_ungrouped_metadata()]
            intermediate = baseline.cache_dir / 'metadata' / 'metadata_intermediate'

        # In RAM, not a SQLite table queried per row: that cost a lock and page-read round
        # trip per image on network storage.
        media = RowsByImage(legacy)
        raw = datasets.load_from_disk(str(intermediate))
        fallback = baseline._metadata_map_fn()

        def generate_snapshot():
            for batch in raw.iter(batch_size=1000):
                rows = [dict(zip(batch, values)) for values in zip(*batch.values())]
                # Caption files, and media the old metadata does not cover, are read in threads.
                olds = media.get([row['image_spec'] for row in rows])
                results = _read_in_threads(snapshot_row, list(zip(rows, olds)))
                yield from (result for result in results if result is not None)

        def snapshot_row(row_and_old):
            row, old = row_and_old
            captions = row.get('caption')
            missing = not captions and not row.get('caption_file')
            if captions is None and row.get('caption_file'):
                captions = read_caption_file(Path(row['caption_file']), False, True)
            compatible = old is not None and (
                self.size_buckets_matched_before and old['size_bucket'] in self.size_buckets.tolist()
                if self.use_size_buckets
                else self.ars is not None and old['ar_bucket'] is not None and old['ar_bucket'][0] in self.ars
                and old['ar_bucket'][1] in self.frame_buckets)
            if compatible and all(old.get(k) == row.get(k) for k in ('mask_file', 'control_file', 'control_extra_file')):
                result = old
                result['caption'] = captions or ['']
            else:
                batch = {key: [value] for key, value in row.items()}
                batch['caption'] = [captions or ['']]
                mapped = fallback(batch)
                if not mapped['image_spec']:
                    return None
                result = {key: value[0] for key, value in mapped.items()}
            result['_caption_missing'] = missing
            result['_caption_sidecar'] = bool(row.get('caption_file'))
            return result

        iterator = iter(generate_snapshot())
        first = next(iterator, None)
        if first is None:
            snapshot = datasets.Dataset.from_dict({
                **{key: [] for key in legacy[0].column_names},
                '_caption_missing': [], '_caption_sidecar': []})
        else:
            def nonempty_snapshot():
                yield first
                yield from iterator

            snapshot = datasets.Dataset.from_generator(
                nonempty_snapshot, cache_dir=str(self.snapshot_dir / 'arrow'),
                fingerprint=Hasher.hash([str(self.snapshot_dir), raw._fingerprint]))
        snapshot.save_to_disk(str(self.snapshot_path))
        if self.legacy_cache_dir.joinpath('metadata').is_dir():
            try:
                with self.legacy_geometry_file.open('x', encoding='utf-8') as handle:
                    json.dump({'geometry': self.geometry_dir.name}, handle)
            except FileExistsError:
                pass
        active = self.geometry_dir / 'active_snapshot.json'
        temporary = active.with_name(f'{active.name}.{socket.gethostname()}-{os.getpid()}.tmp')
        temporary.write_text(json.dumps({'directory': os.path.relpath(self.snapshot_dir, self.geometry_dir)}))
        os.replace(temporary, active)
        return datasets.load_from_disk(str(self.snapshot_path))

    def _tag_source(self):
        """The tag_balance.TagSource of this directory's captions."""
        if not self.reuse_metadata_cache:
            return self._legacy_tag_source()
        snapshot = self._load_source_snapshot()
        return tag_balance.TagSource(str(snapshot._fingerprint), len(snapshot), lambda: snapshot)

    def _legacy_tag_source(self):
        """The captions of reuse_metadata_cache = false: the images the metadata trains on, with their captions read
        again from captions.json and the caption files, which is what the source snapshot of reuse_metadata_cache = true
        is made of. The cached metadata is not read for them: it has the captions shuffled, dropped and prefixed
        (raw only with `augment_at_runtime`), and the same reading serves every case. What the source is of is known
        from the listing and the images alone, so a stored table is found without opening a caption file; only a
        table that has to be computed reads them."""
        listing = self._write_intermediate_metadata(False, True)
        kept = pa.concat_arrays([
            tag_balance.image_keys(bucket.metadata_dataset.select_columns(['image_spec']).with_format('arrow')[:].column(0))
            for bucket in self.bucket_datasets()] or [pa.array([], type=pa.string())])
        digest = hashlib.sha256()
        for buffer in kept.buffers():
            if buffer is not None:
                digest.update(memoryview(buffer))
        raw = datasets.load_from_disk(str(listing))
        # The listing holds the names of the caption files, not what is in them: when it was written is what tells a
        # rescan (every run without --trust_cache), which reads the captions again, from one that trusts the caches.
        scanned = (Path(listing) / 'state.json').stat().st_mtime_ns
        fingerprint = tag_balance.stable_hash(raw._fingerprint, scanned, len(raw), len(kept), digest.hexdigest())
        features = datasets.Features({
            'image_spec': datasets.Sequence(datasets.Value('string')),
            'caption': datasets.Sequence(datasets.Value('string')),
            '_caption_missing': datasets.Value('bool'),
            '_caption_sidecar': datasets.Value('bool')})

        def read_row(row):
            captions = row.get('caption')
            sidecar = bool(row.get('caption_file'))
            missing = not captions and not sidecar
            if captions is None and sidecar:
                captions = read_caption_file(Path(row['caption_file']), False, True)
            return {'image_spec': row['image_spec'], 'caption': captions or [''], '_caption_missing': missing,
                    '_caption_sidecar': sidecar}

        def load():
            keys = tag_balance.image_keys(raw.select_columns(['image_spec']).with_format('arrow')[:].column(0))
            rows = np.flatnonzero(pc.is_in(keys, value_set=kept).to_numpy(zero_copy_only=False))

            def generate():
                for start in range(0, len(rows), 1000):
                    batch = raw.select(rows[start:start + 1000]).to_list()
                    yield from _read_in_threads(read_row, batch)

            if len(rows) == 0:
                return datasets.Dataset.from_dict({name: [] for name in features}, features=features)
            return datasets.Dataset.from_generator(
                generate, features=features, keep_in_memory=True,
                cache_dir=str(self.cache_dir / 'tag_balance' / 'arrow'), fingerprint=fingerprint)

        return tag_balance.TagSource(fingerprint, len(kept), load)

    TAG_BALANCE_KEYS = ('tag_balance_scope', 'tag_balance_max_repeat', 'tag_balance_min_tag_count',
                        'tag_balance_target_percentile', 'tag_balance_max_growth')

    def _tag_balance_settings(self, directory_config, dataset_config, eval_dataset):
        """The tag_balance.TagBalanceSettings of this directory, or None when it is not balanced (see utils/tag_balance.py)."""
        if directory_config.get('_snapshot_baseline'):
            return None

        def setting(key, default):
            return directory_config.get(key, dataset_config.get(key, default))

        enabled = setting('tag_balance', False)
        if not isinstance(enabled, bool):
            raise ValueError(f'{directory_config["path"]}: tag_balance must be true or false, got {enabled!r}')
        given = [k for k in self.TAG_BALANCE_KEYS if k in directory_config or k in dataset_config]
        if not enabled:
            if given:
                warn_ignored(f'{directory_config["path"]}: {", ".join(given)} ignored: tag_balance is not true.')
            return None
        if eval_dataset:
            warn_ignored(f'{directory_config["path"]}: tag_balance is ignored for an eval dataset: it sees the same '
                         'samples every time it runs.')
            return None
        self.tag_balance_scope = setting('tag_balance_scope', 'directory')
        if self.tag_balance_scope not in ('directory', 'all'):
            raise ValueError(f'{directory_config["path"]}: tag_balance_scope must be "directory" (the tags of this '
                             f'directory) or "all" (the tags of every directory with tag_balance_scope = "all"), got '
                             f'{self.tag_balance_scope!r}')
        settings = tag_balance.TagBalanceSettings(
            max_repeat=setting('tag_balance_max_repeat', tag_balance.DEFAULTS['max_repeat']),
            min_tag_count=setting('tag_balance_min_tag_count', tag_balance.DEFAULTS['min_tag_count']),
            target_percentile=setting('tag_balance_target_percentile', tag_balance.DEFAULTS['target_percentile']),
            max_growth=setting('tag_balance_max_growth', tag_balance.DEFAULTS['max_growth']),
            delimiter=self.shuffle_delimiter, prefix_tag_caption=self.prefix_tag_caption)
        try:
            settings.validate()
        except ValueError as e:
            raise ValueError(f'{directory_config["path"]}: {e}') from None
        return settings

    def _tag_caption_identity(self):
        """What decides which captions an image has before the shuffling, dropout and prefix of the cached variants."""
        return (self.multiline_captions, self.enable_remove_non_latin, self.skip_empty_caption,
                self.require_non_latin_caption, self.layout_caption_format)

    def _tag_repeats_path(self, pool):
        """Where the repeat table of this directory is kept: next to its source snapshot (with
        reuse_metadata_cache = false, in the cache directory of the directory), so a change of caption augmentation (which
        makes another caption profile) finds it again. `pool`: [(directory, its TagSource)]
        counted together (this directory alone with the default scope). Everything that decides the captions counted is
        in the name; the caches of latents and text embeddings are not, since a repeat only repeats a row of the
        iteration order."""
        key = tag_balance.stable_hash(
            self.tag_balance.key(), str(self.path), self._tag_caption_identity(),
            *[(str(d.path), d._tag_caption_identity(), s.fingerprint, len(s)) for d, s in pool])
        return (self.snapshot_dir if self.reuse_metadata_cache else self.cache_dir) / 'tag_balance' / f'tag_balance_{key}.parquet'

    def _tag_rows(self, source):
        """(image keys, caption lists) of the images of `source` (a TagSource) that the caption profile keeps, as Arrow
        arrays with 64-bit offsets (millions of captions are more than 2 GiB of text)."""
        snapshot = source.load()
        large = pa.large_list(pa.large_string())
        profile_changes_rows = (self.multiline_captions or self.require_non_latin_caption is not None
                                or self.skip_empty_caption or self.enable_remove_non_latin)
        keys, captions = [], []
        if not profile_changes_rows:
            # The profile keeps every row and every caption (a missing caption has none, so no tags): the snapshot
            # columns are the answer, with no Python objects per image.
            column = snapshot.select_columns(['image_spec', 'caption']).with_format('arrow')[:]
            return (tag_balance.image_keys(column.column('image_spec')),
                    pa.chunked_array(column.column('caption').chunks, type=pa.list_(pa.string())).cast(large)
                    .combine_chunks())
        columns = ['image_spec', 'caption', '_caption_missing', '_caption_sidecar']
        for batch in snapshot.select_columns(columns).iter(batch_size=20000):
            batch_keys, batch_captions = [], []
            for i, spec in enumerate(batch['image_spec']):
                # Not limited by max_cached_captions: that decides which captions are encoded, while the image
                # shows every tag its captions name.
                kept = self._profile_source_captions(
                    batch['caption'][i], batch['_caption_missing'][i], batch['_caption_sidecar'][i], spec,
                    limit=False)
                if kept is None:
                    continue
                if self.enable_remove_non_latin:
                    kept = ['\n'.join(line for line in caption.split('\n') if not has_non_latin_script(line))
                            for caption in kept]
                batch_keys.append(spec)
                batch_captions.append(kept)
            keys.append(tag_balance.image_keys(pa.array(batch_keys, type=pa.list_(pa.string()))))
            captions.append(pa.array(batch_captions, type=large))
        if not keys:
            return pa.array([], type=pa.string()), pa.array([], type=large)
        return pa.concat_arrays(keys), pa.concat_arrays(captions)

    def _compute_tag_repeats(self, pool):
        """The RepeatTable of every directory of `pool` ([(directory, TagSource)]), from the tags of all of them. An image
        that is in several directories counts once (its captions are the first directory's)."""
        rows = [d._tag_rows(source) for d, source in pool]
        keys = pa.concat_arrays([k for k, _ in rows])
        captions = pa.concat_arrays([c for _, c in rows])
        encoded = pc.dictionary_encode(keys)
        if isinstance(encoded, pa.ChunkedArray):
            encoded = encoded.combine_chunks()
        if len(encoded.dictionary) == len(keys):
            repeats = tag_balance.build_table(keys, captions, self.tag_balance)
            joint, repeats = repeats, repeats.repeats
        else:
            indices = encoded.indices.to_numpy(zero_copy_only=False)
            _, first, inverse = np.unique(indices, return_index=True, return_inverse=True)
            joint = tag_balance.build_table(keys.take(pa.array(first)), captions.take(pa.array(first)), self.tag_balance)
            repeats = joint.repeats[inverse]
        tables, start = [], 0
        for member_keys, _ in rows:
            tables.append(tag_balance.RepeatTable(member_keys, repeats[start:start + len(member_keys)],
                                                  dict(joint.report)))
            start += len(member_keys)
        return tables

    def _load_tag_repeats(self, pool=None):
        """self.tag_repeat_table, from the stored table or computed now. `pool`: [(directory, TagSource)] that count their
        tags together, this directory among them; it is computed for all of them and stored for each."""
        pool = [(self, self._tag_source())] if pool is None else pool
        path = self._tag_repeats_path(pool)
        if self.tag_repeat_table is not None and getattr(self, '_tag_repeats_path_loaded', None) == path:
            return
        table = None
        if path.exists():
            try:
                table = tag_balance.RepeatTable.load(path)
                table.report.pop('seconds', None)
            except (pa.ArrowInvalid, KeyError, ValueError):
                # A file that is not a table (cut short, other columns): not a volume problem, which an OSError is.
                table = None
        if table is None:
            start = time.time()
            tables = self._compute_tag_repeats(pool)
            for (directory, _), computed in zip(pool, tables):
                computed.report['seconds'] = round(time.time() - start, 1)
                directory._store_tag_repeats(pool, computed)
                if directory is not self:
                    directory.tag_repeat_table = computed
                    directory._tag_repeats_path_loaded = directory._tag_repeats_path(pool)
            table = next(computed for (directory, _), computed in zip(pool, tables) if directory is self)
        self.tag_repeat_table = table
        self._tag_repeats_path_loaded = path
        if pool[0][0] is self:
            self._report_tag_repeats(pool)

    def _store_tag_repeats(self, pool, table):
        try:
            path = self._tag_repeats_path(pool)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.save(path)
        except OSError as e:
            logger.warning(f'{self.path}: could not keep the tag balance of this dataset ({e}); it is computed again '
                           'at the next start.')

    def _report_tag_repeats(self, pool=None):
        if not is_main_process():
            return
        label = str(self.path) if not pool or len(pool) == 1 else (
            f'{len(pool)} directories ({", ".join(str(d.path) for d, _ in pool)}), tags counted together')
        for warning, text in tag_balance.describe(label, self.tag_repeat_table.report, self.tag_balance):
            if warning:
                warn_ignored(text)
            else:
                print(text)

    def _profile_source_captions(self, captions, missing, sidecar, image_spec, limit=True):
        """The captions of one source row as the caption profile keeps them, before the shuffling, tag dropout and
        prefix of the cached variants: None for a row the profile drops (no caption with skip_empty_caption, or one
        that fails require_non_latin_caption)."""
        if missing:
            captions = None
        elif sidecar and self.multiline_captions:
            captions = split_caption_lines(captions[0], True, self.enable_remove_non_latin,
                                           self.layout_rewriter is not None)
        if not captions:
            if self.skip_empty_caption:
                return None
            captions = ['']
        if not caption_matches_non_latin_requirement(
                captions, self.require_non_latin_caption, self.prefix_tag_caption):
            return None
        if not limit:
            return captions
        return limit_captions(captions, self.max_cached_captions,
                              seed_from_hash((self.path, image_spec, 'max_cached_captions')))

    def _profile_metadata(self):
        snapshot = self._load_source_snapshot()

        def process(batch):
            result = {key: [] for key in snapshot.column_names if not key.startswith('_caption_')}
            for index in range(len(batch['image_spec'])):
                captions = self._profile_source_captions(
                    batch['caption'][index], batch['_caption_missing'][index], batch['_caption_sidecar'][index],
                    batch['image_spec'][index])
                if captions is None:
                    continue
                if self.augment_at_runtime:
                    captions = [c for c in captions for _ in range(max(self.shuffle, 1))]
                else:
                    captions = shuffle_captions(
                        captions, self.shuffle, self.shuffle_delimiter,
                        self.directory_config['caption_prefix'], self.prefix_tag_caption,
                        self.tag_dropout_rate, seed=seed_from_hash((self.path, batch['image_spec'][index])),
                        enable_remove_non_latin=self.enable_remove_non_latin,
                        layout_captions=self.layout_rewriter is not None)
                for key in result:
                    result[key].append(captions if key == 'caption' else batch[key][index])
            return result

        processed = snapshot.map(process, batched=True, remove_columns=snapshot.column_names,
                                 cache_file_name=str(self.cache_dir / 'metadata' / 'processed.arrow'),
                                 load_from_cache_file=True, desc='Applying caption profile')
        logger.info(f'{self.path}: caption profile retained {len(processed)} of {len(snapshot)} '
                    'source media rows. Sources are frozen until --regenerate_cache.')
        return processed

    def validate(self):
        resolutions = self.directory_config.get('resolutions', self.dataset_config.get('resolutions', []))
        if len(resolutions) > 3:
            if is_main_process():
                print('WARNING: You have set a lot of resolutions in the dataset config. Please read the comments in the example dataset.toml file,'
                      ' and make sure you understand what this setting does. If you still want to proceed with the current configuration,'
                      ' run the script with the --i_know_what_i_am_doing flag.')
            quit()

    def _legacy_caption_settings(self):
        return {
            'caption_prefix': self.directory_config.get('caption_prefix', ''),
            # The resolved count, so the legacy shuffle_tags spelling compares equal to the
            # cache_shuffle_num it means.
            'cache_shuffle_num': self.shuffle,
            'cache_shuffle_delimiter': self.directory_config.get('cache_shuffle_delimiter', ', '),
            'skip_empty_caption': self.skip_empty_caption,
        }

    @property
    def _caption_settings_file(self):
        return self.cache_dir / f'metadata/caption_settings{self.caption_cache_suffix}.json'

    def _record_caption_settings(self):
        path = self._caption_settings_file
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self._legacy_caption_settings(), f, sort_keys=True)

    def _warn_if_caption_settings_changed(self):
        """Report a cache built under different caption settings, rather than serving it.

        Absent file means a cache written before this check existed. Nothing is known about it,
        so nothing is claimed -- staying quiet is what keeps the upgrade seamless.
        """
        path = self._caption_settings_file
        if not path.exists():
            return
        with open(path, encoding='utf-8') as f:
            previous = json.load(f)
        current = self._legacy_caption_settings()
        changed = {k: (previous.get(k, LEGACY_CAPTION_SETTINGS[k]), v)
                   for k, v in current.items() if previous.get(k, LEGACY_CAPTION_SETTINGS[k]) != v}
        if not changed:
            return
        lines = '\n'.join(f'    {k}: {was!r} -> {now!r}' for k, (was, now) in sorted(changed.items()))
        logger.warning(
            f'{self.path}: the cached captions were built with different settings, and '
            f'--trust_cache is reusing them as they are:\n{lines}\n'
            '  These settings are baked into the cached caption text, so this run will train on '
            'the OLD captions. Pass --regenerate_cache to rebuild them, or drop --trust_cache.'
        )

    def cache_metadata(self, regenerate_cache=False, trust_cache=False, load_only=False):
        if self.reuse_metadata_cache:
            if regenerate_cache:
                import uuid
                # One fresh snapshot per geometry: directories of the same source and geometry
                # (the same path under other caption settings) share it, and publishing a second
                # one would leave the first directory's profile behind in an inactive snapshot.
                refresh = 'refresh_' + uuid.uuid4().hex
                if _REFRESHED_SNAPSHOTS is not None:
                    refresh = _REFRESHED_SNAPSHOTS.setdefault(str(self.geometry_dir.resolve()), refresh)
                self.snapshot_dir = self.geometry_dir / refresh
                self.snapshot_path = self.snapshot_dir / 'source_metadata'
                self.cache_dir = self.snapshot_dir / self.profile_key
                self.cache_dir.joinpath('metadata').mkdir(parents=True, exist_ok=True)
                self.grouping_keys_json_file = self.cache_dir / 'metadata' / 'grouping_keys.json'
                self._refresh_source = True
            else:
                # The cache worker may have published a refreshed generation after this
                # object was constructed on a training rank.
                active = self.geometry_dir / 'active_snapshot.json'
                if active.exists():
                    directory = self.geometry_dir / json.loads(active.read_text())['directory']
                    if not directory.resolve().is_relative_to(self.geometry_dir.resolve()):
                        raise ValueError('Source metadata generation must remain inside its cache root')
                    self.snapshot_dir = directory
                    self.snapshot_path = directory / 'source_metadata'
                    self.cache_dir = directory / self.profile_key
                    self.cache_dir.joinpath('metadata').mkdir(parents=True, exist_ok=True)
                    self.grouping_keys_json_file = self.cache_dir / 'metadata' / 'grouping_keys.json'
            trust_cache = True
        elif trust_cache and not load_only and (stale := self._legacy_grouping_is_stale()):
            # --trust_cache would serve the old grouping as it is: the media scan is redone, as
            # it is on every run without --trust_cache.
            print(f'{self.path}: {stale} Rebuilding it.')
            trust_cache = False
            self._remove_legacy_bucket_caches()
        def check_grouped_metadata():
            all_grouped_metadata_exists = False
            unique_grouping_keys = None
            if self.grouping_keys_json_file.exists():
                with open(self.grouping_keys_json_file) as f:
                    unique_grouping_keys = json.load(f)
                if self.use_size_buckets and not all(len(key) == 3 for key in unique_grouping_keys):
                    # Using size buckets but have AR keys.
                    return False, unique_grouping_keys
                elif not self.use_size_buckets and not all(len(key) == 2 for key in unique_grouping_keys):
                    # Using AR buckets but have size bucket keys
                    return False, unique_grouping_keys
                all_grouped_metadata_exists = all(
                    (self.cache_dir / f'metadata/grouped_metadata_{bucket_suffix(key)}{self.caption_cache_suffix}').exists()
                    for key in unique_grouping_keys
                )
            return all_grouped_metadata_exists, unique_grouping_keys

        # Check if all the grouped metadata datasets exist. If so, we can directly load them.
        all_grouped_metadata_exists, unique_grouping_keys = check_grouped_metadata()
        if load_only:
            # Written by the caching process, maybe on another machine, whose files a network volume shows a little later.
            deadline = time.monotonic() + (60 if torch.distributed.is_initialized() else 0)
            while not all_grouped_metadata_exists and time.monotonic() < deadline:
                time.sleep(1)
                all_grouped_metadata_exists, unique_grouping_keys = check_grouped_metadata()
            if not all_grouped_metadata_exists:
                raise RuntimeError(f'{socket.gethostname()} does not see the metadata cached for {self.path} in {self.cache_dir}. '
                                   'Every node must have the same dataset config, and read and write the caches (cache_path, or '
                                   'the dataset directories) on a volume they share')
        if regenerate_cache or not all_grouped_metadata_exists or not trust_cache:
            # Otherwise, need to compute the ungrouped metadata and then group.
            print('Grouped metadata is not cached. Computing ungrouped metadata and then grouping.')
            unique_grouping_keys = self._group_metadata_and_save_to_disk(regenerate_cache=regenerate_cache, trust_cache=trust_cache)
            self._record_caption_settings()
        else:
            print('Found grouped metadata cache. Directly loading it.')
            self._warn_if_caption_settings_changed()
            if not self.reuse_metadata_cache and not self._bucketing_file().exists():
                # Grouped before the buckets were recorded, by buckets that fit these: recorded
                # now, so a later change of the buckets is seen. A read-only cache still loads.
                try:
                    self._record_bucketing()
                except OSError as e:
                    logger.warning(f'{self.path}: could not record the buckets of the cached metadata: {e}')

        if self.require_non_latin_caption is not None and not unique_grouping_keys:
            logger.warning(
                f'{self.path}: no media remain after require_non_latin_caption='
                f'{self.require_non_latin_caption} and metadata validation.'
            )

        for grouping_key in unique_grouping_keys:
            grouped_cache_dir = self.cache_dir / f'metadata/grouped_metadata_{bucket_suffix(grouping_key)}{self.caption_cache_suffix}'
            print(f'Loading grouped metadata with grouping key {grouping_key}')
            metadata = datasets.load_from_disk(str(grouped_cache_dir))
            if self.use_size_buckets:
                assert len(grouping_key) == 3
                self.size_bucket_datasets.append(
                    SizeBucketDataset(
                        metadata,
                        self.directory_config,
                        # A key read back from grouping_keys.json is a list, and Dataset.post_init
                        # groups buckets in a dict keyed by it.
                        tuple(grouping_key),
                        self.cache_dir,
                        self,
                    )
                )
            else:
                self.ar_bucket_datasets.append(
                    ARBucketDataset(
                        grouping_key,
                        self.resolutions,
                        metadata,
                        self.directory_config,
                        self.cache_dir,
                        self.round_to_multiple,
                        self,
                    )
                )
        if self.layout_rewriter is not None:
            self._report_layout_captions()
        if self.tag_balance is not None and (self.tag_balance_scope == 'directory' or not self._tag_pool_owned):
            self._load_tag_repeats()

    def _report_layout_captions(self):
        if not is_main_process():
            return
        # Counted per image: cache_shuffle_num repeats each caption, which is not the user's count.
        total = layout = 0
        for bucket in self.bucket_datasets():
            bucket_total, bucket_layout = _layout_caption_counts(bucket.metadata_dataset)
            total += bucket_total
            layout += bucket_layout
        if layout:
            field = {'moss_image': 'summary.caption (gen_brief in the scene/element schema)',
                     'moss_image_centered': 'summary.caption (gen_brief in the scene/element schema)',
                     'ideogram4': 'high_level_description (high_level_instruction in an Ideogram 4.6 edit caption)'}[self.layout_caption_format]
            print(f'{self.path}: {layout} of {total} images have {self.layout_caption_format} layout (JSON) captions: '
                  f'their boxes are rewritten for each bucket, caption_prefix goes into {field}, and tag '
                  f'shuffling, tag dropout, multiline splitting and non-Latin line removal skip them.')

    def _group_metadata_and_save_to_disk(self, regenerate_cache=False, trust_cache=False):
        if not self.reuse_metadata_cache:
            # Until the grouping is complete, the ungrouped metadata and the grouped datasets may
            # be from this scan or the last one: a run killed meanwhile must not be trusted.
            self._record_bucketing({'incomplete': True})
        metadata_dataset = self._get_ungrouped_metadata(regenerate_cache=regenerate_cache, trust_cache=trust_cache)
        to_bucket = (self._ar_buckets_from_images(metadata_dataset)
                     if not self.use_size_buckets and self.ars is None else None)
        grouped_metadata = defaultdict(lambda: defaultdict(list))
        unique_grouping_keys = set()
        for example in tqdm(metadata_dataset, desc='Grouping examples'):
            if self.use_size_buckets:
                grouping_key = tuple(example['size_bucket'])
            else:
                grouping_key = example['ar_bucket']
                if to_bucket is not None:
                    example['ar_bucket'] = [to_bucket(grouping_key[0]), grouping_key[1]]
                    grouping_key = example['ar_bucket']
                grouping_key = (grouping_key[0], int(grouping_key[1]))
            unique_grouping_keys.add(grouping_key)
            d = grouped_metadata[grouping_key]
            for k, v in example.items():
                d[k].append(v)
        unique_grouping_keys = list(unique_grouping_keys)

        if self.use_size_buckets:
            fingerprints = {}
            for size_bucket, metadata in grouped_metadata.items():
                metadata = datasets.Dataset.from_dict(metadata)
                grouped_cache_dir = self.cache_dir / f'metadata/grouped_metadata_{bucket_suffix(size_bucket)}{self.caption_cache_suffix}'
                metadata.save_to_disk(str(grouped_cache_dir))
                fingerprints[bucket_suffix(size_bucket)] = metadata._fingerprint
        else:
            for ar_bucket, metadata in grouped_metadata.items():
                metadata = datasets.Dataset.from_dict(metadata)
                grouped_cache_dir = self.cache_dir / f'metadata/grouped_metadata_{bucket_suffix(ar_bucket)}{self.caption_cache_suffix}'
                metadata.save_to_disk(str(grouped_cache_dir))

        with open(self.grouping_keys_json_file, 'w') as f:
            json.dump(unique_grouping_keys, f)
        if self.use_size_buckets:
            marker = self.cache_dir / f'metadata/size_bucket_matching{self.caption_cache_suffix}.json'
            with open(marker, 'w') as f:
                json.dump({'size_bucket_matching': 2, 'grouped': fingerprints}, f)
        if not self.reuse_metadata_cache:
            self._record_bucketing()

        return unique_grouping_keys

    def _remove_legacy_bucket_caches(self):
        """This caption profile's caches made from a grouping: --trust_cache would load them over a
        new one. The buckets' iteration orders index their old rows, and the AR buckets' copies
        per resolution hold their old images. Removed before a regrouping, so an interrupted one
        removes them again."""
        for name in legacy_iteration_order_names(self.caption_cache_suffix):
            for iteration_order in self.cache_dir.glob(f'cache_*/{name}'):
                shutil.rmtree(iteration_order)
        tag = legacy_copy_tag(self.caption_cache_suffix)
        for copy in self.cache_dir.glob(f'ar_frames_*/metadata/metadata_*{tag}.arrow'):
            copy.unlink()

    def _bucketing(self):
        """What decides each image's bucket in the metadata scan: a video's frame count is
        converted to the model's framerate."""
        if self.use_size_buckets:
            return {'size_buckets': self.size_buckets.tolist(), 'framerate': self.framerate}
        return {'ars': self._ar_bucket_setting(), 'frame_buckets': self.frame_buckets.tolist(),
                'framerate': self.framerate}

    def _bucketing_file(self):
        return self.cache_dir / f'metadata/bucketing{self.caption_cache_suffix}.json'

    def _record_bucketing(self, record=None):
        path = self._bucketing_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f'.{path.name}.{socket.gethostname()}-{os.getpid()}.tmp')
        with open(temporary, 'w') as f:
            json.dump(self._bucketing() if record is None else record, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        fsync_dir(path.parent)

    def _legacy_grouping_is_stale(self):
        """Why the legacy grouped metadata does not fit this dataset's buckets, or None. Both the
        ungrouped metadata and the grouping hold each image's bucket, and --trust_cache loads them
        without looking."""
        metadata_dir = self.cache_dir / 'metadata'
        if self.use_size_buckets and not self.size_buckets_matched_before \
                and not size_bucket_matching_is_current(metadata_dir, self.caption_cache_suffix):
            # Grouped before the size bucket fix: some images are in the wrong bucket.
            return 'the cached metadata predates the size_buckets matching fix.'
        try:
            recorded = json.loads(self._bucketing_file().read_text())
        except FileNotFoundError:
            recorded = None
        except ValueError:
            return 'the record of the buckets the cached metadata was grouped by is unreadable.'
        if recorded is not None:
            if recorded == {'incomplete': True}:
                return 'the last metadata scan was interrupted.'
            if recorded != self._bucketing():
                return 'the cached metadata was grouped by other buckets than these.'
            return None
        if not self.use_size_buckets and self.ars is None:
            # Buckets made from the images are always recorded.
            return 'the buckets the cached metadata was grouped by were not recorded.'
        # Grouped before the buckets were recorded: a bucket these settings never make shows
        # they changed. New buckets that happen to include all the old ones go unseen.
        try:
            keys = json.loads(self.grouping_keys_json_file.read_text())
        except (FileNotFoundError, ValueError):
            return None
        for key in keys:
            if self.use_size_buckets:
                fits = len(key) == 3 and list(key) in self.size_buckets.tolist()
            else:
                fits = (len(key) == 2 and key[1] in self.frame_buckets.tolist()
                        and bool(np.isclose(self.ars, key[0], rtol=0, atol=1e-6).any()))
            if not fits:
                return f'the cached metadata was grouped by other buckets than these ({key} is not one of them).'
        return None

    def _write_intermediate_metadata(self, regenerate_cache, trust_cache):
        """The listing of the directory with the captions of captions.json (legacy, reuse_metadata_cache = false):
        written unless it is there and trusted. Returns where it is."""
        metadata_cache_file_1 = self.cache_dir / 'metadata/metadata_intermediate'
        if regenerate_cache or not metadata_cache_file_1.exists() or not trust_cache:
            print('Intermediate metadata is not cached. Enumerating all files.')
            listing_dir = None
            if self.is_table:
                metadata_dataset, listing_dir = self._table_listing()
            else:
                # One listing, and no stat per file: os.scandir tells files apart and the caption
                # files are looked up in it. A stat per entry and an exists() per image, one after
                # the other, took hours for millions of images on network storage.
                files = []
                caption_names = {}
                with os.scandir(self.path) as entries:
                    for entry in entries:
                        if entry.name.endswith('.txt'):
                            caption_names[entry.name] = entry.is_symlink()
                        if is_file(entry) and Path(entry.name).suffix not in NON_MEDIA_SUFFIXES:
                            files.append(self.path / entry.name)
                # deterministic order
                files.sort()

                def caption_exists(caption_file):
                    symlink = caption_names.get(caption_file.name)
                    if symlink is None:
                        # A filesystem that ignores case (CIFS, exFAT, Windows, macOS) finds X.TXT
                        # for x.txt. This only costs a stat for media without a caption.
                        return os.path.exists(caption_file)
                    return not symlink or os.path.exists(caption_file)

                # Mask can have any extension, it just needs to have the same stem as the image.
                mask_file_stems = _files_by_stem(self.mask_path) if self.mask_path is not None else {}
                control_file_stems = _files_by_stem(self.control_path) if self.control_path is not None else {}
                control_extra_stems = [_files_by_stem(path) for path in self.control_extra_paths]

                def process_file(file):
                    if file.suffix != '.tar':
                        return [(None, str(file))]
                    with tarfile.TarFile(file) as tar_f:
                        return [(str(file), name) for name in tar_f.getnames()]

                captions_json = self.path / CAPTIONS_JSON_FILE
                has_captions_json = captions_json.exists()

                image_specs = []
                caption_files = []
                mask_files = []
                control_files = []
                control_extra_files = []
                absent = Counter()
                for file in tqdm(files):
                    for image_spec in process_file(file):
                        image_file = Path(image_spec[1])
                        caption_file = image_file.with_suffix('.txt')
                        # A tar member's caption is looked for where it always was.
                        if has_captions_json or not (caption_exists(caption_file) if image_spec[0] is None
                                                     else os.path.exists(caption_file)):
                            caption_file = ''
                        image_specs.append(image_spec)
                        caption_files.append(str(caption_file))
                        # mask
                        if image_file.stem in mask_file_stems:
                            mask_files.append(str(mask_file_stems[image_file.stem]))
                        elif self.default_mask_file is not None:
                            mask_files.append(str(self.default_mask_file))
                        else:
                            if self.mask_path is not None:
                                logger.warning(f'No mask file was found for image {image_file}, not using mask.')
                            mask_files.append(None)
                        # control (e.g. Flux Kontext)
                        if self.control_path:
                            if image_file.stem not in control_file_stems:
                                raise RuntimeError(f'No control file exists for image {image_file}')
                            control_files.append(str(control_file_stems[image_file.stem]))
                            extras = []
                            for number, stems in enumerate(control_extra_stems, 2):
                                if image_file.stem in stems:
                                    extras.append(str(stems[image_file.stem]))
                                elif self.allow_missing_controls:
                                    extras.append(ABSENT_CONTROL)
                                    absent[number] += 1
                                else:
                                    raise RuntimeError(f'No control_path_{number} file exists for image {image_file}')
                            control_extra_files.append(extras)
                assert len(image_specs) > 0, f'Directory {self.path} had no images/videos!'
                if absent:
                    # A typo in a file name would otherwise quietly turn a reference off, so say how many are missing.
                    left_out = ', '.join(f'control_path_{number}: {count}' for number, count in sorted(absent.items()))
                    print(f'{self.path}: images without a reference file (trained with fewer references): {left_out} '
                          f'of {len(image_specs)}')

                d = {'image_spec': image_specs, 'caption_file': caption_files, 'mask_file': mask_files}
                if self.control_path:
                    d['control_file'] = control_files
                    if self.control_extra_paths:
                        d['control_extra_file'] = control_extra_files
                metadata_dataset = datasets.Dataset.from_dict(d)

                if captions_json.exists():
                    print('Loading captions JSON')
                    with open(captions_json, encoding='utf-8-sig') as f:
                        caption_data = json.load(f)

                    def add_captions(example):
                        tar_file, image_file = example['image_spec']
                        if tar_file is None:
                            image_file = os.path.basename(image_file)
                        captions = caption_data.get(image_file, None)
                        if captions is None:
                            logger.warning(f'Image file {image_file} does not have an entry in captions.json')
                        else:
                            assert isinstance(captions, list), 'captions.json must contain lists of captions'
                        return {'caption': captions}

                    metadata_dataset = metadata_dataset.map(
                        add_captions,
                        cache_file_name=str(self.cache_dir / 'metadata/metadata_with_captions.arrow'),
                        load_from_cache_file=(not regenerate_cache and trust_cache),
                        desc='Adding captions',
                    )
                    del caption_data

            # Shuffle the data. Use a deterministic seed, so the dataset is identical on all processes.
            # Seed is based on the hash of the directory path, so that if directories have the same set of images, they are shuffled differently.
            seed = seed_from_hash(self.path)
            if self.shuffle_metadata:
                metadata_dataset = metadata_dataset.shuffle(seed=seed)
            print('Saving intermediate metadata dataset.')
            metadata_dataset.save_to_disk(str(metadata_cache_file_1))
            # Need to delete and load from disk, or else the map() call below is extremely slow to launch worker processes
            # and they use huge amounts of memory. Probably because this dataset is in memory?
            del metadata_dataset
            if listing_dir is not None:
                shutil.rmtree(listing_dir, ignore_errors=True)

        return metadata_cache_file_1

    def _table_listing(self):
        """The intermediate metadata of a table directory (utils/table_source.py iter_listing), and the scratch
        folder that holds it until it is saved. Written as it is read: a list per column of a billion rows does
        not fit in memory."""
        source = table_source.TableSource(self.directory_config['table'], self.directory_config.get('table_columns'))
        count = 0 if self.control_path is None else 1 + len(self.control_extra_paths)
        absent = Counter()
        default_mask = None if self.default_mask_file is None else str(self.default_mask_file)
        features = {
            'image_spec': datasets.Sequence(datasets.Value('string')),
            'caption_file': datasets.Value('string'),
            'caption': datasets.Sequence(datasets.Value('string')),
            'mask_file': datasets.Value('string'),
            **{'_' + name: datasets.Value('float64') for name in table_source.SIZE_COLUMNS},
        }
        if count:
            features['control_file'] = datasets.Value('string')
            if count > 1:
                features['control_extra_file'] = datasets.Sequence(datasets.Value('string'))

        def generate():
            for row in table_source.iter_listing(source, VIDEO_EXTENSIONS, count, self.allow_missing_controls,
                                                 ABSENT_CONTROL, absent):
                if row['mask_file'] is None:
                    row['mask_file'] = default_mask
                yield row

        if not any(table_source.table_file(file).num_rows for file in source.files):
            raise RuntimeError(f'Table {self.path} has no rows')
        (self.cache_dir / 'metadata').mkdir(parents=True, exist_ok=True)
        listing_dir = Path(tempfile.mkdtemp(prefix='table_listing_', dir=self.cache_dir / 'metadata'))
        try:
            metadata_dataset = datasets.Dataset.from_generator(
                generate, features=datasets.Features(features), cache_dir=str(listing_dir),
                fingerprint=Hasher.hash([self.directory_config['_table_identity'], count,
                                         self.allow_missing_controls, default_mask, sorted(source.column_map.items())]))
        except datasets.exceptions.DatasetGenerationError as e:
            shutil.rmtree(listing_dir, ignore_errors=True)
            # The table's own error (a row with no media, too few references), not the generator's wrapper.
            cause = e.__cause__ or e.__context__
            if isinstance(cause, (RuntimeError, ValueError)):
                raise cause from None
            raise
        except BaseException:
            shutil.rmtree(listing_dir, ignore_errors=True)
            raise
        if absent:
            left_out = ', '.join(f'reference {number}: {n}' for number, n in sorted(absent.items()))
            print(f'{self.path}: rows with fewer reference images (trained with fewer references): {left_out} '
                  f'of {len(metadata_dataset)}')
        return metadata_dataset, listing_dir

    def _get_ungrouped_metadata(self, regenerate_cache=False, trust_cache=False):
        if self.reuse_metadata_cache:
            return self._profile_metadata()
        # This method caches some intermediate datasets so we don't have to enumerate all the files each time.
        metadata_cache_file_1 = self._write_intermediate_metadata(regenerate_cache, trust_cache)
        metadata_cache_file_2 = self.cache_dir / f'metadata/metadata{self.caption_cache_suffix}.arrow'

        print('Loading intermediate metadata dataset.')
        metadata_dataset = datasets.load_from_disk(str(metadata_cache_file_1))

        metadata_map_fn = _rows_in_threads(self._metadata_map_fn(), METADATA_READ_THREADS)
        print('Caching ungrouped metadata.')
        input_rows = len(metadata_dataset)
        metadata_dataset = metadata_dataset.map(
            metadata_map_fn,
            cache_file_name=str(metadata_cache_file_2),
            load_from_cache_file=(not regenerate_cache and trust_cache),
            batched=True,
            batch_size=8 * max(METADATA_READ_THREADS, 1),
            # None, not 1: datasets still starts a worker process for num_proc=1.
            num_proc=NUM_PROC if NUM_PROC > 1 else None,
            remove_columns=metadata_dataset.column_names,
        )
        if self.require_non_latin_caption is not None:
            logger.info(
                f'{self.path}: require_non_latin_caption={self.require_non_latin_caption}; '
                f'retained {len(metadata_dataset)} of {input_rows} media rows, '
                f'skipped {input_rows - len(metadata_dataset)} by caption selection or metadata validation.'
            )
        return metadata_dataset

    def _pixel_augment(self, directory_config, dataset_config, on_the_fly_media, augment, eval_dataset=False):
        """OnTheFlyMediaDataset's random_crop / random_flip for this directory. They need the images decoded
        again every pass, so they apply with [model] cache_latents = false only; anywhere else they are ignored,
        said so. A crop or flip also moves what a layout caption's boxes point at, so those datasets ignore them."""
        where = directory_config['path']
        wanted = {}
        for key in ('random_crop', 'random_flip'):
            value = directory_config.get(key, dataset_config.get(key, False))
            if not isinstance(value, bool):
                raise ValueError(f'{where}: {key} must be true or false, got {value!r}.')
            if value:
                wanted[key] = value
        if not wanted:
            return {}
        names = ' and '.join(wanted)
        if not augment:
            if eval_dataset:
                warn_ignored(f'{where}: {names} ignored: an eval dataset is the same set of crops every time it runs.')
            return {}
        if on_the_fly_media is None:
            warn_ignored(f'{where}: {names} ignored: they apply when the latents are encoded while training '
                         '([model] cache_latents = false).')
            return {}
        if on_the_fly_media[1] is not None:
            warn_ignored(f'{where}: {names} ignored: this model encodes its images in the data loader workers, '
                         'which do not augment them.')
            return {}
        if self.layout_rewriter is not None:
            warn_ignored(f'{where}: {names} ignored: the boxes of a layout caption are written for the centered, '
                         'unflipped image.')
            return {}
        if 'random_flip' in wanted and 'control_path' in directory_config:
            # The text encoder reads the control image from its file, unflipped, and the cached or per batch
            # embeddings would then disagree with the flipped reference latents.
            warn_ignored(f'{where}: random_flip ignored: this directory has control images, which the text '
                         'encoder reads unflipped.')
            del wanted['random_flip']
        if 'random_crop' in wanted and not accepted(on_the_fly_media[0], centering=None):
            warn_ignored(f'{where}: random_crop ignored: this model\'s image preprocessing always crops the middle.')
            del wanted['random_crop']
        return wanted

    def _set_defaults(self, directory_config, dataset_config):
        directory_config.setdefault('reuse_metadata_cache', dataset_config.get('reuse_metadata_cache', True))
        if not isinstance(directory_config['reuse_metadata_cache'], bool):
            raise ValueError('reuse_metadata_cache must be a boolean')
        directory_config.setdefault('require_non_latin_caption', dataset_config.get('require_non_latin_caption', None))
        validate_non_latin_caption_requirement(directory_config['require_non_latin_caption'])
        directory_config.setdefault('enable_remove_non_latin', dataset_config.get('enable_remove_non_latin', False))
        if not isinstance(directory_config['enable_remove_non_latin'], bool):
            raise ValueError('enable_remove_non_latin must be a boolean')
        if 'caption_dropout_rate' not in directory_config and 'caption_dropout_rate' in dataset_config:
            directory_config['caption_dropout_rate'] = dataset_config['caption_dropout_rate']
        if 'caption_dropout_rate' in directory_config:
            validate_caption_dropout_rate(directory_config['caption_dropout_rate'])
        directory_config.setdefault('enable_ar_bucket', dataset_config.get('enable_ar_bucket', False))
        directory_config.setdefault('shuffle_tags', dataset_config.get('shuffle_tags', False))
        directory_config.setdefault('caption_prefix', dataset_config.get('caption_prefix', ''))
        directory_config.setdefault('num_repeats', dataset_config.get('num_repeats', 1))
        directory_config.setdefault('shuffle_metadata', dataset_config.get('shuffle_metadata', True))

    def _metadata_map_fn(self):
        def fn(example):
            empty_return = {'image_spec': [], 'mask_file': [], 'caption': [], 'ar_bucket': [], 'size_bucket': [], 'is_video': []}
            if self.control_path:
                empty_return['control_file'] = []
                if self.control_extra_paths:
                    empty_return['control_extra_file'] = []
            # batch size always 1
            caption_file = example['caption_file'][0]
            image_spec = example['image_spec'][0]
            image_file = Path(image_spec[1])
            captions = None
            if 'caption' in example:
                # Already put in dataset from captions.json file.
                captions = example['caption'][0]
            if captions is None and caption_file:
                captions = read_caption_file(Path(caption_file), self.multiline_captions,
                                             self.enable_remove_non_latin,
                                             layout_captions=self.layout_rewriter is not None)
            if not captions:
                captions = None
            if captions is None:
                if self.skip_empty_caption:
                    logger.warning(f'Cound not find caption for {image_file}. Skipping image.')
                    return empty_return
                else:
                    logger.warning(f'Cound not find caption for {image_file}. Using empty caption.')
                    captions = ['']
            if not caption_matches_non_latin_requirement(
                    captions, self.require_non_latin_caption, self.prefix_tag_caption):
                logger.debug(f'Skipping {image_file}: require_non_latin_caption={self.require_non_latin_caption}')
                return empty_return
            captions = limit_captions(captions, self.max_cached_captions,
                                      seed_from_hash((self.path, image_spec, 'max_cached_captions')))
            if self.augment_at_runtime:
                # Keep the captions exactly as they are on disk, marker included, and expand to
                # the same number of variants cache_shuffle_num would have produced so the
                # epoch length is unchanged. __getitem__ augments each access, so the variants
                # differ every pass instead of being frozen here.
                captions = [c for c in captions for _ in range(max(self.shuffle, 1))]
            else:
                captions = shuffle_captions(
                    captions,
                    self.shuffle,
                    self.shuffle_delimiter,
                    self.directory_config['caption_prefix'],
                    self.prefix_tag_caption,
                    self.tag_dropout_rate,
                    # Seeded per image so the frozen variants and text-cache inputs are
                    # identical on every launch. Image latents fingerprint other columns only.
                    seed=seed_from_hash((self.path, image_spec)),
                    enable_remove_non_latin=self.enable_remove_non_latin,
                    layout_captions=self.layout_rewriter is not None,
                )
            stored = self._stored_size(example, image_file)
            if stored is not None:
                width, height, frames = stored
            else:
                in_table = table_source.is_table_file(image_spec[0])
                if image_spec[0] is None or in_table:
                    tar_f, lock = None, contextlib.nullcontext()
                else:
                    tar_f, lock = _shared_tarfile(image_spec[0])
                # A tar member is read under its tar's lock, from extractfile to close.
                with lock:
                    if in_table:
                        try:
                            filepath_or_file = table_source.open_member(image_spec)
                        except Exception as e:
                            # A cell with no bytes is skipped like a file that cannot be opened.
                            logger.warning(f'Media file {image_file} could not be opened. Skipping. The exception was: {e}')
                            return empty_return
                    elif tar_f is None:
                        filepath_or_file = str(image_file)
                    else:
                        # as_posix(), not str(): a tar member name always uses forward slashes and
                        # extractfile matches it literally, so str() on a Path looks up a name with
                        # backslashes on Windows and raises KeyError for any member in a subdirectory.
                        filepath_or_file = tar_f.extractfile(image_file.as_posix())

                    if image_file.suffix == '.webp':
                        # Make sure this this object stays alive so it doesn't close the file on us.
                        reader = imageio.get_reader(filepath_or_file)
                        frames = reader.get_length()
                        if frames > 1:
                            raise NotImplementedError('WebP videos are not supported.')
                    try:
                        if image_file.suffix in VIDEO_EXTENSIONS:
                            comfy_video = InputImpl.VideoFromFile(filepath_or_file)
                            if image_file.suffix.lower() == '.mkv':
                                # Can't get number of frames (it would show as 0) unless we actually load the video tensor.
                                # One decode at a time per process, as before reads ran in threads:
                                # a whole video is in memory meanwhile.
                                with _process_lock('mkv'):
                                    components = comfy_video.get_components()
                                source_frames, height, width, _ = components.images.shape
                            else:
                                width, height = comfy_video.get_dimensions()
                                source_frames = comfy_video.get_frame_count()
                            source_fps = float(comfy_video.get_frame_rate())

                            assert self.framerate is not None, "Need model framerate but don't have it. This shouldn't happen. Is the framerate attribute on the model set?"
                            frames = int(source_frames * self.framerate / source_fps)
                        else:
                            pil_img = Image.open(filepath_or_file)
                            width, height = pil_img.size
                            frames = 1
                    except Exception as e:
                        logger.warning(f'Media file {image_file} could not be opened. Skipping. The exception was: {e}')
                        return empty_return
                    finally:
                        if hasattr(filepath_or_file, 'close'):
                            filepath_or_file.close()

            is_video = (frames > 1)
            log_ar = np.log(width / height)

            if self.use_size_buckets:
                size_bucket = self._find_closest_size_bucket(log_ar, frames, is_video)
                if size_bucket is None:
                    print(f'video with frames={frames} is being skipped because it is too short')
                    return empty_return
                ar_bucket = None
            else:
                ar_bucket = self._find_closest_ar_bucket(log_ar, frames, is_video)
                if ar_bucket is None:
                    print(f'video with frames={frames} is being skipped because it is too short')
                    return empty_return
                size_bucket = None

            ret = {
                'image_spec': [image_spec],
                'mask_file': [example['mask_file'][0]],
                'caption': [captions],
                'ar_bucket': [ar_bucket],
                'size_bucket': [size_bucket],
                'is_video': [is_video],
            }
            if self.control_path:
                ret['control_file'] = [example['control_file'][0]]
                if self.control_extra_paths:
                    ret['control_extra_file'] = [example['control_extra_file'][0]]
            return ret

        return fn

    def _stored_size(self, example, image_file):
        """(width, height, frames) of a table row from its width / height (and frames / fps for a video) columns,
        so the metadata scan does not decode it; None when the table does not give them all."""
        if '_width' not in example:
            return None
        width, height = example['_width'][0], example['_height'][0]
        # Written as not (x > 0): a missing number from pandas is NaN, which compares False with everything.
        if width is None or height is None or not (width > 0 and height > 0):
            return None
        if image_file.suffix not in VIDEO_EXTENSIONS:
            return int(width), int(height), 1
        source_frames, source_fps = example['_frames'][0], example['_fps'][0]
        if source_frames is None or source_fps is None or not (source_fps > 0) or source_frames != source_frames:
            return None
        assert self.framerate is not None, "Need model framerate but don't have it. This shouldn't happen. Is the framerate attribute on the model set?"
        return int(width), int(height), int(source_frames * self.framerate / source_fps)

    def _find_closest_ar_bucket(self, log_ar, frames, is_video):
        # Best AR bucket is the one with the smallest AR difference in log space. With buckets made
        # from the images, the image's own aspect ratio until they are (_ar_buckets_from_images).
        i = None if self.ars is None else np.argmin(np.abs(log_ar - self.log_ars))
        # find closest frame bucket where the number of frames is greater than or equal to the bucket
        diffs = frames - self.frame_buckets
        positive_diffs = diffs[diffs >= 0]
        if len(positive_diffs) == 0:
            # video not long enough to find any valid frame bucket
            return None
        j = np.argmin(positive_diffs)
        if is_video and self.frame_buckets[j] == 1:
            # don't let video be mapped to the image frame bucket
            return None
        ar_bucket = (math.exp(log_ar) if i is None else self.ars[i], self.frame_buckets[j])
        return ar_bucket

    def _find_closest_size_bucket(self, log_ar, frames, is_video):
        # Best AR bucket is the one with the smallest AR difference in log space.
        ar_diffs = np.abs(log_ar - self.size_bucket_log_ars)
        candidate_size_buckets = self.size_buckets[np.argsort(ar_diffs, kind='stable')]
        # Find closest size bucket where the number of frames is greater than or equal to the bucket.
        # self.size_buckets was already sorted longest -> shortest frame length
        found = False
        for size_bucket in candidate_size_buckets:
            if is_video and size_bucket[-1] == 1:
                # don't let video be mapped to the image frame bucket
                continue
            if frames >= size_bucket[-1]:
                found = True
                break
        if not found:
            # video not long enough to find any valid frame bucket
            return None
        return size_bucket

    def _process_user_provided_ars(self, ars):
        ar_buckets = []
        for ar in ars:
            if isinstance(ar, (tuple, list)):
                assert len(ar) == 2
                ar = ar[0] / ar[1]
            ar_buckets.append(ar)
        return ar_buckets

    def _process_user_provided_resolutions(self, resolutions):
        result = []
        for res in resolutions:
            if isinstance(res, (tuple, list)):
                assert len(res) == 2
                res = math.sqrt(res[0] * res[1])
            result.append(res)
        return result

    def cached_masks(self):
        """For each size bucket, which samples have their cached data (SizeBucketDataset.cached_mask);
        empty unless one of the two options is set."""
        if not (self.use_cached_latents_only or self.use_cached_embeddings_only):
            return []
        return [ds.cached_mask() for ds in self.get_size_bucket_datasets()]

    def apply_cached_masks(self, masks):
        """Drop the samples whose cached data is missing (masks from cached_masks(), agreed across
        ranks) and say how many are left."""
        if not (self.use_cached_latents_only or self.use_cached_embeddings_only):
            return
        kept = total = 0
        buckets = self.get_size_bucket_datasets()
        assert len(buckets) == len(masks), (len(buckets), len(masks))
        for ds, mask in zip(buckets, masks):
            bucket_kept, bucket_total = ds.apply_cached_mask(mask)
            kept += bucket_kept
            total += bucket_total
        used = ' and '.join(name for name, on in (('latents', self.use_cached_latents_only),
                                                  ('text embeddings', self.use_cached_embeddings_only)) if on)
        if is_main_process():
            print(f'{self.path}: training on the cached {used} only: {kept} of {total} samples '
                  f'({100 * kept / max(total, 1):.1f}%).')
        if kept == 0:
            raise RuntimeError(f'{self.path}: no sample has its {used} cached, so there is nothing to train on. '
                               'Cache some first, or remove use_cached_latents_only / use_cached_embeddings_only.')

    def get_size_bucket_datasets(self):
        if self.use_size_buckets:
            return self.size_bucket_datasets
        result = []
        for ar_bucket_dataset in self.ar_bucket_datasets:
            result.extend(ar_bucket_dataset.get_size_bucket_datasets())
        return result

    def bucket_datasets(self):
        """The buckets caching goes through one by one, each with caches of its own: a size
        bucket, or an aspect ratio bucket with all its resolutions."""
        return self.size_bucket_datasets if self.use_size_buckets else self.ar_bucket_datasets

    def cache_latents(self, map_fn, regenerate_cache=False, trust_cache=False, caching_batch_size=1, takes=None):
        """takes(bucket) picks the buckets to cache, None all of them: with several nodes caching,
        each takes the units of work it draws (see tensor_units)."""
        buckets = [ds for ds in self.bucket_datasets() if takes is None or takes(ds)]
        if buckets and regenerate_cache and self.use_cached_latents_only:
            raise ValueError(f'{self.path}: --regenerate_cache rebuilds the latent cache and use_cached_latents_only '
                             'reads what is cached without encoding. Use one or the other.')
        if buckets:
            print(f'caching latents: {self.path}')
        for ds in buckets:
            ds.cache_latents(map_fn, regenerate_cache=regenerate_cache, trust_cache=trust_cache, caching_batch_size=caching_batch_size)

    def cache_text_embeddings(self, map_fn, i, regenerate_cache=False, caching_batch_size=1,
                              text_encoder_key='', keep_text_embedding_cache=False,
                              identity=None, require_identity=False, takes=None, uncond=True):
        """takes as in cache_latents; uncond=False leaves the empty caption's embedding, which
        the directory shares, to another node."""
        buckets = [ds for ds in self.bucket_datasets() if takes is None or takes(ds)]
        if buckets and regenerate_cache and self.use_cached_embeddings_only:
            raise ValueError(f'{self.path}: --regenerate_cache rebuilds the text embedding cache and '
                             'use_cached_embeddings_only reads what is cached without encoding. Use one or the other.')
        if buckets:
            print(f'caching text embeddings: {self.path}')
        for ds in buckets:
            ds.cache_text_embeddings(
                map_fn, i, regenerate_cache=regenerate_cache,
                caching_batch_size=caching_batch_size, text_encoder_key=text_encoder_key,
                keep_text_embedding_cache=self.keep_text_embedding_cache,
                identity=identity, require_identity=require_identity,
            )
        if not uncond:
            return
        # TODO: do this separately for is_video True and False for models that support it?
        empty_caption_ds = datasets.Dataset.from_dict({'caption': [''], 'is_video': [False], 'image_spec': [(None, None)]})
        if self.reuse_metadata_cache:
            uncond_text_embeddings_ds = tensor_profile(
                empty_caption_ds, map_fn,
                self.snapshot_dir / f'uncond_text_embeddings_{i}_{Hasher.hash([identity, text_encoder_key])}',
                sorted(empty_caption_ds.column_names), identity,
                ([(empty_caption_ds, self.legacy_cache_dir / f'uncond_text_embeddings_{i}')]
                 if self.snapshot_dir == self.geometry_dir and self.import_legacy_geometry else []),
                _map_and_cache, regenerate_cache=regenerate_cache,
                caching_batch_size=caching_batch_size, encoder_key=text_encoder_key,
                lookup_dir=self.snapshot_dir / 'tensor_lookups')
        else:
            uncond_text_embeddings_ds = _map_and_cache(
                empty_caption_ds,
                map_fn,
                cache_dir=self.cache_dir,
                cache_file_prefix=f'uncond_text_embeddings_{i}_',
                # Same reasoning as the conditional embeddings above: this is text encoder
                # output, so it must follow the text encoder rather than the latents. Left at
                # None without a key, preserving the original fingerprint.
                new_fingerprint_args=[text_encoder_key] if text_encoder_key else None,
                # Same identity as the conditional embeddings: this is the same encoder's output,
                # and a model whose key is deliberately empty (anima) would otherwise have nothing
                # distinguishing two runs with different llm_path. Its conditional embeddings would
                # rebuild while the unconditional one -- the embedding every CFG-dropped sample
                # trains against -- came back from the old encoder.
                identity=identity,
                require_identity=require_identity,
                regenerate_cache=regenerate_cache,
            )
        self.uncond_dict = uncond_text_embeddings_ds[0]
        for size_bucket_ds in self.get_size_bucket_datasets():
            size_bucket_ds.uncond_text_embeddings.append(uncond_text_embeddings_ds)


# Outermost dataset object that the caller uses. Contains multiple ConcatenatedBatchedDataset. Responsible
# for returning the correct batch for the process's data parallel rank. Calls model.prepare_inputs so the
# returned tuple of tensors is whatever the model needs.
class Dataset:
    def __init__(self, dataset_config, model, skip_dataset_validation=False,
                 batch_fill_defaults=None, batch_fill_overrides=None, augment=True):
        """augment: False for an eval dataset, which sees the same crop of the same image every time it runs
        (random_crop / random_flip with [model] cache_latents = false are for training)."""
        super().__init__()
        self.dataset_config = dataset_config
        self.model = model
        self.model_name = self.model.name
        # TODO: remove. Doing this because Wan and Cosmos-Predict2 use the same latents.
        # if self.model_name == 'wan' and len(self.model.get_text_encoders()) == 0:
        #     self.model_name = 'cosmos_predict2'
        self.post_init_called = False
        self.eval_quantile = None
        # Checked here rather than at post_init so a typo fails before the caching run, not
        # after it. batch_fill_defaults lets the eval datasets change a default without
        # restating the table; train passes nothing and gets the shipped defaults.
        self.batch_fill = resolve_batch_fill_config(
            dataset_config, batch_fill_defaults, batch_fill_overrides)
        # Before the model's checks: they count a table's reference images by its control_path keys.
        resolve_table_directories(dataset_config)
        if not skip_dataset_validation:
            self.model.model_specific_dataset_config_validation(self.dataset_config)
            max_controls = getattr(self.model, 'max_control_images', 1)
            for directory_config in dataset_config.get('directory', []):
                if max_controls == 0:
                    check_model_takes_control_images(directory_config, self.model_name)
                extras = [key for key in directory_config if re.fullmatch(r'control_path_\d+', key)]
                if extras and max_controls == 1:
                    raise ValueError(f"{', '.join(sorted(extras))} in the directory {directory_config.get('path')}: "
                                     f"{self.model_name} takes one control image per sample (control_path)")
                if extras and 1 + len(extras) > max_controls:
                    raise ValueError(f"{', '.join(sorted(extras))} in the directory {directory_config.get('path')}: "
                                     f"{self.model_name} takes at most {max_controls} control images per sample")
                extra_control_paths(directory_config)
                if 'allow_missing_controls' in directory_config:
                    self._check_allow_missing_controls(directory_config, extras)

        on_the_fly_media = None
        if getattr(self.model, 'load_media_on_the_fly', False):
            # The model has no latents worth caching (a pixel-space model's 'latents' are the
            # pixels), so the dataset decodes each image when it is drawn, in the DataLoader
            # worker. Both functions are required to be CPU-only for such a model.
            on_the_fly_media = (
                self.model.get_preprocess_media_file_fn(),
                self.model.get_call_vae_fn(self.model.get_vae()),
            )
        elif encodes_vae_in_loader(model):
            # [model] cache_latents = false: the workers decode and resize, utils/vae_on_the_fly.py encodes.
            on_the_fly_media = (self.model.get_preprocess_media_file_fn(), None)

        self.decodes_media = on_the_fly_media is not None

        # cache_text_embeddings = false on a model that cannot encode its captions itself.
        encode_text_in_loader = encodes_text_in_loader(model)
        self.directory_datasets = []
        # [[directory]] tables with `conversations = "rows.jsonl"` (image understanding and text data, for a model that
        # trains on them) are not image directories: the model builds their batches itself.
        self.conversation_sources = []
        for directory_config in dataset_config['directory']:
            if 'conversations' in directory_config:
                make_source = getattr(model, 'conversation_source', None)
                if make_source is None:
                    raise ValueError(f"the directory with conversations = {directory_config['conversations']!r}: "
                                     f'{self.model_name} has no conversation (understanding / text) training')
                given = [k for k in ('tag_balance', *DirectoryDataset.TAG_BALANCE_KEYS) if k in directory_config]
                if given:
                    warn_ignored(f"{directory_config['conversations']}: {', '.join(given)} ignored: a conversations "
                                 'table has no tag captions to balance.')
                self.conversation_sources.append(make_source(directory_config, dataset_config))
                continue
            directory_dataset = DirectoryDataset(
                directory_config,
                dataset_config,
                self.model_name,
                framerate=model.framerate,
                round_to_multiple=model.pixels_round_to_multiple,
                skip_dataset_validation=skip_dataset_validation,
                # When the model caches no text embeddings, the caption string itself is what
                # gets tokenized every step, so augmentation can happen per sample instead of
                # being frozen into the metadata. The dataset cannot work this out for itself.
                caches_text_embeddings=len(model.get_text_encoders()) > 0 and not encode_text_in_loader,
                encode_text_in_loader=encode_text_in_loader,
                # What produced the latents. Declared per model via vae_config_keys; empty for
                # a model that has not declared one, which keeps its caches exactly as before.
                vae_identity=model.vae_cache_key(),
                vae_identity_required=model.vae_identity_required(),
                on_the_fly_media=on_the_fly_media,
                layout_caption_format=getattr(model, 'layout_caption_format', None),
                control_sizing=getattr(model, 'control_sizing', None),
                augment=augment,
                eval_dataset=not augment,
            )
            directory_dataset._tag_pool_owned = True
            directory_dataset.keeps_references_on_caption_dropout = (
                directory_dataset.control_path is not None
                and getattr(model, 'keeps_references_on_caption_dropout', False))
            self.directory_datasets.append(directory_dataset)
        check_pooled_tag_balance(self.directory_datasets)
        if 'max_ar_crop' in dataset_config and not any(
                getattr(directory, 'ar_range', None) is not None and directory.ar_range['num_ar_buckets'] is None
                and not ('num_ar_buckets' in directory.directory_config or 'max_ar_crop' in directory.directory_config)
                for directory in self.directory_datasets):
            raise ValueError('max_ar_crop at the top level of the dataset config applies to no [[directory]]: each '
                             'one has enable_ar_bucket off, ar_buckets, size_buckets, or its own num_ar_buckets or '
                             'max_ar_crop')

    def ignored_read_keys(self):
        """{key: why} for those of cache_read_threads and media_decode_threads that this dataset, its metadata read, has
        nothing to do with."""
        ignored = {}
        buckets = [bucket for directory in self.directory_datasets for bucket in directory.get_size_bucket_datasets()]
        if self.decodes_media and not any(directory.caches_text_embeddings for directory in self.directory_datasets):
            ignored['cache_read_threads'] = 'neither the latents nor the text embeddings are cached'
        if not self.conversation_sources:
            if not self.decodes_media:
                ignored['media_decode_threads'] = 'the latents are cached, so no picture is decoded while training'
            elif not any(bucket.size_bucket[-1] == 1 for bucket in buckets):
                ignored['media_decode_threads'] = 'videos are decoded one at a time; dataloader_workers decodes several'
        return ignored

    def _check_allow_missing_controls(self, directory_config, extras):
        """allow_missing_controls lets an image lack its file in control_path_2, ...: it is trained with the references it
        has. Without such a directory, or for a model that always wants every reference, it is ignored with a warning."""
        where = f"the directory {directory_config.get('path')}"
        flag = directory_config['allow_missing_controls']
        if not isinstance(flag, bool):
            raise ValueError(f'allow_missing_controls in {where} must be true or false, not {flag!r}')
        if not flag:
            return
        if not extras:
            warn_ignored(f'allow_missing_controls ignored in {where}: it has no control_path_2, ...; the first reference '
                         '(control_path) is needed by every image')
            directory_config['allow_missing_controls'] = False
        elif not getattr(self.model, 'optional_control_images', False):
            warn_ignored(f'allow_missing_controls ignored in {where}: {self.model_name} wants every reference of every image')
            directory_config['allow_missing_controls'] = False

    def post_init(self, data_parallel_rank, data_parallel_world_size, per_device_batch_size: dict, gradient_accumulation_steps, per_device_batch_size_image: dict):
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_world_size = data_parallel_world_size
        global_batch_size = {size: bs * gradient_accumulation_steps * self.data_parallel_world_size for size, bs in per_device_batch_size.items()}
        global_batch_size_image = {size: bs * gradient_accumulation_steps * self.data_parallel_world_size for size, bs in per_device_batch_size_image.items()}

        # Group same size_bucket together, but never directories with control images (edit) with
        # directories without, or with another number of them: a batch is collated by the keys of its
        # first example, so a mixed batch either failed on control_latents or dropped them for every sample.
        datasets_by_size_bucket = defaultdict(list)
        for directory_dataset in self.directory_datasets:
            controls = (getattr(directory_dataset, 'control_path', None) is not None) + len(getattr(directory_dataset, 'control_extra_paths', ()))
            for size_bucket_dataset in directory_dataset.get_size_bucket_datasets():
                datasets_by_size_bucket[(size_bucket_dataset.size_bucket, controls)].append(size_bucket_dataset)
        self.buckets = []
        for datasets in datasets_by_size_bucket.values():
            self.buckets.append(ConcatenatedBatchedDataset(datasets))
        self.buckets.extend(self.conversation_sources)

        for bucket in self.buckets:
            bucket.post_init(global_batch_size, global_batch_size_image, data_parallel_rank,
                             data_parallel_world_size, batch_fill=self.batch_fill)
        self._report_batch_fill()

        iteration_order = []
        for i, bucket in enumerate(self.buckets):
            iteration_order.extend([i]*(len(bucket)))
        shuffle_with_seed(iteration_order, 0)
        cumulative_sums = [0] * len(self.buckets)
        for k, dataset_idx in enumerate(iteration_order):
            iteration_order[k] = (dataset_idx, cumulative_sums[dataset_idx])
            cumulative_sums[dataset_idx] += 1
        self.iteration_order = iteration_order
        if DEBUG:
            print(f'Dataset iteration_order: {self.iteration_order}')

        self.post_init_called = True

        if subsample_ratio := self.dataset_config.get('subsample_ratio', None):
            new_len = int(len(self) * subsample_ratio)
            self.iteration_order = self.iteration_order[:new_len]

    def _report_batch_fill(self):
        """Say what the fill did, per bucket, at startup.

        Batch fill changes how many steps an epoch has and can quietly turn a quarter of a
        batch into masked padding. Both are things someone reading a loss curve needs to know
        about beforehand, not deduce from it.
        """
        if self.batch_fill['batch_fill_strategy'] != 'fill' or not is_main_process():
            return
        reports = [b.fill_report for b in self.buckets if b.fill_report is not None]
        if not reports:
            return
        print(f"batch_fill_strategy = 'fill' (undersized_bucket = "
              f"{self.batch_fill['undersized_bucket']!r}, min_real_fraction = "
              f"{self.batch_fill['min_real_fraction']}):")
        for r in reports:
            line = (f"  bucket {r['size_bucket']}: {r['num_samples']} samples, global batch "
                    f"{r['global_batch_size']}, {r['batches_before']} -> {r['batches_after']} batches, "
                    f"+{r['num_added']} filled")
            if r['num_masked']:
                line += f", {r['num_masked']} of them masked out"
            print(line)

    def set_epoch(self, epoch):
        """Tell every bucket which epoch is starting, so the fill can rotate.

        A no-op unless batch_fill_strategy is 'fill' and fill_rotate_per_epoch is on, so the
        default path does no work and changes nothing.
        """
        for bucket in self.buckets:
            bucket.set_epoch(epoch)

    def set_pixels_needed(self, needed):
        for bucket in self.buckets:
            bucket.set_pixels_needed(needed)

    def set_for_rl(self, name='rl'):
        if self.conversation_sources:
            raise ValueError(f'[{name}] trains on images with captions: take the directories with conversations out of the '
                             'dataset')
        datasets = [dataset for bucket in self.buckets for dataset in bucket.datasets]
        for dataset in datasets:
            dataset.for_rl = True
        if any(dataset.caption_dropout_rate for dataset in datasets):
            warn_ignored(f'caption_dropout_rate ignored: with [{name}] every image is made and trained with its caption.')

    def batch_size_bucket(self, idx):
        """The size bucket, (..., width, height, frames), of the batch at idx."""
        return self.buckets[self.iteration_order[idx][0]].datasets[0].size_bucket

    def is_batch_fill_static(self):
        """True when set_epoch can never change anything, so nothing has to be rebuilt for it."""
        return all(bucket._is_static() and not getattr(bucket, 'augments_pixels', False) for bucket in self.buckets)

    def set_eval_quantile(self, quantile):
        self.eval_quantile = quantile

    def has_both_kinds(self):
        """Whether some batches have reference (control) images and others none."""
        # Of the batches there are: a bucket with too few images for one has none.
        return len({self.buckets[i].has_references for i in {i for i, _ in self.iteration_order}}) == 2

    def batch_kind(self, idx):
        """'reference' or 'no_reference': what the batch at idx is made of. One batch is one kind (see post_init)."""
        return 'reference' if self.buckets[self.iteration_order[idx][0]].has_references else 'no_reference'

    def __len__(self):
        assert self.post_init_called
        return len(self.iteration_order)

    def __getitem__(self, idx):
        assert self.post_init_called
        i, j = self.iteration_order[idx]
        bucket = self.buckets[i]
        examples_for_this_dp_rank = bucket[j]
        batch = self._collate(examples_for_this_dp_rank, mask_shape=bucket.mask_shape)
        return batch

    # Collates a list of feature dictionaries into a single dictionary of batched features.
    # Each feature can be a tensor, list, or single item.
    def _collate(self, examples, mask_shape=None):
        # Popped before the loop below, which would otherwise collate it into the batch and
        # hand it to prepare_inputs as though the model had asked for it.
        weights = [example.pop(SAMPLE_WEIGHT_KEY, 1.0) for example in examples]
        ret = {}
        for key in examples[0]:
            if key == 'mask':
                continue  # mask is handled specially below
            features = [example[key] for example in examples]
            if torch.is_tensor(features[0]):
                shape = features[0].shape
                if all(torch.is_tensor(f) and f.shape == shape for f in features):
                    # if we can form a single batched tensor, do it
                    features = torch.stack(features)
            ret[key] = features
        # Only some items in the batch might have valid mask.
        masks = [example['mask'] for example in examples]
        # See if we have any valid masks. If we do, they should all have the same shape.
        shape = None
        for mask in masks:
            if mask is not None:
                assert shape is None or mask.shape == shape
                shape = mask.shape
        if all(w == 1.0 for w in weights):
            # No batch fill, or a batch that is entirely real samples. Byte for byte the path
            # this had before batch fill existed, mask = None included, so nothing about an
            # ordinary run changes.
            if shape is not None:
                # At least one item has a mask. Need to make the None masks all 1s.
                for i, mask in enumerate(masks):
                    if mask is None:
                        masks[i] = torch.ones(shape, dtype=torch.float16)
                ret['mask'] = torch.stack(masks)
            else:
                # We can leave the batch mask as None and the loss_fn will skip masking entirely.
                ret['mask'] = None
            return ret

        # This batch holds padding, so every sample needs a mask carrying its weight -- the
        # padding's zero, and the compensating G/G_real on the rest. Reusing the existing mask
        # channel is what keeps all of this out of the eight get_loss_fn implementations: they
        # already multiply by the mask elementwise before averaging.
        #
        # A real mask's shape wins when there is one, so a synthesised mask can never disagree
        # with it. mask_shape is only the fallback for a batch where nobody supplied one, and
        # it only has to be a plausible spatial shape: every model interpolates the mask to the
        # latent size, and a constant survives that unchanged.
        if shape is None:
            shape = mask_shape
        if shape is None:
            raise RuntimeError(
                'A padded batch needs a mask shape and none could be determined. This means the '
                'size bucket had no spatial dimensions to fall back on.'
            )
        for i, (mask, weight) in enumerate(zip(masks, weights)):
            base = torch.ones(shape, dtype=torch.float16) if mask is None else mask
            # float16 to match what PreprocessMediaFile produces, so a synthesised mask and a
            # real one stack. The weight rounds to about four significant digits here, which is
            # far below the noise of bf16 training and keeps the mask at its existing size.
            masks[i] = base * weight
        ret['mask'] = torch.stack(masks)
        return ret

    @property
    def tag_repeat_digest(self):
        return [ds.tag_repeat_table.digest() if ds.tag_repeat_table is not None else None
                for ds in self.directory_datasets]

    def cache_metadata(self, regenerate_cache=False, trust_cache=False, load_only=False):
        for ds in self.directory_datasets:
            ds.cache_metadata(regenerate_cache=regenerate_cache, trust_cache=trust_cache, load_only=load_only)
        load_tag_repeats(self.directory_datasets)

    def cached_masks(self):
        """One list of bucket masks per directory (DirectoryDataset.cached_masks), flattened."""
        self._mask_counts = []
        masks = []
        for ds in self.directory_datasets:
            directory_masks = ds.cached_masks()
            self._mask_counts.append(len(directory_masks))
            masks.extend(directory_masks)
        return masks

    def apply_cached_masks(self, masks):
        start = 0
        for ds, count in zip(self.directory_datasets, self._mask_counts):
            ds.apply_cached_masks(masks[start:start + count])
            start += count

    def restrict_to_cached(self):
        """use_cached_latents_only / use_cached_embeddings_only: train on the samples with cached
        data only. DatasetManager.cache runs the two halves itself, around its error sharing."""
        self.apply_cached_masks(agree_on_kept(self.cached_masks()))

    def cache_latents(self, map_fn, regenerate_cache=False, trust_cache=False, caching_batch_size=1, takes=None):
        for ds in self.directory_datasets:
            ds.cache_latents(map_fn, regenerate_cache=regenerate_cache, trust_cache=trust_cache,
                             caching_batch_size=caching_batch_size, takes=takes)

    def cache_text_embeddings(self, map_fn, i, regenerate_cache=False, caching_batch_size=1, takes=None, uncond=True):
        text_encoder_key = getattr(self.model, 'text_encoder_cache_key', lambda _i: '')(i)
        text_encoder_identity = getattr(
            self.model, 'text_encoder_identity', lambda _i: text_encoder_key)(i)
        if (embedding_dtype := getattr(self.model, 'model_config', {}).get('text_embedding_dtype')) is not None:
            # Embeddings cached in another dtype are rebuilt; unset keeps every existing cache.
            text_encoder_key += f'|text_embedding_dtype={embedding_dtype}'
            text_encoder_identity += f'|text_embedding_dtype={embedding_dtype}'
        require_identity = getattr(self.model, 'text_encoder_requires_identity', lambda _i: False)(i)
        # What only the embeddings of a directory with reference images depend on.
        control_key = getattr(self.model, 'text_encoder_control_cache_key', lambda _i: '')(i)
        control_key = f'|{control_key}' if control_key else ''
        for ds in self.directory_datasets:
            suffix = control_key if getattr(ds, 'control_path', None) is not None else ''
            ds.cache_text_embeddings(
                map_fn, i, regenerate_cache=regenerate_cache,
                caching_batch_size=caching_batch_size, text_encoder_key=text_encoder_key + suffix,
                # Two different questions, so two calls. The fingerprint catches a change the
                # cache must react to by rebuilding; the manifest only says whose contents
                # these are. A model that keeps something out of its fingerprint, to avoid
                # moving every existing install's cache path, can still declare it here.
                identity=text_encoder_identity + suffix,
                require_identity=require_identity,
                takes=takes, uncond=uncond,
            )
        if uncond:
            # some techniques need access to the uncond
            self.model.uncond_dict = self.directory_datasets[0].uncond_dict


def _cache_fn(datasets, queue, preprocess_media_file_fn, num_text_encoders, regenerate_cache, trust_cache, caching_batch_size,
              stage='all', node=0, text_encoder=None, write_queue_mb=DEFAULT_WRITE_QUEUE_MB):
    global _write_queue_bytes
    data_wait.end_with_parent(parent.pid if (parent := parent_process()) is not None else None)
    _write_queue_bytes = int(write_queue_mb * (1 << 20))
    # Dataset map() starts a bunch of processes. Make sure torch uses a limited number of threads
    # to avoid CPU contention.
    # TODO: if we ever change Datasets map to use spawn instead of fork, this might not work.
    #torch.set_num_threads(os.cpu_count() // NUM_PROC)
    # HF Datasets map can randomly hang if this is greater than one (???)
    # See https://github.com/pytorch/pytorch/issues/10996
    # Alternatively, we could try fixing this by using spawn instead of fork.
    torch.set_num_threads(1)
    try:
        _cache_datasets(datasets, queue, preprocess_media_file_fn, num_text_encoders, regenerate_cache, trust_cache,
                        caching_batch_size, stage, node, text_encoder)
    finally:
        # Signal that we're done, also on an error: the GPU ranks stop waiting for work and global
        # rank 0 finds this process's exit code.
        queue.put(None)


def check_shared_legacy_caches(datasets):
    """Directories reading one source (a train and an eval dataset) share its legacy metadata
    cache, grouped datasets included, under one caption profile: other buckets would make each
    run regroup over the other's grouping, and other control or mask images would overwrite its rows."""
    seen, seen_files = {}, {}
    for ds in datasets:
        for directory in ds.directory_datasets:
            if directory.reuse_metadata_cache:
                continue
            key = (os.path.realpath(directory.cache_dir), directory.caption_cache_suffix)
            files = {name: str(getattr(directory, name)) for name in ('control_path', 'mask_path', 'default_mask_file')}
            files['control_extra_paths'] = [str(path) for path in directory.control_extra_paths]
            other_files = seen_files.setdefault(key, files)
            if other_files != files:
                raise ValueError(
                    f'{directory.path} is read by two dataset directories with the same caption settings and other '
                    f'control or mask images ({other_files} and {files}). With reuse_metadata_cache = false they share '
                    'one cache. Set reuse_metadata_cache = true, which keeps one for each.')
            bucketing = directory._bucketing()
            other = seen.setdefault(key, bucketing)
            if other != bucketing:
                raise ValueError(
                    f'{directory.path} is read by two dataset directories with the same caption settings and other '
                    f'buckets ({other} and {bucketing}). With reuse_metadata_cache = false they share one metadata '
                    'cache. Give them the same buckets, or set reuse_metadata_cache = true, which keeps a grouping '
                    'per bucket setting.')


def metadata_units(datasets):
    """{source directory: its DirectoryDatasets}, in the order of the dataset configs: what one
    node caches the metadata of. Directories reading the same source (a train and an eval
    dataset, or two settings of one directory) share files under it, so one node caches them one
    after the other, as a single node would."""
    units = {}
    for ds in datasets:
        for directory in ds.directory_datasets:
            # The real path: two spellings of one directory (relative, through a symlink) are
            # one set of files.
            units.setdefault(os.path.realpath(directory.path), []).append(directory)
    return units


def tensor_unit(bucket):
    """The unit of work a bucket's caches belong to: its cache directory, or with
    reuse_metadata_cache that bucket in every caption profile of its snapshot, since a profile
    caches its latents from another's. Buckets of one unit (also a train and an eval dataset
    reading the same directory) are cached by one node, one after the other, as a single node
    would."""
    directory = bucket.directory_dataset
    if getattr(directory, 'reuse_metadata_cache', False):
        return os.path.realpath(directory.snapshot_dir / bucket.cache_dir.name)
    return os.path.realpath(bucket.cache_dir)


def tensor_units(datasets):
    """Units of work (see tensor_unit), largest first: what one node caches the latents, or the
    text embeddings, of. The order is the same on every node that loads the same metadata."""
    rows = defaultdict(int)
    for ds in datasets:
        for directory in ds.directory_datasets:
            for bucket in directory.bucket_datasets():
                # An aspect ratio bucket is encoded once for each of its resolutions.
                rows[tensor_unit(bucket)] += len(bucket.metadata_dataset) * len(getattr(bucket, 'resolutions', [None]))
    return [unit for unit, count in sorted(rows.items(), key=lambda item: (-item[1], item[0]))]


def _claim(queue, pool, units):
    """The index in units of the next unit of work in pool for this node, len(units) or more once
    there is none left. Every node draws from the same counter, through a GPU rank of its node
    (see _claim_work), so a node that finishes early takes more."""
    parent_conn, child_conn = mp.Pipe(duplex=False)
    queue.put(('claim', pool, hashlib.sha256(json.dumps(units).encode()).hexdigest(), child_conn))
    return parent_conn.recv()


def _work_from_pool(queue, pool, units, work):
    count = 0
    while (index := _claim(queue, pool, list(units))) < len(units):
        unit = list(units)[index]
        print(f'{socket.gethostname()}: caching {pool} of {unit} ({index + 1} of {len(units)})')
        work(unit)
        count += 1
    print(f'{socket.gethostname()}: cached {pool} of {count} of {len(units)} on this node')


def _cache_datasets(datasets, queue, preprocess_media_file_fn, num_text_encoders, regenerate_cache, trust_cache,
                    caching_batch_size, stage='all', node=0, text_encoder=None):
    global _REFRESHED_SNAPSHOTS, _regenerate_flattened
    _REFRESHED_SNAPSHOTS = {}
    _regenerate_flattened = stage != 'text' or text_encoder == 0
    try:
        _cache_stage(datasets, queue, preprocess_media_file_fn, num_text_encoders, regenerate_cache, trust_cache,
                     caching_batch_size, stage, node, text_encoder)
    finally:
        _REFRESHED_SNAPSHOTS = None
        _regenerate_flattened = True


def _cache_stage(datasets, queue, preprocess_media_file_fn, num_text_encoders, regenerate_cache, trust_cache,
                 caching_batch_size, stage, node, text_encoder):
    """stage 'all' caches everything here, 'metadata_only' only the metadata (--metadata_only).
    With several nodes, every node runs stage 'metadata', then 'latents', then 'text' once per
    text encoder, each taking units of work from a pool all the nodes share until none is left.
    Each is a round of its own, so a GPU swaps models once, not for every unit, and no two nodes
    work on one bucket at once: the text encoders of a bucket share its flattened captions."""
    if stage == 'metadata':
        units = metadata_units(datasets)
        _work_from_pool(queue, 'metadata', units, lambda unit: [
            directory.cache_metadata(regenerate_cache=regenerate_cache, trust_cache=trust_cache)
            for directory in units[unit]])
        return
    if stage in ('latents', 'text'):
        # Cached in the 'metadata' round; what any rank loads once caching is done.
        for ds in datasets:
            ds.cache_metadata(trust_cache=True)
    else:
        for ds in datasets:
            ds.cache_metadata(regenerate_cache=regenerate_cache, trust_cache=trust_cache)
        if stage == 'metadata_only':
            return

    pipes = {}

    own_size_controls = getattr(preprocess_media_file_fn, 'preprocess_control', None) is not None

    def decoded(read, files):
        try:
            return read_or_find_broken(read, files, getattr(preprocess_media_file_fn, 'close_tars', None))
        except BrokenMedia as broken:
            raise caching_stop(broken) from None

    def latents_map_fn(example, rank):
        is_edit_dataset = ('control_file' in example)
        first_size_bucket = example['size_bucket'][0]
        tensors_and_masks = []
        image_specs = []
        captions = []
        control_tensors_and_masks = []
        for i, (image_spec, mask_path, size_bucket, caption) in enumerate(
            zip(example['image_spec'], example['mask_file'], example['size_bucket'], example['caption'])
        ):
            assert size_bucket == first_size_bucket
            files = media_files({key: example[key][i] for key in ('image_spec', 'mask_file', 'control_file',
                                                                  'control_extra_file') if key in example})
            items = decoded(lambda: preprocess_media_file_fn(image_spec, mask_path, size_bucket), files)
            tensors_and_masks.extend(items)
            image_specs.extend([image_spec] * len(items))
            captions.extend([caption] * len(items))
            if is_edit_dataset:
                assert len(items) == 1
                control_files = [example['control_file'][i]]
                if 'control_extra_file' in example:
                    control_files += example['control_extra_file'][i]
                if own_size_controls:
                    # The model sizes each reference itself; the images of a batch may differ in size, so a
                    # sample's references are a list.
                    control_tensors_and_masks.append(
                        decoded(lambda: sized_controls(preprocess_media_file_fn, control_files, size_bucket), files))
                else:
                    control_items = decoded(
                        lambda: preprocess_media_file_fn((None, control_files[0]), None, size_bucket), files)
                    assert len(control_items) == 1
                    control_tensors_and_masks.append(control_items[0])
            else:
                control_tensors_and_masks.append(None)

        if len(tensors_and_masks) == 0:
            assert not is_edit_dataset
            return {'latents': [], 'mask': [], 'image_spec': [], 'caption': []}

        caching_batch_size = len(example['image_spec'])
        results = defaultdict(list)
        for i in range(0, len(tensors_and_masks), caching_batch_size):
            tensor = torch.stack([t[0] for t in tensors_and_masks[i:i+caching_batch_size]])
            if not is_edit_dataset:
                c_tensor = None
            elif own_size_controls:
                c_tensor = control_tensors_and_masks[i:i+caching_batch_size]
            else:
                c_tensor = torch.stack([t[0] for t in control_tensors_and_masks[i:i+caching_batch_size]])
            audio_list = [t[1] for t in tensors_and_masks[i:i+caching_batch_size]]  # needs to be list because any example's audio could be None
            if rank not in pipes:
                pipes[rank] = mp.Pipe(duplex=False)
            parent_conn, child_conn = pipes[rank]
            queue.put((0, tensor, c_tensor, audio_list, child_conn))
            result = parent_conn.recv()  # dict
            for k, v in result.items():
                results[k].append(v)
        # concatenate the batches
        for k, v in results.items():
            if isinstance(v[0], list):
                # some features could be lists: [[audio1, audio2], [audio3, None]]
                results[k] = sum(v, [])
            else:
                results[k] = torch.cat(v)
        results['image_spec'] = image_specs
        results['mask'] = [t[-1] for t in tensors_and_masks]
        results['caption'] = captions
        return results

    def text_embedding_map_fn(text_encoder_idx):
        def fn(example, rank):
            if rank not in pipes:
                pipes[rank] = mp.Pipe(duplex=False)
            parent_conn, child_conn = pipes[rank]
            control_file = None
            if 'control_file' in example:
                control_file = example['control_file']
                if 'control_extra_file' in example:
                    control_file = [text_encoder_control_files({'control_file': first, 'control_extra_file': extras})
                                    for first, extras in zip(control_file, example['control_extra_file'])]
            queue.put((text_encoder_idx+1, example['caption'], example['is_video'], control_file, child_conn))
            result = parent_conn.recv()  # dict
            result['image_spec'] = example['image_spec']
            return result
        return fn

    def cache_latents(takes=None):
        for ds in datasets:
            ds.cache_latents(latents_map_fn, regenerate_cache=regenerate_cache, trust_cache=trust_cache,
                             caching_batch_size=caching_batch_size, takes=takes)

    def cache_text_embeddings(text_encoder_idx, takes=None, uncond=True):
        for ds in datasets:
            ds.cache_text_embeddings(text_embedding_map_fn(text_encoder_idx), text_encoder_idx+1,
                                     regenerate_cache=regenerate_cache, caching_batch_size=caching_batch_size,
                                     takes=takes, uncond=uncond)

    if stage == 'all':
        cache_latents()
        for text_encoder_idx in range(num_text_encoders):
            cache_text_embeddings(text_encoder_idx)
        return

    units = tensor_units(datasets)

    def taking(unit):
        return lambda bucket: tensor_unit(bucket) == unit

    if stage == 'latents':
        _work_from_pool(queue, 'latents', units, lambda unit: cache_latents(taking(unit)))
        return

    def text_embeddings(text_encoder_idx, unit):
        takes = taking(unit)
        # An aspect ratio bucket makes the size buckets its text embeddings go to while it caches
        # its latents, which may have been on another node: load those here.
        for ds in datasets:
            ds.cache_latents(None, trust_cache=True, takes=lambda bucket: (
                takes(bucket) and isinstance(bucket, ARBucketDataset) and not bucket.size_buckets))
        cache_text_embeddings(text_encoder_idx, takes, uncond=False)

    _work_from_pool(queue, f'text embeddings {text_encoder + 1}', units,
                    lambda unit: text_embeddings(text_encoder, unit))
    if node == 0:
        # The empty caption's embedding is the directory's, not a bucket's.
        cache_text_embeddings(text_encoder, takes=lambda bucket: False)


# How long ranks that do no caching wait for the ones that do: caching millions of images takes
# hours, far past the process group's timeout.
CACHING_WAIT = timedelta(days=7)
# How often the ranks taking caching work look for a failure while the queue is empty.
CACHING_POLL_SECONDS = 10
# How often each rank tells the store it is alive while caching, and how long a rank may stay
# silent before the others take it for dead (see _Liveness).
CACHING_HEARTBEAT_SECONDS = 30
CACHING_SILENCE = timedelta(minutes=15)
_caching_rounds = 0


def _share_work_queue():
    """(queue, manager, error): the caching work queue on the ranks that can reach it, None on the
    others; error is this rank's failure to connect to it.

    Global rank 0 serves the queue from a multiprocess Manager, behind a Unix socket in its own
    machine's /tmp, so only the ranks on that machine can connect; ranks on other nodes do no
    caching and wait for it to finish. That is caching on one node, or with multi_node_caching
    off (_share_node_queues has the queues of caching on every node). The manager is returned on
    rank 0 only, to be kept alive while the queue is in use.
    """
    error = None
    if is_main_process():
        try:
            manager = _start_manager()
            queue = manager.Queue()
            shared = [(socket.gethostname(), manager.address, pickle.dumps(queue))]
        except Exception as e:
            # Told to every rank, which would otherwise wait in the broadcast until it times out.
            error = e
            shared = ['failed']
    else:
        shared = [None]
    torch.distributed.broadcast_object_list(shared, src=0, group=dist.get_world_group())
    if is_main_process():
        if error is not None:
            raise error
        return queue, manager, None
    if shared[0] == 'failed':
        raise RuntimeError('Dataset caching could not start on global rank 0: see its log')
    host, address, payload = shared[0]
    reachable = host == socket.gethostname() and (not str(address).startswith('/') or os.path.exists(address))
    if not reachable:
        return None, None, None
    try:
        return pickle.loads(payload), None, None
    except Exception as e:
        # Raised from _run_caching, after telling the ranks taking work to stop.
        return None, None, e


def _caching_key(round_):
    return f'diffusion_pipe_caching_{round_}'


def _report_caching(round_, ok):
    """Global rank 0 tells the ranks of other nodes, waiting in _wait_for_caching, how caching went."""
    torch.distributed.distributed_c10d._get_default_store().set(_caching_key(round_), 'ok' if ok else 'failed')


def _wait_for_caching(round_, liveness):
    # The rendezvous store rather than a barrier: a barrier would time out long before caching ends.
    store = torch.distributed.distributed_c10d._get_default_store()
    _wait_in_store([_caching_key(round_)], liveness)
    if store.get(_caching_key(round_)) != b'ok':
        raise RuntimeError('Dataset caching failed on global rank 0: see its log')


def _abort_key(round_):
    return _caching_key(round_) + '_abort'


def _abort_caching(round_):
    torch.distributed.distributed_c10d._get_default_store().set(_abort_key(round_), '1')


class _Liveness:
    """Every rank beats a counter in the store from a thread while a round of caching runs, and
    the ranks that wait (for a task, or for other nodes) watch the others' counters. A rank that
    dies (killed for memory, say) answers no task and reports nothing: without this, its node's
    caching process would wait for its answer forever and every rank would wait out CACHING_WAIT.
    Counters, not clocks, so the nodes' clocks need not agree."""

    def __init__(self, round_):
        self.round_ = round_
        self.store = torch.distributed.distributed_c10d._get_default_store()
        self.seen = {}
        self.checked = None
        # When the task under way began, and when a task that takes long was reported last.
        self.task_since = self.reported = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._beat, daemon=True)
        self.thread.start()

    def _key(self, rank):
        return f'{_caching_key(self.round_)}_alive{rank}'

    def _beat(self):
        key = self._key(dist.get_rank())
        while True:
            try:
                self.store.add(key, 1)
            except Exception:
                # The store is out of reach: to the others this rank falls silent, as it should.
                pass
            self._report_slow_task()
            if self.stop.wait(CACHING_HEARTBEAT_SECONDS):
                return

    def _report_slow_task(self):
        """This thread beats on while the main one hangs (in a read of a volume, say). It may only be slow, so it is told,
        with what every thread is doing, and not ended."""
        since, now = self.task_since, time.monotonic()
        if since is None or now - max(since, self.reported or since) < CACHING_SILENCE.total_seconds():
            return
        self.reported = now
        print(f'WARNING: global rank {dist.get_rank()} on {socket.gethostname()} has been at one caching task for '
              f'{(now - since) / 60:.0f} minutes, and the others wait for it. What it is doing follows.', file=sys.__stderr__, flush=True)
        faulthandler.dump_traceback(file=sys.__stderr__, all_threads=True)

    def check(self):
        """Raise if a rank has been silent for CACHING_SILENCE. Looks at most once a beat."""
        now = time.monotonic()
        if self.checked is not None and now - self.checked < CACHING_HEARTBEAT_SECONDS:
            return
        self.checked = now
        for rank in range(dist.get_world_size()):
            count = self.store.add(self._key(rank), 0)
            if rank not in self.seen or self.seen[rank][0] != count:
                self.seen[rank] = (count, now)
            elif now - self.seen[rank][1] > CACHING_SILENCE.total_seconds():
                raise RuntimeError(f'Global rank {rank} has given no sign of life for {CACHING_SILENCE} during '
                                   'dataset caching: it may have died, see its log')

    def close(self):
        self.stop.set()
        self.thread.join()


def _wait_in_store(keys, liveness):
    """Wait until every key is set: a poll rather than store.wait, to notice a dead rank, which
    would never set its key."""
    store = torch.distributed.distributed_c10d._get_default_store()
    deadline = time.monotonic() + CACHING_WAIT.total_seconds()
    while not store.check(keys):
        if time.monotonic() > deadline:
            raise RuntimeError(f'Dataset caching did not finish within {CACHING_WAIT}')
        liveness.check()
        time.sleep(CACHING_POLL_SECONDS)


class _RankTiming:
    """Where a GPU rank's time goes while caching, to tell why its GPU is not busy: waiting for
    work (the workers that feed it are the limit), encoding (the GPU is), remembering rows (see
    _RecentTextEncodings) and moving results (copying them out and sending them to the workers).
    Printed every INTERVAL seconds (0: never) and when the round ends."""

    INTERVAL = 60
    NAMES = ('waiting for work', 'encoding', 'remembering rows', 'moving results')

    def __init__(self):
        self.reset()

    def reset(self):
        self.seconds = defaultdict(float)
        self.tasks = 0
        self.since = time.monotonic()

    def add(self, name, seconds):
        self.seconds[name] += seconds

    def line(self, now):
        elapsed = max(now - self.since, 1e-9)
        parts = [f'{name} {100 * self.seconds[name] / elapsed:.0f}%' for name in self.NAMES if self.seconds[name] > 0]
        return f'[CACHE] rank {dist.get_rank()}, last {elapsed:.0f} s, {self.tasks} tasks: ' + ', '.join(parts)

    def report(self, force=False):
        now = time.monotonic()
        if self.INTERVAL and self.tasks and (force or now - self.since >= self.INTERVAL):
            print(self.line(now))
            self.reset()


_RANK_TIMING = _RankTiming()


def _work_on_queue(queue, handle_task, process, round_, liveness):
    """Take caching tasks until the caching process is done. `process` is that process on global
    rank 0, None elsewhere.

    A rank that fails sets an abort key in the store, which the others look for between tasks: the
    caching process may be waiting forever for that rank's result, and would never end the queue.
    """
    store = torch.distributed.distributed_c10d._get_default_store()
    _RANK_TIMING.reset()
    try:
        while True:
            if store.check([_abort_key(round_)]):
                raise RuntimeError('Dataset caching failed on another rank: see its log')
            asked = time.monotonic()
            try:
                task = queue.get(timeout=CACHING_POLL_SECONDS)
            except Empty:
                _RANK_TIMING.add('waiting for work', time.monotonic() - asked)
                if process is not None and not process.is_alive():
                    raise RuntimeError(f'The dataset caching process ended with exit code {process.exitcode} '
                                       'before finishing: see its log')
                liveness.check()
                continue
            _RANK_TIMING.add('waiting for work', time.monotonic() - asked)
            if task is None:
                # Propagate None so all worker processes break out of this loop.
                # This is safe because it's a FIFO queue. The first None always comes after all work items.
                queue.put(None)
                _RANK_TIMING.report(force=True)
                break
            liveness.task_since = time.monotonic()
            try:
                handle_task(task)
            finally:
                liveness.task_since = None
            _RANK_TIMING.tasks += 1
            _RANK_TIMING.report()
        if process is not None:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f'The dataset caching process failed with exit code {process.exitcode}: see its log')
    except BaseException:
        _abort_caching(round_)
        raise


def _run_caching(queue, handle_task, process, round_, error=None):
    """Every rank's part in one round of dataset caching; raises on every rank if any failed.

    error is a failure of this rank while setting the round up: it then takes no work, and tells
    the ranks taking work to stop.
    """
    liveness = _Liveness(round_)
    try:
        if error is not None:
            _abort_caching(round_)
        elif queue is None:
            # Another node: its GPUs are not reached by the queue. The cache is read from the shared
            # filesystem once rank 0's node has written it.
            if int(os.environ.get('LOCAL_RANK', '0')) == 0:
                print(f'{socket.gethostname()}: dataset caching runs on the GPUs of global rank 0\'s node; '
                      'waiting for it')
            _wait_for_caching(round_, liveness)
        else:
            _work_on_queue(queue, handle_task, process, round_, liveness)
    except Exception as e:
        error = e
    finally:
        liveness.close()
    if is_main_process():
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        _report_caching(round_, ok=error is None)
    all_ok(error)


def _node_layout():
    """(node, nodes, leader): this rank's node, numbered in the order of the nodes' lowest global
    ranks (global rank 0's node is 0), the number of nodes, and whether this rank is the lowest of
    its node. A node is a hostname."""
    hosts = [None] * dist.get_world_size()
    torch.distributed.all_gather_object(hosts, socket.gethostname(), group=dist.get_world_group())
    rank = dist.get_rank()
    nodes = list(dict.fromkeys(hosts))
    return nodes.index(hosts[rank]), len(nodes), hosts.index(hosts[rank]) == rank


def _share_node_queues(leader):
    """(queue, manager, error) as _share_work_queue, for a queue on every node: the lowest rank of
    each node serves one to the ranks of its node."""
    error = None
    entry = None
    if leader:
        try:
            manager = _start_manager()
            queue = manager.Queue()
            entry = (socket.gethostname(), manager.address, pickle.dumps(queue))
        except Exception as e:
            error = e
            entry = 'failed'
    entries = [None] * dist.get_world_size()
    torch.distributed.all_gather_object(entries, entry, group=dist.get_world_group())
    if 'failed' in entries:
        if error is not None:
            raise error
        raise RuntimeError(f'Dataset caching could not start on global rank {entries.index("failed")}: see its log')
    if leader:
        return queue, manager, None
    host = socket.gethostname()
    _, address, payload = next(e for e in entries if e is not None and e[0] == host)
    if str(address).startswith('/') and not os.path.exists(address):
        return None, None, RuntimeError(
            f'{host} cannot reach the caching queue of its node at {address}: does another machine have '
            'the same hostname?')
    try:
        return pickle.loads(payload), None, None
    except Exception as e:
        return None, None, e


def _claim_work(round_, pool, units_digest):
    """The next index of pool's counter, for a node's caching process (see _claim). The first
    claim records the digest of the units the counter indexes; a node that sees other units (other
    metadata) fails rather than cache the wrong ones."""
    store = torch.distributed.distributed_c10d._get_default_store()
    key = f'{_caching_key(round_)}_{pool}'
    if store.compare_set(key + '_units', '', units_digest).decode() != units_digest:
        raise RuntimeError(
            f'{socket.gethostname()} sees other dataset {pool} work than another node: every node must read the '
            'same dataset configs, with the directories mounted at the same paths, and cache files from a volume they share')
    return store.add(key, 1) - 1


def _with_claims(round_, handle_task):
    """handle_task for a round in which caching processes draw work from pools: claims are
    answered here, everything else goes to handle_task."""
    def handle(task):
        if task[0] == 'claim':
            _, pool, units_digest, pipe = task
            pipe.send(_claim_work(round_, pool, units_digest))
        else:
            handle_task(task)
    return handle


def _node_key(round_, node):
    return f'{_caching_key(round_)}_node{node}'


def _wait_for_nodes(round_, nodes, liveness):
    store = torch.distributed.distributed_c10d._get_default_store()
    keys = [_node_key(round_, node) for node in range(nodes)]
    _wait_in_store(keys, liveness)
    failed = [node for node, key in enumerate(keys) if store.get(key) != b'ok']
    if failed:
        raise RuntimeError(f'Dataset caching failed on node(s) {failed} (numbered by their lowest global rank): '
                           'see their logs')


def _run_caching_on_every_node(queue, handle_task, process, round_, node, nodes, leader, error=None):
    """_run_caching for a round in which every node works through a queue of its own. The lowest
    rank of each node reports how its node did, and every rank waits for every node in the store:
    one node's share takes hours, far past a collective's timeout. A rank that fails sets the
    abort key, which stops the ranks of every node."""
    liveness = _Liveness(round_)
    try:
        if error is not None:
            _abort_caching(round_)
        else:
            _work_on_queue(queue, handle_task, process, round_, liveness)
    except Exception as e:
        error = e
    if leader:
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        torch.distributed.distributed_c10d._get_default_store().set(
            _node_key(round_, node), 'ok' if error is None else 'failed')
    try:
        _wait_for_nodes(round_, nodes, liveness)
    except Exception as e:
        if error is None:
            error = e
    finally:
        liveness.close()
    all_ok(error)


def _bucket_name(bucket):
    if isinstance(bucket, ARBucketDataset):
        ar, frames = bucket.ar_frames
        name = f'aspect ratio {ar:.3f}, resolutions {", ".join(f"{float(r):g}" for r in bucket.resolutions)}'
    else:
        width, height, frames = bucket.size_bucket
        name = f'{width}x{height}'
    if frames > 1:
        name += f', {frames} frames'
    return name


def describe_buckets(dataset):
    """What --metadata_only prints: the files of each directory per bucket, largest first. An
    aspect ratio bucket is encoded once for each of its resolutions."""
    lines = []
    for directory in dataset.directory_datasets:
        buckets = sorted(directory.bucket_datasets(), key=lambda bucket: -len(bucket.metadata_dataset))
        total = sum(len(bucket.metadata_dataset) for bucket in buckets)
        lines.append(f'{directory.path}: {total} files in {len(buckets)} buckets')
        for bucket in buckets:
            lines.append(f'  {_bucket_name(bucket)}: {len(bucket.metadata_dataset)}')
    for source in getattr(dataset, 'conversation_sources', []):
        lines.append(f'{source.name}: {len(source.entries)} conversation rows (not cached: read while training)')
    return lines


def _text_embedding_flags(metadata, te_dataset):
    """For each file (row) of metadata: whether every one of its captions has its embedding in
    te_dataset, and whether at least one has."""
    full, some = [], []
    for batch in metadata.select_columns(['image_spec', 'caption']).iter(batch_size=100_000):
        counts = np.array([len(captions) for captions in batch['caption']])
        have = te_dataset.has_text_embeddings(
            [spec for spec, count in zip(batch['image_spec'], counts) for _ in range(count)],
            [number for count in counts for number in range(count)])
        # How many of the captions before each file, and before the next one, have theirs.
        before = np.concatenate([[0], np.cumsum(have)])[np.concatenate([[0], np.cumsum(counts)])]
        found = np.diff(before)
        full.append(found == counts)
        some.append(found > 0)
    return np.concatenate(full or [np.zeros(0, dtype=bool)]), np.concatenate(some or [np.zeros(0, dtype=bool)])


def _one_line(error):
    return ' '.join(f'{type(error).__name__}: {error}'.split())


def _cache_status_of_bucket(dataset, directory, bucket, text_encoders):
    files = len(bucket.metadata_dataset)
    status = {'name': _bucket_name(bucket), 'files': files, 'latents': None, 'text': [None] * text_encoders,
              'notes': []}

    def takes(candidate):
        return candidate is bucket

    def size_buckets():
        return bucket.get_size_bucket_datasets() if isinstance(bucket, ARBucketDataset) else [bucket]

    try:
        # Also for a model that reads its media while training: this sets up the size buckets of an
        # aspect ratio bucket, which its text embeddings are added to.
        dataset.cache_latents(None, trust_cache=True, takes=takes)
        if directory.on_the_fly_media is None:
            have = np.ones(files, dtype=bool)
            for size_bucket in size_buckets():
                have &= size_bucket.latent_dataset.available_mask()
            status['latents'] = int(have.sum())
    except Exception as error:
        status['notes'].append(f'latents not readable: {_one_line(error)}')
    if not directory.caches_text_embeddings:
        return status
    for k in range(text_encoders):
        members = size_buckets()
        if not members:
            status['notes'].append(f'text encoder {k + 1} not readable: the latents of this bucket could not be set up')
            continue
        marks = [(member, len(member.text_embedding_datasets)) for member in members]
        try:
            dataset.cache_text_embeddings(None, k + 1, takes=takes, uncond=False)
            full = np.ones(files, dtype=bool)
            some = np.zeros(files, dtype=bool)
            seen = set()
            for member, count in marks:
                assert len(member.text_embedding_datasets) == count + 1
                te_dataset = member.text_embedding_datasets[-1]
                if id(te_dataset) in seen:
                    continue
                seen.add(id(te_dataset))
                member_full, member_some = _text_embedding_flags(bucket.metadata_dataset, te_dataset)
                full &= member_full
                some |= member_some
            status['text'][k] = (int(full.sum()), int((some & ~full).sum()))
        except Exception as error:
            for member, count in marks:
                del member.text_embedding_datasets[count:]
            status['notes'].append(f'text encoder {k + 1} not readable: {_one_line(error)}')
    return status


def cache_status(dataset, text_encoders):
    """How much of each directory's latents and text embeddings is cached, per bucket, counted in
    files (an image or video). A file has its text embeddings when every one of its captions has
    them for every text encoder. Reads what is there, as use_cached_latents_only and
    use_cached_embeddings_only do: nothing is encoded, cleared or written, and a cache made for other
    inputs or by another encoder is reported, not rebuilt. The metadata must be loaded."""
    result = []
    for directory in dataset.directory_datasets:
        saved = (directory.use_cached_latents_only, directory.use_cached_embeddings_only,
                 getattr(directory, 'reading_cache_status', False))
        directory.use_cached_latents_only = True
        directory.use_cached_embeddings_only = directory.caches_text_embeddings
        directory.reading_cache_status = True
        try:
            buckets = sorted(directory.bucket_datasets(), key=lambda bucket: -len(bucket.metadata_dataset))
            result.append({
                'path': directory.path,
                'latents_cached': directory.on_the_fly_media is None,
                'text_cached': directory.caches_text_embeddings and text_encoders > 0,
                'buckets': [_cache_status_of_bucket(dataset, directory, bucket, text_encoders)
                            for bucket in buckets],
            })
        finally:
            (directory.use_cached_latents_only, directory.use_cached_embeddings_only,
             directory.reading_cache_status) = saved
    return result


def describe_cache_status(status, text_encoders):
    """What --cache_status prints for cache_status(): per directory, files with latents and with
    text embeddings, then per bucket."""
    def share(count, total):
        return f'{count} of {total} files ({100 * count / max(total, 1):.1f}%)'

    def summary(label, counts, total, partial=None):
        line = f'  {label}: {share(counts, total)}'
        if partial:
            line += f'; {partial} more have the embeddings of only some of their captions'
        return line

    lines = []
    totals = {'files': 0, 'latents': 0, 'text': [0] * text_encoders, 'partial': [0] * text_encoders}
    for directory in status:
        files = sum(bucket['files'] for bucket in directory['buckets'])
        lines.append(f'{directory["path"]}: {files} files in {len(directory["buckets"])} buckets')
        latents = sum(bucket['latents'] or 0 for bucket in directory['buckets'])
        text = [sum((bucket['text'][k] or (0, 0))[0] for bucket in directory['buckets']) for k in range(text_encoders)]
        partial = [sum((bucket['text'][k] or (0, 0))[1] for bucket in directory['buckets']) for k in range(text_encoders)]
        totals['files'] += files
        totals['latents'] += latents
        for k in range(text_encoders):
            totals['text'][k] += text[k]
            totals['partial'][k] += partial[k]
        if directory['latents_cached']:
            lines.append(summary('latents', latents, files))
        else:
            lines.append('  latents: none cached, this model reads its media while training')
        if directory['text_cached']:
            for k in range(text_encoders):
                lines.append(summary(f'text embeddings, text encoder {k + 1}', text[k], files, partial[k]))
        else:
            lines.append('  text embeddings: none cached, the captions are encoded while training')
        for bucket in directory['buckets']:
            parts = []
            if directory['latents_cached']:
                parts.append(f'latents {bucket["latents"] or 0}')
            if directory['text_cached']:
                parts.extend(f'text encoder {k + 1} {(bucket["text"][k] or (0, 0))[0]}' for k in range(text_encoders))
            lines.append(f'    {bucket["name"]}: {bucket["files"]} files' + (', ' + ', '.join(parts) if parts else ''))
            lines.extend(f'      {note}' for note in bucket['notes'])
    if len(status) > 1:
        lines.append(f'All directories: {totals["files"]} files')
        if any(directory['latents_cached'] for directory in status):
            lines.append(summary('latents', totals['latents'], totals['files']))
        if any(directory['text_cached'] for directory in status):
            for k in range(text_encoders):
                lines.append(summary(f'text embeddings, text encoder {k + 1}', totals['text'][k], totals['files'],
                                     totals['partial'][k]))
    return lines


# Helper class to make caching multiple datasets more efficient by moving
# models to GPU as few times as needed.
class DatasetManager:
    def __init__(self, model, regenerate_cache=False, trust_cache=False, caching_batch_size=1, keep_models_loaded=False,
                 multi_node=True, write_queue_mb=DEFAULT_WRITE_QUEUE_MB, report_seconds=DEFAULT_REPORT_SECONDS):
        self.model = model
        self.write_queue_mb = write_queue_mb
        _RANK_TIMING.INTERVAL = report_seconds
        # With several nodes, each caches its share of the buckets on its own GPUs. Off, global
        # rank 0's node caches everything while the others wait.
        self.multi_node = multi_node
        self.vae = self.model.get_vae()
        # [model] cache_latents = false: nothing to cache for the VAE either; utils/vae_on_the_fly.py
        # encodes each batch with it, so it must survive this manager.
        self.vae_in_loader = encodes_vae_in_loader(model)
        # Nothing to cache for text encoders that encode each batch during training instead.
        self.text_encoders = [] if encodes_text_in_loader(model) else self.model.get_text_encoders()
        self.submodels = [self.vae] + list(self.text_encoders)
        self.call_vae_fn = self.model.get_cached_vae_fn(self.vae)
        self.vae_supports_audio = 'audio' in signature(self.call_vae_fn).parameters
        self.call_text_encoder_fns = [self.model.get_call_text_encoder_fn(text_encoder) for text_encoder in self.text_encoders]
        # Cached only when there is an encoder to cache for: a model that encodes on the fly
        # (cache_text_embeddings = false) returns none.
        self.text_embedding_dtype = check_text_embedding_dtype(
            getattr(model, 'model_config', {}), len(self.text_encoders) > 0)
        self.te_fn_requires_control_file = [
            len(signature(fn).parameters) == 3
            for fn in self.call_text_encoder_fns
        ]
        self.regenerate_cache = regenerate_cache
        self.trust_cache = trust_cache
        self.caching_batch_size = caching_batch_size
        self.keep_models_loaded = keep_models_loaded
        self.datasets = []
        self.recent_text_encodings = _RecentTextEncodings()

    def register(self, dataset):
        self.datasets.append(dataset)

    # Some notes for myself:
    # Use the third-party multiprocess library because HF Datasets uses it for the map() calls.
    # Mix and match native multiprocessing / torch.multiprocessing and multiprocess at your peril! Things can break.
    # In patches.py we register reductions so Tensors sent over Queues and Pipes are efficient just like in torch.multiprocessing.
    def cache(self, unload_models=True, metadata_only=False, before_unload=None, keep_vae=False):
        """metadata_only (--metadata_only): scan the directories, group them into buckets and
        cache that, with no latents or text embeddings, so neither the VAE nor a text encoder
        runs. A later run reads this metadata as it reads any metadata cache.

        before_unload: called on every rank after the encoders' last use here and before they are freed. keep_vae: the
        VAE's weights stay, on the CPU."""
        check_shared_legacy_caches(self.datasets)
        node, nodes, leader = _node_layout() if self.multi_node else (0, 1, is_main_process())
        if nodes == 1:
            self._cache_on_rank_0s_node('metadata_only' if metadata_only else 'all')
        else:
            # Every node takes directories, then buckets, from pools they share, until none are
            # left. Each round ends on every node before the next begins: the metadata of every
            # directory is cached before any bucket is drawn, the latents of every bucket before
            # any text embedding, and one text encoder's embeddings before the next encoder's.
            self._cache_on_every_node('metadata', node, nodes, leader)
            if not metadata_only:
                self._cache_on_every_node('latents', node, nodes, leader)
                for text_encoder in range(len(self.text_encoders)):
                    self._cache_on_every_node('text', node, nodes, leader, text_encoder=text_encoder)

        startup_timing.mark('caching round: metadata, latents and text embeddings checked or encoded')
        if metadata_only:
            # No model was used. Every rank reads the metadata back, so one that cannot (a node
            # that does not see the volume rank 0 wrote to) fails the run here and not at training.
            dist.barrier()
            error = None
            try:
                for ds in self.datasets:
                    ds.cache_metadata(trust_cache=True, load_only=True)
            except Exception as e:
                error = e
            all_ok(error)
            return

        if before_unload is not None:
            before_unload()

        if unload_models:
            # Free memory in all unneeded submodels. This is easier than trying to delete every reference.
            # TODO: check if this is actually freeing memory.
            for model in self.submodels:
                if not isinstance(model, nn.Module):
                    continue
                if model is self.vae and self.vae_in_loader:
                    continue
                if ((self.model.name == 'sdxl' or keep_vae) and model is self.vae) or self.keep_models_loaded:
                    # If full fine tuning SDXL, we need to keep the VAE weights around for saving the model.
                    model.to('cpu')
                else:
                    model.to('meta')
            # TODO: this keeps weights in RAM, which can OOM for very large text encoders. Not a big deal since you can
            # just relaunch the training script, since the data is now cached. But would be good to make it work in one pass.
            mm.unload_all_models()  # Comfy managed models

        dist.barrier()

        # Now load all datasets from cache. A rank that cannot fails every rank, rather than leave
        # the others waiting in the next collective until it times out.
        error = None
        masks = []
        try:
            for ds in self.datasets:
                ds.cache_metadata(trust_cache=True, load_only=True)
                ds.cache_latents(None, trust_cache=True)
                for i in range(1, len(self.text_encoders)+1):
                    ds.cache_text_embeddings(None, i)
                masks.append(ds.cached_masks())
        except Exception as e:
            error = e
        all_ok(error)
        try:
            agree_on_tag_repeats([ds.tag_repeat_digest for ds in self.datasets])
        except Exception as e:
            error = e
        all_ok(error)
        # One agreement for every bucket, once every rank has loaded them (see agree_on_kept).
        agreed = agree_on_kept([mask for dataset_masks in masks for mask in dataset_masks])
        try:
            start = 0
            for ds, dataset_masks in zip(self.datasets, masks):
                ds.apply_cached_masks(agreed[start:start + len(dataset_masks)])
                start += len(dataset_masks)
        except Exception as e:
            error = e
        all_ok(error)
        startup_timing.mark('every rank loading the cached datasets')

    def _start_caching_process(self, queue, **stage):
        # start up a process to run through the dataset caching flow
        process = mp.Process(
            target=_cache_fn,
            args=(
                self.datasets,
                queue,
                self.model.get_preprocess_media_file_fn(),
                len(self.text_encoders),
                self.regenerate_cache,
                self.trust_cache,
                self.caching_batch_size,
            ),
            kwargs=dict(stage, write_queue_mb=self.write_queue_mb),
        )
        process.start()
        return process

    def _cache_on_rank_0s_node(self, stage='all'):
        """All of caching on the GPUs of global rank 0's node."""
        global _caching_rounds
        _caching_rounds += 1
        round_ = _caching_rounds
        queue, manager, error = _share_work_queue()
        process = None
        if is_main_process():
            try:
                process = self._start_caching_process(queue, stage=stage)
            except Exception as e:
                error = e
        # loop on the original processes (one per GPU) to handle tasks requiring GPU models (VAE, text encoders)
        _run_caching(queue, self._handle_task, process, round_, error)

    def _cache_on_every_node(self, stage, node, nodes, leader, **text_encoder):
        global _caching_rounds
        _caching_rounds += 1
        round_ = _caching_rounds
        queue, manager, error = _share_node_queues(leader)
        process = None
        if leader:
            try:
                process = self._start_caching_process(queue, stage=stage, node=node, **text_encoder)
            except Exception as e:
                error = e
        _run_caching_on_every_node(queue, _with_claims(round_, self._handle_task), process, round_, node, nodes,
                                   leader, error)

    @torch.no_grad()
    def _handle_task(self, task):
        id = task[0]
        # moved needed submodel to cuda, and everything else to cpu
        submodel = self.submodels[id]
        if isinstance(submodel, nn.Module):
            if next(self.submodels[id].parameters()).device.type != 'cuda':
                for i, submodel in enumerate(self.submodels):
                    if i != id:
                        submodel.to('cpu')
                self.submodels[id].to('cuda')
        else:
            # ComfyUI model in a wrapper class that delays loading until the model is needed.
            self.submodels[id].load_model_if_needed()
        started = time.monotonic()
        remembered = self.recent_text_encodings.remembering
        if id == 0:
            tensor, control_tensor, audio_list, pipe = task[1:]
            kwargs = {}
            if self.vae_supports_audio:
                kwargs['audio'] = audio_list
            if control_tensor is not None:
                # edit dataset
                results = self.call_vae_fn(tensor, control_tensor, **kwargs)
            else:
                results = self.call_vae_fn(tensor, **kwargs)
        elif id > 0:
            caption, is_video, control_file, pipe = task[1:]
            args = [caption, is_video]
            idx = id - 1
            if self.te_fn_requires_control_file[idx]:
                args.append(control_file)
            try:
                results = read_or_find_broken(
                    lambda: self.recent_text_encodings.encode(idx, self.call_text_encoder_fns[idx], args),
                    reference_files(control_file))
            except BrokenMedia as broken:
                raise caching_stop(broken) from None
            if getattr(self, 'text_embedding_dtype', None) is not None:
                results = encode_results(results, self.text_embedding_dtype)
        else:
            raise RuntimeError()
        if torch.cuda.is_available():
            # The GPU runs ahead of this process: wait for it, so that the time up to here is its.
            torch.cuda.synchronize()
        computed = time.monotonic()
        remembered = self.recent_text_encodings.remembering - remembered
        _RANK_TIMING.add('encoding', computed - started - remembered)
        _RANK_TIMING.add('remembering rows', remembered)
        # Need to move to CPU here. If we don't, we get this error:
        # RuntimeError: Cannot re-initialize CUDA in forked subprocess. To use CUDA with multiprocessing, you must use the 'spawn' start method
        # I think this is because HF Datasets uses the multiprocess library (different from Python multiprocessing!) so it will always use fork.
        cpu_results = {}
        for k, v in results.items():
            if isinstance(v, (list, tuple)):
                cpu_results[k] = [x.to('cpu') if torch.is_tensor(x) else x for x in v]
            else:
                cpu_results[k] = v.to('cpu')
        pipe.send(cpu_results)
        _RANK_TIMING.add('moving results', time.monotonic() - computed)


class _RecentTextEncodings:
    """Text-encoder results of recently encoded rows, so a row that repeats one is not encoded
    again: the cache_shuffle_num variants of a layout caption are one text, and repeated empty
    captions are too. Those repeats sit in adjacent rows, which caching_batch_size and the
    worker processes split across batches, but every batch is encoded here, in the one
    process that serves the GPU queue. Bounded in bytes; the oldest rows go first.

    A text encoder's result has one entry per row along its first dimension (the cache stores
    result[key][i] for row i). A result that does not is used as it is, and nothing is reused.
    A column that is None (control_file for a dataset without control images) is passed on
    as None.
    """

    def __init__(self, limit_bytes=256 << 20):
        self.limit_bytes = limit_bytes
        self.rows = OrderedDict()
        self.size = 0
        # Seconds spent copying rows to remember them (a rank's timing, see _RankTiming).
        self.remembering = 0.0

    @staticmethod
    def _wait_for_gpu():
        """Copying a row waits for the GPU to produce it; that wait is the encoder's, not the copy's."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.monotonic()

    @staticmethod
    def _per_row(results, count):
        rows = [{} for _ in range(count)]
        for name, value in results.items():
            if torch.is_tensor(value) and value.dim() > 0 and value.size(0) == count:
                parts = [value[i].to('cpu').clone() for i in range(count)]
            elif isinstance(value, (list, tuple)) and len(value) == count:
                parts = [v.to('cpu').clone() if torch.is_tensor(v) else v for v in value]
            else:
                return None
            for row, part in zip(rows, parts):
                row[name] = part
        return rows

    @staticmethod
    def _row_bytes(row):
        return sum(v.numel() * v.element_size() for v in row.values() if torch.is_tensor(v))

    def _remember(self, key, row):
        size = self._row_bytes(row)
        if size > self.limit_bytes:
            return
        self.rows[key] = (row, size)
        self.size += size
        while self.size > self.limit_bytes:
            self.size -= self.rows.popitem(last=False)[1][1]

    def encode(self, encoder, encode, columns):
        count = len(columns[0])
        keys = [repr((encoder, row)) for row in zip(*(c for c in columns if c is not None))]
        found, missing = {}, []
        for i, key in enumerate(keys):
            if key in found:
                continue
            if key in self.rows:
                self.rows.move_to_end(key)
                found[key] = self.rows[key][0]
            else:
                found[key] = None
                missing.append(i)
        if len(missing) == count:
            results = encode(*columns)
            began = self._wait_for_gpu()
            rows = self._per_row(results, count)
            for key, row in zip(keys, rows or []):
                self._remember(key, row)
            self.remembering += time.monotonic() - began
            return results
        if missing:
            results = encode(*[None if c is None else [c[i] for i in missing] for c in columns])
            began = self._wait_for_gpu()
            rows = self._per_row(results, len(missing))
            if rows is None:
                return encode(*columns)
            for i, row in zip(missing, rows):
                found[keys[i]] = row
                self._remember(keys[i], row)
            self.remembering += time.monotonic() - began
        names = found[keys[0]].keys()
        return {name: [found[key][name] for key in keys] for name in names}


def _broadcast_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _object_device():
    # Only NCCL moves objects through the GPU; gloo (and a CPU run) keep them on the host.
    if torch.distributed.get_backend() == 'nccl' and torch.cuda.is_available():
        return torch.device('cuda', torch.cuda.current_device())
    return None


def _picture_shapes(batch):
    """The sizes of a collated batch's latents and references, or of the pixels they are made from; None for conversations."""
    if not isinstance(batch, dict) or 'conversation' in batch:
        return None
    return tuple((key, shapes_of(value)) for key, value in sorted(batch.items())
                 if key in ('latents', PIXELS_KEY, CONTROL_KEY) or key.startswith('control_latents'))


def split_batch(batch, pieces):
    # Each of features, label is a tuple of tensors.
    features, label = batch
    split_size = features[0].size(0) // pieces
    # The tuples passed to Deepspeed need to only contain tensors. For None (e.g. mask, or optional conditioning), convert to empty tensor.
    split_features = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in features))
    split_label = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in label))
    # Deepspeed works with a tuple of (features, labels).
    return list(zip(split_features, split_label))


# Splits an example (feature dict) along the batch dimension into a list of examples.
# Keeping this code because we might want to switch to this way of doing things eventually.
# def split_batch(example, pieces):
#     key, value = example.popitem()
#     input_batch_size = len(value)
#     example[key] = value
#     split_size = input_batch_size // pieces
#     examples = [{} for _ in range(pieces)]
#     for key, value in example.items():
#         assert len(value) == input_batch_size
#         for i, j in enumerate(range(0, input_batch_size, split_size)):
#             examples[i][key] = value[j:j+split_size]
#     return examples


# Host memory for the batches of one evaluation dataset, which every noise level reads again.
EVAL_BATCH_BYTES = 2 << 30


def _copied(value):
    """(a copy of a collated batch, its bytes)."""
    if torch.is_tensor(value):
        return value.clone(), value.numel() * value.element_size()
    if isinstance(value, dict):
        copies = {key: _copied(v) for key, v in value.items()}
        return {key: copy for key, (copy, _) in copies.items()}, sum(size for _, size in copies.values())
    if type(value) in (list, tuple):
        copies = [_copied(v) for v in value]
        return type(value)(copy for copy, _ in copies), sum(size for _, size in copies)
    return value, 0


def _handed_over(read):
    """The first of a list, which is then empty. A generator that waits in its yield holds on to its own variables, and what is
    encoded on the fly is added to the batch: it would stay on the GPU through the whole step."""
    batch = read[0]
    read.clear()
    return batch


class _Reader(torch.utils.data.Dataset):
    """What the DataLoader reads: (batch, the seconds it took, the bytes that came from the caches)."""

    def __init__(self, dataset):
        self.dataset = dataset
        # {index: batch} while the levels of an evaluation go over the same batches, else None.
        self.kept = None
        self.bytes_kept = 0

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        began, bytes_before = time.monotonic(), cache_rows.bytes_read
        if self.kept is not None and i in self.kept:
            batch = _copied(self.kept[i])[0]
        else:
            batch = self.dataset[i]
            if self.kept is not None and self.bytes_kept < EVAL_BATCH_BYTES:
                self.kept[i], size = _copied(batch)
                self.bytes_kept += size
        return batch, time.monotonic() - began, cache_rows.bytes_read - bytes_before

    def keep(self, keeps):
        self.kept, self.bytes_kept = {} if keeps else None, 0


# DataLoader that divides batches into microbatches for gradient accumulation steps when doing
# pipeline parallel training. Iterates indefinitely (deepspeed requirement). Keeps track of epoch.
# Updates epoch as soon as the final batch is returned (notably different from qlora-pipe).
class PipelineDataLoader:
    # With pipeline stages, whether the first one alone reads the batches and sends their label to the last, which reads and
    # prepares nothing. False: both read them ([rl] and [turbo] make their own items from the rows on both).
    label_from_first_stage = True
    # Whether this process gets the labels, or sends them.
    receives = sends = False
    # The micro batches of the current batch that __next__ has not given yet.
    _ready = ()
    # The DataLoader's iterator, where it was started before its first batch is asked for.
    _reading = None

    def __init__(self, dataset, model_engine, gradient_accumulation_steps, model, num_dataloader_workers=1,
                 text_encoding=None, teacher=None, vae_encoding=None, device=None, pin_memory=False):
        if len(dataset) == 0:
            raise RuntimeError(
                'Processed dataset was empty. Probably caused by rounding down for each size bucket.\n'
                'Try decreasing the global batch size, or increasing num_repeats.\n'
                f'The dataset config that triggered this error was:\n{dataset.dataset_config}'
            )
        self.model = model
        # A utils.text_encoding.TextEncodingOnTheFly when the captions are encoded per batch.
        self.text_encoding = text_encoding
        if hasattr(text_encoding, 'bind'):
            text_encoding.bind(model_engine)
        if self.label_from_first_stage and model_engine.is_pipe_parallel:
            self.sends = model_engine.is_first_stage()
            self.receives = not self.sends
        # A utils.vae_on_the_fly.VaeOnTheFly when the latents are encoded per batch.
        self.vae_encoding = vae_encoding
        if hasattr(vae_encoding, 'bind'):
            vae_encoding.bind(model_engine)
            if getattr(vae_encoding, 'relay', None) is not None and vae_encoding.relay[0] == 'recv' \
                    and hasattr(dataset, 'set_pixels_needed'):
                # This stage gets its latents from the first: its workers need not decode the images.
                dataset.set_pixels_needed(False)
        # A utils.model_teacher.ModelTeacher on the training loader of a run with [teacher]; its output joins the label.
        self.teacher = teacher
        # The GPU the batches are prepared on (utils/batch_device.py), or None: on the CPU.
        self.device = device
        self.pin_memory = pin_memory
        self.waiting = WaitingInputs(device) if device is not None and gradient_accumulation_steps > 1 else None
        self.dataset = dataset
        self.model_engine = model_engine
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_dataloader_workers = num_dataloader_workers
        self.iter_called = False
        self.eval_quantile = None
        # In a run that has both kinds of batches, the kind (Dataset.batch_kind) of the one __next__ gave last.
        self.kind = None
        self.epoch = 1
        self.num_batches_pulled = 0
        self.recreate_dataloader = False
        self._set_dataset_epoch()
        # Be careful to only create the DataLoader some bounded number of times: https://github.com/pytorch/pytorch/issues/91252
        self._create_dataloader()
        self.data = self._pull_batches_from_dataloader()

    def _set_dataset_epoch(self):
        """Hand the epoch to the dataset, for batch fill's per-epoch rotation.

        A no-op for every configuration except batch_fill_strategy = 'fill' with
        fill_rotate_per_epoch on, and the dataset decides that for itself.

        With workers, this assignment happens in the parent and does not reach them:
        persistent_workers keeps a forked/spawned copy of the dataset that was made when the
        DataLoader was built, so the workers would go on serving the previous epoch's tail.
        Rebuilding the DataLoader is what carries the new order across. Once per epoch is a
        bounded number of times, which is what the pytorch issue linked above is about -- the
        thing to avoid is rebuilding inside the loop.
        """
        if not hasattr(self.dataset, 'set_epoch'):
            return
        self.dataset.set_epoch(self.epoch)
        if self.num_dataloader_workers > 0 and not self.dataset.is_batch_fill_static():
            self.recreate_dataloader = True

    def reset(self):
        self.epoch = 1
        self.num_batches_pulled = 0
        self._ready = ()
        self._reading = None
        self._set_dataset_epoch()
        self.data = self._pull_batches_from_dataloader()

    def set_eval_quantile(self, quantile):
        self.eval_quantile = quantile

    def resume_epoch_only(self, epoch):
        """--reset_dataloader: start at `epoch`, with its batch fill tail, crops and flips, from its first batch."""
        self.epoch = epoch
        self._set_dataset_epoch()
        if self.recreate_dataloader:
            self.data = ()
            self._create_dataloader()
            self.recreate_dataloader = False
            self.data = self._pull_batches_from_dataloader()

    def __iter__(self):
        self.iter_called = True
        return self

    def __len__(self):
        return len(self.dataset) * self.gradient_accumulation_steps

    def __next__(self):
        if not self._ready:
            # The workers read ahead. A batch prepared ahead would lie on the GPU through the step before its own.
            try:
                self.kind, batch = next(self.data)
            except Exception as error:  # noqa: BLE001
                self._tell_last_stage(error)
                raise
            self._ready = deque(self._prepare(batch))
        ret = self._ready.popleft()
        if not self._ready and self.num_batches_pulled >= len(self.dataset):
            self.epoch += 1
            # Before the DataLoader is rebuilt, so a rebuild triggered here picks up the new
            # epoch's tail rather than the previous one's.
            self._set_dataset_epoch()
            # Lets go of the workers of the old DataLoader before those of a new one start.
            self.data = ()
            if self.recreate_dataloader:
                self._create_dataloader()
                self.recreate_dataloader = False
            if self.num_dataloader_workers > 0 and self.dataloader is not None:
                # The workers begin with the new epoch during this step, not when the next one waits for its batch.
                self._reading = iter(self.dataloader)
            self.data = self._pull_batches_from_dataloader()
            self.num_batches_pulled = 0
        return ret

    def keep_batches(self, keeps):
        """Around the levels of an evaluation: what the first one reads stays in memory for the others."""
        if self.dataloader is not None and self.num_dataloader_workers == 0:
            self.dataloader.dataset.keep(keeps)

    def _create_dataloader(self, skip_first_n_batches=None):
        self.dataloader = self._reading = None
        if self.receives:
            return
        if skip_first_n_batches is not None:
            sampler = SkipFirstNSampler(skip_first_n_batches, len(self.dataset))
        else:
            sampler = None
        self.dataloader = torch.utils.data.DataLoader(
            _Reader(self.dataset),
            pin_memory=self.pin_memory,
            batch_size=None,
            sampler=sampler,
            num_workers=self.num_dataloader_workers,
            persistent_workers=(self.num_dataloader_workers > 0),
            prefetch_factor=2 if self.num_dataloader_workers > 0 else None,
            worker_init_fn=partial(_start_dataloader_worker, cache_rows.CACHE_READ_THREADS,
                                   media_ahead.MEDIA_DECODE_THREADS),
        )

    def _batches(self):
        if self.receives:
            # Counted like those the first stage reads, so that the epoch ends with the same one.
            while True:
                yield ()
        batches = iter(self.dataloader) if self._reading is None else self._reading
        self._reading = None
        while True:
            with phase('data'), data_wait.watched(batches):
                read = next(batches, None)
            if read is None:
                return
            batch_read(*read[1:], self.num_dataloader_workers)
            yield _handed_over(read)

    def _pull_batches_from_dataloader(self):
        both_kinds = getattr(self.dataset, 'has_both_kinds', lambda: False)()
        batches = self._batches()
        while (read := next(batches, None)) is not None:
            kind = self.dataset.batch_kind(self.num_batches_pulled) if both_kinds else None
            self.num_batches_pulled += 1
            read = [read]
            yield kind, _handed_over(read)

    def _prepare(self, batch):
        """The micro batches of a batch of the dataset."""
        if self.receives:
            return self._received_micro_batches()
        training = self.eval_quantile is None
        # For models whose training noise levels follow an epoch schedule (MOSS-Image's
        # clean_end_share); eval batches are prepared with a quantile instead.
        if training and hasattr(self.model, 'set_training_epoch'):
            self.model.set_training_epoch(self.epoch)
        pictures = None if self.waiting is None else _picture_shapes(batch)
        device = self.device if self.waiting is None else self.waiting.place(pictures)
        try:
            features, label = self._make_inputs(batch, training, device)
            micro_batches = self._micro_batches(features, label)
            if self.waiting is not None:
                micro_batches = self.waiting.settle(pictures, micro_batches, device)
        except Exception as error:  # noqa: BLE001
            self._tell_last_stage(error)
            raise
        if self.sends:
            self._send_label(label)
        return micro_batches

    def _make_inputs(self, batch, training, device):
        """(features, label) of a batch, the teacher's output at the end of the label."""
        on_device = {} if device is None else {'device': device}
        if self.sends:
            on_device['relay'] = False
        if self.text_encoding is not None:
            with phase('text_encoder'):
                batch = self.text_encoding(batch, evaluating=not training, **on_device)
        if self.vae_encoding is not None:
            with phase('vae'):
                batch = self.vae_encoding(batch, **on_device)
        # An evaluation draws the same numbers wherever its batches are.
        with phase('inputs'), contextlib.nullcontext() if training or device is None else HostNoise():
            if device is not None:
                batch = to_device(batch, device)
            features, label = self.model.prepare_inputs(batch, timestep_quantile=self.eval_quantile)
        if self.teacher is not None:
            label = (*label, *self._teacher_targets(features, label))
        return features, label

    def _micro_batches(self, features, label):
        micro_batches = split_batch((features, label), self.gradient_accumulation_steps)
        trim = getattr(self.model, 'trim_micro_batch', None)
        if trim is None or len(micro_batches) == 1:
            return micro_batches
        return [(trim(micro_features), micro_label) for micro_features, micro_label in micro_batches]

    def _last_stage(self):
        grid = self.model_engine.grid
        return grid.stage_to_global(self.model_engine.num_stages - 1)

    def _send_objects(self, value):
        with phase('other_gpus'):
            torch.distributed.send_object_list([value], self._last_stage(), device=_object_device())

    def _tell_last_stage(self, error):
        """It is waiting for the label of a batch that will not come: with this it fails now, not at its timeout."""
        if self.sends:
            self._send_objects(f'{type(error).__name__}: {error}')

    def _send_label(self, label):
        """The label is made of what the first stage has drawn, and the last one, which reads it for the loss, has not even
        seen the batch: the sizes first, then each tensor."""
        check = getattr(self.model, 'nan_check', None)
        self._send_objects(([None if t is None else (tuple(t.shape), t.dtype) for t in label],
                            None if check is None else check.latest_batch()))
        with phase('other_gpus'):
            for t in label:
                if t is not None and t.numel():
                    # NCCL sends from the GPU alone, and takes no tensor with gaps.
                    dist.send(t.detach().to(_broadcast_device()).contiguous(), self._last_stage())

    def _receive_label(self):
        source = self.model_engine.grid.stage_to_global(0)
        with phase('other_gpus'):
            received = [None]
            torch.distributed.recv_object_list(received, source, device=_object_device())
            if isinstance(received[0], str):
                raise RuntimeError(f'The first pipeline stage could not make this batch: {received[0]}')
            sizes, described = received[0]
            if (check := getattr(self.model, 'nan_check', None)) is not None:
                check.add_batch(*described)
            label = []
            for size in sizes:
                t = None if size is None else torch.empty(size[0], dtype=size[1], device=_broadcast_device())
                if t is not None and t.numel():
                    dist.recv(t, source)
                label.append(t)
        return tuple(label)

    def _received_micro_batches(self):
        label = self._receive_label()
        # The last stage reads the label alone.
        micro_batches = [((torch.zeros(1),), micro_label)
                         for _, micro_label in split_batch((label[:1], label), self.gradient_accumulation_steps)]
        if self.waiting is None:
            return micro_batches
        shapes = shapes_of(label)
        device = self.waiting.place(shapes)
        if device is None:
            micro_batches = to_device(micro_batches, 'cpu')
        return self.waiting.settle(shapes, micro_batches, device)

    def _teacher_targets(self, features, label):
        """The teacher's output for this batch, one tensor per target, shaped and typed like the target it stands
        in for, computed micro batch by micro batch."""
        *target_list, _ = label
        target_list = target_list[:getattr(self.model, 'teacher_label_targets', None)]
        if self.teacher.finished():
            self.teacher.release(protect=getattr(self.model_engine, 'module', None))
            # lambda is 0 from here on, so the loss never reads these; they keep the label's shape.
            return [torch.zeros_like(t) for t in target_list]
        columns = None
        for micro_features, _ in self._micro_batches(features, label):
            with phase('teacher'):
                outputs = self.teacher.run(micro_features)
            if len(outputs) != len(target_list):
                raise RuntimeError(f'[teacher]: the teacher gives {len(outputs)} output tensors and the label has '
                                   f'{len(target_list)} targets')
            outputs = [fit_trailing_dim(o, t) for o, t in zip(outputs, target_list)]
            columns = [[o] for o in outputs] if columns is None else [c + [o] for c, o in zip(columns, outputs)]
        teacher_targets = []
        for column, target in zip(columns, target_list):
            teacher_target = torch.cat(column).to(target.device, target.dtype)
            if teacher_target.shape != target.shape:
                raise RuntimeError(f'[teacher]: the teacher output {tuple(teacher_target.shape)} does not match the '
                                   f'target {tuple(target.shape)} it stands in for')
            teacher_targets.append(teacher_target)
        return teacher_targets

    # The first stage reads the batches and the last one gets their labels; the stages between them never call __next__.
    # Parts of the code need to know the epoch, so it is synchronized.
    def sync_epoch(self):
        (self.epoch,) = max_over_ranks([self.epoch])

    def state_dict(self):
        return {
            'epoch': self.epoch,
            # One more than were given: checkpoints count the batch that used to be pulled ahead of its turn.
            'num_batches_pulled': self.num_batches_pulled + 1 if self.num_batches_pulled else 0,
            'batches_per_epoch': len(self.dataset),
        }

    def load_state_dict(self, state_dict):
        assert not self.iter_called
        self.epoch = state_dict['epoch']
        # state_dict() counts one more. A checkpoint saved right after the epoch rolled over has pulled none, and skips none.
        self.num_batches_pulled = max(state_dict['num_batches_pulled'] - 1, 0)
        saved = state_dict.get('batches_per_epoch')
        now = len(self.dataset)
        if saved is not None and saved != now:
            # Resumed on another number of GPUs or nodes, or with another micro batch size or
            # gradient_accumulation_steps: an epoch has another number of batches, so continue after
            # the same share of it. At most saved - 1 were done, so this stays below now.
            converted = self.num_batches_pulled * now // saved
            if is_main_process():
                print(f'WARNING: an epoch had {saved} batches when the checkpoint was saved and has {now} now: '
                      f'resuming epoch {self.epoch} after {converted} batches instead of {self.num_batches_pulled}, '
                      'about where it stopped.')
            self.num_batches_pulled = converted
        self._ready = ()
        # The resumed epoch decides which samples pad the final batch, so this has to happen
        # before the DataLoader is built or the first epoch after a resume walks a different
        # tail than the run that was interrupted.
        self._set_dataset_epoch()
        self.data = ()
        self._create_dataloader(skip_first_n_batches=self.num_batches_pulled)
        self.data = self._pull_batches_from_dataloader()
        # Recreate the dataloader after the first pass so that it won't skip
        # batches again (we only want it to skip batches the first time).
        self.recreate_dataloader = True


class SkipFirstNSampler(torch.utils.data.Sampler):
    def __init__(self, n, dataset_length):
        super().__init__()
        self.n = n
        self.dataset_length = dataset_length

    def __len__(self):
        return self.dataset_length

    def __iter__(self):
        for i in range(self.n, self.dataset_length):
            yield i


if __name__ == '__main__':
    from utils import common
    common.is_main_process = lambda: True
    from contextlib import contextmanager
    @contextmanager
    def _zero_first():
        yield
    common.zero_first = _zero_first

    from utils import dataset as dataset_util
    dataset_util.DEBUG = True

    from models import flux
    model = flux.CustomFluxPipeline.from_pretrained('/data2/imagegen_models/FLUX.1-dev', torch_dtype=torch.bfloat16)
    model.model_config = {'guidance': 1.0, 'dtype': torch.bfloat16}

    import toml
    dataset_manager = dataset_util.DatasetManager(model)
    with open('/home/anon/code/diffusion-pipe-configs/datasets/tiny1.toml') as f:
        dataset_config = toml.load(f)
    train_data = dataset_util.Dataset(dataset_config, model)
    dataset_manager.register(train_data)
    dataset_manager.cache()

    train_data.post_init(data_parallel_rank=0, data_parallel_world_size=1, per_device_batch_size=1, gradient_accumulation_steps=2)
    print(f'Dataset length: {len(train_data)}')

    for item in train_data:
        pass
