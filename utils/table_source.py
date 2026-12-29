"""Datasets stored as Parquet or Arrow tables: [[directory]] table = '...'.

One row is one sample. The media columns hold the bytes of the original files (a jpg, a png, an
mp4), not decoded pixels, so the trainer reads them exactly as it reads a file:

    sample_id      string            name of the sample, with its extension ("cat_01.jpg")
    image          binary            the image file, or null
    video          binary            the video file, or null
    mask           binary            the mask image, or null
    control_image  list<struct<bytes, width, height>>   reference images, any number per row
    control_video  list<struct<bytes, width, height, frames, fps>>
    caption        list<string>      (a plain string is read as a list of one)
    width, height  int32             size of the image or video, so buckets need no decoding
    frames         int32             1 for an image
    fps            float             of a video

binary or large_binary are both read, and a control list may hold plain binary items instead of
structs. A table from elsewhere with other column names is read through table_columns
({image = "img", caption = "text"}). Sources: a directory with a manifest.json written by
tools/folder_to_table.py, a directory of .parquet / .arrow files (a Hugging Face save_to_disk
directory is one), or one file.

A sample is named like a tar member: image_spec is [table file, "<row>/<column>/<name>"], so
seeds, the iteration order and the caches key on it as before. A mask or control image is a cell
reference string (make_cell_ref) where a path would otherwise be; open_media turns either into
something PIL and VideoFromFile open.
"""

import bisect
import hashlib
import io
import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from utils.common import write_atomic

logger = logging.getLogger(__name__)

TABLE_SUFFIXES = ('.parquet', '.arrow')
# Written by tools/folder_to_table.py while it converts, removed with the manifest: a folder that has it is unfinished.
CONVERTING_MARKER = '.converting'
MANIFEST_FILE = 'manifest.json'
SCHEMA_VERSION = 1
CELL_REF_PREFIX = 'table::'
_SEP = '::'

MEDIA_COLUMNS = ('image', 'video')
CONTROL_COLUMNS = ('control_image', 'control_video')
MASK_COLUMN = 'mask'
CAPTION_COLUMN = 'caption'
SIZE_COLUMNS = ('width', 'height', 'frames', 'fps')
LOGICAL_COLUMNS = ('sample_id', *MEDIA_COLUMNS, MASK_COLUMN, *CONTROL_COLUMNS, CAPTION_COLUMN, *SIZE_COLUMNS)
# What a name without a media extension is given, so the suffix still tells an image from a video
# (models/base.py PreprocessMediaFile, the metadata scan). The bytes decide the real format.
IMAGE_SUFFIX = '.png'
VIDEO_SUFFIX = '.mp4'
# Decoded Parquet column chunks a process keeps per column, of all its files together: a Parquet
# reader cannot take one row out of a row group, so without this, reading the rows of a row group
# one after the other decoded the whole chunk once per row. Two, so threads reading across the
# boundary of two row groups do not decode them in turn.
ROW_GROUP_CACHE = 2
# Table files a process keeps open (each holds a file descriptor and, for Parquet, its footer).
MAX_OPEN_FILES = 64
# A compressed Arrow file is refused for training: reading it decompresses it whole into memory.
# tools/folder_to_table.py --rechunk sets this, to read such a file once and rewrite it.
READ_COMPRESSED_ARROW = False
# The settings of a [[directory]] that name files and folders, which a table replaces.
FOLDER_KEYS = ('mask_path', 'control_path')


def is_table_file(path):
    return path is not None and Path(str(path)).suffix in TABLE_SUFFIXES


def is_cell_ref(value):
    return isinstance(value, str) and value.startswith(CELL_REF_PREFIX)


def _safe_name(name):
    return str(name).replace('/', '_').replace('\\', '_').replace(_SEP, '_')


def make_cell_ref(file, row, column, index, name):
    """A string standing for one cell of a table, where a path to a mask or control file would be.
    It ends with `name`, so Path(ref).suffix is the media's extension as for a file."""
    return _SEP.join([CELL_REF_PREFIX[:-len(_SEP)], str(file), str(int(row)), column,
                      '' if index is None else str(int(index)), _safe_name(name)])


def parse_cell_ref(ref):
    """(file, row, column, index or None) of make_cell_ref's string."""
    if not is_cell_ref(ref):
        raise ValueError(f'not a table cell reference: {ref!r}')
    file, row, column, index, _name = ref[len(CELL_REF_PREFIX):].rsplit(_SEP, 4)
    return file, int(row), column, (int(index) if index else None)


def member_name(row, column, name):
    """spec[1] of a sample stored in a table: its row, the column holding the media, its name."""
    return f'{int(row):09d}/{column}/{_safe_name(name)}'


def parse_member(member):
    row, column, _name = str(member).split('/', 2)
    return int(row), column


def media_suffix(name, column, video_extensions):
    """name with an extension of its kind (image or video) when it has none, or one of the other kind."""
    name = _safe_name(name)
    suffix = Path(name).suffix
    if column.endswith('video'):
        return name if suffix in video_extensions else name + VIDEO_SUFFIX
    if suffix and suffix not in video_extensions:
        return name
    return name + IMAGE_SUFFIX


def _cell_bytes(scalar):
    """The bytes of a media cell: binary, or a struct with a `bytes` field (a Hugging Face Image is one). None for a
    null cell, a struct whose `bytes` is null (an Image that was never embedded, only its path is set) and an empty one."""
    if not scalar.is_valid:
        return None
    if isinstance(scalar, pa.StructScalar):
        return _cell_bytes(scalar['bytes'])
    return scalar.as_py() or None


def _has_bytes_field(data_type):
    return pa.types.is_struct(data_type) and any(f.name == 'bytes' for f in data_type)


def _missing(array):
    """Booleans, True where a media cell has no bytes: null, a struct without `bytes`, or empty."""
    if _has_bytes_field(array.type):
        array = pc.struct_field(array, 'bytes')
    missing = array.is_null()
    if pa.types.is_binary(array.type) or pa.types.is_large_binary(array.type):
        missing = pc.or_(missing, pc.fill_null(pc.equal(pc.binary_length(array), 0), False))
    return missing.to_pylist()


_last_token = [0]
_token_lock = threading.Lock()


def _next_token():
    with _token_lock:
        _last_token[0] += 1
        return _last_token[0]


ARROW_FILE_MAGIC = b'ARROW1'


class TableFile:
    """One Parquet or Arrow file, read by row. One per process and file (table_file), shared by its
    threads. An Arrow file is memory mapped: reading a row touches its pages only."""

    def __init__(self, path):
        self.path = str(path)
        # Keys this file's decoded chunks; unlike id(), never reused by a later file.
        self.token = _next_token()
        stat = os.stat(self.path)
        self.stat = (stat.st_size, stat.st_mtime_ns)
        self.kind = 'parquet' if Path(self.path).suffix == '.parquet' else 'arrow'
        # pyarrow's ParquetFile is not safe to read from several threads at once (a crash, or
        # "ReadRangeCache did not find matching cache entry"), so its reads take turns.
        self.read_lock = threading.Lock()
        if self.kind == 'parquet':
            # pre_buffer=False: by default the file keeps the raw bytes of the row group it read last,
            # outside the decoded-chunk LRU, so the memory held grew with the number of open files.
            self._parquet = pq.ParquetFile(self.path, pre_buffer=False)
            metadata = self._parquet.metadata
            lengths = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
            self.schema = self._parquet.schema_arrow
            self._leaves = [metadata.row_group(0).column(j).path_in_schema
                            for j in range(metadata.num_columns)] if metadata.num_row_groups else []
        else:
            self._batches, self.schema = self._open_arrow()
            lengths = [batch.num_rows for batch in self._batches]
        self.starts = [0]
        for length in lengths:
            self.starts.append(self.starts[-1] + length)
        self.num_rows = self.starts[-1]

    def _open_arrow(self):
        source = pa.memory_map(self.path)
        mapped = source.read_buffer(source.size())
        source.seek(0)
        if source.size() == 0:
            raise RuntimeError(f'{self.path}: the file is empty')
        magic = source.read(len(ARROW_FILE_MAGIC))
        source.seek(0)
        if magic == ARROW_FILE_MAGIC:
            reader = pa.ipc.open_file(source)
            first = reader.get_batch(0) if reader.num_record_batches else None
            stream = None
        else:
            # The stream format (no footer), which Hugging Face datasets writes.
            stream = pa.ipc.open_stream(source)
            try:
                first = stream.read_next_batch()
            except StopIteration:
                first = None
        if first is not None and not READ_COMPRESSED_ARROW and not _inside(first, mapped):
            self._refuse_compressed()
        if stream is None:
            batches = [first] + [reader.get_batch(i) for i in range(1, reader.num_record_batches)] if first is not None else []
            schema = reader.schema
        else:
            batches = [] if first is None else [first]
            batches.extend(stream)
            schema = stream.schema
        if not READ_COMPRESSED_ARROW and not all(_inside(batch, mapped) for batch in batches):
            self._refuse_compressed()
        return batches, schema

    def _refuse_compressed(self):
        raise ValueError(
            f'{self.path}: the Arrow file is compressed, so reading it would load it into memory whole. '
            'Rewrite it uncompressed (tools/folder_to_table.py --rechunk ... --format arrow) or as Parquet.')

    @property
    def num_units(self):
        return len(self.starts) - 1

    def unit_of(self, row):
        if not 0 <= row < self.num_rows:
            raise IndexError(f'{self.path}: row {row} out of range (the file has {self.num_rows} rows)')
        return bisect.bisect_right(self.starts, row) - 1

    def has_column(self, column):
        return column in self.schema.names

    def read_unit(self, unit, columns):
        """The columns (names, or Parquet leaf paths like control_image.list.element.width) of one row
        group or record batch, as a Table."""
        if self.kind == 'parquet':
            with self.read_lock:
                return self._parquet.read_row_group(unit, columns=list(columns))
        return pa.Table.from_batches([self._batches[unit]]).select(list(columns))

    def _column_of_unit(self, unit, column):
        if self.kind == 'arrow':
            return self._batches[unit].column(column)
        key = (self.token, unit, column)
        array = _decoded_get(key)
        if array is None:
            with self.read_lock:
                # Another thread may have decoded it while this one waited.
                array = _decoded_get(key)
                if array is None:
                    array = self._parquet.read_row_group(unit, columns=[column]).column(0)
                    _decoded_put(key, array)
        return array

    def cell(self, row, column, index=None):
        """The bytes of a media cell (None when it is null), or of item `index` of a list cell."""
        unit = self.unit_of(row)
        scalar = self._column_of_unit(unit, column)[row - self.starts[unit]]
        if index is None:
            return _cell_bytes(scalar)
        if not scalar.is_valid or index >= len(scalar.values):
            return None
        return _cell_bytes(scalar.values[index])

    def null_mask(self, unit, column):
        """A list of bools, True where the column has no bytes in this unit (null, a struct with a null `bytes`, or
        an empty cell). A Parquet row group's statistics answer it without reading the media when the unit has no
        nulls or is all null: of the `bytes` leaf for a struct column (a Hugging Face Image), whose null count counts
        a null struct as well as a null `bytes`. Statistics cannot see an empty cell: those are found only when
        the data is read anyway."""
        length = self.starts[unit + 1] - self.starts[unit]
        if self.kind == 'parquet':
            struct = _has_bytes_field(self.schema.field(column).type)
            leaf = f'{column}.bytes' if struct else column
            leaves = [j for j, name in enumerate(self._leaves) if name == leaf or (not struct and name.startswith(column + '.'))]
            if len(leaves) == 1:
                stats = self._parquet.metadata.row_group(unit).column(leaves[0]).statistics
                if stats is not None and stats.has_null_count:
                    if stats.null_count == 0:
                        return [False] * length
                    if stats.null_count == length:
                        return [True] * length
            # Only the bytes of a struct: its path is not read.
            array = self.read_unit(unit, [leaf]).column(0)
        else:
            array = self._batches[unit].column(column)
        return _missing(array)

    def list_lengths(self, unit, column):
        """The number of items of a list column in each row of this unit (0 for null). From a Parquet
        file, the lengths come from a small struct field (width) when there is one, not the bytes."""
        column_type = self.schema.field(column).type
        if pa.types.is_null(column_type):
            return [0] * (self.starts[unit + 1] - self.starts[unit])
        if not (pa.types.is_list(column_type) or pa.types.is_large_list(column_type)):
            raise RuntimeError(f'{self.path}: the column {column!r} is {column_type}, not a list of media (a list of '
                               'binary, or of structs with a binary field)')
        if self.kind == 'parquet':
            field = column_type.value_type
            leaf = column
            if pa.types.is_struct(field):
                small = [f.name for f in field if not (pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type))]
                # The list's item is called "element" or "item" by the writer (use_compliant_nested_type), so
                # the leaf is looked up, not spelled.
                leaves = [name for name in self._leaves if name.startswith(column + '.') and name.endswith('.' + small[0])] if small else []
                if leaves:
                    leaf = leaves[0]
            array = self.read_unit(unit, [leaf]).column(0)
        else:
            array = self._batches[unit].column(column)
        return pc.fill_null(pc.list_value_length(array), 0).to_pylist()

    def footer_bytes(self):
        return self._parquet.metadata.serialized_size if self.kind == 'parquet' else 0

    def largest_chunks(self, columns):
        """{column: (decoded bytes, row group)} of the largest decoded chunk of each column (of its
        Parquet leaves together). Empty for an Arrow file: it is memory mapped, so reading a row holds
        no more than its own pages."""
        if self.kind == 'arrow':
            return {}
        metadata = self._parquet.metadata
        largest = {}
        for unit in range(metadata.num_row_groups):
            group = metadata.row_group(unit)
            for column in columns:
                size = sum(group.column(j).total_uncompressed_size for j, leaf in enumerate(self._leaves)
                           if leaf == column or leaf.startswith(column + '.'))
                if size > largest.get(column, (0, None))[0]:
                    largest[column] = (size, unit)
        return largest


def _inside(batch, mapped):
    """True when every buffer of the batch points into the memory map (an uncompressed file)."""
    low, high = mapped.address, mapped.address + mapped.size
    return all(low <= buffer.address < high
               for column in batch.columns for buffer in column.buffers() if buffer is not None and buffer.size)


class _ProcessState:
    """What one process keeps open: the files, and the decoded Parquet chunks of all of them, in
    two LRUs. Made again after a fork: a forked data loader worker opens its own, as with tar
    files, and does not inherit a lock another thread held."""

    def __init__(self):
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.files = OrderedDict()
        self.decoded = OrderedDict()


_state = _ProcessState()


def _after_fork_in_child():
    # A lock another thread held at the fork would never be released in the child.
    global _state, _token_lock
    _state = _ProcessState()
    _token_lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _process_state():
    global _state
    if _state.pid != os.getpid():
        _state = _ProcessState()
    return _state


def _decoded_get(key):
    state = _process_state()
    with state.lock:
        array = state.decoded.get(key)
        if array is not None:
            state.decoded.move_to_end(key)
        return array


def _decoded_put(key, array):
    """Keeps the ROW_GROUP_CACHE most recent chunks of each column, of all files together, so the
    memory a process holds does not grow with the number of files it reads."""
    state = _process_state()
    with state.lock:
        state.decoded[key] = array
        same_column = [k for k in state.decoded if k[2] == key[2]]
        for old in same_column[:-ROW_GROUP_CACHE]:
            del state.decoded[old]


def table_file(path):
    """The open TableFile of a path in this process. At most MAX_OPEN_FILES stay open; the least
    recently used is closed once no thread reads it any more."""
    state = _process_state()
    path = str(path)
    with state.lock:
        handle = state.files.get(path)
        if handle is not None:
            state.files.move_to_end(path)
            return handle
    try:
        handle = TableFile(path)
    except (pa.ArrowException, OSError) as e:
        raise RuntimeError(f'{path}: not a readable Parquet or Arrow file ({type(e).__name__}: {e})') from e
    with state.lock:
        handle = state.files.setdefault(path, handle)
        state.files.move_to_end(path)
        while len(state.files) > MAX_OPEN_FILES:
            _, old = state.files.popitem(last=False)
            _forget_decoded(state, old)
        return handle


def _forget_decoded(state, handle):
    for key in [k for k in state.decoded if k[0] == handle.token]:
        del state.decoded[key]


def forget_files(paths):
    """Closes these files in this process and drops their decoded chunks."""
    state = _process_state()
    with state.lock:
        for path in paths:
            handle = state.files.pop(str(path), None)
            if handle is not None:
                _forget_decoded(state, handle)


def forget_changed_files(paths):
    """Closes the open files among paths that were replaced since they were opened, so a second run
    in the same process does not read an old footer."""
    state = _process_state()
    with state.lock:
        for path in paths:
            handle = state.files.get(str(path))
            if handle is None:
                continue
            try:
                stat = os.stat(path)
                current = (stat.st_size, stat.st_mtime_ns)
            except OSError:
                current = None
            if current != handle.stat:
                del state.files[str(path)]
                _forget_decoded(state, handle)


def open_media(path_or_ref):
    """A path unchanged, or for a table cell reference a file object with the cell's bytes. PIL's
    Image.open and VideoFromFile take either."""
    if not is_cell_ref(path_or_ref):
        return path_or_ref
    file, row, column, index = parse_cell_ref(path_or_ref)
    data = table_file(file).cell(row, column, index)
    if data is None:
        raise FileNotFoundError(f'{path_or_ref}: the cell is empty')
    return io.BytesIO(data)


def open_member(spec):
    """A file object with the media of a sample whose image_spec names a table file."""
    row, column = parse_member(spec[1])
    data = table_file(spec[0]).cell(row, column)
    if data is None:
        raise FileNotFoundError(f'{spec[0]}: row {row} has no {column}')
    return io.BytesIO(data)


def media_path_label(value):
    """A path or a cell reference as a short human readable label for messages."""
    if is_cell_ref(value):
        file, row, column, index = parse_cell_ref(value)
        return f'{file} row {row} {column}' + ('' if index is None else f'[{index}]')
    return str(value)


class TableSource:
    """The files of a [[directory]] table = ..., in order, with the column names to read."""

    def __init__(self, location, column_map=None):
        self.location = Path(os.path.expanduser(str(location)))
        if not self.location.exists():
            raise RuntimeError(f'Invalid table: {self.location} does not exist')
        self.manifest = None
        if self.location.is_dir():
            if (self.location / CONVERTING_MARKER).exists():
                raise RuntimeError(f'Invalid table: {self.location} holds {CONVERTING_MARKER}: the conversion that wrote '
                                   'it did not finish (it was stopped, or the disk filled), so its shards are a part '
                                   'of the dataset. Convert again into an empty folder.')
            manifest = self.location / MANIFEST_FILE
            if manifest.exists():
                with open(manifest, encoding='utf-8') as f:
                    self.manifest = json.load(f)
                version = self.manifest.get('schema_version')
                if version != SCHEMA_VERSION:
                    raise ValueError(f'{manifest}: schema_version {version!r} is not supported (expected '
                                     f'{SCHEMA_VERSION}). Convert the dataset again with tools/folder_to_table.py.')
                self.files = [self.location / shard['file'] for shard in self.manifest['shards']]
                listed = {file.name for file in self.files}
                unlisted = sorted(p.name for p in self.location.iterdir()
                                  if p.suffix in TABLE_SUFFIXES and not p.name.startswith('.') and p.name not in listed)
                if unlisted:
                    logger.warning(f'{self.location}: {", ".join(unlisted[:5])}{" ..." if len(unlisted) > 5 else ""} '
                                   f'is not in {MANIFEST_FILE} and is not read. Remove it, or convert the dataset again '
                                   'to list it.')
            else:
                # Not the hidden files (macOS AppleDouble ._x.parquet, a writer's temporary file).
                self.files = sorted(p for p in self.location.iterdir()
                                    if p.suffix in TABLE_SUFFIXES and not p.name.startswith('.'))
            if not self.files:
                raise RuntimeError(f'Invalid table: {self.location} holds no {" or ".join(TABLE_SUFFIXES)} files')
        elif self.location.suffix in TABLE_SUFFIXES:
            self.files = [self.location]
        else:
            raise RuntimeError(f'Invalid table: {self.location} is not a directory or a '
                               f'{" / ".join(TABLE_SUFFIXES)} file')
        for file in self.files:
            if not file.is_file():
                raise RuntimeError(f'Invalid table: {file} does not exist')
        if self.manifest is not None:
            for shard, file in zip(self.manifest['shards'], self.files):
                if 'bytes' in shard and os.path.getsize(file) != shard['bytes']:
                    raise RuntimeError(f'{file}: {os.path.getsize(file)} bytes, but {MANIFEST_FILE} says '
                                       f'{shard["bytes"]}; the file was changed or not copied whole')
        self.files = [str(file.resolve()) for file in self.files]
        forget_changed_files(self.files)
        column_map = dict(column_map or {})
        unknown = sorted(set(column_map) - set(LOGICAL_COLUMNS))
        if unknown:
            raise ValueError(f'table_columns: {", ".join(unknown)} is not a table column; the columns are '
                             f'{", ".join(LOGICAL_COLUMNS)}')
        self.column_map = column_map

    def column(self, logical):
        return self.column_map.get(logical, logical)

    def identity(self):
        """What changes when a file of the table is replaced or one is added: the names and sizes of the files, and
        the sha256 of each that the manifest records (tools/folder_to_table.py writes them; --verify checks them).
        Not the modification times: copying or restoring a table (cp, rsync without -t, another node's copy) changes
        them and would throw away every cache of a table whose content is the same. No hash of the content otherwise:
        the files can be terabytes on a slow disk, so a table without a manifest does not see a file replaced by one
        of the same size."""
        shards = self.manifest['shards'] if self.manifest is not None else [{}] * len(self.files)
        entries = [[os.path.basename(file), os.path.getsize(file), shard.get('sha256')]
                   for file, shard in zip(self.files, shards)]
        return hashlib.sha1(json.dumps([entries, self.column_map], sort_keys=True).encode()).hexdigest()[:16]

    def media_columns_present(self):
        """The physical names of the blob columns a training run may read."""
        first = table_file(self.files[0])
        names = [self.column(c) for c in (*MEDIA_COLUMNS, MASK_COLUMN, *CONTROL_COLUMNS)]
        return [name for name in names if first.has_column(name)]

    def check_read_memory(self, limit_mb, threads=1):
        """Stop before training when a process that reads rows with so many threads holds more than limit_mb (None: no check)."""
        if limit_mb is None:
            return
        if not isinstance(limit_mb, (int, float)) or isinstance(limit_mb, bool) or limit_mb <= 0:
            raise ValueError(f'table_max_read_memory_mb must be a positive number or left out, got {limit_mb!r}')
        needed, worst = self.read_memory_bytes(threads)
        if needed > limit_mb * 1024 * 1024:
            where = f' (the largest is row group {worst[1]} of {worst[0]})' if worst else ''
            more = f', one more for each of the other media_decode_threads (of {threads})' if threads > 1 else ''
            raise RuntimeError(
                f'{self.location}: reading the table holds about {needed / 2**20:.0f} MB in each data loader process, '
                f'over table_max_read_memory_mb = {limit_mb}: {ROW_GROUP_CACHE + 1} decoded row groups of each media '
                f'column{where}{more} and the footers of up to {MAX_OPEN_FILES} open files. A Parquet reader decodes a '
                'whole row group to take one row out of it. Rewrite the table with smaller row groups '
                '(tools/folder_to_table.py --rechunk), convert it to Arrow, or raise the limit.')

    def read_memory_bytes(self, threads=1):
        """(bytes, (file, row group) of the largest chunk or None): what one process holds at most to read
        rows of this table. The decoded-chunk LRU keeps ROW_GROUP_CACHE chunks of each media column over
        all files, plus the one being decoded, and up to MAX_OPEN_FILES files stay open, each with its
        footer. Each further thread adds the chunk it decodes, of a column
        of pictures (videos are read one at a time); the threads take turns on one file."""
        columns = self.media_columns_present()
        largest, footers, worst = {}, [], (0, None)
        for file in self.files:
            handle = table_file(file)
            footers.append(handle.footer_bytes())
            for column, (size, unit) in handle.largest_chunks(columns).items():
                largest[column] = max(largest.get(column, 0), size)
                if size > worst[0]:
                    worst = (size, (file, unit))
        footers.sort(reverse=True)
        needed = sum(footers[:MAX_OPEN_FILES]) + (ROW_GROUP_CACHE + 1) * sum(largest.values())
        pictures = [size for column, size in largest.items() if column != self.column('video')]
        needed += (min(threads, len(self.files)) - 1) * max(pictures, default=0)
        return needed, worst[1]

    def control_columns(self):
        """The reference columns any file has (a file without one has no references of that kind)."""
        handles = [table_file(file) for file in self.files]
        return [self.column(c) for c in CONTROL_COLUMNS if any(h.has_column(self.column(c)) for h in handles)]

    def control_count(self, cache_file=None):
        """The most reference images (control_image and control_video together) any row has: from the
        manifest, else counted once and kept in cache_file, keyed by the table's identity."""
        if self.manifest is not None and 'max_controls' in self.manifest:
            return int(self.manifest['max_controls'])
        identity = self.identity()
        if cache_file is not None and Path(cache_file).exists():
            try:
                recorded = json.loads(Path(cache_file).read_text())
                if recorded.get('identity') == identity:
                    return int(recorded['max_controls'])
            except (ValueError, KeyError):
                pass
        columns = self.control_columns()
        most = 0
        if columns:
            for file in self.files:
                handle = table_file(file)
                # A shard without the column has no references (iter_listing treats it so).
                present = [c for c in columns if handle.has_column(c)]
                for unit in range(handle.num_units if present else 0):
                    lengths = [sum(x) for x in zip(*(handle.list_lengths(unit, c) for c in present))]
                    most = max(most, max(lengths, default=0))
        if cache_file is not None:
            Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
            write_atomic(cache_file, json.dumps({'identity': identity, 'max_controls': most}).encode())
        return most


def _as_captions(value):
    """The captions of a row as a list of stripped, non-empty strings, as the folder loader reads a .txt; None when a
    row has none (the column is null, or every caption is blank)."""
    if value is None:
        return None
    items = [value] if isinstance(value, str) else [str(c) for c in value if c is not None]
    items = [c.strip() for c in items]
    items = [c for c in items if c]
    return items or None


def iter_listing(source, video_extensions, control_count, allow_missing_controls, absent_control, absent_counts):
    """The metadata listing of a table, row by row in file and row order: what
    DirectoryDataset._write_intermediate_metadata writes for a folder (image_spec, caption_file,
    mask_file, control_file, control_extra_file, caption), and the size columns the table has
    (_width, _height, _frames, _fps), so the metadata scan does not decode the media. Reads the
    small columns of a row group at a time; of the media columns only which cells are null.
    absent_counts (a Counter) gets the number of samples missing each further reference."""
    image_column, video_column = source.column('image'), source.column('video')
    mask_column = source.column(MASK_COLUMN)
    small = {logical: source.column(logical) for logical in ('sample_id', CAPTION_COLUMN, *SIZE_COLUMNS)}
    shards = source.manifest['shards'] if source.manifest is not None else [{}] * len(source.files)
    listed = skipped = 0
    for file, shard in zip(source.files, shards):
        empty_rows = []
        handle = table_file(file)
        if 'rows' in shard and handle.num_rows != shard['rows']:
            raise RuntimeError(f'{file}: {handle.num_rows} rows, but {MANIFEST_FILE} says {shard["rows"]}')
        if not (handle.has_column(image_column) or handle.has_column(video_column)):
            raise RuntimeError(f'{file}: the table has no {image_column!r} or {video_column!r} column')
        for column in (image_column, video_column):
            if handle.has_column(column):
                column_type = handle.schema.field(column).type
                if pa.types.is_struct(column_type) and not _has_bytes_field(column_type):
                    raise RuntimeError(f'{file}: the column {column!r} is a struct without a `bytes` field '
                                       f'({column_type}); a media column is binary, or a struct with `bytes` (a Hugging '
                                       'Face Image)')
        present = {logical: name for logical, name in small.items() if handle.has_column(name)}
        controls = [c for c in source.control_columns() if handle.has_column(c)]
        for unit in range(handle.num_units):
            start = handle.starts[unit]
            length = handle.starts[unit + 1] - start
            values = handle.read_unit(unit, list(present.values())).to_pydict() if present else {}
            columns = {logical: values[name] for logical, name in present.items()}
            image_null = handle.null_mask(unit, image_column) if handle.has_column(image_column) else [True] * length
            video_null = handle.null_mask(unit, video_column) if handle.has_column(video_column) else [True] * length
            mask_null = handle.null_mask(unit, mask_column) if handle.has_column(mask_column) else None
            lengths = {c: handle.list_lengths(unit, c) for c in controls} if control_count else {}
            for i in range(length):
                row = start + i
                if not image_null[i] and not video_null[i]:
                    raise RuntimeError(f'{file}: row {row} has both an {image_column} and a {video_column}; '
                                       'a row is one sample, put the other in a row of its own')
                if image_null[i] and video_null[i]:
                    # A failed download in a scraped table: skipped as the folder loader skips a file it cannot open.
                    empty_rows.append(row)
                    continue
                column = video_column if image_null[i] else image_column
                sample_id = columns.get('sample_id', [None] * length)[i]
                name = media_suffix(sample_id if sample_id else str(row),
                                    'video' if column == video_column else 'image', video_extensions)
                result = {
                    'image_spec': [file, member_name(row, column, name)],
                    'caption_file': '',
                    'caption': _as_captions(columns[CAPTION_COLUMN][i]) if CAPTION_COLUMN in columns else None,
                    'mask_file': (make_cell_ref(file, row, mask_column, None, 'mask.png')
                                  if mask_null is not None and not mask_null[i] else None),
                }
                for logical in SIZE_COLUMNS:
                    value = columns.get(logical, [None] * length)[i]
                    result['_' + logical] = None if value is None else float(value)
                if control_count:
                    refs = []
                    for c in controls:
                        kind = 'video' if c == source.column('control_video') else 'image'
                        for index in range(lengths[c][i]):
                            refs.append(make_cell_ref(file, row, c, index,
                                                      media_suffix(f'{c}_{index}', kind, video_extensions)))
                    if not refs:
                        raise RuntimeError(f'{file}: row {row} has no reference image; every sample of a table with '
                                           f'{", ".join(controls)} needs at least one')
                    if len(refs) < control_count:
                        if not allow_missing_controls:
                            raise RuntimeError(
                                f'{file}: row {row} has {len(refs)} reference image(s) and other rows have '
                                f'{control_count}. Set allow_missing_controls = true to train the rows with fewer.')
                        for number in range(len(refs) + 1, control_count + 1):
                            absent_counts[number] += 1
                        refs += [absent_control] * (control_count - len(refs))
                    result['control_file'] = refs[0]
                    if control_count > 1:
                        result['control_extra_file'] = refs[1:]
                listed += 1
                yield result
        if empty_rows:
            skipped += len(empty_rows)
            logger.warning(f'{file}: {len(empty_rows)} row(s) have neither an {image_column} nor a {video_column} '
                           f'(null or empty) and are skipped, the first of them row {empty_rows[0]}.')
    if skipped and not listed:
        raise RuntimeError(f'{source.location}: none of its {skipped} rows has the bytes of an {image_column} or a '
                           f'{video_column}. A Hugging Face table exported with only the file paths (Dataset.to_parquet '
                           'of an Image column made from paths) holds no media: embed the files first '
                           '(datasets.Image bytes) or convert the folder with tools/folder_to_table.py.')


def table_captions(source):
    """([(None, Path(name))], [captions or None]) of every row of a table, in order, read from its
    caption and sample_id columns only (utils/captions.py enumerate_captions)."""
    specs, captions = [], []
    caption_column, id_column = source.column(CAPTION_COLUMN), source.column('sample_id')
    for file in source.files:
        handle = table_file(file)
        columns = [c for c in (caption_column, id_column) if handle.has_column(c)]
        media = [c for c in (source.column('image'), source.column('video')) if handle.has_column(c)]
        for unit in range(handle.num_units):
            start = handle.starts[unit]
            length = handle.starts[unit + 1] - start
            values = handle.read_unit(unit, columns).to_pydict() if columns else {}
            ids = values.get(id_column, [None] * length)
            texts = values.get(caption_column, [None] * length)
            # The rows iter_listing lists: those with an image or a video.
            masks = [handle.null_mask(unit, c) for c in media]
            for i in range(length):
                if masks and all(mask[i] for mask in masks):
                    continue
                specs.append((None, Path(_safe_name(ids[i]) if ids[i] else str(start + i))))
                captions.append(_as_captions(texts[i]))
    return specs, captions


_interleave_warned = set()


def warn_if_interleaved(table_location, specs):
    """One warning per table when the rows of a bucket (`specs`: its image_spec values) are spread over most of the
    row groups of a Parquet file. Reading a row decodes its whole row group, so caching a bucket then decodes most of
    the file, once for each bucket, and training reads a row group for every sample. A table written by
    tools/folder_to_table.py from a folder is sorted by aspect ratio and has little of this."""
    if table_location in _interleave_warned or len(specs) == 0:
        return
    touched, totals, rows = {}, {}, 0
    for file, member in specs:
        handle = table_file(file)
        if handle.kind != 'parquet':
            continue
        touched.setdefault(file, set()).add(handle.unit_of(parse_member(member)[0]))
        totals[file] = handle.num_units
        rows += 1
    if not touched:
        return
    units = sum(len(v) for v in touched.values())
    total_units = sum(totals[f] for f in touched)
    total_rows = sum(table_file(f).num_rows for f in touched)
    if total_units >= 8 and units > total_units / 2 and rows < total_rows / 4:
        _interleave_warned.add(table_location)
        logger.warning(
            f'{table_location}: a bucket of {rows} of the {total_rows} rows is spread over {units} of the {total_units} '
            'row groups, and reading a Parquet row decodes its whole row group, so caching the buckets reads most '
            'of the table once per bucket (and each training sample reads a row group). Rewrite it sorted by bucket '
            '(a table converted by tools/folder_to_table.py from a folder is sorted by aspect ratio), as Arrow '
            '(--rechunk ... --format arrow, memory mapped: a row costs its own pages), or with smaller row groups '
            '(--row-group-mb).')
