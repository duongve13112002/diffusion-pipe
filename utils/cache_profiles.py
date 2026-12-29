"""Immutable tensor references for caption/dataset configuration profiles."""

import contextlib
import hashlib
import json
import logging
import os
import socket
from array import array
from pathlib import Path
import sqlite3
import zipfile

import datasets
from datasets.fingerprint import Hasher
import numpy as np

from utils.cache_rows import open_shard, read_rows, row_places


logger = logging.getLogger(__name__)

# What np.load raises for an .npz that is missing, cut off, empty or of another layout.
UNREADABLE_NPZ = (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile)


def row_key(row, columns):
    payload = {column: row[column] for column in columns}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def row_digests(dataset, columns, batch_size=10_000):
    """row_key of every row, as its first 128 bits, read in Arrow batches rather than row by row."""
    digests = []
    for batch in dataset.select_columns(columns).iter(batch_size=batch_size):
        for values in zip(*(batch[column] for column in columns)):
            payload = json.dumps(dict(zip(columns, values)), sort_keys=True, ensure_ascii=False)
            digests.append(hashlib.sha256(payload.encode()).digest()[:16])
    return np.array(digests, dtype='S16')


def value_digests(dataset, column, batch_size=10_000):
    """128-bit digest of json.dumps of one column, the key the legacy lookups used."""
    return np.array([hashlib.sha256(json.dumps(value).encode()).digest()[:16]
                     for batch in dataset.select_columns([column]).iter(batch_size=batch_size)
                     for value in batch[column]], dtype='S16')


class DigestIndex:
    """Map 128-bit row digests to integers with a sorted numpy array.

    This replaces SQLite tables that were filled and then queried one row at a time. Each
    statement is a lock and page-read round trip on network storage, so building a profile
    for a large dataset took minutes before training could start. Here a whole profile is a
    sort and one vectorized search, with no Python dictionary of millions of entries.
    Duplicate keys keep their first value, as INSERT OR IGNORE did.
    """

    def __init__(self, keys, values):
        keys, first = np.unique(np.asarray(keys, dtype='S16'), return_index=True)
        self.keys = keys
        self.values = np.asarray(values, dtype=np.int64)[first]

    def lookup(self, keys):
        """The value of each key, or -1 where it is absent."""
        keys = np.asarray(keys, dtype='S16')
        if not len(self.keys):
            return np.full(len(keys), -1, dtype=np.int64)
        position = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return np.where(self.keys[position] == keys, self.values[position], -1)

    def save(self, path):
        # The host too: nodes caching at once share the volume, and their pids can coincide.
        temporary = path.with_name(f'{path.name}.{socket.gethostname()}-{os.getpid()}.tmp')
        with open(temporary, 'wb') as handle:
            np.savez(handle, keys=self.keys, values=self.values)
        os.replace(temporary, path)

    @classmethod
    def load(cls, path):
        try:
            with np.load(path) as stored:
                index = cls.__new__(cls)
                index.keys, index.values = stored['keys'], stored['values']
                return index
        except UNREADABLE_NPZ:
            return None


class RowsByImage:
    """Rows of several datasets looked up by image_spec; a later row for an image wins."""

    def __init__(self, sources):
        self.sources = sources
        self.offsets = np.cumsum([0] + [len(source) for source in sources])
        keys = (np.concatenate([value_digests(source, 'image_spec') for source in sources])
                if sources else np.empty(0, dtype='S16'))
        # Reversed, so the first occurrence DigestIndex keeps is the last row (INSERT OR REPLACE).
        self.index = DigestIndex(keys[::-1], np.arange(len(keys))[::-1])

    def get(self, image_specs):
        """A fresh dict per image_spec, or None, fetched in one Arrow gather per source."""
        keys = [json.dumps(image_spec) for image_spec in image_specs]
        found = self.index.lookup(np.array([hashlib.sha256(key.encode()).digest()[:16] for key in keys],
                                           dtype='S16'))
        owner = np.searchsorted(self.offsets, found, side='right') - 1
        rows = [None] * len(keys)
        for number, source in enumerate(self.sources):
            wanted = np.flatnonzero((found >= 0) & (owner == number))
            if not len(wanted):
                continue
            columns = source[(found[wanted] - self.offsets[number]).tolist()]
            for position, values in zip(wanted.tolist(), zip(*columns.values())):
                row = dict(zip(columns, values))
                if json.dumps(row['image_spec']) == keys[position]:
                    rows[position] = row
        return rows


def align_legacy_metadata(metadata, iteration_path, path):
    """Recover the actual legacy tensor order from its saved iteration mapping, not a seed guess."""
    iteration = datasets.load_from_disk(str(iteration_path))
    path = Path(path) / Hasher.hash([metadata._fingerprint, iteration._fingerprint])
    if path.joinpath('aligned').exists():
        return datasets.load_from_disk(str(path / 'aligned'))
    path.mkdir(parents=True, exist_ok=True)
    keys = value_digests(iteration, 'image_spec')
    latents_idx = np.asarray(iteration['latents_idx'], dtype=np.int64)
    order = np.argsort(keys, kind='stable')
    keys, latents_idx = keys[order], latents_idx[order]
    if ((keys[1:] == keys[:-1]) & (latents_idx[1:] != latents_idx[:-1])).any():
        raise ValueError('Ambiguous legacy latent ordering')
    original = DigestIndex(keys, latents_idx).lookup(value_digests(metadata, 'image_spec'))
    if (original < 0).any():
        raise ValueError('Legacy iteration order does not cover its metadata')
    if not np.array_equal(np.sort(original), np.arange(len(metadata))):
        raise ValueError('Legacy latent indices are not a complete contiguous mapping')
    metadata.select(np.argsort(original), keep_in_memory=True).save_to_disk(str(path / 'aligned'))
    return datasets.load_from_disk(str(path / 'aligned'))


def roll_back_interrupted_write(path):
    """Roll the SQLite database of the cache at `path` back to its last commit if the process
    writing it was killed. Cache keeps a transaction open between commits; once it held more rows
    than SQLite's page cache, a hot journal is left beside metadata.db, which only a read-write
    connection can roll back: a read-only one fails with 'attempt to write a readonly database'.
    SQLite rolls a journal back only when no live process holds its lock, so a cache still being
    written is left alone."""
    db = Path(path) / 'metadata.db'
    if not db.with_name('metadata.db-journal').exists():
        return
    con = sqlite3.connect(str(db))
    try:
        con.execute('SELECT COUNT(*) FROM sqlite_master').fetchone()
    finally:
        con.close()


class ReadOnlyCache:
    """Read the legacy SQLite/shard format without ever clearing or claiming it."""

    def __init__(self, path, identity=None, encoder_key=None, allow_unrecorded=False):
        self.path = Path(path)
        if allow_unrecorded:
            roll_back_interrupted_write(self.path)
        self.con = sqlite3.connect(self.path.joinpath('metadata.db').resolve().as_uri() + '?mode=ro', uri=True)
        self.fingerprint = self.con.execute('SELECT value FROM fingerprint').fetchone()[0]
        self.count = self.con.execute('SELECT COUNT(*) FROM items').fetchone()[0]
        self.identity = None
        self.content_digest = None
        self.encoder_key = ''
        manifest = self.path / 'cache_manifest.json'
        record = {}
        if manifest.exists():
            record = json.loads(manifest.read_text(encoding='utf-8'))
            self.identity = record.get('identity')
            self.content_digest = record.get('content_digest')
            self.encoder_key = record.get('encoder_key', '')
        if allow_unrecorded:
            # A cache still being filled records at most who fills it (Cache writes the identity
            # when it starts, the rest once complete); what it does not record is not checked.
            if self.identity is None:
                identity = None
            if 'encoder_key' not in record:
                encoder_key = None
        if (identity and identity != self.identity) or (encoder_key is not None and encoder_key != self.encoder_key):
            self.con.close()
            raise ValueError(f'Incompatible encoder identity in {self.path}')
        self.open_files = {}
        self.pid = os.getpid()
        # Filled by load_index(); until then every read looks its location up in SQLite.
        self._shard = self._offset = self._size = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(con=None, open_files={}, pid=None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _ensure_process(self):
        # DataLoader workers must not share SQLite objects inherited by fork.
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()

    def _ensure_reader(self):
        self._ensure_process()
        if self.con is None:
            self.con = sqlite3.connect(self.path.joinpath('metadata.db').resolve().as_uri() + '?mode=ro', uri=True)

    def load_index(self):
        """Read the item and shard tables into arrays, as the legacy Cache keeps them in RAM.

        Otherwise every sample costs two random B-tree lookups. That is cheap on a local disk
        but means page reads and lock round trips on network storage, which made training
        reads much slower than the legacy cache. Loaded in the parent before DataLoader
        workers fork, the arrays are shared copy-on-write. About 20 bytes per item.
        """
        if self._offset is not None:
            return
        self._ensure_reader()
        if self.count and self.con.execute('SELECT MIN(rowid), MAX(rowid) FROM items').fetchone() != (1, self.count):
            raise ValueError(f'Non-contiguous item rows in {self.path}')
        self._shard, self._offset, self._size = row_places(self.con)
        self.close()  # Not needed any more; workers never reopen it.

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return read_rows([(self, index)])[0]

    def locate(self, index):
        """Where the bytes of row `index` are: (open file, offset, size)."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._offset is not None:
            self._ensure_process()
            shard, offset, size = int(self._shard[index]), int(self._offset[index]), int(self._size[index])
        else:
            self._ensure_reader()
            shard, shard_index = self.con.execute(
                'SELECT shard, shard_index FROM items WHERE rowid=?', (int(index) + 1,)).fetchone()
            offset, size = self.con.execute(
                f'SELECT offset, size FROM shard_{int(shard)} WHERE rowid=?', (int(shard_index) + 1,)).fetchone()
        return open_shard(self.open_files, self.path, shard), offset, size

    def close(self):
        for handle in self.open_files.values():
            handle.close()
        self.open_files.clear()
        if self.con is not None:
            self.con.close()
            self.con = None


class PrefixCache:
    """A cache that holds only the first `count` of `total` rows, read as it stands: what an
    interrupted run leaves, since rows are written in order. Never written to, never cleared."""

    def __init__(self, reader, total):
        self.reader = reader
        self.total = total
        self.count = 0 if reader is None else len(reader)
        if self.count > total:
            raise ValueError(f'{reader.path} holds {self.count} rows but there are only {total} inputs.')
        if reader is not None and hasattr(reader, 'load_index'):
            reader.load_index()

    def __len__(self):
        return self.total

    def is_available(self, index):
        return 0 <= index < self.count

    def available_mask(self):
        return np.arange(self.total) < self.count

    def __getitem__(self, index):
        return read_rows([(self, index)])[0]

    def locate(self, index):
        index = int(index)
        if index < 0:
            index += self.total
        if not self.is_available(index):
            raise IndexError(f'row {index} is not cached')
        return self.reader.locate(index)

    def close(self):
        if self.reader is not None:
            self.reader.close()


def open_prefix_cache(path, fingerprint, total, keep_on_fingerprint_change=False, identity=None,
                      require_identity=False, content_digest=None):
    """The rows already in the cache at `path`, for a run that encodes nothing.

    The rows belong to the inputs and the encoder they were made from, so a cache for other inputs
    (another fingerprint) or by another encoder (identity, the rule of Cache.check_identity) is
    refused rather than cleared: it may be the complete one a later run wants. content_digest()
    is the digest of the inputs, checked when keep_on_fingerprint_change keeps a moved fingerprint,
    as _map_and_cache does."""
    path = Path(path)
    if not (path / 'metadata.db').exists():
        return PrefixCache(None, total)
    reader = ReadOnlyCache(path, allow_unrecorded=True)
    if reader.identity is None:
        other_encoder = bool(identity) and require_identity
    else:
        other_encoder = reader.identity != (identity or None)
    if other_encoder:
        reader.close()
        raise RuntimeError(
            f'{path} was made by {reader.identity or "an encoder it does not record"!r}, but this run '
            f'encodes with {identity or "unspecified"!r}, so its rows do not belong to this model. Run once '
            'without use_cached_latents_only / use_cached_embeddings_only to rebuild it, or restore the '
            'settings it was started with.')
    kept = (reader.fingerprint != fingerprint and keep_on_fingerprint_change and len(reader) == total
            and (reader.content_digest is None or content_digest is None or reader.content_digest == content_digest()))
    if reader.fingerprint != fingerprint and not kept:
        reader.close()
        raise RuntimeError(
            f'{path} was made for other inputs than this run reads (the images, masks, controls or '
            'captions, or a setting that changes them, differ from when it was started), so its rows '
            'cannot be matched to this dataset. Run once without use_cached_latents_only / '
            'use_cached_embeddings_only to rebuild it, or restore the settings it was started with.')
    return PrefixCache(reader, total)


class IndexedCache:
    def __init__(self, references, sources, available=None):
        self.references = references
        self.sources = sources
        # Which rows can be read; None means all. Set for a profile whose own encoded rows were
        # not all written yet.
        self.available = available
        # Arrays, not per-sample Arrow row reads: see ReadOnlyCache.load_index.
        if len(references):
            self._source = references.data.column('source').to_numpy().astype(np.int32)
            self._index = references.data.column('index').to_numpy().astype(np.int64)
        else:
            self._source = np.empty(0, dtype=np.int32)
            self._index = np.empty(0, dtype=np.int64)
        # Only sources something points at; unmatched donors never pay for an index.
        for source in np.unique(self._source).tolist():
            if hasattr(sources[source], 'load_index'):
                sources[source].load_index()

    def __len__(self):
        return len(self._source)

    def is_available(self, index):
        return self.available is None or bool(self.available[index])

    def available_mask(self):
        return np.ones(len(self._source), dtype=bool) if self.available is None else self.available

    def __getitem__(self, index):
        return read_rows([(self, index)])[0]

    def locate(self, index):
        index = int(index)
        if index < 0:
            index += len(self._source)
        if not 0 <= index < len(self._source):
            raise IndexError(index)
        if not self.is_available(index):
            raise IndexError(f'row {index} is not cached')
        return self.sources[int(self._source[index])].locate(int(self._index[index]))

    def close(self):
        for source in self.sources:
            source.close()


def _image_hash(image):
    return int.from_bytes(hashlib.blake2b(image.encode(), digest_size=8).digest(), 'little')


_quoted = json.encoder.encode_basestring_ascii


def _image_text(image_spec):
    """json.dumps of an image_spec, [tar or None, file], several times faster: it is made for every image of a dataset."""
    tar, file = image_spec
    return f'[{"null" if tar is None else _quoted(tar)}, {"null" if file is None else _quoted(file)}]'


class IndexedTextEmbeddingDataset:
    """A bucket's text embeddings, one row of `cache` per caption of `metadata` (the flattened captions), looked up by
    image and by which of its captions it is.

    The lookup is three arrays, one entry per run of neighbouring rows of one image: the 64-bit hash of the image, sorted,
    the first row and the number of rows. About 20 bytes a run, which forked workers share, where a Python dict of lists
    took 420 and was copied into every worker as it was read. An image whose rows are apart (a tar with a repeated member name) has
    several runs, in the order of their rows. Two images that share a hash are found while it is built, and a dict then
    takes its place.

    With `path` the arrays are kept beside it, for this metadata's fingerprint."""

    def __init__(self, cache, metadata, path=None):
        self.te_dataset = cache
        self.flattened_captions = metadata
        self._arrays_path = None if path is None else Path(path).with_name(Path(path).name + '.lookup.npz')
        self._rows_by_image = None
        if not self._load_arrays():
            self._build_arrays()

    def _load_arrays(self):
        if self._arrays_path is None:
            return False
        try:
            with np.load(self._arrays_path) as stored:
                if str(stored['fingerprint']) != self.flattened_captions._fingerprint:
                    return False
                self._hashes, self._starts, self._counts = stored['hashes'], stored['starts'], stored['counts']
                return True
        except UNREADABLE_NPZ:
            return False

    def _build_arrays(self):
        hashes, starts, counts = array('Q'), array('q'), array('i')
        previous = None
        row = 0
        specs = self.flattened_captions.select_columns('image_spec')
        for batch in specs.iter(batch_size=100_000):
            for image_spec in batch['image_spec']:
                if image_spec == previous:
                    counts[-1] += 1
                else:
                    hashes.append(_image_hash(_image_text(image_spec)))
                    starts.append(row)
                    counts.append(1)
                    previous = image_spec
                row += 1
        hashes = np.array(hashes, dtype=np.uint64)
        # Stable: the runs of one image stay in the order of their rows.
        order = np.argsort(hashes, kind='stable')
        self._hashes = hashes[order]
        self._starts = np.array(starts, dtype=np.int64)[order]
        self._counts = np.array(counts, dtype=np.int32)[order]
        again = np.flatnonzero(self._hashes[1:] == self._hashes[:-1])
        if len(again) and (specs[self._starts[again]]['image_spec'][:] != specs[self._starts[again + 1]]['image_spec'][:]):
            logger.warning('%s: two images have the same hash; their text embeddings are looked up in a dict.',
                           self._arrays_path or 'text embeddings')
            self._rows_by_image = {}
            for row, image_spec in enumerate(specs['image_spec']):
                self._rows_by_image.setdefault(_image_text(image_spec), []).append(row)
            return
        if self._arrays_path is not None:
            self._save_arrays()

    def _save_arrays(self):
        # Every rank of every node may build it at once when loading; pods started alike can share a pid.
        temporary = self._arrays_path.with_name(f'{self._arrays_path.name}.{socket.gethostname()}-{os.getpid()}.tmp')
        try:
            self._arrays_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temporary, 'wb') as handle:
                np.savez(handle, fingerprint=np.asarray(self.flattened_captions._fingerprint),
                         hashes=self._hashes, starts=self._starts, counts=self._counts)
            os.replace(temporary, self._arrays_path)
        except OSError as error:
            # A cache that is mounted read-only, or a full volume: the arrays in memory serve this run.
            logger.warning('%s could not be written (%s); it is built again at the next start.', self._arrays_path, error)
            with contextlib.suppress(OSError):
                temporary.unlink()

    def _row(self, image_spec, caption_number):
        """The row of the image's caption `caption_number`; KeyError when there is none."""
        text = _image_text(image_spec)
        number = int(caption_number)
        if number >= 0 and self._rows_by_image is not None:
            rows = self._rows_by_image.get(text, ())
            if number < len(rows):
                return rows[number]
        elif number >= 0:
            key = np.uint64(_image_hash(text))
            run = int(np.searchsorted(self._hashes, key))
            while run < len(self._hashes) and self._hashes[run] == key:
                if number < self._counts[run]:
                    return int(self._starts[run]) + number
                number -= int(self._counts[run])
                run += 1
        raise KeyError((image_spec, caption_number))

    def place(self, image_spec, caption_number):
        """(cache, row) of the embeddings of the image's caption `caption_number`."""
        return self.te_dataset, self._row(image_spec, caption_number)

    def get_text_embeddings(self, image_spec, caption_number):
        return self.te_dataset[self._row(image_spec, caption_number)]

    def has_text_embeddings(self, image_specs, caption_numbers):
        """Which of many captions, given as two lists, have their embeddings in the cache: a boolean array."""
        rows = np.empty(len(image_specs), dtype=np.int64)
        found = np.zeros(len(rows), dtype=bool)
        if self._rows_by_image is None and len(self._hashes):
            hashes = np.fromiter((_image_hash(_image_text(spec)) for spec in image_specs), dtype=np.uint64, count=len(rows))
            numbers = np.asarray(caption_numbers, dtype=np.int64)
            runs = np.minimum(np.searchsorted(self._hashes, hashes), len(self._hashes) - 1)
            found = (self._hashes[runs] == hashes) & (numbers >= 0) & (numbers < self._counts[runs])
            rows = self._starts[runs] + numbers
        for n in np.flatnonzero(~found).tolist():
            rows[n] = self._row(image_specs[n], caption_numbers[n])
        return self.te_dataset.available_mask()[rows]

    def get_caption(self, image_spec, caption_number):
        """The text these embeddings were encoded from."""
        return self.flattened_captions[self._row(image_spec, caption_number)]['caption']


def tensor_profile(metadata, map_fn, path, columns, identity, sources, map_cache, *,
                   caching_batch_size=1, regenerate_cache=False, encoder_key=None, lookup_dir=None,
                   partial=False):
    """Reference exact legacy inputs; encode only inputs absent from a compatible donor.

    partial: encode nothing and write nothing; the rows the donors and an interrupted run's own
    encoded rows hold are readable (is_available), the others are not.

    Each donor's lookup is a sorted digest array built once and kept on disk, avoiding a
    30M-entry Python dictionary and per-row SQLite queries alike. Caption,
    video/bucket/mask/control context all remain in text keys; latent keys omit caption only.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    binding_file = path / 'references.json'
    if binding_file.exists() and not regenerate_cache:
        binding = json.loads(binding_file.read_text(encoding='utf-8'))
        if (binding['metadata'] == metadata._fingerprint and binding['identity'] == identity
                and binding['encoder_key'] == encoder_key):
            readers = []
            try:
                for item in binding['sources']:
                    reader = ReadOnlyCache(path / item['path'], identity, encoder_key)
                    readers.append(reader)
                    if reader.fingerprint != item['fingerprint'] or len(reader) != item['count']:
                        raise RuntimeError('A referenced tensor cache changed.')
                    if reader.content_digest != item['content_digest']:
                        raise RuntimeError('A referenced tensor input manifest changed.')
                references = datasets.load_from_disk(str(path / binding['references']))
                if len(references) != len(metadata):
                    raise RuntimeError('Incomplete tensor profile.')
                return IndexedCache(references, readers)
            except (RuntimeError, ValueError, OSError, sqlite3.Error, TypeError) as e:
                # A donor is not ours to keep stable: a reuse_metadata_cache = false run clears
                # and rebuilds the legacy cache it lives in whenever its fingerprint moves. The
                # binding is only an index, so rebuild it from donors that are re-validated
                # below, and encode whatever none of them still holds.
                for reader in readers:
                    reader.close()
                print(f'[CACHE] Tensor profile {path} is stale ({e}); rebuilding its references.')

    readers = []
    indexes = []
    try:
        if not regenerate_cache:
            for donor_metadata, donor_path in sources() if callable(sources) else sources:
                donor_path = Path(donor_path)
                if not (donor_path / 'metadata.db').exists():
                    continue
                try:
                    reader = ReadOnlyCache(donor_path, identity, encoder_key)
                except ValueError:
                    continue
                if len(reader) != len(donor_metadata) or not set(columns) <= set(donor_metadata.column_names):
                    logger.warning(
                        'Cache donor %s has %s entries for %s metadata rows or incompatible columns; '
                        'not reusing it, unmatched inputs will be regenerated.',
                        donor_path, len(reader), len(donor_metadata))
                    reader.close()
                    continue
                stamp = row_key({'path': str(donor_path.resolve()), 'metadata': donor_metadata._fingerprint,
                                 'fingerprint': reader.fingerprint, 'columns': columns,
                                 'content_digest': reader.content_digest},
                                ['path', 'metadata', 'fingerprint', 'columns', 'content_digest'])
                index_path = Path(lookup_dir or path.parent / 'lookup') / f'{stamp}.npz'
                index = DigestIndex.load(index_path)
                if index is None:
                    content_column = 'caption' if 'caption' in columns else 'image_spec'
                    if reader.content_digest and reader.content_digest != Hasher.hash(list(donor_metadata[content_column])):
                        print(f'[CACHE] Donor content digest differs: {reader.path}; skipping.')
                        reader.close()
                        continue
                    index = DigestIndex(row_digests(donor_metadata, columns), np.arange(len(donor_metadata)))
                    index_path.parent.mkdir(parents=True, exist_ok=True)
                    index.save(index_path)
                readers.append(reader)
                indexes.append(index)

        references_token = hashlib.sha256(
            json.dumps([metadata._fingerprint, identity, encoder_key,
                        [(str(r.path), r.fingerprint, len(r), r.content_digest) for r in readers]], sort_keys=True).encode()
        ).hexdigest()[:16]
        references_path = path / f'references_{references_token}'
        if references_path.exists():
            # Written only once its missing inputs were encoded, as the cached generator was.
            references = datasets.load_from_disk(str(references_path))
            source = references.data.column('source').to_numpy()
        else:
            references = None
            # The first donor holding a row wins; rows none holds are encoded, in order.
            source = np.full(len(metadata), len(readers), dtype=np.int64)
            index = np.zeros(len(metadata), dtype=np.int64)
            pending = np.arange(len(metadata))
            digests = row_digests(metadata, columns) if indexes else None
            for number, donor in enumerate(indexes):
                found = donor.lookup(digests[pending])
                hit = found >= 0
                source[pending[hit]] = number
                index[pending[hit]] = found[hit]
                pending = pending[~hit]
            index[pending] = np.arange(len(pending))
        missing_indices = np.flatnonzero(source == len(readers)).tolist()
        if partial:
            available = np.ones(len(metadata), dtype=bool)
            if references is not None:
                index = references.data.column('index').to_numpy()
            if missing_indices:
                generated_path = path / f'generated_{references_token}'
                count = 0
                if (generated_path / 'metadata.db').exists():
                    generated = ReadOnlyCache(generated_path, allow_unrecorded=True)
                    readers.append(generated)
                    count = len(generated)
                else:
                    readers.append(PrefixCache(None, 0))
                available[missing_indices] = np.asarray(index[missing_indices]) < count
            if references is None:
                references = datasets.Dataset.from_dict({'source': source, 'index': index})
            print(f'[CACHE] Profile {path.name}: {int(available.sum())} of {len(metadata)} rows cached.')
            return IndexedCache(references, readers, available)
        if missing_indices:
            if map_fn is None:
                raise RuntimeError(f'{len(missing_indices)} inputs in {path} need an encoder; run caching first.')
            missing = metadata.select(missing_indices)
            generated = map_cache(missing, map_fn, path / f'generated_{references_token}',
                                  caching_batch_size=caching_batch_size, identity=identity,
                                  regenerate_cache=regenerate_cache)
            if not generated.path.joinpath('inputs').exists():
                missing.save_to_disk(str(generated.path / 'inputs'))
            generated.finalize_current_shard()
            if encoder_key is not None:
                manifest = generated.manifest_file
                record = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {'schema': 2}
                record['encoder_key'] = encoder_key
                temporary = manifest.with_name(f'{manifest.name}.{socket.gethostname()}-{os.getpid()}.tmp')
                temporary.write_text(json.dumps(record, sort_keys=True), encoding='utf-8')
                os.replace(temporary, manifest)
            generated.con.close()
            for handle in generated.open_files.values():
                handle.close()
            readers.append(ReadOnlyCache(generated.path, identity, encoder_key))
        if references is None:
            datasets.Dataset.from_dict({'source': source, 'index': index}).save_to_disk(str(references_path))
            references = datasets.load_from_disk(str(references_path))
        binding = {'metadata': metadata._fingerprint, 'identity': identity, 'encoder_key': encoder_key,
                   'references': references_path.name,
                   'sources': [{'path': os.path.relpath(r.path, path), 'fingerprint': r.fingerprint,
                                'count': len(r), 'content_digest': r.content_digest} for r in readers]}
        temporary = binding_file.with_name(f'{binding_file.name}.{socket.gethostname()}-{os.getpid()}.tmp')
        temporary.write_text(json.dumps(binding, sort_keys=True), encoding='utf-8')
        os.replace(temporary, binding_file)
        print(f'[CACHE] Profile: {len(metadata) - len(missing_indices)} reused, {len(missing_indices)} encoded.')
        return IndexedCache(references, readers)
    except Exception:
        for reader in readers:
            reader.close()
        raise
