import json
import sqlite3
from array import array
from pathlib import Path
import os
import io
import socket
import time

import torch

from utils.cache_rows import open_shard, read_rows, row_places


class Cache:
    require_identity = False
    # How often the rows written so far are committed. Without it nothing was committed before a
    # shard reached shard_size_gb, so a run interrupted before that kept nothing, and resumed from
    # the start of the shard.
    commit_seconds = 300

    def __init__(self, path: str, fingerprint: str, shard_size_gb=1,
                 keep_on_fingerprint_change=False, identity=None, content_digest=None,
                 require_identity=False, load_only=False):
        # For a rank that reads what another one has written: it never clears a cache, of which a machine with another
        # config or another version of a library would delete what all others work with.
        self.load_only = load_only
        self.keep_on_fingerprint_change = keep_on_fingerprint_change
        # Set when the caller's contents differ from what any cache that records no identity
        # holds (a model changed how it encodes): such a cache is rebuilt, keep_* or not.
        self.require_identity = require_identity
        # What produced this cache's contents -- the VAE for latents, the text encoder
        # for embeddings. None means the caller supplies no identity, which is the
        # behaviour every model had before this existed.
        self.identity = identity
        # Digest of the INPUT these contents were computed from, for caches whose input is
        # cheap to hash. identity answers "who produced this"; this answers "from what".
        # keep_on_fingerprint_change deliberately tolerates a moved fingerprint, and for the
        # text embedding cache the caption text is essentially the whole fingerprint -- so
        # without this, keeping is exactly the same thing as ignoring an edit to the captions.
        self.content_digest = content_digest
        self.path = Path(path)
        self.fingerprint = fingerprint
        self.metadata_db = self.path / 'metadata.db'
        self.shard_size_gb = shard_size_gb
        # Set when init() keeps a complete cache even though its fingerprint moved. Callers
        # use this to distinguish an old cache from a partial cache for the current fingerprint:
        # the latter can be resumed, while the former is only reusable when its row count still
        # matches the dataset exactly.
        self.reused_after_fingerprint_change = False
        if load_only:
            self._wait_until_there()
        os.makedirs(self.path, exist_ok=True)

        self.init()

    def _wait_until_there(self, seconds=60):
        """A network volume shows a file of another machine a little later."""
        deadline = time.monotonic() + (seconds if torch.distributed.is_initialized() else 0)
        while not self.metadata_db.is_file():
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{socket.gethostname()} does not see the cache {self.path}. Every node must read and write '
                                   'the caches (cache_path, or the dataset directories) on a volume they share')
            time.sleep(1)

    def _outdated(self, reason):
        if self.load_only:
            self.con.close()
            raise RuntimeError(f'{socket.gethostname()} cannot use the cache {self.path}, which was written a moment ago: {reason} '
                               'Does this node have another config, another version of the code or of the datasets or dill '
                               'library than the others? The cache is left as it is.')
        self.clear()


    def __len__(self):
        return len(self.item_shards)


    def __getitem__(self, idx):
        return read_rows([(self, idx)])[0]


    def locate(self, idx):
        """Where the bytes of row idx are: (open file, offset, size)."""
        assert isinstance(idx, int)
        shard_id = self.item_shards[idx]
        return open_shard(self.open_files, self.path, shard_id), self.item_offsets[idx], self.item_sizes[idx]


    def init(self):
        self.reused_after_fingerprint_change = False
        print('[CACHE] Initializing')
        # create database
        # One thread uses it at a time: the caching process hands the rows to a writer thread and waits for it.
        self.con = sqlite3.connect(self.metadata_db, autocommit=False, check_same_thread=False)

        # check fingerprint, clear cache if different
        self.con.execute('CREATE TABLE IF NOT EXISTS fingerprint(value)')
        existing_fingerprint = self.con.execute('SELECT value FROM fingerprint').fetchone()
        if existing_fingerprint is not None:
            existing_fingerprint = existing_fingerprint[0]
            print(f'[CACHE] Existing cache has fingerprint {existing_fingerprint}')
            compatible, reason = self.check_identity()
            if not compatible:
                # An incompatible cache is rebuilt no matter what keep_* says. keep_* exists to
                # avoid recaching UNNECESSARILY, not to reuse contents produced by something
                # else -- reusing latents from a different VAE trains on silently wrong data.
                if not self.load_only:
                    print(f'[CACHE] {reason} Rebuilding.')
                self._outdated(reason)
                return
            if self.fingerprint != existing_fingerprint:
                if self.keep_on_fingerprint_change:
                    # Compatible, so the contents are still what this model produces; only the
                    # fingerprint moved, which is what a caption setting change does.
                    print(
                        f'[CACHE] Fingerprint changed ({existing_fingerprint} -> '
                        f'{self.fingerprint}) but the cache is compatible with this run and '
                        'keep is set, so the existing files are eligible for reuse pending '
                        'row-count and content checks.'
                    )
                    self.reused_after_fingerprint_change = True
                else:
                    if not self.load_only:
                        print('[CACHE] Fingerprint changed, deleting existing cache files')
                    self._outdated(f'it has fingerprint {existing_fingerprint}, not {self.fingerprint}.')
                    return
        else:
            print(f'[CACHE] Storing new fingerprint: {self.fingerprint}')
            self.con.execute('INSERT INTO fingerprint VALUES(?)', (self.fingerprint,))
            if self.identity:
                # Claimed from the start, not only once complete: without it a run interrupted
                # while caching would find a cache that records no identity, and start over
                # (require_identity), or append another encoder's rows to it.
                self.write_manifest(identity_only=True)

        # items table, current length, next shard index
        self.con.execute('CREATE TABLE IF NOT EXISTS items(shard, shard_index)')
        # Where every row is. Arrays, not lists of tuples: forked DataLoader workers share them instead of copying them as
        # they read them (232 MB for a million rows). array and not numpy: add() appends to them.
        self.item_shards, self.item_offsets, self.item_sizes = array('i'), array('q'), array('q')
        for index, values in zip((self.item_shards, self.item_offsets, self.item_sizes), row_places(self.con)):
            index.frombytes(values.tobytes())
        self.shard = max(self.item_shards, default=-1) + 1  # current shard to write to
        self.shard_file = None
        print(f'[CACHE] Existing cache length: {len(self)}')
        self.open_files = {}

        # commit
        self.con.commit()


    @property
    def manifest_file(self):
        return self.path / 'cache_manifest.json'

    def check_identity(self):
        """Is this cache's content compatible with what the caller is about to ask for?

        Returns (compatible, reason). Compatible when no identity is recorded or the recorded
        one agrees. The first case is what keeps every cache written before this existed valid
        -- nothing is known about it, so nothing is claimed, and it gets a manifest the next
        time it is written in full. Unless require_identity is set: the caller then knows such a
        cache holds something else. A recorded identity and a caller with none disagree: an
        option that adds an identity (an encoding variant) was turned off again.
        """
        unrecorded = (False, (
            f'This cache records no identity, so it was built before {self.identity!r}, which '
            'encodes differently.')) if self.identity and self.require_identity else (True, '')
        if not self.manifest_file.exists():
            return unrecorded
        try:
            with open(self.manifest_file, encoding='utf-8') as f:
                recorded = json.load(f).get('identity', None)
        except (OSError, ValueError):
            # An unreadable manifest says nothing either way; do not destroy a cache over it.
            return True, ''
        if recorded is None:
            return unrecorded
        if recorded == (self.identity or None):
            return True, ''
        return False, (
            f'This cache was built by {recorded!r} but this run is {self.identity or "unspecified"!r}, '
            'so its contents do not belong to this model.'
        )

    def recorded_content_digest(self):
        """The content digest this cache was last completed with, or None if unknown.

        None covers a cache written before this existed as well as one with no manifest at
        all. Both mean nothing is claimed about the input, so the caller must not treat a
        mismatch it cannot see as proof of anything.
        """
        if not self.manifest_file.exists():
            return None
        try:
            with open(self.manifest_file, encoding='utf-8') as f:
                return json.load(f).get('content_digest', None)
        except (OSError, ValueError):
            return None

    def write_manifest(self, identity_only=False):
        """Record what produced this cache, and from what. Called once contents are complete.

        identity_only records only who produces the contents, which is true of a cache still
        being filled; the content digest describes complete contents.
        """
        if not self.identity and (identity_only or not self.content_digest):
            return
        os.makedirs(self.path, exist_ok=True)
        record = {'schema': 2}
        if self.identity:
            record['identity'] = self.identity
        if self.content_digest and not identity_only:
            record['content_digest'] = self.content_digest
        tmp = self.manifest_file.with_name(f'{self.manifest_file.name}.{socket.gethostname()}-{os.getpid()}.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(record, f, sort_keys=True)
        os.replace(tmp, self.manifest_file)

    def clear(self):
        '''Deletes all cache files from disk. Calls init() again.'''
        self.con.close()
        os.remove(self.metadata_db)
        for bin_path in self.path.glob('*.bin'):
            os.remove(bin_path)
        # The manifest describes contents that no longer exist.
        self.manifest_file.unlink(missing_ok=True)
        self.init()


    def create_new_shard(self):
        self.shard_file = open(self.path / f'shard_{self.shard}.bin', 'wb')
        self.shard_table = f'shard_{self.shard}'
        print(f'[CACHE] Creating new shard: {self.shard_table}')
        self.con.execute(f'CREATE TABLE {self.shard_table}(offset, size)')
        self.shard_index = 0
        self.offset = 0
        self.last_commit = time.monotonic()

    def commit_written(self):
        """Commit the rows written so far, after their bytes are on disk: a committed row whose
        bytes were lost in a crash would be read back as garbage."""
        self.shard_file.flush()
        os.fsync(self.shard_file.fileno())
        self.con.commit()
        self.last_commit = time.monotonic()


    def finalize_current_shard(self):
        if self.shard_file is None:
            # no-op if already finalized
            return
        self.shard_file.flush()
        os.fsync(self.shard_file.fileno())
        self.shard_file.close()
        self.shard_file = None
        self.shard += 1
        self.con.commit()


    def add(self, item):
        if self.shard_file is None:
            self.create_new_shard()
        buffer = io.BytesIO()
        torch.save(item, buffer)
        bytes_view = buffer.getbuffer()
        self.shard_file.write(bytes_view)

        size = len(bytes_view)
        self.item_shards.append(self.shard)
        self.item_offsets.append(self.offset)
        self.item_sizes.append(size)
        self.con.execute('INSERT INTO items VALUES(?, ?)', (self.shard, self.shard_index))
        self.con.execute(f'INSERT INTO {self.shard_table} VALUES (?, ?)', (self.offset, size))
        self.shard_index += 1
        self.offset += size

        # create new shard when existing one is large enough
        current_size_gb = self.shard_file.tell() / 1_000_000_000
        if current_size_gb >= self.shard_size_gb:
            self.finalize_current_shard()
        elif time.monotonic() - self.last_commit >= self.commit_seconds:
            self.commit_written()


# for testing
if __name__ == '__main__':
    cache = Cache('/home/anon/tmp/cache_test', 'foo', shard_size_gb=0.001)

    tensor = torch.zeros((100_000,))
    for _ in range(10):
        cache.add({'key1': tensor})
    cache.finalize_current_shard()

    print(cache[0])
    print(cache[1])
