"""Reading the rows of the tensor caches: utils/cache_rows.py and what the caches and the datasets do with it."""

import io
from collections import Counter

import torch

from utils.cache import Cache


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
