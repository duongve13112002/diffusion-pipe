"""A dataset in a folder with a long, non-ASCII path (Vietnamese letters are three bytes each): `datasets` names its lock
file after the whole path of the cache directory, and a name past 255 bytes failed with 'File name too long'."""

import os
import sys
from pathlib import Path

import datasets
import pytest

import utils.dataset as dataset_util

LONG = 'Mũ cối + Trang phục bộ đội Biên phòng Việt Nam - Trang phục dã chiến'


def generated_rows():
    for i in range(3):
        yield {'x': i}


def deep_directory(tmp_path):
    directory = tmp_path / LONG / LONG / '1024x1024' / 'cache' / 'ideogram46' / 'profiles' / '8095fc95a9a37eed' / 'arrow'
    directory.mkdir(parents=True)
    return directory


def test_the_lock_of_a_dataset_built_in_a_deep_non_ascii_directory_has_a_legal_name(tmp_path):
    directory = deep_directory(tmp_path)
    flattened = directory.as_posix().replace('/', '_') + '_generator_default-fingerprint=2ba9176a5b08affa_0.0.0.lock'
    assert len(flattened) < 255 < len(flattened.encode()) or len(flattened.encode()) > 255
    dataset = datasets.Dataset.from_generator(generated_rows, cache_dir=str(directory), fingerprint='abc')
    assert dataset['x'] == [0, 1, 2]
    again = datasets.Dataset.from_generator(generated_rows, cache_dir=str(directory), fingerprint='abc')
    assert again['x'] == [0, 1, 2]


def test_a_name_within_the_limit_is_left_alone(tmp_path):
    from datasets.utils._filelock import FileLock
    path = str(tmp_path / 'short.lock')
    assert FileLock.hash_filename_if_too_long(path) == os.path.abspath(path)


@pytest.mark.parametrize('name', ['a' * 400, 'ế' * 200, 'x' * 100 + 'ố' * 100])
def test_a_long_lock_name_is_cut_to_the_limit_in_bytes_and_is_the_same_in_every_call(tmp_path, name):
    from datasets.utils._filelock import FileLock
    path = str(tmp_path / (name + '.lock'))
    cut = FileLock.hash_filename_if_too_long(path)
    assert cut == FileLock.hash_filename_if_too_long(path)
    assert len(os.path.basename(cut).encode()) <= os.statvfs(tmp_path).f_namemax
    assert cut.endswith('.lock') and os.path.dirname(cut) == str(tmp_path)
    other = FileLock.hash_filename_if_too_long(str(tmp_path / (name + 'z.lock')))
    assert other != cut, 'two cache directories must not share a lock'
    open(cut, 'w').close()


@pytest.mark.parametrize('reuse', [True, False])
def test_a_folder_dataset_with_a_long_non_ascii_path_caches_its_metadata_and_latents(tmp_path, monkeypatch, reuse):
    from test import test_cache_profiles as profiles
    monkeypatch.setattr(profiles.current, 'NUM_PROC', 1)
    monkeypatch.setattr(profiles.current, 'mp', profiles.LOCAL_WORKERS)
    folder = tmp_path / LONG / LONG
    folder.mkdir(parents=True)
    profiles.new_source(folder)
    assert len(str(folder / 'cache' / 'migration_test' / 'profiles' / '8095fc95a9a37eed' / 'arrow').encode()) > 200
    ds = profiles.build(folder, reuse_metadata_cache=reuse)
    ds.cache_metadata()
    ds.cache_latents(profiles.image_latents)
    ds.cache_text_embeddings(profiles.text_map, 0)
    assert len(ds.get_size_bucket_datasets()[0]) == 2
    profiles.close_directory(ds)
    again = profiles.build(folder, reuse_metadata_cache=reuse)
    again.cache_metadata()
    assert len(again.get_size_bucket_datasets()) >= 1
    profiles.close_directory(again)


@pytest.mark.parametrize('reuse', [True, False])
def test_a_table_dataset_with_a_long_non_ascii_path_lists_its_rows(tmp_path, reuse):
    """The listing of a table (reuse_metadata_cache = false and true both read it through datasets) is built in a
    directory under the cache directory, so a long dataset path reaches its lock too."""
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
    import folder_to_table
    images = tmp_path / LONG / LONG / 'images'
    images.mkdir(parents=True)
    for i in range(2):
        Image.new('RGB', (64, 32), (i, i, i)).save(images / f'{i}.png')
        (images / f'{i}.txt').write_text(f'caption {i}')
    table = tmp_path / LONG / LONG / 'table'
    folder_to_table.main(['--input', str(images), '--output', str(table)])
    config = {'table': str(table), 'num_repeats': 1, 'reuse_metadata_cache': reuse}
    ds = dataset_util.DirectoryDataset(config, {'resolutions': [64], 'enable_ar_bucket': True, 'min_ar': 0.5,
                                                'max_ar': 2.0, 'num_ar_buckets': 5, 'frame_buckets': [1]},
                                       'sdxl', skip_dataset_validation=True)
    assert len(str(ds.cache_dir).encode()) + len('/metadata/table_listing_xxxxxxxx/') > 200
    assert len(ds._get_ungrouped_metadata()) == 2


@pytest.mark.parametrize('reuse', [True, False])
def test_tag_balance_with_a_long_non_ascii_path_builds_its_caption_table(tmp_path, monkeypatch, reuse):
    """The tag balance caption table is a datasets generator cached in the cache directory of the directory."""
    from test import test_tag_balance as balance
    monkeypatch.setattr(balance.dataset_module, 'NUM_PROC', 1)
    monkeypatch.setattr(balance.dataset_module, 'mp', balance.types.SimpleNamespace(
        Manager=lambda: balance.types.SimpleNamespace(Queue=balance.queue.Queue), Pool=balance.LocalPool))
    monkeypatch.setattr(balance.dataset_module, 'is_main_process', lambda *a, **k: True)
    folder = balance.make_dataset_dir(tmp_path / LONG / LONG)
    ds = balance.load(balance.build(folder, tag_balance=True, tag_balance_max_growth=3.0, reuse_metadata_cache=reuse))
    assert len(str(ds.cache_dir / 'tag_balance' / 'arrow').encode()) > 150
    counts = balance.rows_per_image(ds)
    assert max(counts[f'{i:03d}'] for i in range(4)) > 1
    balance.close(ds)
