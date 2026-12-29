"""Migrate real abd164e-format mock shards, then switch caption configurations."""

import gc
import hashlib
import io
import json
import pickle
from pathlib import Path
import subprocess
import sys
import tarfile
import types
import queue
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
import datasets
from PIL import Image

from utils import dataset as current
from utils.cache import Cache
from utils.cache_profiles import ReadOnlyCache, tensor_profile
from test.test_caption_filter_dropout import text_map, assert_embedding


def image_latents(batch, rank):
    values = [int(Path(spec[1]).stem) for spec in batch['image_spec']]
    return {'latents': torch.tensor(values).view(-1, 1), 'image_spec': batch['image_spec'],
            'mask': [None] * len(values), 'caption': batch['caption']}


class LocalPool:
    """Run the tiny encoder mocks without importing a historical module in spawned workers."""

    def __init__(self, count, initializer, args):
        self.executor = ThreadPoolExecutor(count, initializer=initializer, initargs=args)

    def imap(self, function, iterable):
        return self.executor.map(function, iterable)

    def close(self):
        self.executor.shutdown(wait=True)


LOCAL_WORKERS = types.SimpleNamespace(
    Manager=lambda: types.SimpleNamespace(Queue=queue.Queue), Pool=LocalPool)


def close_directory(ds):
    for bucket in ds.get_size_bucket_datasets():
        for te in bucket.text_embedding_datasets:
            if hasattr(te, 'close'):
                te.close()
        for cache in [getattr(bucket, 'latent_dataset', None),
                      *[te.te_dataset for te in bucket.text_embedding_datasets],
                      *bucket.uncond_text_embeddings]:
            if cache is None:
                continue
            if hasattr(cache, 'close'):
                cache.close()
            else:
                cache.con.close()
                for handle in cache.open_files.values():
                    handle.close()
        bucket.iteration_order = None
    gc.collect()


@pytest.fixture(scope='module')
def legacy_module():
    root = Path(__file__).resolve().parents[1]
    module = types.ModuleType('abd164e_dataset_fixture')
    module.__file__ = str(root / 'utils/dataset.py')
    sys.modules[module.__name__] = module
    try:
        source = subprocess.check_output(['git', 'show', 'abd164e:utils/dataset.py'], cwd=root).decode('utf-8')
        cache_source = subprocess.check_output(['git', 'show', 'abd164e:utils/cache.py'], cwd=root).decode('utf-8')
    except subprocess.CalledProcessError:
        pytest.skip('Historical migration matrix requires the abd164e Git object (use a full-history checkout).')
    exec(compile(source, 'abd164e:utils/dataset.py', 'exec'), module.__dict__)
    cache = types.ModuleType('abd164e_cache_fixture')
    exec(compile(cache_source, 'abd164e:utils/cache.py', 'exec'), cache.__dict__)
    module.Cache = cache.Cache
    module.NUM_PROC = 1
    module.mp = LOCAL_WORKERS
    return module


@pytest.fixture(scope='module', params=[('json', 'size'), ('txt', 'size'), ('json', 'ar'), ('txt', 'ar')])
def old_cache(request, tmp_path_factory, legacy_module):
    source, geometry = request.param
    path = tmp_path_factory.mktemp(f'abd164e_{source}_{geometry}')
    captions = {'0.png': ['red\n制服', 'blue'], '1.png': ['outdoor', 'a boy'],
                '2.png': ['Привет'], '3.png': ['green']}
    for name, variants in captions.items():
        Image.new('RGB', (64, 64)).save(path / name)
        if source == 'txt':
            path.joinpath(Path(name).with_suffix('.txt')).write_text('\n'.join(variants), encoding='utf-8')
    if source == 'json':
        path.joinpath('captions.json').write_text(json.dumps(captions), encoding='utf-8')
    config = {'resolutions': [64]}
    directory = {'path': str(path), 'shuffle_metadata': False}
    if geometry == 'size':
        directory['size_buckets'] = [[64, 64, 1]]
    old = legacy_module.DirectoryDataset(directory, config, 'migration_test', skip_dataset_validation=True)
    old.cache_metadata()
    old.cache_latents(image_latents)
    old.cache_text_embeddings(text_map, 0)
    leaf = old.get_size_bucket_datasets()[0]
    original_captions = list(leaf.text_embedding_datasets[0].flattened_captions['caption'])
    encoder_dir = leaf.cache_dir if geometry == 'size' else old.ar_bucket_datasets[0].cache_dir
    manifest = json.loads((encoder_dir / 'text_embeddings_0/cache_manifest.json').read_text())
    assert manifest['content_digest'] == legacy_module.Hasher.hash(original_captions), original_captions
    encoder_metadata = leaf.metadata_dataset if geometry == 'size' else old.ar_bucket_datasets[0].metadata_dataset
    assert original_captions == [c for row in encoder_metadata for c in row['caption']], original_captions
    rebuilt = encoder_metadata.map(lambda b: {'caption': [c for cs in b['caption'] for c in cs]},
                                       batched=True, keep_in_memory=True,
                                       remove_columns=encoder_metadata.column_names)
    assert legacy_module.Hasher.hash(list(rebuilt['caption'])) == manifest['content_digest'], (
        [(type(c), repr(c)) for c in original_captions], [(type(c), repr(c)) for c in rebuilt['caption']])
    baseline = {str(file.relative_to(path)): hashlib.sha256(file.read_bytes()).hexdigest()
                for file in path.joinpath('cache').rglob('*') if file.is_file()}
    close_directory(old)
    path.joinpath('fixture.json').write_text(json.dumps({'format_commit': 'abd164e', 'source': source,
                                                       'geometry': geometry,
                                                       'legacy_hashes': baseline}), encoding='utf-8')
    return path, baseline, source


@pytest.fixture(autouse=True)
def bounded_workers(monkeypatch):
    monkeypatch.setattr(current, 'NUM_PROC', 1)
    monkeypatch.setattr(current, 'mp', LOCAL_WORKERS)


def build(path, cached=True, **settings):
    directory = {'path': str(path), 'shuffle_metadata': False, **settings}
    if not path.joinpath('fixture.json').exists() or json.loads(path.joinpath('fixture.json').read_text())['geometry'] == 'size':
        directory.setdefault('size_buckets', [[64, 64, 1]])
    return current.DirectoryDataset(directory, {'resolutions': [64]}, 'migration_test',
                                    skip_dataset_validation=True, caches_text_embeddings=cached)


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('requirement', [None, True, False])
@pytest.mark.parametrize('remove', [False, True])
@pytest.mark.parametrize('dropout', [0.0, 1.0])
@pytest.mark.parametrize('trust', [False, True])
def test_legacy_configuration_matrix(old_cache, monkeypatch, cached, requirement, remove, dropout, trust):
    path, hashes, source = old_cache
    ds = build(path, cached, require_non_latin_caption=requirement,
               enable_remove_non_latin=remove, caption_dropout_rate=dropout)
    # Migration and profile switches must not enumerate or open source media.
    monkeypatch.setattr(current.Image, 'open', lambda *a, **kw: pytest.fail('unexpected image scan'))
    ds.cache_metadata(trust_cache=trust)
    monkeypatch.setattr(ds, 'legacy_tensor_sources', ds.legacy_tensor_sources)
    ds.cache_latents(None, trust_cache=trust)
    if cached:
        ds.cache_text_embeddings(text_map if remove else None, 0)
    expected_ids = {0, 1, 2, 3} if requirement is None else ({0, 2} if requirement else {1, 3})
    selected_ids = set()
    for bucket in ds.get_size_bucket_datasets():
        for index in range(len(bucket)):
            item = bucket[index]
            assert item['image_spec'] == bucket.iteration_order[index % len(bucket.iteration_order)]['image_spec']
            selected_ids.add(item['latents'].item())
            assert item['latents'].item() == int(Path(item['image_spec'][1]).stem)
            if dropout:
                assert item['caption'] == ''
            elif remove:
                assert not current.caption_matches_non_latin_requirement([item['caption']], True)
            if cached:
                assert_embedding(item, item['caption'])
            else:
                assert not any(key.startswith('embedding_') for key in item)
                # A tiny online encoder consumes the exact runtime caption.
                encoded = text_map({'caption': [item['caption']]}, 0)
                assert encoded['embedding_0'][0, 1].item() == len(item['caption'])
    assert selected_ids == expected_ids
    assert all(hashlib.sha256(path.joinpath(file).read_bytes()).hexdigest() == digest
               for file, digest in hashes.items())
    close_directory(ds)


def test_warm_profile_needs_no_sources_or_encoders(old_cache, monkeypatch):
    path, _, _ = old_cache
    ds = build(path, require_non_latin_caption=True, enable_remove_non_latin=True)
    ds.cache_metadata(trust_cache=True)
    ds.cache_latents(None, trust_cache=True)
    ds.cache_text_embeddings(text_map, 0)
    close_directory(ds)
    again = build(path, require_non_latin_caption=True, enable_remove_non_latin=True,
                  caption_dropout_rate=1.0, num_repeats=2, caption_sampling='random_per_epoch')
    monkeypatch.setattr(again, '_load_source_snapshot', lambda: pytest.fail('warm metadata rebuilt'))
    monkeypatch.setattr(again, 'legacy_tensor_sources', lambda *a: pytest.fail('warm donor index rebuilt'))
    again.cache_metadata(trust_cache=True)
    again.cache_latents(None, trust_cache=True)
    again.cache_text_embeddings(None, 0)
    assert all(bucket[i]['caption'] == '' for bucket in again.get_size_bucket_datasets()
               for i in range(len(bucket)))
    close_directory(again)


def new_source(path):
    for index, caption in enumerate(['red\n制服', 'blue']):
        Image.new('RGB', (64, 64)).save(path / f'{index}.png')
        path.joinpath(f'{index}.txt').write_text(caption, encoding='utf-8')


def test_cold_cache_donates_latents_and_embeddings_to_new_selection(tmp_path):
    new_source(tmp_path)
    first = build(tmp_path)
    first.cache_metadata()
    first.cache_latents(image_latents)
    first.cache_text_embeddings(text_map, 0)
    close_directory(first)
    selected = build(tmp_path, require_non_latin_caption=False)
    selected.cache_metadata(trust_cache=True)
    selected.cache_latents(None, trust_cache=True)
    selected.cache_text_embeddings(None, 0)
    bucket = selected.get_size_bucket_datasets()[0]
    assert len(bucket) == 1 and bucket[0]['latents'].item() == 1
    assert_embedding(bucket[0], 'blue')
    close_directory(selected)


def test_selection_profiles_share_the_donor_lookup_index(tmp_path):
    new_source(tmp_path)
    first = build(tmp_path)
    first.cache_metadata()
    first.cache_latents(image_latents)
    first.cache_text_embeddings(text_map, 0)
    close_directory(first)
    indices = None
    for requirement in (False, True):
        ds = build(tmp_path, require_non_latin_caption=requirement)
        ds.cache_metadata(trust_cache=True)
        ds.cache_latents(None, trust_cache=True)
        ds.cache_text_embeddings(None, 0)
        current_indices = {file.name: file.stat().st_mtime_ns
                           for file in (ds.snapshot_dir / 'tensor_lookups').glob('*.npz')}
        if indices is not None:
            assert current_indices == indices
        indices = current_indices
        close_directory(ds)


def test_snapshot_dropout_switches_multiple_encoders_together(tmp_path):
    import functools
    new_source(tmp_path)
    ds = build(tmp_path, require_non_latin_caption=True, caption_dropout_rate=1.0)
    ds.cache_metadata(trust_cache=True)
    ds.cache_latents(image_latents, trust_cache=True)
    for encoder in (0, 1):
        ds.cache_text_embeddings(functools.partial(text_map, encoder=encoder), encoder)
    item = ds.get_size_bucket_datasets()[0][0]
    assert item['caption'] == ''
    for encoder in (0, 1):
        assert_embedding(item, '', encoder)
    close_directory(ds)


def test_bucket_can_reopen_readers_after_serialization(tmp_path):
    new_source(tmp_path)
    ds = build(tmp_path)
    ds.cache_metadata()
    ds.cache_latents(image_latents)
    ds.cache_text_embeddings(text_map, 0)
    bucket = ds.get_size_bucket_datasets()[0]
    expected = [bucket[i] for i in range(len(bucket))]
    restored = pickle.loads(pickle.dumps(ds))
    for index, item in enumerate(expected):
        actual = restored.get_size_bucket_datasets()[0][index]
        torch.testing.assert_close(actual['latents'], item['latents'])
        assert actual['caption'] == item['caption']
        assert_embedding(actual, actual['caption'])
    close_directory(restored)
    close_directory(ds)


def test_snapshot_stays_frozen_until_refresh_and_parent_observes_generation(tmp_path):
    new_source(tmp_path)
    initial = build(tmp_path, require_non_latin_caption=True)
    initial.cache_metadata()
    initial.cache_latents(image_latents)
    close_directory(initial)
    tmp_path.joinpath('0.txt').write_text('red', encoding='utf-8')
    tmp_path.joinpath('1.txt').write_text('制服', encoding='utf-8')
    parent = build(tmp_path, require_non_latin_caption=True)
    parent.cache_metadata(trust_cache=True)
    parent.cache_latents(None, trust_cache=True)
    assert parent.get_size_bucket_datasets()[0][0]['latents'].item() == 0
    close_directory(parent)
    worker = build(tmp_path, require_non_latin_caption=True)
    worker.cache_metadata(regenerate_cache=True, trust_cache=True)
    worker.cache_latents(image_latents, regenerate_cache=True, trust_cache=True)
    new_path = worker.cache_dir
    assert worker.get_size_bucket_datasets()[0][0]['latents'].item() == 1
    close_directory(worker)
    # Main-rank objects were created before the worker published the active generation.
    parent.size_bucket_datasets = []
    parent.cache_metadata(trust_cache=True)
    parent.cache_latents(None, trust_cache=True)
    assert parent.cache_dir == new_path
    assert parent.get_size_bucket_datasets()[0][0]['latents'].item() == 1
    close_directory(parent)


def test_one_refreshed_snapshot_serves_every_profile_of_a_source(tmp_path, monkeypatch):
    """The same path twice under other caption settings, with --regenerate_cache: both profiles
    go in one fresh snapshot. A snapshot each left the first profile in an inactive one, so every
    rank built its metadata again when loading."""
    new_source(tmp_path)
    monkeypatch.setattr(current, '_REFRESHED_SNAPSHOTS', {})  # as in a caching run
    plain = build(tmp_path)
    filtered = build(tmp_path, enable_remove_non_latin=True)
    assert plain.profile_key != filtered.profile_key
    plain.cache_metadata(regenerate_cache=True, trust_cache=True)
    filtered.cache_metadata(regenerate_cache=True, trust_cache=True)
    assert plain.snapshot_dir == filtered.snapshot_dir
    for made in (plain, filtered):
        loaded = build(tmp_path, enable_remove_non_latin=made is filtered)
        loaded.cache_metadata(trust_cache=True)
        assert loaded.cache_dir == made.cache_dir
        close_directory(loaded)
    close_directory(plain)
    close_directory(filtered)


@pytest.mark.parametrize('fails', [False, True])
def test_refreshed_snapshots_are_shared_only_within_a_caching_run(monkeypatch, fails):
    seen = []

    def stage(*args):
        seen.append(current._REFRESHED_SNAPSHOTS)
        if fails:
            raise RuntimeError('stage failed')
    monkeypatch.setattr(current, '_cache_stage', stage)
    if fails:
        with pytest.raises(RuntimeError):
            current._cache_datasets([], None, None, 0, True, False, 1)
    else:
        current._cache_datasets([], None, None, 0, True, False, 1)
    assert seen == [{}] and current._REFRESHED_SNAPSHOTS is None


def test_only_the_first_text_encoders_round_rebuilds_flattened_captions(monkeypatch):
    """With several nodes each text encoder is a round of its own; the first one's round rebuilt
    the flattened captions every encoder of a bucket shares."""
    seen = {}
    monkeypatch.setattr(current, '_cache_stage', lambda *args: seen.setdefault(args[-3:], current._regenerate_flattened))
    for stage, text_encoder in (('all', None), ('latents', None), ('text', 0), ('text', 1), ('text', 2)):
        current._cache_datasets([], None, None, 3, True, False, 1, stage, 0, text_encoder)
    assert seen == {('all', 0, None): True, ('latents', 0, None): True, ('text', 0, 0): True,
                    ('text', 0, 1): False, ('text', 0, 2): False}
    assert current._regenerate_flattened


def test_new_resolution_cannot_reference_old_latents(tmp_path):
    new_source(tmp_path)
    first = build(tmp_path)
    first.cache_metadata()
    first.cache_latents(image_latents)
    close_directory(first)
    changed = build(tmp_path, size_buckets=[[96, 96, 1]])
    changed.cache_metadata(trust_cache=True)
    with pytest.raises(RuntimeError, match='need an encoder'):
        changed.cache_latents(None, trust_cache=True)
    changed.cache_latents(image_latents, trust_cache=True)
    assert tuple(changed.get_size_bucket_datasets()[0].size_bucket) == (96, 96, 1)
    close_directory(changed)


def test_changed_encoder_identity_requires_new_embeddings(tmp_path):
    new_source(tmp_path)
    first = build(tmp_path)
    first.cache_metadata()
    first.cache_latents(image_latents)
    first.cache_text_embeddings(text_map, 0, identity='encoder-A')
    close_directory(first)
    changed = build(tmp_path)
    changed.cache_metadata(trust_cache=True)
    changed.cache_latents(None, trust_cache=True)
    with pytest.raises(RuntimeError, match='need an encoder'):
        changed.cache_text_embeddings(None, 0, identity='encoder-B')
    changed.cache_text_embeddings(text_map, 0, identity='encoder-B')
    assert_embedding(changed.get_size_bucket_datasets()[0][0],
                     changed.get_size_bucket_datasets()[0][0]['caption'])
    close_directory(changed)


def test_changed_encoder_key_requires_new_embeddings_with_same_weights(tmp_path):
    new_source(tmp_path)
    first = build(tmp_path)
    first.cache_metadata()
    first.cache_latents(image_latents)
    first.cache_text_embeddings(text_map, 0, identity='same-weights', text_encoder_key='template-A')
    close_directory(first)
    changed = build(tmp_path)
    changed.cache_metadata(trust_cache=True)
    changed.cache_latents(None, trust_cache=True)
    with pytest.raises(RuntimeError, match='need an encoder'):
        changed.cache_text_embeddings(None, 0, identity='same-weights', text_encoder_key='template-B')
    changed.cache_text_embeddings(text_map, 0, identity='same-weights', text_encoder_key='template-B')
    close_directory(changed)


@pytest.mark.parametrize('cached', [False, True])
def test_runtime_augmentation_and_line_removal_use_snapshot_captions(tmp_path, cached):
    new_source(tmp_path)
    ds = build(tmp_path, cached, require_non_latin_caption=True, enable_remove_non_latin=True,
               cache_shuffle_num=2, caption_sampling='random_per_epoch', caption_prefix='anime, ')
    ds.cache_metadata(trust_cache=True)
    ds.cache_latents(image_latents, trust_cache=True)
    if cached:
        ds.cache_text_embeddings(text_map, 0)
    bucket = ds.get_size_bucket_datasets()[0]
    for _ in range(5):
        item = bucket[0]
        assert item['caption'] == 'anime, red'
        if cached:
            assert_embedding(item, item['caption'])
    close_directory(ds)


def test_incomplete_donor_warns_and_regenerates_without_overwriting_it(tmp_path, caplog):
    metadata = datasets.Dataset.from_dict({
        'image_spec': [[None, str(tmp_path / f'{i}.png')] for i in range(3)],
        'caption': [['one']] * 3, 'size_bucket': [[64, 64, 1]] * 3})
    donor = current._map_and_cache(metadata.select(range(2)), image_latents, tmp_path / 'old')
    donor.con.close()
    shard = donor.path / 'shard_0.bin'
    original = shard.read_bytes()
    profile = tensor_profile(metadata, image_latents, tmp_path / 'profile', ['image_spec', 'size_bucket'],
                             None, [(metadata, donor.path)], current._map_and_cache)
    assert '2 entries for 3 metadata rows' in caplog.text
    assert 'regenerated' in caplog.text
    assert [profile[i]['latents'].item() for i in range(3)] == [0, 1, 2]
    assert shard.read_bytes() == original
    profile.close()


@pytest.mark.parametrize('donor_change', ['legacy_rebuild', 'donor_deleted'])
def test_profile_rebinds_after_its_donor_changes(tmp_path, donor_change):
    """A reuse_metadata_cache = false run may clear the legacy cache a profile references."""
    import shutil

    def run(**settings):
        ds = build(tmp_path, **settings)
        ds.cache_metadata()
        ds.cache_latents(image_latents)
        ds.cache_text_embeddings(text_map, 0)
        bucket = ds.get_size_bucket_datasets()[0]
        items = [bucket[i] for i in range(len(bucket))]
        for item in items:
            assert item['latents'].item() == int(Path(item['image_spec'][1]).stem)
            assert_embedding(item, item['caption'])
        close_directory(ds)
        return sorted(item['latents'].item() for item in items)

    new_source(tmp_path)
    assert run(reuse_metadata_cache=False) == [0, 1]
    assert run() == [0, 1]
    if donor_change == 'legacy_rebuild':
        Image.new('RGB', (64, 64)).save(tmp_path / '2.png')
        tmp_path.joinpath('2.txt').write_text('green', encoding='utf-8')
        assert run(reuse_metadata_cache=False) == [0, 1, 2]
    else:
        shutil.rmtree(tmp_path / 'cache' / 'migration_test' / 'cache_64x64x1')
    # The snapshot stays frozen, so the new image is not selected, but the profile must not
    # fail on references into a cache that another run was entitled to rebuild.
    assert run() == [0, 1]


def test_legacy_trusted_warm_load_keeps_latents(tmp_path):
    """Grouping keys read back from JSON are lists; the bucket order must not depend on that."""
    encoded = []

    def counting_latents(batch, rank):
        encoded.extend(batch['image_spec'])
        return image_latents(batch, rank)

    new_source(tmp_path)
    for trust in (False, True, True, False, True):
        encoded.clear()
        ds = build(tmp_path, reuse_metadata_cache=False)
        ds.cache_metadata(trust_cache=trust)
        ds.cache_latents(counting_latents, trust_cache=trust)
        bucket = ds.get_size_bucket_datasets()[0]
        assert all(bucket[i]['latents'].item() == int(Path(bucket[i]['image_spec'][1]).stem)
                   for i in range(len(bucket)))
        close_directory(ds)
        if encoded and trust:
            pytest.fail(f'trusted rerun re-encoded {len(encoded)} images')


def test_training_reads_use_in_memory_indexes(tmp_path, monkeypatch):
    """Per-sample reads must not query SQLite: that is slow on network storage."""
    import utils.cache_profiles as profiles
    from utils.cache import Cache

    metadata = datasets.Dataset.from_dict({
        'image_spec': [[None, str(tmp_path / f'{i}.png')] for i in range(7)],
        'caption': [['c']] * 7, 'size_bucket': [[64, 64, 1]] * 7})
    donor = current._map_and_cache(metadata, image_latents, tmp_path / 'donor')
    donor.con.close()
    # Several shards, so the shard/offset arrays are exercised, not just shard 0.
    small = Cache(tmp_path / 'small', 'fp', shard_size_gb=1e-9)
    for i in range(7):
        small.add({'latents': torch.tensor([[i]])})
    small.finalize_current_shard()
    small.con.close()
    reader = profiles.ReadOnlyCache(tmp_path / 'small')
    expected = [reader[i]['latents'].item() for i in range(7)]
    reader.load_index()
    assert reader.con is None
    monkeypatch.setattr(profiles.sqlite3, 'connect', lambda *a, **k: pytest.fail('SQLite opened on read'))
    assert [reader[i]['latents'].item() for i in range(7)] == expected == list(range(7))
    reader.close()
    monkeypatch.undo()

    shuffled = metadata.shuffle(seed=3)
    profile = tensor_profile(shuffled, None, tmp_path / 'profile', ['image_spec', 'size_bucket'], None,
                             [(metadata, donor.path)], current._map_and_cache)
    flat = shuffled.map(lambda b: {'caption': [c for cs in b['caption'] for c in cs]}, batched=True,
                        keep_in_memory=True)
    text = profiles.IndexedTextEmbeddingDataset(profile, flat, tmp_path / 'index.sqlite')
    monkeypatch.setattr(profiles.sqlite3, 'connect', lambda *a, **k: pytest.fail('SQLite opened on read'))
    for i, row in enumerate(shuffled):
        stem = int(Path(row['image_spec'][1]).stem)
        assert profile[i]['latents'].item() == stem
        assert text.get_text_embeddings(tuple(row['image_spec']), 0)['latents'].item() == stem
    with pytest.raises(KeyError):
        text.get_text_embeddings((None, 'missing.png'), 0)
    with pytest.raises(KeyError):
        text.get_text_embeddings(tuple(shuffled[0]['image_spec']), 1)
    monkeypatch.undo()

    profile.close()


def image_of(name, tar=None):
    return [tar, f'/images/{name}.png']


class SomeRows(list):
    def available_mask(self):
        return np.arange(len(self)) % 3 == 1


def every_lookup(text, specs):
    """The row of every caption of every image, as a dict of lists gives them; and KeyError past an image's last one."""
    text.te_dataset = SomeRows(range(len(specs)))
    expected = {}
    for row, spec in enumerate(specs):
        expected.setdefault(tuple(spec), []).append(row)
    for spec, rows in expected.items():
        assert [text.get_text_embeddings(spec, number) for number in range(len(rows))] == rows
        for number in (len(rows), -1):
            with pytest.raises(KeyError):
                text.get_text_embeddings(spec, number)
            with pytest.raises(KeyError):
                text.has_text_embeddings([specs[0], spec], [0, number])
    with pytest.raises(KeyError):
        text.get_text_embeddings((None, 'missing.png'), 0)
    wanted = [(spec, number) for spec, rows in expected.items() for number in range(len(rows))]
    found = text.has_text_embeddings([spec for spec, _ in wanted], [number for _, number in wanted])
    assert found.tolist() == [expected[spec][number] % 3 == 1 for spec, number in wanted]
    return expected


def test_an_image_whose_rows_are_apart_is_found(tmp_path):
    """A tar with a repeated member name has an image twice, not one after the other."""
    from utils.cache_profiles import IndexedTextEmbeddingDataset

    names = np.random.default_rng(0).integers(0, 300, 1000)
    specs = [image_of(f'\u00e9"{name}', None if name % 3 else 'a\\b.tar') for name in names for _ in range(name % 3 + 1)]
    flat = datasets.Dataset.from_dict({'image_spec': specs, 'caption': [str(row) for row in range(len(specs))]})
    text = IndexedTextEmbeddingDataset(range(len(specs)), flat, tmp_path / 'index.sqlite')
    expected = every_lookup(text, specs)
    apart = [rows for rows in expected.values() if rows[-1] - rows[0] >= len(rows)]
    assert len(apart) > 200 and len(text._hashes) > len(expected)
    assert text.get_caption(tuple(specs[-1]), len(expected[tuple(specs[-1])]) - 1) == str(len(specs) - 1)

    again = IndexedTextEmbeddingDataset(range(len(specs)), flat, tmp_path / 'index.sqlite')
    every_lookup(again, specs)


def test_two_images_with_one_hash_are_told_apart(tmp_path, monkeypatch, caplog):
    from utils import cache_profiles

    specs = [image_of(name) for name in 'aabcbdd']
    flat = datasets.Dataset.from_dict({'image_spec': specs, 'caption': list('1234567')})
    monkeypatch.setattr(cache_profiles, '_image_hash', lambda text: 1 if '/a' in text or '/b' in text else hash(text) % 2 ** 60)
    text = cache_profiles.IndexedTextEmbeddingDataset(range(7), flat, tmp_path / 'index.sqlite')
    every_lookup(text, specs)
    assert 'same hash' in caplog.text and not list(tmp_path.iterdir())
    # The same hash because it is the same image: nothing to tell apart.
    caplog.clear()
    monkeypatch.setattr(cache_profiles, '_image_hash', lambda text: len(text) + ord(text[-7]))
    every_lookup(cache_profiles.IndexedTextEmbeddingDataset(range(7), flat, tmp_path / 'index.sqlite'), specs)
    assert not caplog.text


def test_the_lookup_an_earlier_version_kept_is_read(tmp_path, monkeypatch):
    """The arrays IndexedTextEmbeddingDataset wrote before images with rows apart were allowed."""
    from utils import cache_profiles

    specs = [image_of(name, tar) for name in 'abcd' for tar in (None, 't.tar') for _ in range(ord(name) % 3 + 1)]
    flat = datasets.Dataset.from_dict({'image_spec': specs, 'caption': ['x'] * len(specs)})
    images = list(dict.fromkeys(json.dumps(spec) for spec in specs))
    rows = [json.dumps(spec) for spec in specs]
    hashes = np.array([int.from_bytes(hashlib.blake2b(image.encode(), digest_size=8).digest(), 'little') for image in images],
                      dtype=np.uint64)
    order = np.argsort(hashes)
    old = {'fingerprint': np.asarray(flat._fingerprint), 'hashes': hashes[order],
           'starts': np.array([rows.index(image) for image in images], dtype=np.int64)[order],
           'counts': np.array([rows.count(image) for image in images], dtype=np.int32)[order]}
    path = tmp_path / 'index.sqlite.lookup.npz'
    np.savez(path, **old)
    built = cache_profiles.IndexedTextEmbeddingDataset(range(len(specs)), flat, tmp_path / 'other.sqlite')
    with np.load(tmp_path / 'other.sqlite.lookup.npz') as new:
        assert sorted(new) == sorted(old) and all(np.array_equal(new[key], old[key]) and new[key].dtype == old[key].dtype
                                                  for key in old)
    every_lookup(built, specs)
    monkeypatch.setattr(cache_profiles.IndexedTextEmbeddingDataset, '_build_arrays', lambda self: pytest.fail('built again'))
    every_lookup(cache_profiles.IndexedTextEmbeddingDataset(range(len(specs)), flat, tmp_path / 'index.sqlite'), specs)


@pytest.mark.parametrize('damage', ['another fingerprint', 'cut off', 'empty', 'garbage', 'cannot be written'])
def test_a_lookup_file_that_does_not_serve_is_built_again(tmp_path, monkeypatch, caplog, damage):
    from utils import cache_profiles

    specs = [image_of(name) for name in 'aabccd']
    flat = datasets.Dataset.from_dict({'image_spec': specs, 'caption': ['x'] * 6})
    path = tmp_path / 'index.sqlite.lookup.npz'
    make = lambda: cache_profiles.IndexedTextEmbeddingDataset(range(6), flat, tmp_path / 'index.sqlite')  # noqa: E731
    make()
    good = path.read_bytes()
    if damage == 'another fingerprint':
        other = datasets.Dataset.from_dict({'image_spec': specs[::-1], 'caption': ['x'] * 6})
        cache_profiles.IndexedTextEmbeddingDataset(range(6), other, tmp_path / 'index.sqlite')
        assert path.read_bytes() != good
    elif damage == 'cannot be written':
        path.unlink()
        monkeypatch.setattr(cache_profiles.os, 'replace', lambda *_: (_ for _ in ()).throw(OSError(30, 'Read-only file system')))
    else:
        path.write_bytes({'cut off': good[:-40], 'empty': b'', 'garbage': b'x' * 300}[damage])
    every_lookup(make(), specs)
    if damage == 'cannot be written':
        assert 'could not be written' in caplog.text and not list(tmp_path.iterdir())
    else:
        assert path.read_bytes() == good and [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_tar_with_a_repeated_member_trains(tmp_path):
    """The scan lists such an image twice, apart. The default reuse_metadata_cache = true stopped at start-up."""
    from test import test_caption_filter_dropout as directory

    for reuse in (True, False):
        root = tmp_path / str(reuse)
        root.mkdir()
        with tarfile.open(root / 'a.tar', 'w') as tar:
            for number in (*range(6), 2):
                picture = io.BytesIO()
                Image.new('RGB', (64, 64), (number, 0, 0)).save(picture, 'PNG')
                member = tarfile.TarInfo(f'{number}.png')
                member.size = picture.tell()
                tar.addfile(member, io.BytesIO(picture.getvalue()))
        (root / 'captions.json').write_text(json.dumps({f'{number}.png': [f'caption {number}'] for number in range(6)}))
        ds = directory.build_directory(root, None, global_settings={'reuse_metadata_cache': reuse, 'shuffle_metadata': False})
        leaf = directory.prepare(ds, encoders=1)
        listed = [spec[1] for spec in leaf.metadata_dataset['image_spec']]
        assert sorted(listed) == sorted([f'{number}.png' for number in (*range(6), 2)])
        first = listed.index('2.png')
        assert listed.index('2.png', first + 1) > first + 1
        assert len(leaf) == 7
        for sample in map(leaf.__getitem__, range(7)):
            assert_embedding(sample, sample['caption'])
        close_directory(ds)


class CountingConnection:
    def __init__(self, connection, counter):
        self.connection, self.counter = connection, counter

    def execute(self, *args):
        self.counter.append(args[0])
        return self.connection.execute(*args)

    def __getattr__(self, name):
        return getattr(self.connection, name)


@pytest.mark.parametrize('rows', [5, 40])
def test_profile_startup_queries_do_not_scale_with_rows(tmp_path, monkeypatch, rows):
    """Building a profile must not issue SQLite statements per row: each is a network round trip."""
    import sqlite3
    import utils.cache_profiles as profiles

    metadata = datasets.Dataset.from_dict({
        'image_spec': [[None, str(tmp_path / f'{i}.png')] for i in range(rows)],
        'caption': [[f'c{i}', f'd{i}'] for i in range(rows)], 'size_bucket': [[64, 64, 1]] * rows})
    donor = current._map_and_cache(metadata, image_latents, tmp_path / 'donor')
    donor.con.close()
    statements = []
    connect = sqlite3.connect
    monkeypatch.setattr(profiles.sqlite3, 'connect',
                        lambda *a, **k: CountingConnection(connect(*a, **k), statements))
    # A different selection and order: a new profile over the same donor.
    target = metadata.select(range(rows - 1, 0, -1))
    profile = tensor_profile(target, None, tmp_path / 'profile', ['image_spec', 'size_bucket'], None,
                             [(metadata, donor.path)], current._map_and_cache)
    flat = datasets.Dataset.from_dict({
        'image_spec': [row['image_spec'] for row in target for _ in row['caption']],
        'caption': [caption for row in target for caption in row['caption']]})
    # Positions stand in for embeddings: the second caption of each image follows its first.
    text = profiles.IndexedTextEmbeddingDataset(list(range(len(flat))), flat, tmp_path / 'index.sqlite')
    assert len(statements) <= 6, statements
    assert not (tmp_path / 'index.sqlite').exists()
    assert [profile[i]['latents'].item() for i in range(len(target))] == list(range(rows - 1, 0, -1))
    assert [text.get_text_embeddings(tuple(target[i]['image_spec']), 1) for i in range(len(target))] == [
        2 * i + 1 for i in range(len(target))]
    profile.close()


def test_a_cache_with_a_row_missing_from_its_table_is_refused(tmp_path):
    cache = Cache(tmp_path, 'fp')
    for n in range(4):
        cache.add({'x': torch.tensor(n)})
    cache.finalize_current_shard()
    cache.con.execute('DELETE FROM items WHERE rowid = 2')
    cache.con.commit()
    cache.con.close()
    with pytest.raises(ValueError, match='Non-contiguous'):
        ReadOnlyCache(tmp_path).load_index()


def test_digest_lookups_keep_the_legacy_duplicate_rules():
    from utils.cache_profiles import DigestIndex, RowsByImage

    # First value wins, as INSERT OR IGNORE kept it.
    index = DigestIndex(np.array([b'b', b'a', b'b'], dtype='S16'), [0, 1, 2])
    assert index.lookup(np.array([b'b', b'a', b'c'], dtype='S16')).tolist() == [0, 1, -1]
    assert DigestIndex(np.empty(0, dtype='S16'), []).lookup(np.array([b'a'], dtype='S16')).tolist() == [-1]
    # Last row wins across and within sources, as INSERT OR REPLACE kept it.
    first = datasets.Dataset.from_dict({'image_spec': [[None, 'x'], [None, 'y']], 'size_bucket': [[1], [2]]})
    second = datasets.Dataset.from_dict({'image_spec': [[None, 'x'], [None, 'x']], 'size_bucket': [[3], [4]]})
    rows = RowsByImage([first, second]).get([[None, 'y'], (None, 'x'), [None, 'z']])
    assert rows == [{'image_spec': [None, 'y'], 'size_bucket': [2]},
                    {'image_spec': [None, 'x'], 'size_bucket': [4]}, None]
    assert RowsByImage([]).get([[None, 'x']]) == [None]


def test_single_worker_mapping_does_not_spawn_transport(tmp_path, monkeypatch):
    metadata = datasets.Dataset.from_dict({'caption': ['one', 'two']})
    monkeypatch.setattr(current, '_start_manager', lambda: pytest.fail('single worker spawned manager'))
    cache = current._map_and_cache(metadata, text_map, tmp_path / 'single')
    assert len(cache) == 2
    cache.con.close()


def test_empty_selected_profile_is_safe(tmp_path):
    new_source(tmp_path)
    tmp_path.joinpath('0.txt').write_text('red', encoding='utf-8')
    ds = build(tmp_path, require_non_latin_caption=True)
    ds.cache_metadata(trust_cache=True)
    ds.cache_latents(None, trust_cache=True)
    assert ds.get_size_bucket_datasets() == []


@pytest.mark.parametrize('value', [None, 0, 1, 'true'])
def test_reuse_metadata_cache_requires_boolean(tmp_path, value):
    with pytest.raises(ValueError, match='reuse_metadata_cache must be a boolean'):
        build(tmp_path, reuse_metadata_cache=value)
