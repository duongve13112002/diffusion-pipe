"""Tag balance (utils/tag_balance.py and its place in utils/dataset.py): the arithmetic, the dataset's rows, the caches."""

import queue
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from PIL import Image

from test.test_caption_filter_dropout import latent_map, text_map
from utils import dataset as dataset_module
from utils import tag_balance as tb


def table_for(captions, **settings):
    keys = pa.array([f'img{i}' for i in range(len(captions))])
    return tb.build_table(keys, pa.array(captions, type=pa.list_(pa.string())), tb.TagBalanceSettings(**settings))


def repeats_of(table):
    return dict(zip(table.keys.to_pylist(), table.repeats.tolist()))


def four_rare_images(total=30):
    """`common` on every image, `mid` on the first 15, `rare` on the first 4."""
    captions = []
    for i in range(total):
        tags = ['common'] + (['mid'] if i < 15 else []) + (['rare'] if i < 4 else [])
        captions.append([', '.join(tags)])
    return captions


class TestRepeats:
    def test_four_images_of_a_rare_tag_are_each_repeated_evenly(self):
        repeats = repeats_of(table_for(four_rare_images(), max_repeat=8, max_growth=3.0))
        rare = [repeats[f'img{i}'] for i in range(4)]
        assert max(rare) - min(rare) <= 1 and min(rare) >= 4
        assert all(repeats[f'img{i}'] < min(rare) for i in range(4, 30))

    def test_the_owner_case_is_never_one_image_repeated_28_times(self):
        repeats = repeats_of(table_for(four_rare_images(), max_repeat=8, max_growth=10.0))
        rare = [repeats[f'img{i}'] for i in range(4)]
        assert max(rare) - min(rare) <= 1
        assert sum(rare) <= 4 * 8

    def test_tags_below_min_tag_count_are_ignored(self):
        captions = [['common, typo'] if i == 0 else ['common'] for i in range(20)]
        assert set(table_for(captions, min_tag_count=4).repeats.tolist()) == {1}

    def test_growth_is_bounded(self):
        rng = np.random.default_rng(0)
        vocabulary = [f't{i}' for i in range(500)]
        weights = 1 / np.arange(1, 501)
        weights /= weights.sum()
        captions = [[', '.join(rng.choice(vocabulary, 8, replace=False, p=weights))] for _ in range(3000)]
        table = table_for(captions, max_growth=1.5)
        assert table.repeats.mean() <= 1.5 + 0.02
        assert table.repeats.max() <= 8

    def test_a_tag_counts_an_image_once_however_often_it_is_written(self):
        # `rare` is on 3 images, written three times in each: still fewer than min_tag_count images
        captions = [['rare, rare, rare, common', 'rare, common'] if i < 3 else ['common'] for i in range(20)]
        table = table_for(captions, min_tag_count=4)
        assert table.report['eligible_tags'] == 1 and set(table.repeats.tolist()) == {1}

    def test_the_epoch_does_not_depend_on_the_order_of_the_images(self):
        captions = four_rare_images()
        order = list(range(len(captions)))[::-1]
        a = repeats_of(table_for(captions))
        keys = pa.array([f'img{i}' for i in order])
        shuffled = tb.build_table(keys, pa.array([captions[i] for i in order], type=pa.list_(pa.string())),
                                  tb.TagBalanceSettings())
        shuffled_repeats = repeats_of(shuffled)
        assert a == shuffled_repeats

    def test_an_image_with_several_tag_captions_has_their_union(self):
        captions = [['common, rare', 'common, other'] if i < 4 else ['common'] for i in range(30)]
        repeats = repeats_of(table_for(captions, max_growth=3.0))
        assert repeats['img0'] > 1
        assert repeats['img20'] == 1

    def test_tags_are_normalised_by_case_and_spaces_only(self):
        captions = [['Rare,  rare ,RARE, common'] if i < 4 else ['common'] for i in range(30)]
        table = table_for(captions, delimiter=',', max_growth=3.0)
        assert table.report['tags'] == 2

    def test_json_captions_are_skipped(self):
        captions = [['{"objects": [{"label": "rare"}]}'] for _ in range(20)]
        table = table_for(captions)
        assert table.report['skipped_json'] == 20 and set(table.repeats.tolist()) == {1}

    def test_only_marked_captions_count_with_prefix_tag_caption(self):
        captions = [['tags: rare, common', 'a prose caption, with a comma'] if i < 4 else ['tags: common', 'plain']
                    for i in range(30)]
        table = table_for(captions, prefix_tag_caption='tags:', max_growth=3.0)
        assert table.report['tags'] == 2 and table.report['skipped_untagged'] == 30
        assert repeats_of(table)['img0'] > 1

    def test_meta_free_dataset_without_eligible_tags_is_left_alone(self):
        table = table_for([[f'unique{i}'] for i in range(10)])
        assert set(table.repeats.tolist()) == {1}


class TestSettings:
    @pytest.mark.parametrize('name, value', [
        ('max_repeat', 2.5), ('max_repeat', float('nan')), ('max_repeat', 0), ('max_repeat', True),
        ('max_growth', float('nan')), ('max_growth', float('inf')), ('max_growth', 0.5),
        ('target_percentile', float('nan')), ('target_percentile', 101), ('min_tag_count', 0),
        ('min_tag_count', 2.0)])
    def test_bad_values_are_refused(self, name, value):
        with pytest.raises(ValueError, match=name):
            tb.TagBalanceSettings(**{name: value}).validate()

    def test_75_and_75_point_0_are_one_setting(self):
        assert tb.TagBalanceSettings(target_percentile=75).key() == tb.TagBalanceSettings(target_percentile=75.0).key()
        assert tb.TagBalanceSettings(max_growth=2).key() == tb.TagBalanceSettings(max_growth=2.0).key()
        assert tb.TagBalanceSettings(max_growth=2).key() != tb.TagBalanceSettings(max_growth=3).key()

    def test_no_image_is_repeated_more_than_max_repeat(self):
        table = table_for(four_rare_images(), max_repeat=3, max_growth=10.0, target_percentile=100)
        assert table.repeats.max() <= 3 and table.report['max_repeat_used'] <= 3


class TestGrowthIsAHardBound:
    def test_the_epoch_is_never_longer_than_max_growth_even_on_small_datasets(self):
        rng = np.random.default_rng(0)
        worst = 0.0
        for trial in range(200):
            images = int(rng.integers(8, 40))
            captions = [[', '.join(f'tag{j}' for j in range(6) if rng.random() < 0.9 / (1 + j))] or ['tag0']
                        for _ in range(images)]
            table = tb.build_table(pa.array([f'{trial}/{i}' for i in range(images)]),
                                   pa.array(captions, type=pa.list_(pa.string())),
                                   tb.TagBalanceSettings(max_growth=1.2, min_tag_count=2))
            worst = max(worst, table.repeats.sum() / images / 1.2)
        assert worst <= 1.0 + 1e-9


class TestCaptionReading:
    def test_chunked_and_large_string_captions_give_the_same_tags(self):
        captions = [['a, b'], ['b, c'], ['a, c, d']] * 5
        settings = tb.TagBalanceSettings(min_tag_count=1)
        plain = tb.build_incidence(captions, settings)
        small = pa.array(captions, type=pa.list_(pa.string()))
        chunked = pa.chunked_array([small.slice(0, 6), small.slice(6)])
        large = pa.array(captions, type=pa.large_list(pa.large_string()))
        for other in (chunked, large, small):
            incidence = tb.build_incidence(other, settings)
            assert incidence.indptr.tolist() == plain.indptr.tolist()
            assert sorted(incidence.vocabulary.to_pylist()) == sorted(plain.vocabulary.to_pylist())

    @pytest.mark.parametrize('marker', ['Tags:', 'tags:', ' TAGS: ', 'Straße:', 'İx:'])
    def test_the_marker_is_matched_as_training_matches_it(self, marker):
        from utils.captions import split_tag_prefix
        captions = [f'{marker} a, b', f'{marker.upper()} a, b', f'{marker.lower()}a, b', 'a, b', 'x' + marker + 'a',
                    f'{marker}']
        incidence = tb.build_incidence([[c] for c in captions], tb.TagBalanceSettings(prefix_tag_caption=marker))
        assert incidence.counted_captions == sum(split_tag_prefix(c, marker)[1] for c in captions)

    def test_tags_separated_by_a_bare_comma_are_reported(self):
        table = table_for([['a,b,c,d'] for _ in range(20)])
        lines = tb.describe('x', table.report, tb.TagBalanceSettings())
        assert any(warning and 'without the space' in text for warning, text in lines)


class TestSpreadOrder:
    def test_repeats_are_spread_apart(self):
        repeats = np.ones(1000, dtype=np.int64)
        repeats[:5] = 8
        order = tb.spread_order(repeats)
        assert len(order) == 1000 + 5 * 7
        for row in range(5):
            positions = np.flatnonzero(order == row)
            assert np.diff(positions).min() >= 100

    def test_rows_repeated_once_keep_their_order(self):
        order = tb.spread_order(np.array([1, 3, 1, 1, 2]))
        singles = [r for r in order.tolist() if r in (0, 2, 3)]
        assert singles == [0, 2, 3]

    def test_nothing_repeated_is_the_identity(self):
        assert tb.spread_order(np.ones(7, dtype=np.int64)).tolist() == list(range(7))


class TestRepeatTable:
    def test_save_load_lookup_and_digest(self, tmp_path):
        table = table_for(four_rare_images(), max_growth=3.0)
        table.save(str(tmp_path / 't.parquet'))
        loaded = tb.RepeatTable.load(str(tmp_path / 't.parquet'))
        assert loaded.digest() == table.digest() and loaded.report['images'] == 30
        got = loaded.lookup(pa.array(['img0', 'missing', 'img29']))
        assert got.tolist() == [table.repeats[0], 1, table.repeats[29]]

    def test_lookup_finds_every_key_in_any_order_and_one_for_the_unknown(self):
        keys = pa.array([f'k{i}' for i in range(500)])
        table = tb.RepeatTable(keys, np.arange(500) % 7 + 1, {})
        wanted = np.random.default_rng(0).permutation(500)[:200]
        asked = pa.array([f'k{i}' for i in wanted] + ['missing', ''])
        got = table.lookup(asked)
        assert got[:200].tolist() == (wanted % 7 + 1).tolist() and got[200:].tolist() == [1, 1]
        assert table.lookup(pa.array([], type=pa.string())).tolist() == []

    def test_lookup_survives_keys_with_one_hash(self, monkeypatch):
        monkeypatch.setattr(tb, 'hash', lambda key: 7, raising=False)
        keys = pa.array(['a', 'b', 'c', 'd'])
        table = tb.RepeatTable(keys, np.array([1, 2, 3, 4]), {})
        assert table.lookup(pa.array(['d', 'x', 'a', 'c'])).tolist() == [4, 1, 1, 3]

    def test_the_keys_of_images_in_a_tar_differ_from_plain_files(self):
        spec = pa.array([[None, 'a.png'], ['t.tar', 'a.png']], type=pa.list_(pa.string()))
        keys = tb.image_keys(spec)
        assert keys[0].as_py() != keys[1].as_py()

    def test_digest_changes_with_the_keys(self):
        repeats = np.array([1, 2, 3])
        a = tb.RepeatTable(pa.array(['a', 'b', 'c']), repeats, {})
        assert a.digest() != tb.RepeatTable(pa.array(['a', 'b', 'd']), repeats, {}).digest()
        assert a.digest() == tb.RepeatTable(pa.array(['a', 'b', 'c']), repeats.copy(), {}).digest()

    def test_a_failed_save_leaves_no_file_behind(self, tmp_path, monkeypatch):
        import pyarrow.parquet as pq
        def half_written(table, where, *args, **kwargs):
            handle = where if hasattr(where, 'write') else open(where, 'wb')
            handle.write(b'half a table')
            handle.flush()
            raise OSError('disk full')

        monkeypatch.setattr(pq, 'write_table', half_written)
        with pytest.raises(OSError):
            table_for(four_rare_images()).save(tmp_path / 't.parquet')
        assert list(tmp_path.iterdir()) == []

    def test_digest_changes_with_the_repeats(self):
        a = table_for(four_rare_images(), max_growth=3.0)
        b = table_for(four_rare_images(), max_growth=1.2)
        assert a.digest() != b.digest()


class LocalPool:
    def __init__(self, count, initializer, args):
        self.executor = ThreadPoolExecutor(count, initializer=initializer, initargs=args)

    def imap(self, function, iterable):
        return self.executor.map(function, iterable)

    def close(self):
        self.executor.shutdown(wait=True)


@pytest.fixture(autouse=True)
def bounded_workers(monkeypatch):
    monkeypatch.setattr(dataset_module, 'NUM_PROC', 1)
    monkeypatch.setattr(dataset_module, 'mp', types.SimpleNamespace(
        Manager=lambda: types.SimpleNamespace(Queue=queue.Queue), Pool=LocalPool))
    monkeypatch.setattr(dataset_module, 'UNCOND_FRACTION', 0.0)
    monkeypatch.setattr(dataset_module, 'is_main_process', lambda *a, **k: True)


def make_dataset_dir(path, total=30, captions=None):
    path.mkdir(parents=True, exist_ok=True)
    captions = captions or [c[0] for c in four_rare_images(total)]
    for i, caption in enumerate(captions):
        Image.new('RGB', (64, 64), (i * 7 % 255, 20, 30)).save(path / f'{i:03d}.png')
        (path / f'{i:03d}.txt').write_text(caption)
    return path


def build(path, cached=True, global_settings=None, **settings):
    directory = {'path': str(path), 'size_buckets': [[64, 64, 1]], 'num_repeats': 1, **settings}
    config = {'resolutions': [64], **(global_settings or {})}
    return dataset_module.DirectoryDataset(directory, config, 'tag_balance_test', skip_dataset_validation=True,
                                           caches_text_embeddings=cached)


def load(ds, cached=True, trust_cache=False):
    ds.cache_metadata(trust_cache=trust_cache)
    ds.cache_latents(latent_map, trust_cache=trust_cache)
    if cached:
        ds.cache_text_embeddings(text_map, 0)
    return ds


def rows_per_image(ds):
    counts = Counter()
    for bucket in ds.get_size_bucket_datasets():
        for spec in bucket.iteration_order['image_spec']:
            counts[Path(spec[1]).stem] += 1
    return counts


def close(ds):
    from test.test_cache_profiles import close_directory
    close_directory(ds)


class TestDataset:
    def test_off_by_default(self, tmp_path):
        ds = load(build(make_dataset_dir(tmp_path / 'd')))
        assert ds.tag_repeat_table is None and set(rows_per_image(ds).values()) == {1}
        close(ds)

    def test_the_rare_tag_images_are_repeated_evenly(self, tmp_path, capsys):
        ds = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True, tag_balance_max_growth=3.0))
        counts = rows_per_image(ds)
        rare = {counts[f'{i:03d}'] for i in range(4)}
        assert max(rare) - min(rare) <= 1 and min(rare) >= 4
        assert all(counts[f'{i:03d}'] < min(rare) for i in range(4, 30))
        assert 'tag_balance' in capsys.readouterr().out
        close(ds)

    def test_copies_are_spread_through_the_epoch(self, tmp_path):
        ds = load(build(make_dataset_dir(tmp_path / 'd', total=60), tag_balance=True, tag_balance_max_growth=3.0))
        bucket = ds.get_size_bucket_datasets()[0]
        names = [Path(spec[1]).stem for spec in bucket.iteration_order['image_spec']]
        positions = [i for i, name in enumerate(names) if name == '000']
        assert len(positions) >= 4
        # An even spread would be len(names) / len(positions) apart; the other repeated images are in between.
        assert min(np.diff(positions)) >= len(names) / len(positions) / 2
        close(ds)

    def test_num_repeats_multiplies(self, tmp_path):
        one = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True))
        length = sum(len(b) for b in one.get_size_bucket_datasets())
        close(one)
        two = load(build(tmp_path / 'd', tag_balance=True, num_repeats=2), trust_cache=True)
        assert sum(len(b) for b in two.get_size_bucket_datasets()) == 2 * length
        close(two)

    def test_every_row_still_reads_its_own_latents_and_embeddings(self, tmp_path):
        ds = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True, tag_balance_max_growth=3.0))
        for bucket in ds.get_size_bucket_datasets():
            for index in range(len(bucket)):
                item = bucket[index]
                expected = text_map({'caption': [item['caption']]}, 0)['embedding_0'][0]
                assert torch.equal(item['embedding_0'].reshape(-1)[:2], expected)
        close(ds)

    def test_on_the_fly_text_embeddings(self, tmp_path):
        ds = load(build(make_dataset_dir(tmp_path / 'd'), cached=False, tag_balance=True, tag_balance_max_growth=3.0),
                  cached=False)
        counts = rows_per_image(ds)
        assert counts['000'] > counts['029']
        bucket = ds.get_size_bucket_datasets()[0]
        assert all('embedding_0' not in bucket[i] for i in range(len(bucket)))
        close(ds)

    def test_caption_variants_do_not_change_the_repeats(self, tmp_path):
        plain = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True, tag_balance_max_growth=3.0))
        reference = rows_per_image(plain)
        digest = plain.tag_repeat_table.digest()
        close(plain)
        varied = load(build(tmp_path / 'd', tag_balance=True, tag_balance_max_growth=3.0, caption_prefix='photo, ',
                            tag_dropout_rate=0.5, cache_shuffle_num=2, shuffle_tags=True))
        assert varied.tag_repeat_table.digest() == digest
        counts = rows_per_image(varied)
        assert counts['000'] / counts['029'] >= reference['000'] / reference['029'] * 0.99
        close(varied)

    def test_a_second_start_reads_the_stored_table(self, tmp_path, monkeypatch):
        first = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True))
        digest = first.tag_repeat_table.digest()
        close(first)
        again = build(tmp_path / 'd', tag_balance=True)
        monkeypatch.setattr(again, '_compute_tag_repeats', lambda pool: pytest.fail('computed again'))
        load(again, trust_cache=True)
        assert again.tag_repeat_table.digest() == digest
        close(again)

    def test_new_settings_compute_again_and_leave_the_latent_cache_alone(self, tmp_path, monkeypatch):
        first = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True))
        close(first)
        other = build(tmp_path / 'd', tag_balance=True, tag_balance_max_repeat=2)
        calls = []
        original = other._compute_tag_repeats
        monkeypatch.setattr(other, '_compute_tag_repeats', lambda pool: calls.append(1) or original(pool))
        other.cache_metadata(trust_cache=True)
        other.cache_latents(None, trust_cache=True)
        other.cache_text_embeddings(None, 0)
        assert calls == [1] and max(rows_per_image(other).values()) <= 2
        close(other)

    def test_adding_a_folder_changes_only_that_folders_statistics(self, tmp_path):
        a = make_dataset_dir(tmp_path / 'a')
        b = make_dataset_dir(tmp_path / 'b', captions=['other, x'] * 10 + ['other'] * 10)
        first = load(build(a, tag_balance=True))
        digest = first.tag_repeat_table.digest()
        close(first)
        second_b = load(build(b, tag_balance=True))
        again = load(build(a, tag_balance=True), trust_cache=True)
        assert again.tag_repeat_table.digest() == digest
        close(second_b)
        close(again)

    def test_unset_keys_warn_when_tag_balance_is_off(self, tmp_path, capsys):
        ds = build(make_dataset_dir(tmp_path / 'd'), tag_balance_max_repeat=4)
        assert ds.tag_balance is None
        assert 'tag_balance_max_repeat' in capsys.readouterr().out

    def test_the_first_scan_does_not_warn_about_its_own_baseline(self, tmp_path, capsys):
        ds = build(make_dataset_dir(tmp_path / 'd'), tag_balance=True)
        ds.cache_metadata()
        assert 'ignored' not in capsys.readouterr().out
        close(ds)

    def test_without_the_metadata_snapshot_it_is_balanced_too(self, tmp_path, capsys):
        ds = build(make_dataset_dir(tmp_path / 'd'), tag_balance=True, reuse_metadata_cache=False)
        assert ds.tag_balance is not None
        assert 'ignored' not in capsys.readouterr().out

    def test_bad_settings_are_refused(self, tmp_path):
        d = make_dataset_dir(tmp_path / 'd')
        with pytest.raises(ValueError, match='max_repeat'):
            build(d, tag_balance=True, tag_balance_max_repeat=0)
        with pytest.raises(ValueError, match='tag_balance must be'):
            build(d, tag_balance='yes')

    def test_an_eval_dataset_says_it_is_not_balanced(self, tmp_path, capsys):
        dataset_module.DirectoryDataset(
            {'path': str(make_dataset_dir(tmp_path / 'd')), 'size_buckets': [[64, 64, 1]], 'num_repeats': 1,
             'tag_balance': True}, {'resolutions': [64]}, 'tag_balance_test', skip_dataset_validation=True,
            eval_dataset=True)
        assert 'tag_balance is ignored for an eval dataset' in capsys.readouterr().out

    def test_a_warm_start_loads_the_snapshot_once_for_the_table(self, tmp_path, monkeypatch):
        from utils.dataset import Dataset
        from test.test_text_encoding_on_the_fly import Model
        d = make_dataset_dir(tmp_path / 'd')
        config = {'resolutions': [64], 'enable_ar_bucket': False, 'tag_balance': True,
                  'directory': [{'path': str(d), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]]}]}
        Dataset(config, Model(cache_text_embeddings=False), skip_dataset_validation=True).cache_metadata()
        warm = Dataset(config, Model(cache_text_embeddings=False), skip_dataset_validation=True)
        loads = []
        directory = warm.directory_datasets[0]
        original = directory._load_source_snapshot
        monkeypatch.setattr(directory, '_load_source_snapshot', lambda: loads.append(1) or original())
        warm.cache_metadata(trust_cache=True)
        assert loads == [1]

    def test_changing_caption_augmentation_reads_the_stored_table(self, tmp_path, monkeypatch):
        first = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True))
        digest = first.tag_repeat_table.digest()
        close(first)
        for variant in ({'cache_shuffle_num': 2, 'shuffle_tags': True}, {'caption_prefix': 'photo, '},
                        {'tag_dropout_rate': 0.3, 'cache_shuffle_num': 2}):
            again = build(tmp_path / 'd', tag_balance=True, **variant)
            monkeypatch.setattr(again, '_compute_tag_repeats', lambda pool: pytest.fail('computed again'))
            again.cache_metadata()
            assert again.tag_repeat_table.digest() == digest
            close(again)

    def test_a_table_that_is_not_a_table_is_computed_again_and_a_volume_error_stops_the_run(self, tmp_path, monkeypatch):
        first = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True))
        digest = first.tag_repeat_table.digest()
        close(first)
        stored = list(tmp_path.rglob('tag_balance_*.parquet'))
        assert len(stored) == 1
        stored[0].write_bytes(b'not parquet')
        again = build(tmp_path / 'd', tag_balance=True)
        again.cache_metadata(trust_cache=True)
        assert again.tag_repeat_table.digest() == digest
        close(again)
        broken = build(tmp_path / 'd', tag_balance=True)
        monkeypatch.setattr(tb.RepeatTable, 'load', classmethod(lambda cls, path: (_ for _ in ()).throw(OSError('io'))))
        with pytest.raises(OSError):
            broken.cache_metadata(trust_cache=True)
        assert stored[0].exists()

    def test_a_table_that_cannot_be_kept_is_used_anyway(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(tb.RepeatTable, 'save', lambda self, path: (_ for _ in ()).throw(OSError('read-only')))
        ds = build(make_dataset_dir(tmp_path / 'd'), tag_balance=True)
        ds.cache_metadata()
        assert ds.tag_repeat_table is not None
        close(ds)

    def test_the_fast_and_the_slow_reading_of_the_captions_agree(self, tmp_path):
        ds = build(make_dataset_dir(tmp_path / 'd'), tag_balance=True)
        ds.cache_metadata()
        source = ds._tag_source()
        fast_keys, fast_captions = ds._tag_rows(source)
        ds.skip_empty_caption = True
        slow_keys, slow_captions = ds._tag_rows(source)
        assert fast_keys.to_pylist() == slow_keys.to_pylist()
        assert [c for c in fast_captions.to_pylist()] == [c for c in slow_captions.to_pylist()]
        close(ds)

    def test_non_latin_lines_are_not_counted_when_training_removes_them(self, tmp_path):
        captions = ['common, rare\nкошка, собака' if i < 4 else 'common' for i in range(20)]
        ds = build(make_dataset_dir(tmp_path / 'd', total=20, captions=captions), tag_balance=True,
                   enable_remove_non_latin=True)
        ds.cache_metadata()
        assert ds.tag_repeat_table.report['tags'] == 2
        close(ds)

    def test_global_settings_apply_to_every_directory(self, tmp_path):
        ds = build(make_dataset_dir(tmp_path / 'd'), global_settings={'tag_balance': True,
                                                                      'tag_balance_max_repeat': 3})
        assert ds.tag_balance is not None and ds.tag_balance.max_repeat == 3
        off = build(tmp_path / 'd', global_settings={'tag_balance': True}, tag_balance=False)
        assert off.tag_balance is None

    def test_eval_datasets_are_not_balanced(self, tmp_path):
        ds = dataset_module.DirectoryDataset(
            {'path': str(make_dataset_dir(tmp_path / 'd')), 'size_buckets': [[64, 64, 1]], 'num_repeats': 1,
             'tag_balance': True}, {'resolutions': [64]}, 'tag_balance_test', skip_dataset_validation=True,
            eval_dataset=True)
        assert ds.tag_balance is None

    def test_aspect_ratio_buckets(self, tmp_path):
        d = make_dataset_dir(tmp_path / 'd')
        ds = dataset_module.DirectoryDataset(
            {'path': str(d), 'num_repeats': 1, 'tag_balance': True, 'tag_balance_max_growth': 3.0},
            {'resolutions': [64], 'enable_ar_bucket': True, 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3},
            'tag_balance_test', skip_dataset_validation=True, caches_text_embeddings=True)
        load(ds)
        counts = rows_per_image(ds)
        assert counts['000'] > counts['029'] and ds.tag_repeat_table is not None
        close(ds)


def _agree(rank, world, init_file, digests):
    import test.conftest  # noqa: F401
    import deepspeed
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=world, verbose=False)
    from utils.dataset import agree_on_tag_repeats
    outcome = 'ok'
    try:
        agree_on_tag_repeats(digests[rank])
    except RuntimeError as e:
        outcome = str(e)
    Path(f'{init_file}.{rank}').write_text(outcome)


class TestScopeAll:
    """tag_balance_scope = "all": the directories count their tags together, through a Dataset."""

    @staticmethod
    def two_directories(tmp_path, scope):
        # `rare` is on 4 images of the first directory only; the second has 40 images without it.
        first = make_dataset_dir(tmp_path / 'a', total=20, captions=[
            ', '.join(['common'] + (['rare'] if i < 4 else [])) for i in range(20)])
        second = make_dataset_dir(tmp_path / 'b', total=40, captions=['common'] * 40)
        config = {'resolutions': [64], 'enable_ar_bucket': False, 'tag_balance': True, 'tag_balance_scope': scope,
                  'tag_balance_max_growth': 3.0,
                  'directory': [{'path': str(first), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]]},
                                {'path': str(second), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]]}]}
        return config

    @staticmethod
    def dataset(config):
        from test.test_text_encoding_on_the_fly import Model
        return dataset_module.Dataset(config, Model(cache_text_embeddings=False), skip_dataset_validation=True)

    def test_a_pooled_dataset_counts_a_tag_over_all_its_directories(self, tmp_path):
        pooled = self.dataset(self.two_directories(tmp_path / 'p', 'all'))
        pooled.cache_metadata()
        separate = self.dataset(self.two_directories(tmp_path / 's', 'directory'))
        separate.cache_metadata()
        # Alone, `rare` (4 of 20 images) is the rarest tag of the first directory; pooled the first directory has more
        # reason to repeat it, the second directory has nothing to repeat either way.
        pooled_first, pooled_second = (d.tag_repeat_table for d in pooled.directory_datasets)
        separate_first, separate_second = (d.tag_repeat_table for d in separate.directory_datasets)
        assert pooled_first.report == pooled_second.report
        assert pooled_first.report['images'] == 60 and separate_first.report['images'] == 20
        assert set(pooled_second.repeats.tolist()) == {1}
        assert pooled_first.repeats[:4].min() >= separate_first.repeats[:4].min()
        assert len(pooled_first.repeats) == 20 and len(pooled_second.repeats) == 40

    def test_a_second_start_reads_every_directorys_stored_table(self, tmp_path, monkeypatch):
        config = self.two_directories(tmp_path, 'all')
        first = self.dataset(config)
        first.cache_metadata()
        digests = first.tag_repeat_digest
        again = self.dataset(config)
        for directory in again.directory_datasets:
            monkeypatch.setattr(directory, '_compute_tag_repeats', lambda pool: pytest.fail('computed again'))
        again.cache_metadata(trust_cache=True)
        assert again.tag_repeat_digest == digests

    def test_regenerating_after_a_source_change_computes_a_new_table(self, tmp_path):
        config = self.two_directories(tmp_path, 'all')
        first = self.dataset(config)
        first.cache_metadata()
        (tmp_path / 'b' / '000.txt').write_text('common, rare, other')
        config = self.two_directories(tmp_path, 'all')
        # the source files changed: a new snapshot is a new table, the old one stays where it was
        second = self.dataset(config)
        computed = []
        for directory in second.directory_datasets:
            original = directory._compute_tag_repeats
            directory._compute_tag_repeats = lambda pool, original=original: computed.append(1) or original(pool)
        second.cache_metadata(regenerate_cache=True)
        assert computed and second.directory_datasets[0].tag_repeat_table.report['images'] == 60

    def test_directories_that_pool_need_the_same_settings(self, tmp_path):
        config = self.two_directories(tmp_path, 'all')
        config['directory'][1]['tag_balance_max_repeat'] = 3
        with pytest.raises(ValueError, match='different tag_balance settings'):
            self.dataset(config).cache_metadata()

    def test_the_same_path_in_two_entries_counts_its_images_once(self, tmp_path):
        config = self.two_directories(tmp_path, 'all')
        config['directory'][1] = dict(config['directory'][0], enable_remove_non_latin=True)
        ds = self.dataset(config)
        ds.cache_metadata()
        first, second = (d.tag_repeat_table for d in ds.directory_datasets)
        assert first.report['images'] == 20 and second.report['images'] == 20
        assert first.repeats.tolist() == second.repeats.tolist()
        paths = list((tmp_path / 'a').rglob('tag_balance_*.parquet'))
        assert len(paths) == 2

    def test_scope_must_be_known(self, tmp_path):
        with pytest.raises(ValueError, match='tag_balance_scope'):
            self.dataset(self.two_directories(tmp_path, 'dataset'))

    def test_a_directory_on_its_own_with_scope_all_is_balanced_alone(self, tmp_path):
        ds = load(build(make_dataset_dir(tmp_path / 'd'), tag_balance=True, tag_balance_scope='all'))
        assert ds.tag_repeat_table is not None
        close(ds)

    def test_the_report_tool_pools_them_too(self, tmp_path, capsys):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
        import tag_balance_report
        import toml
        config = self.two_directories(tmp_path, 'all')
        file = tmp_path / 'dataset.toml'
        file.write_text(toml.dumps(config))
        assert tag_balance_report.main(['--dataset', str(file), '--model', 'fake', '--round-to-multiple', '16']) == 0
        assert '2 directories' in capsys.readouterr().out


class TestReportTool:
    def test_the_report_is_what_a_run_with_the_same_settings_reads(self, tmp_path, capsys, monkeypatch):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
        import tag_balance_report
        d = make_dataset_dir(tmp_path / 'd')
        config = tmp_path / 'dataset.toml'
        config.write_text(f"resolutions = [64]\n[[directory]]\npath = '{d}'\nnum_repeats = 1\n"
                          "size_buckets = [[64, 64, 1]]\ntag_balance_max_growth = 3.0\n")
        assert tag_balance_report.main(['--dataset', str(config), '--model', 'tag_balance_test',
                                        '--round-to-multiple', '32']) == 0
        out = capsys.readouterr().out
        assert '30 images' in out and 'repeated' in out
        assert 'from the cache' not in out
        run = build(d, tag_balance=True, tag_balance_max_growth=3.0)
        monkeypatch.setattr(run, '_compute_tag_repeats', lambda pool: pytest.fail('computed again'))
        run.cache_metadata(trust_cache=True)
        assert run.tag_repeat_table.report['images'] == 30 and 'seconds' not in run.tag_repeat_table.report
        close(run)

    def test_only_the_directories_with_tag_balance_are_reported(self, tmp_path, capsys):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
        import tag_balance_report
        on, off = make_dataset_dir(tmp_path / 'on'), make_dataset_dir(tmp_path / 'off')
        directory = "[[directory]]\npath = '{}'\nnum_repeats = 1\nsize_buckets = [[64, 64, 1]]\n"
        config = tmp_path / 'dataset.toml'
        args = ['--dataset', str(config), '--model', 'tag_balance_test', '--round-to-multiple', '32']

        def reported():
            assert tag_balance_report.main(args) == 0
            lines = capsys.readouterr().out.splitlines()
            left_out = {name for name in ('on', 'off') if any(f'/{name}: left out' in line for line in lines)}
            counted = {name for name in ('on', 'off') if any(f'/{name}: ' in line and '30 images' in line for line in lines)}
            return counted, left_out

        config.write_text("resolutions = [64]\n" + directory.format(on) + 'tag_balance = true\n' + directory.format(off))
        assert reported() == ({'on'}, {'off'})
        # on for the whole dataset, off for one directory
        config.write_text("resolutions = [64]\ntag_balance = true\n" + directory.format(on) + directory.format(off)
                          + 'tag_balance = false\n')
        assert reported() == ({'on'}, {'off'})
        # nobody has it: what it would do to each
        config.write_text("resolutions = [64]\n" + directory.format(on) + directory.format(off))
        assert reported() == ({'on', 'off'}, set())

    def test_overrides_give_another_table(self, tmp_path, capsys):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
        import tag_balance_report
        d = make_dataset_dir(tmp_path / 'd')
        config = tmp_path / 'dataset.toml'
        config.write_text(f"resolutions = [64]\n[[directory]]\npath = '{d}'\nnum_repeats = 1\nsize_buckets = [[64, 64, 1]]\n")
        tag_balance_report.main(['--dataset', str(config), '--model', 'tag_balance_test',
                                  '--round-to-multiple', '32', '--max-repeat', '2'])
        assert 'up to 2x' in capsys.readouterr().out

    def test_a_directory_without_the_snapshot_is_balanced_after_its_metadata_is_made(self, tmp_path, capsys):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
        import tag_balance_report
        d = make_dataset_dir(tmp_path / 'd')
        config = tmp_path / 'dataset.toml'
        config.write_text(f"resolutions = [64]\n[[directory]]\npath = '{d}'\nnum_repeats = 1\nsize_buckets = [[64, 64, 1]]\n"
                          "reuse_metadata_cache = false\n")
        assert tag_balance_report.main(['--dataset', str(config), '--model', 'tag_balance_test',
                                        '--round-to-multiple', '32']) == 0
        out = capsys.readouterr().out
        assert 'ignored' not in out and 'tag_balance' in out


class TestRanks:
    def test_ranks_that_agree_pass(self, tmp_path):
        torch.multiprocessing.spawn(_agree, args=(2, str(tmp_path / 'i'), [[['a']], [['a']]]), nprocs=2)
        assert {(tmp_path / f'i.{r}').read_text() for r in range(2)} == {'ok'}

    def test_ranks_that_differ_all_raise(self, tmp_path):
        torch.multiprocessing.spawn(_agree, args=(2, str(tmp_path / 'i'), [[['a']], [['b']]]), nprocs=2)
        assert all('different tag_balance' in (tmp_path / f'i.{r}').read_text() for r in range(2))


class TestLegacyMetadata:
    """reuse_metadata_cache = false: the cached metadata has the captions shuffled, dropped and prefixed, so the tags are
    counted from the caption files again, for the images the metadata trains on."""

    def test_it_counts_what_the_snapshot_counts(self, tmp_path):
        d = make_dataset_dir(tmp_path / 'd')
        snapshot = load(build(d, tag_balance=True))
        legacy = load(build(d, tag_balance=True, reuse_metadata_cache=False))
        assert repeats_of(legacy.tag_repeat_table) == repeats_of(snapshot.tag_repeat_table)
        assert rows_per_image(legacy) == rows_per_image(snapshot)
        assert set(rows_per_image(legacy).values()) != {1}
        close(snapshot)
        close(legacy)

    @pytest.mark.parametrize('cached', [True, False])
    def test_shuffling_dropout_and_a_prefix_do_not_change_the_tags_counted(self, tmp_path, cached):
        d = make_dataset_dir(tmp_path / 'd')
        plain = load(build(d, cached=cached, tag_balance=True, reuse_metadata_cache=False), cached=cached)
        digest = plain.tag_repeat_table.digest()
        close(plain)
        augmented = load(build(d, cached=cached, tag_balance=True, reuse_metadata_cache=False, cache_shuffle_num=2,
                               shuffle_tags=True, tag_dropout_rate=0.5, caption_prefix='photo, '), cached=cached)
        assert augmented.tag_repeat_table.digest() == digest
        close(augmented)

    def test_the_captions_of_captions_json_are_counted(self, tmp_path):
        import json
        d = make_dataset_dir(tmp_path / 'd')
        entries = {f'{i:03d}.png': [c[0] for c in four_rare_images()][i:i + 1] for i in range(30)}
        for txt in d.glob('*.txt'):
            txt.unlink()
        (d / 'captions.json').write_text(json.dumps(entries))
        legacy = load(build(d, tag_balance=True, reuse_metadata_cache=False))
        by_txt = load(build(make_dataset_dir(tmp_path / 'e'), tag_balance=True, reuse_metadata_cache=False))
        stems = lambda table: {Path(k.split('\x00')[-1]).stem: r for k, r in repeats_of(table).items()}
        a, b = stems(legacy.tag_repeat_table), stems(by_txt.tag_repeat_table)
        assert a.keys() == b.keys() and max(abs(a[k] - b[k]) for k in a) <= 1 and set(a.values()) != {1}
        close(legacy)
        close(by_txt)

    def test_an_image_that_cannot_be_opened_is_not_counted(self, tmp_path):
        captions = ['common, rare' if i < 5 else 'common' for i in range(20)]
        d = make_dataset_dir(tmp_path / 'd', total=20, captions=captions)
        (d / '000.png').write_bytes(b'not an image')
        legacy = load(build(d, tag_balance=True, reuse_metadata_cache=False))
        assert len(legacy.tag_repeat_table.keys) == 19
        close(legacy)

    def test_a_warm_start_finds_the_table_without_opening_a_caption_file(self, tmp_path, monkeypatch):
        d = make_dataset_dir(tmp_path / 'd')
        first = load(build(d, tag_balance=True, reuse_metadata_cache=False))
        digest = first.tag_repeat_table.digest()
        close(first)
        monkeypatch.setattr(dataset_module, 'read_caption_file', lambda *a, **k: pytest.fail('read a caption file'))
        warm = build(d, tag_balance=True, reuse_metadata_cache=False)
        warm.cache_metadata(trust_cache=True)
        assert warm.tag_repeat_table.digest() == digest
        close(warm)

    def test_a_changed_caption_file_is_counted_after_a_rescan(self, tmp_path):
        d = make_dataset_dir(tmp_path / 'd')
        first = load(build(d, tag_balance=True, reuse_metadata_cache=False))
        before = first.tag_repeat_table.digest()
        close(first)
        for i in range(10, 20):
            (d / f'{i:03d}.txt').write_text('common, brand new')
        again = build(d, tag_balance=True, reuse_metadata_cache=False)
        again.cache_metadata(trust_cache=False)
        assert again.tag_repeat_table.digest() != before
        close(again)

    def test_a_listing_that_was_removed_is_made_again(self, tmp_path):
        import shutil
        d = make_dataset_dir(tmp_path / 'd')
        first = load(build(d, tag_balance=True, reuse_metadata_cache=False))
        digest = first.tag_repeat_table.digest()
        listing = first.cache_dir / 'metadata' / 'metadata_intermediate'
        close(first)
        for stored in tmp_path.rglob('tag_balance_*.parquet'):
            stored.unlink()
        shutil.rmtree(listing)
        again = build(d, tag_balance=True, reuse_metadata_cache=False)
        again.cache_metadata(trust_cache=True)
        assert again.tag_repeat_table.digest() == digest
        close(again)

    def test_two_directories_counted_together(self, tmp_path):
        from utils.dataset import Dataset
        from test.test_text_encoding_on_the_fly import Model
        a = make_dataset_dir(tmp_path / 'a', total=20, captions=['common, rare' if i < 3 else 'common' for i in range(20)])
        b = make_dataset_dir(tmp_path / 'b', total=20, captions=['common, rare' if i < 3 else 'common' for i in range(20)])
        config = {'resolutions': [64], 'enable_ar_bucket': False, 'tag_balance': True, 'tag_balance_scope': 'all',
                  'reuse_metadata_cache': False,
                  'directory': [{'path': str(p), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]]} for p in (a, b)]}
        ds = Dataset(config, Model(cache_text_embeddings=False), skip_dataset_validation=True)
        ds.cache_metadata()
        report = ds.directory_datasets[0].tag_repeat_table.report
        assert report['images'] == 40
        assert report['tags'] == 2


class TestOriginalCaptions:
    """A tag of any original caption of an image counts, whatever max_cached_captions keeps for encoding."""

    def captions(self):
        lines = ['common, a', 'common, b', 'common, c', 'common, d']
        return ['\n'.join(lines + ['common, rare' if i < 4 else 'common, e']) for i in range(30)]

    @pytest.mark.parametrize('reuse', [True, False], ids=['snapshot', 'legacy'])
    def test_a_tag_of_a_caption_the_limit_drops_is_still_counted(self, tmp_path, reuse):
        # Two copies of the directory, so each is computed (a stored table would hide the difference). The limit keeps
        # one of five lines per image: the four images that name `rare` on their last line almost surely lose it.
        plain = build(make_dataset_dir(tmp_path / 'plain', total=30, captions=self.captions()), tag_balance=True,
                      multiline_captions=True, reuse_metadata_cache=reuse)
        plain.cache_metadata()
        limited = build(make_dataset_dir(tmp_path / 'limited', total=30, captions=self.captions()), tag_balance=True,
                        multiline_captions=True, max_cached_captions=1, reuse_metadata_cache=reuse)
        limited.cache_metadata()
        for table in (plain.tag_repeat_table, limited.tag_repeat_table):
            assert table.report['tags'] == 7 and table.report['eligible_tags'] == 7
        close(plain)
        close(limited)

    def test_changing_the_limit_reads_the_stored_table(self, tmp_path, monkeypatch):
        d = make_dataset_dir(tmp_path / 'd', total=30, captions=self.captions())
        first = load(build(d, tag_balance=True, multiline_captions=True))
        digest = first.tag_repeat_table.digest()
        close(first)
        again = build(d, tag_balance=True, multiline_captions=True, max_cached_captions=1)
        monkeypatch.setattr(again, '_compute_tag_repeats', lambda pool: pytest.fail('computed again'))
        again.cache_metadata()
        assert again.tag_repeat_table.digest() == digest
        close(again)
