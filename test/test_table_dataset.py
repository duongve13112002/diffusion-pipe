"""[[directory]] table = ...: a dataset stored as Parquet or Arrow (utils/table_source.py), written by
tools/folder_to_table.py or by anything else. A table trains what the folder it was converted from trains:
the same latents, captions, masks and reference images per sample."""

import copy
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'test'))
sys.path.insert(0, str(REPO / 'tools'))

import folder_to_table  # noqa: E402
import utils.dataset as dataset_util  # noqa: E402
from utils import table_source  # noqa: E402
from utils.captions import enumerate_captions  # noqa: E402
from test_control_references import (  # noqa: E402
    OptionalReferenceModel, OwnSize, ReferenceModel, make_controls, missing_reference_directory,
)
from test_vae_on_the_fly import Model as LatentModel  # noqa: E402
from test_text_encoding_on_the_fly import (  # noqa: E402,F401
    CAPTIONS, Model, batches, dataset_config, local_workers, make_images,
)


def convert(source, output, *extra):
    folder_to_table.main(['--input', str(source), '--output', str(output), *extra])
    return output


def as_table(config, table, **directory):
    """The config with its directory read from `table` instead of its folder."""
    entry = {k: v for k, v in config['directory'][0].items()
             if k != 'path' and k not in ('mask_path', 'control_path') and not k.startswith('control_path_')}
    return {**config, 'directory': [{**entry, 'table': str(table), **directory}]}


def per_sample(result, keys):
    """{sample name: {key: value}} of a list of batches, whatever order the batches came in."""
    samples = {}
    for batch in result:
        for i, spec in enumerate(batch['image_spec']):
            samples[Path(spec[1]).name] = {key: batch[key][i] for key in keys if batch.get(key) is not None}
    return samples


def assert_same_samples(a, b):
    assert sorted(a) == sorted(b)
    for name in a:
        assert sorted(a[name]) == sorted(b[name]), name
        for key, value in a[name].items():
            other = b[name][key]
            if torch.is_tensor(value):
                assert torch.equal(value, other), (name, key)
            else:
                assert value == other, (name, key)


@pytest.mark.parametrize('table_format', ['parquet', 'arrow'])
@pytest.mark.parametrize('reuse_metadata_cache', [True, False])
def test_a_table_trains_what_its_folder_trains(tmp_path, table_format, reuse_metadata_cache):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table', '--format', table_format, '--row-group-mb', '0.002')
    config = dataset_config(images, reuse_metadata_cache=reuse_metadata_cache)
    folder, _ = batches(Model(), config)
    from_table, _ = batches(Model(), as_table(config, table))
    keys = ('latents', 'caption', 'emb1', 'emb2', 'len1', 'len2')
    assert_same_samples(per_sample(folder, keys), per_sample(from_table, keys))
    assert len(table_source.TableSource(table).files) == 1
    assert table_source.table_file(table_source.TableSource(table).files[0]).num_units > 1, 'several row groups'


def test_the_second_run_reuses_the_caches(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    config = as_table(dataset_config(images), table)
    first, _ = batches(Model(), config)
    model = Model()
    again, _ = batches(model, config)
    assert model.calls == [], 'nothing encoded again'
    keys = ('latents', 'caption', 'emb1')
    assert_same_samples(per_sample(first, keys), per_sample(again, keys))


class TableOwnSize(OwnSize):
    def preprocess_control(self, path, size_bucket=None, index=0):
        with Image.open(table_source.open_media(path)) as img:
            width, height = img.size
        return self((None, path), None, (width, height, 1))[0][0]


class TableReferenceModel(ReferenceModel):
    def get_preprocess_media_file_fn(self):
        return TableOwnSize({})


def test_reference_images_reach_the_vae_and_the_text_encoder(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS[:3])
    refs = [make_controls(tmp_path / f'ref{n}', 3, size) for n, size in ((1, (32, 32)), (2, (64, 48)), (3, (16, 48)))]
    config = dataset_config(images, control_path=str(refs[0]), control_path_2=str(refs[1]), control_path_3=str(refs[2]))
    table = convert(images, tmp_path / 'table', *[arg for ref in refs for arg in ('--control', str(ref))])
    assert table_source.TableSource(table).control_count() == 3
    keys = ('latents', 'control_latents', 'control_latents_2', 'control_latents_3', 'caption')
    folder, _ = batches(TableReferenceModel(), config)
    model = TableReferenceModel()
    from_table, _ = batches(model, as_table(config, table))
    assert_same_samples(per_sample(folder, keys), per_sample(from_table, keys))
    # The text encoder is given all three references of each sample, in order.
    names = [batch['control_names'] for batch in from_table]
    assert all(len(sample) == 3 for batch in names for sample in batch)
    assert all([n.split('::')[-1] for n in sample] == ['control_image_0.png', 'control_image_1.png',
                                                        'control_image_2.png'] for batch in names for sample in batch)


def test_a_model_without_control_images_refuses_a_table_that_has_them(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS[:3])
    first = make_controls(tmp_path / 'ref1', 3, (32, 32))
    model = Model()
    model.max_control_images = 0
    plain = convert(images, tmp_path / 'plain')
    dataset_util.Dataset(as_table(dataset_config(images), plain), model)
    table = convert(images, tmp_path / 'table', '--control', str(first))
    with pytest.raises(ValueError, match='the table .* has reference images .*use a table without those columns'):
        dataset_util.Dataset(as_table(dataset_config(images), table), model)


def test_the_tag_balance_report_reads_tables(tmp_path, capsys):
    import tag_balance_report
    import toml
    images = make_images(tmp_path / 'images', CAPTIONS[:3])
    config = as_table(dataset_config(images), convert(images, tmp_path / 'table'), tag_balance_min_tag_count=1)
    file = tmp_path / 'dataset.toml'
    file.write_text(toml.dumps(config))
    assert tag_balance_report.main(['--dataset', str(file), '--model', 'fake', '--round-to-multiple', '16']) == 0
    assert '3 images' in capsys.readouterr().out


class TableOptionalReferenceModel(OptionalReferenceModel):
    def get_preprocess_media_file_fn(self):
        return TableOwnSize({})


def test_rows_with_fewer_references_need_allow_missing_controls(tmp_path, capsys):
    """As test_control_references.py's missing_reference_directory: image 2 lacks its second and third reference,
    image 1 its third. The table holds each row's references without the gaps."""
    config = missing_reference_directory(tmp_path, allow_missing_controls=True)
    entry = config['directory'][0]
    images = Path(entry['path'])
    table = convert(images, tmp_path / 'table', '--allow-missing-controls',
                    *[a for key in ('control_path', 'control_path_2', 'control_path_3') for a in ('--control', entry[key])])
    keys = ('latents', 'control_latents', 'control_latents_2', 'control_latents_3', 'caption')
    folder, _ = batches(TableOptionalReferenceModel(), config)
    from_table, _ = batches(TableOptionalReferenceModel(), as_table(config, table))
    assert_same_samples(per_sample(folder, keys), per_sample(from_table, keys))
    counts = {name: len(s['control_names']) for name, s in per_sample(from_table, ('control_names',)).items()}
    assert counts == {'0.png': 3, '1.png': 2, '2.png': 1}
    assert 'reference 2: 1, reference 3: 2 of 3' in capsys.readouterr().out
    without = as_table(config, table)
    del without['directory'][0]['allow_missing_controls']
    with pytest.raises(RuntimeError, match='Set allow_missing_controls = true'):
        batches(TableOptionalReferenceModel(), without)


def test_masks_come_from_the_table(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    masks = tmp_path / 'masks'
    masks.mkdir()
    for i in range(5):  # the last image has none
        Image.new('L', (32, 32), 60 * i).save(masks / f'{i}.png')
    config = dataset_config(images, mask_path=str(masks))
    table = convert(images, tmp_path / 'table', '--mask', str(masks))
    folder, _ = batches(Model(), config)
    from_table, _ = batches(Model(), as_table(config, table))
    a, b = per_sample(folder, ('latents', 'mask')), per_sample(from_table, ('latents', 'mask'))
    assert_same_samples(a, b)
    assert torch.equal(b['5.png']['mask'], torch.ones_like(b['5.png']['mask'])), 'no mask: every pixel counts'
    assert not torch.equal(b['0.png']['mask'], torch.ones_like(b['0.png']['mask']))


def test_metadata_keeps_the_row_order_and_training_is_shuffled(tmp_path):
    captions = [f'caption {i}' for i in range(40)]
    images = make_images(tmp_path / 'images', captions)
    table = convert(images, tmp_path / 'table', '--keep-order')
    ds = dataset_util.Dataset(as_table(dataset_config(images), table), Model())
    ds.cache_metadata()
    bucket = ds.directory_datasets[0].size_bucket_datasets[0]
    rows = [table_source.parse_member(spec[1])[0] for spec in bucket.metadata_dataset['image_spec']]
    assert rows == sorted(rows), 'latents are cached in the order of the file'
    bucket._build_iteration_order(False, False)
    order = list(bucket.iteration_order['latents_idx'])
    assert sorted(order) == list(range(40)) and order != sorted(order), 'training draws them shuffled'


def test_the_read_memory_limit_stops_before_training(tmp_path, monkeypatch):
    images = make_images(tmp_path / 'images', CAPTIONS)
    parquet = convert(images, tmp_path / 'parquet')
    config = as_table(dataset_config(images), parquet, table_max_read_memory_mb=0.001)
    with pytest.raises(RuntimeError, match='table_max_read_memory_mb = 0.001'):
        dataset_util.Dataset(config, Model())
    dataset_util.Dataset(as_table(dataset_config(images), parquet), Model())  # no limit: no check
    # The threads count where pictures are decoded while training, for a limit between the two.
    monkeypatch.setattr(dataset_util.media_ahead, 'MEDIA_DECODE_THREADS', 8)
    shards = table_source.TableSource(write_shards(tmp_path / 'shards', 10, 3, 50000))
    alone, together = [shards.read_memory_bytes(threads)[0] / 2**20 for threads in (1, 8)]
    config = as_table(dataset_config(images), shards.location, table_max_read_memory_mb=(alone + together) / 2)
    dataset_util.Dataset(copy.deepcopy(config), Model())
    with pytest.raises(RuntimeError, match=r'other media_decode_threads \(of 8\)'):
        dataset_util.Dataset(config, LatentModel(cache_latents=False))
    top_level = as_table(dataset_config(images), parquet)
    top_level['table_max_read_memory_mb'] = 0.001
    with pytest.raises(RuntimeError, match='row group 0'):
        dataset_util.Dataset(top_level, Model())
    arrow = convert(images, tmp_path / 'arrow', '--format', 'arrow')
    dataset_util.Dataset(as_table(dataset_config(images), arrow, table_max_read_memory_mb=0.001), Model())
    with pytest.raises(ValueError, match='positive number'):
        dataset_util.Dataset(as_table(dataset_config(images), parquet, table_max_read_memory_mb=0), Model())


def png(color, size=(32, 32)):
    import io
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return buffer.getvalue()


def test_a_table_from_elsewhere_is_read_through_table_columns(tmp_path):
    """A Hugging Face style table: the image a struct {bytes, path}, the caption a plain string, other column names,
    no sizes (the metadata scan reads the image headers), one file (its caches go beside it)."""
    colors = [(255, 0, 0), (255, 255, 0), (255, 255, 255)]  # pixel means 1/3, 2/3, 1
    image_type = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
    table = pa.table({'img': pa.array([{'bytes': png(c), 'path': None} for c in colors], type=image_type),
                      'text': ['red', 'green', 'blue'], 'key': ['r', 'g', 'b']})
    path = tmp_path / 'hf.parquet'
    pq.write_table(table, path)
    config = {'resolutions': [32], 'enable_ar_bucket': False,
              'directory': [{'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]],
                             'table_columns': {'image': 'img', 'caption': 'text', 'sample_id': 'key'}}]}
    result, _ = batches(Model(), config)
    samples = per_sample(result, ('caption', 'latents'))
    assert {name: s['caption'] for name, s in samples.items()} == {'r.png': 'red', 'g.png': 'green', 'b.png': 'blue'}
    for name, mean in (('r.png', 1 / 3), ('g.png', 2 / 3), ('b.png', 1.0)):
        latents = samples[name]['latents']
        assert torch.allclose(latents, torch.full_like(latents, mean), atol=1e-3), name
    assert (tmp_path / 'hf.parquet_cache').is_dir()
    wrong = {'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]], 'table_columns': {'picture': 'img'}}
    with pytest.raises(ValueError, match='not a table column'):
        dataset_util.Dataset({**config, 'directory': [wrong]}, Model())


def test_the_metadata_scan_decodes_nothing_when_the_table_has_the_sizes(tmp_path, monkeypatch):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    opened = Counter()
    real = table_source.open_member

    def counting(spec):
        opened['member'] += 1
        return real(spec)

    monkeypatch.setattr(table_source, 'open_member', counting)
    ds = dataset_util.Dataset(as_table(dataset_config(images), table), Model())
    ds.cache_metadata()
    assert opened['member'] == 0
    # Without the size columns, the scan reads the image headers.
    stripped = tmp_path / 'stripped.parquet'
    shard = table_source.TableSource(table).files[0]
    pq.write_table(pq.read_table(shard).drop_columns(['width', 'height', 'frames', 'fps']), stripped)
    ds = dataset_util.Dataset(as_table(dataset_config(images), stripped), Model())
    ds.cache_metadata()
    assert opened['member'] == len(CAPTIONS)


def test_an_arrow_stream_file_is_read(tmp_path):
    table = pa.table({'image': [png((10, 20, 30)), png((40, 50, 60))], 'caption': [['one'], ['two', 'second']]})
    path = tmp_path / 'stream.arrow'
    with pa.OSFile(str(path), 'wb') as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=1)
    handle = table_source.TableFile(path)
    assert handle.num_rows == 2 and handle.num_units == 2
    config = {'resolutions': [32], 'enable_ar_bucket': False,
              'directory': [{'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]]}]}
    result, _ = batches(Model(), config)
    assert sorted(c for batch in result for c in batch['caption']) == ['one', 'second', 'two']


@pytest.mark.parametrize('directory, match', [
    ({'path': 'x'}, 'path cannot be combined with table'),
    ({'control_path': 'x'}, 'control_path cannot be combined with table'),
    ({'mask_path': 'x'}, 'mask_path cannot be combined with table'),
])
def test_folder_settings_cannot_be_combined_with_a_table(tmp_path, directory, match):
    images = make_images(tmp_path / 'images', CAPTIONS[:2])
    table = convert(images, tmp_path / 'table')
    config = as_table(dataset_config(images), table)
    config['directory'][0].update(directory)
    with pytest.raises(ValueError, match=match):
        dataset_util.Dataset(config, Model())


def test_a_row_with_an_image_and_a_video_is_refused(tmp_path):
    path = tmp_path / 'both.parquet'
    pq.write_table(pa.table({'image': [png((1, 2, 3))], 'video': [b'not a video'], 'caption': [['x']]}), path)
    config = {'resolutions': [32], 'enable_ar_bucket': False,
              'directory': [{'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]]}]}
    ds = dataset_util.Dataset(config, Model())
    with pytest.raises(RuntimeError, match='row 0 has both an image and a video'):
        ds.cache_metadata()


def test_rechunk_keeps_the_rows(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    folder_to_table.main(['--rechunk', str(table), '--output', str(tmp_path / 'small'), '--row-group-mb', '0.002',
                          '--format', 'arrow'])
    before = pa.concat_tables(pq.read_table(f) for f in table_source.TableSource(table).files)
    small = table_source.TableSource(tmp_path / 'small')
    handle = table_source.table_file(small.files[0])
    assert handle.kind == 'arrow' and handle.num_units == len(CAPTIONS)
    after = pa.concat_tables(handle.read_unit(u, before.schema.names) for u in range(handle.num_units))
    assert after.to_pylist() == before.to_pylist()


def test_the_converter_writes_a_manifest_with_checksums(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table', '--shard-mb', '0.004', '--row-group-mb', '0.002')
    manifest = table_source.TableSource(table).manifest
    assert manifest['schema_version'] == table_source.SCHEMA_VERSION and manifest['rows'] == len(CAPTIONS)
    assert len(manifest['shards']) > 1 and all(len(s['sha256']) == 64 for s in manifest['shards'])
    assert manifest['max_controls'] == 0
    with pytest.raises(SystemExit, match='already holds'):
        convert(images, table)


def test_cells_hold_the_files_bytes(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS[:2])
    table = convert(images, tmp_path / 'table')
    file = table_source.TableSource(table).files[0]
    assert table_source.open_member([file, table_source.member_name(1, 'image', '1.png')]).read() == \
        (images / '1.png').read_bytes()
    ref = table_source.make_cell_ref(file, 0, 'image', None, '0.png')
    assert table_source.parse_cell_ref(ref) == (file, 0, 'image', None)
    assert table_source.open_media(ref).read() == (images / '0.png').read_bytes()
    assert table_source.open_media('/a/plain/path.png') == '/a/plain/path.png'


def test_a_row_group_is_decoded_once_for_all_its_rows(tmp_path, monkeypatch):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    handle = table_source.TableFile(table_source.TableSource(table).files[0])
    calls = Counter()
    real = handle._parquet.read_row_group

    def counting(unit, columns=None, **kwargs):
        calls[unit] += 1
        return real(unit, columns=columns, **kwargs)

    monkeypatch.setattr(handle._parquet, 'read_row_group', counting)
    for row in range(handle.num_rows):
        assert handle.cell(row, 'image') == (images / f'{row}.png').read_bytes()
    assert calls == Counter({0: 1})


def test_captions_are_enumerated_from_the_table(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    folder = enumerate_captions(dataset_config(images))
    assert sorted(enumerate_captions(as_table(dataset_config(images), table))) == sorted(folder)


def test_non_ascii_captions_and_names_survive(tmp_path):
    images = tmp_path / 'images'
    images.mkdir()
    rng = np.random.default_rng(0)
    names = ['phở bò', '拉麺', 'ساعة']
    for name in names:
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(images / f'{name}.png')
        (images / f'{name}.txt').write_text(f'{name} trên bàn', encoding='utf-8')
    table = convert(images, tmp_path / 'table')
    result, _ = batches(Model(), as_table(dataset_config(images), table))
    samples = per_sample(result, ('caption',))
    assert {name: s['caption'] for name, s in samples.items()} == {f'{n}.png': f'{n} trên bàn' for n in names}


def test_threads_read_a_parquet_file_at_once(tmp_path):
    """pyarrow's ParquetFile crashes or fails when several threads read it together; its reads take turns."""
    from concurrent.futures import ThreadPoolExecutor
    path = tmp_path / 'many_groups.parquet'
    pq.write_table(pa.table({'image': pa.array([bytes([i % 256]) * 20000 for i in range(400)], pa.binary())}),
                   path, row_group_size=10)
    handle = table_source.table_file(path)
    rows = list(range(400))[::-1] + list(range(400))
    with ThreadPoolExecutor(16) as pool:
        values = list(pool.map(lambda row: handle.cell(row, 'image')[0], rows))
    assert values == [row % 256 for row in rows]


def write_shards(folder, files, row_groups, row_bytes):
    """Files of row_groups rows of row_bytes each, a row group per row. The bytes start with the file's number
    and are random after it, so they do not compress (as images do not)."""
    folder.mkdir()
    rng = np.random.default_rng(0)
    for f in range(files):
        rows = [{'image': bytes([f]) + rng.bytes(row_bytes - 1), 'caption': [str(f)]} for _ in range(row_groups)]
        pq.write_table(pa.Table.from_pylist(rows), folder / f'{f:03d}.parquet', row_group_size=1)
    return folder


def test_a_process_holds_the_same_memory_however_many_files_it_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(table_source, 'MAX_OPEN_FILES', 3)
    source = table_source.TableSource(write_shards(tmp_path / 'shards', 10, 3, 50000))
    for file in source.files:
        assert table_source.table_file(file).cell(1, 'image')[:1] == bytes([int(Path(file).stem)])
    state = table_source._process_state()
    assert len(state.decoded) == table_source.ROW_GROUP_CACHE and len(state.files) == 3
    one = table_source.TableSource(source.files[0])
    needed, (file, unit) = source.read_memory_bytes()
    alone, _ = one.read_memory_bytes()
    footer = table_source.table_file(source.files[0]).footer_bytes()
    assert alone >= table_source.ROW_GROUP_CACHE * 50000 and needed - alone <= 2 * footer + 64
    assert unit in range(3) and file in source.files
    # Each further thread that decodes pictures adds the row group it is at; the threads of one file take turns.
    assert [source.read_memory_bytes(threads)[0] - needed >= 50000 * (threads - 1) for threads in (2, 8)] == [True, True]
    assert source.read_memory_bytes(100)[0] == source.read_memory_bytes(10)[0]
    assert one.read_memory_bytes(8)[0] == alone


def test_a_replaced_table_trains_its_new_rows(tmp_path):
    """Whichever of reuse_metadata_cache the runs use, a table written again under its name is read again, in
    the same process too (its old footer is not kept)."""
    path = tmp_path / 't.parquet'

    def write(colors, captions):
        pq.write_table(pa.table({'image': [png(c) for c in colors], 'caption': [[c] for c in captions]}), path)

    def config(reuse):
        return {'resolutions': [32], 'enable_ar_bucket': False,
                'directory': [{'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]],
                               'reuse_metadata_cache': reuse}]}

    def captions(result):
        return sorted(c for batch in result for c in batch['caption'])

    write([(255, 0, 0)] * 3, 'abc')
    batches(Model(), config(False))
    write([(255, 255, 255)] * 6, 'defghi')
    assert captions(batches(Model(), config(True))[0]) == list('defghi')
    write([(255, 255, 0)] * 3, 'jkl')
    assert captions(batches(Model(), config(True))[0]) == list('jkl')
    assert captions(batches(Model(), config(False))[0]) == list('jkl')


def test_the_identity_of_a_table_follows_its_names_and_sizes_not_its_times(tmp_path):
    import os
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': [png((1, 2, 3))], 'caption': [['a']]}), path)
    source = table_source.TableSource(path)
    before = source.identity()
    stat = path.stat()
    # A copy or a restore changes the times and not the content: every cache stays.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert source.identity() == before
    assert table_source.TableSource(path, {'caption': 'text'}).identity() != source.identity()
    pq.write_table(pa.table({'image': [png((1, 2, 3), (40, 40))], 'caption': [['a']]}), path)
    assert table_source.TableSource(path).identity() != before, 'a file of another size'


def scan_directory(source, framerate=None):
    """The ungrouped metadata of one directory (a path or a table) with aspect ratio buckets, as
    test_metadata_scan.py scans a folder."""
    config = {**source, 'num_repeats': 1, 'reuse_metadata_cache': False}
    ds = dataset_util.DirectoryDataset(config, {'resolutions': [64], 'enable_ar_bucket': True, 'min_ar': 0.5,
                                                'max_ar': 2.0, 'num_ar_buckets': 5, 'frame_buckets': [1, 24]},
                                       'sdxl', framerate=framerate, skip_dataset_validation=True)
    return ds._get_ungrouped_metadata()


def test_stored_sizes_are_width_by_height(tmp_path):
    """A wide and a tall image land in the aspect ratio buckets the folder gives them, from the size columns."""
    images = tmp_path / 'images'
    images.mkdir()
    for name, size in (('wide', (64, 32)), ('tall', (32, 64))):
        Image.new('RGB', size, (9, 9, 9)).save(images / f'{name}.png')
        (images / f'{name}.txt').write_text(name)
    table = convert(images, tmp_path / 'table')

    def buckets(**config):
        rows = scan_directory(config).to_list()
        return {Path(row['image_spec'][1]).stem: row['ar_bucket'] for row in rows}

    folder = buckets(path=images)
    assert folder['wide'] != folder['tall']
    assert buckets(table=str(table)) == folder


def test_a_video_row_takes_its_frames_from_the_size_columns(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('the video was decoded')

    monkeypatch.setattr(dataset_util.InputImpl, 'VideoFromFile', refuse)
    path = tmp_path / 'videos.parquet'
    pq.write_table(pa.table({'sample_id': ['clip.mp4'], 'video': [b'not decoded'], 'caption': [['a clip']],
                             'width': [64], 'height': [32], 'frames': [48], 'fps': [24.0]}), path)
    seen = []
    real = dataset_util.DirectoryDataset._find_closest_ar_bucket

    def recording(self, log_ar, frames, is_video):
        seen.append((round(float(np.exp(log_ar)), 3), frames, is_video))
        return real(self, log_ar, frames, is_video)

    monkeypatch.setattr(dataset_util.DirectoryDataset, '_find_closest_ar_bucket', recording)
    rows = scan_directory({'table': str(path)}, framerate=12).to_list()
    assert len(rows) == 1 and seen == [(2.0, 24, True)]


def test_reference_videos_are_listed_after_reference_images(tmp_path):
    item = pa.struct([('bytes', pa.large_binary()), ('width', pa.int32())])
    path = tmp_path / 'refs.parquet'
    pq.write_table(pa.table({'image': [png((1, 1, 1))],
                             'control_image': pa.array([[{'bytes': b'i', 'width': 1}]], pa.list_(item)),
                             'control_video': pa.array([[{'bytes': b'v', 'width': 1}]], pa.list_(item))}), path)
    source = table_source.TableSource(path)
    assert source.control_count() == 2
    (row,) = table_source.iter_listing(source, ('.mp4',), 2, False, None, Counter())
    assert row['control_file'].endswith('control_image_0.png')
    assert row['control_extra_file'][0].endswith('control_video_0.mp4')
    assert table_source.open_media(row['control_extra_file'][0]).read() == b'v'


def test_a_compressed_arrow_file_is_refused_and_rechunked(tmp_path):
    table = pa.table({'image': [bytes(10000)] * 4, 'caption': [['a']] * 4})  # compresses well
    path = tmp_path / 'packed.arrow'
    with pa.ipc.new_file(path, table.schema, options=pa.ipc.IpcWriteOptions(compression='zstd')) as writer:
        writer.write_table(table)
    with pytest.raises(ValueError, match='compressed'):
        table_source.TableFile(path)
    folder_to_table.main(['--rechunk', str(path), '--output', str(tmp_path / 'plain'), '--format', 'arrow'])
    assert table_source.READ_COMPRESSED_ARROW is False
    plain = table_source.TableSource(tmp_path / 'plain')
    assert table_source.table_file(plain.files[0]).num_rows == 4
    with pytest.raises(ValueError, match='compressed'):
        table_source.table_file(path)


def test_settings_a_source_does_not_use_are_warned_about(tmp_path, capsys):
    images = make_images(tmp_path / 'images', CAPTIONS)
    dataset_util.Dataset(dataset_config(images, table_columns={'image': 'img'}), Model())
    assert 'table_columns ignored' in capsys.readouterr().out
    table = convert(images, tmp_path / 'table')
    dataset_util.Dataset(as_table(dataset_config(images), table, shuffle_metadata=True), Model())
    assert 'shuffle_metadata ignored' in capsys.readouterr().out


def test_an_empty_table_is_refused(tmp_path):
    path = tmp_path / 'empty.parquet'
    pq.write_table(pa.table({'image': pa.array([], pa.binary()), 'caption': pa.array([], pa.list_(pa.string()))}),
                   path)
    config = {'resolutions': [32], 'enable_ar_bucket': False,
              'directory': [{'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]]}]}
    with pytest.raises(RuntimeError, match='has no rows'):
        dataset_util.Dataset(config, Model()).cache_metadata()


def test_the_converter_writes_only_into_an_empty_folder(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS[:2])
    with pytest.raises(SystemExit, match='folder being converted'):
        convert(images, images)
    busy = tmp_path / 'busy'
    busy.mkdir()
    (busy / 'notes.txt').write_text('mine')
    with pytest.raises(SystemExit, match='already holds'):
        convert(images, busy)


def test_a_layout_caption_is_kept_whole_with_multiline_captions(tmp_path):
    images = make_images(tmp_path / 'images', ['one\ntwo', 'x'])
    (images / '1.txt').write_text('{\n  "caption": "a cat"\n}')
    table = convert(images, tmp_path / 'table', '--multiline-captions')
    captions = pq.read_table(table_source.TableSource(table).files[0]).column('caption').to_pylist()
    assert sorted(captions) == [['one', 'two'], ['{\n  "caption": "a cat"\n}']]


def test_a_shard_that_does_not_match_the_manifest_is_refused(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    with open(table_source.TableSource(table).files[0], 'ab') as f:
        f.write(b'x')
    with pytest.raises(RuntimeError, match='not copied whole'):
        table_source.TableSource(table)


def test_reading_many_parquet_files_holds_no_row_group_per_open_file(tmp_path):
    source = table_source.TableSource(write_shards(tmp_path / 'shards', 12, 2, 2 * 2**20))
    table_source.forget_files(source.files)
    before = pa.total_allocated_bytes()
    for file in source.files:
        table_source.table_file(file).cell(0, 'image')
    held = pa.total_allocated_bytes() - before
    needed, _ = source.read_memory_bytes()
    assert held <= needed, (held, needed)
    table_source.forget_files(source.files)


def test_a_forked_process_starts_with_its_own_files(tmp_path, monkeypatch):
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': [png((1, 2, 3))]}), path)
    parent = table_source.table_file(path)
    monkeypatch.setattr(table_source._process_state(), 'pid', -1)  # as a forked child sees it
    assert table_source.table_file(path) is not parent


def test_a_shard_with_other_rows_than_the_manifest_is_refused(tmp_path):
    import json
    images = make_images(tmp_path / 'images', CAPTIONS)
    table = convert(images, tmp_path / 'table')
    manifest = json.loads((table / table_source.MANIFEST_FILE).read_text())
    manifest['shards'][0]['rows'] += 1
    (table / table_source.MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='rows, but manifest.json says'):
        dataset_util.Dataset(as_table(dataset_config(images), table), Model()).cache_metadata()


def test_a_failed_listing_leaves_no_scratch_folder(tmp_path):
    path = tmp_path / 'both.parquet'
    pq.write_table(pa.table({'image': [png((1, 1, 1))], 'video': [b'v']}), path)
    config = {'resolutions': [32], 'enable_ar_bucket': False,
              'directory': [{'table': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]],
                             'reuse_metadata_cache': False}]}
    with pytest.raises(RuntimeError, match='both'):
        dataset_util.Dataset(config, Model()).cache_metadata()
    assert not list(tmp_path.rglob('table_listing_*'))


def test_a_folder_whose_name_ends_like_a_table_keeps_its_cache_inside(tmp_path):
    folder = tmp_path / 'images.arrow'
    folder.mkdir()
    assert dataset_util.directory_cache_root(str(folder), {}, {}) == folder / 'cache'
    file = tmp_path / 'one.parquet'
    file.write_bytes(b'')
    assert dataset_util.directory_cache_root(str(file), {}, {}) == tmp_path / 'one.parquet_cache'


@pytest.mark.parametrize('compliant', [True, False])
def test_reference_lists_are_counted_whatever_the_writer_names_the_list_item(tmp_path, compliant):
    """Parquet written with use_compliant_nested_type=False (older pyarrow, other tools) names the item of a
    list 'item', not 'element'."""
    import io

    def png(color):
        buffer = io.BytesIO()
        Image.new('RGB', (32, 32), color).save(buffer, 'PNG')
        return buffer.getvalue()

    item = {'bytes': png('white'), 'width': 32, 'height': 32}
    rows = pa.table({'sample_id': ['a.png', 'b.png', 'c.png'],
                     'image': [png('red'), png('blue'), png('green')],
                     'control_image': [[item], [item, item], None],
                     'caption': [['x'], ['y'], ['z']]})
    path = tmp_path / 'table.parquet'
    pq.write_table(rows, path, use_compliant_nested_type=compliant, row_group_size=2)
    assert table_source.TableSource(path).control_count() == 2
