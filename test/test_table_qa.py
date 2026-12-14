"""Edge cases of a table from elsewhere and of tools/folder_to_table.py (utils/table_source.py): null and empty media,
Hugging Face structs, damaged files, shards that do not belong, a conversion that did not finish."""

import io
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))

import folder_to_table  # noqa: E402
import utils.dataset as dataset_util  # noqa: E402
from utils import table_source  # noqa: E402


def png(color=(1, 2, 3), size=(8, 8)):
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return buffer.getvalue()


def listing(path, control_count=0):
    source = table_source.TableSource(path)
    return source, list(table_source.iter_listing(source, ('.mp4',), control_count, False, 'absent', Counter()))


HF_IMAGE = pa.struct([('bytes', pa.binary()), ('path', pa.string())])


def hf_table(images):
    return pa.table({'image': pa.array(images, type=HF_IMAGE), 'text': [f'c{i}' for i in range(len(images))]})


def test_a_hugging_face_cell_whose_bytes_are_null_is_not_a_sample(tmp_path, caplog):
    path = tmp_path / 't.parquet'
    pq.write_table(hf_table([{'bytes': png(), 'path': 'a.png'}, {'bytes': None, 'path': 'b/c.jpg'}]), path)
    with caplog.at_level(logging.WARNING):
        _, rows = listing(path)
    assert [row['image_spec'][1].split('/')[0] for row in rows] == ['000000000']
    assert '1 row(s) have neither' in caplog.text


def test_a_table_of_paths_only_says_so(tmp_path):
    path = tmp_path / 't.parquet'
    pq.write_table(hf_table([{'bytes': None, 'path': 'a.png'}, {'bytes': None, 'path': 'b.png'}]), path)
    with pytest.raises(RuntimeError, match='none of its 2 rows has the bytes'):
        listing(path)


def test_an_empty_cell_is_no_sample_when_the_data_is_read(tmp_path):
    path = tmp_path / 't.arrow'
    with ipc.new_file(str(path), pa.schema([('image', pa.binary())])) as writer:
        writer.write_table(pa.table({'image': pa.array([b'', png(), None], type=pa.binary())}))
    handle = table_source.table_file(path)
    assert handle.null_mask(0, 'image') == [True, False, True]
    assert handle.cell(0, 'image') is None


def test_a_struct_column_is_checked_on_its_bytes_leaf_without_reading_the_media(tmp_path, monkeypatch):
    path = tmp_path / 't.parquet'
    pq.write_table(hf_table([{'bytes': png((i, 0, 0)), 'path': f'{i}.png'} for i in range(6)]), path, row_group_size=3)
    handle = table_source.table_file(path)
    read = []
    original = pq.ParquetFile.read_row_group
    monkeypatch.setattr(pq.ParquetFile, 'read_row_group',
                        lambda self, unit, columns=None, **kw: read.append(columns) or original(self, unit, columns=columns, **kw))
    assert handle.null_mask(0, 'image') == [False] * 3
    assert read == [], 'the statistics of image.bytes answered it'


def test_a_struct_without_a_bytes_field_is_refused_by_name(tmp_path):
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': pa.array([{'data': b'x', 'path': 'a'}],
                                               type=pa.struct([('data', pa.binary()), ('path', pa.string())]))}), path)
    with pytest.raises(RuntimeError, match="'image' is a struct without a `bytes` field"):
        listing(path)


def test_a_damaged_file_is_named(tmp_path):
    good = tmp_path / 'good.parquet'
    pq.write_table(pa.table({'image': [png()]}), good)
    bad = tmp_path / 'bad.parquet'
    bad.write_bytes(good.read_bytes()[:-20])
    with pytest.raises(RuntimeError, match='bad.parquet: not a readable Parquet or Arrow file'):
        table_source.TableSource(bad).identity()
        table_source.table_file(bad)
    empty = tmp_path / 'empty.arrow'
    empty.write_bytes(b'')
    with pytest.raises(RuntimeError, match='empty.arrow'):
        table_source.table_file(empty)
    arrow = tmp_path / 'cut.arrow'
    with ipc.new_file(str(arrow), pa.schema([('image', pa.binary())])) as writer:
        writer.write_table(pa.table({'image': [png()] * 4}))
    arrow.write_bytes(arrow.read_bytes()[:-30])
    with pytest.raises(RuntimeError, match='cut.arrow: not a readable'):
        table_source.table_file(arrow)


def test_hidden_files_are_not_shards_and_an_unlisted_shard_is_warned_about(tmp_path, caplog):
    folder = tmp_path / 't'
    folder.mkdir()
    pq.write_table(pa.table({'image': [png()]}), folder / 'a.parquet')
    (folder / '._a.parquet').write_bytes(b'AppleDouble')
    assert [Path(f).name for f in table_source.TableSource(folder).files] == ['a.parquet']
    source = tmp_path / 'src'
    source.mkdir()
    Image.new('RGB', (8, 8)).save(source / 'x.png')
    (source / 'x.txt').write_text('x')
    out = tmp_path / 'out'
    folder_to_table.main(['--input', str(source), '--output', str(out)])
    pq.write_table(pa.table({'image': [png()]}), out / 'stray.parquet')
    with caplog.at_level(logging.WARNING):
        assert len(table_source.TableSource(out).files) == 1
    assert 'stray.parquet is not in manifest.json' in caplog.text


def test_reference_columns_of_other_types_or_missing_from_a_shard(tmp_path):
    folder = tmp_path / 't'
    folder.mkdir()
    refs = pa.array([[png()]], type=pa.list_(pa.binary()))
    pq.write_table(pa.table({'image': [png()], 'control_image': refs}), folder / 'a.parquet')
    pq.write_table(pa.table({'image': [png()]}), folder / 'b.parquet')
    assert table_source.TableSource(folder).control_count() == 1
    nulls = tmp_path / 'n.parquet'
    pq.write_table(pa.table({'image': [png()], 'control_image': pa.nulls(1)}), nulls)
    assert table_source.TableSource(nulls).control_count() == 0
    plain = tmp_path / 'p.parquet'
    pq.write_table(pa.table({'image': [png()], 'control_image': [png()]}), plain)
    with pytest.raises(RuntimeError, match="'control_image' is binary, not a list of media"):
        table_source.TableSource(plain).control_count()


def test_the_references_of_a_later_shard_are_found(tmp_path):
    folder = tmp_path / 't'
    folder.mkdir()
    pq.write_table(pa.table({'image': [png()]}), folder / 'a.parquet')
    pq.write_table(pa.table({'image': [png()], 'control_image': pa.array([[png()]], type=pa.list_(pa.binary()))}),
                   folder / 'b.parquet')
    assert table_source.TableSource(folder).control_count() == 1


def test_no_reference_lengths_are_read_when_there_are_no_references(tmp_path, monkeypatch):
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': [png()], 'control_image': pa.array([None], type=pa.list_(pa.binary()))}), path)
    handle = table_source.table_file(path)
    monkeypatch.setattr(type(handle), 'list_lengths', lambda *a: pytest.fail('read'))
    listing(path, control_count=0)


def test_captions_are_stripped_as_the_folder_loader_strips_them(tmp_path):
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': [png(), png(), png()], 'caption': [[' a red bus\n', '', None], ['  '], None]}), path)
    _, rows = listing(path)
    assert [row['caption'] for row in rows] == [['a red bus'], None, None]


def test_the_captions_of_a_table_skip_the_rows_the_listing_skips(tmp_path):
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': [png(), None, png()], 'caption': [['a'], ['b'], ['c']]}), path)
    specs, captions = table_source.table_captions(table_source.TableSource(path))
    assert captions == [['a'], ['c']]


@pytest.mark.parametrize('value', [float('nan'), 0.0, -1.0, None])
def test_a_missing_size_is_not_a_size(value):
    dataset = SimpleNamespace(framerate=16)
    example = {'_width': [value], '_height': [8.0], '_frames': [1.0], '_fps': [None]}
    assert dataset_util.DirectoryDataset._stored_size(dataset, example, Path('a.png')) is None
    video = {'_width': [8.0], '_height': [8.0], '_frames': [10.0], '_fps': [float('nan')]}
    assert dataset_util.DirectoryDataset._stored_size(dataset, video, Path('a.mp4')) is None
    good = {'_width': [8.0], '_height': [6.0], '_frames': [10.0], '_fps': [8.0]}
    assert dataset_util.DirectoryDataset._stored_size(dataset, good, Path('a.png')) == (8, 6, 1)
    assert dataset_util.DirectoryDataset._stored_size(dataset, good, Path('a.mp4')) == (8, 6, 20)


def converted(tmp_path, count=3, *extra):
    source = tmp_path / 'src'
    source.mkdir(exist_ok=True)
    for i in range(count):
        Image.new('RGB', (8 + i, 8), (i, 0, 0)).save(source / f'{i}.png')
        (source / f'{i}.txt').write_text(f'caption {i}')
    out = tmp_path / 'out'
    folder_to_table.main(['--input', str(source), '--output', str(out), *extra])
    return source, out


def test_verify_finds_a_flipped_byte_and_a_cut_copy(tmp_path):
    _, out = converted(tmp_path)
    assert folder_to_table.verify(out) == []
    shard = out / 'shard_00000.parquet'
    original = shard.read_bytes()
    flipped = bytearray(original)
    flipped[len(flipped) // 2] ^= 1
    shard.write_bytes(bytes(flipped))
    assert 'content does not match' in folder_to_table.verify(out)[0]
    shard.write_bytes(original[:-10])
    assert 'bytes, the manifest says' in folder_to_table.verify(out)[0]
    shard.unlink()
    assert 'missing' in folder_to_table.verify(out)[0]
    with pytest.raises(SystemExit):
        folder_to_table.main(['--verify', str(out)])


def test_the_identity_uses_the_checksum_of_a_manifest(tmp_path):
    _, out = converted(tmp_path)
    before = table_source.TableSource(out).identity()
    manifest = json.loads((out / 'manifest.json').read_text())
    manifest['shards'][0]['sha256'] = '0' * 64
    (out / 'manifest.json').write_text(json.dumps(manifest))
    assert table_source.TableSource(out).identity() != before


def test_a_conversion_that_did_not_finish_is_refused(tmp_path):
    _, out = converted(tmp_path)
    (out / table_source.CONVERTING_MARKER).write_text('x')
    with pytest.raises(RuntimeError, match='did not finish'):
        table_source.TableSource(out)


def test_a_finished_conversion_has_no_marker(tmp_path):
    _, out = converted(tmp_path)
    assert not (out / table_source.CONVERTING_MARKER).exists()
    assert (out / 'manifest.json').exists()


def test_an_unreadable_image_is_skipped_by_the_converter(tmp_path, capsys):
    source = tmp_path / 'src'
    source.mkdir()
    Image.new('RGB', (8, 8)).save(source / 'ok.png')
    (source / 'bad.png').write_bytes(b'not an image')
    (source / 'empty.png').write_bytes(b'')
    out = tmp_path / 'out'
    folder_to_table.main(['--input', str(source), '--output', str(out)])
    assert json.loads((out / 'manifest.json').read_text())['rows'] == 1
    assert 'Skipped 2 file(s)' in capsys.readouterr().out


def test_the_converter_orders_by_kind_and_aspect_and_compresses_what_is_not_media(tmp_path):
    source = tmp_path / 'src'
    source.mkdir()
    for name, size in (('a', (30, 10)), ('b', (10, 30)), ('c', (10, 10))):
        Image.new('RGB', size).save(source / f'{name}.png')
        (source / f'{name}.txt').write_text(name)
    out = tmp_path / 'out'
    folder_to_table.main(['--input', str(source), '--output', str(out), '--row-group-mb', '0.00001'])
    shard = pq.ParquetFile(out / 'shard_00000.parquet')
    table = shard.read()
    assert table['sample_id'].to_pylist() == ['b.png', 'c.png', 'a.png'], 'by aspect ratio'
    group = shard.metadata.row_group(0)
    codecs = {group.column(j).path_in_schema: group.column(j).compression for j in range(group.num_columns)}
    assert codecs['caption.list.element'] == 'ZSTD'
    assert codecs['image'] == 'UNCOMPRESSED'
    assert codecs['control_image.list.element.bytes'] == 'UNCOMPRESSED'


def test_row_group_sizes_of_chunked_and_nested_media(tmp_path):
    chunked = pa.chunked_array([pa.array([b'ab', None], type=pa.binary()), pa.array([b'cde'], type=pa.binary())])
    assert folder_to_table.row_sizes(chunked) == [2, 0, 3]
    nested = pa.array([[{'bytes': b'abc', 'width': 1}], None, [{'bytes': b'd', 'width': 2}, {'bytes': None, 'width': 3}]],
                      type=pa.list_(pa.struct([('bytes', pa.binary()), ('width', pa.int32())])))
    assert folder_to_table.row_sizes(nested) == [3, 0, 1]
    assert folder_to_table.blob_columns(pa.schema([('img', HF_IMAGE), ('n', pa.int32()), ('t', pa.string())])) == ['img']


def test_rechunk_cuts_a_table_with_other_column_names_into_row_groups(tmp_path):
    path = tmp_path / 'hf.parquet'
    big = [{'bytes': png((i, i, i), (40, 40)), 'path': None} for i in range(40)]
    pq.write_table(hf_table(big).rename_columns(['img', 'text']), path)
    out = tmp_path / 'out'
    folder_to_table.main(['--rechunk', str(path), '--output', str(out), '--row-group-mb', '0.0002'])
    shard = pq.ParquetFile(next(out.glob('*.parquet')))
    assert shard.metadata.num_row_groups > 10
    assert shard.metadata.num_rows == 40


def test_a_bucket_spread_over_the_row_groups_is_warned_about_once(tmp_path, caplog):
    path = tmp_path / 't.parquet'
    pq.write_table(pa.table({'image': [png()] * 100}), path, row_group_size=10)
    members = [[str(path), table_source.member_name(row, 'image', f'{row}.png')] for row in range(0, 90, 11)]
    table_source._interleave_warned.clear()
    with caplog.at_level(logging.WARNING):
        table_source.warn_if_interleaved(str(path), members)
        table_source.warn_if_interleaved(str(path), members)
    assert caplog.text.count('is spread over') == 1
    table_source._interleave_warned.clear()
    caplog.clear()
    sorted_members = [[str(path), table_source.member_name(row, 'image', f'{row}.png')] for row in range(0, 6)]
    with caplog.at_level(logging.WARNING):
        table_source.warn_if_interleaved(str(path), sorted_members)
    assert 'is spread over' not in caplog.text


def test_keep_order_with_interleaved_kinds_warns(tmp_path, capsys):
    source = tmp_path / 'src'
    source.mkdir()
    for i in range(4):
        Image.new('RGB', (8 + i, 8)).save(source / f'{i}.png')
    (source / '1.mp4').write_bytes(b'x')
    samples = [('a', None, kind, None, None, None, []) for kind in (False, True, False, True)]
    original = folder_to_table.list_samples
    folder_to_table.list_samples = lambda *a: samples
    try:
        with pytest.raises(Exception):
            folder_to_table.main(['--input', str(source), '--output', str(tmp_path / 'o'), '--keep-order'])
    finally:
        folder_to_table.list_samples = original
    assert '3 changes of kind' in capsys.readouterr().out
