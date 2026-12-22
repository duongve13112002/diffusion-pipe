"""A picture that opens and cannot be decoded (utils/broken_media.py): training draws another sample in its place, caching
stops with its name, and an I/O error of the volume is neither."""

import errno
import io
import json
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

import utils.dataset as dataset_util
from models import beers_data
from test.test_vae_on_the_fly import (Model, batches, dataset_config, local_workers, make_controls,  # noqa: F401
                                      make_images)
from utils import broken_media


def truncate(path):
    content = path.read_bytes()
    path.write_bytes(content[:len(content) // 2])


def drawn(result):
    """[(image name, caption)] of every sample of the batches."""
    return [(str(spec[1]).rsplit('/')[-1], caption)
            for batch in result for spec, caption in zip(batch['image_spec'], batch['caption'])]


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    waits = []
    monkeypatch.setattr(broken_media.time, 'sleep', waits.append)
    monkeypatch.setattr(dataset_util, 'UNCOND_FRACTION', 0.0)
    return waits


def test_another_sample_with_its_own_caption_takes_the_place_of_a_broken_picture(tmp_path, capsys):
    images = make_images(tmp_path / 'images', 6)
    whole = drawn(batches(Model(cache_latents=False), dataset_config(images))[0])
    truncate(images / '2.png')
    for _ in range(2):      # the same choice each time: the stages of a pipeline and a resumed run have to agree
        result, _ = batches(Model(cache_latents=False), dataset_config(images))
        samples = drawn(result)
        out = capsys.readouterr().out
        assert out.count('images/2.png: OSError: image file is truncated') == 1 and 'another sample takes its place' in out
        assert len(samples) == 6 and all(caption == f'caption {name[0]}' for name, caption in samples)
        at = whole.index(('2.png', 'caption 2'))
        assert [s for i, s in enumerate(samples) if i != at] == [s for i, s in enumerate(whole) if i != at]
        assert samples[at] != whole[at]


@pytest.mark.parametrize('damage', ['truncated', 'gone', 'not an image'])
def test_every_file_of_a_sample_counts(tmp_path, capsys, damage):
    images = make_images(tmp_path / 'images', 3)
    controls = make_controls(tmp_path / 'controls', 3, seed=1)
    model = Model(cache_latents=False, control=True)
    config = dataset_config(images, control_path=str(controls))
    batches(model, config)      # the scan is over, as in a resumed run
    if damage == 'truncated':
        truncate(controls / '1.png')
    elif damage == 'gone':
        (controls / '1.png').unlink()
    else:
        (controls / '1.png').write_bytes(b'<html>404</html>')
    ds = dataset_util.Dataset(config, model)
    ds.cache_metadata(trust_cache=True)
    ds.cache_latents(None, trust_cache=True)
    ds.post_init(0, 1, {None: 3}, 1, {None: 3})
    assert '1.png' not in {name for name, _ in drawn([ds[0]])}
    assert 'controls/1.png' in capsys.readouterr().out


@pytest.mark.parametrize('broken_has_mask', [True, False])
def test_the_substitute_has_a_mask_only_if_the_broken_one_had(tmp_path, broken_has_mask):
    """The last stage of a pipeline decodes only the samples with a mask, and takes the masks from its own samples."""
    images = make_images(tmp_path / 'images', 8)
    masks = tmp_path / 'masks'
    masks.mkdir()
    for i in range(4):
        Image.fromarray(np.full((32, 48, 3), 255, dtype=np.uint8)).save(masks / f'{i}.png')
    broken = 0 if broken_has_mask else 7
    truncate(images / f'{broken}.png')
    seen = []
    for needed in (True, False):
        ds = dataset_util.Dataset(dataset_config(images, mask_path=str(masks)), Model(cache_latents=False))
        ds.cache_metadata()
        ds.cache_latents(None)
        ds.post_init(0, 1, {None: 8}, 1, {None: 8})
        ds.set_pixels_needed(needed)
        # A batch is collated by the keys of its first sample, whichever that is.
        assert len({tuple(sorted(sample)) for sample in ds.buckets[0][0]}) == 1
        seen.append([int(name[0]) for name, _ in drawn([ds[0]])])
        # Drawn again, as in the next epoch, when the file is known to be broken: the same substitute.
        assert seen[-1] == [int(name[0]) for name, _ in drawn([ds[0]])]
    first, last = seen
    assert broken not in first and len(first) == 8
    assert sum(i < 4 for i in first) == 4
    for a, b in zip(first, last):
        # The last stage may still name the broken picture where it has no mask: it reads nothing of it.
        assert a == b or (b == broken and not broken_has_mask and a >= 4)


def test_a_directory_with_nothing_readable_stops_the_run(tmp_path, monkeypatch):
    images = make_images(tmp_path / 'images', 6)
    for i in range(6):
        truncate(images / f'{i}.png')
    with pytest.raises(RuntimeError, match=r'no sample of the size bucket .* can be decoded, the last one tried'):
        batches(Model(cache_latents=False), dataset_config(images))
    monkeypatch.setattr(dataset_util, 'MAX_BROKEN_IN_A_ROW', 4)
    with pytest.raises(RuntimeError, match='4 samples in a row .* Is the directory still there'):
        batches(Model(cache_latents=False), dataset_config(images))


def test_an_error_that_is_not_the_files_is_not_hidden(tmp_path, monkeypatch):
    images = make_images(tmp_path / 'images', 3)
    model = Model(cache_latents=False)

    def fail(*args):
        raise ValueError('a bug')
    monkeypatch.setattr(model, 'get_preprocess_media_file_fn', lambda: fail)
    with pytest.raises(ValueError, match='a bug'):
        batches(model, dataset_config(images))


@pytest.mark.parametrize('failures', [2, 100])
def test_an_io_error_of_the_volume_is_waited_out_and_never_costs_a_sample(tmp_path, monkeypatch, no_waiting, failures):
    images = make_images(tmp_path / 'images', 1)
    left = [failures + 1]
    real = Image.open

    def flaky(*args, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            raise OSError(errno.EIO, 'Input/output error')
        return real(*args, **kwargs)
    monkeypatch.setattr(Image, 'open', flaky)

    def read():
        with Image.open(images / '0.png') as image:
            return image.size
    files = [(None, str(images / '0.png'))]
    if failures == 2:
        assert broken_media.read_or_find_broken(read, files) == (48, 32)
        assert no_waiting == [2, 10]
    else:
        with pytest.raises(RuntimeError, match=r'0\.png cannot be read from its volume, after 4 tries'):
            broken_media.read_or_find_broken(read, files)
        assert no_waiting == [2, 10, 30]


def test_a_member_of_a_tar_and_a_cell_of_a_table_are_named(tmp_path):
    whole, half = io.BytesIO(), io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(whole, 'png')
    half = whole.getvalue()[:len(whole.getvalue()) // 2]
    with tarfile.TarFile(tmp_path / 'a.tar', 'w') as tar:
        for name, content in (('x/good.png', whole.getvalue()), ('x/bad.png', half)):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    pq.write_table(pa.table({'image': [whole.getvalue(), half], 'caption': [['a'], ['b']]}), tmp_path / 't.parquet')
    tar = str(tmp_path / 'a.tar')
    assert broken_media.find_broken([(tar, 'x/good.png')]) is None
    broken = broken_media.find_broken([(tar, 'x/good.png'), (tar, 'x/bad.png')])
    assert broken.name == f'{tar}: x/bad.png' and 'truncated' in str(broken)


def test_a_table_with_a_broken_cell_trains_on_its_other_rows(tmp_path, capsys):
    cells = []
    for i in range(4):
        data = io.BytesIO()
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (32, 48, 3), dtype=np.uint8)).save(data, 'png')
        cells.append(data.getvalue())
    cells[1] = cells[1][:len(cells[1]) // 2]
    pq.write_table(pa.table({'image': cells, 'caption': [[f'c{i}'] for i in range(4)]}), tmp_path / 't.parquet')
    config = dataset_config(tmp_path)
    config['directory'][0]['table'] = str(tmp_path / 't.parquet')
    del config['directory'][0]['path']
    ds = dataset_util.Dataset(config, Model(cache_latents=False))
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 4}, 1, {None: 4})
    captions = ds[0]['caption']
    assert len(captions) == 4 and 'c1' not in captions
    assert ds[0]['caption'] == captions
    assert capsys.readouterr().out.count('cannot be decoded') == 1      # known from then on: neither read nor named again


@pytest.mark.parametrize('file', ['images', 'controls'])
@pytest.mark.parametrize('own_size', [False, True])
def test_caching_stops_with_the_name_of_the_file(tmp_path, file, own_size):
    images = make_images(tmp_path / 'images', 3)
    controls = make_controls(tmp_path / 'controls', 3, seed=1)
    truncate(tmp_path / file / '1.png')
    model = Model(control=True, own_size=own_size)
    with pytest.raises(Exception) as error:
        batches(model, dataset_config(images, control_path=str(controls)))
    shown = error.getrepr(chain=True)
    assert f'{file}/1.png: OSError: image file is truncated' in str(shown) and 'Replace or remove the file' in str(shown)


def test_a_conversation_with_a_broken_picture_gives_its_place_on_every_stage(tmp_path, capsys):
    rows = []
    for i in range(3):
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(tmp_path / f'{i}.png')
        rows.append({'images': [f'{i}.png'], 'conversations': [{'from': 'human', 'value': f'<image> q{i}'},
                                                               {'from': 'gpt', 'value': 'a'}]})
    truncate(tmp_path / '1.png')
    file = tmp_path / 'rows.jsonl'
    file.write_text('\n'.join(json.dumps(row) for row in rows))
    lines = []
    for needed in (True, False):
        bucket = beers_data.ConversationBucket({'conversations': str(file)}, {}, beers_data.DataSettings())
        bucket.post_init(0, {None: 3}, 0, 1)
        bucket.set_pixels_needed(needed)
        samples = bucket[0]
        lines.append([s['image_spec'][1] for s in samples])
        assert all((s['conversation']['images'][0] is not None) == needed for s in samples)
    assert lines[0] == lines[1] and set(lines[0]) == {0, 2} and len(lines[0]) == 3
    assert '1.png: OSError: image file is truncated' in capsys.readouterr().out
    for i in (0, 2):
        truncate(tmp_path / f'{i}.png')
    with pytest.raises(RuntimeError, match='conversations in a row have a picture that cannot be decoded'):
        bucket[0]


def test_only_a_dataset_with_both_kinds_of_batches_says_which_one_a_batch_is(tmp_path):
    plain = make_images(tmp_path / 'plain', 6)
    edit = make_images(tmp_path / 'edit', 3, seed=2)
    controls = make_controls(tmp_path / 'controls', 3, seed=1)
    model = Model(cache_latents=False, control=True)
    config = dataset_config(plain)
    config['directory'] += dataset_config(edit, control_path=str(controls))['directory']
    ds = dataset_util.Dataset(config, model)
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 3}, 1, {None: 3})
    assert ds.has_both_kinds()
    kinds = [ds.batch_kind(i) for i in range(len(ds))]
    assert sorted(kinds) == ['no_reference', 'no_reference', 'reference']
    for i, kind in enumerate(kinds):
        assert ({'edit'} if kind == 'reference' else {'plain'}) == {str(s[1]).split('/')[-2] for s in ds[i]['image_spec']}
    one = dataset_util.Dataset(dataset_config(plain), model)
    one.cache_metadata()
    one.cache_latents(None)
    one.post_init(0, 1, {None: 3}, 1, {None: 3})
    assert not one.has_both_kinds()
