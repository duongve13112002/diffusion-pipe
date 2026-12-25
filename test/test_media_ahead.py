"""media_decode_threads (utils/media_ahead.py) and pixels that stay uint8 from the decoder to the batch: a run that reads
its media while it trains gets the samples it got one after the other through floats."""

import importlib
import json
import pickle
import tarfile
import threading
import time
from collections import Counter

import av
import numpy as np
import pytest
import torch
from PIL import Image

import utils.dataset as dataset_util
from models import beers_data
from models.base import PreprocessMediaFile
from test.test_vae_on_the_fly import (Model, dataset_config, local_workers, make_controls, make_images,  # noqa: F401
                                      OwnSizeControls)
from utils import broken_media, media_ahead
from utils.broken_media import BrokenMedia
from utils.vae_on_the_fly import CONTROL_KEY, PIXELS_KEY, pixels_to_uint8


def same(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return type(a) is type(b) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def write_pictures(path):
    """One picture of each kind the dataset converts: RGB, transparent, a palette with a transparent colour, grey."""
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (90, 130, 4), dtype=np.uint8)
    Image.fromarray(pixels[..., :3]).save(path / 'rgb.jpg')
    Image.fromarray(pixels).save(path / 'rgba.png')
    Image.fromarray(pixels[..., 0]).save(path / 'grey.png')
    Image.fromarray(pixels[..., :3]).quantize(16).save(path / 'palette.png', transparency=3)
    return sorted(str(file) for file in path.iterdir())


def write_video(path, frames, audio=False):
    rng = np.random.default_rng(1)
    with av.open(str(path), 'w') as out:
        stream = out.add_stream('mpeg4', rate=8)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        sound = out.add_stream('aac', rate=16000) if audio else None
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8), format='rgb24')
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
        if audio:
            wave = av.AudioFrame.from_ndarray(rng.random((1, 16000 * frames // 8), dtype=np.float32) - 0.5,
                                              format='fltp', layout='mono')
            wave.sample_rate = 16000
            out.mux(sound.encode(wave))
            out.mux(sound.encode())
    return str(path)


def test_uint8_pixels_are_the_float_ones(tmp_path):
    files = write_pictures(tmp_path / 'images')
    mask = str(tmp_path / 'mask.png')
    Image.fromarray(np.random.default_rng(2).integers(0, 256, (90, 130), dtype=np.uint8)).save(mask)
    jobs = [(PreprocessMediaFile({}, support_video=video, framerate=8), file, mask_file, (64, 48, 1), centering)
            for video in (False, True) for file in files for mask_file in (None, mask)
            for centering in ((0.5, 0.5), (0.1, 0.9))]
    loader = PreprocessMediaFile({}, support_audio=True, framerate=8, audio_sample_rate=8000)
    jobs += [(loader, write_video(tmp_path / 'a.mp4', 11, audio=True), None, (32, 32, 9), (0.5, 0.5))]
    for loader, file, mask_file, bucket, centering in jobs:
        [(floats, audio, own_mask)] = loader((None, file), mask_file, bucket, centering)
        [(pixels, same_audio, same_mask)] = loader((None, file), mask_file, bucket, centering, as_uint8=True)
        assert floats.dtype == torch.float32 and pixels.dtype == torch.uint8
        assert torch.equal(pixels.float().div(255), floats) and torch.equal(pixels, pixels_to_uint8(floats))
        assert same(audio, same_audio) and same(own_mask, same_mask)
        assert (own_mask is not None) == (mask_file is not None) and (audio is not None) == file.endswith('.mp4')
        assert pixels.float().std() > 1


@pytest.mark.parametrize('module', ['moss_image', 'beers', 'minimax_h3_image', 'p_h3_image', 'ideogram46'])
def test_uint8_reference_images_are_the_float_ones(tmp_path, module):
    loader = importlib.import_module(f'models.{module}').ImagePreprocess({})
    exact = Counter()
    for file in write_pictures(tmp_path):
        for index in (0, 1):
            floats = loader.preprocess_control(file, (64, 96, 1), index)
            pixels = loader.preprocess_control(file, (64, 96, 1), index, as_uint8=True)
            exact[index] += torch.equal(pixels.float().div(255), floats) and pixels.dtype == torch.uint8
            assert torch.equal(pixels_to_uint8(pixels), pixels_to_uint8(floats))
    # Ideogram 4.6 resizes its references after the first as floats, which 8 bits do not hold: they stay floats.
    assert exact == {0: 4, 1: 0 if module == 'ideogram46' else 4}
    together = dataset_util.sized_controls(loader, [file, dataset_util.ABSENT_CONTROL, file], (64, 96, 1), as_uint8=True)
    assert together[1] is None and together[0].dtype == torch.uint8


@pytest.mark.parametrize('as_uint8', [False, True])
def test_a_mask_of_another_shape_and_a_short_video_are_still_refused(tmp_path, as_uint8):
    picture = write_pictures(tmp_path / 'images')[0]
    for name, size in (('fits', (130, 90)), ('other', (90, 130))):
        Image.new('L', size).save(tmp_path / f'{name}.png')
    video = write_video(tmp_path / 'a.mp4', 9)
    loader = PreprocessMediaFile({}, support_video=True, framerate=8)
    loader((None, picture), str(tmp_path / 'fits.png'), (64, 48, 1), as_uint8=as_uint8)
    with pytest.raises(ValueError, match='was not the same as image shape'):
        loader((None, picture), str(tmp_path / 'other.png'), (64, 48, 1), as_uint8=as_uint8)
    loader((None, video), None, (32, 32, 9), as_uint8=as_uint8)
    with pytest.raises(BrokenMedia, match='only 9 frames'):
        loader((None, video), None, (32, 32, 17), as_uint8=as_uint8)


def test_iris_takes_uint8_pixels():
    from models import iris
    pixels = torch.arange(256, dtype=torch.uint8).view(1, 1, 16, 16)
    encode = iris.IrisPipeline.get_call_vae_fn(None, None)
    assert torch.equal(encode(pixels)['latents'], pixels)
    assert torch.equal(encode(pixels.float() / 255)['latents'], pixels)


def test_the_formats_of_pil_are_loaded_before_the_threads_start(monkeypatch):
    # As in a process that has opened nothing yet.
    monkeypatch.setattr(Image, '_initialized', 0)
    with_threads(monkeypatch, 4)
    found = media_ahead.decode_ahead(lambda item: Image._initialized, [1, 2])
    assert [result for _, result in found] == [(2, None), (2, None)]


def on_the_fly(model, config, batch=4):
    ds = dataset_util.Dataset(config, model)
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: batch}, 1, {None: batch})
    return ds


def with_threads(monkeypatch, count):
    monkeypatch.setattr(media_ahead, 'MEDIA_DECODE_THREADS', count)


class Counting:
    """Stands in front of PreprocessMediaFile.__call__ and counts the calls that run at the same time."""

    def __init__(self, monkeypatch):
        self.now = self.most = self.calls = 0
        lock = threading.Lock()
        load = PreprocessMediaFile.__call__

        def counted(loader, *args, centering=(0.5, 0.5), as_uint8=False):
            with lock:
                self.now += 1
                self.calls += 1
                self.most = max(self.most, self.now)
            time.sleep(0.02)
            try:
                return load(loader, *args, centering=centering, as_uint8=as_uint8)
            finally:
                with lock:
                    self.now -= 1
        monkeypatch.setattr(PreprocessMediaFile, '__call__', counted)


@pytest.mark.parametrize('kind', ['pictures', 'references', 'own size references', 'masks', 'crops'])
def test_the_batches_do_not_depend_on_the_threads(tmp_path, monkeypatch, kind):
    images = make_images(tmp_path / 'images', 9, size=48)
    directory = {'num_repeats': 2}
    if 'references' in kind:
        directory['control_path'] = str(make_controls(tmp_path / 'controls', 9, seed=3))
    if kind == 'masks':
        for file in make_images(tmp_path / 'all masks', 5, size=48, seed=4).glob('*.png'):
            (tmp_path / 'masks').mkdir(exist_ok=True)
            file.rename(tmp_path / 'masks' / file.name)
        directory['mask_path'] = str(tmp_path / 'masks')
    if kind in ('crops', 'references'):
        directory['random_crop'] = True
    model = Model(cache_latents=False, control='references' in kind, own_size='own' in kind)
    ds = on_the_fly(model, dataset_config(images, **directory))
    counting = Counting(monkeypatch)
    # What the decoder hands on: floats here would be turned into bytes again, with the same result and more work.
    decoded = set()
    ship = dataset_util.pixels_to_uint8
    monkeypatch.setattr(dataset_util, 'pixels_to_uint8', lambda tensor: decoded.add(tensor.dtype) or ship(tensor))
    results = {}
    for threads in (1, 8):
        with_threads(monkeypatch, threads)
        counting.most = counting.calls = 0
        results[threads] = [ds[n] for _ in range(2) for n in range(len(ds))], counting.calls
        assert (counting.most > 1) == (threads > 1)
    assert same(results[1], results[8]) and len(results[1][0]) == 8
    # The test model resizes references of their own size as floats.
    assert 'own' in kind or decoded == {torch.uint8}
    pixels = [value for batch in results[1][0][:4] for value in batch[PIXELS_KEY]]
    assert all(value.dtype == torch.uint8 for value in pixels)
    # Every image is drawn twice an epoch: alike, or with a crop of its own.
    assert len({value.numpy().tobytes() for value in pixels}) == (16 if kind in ('crops', 'references') else 9)
    if kind == 'references':
        assert results[1][0][0][CONTROL_KEY][0].dtype == torch.uint8


@pytest.mark.parametrize('module', [None, 'p_h3_image', 'ideogram46'])
def test_a_random_crop_cuts_the_first_reference_as_its_target(tmp_path, monkeypatch, module):
    images = make_images(tmp_path / 'images', 8, size=48)
    make_controls(tmp_path / 'controls', 8, seed=0)
    for file in images.glob('*.png'):
        (tmp_path / 'controls' / file.name).write_bytes(file.read_bytes())
    model = Model(cache_latents=False, control=True)
    if module:
        loader = importlib.import_module(f'models.{module}').ImagePreprocess({})
        model.get_preprocess_media_file_fn = lambda: loader
    with_threads(monkeypatch, 4)
    crops = set()
    for random_crop in (False, True):
        batch = on_the_fly(model, dataset_config(images, control_path=str(tmp_path / 'controls'),
                                                 random_crop=random_crop))[0]
        for pixels, control in zip(batch[PIXELS_KEY], batch[CONTROL_KEY], strict=True):
            [control] = control if module else [control]
            assert control.dtype == torch.uint8 and torch.equal(control, pixels)
            crops.add((random_crop, pixels.numpy().tobytes()))
    assert len(crops) == 8


@pytest.mark.parametrize('broken, limit', [((), 16), ((2, 5), 16), ((0, 1, 2, 3, 4, 5, 6), 16), ((1, 4), 1), (range(9), 16)])
def test_a_broken_picture_is_replaced_as_without_threads(tmp_path, monkeypatch, capsys, broken, limit):
    images = make_images(tmp_path / 'images', 9)
    monkeypatch.setattr(dataset_util, 'MAX_BROKEN_IN_A_ROW', limit)
    config = dataset_config(images, num_repeats=3)
    on_the_fly(Model(cache_latents=False), config)
    for n in broken:
        file = images / f'{n}.png'
        file.write_bytes(file.read_bytes()[:400])

    def run(threads):
        with_threads(monkeypatch, threads)
        ds = on_the_fly(Model(cache_latents=False), config, batch=8)
        capsys.readouterr()
        out = []
        for n in range(len(ds)):
            try:
                out.append(ds[n])
            except RuntimeError as error:
                out.append(str(error))
        [bucket] = ds.directory_datasets[0].get_size_bucket_datasets()
        assert not bucket.latent_dataset.ready
        return out, capsys.readouterr().out, bucket.__dict__.get('_broken_rows')

    alone, together = run(1), run(8)
    assert same(alone, together)
    assert alone[1].count('It cannot be decoded') == len(alone[2]) and bool(alone[2]) == bool(broken)
    assert any(isinstance(batch, str) for batch in alone[0]) == (limit == 1 or len(broken) == 9)


def test_videos_are_decoded_one_at_a_time(tmp_path, monkeypatch):
    path = tmp_path / 'media'
    path.mkdir()
    for n in range(4):
        write_video(path / f'{n}.mp4', 9)
        (path / f'{n}.txt').write_text(f'video {n}')
    make_images(path / 'pictures', 4)

    class VideoModel(Model):
        framerate = 8

        def get_preprocess_media_file_fn(self):
            return PreprocessMediaFile({}, support_video=True, framerate=8)

    with_threads(monkeypatch, 4)
    counting = Counting(monkeypatch)
    for directory, bucket, expected in ((path, [32, 32, 9], False), (path / 'pictures', [32, 32, 1], True)):
        config = dataset_config(directory, size_buckets=[bucket])
        counting.most = 0
        ds = on_the_fly(VideoModel(cache_latents=False), config)
        [batch] = [ds[n] for n in range(len(ds))]
        assert ('media_decode_threads' in ds.ignored_read_keys()) is not expected
        assert batch[PIXELS_KEY][0].shape[1] == bucket[2]
        assert (counting.most > 1) == expected


def test_a_stage_without_pixels_reads_no_picture(tmp_path, monkeypatch):
    ds = on_the_fly(Model(cache_latents=False), dataset_config(make_images(tmp_path / 'images', 8)))
    with_threads(monkeypatch, 4)
    counting = Counting(monkeypatch)
    ds.set_pixels_needed(False)
    ds[0]
    assert counting.calls == 0
    ds.set_pixels_needed(True)
    ds[0]
    assert counting.calls == 4


def test_a_loader_that_takes_no_arguments_for_a_sample_runs_alone(tmp_path, monkeypatch):
    """One that is not PreprocessMediaFile may keep what belongs to a sample in itself."""
    ds = on_the_fly(Model(cache_latents=False), dataset_config(make_images(tmp_path / 'images', 8)))
    [bucket] = ds.directory_datasets[0].get_size_bucket_datasets()
    with_threads(monkeypatch, 4)
    threads = set()
    bucket.latent_dataset.media_loader = lambda spec, mask, size_bucket: threads.add(threading.get_ident()) or [
        (torch.full((3, 32, 32), 0.2), None, None)]
    batch = ds[0]
    assert threads == {threading.get_ident()} and (batch[PIXELS_KEY][0] == 51).all()


def test_a_tar_is_read_by_many_threads_while_its_volume_comes_and_goes(tmp_path, monkeypatch):
    images = make_images(tmp_path / 'x', 8)
    path = str(tmp_path / 'a.tar')
    with tarfile.TarFile(path, 'w') as tar:
        for n in range(8):
            tar.add(images / f'{n}.png', f'{n}.png')
    monkeypatch.setattr(broken_media, 'VOLUME_RETRY_SECONDS', ())
    expected = [np.asarray(Image.open(images / f'{n}.png').crop((8, 0, 40, 32))).transpose(2, 0, 1) for n in range(8)]
    extract = tarfile.TarFile.extractfile
    failures = Counter()

    def flaky(tar, name):
        if threading.current_thread().name != 'plain' and failures['calls'] % 5 == 4 and tar in loader.tarfile_map.values():
            failures['calls'] += 1
            raise OSError(116, 'Stale file handle')
        failures['calls'] += 1
        time.sleep(0.0002)
        return extract(tar, name)

    loader = PreprocessMediaFile({})
    monkeypatch.setattr(tarfile.TarFile, 'extractfile', flaky)

    def read(n):
        [(pixels, _, _)] = broken_media.read_or_find_broken(
            lambda: loader((path, f'{n % 8}.png'), None, (32, 32, 1), as_uint8=True), [(path, f'{n % 8}.png')], loader.close_tars)
        return np.array_equal(pixels.numpy(), expected[n % 8])

    from utils.cache_rows import in_threads
    # A read that fails twice in a row is an error of its own, so each is tried a few times here.
    results = []
    for value, error in in_threads(read, list(range(400)), 8):
        assert error is None or (isinstance(error, OSError) and error.errno == 116), error
        results.append(value)
    assert set(results) <= {True, None} and results.count(True) > 300


def test_a_loader_goes_to_a_spawned_worker_without_its_open_files(tmp_path):
    images = make_images(tmp_path / 'x', 1)
    path = str(tmp_path / 'a.tar')
    with tarfile.TarFile(path, 'w') as tar:
        tar.add(images / '0.png', '0.png')
    loader = OwnSizeControls({})
    before = loader((path, '0.png'), None, (32, 32, 1))
    copy = pickle.loads(pickle.dumps(loader))
    assert loader.tarfile_map and not copy.tarfile_map
    assert same(copy((path, '0.png'), None, (32, 32, 1)), before)


@pytest.mark.parametrize('needed', [True, False])
def test_the_pictures_of_conversations_are_decoded_in_threads(tmp_path, monkeypatch, capsys, needed):
    rows = [{'text': f'plain text {n}'} for n in range(3)]
    for n in range(8):
        Image.fromarray(np.random.default_rng(n).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(tmp_path / f'{n}.png')
        rows.append({'images': [f'{n}.png', f'{(n + 1) % 8}.png'],
                     'conversations': [{'from': 'human', 'value': f'<image> <image> q{n}'}, {'from': 'gpt', 'value': 'a'}]})
    broken = tmp_path / '2.png'
    broken.write_bytes(broken.read_bytes()[:500])
    file = tmp_path / 'rows.jsonl'
    file.write_text('\n'.join(json.dumps(row) for row in rows))
    load = beers_data.load_image
    seen = Counter()

    def counted(*args):
        seen[threading.get_ident()] += 1
        time.sleep(0.01)
        return load(*args)
    monkeypatch.setattr(beers_data, 'load_image', counted)

    def run(threads):
        with_threads(monkeypatch, threads)
        seen.clear()
        bucket = beers_data.ConversationBucket({'conversations': str(file), 'num_repeats': 2}, {}, beers_data.DataSettings())
        bucket.post_init(0, {None: 5}, 0, 1)
        bucket.set_pixels_needed(needed)
        return [bucket[n] for n in range(len(bucket))], bucket.broken, capsys.readouterr().out

    alone = run(1)
    assert len(seen) == 1 and len(alone[0]) == 4 and len(alone[1]) == 2 and '2.png' in alone[2]
    together = run(8)
    assert len(seen) > 1 and same(alone, together)


def test_the_keys_that_read_nothing_are_named(tmp_path):
    images = make_images(tmp_path / 'images', 2)
    for cached in (True, False):
        ds = dataset_util.Dataset(dataset_config(images), Model(cache_latents=cached))
        ds.cache_metadata()
        assert ds.decodes_media is not cached
        assert list(ds.ignored_read_keys()) == (['media_decode_threads'] if cached else ['cache_read_threads'])
        for directory in ds.directory_datasets:
            directory.caches_text_embeddings = True
        assert list(ds.ignored_read_keys()) == (['media_decode_threads'] if cached else [])
        ds.conversation_sources = [object()]
        assert ds.ignored_read_keys() == {}
