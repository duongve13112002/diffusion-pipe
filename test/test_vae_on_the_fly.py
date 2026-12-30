"""[model] cache_latents = false: the DataLoader workers decode and resize the pixels and ship them as
uint8, and the model's VAE functions encode each batch in the training process (utils/vae_on_the_fly.py),
so the batch holds what the latent cache would have."""

import multiprocessing
import queue
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import utils.common  # noqa: E402
import utils.dataset as dataset_util  # noqa: E402
from models.base import CommonPipeline, PreprocessMediaFile  # noqa: E402
from utils import vae_dtype as vae_dtype_lib  # noqa: E402
from utils import vae_on_the_fly  # noqa: E402
from utils.vae_on_the_fly import (AUDIO_KEY, CONTROL_KEY, PIXELS_KEY, VaeOnTheFly,  # noqa: E402
                                  cache_latents_setting, encodes_vae_in_loader, pixels_from_uint8, pixels_to_uint8)


class LocalPool:
    def __init__(self, count, initializer, args):
        from concurrent.futures import ThreadPoolExecutor
        self.executor = ThreadPoolExecutor(count, initializer=initializer, initargs=args)

    def imap(self, function, iterable):
        return self.executor.map(function, iterable)

    def close(self):
        self.executor.shutdown(wait=True)


@pytest.fixture(autouse=True)
def local_workers(monkeypatch):
    monkeypatch.setattr(dataset_util, 'NUM_PROC', 1)
    monkeypatch.setattr(dataset_util, 'mp', types.SimpleNamespace(
        Manager=lambda: types.SimpleNamespace(Queue=queue.Queue), Pool=LocalPool, Pipe=multiprocessing.Pipe))
    monkeypatch.setattr(dataset_util, 'is_main_process', lambda: True)


class FakeVae(torch.nn.Linear):
    """A torch VAE; there is no CUDA here to move it to."""

    def __init__(self):
        super().__init__(2, 2)

    def to(self, *args, **kwargs):
        if args and args[0] == 'cuda':
            return self
        return super().to(*args, **kwargs)


class OwnSizeControls(PreprocessMediaFile):
    """A model that sizes its reference images itself (MiniMax H3 Image, P-H3 Image)."""

    def preprocess_control(self, path, size_bucket=None, index=0):
        image = Image.open(path).convert('RGB').resize((8 + 8 * index, 16))
        return self.pil_to_tensor(image)


class Model:
    name = 'fake'
    framerate = None
    pixels_round_to_multiple = 16
    encodes_text_on_the_fly = False

    def __init__(self, cache_latents=True, control=False, own_size=False, audio=False, **model_config):
        self.config = {'model': {'cache_text_embeddings': False, 'cache_latents': cache_latents, **model_config}}
        self.vae = FakeVae()
        self.control = control
        self.own_size = own_size
        self.audio = audio
        self.vae_calls = []

    def model_specific_dataset_config_validation(self, dataset_config):
        pass

    def vae_cache_key(self):
        return ''

    def vae_identity_required(self):
        return False

    def get_cached_vae_fn(self, vae):
        return self.get_call_vae_fn(vae)

    def get_loader_vae_fn(self, vae):
        return self.get_call_vae_fn(vae)

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return []

    def get_preprocess_media_file_fn(self):
        return OwnSizeControls({}) if self.own_size else PreprocessMediaFile({})

    def get_call_vae_fn(self, vae):
        calls = self.vae_calls

        def encode(tensor):
            calls.append(len(tensor))
            return tensor.mean(dim=1, keepdim=True).to(torch.float16)

        if self.audio:
            def fn(tensor, audio):
                result = {'latents': encode(tensor), 'audio_latents': [None if a is None else a.sum() for a in audio]}
                return result
            return fn
        if self.control and self.own_size:
            def fn(tensor, controls):
                return {'latents': encode(tensor),
                        'control_latents': [torch.stack([c.mean() for c in sample]) for sample in controls]}
            return fn
        if self.control:
            return lambda tensor, control: {'latents': encode(tensor), 'control_latents': control.mean(dim=1, keepdim=True)}
        return lambda tensor: {'latents': encode(tensor)}


def make_images(path, count=6, size=32, seed=0):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        Image.fromarray(rng.integers(0, 256, (size, size + 16, 3), dtype=np.uint8)).save(path / f'{i}.png')
        (path / f'{i}.txt').write_text(f'caption {i}')
    return path


def make_controls(path, count, seed):
    make_images(path, count, seed=seed)
    for caption in path.glob('*.txt'):
        caption.unlink()
    return path


def dataset_config(path, **directory):
    return {'resolutions': [32], 'enable_ar_bucket': False,
            'directory': [{'path': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]], **directory}]}


def run_caching(model, ds, config):
    """DatasetManager.cache without its processes: _cache_fn runs in a thread and the main thread
    answers its tasks, as test_text_encoding_on_the_fly.py does."""
    worker_ds = dataset_util.Dataset(config, model)
    manager = dataset_util.DatasetManager(model)
    q = queue.Queue()
    errors = []

    def worker():
        try:
            dataset_util._cache_fn([worker_ds], q, model.get_preprocess_media_file_fn(), len(manager.text_encoders),
                                   False, False, 1)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            q.put(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while (task := q.get()) is not None:
        manager._handle_task(task)
    thread.join()
    if errors:
        raise errors[0]
    ds.cache_metadata(trust_cache=True)
    ds.cache_latents(None, trust_cache=True)
    return manager


def batches(model, config, caching_batch_size=1, augment=True, epoch=None, size=3):
    ds = dataset_util.Dataset(config, model, augment=augment)
    encoder = VaeOnTheFly(model, caching_batch_size) if encodes_vae_in_loader(model) else None
    if encoder is None:
        manager = run_caching(model, ds, config)
    else:
        manager = dataset_util.DatasetManager(model)
        ds.cache_metadata()
        ds.cache_latents(None)
    ds.post_init(0, 1, {None: size}, 1, {None: size})
    if epoch is not None:
        ds.set_epoch(epoch)
    result = []
    for k in range(len(ds)):
        batch = ds[k]
        result.append(batch if encoder is None else encoder(batch))
    return result, manager


def assert_same(a, b):
    assert sorted(a) == sorted(b)
    for key in a:
        if key == 'image_spec':
            assert [Path(s[1]).name for s in a[key]] == [Path(s[1]).name for s in b[key]]
        elif torch.is_tensor(a[key]):
            assert torch.is_tensor(b[key]) and a[key].dtype == b[key].dtype and torch.equal(a[key], b[key]), key
        elif isinstance(a[key], list) and a[key] and (torch.is_tensor(a[key][0]) or isinstance(a[key][0], list)):
            assert len(a[key]) == len(b[key]), key
            for x, y in zip(a[key], b[key]):
                if isinstance(x, list):
                    assert all(torch.equal(p, q) for p, q in zip(x, y)), key
                else:
                    assert x.dtype == y.dtype and torch.equal(x, y), key
        else:
            assert a[key] == b[key], key


def cached_latents(images):
    return [p for p in (images / 'cache').rglob('*') if 'latent' in p.name]


@pytest.mark.parametrize('reuse_metadata_cache', [True, False])
def test_a_batch_encoded_on_the_fly_is_the_cached_batch(tmp_path, reuse_metadata_cache):
    images = make_images(tmp_path / 'images')
    config = dataset_config(images, reuse_metadata_cache=reuse_metadata_cache)
    on_the_fly, _ = batches(Model(cache_latents=False), config)
    # Nothing was cached for the VAE.
    assert not cached_latents(images)
    cached, _ = batches(Model(), config)
    assert cached_latents(images)
    assert len(cached) == len(on_the_fly) == 2
    for a, b in zip(cached, on_the_fly):
        assert_same(a, b)
        # The batch is what the cache gave: the VAE's dtype, not float32.
        assert b['latents'].dtype == torch.float16
        assert not any(key in b for key in vae_on_the_fly.KEYS)


def test_the_pixels_travel_as_uint8_and_come_back_exactly(tmp_path):
    images = make_images(tmp_path / 'images')
    model = Model(cache_latents=False)
    ds = dataset_util.Dataset(dataset_config(images), model)
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 3}, 1, {None: 3})
    batch = ds[0]
    assert batch[PIXELS_KEY].dtype == torch.uint8 and 'latents' not in batch
    reference = model.get_preprocess_media_file_fn()(batch['image_spec'][0], None, (32, 32, 1))[0][0]
    assert torch.equal(pixels_from_uint8(batch[PIXELS_KEY][0]), reference)


def test_pixels_that_are_not_multiples_of_one_255th_are_rounded_and_said_so(capsys):
    off = torch.full((3, 2, 2), 0.5)
    assert torch.equal(pixels_to_uint8(off), torch.full((3, 2, 2), 128, dtype=torch.uint8))
    assert 'not multiples of 1/255' in capsys.readouterr().out
    exact = torch.tensor([0.0, 1 / 255, 1.0])
    assert pixels_to_uint8(exact).tolist() == [0, 1, 255]
    assert torch.equal(pixels_from_uint8(pixels_to_uint8(exact)), exact)


def test_the_group_size_follows_caching_batch_size(tmp_path):
    model = Model(cache_latents=False)
    batches(model, dataset_config(make_images(tmp_path / 'images')), caching_batch_size=2)
    assert model.vae_calls == [2, 1, 2, 1] or sorted(model.vae_calls) == [1, 1, 2, 2]
    model = Model(cache_latents=False)
    batches(model, dataset_config(make_images(tmp_path / 'images2')), caching_batch_size=1)
    assert model.vae_calls == [1] * 6


def test_a_model_that_reads_its_media_itself_or_caches_is_left_alone():
    assert not encodes_vae_in_loader(Model())
    assert encodes_vae_in_loader(Model(cache_latents=False))
    iris = Model(cache_latents=False)
    iris.load_media_on_the_fly = True
    assert not encodes_vae_in_loader(iris)
    with pytest.raises(ValueError, match='cache_latents in \\[model\\] must be true or false'):
        cache_latents_setting({'cache_latents': 'no'})
    assert cache_latents_setting({}) is True


def test_a_control_image_is_encoded_with_the_image_as_cached(tmp_path):
    images = make_images(tmp_path / 'images', 4)
    control = make_controls(tmp_path / 'control', 4, 1)
    config = dataset_config(images, control_path=str(control))
    on_the_fly, _ = batches(Model(cache_latents=False, control=True), config)
    cached, _ = batches(Model(control=True), config)
    assert 'control_latents' in on_the_fly[0]
    for a, b in zip(cached, on_the_fly):
        assert_same(a, b)


def test_references_the_model_sizes_itself_stay_a_list_per_sample(tmp_path):
    images = make_images(tmp_path / 'images', 3)
    control = make_controls(tmp_path / 'control', 3, 1)
    extra = make_controls(tmp_path / 'control2', 3, 2)
    config = dataset_config(images, control_path=str(control), control_path_2=str(extra))
    kwargs = dict(control=True, own_size=True)

    def extras_model(cache_latents):
        model = Model(cache_latents=cache_latents, **kwargs)
        model.max_control_images = 2
        return model

    on_the_fly, _ = batches(extras_model(False), config)
    cached, _ = batches(extras_model(True), config)
    for a, b in zip(cached, on_the_fly):
        assert_same(a, b)
    assert all(len(sample) == 2 for sample in on_the_fly[0]['control_latents'])


def test_audio_reaches_a_vae_function_that_takes_it():
    model = Model(cache_latents=False, audio=True)
    encoder = VaeOnTheFly(model)
    pixels = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    batch = encoder({PIXELS_KEY: pixels, AUDIO_KEY: [torch.ones(1, 2, 3), None], 'caption': ['a', 'b']})
    assert batch['audio_latents'][0].item() == 6 and batch['audio_latents'][1] is None
    # a batch whose clips all have the same length arrives stacked
    stacked = encoder({PIXELS_KEY: pixels, AUDIO_KEY: torch.ones(2, 1, 2, 3), 'caption': ['a', 'b']})
    assert [a.item() for a in stacked['audio_latents']] == [6, 6]


def test_the_vae_runs_without_autocast_or_the_replaced_attention(monkeypatch):
    from utils import attention, fp8_training
    seen = []
    model = Model(cache_latents=False)
    inner = model.get_call_vae_fn(model.vae)

    def fn(tensor):
        seen.append((torch.is_grad_enabled(), attention._bypass, fp8_training._disabled))
        return inner(tensor)

    model.get_loader_vae_fn = lambda vae: fn
    VaeOnTheFly(model)({PIXELS_KEY: torch.zeros(1, 3, 4, 4, dtype=torch.uint8), 'caption': ['a']})
    assert seen == [(False, 1, 1)]


def test_the_vae_dtype_the_user_set_is_the_dtype_it_runs_in(capsys):
    """vae_dtype = float16 encodes in float16: nothing is raised to float32, and latent_cache_dtype, which
    rounds latents for a cache, is ignored (said so)."""
    seen = []

    class Fake:
        vae_latent_keys = ('latents',)
        vae_dtypes = vae_dtype_lib.LatentDtypes({'vae_dtype': 'float16', 'latent_cache_dtype': 'bfloat16'})
        model_config = {'cache_latents': False}

        def get_call_vae_fn(self, vae):
            def fn(tensor):
                seen.append(tensor.dtype)
                return {'latents': torch.ones(len(tensor), 1, 2, 2, dtype=torch.float16)}
            return fn

        def fallback_call_vae_fn(self, dtype):
            raise AssertionError('finite latents need no second pass')

    fn = CommonPipeline.get_loader_vae_fn(Fake(), None)
    assert fn(torch.zeros(1, 3, 2, 2))['latents'].dtype == torch.float16
    assert 'latent_cache_dtype in [model] is ignored' in capsys.readouterr().out
    # [preview] encodes with it too, in a run that does cache its latents.
    utils.common._warned.clear()
    Fake.model_config = {}
    CommonPipeline.get_loader_vae_fn(Fake(), None)
    assert 'ignored' not in capsys.readouterr().out
    cache_fn = CommonPipeline.get_cached_vae_fn(types.SimpleNamespace(
        get_call_vae_fn=Fake().get_call_vae_fn, vae_dtypes=Fake.vae_dtypes, vae_latent_keys=('latents',),
        fallback_call_vae_fn=None), None)
    assert cache_fn(torch.zeros(1, 3, 2, 2))['latents'].dtype == torch.bfloat16


def test_the_vae_dtype_fallback_still_guards_the_batches():
    class Fake:
        vae_latent_keys = ('latents',)
        vae_dtypes = vae_dtype_lib.LatentDtypes({'vae_dtype': 'float16'})

        def get_call_vae_fn(self, vae):
            return lambda tensor: {'latents': torch.full((len(tensor), 1), float('inf'), dtype=torch.float16)}

        def fallback_call_vae_fn(self, dtype):
            return lambda tensor: {'latents': torch.ones(len(tensor), 1, dtype=dtype)}

    result = CommonPipeline.get_loader_vae_fn(Fake(), None)(torch.zeros(2, 3, 2, 2))
    # the batch with an image encoded again comes back in float32: float16 would overflow it again
    assert torch.isfinite(result['latents']).all() and result['latents'].dtype == torch.float32


def test_vae_dtype_is_untouched_without_the_setting():
    class Fake:
        vae_latent_keys = ('latents',)
        vae_dtypes = vae_dtype_lib.LatentDtypes({})

        def get_call_vae_fn(self, vae):
            return lambda tensor: {'latents': tensor}

    assert CommonPipeline.get_loader_vae_fn(Fake(), None)(torch.zeros(1, 3, 2, 2))['latents'].dtype == torch.float32


def test_use_cached_latents_only_is_ignored_with_a_warning(tmp_path, capsys):
    images = make_images(tmp_path / 'images')
    ds = dataset_util.Dataset(dataset_config(images, use_cached_latents_only=True), Model(cache_latents=False))
    assert not ds.directory_datasets[0].use_cached_latents_only
    assert 'use_cached_latents_only is ignored' in capsys.readouterr().out


def test_the_dataset_manager_keeps_the_vae_it_does_not_cache_for(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_util.dist, 'barrier', lambda *a, **k: None)
    monkeypatch.setattr(dataset_util, 'all_ok', lambda error: None)
    monkeypatch.setattr(dataset_util, 'agree_on_kept', lambda masks: masks)
    monkeypatch.setattr(dataset_util.mm, 'unload_all_models', lambda: None)
    monkeypatch.setattr(dataset_util, '_node_layout', lambda: (0, 1, True))
    monkeypatch.setattr(dataset_util.DatasetManager, '_cache_on_rank_0s_node', lambda self, stage: None)
    images = make_images(tmp_path / 'images')
    model = Model(cache_latents=False)
    ds = dataset_util.Dataset(dataset_config(images), model)
    ds.cache_metadata()
    manager = dataset_util.DatasetManager(model)
    manager.register(ds)
    assert manager.vae_in_loader
    manager.cache()
    assert model.vae.weight.device.type == 'cpu'
    cached = Model()
    cached_manager = dataset_util.DatasetManager(cached)
    cached_ds = dataset_util.Dataset(dataset_config(images), cached)
    cached_ds.cache_metadata()
    cached_manager.register(cached_ds)
    assert not cached_manager.vae_in_loader
    cached_manager.cache()
    assert cached.vae.weight.device.type == 'meta'


def test_the_loader_encodes_each_batch_before_prepare_inputs():
    seen = []

    class Prepared:
        def prepare_inputs(self, batch, timestep_quantile=None):
            seen.append(dict(batch))
            return (batch['latents'],), (torch.zeros(len(batch['caption'])), None)

    batch = {PIXELS_KEY: torch.zeros(2, 3, 4, 4, dtype=torch.uint8), 'caption': ['ab', 'cd'], 'mask': None}
    engine = types.SimpleNamespace(is_pipe_parallel=False)
    loader = dataset_util.PipelineDataLoader([batch], engine, 1, Prepared(), num_dataloader_workers=0,
                                             vae_encoding=VaeOnTheFly(Model(cache_latents=False)))
    next(iter(loader))
    assert seen[0]['latents'].shape == (2, 1, 4, 4) and PIXELS_KEY not in seen[0]


def augmented(tmp_path, epoch, **directory):
    images = make_images(tmp_path / 'images', 4)
    model = Model(cache_latents=False)
    ds = dataset_util.Dataset(dataset_config(images, **directory), model)
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 4}, 1, {None: 4})
    ds.set_epoch(epoch)
    return ds[0]


def test_random_flip_and_crop_follow_the_epoch_and_repeat_for_the_same_one(tmp_path):
    plain = augmented(tmp_path, 1)
    same = [augmented(tmp_path, 1, random_crop=True, random_flip=True) for _ in range(2)]
    assert torch.equal(same[0][PIXELS_KEY], same[1][PIXELS_KEY])
    assert not torch.equal(same[0][PIXELS_KEY], plain[PIXELS_KEY])
    seen = {augmented(tmp_path, epoch, random_crop=True, random_flip=True)[PIXELS_KEY].numpy().tobytes()
            for epoch in range(1, 7)}
    assert len(seen) > 2


def test_random_flip_is_the_mirror_image_of_each_sample_and_flips_the_mask_too(tmp_path):
    plain = augmented(tmp_path, 1)[PIXELS_KEY]
    flips = set()
    for epoch in range(1, 20):
        batch = augmented(tmp_path, epoch, random_flip=True)[PIXELS_KEY]
        for sample, original in zip(batch, plain):
            assert torch.equal(sample, original) or torch.equal(sample, original.flip(-1))
            flips.add(torch.equal(sample, original))
    assert flips == {True, False}


def test_an_image_with_a_json_caption_is_never_flipped_or_cropped(tmp_path, capsys):
    images = make_images(tmp_path / 'images', 4)
    boxes = '{"summary": {"caption": "a cat"}, "items": [{"bbox": [0, 0, 10, 10]}], "color_palette": ["#ff0000"]}'
    (images / '0.txt').write_text(boxes)
    (images / '1.txt').write_text(boxes.replace('cat', 'dog'))
    seen = {}
    for epoch in range(1, 15):
        ds = dataset_util.Dataset(dataset_config(images, random_crop=True, random_flip=True), Model(cache_latents=False))
        ds.cache_metadata()
        ds.cache_latents(None)
        ds.post_init(0, 1, {None: 4}, 1, {None: 4})
        ds.set_epoch(epoch)
        batch = ds[0]
        for caption, pixels in zip(batch['caption'], batch[PIXELS_KEY]):
            seen.setdefault(caption, []).append(pixels)
    for caption, versions in seen.items():
        same = all(torch.equal(v, versions[0]) for v in versions)
        assert same is caption.startswith('{'), caption
    assert sum(c.startswith('{') for c in seen) == 2
    assert 'not applied to an image that has a JSON caption' in capsys.readouterr().out


def test_a_mask_is_flipped_with_its_image(tmp_path):
    images = make_images(tmp_path / 'images', 2)
    masks = tmp_path / 'masks'
    masks.mkdir()
    for i in range(2):
        mask = np.zeros((32, 48, 3), dtype=np.uint8)
        mask[:, 8:20] = 255
        Image.fromarray(mask).save(masks / f'{i}.png')
    flipped = set()
    for epoch in range(1, 12):
        ds = dataset_util.Dataset(dataset_config(images, mask_path=str(masks), random_flip=True), Model(cache_latents=False))
        ds.cache_metadata()
        ds.cache_latents(None)
        ds.post_init(0, 1, {None: 2}, 1, {None: 2})
        ds.set_epoch(epoch)
        batch = ds[0]
        for mask in batch['mask']:
            left = bool(mask[:, :4].float().mean() > 0.5)
            right = bool(mask[:, -4:].float().mean() > 0.5)
            assert left != right
            flipped.add(right)
    assert flipped == {True, False}


def test_random_crop_moves_the_crop_window_and_leaves_the_middle_otherwise(tmp_path):
    plain = augmented(tmp_path, 1)
    crops = [augmented(tmp_path, epoch, random_crop=True)[PIXELS_KEY] for epoch in range(1, 8)]
    assert any(not torch.equal(c, plain[PIXELS_KEY]) for c in crops)
    assert torch.equal(augmented(tmp_path, 3)[PIXELS_KEY], plain[PIXELS_KEY])


def test_an_image_drawn_twice_in_an_epoch_is_cropped_differently(tmp_path):
    images = make_images(tmp_path / 'images', 1)
    ds = dataset_util.Dataset(dataset_config(images, random_crop=True, random_flip=True, num_repeats=6),
                              Model(cache_latents=False))
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 1}, 1, {None: 1})
    bucket = ds.buckets[0].datasets[0]
    assert len(bucket) == 6
    seen = {bucket[k][PIXELS_KEY].numpy().tobytes() for k in range(6)}
    assert len(seen) > 2


def test_an_eval_dataset_is_never_augmented(tmp_path):
    images = make_images(tmp_path / 'images', 4)
    ds = dataset_util.Dataset(dataset_config(images, random_crop=True, random_flip=True),
                              Model(cache_latents=False), augment=False)
    assert ds.directory_datasets[0].pixel_augment == {}
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 4}, 1, {None: 4})
    assert ds.is_batch_fill_static()


def test_the_dataloader_is_rebuilt_per_epoch_only_when_the_images_change(tmp_path):
    images = make_images(tmp_path / 'images', 4)
    for augment, expected in ((True, False), (False, True)):
        ds = dataset_util.Dataset(dataset_config(images, random_flip=augment), Model(cache_latents=False))
        ds.cache_metadata()
        ds.cache_latents(None)
        ds.post_init(0, 1, {None: 4}, 1, {None: 4})
        assert ds.is_batch_fill_static() is expected


def test_the_augmentation_keys_are_ignored_where_they_cannot_apply(tmp_path, capsys):
    images = make_images(tmp_path / 'images')
    ds = dataset_util.Dataset(dataset_config(images, random_crop=True), Model())
    assert ds.directory_datasets[0].pixel_augment == {}
    assert 'random_crop ignored' in capsys.readouterr().out
    layout = dataset_util.Dataset(dataset_config(images, random_flip=True), Model(cache_latents=False))
    assert layout.directory_datasets[0].pixel_augment == {'random_flip': True}

    class NoCentering(PreprocessMediaFile):
        def __call__(self, spec, mask_filepath, size_bucket=None):
            return super().__call__(spec, mask_filepath, size_bucket)

    model = Model(cache_latents=False)
    fn = NoCentering({})
    model.get_preprocess_media_file_fn = lambda: fn
    ds = dataset_util.Dataset(dataset_config(images, random_crop=True, random_flip=True), model)
    assert ds.directory_datasets[0].pixel_augment == {'random_flip': True}
    assert 'random_crop ignored' in capsys.readouterr().out
    with pytest.raises(ValueError, match='random_flip must be true or false'):
        dataset_util.Dataset(dataset_config(images, random_flip='yes'), Model(cache_latents=False))


def test_iris_ignores_cache_pixels_with_cache_latents_false(capsys):
    source = (REPO / 'models' / 'iris.py').read_text()
    assert 'cache_latents_setting(self.model_config)' in source and 'cache_pixels in [model] is ignored' in source


def test_free_vae_and_te_can_keep_the_vae():
    from models.base import ComfyPipeline
    for keep in (False, True):
        model = types.SimpleNamespace(vae='vae', text_encoders=['te'])
        ComfyPipeline.free_vae_and_te(model, keep_vae=keep)
        assert hasattr(model, 'vae') is keep and not hasattr(model, 'text_encoders')


def test_train_py_hands_the_vae_encoding_to_every_loader_and_keeps_the_vae():
    source = (REPO / 'train.py').read_text()
    assert 'vae_encoding = (VaeOnTheFly(model, caching_batch_size=caching_batch_size)' in source
    assert 'model.free_vae_and_te(keep_vae=vae_encoding is not None)' in source
    # The training loader, of an ordinary and of an [rl] run, and those of the eval datasets.
    assert "'vae_encoding': vae_encoding}" in source and source.count('**dataloader_kwargs') == 2
    # The second is of tools/loop_measure.py, which encodes its probes with it.
    assert source.count('vae_encoding=vae_encoding') == 2 and 'text_encoding=text_encoding, vae_encoding=vae_encoding)' in source
    assert 'augment=False' in source


class StageModel(Model):
    pass


def _relay_worker(rank, world, init_file, out_dir):
    import json
    import os
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=world, verbose=False)
    grid = types.SimpleNamespace(stage_to_global=lambda stage: stage, pp_group=list(range(world)))
    engine = types.SimpleNamespace(is_pipe_parallel=True, grid=grid, num_stages=world,
                                   is_first_stage=lambda: rank == 0, is_last_stage=lambda: rank == world - 1)
    model = Model(cache_latents=False)

    class Prepared:
        def prepare_inputs(self, batch, timestep_quantile=None):
            result['features'].append(batch['latents'].float().tolist())
            return (batch['latents'],), (torch.full((len(batch['caption']),), float(rank)), batch['mask'])

    def pictures():
        return [{PIXELS_KEY: torch.full((2, 3, 4, 4), 10 * (k + 1), dtype=torch.uint8), 'caption': ['a', 'b'],
                 'mask': torch.full((2, 4, 4), 0.5 + k) if rank == 0 else None} for k in range(2)]
    batches_ = pictures()
    encoder = VaeOnTheFly(model)
    loader = dataset_util.PipelineDataLoader(batches_, engine, 1, Prepared(), num_dataloader_workers=0,
                                             vae_encoding=encoder)
    result = {'calls': 0, 'features': [], 'targets': [], 'masks': [], 'rows': []}
    if rank == 0 or rank == world - 1:
        for _ in batches_:
            _, label = next(loader)
            result['targets'].append(label[0].tolist())
            result['masks'].append(label[1].tolist())
        # [rl] and [turbo] take the rows themselves on both stages.
        for batch in pictures():
            row = encoder(batch)
            result['rows'].append([row['latents'].float().tolist(), row['mask'].tolist()])
    result['calls'] = len(model.vae_calls)
    result['weights_left'] = model.vae.weight.numel()
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(result, f)


@pytest.mark.parametrize('world', [2, 3], ids=['first-last', 'first-middle-last'])
def test_with_pipeline_stages_only_the_first_stage_encodes_and_the_last_receives_its_latents(world, tmp_path):
    import json
    torch.multiprocessing.spawn(_relay_worker, args=(world, str(tmp_path / 'init'), str(tmp_path)), nprocs=world)
    results = [json.loads((tmp_path / f'{r}.json').read_text()) for r in range(world)]
    first, last = results[0], results[-1]
    assert first['calls'] == 8 and first['weights_left'] == 4
    # The last stage prepares nothing of a training batch, and keeps no VAE.
    assert last['calls'] == 0 and last['weights_left'] == 0
    assert last['features'] == [] and len(first['features']) == 2
    assert last['rows'] == first['rows'] and [row[0] for row in first['rows']] == first['features']
    assert first['targets'] == [[0.0, 0.0]] * 2 and last['targets'] == first['targets']
    # The loss is on the last stage, whose own samples were not read: the masks come along.
    assert first['masks'][1][0][0] == [1.5] * 4 and last['masks'] == first['masks']
    for middle in results[1:-1]:
        assert middle['calls'] == 0 and middle['weights_left'] == 0


def _stage(stage, stages):
    grid = types.SimpleNamespace(stage_to_global=lambda s: s)
    return types.SimpleNamespace(is_pipe_parallel=stages > 1, grid=grid, num_stages=stages,
                                 is_first_stage=lambda: stage == 0, is_last_stage=lambda: stage == stages - 1)


def test_without_pipeline_parallelism_the_process_encodes_for_itself():
    encoder = VaeOnTheFly(Model(cache_latents=False))
    encoder.bind(_stage(0, 1))
    assert encoder.relay is None and encoder.vae is not None


@pytest.mark.parametrize('stage', [1, 2])
def test_a_stage_that_does_not_encode_empties_the_vae_it_was_built_with(stage):
    model = Model(cache_latents=False)
    encoder = VaeOnTheFly(model)
    encoder.bind(_stage(stage, 3))
    assert model.vae.weight.numel() == 0 and encoder.call_fn is None


@pytest.mark.parametrize('backend, cuda, device', [('nccl', True, 'cuda'), ('nccl', False, None),
                                                   ('gloo', True, None), ('gloo', False, None)])
def test_objects_travel_through_the_gpu_only_under_nccl(monkeypatch, backend, cuda, device):
    monkeypatch.setattr(vae_on_the_fly.torch_dist, 'get_backend', lambda *a, **k: backend)
    monkeypatch.setattr(vae_on_the_fly.torch.cuda, 'is_available', lambda: cuda)
    monkeypatch.setattr(vae_on_the_fly.torch.cuda, 'current_device', lambda: 0)
    found = VaeOnTheFly._object_device()
    assert (found.type if found is not None else None) == device


def test_random_flip_is_ignored_for_a_directory_with_control_images(tmp_path, capsys):
    """The text encoder reads the control image from its file, unflipped."""
    images = make_images(tmp_path / 'images', 4)
    control = make_controls(tmp_path / 'control', 4, 1)
    ds = dataset_util.Dataset(dataset_config(images, control_path=str(control), random_flip=True, random_crop=True),
                              Model(cache_latents=False, control=True))
    assert ds.directory_datasets[0].pixel_augment == {'random_crop': True}
    assert 'random_flip ignored: this directory has control images' in capsys.readouterr().out


def test_an_eval_dataset_that_sets_the_keys_says_they_are_ignored(tmp_path, capsys):
    images = make_images(tmp_path / 'images', 4)
    dataset_util.Dataset(dataset_config(images, random_flip=True), Model(cache_latents=False), augment=False)
    assert 'an eval dataset' in capsys.readouterr().out


def test_a_model_that_encodes_in_the_workers_says_why_the_keys_are_ignored(tmp_path, capsys):
    images = make_images(tmp_path / 'images', 4)
    model = Model(cache_latents=False)
    model.load_media_on_the_fly = True
    model.get_call_vae_fn = lambda vae: (lambda tensor: {'latents': tensor})
    dataset_util.Dataset(dataset_config(images, random_flip=True), model)
    assert 'encodes its images in the data loader workers' in capsys.readouterr().out


def test_resuming_with_reset_dataloader_starts_the_given_epoch_with_its_crops(tmp_path):
    images = make_images(tmp_path / 'images', 4)
    ds = dataset_util.Dataset(dataset_config(images, random_flip=True, random_crop=True), Model(cache_latents=False))
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 4}, 1, {None: 4})
    engine = types.SimpleNamespace(is_pipe_parallel=False)
    loader = dataset_util.PipelineDataLoader(ds, engine, 1, types.SimpleNamespace(), num_dataloader_workers=0)
    loader.resume_epoch_only(5)
    assert loader.epoch == 5 and ds.buckets[0].datasets[0].latent_dataset.epoch == 5


def test_the_stage_that_receives_its_latents_does_not_decode_the_images(tmp_path):
    images = make_images(tmp_path / 'images', 4)
    model = Model(cache_latents=False)
    ds = dataset_util.Dataset(dataset_config(images), model)
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 4}, 1, {None: 4})
    sample = ds.buckets[0].datasets[0]
    calls = []
    loader_fn = sample.latent_dataset.media_loader
    sample.latent_dataset.media_loader = lambda *args: calls.append(args) or loader_fn(*args)
    ds.set_pixels_needed(False)
    batch = ds[0]
    assert not calls and batch[PIXELS_KEY].shape == (4, 1) and batch['caption'][0].startswith('caption')
    ds.set_pixels_needed(True)
    assert ds[0][PIXELS_KEY].shape[1:] == (3, 32, 32) and len(calls) == 4


def test_the_receiving_stage_asks_its_loader_for_captions_only():
    seen = []

    class Data(list):
        def set_pixels_needed(self, needed):
            seen.append(needed)

    encoder = VaeOnTheFly(Model(cache_latents=False))
    encoder.bind = lambda engine: setattr(encoder, 'relay', ('recv', 0))
    engine = types.SimpleNamespace(is_pipe_parallel=False)
    dataset_util.PipelineDataLoader(Data([{PIXELS_KEY: None}]), engine, 1, types.SimpleNamespace(),
                                    num_dataloader_workers=0, vae_encoding=encoder)
    assert seen == [False]


def _error_worker(rank, world, init_file, out_dir):
    import json
    import os
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=world, verbose=False)
    grid = types.SimpleNamespace(stage_to_global=lambda stage: stage, pp_group=list(range(world)))
    engine = types.SimpleNamespace(is_pipe_parallel=True, grid=grid, num_stages=world,
                                   is_first_stage=lambda: rank == 0, is_last_stage=lambda: rank == world - 1)
    model = Model(cache_latents=False)

    def broken(vae):
        def fn(tensor):
            raise RuntimeError('out of memory')
        return fn

    model.get_loader_vae_fn = broken
    encoder = VaeOnTheFly(model)
    encoder.bind(engine)
    message = None
    try:
        encoder({PIXELS_KEY: torch.zeros(1, 3, 4, 4, dtype=torch.uint8), 'caption': ['a']})
    except RuntimeError as e:
        message = str(e)
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(message, f)


def test_a_vae_that_fails_on_the_first_stage_fails_the_last_stage_at_once(tmp_path):
    import json
    torch.multiprocessing.spawn(_error_worker, args=(2, str(tmp_path / 'init'), str(tmp_path)), nprocs=2)
    first, last = (json.loads((tmp_path / f'{r}.json').read_text()) for r in range(2))
    assert first == 'out of memory'
    assert 'first pipeline stage could not encode' in last and 'out of memory' in last


def test_latents_are_not_rounded_to_vae_dtype_when_nothing_is_stored():
    """A ComfyUI VAE returns float32 whatever vae_dtype is: with no cache to store into, it stays float32."""
    class Fake:
        vae_latent_keys = ('latents',)
        vae_dtypes = vae_dtype_lib.LatentDtypes({'vae_dtype': 'float16'})

        def get_call_vae_fn(self, vae):
            return lambda tensor: {'latents': torch.full((len(tensor), 1), 1.0001)}

        def fallback_call_vae_fn(self, dtype):
            raise AssertionError('finite latents need no second pass')

    assert CommonPipeline.get_loader_vae_fn(Fake(), None)(torch.zeros(1, 3, 2, 2))['latents'].dtype == torch.float32
    cached = CommonPipeline.get_cached_vae_fn(types.SimpleNamespace(
        get_call_vae_fn=Fake().get_call_vae_fn, vae_dtypes=Fake.vae_dtypes, vae_latent_keys=('latents',),
        fallback_call_vae_fn=None), None)
    assert cached(torch.zeros(1, 3, 2, 2))['latents'].dtype == torch.float16


def test_a_model_without_the_attribute_does_not_recurse_through_wans_getattr():
    from models.base import CommonPipeline as Common
    assert Common.load_media_on_the_fly is False
    source = (REPO / 'models' / 'wan' / 'wan.py').read_text()
    assert "self.__dict__.get('diffusers_pipeline')" in source


def test_a_row_of_a_result_that_stays_a_list_does_not_keep_its_batch_alive():
    big = torch.zeros(3, 8)
    model = Model(cache_latents=False)
    inner = model.get_call_vae_fn(model.vae)
    model.get_loader_vae_fn = lambda vae: (lambda tensor: {**inner(tensor), 'extra': [big[i, :i + 1] for i in range(3)]})
    batch = VaeOnTheFly(model, caching_batch_size=3)({PIXELS_KEY: torch.zeros(3, 3, 4, 4, dtype=torch.uint8),
                                                      'caption': ['a', 'b', 'c']})
    assert [row.untyped_storage().nbytes() for row in batch['extra']] == [4, 8, 12]


def test_resuming_with_reset_dataloader_rebuilds_the_workers_for_the_epoch(tmp_path):
    images = make_images(tmp_path / 'images', 4)
    ds = dataset_util.Dataset(dataset_config(images, random_flip=True, random_crop=True), Model(cache_latents=False))
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: 4}, 1, {None: 4})
    engine = types.SimpleNamespace(is_pipe_parallel=False)
    loader = dataset_util.PipelineDataLoader(ds, engine, 1, types.SimpleNamespace(), num_dataloader_workers=1)
    before = loader.dataloader
    loader.resume_epoch_only(5)
    assert loader.dataloader is not before
    from_workers = next(iter(loader.dataloader))[0][PIXELS_KEY]
    ds.set_epoch(5)
    assert torch.equal(from_workers, ds[0][PIXELS_KEY])
    ds.set_epoch(1)
    assert not torch.equal(from_workers, ds[0][PIXELS_KEY])


class OptionalReferences(Model):
    max_control_images = 3
    optional_control_images = True

    def __init__(self, cache_latents, **model_config):
        super().__init__(cache_latents=cache_latents, control=True, own_size=True, **model_config)

    def get_call_vae_fn(self, vae):
        def fn(tensor, controls):
            result = {'latents': tensor.mean(dim=1, keepdim=True).to(torch.float16)}
            for n in range(len(controls[0])):
                key = 'control_latents' if n == 0 else f'control_latents_{n + 1}'
                result[key] = [None if sample[n] is None else sample[n].mean(dim=0, keepdim=True).to(torch.float16)
                               for sample in controls]
            return result
        return fn


@pytest.mark.parametrize('latent_cache_dtype', [None, 'float8_e4m3fn', 'int8_rot'])
def test_images_without_some_references_encode_the_same_cached_and_on_the_fly(tmp_path, latent_cache_dtype):
    images = make_images(tmp_path / 'images', 4)
    first = make_controls(tmp_path / 'control', 4, 1)
    second = make_controls(tmp_path / 'control2', 4, 2)
    third = make_controls(tmp_path / 'control3', 4, 3)
    for name in ('1', '3'):
        (second / f'{name}.png').unlink()
    (third / '2.png').unlink()
    config = dataset_config(images, control_path=str(first), control_path_2=str(second), control_path_3=str(third),
                            allow_missing_controls=True)
    extra = {} if latent_cache_dtype is None else {'latent_cache_dtype': latent_cache_dtype}
    cached, _ = batches(OptionalReferences(True, **extra), config)
    on_the_fly, _ = batches(OptionalReferences(False), config)
    assert len(cached) == len(on_the_fly)
    for a, b in zip(cached, on_the_fly):
        names = [Path(spec[1]).name for spec in a['image_spec']]
        assert names == [Path(spec[1]).name for spec in b['image_spec']]
        for key, absent in (('control_latents_2', {'1.png', '3.png'}), ('control_latents_3', {'2.png'})):
            assert [x is None for x in a[key]] == [x is None for x in b[key]] == [n in absent for n in names], key
            for x, y in zip(a[key], b[key]):
                if x is not None:
                    assert x.shape == y.shape
                    if latent_cache_dtype is None:
                        assert torch.equal(x, y)
                    else:
                        assert torch.allclose(x.float(), y.float(), atol=0.1)
