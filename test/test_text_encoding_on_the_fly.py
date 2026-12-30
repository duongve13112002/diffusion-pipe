"""cache_text_embeddings = false on a model without its own on-the-fly text encoding: the captions
of each batch are encoded with the model's text encoder functions in the training process
(utils/text_encoding.py), and the batch holds what the text embedding cache would have."""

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

import utils.dataset as dataset_util  # noqa: E402
from utils import text_encoding  # noqa: E402
from utils.text_encoding import CONTROL_FILE_KEY, IS_VIDEO_KEY, TextEncodingOnTheFly, encodes_text_in_loader  # noqa: E402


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
        Manager=lambda: types.SimpleNamespace(Queue=queue.Queue), Pool=LocalPool, Pipe=multiprocessing.Pipe,
        TimeoutError=multiprocessing.TimeoutError))
    monkeypatch.setattr(dataset_util, 'is_main_process', lambda: True)


def encode_text(captions, is_video, number):
    """Character codes padded to the longest caption of the group, as a real encoder pads."""
    longest = max(len(c) for c in captions)
    embeddings = torch.zeros(len(captions), longest, 2, dtype=torch.bfloat16)
    for i, caption in enumerate(captions):
        embeddings[i, :len(caption), 0] = torch.tensor([float(ord(ch)) for ch in caption])
        embeddings[i, :, 1] = number + 10 * float(is_video[i])
    return {f'emb{number}': embeddings, f'len{number}': torch.tensor([len(c) for c in captions])}


class Model:
    name = 'fake'
    framerate = None
    pixels_round_to_multiple = 16
    encodes_text_on_the_fly = False

    def __init__(self, cache_text_embeddings=True, control=False):
        self.config = {'model': {'cache_text_embeddings': cache_text_embeddings}}
        self.vae = types.SimpleNamespace(load_model_if_needed=lambda: None)
        self.text_encoders = [types.SimpleNamespace(load_model_if_needed=lambda: None, number=n) for n in (1, 2)]
        self.control = control
        self.calls = []

    def model_specific_dataset_config_validation(self, dataset_config):
        pass

    def vae_cache_key(self):
        return ''

    def vae_identity_required(self):
        return False

    def get_cached_vae_fn(self, vae):
        return self.get_call_vae_fn(vae)

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return self.text_encoders

    def get_preprocess_media_file_fn(self):
        from models.base import PreprocessMediaFile
        return PreprocessMediaFile({})

    def get_call_vae_fn(self, vae):
        if self.control:
            return lambda tensor, control: {'latents': tensor.mean(dim=1, keepdim=True),
                                            'control_latents': control.mean(dim=1, keepdim=True)}
        return lambda tensor: {'latents': tensor.mean(dim=1, keepdim=True)}

    def get_call_text_encoder_fn(self, text_encoder):
        number = text_encoder.number
        if self.control and number == 2:
            def fn(captions, is_video, control_file):
                control_file = [None] * len(captions) if control_file is None else control_file
                self.calls.append((number, list(captions), list(control_file)))
                result = encode_text(captions, is_video, number)
                result['control_name'] = [None if f is None else Path(f).name for f in control_file]
                return result
            return fn

        def fn(captions, is_video):
            self.calls.append((number, list(captions)))
            return encode_text(captions, is_video, number)
        return fn


def make_images(path, captions):
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i, caption in enumerate(captions):
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path / f'{i}.png')
        (path / f'{i}.txt').write_text(caption)
    return path


CAPTIONS = ['a', 'a red bus', 'two dogs', 'the quick brown fox jumps', 'x y', 'sunset over water']


def dataset_config(path, **directory):
    return {'resolutions': [32], 'enable_ar_bucket': False,
            'directory': [{'path': str(path), 'num_repeats': 1, 'size_buckets': [[32, 32, 1]], **directory}]}


def run_caching(model, ds, config):
    """DatasetManager.cache without its processes: _cache_fn runs in a thread and the main thread
    answers its tasks, as tests/test_iris.py does."""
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
    for i in range(1, len(manager.text_encoders) + 1):
        ds.cache_text_embeddings(None, i)
    return manager


def batches(model, config, text_encoder_batch_size=1):
    ds = dataset_util.Dataset(config, model)
    manager = run_caching(model, ds, config)
    ds.post_init(0, 1, {None: 3}, 1, {None: 3})
    encoder = TextEncodingOnTheFly(model, text_encoder_batch_size) if encodes_text_in_loader(model) else None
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
        elif isinstance(a[key], list) and a[key] and torch.is_tensor(a[key][0]):
            assert len(a[key]) == len(b[key]), key
            for x, y in zip(a[key], b[key]):
                assert x.dtype == y.dtype and torch.equal(x, y), key
        else:
            assert a[key] == b[key], key


@pytest.mark.parametrize('reuse_metadata_cache', [True, False])
def test_a_batch_encoded_on_the_fly_is_the_cached_batch(tmp_path, reuse_metadata_cache):
    images = make_images(tmp_path / 'images', CAPTIONS)
    model = Model(cache_text_embeddings=False)
    on_the_fly, manager = batches(model, dataset_config(images, reuse_metadata_cache=reuse_metadata_cache))
    # Nothing cached for the text encoders: they encode the batches.
    assert manager.text_encoders == []
    assert not list(images.glob('cache/**/text_embeddings_*'))
    # The same directory, so the same metadata and order.
    cached, _ = batches(Model(), dataset_config(images, reuse_metadata_cache=reuse_metadata_cache))
    assert list(images.glob('cache/**/text_embeddings_*'))
    assert len(cached) == len(on_the_fly) == 2
    for a, b in zip(cached, on_the_fly):
        assert_same(a, b)
    # Captions of different lengths: rows of different shapes stay a list, as cached.
    assert isinstance(on_the_fly[0]['emb1'], list)
    # Every caption encoded alone, by each encoder, at text_encoder_batch_size = 1; and the empty
    # caption once per encoder, for model.uncond_dict.
    assert sorted(len(captions) for _, captions in model.calls) == [1] * 14
    assert [captions for _, captions in model.calls].count(['']) == 2


def on_the_fly_batch(captions, is_video=None, files=None):
    return {'caption': list(captions), IS_VIDEO_KEY: is_video or [False] * len(captions),
            CONTROL_FILE_KEY: files or [None] * len(captions)}


@pytest.mark.parametrize('size, groups', [(None, [6]), (4, [2, 4]), (1, [1] * 6)])
def test_the_captions_of_a_step_go_through_an_encoder_together(size, groups):
    model = Model(cache_text_embeddings=False)
    encoder = TextEncodingOnTheFly(model, size)
    encoder(on_the_fly_batch(['first']))
    model.calls.clear()
    batch = encoder(on_the_fly_batch(CAPTIONS))
    for number in (1, 2):
        assert sorted(len(captions) for n, captions in model.calls if n == number) == groups
        for i, caption in enumerate(CAPTIONS):
            assert batch[f'emb{number}'][i][:len(caption), 0].tolist() == [ord(ch) for ch in caption]


def test_a_model_says_how_many_tokens_and_how_long_a_caption_at_least_is():
    for settings, forwards in [({}, 1), ({'text_batch_tokens': 200}, 2), ({'text_encoder_min_tokens': 4096}, 2)]:
        model = Model(cache_text_embeddings=False)
        vars(model).update(settings)
        encoder = TextEncodingOnTheFly(model)
        encoder(on_the_fly_batch(['first']))
        model.calls.clear()
        encoder(on_the_fly_batch(['a', 'b', 'c', 'd']))
        assert len([call for call in model.calls if call[0] == 2]) == forwards


def test_the_autocast_of_the_training_does_not_reach_the_encoders(monkeypatch):
    model = Model(cache_text_embeddings=False)
    seen, encode = [], model.get_call_text_encoder_fn

    def watched(text_encoder):
        run = encode(text_encoder)
        return lambda *args: seen.append(torch.is_autocast_enabled('cuda')) or run(*args)
    monkeypatch.setattr(model, 'get_call_text_encoder_fn', watched)
    encoder = TextEncodingOnTheFly(model)
    torch.set_autocast_enabled('cuda', True)  # torch.autocast itself does nothing without a GPU
    try:
        encoder(on_the_fly_batch(['a']))
        assert torch.is_autocast_enabled('cuda')
    finally:
        torch.set_autocast_enabled('cuda', False)
    assert seen and not any(seen)


def test_equal_captions_are_encoded_once():
    model = Model(cache_text_embeddings=False, control=True)
    encoder = TextEncodingOnTheFly(model)
    encoder(on_the_fly_batch(['first']))
    model.calls.clear()
    batch = encoder(on_the_fly_batch(['ab', 'cd', 'ab', 'ab', 'ab'], [False, False, False, True, False],
                                     ['x.png', 'x.png', 'x.png', 'x.png', 'y.png']))
    # The second is a repeat of the first; a video or another picture makes another row.
    (_, plain), (_, captions, files) = model.calls
    assert sorted(plain) == sorted(captions) == ['ab', 'ab', 'ab', 'cd'] and sorted(files) == ['x.png'] * 3 + ['y.png']
    assert batch['emb1'][:, :, 0].tolist() == [[ord(ch) for ch in c] for c in ['ab', 'cd', 'ab', 'ab', 'ab']]
    assert batch['emb1'][:, 0, 1].tolist() == [1.0, 1.0, 1.0, 11.0, 1.0]
    assert batch['control_name'] == ['x.png'] * 4 + ['y.png']


def test_reference_images_count_as_tokens():
    for tokens, groups in [(100, [4]), (5000, [1] * 4)]:
        model = Model(cache_text_embeddings=False, control=True)
        model.text_encoder_picture_tokens = tokens
        encoder = TextEncodingOnTheFly(model)
        encoder(on_the_fly_batch(['first']))
        model.calls.clear()
        encoder(on_the_fly_batch(['a', 'b', 'c', 'd'], files=['x.png'] * 4))
        assert sorted(len(call[1]) for call in model.calls if call[0] == 2) == groups


def test_a_group_the_gpu_has_no_room_for_is_not_the_pictures_fault(monkeypatch, capsys):
    """The files are not decoded again, the smaller groups stay, and the rows are the same."""
    from utils import broken_media
    monkeypatch.setattr(broken_media, 'find_broken', lambda files: pytest.fail('looked for a broken picture'))
    model = Model(cache_text_embeddings=False, control=True)
    encoder = TextEncodingOnTheFly(model)
    encoder(on_the_fly_batch(['first']))
    fn = encoder.call_fns[1]
    model.calls.clear()

    def small_gpu(captions, is_video, control_file):
        if len(captions) > 2:
            model.calls.append('full')
            raise torch.OutOfMemoryError('CUDA out of memory')
        return fn(captions, is_video, control_file)
    encoder.call_fns[1] = small_gpu
    for step in range(2):
        batch = encoder(on_the_fly_batch(CAPTIONS, files=[f'{i}.png' for i in range(6)]))
        assert [row[:len(c), 0].tolist() for row, c in zip(batch['emb2'], CAPTIONS)] == [[ord(ch) for ch in c] for c in CAPTIONS]
        assert batch['control_name'] == [f'{i}.png' for i in range(6)]
    assert model.calls.count('full') == 2 and capsys.readouterr().out.count('out of GPU memory') == 2


def test_the_training_config_key(capsys):
    text_encoding.check_text_encoder_batch_size({'text_encoder_batch_size': 8})
    for value in (0, 2.0, True, 'all'):
        with pytest.raises(ValueError, match='text_encoder_batch_size must be a whole number of 1 or more'):
            text_encoding.check_text_encoder_batch_size({'text_encoder_batch_size': value})
    model = Model(cache_text_embeddings=False)
    config = {**model.config, 'text_encoder_batch_size': 8}
    assert {groups.max_rows for groups in text_encoding.text_encoding_for(model, config).groups} == {8}
    assert text_encoding.text_encoding_for(Model(cache_text_embeddings=False), model.config).groups[0].max_rows == 32
    assert 'ignored' not in capsys.readouterr().out
    assert text_encoding.text_encoding_for(Model(), Model().config) is None and not capsys.readouterr().out
    assert text_encoding.text_encoding_for(Model(), {**config, **Model().config}) is None
    assert 'text_encoder_batch_size is ignored: the text embeddings are cached' in capsys.readouterr().out
    model.encodes_text_on_the_fly = True
    assert text_encoding.text_encoding_for(model, config) is None
    assert 'text_encoder_batch_size is ignored: this model encodes the captions' in capsys.readouterr().out


def test_rows_of_one_shape_are_stacked_and_copied_out_of_the_group():
    model = Model(cache_text_embeddings=False)
    encoder = TextEncodingOnTheFly(model)
    batch = {'caption': ['ab', 'cd', 'ef'], IS_VIDEO_KEY: [False, True, False], CONTROL_FILE_KEY: [None] * 3}
    batch = encoder(batch)
    assert IS_VIDEO_KEY not in batch and CONTROL_FILE_KEY not in batch
    assert batch['emb1'].shape == (3, 2, 2) and batch['emb1'].dtype == torch.bfloat16
    # is_video reaches the encoder per row.
    assert batch['emb1'][:, 0, 1].tolist() == [1.0, 11.0, 1.0]
    assert torch.equal(batch['len2'], torch.tensor([2, 2, 2]))


def test_a_row_does_not_keep_its_group_alive():
    rows = text_encoding._row_to_cpu(torch.zeros(4, 8)[1])
    assert rows.untyped_storage().nbytes() == 8 * 4


def test_the_control_file_reaches_an_encoder_that_takes_it(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS[:3])
    control = make_images(tmp_path / 'control', ['', '', ''])
    for caption in control.glob('*.txt'):
        caption.unlink()
    model = Model(cache_text_embeddings=False, control=True)
    result, _ = batches(model, dataset_config(images, control_path=str(control)))
    names = [Path(spec[1]).name for spec in result[0]['image_spec']]
    assert result[0]['control_name'] == names
    assert all(len(call) == 2 for call in model.calls if call[0] == 1)


def test_captions_are_augmented_per_sample_when_encoded_on_the_fly(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    on_the_fly = dataset_util.Dataset(dataset_config(images, cache_shuffle_num=2), Model(cache_text_embeddings=False))
    cached = dataset_util.Dataset(dataset_config(images, cache_shuffle_num=2), Model())
    assert on_the_fly.directory_datasets[0].augment_at_runtime
    assert not cached.directory_datasets[0].augment_at_runtime


def test_a_model_that_encodes_its_captions_itself_is_left_alone():
    model = Model(cache_text_embeddings=False)
    model.encodes_text_on_the_fly = True
    assert not encodes_text_in_loader(model)
    assert not encodes_text_in_loader(Model())


def test_the_loader_encodes_each_batch_before_prepare_inputs():
    seen = []

    class Prepared:
        def prepare_inputs(self, batch, timestep_quantile=None):
            seen.append(dict(batch))
            return (batch['emb1'],), (torch.zeros(len(batch['caption'])), None)

    batch = {'caption': ['ab', 'cd'], IS_VIDEO_KEY: [False, False], CONTROL_FILE_KEY: [None, None]}
    engine = types.SimpleNamespace(is_pipe_parallel=False)
    loader = dataset_util.PipelineDataLoader([batch], engine, 1, Prepared(), num_dataloader_workers=0,
                                             text_encoding=TextEncodingOnTheFly(Model(cache_text_embeddings=False)))
    next(iter(loader))
    assert 'emb1' in seen[0] and 'emb2' in seen[0] and IS_VIDEO_KEY not in seen[0]


def test_a_dropped_caption_is_encoded_as_caching_encodes_the_empty_one(tmp_path):
    """Not a video and no control image, as the cached empty caption."""
    images = make_images(tmp_path / 'images', CAPTIONS[:3])
    control = make_images(tmp_path / 'control', ['', '', ''])
    for caption in control.glob('*.txt'):
        caption.unlink()
    model = Model(cache_text_embeddings=False, control=True)
    result, _ = batches(model, dataset_config(images, control_path=str(control), caption_dropout_rate=1.0))
    assert result[0]['caption'] == ['', '', '']
    assert result[0]['control_name'] == [None] * 3


def test_the_empty_captions_embeddings_are_left_on_the_model():
    """Caching leaves them in model.uncond_dict, which MiniMax H3 reads with cfg > 1."""
    model = Model(cache_text_embeddings=False)
    encoder = TextEncodingOnTheFly(model)
    encoder({'caption': ['ab'], IS_VIDEO_KEY: [True], CONTROL_FILE_KEY: [None]})
    expected = {**encode_text([''], [False], 1), **encode_text([''], [False], 2)}
    assert sorted(model.uncond_dict) == sorted(expected)
    for key, value in expected.items():
        assert torch.equal(model.uncond_dict[key], value[0])


class Encoder(torch.nn.Module):
    """A torch text encoder built from its config: in train mode, with dropout."""

    def __init__(self):
        super().__init__()
        self.dropout = torch.nn.Dropout(0.5)

    def to(self, *args, **kwargs):
        return self  # no CUDA here


def test_a_torch_text_encoder_runs_in_eval_mode():
    model = Model(cache_text_embeddings=False)
    model.text_encoders = [Encoder()]
    seen = []
    model.get_call_text_encoder_fn = lambda text_encoder: lambda captions, is_video: (
        seen.append(text_encoder.training) or {'emb': torch.ones(len(captions), 1)})
    TextEncodingOnTheFly(model)({'caption': ['ab'], IS_VIDEO_KEY: [False], CONTROL_FILE_KEY: [None]})
    assert seen and not any(seen)


RELAY_BATCHES = [
    {'caption': ['ab', 'cd'], IS_VIDEO_KEY: [False, True], CONTROL_FILE_KEY: [None, None]},
    {'caption': ['xyz', 'abc'], IS_VIDEO_KEY: [False, False], CONTROL_FILE_KEY: [None, None]},
]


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
    model = Model(cache_text_embeddings=False)

    class Prepared:
        def prepare_inputs(self, batch, timestep_quantile=None):
            result['features'].append([[*batch[key].shape, str(batch[key].dtype)] for key in ('emb1', 'emb2')])
            return (batch['emb1'], batch['emb2']), (torch.full((len(batch['caption']),), float(rank)), None)

    encoder = TextEncodingOnTheFly(model)
    loader = dataset_util.PipelineDataLoader([dict(b) for b in RELAY_BATCHES], engine, 1, Prepared(),
                                             num_dataloader_workers=0, text_encoding=encoder)
    result = {'encoders': len(encoder.text_encoders), 'calls': 0, 'features': [], 'targets': []}
    if rank == 0 or rank == world - 1:
        for _ in RELAY_BATCHES:
            _, label = next(loader)
            result['targets'].append(label[0].tolist())
        # [rl] and [turbo] take the rows themselves on both stages, also after an evaluation has loaded the encoders.
        result['rows'] = []
        for batch in RELAY_BATCHES:
            rows = encoder(dict(batch))
            result['rows'].append([[*rows[key].shape, str(rows[key].dtype)] for key in ('emb1', 'emb2')])
    result['calls'] = len(model.calls)
    result['uncond'] = None if not hasattr(model, 'uncond_dict') else {
        k: v.float().tolist() for k, v in model.uncond_dict.items()}
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(result, f)


@pytest.mark.parametrize('world', [2, 3], ids=['first-last', 'first-middle-last'])
def test_with_pipeline_stages_only_the_first_stage_encodes_and_the_last_receives_its_rows(world, tmp_path):
    import json
    torch.multiprocessing.spawn(_relay_worker, args=(world, str(tmp_path / 'init'), str(tmp_path)), nprocs=world)
    results = [json.loads((tmp_path / f'{r}.json').read_text()) for r in range(world)]
    first, last = results[0], results[-1]
    assert first['encoders'] == 2 and first['calls'] > 0
    # The last stage prepares nothing of a training batch, and keeps no encoder.
    assert last['calls'] == 0 and last['encoders'] == 0
    assert last['features'] == [] and len(first['features']) == len(RELAY_BATCHES)
    assert last['rows'] == first['rows'] == first['features']
    assert last['uncond'] == first['uncond'] and first['uncond']
    # the label's target still comes from the first stage
    assert first['targets'] == [[0.0, 0.0]] * 2 and last['targets'] == first['targets']
    for middle in results[1:-1]:
        assert middle['calls'] == 0 and middle['encoders'] == 0


def test_without_pipeline_parallelism_the_process_encodes_for_itself():
    encoder = TextEncodingOnTheFly(Model(cache_text_embeddings=False))
    encoder.bind(types.SimpleNamespace(is_pipe_parallel=False))
    assert encoder.relay is None and len(encoder.text_encoders) == 2


def _stage_engine(stage, stages):
    return types.SimpleNamespace(is_pipe_parallel=stages > 1, is_first_stage=lambda: stage == 0,
                                 is_last_stage=lambda: stage == stages - 1)


@pytest.mark.parametrize('stage, stages, freed', [(0, 1, False), (0, 3, False), (1, 3, True), (2, 3, True)])
def test_only_the_first_stage_keeps_the_weights_of_a_text_encoder_its_first_layer_runs(stage, stages, freed):
    encoder = torch.nn.Linear(4, 4)
    result = text_encoding.free_text_encoder_off_first_stage(encoder, _stage_engine(stage, stages))
    assert result is freed
    assert (encoder.weight.numel() == 0) is freed


def test_no_text_encoder_is_nothing_to_free():
    assert not text_encoding.free_text_encoder_off_first_stage(None, _stage_engine(1, 2))


def test_cosmos_and_iris_free_the_unused_text_encoder_unless_it_is_cached_or_needed():
    from models.cosmos_predict2 import CosmosPredict2Pipeline
    from models.iris import IrisPipeline

    def make(cache):
        return types.SimpleNamespace(cache_text_embeddings=cache, text_encoder=torch.nn.Linear(4, 4))

    for pipeline in (CosmosPredict2Pipeline, IrisPipeline):
        model = make(False)
        if pipeline is IrisPipeline:
            model.text_encoder = types.SimpleNamespace(decoder=torch.nn.Linear(4, 4), tokenizer='kept')
        pipeline.free_unused_text_encoder(model, _stage_engine(1, 2))
        module = model.text_encoder.decoder if pipeline is IrisPipeline else model.text_encoder
        assert module.weight.numel() == 0
        if pipeline is IrisPipeline:
            assert model.text_encoder.tokenizer == 'kept'
        first = make(False)
        if pipeline is IrisPipeline:
            first.text_encoder = types.SimpleNamespace(decoder=torch.nn.Linear(4, 4), tokenizer='kept')
        pipeline.free_unused_text_encoder(first, _stage_engine(0, 2))
        assert (first.text_encoder.decoder if pipeline is IrisPipeline else first.text_encoder).weight.numel() == 16
        cached = make(True)
        if pipeline is IrisPipeline:
            cached.text_encoder = types.SimpleNamespace(decoder=torch.nn.Linear(4, 4), tokenizer='kept')
        pipeline.free_unused_text_encoder(cached, _stage_engine(1, 2))
        assert (cached.text_encoder.decoder if pipeline is IrisPipeline else cached.text_encoder).weight.numel() == 16


def test_wan_frees_its_t5_on_the_stages_that_never_run_it_unless_it_is_cached(monkeypatch):
    # models/wan/t5.py reads torch.cuda.current_device() as a default argument when it is imported.
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    from models.wan.wan import WanPipeline

    def make(cache):
        return types.SimpleNamespace(cache_text_embeddings=cache,
                                     text_encoder=types.SimpleNamespace(model=torch.nn.Linear(4, 4), tokenizer='kept'))

    freed = make(False)
    WanPipeline.free_unused_text_encoder(freed, _stage_engine(1, 2))
    assert freed.text_encoder.model.weight.numel() == 0 and freed.text_encoder.tokenizer == 'kept'
    for model, engine in ((make(False), _stage_engine(0, 2)), (make(False), _stage_engine(0, 1)),
                          (make(True), _stage_engine(1, 2))):
        WanPipeline.free_unused_text_encoder(model, engine)
        assert model.text_encoder.model.weight.numel() == 16


def _pipeline_engine(stage, stages):
    grid = types.SimpleNamespace(stage_to_global=lambda s: s)
    return types.SimpleNamespace(is_pipe_parallel=True, grid=grid, num_stages=stages,
                                 is_first_stage=lambda: stage == 0, is_last_stage=lambda: stage == stages - 1)


@pytest.mark.parametrize('stage', [1, 2])
def test_a_stage_that_does_not_encode_empties_the_weights_it_was_built_with(stage):
    model = Model(cache_text_embeddings=False)
    linear = torch.nn.Linear(4, 4)
    linear.number = 1
    model.text_encoders = [linear]
    encoder = TextEncodingOnTheFly(model)
    encoder.bind(_pipeline_engine(stage, 3))
    assert linear.weight.numel() == 0 and encoder.text_encoders == []


def test_the_first_stage_loads_its_encoders_when_bound_not_at_the_first_batch():
    loads = []
    model = Model(cache_text_embeddings=False)
    for te in model.text_encoders:
        te.load_model_if_needed = lambda: loads.append(1)
    encoder = TextEncodingOnTheFly(model)
    encoder.bind(_pipeline_engine(0, 3))
    assert len(loads) == 2
    encoder.bind(_pipeline_engine(0, 3))
    assert len(loads) == 2


def test_sdxl_frees_both_encoders_off_the_first_stage():
    from models.sdxl import SDXLPipeline
    for stage, freed in ((0, False), (1, True)):
        model = types.SimpleNamespace(text_encoder=torch.nn.Linear(4, 4), text_encoder_2=torch.nn.Linear(4, 4))
        SDXLPipeline.free_unused_text_encoder(model, _stage_engine(stage, 2))
        assert (model.text_encoder.weight.numel() == 0) is freed
        assert (model.text_encoder_2.weight.numel() == 0) is freed


def test_hidream_frees_its_llama_off_the_first_stage():
    # models/hidream.py needs flash_attn at import, which a CPU machine has not: read the source.
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / 'models' / 'hidream.py').read_text()
    body = source.split('def free_unused_text_encoder(self, engine):', 1)[1].split('\n    def ', 1)[0]
    assert 'free_text_encoder_off_first_stage(self.text_encoder_4, engine)' in body
    assert 'LlamaLayer(self.text_encoder_4)' in source


@pytest.mark.parametrize('backend, cuda, device', [('nccl', True, 'cuda'), ('nccl', False, None),
                                                   ('gloo', True, None), ('gloo', False, None)])
def test_objects_travel_through_the_gpu_only_under_nccl(monkeypatch, backend, cuda, device):
    monkeypatch.setattr(text_encoding.torch_dist, 'get_backend', lambda *a, **k: backend)
    monkeypatch.setattr(text_encoding.torch.cuda, 'is_available', lambda: cuda)
    monkeypatch.setattr(text_encoding.torch.cuda, 'current_device', lambda: 0)
    found = TextEncodingOnTheFly._object_device()
    assert (found.type if found is not None else None) == device


def test_fp8_text_encoder_is_asked_about_after_the_model_gave_its_encoders_up(monkeypatch, capsys):
    """train.py's order: TextEncodingOnTheFly, free_vae_and_te, then fp8_training.prepare_model, which asks whether any
    text encoder runs during training."""
    from models.base import ComfyPipeline
    from utils import fp8_training
    model = ComfyPipeline.__new__(ComfyPipeline)
    model.config = {'model': {'cache_text_embeddings': False}}
    model.vae, model.text_encoders = object(), [torch.nn.Linear(2, 2)]
    monkeypatch.setattr(ComfyPipeline, 'get_call_text_encoder_fn', lambda self, te: lambda captions, is_video: {})
    encoding = TextEncodingOnTheFly(model)
    model.free_vae_and_te()
    fp8_training.prepare_text_encoders(model)
    assert len(encoding.text_encoders) == 1 and 'is ignored' not in capsys.readouterr().out
    # A run that caches its embeddings is still told that the key does nothing.
    model.config = {'model': {'cache_text_embeddings': True}}
    fp8_training.prepare_text_encoders(model)
    assert 'text_encoder is ignored' in capsys.readouterr().out


def test_an_eval_batch_is_encoded_once_for_every_quantile(monkeypatch):
    from utils import text_encoding
    calls = []

    class Model:
        config = model_config = {'cache_text_embeddings': False}

        def get_text_encoders(self):
            return [torch.nn.Linear(2, 2)]

        def get_call_text_encoder_fn(self, text_encoder):
            def fn(captions, is_video, control_file=None):
                calls.append((list(captions), control_file))
                return {'embed': torch.stack([torch.full((4,), float(len(c))) for c in captions])}
            return fn

    encoding = TextEncodingOnTheFly(Model())
    encoding.loaded = True

    def run(captions, controls=None, **kwargs):
        calls.clear()
        batch = encoding({'caption': captions, text_encoding.IS_VIDEO_KEY: [False] * len(captions),
                          text_encoding.CONTROL_FILE_KEY: controls or [None] * len(captions)}, **kwargs)
        assert batch['embed'][:, 0].tolist() == [len(c) for c in captions]
        return len(calls)

    assert run(['a', 'bb'], evaluating=True) == 1 and run(['a', 'bb'], evaluating=True) == 0
    # The pictures count, not the captions alone.
    assert run(['a', 'bb'], [['x.png'], ['y.png']], evaluating=True) == 1
    assert run(['a', 'bb'], [['x.png'], ['z.png']], evaluating=True) == 1
    # Training neither reads nor fills it, and frees it.
    assert run(['a', 'bb']) == 1 and not encoding.eval_cache and encoding.eval_cache_bytes == 0
    assert run(['a', 'bb'], evaluating=True) == 1 and encoding.eval_cache_bytes == 2 * 4 * 4
    # Past its size batches are encoded every time.
    monkeypatch.setattr(text_encoding, 'EVAL_CACHE_BYTES', 40)
    assert run(['ccc'], evaluating=True) == 1 and run(['ccc'], evaluating=True) == 1
