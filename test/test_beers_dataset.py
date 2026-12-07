"""Beers' datasets through utils/dataset.py: images with captions (text to image), images with reference images (editing),
and conversation files (image understanding and text), as the training loop reads them: the loader's workers decode the
pixels, VaeOnTheFly hands them over as they are, prepare_inputs builds the sequences."""

import json
import queue
import types
import multiprocessing

import numpy as np
import pytest
import torch
from PIL import Image

import utils.dataset as dataset_util
from models import beers
from test import beers_fixtures as fx
from test.test_vae_on_the_fly import LocalPool
from utils.vae_on_the_fly import VaeOnTheFly, encodes_vae_in_loader


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    import models.base
    for module in (beers, models.base, dataset_util):
        monkeypatch.setattr(module, 'is_main_process', lambda *a, **k: True)
    monkeypatch.setattr(dataset_util, 'NUM_PROC', 1)
    monkeypatch.setattr(dataset_util, 'mp', types.SimpleNamespace(
        Manager=lambda: types.SimpleNamespace(Queue=queue.Queue), Pool=LocalPool, Pipe=multiprocessing.Pipe))


def make_images(path, count, size=(64, 96), seed=0, captions=True):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)).save(path / f'{i}.png')
        if captions:
            (path / f'{i}.txt').write_text(f'a picture number {i}')
    return path


def write_rows(path, rows):
    path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    return path


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    fx.write_checkpoint(tmp_path / 'ckpt')
    return fx.make_pipeline(tmp_path / 'ckpt', monkeypatch, text_loss=True)


def read_batches(pipe, config, batch=2):
    ds = dataset_util.Dataset(config, pipe)
    encoder = VaeOnTheFly(pipe, 1) if encodes_vae_in_loader(pipe) else None
    assert encoder is not None
    ds.cache_metadata()
    ds.cache_latents(None)
    ds.post_init(0, 1, {None: batch}, 1, {None: batch})
    return ds, [encoder(ds[k]) for k in range(len(ds))]


def train_step(pipe, layers, batch):
    features, label = pipe.prepare_inputs(batch)
    loss = pipe.get_loss_fn()(fx.run_layers(layers, features), label)
    loss.backward()
    assert torch.isfinite(loss)
    return features


def test_text_to_image_directory(pipe, tmp_path):
    images = make_images(tmp_path / 'images', 4)
    config = {'resolutions': [64], 'enable_ar_bucket': False,
              'directory': [{'path': str(images), 'num_repeats': 1, 'size_buckets': [[96, 64, 1]]}]}
    ds, batches = read_batches(pipe, config)
    assert len(ds) == 2
    layers = pipe.to_layers()
    for batch in batches:
        assert batch['latents'].dtype == torch.uint8 and batch['latents'].shape == (2, 3, 64, 96)
        features = train_step(pipe, layers, batch)
        assert features[7].shape[1] == 6


def test_random_flip_is_drawn_again_every_epoch_and_is_off_by_default(pipe, tmp_path):
    images = make_images(tmp_path / 'images', 8)
    directory = {'path': str(images), 'num_repeats': 1, 'size_buckets': [[96, 64, 1]]}
    encoder = VaeOnTheFly(pipe, 1)

    def epoch_pixels(config, epoch):
        ds, _ = read_batches(pipe, config)
        ds.set_epoch(epoch)
        return torch.cat([encoder(ds[k])['latents'] for k in range(len(ds))])

    plain = {'resolutions': [64], 'enable_ar_bucket': False, 'directory': [dict(directory)]}
    assert torch.equal(epoch_pixels(plain, 1), epoch_pixels(plain, 2))
    flipped = {'resolutions': [64], 'enable_ar_bucket': False, 'directory': [dict(directory, random_flip=True)]}
    first, second = epoch_pixels(flipped, 1), epoch_pixels(flipped, 2)
    assert not torch.equal(first, second)
    assert all(torch.equal(a, b) or torch.equal(a, b.flip(-1)) for a, b in zip(first, second))


def test_random_flip_is_ignored_with_a_warning_for_editing_directories(pipe, tmp_path, capsys):
    images = make_images(tmp_path / 'images', 4)
    references = make_images(tmp_path / 'refs', 4, size=(32, 64), seed=1, captions=False)
    config = {'resolutions': [64], 'enable_ar_bucket': False,
              'directory': [{'path': str(images), 'control_path': str(references), 'num_repeats': 1,
                             'size_buckets': [[96, 64, 1]], 'random_flip': True}]}
    ds, _ = read_batches(pipe, config)
    assert not ds.buckets[0].augments_pixels and 'random_flip ignored' in capsys.readouterr().out


def test_editing_directory_reads_the_references_at_their_own_size(pipe, tmp_path):
    images = make_images(tmp_path / 'images', 4)
    references = make_images(tmp_path / 'refs', 4, size=(32, 64), seed=1, captions=False)
    config = {'resolutions': [64], 'enable_ar_bucket': False,
              'directory': [{'path': str(images), 'control_path': str(references), 'num_repeats': 1,
                             'size_buckets': [[96, 64, 1]]}]}
    ds, batches = read_batches(pipe, config)
    layers = pipe.to_layers()
    for batch in batches:
        keys = [k for k in batch if k.startswith('control')]
        assert keys
        features = train_step(pipe, layers, batch)
        assert features[4].shape[1] == 3


def test_conversation_directory_with_images_and_text(pipe, tmp_path):
    images = make_images(tmp_path / 'pics', 3, captions=False)
    rows = [{'images': [str(images / '0.png')], 'conversations': [
                {'from': 'human', 'value': '<image>\nwhat is it?'}, {'from': 'gpt', 'value': 'a picture'}]},
            {'conversations': [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello there'}]},
            {'text': 'plain pretraining text ' * 5},
            {'images': [str(images / '1.png')], 'messages': [
                {'role': 'user', 'content': 'describe <image>'}, {'role': 'assistant', 'content': 'noise'}]}]
    file = write_rows(tmp_path / 'chat.jsonl', rows)
    config = {'directory': [{'conversations': str(file), 'num_repeats': 1}], 'global_batch_size_image': 2}
    ds, batches = read_batches(pipe, config)
    assert len(ds) == 2
    layers = pipe.to_layers()
    for batch in batches:
        features = train_step(pipe, layers, batch)
        assert (features[6] != -100).any()
        assert features[7].shape[1] == 0


def test_a_conversations_table_says_it_ignores_tag_balance(pipe, tmp_path, capsys):
    file = write_rows(tmp_path / 'chat.jsonl', [{'conversations': [{'role': 'user', 'content': 'hi'},
                                                                  {'role': 'assistant', 'content': 'hello there'}]}])
    config = {'directory': [{'conversations': str(file), 'num_repeats': 1, 'tag_balance': True,
                             'tag_balance_max_repeat': 4}], 'global_batch_size_image': 1}
    read_batches(pipe, config)
    out = capsys.readouterr().out
    assert 'tag_balance, tag_balance_max_repeat ignored' in out and 'no tag captions' in out


def test_the_three_kinds_of_directory_together(pipe, tmp_path):
    images = make_images(tmp_path / 'images', 2)
    file = write_rows(tmp_path / 'chat.jsonl', [{'text': 'abc def ghi'}, {'text': 'jkl mno'}])
    config = {'resolutions': [64], 'enable_ar_bucket': False,
              'directory': [{'path': str(images), 'num_repeats': 1, 'size_buckets': [[96, 64, 1]]},
                            {'conversations': str(file), 'num_repeats': 1}]}
    ds, batches = read_batches(pipe, config)
    assert len(ds) == 2
    kinds = ['conversation' in b for b in batches]
    assert sorted(kinds) == [False, True]
    layers = pipe.to_layers()
    for batch in batches:
        train_step(pipe, layers, batch)


def _stage_worker(rank, world, init_file, out_dir):
    import os
    import test.conftest  # noqa: F401  the CPU shims
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=world, verbose=False)
    import random as random_
    random_.seed(rank)
    torch.manual_seed(rank)
    from pathlib import Path
    from models.beers import CONTROL_KEYS
    from utils.vae_on_the_fly import PIXELS_KEY
    mp = pytest.MonkeyPatch()
    pipe = fx.make_pipeline(Path(out_dir) / 'ckpt', mp, text_loss=True)
    grid = types.SimpleNamespace(stage_to_global=lambda stage: stage, pp_group=list(range(world)))
    engine = types.SimpleNamespace(is_pipe_parallel=True, grid=grid, num_stages=world,
                                   is_first_stage=lambda: rank == 0, is_last_stage=lambda: rank == world - 1)
    first = rank == 0
    g = torch.Generator().manual_seed(1)

    def image(*shape):
        return torch.randint(0, 255, shape, dtype=torch.uint8, generator=g)

    fragments = [('image', None, False), ('text', 'q', False), ('text', 'a', True)]
    pictures = image(2, 3, 64, 96)
    refs = image(2, 3, 32, 64)
    batches_ = [
        {PIXELS_KEY: pictures, 'caption': ['one', 'two words'], 'mask': None},
        {PIXELS_KEY: pictures, 'caption': ['edit it', 'again'], 'mask': None, 'control_pixels': refs},
        {PIXELS_KEY: torch.zeros(2, 1, dtype=torch.uint8), 'caption': ['', ''], 'mask': None,
         'conversation': [{'fragments': fragments, 'images': [image(3, 64, 64) if first else None],
                           'sizes': [(64, 64)]}] * 2},
    ]
    # the keys the dataset's workers put in a batch with references
    from utils.vae_on_the_fly import CONTROL_KEY
    batches_[1][CONTROL_KEY] = [[refs[0]], [refs[1]]]
    del batches_[1]['control_pixels']
    encoder = VaeOnTheFly(pipe)
    loader = dataset_util.PipelineDataLoader(batches_, engine, 1, pipe, num_dataloader_workers=0, vae_encoding=encoder)
    result = []
    if rank in (0, world - 1):
        for _ in batches_:
            features, label = next(loader)
            result.append({'x0': label[0].tolist(), 'weights': label[1].tolist(),
                           'ids': features[0].tolist() if first else None})
    import json
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(result, f)


def test_the_last_stage_gets_the_first_stages_targets_for_every_task(tmp_path):
    fx.write_checkpoint(tmp_path / 'ckpt')
    torch.multiprocessing.spawn(_stage_worker, args=(2, str(tmp_path / 'init'), str(tmp_path)), nprocs=2)
    first, last = (json.loads((tmp_path / f'{r}.json').read_text()) for r in range(2))
    assert len(first) == len(last) == 3
    for a, b in zip(first, last):
        assert a['x0'] == b['x0'] and a['weights'] == b['weights']
    assert any(any(w > 0 for row in a['weights'] for w in row) for a in first[:2])
    assert all(w == 0 for row in first[2]['weights'] for w in row)


def test_metadata_only_lists_the_conversation_files(pipe, tmp_path):
    images = make_images(tmp_path / 'images', 2)
    file = write_rows(tmp_path / 'chat.jsonl', [{'text': 'abc'}, {'text': 'def'}])
    config = {'resolutions': [64], 'enable_ar_bucket': False,
              'directory': [{'path': str(images), 'num_repeats': 1, 'size_buckets': [[96, 64, 1]]},
                            {'conversations': str(file), 'num_repeats': 1}]}
    ds = dataset_util.Dataset(config, pipe)
    ds.cache_metadata()
    lines = dataset_util.describe_buckets(ds)
    assert any('chat.jsonl: 2 conversation rows' in line for line in lines)
