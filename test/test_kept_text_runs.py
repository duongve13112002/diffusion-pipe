"""Whole toy steps of [turbo] and [rl], and a preview, on a small Iris whose text encoder runs in its first layer: with the
captions kept (utils/kept_text.py) the encoder runs a few times instead of in every forward, and the training is the same."""

import importlib
import types

import pytest
import torch

from test import test_rl_rollout as rl_rollout
from test import turbo_fixtures as turbo
from test.test_iris import ckpt, fake_hub, make_pipeline, single_process, tiny_qwen  # noqa: F401 (fixtures)
from utils import kept_text
from utils import preview
from utils.rl import objectives
from utils.rl import run as rl_run
from utils.rl.config import apply_rl_config_defaults


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    turbo.without_networks(monkeypatch)
    for name in ('models.base', 'models.iris', 'utils.rl.run'):
        monkeypatch.setattr(importlib.import_module(name), 'is_main_process', lambda: True)


class Toy:
    """A small Iris. `forwards`: how often its layers ran; `encoded`: the captions of every encoder forward."""

    def __init__(self, ckpt, tiny_qwen):
        self.pipe = make_pipeline(ckpt[0], text_encoder_path=tiny_qwen, cache_text_embeddings=False,
                                  text_encoder_dtype='float32')
        self.pipe.load_diffusion_model()
        self.pipe.turbo_vae = lambda device: None
        self.pipe.rl_decode = lambda states, vae, sample: (states.permute(0, 2, 3, 1).clamp(-1, 1) + 1) / 2
        self.forwards, self.encoded = 0, []
        self.pipe.text_encoder.decoder.register_forward_pre_hook(
            lambda module, args, kwargs: self.encoded.append(len(kwargs['input_ids'])), with_kwargs=True)

    def run_layers(self, layers, x):
        self.forwards += 1
        for layer in layers:
            x = layer(x)
        return x


def batch(number, rows, word):
    pictures = torch.rand(rows, 3, 32, 48, generator=torch.Generator().manual_seed(number)) * 255
    item = {'latents': pictures.to(torch.uint8), 'mask': None, 'caption': [f'{word} {number} {i}' for i in range(rows)]}
    return {'batch': item, 'null': {**item, 'caption': [''] * rows}, 'size': (48, 32, 1), 'references': [()] * rows,
            'names': ['a.png'] * rows, 'edits': False}


def run_turbo(toy, tmp_path, word):
    run = turbo.made(tmp_path, toy.pipe, None, batch, 'dmd', run_layers=toy.run_layers, rows=2, steps=4, cfg=2.0)
    run.loader.make = lambda number: batch(number, 2, word)
    toy.forwards, before = 0, len(toy.encoded)
    for _ in range(2):
        turbo.step(run)
    del toy.encoded[:before]
    return run.net


def run_rl(toy, tmp_path, word):
    config = {'model': {'type': 'iris'}, 'gradient_accumulation_steps': 1, 'rl': {
        'method': 'nft', 'prompts_per_rollout': 2, 'images_per_prompt': 4, 'steps': 4, 'cfg': 2.0, 'kl_beta': 0.0,
        'save_samples_every': 0, 'rewards': ['custom'],
        'custom': [{'name': 'mock', 'function': f'{rl_rollout.SMOKE}:bright'}]}}
    apply_rl_config_defaults(config)
    net = turbo.Chain(toy.pipe.to_layers(), toy.run_layers)
    for name, p in net.named_parameters():
        p.requires_grad_(p.is_floating_point())
        p.original_name = name
    run = rl_run.RLRun(config, toy.pipe, {}, 1, 2, vae=object())
    grid = types.SimpleNamespace(get_data_parallel_rank=lambda: 0, get_data_parallel_world_size=lambda: 1,
                                 get_data_parallel_group=lambda: None, get_pipe_parallel_rank=lambda: 0)
    engine = types.SimpleNamespace(grid=grid, num_stages=1, device=torch.device('cpu'), module=net)
    run.attach(engine, net, objectives.RLLoss('nft', None, toy.pipe))
    run.net = net
    numbers = iter(range(100))

    class Loader(rl_rollout.Loader):
        def __next__(self):
            return {**batch(next(numbers), 1, word), 'references': (), 'name': 'a.png'}

    run.start(Loader(), tmp_path, vae_in_loader=True)
    run.context.world_size = 1
    run.optimizer = torch.optim.SGD(net.parameters(), lr=1e-2)
    toy.forwards = 0
    toy.encoded.clear()
    for _ in range(2):
        items = run.next_step()
        net.train()
        for features, label in items:
            run.loss_fn(net(features), label).backward()
        run.optimizer.step()
        run.optimizer.zero_grad()
        run.after_step()
    return net


def plain(encoder, ids, mask, run, zero_padded=True):
    with torch.no_grad():
        return run(ids, mask)


@pytest.mark.parametrize('train, most', [(run_turbo, 10), (run_rl, 5)])
def test_a_run_trains_the_same_with_few_encoder_forwards(ckpt, tiny_qwen, tmp_path, monkeypatch, train, most):
    def weights(name, word='picture'):
        toy = Toy(ckpt, tiny_qwen)
        torch.manual_seed(0)
        net = train(toy, tmp_path / name, word)
        return toy, torch.cat([p.detach().float().flatten() for p in net.parameters()])

    kept_toy, kept = weights('kept')
    monkeypatch.setattr(kept_text, 'encode', plain)
    plain_toy, expected = weights('plain')
    _, other = weights('other', 'house')
    # Without it every forward encodes.
    assert len(plain_toy.encoded) == plain_toy.forwards == kept_toy.forwards > 4 * most
    assert len(kept_toy.encoded) <= most
    assert sum(kept_toy.encoded) < sum(plain_toy.encoded) / 6
    distance = (kept - expected).norm()
    assert distance < 1e-3 * (other - expected).norm(), 'another caption moves the weights elsewhere; a kept one does not'


def test_a_preview_encodes_its_prompt_and_the_empty_one_once(ckpt, tiny_qwen):
    toy = Toy(ckpt, tiny_qwen)
    layers = toy.pipe.to_layers()
    data = batch(0, 1, 'picture')
    sample = preview.Sample('p', (), {**toy.pipe.preview_settings(False), 'width': 48, 'height': 32, 'frames': 1, 'seed': 0,
                                      'steps': 4, 'cfg': 3.0})
    sample.batches = {'cond': data['batch'], 'uncond': data['null']}
    with torch.no_grad(), preview.sampling_noise_levels(toy.pipe):
        toy.pipe.preview_sample(sample, lambda features, *unused: toy.run_layers(layers, tuple(features)).float())
    assert toy.forwards == 8 and toy.encoded == [1, 1]
