"""models/beers.py on tiny random checkpoints, on CPU: the layer chain against itself batched and alone, the loss against
its formula, adapters and heads saved and read back, a full checkpoint saved and read back, per-component learning rates."""

import json
import random

import pytest
import safetensors.torch
import torch
from utils.ema import ParameterEMA

from models import beers
from models import beers_data as bd
from models import beers_modeling as bm
from models import beers_sequence as bs
from models.beers_layers import ExactCrossEntropy, chunked_cross_entropy
from test import beers_fixtures as fx


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    import models.base
    for module in (beers, models.base):
        monkeypatch.setattr(module, 'is_main_process', lambda *a, **k: False)


@pytest.fixture
def ckpt(tmp_path):
    ref = fx.write_checkpoint(tmp_path / 'ckpt')
    return tmp_path / 'ckpt', ref


def u8(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 255, shape, dtype=torch.uint8, generator=g)


def gen_items(pipe, sizes, captions, sigmas, seed=0):
    items = []
    for i, ((h, w), caption, sigma) in enumerate(zip(sizes, captions, sigmas)):
        torch.manual_seed(seed + i)
        items.append(bd.generation_item(pipe.encoder, u8(3, h, w, seed=i), caption, pipe.build_settings, sigma,
                                        random.Random(5 + i)))
    return items


def run(pipe, features):
    layers = pipe.to_layers()
    with torch.no_grad():
        return fx.run_layers(layers, features)


def test_t2i_forward_backward(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    layers = pipe.to_layers()
    assert len(layers) == fx.RAW['text_config']['num_hidden_layers'] + 2
    features, label = pipe.prepare_inputs({'latents': u8(2, 3, 64, 96), 'caption': ['a cat', 'a longer dog caption'],
                                           'mask': None})
    pred, ce_sum, ce_count = fx.run_layers(layers, features)
    assert pred.shape == (2, 24, 768) and float(ce_count) == 0
    loss = pipe.get_loss_fn()(fx.run_layers(layers, features), label)
    assert torch.isfinite(loss)
    loss.backward()
    trained = {n for n, p in pipe.transformer.named_parameters() if p.grad is not None}
    frozen = {n for n, p in pipe.transformer.named_parameters() if p.grad is None}
    assert frozen == {n for n in frozen if 'deepstack_merger_list' in n}
    for part in ('model.language_model.layers.0.', 'model.visual.blocks.0.', 'diffusion_head_low', 'diffusion_head_high.',
                 'cheers_hi_gate', 'cheers_time_embeddings', 'time_token', 'model.language_model.embed_tokens'):
        assert any(part in n for n in trained), part


@pytest.mark.parametrize('task', ['gen', 'edit', 'conversation'])
def test_batching_does_not_change_a_sample(ckpt, monkeypatch, task):
    """A sample in a micro-batch with another (padded to the longer one) gives what it gives alone."""
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True)
    enc = pipe.encoder
    settings = pipe.build_settings
    if task == 'gen':
        items = gen_items(pipe, [(64, 96), (64, 96)], ['a', 'a much longer caption than the first'], [0.4, 0.9])
    elif task == 'edit':
        items = []
        for i, caption in enumerate(['red', 'make the sky green and the house bigger']):
            torch.manual_seed(i)
            items.append(bd.editing_item(enc, u8(3, 64, 64, seed=i), [u8(3, 32, 64, seed=10 + i)], caption, settings,
                                         0.3 + 0.4 * i, random.Random(0)))
    else:
        fragments = [('image', None, False), ('text', 'what', False), ('text', 'a cat', True)]
        items = [bd.conversation_item(enc, {'fragments': fragments, 'images': [u8(3, 64, 64)], 'sizes': [(64, 64)]},
                                      settings),
                 bd.conversation_item(enc, {'text': 'plain text that is longer'}, settings)]
    layers = pipe.to_layers()
    with torch.no_grad():
        together = fx.run_layers(layers, bd.collate(items)[0])
        for i, item in enumerate(items):
            alone = fx.run_layers(layers, bd.collate([item])[0])
            if task != 'conversation':
                torch.testing.assert_close(together[0][i], alone[0][0], rtol=1e-3, atol=1e-4)
        if task == 'conversation':
            # the text loss is a sum over a batch; compare it with the sum of the singles
            sums = [fx.run_layers(layers, bd.collate([item])[0]) for item in items]
            torch.testing.assert_close(together[1], sum(s[1] for s in sums), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(together[2], sum(s[2] for s in sums))


def test_loss_is_the_weighted_pixel_error_plus_the_text_loss(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True, text_loss_weight=0.5)
    layers = pipe.to_layers()
    features, label = pipe.prepare_inputs({'latents': u8(2, 3, 64, 64), 'caption': ['a', 'b'], 'mask': None})
    with torch.no_grad():
        outputs = fx.run_layers(layers, features)
        loss = pipe.get_loss_fn()(outputs, label)
    pred, ce_sum, ce_count = outputs
    x0, weights = label[0], label[1]
    expected = ((pred - x0) ** 2).mean(-1).mul(weights).sum() / 2
    torch.testing.assert_close(loss, expected)
    assert float(ce_count) == 0

    fragments = [('image', None, False), ('text', 'q', False), ('text', 'answer', True)]
    items = [bd.conversation_item(pipe.encoder, {'fragments': fragments, 'images': [u8(3, 64, 64)],
                                                 'sizes': [(64, 64)]}, pipe.build_settings)]
    features, label = bd.collate(items)
    with torch.no_grad():
        outputs = fx.run_layers(layers, features)
        loss = pipe.get_loss_fn()((outputs[0], outputs[1], outputs[2]), (*label, None))
        hidden = fx.run_layers(layers[:-1], features)[0]
        logits = layers[-1].norm(hidden) @ pipe.transformer.lm.embed_tokens.weight.T
    ce = features[6]
    expected = torch.nn.functional.cross_entropy(logits[ce != -100], ce[ce != -100], reduction='mean')
    assert float(outputs[2]) == int((ce != -100).sum()) > 0
    torch.testing.assert_close(loss, 0.5 * expected, rtol=1e-5, atol=1e-5)
    assert outputs[0].shape[1] == 0


def test_text_loss_chunks_do_not_change_it(ckpt, monkeypatch):
    path, _ = ckpt
    fragments = [('text', 'question here', False), ('text', 'a long answer to be trained on', True)]
    values = []
    for chunk in (2048, 3):
        pipe = fx.make_pipeline(path, monkeypatch, text_loss=True, text_loss_chunk=chunk)
        item = bd.conversation_item(pipe.encoder, {'fragments': fragments, 'images': [], 'sizes': []},
                                    pipe.build_settings)
        features, label = bd.collate([item])
        layers = pipe.to_layers()
        out = fx.run_layers(layers, features)
        loss = pipe.get_loss_fn()(out, (*label, None))
        loss.backward()
        values.append((float(loss), pipe.transformer.lm.embed_tokens.weight.grad.clone()))
    assert values[0][0] == pytest.approx(values[1][0], rel=1e-5)
    torch.testing.assert_close(values[0][1], values[1][1], rtol=1e-4, atol=1e-6)


def _loss_and_gradient(loss, logits):
    logits = logits.clone().requires_grad_()
    value = loss(logits)
    value.backward()
    return value.detach(), logits.grad


def test_the_text_loss_is_the_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(40, 30, dtype=torch.float64) * 4
    labels = torch.randint(0, 30, (40,))
    logits[:5] = 0
    logits[torch.arange(5, 15), labels[5:15]] += 15
    logits[torch.arange(15, 25), labels[15:25]] -= 60
    ours = _loss_and_gradient(lambda z: 3 * ExactCrossEntropy.apply(z, labels), logits)
    torchs = _loss_and_gradient(lambda z: 3 * torch.nn.functional.cross_entropy(z, labels, reduction='sum'), logits)
    torch.testing.assert_close(ours, torchs, rtol=1e-12, atol=1e-12)
    few = logits[:30:3].clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda z: ExactCrossEntropy.apply(z, labels[:30:3]), few)


@pytest.mark.parametrize('chunk', [2048, 1])
def test_a_sure_answer_keeps_its_gradient_in_the_text_loss(chunk):
    """Labels 18 ahead: F.cross_entropy gives a loss of 0 and no gradient for the label in float32."""
    logits = torch.tensor([[9.0, -9.0, -9.0], [-9.0, -9.0, 9.0]])
    labels = torch.tensor([0, 2])
    assert torch.nn.functional.cross_entropy(logits, labels) == 0
    exact = _loss_and_gradient(lambda z: torch.nn.functional.cross_entropy(z, labels, reduction='sum'), logits.double())
    value, grad = _loss_and_gradient(lambda z: chunked_cross_entropy(z, torch.eye(3), labels, chunk), logits)
    torch.testing.assert_close((value, grad), (exact[0].float(), exact[1].float()), rtol=1e-5, atol=0)
    assert (grad.sum(1).abs() < 1e-6 * grad.abs().sum(1)).all()


def test_a_stage_without_pixels_still_builds_the_label(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    fragments = [('image', None, False), ('text', 'q', False), ('text', 'a', True)]
    sample = {'fragments': fragments, 'sizes': [(64, 64)]}
    with_pixels = pipe.prepare_inputs({'conversation': [{**sample, 'images': [u8(3, 64, 64)]}], 'mask': None})
    without = pipe.prepare_inputs({'conversation': [{**sample, 'images': [None]}], 'mask': None})
    for a, b in zip(with_pixels[1][:2], without[1][:2]):
        assert torch.equal(a, b)
    for index in (0, 1, 2, 4, 5, 6, 7, 8, 9):
        assert torch.equal(with_pixels[0][index], without[0][index]), index


def test_the_mask_weights_the_target_tokens(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    mask = torch.zeros(1, 64, 96)
    mask[:, :, 48:] = 1
    features, (x0, weights, _) = pipe.prepare_inputs({'latents': u8(1, 3, 64, 96), 'caption': ['x'], 'mask': mask})
    grid = weights.reshape(4, 6)
    assert (grid[:, :3] == 0).all() and (grid[:, 3:] > 0).all()


@pytest.mark.parametrize('kind', ['lora', 'lokr'])
def test_adapter_with_dense_heads_saves_and_reloads(ckpt, monkeypatch, tmp_path, kind):
    path, _ = ckpt
    adapters = {'lora': {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32},
                'lokr': {'type': 'lokr', 'rank': 4, 'alpha': 4, 'decompose_factor': -1, 'rank_dropout': 0.0,
                         'dtype': torch.float32}}
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True)
    pipe.config['adapter'] = adapters[kind]
    pipe.configure_adapter(dict(adapters[kind]))
    names = [n for n, p in pipe.transformer.named_parameters() if p.requires_grad]
    adapter_names = [n for n in names if f'{kind}_' in n]
    assert any('language_model.layers' in n for n in adapter_names) and any('visual.blocks' in n for n in adapter_names)
    dense = [n for n in names if f'{kind}_' not in n]
    assert dense and all(n.startswith(bm.HEAD_PREFIXES) for n in dense)
    assert not any(p.requires_grad for n, p in pipe.transformer.named_parameters()
                   if n.startswith(('model.language_model.embed', 'lm_head')))

    layers = pipe.to_layers()
    features, label = pipe.prepare_inputs({'latents': u8(2, 3, 64, 64), 'caption': ['a', 'b'], 'mask': None})
    pipe.get_loss_fn()(fx.run_layers(layers, features), label).backward()
    with torch.no_grad():
        for p in pipe.transformer.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
        expected = fx.run_layers(layers, features)[0]

    save_dir = tmp_path / 'adapter'
    save_dir.mkdir()
    state = {p.original_name.replace('.default', '').replace('.modules_to_save', ''): p.detach().clone()
             for p in pipe.transformer.parameters() if p.requires_grad}
    pipe.save_adapter(save_dir, dict(state))
    saved = safetensors.torch.load_file(str(save_dir / 'adapter_model.safetensors'))
    assert saved and all(k.startswith('diffusion_model.') for k in saved)
    assert not any(bm.HEAD_PREFIXES[2] in k for k in saved)
    heads = safetensors.torch.load_file(str(save_dir / 'heads' / 'beers_heads.safetensors'))
    assert set(heads) == {n for n in state if n.startswith(bm.HEAD_PREFIXES)}

    other = fx.make_pipeline(path, monkeypatch, text_loss=True)
    other.config['adapter'] = adapters[kind]
    other.configure_adapter(dict(adapters[kind]))
    other.load_adapter_weights(save_dir)
    with torch.no_grad():
        torch.testing.assert_close(fx.run_layers(other.to_layers(), features)[0], expected, rtol=0, atol=1e-6)

    fused = fx.make_pipeline(path, monkeypatch, text_loss=True)
    fused.load_and_fuse_adapter(str(save_dir))
    with torch.no_grad():
        torch.testing.assert_close(fx.run_layers(fused.to_layers(), features)[0], expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('stages, tie', [(1, True), (2, True), (1, False), (2, False)])
def test_full_checkpoint_round_trip(tmp_path, monkeypatch, stages, tie):
    monkeypatch.setattr(beers, 'SHARD_BYTES', 40_000)
    fx.write_checkpoint(tmp_path / 'src', raw=fx.raw_config(tie=tie))
    pipe = fx.make_pipeline(tmp_path / 'src', monkeypatch, text_loss=True)
    pipe.config['pipeline_stages'] = stages
    layers = pipe.to_layers()
    with torch.no_grad():
        for p in pipe.transformer.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    fragments = [('image', None, False), ('text', 'q', False), ('text', 'abc', True)]
    item = bd.conversation_item(pipe.encoder, {'fragments': fragments, 'images': [u8(3, 64, 64)], 'sizes': [(64, 64)]},
                                pipe.build_settings)
    features, _ = bd.collate([item])
    with torch.no_grad():
        expected = fx.run_layers(layers, features)

    held = {p.original_name: p.detach() for layer in layers for p in layer.parameters()}
    out = tmp_path / 'out'
    out.mkdir()
    pipe.save_model(out, held)
    index = json.loads((out / 'model.safetensors.index.json').read_text())
    assert len(set(index['weight_map'].values())) > 1
    raw = json.loads((out / 'config.json').read_text())
    assert raw['model_type'] == 'cheers_v2' and 'transfusion_config' in raw
    assert raw['text_config']['tie_word_embeddings'] == (tie and stages == 1)
    assert set(index['weight_map']) >= {n for n, _ in pipe.transformer.named_parameters()}

    again = fx.make_pipeline(out, monkeypatch, text_loss=True)
    again.config['pipeline_stages'] = stages
    with torch.no_grad():
        got = fx.run_layers(again.to_layers(), features)
        torch.testing.assert_close(got[0], expected[0], rtol=0, atol=1e-6)
        torch.testing.assert_close(got[1], expected[1], rtol=0, atol=1e-5)


def test_tied_stages_keep_a_separate_frozen_output_projection_for_adapters(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True)
    pipe.config['pipeline_stages'] = 2
    pipe.config['adapter'] = {'type': 'lora'}
    layers = pipe.to_layers()
    weight = layers[-1].lm_head_weight
    assert weight is not pipe.transformer.lm.embed_tokens.weight and weight.original_name == 'lm_head.weight'
    assert not weight.requires_grad
    pipe.config.pop('adapter')
    assert pipe.to_layers()[-1].lm_head_weight.requires_grad
    # [loop] train = 'looped' and 'lora' freeze the embedding first.
    pipe.transformer.lm.embed_tokens.weight.requires_grad_(False)
    assert not pipe.to_layers()[-1].lm_head_weight.requires_grad


def test_a_plain_qwen3_vl_checkpoint_gets_fresh_heads(tmp_path, monkeypatch):
    fx.write_checkpoint(tmp_path / 'qwen', raw=fx.raw_config(plain=True), heads=False)
    first = fx.make_pipeline(tmp_path / 'qwen', monkeypatch, head_init_seed=3)
    second = fx.make_pipeline(tmp_path / 'qwen', monkeypatch, head_init_seed=3)
    third = fx.make_pipeline(tmp_path / 'qwen', monkeypatch, head_init_seed=4)
    a, b, c = (dict(p.transformer.named_parameters()) for p in (first, second, third))
    heads = [n for n in a if n.startswith(bm.HEAD_PREFIXES)]
    assert heads
    assert all(torch.equal(a[n], b[n]) for n in heads)
    assert any(not torch.equal(a[n], c[n]) for n in heads)
    assert all(torch.isfinite(a[n]).all() for n in a)
    features, label = first.prepare_inputs({'latents': u8(1, 3, 64, 64), 'caption': ['a'], 'mask': None})
    loss = first.get_loss_fn()(fx.run_layers(first.to_layers(), features), label)
    assert torch.isfinite(loss)


def test_head_sizes_of_a_plain_checkpoint_can_be_chosen(tmp_path, monkeypatch):
    fx.write_checkpoint(tmp_path / 'qwen', raw=fx.raw_config(plain=True), heads=False)
    pipe = fx.make_pipeline(tmp_path / 'qwen', monkeypatch, head_low_layers=2, head_high_layers=1)
    assert pipe.beers_config.head.low_num_layers == 2 and pipe.beers_config.head.high_num_layers == 1


def test_head_sizes_of_a_beers_checkpoint_are_kept_with_a_warning(ckpt, monkeypatch, capsys):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, head_low_layers=5)
    assert pipe.beers_config.head.low_num_layers == fx.RAW['transfusion_config']['low_num_layers']
    assert 'head_low_layers' in capsys.readouterr().out


def test_unused_settings_are_warned_about_and_ignored(ckpt, monkeypatch, capsys):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, vae_path='x', cache_latents=True, cache_text_embeddings=True,
                            flux_shift=True)
    out = capsys.readouterr().out
    for key in ('vae_path', 'cache_latents', 'cache_text_embeddings', 'flux_shift'):
        assert key in out
    assert pipe.model_config['cache_latents'] is False and pipe.model_config['cache_text_embeddings'] is False


def test_per_component_learning_rates(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True, language_model_lr=1e-5, vision_lr=2e-5, head_lr=3e-4,
                            lm_head_lr=0)
    pipe.config['pipeline_stages'] = 2
    layers = pipe.to_layers()
    params = [p for layer in layers for p in layer.parameters() if p.requires_grad]
    groups = pipe.get_param_groups(params)
    by_lr = {g['lr']: g['params'] for g in groups}
    assert set(by_lr) == {1e-5, 2e-5, 3e-4}
    assert all(p.original_name.startswith('model.visual.') for p in by_lr[2e-5])
    assert all(p.original_name.startswith(bm.HEAD_PREFIXES) for p in by_lr[3e-4])
    assert all(p.original_name.startswith('model.language_model.') for p in by_lr[1e-5])
    head = layers[-1].lm_head_weight
    assert not head.requires_grad


def test_sampling_runs_through_the_layers(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    layers = pipe.to_layers()
    pipe.pipeline_model = lambda features: fx.run_layers(layers, features)
    pipe.prepare_sample_test('a cat')
    image = pipe.sample(w=64, h=64, steps=3, seed=1)
    assert image.shape == (1, 64, 64, 3) and torch.isfinite(image).all()
    again = pipe.sample(w=64, h=64, steps=3, seed=1)
    assert torch.equal(image, again)


def test_the_heads_are_told_the_targets_time_and_see_the_targets_patches_in_an_edit(ckpt, monkeypatch):
    """In an edit the target is the second image block: the head's time and the ViT features it gets are the target's."""
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    item = bd.editing_item(pipe.encoder, u8(3, 64, 64), [u8(3, 32, 64, seed=1)], 'x', pipe.build_settings, 0.37,
                           random.Random(0))
    features, _ = bd.collate([item])
    first = pipe.to_layers()[0]
    with torch.no_grad():
        out = first(features)
        t_low, t_high = pipe.transformer.cheers_time_embeddings(torch.tensor([370.0]))
        torch.testing.assert_close(out[7], t_low)
        torch.testing.assert_close(out[8], t_high)
        target_rows = item.pixels[item.gen]
        _, patch = pipe.transformer.visual(target_rows, [[1, 4, 4]])
    torch.testing.assert_close(out[6][0], bm.un_merge_block(patch, [[1, 4, 4]]), rtol=1e-5, atol=1e-6)


def test_an_untied_output_projection_is_carried_into_a_save_without_a_text_loss(tmp_path, monkeypatch):
    fx.write_checkpoint(tmp_path / 'src', raw=fx.raw_config(tie=False))
    pipe = fx.make_pipeline(tmp_path / 'src', monkeypatch, text_loss=False)
    layers = pipe.to_layers()
    held = {p.original_name: p.detach() for layer in layers for p in layer.parameters()}
    assert 'lm_head.weight' not in held
    out = tmp_path / 'out'
    out.mkdir()
    pipe.save_model(out, held)
    index = json.loads((out / 'model.safetensors.index.json').read_text())
    assert 'lm_head.weight' in index['weight_map']
    fx.make_pipeline(out, monkeypatch, text_loss=False)


def test_head_size_keys_on_a_beers_checkpoint_do_not_resize_its_heads(ckpt, monkeypatch, capsys):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, head_adaln_dim=16, head_high_layers=3)
    assert pipe.beers_config.head.adaln_dim == fx.RAW['transfusion_config']['adaln_dim']
    assert pipe.beers_config.head.frequency_embedding_size == fx.RAW['transfusion_config']['frequency_embedding_size']
    out = capsys.readouterr().out
    assert 'head_adaln_dim' in out and 'head_high_layers' in out


def test_merged_adapters_leave_a_full_fine_tune_trainable(ckpt, monkeypatch, tmp_path):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    adapter = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32}
    pipe.config['adapter'] = adapter
    pipe.configure_adapter(dict(adapter))
    save = tmp_path / 'adapter'
    save.mkdir()
    state = {p.original_name.replace('.default', '').replace('.modules_to_save', ''): p.detach().clone()
             for p in pipe.transformer.parameters() if p.requires_grad}
    pipe.save_adapter(save, state)
    merged = fx.make_pipeline(path, monkeypatch, merge_adapters=[str(save)])
    frozen = [n for n, p in merged.transformer.named_parameters() if not p.requires_grad]
    assert frozen and all('deepstack_merger_list' in n for n in frozen)


def test_a_conversation_that_lost_its_answer_still_backpropagates(ckpt, monkeypatch, capsys):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True, max_length=24)
    fragments = [('text', 'q' * 100, False), ('text', 'the answer', True)]
    item = bd.conversation_item(pipe.encoder, {'fragments': fragments, 'images': [], 'sizes': []}, pipe.build_settings)
    features, label = bd.collate([item])
    assert not (features[6] != -100).any() if features[6].shape[1] else True
    loss = pipe.get_loss_fn()(fx.run_layers(pipe.to_layers(), features), (*label, None))
    loss.backward()
    assert float(loss) == 0.0 and 'lost all of its answer' in capsys.readouterr().out


def test_a_text_row_longer_than_max_length_trains_a_random_piece(ckpt, monkeypatch, capsys):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True, max_length=10)
    seen = set()
    for _ in range(40):
        item = bd.conversation_item(pipe.encoder, {'text': 'abcdefghijklmnopqrstuvwxyz'}, pipe.build_settings)
        assert len(item.seq) <= 10
        seen.add(tuple(item.seq.ids))
    assert len(seen) == 3
    assert 'longer than max_length' in capsys.readouterr().out


def test_every_stage_boundary_output_of_the_embedding_layer_has_a_gradient_path(ckpt, monkeypatch, tmp_path):
    """An adapter run freezes the embeddings and the ViT's patch embedding: the layer's floating outputs must still be
    part of a graph (DeepSpeed runs backward on each of them), for every kind of batch."""
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True)
    adapter = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32}
    pipe.config['adapter'] = adapter
    pipe.configure_adapter(dict(adapter))
    first = pipe.to_layers()[0]
    fragments = [('image', None, False), ('text', 'q', False), ('text', 'a', True)]
    batches = [
        pipe.prepare_inputs({'latents': u8(2, 3, 64, 64), 'caption': ['a', 'b'], 'mask': None})[0],
        pipe.prepare_inputs({'conversation': [{'fragments': fragments, 'images': [u8(3, 64, 64)], 'sizes': [(64, 64)]}]},
                            )[0],
        pipe.prepare_inputs({'conversation': [{'text': 'hello'}]})[0],
    ]
    for features in batches:
        out = first(features)
        for index in (0, 6, 7, 8):
            assert out[index].requires_grad, index


def test_the_loss_of_a_batch_without_answers_stays_in_the_graph_of_the_last_stage_input(ckpt, monkeypatch):
    """The last stage may receive embedding-side tensors that need no gradient; a batch with no trained token must
    still give a loss that backward accepts and that reaches the hidden state."""
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True)
    last = pipe.to_layers()[-1]
    features = pipe.prepare_inputs({'conversation': [{'text': 'hello'}]})[0]
    inputs = list(pipe.to_layers()[0](features))
    inputs[0] = x = torch.randn_like(inputs[0]).requires_grad_()
    for index in (6, 7, 8):
        if torch.is_tensor(inputs[index]) and torch.is_floating_point(inputs[index]):
            inputs[index] = inputs[index].detach()
    inputs[3] = torch.full_like(inputs[3], -100)
    _, ce_sum, _ = last(tuple(inputs))
    assert ce_sum.requires_grad
    ce_sum.sum().backward()
    assert x.grad is not None


def test_a_teacher_path_reads_the_teachers_checkpoint_on_a_copy_of_the_pipeline(ckpt, monkeypatch, tmp_path):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    other = tmp_path / 'teacher'
    fx.write_checkpoint(other, seed=7)
    student_weight = pipe.transformer.lm.norm.weight.detach().clone()
    layers = pipe.make_teacher_layers(str(other))
    teacher_norm = layers[-1].norm.weight
    assert pipe.checkpoint_dir == path and pipe.transformer.lm.norm.weight.equal(student_weight)
    reference = fx.make_pipeline(other, monkeypatch).transformer.lm.norm.weight
    assert teacher_norm.equal(reference) and not teacher_norm.equal(student_weight)


@pytest.mark.parametrize('kind', ['images', 'text'])
def test_a_teacher_stands_in_for_the_pixels_alone(ckpt, monkeypatch, tmp_path, kind):
    """[teacher] on Beers: the pixels come from the teacher, the weights of the patches from the data, and text is learned from the data."""
    from utils import model_teacher
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True, text_loss_weight=0.5)
    other = tmp_path / 'teacher'
    fx.write_checkpoint(other, seed=7)
    config = model_teacher.parse_model_teacher_config({'model': {'type': 'beers'}, 'teacher': {'loss_weight': 0.7, 'path': str(other)}})
    teacher = model_teacher.build_teacher(pipe, config, torch.device('cpu'))
    if kind == 'images':
        features, label = pipe.prepare_inputs({'latents': u8(2, 3, 64, 64), 'caption': ['a', 'b'], 'mask': torch.rand(2, 64, 64)})
    else:
        item = bd.conversation_item(pipe.encoder, {'fragments': [('text', 'q', False), ('text', 'answer', True)], 'images': [], 'sizes': []},
                                    pipe.build_settings)
        features, label = bd.collate([item])
        label = (*label, None)
    hooks = model_teacher.label_hooks_for(pipe, own_teacher=False)
    outputs = teacher.run(features)
    assert [o.shape for o in outputs] == [t.shape for t in hooks.targets(label)] == [label[0].shape]
    full = hooks.with_teacher(label, outputs)
    pred, ce_sum, ce_count = student = fx.run_layers(pipe.to_layers(), features)
    loss = model_teacher.wrap_loss_fn(pipe.get_loss_fn(), teacher, 2.0, pipe.get_teacher_loss_fn(), pipe.teacher_label_targets)(student, full)
    distance = ((pred - outputs[0]) ** 2).mean(-1).mul(label[1]).sum() / 2 if kind == 'images' else 0
    torch.testing.assert_close(loss, 2 * pipe.get_loss_fn()(student, label) + 0.7 * distance)
    assert (distance > 0) == (kind == 'images') and (ce_count.sum() > 0) == (kind == 'text')
    loss.backward()


def make_saver(pipe, tmp_path, monkeypatch, ema, is_adapter):
    import types
    from utils import saver as saver_util
    monkeypatch.setattr(saver_util, 'is_main_process', lambda: True)
    module = torch.nn.ModuleList(pipe.to_layers())
    averaged = ParameterEMA(module.named_parameters(), decay=0.5, is_adapter=is_adapter) if ema else None
    with torch.no_grad():
        for p in module.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    if averaged is not None:
        averaged.update(1)
    grid = types.SimpleNamespace(get_data_parallel_rank=lambda: 0, get_pipe_parallel_rank=lambda: 0)
    config_file = tmp_path / 'train.toml'
    config_file.write_text('')
    saver = saver_util.Saver(types.SimpleNamespace(config=str(config_file)), {}, is_adapter, tmp_path / 'run', pipe, None,
                             types.SimpleNamespace(grid=grid, num_stages=1), module, ema=averaged)
    return saver, averaged


def test_ema_of_a_full_fine_tune_is_a_loadable_beers_checkpoint(ckpt, tmp_path, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    saver, averaged = make_saver(pipe, tmp_path, monkeypatch, True, False)
    saver.save_model('epoch1')
    reloaded = fx.make_pipeline(tmp_path / 'run' / 'epoch1' / 'ema', monkeypatch)
    raw = fx.make_pipeline(tmp_path / 'run' / 'epoch1', monkeypatch)
    trained = dict(pipe.transformer.named_parameters())
    frozen = [n for n, p in pipe.transformer.named_parameters() if n not in averaged.shadow]
    assert frozen and all('deepstack_merger_list' in n for n in frozen)
    for name, p in reloaded.transformer.named_parameters():
        expected = averaged.shadow[name] if name in averaged.shadow else trained[name]
        torch.testing.assert_close(p, expected)
        torch.testing.assert_close(dict(raw.transformer.named_parameters())[name], trained[name])
    assert not torch.equal(reloaded.transformer.lm.norm.weight, raw.transformer.lm.norm.weight)


def test_ema_of_an_adapter_run_saves_the_averaged_adapter_and_the_averaged_heads(ckpt, tmp_path, monkeypatch):
    import safetensors.torch
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    adapter = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32}
    pipe.config['adapter'] = adapter
    pipe.configure_adapter(dict(adapter))
    saver, averaged = make_saver(pipe, tmp_path, monkeypatch, True, True)
    saver.save_model('epoch1')
    for folder in (tmp_path / 'run' / 'epoch1', tmp_path / 'run' / 'epoch1' / 'ema'):
        assert (folder / 'adapter_model.safetensors').exists() and (folder / 'heads' / 'beers_heads.safetensors').exists()
    raw_heads = safetensors.torch.load_file(tmp_path / 'run' / 'epoch1' / 'heads' / 'beers_heads.safetensors')
    ema_heads = safetensors.torch.load_file(tmp_path / 'run' / 'epoch1' / 'ema' / 'heads' / 'beers_heads.safetensors')
    assert raw_heads.keys() == ema_heads.keys() and raw_heads
    assert all(not torch.equal(raw_heads[k], ema_heads[k]) for k in raw_heads if raw_heads[k].is_floating_point())


def test_text_loss_false_with_a_conversations_dataset_is_ignored_with_a_warning(ckpt, monkeypatch, tmp_path, capsys):
    dataset = tmp_path / 'dataset.toml'
    dataset.write_text("[[directory]]\nconversations = 'x.jsonl'\n")
    path, _ = ckpt
    config = {'model': {'type': 'beers', 'transformer_path': str(path), 'dtype': torch.float32, 'text_loss': False},
              'optimizer': {'lr': 1e-4}, 'reentrant_activation_checkpointing': False, 'dataset': str(dataset)}
    monkeypatch.setattr('transformers.AutoTokenizer', fx.FakeTokenizer, raising=False)
    pipe = beers.BeersPipeline(config)
    assert pipe.has_text_loss is True and 'text_loss = false is ignored' in capsys.readouterr().out
    config['dataset'] = str(tmp_path / 'missing.toml')
    with pytest.raises(OSError):
        beers.BeersPipeline(config)


def test_an_evaluation_pass_never_drops_prompts_and_repeats_exactly(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, cfg_drop_rate=0.99, generation_instruction=True)
    batch = {'latents': u8(4, 3, 64, 64), 'caption': ['a cat', 'b dog', 'c bird', 'd fox'], 'mask': None}

    def build(seed):
        torch.manual_seed(seed)
        random.seed(seed)
        features, label = pipe.prepare_inputs(dict(batch), timestep_quantile=0.5)
        return features, label

    a, b = build(0), build(0)
    assert all(torch.equal(x, y) for x, y in zip(a[0], b[0])) and torch.equal(a[1][0], b[1][0])
    assert all(len(set(row)) > 1 for row in a[0][0].tolist())
    ids = a[0][0]
    assert (ids[:, 0] == bm.IM_START_ID).all()


def test_an_image_without_a_second_reference_is_an_edit_with_the_first(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    targets, first, second = u8(2, 3, 64, 64), u8(2, 3, 32, 64, seed=1), u8(3, 64, 32, seed=2)
    seen = []
    real = bd.editing_item

    def spy(enc, target, references, *args, **kwargs):
        seen.append([tuple(r.shape) for r in references])
        return real(enc, target, references, *args, **kwargs)

    monkeypatch.setattr(bd, 'editing_item', spy)
    batch = {'latents': targets, 'caption': ['red', 'blue'], 'mask': None, 'control_latents': [first[0], first[1]],
             'control_latents_2': [second, None]}
    features, label = pipe.prepare_inputs(batch)
    assert seen == [[(3, 32, 64), (3, 64, 32)], [(3, 32, 64)]]
    # the batch runs, the image with one reference padded next to the one with two
    with torch.no_grad():
        pred, _, _ = fx.run_layers(pipe.to_layers(), features)
    assert pred.shape[0] == 2 and torch.isfinite(pred).all()


def test_the_pixels_of_a_reference_an_image_lacks_are_none(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    images = torch.rand(2, 3, 64, 64)
    result = pipe.get_call_vae_fn(None)(images, [[torch.rand(3, 32, 64), torch.rand(3, 64, 32)], [torch.rand(3, 32, 64), None]])
    assert result['control_latents_2'][1] is None and result['control_latents_2'][0].dtype == torch.uint8
    assert all(c.dtype == torch.uint8 for c in result['control_latents'])


def test_a_micro_batch_drops_the_padding_of_the_others(ckpt, monkeypatch):
    path, _ = ckpt
    pipe = fx.make_pipeline(path, monkeypatch, text_loss=True)
    items = gen_items(pipe, [(64, 96), (64, 96)], ['a', 'a much longer caption than the first'], [0.4, 0.9])
    features, _ = bd.collate(items)
    for i, item in enumerate(items):
        padded = tuple(t[i:i + 1] for t in features)
        trimmed = pipe.trim_micro_batch(padded)
        assert trimmed[0].shape[1] == len(item.seq) and (trimmed[0] is padded[0]) == (i == 1)
        for ours, alone in zip(trimmed, bd.collate([item])[0], strict=True):
            assert torch.equal(ours, alone) and ours.is_contiguous()
