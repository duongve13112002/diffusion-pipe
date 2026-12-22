"""models/beers_data.py: image sizing, conversation rows, the noise schedule and loss weights of a training sample, and
the micro-batches built from them."""

import json
import random

import pytest
import torch
from PIL import Image

from models import beers_data as bd
from models import beers_modeling as bm
from models import beers_sequence as bs
from test.test_beers_sequence import CharTokenizer


@pytest.fixture
def enc():
    return bs.Encoder(CharTokenizer())


def u8(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 255, shape, dtype=torch.uint8, generator=g)


@pytest.mark.parametrize('size', [(224, 224), (100, 300), (4000, 4000), (10, 10), (1080, 1920), (500, 37)])
def test_smart_resize_keeps_the_shape_inside_the_pixel_budget(size):
    h, w = bd.smart_resize(*size)
    assert h % 32 == 0 and w % 32 == 0 and h >= 32 and w >= 32
    assert h * w <= 1048576
    if size[0] * size[1] >= 50176 // 4 and min(size) >= 64:
        assert h * w >= 50176 - 32 * (h + w)
        assert abs((h / w) / (size[0] / size[1]) - 1) < 0.35


def test_smart_resize_leaves_a_fitting_image():
    assert bd.smart_resize(224, 224) == (224, 224)
    assert bd.smart_resize(4000, 4000) == (1024, 1024)


def test_load_image_has_the_size_of_smart_resize(tmp_path):
    Image.new('RGBA', (300, 170), (10, 20, 30, 0)).save(tmp_path / 'a.png')
    image = bd.load_image(tmp_path / 'a.png', 50176, 1048576)
    assert image.dtype == torch.uint8 and image.shape[0] == 3
    assert tuple(image.shape[-2:]) == bd.smart_resize(170, 300, 32, 50176, 1048576)


def test_rows_with_placeholders_and_with_none():
    row = {'images': ['a.png'], 'conversations': [{'from': 'human', 'value': 'look <image> now'},
                                                   {'from': 'gpt', 'value': 'ok'}]}
    kind, fragments, images = bd.parse_row(row, 'x')
    assert kind == 'chat' and images == ['a.png']
    assert [f[0] for f in fragments] == ['text', 'image', 'text', 'text'] and fragments[-1][2] is True
    row = {'images': ['a.png', 'b.png'], 'messages': [{'role': 'user', 'content': 'compare'},
                                                       {'role': 'assistant', 'content': 'same'}]}
    _, fragments, _ = bd.parse_row(row, 'x')
    assert [f[0] for f in fragments][:3] == ['image', 'image', 'text']


@pytest.mark.parametrize('row, message', [
    ({'conversations': []}, 'needs'),
    ({'images': ['a'], 'conversations': [{'from': 'human', 'value': 'x'}, {'from': 'gpt', 'value': 'y <image>'}]},
     'assistant message'),
    ({'images': ['a'], 'conversations': [{'from': 'human', 'value': '<image><image>'}, {'from': 'gpt', 'value': 'y'}]},
     'placeholders'),
    ({'conversations': [{'from': 'human', 'value': 'only a question'}]}, 'no assistant text'),
    ({'conversations': [{'from': 'robot', 'value': 'x'}]}, 'role'),
])
def test_bad_rows_are_refused_with_where(row, message):
    with pytest.raises(ValueError, match=message):
        bd.parse_row(row, 'file line 3')


def test_sigma_distribution_and_bounds():
    settings = bd.BuildSettings()
    sigma = bd.draw_sigmas(20000, settings, generator=torch.Generator().manual_seed(0))
    assert sigma.min() >= bm.SIGMA_MIN and sigma.max() <= 1.0
    logit = torch.logit(sigma.clamp(1e-4, 1 - 1e-4))
    assert logit.mean().item() == pytest.approx(0.8, abs=0.03) and logit.std().item() == pytest.approx(0.8, abs=0.03)
    median = bd.draw_sigmas(1, settings, quantile=0.5)
    assert median.item() == pytest.approx(torch.sigmoid(torch.tensor(0.8)).item())
    low = bd.draw_sigmas(1, settings, quantile=0.1)
    assert low.item() < median.item()


def test_noise_scale_follows_the_token_count():
    settings = bd.BuildSettings()
    assert bd.noise_scale(256, settings) == 1.0
    assert bd.noise_scale(1024, settings) == pytest.approx(2.0)
    assert bd.noise_scale(10 ** 6, settings) == 4.0


def test_loss_weights_follow_the_nearest_grid_sigma():
    assert bd.grid_sigma(1.0) == 1.0
    assert bd.grid_sigma(0.5) == pytest.approx(0.5, abs=1e-3)
    w = bd.target_weights(0.5, 6, 1.0)
    assert w.shape == (6,) and w.sum().item() == pytest.approx(1.0 / bd.grid_sigma(0.5) ** 2, rel=1e-5)
    assert bd.target_weights(0.01, 4, 1.0).sum().item() == pytest.approx(1.0 / 0.05 ** 2, rel=1e-5)
    assert bd.target_weights(1.0, 4, 1.0).sum().item() == 0
    assert bd.target_weights(0.5, 6, 3.0).sum().item() == pytest.approx(3 * w.sum().item())


def test_generation_item_noises_the_image_at_its_sigma(enc):
    settings = bd.BuildSettings(cfg_drop_rate=0.0, instruction=False)
    image = u8(3, 64, 96)
    torch.manual_seed(0)
    item = bd.generation_item(enc, image, 'cat', settings, 0.6, random.Random(0))
    assert item.gen == 0 and item.times == [600.0] and item.x0.shape == (24, 768)
    clean = bm.pixels_to_tokens(bd.to_unit(image)[None])[0]
    assert torch.equal(item.x0, clean)
    vit = bm.tokens_to_vit_input(item.x0[None], 4, 6)
    assert item.pixels[0].shape == vit.shape and not torch.equal(item.pixels[0], vit)
    scale = bd.noise_scale(24, settings)
    noise = (item.pixels[0] - 0.4 * vit) / (0.6 * scale)
    assert noise.mean().abs() < 0.1 and noise.std() == pytest.approx(1.0, abs=0.1)


def test_cfg_drop_gives_the_bare_block(enc):
    settings = bd.BuildSettings(cfg_drop_rate=1.0 - 1e-9)
    item = bd.generation_item(enc, u8(3, 32, 32), 'cat', settings, 0.5, random.Random(0))
    assert item.seq.ids[0] == bm.BOI_ID and len(item.seq.blocks) == 1


def test_edit_items_place_references_by_placeholder(enc):
    assert bd.edit_items('make it blue', [(2, 2)]) == [('image', (2, 2)), ('text', 'make it blue')]
    assert bd.edit_items('<image> and <image> merged', [(2, 2), (4, 2)]) == [
        ('image', (2, 2)), ('text', 'and'), ('image', (4, 2)), ('text', 'merged')]
    assert bd.edit_items('<image> one only', [(2, 2), (4, 2)]) == [
        ('image', (2, 2)), ('image', (4, 2)), ('text', 'one only')]


def test_editing_item_blocks_times_and_target(enc):
    settings = bd.BuildSettings(editing_cfg_drop_rate=0.0)
    item = bd.editing_item(enc, u8(3, 64, 64), [u8(3, 32, 64, seed=1)], 'x', settings, 0.4, random.Random(0))
    assert [b.kind for b in item.seq.blocks] == [bs.REF, bs.NOISE, bs.CLEAN]
    assert item.times == [0.0, 400.0, 0.0] and item.gen == 1
    assert [p.shape[0] for p in item.pixels] == [8, 16, 16]
    assert item.weights.sum() > 0


def test_sampling_item_branches(enc):
    tokens = torch.randn(1, 24, 768)
    full = bd.sampling_item(enc, tokens, (4, 6), 0.7, 'a cat', 'Draw: ')
    bare = bd.sampling_item(enc, tokens, (4, 6), 0.7, 'a cat', 'Draw: ', drop='all')
    assert bare.seq.ids == [bm.BOI_ID, bm.TIME_TOKEN_ID] + [bm.IMG_PAD_ID] * 6 + [bm.EOI_ID]
    assert len(full.seq) > len(bare.seq) and full.times == [700.0] and full.gen == 0
    ref = u8(3, 32, 32)
    cond = bd.sampling_item(enc, tokens, (4, 6), 0.7, 'edit', references=[ref])
    image_only = bd.sampling_item(enc, tokens, (4, 6), 0.7, 'edit', references=[ref], drop='text')
    none = bd.sampling_item(enc, tokens, (4, 6), 0.7, 'edit', references=[ref], drop='all')
    assert [b.kind for b in cond.seq.blocks] == [bs.REF, bs.NOISE]
    assert [b.kind for b in image_only.seq.blocks] == [bs.REF, bs.NOISE] and len(image_only.seq) < len(cond.seq)
    assert [b.kind for b in none.seq.blocks] == [bs.NOISE]
    assert cond.gen == 1 and none.gen == 0


def test_collate_pads_and_keeps_every_tensor_batch_first(enc):
    settings = bd.BuildSettings(cfg_drop_rate=0.0)
    items = [bd.generation_item(enc, u8(3, 64, 96, seed=i), 'x' * (i * 7 + 1), settings, 0.5, random.Random(i))
             for i in range(3)]
    features, (x0, weights) = bd.collate(items)
    ids, pos, mask, pixels, grid, times, ce, gen_idx, gen_hw, gen_block = features
    length = max(len(i.seq) for i in items)
    assert ids.shape == (3, length) and pos.shape == (3, 3, length) and mask.shape == (3, 1, length, length)
    assert mask.dtype == torch.bool and ce.shape == (3, 0)
    assert grid.tolist() == [[[1, 4, 6]]] * 3 and times.shape == (3, 1)
    assert gen_idx.shape == (3, 6) and gen_hw.tolist() == [[4, 6]] * 3 and gen_block.tolist() == [0, 0, 0]
    assert x0.shape == (3, 24, 768) and weights.shape == (3, 24)
    short = min(items, key=lambda i: len(i.seq))
    b = items.index(short)
    assert (ids[b, len(short.seq):] == bd.PAD_ID).all()
    assert mask[b, 0, len(short.seq):, len(short.seq):].diagonal().all()
    assert not mask[b, 0, :len(short.seq), len(short.seq):].any()


def test_collate_refuses_mixed_targets_and_sizes(enc):
    settings = bd.BuildSettings(cfg_drop_rate=0.0)
    gen = bd.generation_item(enc, u8(3, 64, 96), 'x', settings, 0.5, random.Random(0))
    chat = bd.conversation_item(enc, {'text': 'abc'}, bd.DataSettings())
    with pytest.raises(ValueError, match='mixes'):
        bd.collate([gen, chat])
    other = bd.generation_item(enc, u8(3, 32, 32), 'x', settings, 0.5, random.Random(0))
    with pytest.raises(ValueError, match='one size'):
        bd.collate([gen, other])


def test_a_batch_without_target_has_one_dummy_label_row(enc):
    item = bd.conversation_item(enc, {'text': 'hello'}, bd.DataSettings())
    features, (x0, weights) = bd.collate([item])
    assert x0.shape == (1, 1, 768) and weights.shape == (1, 1) and features[7].shape == (1, 0)
    assert (features[6] != -100).any()


def test_conversation_source_reads_rows_lazily_and_windows_long_text(tmp_path):
    images = tmp_path / 'i.png'
    Image.new('RGB', (64, 64)).save(images)
    rows = [{'text': 'x' * 25}, {'images': ['i.png'], 'conversations': [{'from': 'human', 'value': '<image> q'},
                                                                        {'from': 'gpt', 'value': 'a'}]}]
    file = tmp_path / 'rows.jsonl'
    file.write_text('\n'.join(json.dumps(r) for r in rows) + '\n\n')
    settings = bd.DataSettings(text_chunk_chars=10)
    bucket = bd.ConversationBucket({'conversations': str(file)}, {}, settings)
    assert len(bucket.entries) == 3 + 1
    bucket.post_init(0, {None: 2}, 0, 1)
    assert len(bucket) == 2
    seen = [s for k in range(len(bucket)) for s in bucket[k]]
    texts = sorted(len(s['conversation']['text']) for s in seen if 'text' in s['conversation'])
    assert texts == [5, 10, 10]
    chat = next(s for s in seen if 'fragments' in s['conversation'])
    assert chat['conversation']['images'][0].dtype == torch.uint8
    bucket.set_pixels_needed(False)
    chat = next(s for k in range(len(bucket)) for s in bucket[k] if 'fragments' in s['conversation'])
    assert chat['conversation']['images'] == [None] and chat['conversation']['sizes'][0] == (224, 224)


def test_a_missing_conversation_file_or_an_empty_one_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        bd.ConversationBucket({'conversations': str(tmp_path / 'none.jsonl')}, {}, bd.DataSettings())
    (tmp_path / 'e.jsonl').write_text('\n')
    with pytest.raises(ValueError, match='no rows'):
        bd.ConversationBucket({'conversations': str(tmp_path / 'e.jsonl')}, {}, bd.DataSettings())


@pytest.mark.parametrize('repeats, rows', [(1, 4), (0.5, 2), (2.5, 10)])
def test_num_repeats_may_be_fractional_as_for_image_directories(tmp_path, repeats, rows):
    file = tmp_path / 'rows.jsonl'
    file.write_text('\n'.join(json.dumps({'text': f'row {i}'}) for i in range(4)) + '\n')
    bucket = bd.ConversationBucket({'conversations': str(file), 'num_repeats': repeats}, {}, bd.DataSettings())
    bucket.post_init(0, {None: 1}, 0, 1)
    assert len(bucket.order) == rows
