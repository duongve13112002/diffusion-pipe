"""RowsOfAnyLength (models/base.py): prompts of several lengths, with and without pictures, in one forward of MOSS-Image's,
MiniMax H3's and P-H3-Image's text encoders give what each gives alone."""

import base64
import json
import types

import pytest
import safetensors.torch
import torch
import torch.nn.functional as F

import comfy.ops
import comfy.sd1_clip
import comfy.text_encoders.minimax as minimax
import comfy.text_encoders.qwen3vl as qwen3vl
from comfy.text_encoders import qwen35

import models.base
from models import minimax_h3_image, moss_image, p_h3_image
from models.base import RowsOfAnyLength

VISION = dict(hidden_size=32, num_heads=2, intermediate_size=48)
# Text of 5, 64, 65, 130 and 31 tokens (the delta rule works in chunks of 64), with 0, 1, 2, 0 and 1 pictures.
TEXT = [(5,), (20, 44), (3, 7, 55), (130,), (3, 28)]


def rows():
    draw = torch.Generator().manual_seed(1)
    sizes = iter([(96, 128), (64, 64), (128, 96), (160, 64)])
    result = []
    for parts in TEXT:
        row = []
        for i, n in enumerate(parts):
            if i:
                row.append(({'type': 'image', 'data': torch.rand(1, *next(sizes), 3, generator=draw)}, 1.0))
            row += [(token, 1.0) for token in torch.randint(0, 150000, (n,), generator=draw).tolist()]
        result.append(row)
    return result


@pytest.fixture(params=['moss_image', 'minimax_h3', 'p_h3_image'])
def encoder(request, monkeypatch):
    small = dict(hidden_size=64, intermediate_size=96, num_attention_heads=2, num_key_value_heads=1)
    if request.param == 'moss_image':
        monkeypatch.setitem(qwen35.QWEN35_MODELS, 'qwen35_9b', dict(
            small, vocab_size=248320, num_hidden_layers=4, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, lm_head=False,
            layer_types=['linear_attention'] * 3 + ['full_attention'], vision=dict(VISION, depth=2)))
        cls = moss_image.MossImageVisionClipModel
    else:
        for name in qwen3vl.QWEN3VL_VISION:
            monkeypatch.setitem(qwen3vl.QWEN3VL_VISION, name, dict(VISION, depth=4, deepstack_visual_indexes=[0, 1, 2]))
        monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, 'num_heads', 2)
        monkeypatch.setattr(qwen3vl, 'QWEN3VL_CONFIGS', {
            name: (lambda config: lambda **kwargs: config(**{**kwargs, **small, 'vocab_size': 152000, 'num_hidden_layers': 5}))(config)
            for name, config in qwen3vl.QWEN3VL_CONFIGS.items()})
        monkeypatch.setattr(minimax, 'PH3_IMAGE_HIDDEN_STATES', [1, 2, 3, 4, 5])
        cls = minimax.MiniMaxH3ClipModel if request.param == 'minimax_h3' else minimax.PH3ImageClipModel
    assert issubclass(cls, RowsOfAnyLength)
    model = cls(dtype=torch.float32)
    torch.manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim > 1:
                p.copy_(torch.randn_like(p) * (1.0 if 'embed' in name else 1.5 / p.shape[-1] ** 0.5))
            else:
                p.copy_(('norm' in name or 'std' in name) + 0.1 * torch.randn_like(p))
    model.param = request.param
    return model


@torch.inference_mode()
def encode(model, prompts):
    """[(embedding, token tags or None)] of each prompt."""
    z, _, extra = model.encode_token_weights(prompts)
    tags = extra.get('minimax_token_tags')
    for mask, n in zip(extra['attention_mask'], extra['row_lengths']):
        assert mask.tolist() == [1] * n + [0] * (len(mask) - n)
    return [(z[i, :n], None if tags is None else tags.expand(len(z), -1)[i, :n]) for i, n in enumerate(extra['row_lengths'])]


def errors(got, expected):
    return [((a - b).norm() / b.norm()).item() for (a, _), (b, _) in zip(got, expected)]


def test_a_prompt_gives_the_same_with_others_as_alone(encoder):
    prompts = rows()
    alone = [encode(encoder, [row])[0] for row in prompts]
    pictures = [0, 12, 4 + 12, 0, 10]
    assert [len(row) for row, _ in alone] == [sum(parts) + n for parts, n in zip(TEXT, pictures)]
    together = encode(encoder, prompts)
    assert max(errors(together, alone)) < 1e-5
    if encoder.param != 'moss_image':
        assert [tags.tolist() for _, tags in together] == [tags.tolist() for _, tags in alone]
        assert 0 in alone[2][1] and 0 not in alone[3][1]
    # Prompts without a picture take ComfyUI's own path, padded.
    text = [prompts[0], prompts[3]]
    assert max(errors(encode(encoder, text), [alone[0], alone[3]])) < 1e-5


def test_what_would_change_a_prompt_is_seen(encoder, monkeypatch):
    prompts = rows()
    alone = [encode(encoder, [row])[0] for row in prompts]

    def broken(**patches):
        with monkeypatch.context() as patch:
            for name, value in patches.items():
                patch.setattr(models.base, name, value)
            return errors(encode(encoder, prompts), alone)
    # Every row at the positions of a text without pictures: the rows with pictures change.
    no_positions = broken(qwen2vl_mrope_position_ids=lambda info, length, device: None)
    assert min(no_positions[1], no_positions[2], no_positions[4]) > 1e-3 and max(no_positions[0], no_positions[3]) < 1e-5
    # Padding on the left.
    left = types.SimpleNamespace(pad=lambda x, pad: F.pad(x, (*pad[:-2], pad[-1], pad[-2])))
    lengths = [len(row) for row, _ in alone]
    with monkeypatch.context() as patch:
        patch.setattr(models.base, 'F', left)
        with torch.inference_mode():
            z, _, _ = encoder.forward([[token for token, _ in row] for row in prompts])
    moved = [((z[i, max(lengths) - n:] - alone[i][0]).norm() / alone[i][0].norm()).item() for i, n in enumerate(lengths)]
    assert max(moved) > 1e-2 and moved[lengths.index(max(lengths))] < 1e-5


def test_the_inner_states_of_the_vision_tower_go_to_their_own_rows(encoder, monkeypatch):
    if encoder.param == 'moss_image':
        pytest.skip('Qwen3.5 has none')
    prompts = rows()
    alone = [encode(encoder, [row])[0] for row in prompts]
    forward = type(encoder.transformer).forward

    def swapped(self, *args, deepstack_embeds=None, **kwargs):
        return forward(self, *args, deepstack_embeds=[state.flip(0) for state in deepstack_embeds], **kwargs)
    monkeypatch.setattr(type(encoder.transformer), 'forward', swapped)
    found = errors(encode(encoder, prompts), alone)
    assert min(found[1], found[2], found[4]) > 1e-3 and max(found[0], found[3]) < 1e-5


class Clip:
    """What the pipelines use of comfy.sd.CLIP."""

    def __init__(self, tokenizer, model, name):
        self.tokenizer, self.model = tokenizer, model
        self.cond_stage_model = types.SimpleNamespace(clip=name)
        self.forwards = []

    def tokenize(self, text, **kwargs):
        return self.tokenizer.tokenize_with_weights(text, **kwargs)

    def encode_from_tokens_scheduled(self, tokens):
        (prompts,) = tokens.values()
        self.forwards.append(len(prompts))
        z, _, extra = self.model.encode_token_weights(prompts)
        return [[z, extra]]


@pytest.mark.parametrize('encoder', ['minimax_h3', 'p_h3_image'], indirect=True)
def test_the_edit_prompts_of_a_batch_take_one_forward(encoder, monkeypatch):
    if encoder.param == 'minimax_h3':
        module, cls = minimax_h3_image, minimax_h3_image.MiniMaxH3ImagePipeline
        clip = Clip(minimax.MiniMaxH3Tokenizer(), encoder, 'qwen3vl_32b')
    else:
        module, cls = p_h3_image, p_h3_image.PH3ImagePipeline
        clip = Clip(minimax.PH3ImageTokenizer(), encoder, 'qwen3vl_4b')
    draw = torch.Generator().manual_seed(2)
    images = {name: torch.rand(1, h, w, 3, generator=draw) for name, h, w in [('a', 64, 96), ('b', 128, 64), ('c', 96, 96)]}
    monkeypatch.setattr(module, 'load_vision_image', images.__getitem__)
    pipe = cls.__new__(cls)
    pipe.config = {}
    pipe.model_config = {'cache_text_embeddings': False}
    pipe.dtype, pipe.text_encoders, pipe.edit_prompt_prefix = torch.float32, [clip], False
    fn = pipe.get_call_text_encoder_fn(clip)
    captions = ['make it red', 'a much longer request about the sky, the sea and the hills behind the house', '', 'swap them']
    files = ['a', ['b', 'c'], ['a'], None]
    batch = fn(captions, [False] * 4, files)
    assert clip.forwards == [4]
    for i, (caption, paths) in enumerate(zip(captions, files)):
        row = fn([caption], [False], [paths] if paths else [[]])
        for key in ('text_embeds_0', 'attention_mask_0', 'token_tags_0'):
            assert batch[key][i].shape == row[key][0].shape and batch[key][i].dtype == row[key][0].dtype
        assert torch.equal(batch['token_tags_0'][i], row['token_tags_0'][0])
        assert (batch['text_embeds_0'][i] - row['text_embeds_0'][0]).norm() < 1e-5 * row['text_embeds_0'][0].norm()
    # The tokens of the pictures count: these do not fit one forward together.
    clip.forwards.clear()
    pipe.edit_groups.max_tokens = 20
    fn(captions, [False] * 4, files)
    assert sorted(clip.forwards) == [1] * 4


def tiny(monkeypatch, name):
    """(pipeline class, tokenizer, text encoder) of a model whose encoder ComfyUI loads, a few small layers of it."""
    from comfy.text_encoders import flux, ideogram4, krea2, llama, qwen_image21, z_image
    from models.flux2 import Flux2Pipeline
    from models.ideogram4 import Ideogram4Pipeline
    from models.krea2 import Krea2Pipeline
    from models.minimax_h3 import MinimaxH3Pipeline
    from models.qwen_image21 import QwenImage21Pipeline
    from models.z_image import ZImagePipeline
    small = dict(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2)
    for cls in (llama.Qwen3_4B, llama.Qwen3_8B):
        init = cls.__init__
        monkeypatch.setattr(cls, '__init__', lambda self, config, *args, init=init, **kwargs: init(
            self, {**config, **small}, *args, **kwargs))
    for vision in qwen3vl.QWEN3VL_VISION:
        monkeypatch.setitem(qwen3vl.QWEN3VL_VISION, vision, dict(VISION, depth=4, deepstack_visual_indexes=[0, 1, 2]))
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, 'num_heads', 2)
    monkeypatch.setattr(qwen3vl, 'QWEN3VL_CONFIGS', {
        key: (lambda config: lambda **kwargs: config(**{**kwargs, **small}))(config) for key, config in qwen3vl.QWEN3VL_CONFIGS.items()})
    return {
        'z_image': (ZImagePipeline, z_image.ZImageTokenizer, z_image.ZImageTEModel),
        'krea2': (Krea2Pipeline, krea2.Krea2Tokenizer, krea2.Krea2TEModel),
        'qwen_image21': (QwenImage21Pipeline, qwen_image21.QwenImage21Tokenizer, qwen_image21.QwenImage21TEModel),
        'flux2': (Flux2Pipeline, flux.KleinTokenizer, flux.klein_te()),
        'ideogram4': (Ideogram4Pipeline, ideogram4.Ideogram4Tokenizer, ideogram4.Ideogram4TEModel),
        'minimax_h3': (MinimaxH3Pipeline, minimax.MiniMaxH3Tokenizer, minimax.te()),
    }[name]


@pytest.mark.parametrize('name', ['z_image', 'krea2', 'qwen_image21', 'flux2', 'ideogram4', 'minimax_h3'])
def test_the_captions_of_a_batch_give_what_each_gives_alone(name, monkeypatch):
    cls, tokenizer, encoder = tiny(monkeypatch, name)
    model = encoder(dtype=torch.float32)
    torch.manual_seed(3)
    with torch.no_grad():
        for key, p in model.named_parameters():
            if p.ndim > 1:
                p.copy_(torch.randn_like(p) * (1.0 if 'embed' in key else 1.5 / p.shape[-1] ** 0.5))
            else:
                p.copy_(('norm' in key or 'std' in key) + 0.1 * torch.randn_like(p))
    clip = Clip(tokenizer(), model, name)
    tokenized = []
    tokenize = clip.tokenize
    clip.tokenize = lambda text, **kwargs: tokenized.append(text) or tokenize(text, **kwargs)
    clip.encode_from_tokens_scheduled = lambda tokens: [[(out := model.encode_token_weights(tokens))[0], *out[2:]]]
    pipe = cls.__new__(cls)
    pipe.config = pipe.model_config = {'dtype': torch.float32}
    pipe.dtype, pipe.text_encoders, pipe._warned_long_captions = torch.float32, [clip], True
    fn = pipe.get_call_text_encoder_fn(clip)
    inner = getattr(clip.tokenizer, clip.tokenizer.clip)
    least = inner.min_length
    captions = ['a cat', 'a red house by the lake, with "HELLO" written on it, ' * 3, '', 'x ' * 90]

    def rows(result):
        for z, mask in zip(result['text_embeds_0'], result['attention_mask_0']):
            yield z[mask.bool()]
    alone = [next(rows(fn([caption], [False]))) for caption in captions]
    tokenized.clear()
    together = list(rows(fn(captions, [False] * 4)))
    for got, expected in zip(together, alone, strict=True):
        # Nothing is left of '' without a template (MiniMax H3).
        assert got.shape == expected.shape and (got - expected).norm() <= 1e-5 * expected.norm()
    assert (alone[1][-4:] - alone[3][-4:]).norm() > 0.1 * alone[1][-4:].norm()
    # Tokenized once each, and an encoder that fails leaves the tokenizer as it was.
    assert [text.strip() for text in tokenized] == [text.strip() for text in captions]
    monkeypatch.setattr(clip, 'encode_from_tokens_scheduled', lambda tokens: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        fn(captions, [False] * 4)
    assert inner.min_length == least


def test_flux2_32b_captions_of_a_batch_give_what_each_gives_alone(tmp_path, monkeypatch):
    from comfy.text_encoders import flux, llama
    from models.flux2 import Flux2Pipeline
    # FLUX.2's Mistral tokenizer is read from the checkpoint: one of single bytes here.
    specials = (['<unk>', '<s>', '</s>', '[INST]', '[/INST]'] + [f'<r{n}>' for n in range(5, 11)] + ['<pad>']
                + [f'<r{n}>' for n in range(12, 17)] + ['[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]'])
    tekken = json.dumps({
        'config': {'default_num_special_tokens': 1000, 'default_vocab_size': 1256, 'pattern': '.'},
        'vocab': [{'rank': n, 'token_bytes': base64.b64encode(bytes([n])).decode()} for n in range(256)],
        'special_tokens': [{'rank': n, 'token_str': token} for n, token in enumerate(specials)]}).encode()
    init = llama.Mistral3Small24B.__init__
    small = dict(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, vocab_size=1300)
    monkeypatch.setattr(llama.Mistral3Small24B, '__init__',
                        lambda self, config, *args, **kwargs: init(self, {**config, **small}, *args, **kwargs))

    def load():
        torch.manual_seed(3)
        model = flux.flux2_te(pruned=True)(dtype=torch.float32)
        with torch.no_grad():
            for key, p in model.named_parameters():
                if p.ndim > 1:
                    p.copy_(torch.randn_like(p) * (1.0 if 'embed' in key else 1.5 / p.shape[-1] ** 0.5))
                else:
                    p.copy_(('norm' in key) + 0.1 * torch.randn_like(p))
        data = {'tekken_model': torch.frombuffer(bytearray(tekken), dtype=torch.uint8)}
        clip = Clip(flux.Flux2Tokenizer(tokenizer_data=data), model, 'mistral3_24b')
        clip.cond_stage_model = model
        clip.encode_from_tokens_scheduled = lambda tokens: [[(out := model.encode_token_weights(tokens))[0], *out[2:]]]
        return clip

    # The pipeline's own __init__, which changes how the encoder of the 32B pads, around a stand-in for what reads files.
    checkpoint = tmp_path / 'transformer.safetensors'
    safetensors.torch.save_file({'img_in.weight': torch.zeros(6144, 1)}, checkpoint)
    wrapper = types.SimpleNamespace(_load_fn=load)

    def loaded(self, config):
        self.config = config
        self.model_config, self.dtype, self.text_encoders = config['model'], torch.float32, [wrapper]
        self._warned_long_captions = True
    monkeypatch.setattr(models.base.ComfyPipeline, '__init__', loaded)
    pipe = Flux2Pipeline({'model': {'diffusion_model': str(checkpoint), 'dtype': torch.float32}})
    captions = ['a cat', 'a much longer caption about a red house by the lake ' * 3, '', 'x ' * 90]

    def rows(clip, chosen):
        pipe.text_encoders = [clip]
        result = pipe.get_call_text_encoder_fn(clip)(chosen, [False] * len(chosen))
        # As get_conds reads them: the first rows, as many as the mask counts.
        return [z[:int(mask.sum())] for z, mask in zip(result['text_embeds_0'], result['attention_mask_0'])]
    clip = wrapper._load_fn()
    alone = [rows(clip, [caption])[0] for caption in captions]
    for got, expected in zip(rows(clip, captions), alone, strict=True):
        assert got.shape == expected.shape and (got - expected).norm() <= 1e-5 * expected.norm()
    assert (alone[1][-4:] - alone[3][-4:]).norm() > 0.1 * alone[1][-4:].norm()
    # As ComfyUI loads it, the padding cannot be told from the caption.
    assert [len(got) for got in rows(load(), captions)] != [len(expected) for expected in alone]
