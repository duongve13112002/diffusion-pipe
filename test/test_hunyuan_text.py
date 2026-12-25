"""HunyuanVideo and HunyuanVideo 1.5 encode a batch with one forward for its videos and one for its images: the templates
of the two kinds have different lengths, and what is cut off in front of a caption belongs to its own kind. HunyuanImage's
two encoders give each caption of a batch what it gets alone."""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import transformers

from utils.text_encoding import TextEncodingOnTheFly

transformers.logging.set_verbosity_error()

CAPTIONS = ['a cat', 'a longer caption about a red house by the lake ' * 2, '', 'a sign that says "OPEN"', 'a dog in the rain']


def randomised(model, *whole):
    """Weights that let every token reach every other one."""
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=generator)
            embedding = any(part in name for part in ('embed', 'shared', 'relative'))
            p.copy_(noise * (1.0 if embedding else 1.5 / p.shape[-1] ** 0.5) if p.ndim > 1 else ('norm' in name) + 0.1 * noise)
    return model.eval()


def difference(a, b):
    return float((a - b).norm() / b.norm())


class Letters:
    def __call__(self, text, max_length, **unused):
        rows = [[ord(c) % 90 + 5 for c in t][:max_length] for t in ([text] if isinstance(text, str) else text)]
        ids, mask = torch.zeros(len(rows), max_length, dtype=torch.long), torch.zeros(len(rows), max_length, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, :len(row)] = 1
        return transformers.BatchEncoding({'input_ids': ids, 'attention_mask': mask})


@pytest.fixture
def hunyuan_video(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    if 'pynvml' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'pynvml', MagicMock())
    from models.hunyuan_video import HunyuanVideoPipeline  # puts hyvideo on the path
    from hyvideo.text_encoder import TextEncoder
    from hyvideo.diffusion.pipelines.pipeline_hunyuan_video import HunyuanVideoPipeline as Original
    forwards = []

    def text_encoder(model, **attributes):
        te = TextEncoder.__new__(TextEncoder)
        torch.nn.Module.__init__(te)
        te.model = randomised(model)
        te.model.register_forward_pre_hook(
            lambda module, args, kwargs: forwards.append(tuple(kwargs['input_ids'].shape)), with_kwargs=True)
        settings = dict(dtype=torch.float32, tokenizer=Letters(), max_length=20, use_attention_mask=True, reproduce=True,
                        hidden_state_skip_layer=None, apply_final_norm=False, use_template=False, use_video_template=False)
        for name, value in {**settings, **attributes}.items():
            setattr(te, name, value)
        return te

    small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, vocab_size=100)
    llm = text_encoder(
        transformers.LlamaModel(transformers.LlamaConfig(**small, num_key_value_heads=2)), hidden_state_skip_layer=1,
        output_key='last_hidden_state', use_template=True, use_video_template=True,
        prompt_template={'template': '<image>' * 2 + '{}', 'crop_start': 14},
        prompt_template_video={'template': '<video!>' * 3 + '{}', 'crop_start': 24})
    clip = text_encoder(transformers.CLIPTextModel(transformers.CLIPTextConfig(
        **small, max_position_embeddings=20, bos_token_id=1, eos_token_id=2)), output_key='pooler_output')
    pipe = HunyuanVideoPipeline.__new__(HunyuanVideoPipeline)
    inner = Original.__new__(Original)
    inner.__dict__.update(transformer=None)
    pipe.__dict__.update(diffusers_pipeline=inner, text_encoder=llm, text_encoder_2=clip, max_text_length_video=124,
                         max_text_length_image=114)
    return pipe, forwards


KINDS = {'mixed': [True, False, True, False, False], 'videos': [True] * 5, 'images': [False] * 5}


@pytest.mark.parametrize('kinds', KINDS)
def test_hunyuan_video_runs_once_for_each_kind(hunyuan_video, kinds):
    pipe, forwards = hunyuan_video
    is_video = KINDS[kinds]
    fn = pipe.get_call_text_encoder_fn(pipe.text_encoder)
    with torch.no_grad():
        batch = fn(list(CAPTIONS), is_video)
        assert sorted(forwards) == sorted((is_video.count(kind), length) for kind, length in ((True, 124), (False, 114))
                                          if kind in is_video)
        alone = [fn([c], [v]) for c, v in zip(CAPTIONS, is_video)]
        other = [fn([c], [not v]) for c, v in zip(CAPTIONS, is_video)]
    assert batch['prompt_embeds_1'].shape == (5, 100, 32)
    for i, (own, wrong) in enumerate(zip(alone, other)):
        row, mask = batch['prompt_embeds_1'][i], batch['prompt_attention_mask_1'][i]
        assert torch.equal(mask, own['prompt_attention_mask_1'][0]) and mask.sum() == len(CAPTIONS[i])
        if mask.any():
            assert difference(row[mask.bool()], own['prompt_embeds_1'][0][mask.bool()]) < 1e-5
            # The template in front changes what follows it.
            assert difference(row[mask.bool()], wrong['prompt_embeds_1'][0][mask.bool()]) > 1e-2


def test_short_captions_count_at_hunyuan_videos_padded_length(hunyuan_video):
    encoder = TextEncodingOnTheFly.__new__(TextEncodingOnTheFly)
    encoder.model, encoder.takes_control_file = hunyuan_video[0], [False]
    assert encoder._tokens('a cat', None) == 124 and encoder._tokens('a' * 3000, None) == 1064


def test_hunyuan_videos_clip_has_no_template_and_runs_once(hunyuan_video):
    pipe, forwards = hunyuan_video
    fn = pipe.get_call_text_encoder_fn(pipe.text_encoder_2)
    with torch.no_grad():
        batch = fn(list(CAPTIONS), KINDS['mixed'])['prompt_embeds_2']
        assert forwards == [(5, 20)]
        alone = torch.cat([fn([c], [True])['prompt_embeds_2'] for c in CAPTIONS])
    assert difference(batch, alone) < 1e-5 and difference(batch.roll(1, 0), alone) > 1e-2


@pytest.fixture(scope='module')
def comfy_encoder():
    from comfy.text_encoders import hunyuan_image, hunyuan_video, llama, t5

    class Clip:
        tokenizer = hunyuan_video.HunyuanVideo15Tokenizer()

        def tokenize(self, text, **kwargs):
            return self.tokenizer.tokenize_with_weights(text, **kwargs)

        def encode_from_tokens_scheduled(self, tokens):
            self.forwards.append(len(tokens['qwen25_7b']))
            out, _, extra = self.cond_stage_model.encode_token_weights(tokens)
            return [[out, dict(extra)]]

    small = dict(hidden_size=512, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
    qwen, byt5 = llama.Qwen25_7BVLI.__init__, t5.T5.__init__
    clip = Clip()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama.Qwen25_7BVLI, '__init__', lambda model, config, *args: qwen(model, {**config, **small}, *args))
        patch.setattr(t5.T5, '__init__', lambda model, config, *args: byt5(model, {**config, 'num_layers': 2, 'd_ff': 64}, *args))
        clip.cond_stage_model = randomised(hunyuan_image.HunyuanImageTEModel(dtype=torch.float32))
    return clip


@pytest.mark.parametrize('template, kinds, forwards', [
    ('official', 'mixed', [2, 3]), ('official', 'images', [5]), ('comfyui', 'mixed', [5])])
def test_hunyuan_video_15_cuts_each_kinds_own_template(comfy_encoder, template, kinds, forwards):
    from models.hunyuan_video_15 import HunyuanVideo15Pipeline
    clip = comfy_encoder
    clip.forwards = []
    pipe = HunyuanVideo15Pipeline.__new__(HunyuanVideo15Pipeline)
    pipe.model_config = {'dtype': torch.float32, 'prompt_template': template}
    pipe.text_encoders, pipe.warn_long_captions = [clip], lambda lengths: None
    fn = pipe.get_call_text_encoder_fn(clip)
    is_video = KINDS[kinds]
    with torch.no_grad():
        batch = fn(list(CAPTIONS), is_video)
        assert clip.forwards == forwards
        alone = [fn([c], [v]) for c, v in zip(CAPTIONS, is_video)]
        other = [fn([c], [not v]) for c, v in zip(CAPTIONS, is_video)] if template == 'official' else []
    for name, mask_name in (('text_embeds', 'attention_mask'), ('byt5_embeds', 'byt5_attention_mask')):
        assert batch[name].shape[:2] == batch[mask_name].shape
        for i, own in enumerate(alone):
            mask, own_mask = batch[mask_name][i].bool(), own[mask_name][0].bool()
            assert mask.sum() == own_mask.sum()
            if mask.any():
                assert difference(batch[name][i][mask], own[name][0][own_mask]) < 1e-5
    for i, wrong in enumerate(other):
        mask, wrong_mask = batch['attention_mask'][i].bool(), wrong['attention_mask'][0].bool()
        assert difference(batch['text_embeds'][i][mask], wrong['text_embeds'][0][wrong_mask]) > 1e-2


@pytest.fixture(scope='module')
def hunyuan_image_pipeline():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, 'current_device', lambda: 0)
        if 'pynvml' not in sys.modules:
            patch.setitem(sys.modules, 'pynvml', MagicMock())
        # FlashAttention, which a CPU machine does not have, is imported with the model.
        patch.syspath_prepend(str(Path(__file__).parent / 'fake_flash_attn'))
        loaded = set(sys.modules)
        # First, as in a run: models/hunyuan_image.py alone gives its stand-in to a transformers module that ComfyUI's
        # import replaces.
        import models.base  # noqa: F401
        from models.hunyuan_image import HunyuanImagePipeline
        for name in set(sys.modules) - loaded:
            if name.startswith('flash_attn'):
                del sys.modules[name]
    config = transformers.Qwen2_5_VLConfig.from_pretrained('configs/qwen_image/text_encoder', local_files_only=True)
    text, vision = config.text_config, config.vision_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 64, 96, 4
    text.num_attention_heads, text.num_key_value_heads, text.layer_types = 4, 2, text.layer_types[:4]
    text.rope_parameters['mrope_section'] = [2, 3, 3]
    vision.hidden_size, vision.intermediate_size, vision.depth, vision.num_heads = 64, 96, 2, 2
    vision.out_hidden_size, vision.fullatt_block_indexes = 64, [1]
    byt5 = transformers.T5Config.from_pretrained('configs/hunyuan_image/byt5-small', local_files_only=True)
    byt5.d_model, byt5.d_ff, byt5.num_layers, byt5.num_heads, byt5.d_kv = 32, 64, 2, 2, 16
    pipe = HunyuanImagePipeline.__new__(HunyuanImagePipeline)
    pipe.tokenizer = transformers.Qwen2Tokenizer.from_pretrained('configs/qwen_image/tokenizer', local_files_only=True)
    pipe.byt5_tokenizer = transformers.ByT5Tokenizer.from_pretrained('configs/hunyuan_image/byt5-small',
                                                                    local_files_only=True)
    pipe.text_encoder = randomised(transformers.Qwen2_5_VLForConditionalGeneration(config))
    pipe.byt5_text_encoder = randomised(transformers.T5EncoderModel(byt5))
    return pipe


@pytest.mark.parametrize('name, key', [('text_encoder', 'text_emb'), ('byt5_text_encoder', 'byt5_emb')])
def test_hunyuan_image_gives_a_caption_in_a_batch_what_it_gets_alone(hunyuan_image_pipeline, name, key):
    pipe = hunyuan_image_pipeline
    captions = ['a cat', 'a longer caption about a house, with "HELLO" written on it ' * 3, '',
                '\u201ca sign\u201d and "another one"', 'x ' * 90]
    fn = pipe.get_call_text_encoder_fn(getattr(pipe, name))
    with torch.no_grad():
        alone = [fn([c], [False])[key][0] for c in captions]
        batch = fn(captions, [False] * len(captions))[key]
    for got, expected in zip(batch, alone, strict=True):
        # ByT5 gives zeros to a caption that quotes nothing.
        assert got.shape == expected.shape and (got - expected).norm() <= 1e-5 * expected.norm()
    # The rows are the caption's, not those of the template in front of it, which is cut off.
    with torch.no_grad():
        cat, dog = [fn([f'"{word}"'], [False])[key][0] for word in ('cat', 'dog')]
    assert cat.shape == dog.shape and difference(cat[-1], dog[-1]) > 1e-2
