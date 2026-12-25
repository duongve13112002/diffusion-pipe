"""The encoders that pad every caption to a fixed length run on the longest real caption of the batch instead
(models/base.py longest_real), and give the rows the diffusion model reads the values they had. The encoders where that
is not so keep their fixed length; the last tests show why, one for each kind."""

import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
import transformers

from models.base import longest_real, zero_rows_after

transformers.logging.set_verbosity_error()

CAPTIONS = ['w3 w4', 'w5 ' * 22 + 'w9', '', 'w7 w8 w11 w12 w13 w14 w15']
# With the end token of the tokenizer below. The longest is a multiple of 8: rounding up adds no row for it.
LENGTHS = [3, 24, 1, 8]
SMALL = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, vocab_size=100)
DECODER = dict(SMALL, num_key_value_heads=2, head_dim=8)


@pytest.fixture(autouse=True)
def packages_of_a_gpu_machine(monkeypatch):
    """What some models import, or read when imported, and a CPU machine does not have."""
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    if 'pynvml' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'pynvml', MagicMock())
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'fake_flash_attn'))
    loaded = set(sys.modules)
    yield
    for name in set(sys.modules) - loaded:
        if name.startswith('flash_attn') or name in ('models.lumina_2', 'models.hidream', 'models.cosmos'):
            del sys.modules[name]


class Words:
    """'w<n>' is token n, then an end token (1), then padding on the right."""

    eos_token_id = 1
    model_max_length = 512
    added_tokens_encoder = {}

    def tokenize(self, text):
        return text.split()

    def __call__(self, text, padding=None, max_length=None, truncation=False, **unused):
        rows = [[int(w[1:]) for w in t.split()] + [1] for t in ([text] if isinstance(text, str) else text)]
        if truncation:
            rows = [r[:max_length] for r in rows]
        length = max_length if padding == 'max_length' else max(map(len, rows))
        ids, mask = torch.zeros(len(rows), length, dtype=torch.long), torch.zeros(len(rows), length, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
            mask[i, :len(row)] = 1
        return transformers.BatchEncoding({'input_ids': ids, 'attention_mask': mask})

    def batch_decode(self, ids):
        return [str(row.tolist()) for row in ids]


def randomised(model):
    """Weights that let every token reach every other one: at the usual initial scale the padding hardly shows."""
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=generator)
            embedding = any(part in name for part in ('embed', 'shared', 'relative'))
            p.copy_(noise * (1.0 if embedding else 1.5 / p.shape[-1] ** 0.5) if p.ndim > 1 else p + 0.1 * noise)
    return model.eval()


def recording(model):
    """`model` with the lengths it ran on in `seen` and what else it was given in `given`."""
    model.seen, model.given = [], []

    def note(module, args, kwargs):
        ids = args[0] if args else kwargs['input_ids']
        module.seen.append(ids.shape[1])
        module.given.append(kwargs.get('attention_mask', args[1] if len(args) > 1 else None))

    model.register_forward_pre_hook(note, with_kwargs=True)
    return model


def t5(kind='T5', record=True):
    config = getattr(transformers, kind + 'Config')(
        d_model=32, d_kv=8, d_ff=64, num_layers=3, num_heads=4, vocab_size=100, dropout_rate=0.1,
        feed_forward_proj='gated-gelu')
    model = randomised(getattr(transformers, kind + 'EncoderModel')(config))
    return recording(model) if record else model


def pipeline(cls, diffusers_class=None, **attributes):
    pipe = cls.__new__(cls)
    inner = diffusers_class.__new__(diffusers_class) if diffusers_class else types.SimpleNamespace()
    inner.__dict__.update(attributes)
    pipe.__dict__.update(attributes, diffusers_pipeline=inner)
    return pipe


def encode_with(pipe, encoder, key):
    fn = pipe.get_call_text_encoder_fn(encoder)

    def encode():
        with torch.no_grad():
            return fn(list(CAPTIONS), [False] * len(CAPTIONS))[key]

    return encode


def cosmos():
    # It imports NVIDIA's transformer_engine. diffusers and peft first: accelerate looks for the real one there.
    from diffusers import AutoencoderKL  # noqa: F401
    import models.wan.wan  # noqa: F401
    with pytest.MonkeyPatch.context() as patch:
        for name in ('', '.pytorch', '.pytorch.attention'):
            patch.setitem(sys.modules, f'transformer_engine{name}', MagicMock(__spec__=ModuleSpec('transformer_engine', None)))
        import models.cosmos as module
    encoder = t5()
    return module, encoder, encode_with(pipeline(module.CosmosPipeline, tokenizer=Words()), encoder, 'prompt_embeds'), 512


def predict2(model, hidden_layer=None, module=None, name='_compute_text_embeddings', full=512):
    import models.cosmos_predict2 as predict2_module
    module = module or predict2_module
    encoder = recording(randomised(model))
    tokens = Words()(CAPTIONS, padding='max_length', max_length=full)

    def encode():
        with torch.no_grad():
            return getattr(module, name)(encoder, tokens.input_ids, tokens.attention_mask, hidden_layer)

    return module, encoder, encode, full


def qwen3():
    return transformers.Qwen3Model(transformers.Qwen3Config(**DECODER))


def qwen35():
    from transformers.models.qwen3_5 import configuration_qwen3_5, modeling_qwen3_5
    return modeling_qwen3_5.Qwen3_5TextModel(configuration_qwen3_5.Qwen3_5TextConfig(
        **DECODER, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=['linear_attention', 'linear_attention', 'full_attention'],
        rope_parameters=dict(rope_type='default', rope_theta=1e6, partial_rotary_factor=1.0, mrope_section=[2, 1, 1],
                             mrope_interleaved=True)))


def distill_refiner():
    import tools.distill_refiner as module
    return predict2(qwen35(), 2, module, 'encode', full=64)


def iris(layers):
    import models.iris as module
    from transformers.models.qwen3_vl import configuration_qwen3_vl, modeling_qwen3_vl

    class Tokenizer:
        pad_token_id = eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [3, 5, 7, 9] if text == module.PROMPT_PREFIX else [1]

        def __call__(self, captions, add_special_tokens=False):
            return {'input_ids': [[int(w[1:]) for w in c.split()] for c in captions]}

    decoder = recording(randomised(modeling_qwen3_vl.Qwen3VLTextModel(configuration_qwen3_vl.Qwen3VLTextConfig(
        **DECODER, rope_parameters=dict(rope_type='default', rope_theta=1e6, mrope_section=[2, 1, 1])))))
    encoder = module.IrisTextEncoder(decoder, Tokenizer(), layers, 300)
    return module, decoder, lambda: encoder.encode(CAPTIONS)[0], 304


def wan():
    import models.wan.wan as module
    from models.wan.t5 import T5Encoder
    encoder = recording(randomised(T5Encoder(100, 32, 32, 64, 4, 3, 32, shared_pos=False)))

    def tokenize(captions, return_mask, add_special_tokens):
        tokens = Words()(captions, padding='max_length', max_length=512)
        return tokens.input_ids, tokens.attention_mask

    pipe = pipeline(module.WanPipeline, text_encoder=types.SimpleNamespace(tokenizer=tokenize))
    return module, encoder, encode_with(pipe, encoder, 'text_embeddings'), 512


def auraflow():
    import diffusers
    import models.auraflow as module
    encoder = t5('UMT5')
    pipe = pipeline(module.AuraFlowPipeline, diffusers.AuraFlowPipeline, tokenizer=Words(), text_encoder=encoder,
                    max_sequence_length=256)
    return module, encoder, encode_with(pipe, encoder, 'prompt_embeds'), 256


def ltx_video():
    import models.ltx_video as module
    encoder = t5()
    pipe = pipeline(module.LTXVideoPipeline, module.OriginalLTXVideoPipeline, tokenizer=Words(), text_encoder=encoder)
    return module, encoder, encode_with(pipe, encoder, 'prompt_embeds'), 256


def lumina_2():
    import models.lumina_2 as module
    encoder = recording(randomised(transformers.Gemma2Model(transformers.Gemma2Config(**DECODER, query_pre_attn_scalar=8))))
    pipe = pipeline(module.Lumina2Pipeline, tokenizer=Words(), text_encoder=encoder)
    return module, encoder, encode_with(pipe, encoder, 'prompt_embeds'), 256


def omnigen2():
    import models.omnigen2 as module
    encoder = recording(randomised(qwen3()))
    pipe = pipeline(module.OmniGen2Pipeline, processor=types.SimpleNamespace(tokenizer=Words()), mllm=encoder,
                    transformer=None)
    return module, encoder, encode_with(pipe, encoder, 'prompt_embeds'), 256


def chroma():
    import models.chroma as module
    encoder = t5()
    pipe = pipeline(module.ChromaPipeline, tokenizer_2=Words(), text_encoder_2=encoder)
    return module, encoder, encode_with(pipe, encoder, 't5_embed'), 512


# case: (builder, rows read after a caption's last token, tokens in front of a caption that are not returned)
TRIMMED = {
    'cosmos': (cosmos, 0, 0),
    'cosmos_predict2': (lambda: predict2(t5(record=False)), 0, 0),
    'anima': (lambda: predict2(qwen3()), 0, 0),
    'anima refiner': (lambda: predict2(qwen35(), 2, full=64), 0, 0),
    'distill_refiner': (distill_refiner, 0, 0),
    'iris': (lambda: iris((1, 3)), 0, 4),
    'iris last layer': (lambda: iris(()), 0, 4),
    'wan': (wan, 0, 0),
    'auraflow': (auraflow, 0, 0),
    'ltx_video': (ltx_video, 0, 0),
    'lumina_2': (lumina_2, 0, 0),
    'omnigen2': (omnigen2, 0, 0),
    'chroma': (chroma, 1, 0),
}


def furthest(rows, reference, extra):
    """The largest relative difference in the rows the diffusion model reads of one caption."""
    return max(float((r[:n + extra] - o[:n + extra]).norm() / o[:n + extra].norm())
               for r, o, n in zip(rows, reference, LENGTHS))


@pytest.mark.parametrize('case', TRIMMED)
def test_the_rows_the_model_reads_are_those_of_the_full_length(case, monkeypatch):
    build, extra, prefix = TRIMMED[case]
    module, encoder, encode, full = build()
    rows = encode()
    with monkeypatch.context() as patch:
        patch.setattr(module, 'longest_real', lambda mask, extra=0: mask.shape[-1])
        untrimmed = encode()
    longest = max(LENGTHS) + extra + prefix
    assert longest <= encoder.seen[0] < longest + 8 and encoder.seen[1] == full
    assert rows.shape == untrimmed.shape and rows.dtype == untrimmed.dtype and rows.shape[1] == full - prefix
    assert furthest(rows, untrimmed, extra) < 1e-5
    # Nothing is made up where the encoder did not run.
    assert not rows[:, encoder.seen[0] - prefix:].any()

    # One real token fewer is not the same: the comparison sees a cut that is too short.
    with monkeypatch.context() as patch:
        patch.setattr(module, 'longest_real', lambda mask, extra=0: longest - 1)
        short = encode()
    assert furthest(short, untrimmed, extra) > 1e-3


def test_the_length_covers_every_caption_and_never_exceeds_the_tokenizers():
    mask = torch.zeros(3, 40, dtype=torch.long)
    mask[0, :5] = mask[1, :17] = 1
    assert longest_real(mask) == 24 and longest_real(mask[:1]) == 8 and longest_real(mask[2:]) == 8
    assert longest_real(mask[:, :20]) == 20
    mask[2, :16] = 1
    assert longest_real(mask[2:]) == 16 and longest_real(mask[2:], extra=1) == 24
    mask[2] = 1
    assert longest_real(mask, extra=1) == 40
    # A hole does not end the caption.
    mask[2, 3:39] = 0
    assert longest_real(mask) == 40
    rows = torch.ones(2, 3, 4, 5)
    assert zero_rows_after(rows, 7).shape == (2, 7, 4, 5) and zero_rows_after(rows, 7).sum() == rows.sum()


def test_ltx_video_keeps_the_mask_at_the_full_length():
    module, encoder, _, _ = ltx_video()
    pipe = pipeline(module.LTXVideoPipeline, module.OriginalLTXVideoPipeline, tokenizer=Words(), text_encoder=encoder)
    with torch.no_grad():
        mask = pipe.get_call_text_encoder_fn(encoder)(list(CAPTIONS), [False] * 4)['prompt_attention_mask']
    assert torch.equal(mask, Words()(CAPTIONS, padding='max_length', max_length=256).attention_mask)


class TinyGemma:
    """ComfyUI's LTX-2 text encoder over a small Gemma 3, behind a tokenizer that pads as ComfyUI's does: to min_length,
    on the left."""

    def __init__(self, monkeypatch):
        import models.ltx2  # the encode_token_weights that keeps the mask
        from comfy.text_encoders import llama, lt
        original = llama.Gemma3_12B.__init__
        monkeypatch.setattr(llama.Gemma3_12B, '__init__', lambda model, config, *args: original(
            model, dict(config, vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2), *args))
        self.model = lt.LTXAVTEModel(dtype_llama=torch.float32, dtype=torch.float32, text_projection_type='dual_linear',
                                     video_projection_dim=24, audio_projection_dim=8)
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                noise = torch.randn(p.shape, generator=generator)
                p.copy_(noise * (1.0 if 'embed_tokens' in name else 1.5 / p.shape[-1] ** 0.5) if p.ndim > 1
                        else ('norm' in name) + 0.1 * noise)
        self.words = types.SimpleNamespace(min_length=1024, pad_left=True, pad_token=0)
        self.tokenizer = types.SimpleNamespace(clip='gemma3_12b', gemma3_12b=self.words)
        self.seen = []

    def tokenize(self, text):
        row = [(2, 1.0)] + [(int(w[1:]), 1.0) for w in text.split()]
        return {'gemma3_12b': [[(0, 1.0)] * (self.words.min_length - len(row)) + row]}

    def encode_from_tokens_scheduled(self, tokens):
        self.seen.append([len(row) for row in tokens['gemma3_12b']])
        out, _, extra = self.model.encode_token_weights(tokens)
        return [[out, extra]]


def test_ltx2_runs_on_the_longest_caption_and_the_connector_reads_the_same_rows(monkeypatch):
    import models.base
    from models import ltx2
    encoder = TinyGemma(monkeypatch)
    pipe = pipeline(ltx2.LTX2Pipeline, text_encoders=[encoder], dtype=torch.float32, warn_long_captions=lambda n: None)
    captions = [c for c in CAPTIONS]
    out = pipe.get_call_text_encoder_fn(encoder)(captions, [False] * 4)
    full = models.base.ComfyPipeline.get_call_text_encoder_fn(pipe, encoder)(captions, [False] * 4)
    assert encoder.seen == [[24] * 4, [1024] * 4] and encoder.words.min_length == 1024
    rows, mask = out['text_embeds_0'], out['attention_mask_0'].bool()
    full_rows, full_mask = full['text_embeds_0'], full['attention_mask_0'].bool()
    assert mask.sum(1).tolist() == full_mask.sum(1).tolist() == LENGTHS

    # What the model makes of them: real tokens first, then its registers up to 1024 rows.
    registers = torch.randn(128, rows.shape[-1], generator=torch.Generator().manual_seed(1))
    connector = types.SimpleNamespace(num_learnable_registers=128, learnable_registers=registers, transformer_1d_blocks=[],
                                      precompute_freqs_cis=lambda grid, out_dtype: None)
    read = lambda rows, mask: ltx2.InitialLayer.connector_forward(None, connector, rows, mask)
    trimmed, trimmed_mask = read(rows, mask)
    expected, expected_mask = read(full_rows, full_mask)
    assert trimmed.shape == expected.shape == (4, 1024, rows.shape[-1]) and torch.equal(trimmed_mask, expected_mask)
    assert float((trimmed - expected).norm() / expected.norm()) < 1e-4
    # The same rows taken from the wrong end (padding on the right) are not equal.
    assert float((read(rows, mask.flip(1))[0] - expected).norm() / expected.norm()) > 1e-2


def test_ltx2_gives_the_tokenizer_its_minimum_back_when_the_encoder_fails(monkeypatch):
    from models import ltx2
    encoder = TinyGemma(monkeypatch)
    pipe = pipeline(ltx2.LTX2Pipeline, text_encoders=[encoder], dtype=torch.float32, warn_long_captions=lambda n: None)

    def fail(tokens):
        raise torch.OutOfMemoryError('no memory')

    encoder.encode_from_tokens_scheduled = fail
    with pytest.raises(torch.OutOfMemoryError):
        pipe.get_call_text_encoder_fn(encoder)(['w3'], [False])
    assert encoder.words.min_length == 1024


@pytest.mark.parametrize('model', ['flux', 'sd3'])
def test_a_t5_without_a_mask_cannot_be_trimmed(model):
    """Flux, the models built like it, and SD3 give the T5 its padding as if it were text: it changes the real rows."""
    import diffusers
    encoder = t5()
    if model == 'flux':
        from models.flux import FluxPipeline
        pipe = pipeline(FluxPipeline, diffusers.FluxPipeline, tokenizer_2=Words(), text_encoder=t5(), text_encoder_2=encoder,
                        tokenizer_max_length=77)
        full, key = 512, 't5_embed'
    else:
        from models.sd3 import SD3Pipeline
        pipe = pipeline(SD3Pipeline, diffusers.StableDiffusion3Pipeline, tokenizer_3=Words(), text_encoder=t5(),
                        text_encoder_2=object(), text_encoder_3=encoder, tokenizer_max_length=77)
        full, key = 256, 't5_prompt_embed'
    rows = encode_with(pipe, encoder, key)()
    assert encoder.seen == [full] and encoder.given == [None] and rows.shape[1] == full
    tokens = Words()(CAPTIONS, padding='max_length', max_length=full)
    with torch.no_grad():
        trimmed = encoder(tokens.input_ids[:, :longest_real(tokens.attention_mask)])[0]
        assert furthest(encoder(tokens.input_ids)[0], rows, 0) < 1e-6
    assert furthest(trimmed, rows, 0) > 0.1


def test_flux2_klein_reads_the_padding_up_to_512_rows():
    from models.flux2 import Flux2Pipeline
    pipe = pipeline(Flux2Pipeline, is_32b=False, model_config={})
    rows = torch.randn(2, 512, 8)
    mask = Words()(CAPTIONS[:2], padding='max_length', max_length=512).attention_mask
    read, _, read_mask = pipe.get_conds({'text_embeds_0': list(rows), 'attention_mask_0': list(mask)})
    assert read_mask.all() and torch.equal(read, rows), 'the padding is read: zeros in its place would be another input'


def test_sd3_reads_all_77_rows_of_clip():
    import diffusers
    from models.sd3 import SD3Pipeline
    clip = randomised(transformers.CLIPTextModelWithProjection(transformers.CLIPTextConfig(
        **SMALL, projection_dim=16, max_position_embeddings=77, bos_token_id=2, eos_token_id=1, pad_token_id=1)))
    pipe = pipeline(SD3Pipeline, diffusers.StableDiffusion3Pipeline, tokenizer=Words(), text_encoder=clip,
                    tokenizer_2=Words(), text_encoder_2=object(), text_encoder_3=object(), tokenizer_max_length=77,
                    model_config={})
    clip_rows = encode_with(pipe, clip, 'prompt_embed')()
    assert clip_rows.shape[1] == 77
    padding = clip_rows[0, LENGTHS[0]:]
    assert padding.norm(dim=-1).min() > 0.1 and padding.std(0).max() > 0.01
    pooled, t5_rows = torch.zeros(4, 16), torch.zeros(4, 5, 64)
    features, _ = pipe.prepare_inputs({
        'latents': torch.randn(4, 16, 4, 4), 'prompt_embed': clip_rows, 'prompt_2_embed': clip_rows,
        'pooled_prompt_embed': pooled, 'pooled_prompt_2_embed': pooled, 't5_prompt_embed': t5_rows, 'mask': None})
    assert any(torch.is_tensor(f) and f.shape[:2] == (4, 82) and torch.equal(f[:, :77, :32], clip_rows) for f in features)
    assert not any(torch.is_tensor(f) and f.shape == (4, 82) for f in features), 'no mask hides the padding'


def test_hidream_reads_the_llamas_padding():
    from models.hidream import LlamaLayer
    llama = recording(randomised(transformers.LlamaModel(transformers.LlamaConfig(**DECODER))))
    tokens = Words()(CAPTIONS, padding='max_length', max_length=128)
    inputs = [torch.randn(4, 6, 8), torch.zeros(4, 6, 3), torch.ones(4), torch.randn(4, 8), torch.randn(4, 5, 8)]
    out = LlamaLayer(llama)((*inputs, tokens.input_ids, tokens.attention_mask))
    rows = out[-1]
    assert llama.seen == [128] and rows.shape == (3, 4, 128, 32)
    # The mask ends here, and what follows it are rows of their own, not zeros.
    assert len(out) == 6 and all(torch.is_floating_point(o) for o in out)
    padding = rows[-1, 0, LENGTHS[0]:]
    assert padding.norm(dim=-1).min() > 0.1


def tiny_qwen_vl():
    config = transformers.Qwen2_5_VLConfig.from_pretrained('configs/qwen_image/text_encoder', local_files_only=True)
    text, vision = config.text_config, config.vision_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 64, 96, 4
    text.num_attention_heads, text.num_key_value_heads, text.layer_types = 4, 2, text.layer_types[:4]
    text.rope_parameters['mrope_section'] = [2, 3, 3]
    vision.hidden_size, vision.intermediate_size, vision.depth, vision.num_heads = 64, 96, 2, 2
    vision.out_hidden_size, vision.fullatt_block_indexes = 64, [1]
    return randomised(transformers.Qwen2_5_VLForConditionalGeneration(config))


@pytest.mark.parametrize('edit', [False, True], ids=['t2i', 'edit'])
def test_qwen_image_gives_a_caption_in_a_batch_what_it_gets_alone(tmp_path, edit):
    import diffusers
    from PIL import Image

    from models.qwen_image import QwenImagePipeline
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained('configs/qwen_image/tokenizer', local_files_only=True)
    encoder = tiny_qwen_vl()
    pipe = pipeline(QwenImagePipeline, diffusers.QwenImagePipeline, tokenizer=tokenizer, text_encoder=encoder,
                    tokenizer_max_length=1024)
    pipe.processor = transformers.Qwen2VLProcessor.from_pretrained('configs/qwen_image/processor', local_files_only=True)
    pipe.vlm_image_size = 112
    captions = ['a cat', 'a much longer caption about a red house by the lake ' * 3, '', 'x ' * 90]
    files = None
    if edit:
        files = [str(tmp_path / f'{n}.png') for n in range(len(captions))]
        generator = torch.Generator().manual_seed(1)
        for n, file in enumerate(files):
            pixels = torch.randint(0, 256, (56 * (1 + n % 2), 56 * (1 + n % 3), 3), generator=generator, dtype=torch.uint8)
            Image.fromarray(pixels.numpy()).save(file)
    fn = pipe.get_call_text_encoder_fn(encoder)

    def rows(numbers, files=files):
        with torch.no_grad():
            return fn([captions[n] for n in numbers], [False] * len(numbers),
                      files and [files[n] for n in numbers])['prompt_embeds']
    alone = [rows([n])[0] for n in range(len(captions))]
    for got, expected in zip(rows(range(len(captions))), alone, strict=True):
        assert got.shape == expected.shape and (got - expected).norm() < 1e-5 * expected.norm()
    assert (alone[1][-4:] - alone[3][-4:]).norm() > 0.1 * alone[1][-4:].norm()
    if edit:
        # The same caption with another caption's picture.
        other = rows([0], files[3:])[0]
        assert (other[-4:] - alone[0][-4:]).norm() > 0.1 * alone[0][-4:].norm()
