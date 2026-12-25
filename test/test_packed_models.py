"""Every model that masks the padding of a batch, with [model] packed_attention on: its masks are ones the replacement
takes (none reaches PyTorch as it is), outputs and gradients are those of the masked calls, and a batch without padding
runs without a mask, which is what lets PyTorch pick its flash kernel."""

import types

import pytest
import torch
import torch.nn.functional as F

from test.test_comfy_equivalence import (
    bare_pipeline, hunyuan_video_15_inputs, ideogram46_sample, ltx2_inputs, ltx2_pipeline, minimax_inputs, minimax_pipeline,
    pytorch_attention, randomize, run_layers, tiny_ernie_image, tiny_hunyuan_video_15, tiny_ideogram4, tiny_ideogram46,
    tiny_krea2, tiny_ltx2, tiny_minimax_pair, tiny_qwen_image21, tiny_z_image, training_path)  # noqa: F401 (fixtures)
from test.test_preview_models import importable  # noqa: F401
from test.test_packed_attention import clean, fake_varlen_attn  # noqa: F401 (fixture)
from utils import attention


def text_batch(lengths, dim, generator):
    text = torch.randn(len(lengths), max(lengths), dim, generator=generator)
    mask = torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]
    text[~mask] = 0
    return text, mask


def simple(module, cls, build, latents, text_dim, scale=1):
    def case(lengths):
        import importlib
        model = build()
        layers = bare_pipeline(getattr(importlib.import_module(f'models.{module}'), cls), model).to_layers()
        g = torch.Generator().manual_seed(3)
        x, t = torch.randn(len(lengths), *latents, generator=g), torch.rand(len(lengths), generator=g) * scale
        return layers, (x, t, *text_batch(lengths, text_dim, g)), model
    return case


def ideogram46_case(lengths):
    from models import ideogram46
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model)
    sizes = [[(4, 6), (2, 4)], [(4, 2), (2, 2)], [(6, 4), (2, 2)]] if len(set(lengths)) > 1 else [[(4, 6), (2, 4)]] * 3
    samples = [ideogram46_sample(i, n, sizes[i]) for i, n in enumerate(lengths)]
    inputs = {'text_embeds_0': [s[2][0] for s in samples],
              'attention_mask_0': [torch.ones(n, dtype=torch.int64) for n in lengths],
              'control_latents': [s[3][0][0] for s in samples], 'control_latents_2': [s[3][1][0] for s in samples]}
    refs = pipe.reference_inputs(inputs, len(samples), torch.device('cpu'))
    return pipe.to_layers(), (torch.cat([s[0] for s in samples]), torch.cat([s[1] for s in samples]),
                              *pipe.get_conds(inputs), *refs), model


def hunyuan_video_15_case(lengths):
    from models import hunyuan_video_15
    model = tiny_hunyuan_video_15()
    layers = bare_pipeline(hunyuan_video_15.HunyuanVideo15Pipeline, model).to_layers()
    return layers, hunyuan_video_15_inputs(lengths, [max(1, n - 3) for n in lengths]), model


def ltx2_case(lengths):
    model = tiny_ltx2()
    return ltx2_pipeline(model).to_layers(), ltx2_inputs(lengths), model


def minimax_h3_case(lengths):
    model, _ = tiny_minimax_pair()
    return minimax_pipeline(model).to_layers(), minimax_inputs(lengths), model


def qwen_image_case(lengths):
    from diffusers import QwenImageTransformer2DModel
    from models import qwen_image
    model = randomize(QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=16,
                                                  num_attention_heads=2, joint_attention_dim=24, axes_dims_rope=(4, 6, 6)))
    for block in model.transformer_blocks:
        block.attn.set_processor(qwen_image.QwenDoubleStreamAttnProcessor2_0())
    layers = [qwen_image.InitialLayer(model), *(qwen_image.TransformerLayer(b, i, offloader()) for i, b in enumerate(model.transformer_blocks)),
              qwen_image.FinalLayer(model)]
    g = torch.Generator().manual_seed(3)
    b = len(lengths)
    text, mask = text_batch(lengths, 24, g)
    x = torch.randn(b, 12, 16, generator=g)
    keys = torch.cat([mask, torch.ones(b, 12, dtype=torch.bool)], 1).view(b, 1, 1, -1)
    return layers, (x, text, keys, torch.rand(b, generator=g), torch.tensor([[[1, 3, 4]]] * b, dtype=torch.int32),
                    torch.tensor([max(lengths)] * b, dtype=torch.int32)), model


def offloader():
    return types.SimpleNamespace(wait_for_block=lambda i: None, submit_move_blocks_forward=lambda i: None)


def chroma_case(lengths):
    from models import chroma
    params = chroma.chroma_params.__class__(**{**vars(chroma.chroma_params), 'in_channels': 16, 'context_in_dim': 24, 'hidden_size': 64,
                                               'num_heads': 2, 'depth': 2, 'depth_single_blocks': 2, 'axes_dim': [8, 12, 12],
                                               'approximator_in_dim': 64, 'approximator_depth': 1, 'approximator_hidden_size': 32,
                                               '_use_compiled': False})
    model = randomize(chroma.Chroma(params))
    double, single = (offloader() for _ in range(2))
    layers = chroma_layers(chroma, model, double, single)
    g = torch.Generator().manual_seed(3)
    b = len(lengths)
    text, mask = text_batch(lengths, 24, g)
    ids = torch.zeros(b, 12, 3)
    ids[..., 1] = torch.arange(12) // 4
    ids[..., 2] = torch.arange(12) % 4
    return layers, (torch.randn(b, 12, 16, generator=g), text, mask.long(), torch.rand(b, generator=g), ids,
                    torch.zeros(b, max(lengths), 3), torch.zeros(b)), model


def chroma_layers(chroma, model, double, single):
    pipe = chroma.ChromaPipeline.__new__(chroma.ChromaPipeline)
    pipe.transformer, pipe.offloader_double, pipe.offloader_single = model, double, single
    return pipe.to_layers()


def ltx_video_case(lengths):
    from models import ltx_video
    model = randomize(ltx_video.Transformer3DModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=8, out_channels=8, num_layers=2, cross_attention_dim=32,
        caption_channels=24, qk_norm='rms_norm', standardization_norm='rms_norm', norm_elementwise_affine=False,
        attention_bias=True, activation_fn='gelu-approximate', positional_embedding_type='rope', adaptive_norm='single_scale_shift',
        positional_embedding_theta=10000.0, positional_embedding_max_pos=[20, 2048, 2048], timestep_scale_multiplier=1000,
        use_linear_projection=False))
    layers = [ltx_video.InitialLayer(model), *(ltx_video.TransformerLayer(b) for b in model.transformer_blocks), ltx_video.OutputLayer(model)]
    g = torch.Generator().manual_seed(3)
    b = len(lengths)
    text, mask = text_batch(lengths, 24, g)
    return layers, (torch.randn(b, 12, 8, generator=g), text, mask.long(), torch.rand(b, 1, generator=g), torch.rand(b, 3, 12, generator=g)), model


def flux2_case(lengths):
    """Klein: padding up to 512 tokens is seen, what a longer caption of the batch adds is not."""
    from comfy.ldm.flux.model import Flux
    from models import flux2
    import comfy.ops
    model = randomize(Flux(image_model='flux2', in_channels=128, out_channels=128, vec_in_dim=None, context_in_dim=24, hidden_size=64,
                           mlp_ratio=3.0, num_heads=2, depth=2, depth_single_blocks=2, axes_dim=[8, 8, 8, 8], theta=2000,
                           patch_size=1, qkv_bias=False, guidance_embed=False, txt_ids_dims=[3], global_modulation=True,
                           mlp_silu_act=True, ops_bias=False, dtype=torch.float32, operations=comfy.ops.manual_cast))
    pipe = bare_pipeline(flux2.Flux2Pipeline, model)
    pipe.is_32b = False
    pipe.offloader_double = pipe.offloader_single = pipe.offloader
    g = torch.Generator().manual_seed(3)
    conds = pipe.get_conds({'text_embeds_0': [torch.randn(max(512, n), 24, generator=g) for n in lengths],
                            'attention_mask_0': [torch.arange(max(512, n)) < n for n in lengths]})
    b = len(lengths)
    return pipe.to_layers(), (torch.randn(b, 128, 4, 6, generator=g), torch.rand(b, generator=g), *conds), model


CASES = {
    'flux2': flux2_case,
    'ideogram4': simple('ideogram4', 'Ideogram4Pipeline', tiny_ideogram4, (128, 4, 6), 24),
    'ideogram46': ideogram46_case,
    'z_image': simple('z_image', 'ZImagePipeline', tiny_z_image, (16, 8, 12), 24),
    'krea2': simple('krea2', 'Krea2Pipeline', tiny_krea2, (16, 1, 8, 12), 32),
    'ernie_image': simple('ernie_image', 'ErnieImagePipeline', tiny_ernie_image, (32, 6, 5), 24, scale=1000),
    'qwen_image21': simple('qwen_image21', 'QwenImage21Pipeline', tiny_qwen_image21, (32, 6, 5), 24),
    'hunyuan_video_15': hunyuan_video_15_case,
    'ltx2': ltx2_case,
    'minimax_h3': minimax_h3_case,
    'qwen_image': qwen_image_case,
    'chroma': chroma_case,
    'ltx_video': ltx_video_case,
}
# Z-Image pads each caption to a multiple of 32 with tokens the model sees, LTX-2 to 1024, then to multiples of 128, Flux 2 to
# 512.
LENGTHS = {'z_image': [70, 40, 7], 'ltx2': [1030, 6, 4], 'flux2': [530, 520, 7]}


def step(layers, inputs, model):
    """(outputs, gradients) of one forward and backward."""
    model.zero_grad(set_to_none=True)
    outputs = run_layers(layers, tuple(t.clone() if torch.is_tensor(t) else t for t in inputs))
    outputs = [o for o in (outputs if isinstance(outputs, (tuple, list)) else [outputs]) if o.numel()]
    sum((o.float() * torch.randn(o.shape, generator=torch.Generator().manual_seed(8))).sum() for o in outputs).backward()
    return [o.detach().float() for o in outputs], {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}


@pytest.fixture(autouse=True)
def layer_norm_of_a_copy(monkeypatch):
    """ComfyUI's Flux-style blocks add into their stream in place after a norm saved it, which works in training because
    CUDA autocast gives the norm a float32 copy."""
    real = F.layer_norm
    monkeypatch.setattr(F, 'layer_norm', lambda x, *args, **kwargs: real(x.clone(), *args, **kwargs))


def packing(monkeypatch, how, calls=None):
    monkeypatch.setattr(attention, '_packed', how)
    monkeypatch.setattr(attention, '_varlen_attn', fake_varlen_attn([] if calls is None else calls))
    attention.reset_counts()
    attention.install()


def off(a, b):
    return ((a - b).norm() / b.norm().clamp(min=1e-6)).item()


@pytest.mark.parametrize('name', CASES)
def test_a_batch_of_several_caption_lengths(clean, monkeypatch, name):
    layers, inputs, model = CASES[name](LENGTHS.get(name, [9, 6, 4]))
    want, want_grads = step(layers, inputs, model)
    packing(monkeypatch, 'split')
    got, got_grads = step(layers, inputs, model)
    counts = attention.packed_counts()
    assert counts.get(attention.PACKED_SPLIT), counts
    assert not [reason for reason in counts if reason.startswith('as they are')], counts
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, atol=1e-5, rtol=1e-4)
    assert set(got_grads) == set(want_grads)
    for key, w in want_grads.items():
        assert (got_grads[key] - w).norm() <= 1e-3 * w.norm() + 1e-5, key


@pytest.mark.parametrize('name', CASES)
def test_a_batch_of_several_caption_lengths_in_bf16_through_the_flash_kernel(clean, monkeypatch, name):
    layers, inputs, model = CASES[name](LENGTHS.get(name, [9, 6, 4]))
    with torch.autocast('cpu', torch.bfloat16):
        want, _ = step(layers, inputs, model)
        calls = []
        packing(monkeypatch, 'varlen', calls)
        got, grads = step(layers, inputs, model)
    counts = attention.packed_counts()
    assert counts.get(attention.PACKED_VARLEN) == len(calls) > 0 and not counts.get(attention.PACKED_SPLIT), counts
    for g, w in zip(got, want, strict=True):
        assert off(g, w) < 0.05
    assert all(torch.isfinite(g).all() for g in grads.values())


@pytest.mark.parametrize('name', CASES)
def test_a_batch_without_padding_runs_without_a_mask(clean, monkeypatch, name):
    # LTX-2's connectors fill a caption up to a fixed length, Z-Image to a multiple of 32
    lengths = [32, 32, 32] if name == 'z_image' else [6, 6, 6]
    layers, inputs, model = CASES[name](lengths)
    want, _ = step(layers, inputs, model)
    packing(monkeypatch, 'varlen')
    masks = []
    real = attention._plain_sdpa
    monkeypatch.setattr(attention, '_plain_sdpa', lambda q, k, v, attn_mask=None, *args, **kwargs: (
        masks.append(attn_mask) or real(q, k, v, attn_mask, *args, **kwargs)))
    got, _ = step(layers, inputs, model)
    assert masks and all(mask is None for mask in masks), attention.packed_counts()
    # Flux 2 makes no mask for captions within 512 tokens.
    assert set(attention.packed_counts()) == (set() if name == 'flux2' else {attention.MASK_DROPPED})
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('name', CASES)
def test_a_mask_is_looked_at_once_for_all_blocks(clean, monkeypatch, name):
    """Looking at a mask waits for the GPU: a model that made a new one in every block would do it once per block."""
    layers, inputs, model = CASES[name](LENGTHS.get(name, [9, 6, 4]))
    packing(monkeypatch, 'split')
    looked, real = [], attention._analyse_mask
    monkeypatch.setattr(attention, '_analyse_mask', lambda *args: looked.append(args[1:]) or real(*args))
    step(layers, inputs, model)
    calls = sum(attention.packed_counts().values())
    # one for the blocks, and one more where text refiners, connectors or a second kind of block have a mask of their own
    assert len(looked) == {'z_image': 2, 'krea2': 2, 'hunyuan_video_15': 2, 'ltx2': 3}.get(name, 1) and len(looked) < calls, (looked, calls)


def test_chroma_samples_of_a_batch_do_not_see_each_others_padding():
    """The original code merges the masks of a batch: a caption's padding was visible where another caption had tokens."""
    layers, inputs, model = chroma_case([9, 3, 6])
    img, text, mask, t, img_ids, txt_ids, guidance = inputs
    text = text + (1 - mask[..., None]) * 5.0     # what T5 leaves in the padding is not zero
    together = run_layers(layers, (img, text, mask, t, img_ids, txt_ids, guidance))
    for i in range(3):
        alone = run_layers(layers, tuple(a[i:i + 1].clone() for a in (img, text, mask, t, img_ids, txt_ids, guidance)))
        torch.testing.assert_close(together[i:i + 1], alone, atol=1e-5, rtol=1e-4)


def test_chroma_carries_one_mask_row_per_sample():
    layers, inputs, model = chroma_case([9, 3])
    mask = layers[0](inputs)[-1]
    assert mask.dtype == torch.bool and mask.shape[:3] == (2, 1, 1), 'not one per head and query'


def test_qwen_image21_segments_run_the_attention_comfyui_was_asked_for(monkeypatch):
    from models import qwen_image21
    seen = []
    monkeypatch.setattr(qwen_image21, 'optimized_attention', lambda q, *a, preferred_attention=None, **kw: (
        seen.append(preferred_attention) or q.take()))
    attn = qwen_image21.segment_attention([(0, 3, qwen_image21.CAUSAL), (3, 5, None)], {}, 0)
    attn(*(qwen_image21.AttentionTensorContainer(torch.randn(1, 5, 2, 8)) for _ in range(3)), 2, preferred_attention='chosen')
    assert seen == ['chosen']


def test_qwen_image21_keeps_its_mask_for_padding_before_the_text(clean, monkeypatch):
    from models import qwen_image21
    layers, (x, t, text, mask), model = CASES['qwen_image21']([9, 6])
    masks = layers[0]((x, t, text, mask))[-2:]
    assert masks[0].shape == (1,) and masks[1].shape == (2, 1, 1, 9 + 30), 'causal, then the key padding'
    mask = mask.flip(1)
    padded_before = layers[0]((x, t, text, mask))[-2:]
    assert padded_before[0].shape == (2, 1, 9, 9)
    endpoints, packed_masks = qwen_image21.pack_segments([(0, 3, qwen_image21.CAUSAL), (3, 5, None), (5, 9, mask)], 'cpu')
    back = qwen_image21.unpack_segments(endpoints, packed_masks)
    assert back[0] == (0, 3, qwen_image21.CAUSAL) and back[1] == (3, 5, None) and back[2][2] is mask


def test_ideogram46_batch_where_a_sample_has_fewer_references():
    from models import ideogram46
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model)
    samples = [ideogram46_sample(1, 9, [(4, 6), (2, 4)]), ideogram46_sample(2, 7, [(4, 6)])]
    inputs = {'control_latents': [s[3][0][0] for s in samples], 'control_latents_2': [samples[0][3][1][0], None],
              'text_embeds_0': [s[2][0] for s in samples],
              'attention_mask_0': [torch.ones(s[2].shape[1], dtype=torch.int64) for s in samples]}
    refs = pipe.reference_inputs(inputs, 2, torch.device('cpu'))
    got = run_layers(pipe.to_layers(), (torch.cat([s[0] for s in samples]), torch.cat([s[1] for s in samples]),
                                        *pipe.get_conds(inputs), *refs))
    for i, (x, t, context, references) in enumerate(samples):
        want = model(x, t, context=context, attention_mask=None, ref_latents=references)
        torch.testing.assert_close(got[i:i + 1], want, atol=2e-5, rtol=1e-4)


def test_wan_self_attention_never_makes_a_mask(monkeypatch):
    """The videos of a batch have one shape, so their row lengths say nothing."""
    from models.wan import attention as wan_attention, model as wan_model
    monkeypatch.setattr(wan_attention, 'FLASH_ATTN_2_AVAILABLE', False)
    layer = randomize(wan_model.WanSelfAttention(32, 2))
    freqs = torch.cat([wan_model.rope_params(64, 16 - 4 * (16 // 6)), wan_model.rope_params(64, 2 * (16 // 6)),
                       wan_model.rope_params(64, 2 * (16 // 6))], dim=1)
    masks, real = [], F.scaled_dot_product_attention
    monkeypatch.setattr(F, 'scaled_dot_product_attention', lambda *a, attn_mask=None, **kw: (
        masks.append(attn_mask) or real(*a, attn_mask=attn_mask, **kw)))
    layer(torch.randn(2, 12, 32), torch.tensor([12, 12]), torch.tensor([[1, 3, 4]] * 2), freqs)
    assert masks == [None]


def test_the_anima_adapter_and_refiner_make_one_mask_for_all_their_blocks(clean, monkeypatch):
    from models.llm_adapter import LLMAdapter
    from models.text_refiner import ContextRefiner
    packing(monkeypatch, 'split')
    looked, real = [], attention._analyse_mask
    monkeypatch.setattr(attention, '_analyse_mask', lambda *args: looked.append(1) or real(*args))
    # the empty caption's row has nothing to attend to and is widened to all its keys
    mask = torch.arange(8)[None] < torch.tensor([[8], [5], [0]])
    adapter = LLMAdapter(16, 32, 32, num_layers=3, num_heads=2, self_attn=True)
    out = adapter(torch.randn(3, 8, 16), torch.zeros(3, 8, dtype=torch.long), mask, mask)
    assert torch.isfinite(out).all() and len(looked) <= 2 and sum(attention.packed_counts().values()) == 6
    del looked[:]
    refiner = ContextRefiner(32, 32, num_layers=3, num_heads=2)
    refiner(torch.randn(3, 8, 32), mask.clone())
    assert len(looked) == 1


def test_a_compiled_block_widens_the_mask_of_an_empty_caption_too():
    from models.llm_adapter import allow_fully_masked_rows
    mask = (torch.arange(8)[None] < torch.tensor([[8], [5], [0]]))[:, None, None]
    # fullgraph: the cache the other path keeps is Python state, which breaks the graph
    widened = torch.compile(allow_fully_masked_rows, backend='eager', fullgraph=True)(mask)
    assert widened[2].all() and torch.equal(widened[:2], mask[:2])


def test_ideogram4_makes_its_additive_mask_per_dtype(clean):
    from types import SimpleNamespace
    from models import ideogram4
    seen = []
    offloader = SimpleNamespace(wait_for_block=lambda i: None, submit_move_blocks_forward=lambda i: None)
    layer = ideogram4.TransformerLayer(lambda h, mask, *rest: seen.append(mask.dtype) or h, 0, offloader)
    mask = (torch.arange(8)[None] < torch.tensor([[8], [5]]))[:, None, None]
    for dtype in (torch.float32, torch.bfloat16):
        with torch.autocast('cpu', enabled=False):
            layer((torch.zeros(2, 8, 4, dtype=dtype), mask, *torch.zeros(3, 1)))
    assert seen == [torch.float32, torch.bfloat16]


def test_ltx_video_blocks_take_the_bias_without_copying_it():
    from models.ltx_video import encoder_attention_bias
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    bias = encoder_attention_bias(mask, torch.float32, 4)
    assert bias.shape == (8, 1, 3) and encoder_attention_bias(mask, torch.float32, 4) is bias
    assert encoder_attention_bias(mask, torch.float32, 2).shape == (4, 1, 3)
    assert encoder_attention_bias(mask, torch.bfloat16, 4).dtype == torch.bfloat16
    assert torch.equal(bias.view(2, 4, -1, 3), torch.tensor([[0, 0, -10000.0], [0, 0, 0]])[:, None, None].expand(2, 4, 1, 3))
    _, inputs, model = ltx_video_case([5, 3])
    attn = model.transformer_blocks[0].attn2
    assert attn.prepare_attention_mask(encoder_attention_bias(inputs[2], torch.float32, attn.heads), 5, 2).shape == (4, 1, 5)


def stored_together(rows, lengths, longest, fill=0.0):
    """Captions as caching_batch_size > 1 stores them: padded to the longest of the caching batch."""
    return ([F.pad(r[:n], (0, 0, 0, longest - n), value=fill) for r, n in zip(rows, lengths)],
            [(torch.arange(longest) < n).long() for n in lengths])


def test_the_padding_a_caption_was_stored_with_is_cut():
    from models.base import pad_text_rows
    rows = torch.randn(4, 12, 6)
    embeds, masks = stored_together(rows, [5, 5, 3, 0], 12, fill=7.0)
    got, mask = pad_text_rows(embeds, masks)
    assert got.shape == (4, 5, 6) and mask.tolist() == [[1] * 5, [1] * 5, [1, 1, 1, 0, 0], [0] * 5]
    assert torch.equal(got[2, :3], rows[2, :3]) and not got[2, 3:].any()
    assert (got[3, 0] == 7.0).all(), 'an empty caption keeps the one row some models read'
    # hidden tokens before the last real one are not padding
    got, mask = pad_text_rows([rows[0]], [torch.tensor([0, 1, 0, 1] + [0] * 8)])
    assert got.shape == (1, 4, 6) and mask.tolist() == [[0, 1, 0, 1]]
    one, mask = pad_text_rows(torch.stack(embeds[:1]), torch.stack(masks[:1]))
    assert one.shape == (1, 5, 6) and mask.all()
    # no row at all, as an encoder that returns nothing for an empty caption
    got, mask = pad_text_rows([rows[0, :0], rows[1, :2]], [torch.zeros(0), torch.ones(2)])
    assert got.shape == (2, 2, 6) and mask.tolist() == [[0, 0], [1, 1]]


@pytest.mark.parametrize('module', ['krea2', 'qwen_image21', 'ideogram4', 'minimax_h3'])
def test_captions_stored_in_a_batch_train_like_captions_stored_alone(module):
    import importlib
    from models.base import ComfyPipeline
    module = importlib.import_module(f'models.{module}')
    cls = next(c for c in vars(module).values() if isinstance(c, type) and issubclass(c, ComfyPipeline) and c.__module__ == module.__name__)
    pipe = bare_pipeline(cls, None)
    rows, lengths = torch.randn(3, 11, 6), [4, 4, 2]
    embeds, masks = stored_together(rows, lengths, 11)
    together = pipe.get_conds({'text_embeds_0': embeds, 'attention_mask_0': masks})
    alone = pipe.get_conds({'text_embeds_0': [r[:n] for r, n in zip(rows, lengths)],
                            'attention_mask_0': [torch.ones(n, dtype=torch.long) for n in lengths]})
    for a, b in zip(together, alone, strict=True):
        assert torch.equal(a, b) and a.shape[1] == 4


@pytest.mark.parametrize('module', ['minimax_h3_image', 'p_h3_image'])
def test_token_tags_are_cut_with_their_caption(module):
    import importlib
    module = importlib.import_module(f'models.{module}')
    cls = {'models.minimax_h3_image': 'MiniMaxH3ImagePipeline', 'models.p_h3_image': 'PH3ImagePipeline'}[module.__name__]
    pipe = bare_pipeline(getattr(module, cls), None)
    rows, lengths = torch.randn(2, 9, 6), [5, 3]
    embeds, masks = stored_together(rows, lengths, 9)
    tags = [torch.tensor([1, 0, 0, 1, 1, 1, 1, 1, 1]), torch.tensor([1, 0, 1, 1, 1, 1, 1, 1, 1])]
    text, mask, got = pipe.get_conds({'text_embeds_0': embeds, 'attention_mask_0': masks, 'token_tags_0': tags})
    assert text.shape == (2, 5, 6) and mask.sum(1).tolist() == [5, 3]
    assert got.tolist() == [[1, 0, 0, 1, 1], [1, 0, 1, 1, 1]]


@pytest.mark.parametrize('name, cls, latents, dim', [
    ('ernie_image', 'ErnieImagePipeline', (32, 6, 4), 24), ('z_image', 'ZImagePipeline', (16, 8, 12), 24),
    ('hunyuan_video_15', 'HunyuanVideo15Pipeline', (16, 2, 4, 6), 24)])
def test_prepare_inputs_cuts_the_stored_padding(name, cls, latents, dim):
    import importlib
    pipe = bare_pipeline(getattr(importlib.import_module(f'models.{name}'), cls), types.SimpleNamespace(process_latent_in=lambda x: x))
    rows, lengths = torch.randn(3, 11, dim), [4, 4, 2]
    embeds, masks = stored_together(rows, lengths, 11, fill=7.0)
    inputs = {'latents': torch.randn(3, *latents), 'mask': None, 'text_embeds_0': embeds, 'attention_mask_0': masks}
    if name == 'hunyuan_video_15':
        glyphs, glyph_masks = stored_together(torch.randn(3, 9, 1472), [5, 0, 3], 9)
        inputs = {'latents': inputs['latents'], 'mask': None, 'text_embeds': embeds, 'attention_mask': [m.bool() for m in masks],
                  'byt5_embeds': glyphs, 'byt5_attention_mask': [m.bool() for m in glyph_masks]}
    features, _ = pipe.prepare_inputs(inputs)
    assert features[2].shape == (3, 4, dim) and features[3].sum(1).tolist() == lengths
    assert torch.equal(features[2][2, :2].float(), rows[2, :2]) and not features[2][2, 2:].any()
    if name == 'hunyuan_video_15':
        assert features[4].shape == (3, 5, 1472) and features[5].sum(1).tolist() == [5, 0, 3]
        inputs['byt5_attention_mask'] = [torch.zeros(9, dtype=torch.bool)] * 3
        assert pipe.prepare_inputs(inputs)[0][4].shape == (3, 0, 1472), 'no glyph text, no row'


PIPELINES = {'flux2': 'Flux2Pipeline', 'ideogram4': 'Ideogram4Pipeline', 'ideogram46': 'Ideogram46Pipeline', 'z_image': 'ZImagePipeline',
             'krea2': 'Krea2Pipeline', 'ernie_image': 'ErnieImagePipeline', 'qwen_image21': 'QwenImage21Pipeline',
             'hunyuan_video_15': 'HunyuanVideo15Pipeline', 'ltx2': 'LTX2Pipeline', 'minimax_h3': 'MinimaxH3Pipeline',
             'qwen_image': 'QwenImagePipeline'}


@pytest.mark.parametrize('name', PIPELINES)
def test_a_micro_batch_drops_the_padding_of_the_others(name):
    """gradient_accumulation_steps: prepare_inputs pads the captions of all micro batches of a step to one length."""
    import importlib
    from utils.dataset import split_batch
    layers, inputs, model = CASES[name](LENGTHS.get(name, [9, 6, 4]))
    pipe = bare_pipeline(getattr(importlib.import_module(f'models.{name}'), PIPELINES[name]), model)
    micro_batches = [features for features, _ in split_batch((inputs, (inputs[0],)), 3)]
    # ComfyUI gives Ideogram 4.6 no assistant tokens, 3 of them, in an edit.
    lengths = {'flux2': [530, 520, 512], 'ideogram46': [6, 3, 1]}.get(name) or LENGTHS.get(name, [9, 6, 4])
    for i, features in enumerate(micro_batches):
        want = run_layers(layers, tuple(t.clone() for t in features))
        trimmed = pipe.trim_micro_batch(features)
        assert len(trimmed) == len(features) and all(t.is_contiguous() for t in trimmed)
        smaller = [a.shape != b.shape for a, b in zip(trimmed, features)]
        assert any(smaller) == (i > 0)
        text = {'flux2': 2, 'ltx2': 3, 'minimax_h3': 4, 'qwen_image': 1}.get(name, 2)
        assert trimmed[text].shape[1] == lengths[i]
        got = run_layers(layers, trimmed)
        for g, w in zip(*(o if isinstance(o, tuple) else (o,) for o in (got, want)), strict=True):
            torch.testing.assert_close(g, w, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('module, cls, places', [
    ('minimax_h3_image', 'MiniMaxH3ImagePipeline', (2, 3, 4)), ('p_h3_image', 'PH3ImagePipeline', (4, 5, 6)),
    ('hunyuan_image', 'HunyuanImagePipeline', (2, 3))])
def test_the_captions_of_the_other_models_are_trimmed_in_place(importable, module, cls, places):
    import importlib
    cls = getattr(importlib.import_module(f'models.{module}'), cls)
    mask = torch.arange(9)[None] < torch.tensor([[4], [2]])
    features = [torch.randn(2, 9, 6) for _ in range(7)]
    features[places[1]] = mask
    trimmed = cls.trim_micro_batch(cls.__new__(cls), features[:max(places) + 1] if module != 'hunyuan_image' else [
        *features[:4], torch.randn(2, 5, 8), torch.zeros(2, 5, dtype=torch.bool)])
    assert [t.shape[1] for t in trimmed] == ([9, 9, 4, 4, 0, 0] if module == 'hunyuan_image' else
                                             [4 if i in places else 9 for i in range(max(places) + 1)])


def test_a_trimmed_micro_batch_is_contiguous_and_keeps_a_row_for_an_empty_caption():
    from models.base import CommonPipeline
    pipe = CommonPipeline.__new__(CommonPipeline)
    pipe.padded_captions = (((0, 1), 1),)
    text, mask = torch.randn(2, 6, 3), torch.zeros(2, 6)
    assert [t.shape[1] for t in pipe.trim_micro_batch((text, mask))] == [1, 1]
    mask[0, :3] = 1
    trimmed = pipe.trim_micro_batch((text, mask))
    assert [t.shape[1] for t in trimmed] == [3, 3]
    assert all(t.is_contiguous() for t in trimmed), 'DeepSpeed sends them from stage to stage'


def test_the_loader_trims_each_micro_batch_for_the_model_and_its_teacher():
    from models.krea2 import Krea2Pipeline
    from utils.dataset import PipelineDataLoader
    _, features, _ = CASES['krea2']([9, 6, 4, 2])
    loader = PipelineDataLoader.__new__(PipelineDataLoader)
    loader.model, loader.gradient_accumulation_steps = Krea2Pipeline.__new__(Krea2Pipeline), 2
    label = (features[0],)
    assert [f[2].shape[1] for f, _ in loader._micro_batches(features, label)] == [9, 4]
    loader.gradient_accumulation_steps = 1
    (whole, _), = loader._micro_batches(features, label)
    assert whole[2].shape[1] == 9
    import inspect
    assert 'split_batch(' not in inspect.getsource(PipelineDataLoader._teacher_targets)


def strong(model):
    """Weights large enough for the text to reach the picture, which randomize()'s hardly do."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim > 1:
                p.copy_(1.2 * torch.randn(p.shape, generator=generator) / p.shape[-1] ** 0.5)
    return model


@pytest.mark.parametrize('how', [None, 'split'], ids=['off', 'packed'])
def test_qwen_image21_text_is_causal_as_in_comfyui(clean, monkeypatch, how):
    layers, (x, t, text, mask), model = CASES['qwen_image21']([9, 6, 1])
    strong(model)
    want = torch.cat([model(x[i:i + 1], t[i:i + 1], text[i:i + 1, :n]) for i, n in enumerate([9, 6, 1])])
    if how is not None:
        packing(monkeypatch, how)
    assert off(run_layers(layers, (x, t, text, mask)), want) < 1e-5


def test_chroma_layers_are_the_models_own_forward_with_one_visible_padding_token():
    layers, inputs, model = chroma_case([9, 4])
    strong(model)
    img, text, mask, t, img_ids, txt_ids, guidance = inputs
    inputs = (img, text + 1, *inputs[2:])  # what T5 leaves in the padding is not zero
    got = run_layers(layers, tuple(a.clone() for a in inputs))
    for i in range(2):
        img, text, mask, t, img_ids, txt_ids, guidance = (a[i:i + 1] for a in inputs)
        want = model(img=img, img_ids=img_ids, txt=text, txt_ids=txt_ids, txt_mask=mask, timesteps=t, guidance=guidance, attn_padding=1)
        assert off(got[i:i + 1], want) < 1e-5


@pytest.mark.parametrize('name', CASES)
def test_every_block_has_a_backward_when_nothing_is_trained(clean, name):
    """blocks_to_swap needs it: a block comes back in the backward hook of the one after it."""
    layers, inputs, model = CASES[name](LENGTHS.get(name, [9, 6, 4]))
    model.requires_grad_(False)
    x = layers[0](tuple(t.clone().detach() if torch.is_tensor(t) else t for t in inputs))
    for layer in layers[1:]:
        x = layer(x)
        assert (x if torch.is_tensor(x) else x[0]).grad_fn is not None


@pytest.mark.parametrize('name', ['krea2', 'chroma', 'qwen_image'])
@pytest.mark.parametrize('kind', ['reentrant', 'unsloth'])
def test_a_checkpointed_stage_looks_at_its_mask_once(clean, monkeypatch, name, kind):
    """These checkpoints hand every block detached copies of its inputs, the mask among them."""
    from torch.utils.checkpoint import checkpoint
    from utils.unsloth_utils import unsloth_checkpoint
    run = unsloth_checkpoint if kind == 'unsloth' else lambda f, *args: checkpoint(f, *args, use_reentrant=True)
    layers, inputs, model = CASES[name]([9, 6, 4])
    packing(monkeypatch, 'split')
    looked, real = [], attention._analyse_mask
    monkeypatch.setattr(attention, '_analyse_mask', lambda *args: looked.append(1) or real(*args))
    x = tuple(t.clone() for t in inputs)
    for layer in layers:
        x = (run(lambda *t, layer=layer: layer(t), *x) if isinstance(x, tuple) and any(t.requires_grad for t in x) and layer is not layers[-1]
             else layer(x))
    x.square().sum().backward()
    assert len(looked) == (2 if name == 'krea2' else 1) < sum(attention.packed_counts().values())
