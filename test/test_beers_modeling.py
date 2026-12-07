"""models/beers_modeling.py: the Qwen3-VL ViT and language model against transformers' own implementation on tiny
random models, and the invariants of the Beers heads and the pixel/token layouts."""

import pytest
import torch

from models import beers_modeling as bm

RAW = {
    'model_type': 'qwen3_vl',
    'text_config': {
        'model_type': 'qwen3_vl_text', 'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 2,
        'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'vocab_size': 200,
        'rope_theta': 5000000, 'rope_scaling': {'mrope_interleaved': True, 'mrope_section': [3, 2, 3],
                                                'rope_type': 'default'},
        'tie_word_embeddings': True,
    },
    'vision_config': {
        'model_type': 'qwen3_vl', 'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 2,
        'out_hidden_size': 64, 'num_position_embeddings': 16, 'deepstack_visual_indexes': [0], 'patch_size': 16,
        'temporal_patch_size': 2, 'spatial_merge_size': 2, 'in_channels': 3,
    },
}


def tiny_head_overrides():
    return dict(adaln_dim=32, frequency_embedding_size=32, time_token_freq_dim=16, low_num_layers=1,
                high_num_layers=1, high_post_num_layers=1, hi_bottleneck_dim=8)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = bm.parse_config(RAW, tiny_head_overrides())
    return bm.BeersModel(cfg).eval().float()


def test_plain_qwen_config_sizes_the_heads_from_the_backbone():
    cfg = bm.parse_config(RAW)
    assert not cfg.has_heads
    assert cfg.head.high_embed_dim == 32 and cfg.head.high_num_heads == 2
    assert cfg.text.mrope_section == (3, 2, 3)


def test_unsupported_configs_are_refused_with_a_reason():
    with pytest.raises(ValueError, match='model_type'):
        bm.parse_config({**RAW, 'model_type': 'llama'})
    moe = {**RAW, 'text_config': {**RAW['text_config'], 'model_type': 'qwen3_vl_moe_text'}}
    with pytest.raises(ValueError, match='MoE'):
        bm.parse_config(moe)
    bad = {**RAW, 'vision_config': {**RAW['vision_config'], 'patch_size': 14}}
    with pytest.raises(ValueError, match='16x16'):
        bm.parse_config(bad)
    with pytest.raises(ValueError, match='latent'):
        bm.parse_config(RAW, {'latent_noise': True})


def test_pixel_token_roundtrip_and_vit_order():
    images = torch.randn(2, 3, 64, 96)
    tokens = bm.pixels_to_tokens(images)
    assert tokens.shape == (2, 4 * 6, 768)
    assert torch.equal(bm.tokens_to_pixels(tokens, 4, 6), images)
    vit = bm.tokens_to_vit_input(tokens, 4, 6)
    assert vit.shape == (2 * 24, 768)
    # the first merge block is the patches (0,0) (0,1) (1,0) (1,1) of the raster
    assert torch.equal(vit[:4], tokens[0][[0, 1, 6, 7]])
    back = bm.un_merge_block(vit[:24], [[1, 4, 6]])
    assert torch.equal(back, tokens[0])


def test_sigma_schedule():
    s = bm.cheers_sigmas(10, 3.0, 0.0)
    assert s[0] == pytest.approx(1.0) and all(a > b for a, b in zip(s, s[1:]))
    assert len(bm.cheers_sigmas(7, 1.0, 0.5)) == 7
    with pytest.raises(ValueError):
        bm.cheers_sigmas(5, 3.0, 1.0)


def test_hi_gate_starts_as_a_layer_norm_of_the_low_path():
    gate = bm.HiGate(16, 4)
    low, high = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    assert torch.allclose(gate(low, high), gate.layer_norm(low), atol=1e-6)
    keep = torch.zeros(2, 5, 1)
    gate.gate_fc2.bias.data.fill_(1.0)
    assert torch.allclose(gate(low, high, keep), gate.layer_norm(low), atol=1e-6)


def test_diffusion_heads_keep_the_token_grid():
    model = tiny_model()
    cfg = model.cfg
    low = torch.randn(2, 6, cfg.text.hidden_size)
    time = torch.randn(2, cfg.head.adaln_dim)
    out = model.diffusion_head_low(low, time, (2, 3))
    assert out.shape == (2, 6, 4 * cfg.head.high_embed_dim)
    high = torch.randn(2, 24, cfg.head.high_embed_dim)
    pred = model.diffusion_head_high(high, time, (4, 6))
    assert pred.shape == (2, 24, 768)
    assert model.diffusion_head_high_post(pred, (4, 6)).shape == (2, 24, 768)


def reference_model():
    transformers = pytest.importorskip('transformers')
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    hf = transformers.Qwen3VLConfig(**RAW)
    hf._attn_implementation = 'eager'
    torch.manual_seed(0)
    return Qwen3VLModel(hf).eval().float()


def test_vit_matches_transformers():
    ref = reference_model()
    mine = tiny_model()
    state = {'model.' + k: v for k, v in ref.state_dict().items()}
    missing, unexpected = mine.load_state_dict(state, strict=False)
    assert not unexpected
    assert not [m for m in missing if not m.startswith(('time_token', 'cheers', 'diffusion'))]
    grid = [[1, 4, 6], [1, 6, 4]]
    tokens = torch.randn(48, 768)
    # transformers wants the single frame repeated over the two temporal slots
    hf_in = tokens.view(-1, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).reshape(-1, 1536)
    patch = {}
    hook = ref.visual.patch_embed.register_forward_hook(lambda m, i, o: patch.__setitem__('o', o))
    expected = ref.visual(hf_in, grid_thw=torch.tensor(grid)).pooler_output
    hook.remove()
    merged, features = mine.visual(tokens, grid)
    assert torch.allclose(merged, expected, atol=1e-4)
    assert torch.allclose(features, patch['o'], atol=1e-4)


def test_language_model_matches_transformers():
    ref = reference_model()
    mine = tiny_model()
    mine.load_state_dict({'model.' + k: v for k, v in ref.state_dict().items()}, strict=False)
    b, n = 2, 11
    emb = torch.randn(b, n, 64)
    pos = torch.randint(0, 20, (b, 3, n))
    mask = torch.tril(torch.ones(n, n, dtype=torch.bool))[None, None].expand(b, 1, n, n)
    cos, sin = bm.text_rope_cos_sin(pos, 16, 5000000, (3, 2, 3), torch.float32)
    x = emb
    for layer in mine.lm.layers:
        x = layer(x, cos, sin, mask)
    x = mine.lm.norm(x)
    expected = ref.language_model(inputs_embeds=emb, position_ids=pos.permute(1, 0, 2),
                                  attention_mask=torch.ones(b, n, dtype=torch.long)).last_hidden_state
    assert torch.allclose(x, expected, atol=1e-4)
