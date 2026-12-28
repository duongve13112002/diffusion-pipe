"""[fp8_training] (utils/fp8_training.py) on the CPU, with a stand-in for Transformer Engine.

The stand-in emulates fp8 by rounding through torch's float8 dtypes with one scale per tensor, so
results are close to bf16 but not equal, and records what the code under test asked TE to do.
tools/check_fp8_training.py runs the real TE on a GPU.
"""

import contextlib
import copy
import re
import json
import math
import pathlib
import sys
import types

import peft
import pytest
import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.nn.functional as F

from utils import attention as attention_util
from utils import fp8_training

ROOT = pathlib.Path(__file__).resolve().parent.parent
REAL_SDPA = F.scaled_dot_product_attention


def emulate_fp8(t, dtype=torch.float8_e4m3fn):
    amax = t.detach().abs().amax().float().clamp_min(1e-12)
    scale = torch.finfo(dtype).max / amax
    rounded = ((t.detach().float() * scale).to(dtype).float() / scale).to(t.dtype)
    # Straight-through: the gradient must not pass through a float8 cast, which would round it too.
    return t + (rounded - t).detach()


class FakeWeight:
    """What TransformerEngineBackend.fp8_weight returns: stored e4m3 data and its scale_inv."""

    def __init__(self, data, scale_inv, dtype):
        self.data, self.scale_inv, self.dtype = data, scale_inv, dtype

    def dequantize(self):
        return (self.data.float() * self.scale_inv).to(self.dtype)


class FakeLinear:
    def __init__(self, in_features, out_features, bias):
        self.shape = (in_features, out_features, bias)
        self.cached = None


class FakeAttention:
    def __init__(self, signature):
        self.signature = signature
        self.primed = None
        self.calls = 0


class FakeTE:
    def __init__(self):
        self.linear_calls = []
        self.attention_calls = []
        self.updates = 0
        self.scopes = 0
        self.fail_linear = False
        self.fail_attention = False
        # Whether fp8 attention trains on packed (thd) inputs: Blackwell, not Hopper.
        self.thd = True

    def device_ok(self, tensor):
        return True

    def check(self, settings):
        pass

    def linear_recipe(self, name):
        return name

    def attention_recipe(self, history, kind='delayed'):
        return ('mxfp8',) if kind == 'mxfp8' else ('delayed', history)

    def make_linear(self, in_features, out_features, bias):
        return FakeLinear(in_features, out_features, bias)

    def run_linear(self, module, recipe, x, weight, bias, cache):
        if self.fail_linear:
            raise RuntimeError('no fp8 GEMM for this shape')
        self.linear_calls.append(dict(module=module, recipe=recipe, cache=cache, direct=isinstance(weight, FakeWeight),
                                      x_dtype=x.dtype, requires_grad=getattr(weight, 'requires_grad', False),
                                      x_shape=tuple(x.shape)))
        if isinstance(weight, FakeWeight):
            w = weight.dequantize()
        elif cache:
            if module.cached is None:
                module.cached = emulate_fp8(weight.detach())
            w = module.cached
        else:
            w = emulate_fp8(weight)
        return F.linear(emulate_fp8(x), w, bias)

    def fp8_weight(self, data, scale_inv, dtype):
        return FakeWeight(data, scale_inv, dtype)

    def thd_ok(self, tensor):
        return self.thd

    def make_attention(self, heads, kv_heads, head_dim, layout, mask_type, scale):
        return FakeAttention((heads, kv_heads, head_dim, layout, mask_type, scale))

    def prime_attention(self, module, recipe, amax_fwd, amax_bwd):
        module.primed = (recipe, amax_fwd.clone(), None if amax_bwd is None else amax_bwd.clone())

    def run_attention(self, module, recipe, q, k, v, mask_type, attention_mask=None, cu_seqlens_q=None,
                      cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None):
        if self.fail_attention:
            raise RuntimeError('no fused attention backend')
        module.calls += 1
        self.attention_calls.append(dict(module=module, mask_type=mask_type, mask=attention_mask,
                                         cu=cu_seqlens_q, grad=torch.is_grad_enabled(), recipe=recipe))
        heads, kv_heads, _, layout, _, scale = module.signature
        q, k, v = emulate_fp8(q), emulate_fp8(k), emulate_fp8(v)
        if layout == 'thd':
            outs = []
            for i in range(len(cu_seqlens_q) - 1):
                a, b = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
                c, d = int(cu_seqlens_kv[i]), int(cu_seqlens_kv[i + 1])
                o = F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], k[c:d].transpose(0, 1)[None],
                                                   v[c:d].transpose(0, 1)[None], scale=scale,
                                                   is_causal=mask_type == 'padding_causal', enable_gqa=True)
                outs.append(o[0].transpose(0, 1))
            out = torch.cat(outs)
            return out.reshape(out.shape[0], -1)
        mask = None
        if attention_mask is not None:
            # As TE: a padding mask only says how many keys each item keeps, the first ones.
            lengths = (~attention_mask[1]).sum(-1, keepdim=True)
            mask = torch.arange(k.shape[1]) < lengths
        if mask_type == 'padding_causal':
            mask = mask & torch.ones(q.shape[1], k.shape[1], dtype=torch.bool).tril()
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                             is_causal=mask_type == 'causal', scale=scale, enable_gqa=True)
        out = out.transpose(1, 2)
        return out.reshape(*out.shape[:2], -1)

    def begin_scope(self):
        self.scopes += 1

    def end_scope(self, update):
        self.updates += bool(update)

    def discard_amax(self, module):
        module.discarded = getattr(module, 'discarded', 0) + 1

    def pin_softmax_scale(self, module, recipe):
        module.pinned = getattr(module, 'pinned', 0) + 1


@pytest.fixture
def te():
    backend = FakeTE()
    fp8_training.reset(backend)
    yield backend
    attention_util.uninstall()
    fp8_training.reset()


def settings(**table):
    config = {'model': {'type': 'flux'}, 'adapter': {'type': 'lora'}, 'fp8_training': dict(table)}
    fp8_training.apply_fp8_training_config_defaults(config)
    fp8_training.configure_settings(config)
    return config


class Attention(nn.Module):
    def __init__(self, dim, heads, mask=None):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.mask = mask

    def forward(self, x):
        b, s, _ = x.shape
        q, k, v = self.qkv(x).view(b, s, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
        return self.out(o.transpose(1, 2).reshape(b, s, -1))


class Block(nn.Module):
    def __init__(self, dim=32, heads=2, odd=False):
        super().__init__()
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.odd = nn.Linear(dim, 5) if odd else None

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.mlp(x)


class Net(nn.Module):
    def __init__(self, blocks=2, dim=32, odd=False):
        super().__init__()
        self.proj_in = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([Block(dim, odd=odd) for _ in range(blocks)])
        self.final = nn.Linear(dim, dim)

    def forward(self, x):
        x = self.proj_in(x)
        for block in self.blocks:
            x = block(x)
        return self.final(x)


class Pipeline:
    adapter_target_modules = ['Block']

    def __init__(self, net):
        self.diffusion_model = net
        self.model_config = {'dtype': torch.bfloat16}

    def fp8_target_model(self):
        return self.diffusion_model


def test_attention_keys_of_a_feature_that_is_off_are_ignored_with_a_warning(capsys):
    for table, key in (({'attention': True, 'attention_min_tokens': 4096}, 'attention_min_tokens'),
                       ({'attention_min_tokens': 4096}, 'attention_min_tokens'),
                       ({'attention_amax_history': 8}, 'attention_amax_history'),
                       ({'attention_recipe': 'mxfp8'}, 'attention_recipe'),
                       ({'attention': True, 'attention_recipe': 'mxfp8', 'attention_amax_history': 8},
                        'attention_amax_history')):
        from utils import common
        common._warned.clear()      # the same warning is printed once per process
        config = {'model': {'type': 'flux'}, 'fp8_training': dict(table)}
        assert fp8_training.apply_fp8_training_config_defaults(config) is not None
        assert f'{key} is ignored' in capsys.readouterr().out


def test_config_defaults_and_refusals():
    config = {'model': {'type': 'flux'}, 'fp8_training': {}}
    table = fp8_training.apply_fp8_training_config_defaults(config)
    assert table == {'recipe': 'block', 'weights': 'dequantize', 'exclude': [], 'cache_frozen_weights': False,
                     'attention': False, 'attention_recipe': 'delayed', 'attention_amax_history': 16,
                     'attention_min_tokens': 8192, 'outside_blocks': False, 'text_encoder': False,
                     'teacher': False}
    assert fp8_training.apply_fp8_training_config_defaults({'model': {'type': 'flux'}}) is None

    def refused(table, match, **top):
        config = {'model': {'type': top.pop('model_type', 'flux')}, 'fp8_training': table, **top}
        with pytest.raises(ValueError, match=match):
            fp8_training.apply_fp8_training_config_defaults(config)

    refused({'recipes': 'block'}, r"unknown keys \['recipes'\]")
    refused({'recipe': 'delayed'}, 'recipe must be one of')
    refused({'recipe': 'mxfp4'}, "recipe must be one of 'block', 'current', 'mxfp8'")
    refused({'weights': 'fp8'}, 'weights must be one of')
    refused({'exclude': ['(']}, 'is not a regular expression')
    refused({'exclude': [1]}, 'list of regular expressions')
    refused({'attention': 'yes'}, "attention must be true, false or 'auto'")
    refused({'attention': 1}, "attention must be true, false or 'auto'")
    refused({'attention': 'auto', 'attention_min_tokens': 0}, 'whole number of tokens')
    refused({'attention': 'auto', 'attention_min_tokens': True}, 'whole number of tokens')
    refused({'attention_amax_history': 0}, 'from 1 to 1024')
    refused({'outside_blocks': 'yes'}, 'outside_blocks must be true or false')
    refused({'teacher': 1}, 'teacher must be true or false')
    refused({'text_encoder': 1}, 'text_encoder must be true or false')
    refused({'attention': True, 'attention_recipe': 'block'}, "attention_recipe must be one of 'delayed', 'mxfp8'")
    refused({'attention': True, 'attention_recipe': True}, "attention_recipe must be one of 'delayed', 'mxfp8'")
    refused({'weights': 'direct'}, "needs an \\[adapter\\]")
    refused({'weights': 'direct'}, 'use_dora', adapter={'use_dora': True})
    refused({'cache_frozen_weights': True}, 'applies only to frozen base weights')
    refused({'cache_frozen_weights': True}, 'blocks_to_swap', adapter={}, blocks_to_swap=4)
    config = {'model': {'type': 'flux'}, 'adapter': {}, 'fp8_training': {'exclude': 'adaLN', 'weights': 'direct'}}
    assert fp8_training.apply_fp8_training_config_defaults(config)['exclude'] == ['adaLN']


def test_attention_conflicts_are_refused_once_the_gpu_is_known(te, monkeypatch):
    """attention with compile or Cosmos is asked in check_environment, after the backend: where the
    backend drops attention (sm120) the key is ignored with a warning and conflicts with nothing."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    def config(attention=True, **top):
        return {'model': {'type': top.pop('model_type', 'flux')}, 'fp8_training': {'attention': attention}, **top}

    cases = [(config(compile=True), "attention = True cannot be combined with compile = true"),
             (config('auto', compile=True), "attention = 'auto' cannot be combined with compile = true"),
             (config(model_type='cosmos'), 'attention = True does not apply to cosmos')]
    for cfg, match in cases:
        fp8_training.apply_fp8_training_config_defaults(cfg)        # nothing is refused at config time
        with pytest.raises(ValueError, match=match):
            fp8_training.check_environment(cfg)
        # the backend drops attention on this GPU: no conflict, and report() still knows it was asked for
        te.check = lambda settings_: setattr(settings_, 'attention', False)
        fp8_training.check_environment(cfg)
        assert fp8_training._settings.attention is False and fp8_training._settings.attention_requested
        del te.check
    for cfg in (config(False, compile=True), config(False, model_type='cosmos')):
        fp8_training.apply_fp8_training_config_defaults(cfg)
        fp8_training.check_environment(cfg)


def test_train_py_wires_fp8_training():
    source = (ROOT / 'train.py').read_text()
    for call in ('fp8_training.apply_fp8_training_config_defaults(config)', 'fp8_training.check_environment(config)',
                 'fp8_training.prepare_model(model)', 'fp8_training.step_scope(training=True)',
                 'fp8_training.step_scope(training=False)', 'fp8_training.disabled()', 'fp8_training.report()'):
        assert call in source, call
    # Converted before the adapter wraps the Linear layers.
    assert source.index('fp8_training.prepare_model(model)') < source.index('model.configure_adapter(adapter_config)')


def test_convert_replaces_block_linears_and_keeps_parameters(te):
    settings(exclude=['mlp\\.2'])
    torch.manual_seed(0)
    net = Net(odd=True)
    before = {name: p for name, p in net.named_parameters()}
    keys = set(net.state_dict())
    reference = copy.deepcopy(net)
    summary = fp8_training.prepare_model(Pipeline(net))
    # qkv, out, mlp.0 in each of the two blocks; mlp.2 excluded, odd (out_features 5) does not fit.
    assert summary['fp8'] == 6 and summary['excluded'] == 2 and summary['unfit'] == 2
    assert isinstance(net.blocks[0].attn.qkv, fp8_training.Fp8Linear)
    assert not isinstance(net.blocks[0].mlp[2], fp8_training.Fp8Linear)
    assert not isinstance(net.proj_in, fp8_training.Fp8Linear)
    assert set(net.state_dict()) == keys
    for name, p in net.named_parameters():
        assert p is before[name]
    x = torch.randn(2, 8, 32)
    out, expected = net(x), reference(x)
    assert len(te.linear_calls) == 6
    assert not torch.equal(out, expected)
    torch.testing.assert_close(out, expected, rtol=0.1, atol=0.1)


def test_a_model_keeps_its_fp8_keep_modules_whatever_exclude_says(te):
    settings()
    net = Net(blocks=2)

    class KeepingPipeline(Pipeline):
        fp8_keep_modules = ['mlp\\.0']

    summary = fp8_training.prepare_model(KeepingPipeline(net))
    # qkv, out and mlp.2 in each block run in fp8; mlp.0 is the model's own to keep.
    assert summary['fp8'] == 6 and summary['kept'] == 2 and summary['excluded'] == 0
    assert not isinstance(net.blocks[0].mlp[0], fp8_training.Fp8Linear)
    assert isinstance(net.blocks[0].mlp[2], fp8_training.Fp8Linear)


def test_minimax_h3_keeps_its_adaln_projections_out_of_fp8():
    from models.minimax_h3 import MinimaxH3Pipeline
    from models.p_h3_image import PH3ImagePipeline
    for cls in (MinimaxH3Pipeline, PH3ImagePipeline):
        keep = [re.compile(p) for p in cls.fp8_keep_modules]
        assert any(p.search('blocks.3.adaln_proj.linear') for p in keep)
        assert any(p.search('token_refiner.blocks.0.adaln_proj.linear') for p in keep)
        assert not any(p.search('blocks.3.attn.qkv') or p.search('blocks.3.mlp.fc1') for p in keep)


def test_full_finetune_gradients_reach_the_weights(te):
    settings()
    net = Net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    net(torch.randn(2, 8, 32)).square().mean().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert all(call['requires_grad'] for call in te.linear_calls)


@pytest.mark.parametrize('tokens', [16, 7], ids=['16-tokens', 'padded-7-tokens'])
@pytest.mark.parametrize('adapter', ['lora', 'lokr', 'dora', 'oplora'])
def test_adapters_wrap_fp8_layers(te, adapter, tokens):
    settings()
    torch.manual_seed(0)
    net = Net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    targets = [n for n, m in net.named_modules() if isinstance(m, fp8_training.Fp8Linear)]
    if adapter == 'lokr':
        config = peft.LoKrConfig(r=4, alpha=4, target_modules=targets)
    else:
        config = peft.LoraConfig(r=4, lora_alpha=4, target_modules=targets, use_dora=adapter == 'dora')
    model = peft.get_peft_model(net, config)
    for name, p in model.named_parameters():
        if p.requires_grad:
            # Adapters start as a zero update, where some factors get no gradient.
            nn.init.normal_(p, std=0.1)
    if adapter == 'oplora':
        from utils.oplora import OPLoRAProjector
        projector = OPLoRAProjector.build(model, rank=2, full_svd=True)
        assert len(projector) == len(targets)
        projector.project()
    model(torch.randn(1, tokens, 32)).square().mean().backward()
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert trained and all(p.grad is not None and p.grad.abs().sum() > 0 for _, p in trained)
    assert te.linear_calls and not any(call['requires_grad'] for call in te.linear_calls)
    # every base layer ran fp8, a 7-token call on rows padded to 16
    assert all(math.prod(call['x_shape'][:-1]) % 16 == 0 for call in te.linear_calls)
    assert fp8_training.counts()[0]['fp8'] == len(te.linear_calls) == len(targets)


def test_bf16_for_calls_and_layers_fp8_cannot_take(te):
    settings()
    net = Net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    layer = net.blocks[0].mlp[0]
    with fp8_training.disabled():
        layer(torch.ones(16, 32))
    assert not te.linear_calls
    te.fail_linear = True
    torch.testing.assert_close(layer(torch.ones(16, 32)), F.linear(torch.ones(16, 32), layer.weight, layer.bias))
    assert layer.fp8_ok is False
    te.fail_linear = False
    layer(torch.ones(16, 32))
    assert not te.linear_calls
    other = net.blocks[0].mlp[2]
    other(torch.ones(16, 64))
    te.fail_linear = True
    with pytest.raises(RuntimeError, match='no fp8 GEMM'):
        other(torch.ones(16, 64))


def test_out_features_must_be_a_multiple_of_16(te):
    # the input-gradient GEMM reduces over out_features
    settings()

    class Wide(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(32, 24)
            self.b = nn.Linear(32, 48)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Wide()])

    class WidePipeline(Pipeline):
        adapter_target_modules = ['Wide']

    net = Holder()
    summary = fp8_training.prepare_model(WidePipeline(net))
    assert summary['fp8'] == 1 and summary['unfit'] == 1
    assert isinstance(net.blocks[0].b, fp8_training.Fp8Linear) and not isinstance(net.blocks[0].a, fp8_training.Fp8Linear)


def test_cache_frozen_weights_only_for_frozen_layers(te):
    settings(cache_frozen_weights=True)
    net = Net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    net.blocks[0].mlp[0].weight.requires_grad_(False)
    net(torch.randn(1, 16, 32))
    cached = {id(c['module']): c['cache'] for c in te.linear_calls}
    assert cached[id(net.blocks[0].mlp[0]._te[0])] is True
    assert cached[id(net.blocks[0].mlp[2]._te[0])] is False


def test_passes_over_one_frozen_weight_keep_one_fp8_copy(te):
    """A looped model (utils/loop) has the weight in a layer a pass."""
    for cache in (True, False):
        settings(cache_frozen_weights=cache)
        net = Net(blocks=3)
        net.requires_grad_(False)
        net.blocks[1].mlp[0].weight = net.blocks[0].mlp[0].weight
        fp8_training.prepare_model(Pipeline(net))
        net(torch.randn(1, 16, 32))
        first, second, other = (block.mlp[0]._te[0] for block in net.blocks)
        assert (first is second) == cache and first is not other
    # A weight that is trained has no copy to share.
    settings(cache_frozen_weights=True)
    net = Net(blocks=2)
    net.blocks[1].mlp[0].weight = net.blocks[0].mlp[0].weight
    fp8_training.prepare_model(Pipeline(net))
    net(torch.randn(1, 16, 32))
    assert net.blocks[0].mlp[0]._te[0] is not net.blocks[1].mlp[0]._te[0]


def test_a_stored_weight_of_several_passes_is_dequantized_once(te):
    settings()
    net = Net(blocks=2)
    net.blocks[0].mlp[0]._parameters['weight'] = StoredQuantized(net.blocks[0].mlp[0].weight.detach())
    net.blocks[1].mlp[0]._parameters['weight'] = net.blocks[0].mlp[0]._parameters['weight']
    fp8_training.prepare_model(Pipeline(net))
    assert net.blocks[0].mlp[0].weight is net.blocks[1].mlp[0].weight is not net.blocks[0].mlp[2].weight


class StoredQuantized:
    """ComfyUI's QuantizedTensor as far as fp8_training looks at it."""

    class Params:
        def __init__(self, scale, shape):
            self.scale, self.orig_shape, self.orig_dtype = scale, shape, torch.bfloat16

    def __init__(self, value, layout='TensorCoreFP8E4M3Layout'):
        scale = value.abs().amax().float() / 448
        self._qdata = (value / scale).to(torch.float8_e4m3fn)
        self._params = self.Params(scale.reshape(()), tuple(value.shape))
        self._layout_cls = layout
        self.requires_grad = False
        self.shape = value.shape
        self.dtype = torch.bfloat16

    def dequantize(self):
        return self._qdata.float() * self._params.scale


def quantized_net(layout='TensorCoreFP8E4M3Layout'):
    torch.manual_seed(0)
    net = Net(blocks=1)
    stored = {}
    for name, module in net.named_modules():
        if isinstance(module, nn.Linear) and name.startswith('blocks'):
            stored[name] = StoredQuantized(module.weight.detach(), layout)
            module._parameters['weight'] = stored[name]
    return net, stored


def test_mxfp8_needs_multiples_of_32_where_block_scaling_takes_16(te):
    """MXFP8's block is 32 values: a layer whose in_features or out_features is only a multiple of 16
    runs fp8 with the other recipes and stays bf16 with mxfp8."""

    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.narrow_out = nn.Linear(32, 48)
            self.narrow_in = nn.Linear(48, 64)
            self.fits = nn.Linear(64, 64)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Mixed()])

    class MixedPipeline(Pipeline):
        adapter_target_modules = ['Mixed']

    for recipe, fp8_layers in (('block', 3), ('current', 3), ('mxfp8', 1)):
        fp8_training.reset(te)
        settings(recipe=recipe)
        net = Holder()
        summary = fp8_training.prepare_model(MixedPipeline(net))
        assert summary['fp8'] == fp8_layers and summary['unfit'] == 3 - fp8_layers, recipe
        assert isinstance(net.blocks[0].fits, fp8_training.Fp8Linear)
        assert net.blocks[0].fits.fp8_recipe == recipe
        assert isinstance(net.blocks[0].narrow_out, fp8_training.Fp8Linear) == (recipe != 'mxfp8')


def test_mxfp8_startup_line_names_the_alignment_of_the_layers_left_out(te, capsys):
    settings(recipe='mxfp8')
    net = Net(blocks=1, odd=True)
    fp8_training.prepare_model(Pipeline(net))
    out = capsys.readouterr().out
    assert "recipe 'mxfp8'" in out and 'multiples of 32' in out and '(32->5)' in out


def test_mxfp8_pads_tokens_to_a_multiple_of_32(te, capsys):
    """MXFP8 quantizes the activations in groups of 32 along the tokens in the weight-gradient GEMM:
    counts that are only a multiple of 16 are padded to 32, with the same output and gradients."""
    settings(recipe='mxfp8')
    torch.manual_seed(0)
    net = Net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    layer = net.blocks[0].mlp[0]
    for shape in ((16, 32), (2, 24, 32), (45, 32), (64, 32)):
        x = torch.randn(*shape)
        tokens = x.numel() // 32
        xs = x.detach().clone().requires_grad_()
        layer.weight.grad = None
        out = layer(xs)
        assert math.prod(te.linear_calls[-1]['x_shape'][:-1]) % 32 == 0 and out.shape == (*shape[:-1], 64)
        # a call that is already a multiple of 32 goes through as it is
        assert (te.linear_calls[-1]['x_shape'][0] == tokens) == (tokens % 32 == 0)
        assert te.linear_calls[-1]['recipe'] == 'mxfp8'
        out.square().sum().backward()
        grads = xs.grad.clone(), layer.weight.grad.clone()
        rows = torch.cat([x.reshape(tokens, 32), torch.zeros(-tokens % 32, 32)]).requires_grad_()
        layer.weight.grad = None
        full = layer(rows)
        full[:tokens].square().sum().backward()
        torch.testing.assert_close(out.reshape(tokens, 64), full[:tokens].detach())
        torch.testing.assert_close(grads[0].reshape(tokens, 32), rows.grad[:tokens])
        torch.testing.assert_close(grads[1], layer.weight.grad)
    counts = fp8_training.counts()[0]
    assert counts['fp8'] == 8 and counts['fp8 calls padded to a multiple of 32 tokens'] == 3
    assert 'fp8 calls padded to a multiple of 16 tokens' not in counts
    capsys.readouterr()
    fp8_training.report()
    assert '(3 of them padded to a multiple of 32 tokens)' in capsys.readouterr().out


def test_mxfp8_leaves_stored_e4m3_weights_on_current_scaling(te):
    settings(weights='direct', recipe='mxfp8')
    net, stored = quantized_net()
    summary = fp8_training.prepare_model(Pipeline(net))
    assert summary['direct'] == 4 and summary['dequantized'] == 0
    layer = net.blocks[0].attn.qkv
    assert layer.fp8_recipe == 'current' and layer.weight is stored['blocks.0.attn.qkv']
    layer(torch.randn(16, 32))
    assert te.linear_calls[-1]['direct'] and te.linear_calls[-1]['recipe'] == 'current'
    assert 'padded' not in ''.join(fp8_training.counts()[0])


class StoredMixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.stored_narrow = nn.Linear(32, 48)
        self.plain_narrow = nn.Linear(32, 48)
        self.plain_fits = nn.Linear(64, 64)
        self.stored_fits = nn.Linear(64, 64)
        for layer in (self.stored_narrow, self.stored_fits):
            layer._parameters['weight'] = StoredQuantized(layer.weight.detach())


class StoredHolder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([StoredMixed()])


class StoredPipeline(Pipeline):
    adapter_target_modules = ['StoredMixed']


def test_mxfp8_direct_layers_need_16_and_dequantized_ones_32(te, capsys):
    """'direct' keeps a stored per-tensor e4m3 weight on the 'current' recipe, so a 48-wide one runs fp8
    under recipe = 'mxfp8'; the same layer dequantized would be an MXFP8 layer and stays out."""
    torch.manual_seed(0)
    settings(recipe='mxfp8', weights='direct')
    net = StoredHolder()
    summary = fp8_training.prepare_model(StoredPipeline(net))
    block = net.blocks[0]
    assert summary['direct'] == 2 and summary['unfit'] == 1 and summary['fp8'] == 3
    assert (block.stored_narrow.fp8_mode, block.stored_narrow.fp8_recipe) == ('direct', 'current')
    assert (block.stored_fits.fp8_mode, block.stored_fits.fp8_recipe) == ('direct', 'current')
    assert (block.plain_fits.fp8_mode, block.plain_fits.fp8_recipe) == ('quantize', 'mxfp8')
    assert not isinstance(block.plain_narrow, fp8_training.Fp8Linear)
    out = capsys.readouterr().out
    assert ("multiples of 32, 16 for the stored e4m3 weights run with recipe 'current'): "
            "blocks.0.plain_narrow (32->48)") in out

    # a call of 5 tokens: 16 for the direct layer, 32 for the MXFP8 one, and the report lists both
    block.stored_narrow(torch.randn(5, 32))
    block.plain_fits(torch.randn(5, 64))
    assert [call['x_shape'][0] for call in te.linear_calls] == [16, 32]
    capsys.readouterr()
    fp8_training.report()
    assert ('2 Linear calls ran fp8 (1 of them padded to a multiple of 16 tokens, 1 of them padded to a multiple '
            'of 32 tokens)') in capsys.readouterr().out

    # dequantized instead: the stored 48-wide layer is not an MXFP8 layer and keeps its stored weight
    fp8_training.reset(te)
    settings(recipe='mxfp8', weights='dequantize')
    net = StoredHolder()
    summary = fp8_training.prepare_model(StoredPipeline(net))
    block = net.blocks[0]
    assert summary['dequantized'] == 1 and summary['unfit'] == 2 and summary['direct'] == 0
    assert isinstance(block.stored_fits, fp8_training.Fp8Linear) and block.stored_fits.fp8_recipe == 'mxfp8'
    assert not isinstance(block.stored_narrow, fp8_training.Fp8Linear)
    assert isinstance(block.stored_narrow.weight, StoredQuantized)
    out = capsys.readouterr().out
    assert 'multiples of 32): ' in out and '16 for the stored' not in out
    assert 'blocks.0.stored_narrow (32->48)' in out and 'blocks.0.plain_narrow (32->48)' in out


@contextlib.contextmanager
def in_block(name='blocks.0'):
    """A call has an attention site only inside a transformer block."""
    fp8_training._attention.stack.append(fp8_training._Block(name))
    try:
        yield
    finally:
        fp8_training._attention.stack.pop()


def mxfp8_attention_net(blocks=2):
    """Head size 32 and sequences of 128: what TE's MXFP8 attention takes."""
    torch.manual_seed(0)
    return Net(blocks=blocks, dim=64).to(torch.bfloat16)


def test_mxfp8_attention_runs_fp8_from_its_first_call_without_calibration(te):
    net = mxfp8_attention_net()
    setup_attention(net, attention_recipe='mxfp8')
    reference = copy.deepcopy(net)
    x = inputs(2, 128, 64)
    out = train_step(net, x)
    sites = fp8_training._attention.sites
    assert len(sites) == 2 and all(s.state == 'active' for s in sites.values())
    assert len(te.attention_calls) == 2 and fp8_training.counts()[1] == {'fp8': 2}
    assert {call['recipe'] for call in te.attention_calls} == {('mxfp8',)}
    assert 'bf16 calibration' not in fp8_training.counts()[1]
    # no scales to measure or pin: the module is never primed
    assert all(s.module.primed is None and not hasattr(s.module, 'pinned') for s in sites.values())
    # fp8 emulated with e4m3: close to the bf16 net, not equal to it
    assert (out - reference(x)).float().norm() / reference(x).float().norm() < 0.2
    assert not torch.equal(out, reference(x))

    def gradients(checkpoint):
        net.zero_grad()
        train_step(net, x, checkpoint)
        return {name: p.grad.clone() for name, p in net.named_parameters()}
    plain = gradients(None)
    # a second step, an evaluation pass and a recomputation all run fp8 with nothing to update, and the
    # recomputation gives the gradients of the run without checkpointing
    for checkpoint in ('reentrant', 'non_reentrant'):
        got = gradients(checkpoint)
        for name in plain:
            torch.testing.assert_close(got[name], plain[name], msg=lambda m, n=name: f'{checkpoint} {n}: {m}')
    with fp8_training.step_scope(training=False):
        net(x)
    counts = fp8_training.counts()[1]
    assert counts['fp8'] > 2 and counts['fp8'] == len(te.attention_calls) and set(counts) == {'fp8'}
    assert not any(hasattr(s.module, 'pinned') or hasattr(s.module, 'discarded') for s in sites.values())
    assert len(sites) == 2


def test_mxfp8_attention_runs_the_calls_te_cannot_take_without_fp8_and_counts_why(te):
    # head size 16 (dim 32 over 2 heads) is not a multiple of 32
    narrow = attention_net(blocks=1)
    setup_attention(narrow, attention_recipe='mxfp8')
    train_step(narrow, inputs(2, 128, 32))
    assert fp8_training.counts()[1] == {'head_dim 16 (attention_recipe mxfp8 needs a multiple of 32)': 1}
    # a causal call fits (inside a block: a call has a site only there), one of another length does not
    fp8_training.reset(te)
    causal = mxfp8_attention_net(blocks=1)
    setup_attention(causal, attention_recipe='mxfp8')
    for length in (128, 100):
        q = torch.randn(1, 2, length, 32, dtype=torch.bfloat16)
        with fp8_training.step_scope(training=True), in_block():
            out = attention_util.fp8_dense(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), None, True,
                                           lambda: REAL_SDPA(q, q, q, is_causal=True).transpose(1, 2))
        assert out.shape == (1, length, 2, 32)
    assert fp8_training.counts()[1] == {'fp8': 1, fp8_training.MXFP8_CAUSAL_REASON: 1}
    assert [call['mask_type'] for call in te.attention_calls] == ['causal']


def padded_mxfp8_calls():
    """(name, call(q, k, v), q, k, v, mask or None) of every kind MXFP8 attention pads."""
    generator = torch.Generator().manual_seed(1)

    def random(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    def sdpa(mask=None):
        return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.shape[1] != k.shape[1])

    prefix = torch.arange(200)[None] < torch.tensor([200, 1, 40])[:, None]
    holes = prefix.clone()
    holes[0, 20:90] = False
    whole = torch.arange(256)[None] < torch.tensor([256, 7, 129])[:, None]
    yield 'length', sdpa(), random(3, 4, 100, 32), random(3, 4, 200, 32), random(3, 4, 200, 32), None
    for name, keep in (('prefix', prefix), ('holes', holes), ('whole length', whole)):
        mask = keep[:, None, None]
        n = keep.shape[1]
        yield name, sdpa(mask), random(3, 4, 150, 32), random(3, 2, n, 32), random(3, 2, n, 32), mask

    def dense(q, k, v):
        return attention_util.fp8_dense(*(t.transpose(1, 2) for t in (q, k, v)), None, False, no_fallback).transpose(1, 2)

    close = torch.arange(200)[None] < torch.tensor([200, 90, 140])[:, None]

    def packed(q, k, v):
        return attention_util.flash_unpadded(*(t.transpose(1, 2) for t in (q, k, v)), close,
                                             fallback=no_fallback).transpose(1, 2)
    yield 'dense', dense, random(3, 4, 100, 32), random(3, 4, 200, 32), random(3, 4, 200, 32), None
    yield 'packed', packed, random(3, 4, 200, 32), random(3, 4, 200, 32), random(3, 4, 200, 32), close[:, None, None]


def no_fallback():
    raise AssertionError('the call ran without fp8')


@pytest.mark.parametrize('kind', ['length', 'prefix', 'holes', 'whole length', 'dense', 'packed'])
def test_mxfp8_attention_pads_what_its_kernel_does_not_take(te, kind):
    """Calls of another length, with a padding mask or packed: TE gets multiples of 128 with zeros under both masks, and
    the caller gets the rows and the gradients of the plain attention under its mask."""
    call, q, k, v, mask = next(row[1:] for row in padded_mxfp8_calls() if row[0] == kind)
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    seen = []
    run = te.run_attention
    te.run_attention = lambda *a, **kw: seen.append((a, kw)) or run(*a, **kw)

    def step(function):
        leaves = [t.clone().requires_grad_() for t in (q, k, v)]
        out = function(*leaves)
        if kind == 'packed':
            out = out * mask.transpose(2, 3)
        return [out.detach(), *torch.autograd.grad(out, leaves, torch.ones_like(out))]
    with fp8_training.step_scope(training=True), in_block():
        got = step(call)
    want = step(lambda q, k, v: REAL_SDPA(q, k, v, attn_mask=mask, enable_gqa=q.shape[1] != k.shape[1]))
    for name, g, w in zip(('out', 'dq', 'dk', 'dv'), got, want):
        assert (g - w).float().norm() / w.float().norm() < 0.2, name
    assert fp8_training.counts()[1] == {'fp8': 1}
    (_, _, tq, tk, tv, mask_type), kwargs = seen[-1]
    assert mask_type == 'padding' and tk.shape == tv.shape
    assert tq.shape[1] % 128 == 0 and tk.shape[1] % 128 == 0 and tq.shape[1] - q.shape[2] < 128
    mask_q, mask_k = kwargs['attention_mask']
    lengths_q = mask.sum(-1).flatten().tolist() if kind == 'packed' else [q.shape[2]] * 3
    lengths_k = [k.shape[2]] * 3 if mask is None else mask.sum(-1).flatten().tolist()
    for tensor, hidden, lengths in ((tq, mask_q, lengths_q), (tk, mask_k, lengths_k), (tv, mask_k, lengths_k)):
        assert hidden.shape == (3, 1, 1, tensor.shape[1])
        assert (~hidden).sum(-1).flatten().tolist() == lengths
        assert not tensor[hidden[:, 0, 0]].any(), 'zeros in the padding: MXFP8 scales are shared by 32 rows'


def test_mxfp8_attention_leaves_calls_that_need_no_padding_as_they_are(te):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    q = torch.randn(2, 2, 128, 32, dtype=torch.bfloat16)
    for mask in (None, torch.ones(2, 1, 1, 128, dtype=torch.bool)):
        with fp8_training.step_scope(training=True), in_block():
            F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    assert [(call['mask_type'], call['mask']) for call in te.attention_calls] == [('no_mask', None)] * 2
    assert not fp8_training._attention.padding_problems, 'nothing padded, nothing to check'


@pytest.mark.parametrize('broken', ['ignores the mask', 'raises'])
def test_padded_mxfp8_attention_that_fails_its_first_check_runs_without_fp8(te, capsys, broken):
    """TE is not known to test this kind of call: one whose numbers are off is not trained with. Whole calls stay fp8."""
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    run = te.run_attention

    def padded_goes_wrong(module, recipe, q, k, v, mask_type, attention_mask=None, **kwargs):
        if mask_type == 'padding':
            if broken == 'raises':
                raise RuntimeError('no such kernel')
            attention_mask = tuple(torch.zeros_like(m) for m in attention_mask)
        return run(module, recipe, q, k, v, mask_type, attention_mask=attention_mask, **kwargs)
    te.run_attention = padded_goes_wrong
    q, whole = torch.randn(2, 2, 100, 32, dtype=torch.bfloat16), torch.randn(2, 2, 128, 32, dtype=torch.bfloat16)
    state = torch.get_rng_state()
    for _ in range(2):
        with fp8_training.step_scope(training=True), in_block():
            torch.testing.assert_close(F.scaled_dot_product_attention(q, q, q), REAL_SDPA(q, q, q))
            F.scaled_dot_product_attention(whole, whole, whole)
    reason = 'padded calls, which failed their start-up check (attention_recipe mxfp8)'
    assert fp8_training.counts()[1] == {'fp8': 2, reason: 2}
    out = capsys.readouterr().out
    assert out.count('WARNING: padded MXFP8 attention') == 1
    assert ('no such kernel' if broken == 'raises' else '% off') in out
    (detail,) = fp8_training._attention.padding_errors.values()
    assert broken != 'raises' or 'no such kernel' in str(detail)
    assert torch.equal(torch.get_rng_state(), state), "the check leaves the run's random numbers alone"


class WrongGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


def padded_mxfp8_call(lq=100, lk=100, kv_heads=2):
    q, k = (torch.randn(2, h, n, 32, dtype=torch.bfloat16) for h, n in ((2, lq), (kv_heads, lk)))
    with fp8_training.step_scope(training=True), in_block():
        return F.scaled_dot_product_attention(q, k, k, enable_gqa=kv_heads != 2)


@pytest.mark.parametrize('factor', [1.3, float('nan')])
@pytest.mark.parametrize('where', ['output', 'q', 'k', 'v'])
def test_the_check_of_padded_mxfp8_calls_reads_the_output_and_every_gradient(te, where, factor):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    run = te.run_attention

    def off(module, recipe, q, k, v, *args, **kwargs):
        inputs = {'q': q, 'k': k, 'v': v}
        if where == 'output':
            return run(module, recipe, q, k, v, *args, **kwargs) * factor
        inputs[where] = WrongGradient.apply(inputs[where], factor)
        return run(module, recipe, *inputs.values(), *args, **kwargs)
    te.run_attention = off
    padded_mxfp8_call()
    assert fp8_training.counts()[1] == {fp8_training.MXFP8_PADDING_REASON: 1}


def test_padded_mxfp8_calls_are_checked_per_kind_of_heads(te):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    for kv_heads in (2, 1, 2):
        padded_mxfp8_call(kv_heads=kv_heads)
    assert sorted(ratio for _, _, ratio in fp8_training._attention.padding_problems) == [1, 2]


def test_running_out_of_memory_in_the_check_says_nothing_about_the_kernel(te):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')

    def out_of_memory(*args, **kwargs):
        raise torch.OutOfMemoryError('out of memory')
    te.run_attention = out_of_memory
    with pytest.raises(torch.OutOfMemoryError):
        padded_mxfp8_call()
    assert not fp8_training._attention.padding_problems


def test_the_check_of_padded_mxfp8_calls_runs_without_autocast(te):
    """Under it the reference, float32 so far, would be rounded as the call it judges is."""
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    seen, run = [], te.run_attention
    te.run_attention = lambda *a, **kw: seen.append(torch.is_autocast_enabled('cpu')) or run(*a, **kw)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        padded_mxfp8_call()
    assert seen == [False, True], 'the check, then the call'


@pytest.mark.parametrize('lq, lk', [(128, 100), (100, 128)])
def test_one_length_that_is_no_multiple_is_enough_to_pad(te, lq, lk):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    padded_mxfp8_call(lq, lk)
    call = te.attention_calls[-1]
    assert call['mask_type'] == 'padding' and [m.shape[-1] for m in call['mask']] == [128, 128]
    assert [int(m.sum()) for m in call['mask']] == [2 * (128 - lq), 2 * (128 - lk)]


@pytest.mark.parametrize('mode', [torch.no_grad, torch.inference_mode])
def test_the_first_padded_mxfp8_call_may_come_without_gradients(te, mode):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    q = torch.randn(2, 2, 100, 32, dtype=torch.bfloat16)
    with fp8_training.step_scope(training=False), in_block(), mode():
        F.scaled_dot_product_attention(q, q, q)
    assert fp8_training.counts()[1] == {'fp8': 1}


def test_mxfp8_attention_falls_back_where_te_refuses_a_site_at_its_first_call(te, capsys):
    """A site starts active (nothing to calibrate) with no module yet; whatever TE or the module's
    construction raises at its first call turns the site off for the run, as for delayed scaling."""
    net = mxfp8_attention_net(blocks=1)
    setup_attention(net, attention_recipe='mxfp8')
    x = inputs(2, 128, 64)
    te.fail_attention = True
    out = train_step(net, x)
    assert torch.isfinite(out).all()
    site = next(iter(fp8_training._attention.sites.values()))
    assert site.state == 'off' and site.error == 'RuntimeError: no fused attention backend' and not site.ok
    assert 'cannot run in fp8' in capsys.readouterr().out
    train_step(net, x)
    assert fp8_training.counts()[1] == {'sites where TE failed': 2}
    # the module itself cannot be made (the call is inside the same guard)
    fp8_training.reset(te)
    net = mxfp8_attention_net(blocks=1)
    setup_attention(net, attention_recipe='mxfp8')
    te.fail_attention = False

    def broken(*args):
        raise RuntimeError('no module')
    te.make_attention = broken
    assert torch.isfinite(train_step(net, x)).all()
    assert next(iter(fp8_training._attention.sites.values())).error == 'RuntimeError: no module'
    assert fp8_training.counts()[1] == {'sites where TE failed': 1}


def test_a_short_call_under_auto_is_not_reported_as_a_shape_to_fix(te):
    net = mxfp8_attention_net(blocks=1)
    settings(attention='auto', attention_recipe='mxfp8')       # attention_min_tokens 8192
    fp8_training.prepare_model(Pipeline(net))
    attention_util.install()
    train_step(net, inputs(2, 100, 64))
    assert fp8_training.counts()[1] == {'sequences shorter than attention_min_tokens': 1}


def attention_backend(monkeypatch, state=None):
    import types
    state = state if state is not None else {'mxfp8': (True, '')}
    te_module = types.SimpleNamespace(
        is_fp8_available=lambda return_reason=False: (True, ''),
        is_mxfp8_available=lambda return_reason=False: state['mxfp8'],
        is_fp8_block_scaling_available=lambda return_reason=False: (True, ''))
    backend = object.__new__(fp8_training.TransformerEngineBackend)
    backend.te, backend.version, backend._recipes = te_module, '2.21.0', {}
    backend.tex = types.SimpleNamespace(get_cublasLt_version=lambda: 120900)

    def gpu(capability, cudnn, name):
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: capability)
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *a: name)
        monkeypatch.setattr(torch.version, 'cuda', '12.9')
        monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: cudnn)
    return backend, gpu, state


def attention_table(attention_recipe, **kw):
    import types
    return types.SimpleNamespace(recipe='current', attention=True, attention_recipe=attention_recipe,
                                 attention_min_tokens=0, **kw)


@pytest.mark.parametrize('attention_recipe', ['delayed', 'mxfp8'])
def test_start_up_refuses_the_te_environment_variables_that_change_what_attention_runs(
        monkeypatch, attention_recipe):
    backend, gpu, _ = attention_backend(monkeypatch)
    gpu((10, 0), 92200, 'NVIDIA B200')
    backend.check(attention_table(attention_recipe))
    own = 'DelayedScaling' if attention_recipe == 'delayed' else 'MXFP8BlockScaling'
    other = 'MXFP8BlockScaling' if attention_recipe == 'delayed' else 'DelayedScaling'
    for value in ('', own):
        monkeypatch.setenv('NVTE_DPA_FP8_RECIPE', value)
        backend.check(attention_table(attention_recipe))
    for value, match in (('F16', 'run every attention call without fp8'), (other, 'replace the attention recipe'),
                         ('Float8CurrentScaling', 'replace the attention recipe')):
        monkeypatch.setenv('NVTE_DPA_FP8_RECIPE', value)
        with pytest.raises(RuntimeError, match=f'NVTE_DPA_FP8_RECIPE={value} is set.*{match}'):
            backend.check(attention_table(attention_recipe))
    monkeypatch.delenv('NVTE_DPA_FP8_RECIPE')
    for value in ('1', 'x'):
        monkeypatch.setenv('NVTE_FP8_DPA_BWD', value)
        backend.check(attention_table(attention_recipe))
    monkeypatch.setenv('NVTE_FP8_DPA_BWD', '0')
    with pytest.raises(RuntimeError, match='NVTE_FP8_DPA_BWD=0 is set.*backward without fp8'):
        backend.check(attention_table(attention_recipe))
    # attention off: the variables are not looked at
    off = attention_table(attention_recipe)
    off.attention = False
    backend.check(off)


def test_mxfp8_attention_checks_the_cudnn_transformer_engine_runs_on(monkeypatch, capsys):
    import types
    backend, gpu, _ = attention_backend(monkeypatch)
    gpu((10, 0), 92400, 'NVIDIA B200')
    # TE loaded an older cuDNN than PyTorch reports: TE's filter drops every MXFP8 call, so start-up stops
    backend.te_cudnn = lambda: 92000
    with pytest.raises(RuntimeError, match=r"needs cuDNN 9.21 or newer \(cuDNN 92400 \(Transformer Engine's: 92000\)"):
        backend.check(attention_table('mxfp8'))
    backend.te_cudnn = lambda: 92300
    with pytest.raises(RuntimeError, match='known bugs'):
        backend.check(attention_table('mxfp8'))
    # the other way round: PyTorch's cuDNN is too old, TE's is not
    gpu((10, 0), 91900, 'NVIDIA B200')
    backend.te_cudnn = lambda: 92100
    capsys.readouterr()
    backend.check(attention_table('mxfp8'))
    assert "cuDNN 91900 (Transformer Engine's: 92100)" in capsys.readouterr().out
    # TE cannot say: PyTorch's is used; when both agree the line stays short
    backend.te_cudnn = lambda: None
    with pytest.raises(RuntimeError, match='needs cuDNN 9.21'):
        backend.check(attention_table('mxfp8'))
    gpu((10, 0), 92100, 'NVIDIA B200')
    backend.te_cudnn = lambda: 92100
    capsys.readouterr()
    backend.check(attention_table('mxfp8'))
    assert 'cuDNN 92100,' in capsys.readouterr().out

    # TE's own call, from its python package
    for name, module in (('transformer_engine', types.ModuleType('transformer_engine')),
                         ('transformer_engine.pytorch', types.ModuleType('transformer_engine.pytorch')),
                         ('transformer_engine.pytorch.utils', types.ModuleType('transformer_engine.pytorch.utils'))):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules['transformer_engine.pytorch.utils'].get_cudnn_version = lambda: (9, 21, 1)
    assert fp8_training.TransformerEngineBackend.te_cudnn() == 92101
    del sys.modules['transformer_engine.pytorch.utils'].get_cudnn_version
    assert fp8_training.TransformerEngineBackend.te_cudnn() is None


def test_fp8_attention_is_dropped_on_exactly_compute_capability_12_0(monkeypatch, capsys):
    """TE compares (major, minor) == (12, 0): GB10 (12.1) keeps its fp8 attention."""
    backend, gpu, state = attention_backend(monkeypatch)
    state['mxfp8'] = (False, 'MXFP8 is not supported on 12.0+ architectures yet.')
    gpu((12, 1), 92100, 'NVIDIA GB10')
    delayed = attention_table('delayed')
    backend.check(delayed)
    assert delayed.attention is True
    gpu((12, 0), 92100, 'NVIDIA RTX PRO 6000 Blackwell')
    dropped = attention_table('delayed')
    backend.check(dropped)
    assert dropped.attention is False


def test_report_has_every_rank_join_the_attention_gather_also_where_attention_was_dropped(te, monkeypatch, capsys):
    settings(attention=True)
    fp8_training._settings.attention = False            # check() dropped it on this GPU (sm120)
    gathers = []

    def gather(counter):
        gathers.append(dict(counter))
        return fp8_training.collections.Counter(counter)
    monkeypatch.setattr(fp8_training, '_gather', gather)
    fp8_training.report()
    # the Linear counter and the attention one: the other ranks, with attention on, join both
    assert len(gathers) == 2 and gathers[1] == {fp8_training.NO_ATTENTION_RANK: 1}
    out = capsys.readouterr().out
    assert 'attention' not in out                       # every rank dropped it: nothing to report
    # a mixed cluster: the other rank ran 3 attention calls
    monkeypatch.setattr(fp8_training, '_world_size', lambda: 2)
    monkeypatch.setattr(fp8_training, '_gather', lambda counter: fp8_training.collections.Counter(
        {**counter, 'fp8': 3}))
    fp8_training.report()
    assert ('3 attention calls ran fp8; without fp8: 1 ranks whose GPU has no fp8 attention'
            in capsys.readouterr().out)
    # attention never asked for: no gather at all
    settings(attention=False)
    gathers.clear()
    monkeypatch.setattr(fp8_training, '_gather', gather)
    fp8_training.report()
    assert len(gathers) == 1


def test_mxfp8_attention_runs_packed_varlen_calls_padded(te):
    net = mxfp8_attention_net(blocks=1)
    setup_attention(net, attention_recipe='mxfp8')
    cu = torch.tensor([0, 128, 256], dtype=torch.int32)
    q = torch.randn(256, 2, 32, dtype=torch.bfloat16)
    with fp8_training.step_scope(training=True):
        # a call has a site only inside a transformer block
        fp8_training._attention.stack.append(fp8_training._Block('blocks.0'))
        try:
            attention_util.fp8_varlen(q, q, q, cu, cu, 128, 128, None, False, no_fallback)
        finally:
            fp8_training._attention.stack.pop()
    assert fp8_training.counts()[1] == {'fp8': 1}
    # MXFP8 has no thd kernel, whatever the GPU trains with delayed scaling
    assert te.thd and te.attention_calls[-1]['cu'] is None and te.attention_calls[-1]['mask_type'] == 'padding'


def test_te_backend_checks_the_gpu_for_mxfp8_attention_and_drops_fp8_attention_on_sm120(monkeypatch, capsys):
    import types
    from utils import common
    state = {'mxfp8': (True, '')}
    te_module = types.SimpleNamespace(
        is_fp8_available=lambda return_reason=False: (True, ''),
        is_mxfp8_available=lambda return_reason=False: state['mxfp8'],
        is_fp8_block_scaling_available=lambda return_reason=False: (True, ''))
    backend = object.__new__(fp8_training.TransformerEngineBackend)
    backend.te, backend.version, backend._recipes = te_module, '2.21.0', {}
    backend.tex = types.SimpleNamespace(get_cublasLt_version=lambda: 120900)

    def gpu(capability, cudnn, name, cuda='12.9'):
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: capability)
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *a: name)
        monkeypatch.setattr(torch.version, 'cuda', cuda)
        monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: cudnn)

    def table(**kw):
        return types.SimpleNamespace(recipe='current', attention=True, attention_recipe='mxfp8',
                                     attention_min_tokens=0, **kw)

    gpu((10, 0), 92100, 'NVIDIA B200')
    backend.check(table())
    gpu((10, 0), 92200, 'NVIDIA B200')
    backend.check(table())
    gpu((10, 0), 92400, 'NVIDIA B200')
    backend.check(table())
    for cudnn, message in ((91900, 'needs cuDNN 9.21 or newer'), (92300, 'known bugs'), (92301, 'known bugs')):
        gpu((10, 0), cudnn, 'NVIDIA B200')
        with pytest.raises(RuntimeError, match=message):
            backend.check(table())
    # the delayed attention recipe does not ask for any of it
    gpu((9, 0), 91900, 'NVIDIA H200')
    state['mxfp8'] = (False, 'Device compute capability 10.0 or higher required for MXFP8 execution.')
    delayed = table()
    delayed.attention_recipe = 'delayed'
    backend.check(delayed)
    with pytest.raises(RuntimeError, match=r"attention_recipe = 'mxfp8' cannot run here: Device compute capability 10.0"
                                           r".*attention_recipe = 'delayed'"):
        backend.check(table())
    # Ada: no fp8 attention at all, the existing refusal comes first
    gpu((8, 9), 92100, 'NVIDIA L40S')
    with pytest.raises(RuntimeError, match='needs Hopper'):
        backend.check(table())
    # sm120: TE turns every fp8 attention backend off; the key is ignored with a warning, not refused
    common._warned.clear()
    gpu((12, 0), 92100, 'NVIDIA RTX PRO 6000 Blackwell')
    for recipe in ('delayed', 'mxfp8'):
        settings_ = types.SimpleNamespace(recipe='current', attention='auto', attention_recipe=recipe,
                                          attention_min_tokens=8192)
        capsys.readouterr()
        backend.check(settings_)
        out = capsys.readouterr().out
        assert settings_.attention is False and settings_.attention_min_tokens == 0
        assert 'attention' in out and 'no fp8 attention for NVIDIA RTX PRO 6000' in out
        common._warned.clear()


def test_te_backend_builds_the_attention_recipes():
    import types
    made = []
    recipe_module = types.SimpleNamespace(
        Format=types.SimpleNamespace(E4M3='e4m3', HYBRID='hybrid'),
        MXFP8BlockScaling=lambda **k: made.append(('mxfp8', k)) or 'mxfp8 recipe',
        DelayedScaling=lambda **k: made.append(('delayed', k)) or 'delayed recipe')
    backend = object.__new__(fp8_training.TransformerEngineBackend)
    backend.recipe_module, backend._recipes = recipe_module, {}
    assert backend.attention_recipe(16) == 'delayed recipe'
    assert backend.attention_recipe(16, 'mxfp8') == 'mxfp8 recipe'
    assert made[0][0] == 'delayed' and made[0][1]['amax_history_len'] == 16 and made[0][1]['fp8_dpa'] is True
    assert made[1] == ('mxfp8', {'fp8_format': 'e4m3', 'fp8_dpa': True, 'fp8_mha': False})
    assert backend.attention_recipe(16, 'mxfp8') == 'mxfp8 recipe' and len(made) == 2


def test_te_backend_builds_the_mxfp8_recipe_and_refuses_gpus_that_cannot_run_it(monkeypatch, capsys):
    """The real backend against stand-ins for TE and the CUDA queries (no GPU here)."""
    import types
    made = []
    recipe_module = types.SimpleNamespace(
        Format=types.SimpleNamespace(E4M3='e4m3', HYBRID='hybrid'),
        MXFP8BlockScaling=lambda **k: made.append(('mxfp8', k)) or 'mxfp8 recipe',
        Float8BlockScaling=lambda **k: made.append(('block', k)) or 'block recipe',
        Float8CurrentScaling=lambda **k: made.append(('current', k)) or 'current recipe')
    state = {'mxfp8': (True, '')}
    te_module = types.SimpleNamespace(
        is_fp8_available=lambda return_reason=False: (True, ''),
        is_mxfp8_available=lambda return_reason=False: state['mxfp8'],
        is_fp8_block_scaling_available=lambda return_reason=False: (True, ''))
    backend = object.__new__(fp8_training.TransformerEngineBackend)
    cublaslt = {'version': 120900}
    backend.te, backend.recipe_module, backend.version, backend._recipes = te_module, recipe_module, '2.21.0', {}
    backend.tex = types.SimpleNamespace(get_cublasLt_version=lambda: cublaslt['version'])

    assert backend.linear_recipe('mxfp8') == 'mxfp8 recipe'
    assert made == [('mxfp8', {'fp8_format': 'e4m3'})]
    assert backend.linear_recipe('mxfp8') == 'mxfp8 recipe' and len(made) == 1
    with pytest.raises(ValueError):
        backend.linear_recipe('mxfp4')

    def gpu(capability, cuda, name):
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: capability)
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *a: name)
        monkeypatch.setattr(torch.version, 'cuda', cuda)
        monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: 91300)

    mxfp8 = types.SimpleNamespace(recipe='mxfp8', attention=False)
    gpu((10, 0), '12.8', 'NVIDIA B200')
    backend.check(mxfp8)
    gpu((10, 3), '13.0', 'NVIDIA B300')
    backend.check(mxfp8)
    state['mxfp8'] = (False, 'MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet.')
    gpu((12, 0), '12.9', 'NVIDIA RTX PRO 6000 Blackwell')
    with pytest.raises(RuntimeError, match=r"recipe = 'mxfp8' cannot run here: MXFP8 \(for all gemm layouts\) is not "
                                           r"supported on 12.0\+.*RTX PRO 6000.*recipe = 'block'.*'current'"):
        backend.check(mxfp8)
    state['mxfp8'] = (False, 'Device compute capability 10.0 or higher required for MXFP8 execution.')
    gpu((9, 0), '12.9', 'NVIDIA H200')
    with pytest.raises(RuntimeError, match='compute capability 10.0 or higher'):
        backend.check(mxfp8)
    state['mxfp8'] = (True, '')
    gpu((10, 0), '12.6', 'NVIDIA B200')
    with pytest.raises(RuntimeError, match='MXFP8 GEMMs need CUDA 12.8 or newer'):
        backend.check(mxfp8)
    gpu((10, 0), None, 'NVIDIA B200')       # a PyTorch build without CUDA
    with pytest.raises(RuntimeError, match='MXFP8 GEMMs need CUDA 12.8 or newer'):
        backend.check(mxfp8)
    gpu((10, 0), '12.8', 'NVIDIA B200')
    cublaslt['version'] = 120700
    with pytest.raises(RuntimeError, match=r'MXFP8 GEMMs need cuBLASLt 12.8 or newer, this one is 120700'):
        backend.check(mxfp8)
    cublaslt['version'] = 120800
    backend.check(mxfp8)
    # TE's own refusal names the GPU and wins over the CUDA messages
    state['mxfp8'] = (False, 'Device compute capability 10.0 or higher required for MXFP8 execution.')
    gpu((9, 0), '12.6', 'NVIDIA H200')
    cublaslt['version'] = 120000
    with pytest.raises(RuntimeError) as refused:
        backend.check(mxfp8)
    assert 'compute capability 10.0 or higher' in str(refused.value) and 'need CUDA' not in str(refused.value)
    assert 'Ada, Hopper' in str(refused.value)
    cublaslt['version'] = 120900
    state['mxfp8'] = (True, '')
    # the other recipes do not ask for MXFP8
    state['mxfp8'] = (False, 'no')
    gpu((9, 0), '12.9', 'NVIDIA H200')
    backend.check(types.SimpleNamespace(recipe='block', attention=False))
    backend.check(types.SimpleNamespace(recipe='current', attention=False))


def test_direct_mode_uses_stored_e4m3_weights_with_current_scaling(te):
    settings(weights='direct', recipe='block')
    net, stored = quantized_net()
    summary = fp8_training.prepare_model(Pipeline(net))
    assert summary['direct'] == 4 and summary['dequantized'] == 0
    layer = net.blocks[0].attn.qkv
    assert layer.fp8_recipe == 'current' and layer.weight is stored['blocks.0.attn.qkv']
    layer(torch.randn(16, 32))
    call = te.linear_calls[-1]
    assert call['direct'] and call['recipe'] == 'current'
    plain = Net(blocks=1)
    plain.blocks[0].attn.qkv.weight.data = torch.ones(96, 32, dtype=torch.float8_e4m3fn)
    fp8_training.prepare_model(Pipeline(plain))
    assert plain.blocks[0].attn.qkv.fp8_mode == 'direct'
    plain.blocks[0].attn.qkv(torch.randn(16, 32))
    assert te.linear_calls[-1]['direct']


def test_pre_quant_scale_is_folded_into_the_weight(te):
    # ModelOpt checkpoints in ComfyUI: the layer computes (x * pre_quant_scale) @ W^T.
    settings(weights='direct')
    net, stored = quantized_net()
    layer = net.blocks[0].attn.qkv
    pre = torch.linspace(0.5, 2.0, 32)
    layer.register_buffer('pre_quant_scale', pre)
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    expected = F.linear(x.float() * pre, stored['blocks.0.attn.qkv'].dequantize(), layer.bias.float())
    summary = fp8_training.prepare_model(Pipeline(net))
    # Not 'direct': the stored weight alone is not what the layer multiplies by.
    assert summary['direct'] == 3 and net.blocks[0].attn.qkv.fp8_mode == 'quantize'
    torch.testing.assert_close(net.blocks[0].attn.qkv(x).float(), expected, rtol=0.1, atol=0.15)


def test_dequantize_mode_and_formats_direct_cannot_use(te):
    settings(weights='direct')
    net, stored = quantized_net(layout='TensorCoreMXFP8Layout')
    summary = fp8_training.prepare_model(Pipeline(net))
    assert summary['direct'] == 0 and summary['dequantized'] == 4
    layer = net.blocks[0].attn.qkv
    assert layer.weight.dtype == torch.bfloat16 and layer.fp8_mode == 'quantize'
    torch.testing.assert_close(layer.weight.float(), stored['blocks.0.attn.qkv'].dequantize(), rtol=0.01, atol=0.01)
    # The hidden original no longer holds the stored weight.
    assert layer._source[0].weight is layer.weight
    fp8_training.reset(te)
    settings()
    net, stored = quantized_net()
    assert fp8_training.prepare_model(Pipeline(net))['dequantized'] == 4


def attention_net(blocks=2):
    torch.manual_seed(0)
    return Net(blocks=blocks).to(torch.bfloat16)


def inputs(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16)


def train_step(net, x, checkpoint=None):
    with fp8_training.step_scope(training=True):
        if checkpoint is None:
            out = net(x)
        else:
            h = net.proj_in(x)
            for block in net.blocks:
                h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=checkpoint == 'reentrant')
            out = net.final(h)
        out.square().mean().backward()
    return out


def setup_attention(net, **table):
    settings(attention=True, **table)
    fp8_training.prepare_model(Pipeline(net))
    attention_util.install()


def test_attention_calibrates_then_runs_fp8_with_measured_scales(te):
    net = attention_net()
    setup_attention(net, attention_amax_history=4)
    reference = copy.deepcopy(net)
    x = inputs(2, 16, 32)
    out = train_step(net, x)
    # The calibration step is the bf16 path itself.
    torch.testing.assert_close(out, reference(x))
    assert not te.attention_calls
    sites = fp8_training._attention.sites
    assert len(sites) == 2 and all(s.state == 'active' for s in sites.values())
    site = sites[('blocks.0', 0, (2, 2, 16, 'bshd', 'no_mask', None, torch.bfloat16))]
    recipe, amax_fwd, amax_bwd = site.module.primed
    assert recipe == ('delayed', 4)
    assert amax_fwd[1] == 1 and (amax_fwd > 0).all() and (amax_bwd > 0).all()
    assert te.updates == 1
    # primed with S at 1; pinned there after every update from here on
    assert not hasattr(site.module, 'pinned')
    train_step(net, x)
    assert len(te.attention_calls) == 2 and fp8_training.counts()[1]['fp8'] == 2
    assert {call['recipe'] for call in te.attention_calls} == {('delayed', 4)}
    assert te.updates == 2 and all(s.module.pinned == 1 for s in sites.values())
    with fp8_training.step_scope(training=False):
        net(x)
    assert all(s.module.pinned == 1 for s in sites.values())
    # TE's own use of the (patched) SDPA inside a call is part of that call, not another site.
    assert len(sites) == 2


@pytest.mark.parametrize('checkpoint', ['reentrant', 'non_reentrant'])
def test_attention_sites_are_found_again_by_recomputation(te, checkpoint):
    net = attention_net()
    setup_attention(net)
    x = inputs(2, 16, 32)
    train_step(net, x, checkpoint)
    sites = fp8_training._attention.sites
    # Gradient hooks fired in the backward that follows each recomputation.
    assert len(sites) == 2 and all(s.amax_bwd is not None and (s.amax_bwd > 0).all() for s in sites.values())
    train_step(net, x, checkpoint)
    assert len(fp8_training._attention.sites) == 2
    # Each site ran in the forward and again in its recomputation.
    assert all(s.module.calls == 2 for s in sites.values())


def test_eval_and_calls_outside_a_step_do_not_start_fp8(te):
    net = attention_net()
    setup_attention(net)
    x = inputs(2, 16, 32)
    net(x)
    assert not fp8_training._attention.sites
    with torch.no_grad(), fp8_training.step_scope(training=False):
        net(x)
    sites = fp8_training._attention.sites
    assert len(sites) == 2 and all(s.state == 'calibrating' for s in sites.values())
    assert te.updates == 0
    train_step(net, x)
    assert all(s.state == 'active' for s in sites.values())
    with fp8_training.disabled(), fp8_training.step_scope(training=True):
        net(x)
    assert not te.attention_calls
    with torch.no_grad(), fp8_training.step_scope(training=False):
        net(x)
    # Eval runs fp8, and what it measured is dropped instead of joining the next scale update.
    assert len(te.attention_calls) == 2 and te.updates == 2
    assert all(s.module.discarded == 1 for s in sites.values())


def test_attention_masks(te):
    net = attention_net(blocks=1)
    setup_attention(net)
    x = inputs(2, 16, 32)
    keep = torch.ones(2, 1, 1, 16, dtype=torch.bool)
    keep[1, ..., 10:] = False
    net.blocks[0].attn.mask = keep
    train_step(net, x)
    train_step(net, x)
    call = te.attention_calls[-1]
    assert call['mask_type'] == 'padding'
    assert call['mask'][1][1, 0, 0].tolist() == [False] * 10 + [True] * 6
    reference = copy.deepcopy(net)
    with attention_util.bypass():
        expected = reference(x)
    with fp8_training.step_scope(training=False):
        torch.testing.assert_close(net(x), expected, rtol=0.1, atol=0.1)
    # Kept keys that are not the first ones (padded text before image tokens, as Qwen-Image,
    # Z-Image and Krea 2 build it): they are gathered to the front for TE.
    keep = torch.ones(2, 1, 1, 16, dtype=torch.bool)
    keep[0, ..., 3:7] = False
    net.blocks[0].attn.mask = keep
    train_step(net, x)
    reference = copy.deepcopy(net)
    with attention_util.bypass():
        expected = reference(x)
    with fp8_training.step_scope(training=False):
        torch.testing.assert_close(net(x), expected, rtol=0.1, atol=0.1)
    assert te.attention_calls[-1]['mask'][1][:, 0, 0].tolist() == [[False] * 12 + [True] * 4, [False] * 16]
    net.blocks[0].attn.mask = inputs(1, 1, 16, 16)
    fp8_training.reset_counts()
    train_step(net, x)
    assert fp8_training.counts()[1] == {'a float mask with bias values': 1}


def test_attention_outside_blocks_and_te_failures(te):
    net = attention_net(blocks=1)
    setup_attention(net)
    q = inputs(1, 2, 16, 16)
    with fp8_training.step_scope(training=True):
        F.scaled_dot_product_attention(q, q, q)
    assert fp8_training.counts()[1] == {'calls outside the transformer blocks': 1}
    x = inputs(2, 16, 32)
    train_step(net, x)
    te.fail_attention = True
    out = train_step(net, x)
    assert torch.isfinite(out).all()
    site = next(iter(fp8_training._attention.sites.values()))
    assert site.state == 'off'
    # tools/check_fp8_training.py reports TE's reason
    assert site.error == 'RuntimeError: no fused attention backend'


@pytest.mark.parametrize('thd', [True, False], ids=['thd', 'padded'])
@pytest.mark.parametrize('causal', [False, True], ids=['full', 'causal'])
def test_dense_and_varlen_entry_points(te, thd, causal):
    te.thd = thd
    setup_attention(attention_net(blocks=1))
    q = inputs(1, 16, 2, 16).requires_grad_()
    cu = torch.tensor([0, 6, 16], dtype=torch.int32)
    packed = inputs(16, 2, 16).requires_grad_()

    def dense_fallback():
        return F.scaled_dot_product_attention(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)).transpose(1, 2)

    def varlen_fallback():
        parts = [REAL_SDPA(*(packed[a:b].transpose(0, 1)[None],) * 3, is_causal=causal)[0].transpose(0, 1)
                 for a, b in ((0, 6), (6, 16))]
        return torch.cat(parts)

    def step():
        with fp8_training.step_scope(training=True):
            fp8_training._attention.stack.append(fp8_training._Block('blocks.0'))
            try:
                a = attention_util.fp8_dense(q, q, q, None, False, dense_fallback)
                b = attention_util.fp8_varlen(packed, packed, packed, cu, cu, 10, 10, None, causal, varlen_fallback)
            finally:
                fp8_training._attention.stack.pop()
            (a.sum() + b.sum()).backward()
        return a, b

    a0, b0 = step()
    grad0 = packed.grad.clone()
    packed.grad = None
    a1, b1 = step()
    torch.testing.assert_close(a1, a0, rtol=0.1, atol=0.1)
    # The fp8 step against the bf16 calibration step: the same attention, packed or padded.
    torch.testing.assert_close(b1, b0, rtol=0.1, atol=0.1)
    torch.testing.assert_close(packed.grad, grad0, rtol=0.1, atol=0.1)
    kinds = sorted(c['mask_type'] for c in te.attention_calls)
    assert kinds == ['no_mask', 'padding_causal' if causal else 'padding']
    call = next(c for c in te.attention_calls if c['mask_type'] != 'no_mask')
    if thd:
        assert call['module'].signature[3] == 'thd' and call['cu'] is cu
    else:
        # Hopper: run padded to the longest sequence (10), with query and key padding masks.
        assert call['module'].signature[3] == 'bshd' and call['cu'] is None
        assert call['mask'][0][:, 0, 0].tolist() == [[False] * 6 + [True] * 4, [False] * 10]


def test_unpadded_calibration_observes_the_tensors_the_fallback_uses(te):
    net = attention_net(blocks=1)
    setup_attention(net)
    q = inputs(2, 8, 2, 16).requires_grad_()
    keep = torch.ones(2, 8, dtype=torch.bool)
    keep[0, 5:] = False

    def fallback():
        return F.scaled_dot_product_attention(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)).transpose(1, 2)

    with fp8_training.step_scope(training=True):
        fp8_training._attention.stack.append(fp8_training._Block('blocks.0'))
        out = attention_util.flash_unpadded(q, q, q, keep, fallback=fallback)
        fp8_training._attention.stack.pop()
        out.sum().backward()
    site = next(iter(fp8_training._attention.sites.values()))
    assert site.amax_bwd[2] > 0 and site.state == 'active'


def test_install_offers_sdpa_to_fp8_with_the_sdpa_backend(te):
    original = F.scaled_dot_product_attention
    settings(attention=True)
    attention_util.install()
    assert F.scaled_dot_product_attention is not original
    attention_util.uninstall()
    assert F.scaled_dot_product_attention is original
    fp8_training.reset(te)
    settings()
    attention_util.install()
    assert F.scaled_dot_product_attention is original


def test_flash_stays_off_when_only_fp8_replaces_sdpa(te):
    # Lumina 2, Wan, HunyuanVideo... take their FlashAttention branch when flash_enabled(): with
    # [model] attention = 'sdpa' there is no FlashAttention to run.
    settings(attention=True)
    attention_util.install()
    assert F.scaled_dot_product_attention is not attention_util._original_sdpa
    assert not attention_util.flash_enabled()


def test_iris_flash_backends_are_offered_to_fp8_attention(te, monkeypatch):
    sys.path.insert(0, str(ROOT / 'submodules' / 'iris-3b' / 'src'))
    from models import iris
    import iris3b.models.blocks.single_stream as single_stream
    import iris3b.nn.attention as iris_attention
    assert iris_attention.scaled_dot_product is iris._scaled_dot_product
    assert single_stream.scaled_dot_product is iris._scaled_dot_product
    ran = []

    def kernel(q, k, v, backend='sdpa', attn_mask=None, enable_gqa=False):
        # Stands for Iris's fa3 / fa4 call (B, H, N, D in and out).
        ran.append(backend)
        return REAL_SDPA(q, k, v, attn_mask=attn_mask, enable_gqa=enable_gqa)

    monkeypatch.setattr(iris, '_iris_scaled_dot_product', kernel)
    settings(attention=True)

    class SingleStreamBlock(nn.Module):
        def forward(self, q, k, v, backend):
            return iris_attention.scaled_dot_product(q, k, v, backend=backend, enable_gqa=True)

    block = SingleStreamBlock()
    fp8_training._attention.hook_blocks(block, ['SingleStreamBlock'])
    q, kv = inputs(1, 4, 16, 16).requires_grad_(), inputs(1, 2, 16, 16).requires_grad_()
    outs = []
    for _ in range(2):
        with fp8_training.step_scope(training=True):
            out = block(q, kv, kv, 'fa3')
            out.sum().backward()
        outs.append(out)
    # The calibration step ran Iris's kernel, the next one fp8 (GQA kept: 4 query, 2 key heads).
    assert ran == ['fa3'] and len(te.attention_calls) == 1
    assert te.attention_calls[0]['module'].signature[:3] == (4, 2, 16)
    assert outs[1].shape == outs[0].shape == (1, 4, 16, 16)
    torch.testing.assert_close(outs[1], outs[0], rtol=0.1, atol=0.1)
    with fp8_training.step_scope(training=True):
        block(q, kv, kv, 'torch_flash')
    assert ran == ['fa3', 'torch_flash']


def test_sdxl_names_its_transformer_blocks():
    source = (ROOT / 'models' / 'sdxl.py').read_text()
    assert "fp8_target_modules = ['Transformer2DModel', 'BasicTransformerBlock']" in source


def test_report_lists_reasons(te, capsys):
    net = attention_net(blocks=1)
    setup_attention(net)
    net.blocks[0].mlp[0](torch.ones(3, 32, dtype=torch.bfloat16))
    with fp8_training.disabled():
        net.blocks[0].mlp[0](torch.ones(3, 32, dtype=torch.bfloat16))
    train_step(net, inputs(2, 16, 32))
    capsys.readouterr()
    fp8_training.report()
    out = capsys.readouterr().out
    assert '(1 of them padded to a multiple of 16 tokens); without fp8: 1 sampling' in out
    assert '2 bf16 calibration' not in out and 'attention calls ran fp8' in out


def _distributed_worker(rank, world_size, init_file, out_dir):
    torch.distributed.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    try:
        te = FakeTE()
        fp8_training.reset(te)
        net = attention_net()
        setup_attention(net)
        torch.manual_seed(rank)
        # A different batch on each rank, gradients averaged as data parallelism does.
        for _ in range(3):
            net.zero_grad()
            train_step(net, inputs(2, 16, 32), checkpoint='non_reentrant')
            for p in net.parameters():
                torch.distributed.all_reduce(p.grad)
        fp8_training.report()
        sites = {repr(key): site.state for key, site in fp8_training._attention.sites.items()}
        with open(f'{out_dir}/{rank}.json', 'w') as f:
            json.dump({'sites': sites, 'counts': [dict(c) for c in fp8_training.counts()], 'updates': te.updates}, f)
    finally:
        attention_util.uninstall()
        fp8_training.reset()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('world_size', [2, 3])
def test_every_rank_promotes_the_same_sites_and_report_sums_all_ranks(world_size, tmp_path, capfd):
    mp.spawn(_distributed_worker, args=(world_size, str(tmp_path / 'init'), str(tmp_path)), nprocs=world_size)
    results = [json.loads((tmp_path / f'{rank}.json').read_text()) for rank in range(world_size)]
    for result in results:
        assert result['sites'] == results[0]['sites'] and set(result['sites'].values()) == {'active'}
        assert result['updates'] == 3
    linear, attention = results[0]['counts']
    out = capfd.readouterr().out
    # Printed once (rank 0), with every rank's calls.
    assert out.count('Linear calls ran fp8') == 1
    assert f"{linear['fp8'] * world_size} Linear calls ran fp8" in out
    assert f"{attention['fp8'] * world_size} attention calls ran fp8" in out


def test_te_backend_pins_the_softmax_scale_and_takes_padding_masks_as_cross_attention(monkeypatch):
    """The real backend against stand-ins for the TE pieces it calls (no GPU here)."""
    import types
    backend = object.__new__(fp8_training.TransformerEngineBackend)
    made = []
    backend.te = types.SimpleNamespace(DotProductAttention=lambda *a, **k: made.append(k) or k)
    for mask_type, expected in (('no_mask', 'self'), ('causal', 'self'), ('padding', 'cross'), ('padding_causal', 'cross')):
        backend.make_attention(16, 4, 128, 'bshd', mask_type, None)
        assert made[-1]['attention_type'] == expected and made[-1]['attn_mask_type'] == mask_type

    fused = types.ModuleType('transformer_engine.pytorch.cpp_extensions.fused_attn')
    fused.META_S = 1
    monkeypatch.setitem(sys.modules, 'transformer_engine.pytorch.cpp_extensions.fused_attn', fused)
    state = types.SimpleNamespace(scale=torch.tensor([83.8, 3389.0, 959.4]))
    module = types.SimpleNamespace(fp8_meta={'scaling_fwd': state, 'fp8_max_fwd': 448.0})
    backend.pin_softmax_scale(module, types.SimpleNamespace(margin=0))
    assert state.scale.tolist() == pytest.approx([83.8, 448.0, 959.4])
    backend.pin_softmax_scale(module, types.SimpleNamespace(margin=1))
    assert state.scale[1].item() == 224.0


def test_auto_attention_runs_fp8_only_on_long_sequences(te):
    net = attention_net()
    settings(attention='auto', attention_min_tokens=16)
    fp8_training.prepare_model(Pipeline(net))
    attention_util.install()
    assert fp8_training.attention_enabled()
    short, long = inputs(2, 8, 32), inputs(2, 16, 32)
    train_step(net, short)
    train_step(net, short)
    assert not fp8_training._attention.sites and not te.attention_calls
    assert fp8_training.counts()[1]['sequences shorter than attention_min_tokens'] == 4
    train_step(net, long)  # bf16 calibration
    train_step(net, long)
    assert len(te.attention_calls) == 2 and fp8_training.counts()[1]['fp8'] == 2
    train_step(net, short)
    assert len(te.attention_calls) == 2
    # true keeps every length
    fp8_training.reset(te)
    settings(attention=True)
    assert fp8_training._settings.attention_min_tokens == 0


def test_token_counts_are_padded_to_a_multiple_of_16(te):
    """TE's weight-gradient GEMM reduces over the tokens and needs a multiple of 16: other counts
    run fp8 on zero-padded rows, with the same output and gradients as unpadded."""
    settings()
    torch.manual_seed(0)
    net = Net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    layer = net.blocks[0].mlp[0]
    for shape in ((3, 32), (2, 5, 32), (16, 32)):
        x = torch.randn(*shape)
        tokens = x.numel() // 32
        xs = x.detach().clone().requires_grad_()
        layer.weight.grad = None
        out = layer(xs)
        assert math.prod(te.linear_calls[-1]['x_shape'][:-1]) % 16 == 0 and out.shape == (*shape[:-1], 64)
        out.square().sum().backward()
        grads = xs.grad.clone(), layer.weight.grad.clone()
        # the same rows padded by hand, a call of a multiple of 16 tokens
        rows = torch.cat([x.reshape(tokens, 32), torch.zeros(-tokens % 16, 32)]).requires_grad_()
        layer.weight.grad = None
        full = layer(rows)
        full[:tokens].square().sum().backward()
        torch.testing.assert_close(out.reshape(tokens, 64), full[:tokens].detach())
        torch.testing.assert_close(grads[0].reshape(tokens, 32), rows.grad[:tokens])
        torch.testing.assert_close(grads[1], layer.weight.grad)
    counts = fp8_training.counts()[0]
    assert counts['fp8'] == 6 and counts['fp8 calls padded to a multiple of 16 tokens'] == 2


def test_a_site_seen_only_in_eval_waits_for_a_training_step(te):
    """With 'auto', a long eval batch before short training steps creates sites whose backward
    was never measured: they stay in calibration until a training step reaches them."""
    net = attention_net()
    settings(attention='auto', attention_min_tokens=16)
    fp8_training.prepare_model(Pipeline(net))
    attention_util.install()
    short, long = inputs(2, 8, 32), inputs(2, 16, 32)
    with torch.no_grad(), fp8_training.step_scope(training=False):
        net(long)
    train_step(net, short)
    sites = list(fp8_training._attention.sites.values())
    assert sites and all(site.state == 'calibrating' for site in sites)
    train_step(net, long)
    assert all(site.state == 'active' and site.module.primed[2] is not None for site in sites)


def test_auto_with_only_short_calls_does_not_warn_of_no_attention(te, capsys):
    net = attention_net(blocks=1)
    settings(attention='auto', attention_min_tokens=4096)
    fp8_training.prepare_model(Pipeline(net))
    attention_util.install()
    train_step(net, inputs(2, 16, 32))
    capsys.readouterr()
    fp8_training.report()
    out = capsys.readouterr().out
    assert 'sequences shorter than attention_min_tokens' in out and 'WARNING' not in out


def test_the_check_tool_runs_to_its_end_without_a_gpu(tmp_path, monkeypatch):
    """tools/check_fp8_training.py on a machine with no CUDA GPU: it reports what each recipe says (the
    mxfp8 one included) and stops with 'No CUDA GPU' instead of crashing on torch.cuda.set_device."""
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    import check_fp8_training
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    try:
        assert check_fp8_training.main(['--out-dir', str(tmp_path)]) == 1
    finally:
        fp8_training.reset()
    report = next(tmp_path.glob('fp8_training_check_*.txt')).read_text()
    for recipe in ('block', 'current', 'mxfp8'):
        assert f"fp8_training start-up check, recipe '{recipe}'" in report
    assert 'No CUDA GPU: nothing else to check.' in report


def test_the_check_tool_gives_every_section_the_recipe_it_chose(te, monkeypatch):
    """fresh() sets up each section from scratch; without a recipe of its own it takes the tool's, not
    the default 'block' (which cannot run on a B200 with CUDA 12.8, where the layers would quietly run bf16)."""
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    import check_fp8_training
    monkeypatch.setattr(check_fp8_training, 'RECIPE', 'current')
    monkeypatch.setattr(check_fp8_training.attention, 'install', lambda: None)
    monkeypatch.setattr(check_fp8_training.attention, 'uninstall', lambda: None)
    monkeypatch.setattr(check_fp8_training.attention, 'configure', lambda config: None)
    check_fp8_training.fresh()
    assert fp8_training._settings.recipe == 'current'
    check_fp8_training.fresh(recipe='mxfp8')
    assert fp8_training._settings.recipe == 'mxfp8'


def test_the_check_tool_counts_attention_that_start_up_drops_as_refused(te, monkeypatch):
    """On sm120 TE has no fp8 attention and check_environment ignores the key with a warning; the tool
    must not then run its attention sections as if they could (they would all fail to run fp8)."""
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    import check_fp8_training
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    te.check = lambda settings: None
    check_fp8_training.startup_check({'recipe': 'current', 'attention': True})
    assert fp8_training.attention_enabled()

    def drop(settings):
        settings.attention = False
    te.check = drop
    with pytest.raises(RuntimeError, match='fp8 attention is ignored on this GPU'):
        check_fp8_training.startup_check({'recipe': 'current', 'attention': True})
    check_fp8_training.startup_check({'recipe': 'current'})     # nothing to drop without attention


class ToolReport:
    def __init__(self):
        self.lines, self.records = [], []

    def line(self, text):
        self.lines.append(text)

    def record(self, entry, ok=None):
        self.records.append((entry, ok))


def tool_attention_cases(check_fp8_training):
    """attention_cases() with sizes a CPU can run: one call TE's MXFP8 attention takes, one it does not."""
    mask = torch.ones(2, 1, 1, 128, dtype=torch.bool)
    mask[1, ..., 100:] = False
    fn, fn32 = check_fp8_training.sdpa_bhsd()
    padded, padded32 = check_fp8_training.sdpa_bhsd(mask=mask)
    shape = (2, 2, 128, 32)
    return [('SDPA, no mask', fn, fn32, [shape] * 3, shape),
            ('SDPA, key padding (bool mask)', padded, padded32, [shape] * 3, shape),
            ('flash-attn varlen (thd), causal', *check_fp8_training.varlen_case([100, 30], True), [(130, 2, 32)] * 3, (130, 2, 32))]


@pytest.fixture
def check_tool(te, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    import check_fp8_training
    monkeypatch.setattr(check_fp8_training, 'DEVICE', 'cpu')
    monkeypatch.setattr(check_fp8_training, 'RECIPE', 'current')
    monkeypatch.setattr(check_fp8_training, 'attention_cases', lambda: tool_attention_cases(check_fp8_training))
    # the CUDA calls
    monkeypatch.setattr(check_fp8_training.fp8_training, 'step_scope', fp8_training.step_scope)
    yield check_fp8_training
    attention_util.uninstall()


def test_the_check_tool_passes_mxfp8_attention_only_where_the_kernel_ran(check_tool, te):
    report = ToolReport()
    check_tool.check_attention(report, 'mxfp8')
    assert [ok for _, ok in report.records] == [True, True, True], report.lines
    assert 'as expected' not in report.lines[1] and any(call['mask_type'] == 'padding' for call in te.attention_calls)
    assert 'runs without fp8, as expected' in report.lines[2]
    # the last case: all its calls (the step, the plain one, the checkpointed one and its recomputation)
    assert set(fp8_training.counts()[1]) == {fp8_training.MXFP8_CAUSAL_REASON}


def test_the_check_tool_fails_a_mxfp8_call_that_te_refuses_where_delayed_scaling_takes_it_as_bf16(check_tool, te):
    def refuse(*args, **kwargs):
        raise RuntimeError(check_tool.NO_BACKEND + ' for these inputs')
    te.run_attention = refuse
    report = ToolReport()
    check_tool.check_attention(report, 'mxfp8')
    # the call MXFP8 attention takes and TE refused: a failure to send back, not a quiet BF16 pass
    assert report.records[0][1] is False and report.lines[0].startswith('FAIL') and 'did NOT run fp8' in report.lines[0]
    report = ToolReport()
    check_tool.check_attention(report, 'delayed')
    assert report.lines[0].startswith('BF16') and report.records[0][1] is True


def test_the_check_tool_fails_an_unsupported_mxfp8_call_that_did_not_come_out_as_counted(check_tool, te, monkeypatch):
    # the causal packed call reaches no counter: the tool cannot tell it was skipped for the reason it expects
    monkeypatch.setattr(check_tool, 'MXFP8_UNSUPPORTED_REASON', 'some other reason')
    report = ToolReport()
    check_tool.check_attention(report, 'mxfp8')
    assert report.records[2][1] is False and report.lines[2].startswith('FAIL')
    assert 'counted: False' in report.lines[2]


def test_the_check_tool_passes_a_training_variant_only_where_fp8_ran_in_what_it_asked(check_tool):
    losses = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    verdict = check_tool.training_verdict
    assert verdict('fp8 Linear', losses, 0.6, 10, 0) == (True, True)
    assert verdict('fp8 Linear + attention', losses, 0.6, 10, 4) == (True, True)
    # every attention site went off (TE refused): bf16 attention passes the loss check, the variant does not
    assert verdict('fp8 Linear (mxfp8) + attention (mxfp8)', losses, 0.6, 10, 0) == (False, False)
    assert verdict('fp8 Linear', losses, 0.6, 0, 0)[0] is False                 # no Linear call ran fp8
    assert verdict('fp8 Linear', losses[:-1] + [0.9], 0.6, 10, 0)[0] is False   # learns worse than bf16
    assert verdict('fp8 Linear', losses[:-1] + [float('nan')], 0.6, 10, 0)[0] is False


class OutsideNet(Net):
    """Net with Linear layers outside its blocks: an embedder over many tokens, a per-sample
    timestep projection (one token per sample) and a final layer that does not fit."""

    def __init__(self):
        super().__init__(blocks=1, dim=32)
        self.time_proj = nn.Linear(32, 32)
        self.head = nn.Linear(32, 5)


class OutsidePipeline(Pipeline):
    fp8_keep_modules = ['keep_me']


def test_outside_blocks_converts_the_other_linear_layers_for_calls_of_enough_tokens(te, capsys):
    torch.manual_seed(0)
    # off by default: only the blocks
    settings()
    net = OutsideNet().to(torch.bfloat16)
    summary = fp8_training.prepare_model(Pipeline(net))
    assert summary['fp8'] == 4 and 'outside' not in summary
    assert not isinstance(net.proj_in, fp8_training.Fp8Linear) and not isinstance(net.time_proj, fp8_training.Fp8Linear)
    assert 'outside the blocks' not in capsys.readouterr().out

    fp8_training.reset(te)
    settings(outside_blocks=True)
    net = OutsideNet().to(torch.bfloat16)
    summary = fp8_training.prepare_model(Pipeline(net))
    # proj_in, time_proj and final fit; head (32 -> 5) does not
    assert summary['fp8'] == 7 and summary['outside'] == 3 and summary['unfit'] == 1
    out = capsys.readouterr().out
    assert '3 of them outside the blocks, for calls of 128 tokens or more' in out and 'head (32->5)' in out
    for name in ('proj_in', 'time_proj', 'final'):
        layer = getattr(net, name)
        assert isinstance(layer, fp8_training.Fp8Linear) and layer.fp8_min_tokens == fp8_training.SMALL_CALL_TOKENS
    assert not isinstance(net.head, fp8_training.Fp8Linear)
    assert all(layer.fp8_min_tokens == 0 for layer in net.blocks[0].modules() if isinstance(layer, fp8_training.Fp8Linear))
    # a call of one token per sample runs bf16 and is counted; the embedder over 256 tokens and every block layer run fp8
    net.time_proj(inputs(2, 32))
    assert fp8_training.counts()[0] == {
        'calls of fewer than 128 tokens (layers outside the blocks, text encoders)': 1}
    net(inputs(1, 256, 32))
    assert fp8_training.counts()[0]['fp8'] == 6           # proj_in, final and the block's four
    net(inputs(1, 8, 32))                                   # 8 tokens: outside layers bf16, the block's still fp8
    assert fp8_training.counts()[0]['fp8'] == 6 + 4
    assert fp8_training.counts()[0]['calls of fewer than 128 tokens (layers outside the blocks, text encoders)'] == 3


def test_outside_blocks_follows_exclude_and_the_models_kept_layers(te, capsys):
    settings(outside_blocks=True, exclude=['^time_proj$'])
    net = OutsideNet().to(torch.bfloat16)
    net.keep_me = nn.Linear(32, 32)
    summary = fp8_training.prepare_model(OutsidePipeline(net))
    assert summary['excluded'] == 1 and summary['kept'] == 1
    assert not isinstance(net.time_proj, fp8_training.Fp8Linear) and not isinstance(net.keep_me, fp8_training.Fp8Linear)
    assert isinstance(net.proj_in, fp8_training.Fp8Linear)


class ToyLayer(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.up, self.down = nn.Linear(dim, dim * 2), nn.Linear(dim * 2, dim)

    def forward(self, x):
        x = x + self.o(self.q(x) * self.k(x) + self.v(x))
        return x + self.down(F.gelu(self.up(x)))


class ToyOther(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(x)


class ToyEncoder(nn.Module):
    """An embedding, a stack of identical layers, a stack of one, a mixed stack and two Linear layers
    outside them: only the identical stack is converted."""

    def __init__(self, dim=64, layers=2):
        super().__init__()
        self.embed = nn.Embedding(100, dim)
        self.layers = nn.ModuleList([ToyLayer(dim) for _ in range(layers)])
        self.single = nn.ModuleList([ToyOther(dim)])
        self.mixed = nn.ModuleList([ToyOther(dim), ToyLayer(dim)])
        self.projection = nn.Linear(dim, dim)
        self.lm_head = nn.Linear(dim, 100)

    def forward(self, ids):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.projection(x))

    def to(self, *args, **kwargs):          # the tests have no GPU
        return self


def test_text_encoder_converts_the_linear_layers_of_its_layer_stacks_once(te, capsys):
    torch.manual_seed(0)
    encoder = ToyEncoder().to(torch.bfloat16)
    reference = copy.deepcopy(encoder)
    # not asked for: nothing happens
    settings()
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder_1', torch.bfloat16) is False
    assert not any(isinstance(m, fp8_training.Fp8Linear) for m in encoder.modules())
    fp8_training.reset(te)
    settings(text_encoder=True)
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder_1', torch.bfloat16) is True
    converted = {name for name, m in encoder.named_modules() if isinstance(m, fp8_training.Fp8Linear)}
    assert converted == {f'layers.{i}.{n}' for i in range(2) for n in ('q', 'k', 'v', 'o', 'up', 'down')}
    assert all(m.fp8_min_tokens == fp8_training.SMALL_CALL_TOKENS and m.fp8_name.startswith('text_encoder_1.layers.')
               for m in encoder.modules() if isinstance(m, fp8_training.Fp8Linear))
    for outside in (encoder.projection, encoder.lm_head, encoder.single[0].proj, encoder.mixed[0].proj,
                    encoder.mixed[1].q):
        assert not isinstance(outside, fp8_training.Fp8Linear)
    out = capsys.readouterr().out
    assert ("12 Linear layers of the text_encoder_1 run their GEMMs in fp8 (recipe 'block', calls of 128 tokens or more)"
            in out)
    # once: a second call (another worker, a second batch) converts nothing and prints nothing
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder_1', torch.bfloat16) is False
    assert capsys.readouterr().out == ''
    # a caption of 200 tokens runs fp8 in every converted layer, one of 10 runs bf16; the numbers stay close
    ids = torch.randint(0, 100, (1, 200))
    with torch.no_grad():
        got, want = encoder(ids), reference(ids)
    assert fp8_training.text_encoder_counts()['fp8'] == 12
    assert fp8_training.counts()[0] == {}               # counted apart from the model's Linear layers
    assert 0 < (got - want).float().norm() / want.float().norm() < 0.2
    with torch.no_grad():
        encoder(ids[:, :10])
    assert fp8_training.text_encoder_counts()['fp8'] == 12
    assert fp8_training.text_encoder_counts()[
        'calls of fewer than 128 tokens (layers outside the blocks, text encoders)'] == 12


def test_text_encoder_finds_the_module_behind_a_lazy_comfyui_wrapper(te, capsys):
    import types
    settings(text_encoder=True)
    inner = ToyEncoder()
    clip = types.SimpleNamespace(cond_stage_model=inner)           # what comfy.sd.load_clip returns
    wrapper = types.SimpleNamespace(_model=None)                   # ModelWrapper before it loads
    assert fp8_training.prepare_text_encoder(wrapper, 'text_encoder') is False
    assert not inner.__dict__.get('_fp8_text_encoder')
    wrapper._model = clip
    assert fp8_training.prepare_text_encoder(wrapper, 'text_encoder') is True
    assert isinstance(inner.layers[0].q, fp8_training.Fp8Linear)
    # an object with no module behind it is left alone
    assert fp8_training.prepare_text_encoder(types.SimpleNamespace(), 'text_encoder') is False


def test_text_encoder_without_a_layer_stack_says_so(te, capsys):
    settings(text_encoder=True)
    encoder = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64))
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder') is False
    assert 'WARNING: the text_encoder has no stack of identical layers' in capsys.readouterr().out


def test_text_encoder_follows_exclude_and_the_recipe_alignment(te, capsys):
    settings(text_encoder=True, exclude=['\\.up$'], recipe='mxfp8')
    encoder = ToyEncoder(dim=48)             # 48 is a multiple of 16, not of 32: every layer is unfit under mxfp8
    fp8_training.prepare_text_encoder(encoder, 'text_encoder')
    out = capsys.readouterr().out
    assert '0 Linear layers of the text_encoder run' in out and '2 excluded by exclude' in out
    assert '10 stay bf16' in out and 'multiples of 32' in out and 'text_encoder.layers.0.q (48->48)' in out


class EncoderPipeline(Pipeline):
    """A model with one text encoder in the training process (an SDXL, a Wan without cached text)."""

    def __init__(self, net, encoder, cached=False):
        super().__init__(net)
        self.encoder = encoder
        self.config = {'model': {'cache_text_embeddings': cached}}

    def fp8_text_encoders(self):
        return [('text_encoder', self.encoder)]

    def get_text_encoders(self):
        return []


def test_prepare_model_converts_the_text_encoders_the_model_runs_in_training(te, capsys):
    settings(text_encoder=True)
    encoder = ToyEncoder()
    net = OutsideNet().to(torch.bfloat16)
    fp8_training.prepare_model(EncoderPipeline(net, encoder))
    assert isinstance(encoder.layers[0].q, fp8_training.Fp8Linear) and isinstance(net.blocks[0].attn.qkv, fp8_training.Fp8Linear)
    assert 'Linear layers of the text_encoder run their GEMMs in fp8' in capsys.readouterr().out
    # with text_encoder off the model's encoders are not touched
    fp8_training.reset(te)
    settings()
    other = ToyEncoder()
    fp8_training.prepare_model(EncoderPipeline(OutsideNet().to(torch.bfloat16), other))
    assert not isinstance(other.layers[0].q, fp8_training.Fp8Linear)


def test_text_encoder_is_ignored_with_a_warning_where_no_encoder_runs_in_training(te, capsys):
    settings(text_encoder=True)
    model = EncoderPipeline(OutsideNet().to(torch.bfloat16), ToyEncoder(), cached=True)
    model.fp8_text_encoders = lambda: []
    fp8_training.prepare_model(model)
    assert 'text_encoder is ignored: this run\'s text embeddings are cached' in capsys.readouterr().out


def test_the_loader_converts_the_text_encoders_it_loads_after_the_caching_run(te, monkeypatch, capsys):
    """TextEncodingOnTheFly loads its encoders at the first batch, after caching: that is where
    [fp8_training] text_encoder converts the ones a model encodes captions with in the loader."""
    import types
    from models.base import ModelWrapper
    from utils.text_encoding import TextEncodingOnTheFly
    settings(text_encoder=True)
    first, second = ToyEncoder(), ToyEncoder()
    loader = object.__new__(TextEncodingOnTheFly)
    loader.model = types.SimpleNamespace(model_config={'dtype': torch.bfloat16})
    # The second is a ComfyUI one, there only once it is loaded.
    loader.text_encoders, loader.encoders_loaded = [first, ModelWrapper(lambda: second)], False
    loader._load_encoders()
    for encoder in (first, second):
        assert isinstance(encoder.layers[0].q, fp8_training.Fp8Linear)
    out = capsys.readouterr().out
    assert 'of the text_encoder_1 run' in out and 'of the text_encoder_2 run' in out
    # a model with cached embeddings never reaches this: its encoders stay as caching left them
    fp8_training.reset(te)
    settings()
    third = ToyEncoder()
    loader.text_encoders, loader.encoders_loaded = [third], False
    loader._load_encoders()
    assert not isinstance(third.layers[0].q, fp8_training.Fp8Linear)


def model_class(module, name):
    # Some models need packages or a CUDA build this machine lacks (flash_attn, a CUDA torch for Wan's T5).
    import importlib
    try:
        return getattr(importlib.import_module(module), name)
    except Exception as error:      # noqa: BLE001
        pytest.skip(f'cannot import {module} here: {type(error).__name__}: {error}')


def test_the_base_model_has_no_text_encoder_in_its_training_process():
    from models.base import BasePipeline
    assert BasePipeline.fp8_text_encoders(object()) == []


def test_sdxl_and_hidream_name_the_text_encoders_their_first_layer_runs():
    import types
    sdxl = types.SimpleNamespace(text_encoder='a', text_encoder_2='b')
    assert model_class('models.sdxl', 'SDXLPipeline').fp8_text_encoders(sdxl) == [
        ('text_encoder', 'a'), ('text_encoder_2', 'b')]
    hidream = types.SimpleNamespace(text_encoder_4='llama')
    assert model_class('models.hidream', 'HiDreamPipeline').fp8_text_encoders(hidream) == [
        ('text_encoder_4', 'llama')]


@pytest.mark.parametrize('module, name, encoder, expected', [
    ('models.wan.wan', 'WanPipeline', lambda: __import__('types').SimpleNamespace(model='t5'), 't5'),
    ('models.cosmos_predict2', 'CosmosPredict2Pipeline', lambda: 't5', 't5'),
    ('models.iris', 'IrisPipeline', lambda: __import__('types').SimpleNamespace(decoder='llm'), 'llm'),
])
def test_models_that_encode_in_their_first_layer_name_the_encoder_unless_embeddings_are_cached(
        module, name, encoder, expected):
    import types
    cls = model_class(module, name)
    model = types.SimpleNamespace(text_encoder=encoder(), cache_text_embeddings=False)
    assert cls.fp8_text_encoders(model) == [('text_encoder', expected)]
    model.cache_text_embeddings = True
    assert cls.fp8_text_encoders(model) == []
    if name == 'IrisPipeline':
        model.cache_text_embeddings, model.text_encoder = False, None
        assert cls.fp8_text_encoders(model) == []


@pytest.mark.parametrize('path, expected', [
    ('models/hidream.py', "return [('text_encoder_4', self.text_encoder_4)]"),
    ('models/wan/wan.py', "return [] if self.cache_text_embeddings else [('text_encoder', self.text_encoder.model)]"),
])
def test_the_models_this_machine_cannot_import_name_their_encoders_in_source(path, expected):
    """HiDream (flash_attn) and Wan (a CUDA torch) cannot be imported on the CPU box: their methods are
    read from the source, next to free_unused_text_encoder, which frees the same objects."""
    source = (ROOT / path).read_text()
    assert 'def fp8_text_encoders(self):' in source and expected in source
    assert source.index('def fp8_text_encoders') < source.index('def free_unused_text_encoder')


def test_the_check_tool_checks_outside_blocks_and_the_text_encoder(check_tool):
    report = ToolReport()
    check_tool.check_outside_blocks_and_text_encoder(report, ['block'])
    assert [ok for _, ok in report.records] == [True, True], report.lines
    assert 'outside_blocks: 2 layers outside the blocks, 5 of 5 calls on 2048 tokens ran fp8' in report.lines[0]
    assert 'text_encoder: 24 of 24 layer calls on 512 tokens ran fp8' in report.lines[1]
    assert '24 of 24 on 16 tokens ran bf16' in report.lines[1]


def test_the_check_tool_checks_the_teacher(check_tool):
    report = ToolReport()
    check_tool.check_teacher(report, ['block'])
    assert [ok for _, ok in report.records] == [True], report.lines
    assert 'teacher: 8 layers converted, 8 of 8 calls ran fp8; output vs float32' in report.lines[0]
    assert '(a bf16 teacher:' in report.lines[0]


def test_iris_with_outside_blocks_keeps_the_shared_modulation_cores_its_blocks_reach_by_identity(te, tmp_path):
    """The blocks hold a hidden reference to a shared core (SharedCoreBias._core) that pack_modulation looks up by
    identity: a replaced core made to_layers() fail with a KeyError on every rank."""
    from test.test_iris import make_pipeline, write_checkpoint
    write_checkpoint(tmp_path / 'ckpt')
    pipe = make_pipeline(tmp_path / 'ckpt', cache_text_embeddings=True)
    pipe.load_diffusion_model()
    settings(outside_blocks=True)
    summary = fp8_training.prepare_model(pipe)
    cores = list(pipe.transformer.modulation_cores.values())
    assert cores and not any(isinstance(core, fp8_training.Fp8Linear) for core in cores)
    assert summary['kept'] == len(cores) and summary['outside'] > 0
    assert pipe.to_layers()


def test_empty_weights_also_frees_the_layers_fp8_training_replaced():
    """The stages of a pipeline that never run a text encoder empty its weights; the Linear layer inside each
    Fp8Linear (hidden from modules()) held its weight and bias on every one of them."""
    from utils.model_teacher import empty_weights
    fp8_training.reset(FakeTE())
    settings(text_encoder=True)
    encoder = ToyEncoder()
    fp8_training.prepare_text_encoder(encoder, 'text_encoder')
    layers = [m for m in encoder.modules() if isinstance(m, fp8_training.Fp8Linear)]
    sources = [m._source[0] for m in layers]
    assert layers and all(s.weight.numel() and s.bias.numel() for s in sources)
    layers[0].__dict__['_te'] = ('the te.Linear with the fp8 copy cache_frozen_weights kept',)
    empty_weights([encoder])
    assert layers[0]._te is None                           # its cached fp8 copy goes with the weights
    assert all(m.weight.numel() == 0 for m in layers)
    assert all(s.weight.numel() == 0 and s.bias.numel() == 0 for s in sources)
    assert sum(p.numel() for p in encoder.parameters()) == 0
    fp8_training.reset()


def test_fp8_linear_passes_comfyuis_cast_markers_to_the_layer_it_wraps(te):
    """ComfyUI's patcher walks the model it loaded: for a layer it keeps partly on the CPU it sets
    comfy_cast_weights and weight_function on the module it finds, which must reach the layer whose forward
    reads them."""
    settings()
    net = attention_net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    layer = net.blocks[0].mlp[0]
    assert isinstance(layer, fp8_training.Fp8Linear)
    layer.comfy_cast_weights = True
    layer.weight_function, layer.bias_function = ['w'], ['b']
    source = layer._source[0]
    assert source.comfy_cast_weights is True and source.weight_function == ['w'] and source.bias_function == ['b']
    layer.other_attribute = 1
    assert not hasattr(source, 'other_attribute')


def test_fp8_linear_runs_bf16_through_its_own_layer_where_the_weight_is_not_on_the_inputs_device(te):
    settings()
    net = attention_net(blocks=1)
    fp8_training.prepare_model(Pipeline(net))
    layer = net.blocks[0].mlp[0]
    assert layer._skip_reason(inputs(4, 32)) is None
    assert layer._skip_reason(torch.empty(4, 32, device='meta', dtype=torch.bfloat16)) == (
        "weights not on the input's device")


def test_text_encoder_leaves_stored_quantized_weights_as_they_are_unless_weights_is_direct(te, capsys):
    """Dequantizing a stored fp8 weight gives each layer a second copy twice its size (an fp8 T5 or LLM
    encoder would double); 'direct' runs it from the stored weight instead."""
    def stored_encoder():
        torch.manual_seed(0)
        encoder = ToyEncoder()
        stored = {}
        for name, module in encoder.layers.named_modules():
            if isinstance(module, nn.Linear):
                stored[name] = StoredQuantized(module.weight.detach())
                module._parameters['weight'] = stored[name]
        return encoder, stored

    settings(text_encoder=True)
    encoder, stored = stored_encoder()
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder') is False
    assert not any(isinstance(m, fp8_training.Fp8Linear) for m in encoder.modules())
    assert encoder.layers[0].q.weight is stored['0.q']
    out = capsys.readouterr().out
    assert '0 Linear layers of the text_encoder run' in out and '12 stay as they are, 12 with stored' in out
    assert "weights = 'direct' runs them as they are" in out

    fp8_training.reset(te)
    settings(text_encoder=True, weights='direct', recipe='mxfp8')
    encoder, stored = stored_encoder()
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder') is True
    layer = encoder.layers[0].q
    assert isinstance(layer, fp8_training.Fp8Linear) and layer.fp8_mode == 'direct' and layer.fp8_recipe == 'current'
    assert layer.weight is stored['0.q']
    out = capsys.readouterr().out
    assert "12 Linear layers of the text_encoder run their GEMMs in fp8 (recipe 'mxfp8', 12 of them from their " \
           "stored e4m3 weights with recipe 'current'" in out


def test_layers_with_weights_of_a_format_te_cannot_take_stay_as_they_are(te, capsys):
    """bitsandbytes 4 / 8 bit layers subclass nn.Linear with packed uint8 / int8 weights."""
    settings(text_encoder=True)
    encoder = ToyEncoder()
    encoder.layers[0].q.weight = nn.Parameter(torch.zeros(64, 64, dtype=torch.int8), requires_grad=False)
    encoder.layers[1].k.weight = nn.Parameter(torch.zeros(64 * 64 // 2, 1, dtype=torch.uint8), requires_grad=False)
    assert fp8_training.prepare_text_encoder(encoder, 'text_encoder') is True
    assert not isinstance(encoder.layers[0].q, fp8_training.Fp8Linear)
    assert not isinstance(encoder.layers[1].k, fp8_training.Fp8Linear)
    assert isinstance(encoder.layers[0].k, fp8_training.Fp8Linear)
    out = capsys.readouterr().out
    assert '10 Linear layers of the text_encoder run' in out
    assert '2 stay as they are, 1 with int8 weights, a format TE cannot take; 1 with uint8 weights' in out
    # the same for the layers inside the blocks of the diffusion model
    fp8_training.reset(te)
    settings()
    net = attention_net(blocks=1)
    net.blocks[0].mlp[0].weight = nn.Parameter(torch.zeros(64, 32, dtype=torch.int8), requires_grad=False)
    summary = fp8_training.prepare_model(Pipeline(net))
    assert summary['fp8'] == 3 and not isinstance(net.blocks[0].mlp[0], fp8_training.Fp8Linear)
    assert '1 stay as they are, 1 with int8 weights' in capsys.readouterr().out


def test_a_call_of_exactly_128_tokens_runs_fp8_and_one_of_127_does_not(te):
    settings(text_encoder=True)
    encoder = ToyEncoder()
    fp8_training.prepare_text_encoder(encoder, 'text_encoder')
    layer = encoder.layers[0].q
    layer(torch.randn(1, 127, 64))
    assert fp8_training.text_encoder_counts().get('fp8', 0) == 0
    layer(torch.randn(1, 128, 64))
    assert fp8_training.text_encoder_counts()['fp8'] == 1


def test_the_lazy_wrapper_of_models_base_is_unwrapped_once_it_has_loaded(te):
    import types
    from models.base import ModelWrapper
    settings(text_encoder=True)
    inner = ToyEncoder()
    wrapper = ModelWrapper(lambda: types.SimpleNamespace(cond_stage_model=inner))
    assert fp8_training.prepare_text_encoder(wrapper, 'text_encoder') is False       # not loaded: nothing, no error
    wrapper.load_model_if_needed()
    assert fp8_training.prepare_text_encoder(wrapper, 'text_encoder') is True
    assert isinstance(inner.layers[0].q, fp8_training.Fp8Linear)


class LoaderPipeline(EncoderPipeline):
    """A model whose captions TextEncodingOnTheFly encodes: no encoder of its own in training."""

    def fp8_text_encoders(self):
        return []

    def get_text_encoders(self):
        return [self.encoder]


def test_text_encoder_is_not_reported_as_ignored_where_the_loader_runs_the_encoders(te, capsys):
    settings(text_encoder=True)
    fp8_training.prepare_model(LoaderPipeline(OutsideNet().to(torch.bfloat16), ToyEncoder(), cached=False))
    assert 'text_encoder is ignored' not in capsys.readouterr().out
    # cached embeddings: the loader never runs, the key is ignored
    fp8_training.reset(te)
    settings(text_encoder=True)
    fp8_training.prepare_model(LoaderPipeline(OutsideNet().to(torch.bfloat16), ToyEncoder(), cached=True))
    assert 'text_encoder is ignored' in capsys.readouterr().out


def test_report_counts_the_text_encoders_calls_apart_from_the_models(te, capsys):
    settings(text_encoder=True)
    encoder = ToyEncoder()
    fp8_training.prepare_text_encoder(encoder, 'text_encoder')
    fp8_training.report()
    assert 'text encoder Linear' not in capsys.readouterr().out         # no call yet: nothing to say
    with torch.no_grad():
        encoder(torch.randint(0, 100, (1, 10)))
    fp8_training.report()
    out = capsys.readouterr().out
    assert ('so far, all ranks: 0 text encoder Linear calls ran fp8; without fp8: 12 calls of fewer than 128 tokens'
            in out)
    assert 'so far, all ranks: 0 Linear calls ran fp8' in out         # the encoder's calls are not in the model's count


def teacher_settings(**table):
    config = {'model': {'type': 'flux'}, 'adapter': {'type': 'lora'}, 'teacher': {}, 'fp8_training': dict(table)}
    fp8_training.apply_fp8_training_config_defaults(config)
    fp8_training.configure_settings(config)
    return config


class TeacherChain(nn.Module):
    """One layer of a teacher chain: features in, features out (a tuple)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features):
        return (self.net(features[0]),)


def test_teacher_key_must_be_a_boolean_and_is_ignored_without_a_teacher_table(capsys):
    from utils import common
    with pytest.raises(ValueError, match='teacher must be true or false'):
        fp8_training.apply_fp8_training_config_defaults(
            {'model': {'type': 'flux'}, 'teacher': {}, 'fp8_training': {'teacher': 'yes'}})
    common._warned.clear()
    fp8_training.apply_fp8_training_config_defaults({'model': {'type': 'flux'}, 'fp8_training': {'teacher': True}})
    assert 'teacher is ignored: this config has no [teacher] table' in capsys.readouterr().out
    from utils.turbo.config import apply_turbo_config_defaults
    for keys, said in (({}, ''), ({'adapter': {'type': 'lora'}}, 'its forwards run in the same number formats'),
                       ({'adapter': {'type': 'lora'}, 'teacher': {'path': '/other'}}, ''),
                       ({'turbo': {'method': 'pfm'}}, 'this config has no [teacher] table')):
        distilled = {'model': {'type': 'flux', 'dtype': 'bfloat16'}, 'turbo': {}, 'fp8_training': {'teacher': True}, **keys}
        apply_turbo_config_defaults(distilled)
        capsys.readouterr()
        common._warned.clear()
        fp8_training.apply_fp8_training_config_defaults(distilled)
        out = capsys.readouterr().out
        assert ('teacher is ignored' in out) == bool(said) and said in out
    common._warned.clear()
    fp8_training.apply_fp8_training_config_defaults(
        {'model': {'type': 'flux'}, 'teacher': {}, 'fp8_training': {'teacher': True}})
    assert 'teacher is ignored' not in capsys.readouterr().out


def test_prepare_teacher_converts_the_teachers_blocks_apart_from_the_students(te, capsys):
    teacher_settings(teacher=True)
    net = attention_net(blocks=2)
    teacher_net = copy.deepcopy(net)                       # train.py builds the teacher before the student converts
    pipe = Pipeline(net)
    fp8_training.prepare_model(pipe)
    summary = fp8_training.prepare_teacher([TeacherChain(teacher_net), print], pipe)       # a plain function layer
    assert summary['fp8'] == 8
    assert all(isinstance(b.mlp[0], fp8_training.Fp8Linear) and b.mlp[0].fp8_kind == 'teacher'
               for b in teacher_net.blocks)
    assert all(b.mlp[0].fp8_kind == 'model' for b in net.blocks)
    assert '8 Linear layers of the teacher run their GEMMs in fp8' in capsys.readouterr().out
    # outside the blocks only with outside_blocks
    assert not isinstance(teacher_net.proj_in, fp8_training.Fp8Linear)


def test_prepare_teacher_does_nothing_where_teacher_is_off(te):
    settings()
    net = attention_net(blocks=1)
    pipe = Pipeline(net)
    assert fp8_training.prepare_teacher([TeacherChain(copy.deepcopy(net))], pipe) is None
    fp8_training.reset(None)
    assert fp8_training.prepare_teacher([TeacherChain(net)], pipe) is None


def test_teacher_runs_its_linear_layers_fp8_but_not_its_attention_and_is_counted_apart(te, capsys):
    teacher_settings(teacher=True)
    net = attention_net(blocks=2)
    teacher_net = copy.deepcopy(net)
    pipe = Pipeline(net)
    fp8_training.prepare_model(pipe)
    fp8_training.prepare_teacher([TeacherChain(teacher_net)], pipe)
    from utils.model_teacher import ModelTeacher
    teacher = ModelTeacher(types.SimpleNamespace(), layers=[TeacherChain(teacher_net)],
                           select=lambda features: [features[0]])
    out = teacher.run((inputs(1, 128, 32),))[0]
    assert out.shape == (1, 128, 32)
    assert fp8_training._attention_disabled == 0 and fp8_training._disabled == 0      # restored after the run
    fp8_training.report()
    text = capsys.readouterr().out
    assert 'so far, all ranks: 8 teacher Linear calls ran fp8' in text
    assert 'so far, all ranks: 0 Linear calls ran fp8' in text           # the student's own count is untouched


def test_the_teachers_attention_calls_run_bf16_and_are_not_counted_as_the_students(te):
    teacher_settings(teacher=True, attention=True)
    net = attention_net()
    fp8_training.prepare_model(Pipeline(net))
    fp8_training.prepare_teacher([TeacherChain(attention_net())], Pipeline(net))
    attention_util.install()
    x = inputs(2, 16, 32)
    train_step(net, x)
    train_step(net, x)                                     # the sites are active now
    assert all(site.state == 'active' for site in fp8_training._attention.sites.values())
    calls, counted = len(te.attention_calls), dict(fp8_training._attention_counts)
    with fp8_training.teacher_run(), fp8_training.step_scope(training=True):
        net(x)
    assert len(te.attention_calls) == calls and dict(fp8_training._attention_counts) == counted
    with fp8_training.step_scope(training=True):
        net(x)
    assert len(te.attention_calls) > calls                 # the student's own calls still run fp8


def test_the_teachers_attention_calls_that_fp8_cannot_take_are_not_counted_among_the_students_skipped_ones(te):
    teacher_settings(teacher=True, attention=True)
    net = attention_net()
    fp8_training.prepare_model(Pipeline(net))
    fp8_training.prepare_teacher([TeacherChain(attention_net())], Pipeline(net))
    attention_util.install()
    q = inputs(1, 2, 16, 16)
    with fp8_training.teacher_run(), fp8_training.step_scope(training=True):
        F.scaled_dot_product_attention(q, q, q, dropout_p=0.1)
    assert not fp8_training._attention_counts
    with fp8_training.step_scope(training=True):
        F.scaled_dot_product_attention(q, q, q, dropout_p=0.1)
    assert dict(fp8_training._attention_counts) == {'attention dropout': 1}      # the student's own are


def test_the_teachers_attention_is_off_and_without_a_converted_teacher_everything_is_bf16(te):
    teacher_settings(teacher=True)
    with fp8_training.teacher_run():                       # teacher = true, but no teacher was prepared: bf16 as before
        assert fp8_training._disabled == 1 and fp8_training._attention_disabled == 0
    pipe = Pipeline(attention_net(blocks=1))
    fp8_training.prepare_teacher([TeacherChain(attention_net(blocks=1))], pipe)
    with fp8_training.teacher_run():
        assert fp8_training._attention_disabled == 1 and fp8_training._disabled == 0 and fp8_training._teacher_depth == 1
    assert fp8_training._attention_disabled == 0 and fp8_training._teacher_depth == 0
    fp8_training.reset(te)
    teacher_settings()                                     # teacher off
    fp8_training.prepare_teacher([TeacherChain(attention_net(blocks=1))], pipe)
    with fp8_training.teacher_run():
        assert fp8_training._disabled == 1 and fp8_training._attention_disabled == 0
    assert fp8_training._disabled == 0
    fp8_training.reset(None)
    with fp8_training.teacher_run():                       # no [fp8_training] table at all
        assert fp8_training._disabled == 1


def test_a_teacher_with_teacher_off_stays_bf16_as_before(te):
    teacher_settings()
    net = attention_net(blocks=1)
    teacher_net = copy.deepcopy(net)
    fp8_training.prepare_model(Pipeline(net))
    from utils.model_teacher import ModelTeacher
    ModelTeacher(types.SimpleNamespace(), layers=[TeacherChain(teacher_net)],
                 select=lambda features: [features[0]]).run((inputs(1, 128, 32),))
    assert not any(isinstance(m, fp8_training.Fp8Linear) for m in teacher_net.modules())
    assert fp8_training._teacher_counts == {}


def test_the_teachers_stored_quantized_weights_stay_as_they_are_unless_weights_is_direct(te, capsys):
    teacher_settings(teacher=True)
    net = attention_net(blocks=1)
    teacher_net = copy.deepcopy(net)
    teacher_net.blocks[0].mlp[0]._parameters['weight'] = StoredQuantized(teacher_net.blocks[0].mlp[0].weight.detach())
    pipe = Pipeline(net)
    summary = fp8_training.prepare_teacher([TeacherChain(teacher_net)], pipe)
    assert summary['fp8'] == 3 and not isinstance(teacher_net.blocks[0].mlp[0], fp8_training.Fp8Linear)
    assert '1 stay as they are, 1 with stored' in capsys.readouterr().out


def test_a_teacher_with_no_layer_to_convert_is_a_warning_not_an_error(te, capsys):
    teacher_settings(teacher=True)
    net = attention_net(blocks=1)
    pipe = Pipeline(net)
    assert fp8_training.prepare_teacher([TeacherChain(nn.Linear(32, 32))], pipe)['fp8'] == 0
    assert 'WARNING: no Linear layer of the teacher was converted to fp8' in capsys.readouterr().out


def test_report_says_nothing_of_the_teacher_where_none_ran_or_teacher_is_off(te, capsys):
    teacher_settings(teacher=True)
    fp8_training.report()
    assert 'teacher Linear' not in capsys.readouterr().out
    fp8_training.reset(te)
    teacher_settings()
    fp8_training._teacher_counts['fp8'] += 1
    fp8_training.report()
    assert 'teacher Linear' not in capsys.readouterr().out


def test_iris_teacher_converts_its_blocks_and_leaves_everything_outside_them(te, tmp_path):
    from test.test_iris import make_pipeline, write_checkpoint
    write_checkpoint(tmp_path / 'ckpt')
    pipe = make_pipeline(tmp_path / 'ckpt', cache_text_embeddings=True)
    pipe.load_diffusion_model()
    layers = pipe.make_teacher_layers()
    teacher_settings(teacher=True, outside_blocks=True)
    fp8_training.prepare_model(pipe)
    summary = fp8_training.prepare_teacher(layers, pipe)
    assert summary['fp8'] > 0 and 'outside' not in summary
    blocks = tuple(type(m) for layer in layers if isinstance(layer, nn.Module) for m in layer.modules()
                   if type(m).__name__ in pipe.adapter_target_modules)
    inside = {id(m) for layer in layers if isinstance(layer, nn.Module) for block in layer.modules()
              if isinstance(block, blocks) for m in block.modules()}
    assert blocks
    for layer in layers:
        if isinstance(layer, nn.Module):
            for m in layer.modules():
                if isinstance(m, fp8_training.Fp8Linear):
                    assert id(m) in inside


def test_outside_blocks_does_not_reach_a_text_encoder_a_teacher_layer_registers(te, capsys):
    """Wan's, HiDream's and Cosmos-Predict2's first teacher layers hold the student's text encoder as a submodule
    (and SDXL's and the stock Anima teacher's hold copies): text_encoder decides those, not the teacher key."""
    class FirstLayer(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.text_encoder = encoder

        def forward(self, features):
            return features

    teacher_settings(teacher=True, outside_blocks=True)             # text_encoder stays off
    net = attention_net(blocks=1)
    encoder = ToyEncoder()
    chain = [FirstLayer(encoder), TeacherChain(copy.deepcopy(net))]
    fp8_training.prepare_model(Pipeline(net))
    summary = fp8_training.prepare_teacher(chain, Pipeline(net))
    assert summary['fp8'] == 4 and 'outside' not in summary
    assert not any(isinstance(m, fp8_training.Fp8Linear) for m in encoder.modules())
    assert not isinstance(chain[1].net.proj_in, fp8_training.Fp8Linear)


def test_prepare_teachers_converts_the_built_teacher_and_says_when_the_key_cannot_apply(te, capsys):
    from utils import common
    from utils.model_teacher import ModelTeacher

    class Model(Pipeline):
        config = {'teacher': {'loss_weight': 0.5}}

        def __init__(self, net, reason=None, own=False):
            super().__init__(net)
            self.reason, self.own = reason, own

        def fp8_teacher_unsupported(self):
            return self.reason

        def fp8_own_teacher(self):
            return self.own

    def built(net):
        teacher = ModelTeacher(types.SimpleNamespace(), select=lambda f: [f[0]])
        teacher.layers = [TeacherChain(copy.deepcopy(net))]
        return teacher

    teacher_settings(teacher=True)
    net = attention_net(blocks=1)
    teacher = built(net)
    fp8_training.prepare_teachers(Model(net), teacher)
    assert isinstance(teacher.layers[0].net.blocks[0].mlp[0], fp8_training.Fp8Linear)
    assert fp8_training._teacher_fp8

    fp8_training.reset(te)
    teacher_settings(teacher=True)
    common._warned.clear()
    teacher = built(net)
    fp8_training.prepare_teachers(Model(net, reason='a teacher of its own'), teacher)
    assert not any(isinstance(m, fp8_training.Fp8Linear) for m in teacher.layers[0].modules())
    assert not fp8_training._teacher_fp8
    assert 'teacher is ignored: a teacher of its own' in capsys.readouterr().out
    with fp8_training.teacher_run():
        assert fp8_training._disabled == 1                  # bf16, on every pipeline stage count

    fp8_training.reset(te)
    teacher_settings(teacher=True)
    common._warned.clear()
    fp8_training.prepare_teachers(Model(net), None)         # [teacher] with loss_weight 0: no teacher was built
    assert 'teacher is ignored: [teacher] runs no teacher in this run' in capsys.readouterr().out
    assert not fp8_training._teacher_fp8

    fp8_training.reset(te)
    teacher_settings(teacher=True)
    fp8_training.prepare_teachers(Model(net, own=True), None)     # MOSS-Image's TeacherForward converts itself
    assert fp8_training._teacher_fp8 and 'ignored' not in capsys.readouterr().out
    fp8_training.reset(te)
    settings()
    fp8_training.prepare_teachers(Model(net), built(net))         # teacher off: nothing happens
    assert not fp8_training._teacher_fp8


def test_the_stock_anima_teacher_is_unsupported_and_moss_images_own_teacher_is_known():
    cosmos = model_class('models.cosmos_predict2', 'CosmosPredict2Pipeline')
    stock = types.SimpleNamespace(teacher_cfg=types.SimpleNamespace(enabled=True))
    assert 'stock-Anima [teacher]' in cosmos.fp8_teacher_unsupported(stock)
    assert cosmos.fp8_teacher_unsupported(types.SimpleNamespace(teacher_cfg=types.SimpleNamespace(enabled=False))) is None
    moss = model_class('models.moss_image', 'MossImagePipeline')
    assert moss.fp8_own_teacher(types.SimpleNamespace(distill=object())) is True
    assert moss.fp8_own_teacher(types.SimpleNamespace(distill=None)) is False
    base = model_class('models.base', 'BasePipeline')
    assert base.fp8_teacher_unsupported(object()) is None and base.fp8_own_teacher(object()) is False


def test_every_linear_call_inside_the_teachers_run_is_counted_on_the_teachers_line(te, capsys):
    teacher_settings(teacher=True)
    net = attention_net(blocks=1)
    pipe = Pipeline(net)
    fp8_training.prepare_model(pipe)
    fp8_training.prepare_teacher([TeacherChain(attention_net(blocks=1))], pipe)
    layer = net.blocks[0].mlp[0]                           # a student layer the teacher runs too (MOSS with an adapter)
    with torch.no_grad(), fp8_training.teacher_run():
        layer(inputs(2, 32))
    layer(inputs(2, 32))                                   # outside, the student's
    fp8_training.report()
    text = capsys.readouterr().out
    assert 'so far, all ranks: 1 teacher Linear calls ran fp8' in text
    assert 'so far, all ranks: 1 Linear calls ran fp8' in text


def test_empty_weights_keeps_the_fp8_copy_of_a_weight_it_keeps(te):
    from utils.model_teacher import empty_weights
    teacher_settings(teacher=True)
    chain = TeacherChain(attention_net(blocks=1))
    fp8_training.prepare_teacher([chain], Pipeline(attention_net(blocks=1)))
    layers = [m for m in chain.modules() if isinstance(m, fp8_training.Fp8Linear)]
    for layer in layers:
        layer.__dict__['_te'] = ('cached fp8 copy',)
    kept = {id(layers[0].weight), id(layers[0].bias)}
    empty_weights([chain], kept)
    assert layers[0]._te == ('cached fp8 copy',) and layers[0].weight.numel() > 0
    assert all(layer._te is None for layer in layers[1:])


def test_prepare_teacher_converts_a_teacher_whose_stages_weights_were_freed(te):
    from utils.model_teacher import empty_weights
    teacher_settings(teacher=True)
    chain = TeacherChain(attention_net(blocks=2))
    empty_weights([chain.net.blocks[1]])                   # another stage's block: freed before the conversion
    summary = fp8_training.prepare_teacher([chain], Pipeline(attention_net(blocks=1)))
    assert summary['fp8'] == 8 and summary['unfit'] == 0
    empty_weights([chain])
    assert all(m._te is None for m in chain.modules() if isinstance(m, fp8_training.Fp8Linear))
    assert sum(p.numel() for p in chain.parameters()) == 0


def test_the_teacher_pipeline_runs_its_engine_with_the_teachers_fp8_rules(te):
    from utils.model_teacher import ModelTeacher, TeacherPipeline

    class Engine:
        seen = None

        def is_last_stage(self):
            return True

        def reset_activation_shape(self):
            pass

        def eval_batch(self, items, **kwargs):
            Engine.seen = (fp8_training._disabled, fp8_training._attention_disabled, fp8_training._teacher_depth)
            return [features[0] for features, label in items]

    def attach():
        teacher = ModelTeacher(types.SimpleNamespace(decay='none', decay_steps=0, loss_weight=1.0),
                               select=lambda out: [out])
        teacher.layers = []
        features, target = (torch.zeros(1, 4),), torch.zeros(1, 4)
        TeacherPipeline(teacher, Engine()).attach([(features, (target, torch.ones(1, 4)))])    # (target, mask)
        return Engine.seen

    teacher_settings(teacher=True)
    pipe = Pipeline(attention_net(blocks=1))
    assert attach() == (1, 0, 0)                           # no converted teacher: bf16
    fp8_training.prepare_teacher([TeacherChain(attention_net(blocks=1))], pipe)
    assert attach() == (0, 1, 1)                           # Linear fp8, attention bf16


def test_moss_teacher_forward_runs_under_the_teachers_fp8_rules(te):
    from models.moss_image import TeacherForward

    seen = []

    class Layer:
        def __call__(self, inputs):
            seen.append((fp8_training._disabled, fp8_training._attention_disabled, fp8_training._teacher_depth))
            return inputs[0]

    forward = object.__new__(TeacherForward)
    forward.adapter_off, forward.finished, forward.layers = None, None, [Layer()]
    teacher_settings(teacher=True)
    forward.velocity(*(torch.zeros(1, 2) for _ in range(4)))
    fp8_training.prepare_teachers(types.SimpleNamespace(fp8_own_teacher=lambda: True, config={}), None)
    forward.velocity(*(torch.zeros(1, 2) for _ in range(4)))
    assert seen == [(1, 0, 0), (0, 1, 1)]


def test_report_gathers_the_teachers_counts_on_every_rank_even_without_a_call(te, monkeypatch, capsys):
    gathered = []
    real = fp8_training._gather
    monkeypatch.setattr(fp8_training, '_gather', lambda counter: gathered.append(dict(counter)) or real(counter))
    teacher_settings(teacher=True, text_encoder=True)
    fp8_training.report()
    assert len(gathered) == 3                              # Linear, text encoder Linear, teacher Linear: no call anywhere
    gathered.clear()
    fp8_training.reset(te)
    settings()
    fp8_training.report()
    assert len(gathered) == 1                              # off for every rank alike: the same collectives everywhere


def test_train_py_and_moss_image_hand_their_teacher_to_fp8_training():
    train = open('train.py').read()
    assert train.index('fp8_training.prepare_model(model)') < train.index('fp8_training.prepare_teachers(model, teacher)')
    moss = open('models/moss_image.py').read()
    assert 'fp8_training.prepare_teacher([copy_of_model], self)' in moss
    assert 'with fp8_training.teacher_run(), (self.adapter_off()' in moss
    teacher = open('utils/model_teacher.py').read()
    assert 'fp8_training.disabled()' not in teacher and teacher.count('fp8_training.teacher_run()') == 2


@pytest.mark.parametrize('checkpoint', ['reentrant', 'non_reentrant'])
def test_padded_mxfp8_attention_checks_itself_inside_a_checkpointed_block(te, checkpoint):
    """The self-check runs in the first forward, inside the checkpoint, and not in the recomputation: what it saves for its
    own backward must not count as saved by the block."""
    def gradients(kind):
        fp8_training.reset(te)
        net = mxfp8_attention_net()
        setup_attention(net, attention_recipe='mxfp8')
        train_step(net, inputs(2, 100, 64), kind)
        assert set(fp8_training.counts()[1]) == {'fp8'}
        assert list(fp8_training._attention.padding_problems.values()) == [None]
        attention_util.uninstall()
        return {name: p.grad.clone() for name, p in net.named_parameters()}
    plain, got = gradients(None), gradients(checkpoint)
    for name, grad in plain.items():
        torch.testing.assert_close(got[name], grad, msg=lambda m, n=name: f'{n}: {m}')


def packed_mxfp8_call(te, lengths, dim=32):
    """flash-attn style: one packed call of these lengths (0 for a segment without tokens)."""
    fp8_training.reset(te)
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    offsets = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
    q = torch.randn(sum(lengths), 2, dim, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(0))
    plain = []

    def fallback():
        plain.append(1)
        return q
    with fp8_training.step_scope(training=True), in_block():
        out = attention_util.fp8_varlen(q, q, q, offsets, offsets, max(lengths), max(lengths), None, False, fallback)
    want = torch.cat([REAL_SDPA(*(q[a:b].transpose(0, 1)[None].float(),) * 3)[0].transpose(0, 1)
                      for a, b in zip(offsets.tolist(), offsets.tolist()[1:]) if b > a])
    attention_util.uninstall()
    return out, want, bool(plain)


@pytest.mark.parametrize('lengths, fp8', [([200, 0, 190, 0], True), ([256, 128], True), ([128, 64, 64], True), ([200, 100, 99], False),
                                          ([500, 12, 480, 20], False)])
def test_packed_mxfp8_calls_leave_out_empty_segments_and_what_padding_would_blow_up(te, lengths, fp8):
    """HunyuanVideo packs a sample's padding as a segment of its own, empty for the longest caption. MXFP8 attention runs
    packed calls padded, up to MXFP8_PACKED_LIMIT times their tokens."""
    out, want, plain = packed_mxfp8_call(te, lengths)
    assert plain == (not fp8)
    if not fp8:
        assert fp8_training.counts()[1] == {fp8_training.MXFP8_PACKED_REASON: 1}
        return
    assert (out.float() - want).norm() / want.norm() < 0.2
    assert fp8_training.counts()[1] == {'fp8': 1}
    hidden = te.attention_calls[-1]['mask'][0]
    assert hidden.shape[0] == sum(n > 0 for n in lengths) and not hidden.all(-1).any(), 'no row that is all padding'


def test_keys_that_padding_would_blow_up_keep_a_packed_call_from_mxfp8(te):
    setup_attention(mxfp8_attention_net(blocks=1), attention_recipe='mxfp8')
    q, k = torch.randn(256, 2, 32, dtype=torch.bfloat16), torch.randn(400, 2, 32, dtype=torch.bfloat16)
    offsets_q, offsets_k = (torch.tensor(o, dtype=torch.int32) for o in ([0, 128, 256], [0, 10, 400]))
    with fp8_training.step_scope(training=True), in_block():
        attention_util.fp8_varlen(q, k, k, offsets_q, offsets_k, 128, 390, None, False, lambda: q)
    assert fp8_training.counts()[1] == {fp8_training.MXFP8_PACKED_REASON: 1}


def test_only_a_segment_without_queries_and_keys_is_left_out():
    base, same, no_keys, first = (torch.tensor(o, dtype=torch.int32) for o in (
        [0, 4, 4, 8], [0, 4, 4, 8], [0, 4, 6, 8], [0, 0, 4, 8]))
    for other, kept in ((same, [[0, 4, 8]] * 2), (no_keys, [base.tolist(), no_keys.tolist()]), (first, [base.tolist(), first.tolist()]),
                        (torch.tensor([0, 4, 4, 9], dtype=torch.int32), [[0, 4, 8], [0, 4, 9]])):
        assert [t.tolist() for t in fp8_training._with_tokens(base, other)] == kept
    # the same offsets of queries, less another segment
    a, b = torch.tensor([0, 0, 4, 4], dtype=torch.int32), torch.tensor([0, 0, 2, 4], dtype=torch.int32)
    assert [t.tolist() for t in fp8_training._with_tokens(a, a)] == [[0, 4]] * 2
    assert [t.tolist() for t in fp8_training._with_tokens(a, b)] == [[0, 4, 4], [0, 2, 4]]


@pytest.mark.parametrize('capability, head, te_cudnn, torch_cudnn, ok', [
    ((10, 0), 128, 92300, 91900, True), ((10, 0), 128, 92200, 92300, False), ((10, 3), 64, None, 92300, True),
    ((10, 0), 128, None, None, False), ((10, 0), 256, 92300, 92300, False), ((9, 0), 128, 92300, 92300, False)])
def test_where_transformer_engine_trains_on_packed_calls(monkeypatch, capability, head, te_cudnn, torch_cudnn, ok):
    backend = fp8_training.TransformerEngineBackend.__new__(fp8_training.TransformerEngineBackend)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *args: capability)
    monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: torch_cudnn)
    monkeypatch.setattr(fp8_training.TransformerEngineBackend, 'te_cudnn', staticmethod(lambda: te_cudnn))
    assert backend.thd_ok(torch.zeros(4, 2, head)) == ok
