"""[model] packed_attention: masks that only hide padding are replaced by the keys they keep, in PyTorch SDPA calls.

On CPU 'split' (one SDPA call per number of kept keys) is the real thing; 'varlen' runs a stand-in for PyTorch's flash
operator, which has CUDA kernels only (tools/check_packed_attention.py checks it on a GPU).
"""

import pytest
import torch
import torch.nn.functional as F

from torch.utils._python_dispatch import TorchDispatchMode

from utils import attention, common

REAL_SDPA = F.scaled_dot_product_attention


def fake_varlen_attn(calls):
    def varlen_attn(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, scale=None):
        assert query.dtype == key.dtype == value.dtype and query.dtype in (torch.float16, torch.bfloat16)
        assert cu_seq_q.dtype == cu_seq_k.dtype == torch.int32
        q_ends, k_ends = cu_seq_q.tolist(), cu_seq_k.tolist()
        assert q_ends[-1] == query.shape[0] and k_ends[-1] == key.shape[0] == value.shape[0]
        assert max_q == max(b - a for a, b in zip(q_ends, q_ends[1:]))
        assert max_k == max(b - a for a, b in zip(k_ends, k_ends[1:]))
        calls.append({'cu_q': q_ends, 'cu_k': k_ends, 'scale': scale})
        out = []
        for i in range(len(q_ends) - 1):
            q, k, v = (t[a:b].transpose(0, 1)[None].float() for t, a, b in (
                (query, q_ends[i], q_ends[i + 1]), (key, k_ends[i], k_ends[i + 1]), (value, k_ends[i], k_ends[i + 1])))
            repeat = q.shape[1] // k.shape[1]
            scores = q @ k.repeat_interleave(repeat, 1).transpose(-1, -2) * (scale or q.shape[-1] ** -0.5)
            out.append((scores.softmax(-1) @ v.repeat_interleave(repeat, 1))[0].transpose(0, 1))
        return torch.cat(out).to(query.dtype)
    return varlen_attn


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(attention, '_packed', None)
    monkeypatch.setattr(attention, '_varlen_attn', None)
    monkeypatch.setattr(attention, '_backend', 'sdpa')
    monkeypatch.setattr(attention, 'device_ok', lambda t: True)
    attention.reset_counts()
    yield
    attention.uninstall()
    attention.reset_counts()


@pytest.fixture(params=['split', 'varlen'])
def packed(request, clean, monkeypatch):
    calls = []
    monkeypatch.setattr(attention, '_packed', request.param)
    monkeypatch.setattr(attention, '_varlen_attn', fake_varlen_attn(calls))
    attention.install()
    return request.param, calls


def make(*shape, dtype=torch.bfloat16, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(dtype).requires_grad_()


def qkv(b=3, hq=4, hk=4, lq=16, lk=16, d=32, dtype=torch.bfloat16):
    return make(b, hq, lq, d, dtype=dtype, seed=1), make(b, hk, lk, d, dtype=dtype, seed=2), \
        make(b, hk, lk, d, dtype=dtype, seed=3)


def check(q, k, v, mask, tolerance=3e-2, **kwargs):
    """The replaced SDPA against PyTorch's under the same mask, output and gradients in float32; padded query rows too."""
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **kwargs)
    leaves = [t.detach().double().requires_grad_() for t in (q, k, v)]
    reference = REAL_SDPA(*leaves, attn_mask=mask.double() if mask.is_floating_point() else mask, **kwargs)
    assert out.shape == reference.shape and out.dtype == q.dtype
    grad = torch.randn(reference.shape, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    mine = torch.autograd.grad((out.double() * grad).sum(), (q, k, v))
    theirs = torch.autograd.grad((reference * grad).sum(), leaves)
    torch.testing.assert_close(out.double(), reference, atol=tolerance, rtol=0)
    for a, b in zip(mine, theirs):
        torch.testing.assert_close(a.double(), b, atol=2 * tolerance, rtol=0)


def key_padding(lk, lengths):
    return torch.arange(lk)[None] < torch.tensor(lengths)[:, None]


@pytest.mark.parametrize('lengths', [[16, 9, 4], [9, 16, 9], [4, 9, 4], [5, 5, 5]])
def test_key_padding_equals_the_masked_call(packed, lengths):
    mode, calls = packed
    check(*qkv(lq=10), key_padding(16, lengths)[:, None, None])
    assert attention.packed_counts() == {attention.PACKED_VARLEN if mode == 'varlen' else attention.PACKED_SPLIT: 1}
    assert len(calls) == (mode == 'varlen')


def holes():
    keep = torch.ones(3, 16, dtype=torch.bool)
    keep[0, 3:6] = False
    keep[1, ::2] = False
    keep[2, 7:10] = False
    return keep


def test_holes_keep_the_right_keys(packed):
    # MOSS-Image's keys: image, text, padding, references, padding
    check(*qkv(lq=10), holes()[:, None, None])


def test_padding_before_the_keys(packed):
    check(*qkv(lq=10), key_padding(16, [16, 9, 4]).flip(1)[:, None, None])


def test_the_first_keys_are_cut_out_without_copying(clean, monkeypatch):
    seen = []
    monkeypatch.setattr(F, 'scaled_dot_product_attention', lambda q, k, v, **kw: seen.append((k, v)) or REAL_SDPA(q, k, v, **kw))
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    q, k, v = qkv()
    F.scaled_dot_product_attention(q, k, v, attn_mask=key_padding(16, [9, 9, 9])[:, None, None])
    assert [t.shape[2] for t in seen[0]] == [9, 9]
    assert [t.data_ptr() for t in seen[0]] == [k.data_ptr(), v.data_ptr()]
    attention.uninstall()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_split_is_exact(clean, monkeypatch, dtype):
    monkeypatch.setattr(attention, '_packed', 'varlen')  # which these dtypes cannot run
    attention.install()
    check(*qkv(dtype=dtype), holes()[:, None, None], tolerance=1e-6 if dtype == torch.float32 else 1e-13)
    assert attention.packed_counts() == {attention.PACKED_SPLIT: 1}


def test_gqa_and_scale(packed):
    mode, calls = packed
    check(*qkv(hq=8, hk=2), key_padding(16, [16, 9, 4])[:, None, None], enable_gqa=True, scale=0.3)
    if mode == 'varlen':
        assert calls[0]['scale'] == 0.3


def test_float_masks(packed):
    keep = key_padding(16, [16, 9, 4])[:, None, None]
    mask = torch.zeros(3, 1, 1, 16, dtype=torch.bfloat16).masked_fill(~keep, torch.finfo(torch.bfloat16).min)
    check(*qkv(), mask)
    assert sum(attention.packed_counts().values()) == 1


def test_a_mask_that_hides_nothing_never_reaches_pytorch(clean, monkeypatch):
    seen = []
    monkeypatch.setattr(F, 'scaled_dot_product_attention', lambda *a, attn_mask=None, **k: seen.append(attn_mask) or a[0])
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    F.scaled_dot_product_attention(*qkv(), attn_mask=torch.ones(3, 1, 1, 16, dtype=torch.bool))
    F.scaled_dot_product_attention(*qkv(), attn_mask=torch.zeros(3, 1, 16, 16))
    F.scaled_dot_product_attention(*qkv(), attn_mask=key_padding(16, [16, 9, 4])[:, None, None])
    assert seen == [None] * 5 and attention.packed_counts() == {attention.MASK_DROPPED: 2, attention.PACKED_SPLIT: 1}
    attention.uninstall()


def test_split_batches_the_samples_of_one_length(clean, monkeypatch):
    shapes = []
    monkeypatch.setattr(F, 'scaled_dot_product_attention',
                        lambda q, k, v, **kw: shapes.append((q.shape[0], k.shape[2])) or REAL_SDPA(q, k, v, **kw))
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    F.scaled_dot_product_attention(*qkv(), attn_mask=key_padding(16, [9, 4, 9])[:, None, None])
    assert shapes == [(2, 9), (1, 4)]
    attention.uninstall()


CAUSAL = torch.ones(16, 16, dtype=torch.bool).tril()
SEGMENTS = (torch.arange(16)[None] // 8 == torch.arange(16)[:, None] // 8)
EMPTY_ROW = key_padding(16, [16, 0, 4])[:, None, None]
BIAS = torch.linspace(-3, 0, 16)[None, None, None]


@pytest.mark.parametrize('mask, reason', [(CAUSAL, 'not key padding'), (SEGMENTS, 'not key padding'),
                                          (EMPTY_ROW, 'hides every key'), (BIAS, 'bias')])
def test_other_masks_reach_pytorch_as_they_are(clean, monkeypatch, mask, reason):
    seen = []
    monkeypatch.setattr(F, 'scaled_dot_product_attention', lambda *a, attn_mask=None, **k: seen.append(attn_mask) or a[0])
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    F.scaled_dot_product_attention(*qkv(), attn_mask=mask)
    assert seen[0] is mask
    ((name, n),) = attention.packed_counts().items()
    assert reason in name and n == 1
    attention.uninstall()


def test_dropout_keeps_the_mask(clean, monkeypatch):
    seen = []
    monkeypatch.setattr(F, 'scaled_dot_product_attention', lambda *a, attn_mask=None, **k: seen.append((attn_mask, k)) or a[0])
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    mask = key_padding(16, [16, 9, 4])[:, None, None]
    F.scaled_dot_product_attention(*qkv(), attn_mask=mask, dropout_p=0.1)
    assert seen[0][0] is mask and seen[0][1]['dropout_p'] == 0.1
    attention.uninstall()


@pytest.mark.parametrize('head_dim, takes', [(64, True), (192, True), (200, False), (224, False), (232, True), (256, True),
                                             (264, False), (60, False)])
def test_head_dims_of_the_flash_kernel(clean, head_dim, takes):
    q, k, v = qkv(d=head_dim)
    assert attention._varlen_takes(q, k, v, None) == takes
    assert not attention._varlen_takes(q, k, v, 0.0)
    assert not attention._varlen_takes(*qkv(d=head_dim, dtype=torch.float32), None)


def test_calls_the_flash_kernel_does_not_take(clean, monkeypatch):
    q, k, v = qkv()
    assert attention._varlen_takes(q, k, v, None)
    assert not attention._varlen_takes(q, k.half(), v.half(), None)  # no autocast to make them one dtype
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert attention._varlen_takes(q, k.half(), v.float(), None)
    assert not attention._varlen_takes(*qkv(hq=6, hk=4), None)
    assert not attention._varlen_takes(q, k, v[:, :2], None)
    assert not attention._varlen_takes(q, k, v[..., :24], None)
    assert not attention._varlen_takes(q, k, v.to('meta'), None)
    monkeypatch.setattr(attention, 'device_ok', lambda t: t is not v)
    assert not attention._varlen_takes(q, k, v, None)


def test_calls_that_cannot_be_packed_are_left_to_pytorch(packed):
    class Subclass(torch.Tensor):
        pass
    q, k, v = (t.detach() for t in qkv())
    mask = key_padding(16, [16, 9, 4])[:, None, None]
    out = F.scaled_dot_product_attention(q.as_subclass(Subclass), k, v, attn_mask=mask)
    assert torch.equal(out.as_subclass(torch.Tensor), REAL_SDPA(q, k, v, attn_mask=mask))
    out = F.scaled_dot_product_attention(q, k[:1], v[:1], attn_mask=mask)  # one set of keys for the batch
    assert torch.equal(out, REAL_SDPA(q, k[:1], v[:1], attn_mask=mask))
    assert F.scaled_dot_product_attention(q[:, :, :0], k, v, attn_mask=mask).shape == (3, 4, 0, 32)
    with pytest.raises(RuntimeError, match='is_causal'):  # PyTorch refuses both; the mask alone would hide the mistake
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True)
    names = ' / '.join(attention.packed_counts())
    assert all(reason in names for reason in ('subclasses', 'do not match', 'empty', 'is_causal'))
    assert sum(attention.packed_counts().values()) == 4


def test_autocast_decides_the_dtype(packed):
    mode, calls = packed
    q, k, v = qkv(dtype=torch.float32)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_padding(16, [16, 9, 4])[:, None, None])
        assert out.dtype == REAL_SDPA(q, k, v).dtype == torch.bfloat16
    assert len(calls) == (mode == 'varlen')


@pytest.mark.parametrize('reentrant', [True, False])
def test_checkpointing_recomputes_the_same_call(packed, reentrant):
    mode, calls = packed
    mask = key_padding(16, [16, 9, 4])[:, None, None]
    grads = []
    for checkpointed in (False, True):
        q, k, v = qkv()

        def run(q, k, v):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = torch.utils.checkpoint.checkpoint(run, q, k, v, use_reentrant=reentrant) if checkpointed else run(q, k, v)
        grads.append(torch.autograd.grad(out.float().square().sum(), (q, k, v)) if not (checkpointed and reentrant)
                     else (out.float().square().sum().backward(), (q.grad, k.grad, v.grad))[1])
    for a, b in zip(*grads):
        assert torch.equal(a, b)
    assert len(set(attention.packed_counts())) == 1


def test_bypass_runs_pytorch_with_the_mask(packed):
    q, k, v = qkv()
    mask = key_padding(16, [16, 9, 4])[:, None, None]
    with attention.bypass():
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.equal(out, REAL_SDPA(q, k, v, attn_mask=mask)) and not attention.packed_counts()


def test_a_bypass_that_keeps_packing_ends_with_its_block(packed):
    mask, qkvs = key_padding(16, [16, 9, 4])[:, None, None], qkv()

    def calls():
        F.scaled_dot_product_attention(*qkvs, attn_mask=mask)
        return sum(attention.packed_counts().values())
    with attention.bypass():
        with attention.bypass(packed=True):
            assert calls() == 1
        assert calls() == 1, 'the outer one gives PyTorch the masks again'
    assert calls() == 2


def test_nan_check_packs_the_calls_of_its_replay_with_the_flash_kernel_only(packed):
    from utils.nan_check import _attention_kernels
    mask, qkvs = key_padding(16, [16, 9, 4])[:, None, None], qkv()
    names = []
    for name, kernel in _attention_kernels()[1:]:
        attention.reset_counts()
        with kernel():
            try:
                F.scaled_dot_product_attention(*qkvs, attn_mask=mask)
            except RuntimeError:  # a kernel this machine has not
                pass
        assert bool(attention.packed_counts()) == ('flash' in name) == ('padded calls packed' in name), name
        names.append(name)
    assert len(names) == 4


def test_calls_flash_attention_cannot_take_are_packed_too(clean, monkeypatch):
    monkeypatch.setattr(attention, '_backend', 'flash3')
    monkeypatch.setattr(attention, '_module', object())
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    check(*qkv(dtype=torch.float32), key_padding(16, [16, 9, 4])[:, None, None], tolerance=1e-6)
    assert attention.packed_counts() == {attention.PACKED_SPLIT: 1}
    assert attention.counts() == {'torch.float32 inputs': 1}


def test_flash_attention_with_the_key_off_leaves_the_mask(clean, monkeypatch):
    seen = []
    monkeypatch.setattr(F, 'scaled_dot_product_attention', lambda *a, attn_mask=None, **k: seen.append(attn_mask) or a[0])
    monkeypatch.setattr(attention, '_backend', 'flash3')
    monkeypatch.setattr(attention, '_module', object())
    attention.install()
    mask = key_padding(16, [16, 9, 4])[:, None, None]
    F.scaled_dot_product_attention(*qkv(dtype=torch.float32), attn_mask=mask)
    assert seen[0] is mask and not attention.packed_counts()
    attention.uninstall()


def config(model_type='z_image', **model):
    top = {k: model.pop(k) for k in ('compile',) if k in model}
    return {'model': {'type': model_type, **model}, **top}


@pytest.mark.parametrize('model, expected', [({}, 'varlen'), ({'packed_attention': True}, 'varlen'),
                                             ({'packed_attention': 'split'}, 'split'), ({'packed_attention': False}, None)])
def test_the_key(clean, model, expected):
    attention.configure(config(**model))
    assert attention._packed == expected
    assert not attention.packed_active()  # caching comes first
    attention.install()
    assert attention.packed_active() == (expected is not None)
    if expected is None:
        assert F.scaled_dot_product_attention is REAL_SDPA


@pytest.mark.parametrize('value', ['varlen', 1, 0, 'true', None])
def test_a_wrong_value_is_refused(clean, value):
    with pytest.raises(ValueError, match='packed_attention'):
        attention.attention_setting(config(packed_attention=value))


@pytest.mark.parametrize('settings', [{'compile': True}, {'model_type': 'cosmos'}])
def test_where_it_cannot_apply_it_is_ignored(clean, capsys, settings):
    attention.configure(config(**settings))
    assert attention._packed is None and 'packed_attention' not in capsys.readouterr().out
    attention.configure(config(**settings, packed_attention=True))
    assert attention._packed is None
    assert 'WARNING: [model] packed_attention is ignored' in capsys.readouterr().out


def test_without_a_gpu_the_other_way_is_named(clean, capsys):
    attention.configure(config())
    attention.install()
    assert attention._packed == 'split' and 'one SDPA call per length is used' in capsys.readouterr().out


def test_the_startup_check_finds_a_wrong_kernel(clean, monkeypatch):
    """varlen_attn is compared with SDPA at start-up: one that gives other numbers is not used."""
    monkeypatch.setattr(attention, '_varlen_takes', lambda *a: True)
    good = fake_varlen_attn([])
    assert attention._check_varlen(good, device='cpu') is None

    def wrong_output(*args, **kwargs):
        return good(*args, **kwargs) * 1.05

    class WrongGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            return torch.full_like(g, float('nan'))

    def wrong_gradient(q, k, v, *args, **kwargs):
        return good(q, WrongGradient.apply(k), v, *args, **kwargs)

    def without_scale(*args, scale=None):
        return good(*args)

    def wrong_in_fp16(q, *args, **kwargs):
        return good(q, *args, **kwargs) * (1.05 if q.dtype == torch.float16 else 1)

    with torch.no_grad():  # a run that starts with a preview
        assert attention._check_varlen(good, device='cpu') is None
    for wrong in (wrong_output, without_scale, wrong_in_fp16):
        assert 'output' in attention._check_varlen(wrong, device='cpu')
    assert 'key gradient' in attention._check_varlen(wrong_gradient, device='cpu')


@pytest.mark.parametrize('check, reason', [(lambda f: 'it is off by 7%', 'it is off by 7%'), (lambda f: 1 / 0, 'ZeroDivisionError'),
                                           (lambda f: None, None)])
def test_what_the_startup_check_says_is_followed(clean, monkeypatch, check, reason):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(attention, '_check_varlen', check)
    function, why = attention._find_varlen()
    if reason is None:
        assert function is attention._pytorch_flash_varlen and why is None
    else:
        assert function is None and reason in why


def test_the_operator_of_this_pytorch_takes_the_arguments_used_here():
    """A private operator: a new PyTorch that changes it must fail here and not silently fall back on the users' GPUs."""
    names = [a.name for a in torch.ops.aten._flash_attention_forward.default._schema.arguments]
    assert names[:11] == ['query', 'key', 'value', 'cum_seq_q', 'cum_seq_k', 'max_q', 'max_k', 'dropout_p', 'is_causal',
                          'return_debug_mask', 'scale']
    q, k, v = (torch.randn(n, 4, 32, dtype=torch.bfloat16, device='meta', requires_grad=True) for n in (20, 14, 14))
    cu = torch.zeros(3, dtype=torch.int32, device='meta')
    given = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if '_flash_attention_forward' in str(func):
                given.append((args[5:], kwargs))
            return func(*args, **(kwargs or {}))

    with Record():
        out = attention._pytorch_flash_varlen(q, k, v, cu, cu, 10, 9, scale=0.2)
    assert out.shape == q.shape
    # max_q, max_k, no dropout, not causal, no debug mask (which are the defaults, dropped or not)
    ((positional, named),) = given
    assert positional[:2] == (10, 9) and not any(positional[2:]) and named == {'scale': 0.2}
    assert [g.shape for g in torch.autograd.grad(out.sum(), (q, k, v))] == [q.shape, k.shape, v.shape]


def test_the_report(packed, capsys):
    mode, _ = packed
    F.scaled_dot_product_attention(*qkv(), attn_mask=key_padding(16, [16, 9, 4])[:, None, None])
    F.scaled_dot_product_attention(*qkv(), attn_mask=CAUSAL)
    capsys.readouterr()
    attention.report()
    out = capsys.readouterr().out
    assert f'1 {attention.packed_label()}' in out and '1 as they are: a mask that is not key padding' in out


def test_the_report_beside_flash_attention(clean, monkeypatch, capsys):
    monkeypatch.setattr(attention, '_backend', 'flash3')
    monkeypatch.setattr(attention, '_module', object())
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.install()
    F.scaled_dot_product_attention(*qkv(dtype=torch.float32), attn_mask=key_padding(16, [16, 9, 4])[:, None, None])
    capsys.readouterr()
    attention.report()
    out = capsys.readouterr().out
    assert f'came with a mask: 1 {attention.PACKED_SPLIT}' in out and 'PyTorch SDPA ran 1: 1 torch.float32 inputs' in out


def test_comfyui_attention_that_is_not_pytorchs_is_named(clean, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    def attention_xformers():
        pass
    monkeypatch.setitem(sys.modules, 'comfy.ldm.modules.attention', SimpleNamespace(optimized_attention=attention_xformers))
    monkeypatch.setattr(attention, '_packed', 'split')
    attention._note_comfy_attention()
    assert 'attention_xformers' in (out := capsys.readouterr().out) and 'packed_attention does not reach' in out
    monkeypatch.setattr(attention, '_backend', 'flash3')
    attention._note_comfy_attention()
    assert 'FlashAttention-3 does not reach' in capsys.readouterr().out


def test_the_caches_do_not_depend_on_it():
    """Turning the key on or off must not encode anything again: no cache reads the [model] attention keys."""
    from pathlib import Path
    source = Path(common.__file__).with_name('dataset.py').read_text()
    assert 'packed_attention' not in source and "['attention']" not in source


def test_the_gpu_check_runs(clean, tmp_path, monkeypatch, capsys):
    """tools/check_packed_attention.py without a GPU, less its section of tiny models, which test_packed_models.py runs."""
    from tools import check_packed_attention as check
    monkeypatch.setattr(check, 'models', lambda *args: None)
    monkeypatch.setattr('sys.argv', ['check', '--cpu', '--out-dir', str(tmp_path)])
    if torch.cuda.is_available():
        pytest.skip('its --cpu mode is for machines without a GPU')
    with pytest.raises(SystemExit) as end:
        check.main()
    assert end.value.code == 0 and 'everything passed' in capsys.readouterr().out
    text = next(tmp_path.glob('*.txt')).read_text()
    assert text.count('[PASS]') == len(check.padded_calls()) and 'one SDPA call per length: ' in text


@pytest.mark.parametrize('joint, grad, copied', [(True, True, True), (False, True, False), (True, False, False)])
def test_packed_queries_keep_no_more_than_themselves(joint, grad, copied):
    """One Linear for q, k and v: the queries are a view of its output, which the backward would keep whole beside the copies of
    the kept keys and values."""
    b, n, heads, head_dim = 2, 6, 4, 8
    made = torch.randn(b, n, 3 if joint else 1, heads, head_dim, requires_grad=True) * 1
    q = made[:, :, 0].transpose(1, 2)
    info = attention._analyse_mask(key_padding(n, [6, 3])[:, None, None], b, heads, n, n)
    given = []

    def kernel(q, k, v, *args, **kwargs):
        given.append(q)
        return q * 1
    with torch.set_grad_enabled(grad):
        out = attention._packed_varlen(q, q * 1, q * 1, info, None, kernel)
    queries, = given
    assert (queries.untyped_storage().data_ptr() != made.untyped_storage().data_ptr()) == copied
    assert torch.equal(out, q)
    if copied:
        assert queries.untyped_storage().nbytes() == queries.nbytes


def test_an_empty_batch_goes_through(packed):
    q = torch.randn(0, 4, 16, 32, dtype=torch.bfloat16)
    mask = torch.ones(0, 1, 1, 16, dtype=torch.bool)
    assert F.scaled_dot_product_attention(q, q, q, attn_mask=mask).shape == q.shape


def test_the_rank_that_falls_back_says_so(clean, monkeypatch, capsys):
    monkeypatch.setattr(attention, '_packed', 'varlen')
    monkeypatch.setattr(attention, '_find_varlen', lambda: (None, 'no such operator'))
    monkeypatch.setattr(attention, '_is_main', lambda: False)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 5)
    attention.install()
    assert attention._packed == 'split'
    out = capsys.readouterr().out
    assert 'on rank 5 (' in out and 'no such operator' in out


@pytest.mark.parametrize('model', ['iris', 'beers', 'cosmos'])
def test_a_model_without_key_padding_ignores_the_key_with_a_warning(clean, capsys, model):
    attention._configure_packed({'model': {'type': model}})
    assert attention._packed is None and not capsys.readouterr().out
    attention._configure_packed({'model': {'type': model, 'packed_attention': 'split'}})
    assert attention._packed is None and 'packed_attention is ignored' in capsys.readouterr().out


def test_a_value_is_kept_for_detached_copies_and_not_after_a_write():
    cache, built = common.TensorCache(), []

    def value(tensor, key='k'):
        return cache.get(tensor, key, lambda: built.append(key) or tensor.sum().item())
    mask = torch.ones(3, 4)
    assert value(mask) == value(mask.detach()) == value(mask.view(3, 4)) == 12 and len(built) == 1
    assert value(mask[:2]) == 8 and value(mask.view(4, 3)) == 12 and len(built) == 3
    value(mask, 'other')
    assert built[-1] == 'other'
    # the same memory read another way is another tensor
    square = torch.arange(9.).view(3, 3)
    for view in (square, square.T, square[:1], square[1:2], square.view(torch.int32)):
        assert cache.get(view, 'values', view.tolist) == view.tolist()
    with torch.inference_mode():
        assert cache.get(square, 'double', lambda: square * 2).is_inference()
    assert not cache.get(square, 'double', lambda: square * 2).is_inference(), 'backward could not save it'
    built = []
    mask.zero_()
    assert value(mask) == 0 and value(mask.detach()) == 0 and len(built) == 1
    count = len(built)
    for _ in range(20):  # the allocator hands the same memory to the next mask
        fresh = torch.rand(3, 4)
        assert value(fresh) == fresh.sum().item()
        del fresh
    assert len(built) == count + 20
