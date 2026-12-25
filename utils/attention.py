"""Optional FlashAttention-3 / -4 for training: `[model] attention = 'flash3'` or `'flash4'`.

With either, PyTorch's scaled_dot_product_attention is replaced, after caching, by a function that
runs the chosen FlashAttention for every call it can take and PyTorch's own SDPA for the rest.
FlashAttention takes fp16 / bf16 inputs on the GPU, head_dim a multiple of 8 within the kernel's
range (see head_dim_supported), no dropout, and either no mask or a key-padding mask (one that
only says which keys of each batch item count); is_causal only when queries and keys have the same
length, since FlashAttention aligns the causal mask bottom-right and SDPA top-left. Every other
call (float32, an arbitrary mask or bias, dropout, ...) runs SDPA and is counted: the first of
each kind is printed when it happens, the totals after the first step and at the end.

flash3 is the `flash_attn_3` package (flash-attention's hopper/ directory): Hopper, plus Ampere /
Ada when built with those kernels. flash4 is the `flash-attn-4` package (flash_attn.cute, CuTe
DSL): Hopper and Blackwell, compiling its kernels the first time each configuration runs.

Models that call flash-attn directly (Wan, HiDream, HunyuanVideo, HunyuanImage, OmniGen2, Lumina 2) use
flash_dense / flash_varlen / flash_unpadded below when flash_enabled(); Iris maps the key onto its
own attn_backend. With 'sdpa' (the default) FlashAttention runs nowhere.

With `[fp8_training] attention = true` (utils/fp8_training.py) the replacement is installed for
every `attention` value and first offers each call to Transformer Engine's fp8 attention; calls it
does not take go on as described above. The direct flash-attn models offer theirs through
fp8_dense / fp8_varlen / flash_unpadded.

`[model] packed_attention` (on by default) handles the masks of batches whose samples differ in
length, for every `attention` value. PyTorch's flash kernel refuses any mask, also one that hides
nothing, so such a call runs a slower kernel. With the key on, a mask that hides nothing is
dropped, and one that only hides padding keys (key padding) is replaced by the kept keys
themselves: FlashAttention-3 / -4 take them packed; where PyTorch SDPA runs, PyTorch's own flash
kernel does ('varlen', PACKED_VARLEN), or, where that cannot run, one SDPA call without a mask per
key count ('split': the samples of a batch grouped by length inside the attention call, the rest of
the block still running the whole batch). The output is the masked call's, padded query rows
included. Any other mask (causal, segments, biases) goes to SDPA as it is. The key's value is about the
calls PyTorch SDPA runs: FlashAttention-3 / -4 and fp8 attention take padded calls packed with any.

settle_sdpa_priority fixes PyTorch's SDPA kernel order before the model runs, for every
`attention` value: PyTorch (2.9 on) changes that order the first time SDPA picks a kernel, and
when that first time falls inside ComfyUI's sdpa_kernel(..., set_priority=True), the change is
undone again when the context exits. The first attention call of a run then uses another kernel
than its recomputation under activation checkpointing, which saves other tensors and fails the
backward. See docs/note/sdpa-priority-checkpoint-mismatch.md.
"""

import collections
import contextlib
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from utils import fp8_training
from utils.common import TensorCache, on_this_rank, warn_ignored

CHOICES = ('sdpa', 'flash3', 'flash4')
LABELS = {'flash3': 'FlashAttention-3', 'flash4': 'FlashAttention-4'}
PACKAGES = {
    'flash3': "the flash_attn_3 package (flash_attn_interface), built from flash-attention's hopper/ directory",
    'flash4': 'the flash-attn-4 package (flash_attn.cute): pip install flash-attn-4',
}
# A float mask entry at or below this counts as "masked out": exp() of it is 0 next to any real
# attention score, so dropping the key gives the same result.
MASKED_BELOW = -1e4

_backend = 'sdpa'
# The GPU's compute capability major, which decides FA4's head_dim range.
_arch = 9
_module = None
_original_sdpa = None
_counts = collections.Counter()
_reported_reasons = set()
_mask_cache = TensorCache()
# Inside bypass(): the replacement hands every call to PyTorch SDPA, uncounted.
_bypass = 0
_bypass_packed = False
# False in runs that never run the model (--cache_only, --cache_status, --metadata_only): nothing
# then checks that a FlashAttention kernel can run here.
_model_runs = True
# settle_sdpa_priority's result once it has run in this process: (before, chosen, final) orders.
_settled = None

FLASH_CALL = 'flash'
FLASH_PADDED = 'flash with key padding'

# [model] packed_attention: None (off), 'varlen' (_pytorch_flash_varlen, 'split' for the calls it cannot take) or
# 'split'. Set by configure(); in effect from install() on.
_packed = None
_varlen_attn = None
_packed_counts = collections.Counter()
MASK_DROPPED = 'mask that hides nothing dropped'
PACKED_VARLEN = 'packed for PyTorch\'s flash kernel'
PACKED_SPLIT = 'one SDPA call per length'


def attention_setting(config):
    """The checked `[model] attention` value; refuses combinations FlashAttention cannot run with."""
    model = config['model']
    value = model.get('attention', 'sdpa')
    if not isinstance(value, str) or value not in CHOICES:
        raise ValueError(f"[model] attention must be one of {', '.join(repr(c) for c in CHOICES)}, got {value!r}")
    if value != 'sdpa':
        if config.get('compile', False):
            raise ValueError(f"[model] attention = {value!r} cannot be combined with compile = true: torch.compile "
                             "would trace through the attention replacement and its mask checks; turn one off")
        if model['type'] == 'cosmos':
            raise ValueError(f"[model] attention = {value!r} does not apply to cosmos: Cosmos runs its attention "
                             "through Transformer Engine, not PyTorch SDPA or flash-attn")
    sdpa_prefer_cudnn_setting(config)
    packed_attention_setting(config)
    return value


def sdpa_prefer_cudnn_setting(config):
    """The checked `[model] sdpa_prefer_cudnn` value (default False): whether PyTorch SDPA keeps
    the kernel order PyTorch picks for this GPU (cuDNN attention first on Hopper / Blackwell with a
    recent cuDNN) or its default order (flash, efficient, math, cuDNN)."""
    value = config['model'].get('sdpa_prefer_cudnn', False)
    if not isinstance(value, bool):
        raise ValueError(f'[model] sdpa_prefer_cudnn must be true or false, got {value!r}')
    return value


def packed_attention_setting(config):
    """The checked `[model] packed_attention` value: True (default), 'split' or False."""
    value = config['model'].get('packed_attention', True)
    if not (isinstance(value, bool) or value == 'split'):
        raise ValueError(f"[model] packed_attention must be true, 'split' or false, got {value!r}")
    return value


def packed_attention_ignored(config):
    """Why packed_attention does nothing in this run, or None."""
    if config.get('compile', False):
        return 'compile = true traces through the attention calls, which then keep their masks'
    return {'cosmos': 'Cosmos runs its attention through Transformer Engine, without a mask',
            'iris': "Iris's masks are not key padding",
            'beers': "Beers's masks are causal, with the pads of an image seeing each other"}.get(config['model']['type'])


def _backend_names(order):
    names = []
    for value in order:
        try:
            names.append(SDPBackend(value).name.lower())
        except ValueError:
            names.append(str(value))
    return ', '.join(names)


def settle_sdpa_priority(prefer_cudnn, device='cuda'):
    """Settles PyTorch SDPA's kernel order in this process before anything else calls SDPA;
    returns the orders (before, as PyTorch chose it, as left), or None where there is nothing to
    settle (no CUDA, or a PyTorch without priority orders). Runs once per process.

    PyTorch 2.9 and later set the order lazily: the first call that picks a kernel puts cuDNN
    attention first on Hopper / Blackwell with a recent cuDNN (unless an environment variable
    says otherwise; its name changed between releases). ComfyUI runs SDPA inside
    sdpa_kernel(..., set_priority=True), which reads the order on entry and writes it back on
    exit. If the first call of a process happens there, PyTorch's change lands inside the context
    and the exit undoes it: that one call runs cuDNN and every later call flash. Under activation
    checkpointing the first call is recomputed in the backward with the other kernel, whose saved
    tensors differ, and torch.utils.checkpoint stops the run (CheckpointError). With caches
    complete (a resumed run, --trust_cache) nothing calls SDPA before the first training step, so
    the first call is a model's own.

    One small SDPA call here, outside any context, makes PyTorch's one-time change happen now.
    prefer_cudnn False then restores the order from before it, the order every call after the
    first ran with until now when that first call ran inside ComfyUI's context (a process whose
    first call ran outside any context had cuDNN first from then on: it now runs flash first);
    True keeps PyTorch's. Either way the order is settled before the
    model runs, so a call and its recomputation pick the same kernel. Calls inside ComfyUI's
    context still use ComfyUI's own order.
    """
    global _settled
    if _settled is not None:
        return _settled
    get_order = getattr(torch._C, '_get_sdp_priority_order', None)
    set_order = getattr(torch._C, '_set_sdp_priority_order', None)
    if not torch.cuda.is_available() or get_order is None or set_order is None:
        return None
    before = list(get_order())
    # float16: every CUDA GPU takes it; PyTorch decides the order when it picks the kernel, before
    # it runs one.
    q = torch.zeros((1, 1, 8, 64), device=device, dtype=torch.float16)
    with torch.no_grad():
        (_original_sdpa or F.scaled_dot_product_attention)(q, q, q)
    chosen = list(get_order())
    if not prefer_cudnn and chosen != before:
        set_order(before)
    _settled = (before, chosen, list(get_order()))
    if _is_main():
        if chosen == before:
            print(f'[attention] PyTorch SDPA kernel order: {_backend_names(_settled[2])}')
        elif prefer_cudnn:
            print(f'[attention] PyTorch SDPA kernel order: {_backend_names(chosen)} (PyTorch\'s choice for this GPU, '
                  'kept by [model] sdpa_prefer_cudnn = true)')
        else:
            print(f'[attention] PyTorch SDPA kernel order: {_backend_names(_settled[2])}. PyTorch would put '
                  f'{_backend_names(chosen[:1])} first on this GPU; set [model] sdpa_prefer_cudnn = true for that')
    return _settled


def import_module(backend):
    """The FlashAttention module for a backend; ImportError when it is not installed."""
    if backend == 'flash3':
        try:
            import flash_attn_interface as module
        except ImportError:
            from flash_attn_3 import flash_attn_interface as module
        return module
    if backend == 'flash4':
        from flash_attn import cute as module
        if not hasattr(module, 'flash_attn_varlen_func'):
            raise ImportError('flash_attn.cute has no flash_attn_varlen_func')
        return module
    raise ValueError(f'no FlashAttention module for {backend!r}')


def installed(backend):
    try:
        import_module(backend)
    except ImportError:
        return False
    return True


def flash_module():
    """The active backend's module."""
    global _module
    if _module is None:
        _module = import_module(_backend)
    return _module


def label():
    return LABELS.get(_backend, 'PyTorch SDPA')


def configure(config):
    """Sets the backend for this process; checks the chosen FlashAttention imports and the GPU can
    train with it."""
    global _backend, _arch, _module
    value = attention_setting(config)
    _configure_packed(config)
    if value != 'sdpa':
        name = LABELS[value]
        try:
            module = import_module(value)
        except ImportError as error:
            raise RuntimeError(f"[model] attention = {value!r} needs {name}: {PACKAGES[value]}, which did not "
                               f"import: {error}") from error
        if not torch.cuda.is_available():
            raise RuntimeError(f"[model] attention = {value!r} needs a CUDA GPU")
        major, minor = torch.cuda.get_device_capability()
        gpu = torch.cuda.get_device_name()
        if value == 'flash3' and major not in (8, 9):
            raise RuntimeError(f"[model] attention = 'flash3': {gpu} (compute capability {major}.{minor}) has no "
                               "FlashAttention-3 kernels; FA3 runs on Hopper (9.0) and, when built with them, on "
                               "Ampere / Ada (8.x). Use attention = 'sdpa' (or 'flash4' on Blackwell)")
        if value == 'flash4' and major not in (9, 10, 11, 12):
            raise RuntimeError(f"[model] attention = 'flash4': {gpu} (compute capability {major}.{minor}) cannot "
                               "train with FlashAttention-4, whose backward runs on Hopper (9.x) and Blackwell "
                               "(10.x - 12.x). Use attention = 'sdpa'")
        if value == 'flash3' and major == 8 and _is_main():
            print(f"[attention] {gpu} is not a Hopper GPU: FlashAttention-3 runs its Ampere kernels here (if "
                  "the build has them), which are no faster than flash-attn 2")
        _arch, _module = major, module
    _backend = value
    return value


def _configure_packed(config):
    global _packed, _varlen_attn
    _packed = _varlen_attn = None
    value = packed_attention_setting(config)
    if not value:
        return
    ignored = packed_attention_ignored(config)
    if ignored is not None:
        if 'packed_attention' in config['model']:
            warn_ignored(f'[model] packed_attention is ignored: {ignored}')
        return
    _packed = 'split' if value == 'split' else 'varlen'


def _pytorch_flash_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale=None):
    """The FlashAttention-2 kernel PyTorch is built with, on packed (tokens, heads, head_dim) inputs.

    The operator below torch.nn.attention.varlen.varlen_attn, with the same signature and gradient from PyTorch 2.8 on.
    Not that function: it exists from 2.10 on, and on Hopper and Blackwell it runs cuDNN from 2.14 on, where 2.14 lets
    nobody choose. cuDNN builds and keeps a graph for every new number of tokens, which is every batch here, and
    before 2.16 its backward takes far too much memory when the lengths differ much.
    """
    return torch.ops.aten._flash_attention_forward(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                                                   0.0, False, False, scale=scale)[0]


def _find_varlen():
    """(_pytorch_flash_varlen, None) where it trains here, else (None, the reason): a small forward and backward on
    this GPU, compared with the same samples run one by one."""
    if not torch.cuda.is_available():
        return None, 'no CUDA GPU'
    try:
        error = _check_varlen(_pytorch_flash_varlen)
    except Exception as e:  # whatever is missing here, the other way always runs
        return None, f'PyTorch\'s flash kernel does not take packed inputs here: {type(e).__name__}: {(str(e).splitlines() or [""])[0][:120]}'
    if error is not None:
        return None, error
    return _pytorch_flash_varlen, None


# (dtype, query heads, key heads, head_dim, scale) _check_varlen runs.
_VARLEN_CHECKS = ((torch.bfloat16, 2, 2, 64, None), (torch.float16, 4, 2, 128, 0.1))


def _check_varlen(function, device='cuda'):
    """None when `function` gives the output and gradients of SDPA on each sample alone, else what differs."""
    lq, counts = 160, (137, 160, 1)
    lk = max(counts)
    keep = torch.arange(lk)[None] < torch.tensor(counts)[:, None]
    for dtype, heads, kv_heads, head_dim, scale in _VARLEN_CHECKS:
        generator = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(len(counts), h, n, head_dim, generator=generator).to(device, dtype)
                   for h, n in ((heads, lq), (kv_heads, lk), (kv_heads, lk)))
        info = _analyse_mask(keep[:, None, None].to(device), len(counts), heads, lq, lk)
        results = []
        with torch.enable_grad(), torch.autocast(torch.device(device).type, enabled=False):
            for run in (lambda *t: _packed_varlen(*t, info, scale, function),
                        lambda *t: _packed_split(*t, info, scale, heads != kv_heads)):
                leaves = [t.clone().requires_grad_() for t in (q, k, v)]
                out = run(*leaves)
                grads = torch.autograd.grad((out.float() * q.float()).sum(), leaves)
                results.append([t.float() for t in (out, *grads)])
        for name, a, b in zip(('output', 'query gradient', 'key gradient', 'value gradient'), *results):
            difference = ((a - b).norm() / b.norm()).item()
            if not difference < 0.02:
                return f'PyTorch\'s flash kernel on packed inputs is off by {difference:.1%} in the {name} on this GPU'
    return None


def packed_active():
    """Whether [model] packed_attention is in effect: a model may then run samples of several lengths in one call with
    a key-padding mask, instead of one call per length. Decided by the configuration alone, so every rank agrees."""
    return _original_sdpa is not None and _packed is not None


def packed_label():
    return {None: 'off', 'varlen': PACKED_VARLEN, 'split': PACKED_SPLIT}[_packed]


def skip_kernel_checks():
    """For runs that only cache or read the caches: they need no FlashAttention installed."""
    global _model_runs
    _model_runs = False


def kernel_checks():
    """Whether to check, when a model loads, that the attention kernel it was asked for runs here."""
    return _model_runs


def flash_enabled():
    """Whether FlashAttention runs: from install(), after caching, on. Before it (caching, and the
    --cache_only / --cache_status / --metadata_only runs) the models' own attention runs as with 'sdpa'.
    With 'sdpa', install() can still replace SDPA (for [fp8_training] attention): FlashAttention does not run."""
    return _original_sdpa is not None and _backend != 'sdpa'


def note_if_unused(model_name, used):
    """For models that picked FA3 by themselves when it was installed: say it no longer happens."""
    if _backend == 'sdpa' and installed('flash3') and _is_main():
        print(f"[attention] FlashAttention-3 is installed, but [model] attention = 'sdpa': {model_name} runs "
              f"{used}. Set attention = 'flash3' to train with FlashAttention-3")


def install():
    """Routes torch.nn.functional.scaled_dot_product_attention through FlashAttention and, with
    [fp8_training] attention on, through Transformer Engine's fp8 attention; with [model] packed_attention, takes the
    masks off the calls where they only hide padding."""
    global _original_sdpa, _packed, _varlen_attn
    fp8 = fp8_training.attention_enabled()
    if (_backend == 'sdpa' and not fp8 and _packed is None) or _original_sdpa is not None:
        return
    if _backend != 'sdpa':
        flash_module()
    if _packed == 'varlen' and _varlen_attn is None:
        # Here and not in configure(): it calls SDPA, whose kernel order settle_sdpa_priority settles in between.
        _varlen_attn, reason = _find_varlen()
        if _varlen_attn is None:
            _packed = 'split'
            # On whichever rank it happens: that one is then slower than the others, which wait for it.
            print(f'[attention] packed_attention: {PACKED_SPLIT} is used{on_this_rank()}: {reason}')
    _original_sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = scaled_dot_product_attention
    if _is_main():
        if _backend != 'sdpa':
            line = (f'[attention] {label()} replaces PyTorch SDPA from here on; calls it cannot take run SDPA and '
                    'are counted')
            if _backend == 'flash4':
                line += ' (FA4 compiles its kernels the first time each configuration runs: the first steps are slow)'
            print(line)
        if fp8:
            print('[attention] Transformer Engine fp8 attention is offered every attention call from here on')
        if _packed is not None:
            print(f'[attention] packed_attention: masks that only hide padding are replaced by the kept keys '
                  f'({label() + ", else " if _backend != "sdpa" else ""}{packed_label()})')
        _note_comfy_attention()


def _note_comfy_attention():
    # ComfyUI picks its attention when it is imported; with xformers, SageAttention or flash-attn
    # chosen there, the ComfyUI-based models never call PyTorch SDPA and the replacement misses them.
    comfy_attention = sys.modules.get('comfy.ldm.modules.attention')
    name = getattr(getattr(comfy_attention, 'optimized_attention', None), '__name__', '')
    if name in ('attention_xformers', 'attention_sage', 'attention_flash'):
        what = label() if _backend != 'sdpa' or _packed is None else 'packed_attention'
        print(f'[attention] WARNING: ComfyUI runs its models\' attention with {name}, not PyTorch SDPA, so '
              f'{what} does not reach the models built on ComfyUI. Uninstall xformers / sageattention'
              + (', or train them with attention = \'sdpa\'' if _backend != 'sdpa' else ''))


def uninstall():
    global _original_sdpa
    if _original_sdpa is not None:
        F.scaled_dot_product_attention = _original_sdpa
        _original_sdpa = None
    _mask_cache.clear()


@contextlib.contextmanager
def bypass(packed=False):
    """PyTorch SDPA for every call made inside, as if nothing were replaced (for --nan_check's
    replays with each SDPA kernel). The models' direct FlashAttention calls are not affected.
    packed: with packed_attention in effect, still without the masks that only hide padding."""
    global _bypass, _bypass_packed
    before = _bypass_packed
    _bypass, _bypass_packed = _bypass + 1, packed
    try:
        yield
    finally:
        _bypass, _bypass_packed = _bypass - 1, before


def counts():
    return dict(_counts)


def packed_counts():
    return dict(_packed_counts)


def reset_counts():
    _counts.clear()
    _packed_counts.clear()
    _reported_reasons.clear()


def _is_main():
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def _all_ranks(counter):
    if not torch.distributed.is_initialized():
        return collections.Counter(counter)
    gathered = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, dict(counter))
    totals = collections.Counter()
    for c in gathered:
        totals.update(c)
    return totals


def report():
    """Prints how many attention calls ran FlashAttention and SDPA (and why), and what became of the masks of the SDPA
    calls, all ranks together."""
    if _original_sdpa is None:
        return
    if _packed is not None:
        totals = _all_ranks(_packed_counts)
        if totals and _is_main():
            print('[attention] so far, all ranks: PyTorch SDPA calls that came with a mask: '
                  + ', '.join(f'{n} {what}' for what, n in totals.most_common()))
    if _backend == 'sdpa':
        return
    totals = _all_ranks(_counts)
    if not _is_main():
        return
    padded = totals.pop(FLASH_PADDED, 0)
    flash = totals.pop(FLASH_CALL, 0) + padded
    line = f'[attention] so far, all ranks: {label()} ran {flash} calls'
    if padded:
        line += f' ({padded} with key padding)'
    sdpa = sum(totals.values())
    if sdpa:
        reasons = ', '.join(f'{n} {reason}' for reason, n in totals.most_common())
        line += f'; PyTorch SDPA ran {sdpa}: {reasons}'
    else:
        line += '; PyTorch SDPA ran none'
    print(line)


def device_ok(t):
    return t.is_cuda


def head_dim_supported(d):
    """Whether the active FlashAttention trains with this head_dim (queries, keys and values alike)."""
    if d % 8 or d < 8:
        return False
    if _backend == 'flash4' and _arch in (10, 11):
        return d <= 128 or d == 256
    if _backend == 'flash4' and _arch == 12:
        return d <= 128
    return d <= 256


def _deterministic():
    return torch.are_deterministic_algorithms_enabled()


def _autocast_dtype(device_type):
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return None


def _half(*tensors):
    """The tensors in the dtype SDPA would run them in: autocast's, else their own."""
    dtype = _autocast_dtype(tensors[0].device.type)
    if dtype is None:
        return tensors
    return tuple(t.to(dtype) if t.is_floating_point() else t for t in tensors)


def _unwrap(out):
    # FA4 returns (out, lse); FA3 the output alone, or (out, softmax_lse) in older builds.
    return out[0] if isinstance(out, tuple) else out


def _check_half(q, k, v, where):
    for t in (q, k, v):
        if t.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f'{where}: {label()} takes float16 / bfloat16 inputs, got {t.dtype}')


def _window(window_size):
    # FA3 writes "no limit" as -1, FA4 as None.
    if _backend == 'flash4':
        return tuple(None if w is None or w < 0 else w for w in window_size)
    return tuple(-1 if w is None else w for w in window_size)


def _dense(q, k, v, softmax_scale, causal, window_size, deterministic):
    return _unwrap(flash_module().flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal,
                                                  window_size=_window(window_size), deterministic=deterministic))


def _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal, window_size,
            deterministic):
    return _unwrap(flash_module().flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, max_seqlen_q=int(max_seqlen_q),
        max_seqlen_k=int(max_seqlen_k), softmax_scale=softmax_scale, causal=causal,
        window_size=_window(window_size), deterministic=deterministic))


def _check_deterministic(deterministic, where, head_dim=None):
    """The deterministic flag to pass: the global setting unless given; refused where FA4 has no
    deterministic backward (the SDPA replacement runs SDPA there instead)."""
    if deterministic is None:
        deterministic = _deterministic()
    if deterministic and _backend == 'flash3' and head_dim == 256:
        raise RuntimeError(f'{where}: FlashAttention-3 has no deterministic backward for head_dim 256; turn deterministic '
                           "algorithms off, or use [model] attention = 'sdpa'")
    if deterministic and _backend == 'flash4' and _arch == 12:
        raise RuntimeError(f'{where}: FlashAttention-4 has no deterministic backward on this GPU (compute capability '
                           "12.x); turn deterministic algorithms off, or use [model] attention = 'sdpa'")
    return deterministic


def flash_dense(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=None):
    """FlashAttention on (B, L, H, D) tensors; returns (B, Lq, H, D)."""
    q, k, v = _half(q, k, v)
    _check_half(q, k, v, 'flash_dense')
    deterministic = _check_deterministic(deterministic, 'flash_dense', q.shape[-1])
    return _dense(q, k, v, softmax_scale, causal, window_size, deterministic)


def flash_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                 softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=None):
    """FlashAttention on packed (total, H, D) tensors, with flash-attn 2's flash_attn_varlen_func arguments."""
    if dropout_p:
        raise ValueError(f'{label()} has no attention dropout (dropout_p={dropout_p})')
    q, k, v = _half(q, k, v)
    _check_half(q, k, v, 'flash_varlen')
    deterministic = _check_deterministic(deterministic, 'flash_varlen', q.shape[-1])
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal,
                   window_size, deterministic)


def fp8_dense(q, k, v, softmax_scale, causal, fallback):
    """(B, L, H, D) attention through Transformer Engine fp8 where [fp8_training] attention is on
    and the call fits; fallback() otherwise."""
    if _bypass or not fp8_training.attention_enabled():
        return fallback()
    return fp8_training.dense(q, k, v, softmax_scale, causal, fallback)


def fp8_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal, fallback,
               post=None, observe=None):
    """Packed (total, H, D) attention through Transformer Engine fp8 where [fp8_training] attention
    is on and the call fits; fallback() otherwise. post() turns the packed fp8 output into what
    fallback() returns; observe is the (q, k, v) fallback() computes from, when not these."""
    if _bypass or not fp8_training.attention_enabled():
        return fallback()
    return fp8_training.varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale,
                               causal, fallback, post=post, observe=observe)


def _unpadded(keep):
    """(rows of the real tokens in the flattened batch, None for all of them; the offsets of the samples; the longest one).
    Without the samples that are all padding: some FlashAttention-3 kernels hang on a query of no tokens."""
    lengths = keep.sum(1).tolist()
    cu = torch.tensor([0, *(n for n in lengths if n)], device=keep.device).cumsum(0, dtype=torch.int32)
    index = None if min(lengths, default=0) == keep.shape[1] else keep.flatten().nonzero().flatten()
    return index, cu, max(lengths, default=0)


def unpadded(keep):
    """_unpadded, once per mask."""
    return _remembered(keep, 'unpadded', lambda: _unpadded(keep.bool()))


def pack_self_attention(q, k, v, mask, length, *_):
    """What _upad_input of Lumina 2 and OmniGen2 returns for the self-attention of (B, S, H, D) with a mask (B, S). Theirs
    waits for the GPU twice in every block; here once per mask, and a batch without padding is not gathered at all."""
    assert length == k.shape[1] == mask.shape[1]
    index, cu, longest = unpadded(mask)
    if not longest:   # the reference images of a batch without any
        cu = cu.new_zeros(len(mask) + 1)
    packed = [t.flatten(0, 1) if index is None else t.flatten(0, 1)[index] for t in (q, k, v)]
    return *packed, index, (cu, cu), (longest, longest)


def pad_packed(out, index, batch, length):
    """flash-attn's pad_input, for the index of pack_self_attention."""
    if index is not None:
        out = out.new_zeros((batch * length, *out.shape[1:])).index_copy(0, index, out)
    return out.view(batch, length, *out.shape[1:])


def flash_unpadded(q, k, v, keep, softmax_scale=None, causal=False, deterministic=None, fallback=None):
    """Self-attention on (B, S, H, D) where `keep` (B, S) marks the real tokens of both queries and
    keys, as flash-attn 2's unpad_input / pad_input do it: padded output rows are zero. With fp8
    attention on, fallback() (or FlashAttention when it is enabled) runs the calls fp8 does not take."""
    b, s = keep.shape
    index, cu, longest = unpadded(keep)
    if not longest:
        return v * 0
    packed = [t.flatten(0, 1) if index is None else t.flatten(0, 1)[index] for t in (q, k, v)]

    def unpack(out):
        return pad_packed(out, index, b, s)

    def flash():
        return unpack(flash_varlen(*packed, cu, cu, longest, longest, softmax_scale=softmax_scale, causal=causal,
                                   deterministic=deterministic))

    if fallback is None or flash_enabled():
        return fp8_varlen(*packed, cu, cu, longest, longest, softmax_scale, causal, flash, post=unpack)
    # fallback() computes from q, k, v themselves.
    return fp8_varlen(*packed, cu, cu, longest, longest, softmax_scale, causal, fallback, post=unpack,
                      observe=(q, k, v))


class _KeyPadding:
    """What a mask means to FlashAttention: no mask at all, or the keys each batch item keeps."""

    def __init__(self, batch=None, key=None, cu_seqlens_k=None, max_seqlen_k=None, counts=None, prefix=False):
        self.batch, self.key = batch, key
        self.cu_seqlens_k, self.max_seqlen_k = cu_seqlens_k, max_seqlen_k
        # keys kept per batch item, and whether they are the first ones in every item
        self.counts, self.prefix = counts, prefix

    @property
    def dense(self):
        return self.batch is None


def _analyse_mask(mask, b, h, lq, lk):
    """A _KeyPadding for a mask FlashAttention can run, else the reason it cannot (a str)."""
    if mask.requires_grad:
        return 'a mask that needs a gradient'
    if mask.dim() > 4:
        return 'a mask with more than 4 dimensions'
    m = mask.reshape((1,) * (4 - mask.dim()) + tuple(mask.shape))
    for size, full in zip(m.shape, (b, h, lq, lk)):
        if size not in (1, full):
            return 'a mask that does not broadcast to the attention'
    if m.dtype == torch.bool:
        keep = m
    elif m.is_floating_point():
        keep = m == 0
        if not bool((keep | (m <= MASKED_BELOW)).all()):
            return 'a float mask with bias values'
    else:
        return f'a {m.dtype} mask'
    row = keep[:, :1, :1, :]
    if (keep.shape[1] > 1 or keep.shape[2] > 1) and not bool((keep == row).all()):
        return 'a mask that is not key padding'
    keep = row.reshape(row.shape[0], row.shape[3]).expand(b, lk)
    lengths = keep.sum(1, dtype=torch.int32)
    prefix = (keep[:, 1:] <= keep[:, :-1]).all().int()
    *counts, prefix = torch.cat([lengths, prefix[None]]).tolist()
    if min(counts) == 0:
        return 'a mask that hides every key of a batch item'
    if min(counts) == lk:
        return _KeyPadding()
    index = keep.flatten().nonzero().flatten()
    cu = F.pad(torch.cumsum(lengths, 0, dtype=torch.int32), (1, 0))
    return _KeyPadding(index // lk, index % lk, cu, max(counts), tuple(counts), bool(prefix))


def _remembered(mask, key, build):
    """build(), kept for the life of the mask, so that the layers of a forward that share it (and their recomputation in
    backward) wait for the GPU once."""
    if mask.is_inference() or torch.is_inference_mode_enabled():
        # Inference tensors keep no version counter, and what is built in inference mode cannot be saved for backward.
        return build()
    return _mask_cache.get(mask, key, build)


def _mask_info(mask, b, h, lq, lk):
    """_analyse_mask, once per mask."""
    return _remembered(mask, (b, h, lq, lk), lambda: _analyse_mask(mask, b, h, lq, lk))


def _note(reason, q):
    _counts[reason] += 1
    if reason not in _reported_reasons:
        _reported_reasons.add(reason)
        if _is_main():
            print(f'[attention] PyTorch SDPA runs a call {label()} cannot take: {reason} '
                  f'(q {tuple(q.shape)}, {q.dtype}); further ones are counted')


def _flash_reason(q, k, v, dropout_p, is_causal, enable_gqa, extra):
    """Why FlashAttention cannot run this call, or None."""
    if extra:
        return f'unknown arguments {sorted(extra)}'
    if any(type(t) is not torch.Tensor for t in (q, k, v)):
        return 'tensor subclasses'
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return 'inputs that are not 4-D'
    if not all(device_ok(t) for t in (q, k, v)) or not (q.device == k.device == v.device):
        return 'inputs not on one GPU'
    if dropout_p:
        return 'attention dropout'
    b, hq, lq, d = q.shape
    if k.shape[0] != b or v.shape[0] != b or k.shape[2] != v.shape[2] or k.shape[1] != v.shape[1]:
        return 'shapes that do not match'
    if k.shape[3] != d or v.shape[3] != d:
        return 'different query and value head sizes'
    if not head_dim_supported(d):
        return f'head_dim {d}'
    hk = k.shape[1]
    if hk != hq and not (enable_gqa and hq % hk == 0):
        return 'different numbers of query and key heads'
    if 0 in (b, lq, k.shape[2]):
        return 'empty inputs'
    if is_causal and lq != k.shape[2]:
        return 'is_causal with different query and key lengths'
    if _backend == 'flash4' and _arch == 12 and _deterministic():
        return 'deterministic mode (FA4 has no deterministic backward on this GPU)'
    if _backend == 'flash3' and d == 256 and _deterministic():
        return 'deterministic mode (FA3 has no deterministic backward for head_dim 256)'
    return None


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                                 enable_gqa=False, **extra):
    """torch.nn.functional.scaled_dot_product_attention, run by Transformer Engine fp8 (with
    [fp8_training] attention on) or FlashAttention where it can; with packed_attention, by PyTorch without the masks that
    only hide padding."""
    if _bypass:
        run = _sdpa if _bypass_packed else _plain_sdpa
        return run(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra)

    def run():
        return _flash_or_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra)

    if fp8_training.attention_enabled():
        return fp8_training.sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra, run,
                                 _mask_info)
    return run()


def _plain_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, extra=None):
    kwargs = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **(extra or {}))
    if enable_gqa:
        kwargs['enable_gqa'] = enable_gqa
    return (_original_sdpa or F.scaled_dot_product_attention)(query, key, value, **kwargs)


def _sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra):
    """PyTorch SDPA; with packed_attention a mask that only hides padding is replaced by the keys it keeps."""
    if _packed is None or attn_mask is None:
        return _plain_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra)
    info = _packed_info(query, key, value, attn_mask, is_causal, extra)
    if isinstance(info, str):
        _packed_counts[f'as they are: {info}'] += 1
    elif info.dense:
        _packed_counts[MASK_DROPPED] += 1
        attn_mask = None
    elif dropout_p:
        _packed_counts['as they are: attention dropout'] += 1
    else:
        if _packed == 'varlen' and _varlen_takes(query, key, value, scale):
            _packed_counts[PACKED_VARLEN] += 1
            return _packed_varlen(query, key, value, info, scale, _varlen_attn)
        _packed_counts[PACKED_SPLIT] += 1
        return _packed_split(query, key, value, info, scale, enable_gqa)
    return _plain_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra)


def _packed_info(q, k, v, mask, is_causal, extra):
    if extra:
        return f'unknown arguments {sorted(extra)}'
    if any(type(t) is not torch.Tensor for t in (q, k, v, mask)):
        return 'tensor subclasses'
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return 'inputs that are not 4-D'
    if is_causal:
        return 'is_causal with a mask'
    if k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0] or k.shape[2] != v.shape[2]:
        return 'shapes that do not match'
    if 0 in (q.shape[0], q.shape[2], k.shape[2]):
        return 'empty inputs'
    return _mask_info(mask, q.shape[0], q.shape[1], q.shape[2], k.shape[2])


def _varlen_takes(q, k, v, scale):
    dtype = _autocast_dtype(q.device.type)
    head_dim = q.shape[3]
    return (all(device_ok(t) for t in (q, k, v)) and q.device == k.device == v.device
            and all((dtype or t.dtype) in (torch.float16, torch.bfloat16) for t in (q, k, v))
            and (dtype is not None or q.dtype == k.dtype == v.dtype)
            and q.shape[1] % k.shape[1] == 0 and k.shape[1] == v.shape[1]
            # PyTorch does not train head dims in (192, 224] with this kernel on some GPUs (check_flash_attention_head_dim_size)
            and head_dim == k.shape[3] == v.shape[3] and head_dim % 8 == 0 and (head_dim <= 192 or 224 < head_dim <= 256)
            and (scale is None or scale > 0))


def _packed_queries(q):
    """(batch, tokens, heads, head_dim) queries as (batch * tokens, heads, head_dim), for a call whose keys and values are copies.

    The queries are kept for the backward. Where one Linear makes q, k and v they are a view of its output, and would keep all
    three alive beside the copies: a copy of the queries lets go of them."""
    packed = q.reshape(q.shape[0] * q.shape[1], *q.shape[2:])
    if torch.is_grad_enabled() and packed.requires_grad and packed.untyped_storage().nbytes() > 1.5 * packed.nbytes:
        packed = packed.clone(memory_format=torch.contiguous_format)
    return packed


def _packed_varlen(q, k, v, info, scale, function):
    """SDPA under a key-padding mask as one variable-length call: every query row, the kept keys only."""
    q, k, v = (t.transpose(1, 2) for t in _half(q, k, v))
    b, lq = q.shape[:2]
    cu_q = torch.arange(0, (b + 1) * lq, lq, dtype=torch.int32, device=q.device)
    out = function(_packed_queries(q), k[info.batch, info.key], v[info.batch, info.key], cu_q,
                   info.cu_seqlens_k, lq, info.max_seqlen_k, scale=scale)
    return out.view(b, lq, *out.shape[1:]).transpose(1, 2)


def _packed_split(q, k, v, info, scale, enable_gqa):
    """SDPA under a key-padding mask as one call without a mask per number of kept keys."""
    groups = {}
    for i, n in enumerate(info.counts):
        groups.setdefault(n, []).append(i)
    starts = [0]
    for n in info.counts:
        starts.append(starts[-1] + n)
    outputs, order = [], []
    for n, items in groups.items():
        rows = slice(None) if len(items) == q.shape[0] else (
            slice(items[0], items[0] + 1) if len(items) == 1 else torch.tensor(items, device=q.device))
        if info.prefix:
            keys, values = k[rows][:, :, :n], v[rows][:, :, :n]
        else:
            picked = torch.cat([info.key[starts[i]:starts[i] + n] for i in items]).view(len(items), n)
            batch = torch.tensor(items, device=q.device)[:, None]
            keys, values = (t.transpose(1, 2)[batch, picked].transpose(1, 2) for t in (k, v))
        outputs.append(_plain_sdpa(q[rows], keys, values, scale=scale, enable_gqa=enable_gqa))
        order += items
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    if order != sorted(order):
        out = out[torch.tensor([order.index(i) for i in range(len(order))], device=out.device)]
    return out


def _flash_or_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra):
    if _backend == 'sdpa':
        return _sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra)
    reason = _flash_reason(query, key, value, dropout_p, is_causal, enable_gqa, extra)
    if reason is None and attn_mask is not None and is_causal:
        reason = 'is_causal with a mask'
    q, k, v = (query, key, value) if reason else _half(query, key, value)
    if reason is None and not (q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)):
        reason = f'{q.dtype} inputs' if q.dtype == k.dtype == v.dtype else 'inputs of different dtypes'
    info = None
    if reason is None and attn_mask is not None:
        b, h, lq, d = q.shape
        info = _mask_info(attn_mask, b, h, lq, k.shape[2])
        if isinstance(info, str):
            reason = info
    if reason:
        _note(reason, query)
        return _sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra)

    deterministic = _deterministic()
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if info is None or info.dense:
        _counts[FLASH_CALL] += 1
        return _dense(qt, kt, vt, scale, is_causal, (-1, -1), deterministic).transpose(1, 2)

    _counts[FLASH_PADDED] += 1
    b, lq = qt.shape[:2]
    cu_q = torch.arange(0, (b + 1) * lq, lq, dtype=torch.int32, device=q.device)
    out = _varlen(_packed_queries(qt), kt[info.batch, info.key], vt[info.batch, info.key], cu_q,
                  info.cu_seqlens_k, lq, info.max_seqlen_k, scale, False, (-1, -1), deterministic)
    return out.view(b, lq, *out.shape[1:]).transpose(1, 2)
