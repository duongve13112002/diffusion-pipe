"""All-in-one check of [model] packed_attention on one GPU: run it, send back the report.

    python tools/check_packed_attention.py                 # everything, a few minutes
    python tools/check_packed_attention.py --quick         # smaller speed table
    python tools/check_packed_attention.py --out-dir /data/reports

Run from the diffusion-pipe checkout, in the environment you train with. It writes packed_attention_check_<host>_<time>.txt
(and a .json of the same results) as it goes; send the .txt back. No model weights are needed.

What it checks:
  1. environment: torch, CUDA, cuDNN, GPU, flash-attn packages;
  2. padded calls: output and q/k/v gradients of PyTorch's flash kernel on packed inputs, and of one SDPA call per length,
     against a float32 reference with the mask, as close as PyTorch's own bf16 SDPA with that mask is;
  3. models: tiny ones of each architecture that trains on padded batches, with packed_attention and without it, a training step
     and (MOSS-Image, whose batches are made differently) the inference kernels of the previews;
  4. the kernels PyTorch picks for a padded call: with its mask, and packed;
  5. speed and memory of forward and backward of transformer blocks on batches whose lengths change every step: one call
     per sample, PyTorch with the mask (its own pick of kernel, and cuDNN), both packed ways, FlashAttention-3/4 where
     installed, and a batch without padding.

[fp8_training] attention on padded batches is in tools/check_fp8_training.py.
"""

import argparse
import contextlib
import io
import logging
import os
import random
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
# Nothing here is downloaded, but importing bitsandbytes can ask the Hub for a kernel, which waits on a machine without internet.
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

import utils.common  # noqa: E402,F401  (claims the utils package before ComfyUI joins sys.path)
from tools import check_flash_attention as flash_check  # noqa: E402
from tools.check_flash_attention import REAL_SDPA, Report, environment, rel_error, run_sdpa, sdpa_reference  # noqa: E402
from utils import attention  # noqa: E402

WAYS = {'varlen': 'PyTorch flash, packed', 'split': 'one SDPA call per length'}
CUDNN = 'PyTorch with the mask, cuDNN'


@contextlib.contextmanager
def packed(way, backend='sdpa'):
    """packed_attention done one way, or off (None)."""
    problem = flash_check.use_backend(backend)
    if problem is not None:
        raise RuntimeError(problem)
    attention._packed, attention._varlen_attn = way, attention._pytorch_flash_varlen if way == 'varlen' else None
    with contextlib.redirect_stdout(io.StringIO()):  # its line about the way in use, once for each of the cases
        attention.install()
    attention.reset_counts()
    try:
        yield
    finally:
        attention.uninstall()
        attention._packed = attention._varlen_attn = None


def expect(way):
    return attention.PACKED_VARLEN if way == 'varlen' else attention.PACKED_SPLIT


def padded_calls():
    """(name, heads, key heads, query length, kept keys, head_dim, dtype, options)"""
    bf, fp = torch.bfloat16, torch.float16
    return [
        ('self-attention d64', 8, 8, 600, [600, 450, 300, 17], 64, bf, {}),
        ('self-attention d96', 8, 8, 600, [600, 450, 300, 17], 96, bf, {}),
        ('self-attention d128', 8, 8, 600, [600, 450, 300, 17], 128, bf, {}),
        ('1300 tokens, every length another', 16, 16, 1300, [1300, 1299, 1171, 1030, 1025, 1100, 1212, 1280], 128, bf, {}),
        ('GQA 24/8', 24, 8, 700, [700, 123, 512], 128, bf, {}),
        ('custom scale 0.05', 8, 8, 512, [512, 77], 128, bf, {'scale': 0.05}),
        ('cross-attention 1024 -> 512', 8, 8, 1024, [512, 77, 1], 128, bf, {'keys': 512}),
        ('one kept key', 8, 8, 128, [128, 1], 64, bf, {}),
        ('padding between the keys', 8, 8, 512, [512, 300], 128, bf, {'holes': True}),
        ('two lengths, four samples', 8, 8, 512, [512, 300, 512, 300], 128, bf, {}),
        ('float16', 8, 8, 600, [600, 450, 17], 128, fp, {}),
    ]


def kernels(report, device, ways):
    report.section('2. Padded calls against the float32 reference')
    for name, heads, kv_heads, lq, counts, d, dtype, options in padded_calls():
        lk, b = options.get('keys', lq), len(counts)
        generator = torch.Generator(device=device).manual_seed(1)
        q, k, v, grad = (torch.randn(b, h, n, d, device=device, generator=generator).to(dtype)
                         for h, n in ((heads, lq), (kv_heads, lk), (kv_heads, lk), (heads, lq)))
        keep = torch.arange(lk, device=device)[None] < torch.tensor(counts, device=device)[:, None]
        if options.get('holes'):
            keep = keep[:, torch.randperm(lk, device=device, generator=generator)]
        kwargs = {'attn_mask': keep[:, None, None], **({'scale': options['scale']} if 'scale' in options else {}),
                  **({'enable_gqa': True} if heads != kv_heads else {})}
        reference = sdpa_reference(q, k, v, grad=grad, **kwargs)
        theirs = [rel_error(a, r) for a, r in zip(run_sdpa(REAL_SDPA, q, k, v, grad, **kwargs), reference)]
        for way in ways:
            entry = {'case': name, 'way': WAYS[way], 'sdpa_errors': theirs}
            try:
                with packed(way):
                    mine = run_sdpa(F.scaled_dot_product_attention, q, k, v, grad, **kwargs)
                    route = attention.packed_counts()
                errors = [rel_error(a, r) for a, r in zip(mine, reference)]
                ok = set(route) == {expect(way)} and all(e <= 2 * t + 2e-3 for e, t in zip(errors, theirs))
                entry.update(errors=errors, route=dict(route), ok=ok)
                report.line(f'  [{"PASS" if ok else "FAIL"}] {name}, {WAYS[way]}: rel. error out/dq/dk/dv '
                            + '/'.join(f'{e:.1e}' for e in errors) + ' (PyTorch with the mask '
                            + '/'.join(f'{e:.1e}' for e in theirs) + ')' + ('' if ok else f'; ran as {dict(route)}'))
            except Exception as error:
                ok = False
                entry.update(error=repr(error), ok=ok)
                report.line(f'  [FAIL] {name}, {WAYS[way]}: {error!r}'[:400])
            report.record(entry, ok)


def moved(layers, device):
    for layer in layers:
        if isinstance(layer, torch.nn.Module):
            layer.to(device)
    return layers


@contextlib.contextmanager
def without_autocast():
    """Layers carry autocast decorators of their own: a float32 reference needs those off too."""
    enter = torch.autocast.__enter__

    def off(self):
        enabled, self._enabled = self._enabled, False
        try:
            return enter(self)
        finally:
            self._enabled = enabled
    torch.autocast.__enter__ = off
    try:
        yield
    finally:
        torch.autocast.__enter__ = enter


def model_step(layers, inputs, dtype, device, training=True):
    """(output, {parameter: gradient}) of a run of the layers; dtype None: in float32."""
    x = tuple(t.clone().to(device) for t in inputs)
    parameters = {f'{i}.{name}': p for i, layer in enumerate(layers) if isinstance(layer, torch.nn.Module)
                  for name, p in layer.named_parameters()}
    for p in parameters.values():
        p.requires_grad_(training)
        p.grad = None
    autocast = torch.autocast(device, dtype=dtype) if dtype is not None else without_autocast()
    with torch.enable_grad() if training else torch.inference_mode(), autocast:
        for layer in layers:
            x = layer(x)
        out = x[0] if isinstance(x, (tuple, list)) else x
    if training:
        out.float().square().mean().backward()
    return out.detach().float(), {name: p.grad.float() for name, p in parameters.items() if p.grad is not None}


def tiny_models():
    """name -> (layers, inputs, train). From the tests, which build them; needs pytest to import."""
    from test import conftest  # noqa: F401  (puts ComfyUI on sys.path)
    import comfy.ldm.modules.attention as comfy_attention
    import comfy.model_management
    from test import test_moss_packed, test_packed_models
    comfy.model_management.in_training = True
    for module in list(sys.modules.values()):  # what ComfyUI picks on a GPU (it runs another one on a CPU)
        for name in ('optimized_attention', 'optimized_attention_masked'):
            if getattr(module, name, None) is comfy_attention.attention_sub_quad:
                setattr(module, name, comfy_attention.attention_pytorch)
    for name, build in test_packed_models.CASES.items():
        def case(name=name, build=build):
            layers, inputs, _ = build(test_packed_models.LENGTHS.get(name, [9, 4, 6]))
            return layers, inputs
        yield name, case, True

    def moss(batch):
        pipe = test_moss_packed.trainable_pipeline(test_moss_packed.tiny_reference())
        return pipe.to_layers(), test_moss_packed.batch_of(batch)[2]
    # The batches of the tests that have something to pad.
    for batch in ('text only', 'same length, other sizes', 'other lengths, other sizes', 'one sample without any', 'more groups than kept tables'):
        yield f'moss_image, {batch}', lambda batch=batch: moss(batch), True
        yield f'moss_image, {batch}, inference kernels', lambda batch=batch: moss(batch), False


def models(report, device, ways):
    report.section('3. Tiny models, a batch of several lengths')
    report.line('  Importing ComfyUI and the models: thousands of small files, so the first time takes minutes on a network volume (NFS) ...')
    started = time.perf_counter()
    try:
        cases = list(tiny_models())
    except ImportError as error:
        report.line(f'  [FAIL] not run: {error} (the models are built by the tests: pip install pytest)')
        report.record({'error': repr(error)}, False)
        return
    report.line(f'  imported in {time.perf_counter() - started:.0f} s; {len(cases)} cases')
    import comfy.model_management
    layer_norm = F.layer_norm
    F.layer_norm = lambda x, *args, **kwargs: layer_norm(x.clone(), *args, **kwargs)  # HunyuanVideo-1.5 writes on its result
    try:
        for name, build, training in cases:
            comfy.model_management.in_training = training
            entry = {'model': name}
            try:
                layers, inputs = build()
                moved(layers, device)
                results = {}
                for way, dtype in ((None, None), (None, torch.bfloat16), *[(way, torch.bfloat16) for way in ways]):
                    with packed(way):
                        results[way, dtype] = model_step(layers, inputs, dtype, device, training)
                        calls = {key: n for key, n in attention.packed_counts().items() if key in map(expect, WAYS)}
                    if way is None:
                        continue
                    reference, theirs, mine = results[None, None], results[None, torch.bfloat16], results[way, torch.bfloat16]
                    assert reference[1].keys() == mine[1].keys()

                    def errors(found):
                        pick = [found[0], torch.cat([g.flatten() for g in found[1].values()])] if training else [found[0]]
                        want = [reference[0], torch.cat([g.flatten() for g in reference[1].values()])] if training else [reference[0]]
                        return [float((a - b).norm() / b.norm()) for a, b in zip(pick, want)]
                    a, b = errors(mine), errors(theirs)
                    # b of 0: the reference ran in bf16 as well.
                    ok = all(x <= 2 * y + 5e-3 for x, y in zip(a, b)) and set(calls) == {expect(way)} and min(b) > 0
                    entry = {'model': name, 'way': WAYS[way], 'errors': a, 'mask_errors': b, 'calls': calls, 'parameters': len(reference[1]), 'ok': ok}
                    report.line(f'  [{"PASS" if ok else "FAIL"}] {name}, {WAYS[way]}: rel. error output/gradients '
                                + '/'.join(f'{x:.1e}' for x in a) + ' (off: ' + '/'.join(f'{x:.1e}' for x in b)
                                + f'); {sum(calls.values())} calls packed' + ('' if set(calls) == {expect(way)} else f', as {calls}'))
                    report.record(entry, ok)
            except Exception as error:
                report.line(f'  [FAIL] {name}: {error!r}'[:400])
                report.record({**entry, 'error': traceback.format_exc()[-1500:]}, False)
    finally:
        F.layer_norm = layer_norm
        comfy.model_management.in_training = True


def picked(report, device, ways):
    report.section('4. The kernels PyTorch runs for a padded call (bf16, 2 x 1200 tokens, 1200 and 1100 kept)')
    from torch.profiler import ProfilerActivity, profile
    q = torch.randn(2, 16, 1200, 128, device=device, dtype=torch.bfloat16)
    mask = (torch.arange(1200, device=device)[None] < torch.tensor([1200, 1100], device=device)[:, None])[:, None, None]
    for name, way, call in (('with its mask', None, lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=mask)),
                            ('without a mask', None, lambda: F.scaled_dot_product_attention(q, q, q)),
                            *[(WAYS[way], way, lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=mask)) for way in ways]):
        with packed(way), profile(activities=[ProfilerActivity.CPU]) as found:
            call()
        kinds = sorted({event.key for event in found.key_averages()
                        if ('scaled_dot_product' in event.key or 'flash_attention' in event.key) and event.key != 'aten::scaled_dot_product_attention'})
        report.line(f'  {name}: {", ".join(kinds) or "the math kernel"}')
        report.record({'call': name, 'kernels': kinds})


class Block(torch.nn.Module):
    def __init__(self, dim, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.norm1, self.norm2 = torch.nn.RMSNorm(dim), torch.nn.RMSNorm(dim)
        self.qkv, self.out = torch.nn.Linear(dim, 3 * dim, bias=False), torch.nn.Linear(dim, dim, bias=False)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(dim, 4 * dim), torch.nn.GELU(), torch.nn.Linear(4 * dim, dim))

    def forward(self, x, mask=None):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, -1, self.head_dim).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, -1))
        return x + self.mlp(self.norm2(x))


def speed(report, device, ways, quick, tiny):
    report.section('5. Speed of forward + backward, lengths that change every step (bf16)')
    dim, head_dim, depth, batch = (64, 32, 2, 4) if tiny else (2048, 128, 4, 8)
    blocks = torch.nn.ModuleList([Block(dim, head_dim) for _ in range(depth)]).to(device, torch.bfloat16)
    modes = [('one call per sample', None, 'sdpa', 'grouped'), ('PyTorch with the mask', None, 'sdpa', 'mask')]
    if not tiny:
        modes.append((CUDNN, None, 'sdpa', 'mask'))
    modes += [(WAYS[way], way, 'sdpa', 'mask') for way in ways]
    for backend in flash_check.FLASH:
        if attention.installed(backend):
            problem = flash_check.use_backend(backend)
            if problem is None:
                modes.append((attention.LABELS[backend], 'split', backend, 'mask'))
            else:
                report.line(f'  without {attention.LABELS[backend]}: {problem}')
    flash_check.use_backend('sdpa')
    modes.append(('no padding: every caption the longest', None, 'sdpa', 'equal'))
    pictures = [16, 32] if tiny else [256, 1024] if quick else [256, 1024, 4096]
    warm, timed = (1, 2) if tiny else (3, 5) if quick else (4, 10)
    report.line(f'  {depth} blocks, width {dim}, heads of {head_dim}, batch {batch}, captions of 40-300 tokens; ms per step, peak GiB')
    for image in pictures:
        rows = []
        for name, way, backend, kind in modes:
            draw = random.Random(0)
            try:
                with packed(way, backend), sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if name == CUDNN else contextlib.nullcontext():
                    times = []
                    if device == 'cuda':
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    for step in range(warm + timed):
                        text = [draw.randint(40, 300) for _ in range(batch)]
                        longest = image + max(text)
                        x = torch.randn(batch, longest, dim, device=device, dtype=torch.bfloat16)
                        mask = torch.arange(longest, device=device)[None] < torch.tensor(text, device=device)[:, None] + image
                        if device == 'cuda':
                            torch.cuda.synchronize()
                        start = time.perf_counter()
                        if kind == 'grouped':
                            loss = 0
                            for i, n in enumerate(text):
                                h = x[i:i + 1, :image + n]
                                for block in blocks:
                                    h = block(h)
                                loss = loss + h[:, :image].float().square().mean() / batch
                        else:
                            h = x
                            for block in blocks:
                                h = block(h, None if kind == 'equal' else mask[:, None, None])
                            loss = h[:, :image].float().square().mean()
                        loss.backward()
                        if device == 'cuda':
                            torch.cuda.synchronize()
                        times.append(time.perf_counter() - start)
                        blocks.zero_grad(set_to_none=True)
                    ms = sorted(times[warm:])[timed // 2] * 1000
                    memory = torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else 0.0
                    rows.append((name, ms, memory, None))
            except Exception as error:
                rows.append((name, None, None, f'{type(error).__name__}: {str(error)[:200]}'))
        base = rows[0][1]
        report.line(f'  picture of {image} tokens')
        for name, ms, memory, problem in rows:
            entry = {'image_tokens': image, 'mode': name, 'ms': ms, 'peak_gib': memory, 'error': problem}
            report.record(entry, ms is not None or name == CUDNN)  # cuDNN takes no mask on some GPUs
            faster = f', {base / ms:.2f}x one call per sample' if ms and base else ''
            report.line(f'    {name}: ' + (f'{ms:.1f} ms, {memory:.2f} GiB{faster}' if ms else problem))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out-dir', default='.')
    parser.add_argument('--quick', action='store_true', help='fewer steps and pictures in the speed table')
    parser.add_argument('--cpu', action='store_true', help='tries the script itself without a GPU: tiny shapes, no flash kernel')
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        sys.exit('No CUDA GPU here. This check is for the machine you train on (--cpu only tries the script itself).')
    device = 'cpu' if args.cpu else 'cuda'
    flash_check.DEVICE = device
    os.makedirs(args.out_dir, exist_ok=True)
    logging.getLogger().setLevel(logging.ERROR)  # the tiny MOSS-Image is not one ComfyUI knows, and says so each time
    report = Report(args.out_dir, prefix='packed_attention_check')
    environment(report)
    # As train.py does: before the first attention call, and before the models read the dtype of their autocast.
    if utils.common.AUTOCAST_DTYPE is None:
        utils.common.AUTOCAST_DTYPE = torch.bfloat16
    orders = attention.settle_sdpa_priority(False)
    if orders is not None:
        report.line(f'  SDPA kernel order: {attention._backend_names(orders[-1])}')
    ways = ['varlen', 'split']
    found, reason = attention._find_varlen()
    if found is None:
        report.line(f'  the packed flash kernel is not used on this machine: {reason}')
        ways.remove('varlen')
        if not args.cpu:
            report.record({'varlen': reason}, False)
    for section in (lambda: kernels(report, device, ways), lambda: models(report, device, ways),
                    lambda: picked(report, device, ways), lambda: speed(report, device, ways, args.quick, args.cpu)):
        try:
            section()
        except Exception:
            report.line(traceback.format_exc())
            report.record({'error': traceback.format_exc()}, False)
    report.section('Result')
    report.line('everything passed' if not report.failures else f'{len(report.failures)} FAILED, listed above')
    report.line(f'report: {report.txt_path}')
    report.close()
    sys.exit(1 if report.failures else 0)


if __name__ == '__main__':
    main()
