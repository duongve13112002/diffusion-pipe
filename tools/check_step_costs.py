"""Do the calls around a training step give on this GPU what the slower ones they replaced gave, and what do they save?

    python tools/check_step_costs.py

One GPU, under a minute, no download. It checks:

  * adamw8bit without the wait for the GPU after every parameter: the weights and the state must be bitsandbytes' own;
  * the gradient norm and the clipping for all parameters at once: the clipped gradients must be those of one call each;
  * log_step_timing: the phases must add up to the time of the step, and recording must cost next to nothing;
  * ComfyUI's loader around an encoder that is loaded already: no emptied cache while there is memory to spare.

`overlap_comm` of [zero] is checked by tools/zero_smoke_test.py --overlap, on two GPUs or more. With --cpu the parts that need no
GPU run on the CPU, which only shows that the script works. Exit status 0 when every check passed.
"""

import argparse
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import utils  # noqa: E402,F401  (before ComfyUI's package of the same name can be found)
sys.path.insert(0, os.path.join(ROOT, 'submodules', 'ComfyUI'))

import torch  # noqa: E402

FAILED = []


def check(ok, message):
    print(f'  {"ok" if ok else "FAILED"}: {message}')
    if not ok:
        FAILED.append(message)


def wait():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def milliseconds(function, times=20):
    function()
    wait()
    started = time.perf_counter()
    for _ in range(times):
        function()
    wait()
    return (time.perf_counter() - started) * 1e3 / times


def parameters(device, count, dtype=torch.float32):
    size = (64, 30 if device.type == 'cpu' else 3000)
    g = torch.Generator().manual_seed(0)
    made = [torch.nn.Parameter(torch.randn(size, generator=g).to(device, dtype)) for _ in range(count)]
    for p in made:
        p.grad = torch.randn(size, generator=g).to(device, dtype)
    return made


def check_adamw8bit(device):
    import bitsandbytes
    from optimizers.adamw_8bit import AdamW8bit
    print('adamw8bit, 400 parameters')
    ends, times = [], []
    for kind in (bitsandbytes.optim.AdamW8bit, AdamW8bit):
        params = parameters(device, 400)
        optimizer = kind(params, lr=1e-3)

        def step():
            # The gradients are still being computed when the step is given to the GPU, as in training.
            for p in params:
                p.grad = torch.tanh(p.detach() @ (p.detach().T @ p.grad) * 1e-3)
            optimizer.step()
        times.append(milliseconds(step))
        ends.append([p.detach() for p in params] + [optimizer.state[p][name] for p in params for name in ('state1', 'state2')])
    check(all(torch.equal(a, b) for a, b in zip(*ends)), 'weights and 8-bit state are the same bits after 21 steps')
    print(f'  {times[0]:.2f} ms per step with the wait, {times[1]:.2f} without')
    return [('adamw8bit', *times)]


def check_clipping(device):
    from utils import patches
    times = []
    for dtype in (torch.float32, torch.bfloat16):
        print(f'gradient norm and clipping, 800 {dtype} gradients')
        params = parameters(device, 800, dtype)
        before = [p.grad.clone() for p in params]

        def loop():
            norm = torch.stack([p.grad.float().norm(2) for p in params]).square().sum().sqrt()
            factor = torch.min(torch.ones(1, device=device), 1.0 / (norm + 1e-6))
            for p in params:
                p.grad.mul_(factor)
            return norm, factor

        def restore():
            for p, g in zip(params, before):
                p.grad.copy_(g)

        norm, _ = loop()
        restore()
        found = patches.clip_grad_norm_(params, 1.0)
        check(abs(found.item() / norm.item() - 1) < 1e-6, f'norm {found.item():.8g}, one call each {norm.item():.8g}')
        factor = torch.min(torch.ones(1, device=device), 1.0 / (found + 1e-6))
        check(all(torch.equal(p.grad, g.mul_(factor)) for p, g in zip(params, before)), 'the clipped gradients are the same bits')
        each, now = milliseconds(loop), milliseconds(lambda: patches.clip_grad_norm_(params, 1.0))
        print(f'  {each:.2f} ms with one call each, {now:.2f} now')
        times.append((f'clipping {dtype} gradients', each, now))
    return times


def check_timing(device):
    from utils import step_timing
    from utils.step_timing import phase
    print('log_step_timing')
    cpu = device.type == 'cpu'
    size = 128 if cpu else 2048
    weight = torch.randn(size, size, device=device, requires_grad=True)
    x = torch.randn(size, size, device=device)

    def step():
        for _ in range(4):
            with phase('forward'):
                h = x
                for _ in range(6):
                    with phase('text_encoder'):
                        h = torch.tanh(h @ weight / size ** 0.5)
                loss = h.square().mean()
            with phase('backward'):
                loss.backward()
        with phase('optimizer'), torch.no_grad():
            weight.sub_(weight.grad, alpha=1e-3)
            weight.grad = None
        loss.item()
        step_timing.step_done()

    steps = 30
    seconds = {}
    # Twice in turn: the clock of a GPU drifts.
    for every in (0, steps, 0, steps):
        step_timing.start(0)
        step()
        wait()
        step_timing.start(every)
        started = time.perf_counter()
        for number in range(1, steps):
            step()
            step_timing.report(number)
            if number == step_timing.FIRST_REPORT:
                counted_from = time.perf_counter()
        step()
        wait()
        ended = time.perf_counter()
        seconds.setdefault(every, []).append(ended - started)
        # The first report clears the sums at the tenth step.
        found = step_timing.report(steps)
    counted = steps - step_timing.FIRST_REPORT
    total = sum(value for name, value in found.items() if name != 'time/host_wait') * counted / 1e3
    whole = ended - counted_from
    check(abs(total / whole - 1) < 0.1, f'the phases of {counted} steps add up to {total:.3f} s, the clock says {whole:.3f} s')
    off, on = min(seconds[0]), min(seconds[steps])
    check(cpu or on < 1.03 * off, f'{on / steps * 1e3:.2f} ms per step while recording, {off / steps * 1e3:.2f} without')


def check_comfy_loader(device):
    import comfy.model_management as mm
    import comfy.model_patcher
    from utils.comfy_loader import fully_loaded, resident_models
    print('an encoder that is loaded already')
    model = torch.nn.Linear(4096, 4096)
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=device, offload_device=torch.device('cpu'))
    mm.load_models_gpu([patcher], force_full_load=True)
    check(fully_loaded(patcher), 'ComfyUI holds it on the GPU')
    counts = []
    empty = torch.cuda.empty_cache
    torch.cuda.empty_cache = lambda: (counts.append(1), empty())[1]

    def encode():
        # What a step leaves in the cache.
        blocks = [torch.empty(64 << 20, dtype=torch.uint8, device=device) for _ in range(max(1, int(mm.get_free_memory(device) * 0.4) >> 26))]
        del blocks
        mm.load_models_gpu([patcher], memory_required=1 << 28)
    try:
        before = milliseconds(encode), len(counts)
        counts.clear()
        with resident_models():
            now = milliseconds(encode), len(counts)
    finally:
        torch.cuda.empty_cache = empty
    print(f'  21 encodes: {before[0]:.2f} ms each and the cache emptied {before[1]} times; now {now[0]:.2f} ms and {now[1]} times')
    check(now[1] == 0 or mm.get_free_memory(device) < 4 << 30, 'the cache is left alone (with less than 4 GB free it need not be)')
    return [("ComfyUI's loader around an encode", before[0], now[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cpu', action='store_true', help='run what needs no GPU on the CPU')
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        parser.error('no GPU here (--cpu runs the parts that need none)')
    if args.cpu:
        import comfy.cli_args
        comfy.cli_args.args.cpu = True
    device = torch.device('cpu') if args.cpu else torch.device('cuda', torch.cuda.current_device())
    import deepspeed
    os.environ.setdefault('LOCAL_RANK', '0')
    with tempfile.TemporaryDirectory() as folder:
        # The gradient norm adds up over the ranks: here there is one.
        deepspeed.init_distributed('gloo' if args.cpu else 'nccl', auto_mpi_discovery=False, init_method=f'file://{folder}/init',
                                   rank=0, world_size=1, verbose=False)
        for run in [check_clipping, check_timing] if args.cpu else [check_adamw8bit, check_clipping, check_timing, check_comfy_loader]:
            run(device)
    print('OK' if not FAILED else 'FAILED:\n  ' + '\n  '.join(FAILED))
    sys.exit(bool(FAILED))


if __name__ == '__main__':
    main()
