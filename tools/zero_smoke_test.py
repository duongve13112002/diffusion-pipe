"""Does DeepSpeed ZeRO-2 / ZeRO-3 work on this machine? A few minutes, no model download, no dataset.

It trains a small stack of transformer-style blocks (random weights, random data) with the same engine the trainer uses
for `[zero] stage = 2` / `3` (utils/zero_engine.py), once per stage, and checks on every GPU of every node:

  * the losses of stage 2 and 3 follow those of plain data parallelism (stage 0) from the same start;
  * the trained weights, gathered from the shards, match the stage 0 ones;
  * a checkpoint saved at the middle of the run resumes to the same loss as the run that did not stop;
  * the peak memory of each stage next to stage 0, so you see what sharding buys;
  * with --overlap, stage 2 once more with `overlap_comm = true`: the weights against those of stage 2, and the time per step.

    deepspeed --num_gpus 2 tools/zero_smoke_test.py                   # LoRA-like: frozen bf16 base + float32 adapter
    deepspeed --num_gpus 2 tools/zero_smoke_test.py --full            # every weight trained (full fine-tune)
    deepspeed --num_gpus 2 tools/zero_smoke_test.py --checkpointing   # with activation checkpointing, as train.py runs
    deepspeed --num_gpus 8 tools/zero_smoke_test.py --width 4096 --layers 24 --stages 2 3
    deepspeed --num_gpus 2 tools/zero_smoke_test.py --full --width 4096 --layers 8 --stages 2 --overlap --steps 20
    deepspeed --hostfile hostfile tools/zero_smoke_test.py            # several nodes
    torchrun --nproc_per_node 2 tools/zero_smoke_test.py --cpu        # no GPU: gloo on the CPU

What it does not run: [fp8_training], the Saver and the EMA. For those, a few steps of train.py with a small model and
your own config are the check (the same `[zero]` table); `--checkpointing` and `--full` cover the paths around them.

Exit status 0 when every check passed. Nothing is written outside a temporary directory.
"""

import argparse
import faulthandler
import gc
import os
import shutil
import socket
import sys
import tempfile
import time
import traceback

import deepspeed
import torch
import torch.distributed as dist
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.zero_engine import ZERO_STAGES, create_engine, gathered, zero_optimization_config, DEFAULTS  # noqa: E402


class Block(nn.Module):
    def __init__(self, width, rank, adapter, dtype):
        super().__init__()
        # Normalised, so that the loss stays finite at any width and depth: a run that diverges tells nothing about ZeRO
        # (its stages differ by rounding, which a diverging run amplifies into a mismatch).
        self.norm = nn.LayerNorm(width, dtype=dtype)
        self.up = nn.Linear(width, width * 4, dtype=dtype)
        self.down = nn.Linear(width * 4, width, dtype=dtype)
        self.adapter = adapter
        if adapter:
            self.norm.requires_grad_(False)
            self.up.requires_grad_(False)
            self.down.requires_grad_(False)
            self.lora_a = nn.Parameter(torch.randn(rank, width) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(width, rank))
            self.lora_a.original_name = 'lora_a'

    def forward(self, x):
        n = self.norm(x)
        h = self.down(torch.nn.functional.gelu(self.up(n)))
        if self.adapter:
            h = h + ((n.float() @ self.lora_a.T) @ self.lora_b.T).to(h.dtype)
        return x + h


def build_layers(args, dtype):
    torch.manual_seed(1234)
    layers = [Block(args.width, args.rank, not args.full, dtype) for _ in range(args.layers)]
    if not args.full:
        # A zero lora_b would leave the first steps' gradients of lora_a at zero: start both small and random.
        for layer in layers:
            nn.init.normal_(layer.lora_b, std=0.02)
    return layers


def loss_fn(output, target):
    return torch.nn.functional.mse_loss(output.float(), target.float())


def micro_batch(args, dtype, device, step, micro, rank):
    g = torch.Generator().manual_seed(1_000_003 * step + 1009 * micro + rank)
    x = torch.randn(args.batch, args.width, generator=g)
    y = torch.randn(args.batch, args.width, generator=g)
    return (x.to(device, dtype), y.to(device, dtype))


def make_optimizer(params, lr):
    return torch.optim.AdamW(list(params), lr=lr, weight_decay=0.01)


def train(args, stage, dtype, device, resume_dir=None, save_dir=None, overlap=None):
    """Steps of one stage; returns the loss of each step, the final weights (on every rank) and the peak memory."""
    from functools import partial
    from utils.pipeline import ManualPipelineModule
    gigabyte = 1024 ** 3
    cuda = device.type == 'cuda'
    if cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # What an earlier stage left behind: the numbers below are what this stage adds to it.
        leftover = torch.cuda.memory_allocated()
    rank = dist.get_rank()
    # The module train.py builds, with the activation checkpointing options it hands to it.
    extra = {}
    if args.checkpointing:
        extra = {'activation_checkpoint_interval': 1, 'checkpointable_layers': ['Block'],
                 'activation_checkpoint_func': partial(torch.utils.checkpoint.checkpoint, use_reentrant=False),
                 'mark_first_stage_inputs': False}
    table = None
    if stage:
        # DeepSpeed keeps up to 1e9 parameters whole after their first use, which is more than this model has: ask for
        # two layers' worth so that stage 3 releases the rest, as it does for a model that does not fit.
        layer_mb = max(1.0, 2 * 8 * args.width ** 2 * 4 / 1024 ** 2)
        table = {**DEFAULTS, 'stage': stage, 'max_live_parameters_mb': layer_mb, 'max_reuse_distance_mb': layer_mb,
                 'overlap_comm': overlap}
    module = ManualPipelineModule(layers=build_layers(args, dtype), num_stages=1, loss_fn=loss_fn,
                                  partition_method='uniform', dynamic_shape=True, **extra)
    module.to(device)
    if cuda:
        progress(f'stage {stage}: the module is on the GPU, {(torch.cuda.memory_allocated() - leftover) / 1024 ** 2:.0f} MiB allocated')
    for name, p in module.named_parameters():
        p.original_name = name
    trainable = [p for p in module.parameters() if p.requires_grad]
    config = {'train_micro_batch_size_per_gpu': args.batch, 'gradient_accumulation_steps': args.gas, 'gradient_clipping': 1.0,
              'steps_per_print': 10 ** 9, 'zero_allow_untested_optimizer': True}
    if stage:
        config['zero_optimization'] = zero_optimization_config(table)
    lr = 1e-4 if args.full else 1e-3
    engine = create_engine(None, module, config, lambda params: make_optimizer(params, lr), trainable, table)
    if resume_dir is None:
        describe_memory(f'stage {stage} after the build', module, engine)
    if cuda:
        built = torch.cuda.memory_allocated() - leftover
        build_peak = torch.cuda.max_memory_allocated() - leftover
        torch.cuda.reset_peak_memory_stats()
        step_peak = 0
    progress(f'stage {stage}: engine built' + (' (resuming)' if resume_dir else '') +
             (f', {built / gigabyte:.2f} GB held, {build_peak / gigabyte:.2f} GB at the peak of building it' if cuda else ''))
    first = 0
    if resume_dir:
        path, state = engine.load_checkpoint(resume_dir, tag='smoke', load_module_strict=False)
        assert path is not None, f'stage {stage}: the checkpoint did not load'
        first = state['step']
    losses = []
    step_seconds = []
    for step in range(first, args.steps):
        iterator = iter([micro_batch(args, dtype, device, step, m, rank) for m in range(args.gas)])
        started = time.monotonic()
        losses.append(engine.train_batch(iterator).item())
        step_seconds.append(time.monotonic() - started)
        progress(f'stage {stage}: step {step + 1}/{args.steps} loss {losses[-1]:.4f} ({step_seconds[-1]:.2f} s)')
        if resume_dir is None and step == first:
            describe_memory(f'stage {stage} after the first step', module, engine)
        if cuda:
            step_peak = max(step_peak, torch.cuda.max_memory_allocated() - leftover)
            torch.cuda.reset_peak_memory_stats()
        if save_dir and step + 1 == args.steps // 2:
            engine.save_checkpoint(save_dir, tag='smoke', client_state={'step': step + 1}, exclude_frozen_parameters=True)
            progress(f'stage {stage}: checkpoint saved')
    if device.type == 'cuda':
        torch.cuda.synchronize()
    # The first step pays for allocations and kernel selection, and a checkpoint (slow on a network volume) is not a step.
    timed = step_seconds[1:] or step_seconds
    seconds = sum(timed) / max(1, len(timed))
    weights = {}
    for name, p in module.named_parameters():
        if p.requires_grad:
            with gathered([p]):
                weights[name] = p.detach().float().cpu().clone()
    peak = step_peak / gigabyte if cuda else float('nan')
    if cuda and resume_dir is None:
        MEMORY[OVERLAP if overlap else stage] = (leftover / gigabyte, built / gigabyte, build_peak / gigabyte)
    engine.destroy()
    del engine, module, trainable
    gc.collect()
    return losses, weights, peak, seconds


WATCHDOG_SECONDS = 0
# The name of stage 2 with overlap_comm in the results.
OVERLAP = '2 + overlap'
# stage -> (GB left over from earlier stages, GB held after the engine was built, GB at the peak of building it)
MEMORY = {}


def progress(message, everyone=False):
    """Rank 0 (or every rank) says what it is doing, and the watchdog starts over: when a rank makes no progress for
    --watchdog seconds, every thread's stack is printed to stderr, which shows where a hang is."""
    if WATCHDOG_SECONDS:
        faulthandler.dump_traceback_later(WATCHDOG_SECONDS, exit=False)
    if everyone or dist.get_rank() == 0:
        print(f'[smoke rank {dist.get_rank()}] {message}', flush=True)


def tensor_bytes(value, seen, depth=0):
    """Bytes of the tensors in `value` (a tensor, or lists, tuples and dicts of them), each storage counted once."""
    if isinstance(value, torch.Tensor):
        key = (value.device, value.untyped_storage().data_ptr())
        if key in seen or value.device.type == 'meta':
            return 0
        seen.add(key)
        return value.untyped_storage().nbytes()
    if depth < 3 and isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v, seen, depth + 1) for v in value)
    if depth < 3 and isinstance(value, dict):
        return sum(tensor_bytes(v, seen, depth + 1) for v in value.values())
    return 0


def describe_memory(label, module, engine):
    """What an engine holds, by attribute: parameters, gradients and the largest tensors the optimizer keeps. Shows where
    the memory of a stage goes (the rank 0's, in MiB)."""
    if dist.get_rank() != 0:
        return
    mib = 1024 ** 2
    seen = set()
    params = sum(p.numel() * p.element_size() for p in module.parameters())
    held = tensor_bytes([p.data for p in module.parameters()], seen)
    held += tensor_bytes([getattr(p, 'ds_tensor', None) for p in module.parameters() if hasattr(p, 'ds_tensor')], seen)
    grads = tensor_bytes([p.grad for p in module.parameters() if p.grad is not None], seen)
    dtypes = sorted({str(p.dtype).replace('torch.', '') for p in module.parameters()})
    count = sum(p.numel() for p in module.parameters())
    holders = []
    optimizer = engine.optimizer
    for owner, name in ((optimizer, 'optimizer'), (getattr(optimizer, 'optimizer', None), 'optimizer.optimizer')):
        if owner is None:
            continue
        for key, value in vars(owner).items():
            size = tensor_bytes(value, seen)
            if size >= mib:
                holders.append((size, f'{name}.{key}'))
    inner = getattr(optimizer, 'optimizer', optimizer)
    states = tensor_bytes([v for state in getattr(inner, 'state', {}).values() for v in state.values()], seen)
    if states >= mib:
        holders.append((states, 'optimizer state (m, v)'))
    if torch.cuda.is_available() and next(module.parameters()).device.type == 'cuda':
        try:
            blocks = sorted((b['size'] for segment in torch.cuda.memory_snapshot() for b in segment['blocks']
                             if b['state'] == 'active_allocated'), reverse=True)
            print(f'[smoke memory] {label}: {torch.cuda.memory_allocated() / mib:.0f} MiB allocated in {len(blocks)} blocks, '
                  f'the largest {", ".join(f"{b / mib:.0f}" for b in blocks[:6])} MiB', flush=True)
        except Exception as error:
            print(f'[smoke memory] no block list: {error}', flush=True)
    print(f'[smoke memory] {label}: {count / 1e6:.0f}M parameters ({"/".join(dtypes)}) = {params / mib:.0f} MiB in full, '
          f'{held / mib:.0f} MiB held here; gradients {grads / mib:.0f} MiB; ' +
          (', '.join(f'{name} {size / mib:.0f}' for size, name in sorted(holders, reverse=True)[:6]) or 'no optimizer tensors'),
          flush=True)


def close(a, b, tol):
    return abs(a - b) <= tol * max(1.0, abs(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stages', type=int, nargs='+', default=[2, 3], choices=ZERO_STAGES,
                        help='ZeRO stages to check; stage 0 (plain data parallelism) always runs first as the reference')
    parser.add_argument('--overlap', action='store_true',
                        help='run stage 2 with overlap_comm = true as well. Only a model whose gradients fill several buckets of 200 MB '
                             'gains from it: use --full and a large --width')
    parser.add_argument('--full', action='store_true', help='train every weight (default: a float32 adapter on a frozen base)')
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--layers', type=int, default=8)
    parser.add_argument('--rank', type=int, default=16, help='adapter rank')
    parser.add_argument('--batch', type=int, default=4, help='micro batch per GPU')
    parser.add_argument('--gas', type=int, default=2, help='gradient accumulation steps')
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
    parser.add_argument('--tolerance', type=float, default=None,
                        help='relative loss difference allowed against stage 0 (default 0.05 for bfloat16, 1e-4 for float32)')
    parser.add_argument('--scratch', default=None,
                        help='a directory every node can read and write, for the checkpoint of the resume check; '
                             'without it the check runs on a single node only (a temporary directory of that node)')
    parser.add_argument('--checkpointing', action='store_true',
                        help='activation checkpointing of every block, as train.py does with activation_checkpointing = true '
                             '(stage 3 gathers each block\'s weights a second time in the backward pass)')
    parser.add_argument('--watchdog', type=int, default=180,
                        help='print every thread\'s stack when a rank makes no progress for this many seconds (0: off)')
    parser.add_argument('--cpu', action='store_true', help='run on the CPU with gloo')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    args.steps = max(2, args.steps)
    if args.overlap and 2 not in args.stages:
        parser.error('--overlap compares with stage 2: add 2 to --stages')
    global WATCHDOG_SECONDS
    WATCHDOG_SECONDS = args.watchdog
    sys.stdout.reconfigure(line_buffering=True)

    cpu = args.cpu or not torch.cuda.is_available()
    if cpu:
        # utils.pipeline imports ComfyUI, which looks for a GPU at import time unless it is told to use the CPU.
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'submodules', 'ComfyUI'))
        import comfy.cli_args
        comfy.cli_args.args.cpu = True
    else:
        # What train.py patches into DeepSpeed (its comfy imports need CUDA).
        from utils.patches import apply_patches
        apply_patches()
    if cpu:
        deepspeed.init_distributed('gloo', auto_mpi_discovery=False)
        device = torch.device('cpu')
    else:
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', args.local_rank)))
        deepspeed.init_distributed()
        device = torch.device('cuda', torch.cuda.current_device())
    dtype = getattr(torch, args.dtype)
    progress(f'process group up: {os.environ.get("WORLD_SIZE", "?")} ranks on {socket.gethostname()}, device {device}', everyone=True)
    tolerance = args.tolerance if args.tolerance is not None else (0.05 if args.dtype == 'bfloat16' else 1e-4)
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2 and rank == 0:
        print('Only one GPU: ZeRO shards across data-parallel ranks, so there is nothing to shard; the run still checks the engine.')

    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname())
    multi_node = len(set(hosts)) > 1
    progress(f'{len(set(hosts))} node(s); arguments: {vars(args)}')
    check_resume = args.scratch is not None or not multi_node
    if not check_resume and rank == 0:
        print('Several nodes and no --scratch directory they share: the resume check is skipped.')
    shared = [tempfile.mkdtemp(prefix='zero_smoke_', dir=args.scratch) if rank == 0 else None]
    dist.broadcast_object_list(shared, src=0)
    scratch = shared[0]
    failures = []
    results = {}
    try:
        for stage in [0, *args.stages]:
            save_dir = os.path.join(scratch, f'stage{stage}')
            progress(f'stage {stage}: starting')
            losses, weights, peak, seconds = train(args, stage, dtype, device, save_dir=save_dir if check_resume else None)
            results[stage] = (losses, weights, peak, seconds)
            if rank == 0:
                print(f'stage {stage}: losses {" ".join(f"{x:.4f}" for x in losses)}')
            if check_resume:
                resumed, _, _, _ = train(args, stage, dtype, device, resume_dir=save_dir)
                if rank == 0:
                    half = args.steps // 2
                    ok = all(close(a, b, tolerance) for a, b in zip(resumed, losses[half:]))
                    print(f'stage {stage}: resumed from step {half}: {" ".join(f"{x:.4f}" for x in resumed)} '
                          f'-> {"same as the run that did not stop" if ok else "DIFFERENT"}')
                    if not ok:
                        failures.append(f'stage {stage}: the resumed run does not follow the run that did not stop')
            dist.barrier()
        if args.overlap:
            progress(f'stage {OVERLAP}: starting')
            results[OVERLAP] = train(args, 2, dtype, device, overlap=True)
        if rank == 0:
            reference_losses, reference_weights, reference_peak, reference_seconds = results[0]
            print()
            print('Memory is rank 0\'s: "training peak" is the most the training steps allocated on top of what was held '
                  'before the stage, "held after build" what the engine keeps when idle.')
            print(f'{"stage":>11} {"training peak":>16} {"held after build":>17} {"build peak":>11} {"left over":>10} '
                  f'{"s/step":>8} {"max loss diff":>14} {"max weight diff":>16}')
            for stage, (losses, weights, peak, seconds) in results.items():
                loss_diff = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(losses, reference_losses))
                weight_diff = max((weights[n] - reference_weights[n]).abs().max().item() for n in reference_weights)
                memory = 'n/a' if peak != peak else f'{peak:.2f} GB ({peak / reference_peak:.0%})'
                leftover, built, build_peak = MEMORY.get(stage, (float('nan'),) * 3)
                held = 'n/a' if built != built else f'{built:.2f} GB'
                building = 'n/a' if build_peak != build_peak else f'{build_peak:.2f} GB'
                left = 'n/a' if leftover != leftover else f'{leftover:.2f} GB'
                print(f'{stage:>11} {memory:>16} {held:>17} {building:>11} {left:>10} {seconds:>8.2f} {loss_diff:>14.2e} '
                      f'{weight_diff:>16.2e}')
                if stage and loss_diff > tolerance:
                    failures.append(f'stage {stage}: the losses leave stage 0\'s by {loss_diff:.2e} (> {tolerance})')
                if stage and weight_diff > (0.1 if args.dtype == 'bfloat16' else 1e-3):
                    failures.append(f'stage {stage}: the trained weights differ from stage 0\'s by {weight_diff:.2e}')
            if args.overlap:
                apart = max((results[OVERLAP][1][n] - w).abs().max().item() for n, w in results[2][1].items())
                seconds, without = results[OVERLAP][3], results[2][3]
                print(f'overlap_comm in stage 2: the weights are {"the same" if apart == 0 else f"up to {apart:.2e} apart"}, '
                      f'{seconds:.4f} s per step instead of {without:.4f} ({seconds / without - 1:+.1%})')
            print()
            print('OK: ZeRO works here.' if not failures else 'FAILED:\n  ' + '\n  '.join(failures))
    except BaseException:
        # A rank that raises must not wait at a barrier for peers that are inside a collective: print and leave, and
        # the launcher stops the others.
        print(f'rank {rank} failed:', file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        if rank == 0:
            shutil.rmtree(scratch, ignore_errors=True)
        os._exit(1)
    dist.barrier()
    if rank == 0:
        shutil.rmtree(scratch, ignore_errors=True)
    outcome = [bool(failures)]
    dist.broadcast_object_list(outcome, src=0)
    sys.exit(1 if outcome[0] else 0)


if __name__ == '__main__':
    main()
