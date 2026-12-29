from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime, timezone
import atexit
import errno
import gc
import time
import math
from pathlib import Path
import importlib.abc
import importlib.util
import os
import socket
import sys
import weakref

import torch
import deepspeed.comm.comm as dist
import imageio
from safetensors import safe_open


DTYPE_MAP = {
    'float32': torch.float32,
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'float8': torch.float8_e4m3fn,
    'float8_e4m3fn': torch.float8_e4m3fn,
    'float8_e5m2': torch.float8_e5m2,
}
VIDEO_EXTENSIONS = set()
for x in imageio.config.video_extensions:
    VIDEO_EXTENSIONS.add(x.extension)
    VIDEO_EXTENSIONS.add(x.extension.upper())
AUTOCAST_DTYPE = None


def on_this_rank():
    """' on rank N (host)' of a distributed run, for a line that another rank than 0 may print."""
    if not torch.distributed.is_initialized():
        return ''
    return f' on rank {torch.distributed.get_rank()} ({socket.gethostname()})'


class TensorCache:
    """A value built once per (tensor, key), for the life of the tensor.

    The blocks of a pipeline stage receive the same mask from the layer before, so what is derived from it is built once
    per micro-batch, and every block gets the same object. A tensor is known by the memory its values are in, as long as
    the object first seen lives and neither was written to since: a view of it, or the detached copies a reentrant
    checkpoint hands to each block, find the same value. Writes autograd does not see (mask.data[...] = ..., a
    collective into a persistent buffer) go unnoticed: build masks per forward, as the models here do."""

    def __init__(self):
        self.entries = {}

    def __len__(self):
        return len(self.entries)

    def clear(self):
        self.entries.clear()

    @staticmethod
    def _version(tensor):
        try:
            return tensor._version
        except RuntimeError:  # an inference tensor, which has none
            return None

    def get(self, tensor, key, build):
        root = tensor._base if tensor._base is not None else tensor
        address = tensor.untyped_storage().data_ptr()
        # What is built in inference mode cannot be saved for a backward: kept apart.
        place = (address, tensor.storage_offset(), tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device,
                 torch.is_inference_mode_enabled())
        version = self._version(tensor)
        entry = self.entries.get(place)
        first = None if entry is None else entry[0]()
        if (first is None or first.untyped_storage().data_ptr() != address
                or not entry[1] == version == self._version(first)):
            def forget(ref):
                for known in [known for known, found in self.entries.items() if found[0] is ref]:
                    del self.entries[known]

            entry = self.entries[place] = (weakref.ref(root, forget), version, {})
        values = entry[2]
        if key not in values:
            values[key] = build()
        return values[key]


_numbers = TensorCache()


def numbers(tensor):
    """tensor.tolist() of a small tensor the layers pass on (sizes, lengths, spans), read back from the GPU once per batch:
    a read waits for all the work given to the GPU so far. Every layer gets the same list: do not change it."""
    if torch.compiler.is_compiling():
        return tensor.tolist()
    return _numbers.get(tensor, 'numbers', tensor.tolist)


def sizes_tensor(values, device, dtype=None):
    """torch.tensor(values) of sizes that a first layer knows on the CPU, for layers that take them with numbers(): on this
    GPU they need no read at all."""
    tensor = torch.tensor(values, device=device, dtype=dtype)
    if not torch.compiler.is_compiling():
        known = torch.tensor(values, device='cpu', dtype=dtype).tolist()
        _numbers.get(tensor, 'numbers', lambda: known)
    return tensor


class ComfyUtilsFallback(importlib.abc.MetaPathFinder):
    """ComfyUI's own modules import its top-level `utils` package (`from utils.json_util import ...` in
    comfy_extras/nodes_ideogram4.py and nodes_string.py, `utils.install_util` and others under app/). This repo has a
    `utils` package too, which hides it, so those imports failed with ModuleNotFoundError. This finder sits last on
    sys.meta_path: a `utils.<name>` this repo does not have, but ComfyUI's utils/ does, is loaded from ComfyUI.
    The repo's own modules always win; test_comfy_utils_fallback.py checks that no name is in both."""

    COMFY_UTILS = Path(__file__).resolve().parent.parent / 'submodules' / 'ComfyUI' / 'utils'

    def find_spec(self, fullname, path=None, target=None):
        parent, _, name = fullname.rpartition('.')
        if parent != 'utils' or '.' in name:
            return None
        file = self.COMFY_UTILS / f'{name}.py'
        if not file.is_file():
            return None
        return importlib.util.spec_from_file_location(fullname, file)


if not any(isinstance(finder, ComfyUtilsFallback) for finder in sys.meta_path):
    sys.meta_path.append(ComfyUtilsFallback())


def get_rank():
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def max_over_ranks(values):
    """The largest of each of these whole numbers over all ranks, a list. A collective."""
    distributed = torch.distributed
    if not distributed.is_available() or not distributed.is_initialized() or distributed.get_world_size() == 1:
        return [int(value) for value in values]
    device = torch.device('cuda', torch.cuda.current_device()) if distributed.get_backend() == 'nccl' else 'cpu'
    values = torch.tensor([int(value) for value in values], dtype=torch.int64, device=device)
    distributed.all_reduce(values, op=distributed.ReduceOp.MAX)
    return values.tolist()


_meetings = 0
# Seconds of waiting after which the ranks that are missing are named, and again after each such time.
SLOW_MEETING = 300


def wait_for_everyone():
    """Until every rank has come here, however long that takes; a collective gives up after its timeout. For work that takes
    one rank much longer than another: a server that judges images, a save to a slow volume. A rank that fails ends the
    others that wait here (utils/rank_watch.py)."""
    global _meetings
    distributed = torch.distributed
    if not distributed.is_available() or not distributed.is_initialized() or distributed.get_world_size() == 1:
        return
    from utils.step_timing import phase
    _meetings += 1
    rank, world = distributed.get_rank(), distributed.get_world_size()
    store, name = distributed.distributed_c10d._get_default_store(), f'meeting{_meetings}'
    # How many meetings each rank has come to tells who is missing.
    store.add(f'meetings_of{rank}', 1)
    store.add(name, 1)
    started = time.monotonic()
    told = started
    with phase('other_gpus'):
        while store.add(name, 0) < world:
            now = time.monotonic()
            if now - told >= SLOW_MEETING:
                told = now
                missing = [r for r in range(world) if store.add(f'meetings_of{r}', 0) < _meetings]
                # One of those that wait says it.
                if missing and rank == min(set(range(world)) - set(missing)):
                    print(f'Waiting for global rank {", ".join(map(str, missing))} for {(now - started) / 60:.0f} minutes. Saving to a slow '
                          'volume takes long; a process that `ps` shows in state D waits for a volume that does not answer.', flush=True)
            # Short at first, and never long next to what was waited already.
            time.sleep(min(max((now - started) / 20, 0.002), 0.5))
    if rank == 0 and _meetings > 1:
        # Everyone who is here has left the one before.
        store.delete_key(f'meeting{_meetings - 1}')


def wait_if_watched():
    """wait_for_everyone() in a run whose processes watch each other. Without that, a rank that dies would be waited for
    forever, and the timeout of the collective that follows is all there is."""
    from utils import rank_watch
    if rank_watch.running():
        wait_for_everyone()


_warned = set()


def launcher_rank():
    """This process's global rank before the process group exists, from the launcher's environment (deepspeed and
    torchrun: RANK; Open MPI and PMI launchers: their own variables); 0 for a plain `python train.py`."""
    for name in ('RANK', 'OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'LOCAL_RANK'):
        value = os.environ.get(name)
        if value not in (None, ''):
            return int(value)
    return 0


def warn_ignored(message):
    """Prints a warning once, from rank 0: for a setting that does not apply to this run (another switch is off,
    so nothing reads it), which is ignored rather than refused. Config checks run before the process group exists,
    so the rank comes from the launcher's environment. The same message is printed once even when the check that
    raises it runs twice."""
    if launcher_rank() == 0 and message not in _warned:
        _warned.add(message)
        print('WARNING:', message, flush=True)


@contextmanager
def zero_first():
    """The first rank of every node runs the body before the node's others: what it downloads goes into a folder that each
    machine usually has for itself. The others get their turn when it fails, too."""
    first = int(os.environ.get('LOCAL_RANK', dist.get_rank())) == 0
    if not first:
        dist.barrier()
    try:
        yield
    finally:
        if first:
            dist.barrier()


def wait_until_visible(path, hint, seconds=180):
    """Wait for a file written on another node to show up here; raise naming `hint` if it does not."""
    deadline = time.monotonic() + seconds
    while not Path(path).is_file():
        if time.monotonic() > deadline:
            raise RuntimeError(f'{path}, written by global rank 0, is not visible on {socket.gethostname()}: {hint}')
        time.sleep(1)


def new_run_dir(output_dir):
    """Makes the directory of a run, named by the time, also when another run in the same output_dir starts in the same
    second. It goes again when this one ends before it has put anything in it."""
    while True:
        run_dir = os.path.join(output_dir, datetime.now(timezone.utc).strftime('%Y%m%d_%H-%M-%S'))
        try:
            os.makedirs(run_dir)
        except FileExistsError:
            time.sleep(0.5)
            continue
        atexit.register(_remove_if_empty, run_dir)
        return run_dir


def _remove_if_empty(folder):
    try:
        os.rmdir(folder)
    except OSError:
        pass


def resume_run_dir(output_dir, resume):
    """(run_dir, tag) of the checkpoint to resume: `resume` is True for the newest run in output_dir
    that has one, or a run directory's name. Raises ValueError when there is nothing to resume, rather
    than leaving a fresh run to start from step 0 by accident.

    Called on global rank 0 only, which tells the others: ranks on other nodes could otherwise list
    the directory or read `latest` at different moments and resume from different checkpoints.
    """
    output_dir = Path(output_dir)
    if resume is True:
        # Run directories are named by their start time, so the newest sorts last.
        runs = sorted(p for p in output_dir.glob('*') if (p / 'latest').is_file()) if output_dir.is_dir() else []
        if not runs:
            raise ValueError(f'Nothing to resume: no run directory in {output_dir} has a checkpoint (a `latest` file)')
        run_dir = runs[-1]
        # A run that stopped before its first checkpoint, or holds something else.
        if newer := sorted(p.name for p in output_dir.iterdir() if p.is_dir() and p > run_dir):
            print(f'WARNING: resuming {run_dir.name}, the newest run with a checkpoint; newer directories '
                  f'without one are left as they are: {", ".join(newer)}')
    else:
        run_dir = output_dir / resume
        if not (run_dir / 'latest').is_file():
            raise ValueError(f'Nothing to resume in {run_dir}: it has no checkpoint (no `latest` file)')
    tag = (run_dir / 'latest').read_text().strip()
    if not (run_dir / tag).is_dir():
        raise ValueError(f'{run_dir / "latest"} names checkpoint {tag!r}, which is not in {run_dir}')
    print(f'Resuming {run_dir} from checkpoint {tag}')
    return str(run_dir), tag


def set_rendezvous_env(master_port_arg=None, environ=None):
    """MASTER_ADDR and MASTER_PORT for deepspeed.init_distributed, defaulting to a local run.

    The launcher's port is kept unless --master_port is given: torchrun's workers find its store
    there, and overwriting it with 29500 left them waiting on a port nothing listens on.
    """
    environ = os.environ if environ is None else environ
    environ.setdefault('MASTER_ADDR', 'localhost')
    if master_port_arg is not None:
        environ['MASTER_PORT'] = str(master_port_arg)
    else:
        environ.setdefault('MASTER_PORT', '29500')


def resolve_local_rank(local_rank_arg=-1, environ=None):
    """This process's local rank, from whichever launcher started it; also sets LOCAL_RANK and
    LOCAL_SIZE for the code that reads them.

    The deepspeed launcher passes --local_rank and sets LOCAL_RANK and LOCAL_SIZE. torchrun,
    Kubeflow's PyTorchJob and similar launchers pass no argument and set LOCAL_RANK and
    LOCAL_WORLD_SIZE: with --local_rank left at -1, torch.cuda.set_device(-1) did nothing and
    every process of a node ran on its first GPU.
    """
    environ = os.environ if environ is None else environ
    world_size = int(environ.get('WORLD_SIZE', '1'))
    if (env_rank := environ.get('LOCAL_RANK')) is not None:
        local_rank = int(env_rank)
        if local_rank_arg >= 0 and local_rank_arg != local_rank:
            raise ValueError(f'--local_rank {local_rank_arg} disagrees with LOCAL_RANK={env_rank}')
    elif local_rank_arg >= 0:
        local_rank = local_rank_arg
    elif world_size == 1:
        local_rank = 0
    else:
        raise ValueError(f'WORLD_SIZE is {world_size}, but neither LOCAL_RANK nor --local_rank says which GPU '
                         'this process uses: start train.py with deepspeed, torchrun or a launcher that sets LOCAL_RANK')
    environ['LOCAL_RANK'] = str(local_rank)
    local_size = (environ.get('LOCAL_SIZE') or environ.get('LOCAL_WORLD_SIZE')
                  or environ.get('OMPI_COMM_WORLD_LOCAL_SIZE') or ('1' if world_size == 1 else None))
    if local_size is None:
        # No launcher variable says: the GPUs this machine has, as train.py counts them.
        local_size = str(max(1, torch.cuda.device_count()))
    environ['LOCAL_SIZE'] = local_size
    return local_rank


def use_local_gpu(local_rank_arg=-1):
    """Makes this process's GPU the current one. Every process must see all GPUs of its machine: DeepSpeed takes the one
    whose number is the local rank."""
    local_rank, gpus = resolve_local_rank(local_rank_arg), torch.cuda.device_count()
    if torch.cuda.is_available() and local_rank >= gpus:
        raise RuntimeError(f'Local rank {local_rank} on {socket.gethostname()} sees {gpus} GPU(s) only (CUDA_VISIBLE_DEVICES = '
                           f'{os.environ.get("CUDA_VISIBLE_DEVICES", "not set")}). Start one process per GPU at the most, and let each see '
                           'all GPUs of its machine (Slurm: --gpu-bind=none)')
    torch.cuda.set_device(local_rank)


def select_local_gpu(environ=None):
    """Makes this process's GPU the current one, where the launcher's variables name it. For the modules that import
    ComfyUI, before they do: it asks the current GPU for its memory while it is imported, and without this every process
    of a node took some 400 MB of the first GPU for that, for as long as it ran. resolve_local_rank checks the
    variables later on."""
    environ = os.environ if environ is None else environ
    local_rank = environ.get('LOCAL_RANK') or environ.get('OMPI_COMM_WORLD_LOCAL_RANK') or '0'
    if local_rank.isdecimal() and 0 < int(local_rank) < torch.cuda.device_count():
        torch.cuda.set_device(int(local_rank))


_barriers_off = 0


@contextmanager
def barriers_off():
    """one_at_a_time() just runs its body inside. For work that only some ranks do (the [teacher] of the first
    pipeline stage), where the ranks that do not would never join the barriers."""
    global _barriers_off
    _barriers_off += 1
    try:
        yield
    finally:
        _barriers_off -= 1


_serialized = 0


@contextmanager
def one_at_a_time():
    """The ranks of a node run the body one after the other, each on its turn, and meet at a barrier after every
    turn. Nested inside another one_at_a_time the body just runs (it is already this rank's turn: a second set of
    barriers would be reached by the ranks that wait in the outer one and not by this one). A body that fails still
    lets the rank pass every barrier, so the others are not left waiting; the failure is raised after the last
    one, for the caller to share with all_ok."""
    global _serialized
    if _barriers_off or _serialized:
        yield
        return
    error = None
    # Every rank joins as many barriers, also one of a node with fewer GPUs.
    for i in range(max_over_ranks([int(os.environ['LOCAL_SIZE'])])[0]):
        if i == int(os.environ['LOCAL_RANK']):
            _serialized += 1
            try:
                yield
            except Exception as e:
                error = e
            finally:
                _serialized -= 1
        dist.barrier()
    if error is not None:
        raise error


def serialized_per_node():
    """one_at_a_time() with several ranks in a process group; the plain body otherwise (one process, no group)."""
    if dist.is_initialized() and dist.get_world_size() > 1:
        return one_at_a_time()
    return nullcontext()


def empty_cuda_cache():
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def log_duration(name):
    start = time.time()
    try:
        yield
    finally:
        print(f'{name}: {time.time()-start:.3f}')


def load_safetensors(path):
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def load_state_dict(path):
    path = str(path)
    if path.endswith('.safetensors'):
        sd = load_safetensors(path)
    else:
        sd = torch.load(path, weights_only=True)
    for key in sd:
        if key.endswith('scale_input') or key.endswith('scale_weight'):
            raise ValueError('fp8_scaled weights are not supported. Please use bf16 or normal fp8 weights.')
    return sd


def iterate_safetensors(path):
    path = Path(path)
    if path.is_dir():
        safetensors_files = list(path.glob('*.safetensors'))
        if len(safetensors_files) == 0:
            raise FileNotFoundError(f'Cound not find safetensors files in directory {path}')
    else:
        if path.suffix != '.safetensors':
            raise ValueError(f'Expected {path} to be a safetensors file')
        safetensors_files = [path]
    for filename in safetensors_files:
        with safe_open(str(filename), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith('scale_input') or key.endswith('scale_weight'):
                    raise ValueError('fp8_scaled weights are not supported. Please use bf16 or normal fp8 weights.')
                yield key, f.get_tensor(key)


def round_to_nearest_multiple(x, multiple):
    return int(round(x / multiple) * multiple)


def round_down_to_multiple(x, multiple):
    return int((x // multiple) * multiple)


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_t_distribution(model_config):
    timestep_sample_method = model_config.get('timestep_sample_method', 'logit_normal')

    if timestep_sample_method == 'logit_normal':
        dist = torch.distributions.normal.Normal(0, 1)
    elif timestep_sample_method == 'uniform':
        dist = torch.distributions.uniform.Uniform(0, 1)
    else:
        raise NotImplementedError()

    n_buckets = 10_000
    delta = 1 / n_buckets
    min_quantile = delta
    max_quantile = 1 - delta
    quantiles = torch.linspace(min_quantile, max_quantile, n_buckets)
    t = dist.icdf(quantiles)

    if timestep_sample_method == 'logit_normal':
        sigmoid_scale = model_config.get('sigmoid_scale', 1.0)
        t = t * sigmoid_scale
        t = torch.sigmoid(t)

    return t


def slice_t_distribution(t, min_t=0.0, max_t=1.0):
    start = torch.searchsorted(t, min_t).item()
    end = torch.searchsorted(t, max_t).item()
    return t[start:end]


def sample_t(t, batch_size, quantile=None):
    if quantile is not None:
        i = (torch.full((batch_size,), quantile) * len(t)).to(torch.int32)
    else:
        i = torch.randint(0, len(t), size=(batch_size,))
    return t[i]


def _cgroup_cpu_quota(root=Path('/sys/fs/cgroup')):
    """CPUs granted by a cgroup CPU quota (a Kubernetes CPU limit), or None without one."""
    try:
        quota, period = (root / 'cpu.max').read_text().split()[:2]  # cgroup v2
        return None if quota == 'max' else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota = int((root / 'cpu' / 'cpu.cfs_quota_us').read_text())  # cgroup v1
        period = int((root / 'cpu' / 'cpu.cfs_period_us').read_text())
        return quota / period if quota > 0 and period > 0 else None
    except (OSError, ValueError):
        return None


def usable_cpu_count(cgroup_root=Path('/sys/fs/cgroup')):
    """CPUs this process can actually run on. os.cpu_count() reports every core of the host, even
    in a container whose CPU limit or cpuset grants a fraction of them."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    quota = _cgroup_cpu_quota(cgroup_root)
    if quota is not None:
        count = min(count, max(1, int(quota)))
    return count


def _processes_on(cpus):
    """How many processes of this one's launcher run on these CPUs, this one included."""
    import psutil
    count = 0
    try:
        for process in psutil.Process(os.getppid()).children():
            with suppress(OSError):
                count += os.sched_getaffinity(process.pid) == cpus
    except psutil.Error:
        pass
    return max(1, count)


def cpus_per_process(local_world_size, cgroup_root=Path('/sys/fs/cgroup')):
    """This GPU process's share of the CPUs. A launcher that binds each process to its own ones (srun, deepspeed
    --bind_cores_to_rank) has divided them already: then the launcher, the parent, may run on more than this process, and
    only its processes on the same CPUs share them."""
    own = together = usable_cpu_count(cgroup_root)
    try:
        together = max(own, len(os.sched_getaffinity(os.getppid())))
        own //= min(max(1, local_world_size), _processes_on(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    quota = _cgroup_cpu_quota(cgroup_root)
    if quota is not None:
        together = min(together, int(quota))
    return max(1, min(own, together // max(1, local_world_size)))


def limit_cpu_threads(local_world_size, cgroup_root=Path('/sys/fs/cgroup')):
    """Give each of the GPU processes on this machine its share of the CPUs.

    torch otherwise starts a thread per host core in every process, and the deepspeed launcher
    (unlike torchrun) does not set OMP_NUM_THREADS: 8 GPU processes on a 224-thread host run
    1800 threads over the CPUs the pod may use, and the CPU work of startup (loading and casting
    checkpoints, decoding) spends its time in the scheduler instead. An OMP_NUM_THREADS set by
    the user is left alone. Returns the thread count set, or None."""
    if os.environ.get('OMP_NUM_THREADS'):
        return None
    threads = cpus_per_process(local_world_size, cgroup_root)
    torch.set_num_threads(threads)
    # Inherited by the processes started later (dataset map workers, dataloader workers).
    os.environ['OMP_NUM_THREADS'] = str(threads)
    return threads


ABOVE_THE_TABLES = ('In TOML every key below a [name] belongs to that table: a key of the run itself, like epochs or save_every_n_epochs, has '
                    'to stand above the first [name] of the config.')


def require_save_interval(config):
    keys = ('save_every_n_epochs', 'save_every_n_steps', 'save_every_n_examples')
    if any(key in config for key in keys):
        return
    # {table: the key that ended up in it}
    swallowed = {name: key for name, table in config.items() if isinstance(table, dict) for key in keys if key in table}
    found = ''.join(f' {key} is in the table [{name}]. {ABOVE_THE_TABLES}' for name, key in list(swallowed.items())[:1])
    raise ValueError(f'The config needs one of {", ".join(keys)}.{found}')


def ensure_writable_dir(path, setting):
    """Create `path` now, so a run whose output directory cannot be written stops before the
    dataset and model load instead of after."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'{setting} = {str(path)!r} cannot be created ({e.strerror}: {e.filename}). '
                         f'Point {setting} at a directory this user can write, e.g. on the PVC.') from None
    if not os.access(path, os.W_OK | os.X_OK):
        raise SystemExit(f'{setting} = {str(path)!r} exists but this user cannot write to it.')


def fsync_dir(path):
    """Make a rename or a new entry in `path` durable. Some filesystems refuse to open or fsync a
    directory; the rename itself has still happened, so that is not an error."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_atomic(path, data):
    """Write bytes under a temporary name (not matching *.safetensors or *.pt, which loaders
    glob), fsync, rename, fsync the directory: a crash or a network volume hiccup never leaves a
    torn file under the real name."""
    def write(f):
        f.write(data)
    _write_atomic(path, write)


def torch_save_atomic(obj, path, **kwargs):
    """torch.save, with write_atomic's guarantees."""
    _write_atomic(path, lambda f: torch.save(obj, f, **kwargs))


def _write_atomic(path, write):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}-{time.monotonic_ns()}')
    try:
        with open(tmp, 'wb') as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def all_ok(error):
    """Raise on every rank if any rank failed, before anyone enters another collective. Work done
    on one rank (saving, exporting) goes between two of these, so a failure there stops every
    rank instead of leaving the others waiting out the process group timeout. The work may take longer than that timeout:
    a model written to a slow volume."""
    import torch.distributed as torch_dist
    if not torch_dist.is_available() or not torch_dist.is_initialized() or torch_dist.get_world_size() == 1:
        if error is not None:
            raise error
        return
    from utils.step_timing import phase
    wait_if_watched()
    errors = [None] * torch_dist.get_world_size()
    with phase('other_gpus'):
        torch_dist.all_gather_object(errors, None if error is None else f'{type(error).__name__}: {error}')
    failed = [f'rank {i}: {e}' for i, e in enumerate(errors) if e is not None]
    if failed:
        if error is not None:
            raise RuntimeError('; '.join(failed)) from error
        raise RuntimeError('; '.join(failed))


def is_file(entry):
    """Path.is_file() for an os.scandir entry, without a stat unless the entry is a symlink."""
    try:
        return entry.is_file()
    except OSError as e:
        # The errors Path.is_file() reads as "not a file" (ELOOP: a symlink loop). Anything else,
        # a stale handle or an I/O error on the volume, must not silently drop the file.
        if e.errno in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP):
            return False
        raise
