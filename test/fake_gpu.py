"""A GPU for a machine without one: tensors that hold CPU data and say they are on another device, and a mode that refuses
what a real GPU refuses (tensors of two devices in one operation), counts the copies between the two and draws the GPU's
random numbers from a generator of its own. It shows neither speed, nor missing CUDA kernels, nor their rounding.

    with FakeGPU() as gpu:
        batch = to_device(batch, DEVICE)
        ...
    assert gpu.copies_back == 0
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode
from torch.utils._pytree import tree_flatten, tree_map

# The one device type besides the CPU's that a CPU build of torch lets a tensor say it is on.
DEVICE = torch.device('meta')
# Where a CPU tensor of indices may meet a GPU tensor.
INDEXING = ('aten::index', 'aten::index_put_', 'aten::index_put', 'aten::_index_put_impl_')
# The GPU's queue has to run empty before the CPU knows the answer.
WAITING = ('aten::_local_scalar_dense', 'aten::nonzero', 'aten::is_nonzero', 'aten::masked_select', 'aten::equal')
RANDOM = ('aten::randn_like', 'aten::randn', 'aten::rand', 'aten::rand_like', 'aten::randint', 'aten::randint_like',
          'aten::normal', 'aten::normal_', 'aten::uniform_', 'aten::random_', 'aten::bernoulli_')


class TwoDevices(RuntimeError):
    pass


class OnGPU(torch.Tensor):
    @staticmethod
    def __new__(cls, held):
        out = torch.Tensor._make_wrapper_subclass(cls, held.size(), strides=held.stride(), storage_offset=held.storage_offset(),
                                                  dtype=held.dtype, device=DEVICE)
        out.held = held
        return out

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise RuntimeError(f'{func} on a tensor of the fake GPU outside of FakeGPU()')

    def __repr__(self):
        return f'OnGPU({self.held})'

    def is_pinned(self, *args):
        return False

    def new_tensor(self, data, *, dtype=None, device=None):
        return torch.tensor(data, dtype=dtype or self.dtype, device=self.device if device is None else device)

    def tolist(self):
        _waited()
        return self.held.tolist()

    def item(self):
        _waited()
        return self.held.item()

    def __bool__(self):
        return bool(self.item())

    def __int__(self):
        return int(self.item())

    def __float__(self):
        return float(self.item())

    def __index__(self):
        return self.item().__index__()


def _waited():
    mode = _get_current_dispatch_mode()
    if mode is not None:
        mode.waits += 1


def _held(value):
    return tree_map(lambda x: x.held if isinstance(x, OnGPU) else x, value)


def _on_gpu(value):
    return tree_map(lambda x: OnGPU(x) if isinstance(x, torch.Tensor) and not isinstance(x, OnGPU) else x, value)


def held(value):
    """The values of a tensor, wherever it is."""
    return value.held if isinstance(value, OnGPU) else value


def _is_gpu(device):
    return torch.device(device).type in ('cuda', 'meta')


class FakeGPU(TorchDispatchMode):
    """shared_generator: the GPU draws from the CPU's generator, so that a run on it can be compared with one on the CPU
    where the numbers are not what is tested."""

    def __init__(self, shared_generator=False):
        super().__init__()
        self.generator = None if shared_generator else torch.Generator().manual_seed(99)
        self.draws = self.waits = 0
        self.bytes_there = self.bytes_back = self.copies_back = 0

    def __enter__(self):
        self._tensor = tensor = torch.tensor

        def make(data, *args, device=None, **kwargs):
            # torch.tensor(..., device='meta') does not reach the mode. CUDA also makes it on the CPU and copies it.
            out = tensor(data, *args, **kwargs)
            return out if device is None or not _is_gpu(device) else out.to(DEVICE)

        self._as_tensor = as_tensor = torch.as_tensor

        def make_unless_tensor(data, *args, device=None, **kwargs):
            # The same with torch.as_tensor and a number.
            out = as_tensor(data, *args, **kwargs)
            return out if device is None or not _is_gpu(device) else out.to(DEVICE)

        torch.tensor, torch.as_tensor = make, make_unless_tensor
        return super().__enter__()

    def __exit__(self, *args):
        torch.tensor, torch.as_tensor = self._tensor, self._as_tensor
        return super().__exit__(*args)

    def _copied(self, tensor, there):
        size = tensor.numel() * tensor.element_size()
        if there:
            self.bytes_there += size
        else:
            self.bytes_back += size
            self.copies_back += 1

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name = func._schema.name
        tensors = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        gpu = any(isinstance(x, OnGPU) for x in tensors)
        if name in ('aten::_to_copy', 'aten::to'):
            source, device = args[0], kwargs.pop('device', None)
            kwargs.pop('pin_memory', None)
            there = isinstance(source, OnGPU) if device is None else _is_gpu(device)
            if there != isinstance(source, OnGPU):
                self._copied(source, there)
            out = func(*_held(args), **kwargs)
            return OnGPU(out) if there else out
        if name == 'aten::copy_':
            into, source = args[0], args[1]
            if isinstance(into, OnGPU) != isinstance(source, OnGPU):
                self._copied(source, isinstance(into, OnGPU))
            func(*_held(args), **kwargs)
            return into
        if gpu:
            # A number may be a CPU tensor of no dimensions.
            strangers = [x for x in tensors if not isinstance(x, OnGPU) and x.dim() > 0]
            if name in INDEXING and isinstance(args[0], OnGPU):
                strangers = [x for x in strangers if len(args) > 2 and x is args[2]]
            if strangers:
                raise TwoDevices(f'{name}: tensors on the GPU and on the CPU')
        device = kwargs.pop('device', None)
        kwargs.pop('pin_memory', None)
        there = gpu if device is None else _is_gpu(device)
        if name in WAITING and gpu:
            self.waits += 1
        cpu_state = None
        if name in RANDOM and there:
            self.draws += 1
            if self.generator is not None:
                cpu_state = torch.get_rng_state()
                torch.set_rng_state(self.generator.get_state())
        try:
            out = func(*_held(args), **_held(kwargs))
        finally:
            if cpu_state is not None:
                self.generator.set_state(torch.get_rng_state())
                torch.set_rng_state(cpu_state)
        if name.endswith('_') and not name.endswith('__') and isinstance(args[0], torch.Tensor):
            return args[0]
        return _on_gpu(out) if there else out
