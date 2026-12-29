"""Not a test: runs train.py's own main program with a MOSS-Image of a few hundred kilobytes, on the CPU or, with
TINY_DEVICE=cuda, on the GPUs. test_train_end_to_end.py and tools/rl_smoke_test.py start one process of it per rank.

    python train_tiny_moss.py <folder> '<json: config keys, "data": mixed | plain | edit>' [train.py flags]"""

import contextlib
import hashlib
import json
import os
import random
import runpy
import socket
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.chdir(REPO)

ON_GPU = os.environ.get('TINY_DEVICE') == 'cuda'
if not ON_GPU:
    # Before torch looks: a machine with GPUs is to behave like one without.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import test.conftest  # noqa: E402, F401
import numpy as np  # noqa: E402
import safetensors.torch  # noqa: E402
import toml  # noqa: E402
import torch  # noqa: E402

root, options, flags = Path(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3:]
# How many steps come before the one whose loss is NaN.
poisoned_step = options.pop('poisoned_step', None)
# The one after which every loss is NaN.
poisoned_from = options.pop('poisoned_from', None)
# [steps before it, rank]: a [turbo] run whose forwards for that step give NaN on one rank, or whose rows raise there.
nan_forwards, broken_rows = options.pop('nan_forwards', None), options.pop('broken_rows', None)
# [teacher] as every model but MOSS-Image has it.
generic_teacher = options.pop('generic_teacher', False)
# Seconds an image takes in the VAE; every rank then prints its own time per phase.
slow_vae = options.pop('slow_vae', 0)
rank = int(os.environ['RANK'])
# [steps before it, rank]: train_batch raises there.
fails_at = options.pop('fails_at', None)
# The ranks have drawn different numbers of random numbers when a step begins, as with other data on each.
draws_apart = options.pop('draws_apart', False)
if os.environ.get('TINY_NODE'):
    # Several machines on one, by their names.
    socket.gethostname = lambda: os.environ['TINY_NODE']


def on_cpu(argument):
    is_cuda = (isinstance(argument, str) and argument.startswith('cuda')) or (
        isinstance(argument, torch.device) and argument.type == 'cuda')
    return 'cpu' if is_cuda else argument


def without_cuda(to):
    return lambda self, *args, **kwargs: to(self, *map(on_cpu, args), **{k: on_cpu(v) for k, v in kwargs.items()})


if ON_GPU:
    # train.py does this before it imports ComfyUI, which is imported below.
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
else:
    for cls in (torch.Tensor, torch.nn.Module):
        cls.to = without_cuda(cls.to)
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.cuda.set_device = lambda *args: None
    torch.cuda.current_device = lambda: 0
    for name in ('memory_allocated', 'max_memory_allocated', 'memory_reserved', 'max_memory_reserved'):
        setattr(torch.cuda, name, lambda *args, **kwargs: 0)
    torch.cuda.reset_peak_memory_stats = torch.cuda.synchronize = torch.cuda.empty_cache = lambda *args, **kwargs: None
    torch.cuda.stream = lambda *args: contextlib.nullcontext()

import comfy.sd  # noqa: E402
import comfy.supported_models_base  # noqa: E402
from comfy.text_encoders import moss_image as comfy_moss_image  # noqa: E402
from comfy.text_encoders import qwen35  # noqa: E402

from models import moss_image  # noqa: E402
from utils import preview  # noqa: E402
from test.test_moss_image import tiny_reference, tiny_state, write_transformer_dir  # noqa: E402
from test.test_moss_reference_run import make_data, tiny_qwen  # noqa: E402

qwen35.QWEN35_MODELS['qwen35_9b'] = tiny_qwen()
moss_image.text_encoder_state = moss_image.qwen35_comfy_layout
moss_image.TEXT_DIM = 64


class Vae:
    """128 channels at a sixteenth of the size, as MOSS-Image's."""
    dtype = torch.float32

    def __init__(self):
        # Without random weights: when it is loaded must not decide what the training draws.
        self.first_stage_model = torch.nn.Module()
        self.first_stage_model.register_parameter('x', torch.nn.Parameter(torch.zeros(1)))
        # What a loss with a gradient calls (utils/turbo/decoding.py): pixels first by channel, and already in 0..1.
        self.first_stage_model.decode = lambda latents: self.decode(latents).movedim(-1, 1)
        self.process_output = lambda pixels: pixels
        self.patcher = types.SimpleNamespace(model=self.first_stage_model, load_device=torch.device('cpu'))

    def encode(self, pixels):
        time.sleep(slow_vae)
        return torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), 16).repeat(1, 43, 1, 1)[:, :128]

    def decode(self, latents):
        return latents[:, :3].float().sigmoid().repeat_interleave(16, 2).repeat_interleave(16, 3).movedim(1, -1)

    def throw_exception_if_invalid(self):
        pass


moss_image.MossImagePipeline.load_vae = lambda self, dtype: Vae()


def state_of(previews):
    """What previews must leave as it was: the random state, the weights and the model's settings."""
    torch_state, (_, numpy_state, *position), python_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    state = [torch_state.numpy().tobytes(), numpy_state.tobytes(), position, python_state, str(previews.model.model_config)]
    if hasattr(previews, 'pipeline_model'):
        module = previews.pipeline_model
        for p in module.parameters():
            if getattr(p, 'ds_tensor', None) is not None and p.data.numel():
                # [zero] stage = 3 and gathered at the moment: what the next forward reads is what the shards hold.
                shard, start = p.ds_tensor.flatten(), rank * p.ds_tensor.numel()
                held = p.data.flatten()[start:start + shard.numel()]
                assert torch.equal(held, shard[:held.numel()]), 'a gathered parameter is not what its shards hold'
        state += [getattr(p, 'ds_tensor', p).detach().float().numpy().tobytes() for p in module.parameters()]
        state += [p.requires_grad for p in module.parameters()] + [module.training]
    return state


def checked(method):
    def call(self, *args, **kwargs):
        before = state_of(self)
        result = method(self, *args, **kwargs)
        # start() is what gives them the model.
        assert state_of(self)[:len(before)] == before, f'{method.__name__} changed the training'
        print(f'UNCHANGED BY {method.__name__}')
        return result
    return call


for name in () if ON_GPU else ('prepare', 'start', 'make'):
    setattr(preview.Previews, name, checked(getattr(preview.Previews, name)))


def swap_on_the_cpu():
    """blocks_to_swap without a GPU: what is copied where as in utils/offloading.py, with a note of the weights that would be on the
    GPU. A block that runs without them fails."""
    from utils import offloading
    on_gpu = set()

    def weights(block):
        # An adapter's layer gives the weight of its base_layer.
        found = {id(module.weight): (name, module.weight) for name, module in block.named_modules()
                 if 'lora' not in name and getattr(module, 'weight', None) is not None}
        return dict(found.values())

    def move(layer, device):
        for weight in weights(layer).values():
            (on_gpu.discard if device.type == 'cpu' else on_gpu.add)(id(weight))

    def swap(device, to_cpu, to_gpu):
        there = weights(to_cpu)
        for name, coming in weights(to_gpu).items():
            going = there[name]
            assert id(going) in on_gpu and id(coming) not in on_gpu, f'{name}: the swap is the wrong way round'
            buffer = going.data
            going.data = buffer.clone()
            buffer.copy_(coming.data)
            coming.data = buffer
            on_gpu.discard(id(going))
            on_gpu.add(id(coming))
        swap.done += 1

    def check(block, *_):
        assert all(id(weight) in on_gpu for weight in weights(block).values()), 'a block runs with its weights on the CPU'

    def init(self, block_type, blocks, *args, **kwargs):
        make(self, block_type, blocks, *args, **kwargs)
        if self.blocks_to_swap:
            for block in blocks:
                block.register_forward_pre_hook(check)

    swap.done = 0
    make, offloading.ModelOffloader.__init__ = offloading.ModelOffloader.__init__, init
    offloading.weights_to_device, offloading.swap_weight_devices_cuda = move, swap
    offloading.synchronize_device = offloading.clean_memory_on_device = lambda device: None
    return swap


def stand_in_for_transformer_engine():
    from test.test_fp8_training import FakeTE
    from utils import fp8_training
    fp8_training.reset(FakeTE())
    fp8_training.check_environment = fp8_training.configure_settings


swaps = swap_on_the_cpu() if options.get('blocks_to_swap') and not ON_GPU else None


def write_model():
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    write_transformer_dir(tiny_state(tiny_reference(text_dim=64)), root / 'transformer')
    target = comfy.supported_models_base.ClipTarget(comfy_moss_image.MOSSImageTokenizer, comfy_moss_image.te(torch.float32))
    encoder = comfy.sd.CLIP(target, state_dict=[], disable_dynamic=True).cond_stage_model.qwen35_9b.transformer
    with torch.no_grad():
        for name, p in encoder.named_parameters():
            p.copy_((1.0 if p.ndim == 1 and 'norm' in name else 0.0) + 0.05 * torch.randn_like(p))
    safetensors.torch.save_file({k: v.clone().contiguous() for k, v in encoder.state_dict().items()}, root / 'te.safetensors')
    safetensors.torch.save_file({'x': torch.zeros(1)}, root / 'vae.safetensors')


def write_configs():
    data = root / 'data'
    if not data.exists():
        # A batch of each kind of picture for every replica. An [rl] run takes one prompt for each, whatever its micro batch.
        world = int(os.environ['WORLD_SIZE'])
        rows = 1 if 'rl' in options else options.get('micro_batch_size_per_gpu', 1)
        make_data(data, max(4, world, world // options.get('pipeline_stages', 1) * rows))
    for name in options.pop('truncate', []):
        content = (data / name).read_bytes()
        (data / name).write_bytes(content[:len(content) // 2])

    def directory(name, **keys):
        return {'path': str(data / name), 'num_repeats': 1, 'size_buckets': [[64, 64, 1]], **keys}

    plain = directory('plain')
    edit = directory('edit', control_path=str(data / 'ref1'), control_path_2=str(data / 'ref2'), allow_missing_controls=True)
    directories = {'mixed': [plain, edit], 'plain': [plain], 'edit': [edit]}[options.pop('data', 'mixed')]
    common = {'resolutions': [64], 'enable_ar_bucket': False}
    (root / 'dataset.toml').write_text(toml.dumps({**common, 'caption_dropout_rate': 0.3, 'directory': directories}))
    (root / 'eval.toml').write_text(toml.dumps({**common, 'directory': [edit]}))
    config = {
        'output_dir': str(root / 'out'), 'dataset': str(root / 'dataset.toml'), 'epochs': 1,
        'micro_batch_size_per_gpu': 1, 'pipeline_stages': 1, 'gradient_accumulation_steps': 1, 'gradient_clipping': 1.0,
        'warmup_steps': 1, 'save_every_n_epochs': 1, 'checkpoint_every_n_epochs': 1, 'activation_checkpointing': True,
        'caching_batch_size': 1, 'steps_per_print': 1, 'save_dtype': 'bfloat16', 'dataloader_workers': 1,
        'eval_datasets': [{'name': 'ref', 'config': str(root / 'eval.toml')}], 'eval_every_n_epochs': 1,
        'eval_before_first_step': True, 'eval_micro_batch_size_per_gpu': 1, 'eval_gradient_accumulation_steps': 1,
        'optimizer': {'type': 'adamw', 'lr': 1e-3}, **options,
        'model': {'type': 'moss_image', 'transformer_path': str(root / 'transformer'), 'dtype': 'float32',
                  'text_encoder_path': str(root / 'te.safetensors'), 'vae_path': str(root / 'vae.safetensors'),
                  'vae_dtype': 'float32', **options.get('model', {})}}
    # With {data} for the folder of the pictures.
    (root / 'config.toml').write_text(toml.dumps(config).replace('{data}', str(data)))


ready = root / f'ready_{os.environ["TINY_LAUNCH"]}'
if rank == 0:
    if not (root / 'vae.safetensors').exists():
        write_model()
    write_configs()
    ready.touch()
while not ready.exists():
    time.sleep(0.1)

import deepspeed  # noqa: E402

if 'fp8_training' in options and not ON_GPU:
    stand_in_for_transformer_engine()

if not ON_GPU:
    # DeepSpeed's own all-reduce between CPU processes leaves 69 MB in /dev/shm for each of them, for good.
    deepspeed.ops.__compatible_ops__['deepspeed_shm_comm'] = False
    init_distributed = deepspeed.init_distributed
    deepspeed.init_distributed = lambda *args, **kwargs: init_distributed('gloo', auto_mpi_discovery=False)
if fails_at is not None:
    from deepspeed.runtime.pipe.engine import PipelineEngine

    from utils.zero_engine import ZeroEngine

    def failing(train_batch):
        def call(engine, *args, **kwargs):
            if [engine.global_steps, rank] == fails_at:
                raise RuntimeError('this GPU ran out of memory')
            return train_batch(engine, *args, **kwargs)
        return call
    for cls in (PipelineEngine, ZeroEngine):
        cls.train_batch = failing(cls.train_batch)
if draws_apart:
    from deepspeed.runtime.pipe.engine import PipelineEngine

    def drawing(train_batch):
        def call(engine, *args, **kwargs):
            torch.rand(rank), np.random.rand(rank), [random.random() for _ in range(rank)]
            return train_batch(engine, *args, **kwargs)
        return call
    PipelineEngine.train_batch = drawing(PipelineEngine.train_batch)
if poisoned_step is not None or poisoned_from is not None:
    from deepspeed.runtime.pipe.engine import PipelineEngine
    from utils.zero_engine import ZeroEngine

    def poisoned(train_batch):
        def call(engine, *args, **kwargs):
            loss_fn = engine.module.loss_fn
            if engine.global_steps == poisoned_step or (poisoned_from is not None and engine.global_steps >= poisoned_from):
                engine.module.loss_fn = lambda *given: loss_fn(*given) * float('nan')
            try:
                return train_batch(engine, *args, **kwargs)
            finally:
                engine.module.loss_fn = loss_fn
        return call
    for cls in (PipelineEngine, ZeroEngine):
        cls.train_batch = poisoned(cls.train_batch)
if nan_forwards is not None:
    from utils.turbo.run import TurboRun
    one = TurboRun._one

    def with_nan(self, *args):
        found = one(self, *args)
        return found * float('nan') if [self.engine.global_steps, rank] == nan_forwards else found
    TurboRun._one = with_nan
if broken_rows is not None:
    from utils.turbo.run import TurboRun
    as_rows = TurboRun._as_rows

    def broken(self, *args):
        if [self.engine.global_steps, rank] == broken_rows:
            raise RuntimeError('these rows are broken')
        return as_rows(self, *args)
    TurboRun._as_rows = broken
if generic_teacher:
    from utils import model_teacher
    parse = model_teacher.parse_model_teacher_config
    model_teacher.parse_model_teacher_config = lambda config: parse({**config, 'model': {**config['model'], 'type': 'other'}})
    moss_image.parse_distill_config = lambda config: None
if slow_vae:
    from utils import step_timing
    gather = step_timing._slowest_of_each_stage

    def with_a_note(mine, stage, stages):
        print('TIME OF THIS RANK', json.dumps(dict(zip((*step_timing.PHASES, 'host_wait'), mine))))
        return gather(mine, stage, stages)
    step_timing._slowest_of_each_stage = with_a_note
# An adapter's first weights are drawn at random.
torch.manual_seed(0)
sys.argv = ['train.py', '--deepspeed', '--config', str(root / 'config.toml'), *flags]
ran = runpy.run_path('train.py', run_name='__main__')


def compare_replicas():
    """Data-parallel copies are stepped each for itself: they must still be the same."""
    engine = ran['model_engine']
    parameters = {name: p for name, p in ran['pipeline_model'].named_parameters() if getattr(p, 'ds_tensor', None) is None}
    if (twin := getattr(ran['maker'], 'twin', None)) is not None and not getattr(ran['maker'], 'zero_engine', None):
        # The second network of [turbo] method = 'dmd'.
        parameters.update({f'twin.{n}': p for n, p in enumerate(torch.utils._pytree.tree_leaves(twin.state_dict()))
                           if torch.is_tensor(p) and p.ndim})
    mine = {name: hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, p in parameters.items() if p.numel() and p.ndim}
    everyone = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(everyone, (getattr(engine, 'stage_id', 0), mine))
    for other, (stage, theirs) in enumerate(everyone):
        if stage == getattr(engine, 'stage_id', 0):
            differing = [name for name in mine if mine[name] != theirs[name]]
            assert not differing, f'rank {rank} and rank {other} hold other weights: {len(differing)} of {len(mine)}, {differing[:4]}'
    print(f'REPLICAS ALIKE in {len(mine)} parameters')


if torch.distributed.get_world_size() > 1:
    compare_replicas()
if swaps is not None:
    print(f'SWAPPED {swaps.done} times')
print('TRAINED TO THE END')
