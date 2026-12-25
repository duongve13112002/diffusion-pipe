"""ZeRO-2 and ZeRO-3 through utils/zero_engine.py, in real gloo process groups on CPU.

A small chain of Linear layers is trained for a few steps; the weights each rank ends with (gathered, for ZeRO-3)
are compared with the same chain trained by torch on one process on the mean gradient of every rank's micro batches.
"""

import json
import math
import os

import pytest
import torch
import torch.multiprocessing as mp

WIDTH = 8
LAYERS = 4
WORLD = 2
EMA_DECAY = 0.9


class MixedLinear(torch.nn.Module):
    """A bfloat16 weight with a float32 bias, both trained: what a model that keeps its norms and biases in float32 gives."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        linear = torch.nn.Linear(WIDTH, WIDTH)
        self.weight = torch.nn.Parameter(linear.weight.detach().to(torch.bfloat16))
        self.bias = torch.nn.Parameter(linear.bias.detach().clone())

    def forward(self, x):
        return ((x.to(torch.bfloat16) @ self.weight.T).float() + self.bias).to(x.dtype)


class PeftWrap(torch.nn.Module):
    """A layer whose projection is a peft DoRA layer: the repo's adapters are peft ones, and DoRA reads the base layer's
    weight from inside another module's forward (a parameter ZeRO-3 has to fetch from outside its own module)."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return x + self.proj(x)


def build_peft_layers():
    from peft import LoraConfig, inject_adapter_in_model
    torch.manual_seed(0)
    layers = []
    for _ in range(LAYERS):
        layer = PeftWrap()
        layer.requires_grad_(False)
        inject_adapter_in_model(LoraConfig(r=2, lora_alpha=4, target_modules=['proj'], use_dora=True,
                                           init_lora_weights=False), layer)
        layers.append(layer)
    return layers


def build_layers(frozen_base=False, adapter=False, dtype=torch.float32, mixed=False, peft=False):
    if peft:
        return build_peft_layers()
    if mixed:
        torch.manual_seed(0)
        return [MixedLinear() for _ in range(LAYERS)]
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    torch.manual_seed(0)
    layers = [torch.nn.Linear(WIDTH, WIDTH, bias=True) for _ in range(LAYERS)]
    for layer in layers:
        layer.to(dtype)
        if frozen_base:
            layer.requires_grad_(False)
    if dtype != torch.float32 and not adapter:
        layers = [Casted(layer) for layer in layers]
    if adapter:
        # What a LoRA looks like to the engine: a frozen base and a small trained matrix beside it.
        layers = [Adapted(layer) for layer in layers]
    return layers


class Casted(torch.nn.Module):
    """A layer of lower precision than its input, which the models' own layers cast for it."""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        return self.base(x.to(self.base.weight.dtype)).to(x.dtype)


class Adapted(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        torch.manual_seed(5)
        self.down = torch.nn.Parameter(torch.randn(2, WIDTH) * 0.1)
        self.up = torch.nn.Parameter(torch.randn(WIDTH, 2) * 0.1)

    def forward(self, x):
        base = self.base(x.to(self.base.weight.dtype)).to(x.dtype)
        return base + (x @ self.down.T) @ self.up.T


def micro_batches(rank, count, step):
    g = torch.Generator().manual_seed(100 * step + rank)
    return [(torch.randn(2, WIDTH, generator=g), torch.randn(2, WIDTH, generator=g)) for _ in range(count)]


def loss_fn(output, target):
    return torch.nn.functional.mse_loss(output.float(), target)


def make_optimizer(name, split=False):
    def build(params):
        params = list(params)
        if split:
            from utils.zero_engine import split_groups_by_dtype
            params = split_groups_by_dtype([{'params': params}])
        if name == 'sgd':
            return torch.optim.SGD(params, lr=0.1)
        return torch.optim.AdamW(params, lr=0.01, weight_decay=0.01)
    return build


def reference(case):
    """The weights one process reaches on the mean gradient of every rank's micro batches."""
    layers = build_layers(case['frozen_base'], case['adapter'], case['dtype'], case.get('mixed', False), case.get('peft', False))
    model = torch.nn.Sequential(*layers)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(case['optimizer'])(params)
    shadow = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    norms = []
    for step in range(case['steps']):
        optimizer.zero_grad()
        for rank in range(WORLD):
            for x, y in micro_batches(rank, case['gas'], step):
                (loss_fn(model(x), y) / (case['gas'] * WORLD)).backward()
        norms.append(torch.nn.utils.clip_grad_norm_(params, case.get('clip') or float('inf')).item())
        optimizer.step()
        if case.get('halve_lr'):
            for group in optimizer.param_groups:
                group['lr'] *= 0.5
        for name, p in model.named_parameters():
            if name in shadow:
                shadow[name].lerp_(p.detach(), 1 - EMA_DECAY)
    with torch.no_grad():
        eval_losses = [loss_fn(model(x), y).item() for rank in range(WORLD) for x, y in micro_batches(rank, 2, 99)]
    return ({name: p.detach().tolist() for name, p in model.named_parameters()},
            {n: t.tolist() for n, t in shadow.items()}, sum(eval_losses) / len(eval_losses), norms)


def worker(rank, case, init_file, out_dir):
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=case.get('world', WORLD), verbose=False)
    from deepspeed.runtime.config import DeepSpeedConfig
    from functools import partial
    from utils.pipeline import ManualPipelineModule
    from utils.patches import apply_patches
    from utils.zero_engine import ZeroEngine, gathered
    apply_patches()

    extra = {}
    if case.get('checkpointing'):
        reentrant = case['checkpointing'] == 'reentrant'
        extra = {'activation_checkpoint_interval': 1, 'checkpointable_layers': ['Linear', 'Adapted', 'PeftWrap'],
                 'activation_checkpoint_func': partial(torch.utils.checkpoint.checkpoint, use_reentrant=reentrant),
                 'mark_first_stage_inputs': reentrant, 'checkpoint_fraction': case.get('fraction', 1.0)}
    pipe = ManualPipelineModule(layers=build_layers(case['frozen_base'], case['adapter'], case['dtype'], case.get('mixed', False),
                                                    case.get('peft', False)), num_stages=1,
                                loss_fn=loss_fn, partition_method='uniform', dynamic_shape=True, **extra)
    for name, p in pipe.named_parameters():
        p.original_name = name
    trainable = [p for p in pipe.parameters() if p.requires_grad]
    config = {'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': case['gas'],
              'gradient_clipping': case.get('clip', 0.0), 'steps_per_print': 10**9, 'zero_allow_untested_optimizer': True,
              'zero_optimization': {'stage': case['stage']}}
    if case.get('comm'):
        config['communication_data_type'] = case['comm']
    # The way train.py builds it. Every weight is below DeepSpeed's persistence threshold unless it is 0: without that,
    # no stage 3 weight would be sharded.
    from utils.zero_engine import DEFAULTS, create_engine
    table = {**DEFAULTS, 'stage': case['stage'], 'param_persistence_threshold': 0, **case.get('table', {})}
    engine = create_engine(None, pipe, config, make_optimizer(case['optimizer'], case.get('mixed', False)), trainable, table)
    if case['stage'] == 3:
        assert any(not p.ds_persist for p in pipe.parameters())
    during_backward, buffers = [], set()
    if case['stage'] == 2:
        reduce, epilogue = engine.optimizer.average_tensor, engine.optimizer.independent_gradient_partition_epilogue
        in_epilogue = []

        def average_tensor(tensor, dtype):
            buffers.add(len(engine.optimizer.ipg_buckets[dtype].buffer))
            if not in_epilogue:
                during_backward.append(1)
            return reduce(tensor, dtype)
        engine.optimizer.average_tensor = average_tensor
        engine.optimizer.independent_gradient_partition_epilogue = lambda: (in_epilogue.append(1), epilogue(), in_epilogue.clear())
    synchronized = []
    if case.get('count_synchronize'):
        deepspeed.accelerator.get_accelerator().synchronize = lambda device=None: synchronized.append(1)
        engine.tput_timer.config.enabled |= case['count_synchronize'] == 'with the timer'
    ema = None
    if case.get('ema'):
        from utils.ema import GatheredParameterEMA, ParameterEMA
        named = list(pipe.named_parameters())
        is_adapter = bool(case['adapter'] or case.get('peft'))
        if case['stage'] == 3:
            ema = GatheredParameterEMA(named, rank == 0, EMA_DECAY, is_adapter=is_adapter, **case.get('ema_kwargs', {}))
        else:
            ema = ParameterEMA(named if rank == 0 else [], EMA_DECAY, is_adapter=is_adapter, **case.get('ema_kwargs', {}))
    losses = []
    norms = []
    engine.measure_grad_norm = bool(case.get('clip'))
    first = 0
    if case.get('resume_from'):
        path, client_state = engine.load_checkpoint(case['resume_from'], tag='ckpt', load_module_strict=False,
                                                    load_optimizer_states=not case.get('reset_optimizer'),
                                                    load_module_only=bool(case.get('reset_optimizer')))
        assert path is not None
        first = client_state['step']
        if case.get('reset_optimizer') and case['stage'] == 2:
            from utils.zero_engine import restore_counters
            restore_counters(engine, client_state)
    for step in range(first, case['steps']):
        batches = micro_batches(rank, case['gas'], step)
        if (rank, step) == (WORLD - 1, case.get('poisoned_step')):
            batches[0][0][0, 0] = float('nan')
        losses.append(engine.train_batch(iter(batches)).item())
        if case.get('clip'):
            norms.append(float(engine.last_grad_norm))
        if case.get('halve_lr'):
            # How train.py's schedulers reach the optimizer: through the one DeepSpeed wraps.
            for group in engine.optimizer.optimizer.param_groups:
                group['lr'] *= 0.5
        if ema is not None:
            ema.update(step + 1)
        if case.get('save_to') and step + 1 == case['save_at']:
            engine.save_checkpoint(case['save_to'], tag='ckpt', client_state={'step': step + 1},
                                   exclude_frozen_parameters=True)
            if rank == 0:
                files = sorted(os.listdir(os.path.join(case['save_to'], 'ckpt')))
                with open(os.path.join(out_dir, 'files.json'), 'w') as f:
                    json.dump(files, f)
    weights = {}
    for name, p in pipe.named_parameters():
        with gathered([p]):
            weights[name] = p.detach().float().tolist()
    result = {'weights': weights, 'losses': losses, 'norms': norms, 'checkpointed': [bool(f) for f in pipe.is_checkpointable_results],
              'synchronized': len(synchronized), 'during_backward': len(during_backward), 'buffers': sorted(buffers)}
    if case.get('reset_optimizer') and case['stage'] == 2:
        masters = torch.cat([m.flatten() for m in engine.optimizer.single_partition_of_fp32_groups])
        params = torch.cat([p.detach().float().flatten() for p in trainable])
        result['master_matches'] = bool(torch.allclose(masters[:params.numel()], params))
        result['global_steps'] = engine.global_steps
    if case.get('eval'):
        result['eval'] = engine.eval_batch(iter(micro_batches(rank, 2, 99)), num_micro_batches=2).item()
    if ema is not None:
        result['ema'] = {k: v.tolist() for k, v in ema.shadow.items()}
        result['ema_state'] = [ema.following, ema.num_updates]
        if case['stage'] == 3 and case.get('ema_kwargs'):
            if rank == 0:
                ema.following, ema.num_updates = True, 7
            ema.sync()
            result['ema_synced'] = [ema.following, ema.num_updates]
    if case.get('saver'):
        # The real Saver: its gathers_parameters comes from the engine, and the files are written as train.py's are.
        from types import SimpleNamespace
        from utils.saver import EMA_SUBDIR, Saver

        class Exporter:
            def save_adapter(self, save_dir, sd):
                torch.save(sd, save_dir / 'sd.pt')

        config_file = f'{out_dir}/config.toml'
        with open(config_file, 'w') as f:
            f.write('x = 1\n')
        saver = Saver(SimpleNamespace(config=config_file), {}, True, f'{out_dir}/exports', Exporter(), None, engine, pipe,
                      ema=ema)
        assert saver.gathers_parameters == (case['stage'] == 3)
        saver.save_adapter('s')
        saver.save_adapter('s', ema=True)
        if rank == 0:
            result['saved'] = {k: v.tolist() for k, v in torch.load(f'{out_dir}/exports/s/sd.pt').items()}
            result['saved_ema'] = {k: v.tolist() for k, v in torch.load(f'{out_dir}/exports/s/{EMA_SUBDIR}/sd.pt').items()}
    if case.get('failing_read'):
        from types import SimpleNamespace
        from utils.saver import Saver
        saver = SimpleNamespace(gathers_parameters=True, model_engine=engine)
        calls = []

        def read(p):
            calls.append(1)
            if len(calls) == 2:
                raise MemoryError('the host is out of memory')
            return p.detach()
        # Rank 0 fails on its second read; every rank must still gather the rest (a collective each), then see the error.
        for _, p in pipe.named_parameters():
            Saver._read(saver, p, read)
        try:
            Saver._raise_read_error(saver)
            result['read_error'] = None
        except MemoryError as e:
            result['read_error'] = str(e)
        result['reads'] = len(calls)
    if case.get('collect'):
        from types import SimpleNamespace
        from utils.saver import Saver
        saver = SimpleNamespace(gathers_parameters=case['stage'] == 3, model_engine=engine)
        result['collected'] = {name: None if (v := Saver._read(saver, p, lambda p: p.detach())) is None else v.float().tolist()
                               for name, p in pipe.named_parameters()}
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(result, f)


def run(tmp_path, **case):
    case = {'stage': 2, 'gas': 1, 'steps': 3, 'optimizer': 'adamw', 'frozen_base': False, 'adapter': False,
            'dtype': 'float32', **case}
    world = case.get('world', WORLD)
    mp.spawn(worker, args=(case, str(tmp_path / 'init'), str(tmp_path)), nprocs=world)
    return case, [json.loads((tmp_path / f'{rank}.json').read_text()) for rank in range(world)]


def assert_same_weights(got, expected, atol):
    # A DeepSpeed PipelineModule names layers by index: "0.weight"; the reference's Sequential does as well.
    assert sorted(got) == sorted(expected)
    for name in expected:
        assert torch.allclose(torch.tensor(got[name]), torch.tensor(expected[name]), atol=atol), name


@pytest.mark.parametrize('stage', [2, 3])
@pytest.mark.parametrize('optimizer, gas', [('sgd', 1), ('adamw', 2)])
def test_every_rank_trains_the_weights_one_process_trains_on_the_mean_gradient(tmp_path, stage, optimizer, gas):
    case, results = run(tmp_path, stage=stage, optimizer=optimizer, gas=gas)
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=1e-5)
    assert results[0]['losses'] == pytest.approx(results[1]['losses'])


def test_no_step_waits_for_the_gpu_to_be_timed(tmp_path):
    """DeepSpeed's samples/sec timer synchronizes the device twice per micro batch from its third step on."""
    found = {}
    for timer in ('as it is', 'with the timer'):
        (tmp_path / timer).mkdir()
        _, results = run(tmp_path / timer, gas=2, steps=4, count_synchronize=timer)
        found[timer] = results[0]
    assert found['as it is']['synchronized'] == 0
    assert found['with the timer']['synchronized'] == 2 * 2 * 2
    assert found['as it is']['weights'] == found['with the timer']['weights']


@pytest.mark.parametrize('case', [{'optimizer': 'sgd'}, {'gas': 2, 'clip': 0.05}, {'mixed': True, 'gas': 2},
                                  {'frozen_base': True, 'adapter': True, 'dtype': 'bfloat16', 'checkpointing': 'reentrant'}],
                         ids=['sgd', 'accumulation and clipping', 'two dtypes', 'adapter with checkpointing'])
def test_stage_2_trains_the_same_weights_with_the_reduction_during_the_backward_pass(tmp_path, case):
    # Small buckets, so that each backward pass fills at least two.
    found = {}
    for overlap in (None, True):
        (tmp_path / str(overlap)).mkdir()
        _, found[overlap] = run(tmp_path / str(overlap), steps=4, table={'overlap_comm': overlap, 'reduce_bucket_size_mb': 0.0003},
                                **case)
    for without, with_it in zip(found[None], found[True]):
        # The two buffers the overlap fills in turn are only there when DeepSpeed really runs it.
        assert without.pop('buffers') == [1] and with_it.pop('buffers') == [2]
        assert with_it['during_backward'] >= 4 * case.get('gas', 1)
        assert with_it == without


@pytest.mark.parametrize('stage', [2, 3])
def test_the_gradient_norm_the_log_shows_is_the_one_clipping_uses(tmp_path, stage):
    """The norm of the mean gradient over every rank's shard, before the clip, and a step clipped to it."""
    case, results = run(tmp_path, stage=stage, gas=2, clip=0.05)
    expected, _, _, norms = reference(case)
    assert min(norms) > case['clip']
    for result in results:
        assert result['norms'] == pytest.approx(norms, rel=1e-4)
        assert_same_weights(result['weights'], expected, atol=1e-5)


@pytest.mark.parametrize('stage', [2, 3])
def test_a_learning_rate_set_on_the_wrapped_optimizer_is_the_one_stepped_with(tmp_path, stage):
    case, results = run(tmp_path, stage=stage, gas=2, halve_lr=True, steps=4)
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=1e-5)
    unhalved, _, _, _ = reference({**case, 'halve_lr': False})
    assert any(not torch.allclose(torch.tensor(expected[n]), torch.tensor(unhalved[n]), atol=1e-5) for n in expected)


@pytest.mark.parametrize('stage', [2, 3])
def test_a_frozen_base_with_a_trained_adapter(tmp_path, stage):
    case, results = run(tmp_path, stage=stage, frozen_base=True, adapter=True, gas=2)
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=1e-5)


@pytest.mark.parametrize('stage', [2, 3])
def test_a_bfloat16_base_with_a_float32_adapter(tmp_path, stage):
    """The usual LoRA run: the base weights are bfloat16 and the trained matrices float32."""
    case, results = run(tmp_path, stage=stage, frozen_base=True, adapter=True, gas=2, dtype='bfloat16')
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=2e-2)


def test_a_bfloat16_weight_with_a_float32_bias_trains_in_stage_2(tmp_path):
    """One flattened ZeRO group has one dtype: the mixed group is split by dtype and the gradients reduced in float32."""
    case, results = run(tmp_path, stage=2, mixed=True, gas=2)
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=2e-2)
    assert results[0]['losses'] == pytest.approx(results[1]['losses'])


@pytest.mark.parametrize('stage', [2, 3])
def test_a_resumed_run_ends_where_the_uninterrupted_run_ends(tmp_path, stage):
    saved = str(tmp_path / 'saved')
    straight_dir = tmp_path / 'straight'
    resumed_dir = tmp_path / 'resumed'
    for directory in (straight_dir, resumed_dir):
        directory.mkdir()
    common = dict(stage=stage, frozen_base=True, adapter=True, steps=4, gas=2)
    _, straight = run(straight_dir, save_to=saved, save_at=2, **common)
    files = json.loads((straight_dir / 'files.json').read_text())
    _, resumed = run(resumed_dir, resume_from=saved, **common)
    for a, b in zip(straight, resumed):
        assert_same_weights(b['weights'], a['weights'], atol=1e-6)
    assert any(name.endswith('optim_states.pt') for name in files), files
    print('checkpoint files', stage, files)


@pytest.mark.parametrize('stage', [2, 3])
def test_the_average_follows_the_weights_whether_or_not_they_are_sharded(tmp_path, stage):
    case, results = run(tmp_path, stage=stage, frozen_base=True, adapter=True, gas=2, ema=True)
    _, expected, _, _ = reference(case)
    assert results[1].get('ema', {}) == {}
    assert sorted(results[0]['ema']) == sorted(expected)
    for name, value in expected.items():
        assert torch.allclose(torch.tensor(results[0]['ema'][name]), torch.tensor(value), atol=1e-5), name


def test_the_sharded_average_follows_the_unsharded_one_with_a_start_step_and_an_update_interval(tmp_path):
    kwargs = {'start_step': 1, 'update_every': 2}
    ema = {}
    for stage in (2, 3):
        directory = tmp_path / str(stage)
        directory.mkdir()
        _, results = run(directory, stage=stage, frozen_base=True, adapter=True, gas=1, steps=5, ema=True, ema_kwargs=kwargs)
        ema[stage] = results
    assert ema[2][0]['ema_state'] == ema[3][0]['ema_state']
    assert ema[3][0]['ema_state'][1] > 0
    assert_same_weights(ema[3][0]['ema'], ema[2][0]['ema'], atol=1e-6)
    # A load changes the state on the rank that holds the average; sync makes it every rank's.
    assert ema[3][0]['ema_synced'] == ema[3][1]['ema_synced'] == [True, 7]


@pytest.mark.parametrize('checkpointing', [None, 'nonreentrant'])
@pytest.mark.parametrize('stage', [2, 3])
def test_peft_dora_layers_train_and_export_in_both_stages(tmp_path, stage, checkpointing):
    case, results = run(tmp_path, stage=stage, peft=True, gas=2, checkpointing=checkpointing, saver=True, ema=True,
                        optimizer='sgd')
    expected, shadow, _, _ = reference(case)
    assert any('lora_magnitude_vector' in name for name in expected)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=1e-5)
    trained = {name: values for name, values in expected.items() if name in shadow}

    def as_saved(values):
        # The names and shapes the exports use (utils/dora.py): no '.default', DoRA's magnitude as a column.
        from utils.dora import saved_key, saved_value
        out = {}
        for name, value in values.items():
            key = name.replace('.default', '')
            out[saved_key(key)] = saved_value(key, torch.tensor(value)).tolist()
        return out
    assert_same_weights(results[0]['saved'], as_saved(trained), atol=1e-5)
    assert_same_weights(results[0]['saved_ema'], as_saved(shadow), atol=1e-5)


@pytest.mark.parametrize('stage', [2, 3])
def test_the_real_saver_exports_the_adapter_and_its_average(tmp_path, stage):
    case, results = run(tmp_path, stage=stage, frozen_base=True, adapter=True, gas=2, ema=True, saver=True)
    expected, shadow, _, _ = reference(case)
    trained = {name: values for name, values in expected.items() if name in shadow}
    assert sorted(results[0]['saved']) == sorted(trained)
    assert_same_weights(results[0]['saved'], trained, atol=1e-5)
    assert_same_weights(results[0]['saved_ema'], shadow, atol=1e-5)


def test_a_read_that_fails_on_one_rank_does_not_leave_the_others_in_a_gather(tmp_path):
    _, results = run(tmp_path, stage=3, failing_read=True)
    assert results[0]['read_error'] == 'the host is out of memory'
    assert results[1]['read_error'] is None
    # Rank 0 stopped reading after the failure and kept gathering with the others.
    assert results[0]['reads'] == 2


@pytest.mark.parametrize('stage', [2, 3])
def test_a_save_reads_every_weight_on_data_parallel_rank_zero_only(tmp_path, stage):
    case, results = run(tmp_path, stage=stage, collect=True)
    expected, _, _, _ = reference(case)
    assert_same_weights(results[0]['collected'], expected, atol=1e-5)
    if stage == 3:
        assert all(value is None for value in results[1]['collected'].values())


@pytest.mark.parametrize('checkpointing', ['nonreentrant', 'reentrant'])
@pytest.mark.parametrize('stage', [2, 3])
def test_activation_checkpointing_gives_the_same_weights(tmp_path, stage, checkpointing):
    """The way train.py builds the module with activation_checkpointing on: each layer is recomputed in the backward
    pass, which ZeRO-3 must gather the layer's weights for a second time."""
    case, results = run(tmp_path, stage=stage, frozen_base=True, adapter=True, gas=2, checkpointing=checkpointing)
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=1e-5)


@pytest.mark.parametrize('stage, checkpointing', [(2, 'reentrant'), (3, 'nonreentrant')])
def test_a_run_goes_on_from_a_checkpoint_with_a_part_of_its_layers_checkpointed(tmp_path, stage, checkpointing):
    """activation_checkpointing_fraction, changed on resume, with an average of the weights."""
    common = dict(stage=stage, frozen_base=True, adapter=True, steps=4, gas=2, checkpointing=checkpointing, ema=True)
    saved = str(tmp_path / 'saved')
    for name in ('first', 'second'):
        (tmp_path / name).mkdir()
    case, first = run(tmp_path / 'first', fraction=0.5, save_to=saved, save_at=2, **common)
    _, second = run(tmp_path / 'second', fraction=0.2, resume_from=saved, **common)
    expected, shadow, _, _ = reference(case)
    count = len(first[0]['checkpointed'])
    assert first[0]['checkpointed'] == [i < (count + 1) // 2 for i in range(count)]
    assert second[1]['checkpointed'] == [i < 1 for i in range(count)]
    for result in first + second:
        assert_same_weights(result['weights'], expected, atol=1e-5)
    assert_same_weights(first[0]['ema'], {name: shadow[name] for name in first[0]['ema']}, atol=1e-5)


@pytest.mark.parametrize('stage', [2, 3])
def test_a_bfloat16_full_finetune_reduces_its_gradients_in_bfloat16(tmp_path, stage):
    """A full fine-tune: every weight bfloat16 and trained, the gradients reduced in bfloat16 (train.py's
    communication_data_type for it), the optimizer on float32 master weights."""
    case, results = run(tmp_path, stage=stage, dtype='bfloat16', gas=2, comm='bf16', optimizer='sgd')
    expected, _, _, _ = reference(case)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=3e-2)
    assert results[0]['losses'] == pytest.approx(results[1]['losses'])


@pytest.mark.parametrize('stage', [2, 3])
def test_an_evaluation_reads_the_trained_weights_without_changing_them(tmp_path, stage):
    case, results = run(tmp_path, stage=stage, frozen_base=True, adapter=True, gas=2, eval=True)
    expected, _, eval_loss, _ = reference(case)
    assert results[0]['eval'] == pytest.approx(eval_loss, rel=1e-4)
    assert results[1]['eval'] == pytest.approx(eval_loss, rel=1e-4)
    for result in results:
        assert_same_weights(result['weights'], expected, atol=1e-5)


def test_a_stage_2_checkpoint_loads_its_weights_on_another_number_of_gpus_without_the_optimizer(tmp_path):
    saved = str(tmp_path / 'saved')
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    common = dict(stage=2, frozen_base=True, adapter=True, steps=2, gas=2)
    _, trained = run(first, save_to=saved, save_at=2, **common)
    # Loaded by one GPU with the weights only: the run starts where the two-GPU run ended, and takes no step.
    _, resumed = run(second, resume_from=saved, world=1, reset_optimizer=True, **{**common, 'steps': 2})
    assert_same_weights(resumed[0]['weights'], trained[0]['weights'], atol=1e-6)
    # The float32 copies the optimizer steps are the loaded weights, not the ones the engine was built with.
    assert resumed[0]['master_matches']
    # The checkpoint tags, the pruning and the schedules count from it.
    assert resumed[0]['global_steps'] == 2


@pytest.mark.parametrize('dtype', ['float32', 'bfloat16'])
@pytest.mark.parametrize('stage', [2, 3])
def test_a_step_with_nan_on_one_rank_changes_nothing(tmp_path, stage, dtype):
    keys = {'stage': stage, 'dtype': dtype, **({'comm': 'bf16'} if dtype == 'bfloat16' else {})}
    ended = []
    for name, case in (('two', {'steps': 2}), ('three', {'steps': 3, 'poisoned_step': 2})):
        (tmp_path / name).mkdir()
        ended.append(run(tmp_path / name, **keys, **case)[1])
    assert math.isnan(ended[1][0]['losses'][-1])
    for before, after in zip(*ended):
        assert after['weights'] == before['weights']
