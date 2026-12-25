"""ZeRO-2 and ZeRO-3 training: a DeepSpeed engine without pipeline parallelism.

DeepSpeed's PipelineEngine refuses ZeRO-2 and ZeRO-3 ("incompatible with pipeline parallelism"), and train.py builds a
ManualPipelineModule for every model. With `[zero] stage = 2` or `3` the same module (the model's layers, run one
after the other, with the model's loss function and activation checkpointing) goes into a plain DeepSpeedEngine
instead: the data-parallel ranks shard the gradients and the optimizer state (stage 2) and the parameters too
(stage 3), and no rank holds a pipeline stage of its own.

ZeroEngine gives that engine the parts of PipelineEngine's interface the rest of the trainer reads: train_batch,
eval_batch, the grid, is_first_stage / is_last_stage (a single stage is both), the micro batch count.
"""

import contextlib

import deepspeed
import torch
import torch.distributed as dist
from deepspeed.runtime.engine import DeepSpeedEngine

from utils.common import ABOVE_THE_TABLES, warn_ignored
from utils.step_timing import phase

ZERO_STAGES = (2, 3)
KEY = 'zero'
DEFAULTS = {
    'stage': None,
    # Stage 2: the gradients are reduced while the backward pass runs. Stage 3: the parameters are fetched ahead of the layer
    # that needs them as well. None: what DeepSpeed runs a pipeline module with, false for stage 2 and true for stage 3.
    'overlap_comm': None,
    # MB of gradients (parameters, for the gathers of stage 3) moved by one collective.
    'reduce_bucket_size_mb': 200,
    'allgather_bucket_size_mb': 200,
    # Stage 3: MB of parameters fetched ahead of the layer that needs them, and the size (elements) under which a
    # parameter is kept whole on every rank instead of sharded.
    'prefetch_bucket_size_mb': 100,
    'param_persistence_threshold': 10000,
    # Stage 3: MB of whole parameters a GPU may hold at once, and how far back (MB of parameters fetched in between) a
    # parameter that was used is still kept for the next use. None: DeepSpeed's own limit, 1e9 elements each, so a
    # model with fewer elements than that is never released after its first use and stage 3 saves nothing on it.
    'max_live_parameters_mb': None,
    'max_reuse_distance_mb': None,
}
# The optimizers whose step on a flat slice of the parameters is the step on the parameters: ZeRO hands the
# optimizer one-dimensional slices of the gradients, so a step that reads a parameter's shape or its norm (Muon,
# Adafactor's factored statistics, a per-tensor trust ratio) would compute something else.
ELEMENTWISE_OPTIMIZERS = ('adamw', 'adamw_optimi', 'sgd', 'adamw8bit', 'adamw8bitkahan', 'lion')

# Options of the optimizers above that look at a whole tensor (clipping to a percentile of its gradient norms,
# its update norm, gradient centralization and normalisation): off under ZeRO, with a warning.
PER_TENSOR_OPTIMIZER_OPTIONS = {'percentile_clipping': 100, 'max_unorm': 0.0, 'use_gc': False, 'adanorm': False, 'stabilize': False}


def is_partitioned(p):
    """True for a parameter ZeRO-3 shards: its .data is empty until it is gathered."""
    return hasattr(p, 'ds_id')


def gathered(params, modifier_rank=None):
    """Context in which the ZeRO-3 parameters among `params` hold their full values on every rank (a collective:
    every rank must enter it with the same list). Does nothing for ordinary parameters. With modifier_rank, what
    that rank writes to them is kept (and broadcast) when the context ends."""
    partitioned = [p for p in params if is_partitioned(p)]
    if not partitioned:
        return contextlib.nullcontext()
    return deepspeed.zero.GatheredParameters(partitioned, modifier_rank=modifier_rank)


class ZeroEngine(DeepSpeedEngine):
    """A DeepSpeedEngine over a one-stage ManualPipelineModule, with the pipeline engine's batch interface."""

    is_pipe_parallel = False
    is_data_parallel = True
    num_stages = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The module's own topology: one pipeline stage, every rank a data-parallel replica of it.
        self.grid = self.module.mpu()
        # What PipelineEngine does after its own init: without it the module does not know which layer blocks
        # activation checkpointing covers, and its forward runs none of them.
        self.module._precompute_checkpointable_values()
        self.dp_world_size = self.grid.get_data_parallel_world_size()
        self.agg_additional_losses = None

    @property
    def micro_batches(self):
        return self.gradient_accumulation_steps()

    def is_first_stage(self):
        return True

    def is_last_stage(self):
        return True

    def reset_activation_shape(self):
        pass

    def _take_model_step(self, *args, **kwargs):
        # The ZeRO optimizer reduces, clips (gradient_clipping of the config) and steps the shards itself, so the
        # step that reads each parameter's .grad (utils/patches.py: the non-finite guard, the loss scaler, the
        # measured norm) has nothing to read here. The norm it computed is the one for the log.
        step = DeepSpeedEngine._take_model_step
        getattr(step, 'deepspeed_original', step)(self, *args, **kwargs)
        norm = getattr(self.optimizer, '_global_grad_norm', None)
        if getattr(self, 'measure_grad_norm', False) and norm is not None:
            self.last_grad_norm = torch.as_tensor([float(norm)])

    def _load_micro_batch(self, batch):
        """(inputs, labels) of one micro batch on this rank's device, as PipelineEngine's LoadMicroBatch does."""
        features, labels = batch
        if torch.is_tensor(features):
            inputs = features.clone().detach().to(self.device)
        else:
            inputs = tuple(x.clone().detach().to(self.device) for x in features)
        if torch.is_tensor(labels):
            labels = labels.to(self.device)
        elif isinstance(labels, (tuple, list)):
            labels = tuple(x.to(self.device).detach() for x in labels)
        return inputs, labels

    def _mean_over_data_parallel(self, loss):
        loss = loss.detach().float().clone()
        dist.all_reduce(loss, group=self.grid.get_data_parallel_group())
        return loss / self.dp_world_size

    def train_batch(self, data_iter):
        """One optimizer step over gradient_accumulation_steps micro batches pulled from data_iter. Returns the loss
        averaged over them and over the data-parallel ranks."""
        if not torch.is_grad_enabled():
            raise RuntimeError('train_batch() requires gradients enabled. Use eval_batch() instead.')
        self.module.train()
        total = None
        steps = self.gradient_accumulation_steps()
        for _ in range(steps):
            with phase('inputs'):
                inputs, labels = self._load_micro_batch(next(data_iter))
            with phase('forward'):
                outputs = self(inputs)
                loss = self.module.loss_fn(outputs, labels)
            if not isinstance(loss, torch.Tensor):
                raise TypeError(f'the loss function returned {type(loss).__name__}, a tensor is needed with ZeRO')
            total = loss.detach().float() if total is None else total + loss.detach().float()
            with phase('backward'):
                self.backward(loss)
            with phase('optimizer'):
                self.step()
        with torch.no_grad(), phase('reduce'):
            return self._mean_over_data_parallel(total / steps)

    def eval_batch(self, data_iter, return_logits=False, compute_loss=True, reduce_output='avg', bcast_loss=True,
                   num_micro_batches=None):
        """The module's loss (compute_loss) or outputs over num_micro_batches micro batches, without gradients."""
        self.module.eval()
        count = self.gradient_accumulation_steps() if num_micro_batches is None else num_micro_batches
        results = []
        with torch.no_grad():
            for _ in range(count):
                inputs, labels = self._load_micro_batch(next(data_iter))
                outputs = self(inputs)
                results.append(self.module.loss_fn(outputs, labels).detach().float() if compute_loss else outputs)
        if not compute_loss:
            return results
        loss = torch.stack(results).mean()
        return self._mean_over_data_parallel(loss) if bcast_loss else loss


def zero_stage(config):
    """2, 3, or None when the run has no [zero] table."""
    table = config.get(KEY)
    return None if table is None else table['stage']


def apply_zero_config_defaults(config):
    """Validate the [zero] table and fill in its defaults; a no-op when it is absent. Everything the table cannot
    work with is ignored with a warning (a pipeline layout, gradient release, features that edit the weights or keep a
    copy of them), except what has no fallback and is refused: an optimizer that needs whole parameters and float16
    compute's loss scale."""
    if KEY not in config:
        return
    table = config[KEY]
    if not isinstance(table, dict):
        raise ValueError(f'[{KEY}] must be a table, got {table!r}')
    unknown = sorted(set(table) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'[{KEY}]: unknown option(s) {unknown}; the options are {sorted(DEFAULTS)}. {ABOVE_THE_TABLES}')
    table = {**DEFAULTS, **table}
    if table['stage'] not in ZERO_STAGES:
        raise ValueError(f'[{KEY}] stage must be 2 (gradients and optimizer state sharded) or 3 (the parameters too), '
                         f'got {table["stage"]!r}')
    if table['overlap_comm'] is not None and not isinstance(table['overlap_comm'], bool):
        raise ValueError(f'[{KEY}] overlap_comm must be true or false, got {table["overlap_comm"]!r}')
    for name in ('reduce_bucket_size_mb', 'allgather_bucket_size_mb', 'prefetch_bucket_size_mb'):
        if isinstance(table[name], bool) or not isinstance(table[name], (int, float)) or table[name] <= 0:
            raise ValueError(f'[{KEY}] {name} must be a positive number, got {table[name]!r}')
    for name in ('max_live_parameters_mb', 'max_reuse_distance_mb'):
        value = table[name]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
            raise ValueError(f'[{KEY}] {name} must be a positive number (or left out), got {value!r}')
    threshold = table['param_persistence_threshold']
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError(f'[{KEY}] param_persistence_threshold must be a whole number >= 0, got {threshold!r}')
    config[KEY] = table
    stage = table['stage']

    if config['pipeline_stages'] != 1:
        warn_ignored(f'pipeline_stages = {config["pipeline_stages"]} is ignored with [{KEY}]: DeepSpeed has no ZeRO-2 or '
                     'ZeRO-3 with pipeline parallelism, so every GPU is a data-parallel rank and ZeRO shards the '
                     'training state across them (pipeline_stages = 1).')
        config['pipeline_stages'] = 1
    optimizer = config.get('optimizer', {})
    if optimizer.get('gradient_release', False):
        warn_ignored(f'[optimizer] gradient_release is ignored with [{KEY}]: it steps each parameter during the backward '
                     'pass, which ZeRO does not do (it steps after the gradients are reduced).')
        optimizer['gradient_release'] = False
    optimizer_type = optimizer.get('type', '').lower()
    if optimizer_type and optimizer_type not in ELEMENTWISE_OPTIMIZERS:
        raise ValueError(f"[{KEY}]: [optimizer] type = '{optimizer.get('type')}' needs whole parameters (their "
                         'shape or norm), and ZeRO gives the optimizer slices of the flattened gradients. Use one of '
                         f'{", ".join(ELEMENTWISE_OPTIMIZERS)}.')
    for option, off in PER_TENSOR_OPTIMIZER_OPTIONS.items():
        if option in optimizer and optimizer[option] != off:
            warn_ignored(f'[optimizer] {option} is ignored with [{KEY}]: it works on a whole parameter, and ZeRO gives '
                         'the optimizer slices of the flattened gradients.')
            optimizer[option] = off
    if config.get('loss_scale') is not None:
        raise ValueError(f'[{KEY}] cannot scale the loss of a float16 compute run ([model] compute_dtype = '
                         '"float16"): its loss scaler unscales the gradients of whole parameters. Use bfloat16.')
    if config.get('blocks_to_swap', 0):
        warn_ignored(f'blocks_to_swap is ignored with [{KEY}]: block swapping moves whole blocks between the GPU and '
                     'the CPU, and ZeRO shards the weights across the GPUs instead.')
        config['blocks_to_swap'] = 0
    if config.get('skip_nonfinite_steps'):
        warn_ignored(f'skip_nonfinite_steps is ignored with [{KEY}]: DeepSpeed itself leaves out a '
                     'step whose gradient has a NaN or inf in it.')
        config['skip_nonfinite_steps'] = False
    if 'outlier_decay' in config:
        warn_ignored(f'[outlier_decay] is ignored with [{KEY}]: it edits the weights, which ZeRO keeps as shards of a '
                     'full-precision copy that the edit would not reach.')
        del config['outlier_decay']
    if config.get('weight_decay_target', 'zero') != 'zero' or config.get('weight_decay_to_one', ''):
        warn_ignored(f'weight_decay_target / weight_decay_to_one are ignored with [{KEY}]: they edit the weights '
                     '(see outlier_decay).')
        config['weight_decay_target'] = 'zero'
        config['weight_decay_to_one'] = ''
    adapter = config.get('adapter')
    if adapter and adapter.get('oplora'):
        warn_ignored(f'[adapter] oplora is ignored with [{KEY}]: it projects the adapter weights after each step '
                     '(see outlier_decay).')
        adapter['oplora'] = False
    fp8 = config.get('fp8_training')
    if stage == 3 and isinstance(fp8, dict):
        if fp8.get('weights', 'dequantize') == 'direct':
            warn_ignored(f'[fp8_training] weights = "direct" is ignored with [{KEY}] stage 3: the weights are sharded '
                         'across the GPUs in the model dtype.')
            fp8['weights'] = 'dequantize'
        if fp8.get('cache_frozen_weights'):
            warn_ignored(f'[fp8_training] cache_frozen_weights is ignored with [{KEY}] stage 3: the weights are '
                         'gathered for each layer and released after it.')
            fp8['cache_frozen_weights'] = False
    if stage == 3 and 'ema_decay' in config and config.get('ema_device') == 'gpu':
        warn_ignored(f'ema_device = "gpu" is ignored with [{KEY}] stage 3: the average is kept whole by one GPU, which '
                     'for a full fine-tune is a copy of the whole model there, and the weights are sharded to avoid '
                     'that. The average lives on the CPU (ema_device = "cpu").')
        config['ema_device'] = 'cpu'
    if config.get('log_update_norm'):
        warn_ignored(f'log_update_norm is ignored with [{KEY}]: the size of the step is not read from sharded weights.')
        config['log_update_norm'] = False


FLOAT8_DTYPES = tuple(getattr(torch, name) for name in dir(torch) if name.startswith('float8'))


def communication_data_type(parameters):
    """DeepSpeed's name for the dtype the gradients are reduced in: the dtype of the trained parameters when they share
    one (the adapter's, or the model's for a full fine-tune), float32 when they do not."""
    dtypes = {p.dtype for p in parameters}
    if len(dtypes) == 1:
        return {torch.bfloat16: 'bf16', torch.float16: 'fp16'}.get(next(iter(dtypes)), 'fp32')
    return 'fp32'


def split_groups_by_dtype(param_groups):
    """The param groups with each split into one group per parameter dtype: ZeRO flattens a group into one buffer,
    which has one dtype (stage 2 would promote the bfloat16 members to float32, stage 3 stops on an assertion). The
    groups keep their settings, so the optimizer steps the same."""
    split = []
    for group in param_groups:
        by_dtype = {}
        for p in group['params']:
            by_dtype.setdefault(p.dtype, []).append(p)
        if len(by_dtype) <= 1:
            split.append(group)
            continue
        split.extend({**group, 'params': params} for params in by_dtype.values())
    return split


def param_group_layout(module, optimizer):
    """The module's parameter names in each of the optimizer's groups, in order, for the checkpoint to carry."""
    names = {id(p): name for name, p in module.named_parameters()}
    return [[names[id(p)] for p in group['params']] for group in optimizer.param_groups]


def check_shardable(module, stage, parameters=()):
    """What stage 3 cannot shard, refused with the way round instead of an assertion deep in DeepSpeed. It all-gathers
    each layer's weights, and a float8 weight (a frozen base kept in float8) has no gather on the process group backends
    tested here (gloo: "Invalid scalar type"). It also packs the partitions of every trained parameter into one buffer,
    which has one dtype."""
    if stage != 3:
        return
    for name, p in module.named_parameters():
        if p.dtype in FLOAT8_DTYPES:
            raise ValueError(f'[zero] stage = 3 shards every weight across the GPUs, and {name} is {p.dtype} (the base '
                             'weights kept in float8): there is no all-gather of float8 weights to rely on. Use [zero] '
                             'stage = 2, which keeps the base replicated (a float8 base is small), or keep the base in '
                             'bfloat16 ([model] transformer_dtype).')
    dtypes = {p.dtype for p in parameters}
    if len(dtypes) > 1:
        names = ', '.join(sorted(str(d) for d in dtypes))
        raise ValueError(f'[zero] stage = 3 needs the trained parameters to share one dtype, and these are {names}. '
                         'Use [zero] stage = 2 (which trains each dtype in its own group), or give the model one dtype '
                         '([model] dtype, or [adapter] dtype for a LoRA).')


def restore_counters(engine, client_state):
    """After a load_module_only load: DeepSpeed leaves global_steps, global_samples and skipped_steps at 0 then and puts
    the saved ones among the client state. The checkpoint tags (global_step<N>), the pruning and the models that read
    the step all count from global_steps."""
    engine.global_steps = client_state['global_steps']
    engine.global_samples = client_state.get('global_samples', engine.global_steps * engine.train_batch_size())
    engine.skipped_steps = client_state.get('skipped_steps', 0)


DTYPE_NAMES = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}


def bucket_elements(megabytes, element_bytes):
    """DeepSpeed counts its bucket sizes in elements: the number of elements that make `megabytes` in a buffer of the
    communication dtype (an even number, as stage 2 asks)."""
    elements = int(megabytes * 1024 * 1024) // element_bytes
    return max(2, elements - elements % 2)


def overlaps(table):
    return table['stage'] == 3 if table['overlap_comm'] is None else table['overlap_comm']


def zero_optimization_config(table, element_bytes=4):
    """The DeepSpeed `zero_optimization` section of a validated [zero] table. `element_bytes`: size of one element of
    the communication dtype (communication_data_type), which the *_bucket_size_mb options are megabytes of."""
    section = {
        'stage': table['stage'],
        # Stage 2: create_engine switches it on, DeepSpeed would not for a pipeline module.
        'overlap_comm': table['stage'] == 3 and overlaps(table),
        'contiguous_gradients': True,
        'reduce_bucket_size': bucket_elements(table['reduce_bucket_size_mb'], element_bytes),
        'allgather_bucket_size': bucket_elements(table['allgather_bucket_size_mb'], element_bytes),
    }
    if table['stage'] == 3:
        section['stage3_prefetch_bucket_size'] = bucket_elements(table['prefetch_bucket_size_mb'], element_bytes)
        section['stage3_param_persistence_threshold'] = table['param_persistence_threshold']
        if table['max_live_parameters_mb'] is not None:
            section['stage3_max_live_parameters'] = bucket_elements(table['max_live_parameters_mb'], element_bytes)
        if table['max_reuse_distance_mb'] is not None:
            section['stage3_max_reuse_distance'] = bucket_elements(table['max_reuse_distance_mb'], element_bytes)
    return section


def create_engine(args, module, ds_config, optimizer, parameters, table=None):
    """The ZeroEngine over `module` (a one-stage pipeline module). `optimizer` is train.py's get_optimizer: the engine
    calls it on `parameters` before it shards them (building the optimizer first and partitioning after is the one
    order DeepSpeed supports for stage 3). `table`: the validated [zero] table, whose megabyte bucket sizes are turned
    into elements of the communication dtype.

    The communication dtype and the checks on the trained parameters are those of the parameters the built optimizer
    holds: get_param_groups freezes the groups with a learning rate of 0 after `parameters` was taken."""
    from deepspeed.runtime.config import DeepSpeedConfig
    # DeepSpeed's samples/sec line, which waits for the GPU twice per micro batch; train/samples_per_sec costs nothing.
    ds_config = {**ds_config, 'timers': {'throughput': {'enabled': False}}}
    stage = ds_config.get('zero_optimization', {}).get('stage', 0)
    dtype_name = ds_config.setdefault('communication_data_type', communication_data_type(parameters))
    if table is not None:
        ds_config['zero_optimization'] = zero_optimization_config(table, torch.finfo(DTYPE_NAMES[dtype_name]).bits // 8)
    check_shardable(module, stage)
    config_class = DeepSpeedConfig(ds_config, None)

    def build_optimizer(model_parameters):
        built = optimizer(model_parameters)
        trained = [p for group in getattr(built, 'param_groups', []) for p in group['params']]
        if trained:
            check_shardable(module, stage, trained)
            name = communication_data_type(trained)
            config_class.communication_data_type = DTYPE_NAMES[name]
            if table is not None:
                section = zero_optimization_config(table, torch.finfo(DTYPE_NAMES[name]).bits // 8)
                config_class.zero_config.reduce_bucket_size = section['reduce_bucket_size']
                config_class.zero_config.allgather_bucket_size = section['allgather_bucket_size']
                if stage == 3:
                    config_class.zero_config.prefetch_bucket_size = section['stage3_prefetch_bucket_size']
                    if 'stage3_max_live_parameters' in section:
                        config_class.zero_config.max_live_parameters = section['stage3_max_live_parameters']
                    if 'stage3_max_reuse_distance' in section:
                        config_class.zero_config.max_reuse_distance = section['stage3_max_reuse_distance']
        return built

    # Without ZeRO (stage 0, the baseline tools/zero_smoke_test.py compares with) DeepSpeed all-reduces the gradients
    # itself, on the data-parallel group of the module's grid.
    engine = ZeroEngine(args=args, model=module, optimizer=build_optimizer, model_parameters=parameters, config=ds_config,
                        config_class=config_class, mpu=None if stage > 0 else module.mpu(), dist_init_required=False)
    if stage == 2:
        # DeepSpeed skips a step with a NaN or inf in its gradient in stage 3, and in stage 2 only below bfloat16: one such step
        # makes every weight NaN.
        engine.optimizer.check_grad_overflow = True
        # DeepSpeed switches the overlap off for every PipelineModule: with more than one stage its engine reduces the gradients
        # itself, after the backward pass. This module has one stage and the backward pass of the plain engine.
        engine.optimizer.overlap_comm = table is not None and overlaps(table)
    return engine
