import argparse
import copy
import os
import wandb
import shutil
import sys
import time
import random
import json
import inspect
import gc
from pathlib import Path

import toml
import deepspeed
from deepspeed import comm as dist
from deepspeed.runtime.pipe import module as ds_pipe_module
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import multiprocess as mp
import numpy as np

from utils import dataset as dataset_util
from utils import attention as attention_util
from utils import batch_device
from utils import fp8_training
from utils import startup_timing
from utils import node_check
from utils import rank_watch
from utils import stop_signal
from utils import preview
from utils import step_timing as step_timeline
from utils import common
from utils.common import is_main_process, get_rank, DTYPE_MAP, empty_cuda_cache, all_ok, serialized_per_node, warn_ignored
import utils.saver
from utils.isolate_rng import isolate_rng, same_random_numbers
from utils.text_encoding import check_text_encoder_batch_size, text_encoding_for
from utils.vae_on_the_fly import VaeOnTheFly, encodes_vae_in_loader
from utils.patches import apply_patches
from utils.unsloth_utils import unsloth_checkpoint
from utils.pipeline import ManualPipelineModule, apply_checkpointing_fraction_defaults, steps_between_micro_batches
from utils import memory_partition
from utils.placement import DEFAULT_PLACEMENT, check_placement, stage_of_rank, straddling_note
from utils.placement import local_world_size as gpus_per_node
from utils.dora import apply_dora_config_defaults, check_model_dtypes as check_dora_model_dtypes
from utils.oplora import OPLoRAProjector, apply_oplora_config_defaults
from utils.outlier_decay import OutlierDecay, apply_outlier_decay_config_defaults
from utils.step_guard import NonFiniteGuard, apply_step_guard_config_defaults
from utils.loss_scale import (LossScaler, apply_loss_scale_config_defaults, compute_dtype_of, default_adapter_dtype,
                              refuse_compute_dtype_off_moss)
from utils.weight_decay_target import (WeightDecayTarget, apply_weight_decay_target_config_defaults,
                                       restore_optimizer_decay, weight_decay_target_active)
from utils.lr_schedule import create_lr_scheduler, validate_min_ratio
from utils.stream_loss import refuse_stream_loss_off_moss
from utils.loop import config as loop_config
from utils.loop import files as loop_files
from utils.loop import measure as loop_measure
from utils.loop.run import LoopRun
from utils import model_teacher
from utils.rl import config as rl_config
from utils.rl.objectives import RLLoss
from utils.rl.run import RLRun
from utils.rl.source import PromptLoader
from utils.turbo import config as turbo_config
from utils.turbo.losses import TurboLoss
from utils.turbo.run import TurboRun
from utils.adapter_merge import parse_merge_adapters
from utils import zero_engine
from utils.checkpoint_layout import (check_checkpoint_files, check_checkpoint_layers, check_zero_checkpoint_files,
                                     check_zero_param_groups,
                                     shift_checkpoint_layers, zero_optimizer_ranks)
from utils.lora_plus import NAME as LORA_PLUS, apply_lora_plus_config_defaults, lora_plus_active, split_lora_plus_groups
from utils.param_groups import check_resumed_param_groups, group_names, split_2d_param_groups
from utils.ema import GatheredParameterEMA, ParameterEMA, apply_ema_config_defaults, load_ema_checkpoint, load_ema_weights
from utils.optimizer_factory import resolve_optimizer_class, step_alike
from utils.step_stats import LossAverage, StepStats, step_timing, write_scalars
from utils.step_timing import phase
from utils.pipeline_optim import (DummyOptimizer, check_pipeline_optimizer, check_prodigy_learning_rates,
                                  pipeline_collective, sync_prodigy)

# needed for broadcasting Queue in dataset.py
mp.current_process().authkey = b'afsaskgfdjh4'

wandb_enable = False

TIMESTEP_QUANTILES_FOR_EVAL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

parser = argparse.ArgumentParser()
parser.add_argument('--config', help='Path to TOML configuration file.')
parser.add_argument('--local_rank', type=int, default=-1,
                    help='local rank passed from distributed launcher')
parser.add_argument('--resume_from_checkpoint', nargs='?', const=True, default=None,
                    help='resume training from checkpoint. If no value is provided, resume from the most recent checkpoint. If a folder name is provided, resume from that specific folder.')
parser.add_argument('--reset_dataloader', action='store_true', help='Start dataloader from scratch when resuming from checkpoint, i.e. only load the optimizer states.')
parser.add_argument('--reset_optimizer', action='store_true')
parser.add_argument('--reset_optimizer_params', action='store_true')
parser.add_argument('--regenerate_cache', action='store_true', default=None, help='Force regenerate cache (or regenerate_cache = true in the config).')
parser.add_argument('--cache_only', action='store_true', help='Cache model inputs then exit.')
parser.add_argument('--metadata_only', action='store_true', help='Scan the datasets, group them into buckets and cache that metadata, print the files per bucket, then exit. No latents or text embeddings: neither the VAE nor a text encoder runs.')
parser.add_argument('--cache_status', action='store_true', help='Print how many files of each dataset directory (and bucket) have their latents and text embeddings cached, then exit. Reads what is cached, also from a run that was interrupted or is still caching (rows it has not committed yet are not counted); encodes and writes no latents or text embeddings. Combine with --trust_cache to skip the metadata scan, e.g. while another run is caching.')
parser.add_argument('--trust_cache', action='store_true', help='Trust source metadata in the legacy cache workflow. Snapshot mode reuses sources automatically and always applies current caption configuration profiles.')
parser.add_argument('--nan_check', action='store_true', help='Stop at the first NaN/inf in a layer output, gradient, loss or weight, and report the layer, step and images. Slow; for debugging.')
parser.add_argument('--i_know_what_i_am_doing', action='store_true', help="Skip certain checks and overrides. You may end up using settings that won't work.")
parser.add_argument('--master_port', type=int, default=None,
                    help="Master port for distributed training (default: the launcher's MASTER_PORT, else 29500)")
parser.add_argument('--dump_dataset', type=Path, default=None, help='Decode cached latents and dump the dataset to this directory.')
parser.add_argument('--test_sample', action='store_true', help='Generate and write an image to example.png and then quit.')
parser.add_argument('--loop_measure', type=Path, default=None, help='Measure looped versions of the model and quit (tools/loop_measure.py passes it).')
parser = deepspeed.add_config_arguments(parser)
args = parser.parse_args()


# Monkeypatch this so it counts all layer parameters, not just trainable parameters.
# This helps it divide the layers between GPUs more evenly when training a LoRA.
def _count_all_layer_params(self):
    param_counts = [0] * len(self._layer_specs)
    for idx, layer in enumerate(self._layer_specs):
        if isinstance(layer, ds_pipe_module.LayerSpec):
            l = layer.build()
            param_counts[idx] = sum(p.numel() for p in l.parameters())
        elif isinstance(layer, nn.Module):
            param_counts[idx] = sum(p.numel() for p in layer.parameters())
    return param_counts
ds_pipe_module.PipelineModule._count_layer_params = _count_all_layer_params


def set_config_defaults(config):
    # Force the user to set this. If we made it a default of 1, it might use a lot of disk space.
    common.require_save_interval(config)

    config.setdefault('pipeline_stages', 1)
    check_placement(config.get('pipeline_placement', DEFAULT_PLACEMENT))
    memory_partition.check_partition_config(config)
    if 'optimizer' in config:
        check_pipeline_optimizer(config['optimizer']['type'], config['pipeline_stages'])
    config.setdefault('activation_checkpointing', False)
    config.setdefault('reentrant_activation_checkpointing', False)
    if config['activation_checkpointing'] == 'unsloth':
        config['reentrant_activation_checkpointing'] = True
    config.setdefault('warmup_steps', 0)
    utils.saver.check_retention_settings(config)
    utils.saver.check_local_folder(config)
    if not isinstance(config.setdefault('save_on_sigterm', True), bool):
        raise ValueError(f'save_on_sigterm must be true or false, got {config["save_on_sigterm"]!r}')
    if 'save_dtype' in config:
        config['save_dtype'] = DTYPE_MAP[config['save_dtype']]

    model_config = config['model']
    if model_config.get('type') != 'moss_image' and 'max_reference_tokens' in model_config:
        warn_ignored("[model] max_reference_tokens is ignored: it is a key of type = 'moss_image'.")
    refuse_compute_dtype_off_moss(model_config)
    model_dtype_str = model_config['dtype']
    model_config['dtype'] = DTYPE_MAP[model_dtype_str]
    if transformer_dtype := model_config.get('transformer_dtype', None):
        model_config['transformer_dtype'] = DTYPE_MAP[transformer_dtype]
    if diffusion_model_dtype := model_config.get('diffusion_model_dtype', None):
        model_config['diffusion_model_dtype'] = DTYPE_MAP[diffusion_model_dtype]
    model_config.setdefault('guidance', 1.0)

    # [loop]: a model whose blocks run several times (utils/loop). First: it is a distillation, which puts [adapter], [rl] and
    # [turbo] aside and sets up [teacher] and the checkpointing the others read.
    loop_config.apply_loop_config_defaults(config)
    loop_files.refuse_looped_files(config)

    if 'adapter' in config:
        adapter_config = config['adapter']
        adapter_type = adapter_config['type']
        if 'alpha' in adapter_config:
            raise NotImplementedError(
                'This script forces alpha=rank to make the saved adapter format simpler and more predictable with downstream inference programs. Please remove alpha from the config.'
            )
        adapter_config['alpha'] = adapter_config['rank']
        adapter_config.setdefault('dtype', default_adapter_dtype(model_config | {'dtype': model_dtype_str}))
        adapter_config['dtype'] = DTYPE_MAP[adapter_config['dtype']]

        apply_dora_config_defaults(adapter_config)
        check_dora_model_dtypes(adapter_config, model_config)
        apply_lora_plus_config_defaults(config)
        # per-adapter defaults
        if adapter_config['type'] == 'lora':
            adapter_config.setdefault('dropout', 0.0)
        elif adapter_config['type'] == 'lokr':
            adapter_config.setdefault('decompose_factor', -1)
            adapter_config.setdefault('rank_dropout', 0.0)
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')

        # OPLoRA projects each LoRA update onto the orthogonal complement of the base
        # weight's top-k singular subspace, so the base model's dominant directions are
        # preserved. Validation and defaults live in utils.oplora so they can be
        # unit-tested without importing the training stack.
        apply_oplora_config_defaults(adapter_config)

    # EMA of the trained weights (utils/ema.py): validated here so a typo fails before any
    # model is loaded.
    apply_ema_config_defaults(config)
    preview.apply_preview_config_defaults(config)

    # Outlier decay of the base weights of a full fine-tune (utils/outlier_decay.py); refused
    # next to an [adapter].
    apply_outlier_decay_config_defaults(config)

    # Float16 compute (MOSS-Image compute_dtype = 'float16'): the loss scale, which needs the non-finite step
    # guard to drop the steps whose gradient overflows (utils/loss_scale.py).
    apply_loss_scale_config_defaults(config)

    # Distillation into a few-step model (utils/turbo/run.py). It takes [teacher] for itself and puts [rl] aside.
    turbo_config.apply_turbo_config_defaults(config)

    # Reinforcement learning on the model's own images (utils/rl/run.py). Before the settings below, some of which it puts
    # aside.
    rl_config.apply_rl_config_defaults(config)

    # Distillation toward a frozen teacher for every model but MOSS-Image and anima_refiner, which read their own
    # [teacher] (utils/model_teacher.py).
    # (parsed again in __main__, which prints its warnings once the process group exists.)
    model_teacher.parse_model_teacher_config(config)

    # [model] merge_adapters: every entry has to exist now, not after the dataset is cached.
    parse_merge_adapters((config.get('model') or {}).get('merge_adapters'), must_exist=True)

    # Skipping optimizer steps whose gradient is NaN or inf (utils/step_guard.py); off by default.
    apply_step_guard_config_defaults(config)

    # Weight decay toward the launch weights, or toward 1 for named tensors (utils/weight_decay_target.py).
    apply_weight_decay_target_config_defaults(config)

    # Fail before any model is loaded, not when the scheduler is built.
    validate_min_ratio(config.get('lr_scheduler_min_ratio'), config.get('lr_scheduler', 'constant'),
                       config.get('force_constant_lr'))
    refuse_stream_loss_off_moss(config['model'])

    config.setdefault('logging_steps', 1)
    # The size of each step's change to the weights (utils/step_stats.py): on by default for an
    # adapter. It keeps a copy of the trained weights through the step, which for a full fine-tune
    # is as large as they are.
    config.setdefault('log_update_norm', 'adapter' in config)
    if not isinstance(config['log_update_norm'], bool):
        raise ValueError(f"log_update_norm must be true or false, got {config['log_update_norm']!r}")
    # train/loss_avg: the loss averaged over this many steps, which shows the trend one step's
    # loss hides.
    config.setdefault('loss_average_steps', 100)
    if type(config['loss_average_steps']) is not int or config['loss_average_steps'] < 1:
        raise ValueError(f"loss_average_steps must be a whole number of steps, at least 1, got {config['loss_average_steps']!r}")
    # Several nodes share dataset caching out by bucket, each node on its own GPUs (utils/dataset.py
    # DatasetManager.cache). Off, global rank 0's node caches everything while the others wait.
    config.setdefault('multi_node_caching', True)
    if not isinstance(config['multi_node_caching'], bool):
        raise ValueError(f"multi_node_caching must be true or false, got {config['multi_node_caching']!r}")
    # Caching: MB of results queued for the thread that writes them, and how often (seconds) each
    # GPU rank prints where its time went; checked here so a typo fails before any model loads.
    config['caching_write_queue_mb'], config['caching_report_seconds'] = dataset_util.caching_progress_settings(config)
    check_text_encoder_batch_size(config)
    config.setdefault('eval_datasets', [])
    config.setdefault('eval_gradient_accumulation_steps', 1)
    config.setdefault('eval_every_n_steps', None)
    config.setdefault('eval_every_n_epochs', None)
    config.setdefault('eval_every_n_examples', None)
    config.setdefault('eval_before_first_step', True)
    config.setdefault('compile', False)
    # [model] attention: 'sdpa', 'flash3' or 'flash4' (FlashAttention-3 / -4); checked before anything loads.
    attention_util.attention_setting(config)
    # prepare_inputs_on, dataloader_pin_memory: where a batch becomes the inputs of a step (utils/batch_device.py).
    batch_device.apply_batch_device_config_defaults(config)
    # [fp8_training]: fp8 GEMMs (and optionally attention) through Transformer Engine (utils/fp8_training.py).
    fp8_training.apply_fp8_training_config_defaults(config)
    config.setdefault('x_axis_examples', False)
    step_timeline.check_setting(config)
    # [zero] stage = 2 or 3: DeepSpeed ZeRO (utils/zero_engine.py). Last: it ignores what the others set up and cannot work with.
    zero_engine.apply_zero_config_defaults(config)
    # After it, which can change pipeline_stages and gradient_release.
    apply_checkpointing_fraction_defaults(config)


def steps_of_examples(key, examples, global_batch_size):
    if examples < global_batch_size:
        warn_ignored(f'{key} = {examples} is less than the {global_batch_size} examples of one step: it is done after every step.')
    return max(examples // global_batch_size, 1)


def make_looped(loop, model):
    """The conversion can fail on one rank alone (its file): every rank hears of it."""
    error = None
    try:
        loop.convert(model)
    except Exception as e:
        error = e
    all_ok(error)


def print_model_info(model):
    if not is_main_process():
        return
    print(model)
    for name, module in model.named_modules():
        print(f'{type(module)}: {name}')
        for pname, p in module.named_parameters(recurse=False):
            print(pname)
            print(p.dtype)
            print(p.device)
            print(p.requires_grad)
            print()


# Need to preload all micro batches since pulling from the dataloader sends the label from the
# first stage to the last. Can't do that during the train or inference pipeline schedule execution
# because it conflicts with the send / recv steps.
def get_micro_batches_for_step(dataloader, engine, num_micro_batches=None):
    """The step's micro batches [(features, label)] on the first and last stage, None on the stages between."""
    num_micro_batches = num_micro_batches or engine.micro_batches
    if not (engine.is_first_stage() or engine.is_last_stage()):
        return None
    dataloader_iter = iter(dataloader)
    return [next(dataloader_iter) for _ in range(num_micro_batches)]


def get_data_iterator_for_step(dataloader, engine, num_micro_batches=None):
    return hand_over(get_micro_batches_for_step(dataloader, engine, num_micro_batches))


def hand_over(items):
    """The iterator the engine takes a step's micro batches from, each let go of once it is used: that frees
    what it has for itself, like the teacher's output, and with the last one the batch they are views of."""
    return None if items is None else batch_device.drain(items)


def evaluate_single(model_engine, eval_dataloader, eval_gradient_accumulation_steps, quantile, pbar=None):
    eval_dataloader.set_eval_quantile(quantile)
    total_loss = 0
    count = 0
    while True:
        model_engine.reset_activation_shape()
        iterator = get_data_iterator_for_step(eval_dataloader, model_engine, num_micro_batches=eval_gradient_accumulation_steps)
        with fp8_training.step_scope(training=False):
            loss = model_engine.eval_batch(iterator, num_micro_batches=eval_gradient_accumulation_steps).item()
        eval_dataloader.sync_epoch()
        if pbar:
            pbar.update(1)
        total_loss += loss
        count += 1
        if stop_signal.requested():
            # The run saves and quits next, and has thirty seconds for it.
            return None
        if eval_dataloader.epoch == 2:
            break

    eval_dataloader.reset()
    return total_loss / count


def _evaluate(model_engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps):
    pbar_total = 0
    for eval_dataloader in eval_dataloaders.values():
        pbar_total += len(eval_dataloader) * len(TIMESTEP_QUANTILES_FOR_EVAL) // eval_gradient_accumulation_steps
    if is_main_process():
        print('Running eval')
        pbar = tqdm(total=pbar_total)
    else:
        pbar = None

    start = time.time()
    for name, eval_dataloader in eval_dataloaders.items():
        losses = []
        eval_dataloader.keep_batches(True)
        for quantile in TIMESTEP_QUANTILES_FOR_EVAL:
            loss = evaluate_single(model_engine, eval_dataloader, eval_gradient_accumulation_steps, quantile, pbar=pbar)
            if loss is None:
                if is_main_process():
                    pbar.close()
                    print('Evaluation stopped for SIGTERM', flush=True)
                return
            losses.append(loss)
            if is_main_process():
                tb_writer.add_scalar(f'{name}/loss_quantile_{quantile:.2f}', loss, step)
                if wandb_enable:
                    wandb.log({f'{name}/loss_quantile_{quantile:.2f}': loss, 'step': step})
        eval_dataloader.keep_batches(False)
        avg_loss = sum(losses) / len(losses)
        if is_main_process():
            tb_writer.add_scalar(f'{name}/loss', avg_loss, step)
            if wandb_enable:
                wandb.log({f'{name}/loss': avg_loss, 'step': step})

    duration = time.time() - start
    if is_main_process():
        tb_writer.add_scalar('eval/eval_time_sec', duration, step)
        if wandb_enable:
            wandb.log({'eval/eval_time_sec': duration, 'step': step})
        pbar.close()


@step_timeline.suspended()
def evaluate(model, model_engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps, disable_block_swap):
    if len(eval_dataloaders) == 0:
        return
    empty_cuda_cache()
    model.prepare_block_swap_inference(disable_block_swap=disable_block_swap)
    with torch.no_grad(), isolate_rng():
        # The same noise for the same data, whatever the number and the placement of the pipeline stages.
        seed = model_engine.grid.get_data_parallel_rank()
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        _evaluate(model_engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps)
    empty_cuda_cache()
    model.prepare_block_swap_training()


def training_is_complete(epoch, step, config):
    """True when a run resumed from the checkpoint written at the end of a finished run has nothing left to train:
    the loader is past the last epoch, or the step is past max_steps. Resuming then used to train one more step."""
    return epoch > config['epochs'] or ('max_steps' in config and step > config['max_steps'])


def get_prodigy_d(optimizer):
    d = 0
    for group in optimizer.param_groups:
        d += group['d']
    return d / len(optimizer.param_groups)


def _get_automagic_lrs(optimizer, pipeline_group):
    """The learning rates of every parameter, of all pipeline stages, on each of them, and their mean."""
    lrs = []
    for group in optimizer.param_groups if hasattr(optimizer, '_get_lr') else ():
        for p in group['params']:
            state = optimizer.state[p]
            lr = optimizer._get_lr(group, state)
            lrs.append(float(lr))
    if torch.distributed.get_world_size(pipeline_group) > 1:
        stages = [None] * torch.distributed.get_world_size(pipeline_group)
        torch.distributed.all_gather_object(stages, lrs, group=pipeline_group)
        lrs = [lr for stage in stages for lr in stage]
    lrs = torch.tensor(lrs)
    return lrs, lrs.mean()


if __name__ == '__main__':
    startup_timing.begin()
    torch._functorch.config.donated_buffer = False  # fixes a compile failure originally seen on MiniMax H3
    # With multiple GPUs / large batch sizes, the dataloader can trigger "too many open files" errors unless we do this.
    torch.multiprocessing.set_sharing_strategy('file_system')
    deepspeed.utils.set_log_level_from_string('info')
    apply_patches()

    with open(args.config) as f:
        # Inline TOML tables are not pickleable, which messes up the multiprocessing dataset stuff. This is a workaround.
        config = json.loads(json.dumps(toml.load(f)))
    config_as_read = copy.deepcopy(config)

    if args.loop_measure:
        loop_measure.prepare_config(config)

    if args.cache_status:
        conflicting = [flag for flag, given in (
            ('--metadata_only', args.metadata_only), ('--cache_only', args.cache_only),
            ('--dump_dataset', args.dump_dataset is not None), ('--test_sample', args.test_sample),
            ('--regenerate_cache', args.regenerate_cache),
            ('an Iris [turbo] config without a method', turbo_config.is_iris_turbo(config))) if given]
        if conflicting:
            raise SystemExit(f'--cache_status only reads the caches; it does not go with {", ".join(conflicting)}')

    if args.metadata_only:
        conflicting = [flag for flag, given in (
            ('--cache_only', args.cache_only), ('--dump_dataset', args.dump_dataset is not None),
            ('--test_sample', args.test_sample), ('--resume_from_checkpoint', args.resume_from_checkpoint is not None),
            ('an Iris [turbo] config without a method', turbo_config.is_iris_turbo(config))) if given]
        if conflicting:
            raise SystemExit(f'--metadata_only only caches dataset metadata; it does not go with {", ".join(conflicting)}')

    if turbo_config.is_iris_turbo(config):
        # Iris-3B Turbo: few-step distillation with its own trainers, not this training loop.
        from utils import iris_turbo
        try:
            iris_turbo.run(config)
        except iris_turbo.TurboConfigError as error:
            raise SystemExit(f'[iris_turbo] {error}')
        raise SystemExit(0)

    set_config_defaults(config)
    teacher_config = model_teacher.parse_model_teacher_config(config)
    teacher_warnings = model_teacher.warnings_for(teacher_config, config) if teacher_config is not None else []
    if args.nan_check and config.get('loss_scale') is not None:
        raise SystemExit("--nan_check stops at the first inf in a gradient, which with compute_dtype = 'float16' is "
                         "the loss scale's normal back-off signal, not an error. Debug in bfloat16 or float32.")
    # Fail now rather than after the dataset and model have loaded. One node may be the only one where it fails: told to all
    # below, or the others would wait for it in init_distributed.
    output_dir_error = None
    try:
        common.ensure_writable_dir(config['output_dir'], 'output_dir')
    except (Exception, SystemExit) as e:
        output_dir_error = e
    local_world_size = int(os.environ.get('LOCAL_WORLD_SIZE') or os.environ.get('LOCAL_SIZE')
                           or max(1, torch.cuda.device_count()))
    if (cpu_threads := common.limit_cpu_threads(local_world_size)) is not None and \
            int(os.environ.get('LOCAL_RANK', max(args.local_rank, 0))) == 0:
        print(f'CPU threads per GPU process: {cpu_threads} (set OMP_NUM_THREADS to override)')
    common.AUTOCAST_DTYPE = compute_dtype_of(config['model']) or config['model']['dtype']
    dataset_util.UNCOND_FRACTION = config.get('uncond_fraction', 0.0)
    if map_num_proc := config.get('map_num_proc', None):
        dataset_util.NUM_PROC = map_num_proc
    dataset_util.set_thread_counts(config, local_world_size)

    common.set_rendezvous_env(args.master_port)
    deepspeed.init_distributed(timeout=rank_watch.collective_timeout())
    rank_watch.start()
    all_ok(output_dir_error)
    # What the machines must have in common, before anything is scanned, cached or loaded.
    error, dataset_configs = None, {}
    try:
        for path in [config['dataset'], *(d if isinstance(d, str) else d['config'] for d in config['eval_datasets'])]:
            with open(path) as f:
                dataset_configs[path] = toml.load(f)
    except Exception as e:
        error = e
    all_ok(error)
    node_check.check_settings(
        {**config_as_read, 'command line': {k: v for k, v in vars(args).items() if k not in ('local_rank', 'config', 'master_port')}},
        dataset_configs)
    node_check.check_folders(
        None if args.cache_only or args.cache_status or args.metadata_only else config['output_dir'],
        [] if args.cache_status else dict.fromkeys(
            str(dataset_util.directory_cache_root(directory['path'], directory, content))
            for content in dataset_configs.values() for directory in content.get('directory', []) if 'path' in directory))
    if is_main_process():
        for message in teacher_warnings:
            print('WARNING:', message)
    # After init_distributed, which sets LOCAL_RANK itself when it discovers an MPI launch.
    common.use_local_gpu(args.local_rank)
    if args.cache_only or args.cache_status or args.metadata_only:
        # Runs that only cache never run the model, so they need no FlashAttention installed.
        attention_util.skip_kernel_checks()
    else:
        # Fails before caching when FlashAttention cannot run here.
        attention_util.configure(config)
        # Before anything calls SDPA (caching, the model): a first call inside ComfyUI's priority
        # context would leave PyTorch's kernel order changed after it, and checkpointing's
        # recomputation of that call would pick another kernel than the forward did.
        attention_util.settle_sdpa_priority(attention_util.sdpa_prefer_cudnn_setting(config))
        # Fails before caching when Transformer Engine or this GPU cannot run the [fp8_training] recipes.
        fp8_training.check_environment(config)

    resume_from_checkpoint = (
        args.resume_from_checkpoint if args.resume_from_checkpoint is not None
        else config.get('resume_from_checkpoint', False)
    )
    regenerate_cache = (
        args.regenerate_cache if args.regenerate_cache is not None
        else config.get('regenerate_cache', False)
    )
    if not isinstance(regenerate_cache, bool):
        raise ValueError(f'regenerate_cache must be true or false, got {regenerate_cache!r}')
    if args.cache_status and regenerate_cache:
        warn_ignored('regenerate_cache = true in the config is ignored by --cache_status, which only reads the caches.')
        regenerate_cache = False

    # Determine run_dir (and the checkpoint to resume) on rank 0 and broadcast it, or its error.
    # Before the model loads and the datasets are scanned and cached, which can take hours: a
    # resume that cannot work (no checkpoint, an unfinished save, other pipeline stages) stops now.
    # The runs that only cache or inspect the data never resume, so they skip it.
    run_dir = resume_tag = None
    if not (args.cache_only or args.cache_status or args.metadata_only or args.dump_dataset or args.loop_measure):
        if dist.get_world_size() % int(config['pipeline_stages']):
            raise ValueError(f'pipeline_stages = {config["pipeline_stages"]} does not divide the {dist.get_world_size()} '
                             'GPUs: each pipeline takes pipeline_stages GPUs and the rest are data-parallel copies of it. '
                             'Fix it now rather than after the datasets are cached and the model is loaded.')
        if config['optimizer'].get('gradient_release', False) and dist.get_world_size() != int(config['pipeline_stages']):
            raise ValueError(f'[optimizer] gradient_release works with one copy of the model only: set pipeline_stages = '
                             f'{dist.get_world_size()}, the number of GPUs (now {config["pipeline_stages"]}), or remove gradient_release.')
        run_dir_container = [None]
        if is_main_process():
            try:
                if resume_from_checkpoint:
                    run_dir, resume_tag = common.resume_run_dir(config['output_dir'], resume_from_checkpoint)
                    if zero_engine.zero_stage(config):
                        check_zero_checkpoint_files(run_dir, resume_tag, zero_engine.zero_stage(config),
                                                    dist.get_world_size(), loads_optimizer=not args.reset_optimizer)
                    else:
                        check_checkpoint_files(run_dir, resume_tag, config['pipeline_stages'],
                                               loads_optimizer=not args.reset_optimizer)
                else:
                    run_dir = common.new_run_dir(config['output_dir'])
                run_dir_container[0] = (run_dir, resume_tag, None)
            except Exception as e:
                run_dir_container[0] = (None, None, f'{type(e).__name__}: {e}')

        torch.distributed.broadcast_object_list(run_dir_container, src=0, group=dist.get_world_group())
        run_dir, resume_tag, error = run_dir_container[0]
        if error is not None:
            raise RuntimeError(error)
    startup_timing.mark('distributed setup, attention and resume checks')
    if resume_tag is not None and model_teacher.skip_finished_teacher(config, resume_tag):
        teacher_config = None

    model_type = config['model']['type']

    if model_type == 'flux':
        from models import flux
        model = flux.FluxPipeline(config)
    elif model_type == 'ltx-video':
        from models import ltx_video
        model = ltx_video.LTXVideoPipeline(config)
    elif model_type == 'hunyuan-video':
        from models import hunyuan_video
        model = hunyuan_video.HunyuanVideoPipeline(config)
    elif model_type == 'sdxl':
        from models import sdxl
        model = sdxl.SDXLPipeline(config)
    elif model_type == 'cosmos':
        from models import cosmos
        model = cosmos.CosmosPipeline(config)
    elif model_type == 'lumina_2':
        from models import lumina_2
        model = lumina_2.Lumina2Pipeline(config)
    elif model_type == 'wan':
        from models.wan import wan
        model = wan.WanPipeline(config)
    elif model_type == 'chroma':
        from models import chroma
        model = chroma.ChromaPipeline(config)
    elif model_type == 'hidream':
        from models import hidream
        model = hidream.HiDreamPipeline(config)
    elif model_type == 'sd3':
        from models import sd3
        model = sd3.SD3Pipeline(config)
    elif model_type == 'cosmos_predict2' or model_type == 'anima' or model_type == 'anima_refiner':
        from models import cosmos_predict2
        model = cosmos_predict2.CosmosPredict2Pipeline(config)
    elif model_type == 'omnigen2':
        from models import omnigen2
        model = omnigen2.OmniGen2Pipeline(config)
    elif model_type == 'qwen_image':
        from models import qwen_image
        model = qwen_image.QwenImagePipeline(config)
    elif model_type == 'hunyuan_image':
        from models import hunyuan_image
        model = hunyuan_image.HunyuanImagePipeline(config)
    elif model_type == 'auraflow':
        from models import auraflow
        model = auraflow.AuraFlowPipeline(config)
    elif model_type == 'z_image':
        from models import z_image
        model = z_image.ZImagePipeline(config)
    elif model_type == 'hunyuan_video_15':
        from models import hunyuan_video_15
        model = hunyuan_video_15.HunyuanVideo15Pipeline(config)
    elif model_type == 'flux2':
        from models import flux2
        model = flux2.Flux2Pipeline(config)
    elif model_type == 'ernie_image':
        from models import ernie_image
        model = ernie_image.ErnieImagePipeline(config)
    elif model_type == 'ltx2':
        from models import ltx2
        model = ltx2.LTX2Pipeline(config)
    elif model_type == 'ideogram4':
        from models import ideogram4
        model = ideogram4.Ideogram4Pipeline(config)
    elif model_type == 'ideogram46':
        from models import ideogram46
        model = ideogram46.Ideogram46Pipeline(config)
    elif model_type == 'krea2':
        from models import krea2
        model = krea2.Krea2Pipeline(config)
    elif model_type == 'minimax_h3':
        from models import minimax_h3
        model = minimax_h3.MinimaxH3Pipeline(config)
    elif model_type == 'p_h3_image':
        from models import p_h3_image
        model = p_h3_image.PH3ImagePipeline(config)
    elif model_type == 'minimax_h3_image':
        from models import minimax_h3_image
        model = minimax_h3_image.MiniMaxH3ImagePipeline(config)
    elif model_type == 'qwen_image21':
        from models import qwen_image21
        model = qwen_image21.QwenImage21Pipeline(config)
    elif model_type == 'iris':
        from models import iris
        model = iris.IrisPipeline(config)
    elif model_type == 'moss_image':
        from models import moss_image
        model = moss_image.MossImagePipeline(config)
    elif model_type == 'beers':
        from models import beers
        model = beers.BeersPipeline(config)
    else:
        raise NotImplementedError(f'Model type {model_type} is not implemented')
    # vae_dtype / latent_cache_dtype: a wrong value, or a model they do not apply to, stops here.
    model.vae_dtypes
    if teacher_config is not None and (reason := model.teacher_unsupported()):
        raise ValueError(f'[teacher] cannot be used with this model: {reason}')
    startup_timing.mark('model setup')

    # import sys, PIL
    # test_image = sys.argv[1]
    # with torch.no_grad():
    #     vae = model.get_vae().to('cuda')
    #     latents = dataset.encode_pil_to_latents(PIL.Image.open(test_image), vae)
    #     pil_image = dataset.decode_latents_to_pil(latents, vae)
    #     pil_image.save('test.jpg')
    # quit()

    with open(config['dataset']) as f:
        dataset_config = toml.load(f)
    # The same two forms the loader below accepts: a path, or {name, config}.
    eval_dataset_configs = []
    for eval_dataset in config['eval_datasets']:
        with open(eval_dataset if isinstance(eval_dataset, str) else eval_dataset['config']) as f:
            eval_dataset_configs.append(toml.load(f))
    if hasattr(model, 'prepare_for_datasets'):
        # A model that is set up by what its data holds (MOSS-Image: reference images), before the dataset manager
        # takes its text encoders and functions.
        for run_dataset_config in [dataset_config, *eval_dataset_configs]:
            dataset_util.resolve_table_directories(run_dataset_config)
        model.prepare_for_datasets([dataset_config, *eval_dataset_configs])

    micro_batch_size_per_gpu = config.get('micro_batch_size_per_gpu', 1)
    if isinstance(micro_batch_size_per_gpu, int):
        micro_batch_size_per_gpu = {None: micro_batch_size_per_gpu}
    elif isinstance(micro_batch_size_per_gpu, list):
        micro_batch_size_per_gpu = {x[0]: x[1] for x in micro_batch_size_per_gpu}

    eval_micro_batch_size_per_gpu = config.get('eval_micro_batch_size_per_gpu', micro_batch_size_per_gpu)
    if isinstance(eval_micro_batch_size_per_gpu, int):
        eval_micro_batch_size_per_gpu = {None: eval_micro_batch_size_per_gpu}
    elif isinstance(eval_micro_batch_size_per_gpu, list):
        eval_micro_batch_size_per_gpu = {x[0]: x[1] for x in eval_micro_batch_size_per_gpu}

    image_micro_batch_size_per_gpu = config.get('image_micro_batch_size_per_gpu', micro_batch_size_per_gpu)
    if isinstance(image_micro_batch_size_per_gpu, int):
        image_micro_batch_size_per_gpu = {None: image_micro_batch_size_per_gpu}
    elif isinstance(image_micro_batch_size_per_gpu, list):
        image_micro_batch_size_per_gpu = {x[0]: x[1] for x in image_micro_batch_size_per_gpu}

    eval_image_micro_batch_size_per_gpu = config.get('eval_image_micro_batch_size_per_gpu', eval_micro_batch_size_per_gpu)
    if isinstance(eval_image_micro_batch_size_per_gpu, int):
        eval_image_micro_batch_size_per_gpu = {None: eval_image_micro_batch_size_per_gpu}
    elif isinstance(eval_image_micro_batch_size_per_gpu, list):
        eval_image_micro_batch_size_per_gpu = {x[0]: x[1] for x in eval_image_micro_batch_size_per_gpu}

    default_micro_batch_size_per_gpu = list(micro_batch_size_per_gpu.values())[0]

    if 'optimizer' not in config and not (args.cache_only or args.cache_status or args.metadata_only or args.dump_dataset):
        raise ValueError('a training run needs an [optimizer] table (type, lr, ...); only the caching options '
                         '(--cache_only, --cache_status, --metadata_only) run without one')
    gradient_release = config.get('optimizer', {}).get('gradient_release', False)
    ds_config = {
        'train_micro_batch_size_per_gpu': default_micro_batch_size_per_gpu,
        'gradient_accumulation_steps': config.get('gradient_accumulation_steps', 1),
        # Can't do gradient clipping with gradient release, since there are no grads at the end of the step anymore.
        'gradient_clipping': 0. if gradient_release else config.get('gradient_clipping', 1.0),
        # Never: its `steps: ... iter time ... samples/sec` line times train_batch alone, beside this script's own numbers for
        # the whole step. The training loop prints what else it would say.
        'steps_per_print': sys.maxsize,
    }
    zero = zero_engine.zero_stage(config)
    if zero:
        ds_config['zero_optimization'] = zero_engine.zero_optimization_config(config['zero'])
        # The optimizers ZeRO shards are the elementwise ones (zero_engine.ELEMENTWISE_OPTIMIZERS); DeepSpeed only
        # knows its own by name.
        ds_config['zero_allow_untested_optimizer'] = True
    caching_batch_size = config.get('caching_batch_size', 1)
    dataset_manager = dataset_util.DatasetManager(model, regenerate_cache=regenerate_cache, trust_cache=args.trust_cache, caching_batch_size=caching_batch_size, keep_models_loaded=args.test_sample,
                                                  multi_node=config['multi_node_caching'], write_queue_mb=config['caching_write_queue_mb'],
                                                  report_seconds=config['caching_report_seconds'])
    # cache_text_embeddings = false on a model that does not encode its captions itself: its text
    # encoders encode each batch's captions in the training process instead of filling a cache.
    text_encoding = text_encoding_for(model, config)
    # cache_latents = false: the VAE encodes each batch's pixels in the training process instead of filling a cache.
    vae_encoding = (VaeOnTheFly(model, caching_batch_size=caching_batch_size)
                    if encodes_vae_in_loader(model) else None)

    # The batch fill keys belong in the dataset config, but several training configs share one
    # dataset TOML, so the same keys are accepted here and win. Applied to the eval datasets
    # too: a run that fills its training batches and drops its eval ones would report a metric
    # over a different subset than the one it trains on.
    batch_fill_overrides = {key: config[key] for key in dataset_util.BATCH_FILL_DEFAULTS
                            if key in config}
    train_data = dataset_util.Dataset(dataset_config, model, skip_dataset_validation=args.i_know_what_i_am_doing,
                                      batch_fill_overrides=batch_fill_overrides)
    dataset_manager.register(train_data)

    eval_data_map = {}
    for i, eval_dataset in enumerate(config['eval_datasets']):
        if type(eval_dataset) == str:
            name = f'eval{i}'
        else:
            name = eval_dataset['name']
        eval_data_map[name] = dataset_util.Dataset(
            eval_dataset_configs[i], model, skip_dataset_validation=args.i_know_what_i_am_doing, augment=False,
            # Eval should be the same set every time it runs, so a figure from epoch 7 is
            # comparable with one from epoch 3. Rotating the tail would move part of the eval
            # set between runs for reasons that have nothing to do with the model.
            batch_fill_defaults={'fill_rotate_per_epoch': False},
            batch_fill_overrides=batch_fill_overrides)
        dataset_manager.register(eval_data_map[name])

    previews = None
    if preview.KEY in config and not (args.cache_only or args.cache_status or args.metadata_only or args.dump_dataset
                                      or args.test_sample):
        # Before the caching, which can take hours: a sample this model cannot make stops the run here.
        previews = preview.Previews(config, model, dataset_config)

    # For testing

    # import imageio
    # from pathlib import Path
    # import torch.nn.functional as F
    # dataset_manager.cache(unload_models=False)
    # output_dir = Path('/home/anon/tmp')
    # train_data.post_init(
    #     0,
    #     1,
    #     1,
    #     1,
    # )
    # vae = model.vae
    # vae.model.to('cuda')
    # count = 1
    # for item in train_data:
    #     latents = item['latents'].to('cuda')
    #     h, w = latents.shape[-2:]
    #     mask = item['mask'].to('cuda')
    #     caption = item['caption'][0]
    #     mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
    #     mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
    #     mask = mask.unsqueeze(2)  # make mask same number of dims as target
    #     latents = latents * mask.to(latents.device)
    #     video = vae.model.decode(latents, vae.scale).float().clamp_(-1, 1).squeeze(0)
    #     video = torch.permute(video, (1, 2, 3, 0))
    #     video = (video + 1) / 2
    #     video = (video * 255).type(torch.uint8).cpu()
    #     imageio.v3.imwrite(output_dir / f'{count}.mp4', video, fps=16)
    #     with open(output_dir / f'{count}.txt', 'w') as f:
    #         f.write(caption)
    #     if count >= 10:
    #         break
    #     count += 1
    # quit()

    if args.cache_status:
        # The metadata, as every run loads it (--trust_cache skips the scan); then the caches are read.
        dataset_manager.cache(metadata_only=True)
        error = None
        if is_main_process():
            try:
                for name, data in [('train', train_data)] + list(eval_data_map.items()):
                    print(f'Cache status of the {name} dataset:')
                    for line in dataset_util.describe_cache_status(
                            dataset_util.cache_status(data, len(dataset_manager.text_encoders)),
                            len(dataset_manager.text_encoders)):
                        print(line)
            except Exception as e:
                error = e
        all_ok(error)
        dist.barrier()
        quit()

    if args.metadata_only:
        dataset_manager.cache(metadata_only=True)
        if is_main_process():
            for name, data in [('train', train_data)] + list(eval_data_map.items()):
                print(f'Metadata of the {name} dataset:')
                for line in dataset_util.describe_buckets(data):
                    print(line)
        dist.barrier()
        quit()

    if args.dump_dataset:
        # only works for flux
        import torchvision
        dataset_manager.cache(unload_models=False)
        if is_main_process():
            with torch.no_grad():
                os.makedirs(args.dump_dataset, exist_ok=True)
                vae = model.vae.to('cuda')
                train_data.post_init(0, 1, micro_batch_size_per_gpu, 1, image_micro_batch_size_per_gpu)
                for i, item in enumerate(train_data):
                    if vae_encoding is not None:
                        item = vae_encoding(item)
                    latents = item['latents']
                    latents = latents / vae.config.scaling_factor
                    if hasattr(vae.config, 'shift_factor') and vae.config.shift_factor is not None:
                        latents = latents + vae.config.shift_factor
                    img = vae.decode(latents.to(vae.device, vae.dtype)).sample.to(torch.float32)
                    img = img.squeeze(0)
                    img = ((img + 1) / 2).clamp(0, 1)
                    pil_img = torchvision.transforms.functional.to_pil_image(img)
                    pil_img.save(args.dump_dataset / f'{i}.png')
                    if i >= 100:
                        break
        dist.barrier()
        quit()

    rl_vae = None
    if previews is None and not rl_config.needs_vae(config):
        dataset_manager.cache()
    else:
        def keep_for_sampling():
            global rl_vae
            if previews is not None:
                previews.prepare()
            if rl_config.needs_vae(config):
                with isolate_rng():
                    rl_vae = model.get_vae()

        # The prompts are encoded while the text encoders are still there, and the VAE stays to decode.
        dataset_manager.cache(before_unload=keep_for_sampling, keep_vae=True)
    if args.cache_only:
        quit()
    # After caching, so the VAE and text encoders cache with PyTorch's own attention.
    attention_util.install()

    # Free up as much RAM as we can.
    del dataset_manager
    if (config['model'].get('cache_text_embeddings', True) or text_encoding is not None) and not args.test_sample:
        # Only ComfyUI-based models, and only if we are caching text embeddings (which most models require).
        # text_encoding holds its own references to the text encoders, so only the VAE goes then.
        # The VAE stays when it encodes every batch (cache_latents = false).
        model.free_vae_and_te(keep_vae=vae_encoding is not None)

    if args.test_sample:
        model.prepare_sample_test('a golden retriever running through a grassy field', cfg=1)

    model.load_diffusion_model()
    # An adapter missing or unreadable on one node's volume fails on that rank only: every rank hears of it before the
    # next collective.
    error = None
    try:
        model.merge_adapters_after_load()
    except Exception as e:
        error = e
    all_ok(error)
    if args.loop_measure:
        loop_measure.run(config, model, next(iter(eval_data_map.values()), train_data), loop_measure.read_options(args.loop_measure),
                         text_encoding=text_encoding, vae_encoding=vae_encoding)
        dist.barrier()
        quit()
    # The teacher is a copy of the model as loaded, so it is made before fp8 training and the adapter change the
    # student's modules.
    teacher = None
    teacher_plan = None
    # The plan first, as it says how the teacher is split over the stages; the conversion after the teacher has its copy.
    loop = LoopRun(config) if loop_config.is_on(config) else None
    if loop is not None:
        error = None
        try:
            loop.make_plan(model)
        except Exception as e:
            error = e
        all_ok(error)
    if resume_tag is not None:
        error = None
        try:
            loop_files.check_checkpoint(Path(run_dir) / resume_tag, loop.plan if loop is not None else None)
        except Exception as e:
            error = e
        all_ok(error)
    teacher_stages = config.get('pipeline_stages', 1)
    # The features of the original's layers are read on the stage of the student's passes they go with: one split for both.
    loop_splits = loop is not None and loop.features.active and teacher_stages > 1
    loop_split = None
    # MOSS-Image reads its own [teacher]; with several stages that one also runs as the teacher pipeline.
    pipeline_teacher_config = teacher_config
    if pipeline_teacher_config is None and hasattr(model, 'own_teacher_config'):
        pipeline_teacher_config = model.own_teacher_config()
    # The teacher of [turbo] is the model the run starts from, which here is the looped one.
    looped_teacher = loop is not None and turbo_config.teacher_is_the_start(config)
    if looped_teacher:
        make_looped(loop, model)
    if turbo_config.has_frozen_teacher(config):
        pipeline_teacher_config = model_teacher.ModelTeacherConfig(1.0, 'none', 0, config['turbo']['teacher_path'],
                                                                   config['turbo']['teacher_adapters'])
    if pipeline_teacher_config is not None:
        # With one stage the loader runs the teacher on the same GPU as the student. With several, every rank builds
        # the teacher's layers (on the CPU) and the second, forward-only pipeline engine below keeps its own
        # stage's share on the GPU. Building can fail on one rank alone (a missing file, a mismatching checkpoint):
        # every rank hears of it before the next collective rather than waiting out the timeout.
        error = None
        placement = check_placement(config.get('pipeline_placement', DEFAULT_PLACEMENT))
        # With several stages one rank at a time: every rank reads and copies the whole teacher, and all of them at
        # once is the host memory of ranks x (student + teacher). Each then frees the stages it does not run at once
        # (a manual split of the student's is only known once its layers exist, so that one is freed later).
        with serialized_per_node():
            try:
                teacher = model_teacher.build_teacher(
                    model, pipeline_teacher_config, torch.device('cuda', torch.cuda.current_device()),
                    place=teacher_stages == 1)
                split_by = str(config.get('partition_method', 'parameters')).lower()
                if loop_splits and split_by == 'parameters':
                    loop_split, teacher_split = loop.splits(teacher.layers)
                    teacher_plan = 'manual', teacher_split, [0, *teacher_split, len(teacher.layers)]
                elif teacher_stages > 1 and split_by != 'manual' and not loop_splits:
                    teacher_plan = model_teacher.teacher_plan(
                        teacher.layers, teacher_stages, config.get('partition_method', 'parameters'))
                if teacher_plan is not None:
                    model_teacher.free_other_stages(
                        list(teacher.layers), teacher_plan[2],
                        stage_of_rank(dist.get_rank(), dist.get_world_size(), teacher_stages, placement))
            except Exception as e:
                error = e
        all_ok(error)
        if is_main_process():
            source = (getattr(pipeline_teacher_config, 'path', None) or getattr(pipeline_teacher_config, 'transformer_path', None)
                      or ('the original of [model]' if loop is not None and not looped_teacher else 'the model the run started from'))
            where = ('on the same GPU as the student' if teacher_stages == 1 else
                     f'as a second, forward-only pipeline split over the {teacher_stages} stages')
            print(f'[teacher] on: a frozen copy of {source} runs {where}' if turbo_config.is_on(config) else
                  f'[teacher] on: a frozen copy of {source} runs {where} '
                  f'(lambda = {pipeline_teacher_config.loss_weight} x decay {pipeline_teacher_config.decay!r})')
    if loop is not None and not looped_teacher:
        if teacher is None:
            loop_split = loop.split_without_teacher(model, config.get('partition_method', 'parameters'), loop_split)
        make_looped(loop, model)
    # Before the adapter, which then wraps the fp8 layers like any Linear.
    fp8_training.prepare_model(model)
    # After the student, so what the two share is already converted.
    fp8_training.prepare_teachers(model, teacher)

    if adapter_config := config.get('adapter', None):
        model.configure_adapter(adapter_config)
        is_adapter = True
        if init_from_existing := adapter_config.get('init_from_existing', None):
            model.load_adapter_weights(init_from_existing)
        if loop is not None:
            loop.number_adapter(model)
    else:
        is_adapter = False
    startup_timing.mark('loading the diffusion model')

    error = None
    if not resume_from_checkpoint and is_main_process():
        try:
            os.makedirs(run_dir, exist_ok=True)
            shutil.copy(args.config, run_dir)
            shutil.copy(config['dataset'], run_dir)
            for eval_dataset in config['eval_datasets']:
                # Same two forms the loader accepts: a path, or {name, config}.
                shutil.copy(eval_dataset if isinstance(eval_dataset, str) else eval_dataset['config'], run_dir)
        except Exception as e:
            error = e
    all_ok(error)
    # Every rank writes checkpoints into run_dir and the pipeline stages pass saved weights through
    # it, so every node must see what rank 0 wrote there. Found now rather than at the first save.
    error = None
    try:
        common.wait_until_visible(
            Path(run_dir) / ('latest' if resume_from_checkpoint else os.path.basename(args.config)),
            'output_dir must be on a volume that every node shares')
    except Exception as e:
        error = e
    all_ok(error)

    # WandB logging
    wandb_enable = config.get('monitoring', {}).get('enable_wandb', False)
    if wandb_enable and is_main_process():
        wandb_api_key     = config['monitoring']['wandb_api_key']
        wandb_tracker     = config['monitoring']['wandb_tracker_name']
        wandb_run_name    = config['monitoring']['wandb_run_name']
        logging_dir       = run_dir
        wandb.login(key=wandb_api_key)
        wandb.init(
            project=wandb_tracker,
            name=wandb_run_name,
            config=config,
            dir=logging_dir
        )

    # Block swapping
    if blocks_to_swap := config.get('blocks_to_swap', 0):
        assert config['pipeline_stages'] == 1, 'Block swapping only works with pipeline_stages=1'
        assert 'adapter' in config, 'Block swapping only works when training LoRA'
        assert (config['model'].get('cache_text_embeddings', True) or text_encoding is not None
                or getattr(model, 'block_swap_supports_uncached_text_embeddings', False)), (
            'blocks_to_swap cannot be combined with cache_text_embeddings = false for this model. Block '
            'swapping replaces PipelineModule.to with a no-op and moves only the transformer to '
            'CUDA, so a resident text encoder -- which lives on the pipeline layer, not the '
            'transformer -- silently stays on CPU and returns CPU embeddings into a CUDA batch. '
            'Use one or the other.'
        )
        # Don't automatically move to GPU, we'll do that ourselves.
        def to(self, *args, **kwargs):
            pass
        deepspeed.pipe.PipelineModule.to = to
        model.enable_block_swap(blocks_to_swap)

    # What makes the training items of a run that does not take them from the dataset as they are: an RLRun or a TurboRun.
    maker = None
    data_parallel_size = dist.get_world_size() // config.get('pipeline_stages', 1)
    if turbo_config.is_on(config):
        # Before the engine is built, as below: piflow trains every step of an image in one optimizer step.
        maker = TurboRun(config, model, data_parallel_size, ds_config['train_micro_batch_size_per_gpu'], teacher)
        ds_config['gradient_accumulation_steps'] = maker.plan.accumulation
    elif rl_config.is_on(config):
        # Before the engine is built: a rollout decides how many micro batches an optimizer step has.
        maker = RLRun(config, model, dataset_config, data_parallel_size, micro_batch_size_per_gpu, rl_vae)
        ds_config['train_micro_batch_size_per_gpu'] = maker.plan.rows
        ds_config['gradient_accumulation_steps'] = maker.plan.accumulation

    layers = model.to_layers()
    if loop is not None:
        layers = loop.add_taps(layers)
    if turbo_config.is_on(config):
        maker.prepare_layers(layers)
    layer_shift = None
    if resume_from_checkpoint and not zero_engine.zero_stage(config):
        # As soon as the layers exist, before DeepSpeed builds the engine and the optimizer. Every
        # rank reads the checkpoint's file list; one failing (a volume error) stops all.
        error = None
        try:
            layer_shift = check_checkpoint_layers(
                run_dir, layers, getattr(model, 'checkpoint_layers_added_in_front', 0), tag=resume_tag)
        except Exception as e:
            error = e
        all_ok(error)
    additional_pipeline_module_kwargs = {}
    activation_checkpointing = config['activation_checkpointing']
    if activation_checkpointing:
        if activation_checkpointing == True:
            # TODO: block swapping doesn't work with Deepspeed non-reentrant checkpoint, but PyTorch native one is fine. Some
            # weights end up on CPU where they shouldn't. Why? Are we giving anything up by not using the Deepspeed implementation?
            #checkpoint_func = deepspeed.checkpointing.non_reentrant_checkpoint
            from functools import partial
            checkpoint_func = partial(torch.utils.checkpoint.checkpoint, use_reentrant=config['reentrant_activation_checkpointing'])
        elif activation_checkpointing == 'unsloth':
            checkpoint_func = unsloth_checkpoint
        else:
            raise NotImplementedError(f'activation_checkpointing={activation_checkpointing} is not implemented')
        additional_pipeline_module_kwargs.update({
            'activation_checkpoint_interval': 1,
            'checkpointable_layers': model.checkpointable_layers,
            'activation_checkpoint_func': checkpoint_func,
            'checkpoint_fraction': config['activation_checkpointing_fraction'],
            # a reentrant checkpoint (unsloth's included) gives its outputs a graph only when an input requires grad
            'mark_first_stage_inputs': bool(config['reentrant_activation_checkpointing']) or activation_checkpointing == 'unsloth',
        })

    num_stages = config.get('pipeline_stages', 1)
    placement = check_placement(config.get('pipeline_placement', DEFAULT_PLACEMENT))
    if is_main_process():
        note = straddling_note(num_stages, dist.get_world_size(), gpus_per_node()) if placement == 'node_local' else None
        if note:
            print(f'WARNING: {note}')
    partition_method=config.get('partition_method', 'parameters')
    partition_split = config.get('partition_split',[len(layers) / num_stages])
    student_method, student_split = partition_method, partition_split
    if str(partition_method).lower() == 'memory' and num_stages > 1:
        # Balanced by the bytes of the layers (utils/memory_partition.py), the same split on every rank.
        student_split, partition_report = memory_partition.plan(
            layers, model, num_stages, config.get('partition_trainable_factor', memory_partition.DEFAULT_TRAINABLE_FACTOR),
            config.get('partition_extra_first_stage_gb', 0),
            loader_encoders=list(text_encoding.text_encoders) if text_encoding is not None else ())
        student_method = 'manual'
        if is_main_process():
            print(partition_report)
    elif str(partition_method).lower() == 'memory':
        student_method = 'uniform'
    if loop_split is not None:
        student_method, student_split = 'manual', loop_split
    loss_fn = model.get_loss_fn()
    if teacher_config is not None:
        loss_fn = model_teacher.wrap_loss_fn(loss_fn, teacher, model.data_loss_weight, model.get_teacher_loss_fn(),
                                             model.teacher_label_targets)
    elif model.data_loss_weight != 1 and not model.weighs_data_loss:
        loss_fn = model_teacher.weigh_loss_fn(loss_fn, model.data_loss_weight)
    if turbo_config.is_on(config):
        loss_fn = TurboLoss(loss_fn, model)
    elif maker is not None:
        loss_fn = RLLoss(maker.method, loss_fn, model)
    pipeline_model = ManualPipelineModule(
        layers=layers,
        num_stages=num_stages,
        placement=placement,
        partition_method=student_method,
        manual_partition_split=student_split,
        loss_fn=loss_fn,
        dynamic_shape=True,
        keep_used_weights=steps_between_micro_batches(config),
        **additional_pipeline_module_kwargs
    )
    model.pipeline_model = pipeline_model
    if loop is not None:
        loop.tie_stages(pipeline_model)
        if teacher is None or teacher_stages == 1:
            loop.listen(model.own_teacher_layers(layers) if teacher is None else teacher.layers)
    nan_check = None
    if args.nan_check and zero:
        warn_ignored('--nan_check is ignored with [zero]: it reads each parameter\'s gradient and weights, which ZeRO '
                     'keeps as shards (and, with stage 3, empty between layers).')
    elif args.nan_check:
        from utils.nan_check import NanCheck
        nan_check = NanCheck(pipeline_model, model, get_rank())
        if is_main_process():
            print('--nan_check: every layer output, gradient and weight is checked (slow)')
    parameters_to_train = [p for p in pipeline_model.parameters() if p.requires_grad]
    if loop is not None:
        parameters_to_train = loop.stepped_here(parameters_to_train)

    if config['compile']:
        pipeline_model.compile(dynamic=True)

    if zero:
        # Built where the optimizer is (below): a ZeRO engine shards the parameters and the optimizer's state as it is made.
        model_engine = None
    else:
        model_engine, optimizer, _, _ = deepspeed.initialize(
            args=args,
            model=pipeline_model,
            config=ds_config,
        )
        # Newer Deepspeed versions fail when pipeline_stages>1 because of a check on this field which defaults to False. But, pipeline
        # parallelism has always relied on "Torch-style" backward(), so I think this is an oversight by Deepspeed devs and it's safe
        # to force this to True to get it to work.
        model_engine._support_torch_style_backward = True
    teacher_pipeline = None
    if teacher is not None and num_stages > 1:
        # The teacher's layers over the same stages. 'uniform' and a manual split are the student's own (the same
        # layer list); the default 'parameters' weighs trainable parameters, which are all 0 in a frozen teacher,
        # so the teacher is balanced by its parameter counts. No loss function, optimizer or ZeRO: it only runs
        # forward, over the step's micro batches before the student's train_batch (model_teacher.TeacherPipeline).
        if teacher_plan is not None:
            teacher_method, teacher_split = teacher_plan[:2]
        elif loop_splits:
            teacher_method, teacher_split = 'manual', loop.splits(teacher.layers, pipeline_model.parts[1:-1])[1]
        else:
            teacher_method, teacher_split = model_teacher.teacher_partition(
                teacher.layers, num_stages, partition_method,
                partition_split if len(layers) == len(teacher.layers) else None)
        teacher_layers = list(teacher.layers)
        if loop is not None:
            loop.listen(teacher_layers, pipeline_model)
        teacher_module = ManualPipelineModule(
            layers=teacher.layers,
            num_stages=num_stages,
            placement=placement,
            partition_method=teacher_method,
            manual_partition_split=teacher_split,
            loss_fn=None,
            dynamic_shape=True,
        )
        teacher_engine, *_ = deepspeed.initialize(args=args, model=teacher_module, config=dict(ds_config))
        teacher_engine._support_torch_style_backward = True
        # The other stages' layers were only held to be partitioned; the engine's own stage is on its GPU.
        model_teacher.release_foreign_weights(teacher_layers, teacher_engine.module, protect=pipeline_model)
        teacher_module._layer_specs = []
        teacher.layers = None
        del teacher_module, teacher_layers
        if turbo_config.is_on(config):
            # Asked for more than the forwards of a step's micro batches.
            maker.teacher_engine = teacher_engine
        else:
            teacher_pipeline = model_teacher.TeacherPipeline(
                teacher, teacher_engine, protect=pipeline_model,
                hooks=model_teacher.label_hooks_for(model, own_teacher=teacher_config is None))
        gc.collect()
    # Read by the engine step in utils/patches.py.
    nonfinite_guard = None
    if config['skip_nonfinite_steps']:
        nonfinite_guard = NonFiniteGuard(config['nonfinite_patience'])
        model_engine.nonfinite_guard = nonfinite_guard
        if is_main_process():
            print(f'Non-finite step guard on: a step with a NaN or inf gradient is skipped; the run stops after '
                  f'{config["nonfinite_patience"] or "no limit of"} in a row')
    # With [zero] DeepSpeed itself leaves out a step whose gradient is not finite; how many in a row is counted here.
    zero_skips = NonFiniteGuard(config['nonfinite_patience']) if config.get('zero') is not None else None
    loss_scaler = None
    if config.get('loss_scale') is not None:
        loss_scaler = LossScaler.from_spec(config['loss_scale'])
        model_engine.loss_scaler = loss_scaler
        # The loss function runs on the last stage, which every rank holds a pipeline object for.
        model.loss_scaler = loss_scaler
        if is_main_process():
            print(f'Loss scale on (float16 compute): starts at {loss_scaler.scale:g}, halves on a gradient that '
                  f'overflows, doubles after {loss_scaler.growth_interval} clean steps')
    if loop is not None:
        loop.attach(ds_config['gradient_accumulation_steps'], loss_scaler,
                    (lambda: (teacher.step, teacher.config)) if teacher is not None else
                    (lambda: (model.training_step, model.distill)) if getattr(model, 'distill', None) is not None else None,
                    skips=model.batches_without_teacher())
    startup_timing.mark('pipeline layers and DeepSpeed engine')
    global_batch_size = (ds_config['train_micro_batch_size_per_gpu'] * ds_config['gradient_accumulation_steps']
                         * pipeline_model.mpu().get_data_parallel_world_size())
    if maker is not None:
        # An image is trained at several noise levels.
        global_batch_size = maker.plan.images_per_step
    if is_main_process():
        print(f'Global batch size = {global_batch_size}')

    if args.test_sample:
        import torchvision
        with fp8_training.disabled():
            img = model.sample(w=512, h=512)
        img = img.squeeze(0).movedim(-1, 0)
        print(img.shape, img.min().item(), img.max().item())
        torchvision.utils.save_image(img, 'example.png')
        quit()

    if save_every_n_examples := config.pop('save_every_n_examples', None):
        config['save_every_n_steps'] = steps_of_examples('save_every_n_examples', save_every_n_examples, global_batch_size)
        if is_main_process():
            print(f"Computed save_every_n_steps = {config['save_every_n_steps']}")
    if eval_every_n_examples := config.pop('eval_every_n_examples', None):
        config['eval_every_n_steps'] = steps_of_examples('eval_every_n_examples', eval_every_n_examples, global_batch_size)
        if is_main_process():
            print(f"Computed eval_every_n_steps = {config['eval_every_n_steps']}")

    def lora_plus_groups(param_groups, optimizer_kwargs):
        # LoRA+ ([adapter] lora_plus_ratio): the lora_B tensors get their own groups at ratio x the lr.
        adapter_config = config.get('adapter')
        if not lora_plus_active(adapter_config):
            return param_groups
        return split_lora_plus_groups(param_groups, adapter_config[LORA_PLUS], optimizer_kwargs['lr'])

    # The parameter names of each optimizer group, kept in the checkpoint (zero_engine.param_group_layout).
    zero_layout = []

    # The second network of [turbo] method = 'dmd' has an optimizer of its own with the same settings.
    second_optim_config = copy.deepcopy(config['optimizer']) if turbo_config.is_on(config) and maker.needs_twin else None

    def get_optimizer(model_parameters):
        if second_optim_config is None:
            return build_optimizer(model_parameters, config['optimizer'])
        # Both before ZeRO shards the parameters, whose shapes are gone then.
        model_parameters = list(model_parameters)
        maker.twin_optimizer = build_optimizer(model_parameters, second_optim_config)
        return build_optimizer(model_parameters, config['optimizer'])

    def build_optimizer(model_parameters, optim_config):
        optim_type = optim_config['type']
        optim_type_lower = optim_type.lower()
        collective = pipeline_collective(optim_type_lower, optim_config.get('gradient_release', False), pipeline_model.num_stages)
        pipeline_group = pipeline_model.mpu().get_model_parallel_group()

        if len(model_parameters) == 0:
            return DummyOptimizer(collective, pipeline_group)

        if beta2_half_life := optim_config.pop('beta2_half_life', None):
            betas = optim_config['betas']
            assert len(betas) == 2
            betas[1] = 0.5 ** (global_batch_size / beta2_half_life)
            if is_main_process():
                print(f'Computed beta2 = {betas[1]}')
            optim_config['betas'] = betas

        # The name-to-class mapping lives in utils/optimizer_factory so tools/distill_refiner.py
        # can accept the same optimizer names. Everything below here is pipeline-specific and
        # stays put.
        klass, args, kwargs = resolve_optimizer_class(optim_config)

        if optim_config.get('gradient_release', False):
            # Prevent deepspeed from logging every single param group lr
            def _report_progress(self, step):
                lr = self.get_lr()
                mom = self.get_mom()
                deepspeed.utils.logging.log_dist(f"step={step}, skipped={self.skipped_steps}, lr={lr[0]}, mom={mom[0]}", ranks=[0])
            deepspeed.runtime.engine.DeepSpeedEngine._report_progress = _report_progress

            # Deepspeed executes all the code to reduce grads across data parallel ranks even if the DP world size is 1.
            # As part of this, any grads that are None are set to zeros. We're doing gradient release to save memory,
            # so we have to avoid this.
            def _exec_reduce_grads(self):
                assert self.mpu.get_data_parallel_world_size() == 1, 'When using gradient release, data parallel world size must be 1. Make sure pipeline_stages = num_gpus.'
                return
            deepspeed.runtime.pipe.engine.PipelineEngine._INSTRUCTION_MAP[deepspeed.runtime.pipe.schedule.ReduceGrads] = _exec_reduce_grads

            # When pipelining multiple forward and backward passes, normally updating the parameter in-place causes an error when calling
            # backward() on future micro-batches. But we can modify .data directly so the autograd engine doesn't detect in-place modifications.
            # TODO: this is unbelievably hacky and not mathematically sound, I'm just seeing if it works at all.
            def add_(self, *args, **kwargs):
                self.data.add_(*args, **kwargs)
            for p in model_parameters:
                p.add_ = add_.__get__(p)

            if 'foreach' in inspect.signature(klass).parameters:
                kwargs['foreach'] = False

            # We're doing an optimizer step for each micro-batch. Scale momentum and EMA betas so that the contribution
            # decays at the same rate it would if we were doing one step per batch like normal.
            # Reference: https://alexeytochin.github.io/posts/batch_size_vs_momentum/batch_size_vs_momentum.html
            gas = ds_config['gradient_accumulation_steps']
            if 'betas' in kwargs:
                for i in range(len(kwargs['betas'])):
                    kwargs['betas'][i] = kwargs['betas'][i] ** (1/gas)
            if 'momentum' in kwargs:
                kwargs['momentum'] = kwargs['momentum'] ** (1/gas)

            optimizer_dict = {}
            for pg in model.get_param_groups(model_parameters):
                param_kwargs = kwargs.copy()
                if isinstance(pg, dict):
                    # param group
                    for p in pg['params']:
                        param_kwargs['lr'] = pg.get('lr', kwargs['lr'])
                        optimizer_dict[p] = klass([p], **param_kwargs)
                else:
                    # param
                    optimizer_dict[pg] = klass([pg], **param_kwargs)

            def optimizer_hook(p):
                optimizer_dict[p].step()
                optimizer_dict[p].zero_grad()

            for p in model_parameters:
                p.register_post_accumulate_grad_hook(optimizer_hook)

            from optimizers import gradient_release
            return gradient_release.GradientReleaseOptimizerWrapper(list(optimizer_dict.values()))
        elif optim_type_lower == 'genericoptim':
            kwargs['compile'] = config['compile']
            kwargs['mpu'] = pipeline_model.mpu()
            param_groups = split_2d_param_groups(
                lora_plus_groups(model.get_param_groups(model_parameters), kwargs), kwargs)
        else:
            param_groups = lora_plus_groups(model.get_param_groups(model_parameters), kwargs)

        if not param_groups:
            # get_param_groups legitimately returns [] when every learning rate that applies to
            # this rank is 0. The DummyOptimizer escape above cannot catch it, because
            # parameters_to_train is snapshotted from requires_grad BEFORE get_param_groups
            # freezes the zero-lr groups. Left alone, the optimizer constructor raises
            # 'optimizer got an empty parameter list', which names neither the learning rate nor
            # the pipeline stage.
            raise RuntimeError(
                'No trainable parameters on this pipeline stage: every learning rate that '
                'applies here is 0.\n'
                '  A refiner-only configuration (base_lr = self_attn_lr = cross_attn_lr = '
                'mlp_lr = mod_lr = 0) has trainable parameters only on the stage holding the '
                'refiner, so it needs pipeline_stages = 1. Use data parallelism across GPUs '
                'instead, or give another parameter group a non-zero learning rate.'
            )

        # split weight decay and no weight decay params
        new_param_groups = []
        for pg in param_groups:
            params_no_wd = []
            params_wd = []
            params = pg.pop('params')
            for p in params:
                # original_name: set by the models that name a parameter group's members; the others have no such embeddings
                if p.ndim == 1 or getattr(p, 'original_name', '').startswith('llm_adapter.embed'):
                    params_no_wd.append(p)
                else:
                    params_wd.append(p)
            pg_no_wd = pg.copy()
            pg['params'] = params_wd
            pg_no_wd['params'] = params_no_wd
            pg_no_wd['weight_decay'] = 0
            if optim_type_lower == 'genericoptim':
                # If we aren't using weight decay, don't use Muon either (handles LLM adapter embed properly)
                pg_no_wd['muon'] = False
                pg_no_wd['adamuon'] = False
                pg_no_wd['normuon'] = False
            if len(params_wd) > 0:
                new_param_groups.append(pg)
            if len(params_no_wd) > 0:
                new_param_groups.append(pg_no_wd)
        param_groups = new_param_groups
        if zero:
            # One dtype per flattened ZeRO group.
            param_groups = zero_engine.split_groups_by_dtype(param_groups)

        if pipeline_model.mpu().get_data_parallel_world_size() > 1:
            with same_random_numbers(pipeline_model.mpu().get_pipe_parallel_rank()):
                optimizer = klass(param_groups, *args, **kwargs)
            step_alike(optimizer, lambda: model_engine.global_steps)
        else:
            optimizer = klass(param_groups, *args, **kwargs)
        if zero:
            zero_layout[:] = zero_engine.param_group_layout(pipeline_model, optimizer)
        if collective == 'prodigy':
            sync_prodigy(optimizer, pipeline_group)
        return optimizer

    # A refusal raised on one pipeline stage only (no trainable parameter there, a model's
    # get_param_groups check) must stop the other stages too, not leave them waiting.
    error = None
    try:
        if zero == 3 and teacher is not None and teacher.layers is not None:
            shared = model_teacher.shared_with_student(pipeline_model, teacher.layers)
            if shared:
                raise ValueError(f'[zero] stage = 3 shards the parameters across the GPUs, and the [teacher] runs layers that '
                                 f'hold {len(shared)} of the model\'s own parameters (e.g. {shared[0]}: a text encoder '
                                 'both run), which ZeRO-3 would empty between uses. Use [zero] stage = 2 for this model '
                                 'with a [teacher].')
        if zero:
            model_engine = zero_engine.create_engine(args, pipeline_model, ds_config, get_optimizer, parameters_to_train,
                                                       config['zero'])
        else:
            model_engine._configure_optimizer(get_optimizer, parameters_to_train)
    except Exception as e:
        error = e
    all_ok(error)
    if loop is not None:
        loop.after_optimizer()
    if zero:
        model_engine.param_group_layout = zero_layout
    # With ZeRO the engine's optimizer is DeepSpeed's sharding wrapper; the schedulers and the param-group edits below
    # work on the optimizer it wraps, whose groups the wrapper steps with.
    optimizer = model_engine.optimizer.optimizer if zero else model_engine.optimizer
    check_prodigy_learning_rates(optimizer, config['optimizer']['type'].lower(),
                                 config['optimizer'].get('gradient_release', False), config['pipeline_stages'])

    model.model_engine = model_engine
    startup_timing.mark('optimizer')
    if maker is not None:
        # The weights are still those the run starts from, also in a resumed one.
        maker.attach(model_engine, pipeline_model, loss_fn)
        if isinstance(maker, RLRun):
            # One prompt per replica at a time.
            micro_batch_size_per_gpu = image_micro_batch_size_per_gpu = {None: 1}

    # One node may read other caches than the others.
    error = None
    try:
        train_data.post_init(
            model_engine.grid.get_data_parallel_rank(),
            model_engine.grid.get_data_parallel_world_size(),
            micro_batch_size_per_gpu,
            1 if maker is not None else model_engine.gradient_accumulation_steps(),
            image_micro_batch_size_per_gpu,
        )
        for eval_data in eval_data_map.values():
            eval_data.post_init(
                model_engine.grid.get_data_parallel_rank(),
                model_engine.grid.get_data_parallel_world_size(),
                eval_micro_batch_size_per_gpu,
                config['eval_gradient_accumulation_steps'],
                eval_image_micro_batch_size_per_gpu,
            )
    except Exception as e:
        error = e
    all_ok(error)
    node_check.check_batches({'(training)': train_data, **eval_data_map})
    ignored = [data.ignored_read_keys() for data in (train_data, *eval_data_map.values())]
    for key in ('cache_read_threads', 'media_decode_threads'):
        if key in config and all(key in reasons for reasons in ignored):
            warn_ignored(f'{key} is ignored: {ignored[0][key]}.')

    # Might be useful because we set things in fp16 / bf16 without explicitly enabling Deepspeed fp16 mode.
    # Unsure if really needed. The trained weights are the adapter's when there is one: an fp32
    # adapter keeps its gradients in fp32 through the data-parallel all-reduce.
    communication_data_type = config['adapter']['dtype'] if 'adapter' in config else config['model']['dtype']
    if not zero:
        model_engine.communication_data_type = communication_data_type
    model.free_unused_text_encoder(model_engine)

    # One worker reads the cached rows and decodes the pictures of a batch in threads (cache_read_threads,
    # media_decode_threads). More of them pay off when videos are decoded while training, one at a time in each.
    dataloader_workers = config.get('dataloader_workers', dataset_util.default_dataloader_workers(config))
    dataloader_kwargs = {'num_dataloader_workers': dataloader_workers, 'text_encoding': text_encoding,
                         'vae_encoding': vae_encoding}
    inputs_device = batch_device.input_device(model_engine, config)
    if maker is not None:
        if config[batch_device.PIN_KEY]:
            warn_ignored(f'{batch_device.PIN_KEY} is ignored: [rl] and [turbo] take their rows from the dataset on the CPU.')
        loader_class = PromptLoader if isinstance(maker, RLRun) else maker.loader_class
        train_dataloader = loader_class(train_data, model_engine, model, **dataloader_kwargs)
        steps_per_epoch = maker.steps_per_epoch(len(train_dataloader))
    else:
        train_dataloader = dataset_util.PipelineDataLoader(
            train_data, model_engine, model_engine.gradient_accumulation_steps(), model, **dataloader_kwargs,
            teacher=teacher if teacher_pipeline is None and teacher_config is not None else None, device=inputs_device,
            pin_memory=batch_device.pins_memory(config, inputs_device, dataloader_kwargs['num_dataloader_workers']),
        )
        steps_per_epoch = len(train_dataloader) // model_engine.gradient_accumulation_steps()
    startup_timing.mark('batching (post_init) and dataloader')

    scheduler_type = config.get('lr_scheduler', 'constant')
    lr_scheduler = create_lr_scheduler(
        optimizer,
        scheduler_type,
        total_steps=config['epochs'] * steps_per_epoch,
        warmup_steps=config['warmup_steps'],
        num_cycles=config.get('lr_scheduler_num_cycles', 1),
        min_ratio=config.get('lr_scheduler_min_ratio'),
    )
    model_engine.lr_scheduler = lr_scheduler

    if 'force_constant_lr' in config:
        # The rate every group will have (set for good below, after a resume restores the optimizer): the
        # startup checks of the two decays that follow compare it with their strength.
        for pg in optimizer.param_groups:
            pg['lr'] = pg['initial_lr'] = config['force_constant_lr']

    # Before a resume replaces the weights: each tensor's reference RMS is the one it had at launch.
    # Only data-parallel rank 0 of each stage reports the metrics, the replicas hold the same weights.
    # A build can fail on one pipeline stage only; all_ok stops the others too, before require_match's
    # collective would wait for it.
    outlier_decay = None
    if 'outlier_decay' in config and config['outlier_decay']['rate'] > 0:
        error = None
        try:
            outlier_decay = OutlierDecay.build(
                pipeline_model.named_parameters(), optimizer, config['outlier_decay'],
                contributes=model_engine.grid.get_data_parallel_rank() == 0,
            )
        except Exception as e:
            error = e
        all_ok(error)
        if model_engine.grid.get_data_parallel_rank() == 0:
            print(f'stage {model_engine.grid.get_pipe_parallel_rank()}: {outlier_decay.describe()}')
        outlier_decay.require_match()

    # Also before a resume: the launch weights are the anchors the decay pulls toward.
    weight_decay_target = None
    if weight_decay_target_active(config):
        error = None
        try:
            weight_decay_target = WeightDecayTarget.build(pipeline_model.named_parameters(), optimizer, config)
        except Exception as e:
            error = e
        all_ok(error)
        if model_engine.grid.get_data_parallel_rank() == 0:
            print(f'stage {model_engine.grid.get_pipe_parallel_rank()}: {weight_decay_target.describe()}')
        weight_decay_target.require_match()

    step = 1
    examples = global_batch_size
    loss_average = LossAverage(config['loss_average_steps'])
    # make sure to do this before calling model_engine.set_dataloader(), as that method creates an iterator
    # which starts creating dataloader internal state
    if resume_from_checkpoint:
        restore = None
        if turbo_config.is_on(config):
            maker.check_checkpoint(Path(run_dir) / resume_tag, args.reset_optimizer)
        if layer_shift:
            if is_main_process():
                print(f'The checkpoint has the layout from before {layer_shift} layer(s) without parameters '
                      'were put in front; loading it shifted. Its next save has the new layout.')
            restore = shift_checkpoint_layers(model_engine.module, layer_shift)
        if zero:
            # Every rank reads the record; one failing (a volume error) stops all.
            error = None
            try:
                check_zero_param_groups(run_dir, resume_tag, zero_layout, zero, not args.reset_optimizer)
            except Exception as e:
                error = e
            all_ok(error)
        param_groups = optimizer.param_groups.copy()
        names_before = group_names(optimizer.param_groups)
        # Before the load, whose optimizer state of another split fails with an error that does not say why.
        if not zero:
            memory_partition.check_resumed_partition(
                memory_partition.read_saved_parts(run_dir, resume_tag), getattr(model_engine.module, 'parts', None),
                args.reset_optimizer)
        error = None
        try:
            # A ZeRO-2 checkpoint of another number of GPUs, with the optimizer reset: its weights are in one file whatever
            # the count, only the optimizer state is sharded by GPU. DeepSpeed then loads the module alone and rebuilds
            # its float32 copies from it.
            module_only = (zero == 2 and args.reset_optimizer
                           and zero_optimizer_ranks(run_dir, resume_tag) != set(range(dist.get_world_size())))
            if module_only and is_main_process():
                print('The checkpoint was saved on another number of GPUs: loading its weights only (--reset_optimizer).')
            load_path, client_state = model_engine.load_checkpoint(
                run_dir,
                tag=resume_tag,
                load_module_only=module_only,
                load_module_strict=False,
                load_lr_scheduler_states='force_constant_lr' not in config and not args.reset_optimizer and not args.reset_optimizer_params,
                load_optimizer_states=not args.reset_optimizer,
            )
        except Exception as e:
            # Each rank reads files of its own.
            error = e
        finally:
            if restore is not None:
                restore()
        all_ok(error)
        if module_only:
            zero_engine.restore_counters(model_engine, client_state)
        if not args.reset_optimizer:
            check_resumed_param_groups(names_before, group_names(optimizer.param_groups))
        if args.reset_optimizer_params:
            optimizer.param_groups = param_groups
        dist.barrier()  # just so the print below doesn't get swamped
        assert load_path is not None
        if args.reset_dataloader:
            train_dataloader.resume_epoch_only(client_state['custom_loader']['epoch'])
        else:
            train_dataloader.load_state_dict(client_state['custom_loader'])
        step = client_state['step'] + 1
        if 'examples' in client_state:
            examples = client_state['examples'] + global_batch_size
        else:
            examples = step * global_batch_size
        # Checkpoints from before it start the averages afresh.
        if 'loss_average' in client_state:
            loss_average.load_state_dict(client_state['loss_average'])
        if loss_scaler is not None and 'loss_scaler' in client_state:
            loss_scaler.load_state_dict(client_state['loss_scaler'])
        del client_state
        if is_main_process():
            print(f'Resuming training from checkpoint. Resuming at epoch: {train_dataloader.epoch}, step: {step}')
        startup_timing.mark('loading the checkpoint')

    if 'force_constant_lr' in config:
        model_engine.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
        for pg in optimizer.param_groups:
            pg['lr'] = pg['initial_lr'] = config['force_constant_lr']

    # The optimizer state of a run with weight_decay_target holds its groups with a decay of 0; give them the
    # decay they had, then let this run's own setting take over the groups it acts on.
    if resume_from_checkpoint and restore_optimizer_decay(optimizer) and weight_decay_target is None:
        if is_main_process():
            print('The checkpoint was saved with weight_decay_target on; the weight decay of those groups is back on.')
    if weight_decay_target is not None:
        weight_decay_target.claim_groups()

    eval_dataloaders = {
        name: dataset_util.PipelineDataLoader(eval_data, model_engine, config['eval_gradient_accumulation_steps'], model,
                                              num_dataloader_workers=0, text_encoding=text_encoding,
                                              vae_encoding=vae_encoding, device=inputs_device)
        for name, eval_data in eval_data_map.items()
    }

    oplora_projector = None
    if is_adapter and config['adapter']['oplora']:
        oplora_projector = OPLoRAProjector.build(
            model_engine.module,
            rank=config['adapter']['oplora_rank'],
            full_svd=config['adapter']['oplora_full_svd'],
            base_seed=config['adapter']['oplora_seed'],
            exclude_names=model.oplora_exclude_names,
        )
        if is_main_process():
            print(oplora_projector.describe())

    ema = None
    if 'ema_decay' in config:
        # After the optimizer (get_param_groups may freeze zero-lr groups) and after a resume
        # restored the weights. Only data-parallel rank 0 of each stage keeps the average: the
        # replicas hold identical weights and only those ranks save.
        holds_ema = model_engine.grid.get_data_parallel_rank() == 0
        if zero == 3:
            # The parameters are sharded: every rank walks them all and gathers each; one rank holds the average.
            ema = GatheredParameterEMA(
                pipeline_model.named_parameters(), holds_ema,
                config['ema_decay'], config['ema_update_every'], config['ema_start_step'],
                config['ema_device'], is_adapter=is_adapter, dtype=config['ema_dtype'],
            )
        else:
            ema = ParameterEMA(
                pipeline_model.named_parameters() if holds_ema else [],
                config['ema_decay'], config['ema_update_every'], config['ema_start_step'],
                config['ema_device'], is_adapter=is_adapter, dtype=config['ema_dtype'],
            )
        # Read on the rank that holds the average: its failure (a volume error, a mismatching ema_init_path) must stop
        # every rank before the next collective.
        error = None
        try:
            if resume_from_checkpoint:
                tag = resume_tag
                found, missing = load_ema_checkpoint(ema, run_dir, tag)
                if holds_ema and missing:
                    print(f'WARNING: stage {model_engine.grid.get_pipe_parallel_rank()}: checkpoint {tag} has no EMA for '
                          f'{len(missing)} of {len(ema)} parameters (EMA was off or the run changed); their average '
                          'starts from the current weights.')
                if config.get('ema_init_path') and found:
                    if holds_ema:
                        print(f'Resuming: the EMA comes from checkpoint {tag}; ema_init_path is not used.')
                elif config.get('ema_init_path'):
                    # The checkpoint was saved without EMA (it was off): start the average from ema_init_path, as a new
                    # run would, rather than from the current weights.
                    loaded = load_ema_weights(ema, config['ema_init_path'])
                    if holds_ema:
                        print(f'EMA (stage {model_engine.grid.get_pipe_parallel_rank()}): checkpoint {tag} has none; all '
                              f'{loaded} tensors start from {config["ema_init_path"]}')
            elif config.get('ema_init_path'):
                loaded = load_ema_weights(ema, config['ema_init_path'])
                if holds_ema:
                    print(f'EMA (stage {model_engine.grid.get_pipe_parallel_rank()}): all {loaded} tensors start '
                          f'from {config["ema_init_path"]}')
        except Exception as e:
            error = e
        all_ok(error)
        if zero == 3:
            ema.sync()
        if holds_ema:
            print(f'EMA (stage {model_engine.grid.get_pipe_parallel_rank()}): {len(ema)} tensors, '
                  f'{ema.num_bytes() / 1024**3:.2f} GB {config["ema_dtype"]} on {ema.device}, decay {config["ema_decay"]}, '
                  f'every {config["ema_update_every"]} step(s), from step {config["ema_start_step"]}')

    epoch = train_dataloader.epoch
    tb_writer = SummaryWriter(log_dir=run_dir, max_queue=1000) if is_main_process() else None
    saver = utils.saver.Saver(args, config, is_adapter, run_dir, model, train_dataloader, model_engine, pipeline_model,
                              ema=ema, loss_average=loss_average, maker=maker, loop=loop)
    if resume_from_checkpoint and not (args.reset_optimizer or args.reset_optimizer_params or args.reset_dataloader):
        # Stopped before its first step, the run has nothing that is not in the checkpoint it came from.
        saver.checkpointed_step = step - 1

    if is_main_process() and (retention := utils.saver.describe_retention(config)):
        print(retention)

    step_stats = StepStats(model_engine, config['log_update_norm'], config['optimizer'].get('gradient_release', False))
    steps_per_print = config.get('steps_per_print', 1)

    disable_block_swap_for_eval = config.get('disable_block_swap_for_eval', False)
    if config['eval_before_first_step'] and not resume_from_checkpoint:
        evaluate(model, model_engine, eval_dataloaders, tb_writer, 0, config['eval_gradient_accumulation_steps'], disable_block_swap_for_eval)

    if tb_writer is not None:
        saver.before_quit.append(tb_writer.flush)
    if config['save_on_sigterm']:
        stop_signal.install()

    if previews is not None:
        previews.start(model_engine, pipeline_model, ema, run_dir, tb_writer, wandb if wandb_enable and is_main_process() else None,
                       vae_in_loader=vae_encoding is not None)
        if config[preview.KEY]['before_first_step'] and not resume_from_checkpoint:
            previews.make(0)
            saver.quit_if_terminated(0, 0)

    if maker is not None:
        resumed_from = Path(run_dir) / resume_tag if resume_from_checkpoint else None
        if isinstance(maker, RLRun):
            maker.start(train_dataloader, run_dir, tb_writer, wandb if wandb_enable and is_main_process() else None,
                        vae_in_loader=vae_encoding is not None, resumed_from=resumed_from)
        else:
            maker.start(train_dataloader, run_dir, ema, resumed_from,
                        weights_only=args.reset_optimizer, new_params=args.reset_optimizer_params)

    startup_timing.mark('EMA, saver and the rest')
    startup_timing.report()
    attention_reported = False
    empty_cuda_cache()
    final_model_name = None
    already_complete = training_is_complete(epoch, step, config)
    step_timeline.start(config[step_timeline.KEY], step_timeline.reading_notes(config),
                        getattr(model_engine, 'stage_id', 0), getattr(model_engine, 'num_stages', 1))
    # Nothing is trained here, so nothing is saved either, but for the model of a run that was cut off before it.
    saved = checkpointed = already_complete
    if already_complete and is_main_process():
        print(f'The checkpoint is the end of a finished run (epoch {epoch} of {config["epochs"]}, step {step - 1}'
              + (f', max_steps {config["max_steps"]}' if 'max_steps' in config else '')
              + '): nothing left to train. Raise epochs or max_steps to continue it.')
    if already_complete:
        final_model_name = f'epoch{epoch - 1}' if epoch > config['epochs'] else f'step{step - 1}'
        saved = not saver.is_missing(final_model_name)
    while not already_complete:
        step_started = time.monotonic()
        times = {}
        model_engine.reset_activation_shape()
        if teacher is not None:
            # Before the step's batch is prepared: whether the teacher still runs for it follows from the step.
            teacher.set_step(step)
        if loop is not None:
            loop.before_step()
        if teacher_pipeline is not None:
            # The teacher engine runs over this step's micro batches first, on every rank, and the last stage's
            # labels carry its output (model_teacher.TeacherPipeline).
            items = get_micro_batches_for_step(train_dataloader, model_engine)
            teacher_started = time.monotonic()
            with phase('teacher'):
                items = teacher_pipeline.attach(items)
            times['teacher_time'] = time.monotonic() - teacher_started
            iterator = hand_over(items)
        elif maker is not None:
            if nan_check is not None:
                # A NaN in the forwards of the rollouts is of this step too.
                nan_check.before_step(step)
            try:
                with phase('make'):
                    items = maker.next_step()
            except preview.Interrupted:
                # In the middle of making images: the last finished step is what there is to save.
                saver.quit_if_terminated(step - 1, examples - global_batch_size)
            iterator = None if items is None else iter(items)
        else:
            iterator = get_data_iterator_for_step(train_dataloader, model_engine)
        if nan_check is not None:
            nan_check.before_step(step)
        logged_step = step % config['logging_steps'] == 0 or step % steps_per_print == 0
        step_stats.before_step(logged_step)
        # Models whose loss changes with the step (MOSS-Image's stream penalty schedule); every
        # rank, as each pipeline stage's layers may read it.
        if hasattr(model, 'set_training_step'):
            model.set_training_step(step)
        if outlier_decay is not None:
            # DeepSpeed advances the scheduler inside train_batch, so the lr is read before it.
            outlier_decay.before_step()
        if weight_decay_target is not None:
            weight_decay_target.before_step()
        skipped_before = model_engine.skipped_steps
        train_started = time.monotonic()
        with fp8_training.step_scope(training=True):
            loss = model_engine.train_batch(iterator)
            with step_timeline.host_wait():
                loss = loss.item()
        times['train_time'] = time.monotonic() - train_started
        times['batch_time' if maker is None else 'make_time'] = train_started - step_started - times.get('teacher_time', 0)
        step_timeline.step_done()
        left_out = zero_skips is not None and model_engine.skipped_steps > skipped_before
        if zero_skips is not None:
            zero_skips.count(left_out)
        if not attention_reported:
            attention_util.report()
            fp8_training.report()
            attention_reported = True
        if nan_check is not None:
            nan_check.after_step(step, loss)
        # A step the guard dropped changed nothing, so what follows a step (the projections and
        # decays that act on its result, the EMA, the loss average) is left out for it.
        step_skipped = left_out or (nonfinite_guard is not None and nonfinite_guard.step_skipped)
        if step_skipped:
            if is_main_process():
                if left_out:
                    print(f'step {step}: skipped by DeepSpeed, the gradient is not finite (loss {loss:.4g}); '
                          f'{zero_skips.consecutive} in a row, {model_engine.skipped_steps} in all')
                elif nonfinite_guard.scale_overflow:
                    print(f'step {step}: skipped, the gradient overflowed at loss scale {loss_scaler.last_overflow_scale:g}; '
                          f'the scale is now {loss_scaler.scale:g} ({loss_scaler.overflows} overflows in all)')
                else:
                    print(f'step {step}: skipped, the gradient is not finite (loss {loss:.4g}); '
                          f'{nonfinite_guard.consecutive} in a row, {nonfinite_guard.skipped} in all')
            if outlier_decay is not None:
                outlier_decay.reset_metrics()
            (zero_skips if left_out else nonfinite_guard).check_patience()
        else:
            loss_average.add(loss, train_dataloader.kind)
        with phase('after_step'):
            if oplora_projector is not None and not step_skipped:
                oplora_projector.project()
            if outlier_decay is not None and not step_skipped:
                outlier_decay.apply(step)
            if weight_decay_target is not None and not step_skipped:
                weight_decay_target.apply(step)
            if loop is not None:
                loop.after_step()
            # After the projection and the decay, which are part of what the step changes.
            stats = step_stats.after_step() if logged_step else {}
        if stats and optimizer.param_groups:
            stats['train/lr'] = optimizer.param_groups[0]['lr']
        if logged_step:
            stats = {'train/loss_avg': loss_average.average(),
                     **(loss_average.averages_by_kind() if train_dataloader.kind else {}), **stats}
        if ema is not None and not step_skipped:
            with phase('ema'):
                ema.update(step)
        with phase('after_step'):
            maker_scalars = maker.after_step() if maker is not None else {}
        saver.agree()
        step_seconds = time.monotonic() - step_started

        # Before process_epoch, whose checkpoint must not carry the finished epoch's losses into
        # the next one.
        epoch_loss = loss_average.end_epoch() if train_dataloader.epoch != epoch else None
        new_epoch, checkpointed, saved = saver.process_epoch(epoch, step, examples)
        finished_epoch = True if new_epoch != epoch else False
        # More than one when a step of [rl] or [turbo] takes more rows than the dataset has.
        finished_epochs = range(epoch, train_dataloader.epoch)

        x_axis = examples if config['x_axis_examples'] else step

        # Models may expose extra per-step scalars. Reached through getattr so a model that
        # defines nothing logs nothing and is untouched by this. Some average them over the ranks,
        # which takes a collective and waits for the GPU: only on the steps that show them.
        extra_scalars = getattr(model, 'get_extra_log_scalars' if logged_step else 'drop_extra_log_scalars', lambda: None)() or {}
        extra_scalars = {**extra_scalars, **maker_scalars}
        if loop is not None:
            extra_scalars.update(loop.scalars(logged_step))
        if teacher_config is not None:
            # [teacher]: the loss toward the data and toward the teacher, over all ranks.
            if logged_step:
                extra_scalars = {**extra_scalars, **teacher.metrics.reduce()}
            else:
                teacher.metrics.drop()
        if nonfinite_guard is not None:
            extra_scalars = {**extra_scalars, **nonfinite_guard.log_scalars()}
        if loss_scaler is not None:
            extra_scalars = {**extra_scalars, **loss_scaler.log_scalars()}
        if outlier_decay is not None and logged_step:
            # A collective: every rank reaches it on the same steps.
            extra_scalars = {**extra_scalars, **outlier_decay.log_scalars()}
        # .get, because steps_per_print is read straight into the DeepSpeed config dict and is
        # never setdefault-ed onto config itself.
        if is_main_process():
            extra_scalars = {**extra_scalars, **step_timing(step_seconds, global_batch_size, times)}
        if is_main_process() and (extra_scalars or stats) and step % steps_per_print == 0:
            # Echoed to the console as well as Tensorboard. A run on a cluster usually has no
            # Tensorboard to hand, and a number nobody can see is not much better than no number:
            # teacher guidance in particular looks identical whether lambda is 0.9 or has decayed
            # to 0. On the steps_per_print cadence, because logging_steps defaults to every step.
            summary = '  '.join(f'{name.rsplit("/", 1)[-1]}={value:.4g}'
                                for name, value in {'train/loss': loss, **stats, **extra_scalars}.items())
            model_engine._report_progress(model_engine.global_steps)
            print(f'step {step}: {summary}')

        automagic_lrs = None
        if step % config['logging_steps'] == 0 and config['optimizer']['type'].lower() in ('automagic', 'genericoptim'):
            # A collective: a stage without trainable weights has another optimizer and joins as well.
            automagic_lrs = _get_automagic_lrs(optimizer, pipeline_model.mpu().get_model_parallel_group())
        if is_main_process() and step % config['logging_steps'] == 0:
            if 'train/grad_norm' not in stats and hasattr(optimizer, '_grad_norm'):
                # Gradient release: GenericOptim's own norm, the only one there is.
                stats['train/grad_norm'] = optimizer._grad_norm
            scalars = {'train/loss': loss, **stats, **extra_scalars}
            if wandb_enable:
                wandb.log({**scalars, 'step': x_axis})
            if optimizer.__class__.__name__ == 'Prodigy':
                scalars['train/prodigy_d'] = get_prodigy_d(optimizer)
            write_scalars(tb_writer, scalars, x_axis)
            if automagic_lrs is not None:
                lrs, avg_lr = automagic_lrs
                if avg_lr > 0:
                    tb_writer.add_histogram(f'train/automagic_lrs', lrs, x_axis)
                    tb_writer.add_scalar(f'train/automagic_avg_lr', avg_lr, x_axis)

        if time_per_phase := step_timeline.report(step):
            write_scalars(tb_writer, time_per_phase, x_axis)
            if wandb_enable:
                wandb.log({**time_per_phase, 'step': x_axis})

        eval_due = ((config['eval_every_n_steps'] and step % config['eval_every_n_steps'] == 0)
                    or utils.saver.last_due(config['eval_every_n_epochs'], finished_epochs) is not None)
        if eval_due and not saver.is_terminated():
            evaluate(model, model_engine, eval_dataloaders, tb_writer, x_axis, config['eval_gradient_accumulation_steps'], disable_block_swap_for_eval)
            saver.ask_again()

        if finished_epoch:
            if is_main_process():
                tb_writer.add_scalar(f'train/epoch_loss', epoch_loss, epoch)
                if wandb_enable:
                    wandb.log({'train/epoch_loss': epoch_loss, 'epoch': epoch})
            if new_epoch is None:
                final_model_name = f'epoch{finished_epochs[-1]}'
                preview_due = previews is not None and previews.due(step, finished_epochs)
                break
        preview_due = previews is not None and previews.due(step, finished_epochs)
        epoch = new_epoch

        checkpointed, saved = saver.process_step(step, examples)
        if 'max_steps' in config and step >= config['max_steps']:
            final_model_name = f'step{step}'
            break
        if preview_due:
            previews.make(step, x_axis)
            saver.quit_if_terminated(step, examples)
        step += 1
        examples += global_batch_size

    # Save final model and training state checkpoint, unless we just saved them. The model
    # first, as in the saver: resuming from the checkpoint never skips a save.
    if not saved:
        saver.save_model(final_model_name)
    if not checkpointed:
        saver.save_checkpoint(step, examples)
    if not already_complete:
        saver.prune(step)
        if preview_due:
            # After the final save, which must not wait for them.
            previews.make(step, x_axis)
    attention_util.report()
    fp8_training.report()

    if is_main_process():
        print('TRAINING COMPLETE!')
    rank_watch.stop()
