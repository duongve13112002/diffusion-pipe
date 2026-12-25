from pathlib import Path
import json
import os
import shutil
import time
import sys

import torch
from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine
from deepspeed.utils.logging import logger

from utils.common import all_ok, fsync_dir, is_main_process, torch_save_atomic, warn_ignored, write_atomic
from utils import memory_partition, stop_signal
from utils.checkpoint_layout import PARAM_GROUPS_FILE
from utils.dora import saved_key, saved_value
from utils.ema import EMA_SUBDIR, save_ema_checkpoint
from utils.step_timing import suspended
from utils.zero_engine import gathered


def convert_state_dict_dtype(state_dict, dtype, keep_float32=()):
    """keep_float32: name prefixes of tensors a model keeps in float32 (checkpoint islands such as MiniMax-H3-Image's
    output heads): they are moved to the CPU but not rounded."""
    for key, v in state_dict.items():
        keep = v.is_floating_point() and key.startswith(tuple(keep_float32))
        state_dict[key] = v.to(device='cpu', dtype=torch.float32 if keep else dtype)


def publish_dir(staging, final):
    """Make the fully written directory `staging` appear as `final`: fsync its files, then rename.

    A directory already at `final` (the same name saved again, e.g. a manual save on a step that
    was just saved) is moved aside first and removed only once the new one is in place.
    """
    staging, final = Path(staging), Path(final)
    for root, _, files in os.walk(staging):
        for file in files:
            # Windows fsyncs (FlushFileBuffers) only a handle open for writing.
            fd = os.open(Path(root) / file, os.O_RDWR if os.name == 'nt' else os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        fsync_dir(root)
    old = None
    if final.exists():
        old = final.with_name(f'.{final.name}.old-{os.getpid()}-{time.monotonic_ns()}')
        os.replace(final, old)
    os.replace(staging, final)
    fsync_dir(final.parent)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def remove_unpublished_saves(save_root):
    """Remove what interrupted saves left behind (see publish_dir): staging directories that were
    never renamed into place, and replaced directories that were not yet removed. Called before
    any save of this run starts, so none of them is in use."""
    save_root = Path(save_root)
    if not save_root.is_dir():
        return
    # publish_dir moves an existing save aside before renaming the new one in: a crash between
    # the two renames leaves only the old one, which goes back into place.
    for pattern in ('.*.old-*', f'*/.{EMA_SUBDIR}.old-*'):
        for old in sorted(save_root.glob(pattern), reverse=True):
            final = old.with_name(old.name[1:].split('.old-')[0])
            if old.is_dir() and not final.exists():
                logger.info(f'Restoring {final} from {old}')
                os.replace(old, final)
                fsync_dir(final.parent)
    for pattern in ('.*.partial', f'*/.{EMA_SUBDIR}.partial', '.*.old-*', f'*/.{EMA_SUBDIR}.old-*'):
        for path in save_root.glob(pattern):
            if path.is_dir():
                logger.info(f'Removing unfinished save {path}')
                shutil.rmtree(path, ignore_errors=True)
    # Files that write_atomic was writing when the process was killed (`latest`, the files of a
    # training checkpoint).
    for pattern in ('.*.tmp-*', '*/.*.tmp-*'):
        for path in save_root.glob(pattern):
            if path.is_file():
                logger.info(f'Removing unfinished file {path}')
                path.unlink(missing_ok=True)


def read_latest(save_root):
    """The tag `latest` names (the checkpoint a resume loads), or None when there is none yet."""
    try:
        return (Path(save_root) / 'latest').read_text().strip()
    except FileNotFoundError:
        return None


class _CheckpointWrites:
    """DeepSpeed's checkpoint engine for one save_checkpoint call. Each file is written under a
    temporary name and renamed into place, and a failed write is kept instead of raised:
    DeepSpeed has barriers after the writes, and a rank that raised before them would leave the
    others waiting there until the process group times out. Saver.save_checkpoint raises it on
    every rank once DeepSpeed returns."""

    def __init__(self, engine):
        self.engine = engine
        self.error = None

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def _guard(self, write, *args, **kwargs):
        if self.error is not None:
            return
        try:
            write(*args, **kwargs)
        except Exception as e:
            self.error = e

    def makedirs(self, path, exist_ok=False):
        self._guard(self.engine.makedirs, path, exist_ok=exist_ok)

    def save(self, state_dict, path):
        if isinstance(self.engine, TorchCheckpointEngine):
            self._guard(torch_save_atomic, state_dict, path,
                        _use_new_zipfile_serialization=self.engine.zipfile_serialization)
        else:
            self._guard(self.engine.save, state_dict, path)


def prune_old_checkpoints(save_root, prefix, keep, dry_run=False, keep_every=None, key='keep_last_n_checkpoints',
                          reached=None):
    """Keep the `keep` highest-numbered `<prefix><N>` directories under save_root, delete the rest.

    Each kind is counted on its own, so keep=3 means three epoch* AND three step* AND three
    global_step*, not three in total. They are produced by different triggers at different rates
    and pruning them together would let a fast trigger evict a slow one.

    Ordered by the number in the name, not by mtime: a resumed run rewrites older directories'
    timestamps, and the number is what actually says which checkpoint is later.

    The newest is never deleted, nor the one `latest` names: that is the tag a resume loads, and
    deleting it turns a prunable cache into an unrecoverable run. A global_step* newer than
    `latest` is one whose save did not finish: it is neither counted nor removed here (its next
    save replaces it), so `keep` complete checkpoints remain.

    keep_every: those whose number is a multiple of it stay as well, on top of the `keep` last ones.
    key: the config key the messages name.
    reached: how far the run is. Those of a higher number are from before it was taken back to an earlier checkpoint; they
    are neither counted nor removed until the run has passed them, or a model just saved would be the oldest and go.

    Returns the paths removed (or that would be, under dry_run).
    """
    if not keep or keep < 1:
        return []
    save_root = Path(save_root)
    if not save_root.is_dir():
        return []

    numbered = []
    for path in save_root.iterdir():
        if not path.is_dir() or not path.name.startswith(prefix):
            continue
        suffix = path.name[len(prefix):]
        if suffix.isdecimal():
            numbered.append((int(suffix), path))

    try:
        latest = read_latest(save_root)
    except OSError as e:
        # Not knowing which one a resume loads, delete none of them.
        logger.warning(f'{key}: could not read {save_root / "latest"} ({e}); not pruning')
        return []
    if latest is not None and latest.startswith(prefix) and latest[len(prefix):].isdecimal():
        numbered = [(n, path) for n, path in numbered if n <= int(latest[len(prefix):])]
    if reached is not None:
        numbered = [(n, path) for n, path in numbered if n <= reached]
    numbered.sort(key=lambda pair: pair[0])
    doomed = [path for n, path in numbered[:-keep]
              if path.name != latest and not (keep_every and n % keep_every == 0)] if len(numbered) > keep else []
    if not dry_run:
        for path in doomed:
            logger.info(f'{key}: removing {path.name}')
            shutil.rmtree(path, ignore_errors=True)
    return doomed


# Each kind is counted separately, so a directory belongs to exactly one of these. The names
# do not collide despite the shared word: startswith is applied to the whole prefix, and
# 'global_step500' does not start with 'step'. Order here carries no meaning.
CHECKPOINT_PREFIXES = ('epoch', 'step', 'global_step')


# The kinds that are saved models or adapters, and the key that keeps every Nth of them for good.
MODEL_PREFIXES = {'epoch': 'keep_model_every_n_epochs', 'step': 'keep_model_every_n_steps'}
KEEP_ALL = 'all'


def check_retention_settings(config):
    """Refuse a retention setting that would delete what the user did not mean to lose, and say which saved models a
    run will delete."""
    for key in ('keep_last_n_checkpoints', 'keep_last_n_models'):
        if key not in config or (key == 'keep_last_n_models' and config[key] == KEEP_ALL):
            continue
        keep = config[key]
        if not isinstance(keep, int) or isinstance(keep, bool) or keep < 2:
            raise ValueError(
                f'{key} must be an integer >= 2' + (f' or "{KEEP_ALL}"' if key == 'keep_last_n_models' else '')
                + f', got {keep!r}: with 1, a torn newest checkpoint leaves nothing to resume from. '
                  'Remove the key to keep every checkpoint.')
    for key in MODEL_PREFIXES.values():
        if key not in config:
            continue
        every = config[key]
        if not isinstance(every, int) or isinstance(every, bool) or every < 1:
            raise ValueError(f'{key} must be an integer >= 1, got {every!r}')
        if models_to_keep(config) is None:
            warn_ignored(f'{key} is ignored: no saved model is ever deleted without keep_last_n_models '
                         '(or keep_last_n_checkpoints).')


def models_to_keep(config):
    """How many saved models of each kind stay: keep_last_n_models, or keep_last_n_checkpoints without it. None: all."""
    keep = config.get('keep_last_n_models', config.get('keep_last_n_checkpoints'))
    return None if keep == KEEP_ALL else keep


def describe_retention(config):
    """What happens to old saves, for the startup log, or None when everything stays."""
    models, checkpoints = models_to_keep(config), config.get('keep_last_n_checkpoints')
    if not models and not checkpoints:
        return None
    every = ', '.join(f'{prefix}<N> with N a multiple of {config[key]}' for prefix, key in MODEL_PREFIXES.items() if key in config)
    kept = f'the last {models} epoch<N> and the last {models} step<N>' + (f', and every {every}' if every else '')
    return (f'Old saves: models (their ema/ included): {kept if models else "all stay"}; '
            f'training checkpoints: {f"the last {checkpoints} stay" if checkpoints else "all stay"}'
            + ('. Set keep_last_n_models to keep another number of models than of checkpoints ("all" for every one).'
               if models and 'keep_last_n_models' not in config else ''))


def prune_all_checkpoint_kinds(config, save_root, step=None, epoch=None):
    """Apply keep_last_n_checkpoints and keep_last_n_models to every kind that accumulates, each counted separately. `step`
    and `epoch`: the last ones the run has finished."""
    if not is_main_process():
        return
    for prefix in CHECKPOINT_PREFIXES:
        if prefix not in MODEL_PREFIXES:
            prune_old_checkpoints(save_root, prefix, config.get('keep_last_n_checkpoints'))
            continue
        key = 'keep_last_n_models' if 'keep_last_n_models' in config else 'keep_last_n_checkpoints'
        prune_old_checkpoints(save_root, prefix, models_to_keep(config), keep_every=config.get(MODEL_PREFIXES[prefix]), key=key,
                              reached={'epoch': epoch, 'step': step}[prefix])


last_checkpoint_time = None
def last_due(every, epochs):
    """The last of these epochs that is a multiple of `every`, or None. epochs: a range of those a step has finished, which are
    several when it takes more examples than the dataset has."""
    return next((epoch for epoch in reversed(epochs) if every and epoch % every == 0), None)


def need_to_checkpoint(config, epochs=None):
    global last_checkpoint_time

    if epochs is not None:
        if last_due(config.get('checkpoint_every_n_epochs'), epochs) is not None:
            last_checkpoint_time = time.time()
            return True
        else:
            return False

    if 'checkpoint_every_n_minutes' not in config:
        return False

    checkpoint = False
    # rank 0 tracks if we need to checkpoint, broadcasts to everyone else
    if is_main_process():
        current_time = time.time()
        if last_checkpoint_time is None:
            last_checkpoint_time = current_time
        elif (current_time - last_checkpoint_time) / 60 > config['checkpoint_every_n_minutes']:
            checkpoint = True
            last_checkpoint_time = current_time
    result = [checkpoint]
    torch.distributed.broadcast_object_list(result, src=0)
    return result[0]


# How long the writer of a save looks for the other stages' files: a volume shared between nodes
# can show a file written on another node a little late.
STAGE_FILE_WAIT_SECONDS = 180


def stage_files(tmp_dir, num_stages):
    """The weights file of every pipeline stage in tmp_dir, waiting a little for late ones. A save
    missing a stage must fail rather than publish part of the model."""
    paths = [Path(tmp_dir) / f'state_dict_{stage}.bin' for stage in range(num_stages)]
    deadline = time.monotonic() + STAGE_FILE_WAIT_SECONDS
    while missing := [p for p in paths if not p.is_file()]:
        if time.monotonic() > deadline:
            raise RuntimeError(
                f'{", ".join(p.name for p in missing)} not found in {tmp_dir}: the other pipeline stages '
                'wrote their weights there and it does not show them. output_dir must be on a volume that '
                'every node shares.'
            )
        time.sleep(1)
    return paths


def manual_save_signal(save_root):
    """(save, exit code or None) from the signal files the user can create in save_root: `save`, `save_quit`
    to save and quit, or `save_restart` to do that with SIGTERM's exit code, which has a job with a restart
    policy start again. Rank 0 alone looks and tells the others. Ranks reach this at different times
    (pipeline stages, other nodes), and a file seen by only some of them would send those into the
    save's collectives while the others go on training."""
    signal = [(False, None)]
    if is_main_process():
        for name, exit_code in (('save', None), ('save_quit', 0), ('save_restart', stop_signal.EXIT_CODE)):
            path = save_root / name
            if path.is_file():
                signal[0] = (True, exit_code)
                try:
                    os.remove(path)
                except OSError as e:
                    print(f'WARNING: could not remove the signal file {path}: {e}')
                break
    torch.distributed.broadcast_object_list(signal, src=0)
    return signal[0]


class Saver:
    def __init__(self, args, config, is_adapter, save_root, model, train_dataloader, model_engine, pipeline_model,
                 ema=None, loss_average=None, maker=None):
        self.args = args
        # An RLRun (utils/rl/run.py), a TurboRun (utils/turbo/run.py) or None: what it keeps besides the weights goes into
        # every checkpoint.
        self.maker = maker
        # utils.step_stats.LossAverage, or None. When set, every checkpoint carries its state.
        self.loss_average = loss_average
        # utils.ema.ParameterEMA, or None. When set, every save also writes its average to
        # <save dir>/ema/ and every checkpoint carries it.
        self.ema = ema
        self.config = config
        self.is_adapter = is_adapter
        self.save_root = Path(save_root)
        # Called before the run quits early (what has to reach the disk).
        self.before_quit = []
        self.checkpointed_step = None
        self.model = model
        self.train_dataloader = train_dataloader
        self.model_engine = model_engine
        self.pipeline_model = pipeline_model
        # ZeRO-3 shards the parameters: they are read one at a time while gathered, by every rank.
        self.gathers_parameters = bool(getattr(model_engine, 'zero_optimization_partition_weights', lambda: False)())
        if is_main_process():
            remove_unpublished_saves(self.save_root)

    def _save(self, name, ema, collect, write):
        """Gather the weights on data-parallel rank 0 of each stage, then write them from stage 0.

        The directory is built under a temporary name beside the real one and renamed into place
        once every file in it is on disk, so a crash or a network volume hiccup leaves either
        the previous save or none, never a torn one. Each step's failure is shared with every
        rank (all_ok) before the next collective, so a failed save stops the run instead of
        leaving the other ranks to wait out the process group timeout.
        """
        dp_id = self.model_engine.grid.get_data_parallel_rank()
        stage_id = self.model_engine.grid.get_pipe_parallel_rank()
        save_dir = self.save_root / name
        if ema:
            save_dir = save_dir / EMA_SUBDIR
        staging = save_dir.parent / f'.{save_dir.name}.partial'
        tmp_dir = staging / 'tmp'
        writer = dp_id == 0 and stage_id == 0

        error = None
        if writer:
            try:
                # Left by a save that was interrupted: never published, so nothing to keep.
                if staging.exists():
                    shutil.rmtree(staging)
                os.makedirs(tmp_dir)
            except Exception as e:
                error = e
        all_ok(error)

        error = None
        if dp_id == 0 or self.gathers_parameters:
            try:
                partial_state_dict = collect()
                self._raise_read_error()
                if dp_id == 0:
                    if 'save_dtype' in self.config:
                        convert_state_dict_dtype(partial_state_dict, self.config['save_dtype'], (*getattr(self.model, 'save_float32_prefixes', ()), *getattr(self.maker, 'save_float32_prefixes', ())))
                    torch_save_atomic(partial_state_dict, tmp_dir / f'state_dict_{stage_id}.bin')
            except Exception as e:
                error = e
        all_ok(error)

        error = None
        if writer:
            try:
                state_dict = {}
                for path in stage_files(tmp_dir, self.model_engine.num_stages):
                    state_dict.update(torch.load(path, weights_only=True, map_location='cpu'))
                shutil.rmtree(tmp_dir)
                finish = self.maker.saving(state_dict) if hasattr(self.maker, 'saving') else None
                write(staging, state_dict)
                if finish is not None:
                    finish(staging)
                shutil.copy(self.args.config, staging)
                publish_dir(staging, save_dir)
            except Exception as e:
                error = e
        all_ok(error)

    def _read(self, p, read):
        """read(p) on the weights of `p`. With ZeRO-3 every rank gathers it (a collective, the same parameter on all
        of them) and only data-parallel rank 0 reads and keeps a copy, as the gathered storage is released after."""
        if not self.gathers_parameters:
            return read(p)
        with gathered([p]):
            if self.model_engine.grid.get_data_parallel_rank() != 0 or getattr(self, '_read_error', None) is not None:
                return None
            try:
                return read(p).detach().to('cpu', copy=True)
            except Exception as e:
                # The other ranks are on their way to the next parameter's gather: keep walking, raise at the end.
                self._read_error = e
                return None

    def _raise_read_error(self):
        error, self._read_error = getattr(self, '_read_error', None), None
        if error is not None:
            raise error

    def save_adapter(self, name, ema=False):
        def collect():
            partial_state_dict = {}
            for param_name, p in self.pipeline_model.named_parameters():
                if p.requires_grad:
                    if not hasattr(p, 'original_name'):
                        logger.warning(f'WARNING: parameter {param_name} requires_grad but does not have original_name. Not saving it.')
                        continue
                    # TODO: maybe this needs to change if we ever have non-lora adapters?
                    key = p.original_name.replace('.default', '').replace('.modules_to_save', '')
                    value = self._read(p, (lambda p: self.ema.averaged(key, p)) if ema else (lambda p: p.detach()))
                    if value is not None:
                        # DoRA's magnitude vector goes by the name and shape ComfyUI and kohya read.
                        partial_state_dict[saved_key(key)] = saved_value(key, value)
            return partial_state_dict
        self._save(name, ema, collect, self.model.save_adapter)

    def save_full_model(self, name, ema=False):
        def collect():
            # With BF16_Optimizer, we get pickle errors unless we do p.detach(). I have no idea why.
            if ema:
                values = {p.original_name: self._read(p, lambda p: self.ema.averaged(p.original_name, p))
                          for p in self.pipeline_model.parameters() if hasattr(p, 'original_name')}
            else:
                values = {p.original_name: self._read(p, lambda p: p.detach())
                          for p in self.pipeline_model.parameters() if hasattr(p, 'original_name')}
            return {name: value for name, value in values.items() if value is not None}
        self._save(name, ema, collect, self.model.save_model)

    @suspended()
    def save_model(self, name):
        if is_main_process():
            print(f'Saving model to directory {name}')
        save = self.save_adapter if self.is_adapter else self.save_full_model
        save(name)
        if self.ema is not None:
            save(name, ema=True)

    @suspended()
    def save_checkpoint(self, step, examples):
        if self.model_engine.checkpoint_engine.is_decoupled():
            # Its files are written after save_checkpoint returns, so `latest` would come first.
            raise ValueError('A decoupled DeepSpeed checkpoint engine is not supported: remove the '
                             '"checkpoint" "writer" "decoupled" setting from the DeepSpeed config.')
        # DeepSpeed's own default tag, spelled out so the EMA file lands beside it.
        tag = f'global_step{self.model_engine.global_steps}'
        save_root = Path(self.save_root)

        # A directory of this tag that `latest` does not name is what a save cut short left;
        # DeepSpeed would write into it and keep its stale files.
        error = None
        if is_main_process():
            try:
                if (save_root / tag).exists() and read_latest(save_root) != tag:
                    logger.info(f'Removing unfinished checkpoint {save_root / tag}')
                    shutil.rmtree(save_root / tag)
            except Exception as e:
                error = e
        all_ok(error)

        if self.ema is not None:
            # The average lives on data-parallel rank 0 of each stage; each writes its own.
            error = None
            if self.model_engine.grid.get_data_parallel_rank() == 0:
                try:
                    save_ema_checkpoint(self.ema, self.save_root, tag, self.model_engine.grid.get_pipe_parallel_rank())
                except Exception as e:
                    error = e
            all_ok(error)
        if self.maker is not None:
            self.maker.save(save_root / tag)

        writes = _CheckpointWrites(self.model_engine.checkpoint_engine)
        self.model_engine.checkpoint_engine = writes
        try:
            self.model_engine.save_checkpoint(
                self.save_root,
                tag=tag,
                client_state={
                    'step': step,
                    'examples': examples,
                    'custom_loader': self.train_dataloader.state_dict(),
                    **({'loss_average': self.loss_average.state_dict()} if self.loss_average is not None else {}),
                    **({'loss_scaler': scaler.state_dict()}
                       if (scaler := getattr(self.model_engine, 'loss_scaler', None)) is not None else {}),
                },
                save_latest=False,
                exclude_frozen_parameters=True
            )
        finally:
            self.model_engine.checkpoint_engine = writes.engine
        all_ok(writes.error)

        # Last, once every rank's files are in place: a resume loads the tag `latest` names, so
        # a save that fails or is cut short before this resumes from the previous checkpoint.
        error = None
        if is_main_process():
            try:
                # With ZeRO, which parameters each optimizer group holds: its shards are tied to the groups by position
                # (utils/checkpoint_layout.py check_zero_param_groups).
                layout = getattr(self.model_engine, 'param_group_layout', None)
                if layout:
                    write_atomic(save_root / tag / PARAM_GROUPS_FILE, json.dumps(layout).encode())
                # The optimizer state is per stage: a resume under other stage boundaries is refused before
                # anything loads (utils/memory_partition.py), which needs them here and not inside DeepSpeed's files.
                parts = getattr(getattr(self.model_engine, 'module', None), 'parts', None)
                if parts is not None:
                    write_atomic(save_root / tag / memory_partition.PARTS_FILE,
                                 json.dumps({'parts': [int(b) for b in parts]}).encode())
                write_atomic(save_root / 'latest', tag.encode())
            except Exception as e:
                error = e
        all_ok(error)
        self.checkpointed_step = step

    @suspended()
    def prune(self, step):
        prune_all_checkpoint_kinds(self.config, self.save_root, step, self.train_dataloader.epoch - 1)

    def _is_last(self, step):
        return 'max_steps' in self.config and step >= self.config['max_steps']

    def is_missing(self, name):
        """Whether the model of that name was never saved, or not with its average. A collective."""
        folder = Path(self.save_root) / name
        result = [is_main_process() and not (folder.is_dir() and (self.ema is None or (folder / 'ema').is_dir()))]
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(result, src=0)
        return result[0]

    def process_epoch(self, epoch, step, examples):
        checkpointed, saved = False, False
        if self.train_dataloader.epoch != epoch:
            over = self.train_dataloader.epoch > self.config['epochs'] or self._is_last(step)
            if stop_signal.requested() and not over:
                # As in process_step: with the launcher's thirty seconds, what the run goes on from comes first.
                self.save_checkpoint(step, examples)
                checkpointed = True
            # The model before the checkpoint: resuming from that checkpoint never skips a save.
            finished = range(epoch, self.train_dataloader.epoch)
            if (due := last_due(self.config.get('save_every_n_epochs'), finished)) is not None:
                self.save_model(f'epoch{due}')
                saved = True
            if need_to_checkpoint(self.config, finished) and not checkpointed:
                self.save_checkpoint(step, examples)
                checkpointed = True
            if checkpointed or saved:
                # After both possible writes for this epoch, so a checkpoint and a model saved
                # on the same epoch are pruned in one pass.
                self.prune(step)
            epoch = self.train_dataloader.epoch
            if epoch > self.config['epochs']:
                return None, checkpointed, saved
            if is_main_process():
                print(f'Started new epoch: {epoch}')
        return epoch, checkpointed, saved

    def _quit(self, code=None):
        for flush in self.before_quit:
            flush()
        # The first process to leave with an error makes the launcher kill the others.
        torch.distributed.barrier()
        sys.exit(code)

    def _quit_terminated(self, step):
        if is_main_process():
            print(f'SIGTERM: the training checkpoint of step {step} is saved; resume with --resume_from_checkpoint', flush=True)
        self._quit(stop_signal.EXIT_CODE)

    def quit_if_terminated(self, step, examples):
        """After work that follows process_step and may take minutes (previews): save and quit if SIGTERM has arrived."""
        if not stop_signal.requested():
            return
        if step == 0:
            if is_main_process():
                print('SIGTERM before the first step: there is nothing to save', flush=True)
            self._quit(stop_signal.EXIT_CODE)
        if self.checkpointed_step != step:
            self.save_checkpoint(step, examples)
            self.prune(step)
        self._quit_terminated(step)

    def process_step(self, step, examples):
        checkpointed, saved = False, False
        # Look at some simple "signal files" the user can write to save and optionally quit manually
        should_manually_save, manual_exit_code = manual_save_signal(self.save_root)
        terminated = stop_signal.requested()
        if self._is_last(step):
            # The run ends by itself now, with its model and then a checkpoint. Not the other way round: a run resumed from
            # that checkpoint has nothing left to do.
            should_manually_save, manual_exit_code, terminated = False, None, False
        # Thirty seconds are no time to write the same checkpoint twice (process_epoch may just have).
        save_and_go = terminated and self.checkpointed_step != step

        if save_and_go:
            # Before a model that is due: this one is what the run goes on from.
            self.save_checkpoint(step, examples)
            checkpointed = True

        if 'save_every_n_steps' in self.config and step % self.config['save_every_n_steps'] == 0:
            self.save_model(f'step{step}')
            saved = True

        if not checkpointed and not self._is_last(step) and (need_to_checkpoint(self.config) or should_manually_save):
            self.save_checkpoint(step, examples)
            checkpointed = True

        if checkpointed or saved:
            self.prune(step)

        if terminated:
            self._quit_terminated(step)
        if manual_exit_code is not None:
            print('Manually quitting')
            self._quit(manual_exit_code)

        return checkpointed, saved
