from pathlib import Path
import hashlib
import json
import os
import shutil
import threading
import time
import sys
import uuid

import torch
from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine
from deepspeed.utils.logging import logger

from utils.common import all_ok, fsync_dir, is_main_process, max_over_ranks, torch_save_atomic, wait_if_watched, warn_ignored, write_atomic
from utils import memory_partition, rank_watch, stop_signal
from utils.checkpoint_layout import PARAM_GROUPS_FILE
from utils.dora import saved_key, saved_value
from utils.loop import files as loop_files
from utils.ema import EMA_SUBDIR, save_ema_checkpoint
from utils.step_timing import phase, suspended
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
    every rank once DeepSpeed returns. Before its last barrier the ranks wait for the slowest
    writer, which may take longer than that timeout."""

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

    def commit(self, info):
        wait_if_watched()
        return self.engine.commit(info)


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


def restart_checkpoint_clock():
    global last_checkpoint_time
    last_checkpoint_time = time.time()


def epoch_checkpoint_due(config, epochs):
    if last_due(config.get('checkpoint_every_n_epochs'), epochs) is None:
        return False
    restart_checkpoint_clock()
    return True


def minutes_checkpoint_due(config):
    """By this rank's clock; Saver.agree() goes by rank 0's."""
    if 'checkpoint_every_n_minutes' not in config:
        return False
    if last_checkpoint_time is None:
        restart_checkpoint_clock()
    return (time.time() - last_checkpoint_time) / 60 > config['checkpoint_every_n_minutes']


# How long the writer of a save looks for the other stages' files: a volume shared between nodes
# can show a file written on another node a little late.
STAGE_FILE_WAIT_SECONDS = 180


def stage_files(tmp_dir, stages):
    """The weights file of each of these pipeline stages in tmp_dir, waiting a little for late ones. A save
    missing a stage must fail rather than publish part of the model."""
    paths = [Path(tmp_dir) / f'state_dict_{stage}.bin' for stage in stages]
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


def read_parts(folder, stages):
    """The weights that the stages after the first one wrote there, whose files go."""
    state_dict = {}
    for path in stage_files(folder, range(1, stages)):
        state_dict.update(torch.load(path, weights_only=True, map_location='cpu'))
        path.unlink()
    return state_dict


# Config: a folder on a disk of the node, over which the pipeline stages of one node hand each other the weights of a save.
LOCAL_FOLDER_KEY = 'local_save_folder'


def local_folder(config, save_root):
    """The folder of this run in local_save_folder, or None. One name for a run: what a save that was killed left is found again
    and removed."""
    if not (folder := config.get(LOCAL_FOLDER_KEY)):
        return None
    run = hashlib.sha256(str(Path(save_root).resolve()).encode()).hexdigest()[:16]
    return Path(folder) / f'diffusion-pipe-save-{run}'


def check_local_folder(config):
    folder = config.get(LOCAL_FOLDER_KEY)
    if folder is None:
        return
    if not isinstance(folder, str) or not Path(folder).is_absolute():
        raise ValueError(f'{LOCAL_FOLDER_KEY} must be the full path of a folder on a disk of the node, got {folder!r}')
    if config.get('pipeline_stages', 1) <= 1:
        warn_ignored(f'{LOCAL_FOLDER_KEY} is ignored: with one pipeline stage no weights are handed over.')


# The files the user can create in the run directory, with the exit code of a run that quits after the save: `save`,
# `save_quit`, and `save_restart`, whose code is SIGTERM's and has a job with a restart policy start again.
SIGNAL_FILES = (('save', None), ('save_quit', 0), ('save_restart', stop_signal.EXIT_CODE))
# A look costs three questions to the volume, which may be a network's.
SECONDS_BETWEEN_LOOKS = 1.0


# How long a step waits for the answer to a look. A volume that takes longer answers to a later step.
SECONDS_FOR_A_LOOK = 0.02


class SignalFileWatch:
    """take_signal_file on another thread: all GPUs would wait for a volume that is slow to say that there is no file."""

    def __init__(self, save_root):
        self.save_root = save_root
        self.thread = None
        self.began = float('-inf')
        self.found = 0

    def _look(self):
        self.found = take_signal_file(self.save_root)

    def take(self):
        """The number of the file that was found since the last call, or 0."""
        if self.thread is None and time.monotonic() - self.began >= SECONDS_BETWEEN_LOOKS:
            self.began = time.monotonic()
            self.thread = threading.Thread(target=self._look, daemon=True, name='signal-files')
            self.thread.start()
        if self.thread is None:
            return 0
        self.thread.join(SECONDS_FOR_A_LOOK)
        if self.thread.is_alive():
            return 0
        self.thread = None
        found, self.found = self.found, 0
        return found


def take_signal_file(save_root):
    """The number (from 1) of the first of SIGNAL_FILES that is there, which is removed, or 0."""
    for number, (name, _) in enumerate(SIGNAL_FILES, 1):
        path = Path(save_root) / name
        try:
            if not path.is_file():
                continue
        except OSError as e:
            # The volume did not answer. No reason to end a run: it looks again soon.
            print(f'WARNING: could not look for the signal file {path}: {e}')
            continue
        try:
            os.remove(path)
        except OSError as e:
            print(f'WARNING: could not remove the signal file {path}: {e}')
        return number
    return 0


def drop_signal_files(save_root):
    """Remove the signal files nobody will act on: made while the run was quitting already (the preStop hook of a second
    pod), they would stop the resumed run after its first step."""
    for _ in SIGNAL_FILES:
        if number := take_signal_file(save_root):
            print(f'The signal file {Path(save_root) / SIGNAL_FILES[number - 1][0]} was left from the run before, or came while it '
                  'was quitting: it is ignored')


class Saver:
    # What agree() found: whether any rank got SIGTERM, the number of a signal file (kept until process_step acts on it) and
    # whether checkpoint_every_n_minutes is due. Once something slow has run, `asked` is False and the next use asks again.
    asked = False
    terminated = False
    signal_file = 0
    minutes_due = False
    signal_files = None

    def __init__(self, args, config, is_adapter, save_root, model, train_dataloader, model_engine, pipeline_model,
                 ema=None, loss_average=None, maker=None, loop=None):
        self.args = args
        # An RLRun (utils/rl/run.py), a TurboRun (utils/turbo/run.py) or None: what it keeps besides the weights goes into
        # every checkpoint.
        self.maker = maker
        # An utils.loop.run.LoopRun or None: the plan of a looped model goes into every checkpoint.
        self.loop = loop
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
            if (left := local_folder(config, self.save_root)) is not None:
                shutil.rmtree(left, ignore_errors=True)
            drop_signal_files(self.save_root)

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

        error, partial_state_dict = None, {}
        if dp_id == 0 or self.gathers_parameters:
            try:
                partial_state_dict = collect()
                self._raise_read_error()
                if dp_id == 0:
                    if 'save_dtype' in self.config:
                        convert_state_dict_dtype(partial_state_dict, self.config['save_dtype'], (*getattr(self.model, 'save_float32_prefixes', ()), *getattr(self.maker, 'save_float32_prefixes', ())))
            except Exception as e:
                error = e
        all_ok(error)

        stages = self.model_engine.num_stages
        # The writer keeps its own part: through the volume it would go there and back.
        hands_over = dp_id == 0 and not writer
        name_of_part = f'state_dict_{stage_id}.bin'
        local = local_folder(self.config, self.save_root) if stages > 1 else None
        # What the other stages hold, where it came over a disk of the node.
        others = self._hand_over_on_the_node(local, partial_state_dict, name_of_part, hands_over, writer) if local is not None else None
        error = None
        if hands_over and others is None:
            try:
                torch_save_atomic(partial_state_dict, tmp_dir / name_of_part)
            except Exception as e:
                error = e
        all_ok(error)

        error = None
        if writer:
            try:
                state_dict = {}
                for key in list(partial_state_dict):
                    # A copy: what is exported may be converted in place, and this may be the weight itself.
                    value = partial_state_dict.pop(key)
                    state_dict[key] = value.detach().to('cpu', copy=True) if torch.is_tensor(value) else value
                state_dict.update(read_parts(tmp_dir, stages) if others is None else others)
                shutil.rmtree(tmp_dir)
                finish = self.maker.saving(state_dict) if hasattr(self.maker, 'saving') else None
                with rank_watch.long_call():
                    write(staging, state_dict)
                if finish is not None:
                    finish(staging)
                shutil.copy(self.args.config, staging)
                publish_dir(staging, save_dir)
            except Exception as e:
                error = e
        all_ok(error)

    def _hand_over_on_the_node(self, folder, part, name, hands_over, writer):
        """The parts of the other stages, over this folder of the node (the writer gets them, every other rank {}). None where
        they have to go through the volume of the run: the stages are on several nodes, or the disk of the node has no room or
        fails. Nothing is left in the folder. A collective."""
        world = torch.distributed.get_world_size()

        def every(value):
            values = [None] * world
            # What was written before this may have taken longer than a collective waits.
            wait_if_watched()
            torch.distributed.all_gather_object(values, value)
            return values

        def first(value):
            return next((v for v in every(value) if v is not None), None)
        token, room, parts, failed = None, 0, {}, None
        if writer:
            # Another node may have a folder of this name too, left by a run that was killed: only this one has the token.
            token = uuid.uuid4().hex
            try:
                shutil.rmtree(folder, ignore_errors=True)
                folder.mkdir(mode=0o700, parents=True)
                (folder / token).touch()
                room = shutil.disk_usage(folder).free
            except OSError as e:
                failed = f'{type(e).__name__}: {e}'
        token = first(token)
        size = sum(t.numel() * t.element_size() for t in part.values() if torch.is_tensor(t)) if hands_over else 0
        sizes, sees, rooms = zip(*every((size, not hands_over or os.path.exists(folder / token), room)))
        why = first(failed)
        if why is None and not all(sees):
            why = 'the pipeline stages are on several nodes, or do not share it'
        if why is None and max(rooms) < 1.1 * sum(sizes) + (1 << 30):
            why = f'it has {max(rooms) / 1e9:.1f} GB free, and the weights take {sum(sizes) / 1e9:.1f} GB'
        if why is None:
            if hands_over:
                try:
                    torch.save(part, folder / name)
                except Exception as e:  # noqa: BLE001
                    failed = f'{type(e).__name__}: {e}'
            why = first(failed)
        if why is None:
            if writer:
                try:
                    parts = read_parts(folder, self.model_engine.num_stages)
                except Exception as e:  # noqa: BLE001
                    failed = f'{type(e).__name__}: {e}'
            why = first(failed)
        if writer:
            shutil.rmtree(folder, ignore_errors=True)
            if why is not None:
                warn_ignored(f'{LOCAL_FOLDER_KEY} is not used, the weights go through output_dir: {why}.')
        return parts if why is None else None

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
                if self.loop is not None:
                    # Which block each layer's weights are of (utils/loop/files.py check_checkpoint).
                    loop_files.write_plan(save_root / tag, self.loop.plan)
                write_atomic(save_root / 'latest', tag.encode())
            except Exception as e:
                error = e
        all_ok(error)
        self.checkpointed_step = step

    @suspended()
    def prune(self, step):
        try:
            prune_all_checkpoint_kinds(self.config, self.save_root, step, self.train_dataloader.epoch - 1)
        except OSError as e:
            # What was saved is whole; the next save removes what is too many.
            logger.warning(f'could not look for old saves to remove in {self.save_root} ({e}); they stay for now')
        # Removing large files takes rank 0 long on some volumes, and the others would wait in the next step's collectives.
        wait_if_watched()

    def agree(self):
        """What the ranks have to know of each other after a step, in one all_reduce: the loader's epoch (the pipeline
        stages between the first and the last do not count it), and what stops or saves the run. Every rank acts on the same answer: one that saw
        a file or a signal alone would wait in the save's collectives while the others train on."""
        signal_file, minutes_due = 0, False
        if is_main_process():
            if self.signal_files is None:
                self.signal_files = SignalFileWatch(self.save_root)
            signal_file = self.signal_files.take()
            minutes_due = minutes_checkpoint_due(self.config)
        with phase('other_gpus'):
            self.train_dataloader.epoch, terminated, signal_file, minutes_due = max_over_ranks(
                [self.train_dataloader.epoch, stop_signal.received(), signal_file, minutes_due])
        self.terminated, self.minutes_due = bool(terminated), bool(minutes_due)
        self.signal_file = max(self.signal_file, signal_file)
        self.asked = True

    def is_terminated(self):
        if not self.asked:
            self.agree()
        return self.terminated

    def ask_again(self):
        """After an eval or a save, which take time: what arrived meanwhile counts for this step already."""
        self.asked = False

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
            if self.is_terminated() and not over:
                # As in process_step: with the launcher's thirty seconds, what the run goes on from comes first.
                self.save_checkpoint(step, examples)
                checkpointed = True
            # The model before the checkpoint: resuming from that checkpoint never skips a save.
            finished = range(epoch, self.train_dataloader.epoch)
            if (due := last_due(self.config.get('save_every_n_epochs'), finished)) is not None:
                self.save_model(f'epoch{due}')
                saved = True
            if epoch_checkpoint_due(self.config, finished) and not checkpointed:
                self.save_checkpoint(step, examples)
                checkpointed = True
            if checkpointed or saved:
                # After both possible writes for this epoch, so a checkpoint and a model saved
                # on the same epoch are pruned in one pass.
                self.prune(step)
                self.ask_again()
            epoch = self.train_dataloader.epoch
            if epoch > self.config['epochs']:
                return None, checkpointed, saved
            if is_main_process():
                print(f'Started new epoch: {epoch}')
        return epoch, checkpointed, saved

    def _quit(self, code=None):
        error = None
        try:
            for flush in self.before_quit:
                flush()
            if is_main_process():
                drop_signal_files(self.save_root)
        except Exception as e:
            error = e
        all_ok(error)
        # The first process to leave with an error makes the launcher kill the others.
        torch.distributed.barrier()
        rank_watch.stop()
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
        terminated = self.is_terminated()
        # One of the files the user can create to save, and to quit after it.
        should_manually_save = self.signal_file > 0
        manual_exit_code = SIGNAL_FILES[self.signal_file - 1][1] if should_manually_save else None
        self.signal_file = 0
        self.ask_again()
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

        if not checkpointed and not self._is_last(step) and (self.minutes_due or should_manually_save):
            if self.minutes_due:
                restart_checkpoint_clock()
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
