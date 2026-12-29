"""At the start of a run on several machines: do they have the same config, dataset configs and code, and see the same
folders? One that does not trains on something else without a word, or stops hours later in a collective the others never
join."""

import hashlib
import json
import os
import socket
import time
import uuid
from importlib import metadata
from pathlib import Path

import torch

from utils.common import all_ok, warn_ignored

ROOT = Path(__file__).resolve().parents[1]
CODE = ('train.py', 'utils', 'models', 'optimizers', 'tools')
LIBRARIES = ('torch', 'deepspeed', 'transformers', 'datasets', 'dill', 'pyarrow', 'safetensors', 'numpy', 'peft')
# How long a file may take to show on another machine.
VISIBLE_SECONDS = 60


def _gathered(value):
    """`value` of every rank, or None in a single process."""
    distributed = torch.distributed
    if not distributed.is_available() or not distributed.is_initialized() or distributed.get_world_size() == 1:
        return None
    everyone = [None] * distributed.get_world_size()
    distributed.all_gather_object(everyone, value)
    return everyone


def _is_first():
    # Not utils.common's, which needs DeepSpeed's process group: Iris Turbo and the refiner have PyTorch's alone.
    return torch.distributed.get_rank() == 0


def _digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


def flat(value, prefix=''):
    """{'optimizer.lr': '1e-05', ...}: every setting of a config by its name."""
    if isinstance(value, dict) and value:
        return {k: v for key, inner in value.items() for k, v in flat(inner, f'{prefix}.{key}' if prefix else str(key)).items()}
    if isinstance(value, list) and any(isinstance(inner, dict) for inner in value):
        return {k: v for n, inner in enumerate(value) for k, v in flat(inner, f'{prefix}[{n}]').items()}
    # A digest: a config may hold a key for a service, which has no place in the log of another machine.
    return {prefix: _digest(json.dumps(value, sort_keys=True, default=str).encode())}


def code_digests():
    """{file: digest} of the code a run executes, of this repository alone."""
    found = {}
    for name in CODE:
        path = ROOT / name
        for file in [path] if path.is_file() else sorted(path.rglob('*.py')):
            found[str(file.relative_to(ROOT))] = _digest(file.read_bytes())
    return found


def library_versions():
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = 'not installed'
    return found


def _differences(everyone):
    """[(host, the names whose value is another one than on rank 0's machine)], each host once."""
    first, found = everyone[0][1], {}
    for host, values in everyone[1:]:
        names = sorted(name for name in first.keys() | values.keys() if first.get(name) != values.get(name))
        if names:
            found.setdefault(host, names)
    return list(found.items())


def _named(names, most=8):
    return ', '.join(names[:most]) + (f' and {len(names) - most} more' if len(names) > most else '')


def check_settings(config, dataset_configs):
    """`config` and `dataset_configs` ({the file's name in the config: its content}) as read, before anything is filled in.
    Raises on every rank when a machine has others, or other code; other versions of a library are only told."""
    host = socket.gethostname()
    settings = {**{f'config {k}': v for k, v in flat(config).items()},
                **{f'{name} {k}': v for name, content in dataset_configs.items() for k, v in flat(content).items()}}
    error = code = None
    try:
        code = code_digests()
    except OSError as e:
        error = e
    all_ok(error)
    everyone = _gathered((host, {'settings': settings, 'code': code, 'libraries': library_versions()}))
    if everyone is None:
        return
    problems = []
    for what, text in (('settings', 'other settings: {}'), ('code', 'other code: {}. Run the same commit everywhere (git pull)')):
        for other, names in _differences([(h, values[what]) for h, values in everyone]):
            problems.append(f'{other} has {text.format(_named(names))}')
    if problems:
        raise RuntimeError(f'The machines of this run differ from {everyone[0][0]} (global rank 0): ' + '; '.join(problems))
    if _is_first():
        for other, names in _differences([(h, values['libraries']) for h, values in everyone]):
            theirs = next(values['libraries'] for h, values in everyone if h == other)
            print(f'WARNING: {other} has other library versions than {everyone[0][0]}: '
                  + ', '.join(f'{name} {theirs[name]} (here {everyone[0][1]["libraries"][name]})' for name in names))


def unseen(folders):
    """[(folder, hosts that do not see what global rank 0 writes there)]. A collective; nothing to do on one machine. A
    folder rank 0 cannot write to is left out."""
    everyone = _gathered(socket.gethostname())
    if everyone is None or len(set(everyone)) == 1:
        return []
    files = [None]
    if _is_first():
        files[0] = []
        for folder in folders:
            file = Path(folder) / f'.visible-{uuid.uuid4().hex}'
            try:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('')
            except OSError:
                continue
            files[0].append(str(file))
    torch.distributed.broadcast_object_list(files, src=0)
    missing, end = list(files[0]), time.monotonic() + VISIBLE_SECONDS
    while missing := [file for file in missing if not _seen(file)]:
        if time.monotonic() > end:
            break
        time.sleep(0.5)
    everyone = _gathered((socket.gethostname(), missing))
    if _is_first():
        for file in files[0]:
            Path(file).unlink(missing_ok=True)
    return [(str(Path(file).parent), hosts) for file in files[0]
            if (hosts := list(dict.fromkeys(host for host, gone in everyone if file in gone)))]


def _seen(file):
    try:
        # Listing the folder makes an NFS client ask the server again.
        os.listdir(os.path.dirname(file))
        return os.path.exists(file)
    except OSError:
        return False


def check_folders(output_dir, cache_folders):
    """The output folder must be one all machines share. Cache folders that are not are told: a complete copy of the caches
    on every machine works as well."""
    found = unseen([*([output_dir] if output_dir is not None else []), *cache_folders])
    for folder, hosts in found:
        if output_dir is not None and folder == str(Path(output_dir)):
            raise RuntimeError(f'output_dir = {folder!r} is not the same folder on {", ".join(hosts)} as on global rank 0\'s machine: '
                               'it must be on a volume that every node shares')
    if found:
        warn_ignored('The cache folders ' + _named([f'{folder} (not on {", ".join(hosts)})' for folder, hosts in found], 4)
                     + ' are not on a volume that every node shares. Each node caches a part of the dataset and reads all of '
                       'it: unless every node has a complete copy of the caches already, set cache_path to a shared folder.')


_checked = None


def check_run(config, output_dir):
    """Both checks, for a trainer without datasets of its own; once in a process group, as one trainer starts another."""
    global _checked
    distributed = torch.distributed
    if not distributed.is_available() or not distributed.is_initialized() or distributed.get_world_size() == 1:
        return
    store = distributed.distributed_c10d._get_default_store()
    if _checked is store:
        return
    _checked = store
    check_settings(config, {})
    check_folders(output_dir, [])


def check_batches(datasets):
    """Every rank must go through the same batches in the same order, of which it takes its share: other numbers of them
    leave some ranks waiting for a batch the others do not have. `datasets`: {name: Dataset after post_init}."""
    digests = {}
    for name, data in datasets.items():
        if not hasattr(data, 'iteration_order') or not hasattr(data, 'buckets'):
            continue
        total = hashlib.sha256(json.dumps([list(map(int, pair)) for pair in data.iteration_order]).encode())
        for bucket in data.buckets:
            total.update(repr((getattr(bucket, 'size_bucket', None), len(bucket))).encode())
            order = getattr(bucket, 'iteration_order', None)
            if order is not None:
                total.update(torch.as_tensor(order).numpy().astype('int64').tobytes())
        digests[name] = f'{len(data)} batches, {total.hexdigest()[:16]}'
    everyone = _gathered((socket.gethostname(), digests))
    if everyone is None:
        return
    if differing := _differences(everyone):
        other = next(values for host, values in everyone if host == differing[0][0] and values != everyone[0][1])
        name = differing[0][1][0]
        raise RuntimeError(f'{differing[0][0]} has other batches of the dataset {name} than {everyone[0][0]} ({other.get(name)}, and '
                           f'{everyone[0][1].get(name)}): it reads other images, captions or caches. Every node must read the same '
                           'dataset and cache folders')
