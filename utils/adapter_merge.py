"""The adapters a model is merged with: `merge_adapters` of [model] and of [teacher].

Each entry is a path (the adapter's strength is 1) or a table with a strength:

    merge_adapters = [
        '/loras/style.safetensors',
        {path = '/loras/character', weight = 0.6},
    ]

`weight` is the LoRA scale: the adapter's change to every weight is multiplied by it before it is added (a negative
weight subtracts it). Entries merge in the order written. Kept free of training-stack imports so it can be tested
on CPU.
"""

import hashlib
import math
import os
from typing import NamedTuple

from tools.comfyui_looped.looped import PLAN_FILE

KEYS = ('path', 'weight')


class MergeAdapter(NamedTuple):
    path: str
    weight: float = 1.0

    def __str__(self):
        return self.path if self.weight == 1.0 else f'{self.path} (weight {self.weight:g})'


def parse_merge_adapters(value, where='[model] merge_adapters', must_exist=False):
    """The list of MergeAdapter a `merge_adapters` value names. None and an empty list name none. With must_exist
    every path has to exist now (a config check, before the dataset is cached)."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f'{where} must be a list of paths or {{path = ..., weight = ...}} tables, got {value!r}')
    entries = []
    for entry in value:
        if isinstance(entry, MergeAdapter):
            entries.append(entry)
            continue
        if isinstance(entry, (str, os.PathLike)):
            entry = {'path': os.fspath(entry)}
        if not isinstance(entry, dict):
            raise ValueError(f'{where}: an entry must be a path or a {{path = ..., weight = ...}} table, got {entry!r}')
        unknown = sorted(set(entry) - set(KEYS))
        if unknown:
            raise ValueError(f'{where}: an entry has unknown keys {unknown}; known keys: {", ".join(KEYS)}')
        path = entry.get('path')
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f'{where}: every entry needs a path (a non-empty string), got {path!r}')
        weight = entry.get('weight', 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
            raise ValueError(f'{where}: the weight of {path} must be a finite number, got {weight!r}')
        if must_exist and not os.path.exists(os.path.expanduser(path)):
            raise FileNotFoundError(f'{where}: {path} does not exist')
        if must_exist and _is_of_a_looped_model(os.path.expanduser(path)):
            raise ValueError(f'{where}: {path} is an adapter of a looped model ([loop]), which numbers its blocks in another way than the '
                             'original: merged into that it would land in the wrong ones')
        entries.append(MergeAdapter(os.path.expanduser(path), float(weight)))
    return entries


def _is_of_a_looped_model(path):
    return os.path.isfile(os.path.join(path if os.path.isdir(path) else os.path.dirname(path), PLAN_FILE))


_hashes = {}


def adapter_file(path):
    """The weights file an adapter entry names: the file itself, or the adapter_model.safetensors of a folder (else its
    only .safetensors file). None when there is no such file."""
    path = os.path.expanduser(str(path))
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        named = os.path.join(path, 'adapter_model.safetensors')
        if os.path.isfile(named):
            return named
        found = sorted(f for f in os.listdir(path) if f.endswith('.safetensors'))
        if len(found) == 1:
            return os.path.join(path, found[0])
    return None


def identity_files(path):
    """The files an adapter is made of: its weights file and, for a saved run folder, the dense weights that sit
    beside it (Beers' heads, anima's context refiner). A run folder is named by itself or by the file inside it."""
    file = adapter_file(path)
    if file is None:
        return []
    folder = os.path.dirname(file)
    if not os.path.isfile(os.path.join(folder, 'adapter_config.json')):
        return [file]
    found = []
    for root, _, names in os.walk(folder):
        found += [os.path.join(root, n) for n in names if n.endswith('.safetensors')]
    return sorted(found, key=lambda f: os.path.relpath(f, folder))


def adapter_identity(path):
    """What an adapter is: the SHA-256 of its weights, so a copy under another name or in another folder is the same
    adapter and a renamed or edited one is not. None when the files cannot be read."""
    files = [os.path.realpath(f) for f in identity_files(path)]
    if not files:
        return None
    stats = [os.stat(f) for f in files]
    key = tuple((f, st.st_size, st.st_mtime_ns) for f, st in zip(files, stats))
    if key not in _hashes:
        digest = hashlib.sha256()
        for file in files:
            with open(file, 'rb') as f:
                for block in iter(lambda: f.read(1 << 22), b''):
                    digest.update(block)
        _hashes[key] = digest.hexdigest()
    return _hashes[key]


def repeated_adapters(student, extra):
    """The entries of `extra` whose weights are those of an adapter `student` already merges."""
    merged = {identity for entry in student if (identity := adapter_identity(entry.path)) is not None}
    return [entry for entry in extra if adapter_identity(entry.path) in merged]
