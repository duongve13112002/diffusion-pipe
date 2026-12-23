"""A reward of your own, a Python function run in the training process ([rl.custom])."""

import importlib
import importlib.util
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import torch

from utils.rl.rewards.base import Reward
from utils.rl.rewards.http import wanted


def split_function(name, spec):
    """('file or module', 'name') of '/path/file.py:name' or 'package.module:name'."""
    where, colon, what = spec.rpartition(':') if isinstance(spec, str) else ('', '', '')
    if not colon or not where or not what.isidentifier():
        raise ValueError(f'{name}: function must be "/path/file.py:name" or "package.module:name", got {spec!r}')
    if where.endswith('.py') and not Path(where).expanduser().is_file():
        raise ValueError(f'{name}: function names a file that does not exist here: {where}')
    return where, what


def load_function(name, spec):
    where, what = split_function(name, spec)
    if where.endswith('.py'):
        path = Path(where).expanduser().resolve()
        # So that the file can import its neighbours, now and when it is called. Last: it is not to hide anything.
        if str(path.parent) not in sys.path:
            sys.path.append(str(path.parent))
        module_name = f'rl_custom_reward_{path.stem}'
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(module_spec)
        # dataclasses and pickle look a class's module up by name.
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    if not callable(getattr(module, what, None)):
        raise ValueError(f'{name}: {where} has no function or class {what!r}')
    return getattr(module, what)


class CustomReward(Reward):
    """Calls function(images, captions, references, **options), which gives one number (or None) per image.

    images: a list of uint8 arrays, [H, W, 3] for an image and [F, H, W, 3] for a video. captions: a list of texts.
    references: for each image, the list of its uint8 [H, W, 3] reference pictures. A class is made once, before the first
    rollout, with its options, and then called with the three lists: the place to load a model."""

    defaults = {'name': '', 'function': '', 'options': {}, 'std_floor': 1e-4}

    def __init__(self, table, name):
        table = {**self.defaults, **table}
        if not isinstance(table['name'], str):
            raise ValueError(f'{name}: name must be a text, got {table["name"]!r}')
        super().__init__(table, table['name'] or name)
        name = self.name
        split_function(name, table['function'])
        if not isinstance(table['options'], dict):
            raise ValueError(f'{name}: options must be a table, got {table["options"]!r}')
        if taken := sorted({'images', 'captions', 'references'} & set(table['options'])):
            raise ValueError(f'{name}: options cannot be called {", ".join(taken)}: the function gets these from the run')
        self.function = None
        self.last = {}

    def prepare(self, context):
        super().prepare(context)
        function, options = load_function(self.name, self.table['function']), dict(self.table['options'])
        spec = self.table['function']
        made = inspect.isclass(function)
        try:
            inspect.signature(function).bind(*([] if made else [[], [], []]), **options)
        except TypeError as e:
            raise ValueError(f'{self.name}: {spec} does not take what it would be called with '
                             f'({"" if made else "images, captions, references, "}options {sorted(options)}): {e}') from None
        except ValueError:
            # Functions written in C may not tell their arguments.
            pass
        if made:
            function, options = function(**options), {}
            if not callable(function):
                raise ValueError(f'{self.name}: {spec} is a class without __call__(images, captions, references)')
        self.function, self.options = function, options

    def score(self, batch):
        indices = wanted(self, batch)
        scores = torch.full((len(batch),), float('nan'))
        if not indices:
            self.last = {}
            return scores
        images = [batch.images[i].cpu().numpy() for i in indices]
        images = [image[0] if len(image) == 1 else image for image in images]
        references = [[np.asarray(picture) for picture in batch.references[i]] for i in indices]
        with torch.no_grad():
            values = self.function(images, [batch.captions[i] for i in indices], references, **self.options)
        if isinstance(values, (torch.Tensor, np.ndarray)):
            values = values.tolist()
        if not isinstance(values, (list, tuple)) or len(values) != len(indices):
            got = f'{len(values)} values' if isinstance(values, (list, tuple)) else repr(values)[:100]
            raise ValueError(f'{self.name}: {self.table["function"]} has to give one number per image ({len(indices)}), '
                             f'got {got}')
        for i, value in zip(indices, values):
            try:
                value = float('nan') if value is None else float(value)
            except (TypeError, ValueError):
                raise ValueError(f'{self.name}: {self.table["function"]} gave {repr(value)[:100]} as the score of an image; '
                                 'it has to be a number or None') from None
            scores[i] = value if math.isfinite(value) else float('nan')
        self.last = {'failed': float(scores[indices].isnan().float().mean())}
        return scores

    def metrics(self):
        return dict(self.last)
