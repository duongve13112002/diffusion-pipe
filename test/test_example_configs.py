"""What a TOML file does with its keys: those below a [table] are the table's."""

import re
from pathlib import Path

import pytest
import toml

from utils import common, distillation, model_teacher, zero_engine

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((REPO / 'examples').rglob('*.toml'))
HEADER = re.compile(r'#\s?(\[[a-z_0-9.]+\])\s*(#.*)?')


def lost(one, other):
    """The keys of `one` that `other` does not have, or has with another value."""
    return [key for key, value in one.items() if (
        lost(value, other.get(key, {})) if isinstance(value, dict) else other.get(key) != value)]


@pytest.mark.parametrize('path', EXAMPLES, ids=lambda path: path.stem)
def test_a_commented_table_that_is_switched_on_takes_no_key_of_the_others(path):
    lines = path.read_text().splitlines()
    as_it_is = toml.loads('\n'.join(lines))
    for number, line in enumerate(lines):
        header = HEADER.fullmatch(line)
        # One that is there twice is another way to write the live one.
        if header is None or header[1] in lines:
            continue
        switched_on = toml.loads('\n'.join([*lines[:number], header[1], *lines[number + 1:]]))
        assert not lost(as_it_is, switched_on), f'line {number + 1}: {line}'


def test_the_commented_keys_of_the_main_example_stand_where_they_work():
    """No key of the run itself, commented or not, below the first table."""
    text = (REPO / 'examples/main_example.toml').read_text()
    first = re.search(r'^#?\[[a-z_]+\]$', text, re.M)
    keys = [re.findall(r'^#?([a-z_0-9]+) *=', part, re.M) for part in (text[:first.start()], text[first.start():])]
    assert first[0] == '#[teacher]' and {'epochs', 'blocks_to_swap', 'ema_decay', 'save_on_sigterm'} <= set(keys[0])
    # Two tables have a key of the same name as the run.
    assert set(keys[0]) & set(keys[1]) <= {'pipeline_stages'}


def test_a_swallowed_key_is_explained():
    config = toml.loads("epochs = 1\n[teacher]\nloss_weight = 0.5\nsave_every_n_epochs = 2\n")
    with pytest.raises(ValueError, match=r'save_every_n_epochs is in the table \[teacher\]\. .*above the first \[name\]'):
        common.require_save_interval(config)
    with pytest.raises(ValueError, match=r'needs one of save_every_n_epochs, save_every_n_steps, save_every_n_examples\.$'):
        common.require_save_interval({'epochs': 1, 'teacher': {}})
    common.require_save_interval({'save_every_n_steps': 5})
    config = {'save_every_n_steps': 5, 'model': {'type': 'flux'}, 'teacher': {'loss_weight': 0.5, 'epochs': 3}}
    with pytest.raises(ValueError, match=r"unknown keys \['epochs'\].*above the first \[name\]"):
        model_teacher.parse_model_teacher_config(config)
    with pytest.raises(ValueError, match=r"unknown keys \['epochs'\].*above the first \[name\]"):
        distillation.parse_distill_config({'teacher': {'loss_weight': 0.5, 'epochs': 3}})
    with pytest.raises(ValueError, match=r"unknown option\(s\) \['epochs'\].*above the first \[name\]"):
        zero_engine.apply_zero_config_defaults({'zero': {'stage': 2, 'epochs': 3}})
