"""ComfyUI's modules import its own top-level `utils` package, which this repo's `utils` hides: utils.common's fallback
finder loads those modules from ComfyUI (see utils.common.ComfyUtilsFallback)."""

import sys
from pathlib import Path

import utils.common

ROOT = Path(__file__).resolve().parent.parent


def test_no_module_of_comfyuis_utils_is_also_one_of_ours():
    # a name in both would give ComfyUI this repo's module: the fallback only fills in what ours lacks
    comfy = {p.stem for p in (ROOT / 'submodules' / 'ComfyUI' / 'utils').glob('*.py') if p.stem != '__init__'}
    ours = {p.stem for p in (ROOT / 'utils').glob('*.py')}
    assert comfy and not comfy & ours, sorted(comfy & ours)


def test_comfyuis_utils_modules_import_next_to_ours():
    for name in ('utils.json_util', 'utils.install_util'):
        sys.modules.pop(name, None)
    from utils.json_util import extract_first_json_object
    assert extract_first_json_object('noise {"a": 1} tail') == {'a': 1}
    assert sys.modules['utils.json_util'].__file__.endswith('ComfyUI/utils/json_util.py')
    # ours are untouched
    assert utils.common.__file__.startswith(str(ROOT / 'utils'))


def test_the_comfyui_nodes_that_need_it_import():
    for name in ('comfy_extras.nodes_ideogram4', 'comfy_extras.nodes_string'):
        sys.modules.pop(name, None)
        __import__(name)
    # an import that exists nowhere still fails
    import importlib
    import pytest
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('utils.no_such_module_anywhere')
