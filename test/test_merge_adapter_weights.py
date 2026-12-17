"""merge_adapters with a weight per adapter, in [model] and in [teacher].

    merge_adapters = ['/a', {path = '/b', weight = 0.6}]

The parsing is plain Python; the merging is checked on the tiny Iris checkpoint of test_iris.py (a loader that
merges as it loads), on its transformer with the merge moved after the load (the path every other pipeline takes), and
on MOSS-Image (ComfyUI's patcher).
"""

import hashlib
import shutil
import sys
from pathlib import Path

import pytest
import safetensors.torch
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'test'))

from models import iris  # noqa: E402
from test_iris import (  # noqa: E402,F401
    ADAPTERS, ckpt, make_pipeline, random_inputs, run_layers, saved_adapter_state, single_process,
)
from utils import adapter_merge, distillation, model_teacher  # noqa: E402
from utils.adapter_merge import MergeAdapter, parse_merge_adapters, repeated_adapters  # noqa: E402
from utils.dora import has_dora_scale, saved_key, saved_value  # noqa: E402


def test_a_path_is_an_adapter_at_weight_one():
    assert parse_merge_adapters(['/a', {'path': '/b'}, {'path': '/c', 'weight': 0.25}, {'path': '/d', 'weight': -1}]) == [
        MergeAdapter('/a', 1.0), MergeAdapter('/b', 1.0), MergeAdapter('/c', 0.25), MergeAdapter('/d', -1.0)]
    assert parse_merge_adapters(None) == [] and parse_merge_adapters([]) == []
    assert parse_merge_adapters([MergeAdapter('/a', 2.0)]) == [MergeAdapter('/a', 2.0)]


@pytest.mark.parametrize('value, message', [
    ('/a', 'must be a list'),
    ([3], 'must be a path or a'),
    ([{'weight': 1}], 'needs a path'),
    ([{'path': ''}], 'needs a path'),
    ([{'path': '/a', 'scale': 1}], r"unknown keys \['scale'\]"),
    ([{'path': '/a', 'weight': 'x'}], 'finite number'),
    ([{'path': '/a', 'weight': True}], 'finite number'),
    ([{'path': '/a', 'weight': float('nan')}], 'finite number'),
    ([{'path': '/a', 'weight': float('inf')}], 'finite number'),
])
def test_a_bad_entry_is_refused_naming_the_key(value, message):
    with pytest.raises(ValueError, match=message):
        parse_merge_adapters(value, '[teacher] merge_adapters')


def test_a_missing_path_is_refused_when_it_has_to_exist(tmp_path):
    assert parse_merge_adapters(['/nowhere'])[0].path == '/nowhere'
    with pytest.raises(FileNotFoundError, match=r'\[teacher\] merge_adapters: /nowhere does not exist'):
        parse_merge_adapters(['/nowhere'], '[teacher] merge_adapters', must_exist=True)
    assert parse_merge_adapters([str(tmp_path)], must_exist=True)[0].path == str(tmp_path)


def write_adapter(folder, payload):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'adapter_model.safetensors').write_bytes(payload)
    return folder


def test_the_same_adapter_is_found_by_its_content_not_its_name(tmp_path):
    original = write_adapter(tmp_path / 'adapter', b'the weights')
    copy_elsewhere = write_adapter(tmp_path / 'renamed' / 'my_style_v2', b'the weights')
    edited = write_adapter(tmp_path / 'edited', b'the weights.')
    student = parse_merge_adapters([str(original)])
    extra = parse_merge_adapters([str(copy_elsewhere / 'adapter_model.safetensors'), str(edited), str(tmp_path / 'none')])
    assert repeated_adapters(student, extra) == extra[:1]
    assert adapter_merge.adapter_identity(str(original)) == hashlib.sha256(b'the weights').hexdigest()
    assert adapter_merge.adapter_identity(str(tmp_path / 'none')) is None


def test_a_link_to_the_adapter_is_the_adapter(tmp_path):
    original = write_adapter(tmp_path / 'adapter', b'w')
    (tmp_path / 'link').symlink_to(original)
    assert repeated_adapters(parse_merge_adapters([str(original)]), parse_merge_adapters([str(tmp_path / 'link')]))


def test_a_changed_file_is_hashed_again(tmp_path):
    folder = write_adapter(tmp_path / 'adapter', b'one')
    before = adapter_merge.adapter_identity(str(folder))
    write_adapter(folder, b'two!')
    assert adapter_merge.adapter_identity(str(folder)) != before


def test_the_dense_weights_beside_an_adapter_are_part_of_what_it_is(tmp_path):
    first = write_adapter(tmp_path / 'first', b'lora')
    second = write_adapter(tmp_path / 'second', b'lora')
    for folder, heads in ((first, b'heads one'), (second, b'heads two')):
        (folder / 'adapter_config.json').write_text('{}')
        (folder / 'heads').mkdir()
        (folder / 'heads' / 'beers_heads.safetensors').write_bytes(heads)
    assert adapter_merge.adapter_identity(str(first)) != adapter_merge.adapter_identity(str(second))
    assert adapter_merge.adapter_identity(str(first)) == adapter_merge.adapter_identity(
        str(first / 'adapter_model.safetensors'))
    (second / 'heads' / 'beers_heads.safetensors').write_bytes(b'heads one')
    assert adapter_merge.adapter_identity(str(first)) == adapter_merge.adapter_identity(str(second))


def test_a_home_path_is_stored_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    write_adapter(tmp_path / 'loras' / 'style', b'w')
    entry, = parse_merge_adapters(['~/loras/style'], must_exist=True)
    assert entry.path == str(tmp_path / 'loras' / 'style')


def teacher_table(tmp_path, **extra):
    adapter = tmp_path / 'lora'
    adapter.mkdir(exist_ok=True)
    return {'model': {'type': 'flux'}, 'teacher': {'loss_weight': 0.5, 'merge_adapters': [
        str(adapter), {'path': str(adapter), 'weight': 0.5}], **extra}}


def test_the_teacher_table_takes_merge_adapters(tmp_path):
    parsed = model_teacher.parse_model_teacher_config(teacher_table(tmp_path))
    assert [a.weight for a in parsed.merge_adapters] == [1.0, 0.5]
    assert model_teacher.parse_model_teacher_config({'model': {'type': 'flux'}, 'teacher': {'loss_weight': 1}}
                                                    ).merge_adapters == []


def test_the_moss_teacher_table_takes_merge_adapters(tmp_path):
    config = teacher_table(tmp_path)
    config['model']['type'] = 'moss_image'
    parsed = distillation.parse_distill_config(config)
    assert [a.weight for a in parsed.merge_adapters] == [1.0, 0.5]


def test_the_teacher_table_names_a_missing_adapter(tmp_path):
    config = teacher_table(tmp_path)
    config['teacher']['merge_adapters'] = ['/nowhere/lora']
    with pytest.raises(FileNotFoundError, match='/nowhere/lora'):
        model_teacher.parse_model_teacher_config(config)


KINDS = {'lora': ADAPTERS['lora'], 'lokr': ADAPTERS['lokr'], 'dora': {**ADAPTERS['lora'], 'use_dora': True}}


@pytest.fixture(params=list(KINDS))
def saved_lora(request, ckpt, tmp_path):
    """A trained (random) Iris adapter of each kind, saved the way a run saves it, and its folder."""
    path, _ = ckpt
    pipe = make_pipeline(path, cache_text_embeddings=True)
    pipe.load_diffusion_model()
    pipe.configure_adapter(dict(KINDS[request.param]))
    with torch.no_grad():
        for p in pipe.transformer.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
    save_dir = tmp_path / 'adapter'
    save_dir.mkdir()
    state = {saved_key(k): saved_value(k, v) for k, v in saved_adapter_state(pipe).items()}
    pipe.save_adapter(save_dir, state)
    return save_dir


def weights_of(pipe):
    return {n: p.detach().clone() for n, p in pipe.transformer.named_parameters()}


def loaded(path, **model_config):
    pipe = make_pipeline(path, cache_text_embeddings=True, **model_config)
    pipe.load_diffusion_model()
    return pipe


def teacher_tensors(layers):
    modules = [layer for layer in layers if isinstance(layer, torch.nn.Module)]
    return [p.detach().clone() for m in modules for p in m.parameters()]


def present(tensors, wanted):
    return any(t.shape == wanted.shape and torch.allclose(t, wanted, rtol=1e-5, atol=1e-6) for t in tensors)


def assert_teacher_holds(layers, expected, unlike):
    """Every weight of `expected` that differs from `unlike` is one the teacher has, and there is at least one."""
    tensors = teacher_tensors(layers)
    changed = [n for n in expected if not torch.equal(expected[n], unlike[n])]
    assert changed, 'the adapter changed nothing, so the check proves nothing'
    missing = [n for n in changed if not present(tensors, expected[n])]
    assert not missing, f'the teacher lacks {len(missing)} of {len(changed)} merged weights, e.g. {missing[:3]}'


def assert_halfway(base, half, full):
    moved = 0
    for name in base:
        if torch.equal(base[name], full[name]):
            continue
        moved += 1
        torch.testing.assert_close(half[name], (base[name] + full[name]) / 2, rtol=1e-5, atol=1e-6)
    assert moved, 'the adapter changed nothing, so the check proves nothing'


def test_a_weight_scales_what_the_adapter_adds(ckpt, saved_lora):
    path, _ = ckpt
    base = weights_of(loaded(path))
    full = weights_of(loaded(path, merge_adapters=[str(saved_lora)]))
    half = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}]))
    nothing = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0}]))
    twice = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 2}]))
    reversed_ = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': -1}]))
    assert_halfway(base, half, full)
    for name in base:
        torch.testing.assert_close(nothing[name], base[name], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(twice[name], 2 * full[name] - base[name], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reversed_[name], 2 * base[name] - full[name], rtol=1e-5, atol=1e-6)


def test_several_adapters_each_with_a_weight_add_up(ckpt, saved_lora):
    if has_dora_scale(safetensors.torch.load_file(saved_lora / 'adapter_model.safetensors')):
        pytest.skip('a DoRA merge rescales by the trained magnitude, so two merges do not add up')
    path, _ = ckpt
    base = weights_of(loaded(path))
    full = weights_of(loaded(path, merge_adapters=[str(saved_lora)]))
    both = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.25},
                                                    {'path': str(saved_lora), 'weight': 0.5}]))
    for name in base:
        torch.testing.assert_close(both[name], base[name] + 0.75 * (full[name] - base[name]), rtol=1e-5, atol=1e-6)


def test_the_teacher_with_adapters_and_a_path_is_that_checkpoint_plus_them(ckpt, saved_lora):
    path, _ = ckpt
    student = loaded(path)
    base = weights_of(student)
    half = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}]))
    layers = student.make_teacher_layers(str(path), [{'path': str(saved_lora), 'weight': 0.5}])
    assert_teacher_holds(layers, half, base)
    for name, value in weights_of(student).items():
        assert torch.equal(value, base[name]), 'the student was changed'


def test_the_teacher_without_a_path_is_the_starting_model_with_the_students_adapters_and_then_its_own(ckpt, saved_lora):
    path, _ = ckpt
    student = loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}])
    held = weights_of(student)
    in_order = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}] * 2))
    layers = student.make_teacher_layers(None, [{'path': str(saved_lora), 'weight': 0.5}])
    assert_teacher_holds(layers, in_order, held)
    for name, value in weights_of(student).items():
        assert torch.equal(value, held[name]), 'the student was changed'


def test_a_teacher_adapter_the_student_merges_too_is_warned_about_and_still_merged(ckpt, saved_lora, capsys):
    path, _ = ckpt
    student = loaded(path, merge_adapters=[str(saved_lora)])
    held = weights_of(student)
    renamed = saved_lora.parent / 'a_copy_with_another_name'
    shutil.copytree(saved_lora, renamed)
    layers = student.make_teacher_layers(None, [str(renamed)])
    out = capsys.readouterr().out
    assert 'same weights (SHA-256) as an adapter of [model] merge_adapters' in out and str(renamed) in out
    twice = weights_of(loaded(path, merge_adapters=[str(saved_lora), str(saved_lora)]))
    assert_teacher_holds(layers, twice, held)


def test_a_different_adapter_in_the_teacher_is_not_warned_about(ckpt, saved_lora, tmp_path, capsys):
    path, _ = ckpt
    student = loaded(path, merge_adapters=[str(saved_lora)])
    other = tmp_path / 'other'
    shutil.copytree(saved_lora, other)
    tensors = safetensors.torch.load_file(other / 'adapter_model.safetensors')
    key = next(k for k, v in tensors.items() if v.is_floating_point() and v.ndim >= 2)
    tensors[key] = tensors[key] * 1.01
    safetensors.torch.save_file(tensors, other / 'adapter_model.safetensors')
    student.make_teacher_layers(None, [str(other)])
    assert 'SHA-256' not in capsys.readouterr().out


def test_a_teacher_without_adapters_is_still_the_model_as_loaded(ckpt, saved_lora):
    path, _ = ckpt
    student = loaded(path, merge_adapters=[str(saved_lora)])
    held = weights_of(student)
    tensors = teacher_tensors(student.make_teacher_layers())
    assert all(present(tensors, held[n]) for n in held)


@pytest.fixture
def merges_after_the_load(monkeypatch):
    """Iris as a pipeline whose loader does not read merge_adapters, which is how every diffusers one is."""
    monkeypatch.setattr(iris.IrisPipeline, 'merges_adapters_on_load', False)


def test_a_pipeline_that_does_not_merge_on_load_fuses_into_its_copy_of_the_denoiser(ckpt, saved_lora, merges_after_the_load):
    path, _ = ckpt
    student = loaded(path)
    base = weights_of(student)
    expected = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}]))
    layers = student.make_teacher_layers(None, [{'path': str(saved_lora), 'weight': 0.5}])
    assert_teacher_holds(layers, expected, base)
    for name, value in weights_of(student).items():
        assert torch.equal(value, base[name]), 'the student was changed'


def test_a_pipeline_that_does_not_merge_on_load_merges_models_adapters_after_it(ckpt, saved_lora, merges_after_the_load):
    path, _ = ckpt
    pipe = loaded(path)
    pipe.model_config['merge_adapters'] = [{'path': str(saved_lora), 'weight': 0.5}]
    pipe.merge_adapters_after_load()
    expected = weights_of(loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}]))
    for name, value in weights_of(pipe).items():
        torch.testing.assert_close(value, expected[name], rtol=1e-5, atol=1e-6)
    assert all(p.original_name == n for n, p in pipe.transformer.named_parameters())


def test_a_merge_leaves_every_weight_as_trainable_as_it_was(ckpt, saved_lora, merges_after_the_load):
    """peft freezes the model it wraps; a full fine-tune that starts from merged weights must still have them to train."""
    path, _ = ckpt
    for pipe in (loaded(path), loaded(path, merge_adapters=[{'path': str(saved_lora), 'weight': 0.5}])):
        assert all(p.requires_grad for p in pipe.transformer.parameters())
    pipe = loaded(path)
    pipe.model_config['merge_adapters'] = [{'path': str(saved_lora), 'weight': 0.5}]
    pipe.merge_adapters_after_load()
    assert all(p.requires_grad for p in pipe.transformer.parameters())
    frozen = loaded(path)
    for p in frozen.transformer.parameters():
        p.requires_grad_(False)
    frozen.fuse_adapters_into_denoiser(parse_merge_adapters([str(saved_lora)]))
    assert not any(p.requires_grad for p in frozen.transformer.parameters())


def test_the_after_load_merge_does_nothing_for_a_loader_that_merged(ckpt, saved_lora):
    path, _ = ckpt
    pipe = loaded(path, merge_adapters=[str(saved_lora)])
    held = weights_of(pipe)
    pipe.merge_adapters_after_load()
    for name, value in weights_of(pipe).items():
        assert torch.equal(value, held[name])


def float8_denoiser(path):
    """A pipeline whose weights are float8 (the first loaded at 32 bit, then every matrix rounded to float8) and the same
    weights held at 32 bit."""
    pipe, twin = loaded(path), loaded(path)
    for p, q in zip(pipe.transformer.parameters(), twin.transformer.parameters()):
        if p.ndim == 2:
            q.data = p.data.to(torch.float8_e4m3fn).to(torch.float32)
            p.data = p.data.to(torch.float8_e4m3fn)
    return pipe, twin


@pytest.mark.parametrize('weight', [1.0, 0.5])
def test_a_float8_denoiser_is_merged_at_32_bit_and_rounded_back(ckpt, saved_lora, merges_after_the_load, weight):
    path, _ = ckpt
    pipe, twin = float8_denoiser(path)
    adapters = parse_merge_adapters([{'path': str(saved_lora), 'weight': weight}])
    pipe.fuse_adapters_into_denoiser(adapters)
    twin.fuse_adapters_into_denoiser(adapters)
    moved = 0
    for (name, p), q in zip(pipe.transformer.named_parameters(), twin.transformer.parameters()):
        if q.ndim == 2:
            assert p.dtype == torch.float8_e4m3fn, name
            assert torch.equal(p.float(), q.to(torch.float8_e4m3fn).float()), name
            moved += 1
    assert moved


def test_a_quantized_denoiser_is_not_merged_into(ckpt, saved_lora, merges_after_the_load):
    path, _ = ckpt
    pipe = loaded(path)
    params = list(pipe.transformer.parameters())
    params[-1].requires_grad_(False)
    params[-1].data = params[-1].data.to(torch.uint8)
    with pytest.raises(NotImplementedError, match='quantized'):
        pipe.fuse_adapters_into_denoiser(parse_merge_adapters([str(saved_lora)]))


def test_the_teacher_pipeline_reads_the_tables_adapters(ckpt, saved_lora, monkeypatch):
    """build_teacher hands the table's adapters to make_teacher_layers."""
    path, _ = ckpt
    student = loaded(path)
    seen = []
    monkeypatch.setattr(student, 'make_teacher_layers', lambda p=None, a=(): seen.append((p, list(a))) or [])
    config = model_teacher.ModelTeacherConfig(1.0, 'none', 0, None, parse_merge_adapters([str(saved_lora)]))
    model_teacher.build_teacher(student, config, torch.device('cpu'))
    assert seen == [(None, [MergeAdapter(str(saved_lora), 1.0)])]
