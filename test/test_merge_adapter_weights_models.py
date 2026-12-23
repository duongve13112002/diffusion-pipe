"""merge_adapters with a weight (test_merge_adapter_weights.py) on the other loaders: MOSS-Image and ComfyUI's patcher,
Beers (its dense heads move by the weight too), and the diffusers pipelines (Flux, SDXL), whose merge is a fuse_lora."""

import sys
import types
from pathlib import Path

import pytest
import safetensors.torch
import torch
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'test'))

from models import beers, flux, sdxl  # noqa: E402
from models import base as base_module  # noqa: E402
from test import beers_fixtures as fx  # noqa: E402
from test_distillation import cfg  # noqa: E402
from test_model_teacher import FakeComfy  # noqa: E402
from test_moss_image import (  # noqa: E402,F401
    forward_inputs, pipeline_from_transformer, saved_adapter_state, single_process, tiny_reference, tiny_state,
    trained_lora_pipeline, write_transformer_dir,
)
from utils.adapter_merge import MergeAdapter  # noqa: E402
from utils.dora import has_dora_scale, saved_key, saved_value  # noqa: E402


@pytest.fixture(autouse=True)
def beers_single_process(monkeypatch):
    monkeypatch.setattr(beers, 'is_main_process', lambda *a, **k: False)


MOSS_ADAPTERS = {
    'lora': dict(type='lora', rank=4, alpha=4, dropout=0.0, dtype=torch.float32),
    'lokr': dict(type='lokr', rank=4, alpha=4, decompose_factor=-1, rank_dropout=0.0, dtype=torch.float32),
    'dora': dict(type='lora', rank=4, alpha=4, dropout=0.0, dtype=torch.float32, use_dora=True),
}


@pytest.fixture(params=list(MOSS_ADAPTERS))
def moss_adapter(request, tmp_path):
    reference = tiny_reference()
    pipe = trained_lora_pipeline(reference, MOSS_ADAPTERS[request.param])
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    pipe.save_adapter(adapter, {saved_key(k): saved_value(k, v) for k, v in saved_adapter_state(pipe).items()})
    transformer = write_transformer_dir(tiny_state(reference), tmp_path / 'transformer')
    return transformer, adapter


def is_dora(adapter):
    return has_dora_scale(safetensors.torch.load_file(adapter / 'adapter_model.safetensors'))


def moss_output(transformer, **model_config):
    pipe = pipeline_from_transformer(transformer, model_config)
    with torch.no_grad():
        return pipe.pipeline_model(forward_inputs())


def test_moss_merges_an_adapter_at_its_weight(moss_adapter):
    transformer, adapter = moss_adapter
    base = moss_output(transformer)
    full = moss_output(transformer, merge_adapters=[str(adapter)])
    nothing = moss_output(transformer, merge_adapters=[{'path': str(adapter), 'weight': 0}])
    assert not torch.allclose(base, full, atol=1e-5), 'the adapter changed nothing'
    torch.testing.assert_close(nothing, base, rtol=1e-5, atol=1e-5)
    for weight in (0.5, 2.0, -1.0):
        merged = moss_output(transformer, merge_adapters=[{'path': str(adapter), 'weight': weight}])
        scaled = pipeline_from_transformer(transformer, {'merge_adapters': [{'path': str(adapter), 'weight': weight}]})
        with torch.no_grad():
            torch.testing.assert_close(scaled.pipeline_model(forward_inputs()), merged, rtol=1e-5, atol=1e-5)
        if is_dora(adapter):
            continue  # a DoRA merge rescales by the trained magnitude: two half merges are not one merge
        halves = pipeline_from_transformer(
            transformer, {'merge_adapters': [{'path': str(adapter), 'weight': weight / 2}] * 2})
        with torch.no_grad():
            torch.testing.assert_close(halves.pipeline_model(forward_inputs()), merged, rtol=1e-4, atol=1e-4)


def test_moss_teacher_with_adapters_and_no_path_is_the_students_base_plus_theirs(moss_adapter, tmp_path):
    transformer, adapter = moss_adapter
    pipe = pipeline_from_transformer(transformer, {'merge_adapters': [{'path': str(adapter), 'weight': 0.5}]})
    pipe.distill = cfg(merge_adapters=[str(adapter)])
    pipe.transformer_path = str(transformer)
    pipe.resolve_teacher_adapters()
    assert pipe.distill.path == str(transformer)
    assert [(Path(a.path).name, a.weight) for a in pipe.distill.merge_adapters] == [('adapter', 0.5), ('adapter', 1.0)]
    teacher = pipe.load_teacher_model(pipe.distill.path, pipe.distill.merge_adapters)
    in_order = [{'path': str(adapter), 'weight': 0.5}, {'path': str(adapter), 'weight': 1.0}]
    expected = pipeline_from_transformer(transformer, {'merge_adapters': in_order})
    for (name, a), (_, b) in zip(teacher.named_parameters(), expected.diffusion_model.named_parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5, msg=name)


def test_moss_teacher_with_adapters_and_a_path_has_only_its_own(moss_adapter):
    transformer, adapter = moss_adapter
    pipe = pipeline_from_transformer(transformer, {'merge_adapters': [str(adapter)]})
    pipe.distill = cfg(path=str(transformer), merge_adapters=[{'path': str(adapter), 'weight': 0.25}])
    pipe.resolve_teacher_adapters()
    assert pipe.distill.path == str(transformer) and len(pipe.distill.merge_adapters) == 1
    teacher = pipe.load_teacher_model(str(transformer), pipe.distill.merge_adapters)
    expected = pipeline_from_transformer(transformer, {'merge_adapters': [{'path': str(adapter), 'weight': 0.25}]})
    for (name, a), (_, b) in zip(teacher.named_parameters(), expected.diffusion_model.named_parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5, msg=name)


@pytest.mark.parametrize('named', [False, True])
def test_moss_teacher_layers_without_a_teacher_table_of_its_own_take_the_adapters(moss_adapter, named):
    """[turbo] takes [teacher] for itself: the pipeline has no `distill`, and the adapters come with the call."""
    transformer, adapter = moss_adapter
    own, more = {'path': str(adapter), 'weight': 0.5}, {'path': str(adapter), 'weight': 0.25}
    pipe = pipeline_from_transformer(transformer, {'merge_adapters': [own]})
    pipe.transformer_path = str(transformer)
    assert pipe.distill is None
    layers = pipe.make_teacher_layers(str(transformer) if named else None, [more])
    expected = pipeline_from_transformer(transformer, {'merge_adapters': [more] if named else [own, more]}).diffusion_model
    expected = {id_: p for id_, p in expected.named_parameters() if id_.startswith('layers.')}
    found = {f'layers.{i}.{name}': p for i, block in enumerate(layer.block for layer in layers if hasattr(layer, 'block'))
             for name, p in block.named_parameters()}
    assert found.keys() == expected.keys()
    for name, p in expected.items():
        torch.testing.assert_close(found[name], p, rtol=1e-5, atol=1e-5, msg=name)


def test_moss_teacher_without_adapters_keeps_its_old_meaning(moss_adapter):
    transformer, adapter = moss_adapter
    pipe = pipeline_from_transformer(transformer, {'merge_adapters': [str(adapter)]})
    pipe.distill = cfg()
    pipe.resolve_teacher_adapters()
    assert pipe.distill.path is None and pipe.distill.merge_adapters == []


def test_moss_teacher_with_a_copy_of_the_students_adapter_is_warned_about(moss_adapter, tmp_path, capsys):
    import shutil
    transformer, adapter = moss_adapter
    copy = tmp_path / 'another_name'
    shutil.copytree(adapter, copy)
    pipe = pipeline_from_transformer(transformer, {'merge_adapters': [str(adapter)]})
    pipe.distill = cfg(merge_adapters=[str(copy)])
    pipe.transformer_path = str(transformer)
    pipe.resolve_teacher_adapters()
    assert 'same weights (SHA-256)' in capsys.readouterr().out
    assert len(pipe.distill.merge_adapters) == 2


def test_a_comfy_pipeline_reloads_for_a_teacher_with_adapters(monkeypatch):
    monkeypatch.setattr(base_module, 'read_diffusion_model_header', lambda path: None)
    pipeline = FakeComfy(merge_adapters=['/student_lora'])
    pipeline.make_teacher_layers(None, [{'path': '/teacher_lora', 'weight': 0.5}])
    assert [(c['diffusion_model'], c['merge_adapters']) for c in pipeline.calls] == [
        ('/student.safetensors', [MergeAdapter('/student_lora', 1.0), MergeAdapter('/teacher_lora', 0.5)])]
    assert pipeline.model_config['merge_adapters'] == ['/student_lora']


def test_a_comfy_teacher_reloading_the_students_checkpoint_keeps_its_layout_and_heads(monkeypatch):
    monkeypatch.setattr(base_module, 'read_diffusion_model_header', lambda path: None)
    pipeline = FakeComfy(pdd_heads='/heads.safetensors', diffusion_model_format='comfy')
    pipeline.make_teacher_layers(None, ['/teacher_lora'])
    assert pipeline.calls[0]['pdd_heads'] == '/heads.safetensors'
    assert pipeline.calls[0]['diffusion_model_format'] == 'comfy'
    pipeline.calls.clear()
    pipeline.make_teacher_layers('/teacher.safetensors', ['/teacher_lora'])
    assert 'pdd_heads' not in pipeline.calls[0] and 'diffusion_model_format' not in pipeline.calls[0]


def test_a_comfy_teacher_with_a_path_merges_only_the_teachers_adapters(monkeypatch):
    monkeypatch.setattr(base_module, 'read_diffusion_model_header', lambda path: None)
    pipeline = FakeComfy(merge_adapters=['/student_lora'])
    pipeline.make_teacher_layers('/teacher.safetensors', ['/teacher_lora'])
    assert [(c['diffusion_model'], c['merge_adapters']) for c in pipeline.calls] == [
        ('/teacher.safetensors', [MergeAdapter('/teacher_lora', 1.0)])]
    pipeline.calls.clear()
    pipeline.make_teacher_layers('/teacher.safetensors')
    assert 'merge_adapters' not in pipeline.calls[0]


def test_a_comfy_teacher_with_adapters_does_not_touch_the_student(monkeypatch):
    monkeypatch.setattr(base_module, 'read_diffusion_model_header', lambda path: None)
    pipeline = FakeComfy(merge_adapters=['/student_lora'])
    student = pipeline.diffusion_model
    pipeline.make_teacher_layers(None, ['/teacher_lora'])
    assert pipeline.diffusion_model is student and pipeline.model_config['merge_adapters'] == ['/student_lora']


@pytest.fixture
def beers_adapter(tmp_path, monkeypatch):
    ref = fx.write_checkpoint(tmp_path / 'ckpt')
    path = tmp_path / 'ckpt'
    pipe = fx.make_pipeline(path, monkeypatch)
    adapter = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32}
    pipe.config['adapter'] = adapter
    pipe.configure_adapter(dict(adapter))
    with torch.no_grad():
        for p in pipe.transformer.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
    save = tmp_path / 'adapter'
    save.mkdir()
    state = {p.original_name.replace('.default', '').replace('.modules_to_save', ''): p.detach().clone()
             for p in pipe.transformer.parameters() if p.requires_grad}
    pipe.save_adapter(save, state)
    return path, save, ref


def test_beers_merges_the_lora_and_the_dense_heads_at_the_weight(beers_adapter, monkeypatch):
    path, save, _ = beers_adapter
    heads_file = save / 'heads' / 'beers_heads.safetensors'
    assert heads_file.exists(), 'the adapter folder holds no heads, so the check proves nothing'
    base = {n: p.detach().clone() for n, p in fx.make_pipeline(path, monkeypatch).transformer.named_parameters()}
    full = {n: p.detach().clone() for n, p in fx.make_pipeline(
        path, monkeypatch, merge_adapters=[str(save)]).transformer.named_parameters()}
    half = {n: p.detach().clone() for n, p in fx.make_pipeline(
        path, monkeypatch, merge_adapters=[{'path': str(save), 'weight': 0.5}]).transformer.named_parameters()}
    moved = 0
    for name in base:
        if torch.equal(base[name], full[name]):
            torch.testing.assert_close(half[name], base[name])
            continue
        moved += 1
        torch.testing.assert_close(half[name], (base[name] + full[name]) / 2, rtol=1e-4, atol=1e-5)
    assert moved
    heads = safetensors.torch.load_file(heads_file)
    assert any(not torch.equal(base[k], full[k]) for k in heads if k in base), 'no head moved'


class FakeDiffusers:
    """The part of a diffusers pipeline fuse_lora goes through."""

    def __init__(self):
        self.calls = []
        self.transformer = nn.Linear(2, 2)

    def load_lora_weights(self, state_dict, adapter_name):
        self.calls.append(('load', adapter_name))

    def fuse_lora(self, lora_scale=1.0, adapter_names=None, **kwargs):
        self.calls.append(('fuse', lora_scale, adapter_names))

    def unload_lora_weights(self):
        self.calls.append(('unload',))


def test_sdxl_fuses_an_adapter_file_at_its_weight(tmp_path):
    file = tmp_path / 'lora.safetensors'
    safetensors.torch.save_file({'lora_unet_x.lora_down.weight': torch.zeros(1, 1)}, file)
    pipe = sdxl.SDXLPipeline.__new__(sdxl.SDXLPipeline)
    pipe.diffusers_pipeline = FakeDiffusers()
    pipe._set_param_original_name = lambda: pipe.diffusers_pipeline.calls.append(('names',))
    pipe.load_and_fuse_adapter(str(tmp_path), 0.4)
    assert pipe.diffusers_pipeline.calls == [('load', 'merged'), ('fuse', 0.4, ['merged']), ('unload',), ('names',)]


def test_sdxl_refuses_a_folder_with_two_adapter_files(tmp_path):
    for name in ('a', 'b'):
        safetensors.torch.save_file({'k': torch.zeros(1)}, tmp_path / f'{name}.safetensors')
    pipe = sdxl.SDXLPipeline.__new__(sdxl.SDXLPipeline)
    pipe.diffusers_pipeline = FakeDiffusers()
    with pytest.raises(RuntimeError, match='exactly one'):
        pipe.load_and_fuse_adapter(str(tmp_path), 1.0)


def test_flux_fuses_a_teachers_adapter_on_the_teachers_own_pipeline():
    pipe = flux.FluxPipeline.__new__(flux.FluxPipeline)
    student_pipeline = FakeDiffusers()
    pipe.diffusers_pipeline = student_pipeline
    teacher = object.__new__(flux.FluxPipeline)
    teacher.__dict__.update(pipe.__dict__)
    teacher.transformer = nn.Linear(2, 2)
    seen = []

    def fuse(path, weight=1.0):
        seen.append((teacher.diffusers_pipeline.transformer is teacher.transformer, path, weight))

    teacher.load_and_fuse_adapter = fuse
    teacher.fuse_adapters_into_denoiser([MergeAdapter('/lora', 0.3)])
    assert seen == [(True, '/lora', 0.3)]
    assert teacher.diffusers_pipeline is not student_pipeline
    assert student_pipeline.transformer is not teacher.transformer and student_pipeline.calls == []


@pytest.mark.parametrize('cls,keeps_the_file', [(flux.FluxPipeline, True), (sdxl.SDXLPipeline, True), (base_module.BasePipeline, False)])
def test_an_adapter_file_among_others_reaches_the_fuse_as_the_pipeline_reads_it(tmp_path, cls, keeps_the_file):
    for name in ('style', 'other'):
        safetensors.torch.save_file({'k': torch.zeros(1)}, tmp_path / f'{name}.safetensors')
    pipe = object.__new__(cls)
    pipe.teacher_denoiser_attrs = ()
    if cls is flux.FluxPipeline:
        pipe.diffusers_pipeline = FakeDiffusers()
        pipe.transformer = pipe.diffusers_pipeline.transformer
    seen = []
    pipe.load_and_fuse_adapter = lambda path, weight=1.0: seen.append((path, weight))
    pipe.fuse_adapters_into_denoiser([MergeAdapter(str(tmp_path / 'style.safetensors'), 0.5)])
    assert seen == [(str(tmp_path / 'style.safetensors') if keeps_the_file else str(tmp_path), 0.5)]


class FakePatcher:
    def __init__(self):
        self.model = types.SimpleNamespace(diffusion_model=nn.Sequential(nn.Linear(2, 2)))

    def set_model_compute_dtype(self, dtype):
        pass

    def patch_model(self, **kwargs):
        pass


@pytest.fixture
def merges(monkeypatch):
    """What ComfyUI's patcher is asked to merge: (the state dict's name, the strength)."""
    seen = []
    monkeypatch.setattr(base_module.comfy.utils, 'load_torch_file', lambda path, safe_load=True: {'file': path})
    monkeypatch.setattr(base_module.comfy.sd, 'load_lora_for_models',
                        lambda patcher, clip, sd, strength_model, strength_clip: seen.append((sd['file'], strength_model)) or (patcher, None))
    monkeypatch.setattr(base_module, 'is_main_process', lambda: False)
    return seen


def test_the_comfy_loader_merges_each_adapter_at_its_weight(merges, monkeypatch):
    class Loader(base_module.ComfyPipeline):
        name = 'loader'

        def load_model_patcher(self, model_options):
            return FakePatcher()

    pipe = Loader.__new__(Loader)
    pipe.config = {}
    pipe.model_config = {'dtype': torch.float32, 'merge_adapters': ['/a.safetensors', {'path': '/b.safetensors', 'weight': 0.4}]}
    pipe.load_diffusion_model()
    assert merges == [('/a.safetensors', 1.0), ('/b.safetensors', 0.4)]


def test_the_comfy_loaders_read_the_file_of_an_adapter_folder(merges, monkeypatch, tmp_path):
    from models import ltx2
    folder = tmp_path / 'run'
    folder.mkdir()
    safetensors.torch.save_file({'k': torch.zeros(1)}, folder / 'adapter_model.safetensors')
    (folder / 'adapter_config.json').write_text('{}')

    class Loader(base_module.ComfyPipeline):
        name = 'loader'

        def load_model_patcher(self, model_options):
            return FakePatcher()

    pipe = Loader.__new__(Loader)
    pipe.config = {}
    pipe.model_config = {'dtype': torch.float32, 'merge_adapters': [str(folder)]}
    pipe.load_diffusion_model()
    monkeypatch.setattr(ltx2.comfy.sd, 'load_checkpoint_guess_config', lambda *a, **k: (FakePatcher(),))
    ltx = ltx2.LTX2Pipeline.__new__(ltx2.LTX2Pipeline)
    ltx.model_config = {'dtype': torch.float32, 'diffusion_model': '/x.safetensors', 'merge_adapters': [str(folder)]}
    ltx._load_diffusion_model()
    assert merges == [(str(folder / 'adapter_model.safetensors'), 1.0)] * 2


def test_ltx2_merges_each_adapter_at_its_weight(merges, monkeypatch):
    from models import ltx2
    monkeypatch.setattr(ltx2.comfy.sd, 'load_checkpoint_guess_config', lambda *a, **k: (FakePatcher(),))
    pipe = ltx2.LTX2Pipeline.__new__(ltx2.LTX2Pipeline)
    pipe.model_config = {'dtype': torch.float32, 'diffusion_model': '/x.safetensors',
                         'merge_adapters': [{'path': '/b.safetensors', 'weight': -0.5}, '/a.safetensors']}
    pipe._load_diffusion_model()
    assert merges == [('/b.safetensors', -0.5), ('/a.safetensors', 1.0)]


def anima_stub(**model_config):
    from models import cosmos_predict2 as cp2
    stub = cp2.CosmosPredict2Pipeline.__new__(cp2.CosmosPredict2Pipeline)
    stub.config = {'optimizer': {'lr': 1e-4}}
    stub.model_config = dict(model_config)
    stub.use_context_refiner = True
    return stub


def test_an_anima_dit_that_is_merged_after_the_load_is_not_shared_with_the_stock_teacher():
    from models import cosmos_predict2 as cp2
    frozen = dict(base_lr=0, self_attn_lr=0, cross_attn_lr=0, mlp_lr=0, mod_lr=0, llm_adapter_lr=0, refiner_lr=1e-4)
    assert cp2.CosmosPredict2Pipeline._dit_is_frozen(anima_stub(**frozen))
    assert not cp2.CosmosPredict2Pipeline._dit_is_frozen(anima_stub(merge_adapters=['/lora'], **frozen))


def test_a_stock_anima_teacher_says_it_ignores_merge_adapters(capsys):
    from models.teacher_guidance import validate_teacher_config
    from utils import common
    common._warned.clear()
    table = {'loss_weight': 1.0, 'transformer_path': '/t.safetensors', 'llm_path': '/llm', 'decay': 'none',
             'merge_adapters': ['/lora']}
    validate_teacher_config({'teacher': table}, True, False)
    assert '[teacher] merge_adapters is ignored' in capsys.readouterr().out


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_refiner = nn.Linear(2, 2, bias=False)
        self.block = nn.Linear(2, 2, bias=False)


@pytest.mark.parametrize('weight', [0.0, 0.25, 1.0, -1.0])
def test_an_anima_adapters_dense_refiner_moves_by_the_weight(tmp_path, monkeypatch, weight):
    from models import cosmos_predict2 as cp2
    (tmp_path / 'context_refiner').mkdir()
    safetensors.torch.save_file({'weight': torch.ones(2, 2)}, tmp_path / 'context_refiner' / 'context_refiner.safetensors')
    pipe = anima_stub()
    pipe.transformer = Refiner()
    with torch.no_grad():
        pipe.transformer.context_refiner.weight.fill_(3.0)

    def loads_the_refiner(self, path, weight=1.0):
        with torch.no_grad():
            self.transformer.context_refiner.weight.fill_(1.0)

    monkeypatch.setattr(cp2.BasePipeline, 'load_and_fuse_adapter', loads_the_refiner)
    pipe.load_and_fuse_adapter(str(tmp_path), weight)
    assert torch.allclose(pipe.transformer.context_refiner.weight, torch.full((2, 2), 3.0 + weight * (1.0 - 3.0)))
