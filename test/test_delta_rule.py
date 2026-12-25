"""utils/delta_rule.py: Qwen3.5's delta rule by a triangular solve, against the row by row loops it replaces."""

import inspect
import types

import pytest
import torch

import models.base  # noqa: F401  patches ComfyUI
from comfy.text_encoders import qwen35
from utils import delta_rule

REFERENCE = {}
exec(inspect.getsource(qwen35.torch_chunk_gated_delta_rule).replace('torch.float32', 'torch.float64').replace(
    '.float()', '.double()'), vars(qwen35) | {'torch': torch}, REFERENCE)
loop64 = REFERENCE['torch_chunk_gated_delta_rule']


def inputs(length, repeated=False):
    torch.manual_seed(length)
    query, key, value = torch.randn(3, 2, length, 3, 16)
    beta, g = torch.rand(2, length, 3), -0.1 * torch.rand(2, length, 3)
    if repeated:
        # One word over and over: nearly equal keys that overwrite each other, the worst case for the inverse.
        key = key[:, :1] + 0.01 * key
        beta, g = torch.full_like(beta, 0.999), torch.full_like(g, -1e-6)
    return query, key, value, g, beta


def error(x, reference):
    return ((x.double() - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize('repeated', [False, True])
@pytest.mark.parametrize('length', [1, 63, 64, 65, 200])
def test_the_solve_gives_what_the_loop_gives(length, repeated):
    query, key, value, g, beta = inputs(length, repeated)
    state = torch.randn(2, 3, 16, 16)
    for initial in (None, state):
        args = dict(initial_state=initial, output_final_state=True)
        expected, last = loop64(*(x.double() for x in (query, key, value, g, beta)), **args)
        out, end = delta_rule.comfyui_delta_rule(query, key, value, g, beta, **args)
        assert out.dtype == torch.float32 and out.shape == value.shape
        assert error(out, expected) < 1e-5 and error(end, last) < 1e-5
        halved, _ = delta_rule.comfyui_delta_rule(query, key, value, g, beta / 2, **args)
        assert error(halved, expected) > 1e-2
        normalized = delta_rule.transformers_delta_rule(query, key, value, g=g, beta=beta, use_qk_l2norm_in_kernel=True,
                                                        **args)[0]
        assert error(normalized, expected) < 1e-4
    assert delta_rule.comfyui_delta_rule(query, key, value, g, beta)[1] is None


def test_comfyuis_layer_runs_the_solve(monkeypatch):
    config = qwen35.Qwen35Config()
    config.hidden_size, config.linear_num_key_heads, config.linear_num_value_heads = 32, 2, 4
    config.linear_key_head_dim = config.linear_value_head_dim = 8
    torch.manual_seed(0)
    net = qwen35.GatedDeltaNet(config, dtype=torch.float32, ops=torch.nn)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.3)
    x = torch.randn(2, 70, 32)
    solves = []
    solve = torch.linalg.solve_triangular
    monkeypatch.setattr(torch.linalg, 'solve_triangular', lambda *a, **k: solves.append(1) or solve(*a, **k))
    with torch.inference_mode():
        out = net(x)[0]
        assert solves == [1]
        expected = net(x, delta_rule=qwen35.torch_chunk_gated_delta_rule)[0]
    assert solves == [1]
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_a_library_with_a_solve_of_its_own_is_left_alone(monkeypatch, tmp_path):
    def loop():
        pass

    def forward(self, x, past_key_value=None, delta_rule=loop):
        pass
    for source, rule in [('for i in range(1, chunk_size):', delta_rule.comfyui_delta_rule),
                         ('torch.linalg.solve_triangular(a, b)', loop)]:
        (tmp_path / 'library.py').write_text(source)
        forward.__defaults__ = (None, loop)
        library = types.SimpleNamespace(GatedDeltaNet=type('Net', (), {'forward': forward}),
                                        torch_chunk_gated_delta_rule=loop)
        monkeypatch.setattr(delta_rule.inspect, 'getsourcefile', lambda module: tmp_path / 'library.py')
        monkeypatch.setattr(__import__('comfy.text_encoders', fromlist=['qwen35']), 'qwen35', library)
        delta_rule.patch_comfyui()
        assert forward.__defaults__ == (None, rule)


@pytest.mark.parametrize('source, fla, patched', [
    ('for i in range(1, chunk_size):', False, True),
    ('for i in range(1, chunk_size):', True, False),
    ('torch.linalg.solve_triangular(a, b)', False, False)])
def test_transformers_rule_is_replaced_only_where_it_loops(monkeypatch, tmp_path, source, fla, patched):
    from transformers.models import qwen3_5
    loop = object()
    library = types.SimpleNamespace(torch_chunk_gated_delta_rule=loop)
    (tmp_path / 'library.py').write_text(source)
    monkeypatch.setattr(qwen3_5, 'modeling_qwen3_5', library, raising=False)
    monkeypatch.setattr(delta_rule.inspect, 'getsourcefile', lambda module: tmp_path / 'library.py')
    monkeypatch.setattr(delta_rule.importlib.util, 'find_spec', lambda name: object() if fla and name == 'fla' else None)
    delta_rule.patch_transformers()
    assert library.torch_chunk_gated_delta_rule is (delta_rule.transformers_delta_rule if patched else loop)
