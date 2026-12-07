"""The example configs of examples/beers: they parse, use only the [model] keys Beers reads (and the docs list), and build a
pipeline on a tiny checkpoint."""

from pathlib import Path

import pytest
import toml
import torch

from models import beers
from test import beers_fixtures as fx
from test.test_beers_pipeline import single_process  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / 'examples' / 'beers').glob('*.toml'))
CONFIGS = [p for p in EXAMPLES if 'dataset' not in p.name]
DATASETS = [p for p in EXAMPLES if 'dataset' in p.name]


def test_there_are_examples():
    assert len(CONFIGS) == 3 and len(DATASETS) == 2


@pytest.mark.parametrize('path', CONFIGS, ids=lambda p: p.name)
def test_the_model_table_uses_known_keys_the_docs_list(path):
    model = toml.load(path)['model']
    unknown = set(model) - beers.MODEL_KEYS - {'type', 'dtype'}
    assert not unknown, unknown
    docs = (ROOT / 'docs' / 'supported_models.md').read_text()
    beers_docs = docs[docs.index('## Beers'):]
    assert all(f'`{key}`' in beers_docs for key in beers.MODEL_KEYS)


@pytest.mark.parametrize('path', CONFIGS, ids=lambda p: p.name)
def test_a_pipeline_builds_from_the_example(path, tmp_path, monkeypatch):
    config = toml.load(path)
    fx.write_checkpoint(tmp_path / 'ckpt')
    monkeypatch.setattr('transformers.AutoTokenizer', fx.FakeTokenizer, raising=False)
    config['model']['transformer_path'] = str(tmp_path / 'ckpt')
    config['model']['dtype'] = torch.float32
    config['dataset'] = str(ROOT / config['dataset'])
    config['reentrant_activation_checkpointing'] = False
    pipe = beers.BeersPipeline(config)
    pipe.load_diffusion_model()
    wants_text = any('conversations' in d for d in toml.load(config['dataset'])['directory'])
    assert pipe.has_text_loss == wants_text
    pipe.get_param_groups([p for p in pipe.transformer.parameters() if p.requires_grad])


@pytest.mark.parametrize('path', DATASETS, ids=lambda p: p.name)
def test_the_dataset_examples_pass_the_models_check(path, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    fx.write_checkpoint(tmp_path / 'ckpt')
    pipe = fx.make_pipeline(tmp_path / 'ckpt', monkeypatch)
    pipe.model_specific_dataset_config_validation(toml.load(path))
    assert (ROOT / 'examples' / 'beers' / 'conversations_example.jsonl').is_file()
