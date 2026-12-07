"""A tiny random Beers checkpoint folder and a pipeline over it, for the CPU tests."""

import json
from pathlib import Path

import safetensors.torch
import torch

from models import beers
from models import beers_modeling as bm

VOCAB = 151936
HIDDEN = 64

RAW = {
    'model_type': 'cheers_v2',
    'architectures': ['CheersV2ForConditionalGeneration'],
    'text_config': {
        'model_type': 'qwen3_vl_text', 'hidden_size': HIDDEN, 'intermediate_size': 96, 'num_hidden_layers': 3,
        'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'vocab_size': VOCAB,
        'rope_theta': 5000000, 'rms_norm_eps': 1e-6,
        'rope_scaling': {'mrope_interleaved': True, 'mrope_section': [3, 2, 3], 'rope_type': 'default'},
        'tie_word_embeddings': True,
    },
    'vision_config': {
        'model_type': 'qwen3_vl', 'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 2,
        'out_hidden_size': HIDDEN, 'num_position_embeddings': 16, 'deepstack_visual_indexes': [0],
        'patch_size': 16, 'temporal_patch_size': 2, 'spatial_merge_size': 2, 'in_channels': 3,
    },
    'transfusion_config': {
        'adaln_dim': 32, 'frequency_embedding_size': 32, 'time_token_freq_dim': 16, 'low_num_layers': 1,
        'low_patch_size': 2, 'high_num_layers': 1, 'high_embed_dim': 32, 'high_num_heads': 2, 'high_num_kv_heads': 2,
        'high_patch_size': 1, 'high_output_dim': 768, 'high_post_num_layers': 1, 'diffusion_head_qk_norm': True,
        'hi_bottleneck_dim': 8, 'latent_noise': False, 'latent_output': False,
    },
}


class FakeTokenizer:
    """One token per character, above the special ids' range of the real vocabulary only for readability."""

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(c) % 500 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr((i - 1000) % 500 + 32) for i in ids)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


def raw_config(tie=True, plain=False):
    raw = json.loads(json.dumps(RAW))
    raw['text_config']['tie_word_embeddings'] = tie
    if plain:
        raw['model_type'] = 'qwen3_vl'
        del raw['transfusion_config']
    return raw


def write_checkpoint(directory, raw=None, seed=0, heads=True):
    """A random model saved as a Beers folder (one safetensors file). Returns the reference model."""
    raw = raw or raw_config()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'config.json').write_text(json.dumps(raw))
    cfg = bm.parse_config(raw)
    torch.manual_seed(seed)
    ref = bm.BeersModel(cfg)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    state = {k: v.contiguous() for k, v in ref.state_dict().items()}
    if not heads:
        state = {k: v for k, v in state.items() if not k.startswith(bm.HEAD_PREFIXES)}
    safetensors.torch.save_file(state, str(directory / 'model.safetensors'))
    return ref


def make_pipeline(directory, monkeypatch, **model_config):
    monkeypatch.setattr('transformers.AutoTokenizer', FakeTokenizer, raising=False)
    config = {
        'model': {'type': 'beers', 'transformer_path': str(directory), 'dtype': torch.float32, **model_config},
        'optimizer': {'lr': 1e-4},
        'reentrant_activation_checkpointing': False,
        'pipeline_stages': 1,
    }
    pipe = beers.BeersPipeline(config)
    pipe.load_diffusion_model()
    return pipe


def run_layers(layers, features):
    out = features
    for layer in layers:
        out = layer(out)
    return out
