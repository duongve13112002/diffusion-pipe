"""Beers / Cheers-V2 (ernie-research/Beers): a Qwen3-VL that draws images in pixel space, with no VAE and no separate text
encoder. The language model reads the prompt, the ViT reads noisy 16x16 RGB patches, and two small heads turn the language
model's states into a prediction of the clean pixels (x0). The same network answers questions about images and writes text,
so one run can train all three stages of the model:

  text to image        a [[directory]] of images with captions
  image editing        a [[directory]] with control_path (and control_path_2 ...) holding the reference images
  understanding, text  a [[directory]] with conversations = "file.jsonl" (see models/beers_data.py)

Several directories of several kinds can be mixed in one run: a micro-batch is always of one kind.

The network is a plain PyTorch port (models/beers_modeling.py) loaded from a Beers checkpoint folder (model_type
cheers_v2) or from a Qwen3-VL one, whose pixel heads then start untrained. Pixels and text are read while training: nothing
is cached, and cache_latents / cache_text_embeddings are off whatever the config says.
"""

import copy
import dataclasses
import json
import os
import random
import re
import shutil
from pathlib import Path

import safetensors.torch
import toml
import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from torch import nn
import torch.nn.functional as F

from models import beers_data as bd
from models import beers_modeling as bm
from models import beers_sampling
from models import beers_sequence as bs
from models.base import BasePipeline, PreprocessMediaFile, convert_to_rgb, last_real
from models.minimax_h3_image import control_key
from utils.adapter_merge import parse_merge_adapters
from utils.common import is_main_process, iterate_safetensors, warn_ignored
from utils.table_source import open_media
from utils.offloading import ModelOffloader
from utils.vae_on_the_fly import cache_latents_setting, pixels_to_uint8
from utils.zero_engine import zero_stage

MAX_REFERENCES = 9
CONTROL_KEYS = tuple(control_key(n) for n in range(MAX_REFERENCES))

# Names (prefixes of the checkpoint's parameter names) that stay in the model's dtype whatever transformer_dtype is.
KEEP_IN_HIGH_PRECISION = ('embed_tokens', 'lm_head', 'time_token', 'cheers_', 'diffusion_head', 'visual.pos_embed',
                          'visual.patch_embed')

IGNORED_MODEL_KEYS = {
    'vae': 'Beers has no VAE',
    'vae_path': 'Beers has no VAE',
    'text_encoders': 'the language model reads the text',
    'flux_shift': 'the noise levels follow the model\'s own distribution (sigma_mean, sigma_std)',
    'sigmoid_scale': 'the noise levels follow the model\'s own distribution (sigma_mean, sigma_std)',
    'timestep_sample_method': 'the noise levels follow the model\'s own distribution (sigma_mean, sigma_std)',
    'shift': 'the noise levels follow the model\'s own distribution (sigma_mean, sigma_std); sample_shift is the '
             'sampler\'s',
    'min_t': 'the noise levels follow the model\'s own distribution (sigma_mean, sigma_std)',
    'max_t': 'the noise levels follow the model\'s own distribution (sigma_mean, sigma_std)',
    'hi_gate_drop_prob': 'Beers never uses it (it is 0 in every released stage)',
}

SHARD_BYTES = 5 * 1024 ** 3

# Every [model] key Beers reads itself (docs/supported_models.md#beers lists them); `type` and `dtype` are train.py's.
MODEL_KEYS = frozenset({
    'transformer_path', 'transformer_dtype', 'generation_instruction', 'cfg_drop_rate', 'editing_cfg_drop_rate',
    'diff_loss_weight', 'edit_diff_loss_weight', 'text_loss_weight', 'sigma_mean', 'sigma_std', 'und_time_token',
    'und_min_pixels', 'und_max_pixels', 'max_length', 'text_chunk_chars', 'text_loss', 'text_loss_chunk',
    'language_model_lr', 'vision_lr', 'head_lr', 'lm_head_lr', 'head_low_layers', 'head_high_layers', 'head_post_layers',
    'head_adaln_dim', 'head_qk_norm', 'head_hi_bottleneck_dim', 'head_init_seed', 'sample_steps', 'sample_shift',
    'sample_kappa', 'sample_cfg', 'merge_adapters', 'adapter_target_modules', 'allow_cudnn_attention',
})

PROMPT_FILES = ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.json',
                'generation_config.json', 'preprocessor_config.json')


def resolve_checkpoint(path_or_repo):
    """A local directory with the checkpoint, fetched from the Hugging Face Hub when `path_or_repo` is a repo id."""
    path = Path(path_or_repo)
    if path.is_dir():
        return path
    if path.exists():
        raise ValueError(f'transformer_path = {path_or_repo!r} is a file: it must be a checkpoint directory '
                         '(config.json, the safetensors weights, the tokenizer files)')
    if re.fullmatch(r'[\w.-]+/[\w.-]+', str(path_or_repo)):
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(str(path_or_repo), allow_patterns=['*.json', '*.safetensors', '*.txt']))
    raise FileNotFoundError(f'transformer_path = {path_or_repo!r} is neither a directory nor a Hugging Face repo id')


def dataset_files_of(config):
    files = []
    if isinstance(config.get('dataset'), (str, os.PathLike)):
        files.append(config['dataset'])
    for entry in config.get('eval_datasets', []) or []:
        files.append(entry if isinstance(entry, (str, os.PathLike)) else entry.get('config'))
    return [f for f in files if f]


def dataset_has_text_loss(config):
    """Whether a dataset of the run (training or eval) has a conversations directory."""
    for file in dataset_files_of(config):
        with open(file) as f:
            data = toml.load(f)
        if any('conversations' in directory for directory in data.get('directory', [])):
            return True
    return False


class PixelPassthrough(nn.Module):
    """The model has no VAE: its 'latents' are the pixels. A parameterless stand-in for what get_vae() returns."""

    def load_model_if_needed(self):
        pass


class ImagePreprocess(PreprocessMediaFile):
    def __init__(self, config):
        super().__init__(config, support_video=False, round_height=32, round_width=32)

    def preprocess_control(self, path, size_bucket, index=0, as_uint8=False):
        """Reference `index` of a sample whose target has the size bucket (width, height, frames): scaled to fit the target's
        pixel area at its own aspect ratio, sides a multiple of 32. [3, H, W] in 0..1."""
        from PIL import Image
        with Image.open(open_media(path)) as img:
            img = convert_to_rgb(img)
            h, w = bd.smart_resize(img.height, img.width, 32, 0, int(size_bucket[0] * size_bucket[1]))
            if (h, w) != (img.height, img.width):
                img = img.resize((w, h), Image.BICUBIC)
            data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        data = data.view(h, w, 3).permute(2, 0, 1)
        return data if as_uint8 else data.float() / 255.0


class TokenDenoiser:
    """utils.preview.Denoiser for the pixels of Beers: the states are its raster patch tokens [rows, N, 768], x = (1 - sigma) x0
    + sigma * scale * n, and the layers predict x0. Its inputs are the sampler's: training packs a second, clean copy of an
    edit's target next to the noisy one."""

    def __init__(self, pipeline, batch):
        self.pipeline = pipeline
        self.images = batch['latents']
        self.captions = batch['caption']
        self.references = [[batch[key][i] for key in CONTROL_KEYS if key in batch and batch[key][i] is not None]
                           for i in range(len(self.captions))]
        height, width = self.images[0].shape[-2:]
        self.grid = height // 16, width // 16
        self.noise_scale = bd.noise_scale(self.grid[0] * self.grid[1], pipeline.build_settings)
        self.like = torch.zeros(len(self.captions), self.grid[0] * self.grid[1], 768)

    def level(self, quantile):
        sigma = min(max(float(quantile), 1e-6), 1.0)
        return 1.0 - sigma, sigma * self.noise_scale, 1.0, 0.0

    def features(self, x, quantile, branch):
        items = []
        for i, (caption, references) in enumerate(zip(self.captions, self.references)):
            instruction = bs.resolve_instruction(self.pipeline.build_settings.instruction, random.Random(caption))
            # The model's dropped caption keeps the references of an edit.
            drop = 'none' if branch == 'cond' else 'text' if references else 'all'
            items.append(bd.sampling_item(self.pipeline.encoder, x[i:i + 1], self.grid, float(quantile), caption, instruction,
                                          references, drop=drop))
        return bd.collate(items)[0]

    def pack(self, values):
        return values.float()

    def unpack(self, prediction):
        return prediction.float()

    def spatial(self, states):
        return states.transpose(1, 2).reshape(len(states), 768, *self.grid)

    def clean(self):
        return torch.cat([bm.pixels_to_tokens(bd.to_unit(image)[None]) for image in self.images])


class BeersPipeline(BasePipeline):
    merges_adapters_on_load = True

    name = 'beers'
    preview_unused = ('guidance', 'negative_prompt')
    framerate = None
    encodes_text_on_the_fly = True
    pixels_round_to_multiple = 32
    control_sizing = 'own_size'
    max_control_images = MAX_REFERENCES
    optional_control_images = True
    vae_dtype_refusal = 'Beers has no VAE: its pixels are read as they are'
    vae_latent_keys = ('latents',) + CONTROL_KEYS
    adapter_target_modules = ['TextDecoderLayer', 'VisionBlock']
    checkpointable_layers = ['InitialLayer', 'DecoderLayer']
    # The heads and the time embedders sit outside the blocks (fp8_training outside_blocks = true would convert them).
    fp8_keep_modules = ['time_token', 'cheers_time_embeddings', 'diffusion_head', 'cheers_hi_gate',
                        'visual\\.merger', 'visual\\.deepstack']
    block_swap_supports_uncached_text_embeddings = True

    def __init__(self, config):
        self.config = config
        self.model_config = config['model']
        model_config = self.model_config
        for key, reason in IGNORED_MODEL_KEYS.items():
            if key in model_config:
                warn_ignored(f'[model] {key} is ignored: {reason}.')
        if model_config.get('cache_latents', False) is not False:
            warn_ignored('[model] cache_latents = true is ignored: Beers reads its pixels while training and caches '
                         'nothing.')
        model_config['cache_latents'] = False
        if model_config.get('cache_text_embeddings', False) is not False:
            warn_ignored('[model] cache_text_embeddings = true is ignored: the language model reads the text while '
                         'training.')
        model_config['cache_text_embeddings'] = False
        cache_latents_setting(model_config)
        self.dtype = model_config['dtype']

        path = model_config.get('transformer_path')
        if not path:
            raise ValueError("[model] transformer_path is required: a Beers checkpoint folder (ernie-research/Beers-SFT, "
                             'Beers-CPT, Beers-base or a fine-tune of one) or a dense Qwen3-VL one')
        self.checkpoint_dir = resolve_checkpoint(path)
        with open(self.checkpoint_dir / 'config.json') as f:
            self.raw_config = json.load(f)
        head_overrides = {}
        for key, field in (('head_low_layers', 'low_num_layers'), ('head_high_layers', 'high_num_layers'),
                           ('head_post_layers', 'high_post_num_layers'), ('head_adaln_dim', 'adaln_dim'),
                           ('head_qk_norm', 'diffusion_head_qk_norm'), ('head_hi_bottleneck_dim', 'hi_bottleneck_dim')):
            if key in model_config:
                head_overrides[field] = model_config[key]
        if 'head_adaln_dim' in model_config:
            head_overrides['frequency_embedding_size'] = model_config['head_adaln_dim']
        if head_overrides and self.raw_config.get('model_type') == 'cheers_v2':
            given = sorted(k for k in model_config if k.startswith('head_') and k != 'head_init_seed' and k != 'head_lr')
            warn_ignored(f'[model] {", ".join(given)} are ignored: this checkpoint has its heads; they size the heads of '
                         'a plain Qwen3-VL one.')
            head_overrides = {}
        self.beers_config = bm.parse_config(self.raw_config, head_overrides)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.checkpoint_dir))
        self.encoder = bs.Encoder(self.tokenizer)
        self.head_init_seed = int(model_config.get('head_init_seed', 0))

        generation_instruction = model_config.get('generation_instruction', True)
        if not isinstance(generation_instruction, (bool, str)):
            raise ValueError(f'[model] generation_instruction must be true, false or a string, got {generation_instruction!r}')
        self.build_settings = bd.BuildSettings(
            instruction=generation_instruction,
            cfg_drop_rate=float(model_config.get('cfg_drop_rate', 0.1)),
            editing_cfg_drop_rate=float(model_config.get('editing_cfg_drop_rate', 0.1)),
            diff_weight=float(model_config.get('diff_loss_weight', 1.0)),
            edit_weight=float(model_config.get('edit_diff_loss_weight', 1.0)),
            sigma_mean=float(model_config.get('sigma_mean', 0.8)),
            sigma_std=float(model_config.get('sigma_std', 0.8)),
            und_time_token=bool(model_config.get('und_time_token', True)),
            max_length=int(model_config.get('max_length', 8192)),
        )
        for name in ('cfg_drop_rate', 'editing_cfg_drop_rate'):
            if not 0.0 <= getattr(self.build_settings, name) < 1.0:
                raise ValueError(f'[model] {name} must be in [0, 1)')
        self.text_loss_weight = float(model_config.get('text_loss_weight', 1.0))
        self.data_settings = bd.DataSettings(
            und_min_pixels=int(model_config.get('und_min_pixels', 50176)),
            und_max_pixels=int(model_config.get('und_max_pixels', bd.DEFAULT_UND_MAX_PIXELS)),
            max_length=self.build_settings.max_length,
            text_chunk_chars=int(model_config.get('text_chunk_chars', self.build_settings.max_length)),
        )
        has_text = model_config.get('text_loss', 'auto')
        if has_text == 'auto':
            has_text = dataset_has_text_loss(config)
        self.has_text_loss = bool(has_text)
        if not self.has_text_loss and dataset_has_text_loss(config):
            warn_ignored('[model] text_loss = false is ignored: the dataset has a conversations directory, which trains the '
                         'language-model loss.')
            self.has_text_loss = True
        self.ce_chunk = int(model_config.get('text_loss_chunk', 2048))

        if adapter_targets := model_config.get('adapter_target_modules'):
            self.adapter_target_modules = list(adapter_targets)
        if (not model_config.get('allow_cudnn_attention', False)
                and hasattr(torch.backends.cuda, 'enable_cudnn_sdp')):
            # cuDNN's SDPA backward gave NaN for a pixel-space transformer on Hopper (torch 2.12 / cuDNN 9.20); the same
            # kernels run Beers' attention, so it stays off unless asked for.
            torch.backends.cuda.enable_cudnn_sdp(False)
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), debug=False)
        self.pixel_encoder = PixelPassthrough()
        self.transformer = None
        self.sample_prompt = None

    head_of_a_file = False      # whether the network got an output projection of its own from a looped model's file

    @property
    def tied_head(self):
        return self.beers_config.text.tie_word_embeddings

    def untie_head(self):
        """For a file with an output projection of its own (a run with several pipeline stages trains it apart from the embedding): the
        network gets one too."""
        embedding = self.transformer.lm.embed_tokens.weight
        head = nn.Linear(embedding.shape[1], embedding.shape[0], bias=False, device='meta')
        head.weight = nn.Parameter(embedding.detach().clone(), requires_grad=embedding.requires_grad)
        head.weight.original_name = 'lm_head.weight'
        self.transformer.lm_head = head
        self._tie_head(False)

    def _tie_head(self, tied):
        # New ones: the pipeline of a teacher has the old.
        self.beers_config = dataclasses.replace(self.beers_config, text=dataclasses.replace(self.beers_config.text, tie_word_embeddings=tied))

    def prepare_for_weights(self, names):
        """Before a looped model's file with the weights `names` is read into the network."""
        if self.tied_head and 'lm_head.weight' in names:
            self.untie_head()
            self.head_of_a_file = True
        elif self.head_of_a_file and 'lm_head.weight' not in names:
            # Several files one after the other (tools/loop_measure.py): the projection was of an earlier one.
            del self.transformer.lm_head
            self._tie_head(True)
            self.head_of_a_file = False

    def text_encoder_cache_key(self, i):
        return ''

    def get_vae(self):
        return self.pixel_encoder

    def get_text_encoders(self):
        return []

    def free_vae_and_te(self, keep_vae=False):
        pass

    def fp8_text_encoders(self):
        return []

    def model_specific_dataset_config_validation(self, dataset_config):
        for directory in dataset_config.get('directory', []):
            if 'conversations' in directory:
                if 'path' not in directory and not Path(directory['conversations']).is_file():
                    raise FileNotFoundError(f"conversations = {directory['conversations']!r} is not a file")
                ignored = [k for k in ('control_path', 'resolutions', 'ar_buckets', 'size_buckets', 'enable_ar_bucket',
                                       'num_ar_buckets', 'min_ar', 'max_ar', 'frame_buckets', 'caption_dropout_rate',
                                       'random_crop', 'random_flip') if k in directory]
                if ignored:
                    warn_ignored(f"{', '.join(ignored)} in the conversations directory {directory['conversations']} "
                                 'are ignored: its images are resized by und_min_pixels / und_max_pixels, and a row '
                                 'is trained as it is written.')
                continue
            frame_buckets = directory.get('frame_buckets', dataset_config.get('frame_buckets', [1]))
            if any(f != 1 for f in frame_buckets):
                raise ValueError(f"Beers trains images only; frame_buckets must be [1], got {frame_buckets} in "
                                 f"{directory.get('path')}")
        for key in ('batch_fill_strategy',):
            if dataset_config.get(key) == 'fill' and any('conversations' in d for d in dataset_config.get('directory', [])):
                warn_ignored('batch_fill_strategy = "fill" does not apply to conversations directories: their last '
                             'incomplete batch is dropped.')

    def conversation_source(self, directory_config, dataset_config):
        """What utils/dataset.py's Dataset builds for a [[directory]] with `conversations`."""
        return bd.ConversationBucket(directory_config, dataset_config, self.data_settings)

    def get_preprocess_media_file_fn(self):
        return ImagePreprocess(self.config)

    def get_call_vae_fn(self, vae):
        def fn(images, control_images=None):
            """The pixels as they are, uint8. control_images: one list per sample of its references."""
            result = {'latents': pixels_to_uint8(images)}
            if control_images is not None:
                if torch.is_tensor(control_images):
                    control_images = [[image] for image in control_images]
                for n in range(len(control_images[0])):
                    result[control_key(n)] = [None if sample[n] is None else pixels_to_uint8(sample[n]) for sample in control_images]
            return result
        return fn

    def load_vae(self, dtype):
        return self.pixel_encoder

    def _weights_dtype(self, key, parameter_ndim, dtype, transformer_dtype):
        if parameter_ndim == 1 or any(name in key for name in KEEP_IN_HIGH_PRECISION):
            return dtype
        return transformer_dtype

    def build_model(self, state_dict_iter, transformer_dtype=None):
        """BeersModel on the CPU with the checkpoint's weights; the heads a plain Qwen3-VL checkpoint lacks are initialised."""
        dtype = self.model_config['dtype']
        transformer_dtype = transformer_dtype or self.model_config.get('transformer_dtype', dtype)
        cfg = self.beers_config
        with init_empty_weights():
            model = bm.BeersModel(cfg)
        expected = dict(model.named_parameters())
        loaded = set()
        for key, tensor in state_dict_iter:
            if key == 'lm_head.weight' and cfg.text.tie_word_embeddings:
                continue
            if key not in expected:
                raise RuntimeError(f'Unexpected key {key} in the checkpoint {self.checkpoint_dir}')
            p = expected[key]
            if tuple(tensor.shape) != tuple(p.shape):
                raise RuntimeError(f'Shape mismatch for {key}: checkpoint {tuple(tensor.shape)}, model {tuple(p.shape)}')
            set_module_tensor_to_device(model, key, device='cpu',
                                        dtype=self._weights_dtype(key, p.ndim, dtype, transformer_dtype), value=tensor)
            loaded.add(key)
        missing = sorted(set(expected) - loaded)
        prefixes = model.head_parameter_prefixes()
        missing_heads = [k for k in missing if k.startswith(prefixes)]
        other = [k for k in missing if not k.startswith(prefixes)]
        if other:
            raise RuntimeError(f'The checkpoint {self.checkpoint_dir} is missing {len(other)} parameters, e.g. {other[:5]}')
        if missing_heads:
            present_heads = [k for k in loaded if k.startswith(prefixes)]
            if present_heads:
                raise RuntimeError(f'The checkpoint has some pixel-head weights but lacks {len(missing_heads)} of them, '
                                   f'e.g. {missing_heads[:5]}')
            if is_main_process():
                print(f'{self.checkpoint_dir} is a plain Qwen3-VL checkpoint: the pixel heads and time embedders '
                      f'({len(missing_heads)} tensors) start untrained (seed {self.head_init_seed}).')
            for name in ('time_token', 'cheers_time_embeddings', 'diffusion_head_low', 'diffusion_head_high',
                         'diffusion_head_high_post', 'cheers_hi_gate'):
                module = getattr(model, name, None)
                if module is not None:
                    module.to_empty(device='cpu')
            model.init_heads(self.head_init_seed)
            model.time_token.to(dtype)
            for name in ('cheers_time_embeddings', 'diffusion_head_low', 'diffusion_head_high',
                         'diffusion_head_high_post', 'cheers_hi_gate'):
                module = getattr(model, name, None)
                if module is not None:
                    module.to(dtype)
        for module in model.model.visual.deepstack_merger_list.parameters():
            module.requires_grad_(False)
        return model

    def load_diffusion_model(self):
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)
        low_precision = transformer_dtype != dtype
        if low_precision and transformer_dtype.itemsize == 1 and 'adapter' not in self.config:
            raise ValueError(f'transformer_dtype = {transformer_dtype} needs an [adapter]: a full fine-tune cannot update '
                             'fp8 weights. Use the same dtype as `dtype` for full fine-tuning.')
        merge_adapters = parse_merge_adapters(self.model_config.get('merge_adapters'))
        weights = self.checkpoint_dir
        model = self.build_model(iterate_safetensors(weights), transformer_dtype=dtype if merge_adapters else None)
        self.transformer = model
        for adapter in merge_adapters:
            adapter_path = Path(adapter.path)
            if adapter_path.is_file():
                adapter_path = adapter_path.parent
            if is_main_process():
                print(f'Merging adapter {adapter}')
            self.load_and_fuse_adapter(str(adapter_path), adapter.weight)
        if merge_adapters and low_precision:
            for name, p in model.named_parameters():
                if not (p.ndim == 1 or any(k in name for k in KEEP_IN_HIGH_PRECISION)):
                    p.data = p.data.to(transformer_dtype)
        model.train()
        for name, p in model.named_parameters():
            # Merging an adapter through peft freezes every parameter; a full fine-tune that starts from the merge trains
            # them all (an adapter run freezes them again in configure_adapter).
            p.requires_grad_('deepstack_merger_list' not in name)
            p.original_name = name
        self.transformer = model

    def load_teacher_denoiser(self, path):
        # The checkpoint folder is read by the constructor into checkpoint_dir and raw_config; on the teacher's copy
        # of the pipeline they point at the teacher's folder before the generic loader runs load_diffusion_model.
        self.checkpoint_dir = resolve_checkpoint(path)
        with open(self.checkpoint_dir / 'config.json') as f:
            self.raw_config = json.load(f)
        super().load_teacher_denoiser(path)

    def load_and_fuse_adapter(self, path, weight=1.0):
        # The adapter's loader also reads its dense heads whole. At a merge weight other than 1 they move that fraction
        # of the way from the model's own heads to the trained ones, as the adapter's change does.
        before = {k: v.detach().clone() for k, v in self.transformer.state_dict().items()
                  if k.startswith(bm.HEAD_PREFIXES)}
        super().load_and_fuse_adapter(path, weight)
        if weight != 1.0:
            current = self.transformer.state_dict()
            blended = {k: (v.float() + weight * (current[k].float() - v.float())).to(current[k].dtype)
                       for k, v in before.items()}
            self.transformer.load_state_dict(blended, strict=False)

    def head_parameters(self):
        prefixes = self.transformer.head_parameter_prefixes()
        return [(n, p) for n, p in self.transformer.named_parameters() if n.startswith(prefixes)]

    def configure_adapter(self, adapter_config):
        super().configure_adapter(adapter_config)
        # The pixel heads and the time embedders are trained densely next to the adapter; they are not part of it.
        for name, p in self.head_parameters():
            p.requires_grad_(True)
            p.original_name = name
            p.data = p.data.to(adapter_config['dtype'])

    def _split_heads(self, state_dict):
        heads = {}
        prefixes = bm.HEAD_PREFIXES
        for key in [k for k in state_dict if k.startswith(prefixes)]:
            heads[key] = state_dict.pop(key)
        return heads

    def save_adapter(self, save_dir, peft_state_dict):
        heads = self._split_heads(peft_state_dict)
        self.peft_config.save_pretrained(save_dir)
        state = {'diffusion_model.' + k: v for k, v in peft_state_dict.items()}
        safetensors.torch.save_file(state, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})
        if heads:
            # A subdirectory: load_adapter_weights reads the one *.safetensors file of save_dir.
            (save_dir / 'heads').mkdir(parents=True, exist_ok=True)
            safetensors.torch.save_file(heads, save_dir / 'heads' / 'beers_heads.safetensors', metadata={'format': 'pt'})

    def _load_heads(self, adapter_path):
        file = Path(adapter_path) / 'heads' / 'beers_heads.safetensors'
        if file.exists():
            heads = safetensors.torch.load_file(file)
            result = self.transformer.load_state_dict(heads, strict=False)
            if result.unexpected_keys:
                raise RuntimeError(f'{file} has keys this model lacks: {result.unexpected_keys[:5]}')

    def load_adapter_weights(self, adapter_path):
        super().load_adapter_weights(adapter_path)
        self._load_heads(adapter_path)

    def save_model(self, save_dir, state_dict):
        """The folder a Beers checkpoint is: config.json, sharded safetensors and the index, the tokenizer files. The
        patch embedding goes back as the Conv3d weight it was loaded as."""
        raw = copy.deepcopy(self.raw_config)
        raw['model_type'] = 'cheers_v2'
        raw.setdefault('architectures', ['CheersV2ForConditionalGeneration'])
        head = self.beers_config.head
        raw['transfusion_config'] = {**raw.get('transfusion_config', {}), **{
            field: getattr(head, field) for field in head.__dataclass_fields__}}
        if not self.tied_head and 'lm_head.weight' not in state_dict:
            # No text loss in the run: the output projection is in no layer, so it was not trained and is carried over.
            state_dict = {**state_dict, 'lm_head.weight': self.transformer.lm_head.weight.detach()}
        if 'lm_head.weight' in state_dict and self.tied_head:
            # Pipeline stages train the output projection and the embedding apart, so the export cannot tie them.
            raw['text_config']['tie_word_embeddings'] = False
            raw['tie_word_embeddings'] = False
        with open(save_dir / 'config.json', 'w') as f:
            json.dump(raw, f, indent=2)
        for name in PROMPT_FILES:
            if (self.checkpoint_dir / name).is_file():
                shutil.copy(self.checkpoint_dir / name, save_dir / name)
        shards, current, size = [], {}, 0
        limit = SHARD_BYTES
        for key in sorted(state_dict):
            tensor = state_dict[key].contiguous()
            nbytes = tensor.numel() * tensor.element_size()
            if current and size + nbytes > limit:
                shards.append(current)
                current, size = {}, 0
            current[key] = tensor
            size += nbytes
        if current:
            shards.append(current)
        weight_map = {}
        total = 0
        for i, shard in enumerate(shards):
            name = f'model-{i + 1:05d}-of-{len(shards):05d}.safetensors'
            safetensors.torch.save_file(shard, save_dir / name, metadata={'format': 'pt'})
            for key, tensor in shard.items():
                weight_map[key] = name
                total += tensor.numel() * tensor.element_size()
        with open(save_dir / 'model.safetensors.index.json', 'w') as f:
            json.dump({'metadata': {'total_size': total}, 'weight_map': weight_map}, f, indent=2)

    def prepare_inputs(self, inputs, timestep_quantile=None):
        settings = self.build_settings
        conversations = inputs.get('conversation')
        if conversations is not None:
            items = [bd.conversation_item(self.encoder, sample, settings) for sample in conversations]
            features, label = bd.collate(items)
            return features, (*label, None)
        pixels = inputs['latents']
        count = len(pixels)
        if timestep_quantile is not None:
            # An evaluation pass sees every image in the same state each time: no dropped prompts, the first instruction.
            settings = dataclasses.replace(settings, cfg_drop_rate=0.0, editing_cfg_drop_rate=0.0)
        sigmas = bd.draw_sigmas(count, settings, timestep_quantile)
        captions = inputs['caption']
        keys = [key for key in CONTROL_KEYS if key in inputs]
        items = []
        for i in range(count):
            rng = random if timestep_quantile is None else random.Random(i)
            target = pixels[i]
            if keys:
                references = [inputs[key][i] for key in keys if inputs[key][i] is not None]
                items.append(bd.editing_item(self.encoder, target, references, captions[i], settings,
                                             float(sigmas[i]), rng))
            else:
                items.append(bd.generation_item(self.encoder, target, captions[i], settings, float(sigmas[i]), rng))
        mask = inputs.get('mask')
        if mask is not None:
            height, width = pixels[0].shape[-2:]
            mask = mask.float()
            if mask.shape[-2:] != (height, width):
                mask = F.interpolate(mask[:, None], size=(height, width), mode='nearest-exact')[:, 0]
            tokens = F.avg_pool2d(mask[:, None], 16).flatten(1)
            for item, row in zip(items, tokens):
                item.weights = item.weights * row
        features, label = bd.collate(items)
        return features, (*label, None)

    # [teacher]: x0 of the pixels. The weights of the patches are the data's, and the logits of the text do not leave the last layer
    # (they would be a vocabulary a token): text is learned from the data, in a [loop] run also from the hidden states.
    teacher_label_targets = 1

    def teacher_targets_of(self, output):
        pred = output[0]
        # The label of a batch without a target image has one row that nothing reads (beers_data.collate).
        return (pred if pred.shape[1] else pred.new_zeros(pred.shape[0], 1, pred.shape[2]),)

    def get_teacher_loss_fn(self):
        return self.get_loss_fn(text=False)

    def get_loss_fn(self, text=True):
        text_weight = self.text_loss_weight

        def loss_fn(outputs, label):
            pred, ce_sum, ce_count = outputs
            x0, weights = label[0], label[1]
            with torch.autocast('cuda', enabled=False):
                loss = ce_sum.new_zeros(())
                if pred.shape[1] > 0:
                    error = (pred.float() - x0.to(pred.device, torch.float32)).pow(2).mean(-1)
                    loss = loss + (error * weights.to(pred.device, torch.float32)).sum() / pred.shape[0]
                if text:
                    loss = loss + text_weight * ce_sum.sum() / ce_count.sum().clamp(min=1.0)
            return loss
        return loss_fn

    def lm_head_weight(self):
        if not self.has_text_loss:
            return None
        model = self.transformer
        if not self.tied_head:
            return model.lm_head.weight
        if self.config.get('pipeline_stages', 1) == 1:
            return model.lm.embed_tokens.weight
        # The first and the last stage cannot share a tensor: the output projection starts as a copy of the embedding.
        weight = nn.Parameter(model.lm.embed_tokens.weight.detach().clone())
        weight.original_name = 'lm_head.weight'
        # Frozen where the embedding it is a copy of is: in an adapter run, and where [loop] trains the passes alone.
        weight.requires_grad_('adapter' not in self.config and model.lm.embed_tokens.weight.requires_grad)
        self.untied_head = weight
        return weight

    def trim_micro_batch(self, features):
        ids, position, mask, pixels, grid, times, ce, *generated = features
        # A padding row attends to itself alone.
        rows = max(last_real(mask[:, 0].sum(-1) > 1), 1)
        if rows < ids.shape[1]:
            ids, position, mask = (t.contiguous() for t in (ids[:, :rows], position[..., :rows], mask[..., :rows, :rows]))
            ce = ce[:, :rows].contiguous()
        return (ids, position, mask, pixels, grid, times, ce, *generated)

    def to_layers(self):
        from models import beers_layers
        model = self.transformer
        head_weight = self.lm_head_weight()
        layers = [beers_layers.InitialLayer(model, same_calls=zero_stage(self.config) is not None)]
        text = self.beers_config.text
        for i, block in enumerate(model.lm.layers):
            layers.append(beers_layers.DecoderLayer(block, i, text, self.offloader))
        layers.append(beers_layers.FinalLayer(model, head_weight, self.ce_chunk))
        return layers

    def get_param_groups(self, parameters):
        lr = self.config['optimizer']['lr']
        model_config = self.model_config
        group_lrs = {
            'language_model': model_config.get('language_model_lr', lr),
            'vision': model_config.get('vision_lr', lr),
            'heads': model_config.get('head_lr', lr),
        }
        group_lrs['lm_head'] = model_config.get('lm_head_lr', group_lrs['language_model'])
        groups = {k: [] for k in group_lrs}
        for p in parameters:
            name = p.original_name
            if name.startswith('lm_head.'):
                groups['lm_head'].append(p)
            elif name.startswith('model.visual.'):
                groups['vision'].append(p)
            elif name.startswith(('time_token.', 'cheers_time_embeddings.', 'diffusion_head_', 'cheers_hi_gate.')):
                groups['heads'].append(p)
            else:
                groups['language_model'].append(p)
        param_groups = []
        for key, params in groups.items():
            if group_lrs[key] == 0:
                for p in params:
                    p.requires_grad_(False)
            elif params:
                param_groups.append({'params': params, 'lr': group_lrs[key]})
        if is_main_process():
            print('Beers param groups: ' + ', '.join(f'{k}: {len(v)} tensors @ lr={group_lrs[k]}' for k, v in groups.items()))
        return param_groups

    def enable_block_swap(self, blocks_to_swap):
        model = self.transformer
        blocks = list(model.lm.layers)
        max_swap = len(blocks) - 2
        assert blocks_to_swap <= max_swap, f'Cannot swap {blocks_to_swap} blocks: at most {max_swap} can be swapped.'
        self.offloader = ModelOffloader('TextDecoderLayer', blocks, len(blocks), blocks_to_swap, True,
                                        torch.device('cuda'))
        model.lm.layers = None
        model.to('cuda')
        model.lm.layers = nn.ModuleList(blocks)
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} language-model blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()

    def preview_settings(self, edits):
        config = self.model_config
        shift, cfg = ((beers_sampling.EDIT_DEFAULTS['shift'], beers_sampling.EDIT_DEFAULTS['cfg']) if edits else
                      (beers_sampling.DEFAULT_SHIFT, beers_sampling.DEFAULT_CFG))
        return {**super().preview_settings(edits), 'steps': int(config.get('sample_steps', beers_sampling.DEFAULT_STEPS)),
                'shift': float(config.get('sample_shift', shift)), 'cfg': float(config.get('sample_cfg', cfg))}

    def preview_trained_levels(self):
        return 0, 1

    def preview_sigmas(self, sample):
        return beers_sampling.cheers_sigmas(
            sample['steps'], sample['shift'], float(self.model_config.get('sample_kappa', beers_sampling.DEFAULT_KAPPA)))

    def turbo_sigmas(self, sample):
        return self.preview_sigmas(sample)

    def turbo_how(self, recipe):
        if recipe['shift'] is None:
            return ('Beers is not in ComfyUI, and tools/beers_inference.py takes no list of noise levels: give [turbo] steps and shift '
                    'instead of sigmas, or use a sampler of your own with `sigmas`.')
        kappa = float(self.model_config.get('sample_kappa', beers_sampling.DEFAULT_KAPPA))
        given = '--model <the model it was trained from> --adapter <this folder>' if 'adapter' in self.config else '--model <this folder>'
        edits = (self.config.get('turbo') or {}).get('shift') or self.preview_settings(True)['shift']
        return (f"Beers is not in ComfyUI: python -m tools.beers_inference t2i {given} --steps {recipe['steps']} --shift "
                f"{recipe['shift']:g} --kappa {kappa:g} --sampler {recipe['sampler']} --cfg 1. With reference images: edit instead of t2i, --image-cfg 1 and "
                f"--shift {edits:g}.")

    def rl_denoiser(self, batches):
        return TokenDenoiser(self, batches['cond'])

    def rl_decode(self, states, vae, sample):
        return beers_sampling.tokens_to_image(states, sample['height'] // 16, sample['width'] // 16)

    def turbo_vae(self, device):
        return None

    def turbo_decode(self, states, vae, sample):
        pixels = beers_sampling.tokens_to_pixels(states, sample['height'] // 16, sample['width'] // 16)
        return ((pixels + 1) / 2).movedim(1, -1)

    def preview_probe(self, sample):
        """Beers has a sampler of its own (preview_sample)."""

    def preview_sample(self, sample, run):
        if sample.settings.get('turbo'):
            return self.rl_decode(super().preview_sample(sample, run), None, sample)
        hp, wp = sample['height'] // 16, sample['width'] // 16
        instruction = bs.resolve_instruction(self.build_settings.instruction, random.Random(sample['seed']))
        batch = sample.batches['cond']
        references = [batch[key][0] for key in CONTROL_KEYS if key in batch]
        steps = {}

        def predict(drop):
            def fn(x, t):
                item = bd.sampling_item(self.encoder, x, (hp, wp), float(t[0]) / 1000.0, sample.prompt, instruction, references,
                                        drop=drop)
                return run(bd.collate([item])[0], drop, steps.setdefault(float(t[0]), len(steps)))
            return fn

        tokens = beers_sampling.sample(
            predict('none'), hp, wp, torch.Generator().manual_seed(sample['seed']), 'cpu', steps=sample['steps'], shift=sample['shift'],
            kappa=float(self.model_config.get('sample_kappa', beers_sampling.DEFAULT_KAPPA)), cfg_scale=sample['cfg'],
            uncond_fn=predict('all'), image_only_fn=predict('text') if references else None,
            image_cfg_scale=beers_sampling.EDIT_DEFAULTS['image_cfg'] if references else 1.0)
        return beers_sampling.tokens_to_image(tokens, hp, wp)

    def preview_decode(self, latents, vae):
        # preview_sample gives the image itself.
        return latents

    def prepare_sample_test(self, prompt, negative_prompt=None, cfg=None, device='cuda'):
        self.sample_prompt = prompt
        self.sample_cfg = float(self.model_config.get('sample_cfg', beers_sampling.DEFAULT_CFG) if cfg in (None, 1) else cfg)

    @torch.no_grad()
    def sample(self, w=512, h=512, steps=None, seed=0):
        """One text-to-image sample through the pipeline's layers. [1, H, W, 3] in 0..1."""
        model_config = self.model_config
        h, w = h // 32 * 32, w // 32 * 32
        hp, wp = h // 16, w // 16
        instruction = bs.resolve_instruction(self.build_settings.instruction, random.Random(seed))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        generator = torch.Generator().manual_seed(seed)

        def predict(drop):
            def fn(x, t):
                item = bd.sampling_item(self.encoder, x.cpu(), (hp, wp), float(t[0]) / 1000.0, self.sample_prompt,
                                        instruction, drop=drop)
                features, _ = bd.collate([item])
                out = self.pipeline_model(tuple(f.to(device) for f in features))
                return out[0].float()
            return fn

        tokens = beers_sampling.sample(
            predict('none'), hp, wp, generator, 'cpu',
            steps=int(steps or model_config.get('sample_steps', beers_sampling.DEFAULT_STEPS)),
            shift=float(model_config.get('sample_shift', beers_sampling.DEFAULT_SHIFT)),
            kappa=float(model_config.get('sample_kappa', beers_sampling.DEFAULT_KAPPA)),
            cfg_scale=self.sample_cfg, uncond_fn=predict('all'))
        return beers_sampling.tokens_to_image(tokens, hp, wp)
