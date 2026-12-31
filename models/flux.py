import math
import os.path
from functools import partial
from pathlib import Path

import diffusers
import peft
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from deepspeed.utils.logging import logger
from safetensors import safe_open
from safetensors.torch import save_file

from models.base import BasePipeline, make_contiguous, shallow_clone
from utils.dora import check_init_matches, has_dora_scale
from utils.common import AUTOCAST_DTYPE, is_main_process, load_state_dict, numbers
from utils.offloading import ModelOffloader

NUM_DOUBLE_BLOCKS = 19
NUM_SINGLE_BLOCKS = 38

BFL_TO_DIFFUSERS_MAP = {
    "time_in.in_layer.weight": ["time_text_embed.timestep_embedder.linear_1.weight"],
    "time_in.in_layer.bias": ["time_text_embed.timestep_embedder.linear_1.bias"],
    "time_in.out_layer.weight": ["time_text_embed.timestep_embedder.linear_2.weight"],
    "time_in.out_layer.bias": ["time_text_embed.timestep_embedder.linear_2.bias"],
    "vector_in.in_layer.weight": ["time_text_embed.text_embedder.linear_1.weight"],
    "vector_in.in_layer.bias": ["time_text_embed.text_embedder.linear_1.bias"],
    "vector_in.out_layer.weight": ["time_text_embed.text_embedder.linear_2.weight"],
    "vector_in.out_layer.bias": ["time_text_embed.text_embedder.linear_2.bias"],
    "guidance_in.in_layer.weight": ["time_text_embed.guidance_embedder.linear_1.weight"],
    "guidance_in.in_layer.bias": ["time_text_embed.guidance_embedder.linear_1.bias"],
    "guidance_in.out_layer.weight": ["time_text_embed.guidance_embedder.linear_2.weight"],
    "guidance_in.out_layer.bias": ["time_text_embed.guidance_embedder.linear_2.bias"],
    "txt_in.weight": ["context_embedder.weight"],
    "txt_in.bias": ["context_embedder.bias"],
    "img_in.weight": ["x_embedder.weight"],
    "img_in.bias": ["x_embedder.bias"],
    "double_blocks.().img_mod.lin.weight": ["norm1.linear.weight"],
    "double_blocks.().img_mod.lin.bias": ["norm1.linear.bias"],
    "double_blocks.().txt_mod.lin.weight": ["norm1_context.linear.weight"],
    "double_blocks.().txt_mod.lin.bias": ["norm1_context.linear.bias"],
    "double_blocks.().img_attn.qkv.weight": ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"],
    "double_blocks.().img_attn.qkv.bias": ["attn.to_q.bias", "attn.to_k.bias", "attn.to_v.bias"],
    "double_blocks.().txt_attn.qkv.weight": ["attn.add_q_proj.weight", "attn.add_k_proj.weight", "attn.add_v_proj.weight"],
    "double_blocks.().txt_attn.qkv.bias": ["attn.add_q_proj.bias", "attn.add_k_proj.bias", "attn.add_v_proj.bias"],
    "double_blocks.().img_attn.norm.query_norm.scale": ["attn.norm_q.weight"],
    "double_blocks.().img_attn.norm.key_norm.scale": ["attn.norm_k.weight"],
    "double_blocks.().txt_attn.norm.query_norm.scale": ["attn.norm_added_q.weight"],
    "double_blocks.().txt_attn.norm.key_norm.scale": ["attn.norm_added_k.weight"],
    "double_blocks.().img_mlp.0.weight": ["ff.net.0.proj.weight"],
    "double_blocks.().img_mlp.0.bias": ["ff.net.0.proj.bias"],
    "double_blocks.().img_mlp.2.weight": ["ff.net.2.weight"],
    "double_blocks.().img_mlp.2.bias": ["ff.net.2.bias"],
    "double_blocks.().txt_mlp.0.weight": ["ff_context.net.0.proj.weight"],
    "double_blocks.().txt_mlp.0.bias": ["ff_context.net.0.proj.bias"],
    "double_blocks.().txt_mlp.2.weight": ["ff_context.net.2.weight"],
    "double_blocks.().txt_mlp.2.bias": ["ff_context.net.2.bias"],
    "double_blocks.().img_attn.proj.weight": ["attn.to_out.0.weight"],
    "double_blocks.().img_attn.proj.bias": ["attn.to_out.0.bias"],
    "double_blocks.().txt_attn.proj.weight": ["attn.to_add_out.weight"],
    "double_blocks.().txt_attn.proj.bias": ["attn.to_add_out.bias"],
    "single_blocks.().modulation.lin.weight": ["norm.linear.weight"],
    "single_blocks.().modulation.lin.bias": ["norm.linear.bias"],
    "single_blocks.().linear1.weight": ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "proj_mlp.weight"],
    "single_blocks.().linear1.bias": ["attn.to_q.bias", "attn.to_k.bias", "attn.to_v.bias", "proj_mlp.bias"],
    "single_blocks.().linear2.weight": ["proj_out.weight"],
    "single_blocks.().norm.query_norm.scale": ["attn.norm_q.weight"],
    "single_blocks.().norm.key_norm.scale": ["attn.norm_k.weight"],
    "single_blocks.().linear2.weight": ["proj_out.weight"],
    "single_blocks.().linear2.bias": ["proj_out.bias"],
    "final_layer.linear.weight": ["proj_out.weight"],
    "final_layer.linear.bias": ["proj_out.bias"],
    "final_layer.adaLN_modulation.1.weight": ["norm_out.linear.weight"],
    "final_layer.adaLN_modulation.1.bias": ["norm_out.linear.bias"],
}


KEEP_IN_HIGH_PRECISION = ['time_text_embed', 'context_embedder', 'x_embedder']


def vae_encode(vae, image):
    image = image.to(vae.device, vae.dtype)
    image = image*2 - 1
    latents = vae.encode(image).latent_dist.sample()
    if hasattr(vae.config, 'shift_factor') and vae.config.shift_factor is not None:
        latents = latents - vae.config.shift_factor
    latents = latents * vae.config.scaling_factor
    return latents


def make_diffusers_to_bfl_map(num_double_blocks: int = NUM_DOUBLE_BLOCKS, num_single_blocks: int = NUM_SINGLE_BLOCKS) -> dict[str, tuple[int, str]]:
    # make reverse map from diffusers map
    diffusers_to_bfl_map = {}  # key: diffusers_key, value: (index, bfl_key)
    for b in range(num_double_blocks):
        for key, weights in BFL_TO_DIFFUSERS_MAP.items():
            if key.startswith("double_blocks."):
                block_prefix = f"transformer_blocks.{b}."
                for i, weight in enumerate(weights):
                    diffusers_to_bfl_map[f"{block_prefix}{weight}"] = (i, key.replace("()", f"{b}"))
    for b in range(num_single_blocks):
        for key, weights in BFL_TO_DIFFUSERS_MAP.items():
            if key.startswith("single_blocks."):
                block_prefix = f"single_transformer_blocks.{b}."
                for i, weight in enumerate(weights):
                    diffusers_to_bfl_map[f"{block_prefix}{weight}"] = (i, key.replace("()", f"{b}"))
    for key, weights in BFL_TO_DIFFUSERS_MAP.items():
        if not (key.startswith("double_blocks.") or key.startswith("single_blocks.")):
            for i, weight in enumerate(weights):
                diffusers_to_bfl_map[weight] = (i, key)
    return diffusers_to_bfl_map


def is_dev(safetensors_path):
    with safe_open(safetensors_path, framework='pt', device='cpu') as f:
        for key in f.keys():
            if key.startswith('guidance_in'):
                return True
    return False


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def guidance_embed_bypass_forward(self, timestep, guidance, pooled_projection):
    timesteps_proj = self.time_proj(timestep)
    timesteps_emb = self.timestep_embedder(
        timesteps_proj.to(dtype=pooled_projection.dtype))  # (N, D)
    pooled_projections = self.text_embedder(pooled_projection)
    conditioning = timesteps_emb + pooled_projections
    return conditioning


def bypass_flux_guidance(transformer):
    if hasattr(transformer.time_text_embed, '_bfg_orig_forward'):
        return
    # dont bypass if it doesnt have the guidance embedding
    if not hasattr(transformer.time_text_embed, 'guidance_embedder'):
        return
    transformer.time_text_embed._bfg_orig_forward = transformer.time_text_embed.forward
    transformer.time_text_embed.forward = partial(
        guidance_embed_bypass_forward, transformer.time_text_embed
    )


class FluxPipeline(BasePipeline):
    # Unique name, used to make the cache_dir path.
    name = 'flux'
    text_encoder_min_tokens = 512
    turbo_head = ('proj_out', 'norm_out.linear')
    turbo_head_comfy = ('final_layer.linear', 'final_layer.adaLN_modulation.1')
    preview_defaults = {'cfg': 1.0, 'guidance': 3.5, 'shift': 3.16}

    @property
    def _is_schnell(self):
        return not hasattr(self.transformer.time_text_embed, 'guidance_embedder')

    @property
    def _reads_guidance(self):
        return not self._is_schnell and not self.model_config.get('bypass_guidance_embedding', False)

    @property
    def preview_unused(self):
        return () if self._reads_guidance else ('guidance',)

    @property
    def turbo_comfyui_nodes(self):
        # ComfyUI gives a model with this embedding a guidance of 3.5 where no node says otherwise.
        return '' if self._reads_guidance or self._is_schnell else ' FluxDisableGuidance on the prompt.'

    def preview_settings(self, edits):
        # A model that is trained without its guidance embedding is guided as other models are.
        return {**super().preview_settings(edits), **({} if self._reads_guidance or self._is_schnell else {'cfg': 3.5})}

    def turbo_shift(self, sample):
        # schnell is sampled without a shift.
        return 1.0 if self._is_schnell else super().turbo_shift(sample)
    merge_adapter_is_a_file = True
    vae_config_keys = ('diffusers_path',)
    vae_latent_keys = ('latents', 'control_latents')
    max_control_images = 1

    # layers that will participate in activation checkpointing
    checkpointable_layers = [
        'TransformerWrapper',
        'SingleTransformerWrapper',
    ]

    adapter_target_modules = ['FluxTransformerBlock', 'FluxSingleTransformerBlock']

    def __init__(self, config):
        self.config = config
        self.model_config = self.config['model']
        self.offloader_double = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), debug=False)
        self.offloader_single = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), debug=False)

        dtype = self.model_config['dtype']

        transformer = self.load_transformer(self.model_config.get('transformer_path', None))

        self.diffusers_pipeline = diffusers.FluxPipeline.from_pretrained(self.model_config['diffusers_path'], torch_dtype=dtype, transformer=transformer)
        if self.vae_dtypes.encode is not None:
            self.diffusers_pipeline.vae = self.load_vae(self.vae_dtypes.encode)

        if 'adapter' in self.config:
            if fuse_adapters := self.config['adapter'].get('fuse_adapters', None):
                print(f'Fusing adapters: {fuse_adapters}')
                for fuse_adapter in fuse_adapters:
                    self.load_adapter_weights(fuse_adapter['path'], fuse=True, fuse_weight=fuse_adapter.get('weight', 1.0))
                    self.unload_lora_weights()

        self.cast_transformer(transformer)

        self.is_flex2 = (self.transformer.x_embedder.weight.size(1) == 196)

        self.transformer.train()
        # We'll need the original parameter name for saving, and the name changes once we wrap modules for pipeline parallelism,
        # so store it in an attribute here. Same thing below if we're training a lora and creating lora weights.
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    def load_transformer(self, transformer_path):
        """The transformer from a single file (transformer_path), else from the transformer folder of diffusers_path."""
        dtype = self.model_config['dtype']
        if transformer_path:
            if is_main_process():
                print(f'Overriding transformer using {transformer_path}')
            transformer_config = 'configs/flux_dev_config.json' if is_dev(transformer_path) else 'configs/flux_schnell_config.json'
            transformer = diffusers.FluxTransformer2DModel.from_single_file(
                transformer_path,
                torch_dtype=dtype,
                config=transformer_config,
                local_files_only=True,
            )
        else:
            transformer = diffusers.FluxTransformer2DModel.from_pretrained(
                os.path.join(self.model_config['diffusers_path'], 'transformer'),
                torch_dtype=dtype,
            )
        if self.model_config.get('bypass_guidance_embedding', False):
            if is_main_process():
                print('Bypassing Flux guidance')
            bypass_flux_guidance(transformer)
        return transformer

    def cast_transformer(self, transformer):
        transformer_dtype = self.model_config.get('transformer_dtype', self.model_config['dtype'])
        for name, p in transformer.named_parameters():
            if not (any(x in name for x in KEEP_IN_HIGH_PRECISION) or name.startswith('proj_out') or name.startswith('norm_out') or p.ndim == 1):
                p.data = p.data.to(transformer_dtype)

    def load_teacher_denoiser(self, path):
        # The constructor loads Flux's transformer; a teacher reads `path` the same way (a single file, as
        # transformer_path does). The diffusers pipeline is cloned so the student's keeps its own.
        transformer = self.load_transformer(path)
        self.cast_transformer(transformer)
        self.diffusers_pipeline = shallow_clone(self.diffusers_pipeline)
        self.diffusers_pipeline.transformer = transformer

    def load_vae(self, dtype):
        return diffusers.AutoencoderKL.from_pretrained(
            self.model_config['diffusers_path'], subfolder='vae', torch_dtype=dtype or self.model_config['dtype'])

    def __getattr__(self, name):
        return getattr(self.diffusers_pipeline, name)

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return [self.text_encoder, self.text_encoder_2]

    def configure_adapter(self, adapter_config):
        if 'init_from_existing' in adapter_config:
            # For this model, load_adapter_weights() both creates the LoRA and loads its weights.
            return

        return super().configure_adapter(adapter_config)

    def save_adapter(self, save_dir, peft_state_dict):
        adapter_type = self.config['adapter']['type']
        if adapter_type == 'lora':
            self.save_lora_weights(save_dir, transformer_lora_layers=peft_state_dict)
        elif adapter_type == 'lokr':
            # diffusers has no LoKr. ComfyUI reads these names, and merging one needs what adapter_config.json says.
            self.peft_config.save_pretrained(save_dir)
            sd = {'transformer.' + k: v for k, v in peft_state_dict.items()}
            save_file(sd, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')

    def fuse_adapters_into_denoiser(self, adapters):
        # fuse_lora works on the diffusers pipeline, which a teacher's copy of the denoiser is not in yet.
        if self.transformer is not self.diffusers_pipeline.transformer:
            pipeline = shallow_clone(self.diffusers_pipeline)
            pipeline.transformer = self.transformer
            self.diffusers_pipeline = pipeline
        super().fuse_adapters_into_denoiser(adapters)

    def load_and_fuse_adapter(self, path, weight=1.0):
        # [model] merge_adapters (and a [teacher]'s), merged the way [adapter] fuse_adapters is.
        self.load_adapter_weights(path, fuse=True, fuse_weight=weight)
        self.unload_lora_weights()
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    def load_adapter_weights(self, adapter_path, fuse=False, fuse_weight=1.0):
        print(f'Loading adapter weights from path {adapter_path}')
        if adapter_path.endswith('.safetensors'):
            safetensors_file = adapter_path
        else:
            safetensors_files = list(Path(adapter_path).glob('*.safetensors'))
            if len(safetensors_files) == 0:
                raise RuntimeError(f'No safetensors file found in {adapter_path}')
            if len(safetensors_files) > 1:
                raise RuntimeError(f'Multiple safetensors files found in {adapter_path}')
            safetensors_file = safetensors_files[0]
        adapter_state_dict = load_state_dict(safetensors_file)
        is_lokr = any('.lokr_' in k for k in adapter_state_dict)
        if fuse and is_lokr:
            self._fuse_lokr(adapter_state_dict, safetensors_file, fuse_weight)
            return
        if not fuse:
            check_init_matches(self.config['adapter'], adapter_state_dict, safetensors_file)
        continues_lokr = not fuse and (is_lokr or self.config['adapter']['type'] == 'lokr')
        if has_dora_scale(adapter_state_dict) or continues_lokr or getattr(self, 'loop_plan', None) is not None:
            # diffusers' load_lora_weights drops dora_scale and would load a plain LoRA, knows no LoKr, and does not find the
            # Linears of a looped model (into which nothing is merged: merge_adapters is of the original, before it is looped).
            if fuse:
                raise NotImplementedError(f'{safetensors_file} is a DoRA adapter, which cannot be merged into Flux (fuse_adapters or '
                                          'merge_adapters): diffusers drops its magnitude vector')
            adapter_config = {k: v for k, v in self.config['adapter'].items() if k != 'init_from_existing'}
            super().configure_adapter(adapter_config)
            self.load_adapter_state_dict_into(self.transformer, adapter_state_dict, safetensors_file)
            return
        self.diffusers_pipeline.load_lora_weights(adapter_state_dict, adapter_name='default')
        for name, p in self.transformer.named_parameters():
            p.original_name = name

        if fuse:
            self.fuse_lora(lora_scale=fuse_weight)

    def _fuse_lokr(self, state_dict, file, weight):
        folder = Path(file).parent
        if not (folder / 'adapter_config.json').is_file():
            raise RuntimeError(f'{file} is a LoKr adapter with no adapter_config.json beside it, which merging it needs: name the '
                               'folder a run of this repository saved')
        peft_config = peft.PeftConfig.from_pretrained(str(folder))
        # get_peft_model freezes the model it wraps.
        trainable = {p: p.requires_grad for p in self.transformer.parameters()}
        lora_model = peft.get_peft_model(self.transformer, peft_config)
        self.load_adapter_state_dict_into(self.transformer, state_dict, file)
        self._merge_loaded_adapter(lora_model, peft_config, weight)
        for p in self.transformer.parameters():
            p.requires_grad_(trainable[p])

    def save_model(self, save_dir, diffusers_sd):
        diffusers_to_bfl_map = make_diffusers_to_bfl_map()

        # iterate over three safetensors files to reduce memory usage
        flux_sd = {}
        for diffusers_key, tensor in diffusers_sd.items():
            if diffusers_key in diffusers_to_bfl_map:
                index, bfl_key = diffusers_to_bfl_map[diffusers_key]
                if bfl_key not in flux_sd:
                    flux_sd[bfl_key] = []
                flux_sd[bfl_key].append((index, tensor))
            else:
                logger.error(f"Error: Key not found in diffusers_to_bfl_map: {diffusers_key}")
                raise KeyError(f"Key not found in diffusers_to_bfl_map: {diffusers_key}")

        # concat tensors if multiple tensors are mapped to a single key, sort by index
        for key, values in flux_sd.items():
            if len(values) == 1:
                flux_sd[key] = values[0][1]
            else:
                flux_sd[key] = torch.cat([value[1] for value in sorted(values, key=lambda x: x[0])])

        # special case for final_layer.adaLN_modulation.1.weight and final_layer.adaLN_modulation.1.bias
        def swap_scale_shift(weight):
            shift, scale = weight.chunk(2, dim=0)
            new_weight = torch.cat([scale, shift], dim=0)
            return new_weight

        if "final_layer.adaLN_modulation.1.weight" in flux_sd:
            flux_sd["final_layer.adaLN_modulation.1.weight"] = swap_scale_shift(flux_sd["final_layer.adaLN_modulation.1.weight"])
        if "final_layer.adaLN_modulation.1.bias" in flux_sd:
            flux_sd["final_layer.adaLN_modulation.1.bias"] = swap_scale_shift(flux_sd["final_layer.adaLN_modulation.1.bias"])

        save_file(flux_sd, save_dir / 'model.safetensors', metadata={"format": "pt"})

    def get_call_vae_fn(self, vae):
        def fn(*args):
            if len(args) == 1:
                tensor = args[0]
                latents = vae_encode(vae, tensor)
                return {'latents': latents}
            elif len(args) == 2:
                tensor, control_tensor = args
                latents = vae_encode(vae, tensor)
                control_latents = vae_encode(vae, control_tensor)
                return {'latents': latents, 'control_latents': control_latents}
            else:
                raise RuntimeError(f'Unexpected number of args: {len(args)}')
        return fn

    def get_call_text_encoder_fn(self, text_encoder):
        if text_encoder == self.text_encoder:
            def fn(caption, is_video):
                # args are lists
                assert not any(is_video)
                return {'clip_embed': self._get_clip_prompt_embeds(prompt=caption, device=text_encoder.device)}
            return fn
        elif text_encoder == self.text_encoder_2:
            def fn(caption, is_video):
                # args are lists
                assert not any(is_video)
                return {'t5_embed': self._get_t5_prompt_embeds(prompt=caption, device=text_encoder.device)}
            return fn
        else:
            raise RuntimeError(f'Text encoder {text_encoder.__class__} does not have a function to call it')

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        clip_embed = inputs['clip_embed']
        t5_embed = inputs['t5_embed']
        mask = inputs['mask']

        # The following code taken and slightly modified from x-flux (https://github.com/XLabs-AI/x-flux/tree/main)
        bs, c, h, w = latents.shape

        if mask is not None:
            mask = mask.unsqueeze(1).expand((-1, c, -1, -1))  # make mask (bs, c, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = rearrange(mask, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)

        img_ids = self._prepare_latent_image_ids(bs, h // 2, w // 2, latents.device, latents.dtype)
        if img_ids.ndim == 2:
            # This method must return tensors with batch dimension, since we proceed to split along batch dimension for pipelining.
            img_ids = img_ids.unsqueeze(0).repeat((bs, 1, 1))
        txt_ids = torch.zeros(bs, t5_embed.shape[1], 3).to(latents.device, latents.dtype)

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=latents.device))
        else:
            t = dist.sample((bs,)).to(latents.device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)

        x_1 = latents
        x_0 = torch.randn_like(x_1)
        t_expanded = t.view(-1, 1, 1, 1)
        x_t = (1 - t_expanded) * x_1 + t_expanded * x_0
        target = x_0 - x_1
        guidance_vec = torch.full((x_t.shape[0],), float(self.model_config['guidance']), device=x_t.device, dtype=torch.float32)

        if self.is_flex2:
            x_t = F.pad(x_t, (0, 0, 0, 0, 0, 33))
        x_t = rearrange(x_t, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
        target = rearrange(target, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
        img_seq_len = torch.tensor(x_t.shape[1], device=x_t.device).repeat((bs,))

        if 'control_latents' in inputs:
            control_latents = inputs['control_latents'].float()
            assert control_latents.shape == latents.shape
            control_img_ids = self._prepare_latent_image_ids(bs, h // 2, w // 2, control_latents.device, control_latents.dtype)
            # image ids are the same as latent ids with the first dimension set to 1 instead of 0
            control_img_ids[..., 0] = 1
            if control_img_ids.ndim == 2:
                # This method must return tensors with batch dimension, since we proceed to split along batch dimension for pipelining.
                control_img_ids = control_img_ids.unsqueeze(0).repeat((bs, 1, 1))
            img_ids = torch.cat([img_ids, control_img_ids], dim=1)
            control_latents = rearrange(control_latents, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
            x_t = torch.cat([x_t, control_latents], dim=1)

        return (x_t, t5_embed, clip_embed, t, img_ids, txt_ids, guidance_vec, img_seq_len), (target, mask)

    def to_layers(self):
        transformer = self.transformer
        layers = [EmbeddingWrapper(transformer.x_embedder, transformer.time_text_embed, transformer.context_embedder, transformer.pos_embed)]
        for i, block in enumerate(transformer.transformer_blocks):
            layers.append(TransformerWrapper(block, i, self.offloader_double))
        for i, block in enumerate(transformer.single_transformer_blocks):
            layers.append(SingleTransformerWrapper(block, i, self.offloader_single))
        layers.append(OutputWrapper(transformer.norm_out, transformer.proj_out))
        return layers

    def enable_block_swap(self, blocks_to_swap):
        transformer = self.transformer
        double_blocks = transformer.transformer_blocks
        single_blocks = transformer.single_transformer_blocks
        num_double_blocks = len(double_blocks)
        num_single_blocks = len(single_blocks)
        double_blocks_to_swap = blocks_to_swap // 2
        # This swaps more than blocks_to_swap total blocks. A bit odd, but the model does have twice as many
        # single blocks as double. I'm just replicating the behavior of Musubi Tuner.
        single_blocks_to_swap = (blocks_to_swap - double_blocks_to_swap) * 2 + 1

        assert double_blocks_to_swap <= num_double_blocks - 2 and single_blocks_to_swap <= num_single_blocks - 2, (
            f'Cannot swap more than {num_double_blocks - 2} double blocks and {num_single_blocks - 2} single blocks. '
            f'Requested {double_blocks_to_swap} double blocks and {single_blocks_to_swap} single blocks.'
        )

        self.offloader_double = ModelOffloader(
            'DoubleBlock', double_blocks, num_double_blocks, double_blocks_to_swap, True, torch.device('cuda'))
        self.offloader_single = ModelOffloader(
            'SingleBlock', single_blocks, num_single_blocks, single_blocks_to_swap, True, torch.device('cuda'))
        transformer.transformer_blocks = None
        transformer.single_transformer_blocks = None
        transformer.to('cuda')
        transformer.transformer_blocks = double_blocks
        transformer.single_transformer_blocks = single_blocks
        self.prepare_block_swap_training()
        print(
            f'Block swap enabled. Swapping {blocks_to_swap} blocks, double blocks: {double_blocks_to_swap}, single blocks: {single_blocks_to_swap}.'
        )

    def prepare_block_swap_training(self):
        self.offloader_double.enable_block_swap()
        self.offloader_double.set_forward_only(False)
        self.offloader_double.prepare_block_devices_before_forward()
        self.offloader_single.enable_block_swap()
        self.offloader_single.set_forward_only(False)
        self.offloader_single.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader_double.disable_block_swap()
            self.offloader_single.disable_block_swap()
        self.offloader_double.set_forward_only(True)
        self.offloader_double.prepare_block_devices_before_forward()
        self.offloader_single.set_forward_only(True)
        self.offloader_single.prepare_block_devices_before_forward()


class EmbeddingWrapper(nn.Module):
    def __init__(self, x_embedder, time_text_embed, context_embedder, pos_embed):
        super().__init__()
        self.x_embedder = x_embedder
        self.time_text_embed = time_text_embed
        self.context_embedder = context_embedder
        self.pos_embed = pos_embed

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        # Don't know why I have to do this. I had to do it in qlora-pipe also.
        # Without it, you get RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        hidden_states, encoder_hidden_states, pooled_projections, timestep, img_ids, txt_ids, guidance, img_seq_len = inputs
        hidden_states = self.x_embedder(hidden_states)
        timestep = timestep.to(hidden_states.dtype) * 1000
        guidance = guidance.to(hidden_states.dtype) * 1000
        # handle dev vs schnell
        if self.time_text_embed.__class__.__name__ == 'CombinedTimestepGuidanceTextProjEmbeddings':
            temb = self.time_text_embed(timestep, guidance, pooled_projections)
        else:
            temb = self.time_text_embed(timestep, pooled_projections)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        ids = torch.cat((txt_ids, img_ids), dim=0)
        freqs_cos, freqs_sin = self.pos_embed(ids)
        return make_contiguous(hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len)


class TransformerWrapper(nn.Module):
    def __init__(self, block, block_idx, offloader):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len = inputs

        self.offloader.wait_for_block(self.block_idx)
        encoder_hidden_states, hidden_states = self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=(freqs_cos, freqs_sin),
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len)


class SingleTransformerWrapper(nn.Module):
    def __init__(self, block, block_idx, offloader):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len = inputs

        self.offloader.wait_for_block(self.block_idx)
        encoder_hidden_states, hidden_states = self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=(freqs_cos, freqs_sin),
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len)


class OutputWrapper(nn.Module):
    def __init__(self, norm_out, proj_out):
        super().__init__()
        self.norm_out = norm_out
        self.proj_out = proj_out

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len = inputs
        img_seq_len = numbers(img_seq_len)[0]
        hidden_states = hidden_states[:, :img_seq_len, ...]
        hidden_states = self.norm_out(hidden_states, temb)
        return self.proj_out(hidden_states)
