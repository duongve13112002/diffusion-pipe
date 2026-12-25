import os
import re
import sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, make_contiguous, pad_text_rows, PreprocessMediaFile
from utils.common import AUTOCAST_DTYPE, get_lin_function, is_main_process, time_shift, numbers, sizes_tensor
from utils.offloading import ModelOffloader
import comfy.ldm.common_dit
from comfy.ldm.flux.layers import timestep_embedding


# The official repo's templates (Tencent-Hunyuan/HunyuanVideo-1.5,
# hyvideo/models/text_encoders/__init__.py). Their system prompts are written with backslash line
# continuations inside the string, so the items are separated by the source's indentation (9
# spaces) where ComfyUI has newlines. Official training uses the image template for images.
OFFICIAL_VIDEO_SYSTEM_PROMPT = (
    'You are a helpful assistant. Describe the video by detailing the following aspects: '
    '        1. The main content and theme of the video. '
    '        2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. '
    '        3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. '
    '        4. background environment, light, style and atmosphere. '
    '        5. camera angles, movements, and transitions used in the video.'
)
OFFICIAL_IMAGE_SYSTEM_PROMPT = (
    'You are a helpful assistant. Describe the image by detailing the following aspects: '
    '        1. The main content and theme of the image. '
    '        2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. '
    '        3. The background environment, light, style and atmosphere.'
)
OFFICIAL_VIDEO_TEMPLATE = '<|im_start|>system\n' + OFFICIAL_VIDEO_SYSTEM_PROMPT + '<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n'
OFFICIAL_IMAGE_TEMPLATE = '<|im_start|>system\n' + OFFICIAL_IMAGE_SYSTEM_PROMPT + '<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n'


def official_glyph_texts(prompt):
    """The quoted text the official pipeline renders with byT5 (_extract_glyph_texts): "..." and
    “...” spans in order of appearance, de-duplicated. ComfyUI also takes ‘...’ spans, groups
    them by quote type and keeps repeats."""
    texts = [a or b for a, b in re.findall(r'\"(.*?)\"|“(.*?)”', prompt)]
    return list(dict.fromkeys(texts)) if len(texts) > 1 else texts


class HunyuanVideo15Pipeline(ComfyPipeline):
    name = 'hunyuan_video_1.5'
    padded_captions = (((2, 3), 1), ((4, 5), 0))
    turbo_head = ('final_layer.linear', 'final_layer.adaLN_modulation.1')
    turbo_head_pixels = 1
    preview_defaults = {'cfg': 6.0, 'shift': 7.0}
    official_max_text_tokens = 1108
    framerate = 24
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['DoubleStreamBlock']
    keep_in_high_precision = ['img_in', 'time_in', 'txt_in', 'byt5_in', 'final_layer', 'vision_in', 'cond_type_embedding']

    def __init__(self, config, *args, **kwargs):
        prompt_template = config['model'].get('prompt_template', 'comfyui')
        if prompt_template not in ('comfyui', 'official'):
            raise ValueError(f"[model] prompt_template must be 'comfyui' or 'official', got {prompt_template!r}")
        super().__init__(config, *args, **kwargs)
        self.refuse_unsupported_checkpoint()
        if self.official_prompt_template() and config['model'].get('cache_text_embeddings', True) and is_main_process():
            print("With prompt_template = 'official', a text embedding cache of a directory with both images and videos holds wrong "
                  'embeddings if it was made before 2026-12-25 with caching_batch_size > 1: build that one again once with --regenerate_cache.')
        self.latent_format = comfy.latent_formats.HunyuanVideo15()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), debug=False)

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(self.config, support_video=True, framerate=self.framerate)

    def unsupported_checkpoint(self, shapes, metadata):
        # The keys comfy.model_detection reads guidance_embed and meanflow from.
        if 'guidance_in.in_layer.weight' in shapes:
            return 'Training guidance distilled model is not supported.'
        if any(name.startswith('time_r_in.') for name in shapes):
            return 'Training a MeanFlow (time_r_in) model is not supported.'
        return None

    def text_encoder_cache_key(self, i):
        # Empty for ComfyUI's template, so existing caches stay valid.
        return 'official-prompt-template' if self.official_prompt_template() else ''

    def text_encoder_requires_identity(self, i):
        # Every cache built before the option existed holds ComfyUI's template.
        return self.official_prompt_template()

    def official_prompt_template(self):
        return self.model_config.get('prompt_template', 'comfyui') == 'official'

    def get_call_text_encoder_fn(self, text_encoder):
        te_idx = None
        for i, te in enumerate(self.text_encoders):
            if text_encoder == te:
                te_idx = i
                break
        if te_idx is None:
            raise RuntimeError('Unknown text encoder')

        official = self.official_prompt_template()

        def tokenize(text, video):
            if not official:
                return text_encoder.tokenize(text)
            template = OFFICIAL_VIDEO_TEMPLATE if video else OFFICIAL_IMAGE_TEMPLATE
            tokens = text_encoder.tokenize(text, llama_template=template)
            tokens.pop('byt5', None)
            glyphs = official_glyph_texts(text)
            if glyphs:
                byt5 = text_encoder.tokenizer.byt5.tokenize_with_weights(''.join(f'Text "{t}". ' for t in glyphs))
                # The official tokenizer truncates at 256 tokens, the end token included.
                if len(byt5[0]) > 256:
                    byt5[0] = byt5[0][:255] + byt5[0][-1:]
                tokens['byt5'] = byt5
            return tokens

        def fn(captions: list[str], is_video: list[bool]):
            tokenizer = getattr(text_encoder.tokenizer, text_encoder.tokenizer.clip)
            byt5_tokenizer = getattr(text_encoder.tokenizer, 'byt5')
            original_min_length = tokenizer.min_length, byt5_tokenizer.min_length
            # The official templates of the two kinds have different lengths and ComfyUI cuts the template off by the
            # first row's: one forward for each kind.
            kinds = [[i for i, video in enumerate(is_video) if bool(video) == kind] for kind in (True, False)]
            kinds = [rows for rows in kinds if rows]
            try:
                if not official or len(kinds) == 1:
                    return encode(captions, is_video, tokenizer, byt5_tokenizer)
                outputs = [encode([captions[i] for i in rows], [is_video[i] for i in rows], tokenizer, byt5_tokenizer)
                           for rows in kinds]
                return in_caption_order(outputs, kinds)
            finally:
                # Left at this batch's longest, the next batch would count this one's padding as
                # its captions' length: byT5 padding rows would be unmasked.
                tokenizer.min_length, byt5_tokenizer.min_length = original_min_length

        def in_caption_order(outputs, kinds):
            result = {}
            for key in outputs[0]:
                longest = max(output[key].shape[1] for output in outputs)
                rows = {}
                for output, indices in zip(outputs, kinds):
                    for i, row in zip(indices, output[key]):
                        rows[i] = F.pad(row, (0, 0) * (row.ndim - 1) + (0, longest - row.shape[0]))
                result[key] = torch.stack([rows[i] for i in range(len(rows))])
            return result

        def encode(captions, is_video, tokenizer, byt5_tokenizer):
            bs = len(captions)
            max_length = defaultdict(int)
            byt5_lengths = []
            for text, video in zip(captions, is_video):
                tokens = tokenize(text, video)
                # tokens looks like {'qwen3_4b': [[(0, 1.0), (1, 1.0), (2, 1.0)]]}
                for k, v in tokens.items():
                    max_length[k] = max(max_length[k], len(v[0]))
                if 'byt5' in tokens:
                    byt5_lengths.append(len(tokens['byt5'][0]))
                else:
                    byt5_lengths.append(0)
            self.warn_long_captions([max_length[text_encoder.tokenizer.clip]])

            # Pad to max length in the batch. We need to do this ourselves or the ComfyUI backend code will fail (it concats tensors assumed to be the same length).
            tokenizer.min_length = max_length[text_encoder.tokenizer.clip]
            byt5_tokenizer.min_length = max_length['byt5']
            tokens_dict = defaultdict(list)
            for text, video in zip(captions, is_video):
                tokens = tokenize(text, video)
                for k, v in tokens.items():
                    tokens_dict[k].extend(v)

            o = text_encoder.encode_from_tokens_scheduled(tokens_dict)

            text_embeds = o[0][0]
            extra = o[0][1]
            if 'attention_mask' in extra:
                attention_mask = extra['attention_mask'].to(torch.bool)
            else:
                # ComfyUI code removes attention_mask if it's all 1s
                attention_mask = torch.ones((bs, text_embeds.shape[1]), dtype=torch.bool, device=text_embeds.device)

            if 'conditioning_byt5small' in extra:
                raw_byt5_embeds = extra['conditioning_byt5small']
                byt5_embeds = torch.zeros((bs, raw_byt5_embeds.shape[1], 1472), dtype=raw_byt5_embeds.dtype,
                                           device=text_embeds.device)
            else:
                byt5_embeds = torch.zeros((bs, 0, 1472), dtype=text_embeds.dtype, device=text_embeds.device)
                assert sum(byt5_lengths) == 0

            byt5_attention_mask = torch.zeros((bs, max(byt5_lengths)), dtype=torch.bool, device=text_embeds.device)
            idx = 0
            for i, length in enumerate(byt5_lengths):
                if length > 0:
                    byt5_embeds[i, :length, :] = raw_byt5_embeds[idx, :length, :]
                    byt5_attention_mask[i, :length] = True
                    idx += 1

            return {
                'text_embeds': text_embeds,
                'attention_mask': attention_mask,
                'byt5_embeds': byt5_embeds,
                'byt5_attention_mask': byt5_attention_mask,
            }

        return fn

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        for i, block in enumerate(diffusion_model.double_blocks):
            layers.append(TransformerLayer(block, i, self.offloader))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        text_embeds = inputs['text_embeds']
        attention_mask = inputs['attention_mask']
        byt5_embeds = inputs['byt5_embeds']
        byt5_attention_mask = inputs['byt5_attention_mask']
        mask = inputs['mask']

        text_embeds, attention_mask = pad_text_rows(text_embeds, attention_mask)
        assert text_embeds.shape[:2] == attention_mask.shape[:2]

        byt5_embeds, byt5_attention_mask = pad_text_rows(byt5_embeds, byt5_attention_mask, least=0)
        assert byt5_embeds.shape[:2] == byt5_attention_mask.shape[:2]

        bs, c, f, h, w = latents.shape
        dtype = latents.dtype
        device = latents.device

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)  # make mask same number of dims as target

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=device))
        else:
            t = dist.sample((bs,)).to(device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        cond_latents_concat = torch.zeros(bs, c, f, h, w, dtype=dtype, device=device)
        mask_concat = torch.zeros(bs, 1, f, h, w, dtype=dtype, device=device)
        latent_model_input = torch.cat([noisy_latents, cond_latents_concat, mask_concat], dim=1)

        return (latent_model_input, t*1000, text_embeds, attention_mask, byt5_embeds, byt5_attention_mask), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.double_blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'))
        diffusion_model.double_blocks = None
        diffusion_model.to('cuda')
        diffusion_model.double_blocks = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        if model.params.guidance_embed:
            raise NotImplementedError('Training guidance distilled model is not supported.')
        if model.time_r_in is not None:
            # ComfyUI adds an embedding of the next sigma of the sampler's schedule (MeanFlow).
            raise NotImplementedError('Training a MeanFlow (time_r_in) model is not supported.')
        assert model.vector_in is None
        self.img_in = model.img_in
        self.time_in = model.time_in
        self.txt_in = model.txt_in
        self.cond_type_embedding = model.cond_type_embedding
        self.byt5_in = model.byt5_in
        self.vision_in = model.vision_in  # not used?
        self.pe_embedder = model.pe_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    def refine_text(self, x, timesteps, mask):
        """ComfyUI's TokenRefiner for a padded batch. ComfyUI never pads a prompt, so its refiner
        pools over every token and turns a bool mask into m | m.T, which lets the real tokens attend
        to the padding. As for the caption alone (and as in Tencent's HunyuanVideo-1.5): pool over
        the real tokens, and let no token attend to the padding."""
        txt_in = self.txt_in
        t = txt_in.t_embedder(timestep_embedding(timesteps, 256, time_factor=1.0).to(x.dtype))
        m = mask.unsqueeze(-1).to(x.dtype)
        c = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        c = t + txt_in.c_embedder(c.to(x.dtype))
        x = txt_in.input_embedder(x)
        key_mask = mask[:, None, None, :]
        for block in txt_in.individual_token_refiner.blocks:
            x = block(x, c, key_mask)
        return x

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        x, timesteps, context, attention_mask, context_byt5, attention_mask_byt5 = inputs

        bs = x.shape[0]
        if len(self.patch_size) == 3:
            img_ids = self.img_ids(x)
            txt_ids = torch.zeros((bs, context.shape[1], 3), device=x.device, dtype=x.dtype)
        else:
            img_ids = self.img_ids_2d(x)
            txt_ids = torch.zeros((bs, context.shape[1], 2), device=x.device, dtype=x.dtype)

        img = x
        txt = context
        txt_mask = attention_mask
        txt_byt5 = context_byt5
        txt_byt5_mask = attention_mask_byt5

        initial_shape = sizes_tensor(list(img.shape), img.device)
        img = self.img_in(img)
        vec = self.time_in(timestep_embedding(timesteps, 256, time_factor=1.0).to(img.dtype))

        assert txt_mask.dtype == torch.bool
        assert txt_byt5_mask.dtype == torch.bool

        txt = self.refine_text(txt, timesteps, txt_mask)

        if self.cond_type_embedding is not None:
            self.cond_type_embedding.to(txt.device)
            cond_emb = self.cond_type_embedding(torch.zeros_like(txt[:, :, 0], device=txt.device, dtype=torch.long))
            txt = txt + cond_emb.to(txt.dtype)

        if self.byt5_in is not None and txt_byt5 is not None:
            txt_byt5 = self.byt5_in(txt_byt5)
            if self.cond_type_embedding is not None:
                cond_emb = self.cond_type_embedding(torch.ones_like(txt_byt5[:, :, 0], device=txt_byt5.device, dtype=torch.long))
                txt_byt5 = txt_byt5 + cond_emb.to(txt_byt5.dtype)
                txt = torch.cat((txt_byt5, txt), dim=1) # byt5 first for HunyuanVideo1.5
                txt_mask = torch.cat((txt_byt5_mask, txt_mask), dim=1)
            else:
                txt = torch.cat((txt, txt_byt5), dim=1)
                txt_mask = torch.cat((txt_mask, txt_byt5_mask), dim=1)
            txt_byt5_ids = torch.zeros((txt_ids.shape[0], txt_byt5.shape[1], txt_ids.shape[-1]), device=txt_ids.device, dtype=txt_ids.dtype)
            txt_ids = torch.cat((txt_ids, txt_byt5_ids), dim=1)

        # ComfyUI's DoubleStreamBlock attends over (text, image), text first.
        ids = torch.cat((txt_ids, img_ids), dim=1)
        pe = self.pe_embedder(ids)
        pe.requires_grad_(True)

        attn_mask_len = txt.shape[1] + img.shape[1]
        attn_mask = torch.ones((bs, 1, 1, attn_mask_len), dtype=torch.bool, device=img.device)
        attn_mask[:, 0, 0, :txt.shape[1]] = txt_mask

        return make_contiguous(img, txt, vec, pe, attn_mask, initial_shape)


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        img, txt, vec, pe, attn_mask, initial_shape = inputs

        self.offloader.wait_for_block(self.block_idx)
        img, txt = self.layer(img=img, txt=txt, vec=vec, pe=pe, attn_mask=attn_mask, modulation_dims_img=None, modulation_dims_txt=None)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(img, txt, vec, pe, attn_mask, initial_shape)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        img, txt, vec, pe, attn_mask, initial_shape = inputs
        initial_shape = numbers(initial_shape)
        img = self.final_layer(img, vec, modulation_dims=None)  # (N, T, patch_size ** 2 * out_channels)

        shape = initial_shape[-len(self.patch_size):]
        for i in range(len(shape)):
            shape[i] = shape[i] // self.patch_size[i]
        img = img.reshape([img.shape[0]] + shape + [self.out_channels] + self.patch_size)
        if img.ndim == 8:
            img = img.permute(0, 4, 1, 5, 2, 6, 3, 7)
            img = img.reshape(initial_shape[0], self.out_channels, initial_shape[2], initial_shape[3], initial_shape[4])
        else:
            img = img.permute(0, 3, 1, 4, 2, 5)
            img = img.reshape(initial_shape[0], self.out_channels, initial_shape[2], initial_shape[3])
        return img
