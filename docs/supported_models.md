# Summary

Dataset caching is shared across models: default `reuse_metadata_cache = true` uses frozen
source snapshots and configuration profiles, including when `--trust_cache` is supplied.
On-the-fly text encoding remains per-step; source caption edits require regeneration.
See [source snapshots and cache profiles](caption-processing.md#source-snapshots-and-cache-profiles).

Every model that trains through `train.py` can also be made into a few-step model with `[turbo]` ([turbo.md](turbo.md)) and be trained on
its own images with `[rl]` ([rl.md](rl.md)).
With `[loop]` ([loop.md](loop.md)) every model but SDXL can be distilled into one with fewer parameters, some of whose blocks run several times.
To take the distillation out of a distilled model (schnell, a Turbo, guidance-distilled ones), or to train LoRAs on one without breaking it: [dedistill.md](dedistill.md).

| Model          | LoRA | Full Fine Tune | fp8/quantization |
|----------------|------|----------------|------------------|
|SDXL            |✅    |✅              |❌                |
|Flux            |✅    |✅              |✅                |
|LTX-Video       |✅    |❌              |❌                |
|HunyuanVideo    |✅    |❌              |✅                |
|Cosmos          |✅    |❌              |❌                |
|Lumina Image 2.0|✅    |✅              |❌                |
|Wan2.1          |✅    |✅              |✅                |
|Chroma          |✅    |✅              |✅                |
|HiDream         |✅    |❌              |✅                |
|SD3             |✅    |❌              |✅                |
|Cosmos-Predict2 |✅    |✅              |✅                |
|OmniGen2        |✅    |❌              |❌                |
|Flux Kontext    |✅    |✅              |✅                |
|Wan2.2          |✅    |✅              |✅                |
|Qwen-Image      |✅    |✅              |✅                |
|Qwen-Image-Edit |✅    |✅              |✅                |
|HunyuanImage-2.1|✅    |✅              |✅                |
|AuraFlow        |✅    |❌              |✅                |
|Z-Image         |✅    |✅              |✅                |
|HunyuanVideo-1.5|✅    |✅              |✅                |
|Flux 2          |✅    |✅              |✅                |
|Anima           |✅    |✅              |✅                |
|Anima Refiner   |✅    |✅              |✅                |
|LTX 2.3         |✅    |❌              |✅                |
|Ideogram4       |✅    |✅              |✅                |
|Ideogram 4.6    |✅    |✅              |✅                |
|Krea 2          |✅    |✅              |✅                |
|MiniMax H3      |✅    |✅              |✅                |
|MiniMax-H3-Image|✅    |✅              |✅                |
|P-H3-Image      |✅    |✅              |✅                |
|Qwen-Image-2.1  |✅    |✅              |✅                |
|Iris-3B         |✅    |✅              |❌                |
|MOSS-Image      |✅    |✅              |✅                |
|MiniMax-H3-Image|✅    |✅              |✅                |
|Beers           |✅    |✅              |✅                |

The models loaded from ComfyUI files (Z-Image, HunyuanVideo-1.5, Flux 2, Ernie-Image, LTX 2.3,
Ideogram4, Ideogram 4.6, Krea 2, MiniMax H3, MiniMax-H3-Image, P-H3-Image, Qwen-Image-2.1, MOSS-Image) encode captions as ComfyUI encodes a
prompt, so a LoRA trains on the embeddings it is sampled with in ComfyUI. Several official
pipelines cut long prompts (Z-Image and Flux 2 at 512 tokens, Krea 2 at 507, LTX 2.3 at 1024,
HunyuanVideo-1.5 at 1000, Ernie-Image and Ideogram4 at 2048) where ComfyUI keeps them whole.
Training keeps them whole too, and prints a warning the first time a caption is longer.


## SDXL
```
[model]
type = 'sdxl'
checkpoint_path = '/data2/imagegen_models/sdxl/sd_xl_base_1.0_0.9vae.safetensors'
dtype = 'bfloat16'
# You can train v-prediction models (e.g. NoobAI vpred) by setting this option.
#v_pred = true
# Min SNR is supported. Same meaning as sd-scripts
#min_snr_gamma = 5
# Debiased estimation loss is supported. Same meaning as sd-scripts.
#debiased_estimation_loss = true
# You can set separate learning rates for unet and text encoders. If one of these isn't set, the optimizer learning rate will apply.
unet_lr = 4e-5
text_encoder_1_lr = 2e-5
text_encoder_2_lr = 2e-5
```
Unlike other models, for SDXL the text embeddings are not cached, and the text encoders are trained.

SDXL can be full fine tuned. Just remove the [adapter] table in the config file. You will need 48GB VRAM. 2x24GB GPUs works with pipeline_stages=2.

SDXL LoRAs are saved in Kohya sd-scripts format. SDXL full fine tune models are saved in the original SDXL checkpoint format.

## Flux
```
[model]
type = 'flux'
# Path to Huggingface Diffusers directory for Flux
diffusers_path = '/data2/imagegen_models/FLUX.1-dev'
# You can override the transformer from a BFL format checkpoint.
#transformer_path = '/data2/imagegen_models/flux-dev-single-files/consolidated_s6700-schnell.safetensors'
dtype = 'bfloat16'
# Flux supports fp8 for the transformer when training LoRA.
transformer_dtype = 'float8'
# Resolution-dependent timestep shift towards more noise. Same meaning as sd-scripts.
flux_shift = true
# For FLEX.1-alpha, you can bypass the guidance embedding which is the recommended way to train that model.
#bypass_guidance_embedding = true
```
For Flux, you can override the transformer weights by setting transformer_path to an original Black Forest Labs (BFL) format checkpoint. For example, the above config loads the model from Diffusers format FLUX.1-dev, but the transformer_path, if uncommented, loads the transformer from Flux Dev De-distill.

Flux LoRAs are saved in Diffusers format. LoKr (`type = 'lokr'`) works too, for training, continuing, merging and in ComfyUI.

FLUX.1-dev and schnell are distilled models. To take that out of them, see [dedistill.md](dedistill.md).

## LTX-Video
```
[model]
type = 'ltx-video'
diffusers_path = '/data2/imagegen_models/LTX-Video'
# Point this to one of the single checkpoint files to load the transformer and VAE from it.
single_file_path = '/data2/imagegen_models/LTX-Video/ltx-video-2b-v0.9.1.safetensors'
dtype = 'bfloat16'
# Can load the transformer in fp8.
#transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
# Probability to use the first video frame as conditioning (i.e. i2v training).
#first_frame_conditioning_p = 1.0
```
You can train the more recent LTX-Video versions by using single_file_path. Note that you will still need to set diffusers_path to the original model folder (it gets the text encoder from here). Only t2i and t2v training is supported.

LTX-Video LoRAs are saved in ComfyUI format.

## HunyuanVideo
```
[model]
type = 'hunyuan-video'
# Can load Hunyuan Video entirely from the ckpt path set up for the official inference scripts.
#ckpt_path = '/home/anon/HunyuanVideo/ckpts'
# Or you can load it by pointing to all the ComfyUI files.
transformer_path = '/data2/imagegen_models/hunyuan_video_comfyui/hunyuan_video_720_cfgdistill_fp8_e4m3fn.safetensors'
vae_path = '/data2/imagegen_models/hunyuan_video_comfyui/hunyuan_video_vae_bf16.safetensors'
llm_path = '/data2/imagegen_models/hunyuan_video_comfyui/llava-llama-3-8b-text-encoder-tokenizer'
clip_path = '/data2/imagegen_models/hunyuan_video_comfyui/clip-vit-large-patch14'
# Base dtype used for all models.
dtype = 'bfloat16'
# Hunyuan Video supports fp8 for the transformer when training LoRA.
transformer_dtype = 'float8'
# How to sample timesteps to train on. Can be logit_normal or uniform.
timestep_sample_method = 'logit_normal'
```
HunyuanVideo LoRAs are saved in a Diffusers-style format. The keys are named according to the original model, and prefixed with "transformer.". This format will directly work with ComfyUI.

## Cosmos
```
[model]
type = 'cosmos'
# Point these paths at the ComfyUI files.
transformer_path = '/data2/imagegen_models/cosmos/cosmos-1.0-diffusion-7b-text2world.pt'
vae_path = '/data2/imagegen_models/cosmos/cosmos_cv8x8x8_1.0.safetensors'
text_encoder_path = '/data2/imagegen_models/cosmos/oldt5_xxl_fp16.safetensors'
dtype = 'bfloat16'
```
Tentative support is added for Cosmos (text2world diffusion variants). Compared to HunyuanVideo, Cosmos is not good for fine-tuning on commodity hardware.

1. Cosmos supports a fixed, limited set of resolutions and frame lengths. Because of this, the 7b model is actually slower to train than HunyuanVideo (12b parameters), because you can't get away with training on lower-resolution images like you can with Hunyuan. And video training is nearly impossible unless you have enormous amounts of VRAM, because for videos you must use the full 121 frame length.
2. Cosmos seems much worse at generalizing from image-only training to video.
3. The Cosmos base model is much more limited in the types of content that it knows, which makes fine tuning for most concepts more difficult.

I will likely not be actively supporting Cosmos going forward. All the pieces are there, and if you really want to try training it you can. But don't expect me to spend time trying to fix things if something doesn't work right.

Cosmos LoRAs are saved in ComfyUI format.

## Lumina Image 2.0
```
[model]
type = 'lumina_2'
# Point these paths at the ComfyUI files.
transformer_path = '/data2/imagegen_models/lumina-2-single-files/lumina_2_model_bf16.safetensors'
llm_path = '/data2/imagegen_models/lumina-2-single-files/gemma_2_2b_fp16.safetensors'
vae_path = '/data2/imagegen_models/lumina-2-single-files/flux_vae.safetensors'
dtype = 'bfloat16'
lumina_shift = true
```
See the [Lumina 2 example dataset config](../examples/recommended_lumina_dataset_config.toml) which shows how to add a caption prefix and contains the recommended resolution settings.

In addition to LoRA, Lumina 2 supports full fine tuning. It can be fine tuned at 1024x1024 resolution on a single 24GB GPU. For FFT, delete or comment out the [adapter] block in the config. If doing FFT with 24GB VRAM, you will need to use an alternative optimizer to lower VRAM use:
```
[optimizer]
type = 'adamw8bitkahan'
lr = 5e-6
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-8
gradient_release = true
```

This uses a custom AdamW8bit optimizer with Kahan summation (required for proper bf16 training), and it enables an experimental gradient release for more VRAM saving. If you are training only at 512 resolution, you can remove the gradient release part. If you have a >24GB GPU, or multiple GPUs and use pipeline parallelism, you can perhaps just use the normal adamw_optimi optimizer type.

Lumina 2 LoRAs are saved in ComfyUI format.

## Wan2.1
```
[model]
type = 'wan'
ckpt_path = '/data2/imagegen_models/Wan2.1-T2V-1.3B'
dtype = 'bfloat16'
# You can use fp8 for the transformer when training LoRA.
#transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```

Both t2v and i2v Wan2.1 variants are supported. Set ckpt_path to the original model checkpoint directory, e.g. [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

(Optional) You may skip downloading the transformer and UMT5 text encoder from the original checkpoint, and instead pass in paths to the ComfyUI safetensors files instead.

Download checkpoint but skip the transformer and UMT5:
```
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir Wan2.1-T2V-1.3B --exclude "diffusion_pytorch_model*" "models_t5*"
```

Then use this config:
```
[model]
type = 'wan'
ckpt_path = '/data2/imagegen_models/Wan2.1-T2V-1.3B'
transformer_path = '/data2/imagegen_models/wan_comfyui/wan2.1_t2v_1.3B_bf16.safetensors'
llm_path = '/data2/imagegen_models/wan_comfyui/wrapper/umt5-xxl-enc-bf16.safetensors'
dtype = 'bfloat16'
# You can use fp8 for the transformer when training LoRA.
#transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
You still need ckpt_path, it's just that it can be missing the transformer files and/or UMT5. The transformer/UMT5 can be loaded from the native ComfyUI repackaged file, or the file for Kijai's wrapper extension. Additionally, you can mix and match components, for example, using the transformer from the ComfyUI repackaged repository alongside the UMT5 safetensors from Kijai's wrapper repository for training or other combinations.

For i2v training, you **MUST** train on a dataset of only videos. The training script will crash with an error otherwise. The first frame of each video clip is used as the image conditioning, and the model is trained to predict the rest of the video. Please pay attention to the video_clip_mode setting. It defaults to 'single_beginning' if unset, which is reasonable for i2v training, but if you set it to something else during t2v training it may not be what you want for i2v. Only the 14B model has an i2v variant, and it requires training on videos, so VRAM requirements are high. Use block swapping as needed if you don't have enough VRAM.

Wan2.1 LoRAs are saved in ComfyUI format.

## Chroma
```
[model]
type = 'chroma'
diffusers_path = '/data2/imagegen_models/FLUX.1-dev'
transformer_path = '/data2/imagegen_models/chroma/chroma-unlocked-v10.safetensors'
dtype = 'bfloat16'
# You can optionally load the transformer in fp8 when training LoRAs.
transformer_dtype = 'float8'
flux_shift = true
```
Chroma is a model that is architecturally modifed and finetuned from Flux Schnell. The modifications are significant enough that it has its own model type. Set transformer_path to the Chroma single model file, and set diffusers_path to either Flux Dev or Schnell Diffusers folder (the Diffusers model is needed for loading the VAE and text encoder).

Chroma LoRAs are saved in ComfyUI format.

## HiDream
```
[model]
type = 'hidream'
diffusers_path = '/data/imagegen_models/HiDream-I1-Full'
llama3_path = '/data2/models/Meta-Llama-3.1-8B-Instruct'
llama3_4bit = true
dtype = 'bfloat16'
transformer_dtype = 'float8'
# Can use nf4 quantization for even more VRAM saving.
#transformer_dtype = 'nf4'
max_llama3_sequence_length = 128
# Can use a resolution-dependent timestep shift, like Flux. Unsure if results are better.
#flux_shift = true
```

Only the Full version is tested. Dev and Fast likely will not work properly due to being distilled, and because you can't set the guidance value.

**HiDream doesn't perform well at resolutions under 1024**. The model uses the same training objective and VAE as Flux, so the loss values are directly comparable between the two. When I compare with Flux, there is moderate degradation in the loss value at 768 resolution. There is severe degradation in the loss value at 512 resolution, and inference at 512 produces completely fried images.

The official inference code uses a max sequence length of 128 for all text encoders. You can change the sequence length of llama3 (which carries almost all the weight) by changing max_llama3_sequence_length. A value of 256 causes a slight increase in stabilized validation loss of the model before any training happens, so there is some quality degradation. If you have many captions longer than 128 tokens, it may be worth increasing this value, but this is untested. I would not increase it beyond 256.

Due to how the Llama3 text embeddings are computed, the Llama3 text encoder must be kept loaded and its embeddings computed during training, rather than being pre-cached. Otherwise the cache would use an enormous amount of space on disk. This increases memory use, but you can have Llama3 in 4bit with essentially 0 measurable effect on validation loss.

Without block swapping, you will need 48GB VRAM, or 2x24GB with pipeline parallelism. With enough block swapping you can train on a single 24GB GPU. Using nf4 quantization also allows training with 24GB, but there may be some quality decrease.

HiDream LoRAs are saved in ComfyUI format.

## Stable Diffusion 3
```
[model]
type = 'sd3'
diffusers_path = '/data2/imagegen_models/stable-diffusion-3.5-medium'
dtype = 'bfloat16'
#transformer_dtype = 'float8'
#flux_shift = true
```

Stable Diffusion 3 LoRA training is supported. You need the full Diffusers folder for the model. Tested on SD3.5 Medium and Large.

SD3 LoRAs are saved in Diffusers format. This format works in ComfyUI.

## Cosmos-Predict2
```
[model]
type = 'cosmos_predict2'
transformer_path = '/data2/imagegen_models/Cosmos-Predict2-2B-Text2Image/model.pt'
vae_path = '/data2/imagegen_models/comfyui-models/wan_2.1_vae.safetensors'
t5_path = '/data2/imagegen_models/comfyui-models/oldt5_xxl_fp16.safetensors'
dtype = 'bfloat16'
#transformer_dtype = 'float8_e5m2'
```

Cosmos-Predict2 supports LoRA and full fine tuning. Currently only for the t2i model variants.

Set transformer_path to the original model checkpoint, vae_path to the ComfyUI Wan VAE, and t5_path to the ComfyUI [old T5 model file](https://huggingface.co/comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI/blob/main/text_encoders/oldt5_xxl_fp16.safetensors). Please note this is the OLDER version of T5, not the one that is more commonly used with other models.

This model appears more sensitive to fp8 / quantization than most models. float8_e4m3fn WILL NOT work well. If you are using fp8 transformer, use float8_e5m2 as in the config above. Probably avoid using fp8 on the 2B model if you can. float8_e5m2 on the 14B transformer seems fine, and is required for training on a 24GB GPU.

float8_e5m2 is also the only fp8 datatype that works for inference (as of this writing). But beware, in ComfyUI, **LoRAs don't work well when applied on a float8_e5m2 model**. The generated images are very noisy. I guess the stochastic rounding when merging the LoRA weights with this datatype just introduces too much noise. This issue doesn't affect training because the LoRA weights are separate and not merged during training. TLDR: you can use ```transformer_dtype = 'float8_e5m2'``` for training LoRAs for the 14B, but don't use fp8 on this model when applying LoRAs in ComfyUI. UPDATE: LoRAs will work fine for inference using GGUF model weights, because in that case the LoRAs aren't merged into the quantized weights.

Cosmos-Predict2 LoRAs are saved in ComfyUI format.

## OmniGen2
```
[model]
type = 'omnigen2'
diffusers_path = '/data2/imagegen_models/OmniGen2'
dtype = 'bfloat16'
#flux_shift = true
```

OmniGen2 LoRA training is supported. Set ```diffusers_path``` to the original model checkpoint directory. Only t2i training (i.e. single image and caption) is supported.

OmniGen2 LoRAs are saved in ComfyUI format.

## Flux Kontext
```
[model]
type = 'flux'
# Or just point to Flux Kontext Diffusers folder without needing transformer_path
diffusers_path = '/data2/imagegen_models/FLUX.1-dev'
transformer_path = '/data2/imagegen_models/flux-dev-single-files/flux1-kontext-dev.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
#flux_shift = true
```

Flux Kontext is supported, both for standard t2i datasets and edit datasets. The weight shapes are 100% compatible with Flux Dev, so if you already have the Dev Diffusers folder you can use transformer_path to point to the Kontext single model file to save space.

See the [Flux Kontext example dataset config](../examples/flux_kontext_dataset.toml) for how to configure the dataset.

**IMPORTANT**: The control/context images should be approximately the same aspect ratio as the target images. All of the aspect ratio and size bucketing is done with respect to the target images. Then, the control image is resized and cropped to match the target image size. If the aspect ratio of the control image is very different from the target image, it will be cropping away a lot of the control image.

Flux Kontext LoRAs are saved in Diffusers format, which will work in ComfyUI.

## Wan2.2
Load from checkpoint:
```
[model]
type = 'wan'
ckpt_path = '/data/imagegen_models/Wan2.2-T2V-A14B'
transformer_path = '/data/imagegen_models/Wan2.2-T2V-A14B/low_noise_model'
dtype = 'bfloat16'
transformer_dtype = 'float8'
min_t = 0
max_t = 0.875
```
Or, load from ComfyUI files to save space:
```
[model]
type = 'wan'
ckpt_path = '/data/imagegen_models/Wan2.2-T2V-A14B'
transformer_path = '/data/imagegen_models/comfyui-models/wan2.2_t2v_low_noise_14B_fp16.safetensors'
llm_path = '/data2/imagegen_models/comfyui-models/umt5_xxl_fp16.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
```

The 5B model is also supported, but only for t2v / t2i training, not i2v.

The LoRAs are saved in ComfyUI format.

### Notes on loading models
When loading from ComfyUI files, you still need the checkpoint folder with the VAE and config files inside it, but it doesn't need the transformer or T5. You can download it and skip those files like this:
```
huggingface-cli download Wan-AI/Wan2.2-T2V-A14B --local-dir Wan2.2-T2V-A14B --exclude "models_t5*" "*/diffusion_pytorch_model*"
```
For Wan2.2 A14B, if you are loading fully from the checkpoint folder, you need to use ```transformer_path``` to point to the subfolder of the model you want to train, i.e. low noise or high noise.

### Timestep ranges
Wan2.2 A14B has two models: low noise and high noise. They process different parts of the timestep range during inference, switching between models once the timestep reaches a certain boundary. t=0 is no noise, t=1 is fully noise. The models are independent; you can train LoRAs for either one, or both.

I couldn't find any exact details on what timesteps the Wan team used to train each model, but presumably they trained it to match how it would be used at inference time. For the T2V model, the configured inference boundary timestep is 0.875. For I2V, it is 0.9. You can (and should) use the ```min_t``` and ```max_t``` parameters to restrict the training timestep range appropriate for the model. For example, the first model config above has the timestep range set for the low noise T2V model. I don't know if the training timestep range should exactly match the inference boundary or not. For the high noise T2V model, you would use:
```
min_t = 0.875
max_t = 1
```
Controlling the timestep range like this will work correctly even if you are using the ```shift``` or ```flux_shift``` parameters to shift the timestep distribution.

Alternatively, people have noticed that the low noise model can be used entirely on its own. So you could just train the low noise model without restricting the timestep range, just like you would do with Wan2.1.

## Qwen-Image
```
[model]
type = 'qwen_image'
diffusers_path = '/data/imagegen_models/Qwen-Image'
dtype = 'bfloat16'
transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
Or load from individual files:
```
[model]
type = 'qwen_image'
transformer_path = '/data/imagegen_models/comfyui-models/qwen_image_bf16.safetensors'
text_encoder_path = '/data/imagegen_models/comfyui-models/qwen_2.5_vl_7b.safetensors'
vae_path = '/data/imagegen_models/Qwen-Image/vae/diffusion_pytorch_model.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
In the second format, ```transformer_path``` and ```text_encoder_path``` should be the ComfyUI files, but ```vae_path``` needs to be the **Diffusers VAE** (the weight key names are completely different and the ComfyUI VAE isn't currently supported). You should use bf16 files even if you are casting the transformer to float8; fp8_scaled weights won't work at all, and fp8 weights might have slightly lower quality because the training script tries to keep some weights in higher precision. If you give both ```diffusers_path``` and the individual model paths, it will prefer to read the sub-model from the individual path.

Qwen-Image LoRAs are saved in ComfyUI format.

### Training LoRAs on a single 24GB GPU
- You will need block swapping. See the [example 24GB VRAM config](../examples/qwen_image_24gb_vram.toml) which has everything set correctly.
- Use the expandable segments CUDA feature: ```PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" deepspeed --num_gpus=1 train.py --deepspeed --config /home/anon/code/diffusion-pipe-configs/tmp.toml```
- Use a dataset resolution of 640. This is one of the resolutions the model was trained with and might work a bit better than 512.
- If you use higher LoRA rank or higher resolution, you might need to increase blocks_to_swap.

## Qwen-Image-Edit
```
[model]
type = 'qwen_image'
diffusers_path = '/data/imagegen_models/Qwen-Image'  # or, Qwen-Image-Edit Diffusers folder
# Only needed if you are using Qwen-Image Diffusers model instead of Qwen-Image-Edit
transformer_path = '/data/imagegen_models/comfyui-models/qwen_image_edit_bf16.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
Configuring and training Qwen-Image-Edit is the same as Flux-Kontext. See the [example dataset config](../examples/flux_kontext_dataset.toml). The same dataset considerations apply. The reference images are resized to whatever size bucket the target images end up in, so your reference images need to have approximately the same aspect ratio as the targets, or else they will be overly cropped.

The model is taking larger inputs than T2I training, so it is slower and uses more VRAM. I don't know if you can train it on 24GB VRAM. Maybe if you block swap enough.

Qwen-Image-Edit LoRAs are saved in ComfyUI format.

## HunyuanImage-2.1
Use ComfyUI compatible model files.
```
[model]
type = 'hunyuan_image'
transformer_path = '/data/imagegen_models/comfyui-models/hunyuanimage2.1.safetensors'
vae_path = '/data/imagegen_models/comfyui-models/hunyuan_image_2.1_vae_fp16.safetensors'
text_encoder_path = '/data/imagegen_models/comfyui-models/qwen_2.5_vl_7b.safetensors'
byt5_path = '/data/imagegen_models/comfyui-models/byt5_small_glyphxl_fp16.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
```

### A note on image resolution
Due to the high spatial compression of the VAE and the architecture of the DiT model, the compute and memory requirements at a certain image resolution are the same as half the image side length for other models. That is, 1024 resolution for Hunyuan is the same compute as 512 for Flux, Qwen, Lumina, etc. You can train at 512 resolution for a speed boost, and it does seem to learn mostly fine from this resolution even though it is relatively low for this model. But depending on the dataset, it may be better to train at 1024+, especially if you are trying to learn unique fine-grained details from your dataset.

HunyuanImage-2.1 LoRAs are saved in ComfyUI format. Notably, this means some of the key names are different from the original model structure. Keep this in mind if you are trying to use the LoRA anywhere but ComfyUI.

## AuraFlow
```
[model]
type = 'auraflow'
# All these paths are to the ComfyUI files.
transformer_path = '/data2/imagegen_models/comfyui-models/auraflow/pony-v7-base.safetensors'
text_encoder_path = '/data2/imagegen_models/comfyui-models/auraflow/umt5_auraflow.fp16.safetensors'
vae_path = '/data2/imagegen_models/comfyui-models/auraflow/sdxl_vae.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
max_sequence_length = 768  # 768 for Pony-V7. Base AuraFlow is 256.
```

AuraFlow LoRAs are saved in Diffusers format. This format will work in ComfyUI.

## Z-Image
```
[model]
type = 'z_image'
diffusion_model = '/data2/imagegen_models/comfyui-models/z_image_turbo_bf16.safetensors'
vae = '/data2/imagegen_models/comfyui-models/flux_vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen_3_4b.safetensors', type = 'lumina2'}
]
# Use if training Z-Image-Turbo
merge_adapters = ['/data2/imagegen_models/comfyui-models/zimage_turbo_training_adapter_v1.safetensors']
dtype = 'bfloat16'
# You can reduce VRAM by having most weights in fp8 (small quality loss).
#diffusion_model_dtype = 'float8'
```

All model files should be the [ComfyUI versions](https://huggingface.co/Comfy-Org/z_image_turbo). If training Z-Image-Turbo, make sure to merge the [adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter). Credit to Ostris and [AI Toolkit](https://github.com/ostris/ai-toolkit) for making this adapter.

Z-Image LoRAs are saved in ComfyUI format. This is different from Diffusers format.

## HunyuanVideo-1.5
```
[model]
type = 'hunyuan_video_15'
diffusion_model = '/data2/imagegen_models/comfyui-models/hunyuanvideo1.5_480p_t2v_fp16.safetensors'
vae = '/data2/imagegen_models/comfyui-models/hunyuanvideo15_vae_fp16.safetensors'
text_encoders = [
    {paths = [
        '/data/imagegen_models/comfyui-models/qwen_2.5_vl_7b.safetensors',
        '/data/imagegen_models/comfyui-models/byt5_small_glyphxl_fp16.safetensors',
    ], type = 'hunyuan_video_15'},
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
# Higher shift (default is 1) might be useful for video training.
#shift = 3
# 'comfyui' (default) or 'official'; see below.
#prompt_template = 'official'
```

All model files are the ComfyUI versions. LoRAs are saved in ComfyUI format.

`prompt_template` picks how captions are encoded:

- `'comfyui'` (default): as ComfyUI's text encoder node encodes a prompt. Use it when you sample in
  ComfyUI, so the model trains on the same embeddings it samples with.
- `'official'`: as the official [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
  pipeline and its training code encode them. The system prompt separates its numbered items with
  spaces where ComfyUI has newlines, images get the official image template instead of the video
  one, and the quoted text rendered by byT5 is taken as the official pipeline takes it (`"..."` and
  `“...”` in order of appearance, without repeats, not `‘...’`, at most 256 byT5 tokens). ComfyUI's
  node encodes prompts the ComfyUI way, so to sample with these embeddings you need a pipeline that
  encodes the official way (the official repo, diffusers). Changing it rebuilds the text cache.
  A text cache built before 2026-12-25 with this template, `caching_batch_size` above 1 and a directory holding
  both images and videos has wrong embeddings: build it again with `--regenerate_cache`.

The official pipeline keeps at most 1000 prompt tokens; ComfyUI and training keep the whole
caption, and training prints a warning when a caption is longer.

## Flux 2
Dev:
```
[model]
type = 'flux2'
diffusion_model = '/home/anon/ComfyUI/models/diffusion_models/flux2-dev.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/home/anon/ComfyUI/models/text_encoders/mistral_3_small_flux2_fp8.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```

Klein 4b:
```
[model]
type = 'flux2'
diffusion_model = '/data2/imagegen_models/comfyui-models/flux-2-klein-base-4b.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen_3_4b.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
# Probably don't need fp8 for 4b unless you have very low VRAM.
#diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```

Klein 9b:
```
[model]
type = 'flux2'
diffusion_model = '/data2/imagegen_models/comfyui-models/flux-2-klein-base-9b.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen_3_8b.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```

Notes:
- Use ComfyUI-compatible weights for all models.
- For Klein, **use the base model**. Klein is step-distilled, and so the distilled version will not work well.
- Edit training also works, see the [example dataset config](../examples/flux_kontext_dataset.toml) for how to configure an edit dataset.
- Without block swapping, Dev needs at least 48GB VRAM for LoRA training and probably a lot of system RAM also.
- The Flux2 VAE has more channels, so a timestep shift value above 1 is useful. I don't know the best value but 3 seems to work well.
- Make sure you're using the right text encoder. Each version uses a different TE. If you use the wrong one, the caching will still run but you will get shape mismatch errors when it tries to train.

LoRAs are saved in ComfyUI format.

## Anima
```
[model]
type = 'anima'
transformer_path = '/data2/imagegen_models/comfyui-models/anima-preview.safetensors'
vae_path = '/data2/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
llm_path = '/data2/imagegen_models/comfyui-models/qwen_3_06b_base.safetensors'
dtype = 'bfloat16'
# Comment out to train the llm_adapter, or adjust the learning rate to be >0.
llm_adapter_lr = 0
```

Use the official [ComfyUI format model files](https://huggingface.co/circlestone-labs/Anima).

Notes:
- Might need to use lower learning rate than other models.
- You can control the llm_adapter learning rate separately. This is an adapter that processes the Qwen3 embeddings before feeding into the diffusion model.
  - Setting `llm_adapter_lr=0` disables training it entirely. This probably makes training more stable for small datasets.
  - If you have a larger dataset or a lot of brand-new concepts, you can try training the llm_adapter and see if it helps.

Anima LoRAs are saved in ComfyUI format.


## Anima Refiner
Anima with its text frontend replaced: the `LLMAdapter` (T5 token queries cross-attending into
the LLM) gives way to a `ContextRefiner`, the `cap_embedder` + bidirectional refiner blocks
that Lumina 2 and Z-Image use. That drops the T5 tokenizer, its 32128-entry embedding table,
and the second tokenization pass over every caption, and it lets any Transformers LLM act as
the text encoder.

```
[model]
type = 'anima_refiner'
transformer_path = '/data2/imagegen_models/comfyui-models/anima-preview.safetensors'
vae_path = '/data2/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
# A full Transformers folder, or a single safetensors file (see llm_config_path / llm_repo_id).
llm_path = '/data2/imagegen_models/Qwen3.5-2B-Base'
dtype = 'bfloat16'

llm_hidden_layer = -1   # which hidden_states index feeds the refiner
n_refiner_layers = 6    # only for a FRESH refiner; omit once the checkpoint carries one
max_text_length = 512

# refiner_only: train just the refiner, freeze the DiT.
base_lr = 0
self_attn_lr = 0
cross_attn_lr = 0
mlp_lr = 0
mod_lr = 0
refiner_lr = 1e-4
```

Read [docs/anima_refiner/README.md](anima_refiner/README.md) before training this. Example configs for every
mode live in `examples/`: `anima_refiner_distill`, `_refiner_only`, `_refiner_crossattn`,
`_lora`, `_lokr`, `_full_finetune`. They are configurations, not a fixed pipeline — each loads
the model the same way, so they run in any order and any one's output feeds any other. Ordering
still matters for results: training the refiner against a frozen DiT before opening the
cross-attention is what avoids forgetting.

**Checkpoint loading.** Whatever weights you point at are the weights used; nothing is
re-initialised from Anima when real weights exist. When `transformer_path` already contains a
refiner, its layer count and input dimension are derived from those weights, and a config that
disagrees raises rather than silently dropping layers. `context_refiner_path` overrides the
refiner inside the checkpoint, with a warning naming both files.

**Use the Base model, not Instruct** — `Qwen/Qwen3.5-2B-Base`, matching how Anima uses
Qwen3-0.6B-Base. Their `config.json` is byte-identical so the architecture is the same; the
tokenizers differ.

`llm_hidden_layer` is easy to get wrong. Lumina 2 uses `hidden_states[-2]`, but Qwen3.5
interleaves linear and full attention, and for it `-2` lands after a *linear*-attention layer
while `-1` lands after a full-attention one.

Text embeddings are fingerprinted separately from latents and the fingerprint includes the text
encoder's identity, so switching text encoders re-caches only the embeddings and leaves latents
alone. There is nothing to configure for this.

An optional distillation mode warm-starts the refiner from Anima's existing adapter using
captions only, no images:
```
python -m tools.distill_refiner --config examples/anima_refiner/distill.toml
```

An optional `[teacher]` table keeps a frozen stock Anima resident during ordinary training and
mixes its velocity into the ground-truth target, weighted toward the teacher at high noise and
decayed to nothing over the run. Off by default; it needs `cache_text_embeddings = false`; with
`pipeline_stages > 1` the teacher runs as a second, forward-only pipeline over the same stages. See [docs/anima_refiner/teacher-guided-training.md](anima_refiner/teacher-guided-training.md)
and `examples/anima_refiner/teacher_guided.toml`.

Sample either architecture with the same script — `tools/sample_anima_refiner.py` reads
`type = 'anima'` as well as `anima_refiner`, so the two can be compared on one schedule and one
seed.

Anima Refiner LoRAs are saved in ComfyUI format. A densely trained refiner is saved alongside
them as `context_refiner.safetensors`, ready to load via `context_refiner_path`.


## Ernie-Image
```
[model]
type = 'ernie_image'
diffusion_model = '/data2/imagegen_models/comfyui-models/ernie-image.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/ministral-3-3b.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'  # can remove if you have a lot of VRAM
timestep_sample_method = 'logit_normal'
shift = 3  # probably good for any model with Flux2 VAE
```

Use ComfyUI-compatible model files. LoRAs are saved in ComfyUI format.

Text embeddings cached by earlier versions are rebuilt once, `keep_text_embedding_cache` or not:
a shorter caption in a batch used to be encoded with the padding as part of its text.

## LTX 2.3
```
[model]
type = 'ltx2'
diffusion_model = '/data2/imagegen_models/comfyui-models/ltx-2.3-22b-dev.safetensors'
text_encoder = '/data2/imagegen_models/comfyui-models/gemma_3_12B_it_fp4_mixed.safetensors'
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 1
```

Only LTX2.3 is supported. Currently, only T2I and T2V training with no audio is supported. Audio / I2V will be added later.

Use ComfyUI-compatible model files. Text encoder can be any safetensors weight format (e.g. the fp4_mixed).

I don't know what the shift value should be. I did one test run with shift=1 and got okay results, but maybe it should be greater than 1.

`blocks_to_swap = 46` is the maximum for this model, and with that, it might barely fit in 24GB VRAM if the resolution, video length, and LoRA rank are all low enough. More VRAM or multiple GPUs + pipeline parallelism is better for this model though.

LoRAs are saved in ComfyUI format. Full finetune is technically possible, but it would save only the diffusion model and not the packed checkpoint (which includes things like VAE, audio vocoder, etc). I can't test full finetune because I don't have enough VRAM.

## Ideogram4
```
[model]
type = 'ideogram4'
diffusion_model = '/data2/imagegen_models/comfyui-models/ideogram4_fp8_scaled.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_8b_fp8_scaled.safetensors', type = 'ideogram4'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```
This configuration should train a LoRA with 24GB VRAM. Models are saved in ComfyUI format.

## Ideogram 4.6
```
[model]
type = 'ideogram46'
diffusion_model = '/data/models/Ideogram-4.6-dev-Comfy/diffusion_models/ideogram_4.6_bf16.safetensors'
vae = '/data/models/Ideogram-4.6-dev-Comfy/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data/models/Ideogram-4.6-dev-Comfy/text_encoders/qwen3vl_8b_bf16.safetensors', type = 'ideogram4'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
```
Ideogram 4.6 is the Ideogram 4 backbone with reference images: one model for text to image and editing. Files: [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (bf16 or int8_convrot diffusion model and text encoder, the Flux.2 VAE); models are saved in ComfyUI format. `type = 'ideogram4'` refuses a 4.6 checkpoint (it has `ref_latent_proj`) and `type = 'ideogram46'` an Ideogram 4 one. Config: `examples/ideogram46.toml`, `examples/ideogram46_dataset.toml`.

Text to image: a `[[directory]]` of images and captions (plain text or Ideogram's JSON prompt).

Editing: a `[[directory]]` with `path` (the target images), `control_path` (the image to edit, the same file name) and the instruction as the caption: the JSON edit caption (`{"instruction_caption": {"high_level_instruction": "...", "content_change_instructions": [...], "content_that_stay_the_same": [...], ...}}`) or plain text. The model reads the references as clean latent tokens between the text and the image:
- `control_path` is the first reference: cropped to the target's bucket, so it stays aligned with the target. `control_path_2`, ..., `control_path_9` are further references (a subject, a product, a style), each scaled to the target's pixel area with its own aspect ratio, sides a multiple of 32. By default a directory has the same number of references for all its samples; edit and text-to-image directories are batched separately, so one run can have both. `allow_missing_controls = true` in the `[[directory]]` lets an image lack its file in `control_path_2`, ...: it trains with the references it has (`control_path` is always needed). The scan prints how many images lack each one, so a misspelled file name is not silent; without the option a missing file is an error naming it.
- Bucket sides are multiples of 32 (a reference token covers 32 x 32 pixels, and an edit comes out at the size of its image). References of different sizes in a batch are padded and masked.
- With references the prompt is read without the template's last three tokens (`<|im_start|>assistant\n`), as ComfyUI does: the cached text embeddings have the content they have for Ideogram 4 and are cut in the batch (4.6 builds its own caches, under its own model name: an Ideogram 4 cache is not reused, and its latents could not be, the statistics differ).
- Latents are normalised with Ideogram's own statistics (`comfy.latent_formats.Ideogram46`), not the Flux.2 VAE's.
- Caption dropout works with references (the empty prompt keeps them). Text embedding and latent caching, `cache_latents = false` and `latent_cache_dtype` behave as for the other models. `random_crop` / `random_flip` (they apply with `cache_latents = false` only) are ignored with a warning in a directory with JSON captions (their boxes are written for the centered, unflipped image), and `random_flip` also in a directory with `control_path` (the text encoder reads the reference unflipped); a plain-caption text-to-image directory can use them.

Adapters and the rest: `[adapter]` (LoRA, LoKr, DoRA, OPLoRA) goes on the transformer blocks, a full fine-tune also trains the reference path (`ref_latent_proj`, `reference_latent_indicator`); `[fp8_training]`, block swap, FlashAttention, `vae_dtype`, eval and previews work as for Ideogram 4. Per-component learning rates in `[model]`: `blocks_lr`, `text_projection_lr` (`llm_cond_*`), `patch_embed_lr` (`input_proj`), `reference_lr` (the reference path), `head_lr` (`final_layer`); 0 freezes a component, the rest keep the optimizer's `lr`. With an adapter only `blocks_lr` applies (the others are ignored with a warning, as `reference_lr` is for `type = 'ideogram4'`).

Boxes: JSON captions of text-to-image samples are recognised as Ideogram layout captions, and their boxes are rewritten for each bucket as for Ideogram 4 (hence `random_crop` / `random_flip` are ignored for them). An edit caption (`instruction_caption`) has no boxes. A sample with more than 20480 reference tokens (the official pipeline's limit; 9 references at a 1536 bucket exceed it) trains but warns.

Training timesteps follow the model's 12-step sampling schedule: `sigma = sigmoid(mu + alpha * ln(pixels / 512^2) + std * N(0, 1))`, clipped as ComfyUI's schedule is, with `schedule_mu = 1.25`, `schedule_std = 2.25`, `schedule_alpha = 0.25`. `timestep_sample_method = 'logit_normal'` or `'uniform'` (with `shift`, ...) gives the Ideogram 4 behaviour; `shift` / `flux_shift` / `sigmoid_scale` with the default method and `schedule_*` with another one are ignored with a warning. The released model is a 12-step, CFG-free distillation, and training it erodes that: a LoRA (or a full fine-tune) can drift from the 12-step sampling the more it learns, so check the `--test_sample` / eval previews at 12 steps. What keeps it closer: the default timesteps (they follow the sampling schedule, so training sees the sigmas the sampler visits), a low learning rate and rank, and `[teacher]` (distillation toward the starting model, `loss = L(student, target) + lambda * L(student, teacher)`, see docs/training-options.md): it works with the references (the teacher gets the same inputs) and with LoRA, LoKr, DoRA, OPLoRA and full fine-tuning. What undoes it is ostris's [training adapter](https://huggingface.co/ostris/ideogram_4_training_adapter) (`ideogram46_training_adapter_v1.safetensors`, a rank 32 LoRA on the blocks): `merge_adapters = ['/path/ideogram46_training_adapter_v1.safetensors']` in `[model]` merges it into the weights before training, as for Z-Image and MiniMax-H3, so your LoRA learns on the undistilled model (ai-toolkit attaches it as a live LoRA instead of merging it, and its UI preset turns it on by default; here it is off unless you set `merge_adapters`); use the trained LoRA on the original model, without the adapter. The previews and eval of such a run are of the merged model (ai-toolkit switches the adapter off for its samples; here it is merged, so the merge also rounds `W + dW` to the weight dtype), so they do not look like the distilled result. CFG is not used (`cfg > 1` in `prepare_sample_test` is only for a LoRA trained with caption dropout).

`deepspeed ... --test_sample` samples a preview with the model's schedule (`sample_steps = 12`, no CFG). `sample_reference_images = ['a.png', ...]` in `[model]` makes it an edit: the first image sets the output size (sides floored to 32, and it is cropped to that size as training crops `control_path`), the others are scaled to that area.

Captions: the JSON edit caption passes the caption pipeline as a layout caption (no boxes to rewrite; `caption_prefix` goes in front of `high_level_instruction`; tag shuffling, tag dropout and multiline splitting skip it). `tools/ideogram46_magic_prompt.py` writes captions for a folder with ComfyUI's Magic Prompt (Qwen3-VL-8B with the magic prompt LoRA): one `<name>.txt` of short text per image, for edits the image being edited and further references in `--control` folders (same file names), the caption is written to `--output/<name>.txt`. A reply that is no valid caption is reported and skipped (run again with another `--seed`); existing captions are kept unless `--overwrite`. See the header of the file for the full usage.

Differences from ai-toolkit's Ideogram 4.6 (checked line by line; latent statistics, noise and target convention, token layout, MRoPE positions, text template and tap layers, the 3-token trim, loss, the 12-step sampler and the LoRA targets are the same). What differs on purpose:
- Training timesteps: ai-toolkit's UI preset draws `t` uniformly (`timestep_type = 'linear'`), here the default follows the sampling schedule (the model's own sigma density, resolution dependent). `timestep_sample_method = 'uniform'` gives ai-toolkit's uniform draw.
- The first reference is cropped to the target's bucket like the target, so the edit stays pixel-aligned; ai-toolkit scales every reference, the first included, to the target's area with its own aspect ratio (a bucket crop of the target is then absent from the reference). Buckets are multiples of 32 here and 16 there.
- Boxes of JSON captions are rewritten for each bucket's crop (ai-toolkit keeps them as written); `caption_prefix` goes inside the JSON (ai-toolkit puts its trigger word in front of it); a JSON caption is trained as written (ai-toolkit re-serialises it in the official key order); captions longer than 2048 tokens are kept whole as in ComfyUI (ai-toolkit cuts them, with the end of the template); `random_flip` never mirrors a target without its reference.
- Defaults: no caption dropout, bf16 files (ai-toolkit's UI preset: 5% dropout, int8 base and text encoder, the training adapter on, buckets at 512/768/1024). More than 20480 reference tokens warns here and is refused there.
- Padding is hidden as attention keys (`packed_attention` takes such a mask off), where ai-toolkit gives it a segment of its own in a mask of every token pair: the real tokens get the same numbers.
## Krea 2
```
[model]
type = 'krea2'
diffusion_model = '/data2/imagegen_models/comfyui-models/krea2_raw.safetensors'
vae = '/data2/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_4b_bf16.safetensors', type = 'krea2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
This configuration can train a rank 32 LoRA at 512 resolution with 24GB VRAM.

## MiniMax H3
```
[model]
type = 'minimax_h3'
diffusion_model = '/data2/imagegen_models/comfyui-models/minimax_h3_fl2va_pruned_int8_convrot.safetensors'
vae = '/data2/imagegen_models/comfyui-models/minimax_h3_video_vae_fp16.safetensors'
audio_vae = '/data2/imagegen_models/comfyui-models/minimax_h3_audio_vae_fp32.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_32b_minimax_h3_int8_convrot.safetensors', type = 'minimax'}
]
dtype = 'bfloat16'
timestep_sample_method = 'uniform'  # or logit_normal
shift = 8  # IDK what this should be but 1 is way too low for videos
# CFG-augmented training to preserve distillation. Use either this or a training adapter (not both).
cfg = 4
```
There is a document for [MiniMax H3 notes](minimax_h3_notes.md). Read the whole thing before you train. Also look at the [MiniMax H3 example TOML](../examples/minimax_h3_example.toml).

VSA checkpoints retain their optional `to_gate_compress` projection when loaded and
saved. Training uses dense attention; retaining the projection does not enable VSA.

Everything is ComfyUI format, including the saved models. You can now train LoRAs directly on quantized models, and it is recommended to use int8 convrot (faster, better quality, and less VRAM).

## MiniMax-H3-Image
[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (MiniMaxAI) is a 33B DiT (50 layers) for
text to image and image editing, without H3's audio stream. Its text encoder is the first 50 layers of Qwen3-VL-32B
(ComfyUI's type `minimax`, the unnormalized state after layer 50) and its VAE has a 2D ViT decoder with a 16x
downsampling. It is distilled: 6 steps without CFG on the sigmas of `pdd_config.json`, one output head per step.

Inputs, each in any of its layouts (detected; `diffusion_model_format` forces one):

|              |ComfyUI file                       |Official repository                                  |Diffusers                       |
|--------------|-----------------------------------|------------------------------------------------------|--------------------------------|
|`diffusion_model`|one `.safetensors` ([Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3-Image))|the repository root, `transformer/`, or its index `.json`|the root or `transformer_diffusers/`|
|`vae`         |the VAE file                       |`vae/`                                                |`vae_diffusers/`                |
|`text_encoders`|the file                          |`text_encoder/` shards (cut to 50 layers when read)   |(the same shards)               |

The official layout's six heads are in `pdd_fused_heads.safetensors` at the repository root (`pdd_heads` names it when
it is elsewhere); without it only the base head is there and previews are not available as the six-step sampler.
Whatever the input, the saved full fine-tune is ComfyUI's single file (the heads stacked as ComfyUI reads them, the
sigma grid in its metadata) and LoRAs load in ComfyUI's own loaders.

This is the fork's own implementation, `type = 'minimax_h3_image'`. Upstream diffusion-pipe trains the same checkpoint
as `type = 'minimax_h3'` (its transformer carries the audio-less head layout and blends the PDD heads itself); here
`type = 'minimax_h3'` with a PDD checkpoint is refused with a message naming `minimax_h3_image`. Upstream's recipe also
merges circlestone-labs' undistill LoRA (MiniMax-H3-Image-Undistill-Lora); it has not been tried with this implementation.
```
[model]
type = 'minimax_h3_image'
diffusion_model = '/data/models/MiniMax-H3-Image'
vae = '/data/models/MiniMax-H3-Image/vae'
text_encoders = [
    {path = '/data/models/MiniMax-H3-Image/text_encoder', type = 'minimax'}
]
dtype = 'bfloat16'
#timestep_sample_method = 'pdd_grid'
#train_pdd_head = 'sigma'
#diffusion_model_format = 'official'
#pdd_heads = '/data/models/pdd_fused_heads.safetensors'
#blocks_lr = 1e-5
#token_refiner_lr = 1e-5
```
See [examples/minimax_h3_image.toml](../examples/minimax_h3_image.toml) and its dataset.

- Text to image: images and captions, as for any model.
- Editing: a dataset directory with `control_path` (a reference image, same file name as the target) and the
  instruction as caption; `control_path_2`, `control_path_3`, ... (up to 16 in all, no gaps) add further references, which
  the caption names `<Picture 1>`, `<Picture 2>`, ... in that order. As ComfyUI's MiniMax H3 Image Conditioning node
  encodes it: `"Picture 1: "`, `"Picture 2: "`, ... and the images (short edge 1024, sides a multiple of 32) in front of
  the caption, whose vision tokens take the image modulation. Each reference's latent is encoded at the reference's own
  size, as ComfyUI and AI Toolkit do (short edge between 1024 and 2048, its own aspect ratio, sides a multiple of 32;
  not cropped or shrunk to the target's bucket, so a small training bucket still gets references of the size the model
  sees at inference), packed after the text in the order of the pictures, noise-augmented to t = 0.999 and pinned there.
  A reference below 1024 on its short edge is scaled up. Samples of a batch may have references of different sizes: their
  sequences are padded at the end and the padding is masked, which changes nothing in the others' output. By default a directory
  has the same number of references for all its samples (a file missing from `control_path_N` is an error naming it);
  `allow_missing_controls = true` in the `[[directory]]` lets an image lack its file in `control_path_2`, ...: it trains with the references it has (`control_path` is always needed). The scan prints how many images lack each one, so a misspelled file name is not silent; without the option a missing file is an error naming it. Directories with another number of references
  are batched separately.
- The latent fingerprint of a directory with `control_path` records that the references are encoded at their own size
  (`control_sizing = own_size`; a text-to-image directory is not affected): the latent cache of an edit directory made
  before this, with references at the target's size, is rebuilt on the next run (kept, as with any fingerprint change,
  by `keep_latent_cache = true`, which keeps those rows by your choice). `--trust_cache` with a metadata cache that
  was scanned before `control_path_2` was added or removed is refused with a message to scan again, and so are
  `control_path_N` written with a leading zero, or more references than the model takes.
- Heads: head 0 of the bank is the trainable weight; every other head of a checkpoint is head 0 plus a fixed offset
  (measured on the released heads: the offsets are 2% of head 0's norm for the weight, 8% for the bias), so a full
  fine-tune moves all six together and the export stacks them again. A LoRA leaves the heads alone. `--test_sample`
  and the eval previews run the six heads, one per step, on the checkpoint's grid. The heads of a distilled model
  predict an average velocity over their step while the loss target is the instantaneous `noise - latent`: this
  is what fine-tuning any distilled model does, so check the previews.
- Noise levels: `timestep_sample_method = 'pdd_grid'` trains on the six sigmas the sampler runs (the grid of
  `pdd_config.json`: 1, .9675, .8875, .75, .5328, .232), each equally often and through its own head, and nothing in
  between, as the model only ever runs at those levels. It is the default when `timestep_sample_method` is not set and
  the checkpoint has the PDD bank; it replaces `shift` (refused with it) and is refused, when set, for a checkpoint with
  one head (which without a method trains `logit_normal`). A config that sets `shift`, `image_shift`, `flux_shift` or
  `sigmoid_scale` without a method keeps the continuous sampling. `logit_normal` and `uniform` draw any noise level,
  shifted by `shift`; a sample then trains through the head of the grid interval its noise level falls in
  (`train_pdd_head = 0` trains through head 0 alone; ignored with a warning for a checkpoint with one head). AI Toolkit trains on the
  six sigmas only.
- `shift` (for `logit_normal` / `uniform`): 3 when none of `shift`, `image_shift` and `flux_shift` is set. The
  checkpoint's grid is flow shift 3 applied to a base grid symmetric about 1/2 (`base[k] + base[6 - k] = 1`); shift 3 is
  not a measured training optimum, try 1 to 3.
- Distillation: the model is step- and guidance-distilled, so training erodes the 6-step sampling.
  ostris's [training adapter](https://huggingface.co/ostris/minimax_h3_training_adapter)
  (`minimax_h3_image_training_adapter_v1.safetensors`: ComfyUI layout, rank 16 on the blocks and the token refiner,
  which loads whatever layout `diffusion_model` was in) merged with `merge_adapters` keeps it; the trained LoRA is then
  used on the plain model. AI Toolkit applies it as a live assistant LoRA and switches it off for previews; here it is
  merged, so the previews run with it on.
- Resolution: AI Toolkit notes the model is tuned for 4 MP to 20 MP outputs (2048x2048 and up) and shows more artifacts
  below that. Training at 1024 is faster but may not reproduce that quality.
- A long reference sequence costs memory: a reference with a 1024 short edge is 1024 tokens (2048: 4096), per picture,
  on top of the target's, so several large references need `[fp8_training]`, block swap or smaller buckets.
- `save_dtype` leaves the output heads, the patch projection and the time embedder in float32 (the checkpoint's float32
  islands; rounding head 0 would move every head).
- Per-component learning rates (`blocks_lr`, `token_refiner_lr`, and for a full fine-tune `text_projection_lr`,
  `patch_embed_lr`, `head_lr`; 0 freezes). With an adapter the last three are ignored with a warning.
- Refused: `frame_buckets` other than `[1]`, `audio_vae`, `cfg`, a text encoder other than one of type `minimax`, a
  VAE that is not the MiniMax-H3-Image one, an audio transformer (MiniMax H3: use `minimax_h3`), `pdd_heads` with a
  layout other than the official one, and caption dropout on an edit directory (see the P-H3-Image notes).
- Everything MiniMax H3 has applies: LoRA, LoKr, DoRA, OPLoRA and full fine-tune, `[fp8_training]` (the adaLN
  projections stay in the checkpoint's precision), FlashAttention-3/4, block swap, on-the-fly or cached text and
  latents (with their dtypes), eval, multi-GPU and multi-node. The 33B model needs block swap or fp8 on most GPUs.

## P-H3-Image
[P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) (PrunaAI) is a MiniMax H3 fine-tune for
text to image and image editing, with Qwen3-VL-4B and a text connector as its text encoder and its
own image VAE. It is step- and guidance-distilled: 8 steps, no CFG. The weights are ComfyUI files
([PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)), and saved LoRAs and
fine-tunes load in ComfyUI's own loaders.
```
[model]
type = 'p_h3_image'
diffusion_model = '/data/models/P-H3-Image-Comfy/diffusion_models/p-h3-image_int8_convrot.safetensors'
vae = '/data/models/P-H3-Image-Comfy/vae/p-h3-image_vae_bf16.safetensors'
text_encoders = [
    {path = '/data/models/P-H3-Image-Comfy/text_encoders/p-h3-image_text_encoder_bf16.safetensors', type = 'minimax'}
]
dtype = 'bfloat16'
timestep_sample_method = 'logit_normal'
shift = 12
#merge_adapters = ['/data/models/p_h3_image_training_adapter_v1.safetensors']
#edit_prompt_prefix = true
```
See [examples/p_h3_image.toml](../examples/p_h3_image.toml) and its dataset.

- Text to image: images and captions, as for any model.
- Editing: a dataset directory with `control_path` (the image to edit, same file name as the
  target) and the instruction as caption. Each caption is encoded as ComfyUI's P-H3-Image
  Conditioning node encodes it: `"Edit <Picture 1>. "` in front (unless it already starts with
  `Edit <Picture N>` or `subject_definitions:`; `edit_prompt_prefix = false` turns this off) and
  the control image shown to Qwen3-VL at most 1 MP. The control image's latent is the reference,
  noise-augmented to t = 0.999 as ComfyUI does. Its vision tokens take the image modulation, as in
  ComfyUI.
- Several pictures: `control_path_2`, `control_path_3`, ... up to `control_path_9` (ComfyUI's
  `image_1` ... `image_9`; the prompt refers to them as `<Picture 2>`, ...). `control_path` is the
  image to edit, cropped to the target's bucket so it stays aligned with the target; each further
  picture is scaled within the target's pixel area with its own aspect ratio (down only, sides a
  multiple of 32, lanczos), as ComfyUI sizes the images when the node's width and height are the output size
  (at 0 / 0 it uses 2912 x 2912, so set them to the size you trained at), then packed after the text in
  the order of the pictures. Every picture is also shown to Qwen3-VL at most 1 MP. The caption gets
  `"Edit <Picture 1>. "` once. Samples of a batch may have pictures of different sizes: their sequences
  are padded at the end and the padding is masked, which changes nothing in the others' output. By
  default a directory has the same number of pictures for all its samples (a file missing from
  `control_path_N` is an error naming it); `allow_missing_controls = true` in the `[[directory]]` lets an image lack its file in `control_path_2`, ...: it trains with the references it has (`control_path` is always needed). The scan prints how many images lack each one, so a misspelled file name is not silent; without the option a missing file is an error naming it. Directories with another number are batched
  separately. A directory with one `control_path` keeps its latent cache (the first picture is
  encoded as before); one with `control_path_2` has its own cache, and `--trust_cache` with a metadata
  cache scanned before `control_path_2` was added is refused with a message to scan again.
- The model packs two audio latents with every image; they are noise at the image's sigma and
  have no loss, as in ComfyUI and ai-toolkit.
- `shift`: the checkpoint samples at sigmas 1.0, 0.98, 0.97, 0.95, 0.93, 0.88, 0.81, 0.53, 0, so
  training sits near pure noise too; ai-toolkit uses 12.
- Distillation: training erodes the 8-step sampling. ostris's training adapter
  ([ostris/minimax_h3_training_adapter](https://huggingface.co/ostris/minimax_h3_training_adapter),
  `p_h3_image_training_adapter_v1.safetensors`) merged with `merge_adapters` keeps it (as
  ai-toolkit's assistant LoRA); the trained LoRA is then used on the plain model.
- The control image reaches the text encoder decoded as the dataset decodes it for the reference
  latent (transparency onto white, no EXIF rotation), so both see the same image.
- Refused: `frame_buckets` other than `[1]` (at the top or in a `[[directory]]`), MiniMax H3's
  `audio_vae` and `cfg`, a text encoder other than one with type `minimax`, a VAE that is not the
  P-H3-Image one, and caption dropout on an edit directory (its `caption_dropout_rate`, the dataset's, or the
  training config's `uncond_fraction` when neither is set; set `caption_dropout_rate = 0` in the directory) (the cached empty caption has no
  image, so a dropped edit caption would train a pairing ComfyUI never produces).
- Everything MiniMax H3 has applies: LoRA, LoKr, DoRA, OPLoRA and full fine-tune, `[fp8_training]`
  (the adaLN projections stay in the checkpoint's precision, as in ComfyUI),
  FlashAttention-3/4, block swap, on-the-fly or cached text and latents (with their dtypes), eval,
  multi-GPU and multi-node. `--test_sample` samples text to image with the 8-step schedule.

## Qwen-Image-2.1
```
[model]
type = 'qwen_image21'
diffusion_model = '/data2/imagegen_models/comfyui-models/qwen_image_2.1_int8_convrot.safetensors'
vae = '/data2/imagegen_models/comfyui-models/qwen_image_2.1_vae_bf16.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_8b_int8_convrot.safetensors', type = 'qwen_image'}
]
dtype = 'bfloat16'
timestep_sample_method = 'logit_normal'
#merge_adapters = ['/path/to/training_adapter.safetensors']  # merges adapters into weights before training starts
```
Everything is ComfyUI model format. Only T2I is currently supported. I2I edit training would require significant refactors of the dataset processing code (it assumes the text embeddings can be computed from the text prompt alone, which isn't true for this model). Qwen-Image-2.1 is a CFG-distilled model. Training it without a de-distillation adapter breaks the distillation and you will need to use CFG for inference.

Empty captions (caption dropout, the unconditional embedding) are encoded as `' '`, as ComfyUI's
TextEncodeQwenImage21 node encodes an empty prompt. Text embeddings cached by earlier versions are
rebuilt once, `keep_text_embedding_cache` or not.

## MOSS-Image
[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) is a 5B single-stream text-to-image DiT
(42 blocks) with the Qwen3.5-9B language model as text encoder and the FLUX.2 VAE. The
transformer is ComfyUI's native MOSS-Image (`comfy.ldm.moss_image`, in the ComfyUI submodule),
the model ComfyUI itself runs for inference; training uses its differentiable path.
Both [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) and
[MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) train the same way.
```
[model]
type = 'moss_image'
# A diffusers directory: transformer/, text_encoder/ + tokenizer/ and vae/ all load from it.
diffusers_path = '/data/models/MOSS-Image-Base'
# Override any component with a diffusers component directory or a single .safetensors file
# (ComfyUI or diffusers layout, including fp8 scaled and comfy-quant checkpoints):
#transformer_path = '/data/comfyui/models/diffusion_models/moss_image_fp8_scaled.safetensors'
#text_encoder_path = '/data/comfyui/models/text_encoders/qwen35_9b.safetensors'
#vae_path = '/data/comfyui/models/vae/flux2-vae.safetensors'
dtype = 'bfloat16'
#diffusion_model_dtype = 'float8'   # LoRA/LoKr only
```
Example configs: [LoRA on one H200](../examples/moss_image/moss_image_lora.toml),
[full fine-tune on 8 H200s](../examples/moss_image/moss_image_full_8gpu.toml) (pipeline parallel, optional
Muon), [dataset](../examples/moss_image/moss_image_dataset.toml), and a
[Kubernetes Job](../examples/moss_image/moss_image_k8s_job.yaml) for runs on a network volume.

LoRA, LoKr, OPLoRA and full fine-tuning are supported, as are fp8 (`diffusion_model_dtype`) and
ComfyUI quantized checkpoints (adapters only), block swap (adapters only), pipeline parallelism,
activation checkpointing, eval, masks, `merge_adapters`, any diffusion-pipe optimizer (including
`genericoptim` with `muon = true`) and `--test_sample`. Reference images (editing, subjects, styles) train too,
alone or mixed with text to image: see [Reference images](#reference-images-moss-image).

Captions are encoded on the fly by default (`cache_text_embeddings = false`): only the latents
are cached, and the Qwen3.5-9B encoder (about 18 GB in bf16, frozen, never trained or saved)
stays on the GPU and encodes each step's captions together when the batch is loaded (see
[Text embeddings: cached or on the fly](../README.md#text-embeddings-cached-or-on-the-fly)); the embeddings equal the
cached ones up to rounding. Caption shuffling, tag dropout and caption
dropout then change every step, and layout captions are rewritten for their bucket as usual. A
cached embedding is about 8 KB per token, which for millions of captions is terabytes;
`cache_text_embeddings = true` caches them once anyway and frees the encoder before training.
On the fly, every GPU of the first pipeline stage loads the encoder onto itself before training
starts, which costs each of them 18 GB that `partition_method = 'parameters'` does not see (the
encoder is not one of the layers' parameters). On 141 GB GPUs this fits; if stage 0 runs out of memory
with `pipeline_stages` above 1, use `partition_method = 'memory'` (it counts the encoder) or move blocks off it
with `partition_method = 'manual'` and `partition_split`. The pipeline's layers are a pass-through layer (it encoded the
captions once, and stays so that checkpoints keep one layout), the input layer,
the 42 blocks and the output layer, 45 in all. For a full fine-tune `'parameters'` splits at
`[22]` over two stages (20 blocks on stage 0) and `[11, 22, 33]` over four (9 blocks on stage 0,
as the input layer's 325M parameters weigh as much as three blocks). Each block moved frees about
1 GB of weights, gradients and optimizer state plus its activations, and makes the stage it moves
to slower, so moving blocks makes up only part of the 18 GB: `[18]` over two stages moves four,
`[9, 20, 31]` over four moves two. Encoding adds a forward of the 9B model per group of captions, small next to a
training step for short captions and noticeable for long layout captions; eval encodes each
caption once and reuses it for every timestep quantile (up to 2 GiB of embeddings per GPU, about
260k tokens; captions past that are encoded again). A caption over 4096 tokens is reported
once per caption text by the first stage; with `on_caption_overflow = 'error'` the run stops
when such a caption first comes up in training. Checkpoints saved by MOSS-Image code from before
the text encoder layer (44 layer files) resume with each layer loaded from the file before it
(the encoder layer has no parameters, so the optimizer state still lines up); their next save
has the new layout. A checkpoint of any other layout than the run builds is refused on resume
rather than loaded with layers' weights in their neighbours.

- Noise levels follow the technical report's final pretraining stage: logit-normal over sigma
  (`logit_mean = -1.09`, `logit_std = 0.95`) capped at `sigma_cutoff = 0.95`, with
  `uniform_fraction = 0.01` drawn uniformly, on the 1000-step grid. `timestep_sample_method =
  'uniform'`, `shift`, `min_t` and `max_t` are also available. Keys that do not apply are refused
  by name (`flux_shift`, `vae`, `text_encoders`, `diffusion_model`, ...).
- `clean_end_share = 30` sets the percent of training steps below sigma 0.5 (the clean end, where
  faces and fine detail are refined) by solving for `logit_mean`, with the rest of the sampler
  (`logit_std`, `sigma_cutoff`, `uniform_fraction`, `shift`, `min_t`, `max_t`) as configured; it
  is refused together with `logit_mean` (two ways to set the same value) and when the other settings cannot reach
  the share; with `timestep_sample_method = 'uniform'` it, `logit_mean`, `logit_std`, `sigma_cutoff` and
  `uniform_fraction` are ignored with a warning. The reference distribution puts about 11% of steps
  there. [Fizgig](https://github.com/shootthesound/Fizgig) found likeness LoRAs on MOSS-Image
  converge much sooner with more ([v8.7.0 notes](https://github.com/shootthesound/Fizgig/blob/master/docs/RELEASE_NOTES_v8.7.0.md)),
  and that 30 (about where Krea 2 and Qwen-Image sit) beat 60 held for the whole run
  ([v8.7.1 notes](https://github.com/shootthesound/Fizgig/blob/master/docs/RELEASE_NOTES_v8.7.1.md)). The run prints the
  share it trains with.
- The share can also follow the epochs: `clean_end_share = [[7, 60], [15, 30]]` holds 60% up to
  epoch 7, goes down in a straight line to 30% at epoch 15 and stays there, and
  `clean_end_share_refresh_every = 2` then puts every 2nd epoch back at the first share. That is
  Fizgig's default since [v8.8.1](https://github.com/shootthesound/Fizgig/blob/master/docs/RELEASE_NOTES_v8.8.1.md) ("Slide 60:7:30:15:2"), its best of eight settings on a small
  likeness dataset; with many more than about 55 images it suggests coming down from 60 sooner.
  Eval losses are computed at the last point's share in every epoch, so they stay comparable.
- `vae_dtype` is the precision the VAE encodes the training images (and decodes samples) in:
  `'float16'` (default), `'bfloat16'` or `'float32'` (what the reference pipeline uses), and
  `latent_cache_dtype` the precision the latents are cached in (default: `vae_dtype`; also `'int8_rot'`). Both are
  described, with the checks on non-finite latents, in the README's
  [VAE precision and latent cache dtype](../README.md#vae-precision-and-latent-cache-dtype); they work for
  every model. On six photos from Wikimedia Commons at about 1 MP (a shop sign with text, people,
  animals, a landscape, buildings, flowers), bfloat16 latents differed from float32 ones by
  0.8-3.1% (relative L2, cosine similarity above 0.9995), and float16 ones by 0.1-0.8%. Decoded by
  the same float32 VAE, a bfloat16 latent's image differed from the float32 latent's by 58-62 dB
  PSNR (float16: 77-80 dB), while the VAE's own reconstruction of the photos is at 27-41 dB, which
  bfloat16 moved by at most 0.05 dB. Encoding in bfloat16 took about half the time of float32
  (CPU); on a GPU float16 and bfloat16 run at the same speed. float16 is the default for its three
  extra mantissa bits, as ComfyUI also runs this VAE in float16 on NVIDIA GPUs; none of the six
  photos overflowed it. Caches written before the option were encoded in float32:
  `vae_dtype = 'float32'` keeps them, any other value re-encodes them.
- Captions are encoded with MOSS-Image's chat template, which trims the caption, and cut at
  4096 tokens (`on_caption_overflow = 'warn' | 'silent' | 'error'`).
- Checkpoints with each block's q, k and v fused into `proj.qkv` load too: the
  [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) repack (bf16, and its
  `int8_convrot` files as a quantized base for adapters) and ai-toolkit's full fine-tunes. The
  fused weights are split into the q, k and v this pipeline trains; quantized ones only in
  formats with one scale per tensor or per row (fp8, `int8_tensorwise`), other formats are refused.
  The int8 attention those `int8_convrot_attn` files ask for (`comfy_attention.config`) is not
  used: attention runs in `dtype`. Transformers ComfyUI's MOSS-Image cannot run (a `freq_dim`
  other than 256, a `rope_base` other than 10000, a head size not a multiple of 8) are refused,
  as is a checkpoint with a weight missing or a key that is not the model's, quantized or not.
  A transformer of another shape than ComfyUI detects (head size 128, `text_dim` 4096, 128
  latent channels) trains with a warning: ComfyUI's loader cannot load what it saves. So does a
  single file with other than 42 blocks, which may be truncated.
- Learning rates per part and per block, in `[model]`; each defaults to `[optimizer] lr`, and 0
  freezes what it covers:

  | key | parameters |
  |---|---|
  | `attn_lr` | the blocks' `proj.q/k/v/o`, `q_norm`, `k_norm` |
  | `ffn_lr` | the blocks' `proj.ffn_up_gate`, `proj.ffn_down` |
  | `norm_lr` | the blocks' `norm1`, `norm2` |
  | `text_refiner_lr` | `text_embedder` (the text refiner) |
  | `modulation_lr` | `time_embedding`, `shared_block_modulation`, `video_head_modulation` |
  | `embed_head_lr` | `video_embedder`, `final_norm_video`, `final_linear_video` |

  `block_lr_scale = [{blocks = '0-9', scale = 0.5}, {blocks = 41, scale = 2}]` then multiplies
  the rate of every parameter of those blocks (0-41, inclusive ranges that may not overlap).
  Adapters follow the module they adapt. Refused by name: a setting that changes nothing (a
  LoRA on the blocks has no `norm_lr`, `text_refiner_lr`, `modulation_lr` or `embed_head_lr`
  parameters; a scale on blocks whose parts are all at 0), settings that freeze everything or a
  whole pipeline stage, other `*_lr` keys (`mlp_lr`, `self_attn_lr`, ... belong to other models),
  `force_constant_lr` with any of these, and ranges past the last block. Each pipeline stage
  prints its groups and rates. The warmup, constant and linear schedules keep the ratios between
  the rates; the cosine ones end at an absolute 1e-6, so a rate below that is warned about.
  `lr_scheduler_min_ratio` (cosine and linear) ends every group at a fraction of its own rate
  instead, and then keeps the ratios too.
  A resumed run keeps the rates its optimizer saved. `--reset_optimizer_params` takes new values
  for the same groups, but also restarts the LR schedule (warmup included). Settings that change
  the groups are refused on resume unless `--reset_optimizer` starts the optimizer state afresh.
- Residual-stream penalties and outlier decay (both off by default, opt in with the tables below).
  A MOSS-Image fine-tune can pile the energy of its residual stream into a few "massive"
  channels and grow a few sparse weight outliers
  ([KohakuMossTrainer's stream-healing notes](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/concepts/stream-healing.md)
  describe it); these port its remedies. Nothing here has been tuned or shown to improve images:
  the weights below are KohakuMoss's for a 10k-step full fine-tune at lr 2e-5, and a LoRA at a
  higher lr may want other values. [Notes](note/stream-healing-implementation-plan.md).
  `examples/moss_image/moss_image_heal.toml` is the full recipe of the
  [MOSS-Image-heal](https://huggingface.co/KBlueLeaf/MOSS-Image-heal) model card (flow matching + `[teacher]`
  at weight 1.0 + the write and rms terms + `[outlier_decay]` at rate 12, cap 64 -> 16, text refiner frozen,
  AdamW 1e-5): on its probe rows the card reports a stream peak of 3,083 against the base's 58,411, no weight
  element above 64x its tensor's RMS, and a velocity cosine of 0.9983 to the base.
  `python tools/check_moss_heal.py --model <transformer dir or file> [--reference <unhealed model>]` tells you
  whether a MOSS-Image model is healed: it measures the stream peak (and float16's headroom over it), the share
  of the attention and FFN writes held by their 32 largest channels, and the largest weight over its tensor's
  RMS, prints each next to its limit and a verdict (healed / partly healed / not healed; exit status 0 only for
  healed). `--weights-only` skips the forward pass; `--inputs` (a safetensors with `latents`, `context`, optional
  `sigmas`) runs real latents and encoded prompts instead of random ones, which is what a verdict should rest
  on. The limits are rules of thumb from the recipe and the card's numbers (`--peak-limit`,
  `--write-share-limit`, `--weight-ratio-limit`), not measured on many models.

  ```toml
  [model.stream_loss.write]          # the main term
  weight = 5e-3                      # 0 turns a term off
  target = 0.5                       # required: the top-k share the hinge settles on
  anneal = 2000                      # steps the share takes to fall from 1 to target
  start = 0
  k = 32                             # channels counted as "the top"
  parts = 'both'                     # 'attn', 'ffn' or 'both'
  dilute = false                     # false: only the top channels are shrunk

  [model.stream_loss.rms]
  weight = 5e-5
  target = 1.0                       # per-sample RMS of the stream, pulled to this from both sides

  [model.stream_loss.concentration]
  weight = 1e-2
  k = 32
  dilute = true

  [outlier_decay]                    # full fine-tune only: refused next to [adapter]
  rate = 6.0                         # lambda; 0 turns it off. Scales with 1/lr: 6 at lr 2e-5, ~12 at 1e-5
  #lr = 1e-5                       # the step size the rate refers to; required unless the optimizer steps at its group's lr
  cap = 16.0                         # threshold, in units of each tensor's RMS when the run started
  cap_start = 64.0                   # 0 = cap; else the cap falls geometrically to `cap` ...
  cap_anneal = 10000                 # ... over this many steps
  warmup = 1000                      # steps over which rate ramps linearly from 0
  targets = ''                       # regex over parameter names; empty = every 2-D trained weight
  exclude = ''
  include_1d = false
  ```

  The stream terms work for LoRA and full fine-tunes alike. Per block, the top-`k` share is the
  fraction of the channel energy held by the `k` largest channels, taken over the micro-batch:
  `concentration` penalises it for each block's output, `write` for what each attention and FFN
  sublayer adds to the stream (its projection output times its gate, adapter included) with a
  hinge `relu(share - tau)^2` whose `tau` falls from 1 to `target`, and `rms` pulls each sample's
  stream RMS to `target`. Training batches only; eval losses and `--test_sample` are the plain
  flow loss. They need `compile = false` and `k` no larger than the model width. The step logs
  `train/flow_loss`, `train/stream_penalty` (`train/loss` is their sum), each term's value, the
  write shares (`train/write_share_attn`, `train/write_share_ffn`) with their target, and
  `train/stream_rms`. With a penalty on, `train/loss` (and the epoch loss) includes it while the
  evaluation loss is the flow loss alone, so compare `train/flow_loss` with the evaluation loss.
  The penalty adds a per-block write tap that keeps a block-sized tensor per sublayer when
  `activation_checkpointing` is off; leave checkpointing on for a full fine-tune.

  `outlier_decay` shrinks each targeted weight after the optimizer step by
  `lr * rate * sign(w) * relu(|w| - cap * r0)`, with `r0` the tensor's RMS in the weights the run
  started from (a resumed run takes it from `transformer_path` again, so keep that path). The
  decay is far below one bf16 step, so bf16 weights are updated with stochastic rounding (computed
  in fp32; an element the decay does not touch stays bit-identical), seeded by `seed` and the step
  so that data-parallel replicas stay identical. It logs `train/outlier_over` (elements above the
  cap) and `train/outlier_max` (the largest `|w| / (cap * r0)`).
  It works with every optimizer of the project. `lr` in the formula is the learning rate of the weight's
  group (the size of the optimizer's own step) for `adamw`, `adamw8bit`, `adamw_optimi`, `stableadamw`,
  `sgd`, `adamw8bitkahan`, `offload` and `genericoptim` without `automagic`. Any other optimizer (Prodigy,
  Automagic, `genericoptim` with `automagic`, and every `pytorch_optimizer` class such as Lion, Adan or SOAP)
  steps by something else, so set `[outlier_decay] lr`: the decay then uses
  `lr * (the group's learning rate now / the largest learning rate any decayed group started at)`, so warmup
  and the cosine or linear decay still shape it, a part with a per-part learning rate (`attn_lr` and the like)
  decays in proportion to it, a frozen part (rate 0) does not decay, and only the size comes from `lr`; give it the learning rate you
  would give AdamW for the run (rate 12 at lr 1e-5 is a time constant of 8.3k steps). The CPU-offload
  optimizer's host copy of each weight is decayed and copied over the device weight, so both hold the same bits. Refused by name: optimizers that
  keep a second copy of the weights the decay cannot reach or rebuild the weights from a stored starting point
  (schedule-free, Lookahead, Ranger, Ranger21, TRAC, SafeFP16Optimizer, MADGRAD, DAdaptAdaGrad, DAdaptSGD, FTRL), optimizers that take two gradient passes (SAM and its variants) or update during backward
  (LOMO, AdaLOMO), and `gradient_release`. A step with `lr * rate` above 1 is refused, and the run stops at
  startup if `targets` / `exclude` match no trained parameter on any stage.
- Settings from KohakuMossTrainer's recipes. `examples/moss_image/moss_image_lora_kohakumoss.toml` and
  `moss_image_full_kohakumoss.toml` write its base LoRA (rank 32, AdamW 1e-4, cosine to 10%) and full
  fine-tune (Muon + Adam 5e-5, cosine to 10%, EMA 0.9999, the last block's q/k norm decaying toward 1)
  recipes as diffusion-pipe configs, each line saying which number is KohakuMoss's and what differs
  (the batch, the weight-decay exemptions, Muon's details, and for the full fine-tune the engine). The generic options they use are in
  [training-options.md](training-options.md): the non-finite step guard, weight decay toward the starting
  weights, the cosine floor and LoRA+. MOSS-Image also has:

  ```toml
  [teacher]                          # distillation toward the model the run started from
  loss_weight = 0.5                  # 0 or absent: off. loss = data loss + lambda * loss(v, v_starting_model)
  shape = 'constant'                 # or 'sigmoid' (t_mid, width): weight the noisy end more
  decay = 'none'                     # or 'linear' / 'cosine' with decay_steps
  references = false                 # true: also on batches with reference images, for a teacher trained with them
  ```

  With one stage an adapter's teacher is the same blocks with the adapter switched off (one extra forward
  per micro-batch) and a full fine-tune keeps a frozen copy of the starting model on the GPU (about 10 GB in
  bf16). With `pipeline_stages > 1` the teacher is a frozen copy split over the stages as a second, forward-only pipeline. It
  runs in the text-encoder layer so activation checkpointing does not repeat it, for training batches only;
  refused with `compile`, `blocks_to_swap` and unknown keys. The step log gets `train/flow_loss`,
  `train/teacher_loss`, `train/distill_loss` and `train/distill_lambda`. No image-quality benefit has been measured.
- float16 compute, as in the MOSS-Image-heal card's run (fp32 master weights, fp16 compute). `dtype` is how the
  weights are stored and `compute_dtype` what the layers compute in (default: `dtype`); every layer casts its
  weight to the compute dtype per call, so a full fine-tune stores `dtype = 'float32'` and computes in
  float16 (or bfloat16):

  ```toml
  [model]
  dtype = 'float32'                  # full fine-tune: the master weights; the optimizer state is float32 too
  compute_dtype = 'float16'          # 'bfloat16' | 'float16' | 'float32'
  fp16_fix = 'online'                # 'none' (default) | 'online'
  #fp16_fix_scale = 0.0625           # the factor c the residual stream is carried at, in (0, 1]

  [loss_scale]                       # optional with compute_dtype = 'float16'; these are the defaults
  init_scale = 65536.0
  growth_factor = 2.0
  backoff_factor = 0.5
  growth_interval = 2000             # clean steps in a row before the scale grows
  min_scale = 1.0
  ```

  float16 has less range than bfloat16, which costs two things, and each has its remedy. The gradient of a
  diffusion loss underflows in a float16 backward pass, so the loss is scaled up before `backward()` and the
  gradients are divided by the same dynamic scale before the clipping, the norm and the optimizer step
  (`[loss_scale]`, `utils/loss_scale.py`). The logged loss is the loss itself. A step whose gradient has a
  NaN or inf drops, the scale is halved, and after `growth_interval` clean steps it doubles again; the
  dropped step changes no weight, optimizer state or learning-rate-schedule step, and counts towards
  `nonfinite_patience` only once the scale is down to `min_scale` (the step guard, `skip_nonfinite_steps`,
  is switched on for you; `skip_nonfinite_steps = false` is refused). The log gets `train/loss_scale` and
  `train/loss_scale_overflows`, the scale is kept in the checkpoint, and every rank decides from the same
  gradient norm, so the scales never differ. The second cost is the residual stream: the Base and SFT weights
  carry values up to about 62,000 in it, against float16's 65,504. `fp16_fix = 'online'` carries the stream
  at `fp16_fix_scale` (1/16) of its size without touching a weight: the stream's only readers are RMSNorms,
  which do not see the scale of their input except through their eps, so the embedders' outputs and the
  gates of every block's attention and FFN write are multiplied by `c` and every stream norm's eps by `c^2`
  ([KohakuMoss's `FP16_FIX = "online"`](https://github.com/KohakuBlueleaf/KohakuMossTrainer)). The function,
  the loss and every gradient are unchanged (the tests check this in float32 to rounding, and the stream
  penalties see the stream at its true size); the weights and the optimizer steps keep their scale, which is
  why this is the online fold rather than a fold written into the weights. A healed model (the
  stream peak far below 65,504, such as MOSS-Image-heal) needs no fold: leave `fp16_fix = 'none'`, which
  prints a reminder about the Base and SFT weights. The fold is applied each time the model loads (never
  written to a save, which holds the original weights), so a run that loads a save of a fold-trained model
  needs `fp16_fix = 'online'` again, as does sampling it in float16 elsewhere. float16 *storage* (`dtype =
  'float16'`) is only for an `[adapter]` over a frozen base, whose own weights then train in float32 by
  default; a full fine-tune refuses it, since float16 holds the small updates badly. `[fp8_training]` is
  refused with float16 compute, as are `gradient_release` (the gradients must exist at the step to unscale
  them), `type = 'offload'` (the host optimizer copies each gradient during backward, before it is unscaled),
  an explicit `[adapter] dtype = 'float16'` (float16 gradients cannot be unscaled without flushing the small
  ones), and `--nan_check` (it would stop at an overflow the scale handles). And `compute_dtype` and `fp16_fix` are refused on every other model (`[loss_scale]` without float16 compute is ignored with a warning).
  Not measured against bfloat16 on image quality or speed.
- `merge_adapters` also takes ai-toolkit's MOSS-Image LoRAs, which adapt the fused `proj.qkv`
  (ComfyUI, diffusers `transformer.` and kohya `lora_unet_` names): each of q, k and v gets the
  LoRA's A and its third of B, which is exact. Fused LoKr/LoHa/DoRA cannot be split and are
  refused, as is an adapter with a key that matches no weight (the error names the file's keys).
- `--test_sample` uses the reference pipeline's sampler: 50 Euler steps over its snapped
  shift-5 sigmas, CFG 3 whose negative branch skips block 22, and optional skip-layer guidance.
  Each setting is a `sample_*` key in `[model]` (see the LoRA example).
- Saves (of the released MOSS-Image shape): LoRA/LoKr adapters load in ComfyUI with the standard
  LoRA loader on top of any MOSS-Image diffusion model, the bf16 files and Comfy-Org's fused and int8 ones alike (ComfyUI
  maps the q, k and v adapters onto a fused `proj.qkv`). A full fine-tune saves a diffusers
  transformer directory (`config.json` + `diffusion_pytorch_model.safetensors`). That directory is
  a `transformer_path` here and a diffusers `MOSSImageTransformer`, and its safetensors file loads
  in ComfyUI's Load Diffusion Model node.
- In ComfyUI, sample with the model as it loads, or with `ModelSamplingAuraFlow` to change the
  shift. Do not use `ModelSamplingSD3`: it hands the model sigma x 1000, while ComfyUI's
  MOSS-Image takes sigma itself, and the images come out broken.
- ComfyUI's MOSS-Image text encoder does not cut prompts at 4096 tokens as training does; keep
  prompts within that length in ComfyUI.

### Reference images (MOSS-Image)
A `[[directory]]` with `control_path` trains MOSS-Image to make the target image from a prompt and reference images: an
image to edit, a character or subject, a style, several of them at once. A directory without `control_path` trains text
to image, and one dataset can hold both kinds; each batch is of one kind, with one number of `control_path` keys.
```toml
# dataset.toml
[[directory]]                              # text to image
path = '/data/images'

[[directory]]                              # the target images; the captions are the instructions
path = '/data/edit/target'
control_path = '/data/edit/source'         # Picture 1, the same file names as the targets
control_path_2 = '/data/edit/subject'      # Picture 2 (optional), then control_path_3, ...
allow_missing_controls = true              # an image may lack its Picture 2, 3, ...
```
Examples: [LoRA with references](../examples/moss_image/moss_image_reference_lora.toml) and its
[dataset](../examples/moss_image/moss_image_reference_dataset.toml), and a
[full fine-tune on 15M images and 1M reference samples](../examples/moss_image/moss_image_full_mixed_8xb200.toml),
also in two stages: [512 x 512](../examples/moss_image/moss_image_full_mixed_stage1_512.toml), then
[1024 x 1024](../examples/moss_image/moss_image_full_mixed_stage2_1024.toml).
Parquet and Arrow tables with a `control_image` column work as well.

MOSS-Image was not released with a reference mode. The layout is the one ai-toolkit trains and ComfyUI runs: no weight
is added, and a model or LoRA trained here is used in ComfyUI with the node Text Encode MOSS-Image Edit,
`edit_format = 'ai-toolkit'`, for the prompt and the negative prompt. The forward pass is tested against ComfyUI's with tiny
models on the CPU; nothing here has run on a GPU or with the released weights yet, and no result was judged by eye.
- The references' latents run through the same blocks at noise level 0 and attend only to each other; the text and the
  image attend to them too (`index_timestep_zero_isolated`). They do not depend on the image being made, so a sampler
  computes them once.
- The text encoder sees them too, each scaled to 384 x 384 pixels of area, in front of the caption as
  `Picture 1: ... Picture 2: ...`. Captions can name them that way ("the dress of Picture 2 on the woman of Picture 1"). A
  picture that an image lacks leaves no gap: the ones after it move up a number.
- Size: every reference is scaled, up or down, to the pixel area of the target's bucket, keeping its own aspect ratio and
  without a crop; its sides are rounded to multiples of 16 (smaller when `max_reference_tokens`, below, asks for it). The node uses the pictures at the size they come in, so
  **scale them to the area of the image you make first** (ComfyUI's Scale Image to Total Pixels), or the model sees
  sizes it was not trained on.
- `max_reference_images` in `[model]` (default 10, at most 20) is how many `control_path` keys a directory may have. Above
  10 a warning says that the node has ten inputs only.
- `max_reference_tokens` in `[model]` (default 20480, the number Ideogram 4.6 accepts; `0`: no limit) is how many tokens
  the references of a sample may have together. A token covers 16 x 16 pixels (Ideogram's 32 x 32), so at 1024 x 1024 up to
  five references keep the target's area. With more, all of the sample's are scaled down alike: six get the area of about
  928 x 928 each, ten of about 720 x 720. The start-up log says it for each `[[directory]]` it applies to. `--test_sample` and
  `[preview]` do the same; in ComfyUI scale the pictures to that size yourself. A changed value makes the cached latents again
  of the directories and buckets where it changes a size, and only of those.
- Cost: a reference has about as many tokens as the target, at 1024 x 1024 4096 each, all kept for the backward pass. They
  attend to each other, which grows with the square of their number: use a smaller `micro_batch_size_per_gpu` for a dataset
  with many of them, or a lower `max_reference_tokens`.
- Caption dropout keeps the pictures: a dropped caption is the empty prompt with its pictures, which is what the node's
  negative prompt is.
- Text embeddings: with references in any dataset (eval included) and `cache_text_embeddings = false`, the encoder
  is loaded with its vision tower (about 0.9 GB more), and prompts with and without pictures are encoded together. `text_encoder_path` must then be a complete Qwen3.5-9B. `cache_text_embeddings = true` caches them, for the
  directories with references under a cache key of their own; the caches of the others stay as they are.
- `cache_latents` works either way. `random_flip` is ignored in a directory with references.
- `[teacher]`: a batch with references has no teacher term, since the released model cannot follow references. The loss of
  the text-to-image batches is what holds the model near it; `train/distill_loss` is averaged over those batches. With
  references in every training directory the table is ignored with a warning. If the teacher was itself trained with
  references (you continue from such a model, `path` names one, or `merge_adapters` merges a reference LoRA), set
  `references = true` in `[teacher]`: the term is then on every batch, and the teacher sees the pictures too.
- Samples of a micro batch with other caption lengths or other reference sizes run together (`[model] packed_attention`, on by
  default, README "Batches of several caption lengths"): padded, with the padding left out of the attention, as long as it is
  at most 25% of the real tokens. With `packed_attention = false` a block runs once per caption length and set of picture sizes.
- `[zero] stage = 3`: every GPU has to call a block equally often, so for each batch the GPUs agree on the most calls any of
  them needs to keep its padding within that; with `packed_attention = false` the samples run one by one.
- With `reuse_metadata_cache = false`, one image directory cannot be listed both with and without its references (they
  would share one cache; the run stops and says so). The default, `true`, allows it.
- `[fp8_training]`: `text_encoder = true` leaves the vision tower in its dtype. `attention = true` keeps separate scales for
  the pass over the references and for the calls that read them.
- `--test_sample`: `sample_reference_images = ['a.png', 'b.png']` in `[model]` are Picture 1, 2, ...; the image keeps the
  size asked for.

### Layout (JSON) captions
A caption file can hold a MOSS-Image layout prompt instead of text: the JSON object its prompt
compiler (`skills/moss-image-prompt-enhancer/scripts/compile_prompt.py` in
[OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image))
writes, with boxes in pixels of the original image (`yxyx`, origin at `(height // 2, width // 2)`).
The compiler's output is compact JSON, which is the form the model was trained on:
```
{"summary":{"caption":"A poster for a jazz night"},"items":[{"label":"text","caption":"The title in gold capitals","text":"JAZZ NIGHT","bbox":[-300,-200,-150,200]}],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}
```
Detection is per caption: a file whose whole text parses as a JSON object is a layout caption,
and anything else is a plain caption with every caption option as usual. For layout captions:
- the boxes are rewritten for each bucket: following the centre crop and resize the image gets,
  with the compiler's rounding (top/left edges floored, bottom/right ones ceiled), clipped to the
  crop, and an item whose box is cropped out entirely is dropped. A box outside the image is an
  error naming the file. Each bucket caches its own embedding of the rewritten text, so one
  image at several resolutions gets the right boxes at each. The rewritten captions are kept
  with the cache, so later launches read no image headers; `--regenerate_cache` rewrites them
  again (for an image replaced under the same name).
- `caption_prefix` goes into `summary.caption`. A caption without one is an error naming the
  file.
- tag shuffling, tag dropout, multiline splitting and non-Latin line removal skip them, because
  they would break the JSON. Caption dropout still applies.
- the rewritten text keeps the file's own JSON formatting (compact, ComfyUI's `indent=2`, or
  another `json.dumps` style; anything else comes out compact), and a caption that needs no
  change is used exactly as written.
- with `cache_shuffle_num`, the variants of a layout caption are all the same text; it is encoded
  once and every variant gets that embedding (whatever `caching_batch_size` is: the most recent
  256 MB of embeddings are remembered while caching).

MOSS-Image's technical report (appendix C.3) stores boxes normalized to 0..1000 as
`[y1, x1, y2, x2]` (origin at the top left) and trains the model on three representations of
them: normalized, absolute pixels and pixels from the image centre. So a layout caption may be
written in either of two spaces, detected per caption:
- `bbox_coord_space = "abs_centralized"` with `bbox_format = "yxyx"`: the compiler's centred
  pixels, as above.
- boxes in 0..1000, with no `bbox_coord_space`/`bbox_format` keys (the form of the report's
  Figure 6) or with `"bbox_coord_space": "normalized_1000"` and `"bbox_format": "yxyx"`. A box
  outside 0..1000 is an error naming the file. Boxes under `items` (summary/items schema) and
  under `elements` (scene/element schema, whose description is `gen_brief`, where
  `caption_prefix` goes) are rewritten.

Any other `bbox_coord_space` or `bbox_format` is refused. A caption with no marker keys is read as
normalized, so a centred caption without its markers fails on its negative coordinates.
`model.layout_bbox_space` in the training config chooses what a normalized caption becomes:
```toml
[model]
layout_bbox_space = 'as_written'    # default: it stays in 0..1000, rewritten for each bucket
#layout_bbox_space = 'abs_centralized'  # it becomes centred pixel boxes of the bucket, with the
                                         # compiler's marker keys (the form the MOSS-Image USERGUIDE
                                         # recommends; the report found it generalizes better to
                                         # resolutions not seen in training)
```
Captions already centred are never converted. Mixed data works: each caption is handled by its own
space. Normalized boxes with a marker the report does not name are not guessed at.

A one-line notice per directory reports how many images have layout captions. Ideogram4 uses
the same mechanism for its JSON prompts (ComfyUI's Build JSON Prompt (Ideogram) schema: boxes are
`[ymin, xmin, ymax, xmax]` in 0..1000, a zero-height or zero-width box is allowed, and
`caption_prefix` goes into `high_level_description`, which it becomes when the prompt has none).
Its captions keep their formatting the same way: a compact caption
(`json.dumps(..., separators=(",", ":"), ensure_ascii=False)`) stays compact, and one written by
ComfyUI's Convert Dictionary to String stays in that node's form, which is what ComfyUI sends at
inference. This feature changes the metadata cache key of both models, so their metadata is
rebuilt once; the text embeddings of plain captions are reused.

## Iris-3B
[Iris-3B](https://github.com/speridlabs/iris-3b) is a 3B pixel-space diffusion transformer: no VAE,
the model predicts a rectified-flow velocity directly over RGB pixels. The text encoder is the
Qwen3-VL-4B language stack, read through twelve of its hidden layers. The Iris repository is
vendored as the `submodules/iris-3b` submodule (`git submodule update --init --recursive`) and
its own model code is used unchanged.
```
[model]
type = 'iris'
# Local directory with model.safetensors + config.yaml, or a Hugging Face repo id.
transformer_path = 'speridlabs/iris-3b'
dtype = 'bfloat16'
```
Example configs: [LoRA](../examples/iris/iris_3b_lora.toml),
[full fine-tune](../examples/iris/iris_3b_full.toml), [dataset](../examples/iris/iris_3b_dataset.toml).

LoRA, LoKr, OPLoRA and full fine-tuning are supported, as are block swap (adapters only, also
with on-the-fly text encoding), pipeline parallelism (any stage split), activation checkpointing
(reentrant, non-reentrant or `'unsloth'`), `compile`, eval, masks, batch fill, `merge_adapters` and
`--test_sample`. Edit/control datasets are not (Iris is text-to-image), nor are Iris's `depth/` and
`upscaler/` checkpoints (refused at load). `merge_adapters` takes diffusion-pipe Iris adapter save
directories (or the `adapter_model.safetensors` inside one), LoRA or LoKr; with an fp8
`transformer_dtype` they are merged first and the trunk is cast afterwards.

Differences from Iris's own training recipe worth knowing:
- Caption dropout: Iris trains with 10% of captions dropped for classifier-free guidance.
  diffusion-pipe's default is 0, so set `caption_dropout_rate = 0.1` in the dataset config (as the
  example does) unless you never sample with CFG. The dropped caption encodes exactly like
  Iris's empty-prompt null, cached or not.
- EMA: Iris trains with EMA (decay 0.9999) and the released weights are the EMA. diffusion-pipe's
  EMA is off by default; set `ema_decay = 0.9999` (top level, see the main example config) and
  each save also writes `<save dir>/ema/`, a complete Iris checkpoint (`model.safetensors` +
  `config.yaml`, usable as `transformer_path` or by Iris's sampler) or adapter directory.
  Iris updates its EMA every optimizer step, on the GPU. For a 3B full fine-tune the fp32
  average takes 12 GB, plus a 6 GB pinned buffer it averages from in a background thread (6 GB
  in all with `ema_dtype = 'bfloat16'`, stochastically rounded and updated on the GPU): keep
  `ema_device = 'cpu'` and use e.g. `ema_update_every = 10`, since each update's host<->GPU
  copies still take GPU time (about 0.3-1 s for 3B weights). With an adapter none of this
  matters: update every step, on either device.
  `ema_init_path` starts the average from a saved EMA (e.g. a previous run's `<save dir>/ema/`)
  instead of the starting weights, for continuing from that run's raw weights; it must be a save of
  the same model and adapter settings (every trained parameter, same shapes) or training stops
  with an error. A resumed run takes its checkpoint's average instead.
- Optimizer: Iris trains with Muon + AdamW (betas 0.9/0.95, no weight decay, gradient clipping
  0.5, fp32 master weights). The examples use diffusion-pipe's usual `adamw_optimi` in bf16 with
  Kahan summation, which suits fine-tuning; any diffusion-pipe optimizer works.
- `flux_shift`, `sigmoid_scale` and `text_encoder_fp8` are refused rather than ignored: use
  `shift_law`, `logit_std` and `cache_text_embeddings` instead.

With `cache_text_embeddings = false` the Qwen3-VL-4B text encoder (about 8 GB in bf16) lives on
the first pipeline stage's GPU but is not counted by `partition_method = 'parameters'`; with more than one
pipeline stage, use `partition_method = 'memory'` (it counts the encoder), or give stage 0 fewer layers with
`partition_method = 'manual'` / `partition_split`, if it runs out of memory, or cache the embeddings. `train/repa_loss` is the mean over the step's
micro-batches and data-parallel ranks, whichever stage REPA runs on.

All `[model]` options:

| Key | Default | Meaning |
|-----|---------|---------|
| `transformer_path` | `speridlabs/iris-3b` | Directory with `model.safetensors` (+ `config.yaml`), a bare `.safetensors` file, or an HF repo id. Keys may carry a `model.diffusion_model.`/`diffusion_model.`/`transformer.`/`net.` prefix. A bare file with no `config.yaml` beside it uses Iris's default config, which is the iris-3b one. |
| `text_encoder_path` | `text_encoder.pretrained` of the checkpoint config | Qwen3-VL-4B as an HF repo id, a Transformers directory, or a single `.safetensors` file (full VLM or text tower only, any of the `model.language_model.`/`language_model.`/`model.` prefixes; the vision weights are ignored; bf16/fp32, not scaled fp8). |
| `text_encoder_config_path` | bundled `configs/qwen3_vl_4b_instruct` | Only for a single-file `text_encoder_path`: directory (or repo id) with the Qwen3-VL `config.json` and tokenizer files. |
| `dtype` | — | Base dtype. |
| `transformer_dtype` | `dtype` | Dtype of the 2-D trunk weights. Embedders, text adapter, modulation cores, pixel head and 1-D tensors stay in `dtype`. An fp8 value requires an `[adapter]` (refused for a full fine-tune). |
| `cache_pixels` | `false` | `false`: images are decoded and resized in the DataLoader workers each step, nothing is cached. `true`: resized pixels are cached as uint8 like any other model's latents. |
| `cache_text_embeddings` | `false` | `false`: captions are tokenized per step and encoded on the GPU inside the pipeline (caption augmentation stays per-step). `true`: embeddings are cached once, trimmed to real tokens (still ~60 KB per token). |
| `max_text_length` | checkpoint `text_encoder.max_length` (300) | Token budget of the caption including the chat-template suffix. Must be ≤ `model.text_len`. Iris attends to pad text positions, so a different value changes outputs even for short captions (a warning is printed); it is written to the exported `config.yaml`. |
| `text_encoder_dtype` | checkpoint `text_encoder.dtype` (`bfloat16`) | Dtype the Qwen3-VL decoder is loaded and run in (`bfloat16`/`bf16`, `float16`/`fp16`, `float32`/`fp32`), also during on-the-fly encoding. |
| `on_caption_overflow` | checkpoint `text_encoder.on_caption_overflow` (`warn`) | A caption longer than `max_text_length`: `warn` (truncate, say so once), `silent` (truncate) or `error`. |
| `text_encoder_attn_implementation` | checkpoint config | `attn_implementation` for the Qwen3-VL decoder. |
| `attn_backend` | checkpoint config (`sdpa`) | Iris attention backend for training: `sdpa`, `torch_flash`, `torch_cudnn`, `fa3`, `fa4`. A forced kernel runs the trunk and pixel blocks; the text adapter, whose attention is always masked, stays on `sdpa`. Not written to the exported `config.yaml`. The shared `[model] attention` key sets it too (`'flash3'` is `fa3`, `'flash4'` is `fa4`; see README "FlashAttention"); both set to different kernels is an error. |
| `allow_cudnn_attention` | `false` | Let PyTorch's `sdpa` use its cuDNN attention kernel. Off by default: on H200 (torch 2.12, cuDNN 9.20) its backward gives NaN gradients for some real samples where flash and math are finite. `attn_backend = 'torch_cudnn'` still forces it. |
| `timestep_sample_method` | checkpoint `flow.timestep_sampler` (`logit_normal`) | `logit_normal` or `uniform`. |
| `logit_mean`, `logit_std` | checkpoint `flow` config | Logit-normal parameters. |
| `min_t`, `max_t` | `0`, `1` | Bounds on the shifted noise level σ' the model is trained at, the same meaning as for Wan: the sampler is truncated to that range, keeping its shape. With `shift_law` they apply after each batch's shift. |
| `shift` | checkpoint `flow.shift` (4.0) | Flow shift for training and sampling; a full fine-tune writes it to the exported `config.yaml`. An adapter does not store it: pass the same value to the merge tool with `--shift`. |
| `shift_law` | checkpoint `flow.shift_law` (`none`) | `none`, `sd3` or `flux`: scale the shift with each batch's image token count (base `flow.shift_base_tokens`). Merge tool: `--shift-law`. Iris's own `scripts/sample.py` uses `flow.shift` as is and ignores the law, so pass it the shift for your sampling resolution. |
| `text_adapter_lr` | optimizer `lr` | LR of `y_embedder` + `y_pos_embedding` (full fine-tune). `0` freezes them. |
| `pixel_head_lr` | optimizer `lr` | LR of `pixel_embedder`, `pixel_blocks`, `final_layer` (full fine-tune). `0` freezes them. |
| `adapter_target_modules` | `['MMDiTBlock', 'SingleStreamBlock']` | Block classes whose Linear layers get the adapter. |
| `sample_steps` | `100` (Iris's sampler default) | Steps for `--test_sample`. |
| `repa_weight` | `0` | REPA alignment loss weight. `0` disables REPA entirely. |
| `repa_layer` | checkpoint `model.repa_layer` (10) | 1-based block whose output is aligned. |
| `repa_lr` | optimizer `lr` | LR of the REPA projector. |
| `repa_projector_path` | — | Initial projector weights (`.safetensors`). Without it, a `repa.*` projector stored in the base checkpoint is used, then a `repa_projector.safetensors` beside it (what a full fine-tune here saves), else a fresh one. |
| `repa_variant`, `repa_teacher_source`, `repa_teacher_hub`, `repa_teacher`, `repa_teacher_weights`, `repa_teacher_dim`, `repa_proj_hidden_dim`, `repa_teacher_image_size`, `repa_teacher_patch_size`, `repa_teacher_match_student`, `repa_spatial_norm_gamma` | Iris `RepaConfig` defaults (DINOv2 ViT-B/14 via torch hub) | Passed through to `iris3b.repa.REPALoss`. Rank 0 downloads the teacher first, the other ranks then load it from the cache. Training stops with an error if the teacher cannot be loaded. |

With the default on-the-fly pixels, a DataLoader worker decodes the images of a batch in
`media_decode_threads` threads (top level; default: the CPUs per GPU process less one, divided by
`dataloader_workers`, 8 at most). Top-level `dataloader_workers` (default 1, or the number of `pipeline_stages` up to 4) sets how many such
workers each GPU process has; more of them help where one worker's 8 threads are too few. The noise and
the padded captions are made on the GPU ([README](../README.md#where-a-batch-is-prepared)), not by the workers.

Starting from an Anima dataset cache: Iris keeps its own cache in `<path>/cache/iris/` (under `cache_path` when set), so its
first run scans the dataset again (every file, image header and caption). On a very large
dataset that Anima or Anima refiner already scanned, the scan can be skipped:
```
python tools/inherit_metadata_cache.py --dataset dataset.toml --dry-run      # report only
python tools/inherit_metadata_cache.py --dataset dataset.toml --check-all    # do it
```
The tool copies Anima's source metadata snapshot (file paths, masks, raw captions, aspect-ratio
buckets; hard links where possible) into Iris's cache. Caption settings, grouping and iteration
order are then built by Iris's own code from that snapshot on its first run. It refuses (and Iris
scans normally) unless the bucketing settings are identical to the ones Anima was cached with
(resolutions or size_buckets, ar buckets, frame_buckets, mask/control paths, shuffle_metadata),
the dataset is images only, and the recorded files still exist with unchanged sizes
(`--check-all` stats every file instead of a sample; recommended, since Iris opens the images
during training). The Anima cache is only read. See `--help` for other donor/target models.

With `reuse_metadata_cache = false` (the legacy `metadata/` cache, loaded without a scan only
under `--trust_cache`) the tool copies Anima's legacy `metadata/` instead: the file list, grouped
metadata and grouping keys, so `train.py --trust_cache` with Iris loads them directly. Those hold
captions already processed (prefix, shuffle variants, tag dropout), so on top of the checks above
the tool refuses unless Anima's recorded caption settings equal Iris's and its buckets and masks
are Iris's. Run it with the same dataset config Iris trains with, and add
`--cache-text-embeddings` if Iris's training config sets `cache_text_embeddings = true`: with
`cache_shuffle_num` or tag dropout, a model that caches no text embeddings augments captions every
step and so needs metadata Anima (which caches them) did not write. Anima metadata written before
caption settings were recorded (`caption_settings*.json` absent) is refused too. An existing Iris
`metadata/` is kept unless `--force`, which moves it aside as `metadata.replaced_<time>`.

On Kubernetes / shared volumes (NFS, CephFS, EFS, Filestore, Azure Files): run the tool once, as
a Job or from one pod, before the training pods start, with the volume mounted at the same
mountPath Anima trained with: the snapshot records absolute file paths, so a different mount
point is refused as "files no longer exist". Where hard links are refused (SMB shares, donor and
target cache on separate mounts, a donor cache owned by another UID) the snapshot is copied
instead. If two pods run it at once, the one that finishes second keeps the first one's snapshot;
do not put `--force` in an initContainer, since every pod start would publish a new generation.
`--threads` (default 32) sets the parallel existence checks of `--check-all`; raise it on network
storage. The tool publishes by renaming a directory: mountpoint-s3 cannot rename at all, and
gcsfuse renames directories only on hierarchical-namespace buckets or with `--rename-dir-limit`.

A NaN loss: `python tools/iris_nan_check.py --config <training config>` runs the run's own model,
dtype, text encoder and a few dataset images on one GPU and stops at the first non-finite value:
in the checkpoint, the text embeddings, a named layer of the forward pass, a gradient, or the
weights after one of `--steps N` optimizer steps (full learning rate, the config's optimizer).
In the real (multi-GPU) run, `train.py --nan_check` does the same checks on every rank and stops
at the first non-finite layer output, gradient, loss or weight, naming the step, rank and batch
images. A NaN gradient that first appears inside a block's attention while its forward was finite
points at the attention kernel: `python tools/sdpa_probe.py --batch-size <micro batch>` checks
every PyTorch attention kernel at the run's shapes, and `[model] attn_backend` selects one that
passes (`'torch_flash'`, `'torch_cudnn'`, `'fa3'`; default `'sdpa'` lets PyTorch pick).

Saving:
- Full fine-tune writes Iris's own layout: `model.safetensors` (IrisDiT keys) + `config.yaml`,
  readable by `iris3b.sampling.load_for_inference` and Iris's `scripts/sample.py`, and usable as
  `transformer_path` again. With REPA the projector goes to `repa_projector.safetensors` beside it.
- LoRA/LoKr write `adapter_model.safetensors` with `diffusion_model.`-prefixed keys plus
  `adapter_config.json` (REPA projector, if any, in `repa/`). Fold one into the base weights with
  `python -m tools.iris_merge_adapter --model speridlabs/iris-3b --adapter <save dir> --output <dir> [--strength 1.0] [--shift S --shift-law L] [--max-text-length N]`
  (the last three only if the training config changed `shift`, `shift_law` or `max_text_length`),
  which writes the same layout as a full fine-tune.

fp8 `transformer_dtype` is untested and not listed as supported.


### Iris-3B Turbo: distilling your fine-tune
[Iris-3B Turbo](https://github.com/speridlabs/iris-3b#iris-3b-turbo) samples in 4 steps with no
CFG. Iris's TDM distillation trainer ships in the submodule, and diffusion-pipe wraps it so a
model you trained here can be distilled the same way: a prompts file built from your training
captions (`tools/iris_turbo_prompts.py`), a launcher with checks, safe restarts and checkpoint
pruning (`tools/iris_turbo_distill.py`), stage configs for 8 GPUs, a one-command script and a
Kubernetes Job (`examples/iris/turbo/`). For a single GPU, `tools/iris_turbo_lora.py` distills
into a LoRA instead. Both take a normal diffusion-pipe config with a `[turbo]` table, started
with `train.py` (`[adapter]` makes it a LoRA). See [Iris-3B Turbo](iris_turbo.md) for the full guide:
```
deepspeed --num_gpus=1 train.py --deepspeed --config examples/iris/turbo/iris_3b_turbo_lora.toml
deepspeed --num_gpus=8 train.py --deepspeed --config examples/iris/turbo/iris_3b_turbo_stage1.toml
```
Distill a fine-tune of the base model rather than fine-tuning `iris-3b/turbo` itself: training
erodes Turbo's few-step sampling, and diffusion-pipe warns when it loads a Turbo checkpoint.


## Beers
[Beers](https://github.com/ernie-research/Beers) (Cheers-V2, checkpoints `ernie-research/Beers-base`, `Beers-CPT`,
`Beers-SFT`) is a Qwen3-VL language model that also draws: there is no VAE and no separate text encoder. The picture is
16 x 16 patches of RGB pixels (768 values per patch); the ViT of Qwen3-VL reads the noisy patches, the language model
processes them next to the text, and two small heads (a low one on the language model's width, a high one on the ViT's,
joined by a gate) predict the clean pixels (x0). The same network answers questions about images and writes text, so one
run can train three things:

1. text to image (stages 1 to 4 and SFT of Beers),
2. image understanding, chat and plain text (the language-model loss on the answers),
3. image editing (one or more reference images and an instruction, one target).

```
[model]
type = 'beers'
# A Beers checkpoint (folder or Hugging Face id), a fine-tune diffusion-pipe saved, or a dense Qwen3-VL folder
# (2B / 4B / 8B / 32B): the pixel heads of a plain Qwen3-VL start new.
transformer_path = 'ernie-research/Beers-SFT'
dtype = 'bfloat16'
```
Example configs ([examples/beers](../examples/beers)): [LoRA](../examples/beers/beers_lora.toml),
[full fine-tune on 8 GPUs with pipeline stages](../examples/beers/beers_full.toml), [stage 1 heads only from a plain
Qwen3-VL](../examples/beers/beers_stage1_heads.toml), [dataset with the three kinds](../examples/beers/beers_dataset.toml).
To try a trained model: [`tools/beers_inference.py`](#inference).

Supported: LoRA, LoKr, DoRA, OPLoRA and full fine-tuning; all of `[fp8_training]` (Linear layers of the language model and
the ViT, and attention; the heads, the time embedders and the mergers stay bf16); FlashAttention-3/4 (`attention`);
buckets; block swap (adapters only, the language model's blocks); per-component learning rates; eval (every prompt kept, the same instruction each time); `--test_sample`;
pipeline parallelism (any split), data parallel, multi-node. Beers takes pixels and text as they are, so latents and text
embeddings are never cached; `cache_latents`, `cache_text_embeddings`, `vae_path`, `flux_shift`, `sigmoid_scale` and the
other keys that cannot apply are ignored with a warning naming them.

FlashAttention-3/4 and fp8 attention take the calls they can: the ViT's attention (one image at a time, no mask) goes
through them, but the language model's attention has a mask that is not causal (images are read in both directions, an
edit's noisy copy is hidden from what follows it) and only a batch without images (plain text) is causal, so the other calls
run PyTorch SDPA and are counted in the startup report.

### Data
- Text to image: image files with a `.txt` caption, as for any model.
- Editing: `control_path` (and `control_path_2` ... up to 9) with the images the target was made from, same file names as
  the targets. `<image>` in the caption places a reference ("put <image> into the scene of <image>"); without it the
  references come first. They keep their own size, scaled to fit the target's area. `allow_missing_controls = true` in the `[[directory]]` lets an image lack its file in `control_path_2`, ...: it trains with the references it has (`control_path` is always needed). The scan prints how many images lack each one, so a misspelled file name is not silent; without the option a missing file is an error naming it. A caption with `<image>` tags should have one per reference the image has; with another number the references come first and the tags are removed.
- Understanding, chat and text: `[[directory]] conversations = 'rows.jsonl'`, one object per line:
  `{"images": [...], "conversations": [{"from": "human", "value": "<image>..."}, {"from": "gpt", "value": "..."}]}`
  (`messages` / `role` / `content` work too), or `{"text": "..."}` for plain text (cut into `text_chunk_chars`). Only the
  assistant side is trained. Images are scaled to `und_min_pixels` .. `und_max_pixels`; buckets do not apply. The
  incomplete last batch of such a source is dropped.
- A micro-batch holds one kind of target (images to denoise, or text), so `pipeline_stages` and `micro_batch_size_per_gpu`
  work as for any model; text rows and image-understanding rows may share a batch.

### How a sample is trained (Beers' recipe)
- The noise level is `sigma = sigmoid(0.8 + 0.8 eps)` (`sigma_mean`, `sigma_std`), the noisy image `(1 - sigma) x0 +
  sigma s eps` with the noise scaled by `s = min(sqrt(patches / 256), 4)`; the model is told `sigma * 1000` through its
  `<time>` token. Loss: the squared x0 error weighted by `1 / max(sigma, 0.05)^2`, averaged over the 768 values and the
  image's tokens, times `diff_loss_weight` (text to image) or `edit_diff_loss_weight`; next-token cross entropy on the
  answer tokens, times `text_loss_weight`.
- `cfg_drop_rate`: with this probability a text-to-image prompt is dropped (the sequence is the bare image).
  `editing_cfg_drop_rate`: all text of an edit is dropped. They make classifier-free guidance work when sampling.
- An edit target is written twice (noisy copy, clean copy), as in Beers; the clean copy shares the noisy one's positions.
- An understanding image has a `<time>` token at sigma 0 (what Beers' own inference does for every checkpoint, and the
  default here) or none (the plain Qwen3-VL layout): `und_time_token`. Inference reads the same layout from the
  checkpoint's kind (a Beers checkpoint: `<time>`; a plain Qwen3-VL: none), whatever the folder is called;
  `--und-time-token` overrides it. Train and ask with the same one.
- Loss balance: Beers divides each task's summed loss by its own fixed number of rows per step G (its `batch_schedule`:
  stages 2 to 4 and SFT have 128 text / understanding rows and 384 text-to-image rows, stage 4's editing mix 128, 128 and 256
  editing rows), so its weights act per row as `w / G`. Here every row of a step counts the same whatever its task, so copying
  Beers' weights over-weights the images 2 to 3 times. To get Beers' balance between the tasks, make the weights proportional
  to `w_beers / G`: text 1 : text to image 1 for stages 2 to 4 and SFT (`text_loss_weight = 1`, `diff_loss_weight = 1`), and
  text 1 : text to image 5 : editing 2.5 for the editing stage (`diff_loss_weight = 5`, `edit_diff_loss_weight = 2.5`).
  Only the ratios matter; the examples use the editing stage's.

### Pipeline parallelism, multi-GPU
The embedding layer (token embeddings, the ViT, the time embedders) is the first stage's first layer, every decoder block
is a layer, the final layer holds the norm, the pixel heads and the text loss; the loss needs no logits across stages. The
first stage draws the noise level and the noise; the last stage receives the target (`x0`, the loss weights) from it, as
for any diffusion model, and only the first stage decodes the images the model reads. With a tied output projection (the
default of the 2B / 4B models) and more than one stage and a text loss, the last stage trains its own copy of the
projection, and the saved model says `tie_word_embeddings = false`.

### Saving and resuming
A full fine-tune saves a Beers folder (`config.json` as `cheers_v2`, sharded `model-0000N-of-0000M.safetensors`, the
index, the tokenizer files) that `transformer_path` and `tools/beers_inference.py` read. An adapter run saves
`adapter_model.safetensors` (the LoRA / LoKr weights) and `heads/beers_heads.safetensors` (the pixel heads, the time
embedders and the gate, trained densely next to the adapter). `merge_adapters` merges both.

### Inference
```
python -m tools.beers_inference t2i  --model ernie-research/Beers-SFT --prompt "a red fox" --width 1024 --height 1024
python -m tools.beers_inference edit --model ... --adapter /data/run/epoch10 --image in.png --prompt "make the sky orange"
python -m tools.beers_inference chat --model ... --image in.png --prompt "What is in this picture?"
torchrun --nproc_per_node 4 -m tools.beers_inference t2i --model ... --prompts-file prompts.txt --output out/
```
`--steps` (75), `--shift` (3; 6 for an edit), `--kappa` (0.35), `--cfg` (4; 6 for an edit), `--image-cfg` (edit only, 1.25), `--ssg` (Self-Scheduled Guidance, 1 = off),
`--seed`, `--num-images`. Text answers re-run the sequence for each token (no KV cache), which is fine for a short answer.

### All `[model]` options
| Key | Default | Meaning |
|-----|---------|---------|
| `transformer_path` | required | Beers or Qwen3-VL folder, or a Hugging Face repo id. |
| `dtype`, `transformer_dtype` | | Compute dtype; `transformer_dtype` stores the language model's and ViT's Linear weights in another (fp8 needs an adapter). Embeddings, the heads and norms stay in `dtype`. |
| `generation_instruction` | `true` | The instruction before a text-to-image prompt: `true` (one of Beers' 22, at random), a string, or `false`. |
| `cfg_drop_rate`, `editing_cfg_drop_rate` | `0.1`, `0.1` | See above. |
| `diff_loss_weight`, `edit_diff_loss_weight`, `text_loss_weight` | `1`, `1`, `1` | Weights of the text-to-image, editing and text losses; see the loss balance above (Beers' own yaml numbers do not carry over). |
| `sigma_mean`, `sigma_std` | `0.8`, `0.8` | The noise-level distribution. |
| `und_time_token` | `true` | `<time>` token on understanding images. |
| `und_min_pixels`, `und_max_pixels` | `50176`, `4194304` | Scaling range of understanding images (Beers' stages used 4194304 as the upper limit). |
| `max_length` | `8192` | Tokens of a sequence; conversations are cut there. |
| `text_chunk_chars` | `max_length` | Plain-text rows are cut into pieces of this many characters. A piece that still has more than `max_length` tokens trains one random part of it each pass (a warning says so): lower this for text with few characters per token (code, Chinese). |
| `text_loss` | `'auto'` | Whether the run has a text loss (`auto`: a `conversations` directory exists in `dataset` or `eval_datasets`; `false` with such a directory is ignored with a warning). It decides whether the output projection joins the last stage. |
| `text_loss_chunk` | `2048` | Tokens of the cross entropy computed at once (the logits of a chunk are recomputed in backward). The loss is the usual cross entropy, computed so that an answer the model is already sure of keeps its gradient ([arXiv 2610.31642](https://arxiv.org/abs/2610.31642)). |
| `language_model_lr`, `vision_lr`, `head_lr`, `lm_head_lr` | `lr` | Learning rate of each part (0 freezes it, and drops its optimizer state). `lm_head_lr` defaults to `language_model_lr`. Beers' own stages trained the ViT at `1e-5` with `1e-4` for the rest (heads only, `1e-3`, in stage 1); the default is not that, set `vision_lr` for a full fine-tune. |
| `head_low_layers`, `head_high_layers`, `head_post_layers`, `head_adaln_dim`, `head_qk_norm`, `head_hi_bottleneck_dim`, `head_init_seed` | | Size and seed of the new heads of a plain Qwen3-VL (a Beers checkpoint has its own: ignored with a warning). |
| `sample_steps`, `sample_shift`, `sample_kappa`, `sample_cfg` | `75`, `3`, `0.35`, `4` | The sampler of `--test_sample` (text to image; `train.py` makes no other preview). |
| `merge_adapters` | | Adapter folders merged into the weights at load. |
| `adapter_target_modules` | `TextDecoderLayer`, `VisionBlock` | Module classes the adapter wraps. |
| `allow_cudnn_attention` | `false` | cuDNN SDPA is off (its backward gave NaN for pixel-space transformers on H200). |

Limits worth knowing: dense Qwen3-VL only (Qwen3-VL-MoE is not supported); one noisy target per sample and one turn of
editing (no interleaved image-and-text generation, no masked editing); the patch embedding stays the Conv3d of the
checkpoint (applied as a linear map on the two stacked frames) so the saved model loads in the Beers code unchanged.

### Fine-tuning on a small dataset
Beers' own learning rates (`1e-4` for the language model and the heads, `1e-5` for the ViT) come from training on a large
mixture; a few hundred to a few thousand samples overfit and drift from the base model at that rate. Starting points to
tune with short runs (not measured on Beers):
- Full fine-tune: `language_model_lr = 1e-5`, `vision_lr = 5e-6` (`0` freezes the ViT), `head_lr = 2e-5` to `5e-5`,
  `warmup_steps` 50 to 100, `weight_decay = 0`, `gradient_clipping = 1.0`; stop on the eval loss.
- Adapter: `lr = 1e-4`, rank 16 to 64; the pixel heads train densely next to it, so `head_lr = 2e-5` keeps them steady.
- EMA (top-level `ema_decay`, see the main example config) works for both: the full model or the adapter and the heads
  are averaged and each save also writes `<save dir>/ema/` in the same layout. A few hundred steps are too few for
  `0.9999`: use `0.99` to `0.999` and `ema_update_every = 1` for an adapter.
- `[fp8_training]` (`recipe = 'block'`, `'current'`, or `'mxfp8'` on data-center Blackwell) covers the Linear layers of the
  language model and the ViT. It saves memory and time and does not change the data needs; it is tested on the CPU with
  a stand-in for Transformer Engine, so run `tools/check_fp8_training.py` on the GPU first.
