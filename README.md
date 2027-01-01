# diffusion-pipe
A pipeline parallel training script for diffusion models.

Models supported: SDXL, Flux, LTX-Video, HunyuanVideo (t2v), Cosmos, Lumina Image 2.0, Wan2.1 (t2v and i2v), Chroma, HiDream, Stable Diffusion 3, Cosmos-Predict2, OmniGen2, Flux Kontext, Wan2.2, Qwen-Image, Qwen-Image-Edit, HunyuanImage-2.1, AuraFlow, Z-Image, HunyuanVideo-1.5, Flux 2 (Dev and Klein), Anima, Ernie-Image, LTX 2.3, Ideogram4, Ideogram 4.6, Krea 2, MiniMax H3, MiniMax-H3-Image, P-H3-Image, Qwen-Image-2.1, Iris-3B, MOSS-Image, Beers.

## Features
- Pipeline parallelism, for training models larger than can fit on a single GPU
- ZeRO-2 / ZeRO-3 (DeepSpeed) as an alternative to pipeline parallelism: shard the gradients, the optimizer state and the weights across the GPUs
- Useful metrics logged to Tensorboard
- Compute metrics on a held-out eval set, for measuring generalization
- Training state checkpointing and resuming from checkpoint
- Efficient multi-process, multi-GPU pre-caching of latents and text embeddings
- Seemlessly supports both image and video models in a unified way
- Easily add new models by implementing a single subclass
- Reinforcement learning on the model's own images ([docs/rl.md](docs/rl.md)) and distillation into few-step models ([docs/turbo.md](docs/turbo.md)), for every model
- Taking the distillation out of a few-step or guidance-distilled model, as a training adapter or a base model ([docs/dedistill.md](docs/dedistill.md))
- Smaller models whose blocks run several times ([docs/loop.md](docs/loop.md)), for every model but SDXL
- Optional OPLoRA (orthogonal projection LoRA) to reduce catastrophic forgetting when training LoRAs

## Recent changes

- 2027-01-01
  - Beers: the text loss keeps the gradient of an answer the model is already sure of, which rounding used to set to 0 ([A Fix for Softmax and Cross-Entropy](https://arxiv.org/abs/2610.31642)). The loss is the same otherwise, there is no setting for it, and checkpoints resume as before.
- 2026-12-31
  - New guide: [taking the distillation out of a model](docs/dedistill.md) such as FLUX.1-schnell or Z-Image-Turbo, as a training adapter or as a base model, with two example configs in `examples/dedistill`.
  - Fixed: a LoKr on Flux trained and then failed at its first save. It is saved, continued with `init_from_existing`, merged with `merge_adapters` and read by ComfyUI now.
  - Fixed: `merge_adapters` could not read the adapters SD3 and AuraFlow save, for want of an `adapter_config.json`, which is saved with them now.
- 2026-12-30
  - Less waiting for data on slow volumes, above all with `pipeline_stages` above 1. The first stage alone reads and prepares the batches and sends the last one the label; the last stage used to read every cached batch a second time, text embeddings included, and each of the two could hold up the whole run. A cached row of more than 4 MB (the text embeddings of a single caption can be 50 MB) is read in pieces, in the threads of `cache_read_threads`; before, one row was one read. `dataloader_workers` now defaults to the number of stages, at most 4 (1 without stages, and with `cache_latents = false`). No cache is made again, checkpoints resume as before.
  - The step timing names the GPU and node that wait for data the longest, and says how long a dataloader takes to read one batch and at how many MB/s. Tensorboard has both as `time/data_slowest_gpu` and `time/read_one_batch`. See [Where the time of a step goes](#where-the-time-of-a-step-goes).
  - The first step of an epoch waits for one batch, not for two, and the dataloader workers begin with it during the step before.
  - An evaluation reads its batches once for all its noise levels (up to 2 GB per GPU that reads stay in host memory while it runs), not once for each. Where a dataset has several captions per picture, or drops captions, all levels of an evaluation now see the same draw.
  - Saving a model without pipeline stages writes the weights to the volume once; they used to go there, back, and there again. With stages, the first one no longer sends itself its part, and `local_save_folder = '/a/disk/of/the/node'` (top level, new, off by default) has the stages of one node hand over theirs on that disk.
  - A volume that is slow to say whether there is a `save` file no longer holds up every GPU. `media_decode_threads` defaults to more threads with `pipeline_stages` above 1, where few of the processes decode.
  - `nvidia-ml-py` is in requirements.txt: Cosmos did not start without it.
- 2026-12-29
  - A batch of the dataloader that takes more than 60 s is reported, by every GPU that waits for one: which workers, whether the disk or volume does not answer, and what each of their threads is doing. A worker that is stuck no longer outlives a run that was stopped, which kept the memory of its GPU (Linux; a worker in state `D` can only be freed by the volume or a restart of the machine or container).
  - Fixed: with several GPUs in a node, every process opened a CUDA context of some 400 MB on the node's first GPU while it started; now it opens its own GPU's. (NCCL may still list a process on the GPUs it exchanges data with.) Block swap waited on a stream of the first GPU instead of its own, and so did the EMA that is averaged in the background.
  - Several nodes: a process that fails, is killed or gets Ctrl+C ends the run on every node with the reason, instead of leaving the others waiting on their GPUs; the nodes' configs, code, folders and batches are compared at the start. See [Multi-node training](#multi-node-training).
  - Fixed: a save that took longer than the time limit of the GPUs' communication (10 minutes until now) ended the run with a timeout, on a slow volume with a large model. The other GPUs now wait for as long as the one that writes lives.
  - Fixed, `pipeline_stages` above 1: a weight that is itself an output of its stage could be trained on the gradient of the next micro batch. Found with AuraFlow's register tokens in a full fine-tune.
  - Fixed, several data-parallel GPUs: optimizers that draw random numbers (Kron, Magma, Gravity, ROSE and others) made the copies of the weights drift apart.
  - Fixed, `[zero] stage = 3` on several GPUs: HiDream could hang in an evaluation or a preview, when the images of one GPU used none of an expert's weights and those of another did. Beers could hang in training with a `conversations` directory that has rows with and rows without pictures; with `stage = 2` it could stop there, or add gradients to the wrong weights.
- 2026-12-28
  - Looped models (`[loop]`), for every model but SDXL: some blocks run several times in place of others, for fewer parameters at the same amount of computing, learned from the original model. Any number of segments (`segments = [{blocks = [2, 4], times = 3}, ...]`), each with a LoRA per pass (`rank`) or none. `tools/loop_measure.py` measures on your model and data which blocks can loop, writes `[loop]` tables to paste, and compares a trained looped model with the original. Adapters, full fine-tunes, `[turbo]` and `[rl]` go on from a looped model with `[loop] path`. ComfyUI needs the nodes in `tools/comfyui_looped`; `tools/loop_expand.py` writes an ordinary model with a block per pass. Tested with tiny models on the CPU; not yet with a real model or on a GPU. A run without `[loop]` trains as before, bit for bit in the runs compared. See [docs/loop.md](docs/loop.md) and `examples/loop/`.
  - Fixed: a full fine-tune of LTX 2.3 was saved without the `config` metadata of its checkpoint, from which ComfyUI builds the network: it built the wrong one. Add it to files saved before by copying the metadata of the original.
  - Fixed: a LoRA with reference images and `pipeline_stages` above 1 (MOSS-Image with a `[teacher]`) could stop in a later stage with a `CheckpointError`.
  - `partition_method = 'memory'` counts a weight that several layers share once per stage, `[fp8_training] cache_frozen_weights` keeps one copy of it, and `--nan_check` finds which of the layers spoiled its gradient.
- 2026-12-25
  - A batch is prepared on the GPU (noise, noisy latents, padded captions), in the step that trains on it, for every model: `prepare_inputs_on = 'gpu'`, the default. `'cpu'` prepares it on the CPU. See [Where a batch is prepared](#where-a-batch-is-prepared). The noise of training now comes from the GPU's random numbers; it was never seeded.
  - The decay of Anima's teacher follows the step it is in. It was one step late, because the batch was prepared in the step before. For the same reason the teacher of `[teacher]` ran for a batch or two more after its `decay` had ended.
  - Fixed: LTX-Video stopped on any mask; LTX-Video with `first_frame_conditioning_p` and `pipeline_stages > 1` could leave out of the loss a first frame it had noised, or the other way round; a MiniMax-H3 sample without audio, in a batch with one that has it, got whatever was in memory as its audio; `--nan_check` named the batch after the one that failed; what a micro batch has for itself (the teacher's outputs, trimmed captions) stayed in memory until the end of the step.
  - `python tools/check_training_speed.py` measures on your GPU, for every model type and without any weights, what the changes below bring, each next to what ran before: gradients, time and memory with and without activation checkpointing, text encoders, optimizer, preparing a batch on the CPU or the GPU, and data loading. Its report ends with what `activation_checkpointing_fraction` buys and costs per model, and with a list of anything that is slower, or may be where the runs vary too much to say. See [How to pick it](docs/training-options.md#checkpointing-only-a-part-of-the-layers).
  - The step log says what the loss is made of with a `[teacher]`, for every model: `flow_loss` (toward the data), `teacher_loss` (toward the teacher), `distill_loss` (that times lambda) and `distill_lambda`; before, only MOSS-Image logged any of it. It also splits `step_time` into `batch_time`, `teacher_time` and `train_time`, and DeepSpeed's `steps: ... iter time ... samples/sec` line, which timed only the last of them and so gave a second, higher speed, is gone. See [Step metrics](#step-metrics).
  - A batch reads its cached rows together, in `cache_read_threads` threads (top level, default 16), instead of one after the other: on a network volume a batch then waits about as long as for one row. Rows are also taken apart faster than by `torch.load`. With `[model] cache_latents = false` (and Iris), the pictures of a batch are decoded in `media_decode_threads` threads, and no longer converted to floats and back. Both work with one dataloader worker, samples and random draws stay the same, and existing caches stay valid. Large datasets take less memory in each dataloader worker.
  - Fixed: with `reuse_metadata_cache = false`, caption dropout and `dataloader_workers` of 2 or more, workers could read each other's rows and stop; a tar with a repeated member name stopped the start-up with `UNIQUE constraint failed`.
  - Text encoders that pad every caption to a fixed length (256, 512 or 1024 tokens) now run on the longest caption of the batch only, when caching and on the fly: Wan, Iris, Cosmos, Cosmos-Predict2 / Anima (its refiner, teacher and tools too), AuraFlow, LTX-Video, LTX-2, Lumina 2, OmniGen2 and Chroma. The rows the diffusion model reads are the same up to rounding, so existing caches stay valid. See [text embeddings: cached or on the fly](#text-embeddings-cached-or-on-the-fly).
  - Wan, Iris, Cosmos-Predict2 / Anima and HiDream, whose text encoder runs inside the model during training, no longer encode the same caption again in every step and guidance branch of an `[rl]` or `[turbo]` rollout or a preview, at every noise level of an eval, or for the student after the `[teacher]`. What is kept waits in pinned host memory.
  - HunyuanVideo encodes a batch of captions with one forward for its videos and one for its images, instead of one for each caption.
  - Fixed: HunyuanVideo 1.5 with `prompt_template = 'official'` and `caching_batch_size > 1` cached wrong text embeddings for a directory with both images and videos (each batch was cut by the template of its first caption). Such a cache has to be built again with `--regenerate_cache`; all others stay valid. Cosmos could not encode captions with transformers 5. Cosmos-Predict2 with `cache_text_embeddings = false` trained on embeddings made with the T5's dropout on.
  - `[teacher]` with `pipeline_stages` above 1: a stage goes on to the student when its own part of the teacher is done. Every stage used to wait until the teacher had passed through the last one.
  - `log_step_timing` (default every 100 steps, `0` = off): the terminal and Tensorboard (`time/...`) show where the time of a step goes, for every model, engine and method, Iris-3B Turbo LoRA included. See [Where the time of a step goes](#where-the-time-of-a-step-goes).
  - Less waiting around a step, with the same training results up to rounding: the blocks of Wan, HunyuanVideo, HunyuanImage-2.1, MiniMax-H3, MiniMax-H3-Image, P-H3-Image and Qwen-Image-2.1 read sizes back from the GPU once per batch, not once per block; with flash-attn, OmniGen2 and Lumina 2 count the padding of a batch once, not in every block; the last layer of most models no longer waits for all the blocks to read the size of the picture (with `pipeline_stages` > 1 it still does, once or a few times per batch: there the sizes arrive on the GPU); a HiDream block sorts its tokens by expert with one such wait instead of two per expert; `adamw8bit`, `AdamW8bitKahan` and `GenericOptim` wait for the GPU once or twice per step, not once per parameter; captions and latents encoded on the fly no longer empty the CUDA cache before every encode when nothing has to be loaded and memory is free; the rollouts of `[turbo]` and `[rl]` collect garbage only with block swap; the ranks agree on the epoch, signals and saves in one collective per step. `tools/check_step_costs.py` checks and times the parts that need a GPU; none of this was timed on one yet.
  - Changed: `[zero] overlap_comm` did nothing with `stage = 2`, as DeepSpeed switches it off for every model here. `true` now takes effect there, and the default is `false` for stage 2 (what ran before) and `true` for stage 3 (as before). `tools/zero_smoke_test.py --overlap` compares the two. With `[zero]`, DeepSpeed's timer no longer waits for the GPU twice per micro batch.
  - Fixed: `stabilize = true` of `AdamW8bitKahan` divided by the codes of its 8-bit state, which made the steps zero; it now scales by the real values. It is ignored with a warning under `[zero]`, where the optimizer sees slices of the parameters.
  - A `save`, `save_quit` or `save_restart` file is looked for once a second at the most. `train/repa_loss` and the stream penalty numbers of MOSS-Image are averaged over the GPUs on logged steps only.
  - Captions encoded during training (`cache_text_embeddings = false`) go through the text encoder together: those of a whole step (`micro_batch_size_per_gpu` x `gradient_accumulation_steps`), sorted by length into groups, equal captions once. For every model but Wan, Cosmos-Predict2 / Anima, Iris and SDXL, which always encoded their micro batch at once. The rows equal those of captions encoded alone up to rounding, no longer bit for bit. What one more forward costs is measured on your GPU during the first batches, so the groups, and with them the rounding, can differ between runs. `text_encoder_batch_size = 1` (new, top level) encodes one caption per forward. `caching_batch_size` no longer counts here. See [text embeddings: cached or on the fly](#text-embeddings-cached-or-on-the-fly).
  - MOSS-Image, MiniMax H3 image and P-H3-Image encode captions with reference images together too, during training and when caching with `caching_batch_size` above 1; existing caches stay valid. MOSS-Image's captions are now encoded where a batch is loaded, as other models' are, not in its first layer. Checkpoints resume as before.
  - The Qwen3.5 text encoders (MOSS-Image, Anima's `llm_path` with transformers below 5.17) solve a triangular system where they ran a loop of 63 steps per 64 tokens. On an A100 the encoder of MOSS-Image takes 398 ms instead of 477 ms for 16 captions of 200 tokens in one forward, 1322 ms instead of 3296 ms one at a time.
  - Fixed: HiDream kept the load balancing loss of every forward, which no training here uses, so its GPU memory grew with every step until it ran out. HunyuanVideo's cache of rotary tables kept up to four transformers in memory after nothing used them any more. Cosmos needs the package `attrs`, which `requirements.txt` did not name: `pip install attrs`.
  - Fixed: a text encoder that failed left its tokenizer padding every later caption to that batch's length; running out of GPU memory while encoding reference images was reported as a broken picture; with `[fp8_training] text_encoder = true` and MOSS-Image's `[teacher]` in bf16, the model trained on the teacher's bf16 embeddings.
- 2026-12-24
  - `[model] packed_attention` (default `true`), for every model: a batch whose captions (and reference images) have several lengths runs in one attention call without a mask, on PyTorch's flash kernel, FlashAttention-3 / -4 or fp8 attention, and masks that hide nothing are dropped. MOSS-Image no longer runs one call per caption length. `'split'` and `false` are the fallbacks. No cache is made again. Not timed on a GPU yet: `tools/check_packed_attention.py`. See [Batches of several caption lengths](#batches-of-several-caption-lengths-packed-attention).
  - `[fp8_training] attention_recipe = 'mxfp8'` now also takes calls with a padding mask, packed calls and sequence lengths that are no multiple of 128: they are padded to one. A small one is first compared with PyTorch's attention on the GPU; when it is off by more than 15%, those calls run without fp8, as before, and a warning says so.
  - Captions cached with `caching_batch_size > 1` lose the padding of their caching batch before they reach the model, so a batch is no longer padded further than its own longest caption; with `gradient_accumulation_steps` that holds for each micro batch. The caches stay valid.
  - Fixed: Chroma with `micro_batch_size_per_gpu > 1` showed a caption's padding wherever another caption of the batch had tokens (each caption now hides its own, so the loss of such batches changes a little); Qwen-Image stopped with diffusers 0.39 and later; `--nan_check` could not replay single samples of a MOSS-Image batch; `attention = 'flash3'` with deterministic training failed for heads of 256.
- 2026-12-23
  - Few-step ("turbo") models for every model that trains through `train.py` (`[turbo] method = 'dmd'`, `'pfm'` or `'piflow'`): 4 steps without cfg by default, as a LoRA (or any other adapter) or a full fine-tune, for text to image, reference images and video, on one or many GPUs and nodes, with `[zero]`, `pipeline_stages`, `[fp8_training]`, previews, EMA and exact resuming. `piflow` with `policy = 'gmflow'` comes with a ComfyUI node (`tools/comfyui_turbo_gmflow`). `tools/turbo_smoke_test.py` tries all of them on your machine in a few minutes. See [Few-step models](docs/turbo.md). The `[turbo]` configs of Iris-3B, which have no `method`, work as before.
  - Fixed: `[teacher] merge_adapters` of MOSS-Image was left out in a `[turbo]` run; `[zero] stage = 2` with bfloat16 took a step whose gradient had a NaN or inf in it, which spoils all weights (DeepSpeed looked for them only at stage 3), and with both stages the loss of a step left out went into the averages; block swap copied the weight of a layer with an adapter twice; HunyuanImage-2.1 did not load with transformers 5; an adapter over several `pipeline_stages` could stop where a stage's inputs need no gradient; the default `shift` of `[preview]` and `[rl]` was wrong for LTX-Video, LTX-2, Chroma and Qwen-Image-2.1.
  - Reinforcement learning on the model's own images (`[rl]`): methods `rdm` (default), `art`, `nft`, `grpo` and `spin`; rewards `candor` and `adversarial`, which need no scores from outside, `vlm` (yes/no questions to a vision-language model on one or more OpenAI-compatible endpoints or on the training GPUs), `tags`, `hpsv3`, `http` and `custom`. For every model that trains through `train.py`, text to image and reference images, adapters and full fine-tunes. Tested with a tiny model on the CPU and on 8 GPUs of one node; not yet with a real model or on several nodes: `tools/rl_smoke_test.py` checks it on yours. See [docs/rl.md](docs/rl.md) and `examples/rl/`.
- 2026-12-22
  - `[preview]`: pictures (or videos) from your own prompts and reference images while the model trains, from the EMA when there is one, for every model and every way to train. See [Previews while training](#previews-while-training).
  - A file `save_restart` in the run directory saves a training checkpoint like `save_quit` and quits with exit code 143, so that a job with a restart policy starts again.
  - SIGTERM (a pod that is evicted, a preempted job) finishes the step, saves a training checkpoint on all ranks and quits with exit code 143, for `train.py`, the refiner distillation and the Turbo LoRA. `save_on_sigterm = false` turns it off for `train.py`. See [Stopping a run](#stopping-a-run).
  - `keep_last_n_models`, `keep_model_every_n_steps` and `keep_model_every_n_epochs` say how many of the saved models (`epoch<N>/`, `step<N>/`) stay, apart from the training checkpoints. Without them `keep_last_n_checkpoints` counts the models too, as before. See [Which saves stay](#which-saves-stay).
  - `tools/check_dataset.py` decodes every file of a dataset before training and lists the broken ones. See [Checking a dataset for broken files](#checking-a-dataset-for-broken-files).
  - MOSS-Image trains with reference images (`control_path`, `control_path_2`, ... in a `[[directory]]`): editing, subjects, styles, up to `max_reference_images` (default 10) per sample and `max_reference_tokens` (default 20480, as Ideogram 4.6; more are scaled down) together, in the layout of ai-toolkit and of ComfyUI's Text Encode MOSS-Image Edit node. LoRA and the other adapters and full fine-tuning; one run can mix text-to-image and reference directories. Works with cached and on-the-fly latents and text embeddings, `[fp8_training]`, `[teacher]` (its term is on the text-to-image batches), block swap, pipeline stages and several GPUs and nodes. A run without references is unchanged. Tested on the CPU with tiny models against ComfyUI's own forward; not run on a GPU or with the released weights yet. See [Reference images](docs/supported_models.md#reference-images-moss-image).
  - Fixed: block swap with activation checkpointing could swap a block twice in one backward pass (MOSS-Image with captions of several lengths in a batch) and leave two blocks with the same weights.
  - Fixed: `[zero] stage = 3` with MOSS-Image and a micro batch above 1 could stop or hang when the GPUs' captions had other lengths; `[fp8_training] text_encoder = true` crashed at start-up for models whose captions are encoded per batch (`cache_text_embeddings = false`); with `reuse_metadata_cache = false` one directory listed with other control or mask images corrupted its shared cache (now refused with the way round).
  - Evaluation with captions encoded per batch encodes each batch once instead of once per timestep quantile.
  - `control_path` (or a table with reference images) for a model that is trained without control / reference images stops the run at start-up with a message naming the directory, instead of an unrelated error while caching. Models that take them: `flux` (Kontext), `flux2`, `qwen_image` (Edit) with one image per sample; `ideogram46`, `beers`, `p_h3_image`, `minimax_h3_image`, `moss_image` with several.
  - `[teacher] references = true` (MOSS-Image, default `false`): the distillation term also acts on batches with reference images, and the teacher sees them. For a teacher that was itself trained with references. Other models' teachers always see them.
  - A picture or video that opens but cannot be decoded (a download that broke off) no longer stops a run with `cache_latents = false`, or one of a model that reads its media while training: another sample of the same size bucket takes its place, and a warning names the file. It used to stop the run without the name, and again at the same batch after every resume. I/O errors of the volume are waited out and tried again, then stop the run. Caching (of latents, or of text embeddings that see the reference images) still stops at such a file, now with its name and what to do.
  - A run with both kinds of batches (with and without reference images) logs `train/loss_avg_reference` and `train/loss_avg_no_reference` next to `train/loss_avg`.
  - Fixed: `cache_latents = false` with `pipeline_stages > 1` and masks for only some images of a directory failed on the last stage (`KeyError: '_vae_audio'`).
  - `tools/tag_balance_report.py` reads `table = '...'` directories, and reports only the directories with `tag_balance = true` when some have it. The MOSS-Image example for 15M images turns `tag_balance` on for its anime directory.
- 2026-12-17
  - `merge_adapters` takes a weight per adapter (`{path = '...', weight = 0.8}`), for every model, and `[teacher]` has a `merge_adapters` of its own. See [Merging adapters](docs/training-options.md#merging-adapters-with-a-weight).
  - Fixed: a dataset whose cache path is long and has non-ASCII letters stopped with `File name too long`; a checkpoint file whose names have no `model.diffusion_model.` prefix (the Ideogram 4.6 file of Hugging Face) was refused as unsupported.
- 2026-12-15
  - `[zero] max_live_parameters_mb` and `max_reuse_distance_mb` set how many whole weights `stage = 3` keeps on a GPU; `tools/zero_smoke_test.py` reports memory and time per stage.
- 2026-12-14
  - ComfyUI submodule updated (893424f10). It corrects P-H3-Image's text connector: cached text embeddings of P-H3-Image are encoded again on the next run.
  - ZeRO-2 and ZeRO-3 (`[zero] stage = 2` or `3`, with `pipeline_stages = 1`): DeepSpeed shards the gradients and the optimizer state (stage 2) and the weights too (stage 3) across the data-parallel GPUs, for every model that trains through `train.py`, with a LoRA / LoKr / DoRA or any other adapter, or a full fine-tune, `[fp8_training]`, activation checkpointing, EMA, evaluation, `[teacher]` distillation, and on one GPU, several GPUs and several nodes. The gradients are reduced in the trained weights' dtype and the optimizer steps float32 master copies. Needs an elementwise optimizer (`adamw`, `adamw_optimi`, `sgd`, `adamw8bit`, `adamw8bitkahan`, `Lion`); `pipeline_stages`, `gradient_release`, `blocks_to_swap`, `skip_nonfinite_steps`, `[outlier_decay]`, `weight_decay_target`, OPLoRA, `--nan_check` and, with stage 3, a GPU EMA are ignored with a warning; float16 compute (`loss_scale`), optimizers that need whole parameters, and with stage 3 a float8 base or trained parameters of different dtypes are refused (stage 2 takes both). The exported models and adapters are the same files as without ZeRO; a training checkpoint is DeepSpeed's ZeRO checkpoint and resumes only in the same mode and stage and on the same number of GPUs (stage 2 also on another number, with `--reset_optimizer`). `tools/zero_smoke_test.py` checks it on your GPUs in a few minutes without any model or dataset. Tested on the CPU with real gloo process groups, and with the smoke test on 8 GPUs of one node; not yet with a real model or on several nodes. See [docs/training-options.md](docs/training-options.md#zero-2-and-zero-3) and `examples/main_example.toml`.
  - Datasets as Parquet or Arrow tables: `[[directory]] table = '...'` instead of `path`, one row per sample with the media files' own bytes (`image`, `video`, `mask`), the reference images as lists (`control_image`, `control_video`, any number per row) and the captions as a list. Made for very large datasets on a slow disk: the metadata scan and the caching read the files from start to end (the size columns spare the scan any decoding), while training still draws the samples shuffled. Folder and table directories mix in one `dataset.toml`; `table_columns` reads a table with other column names (a Hugging Face `save_to_disk` folder too); `table_max_read_memory_mb` (default unset, no check) stops start-up when the Parquet row groups would hold more CPU memory than that per data loader process. `tools/folder_to_table.py` converts a folder (masks, reference folders, `allow_missing_controls`, multiline captions) and `--rechunk` rewrites a table with other row group sizes or as Arrow. A table's caches are new caches (keyed by its files' names, sizes and, for a converted table, the checksums of its manifest, not by modification times, so a copy to another volume keeps them); folder datasets and their caches are unchanged. Rows without media (a Hugging Face export that holds paths only, null `bytes`) are skipped with a warning, and an unreadable image is skipped by the converter; `tools/folder_to_table.py --verify TABLE` checks a table's shards against its manifest, and a table whose conversion stopped half way (a `.converting` marker) is refused. An empty or corrupt cell in a table with stored sizes is only found when the sample is encoded (caching stops there and names it; with `cache_latents = false` another sample takes its place). See `examples/dataset.toml`.
- 2026-12-10
  - Images with different numbers of references in one directory: `allow_missing_controls = true` in a `[[directory]]` lets an image lack its file in `control_path_2`, ... `control_path_9` (`control_path` is always needed). It trains with the references it has; the scan prints how many images lack each reference, so a misspelled file name is not silent. For Ideogram 4.6, Beers, MiniMax-H3-Image and P-H3-Image (and MOSS-Image since 2026-12-22); other models ignore the key with a warning. Cached latents (`int8_rot` included), `cache_latents = false` and the text encoders all follow.
- 2026-12-09
  - Support Ideogram 4.6 (`type = 'ideogram46'`, [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)): text to image and image editing in one model, with every adapter type, full fine-tune, `[fp8_training]`, block swap, cached or on-the-fly text embeddings and latents, and multi-GPU/multi-node. Editing: a `[[directory]]` with `control_path` (the image to edit, cropped to the target's bucket) and `control_path_2` ... `control_path_9` (further reference images, scaled to the target's pixel area); the layers pad references of different sizes. Timesteps follow the model's 12-step sampling schedule (`schedule_mu` / `schedule_std` / `schedule_alpha`), its latents use Ideogram's own statistics (`comfy.latent_formats.Ideogram46`). `type = 'ideogram4'` refuses a 4.6 checkpoint and the other way round. `--test_sample` previews with `sample_reference_images` edit. Example: `examples/ideogram46.toml`.
  - ComfyUI submodule updated (56af7a596). Its Ideogram 4 transformer was rewritten (packed `[text, references, image]` sequence, no `_image_position_ids`); the Ideogram 4 layers follow it and share their code with 4.6.
  - Ideogram 4.6 edit captions (JSON with `instruction_caption`) pass through the caption pipeline as layout captions: no box rewrite, `caption_prefix` goes in front of `high_level_instruction`.
- 2026-12-07
  - Beers (Cheers-V2, `ernie-research/Beers-base` / `-CPT` / `-SFT`, or any dense Qwen3-VL 2B / 4B / 8B / 32B with new pixel heads): `type = 'beers'`. A Qwen3-VL language model that draws pixels directly (no VAE, no text encoder) and answers about images. One run trains text to image, image editing (`control_path`, `control_path_2`, ...) and image understanding / chat / text (`[[directory]] conversations = 'rows.jsonl'`), with Beers' own noise schedule, loss weights, classifier-free-guidance drops and edit layout. LoRA / LoKr / DoRA / OPLoRA (the pixel heads train densely next to the adapter) and full fine-tuning, per-component learning rates, `[fp8_training]`, FlashAttention, block swap, eval, `--test_sample`, pipeline parallelism, data parallel, multi-node. A full fine-tune saves a Beers folder. `tools/beers_inference.py` runs text to image, editing and text answers from a base model, an adapter or a fine-tune, on one or several GPUs. See [Beers](docs/supported_models.md#beers) and [examples/beers](examples/beers).
- 2026-12-06
  - `cache_latents = false` in `[model]`, for every model (default `true`): the latents are not cached; the DataLoader workers decode and resize the images, videos, control images and audio as caching does, and the training process runs the model's own VAE on each batch. Saves the disk of the latent cache, and `random_crop` / `random_flip` (top level or per `[[directory]]`, default `false`) then differ on every pass. The VAE runs in the dtype `vae_dtype` names (float16 stays float16); `latent_cache_dtype` has nothing to round and is ignored with a warning, as are `use_cached_latents_only` and Iris's `cache_pixels`. Works with data parallel, multi-node and pipeline stages (only the first stage runs the VAE and sends the latents to the last; if it fails there, the last stage fails at once with the same error). See [Latents: cached or on the fly](#latents-cached-or-on-the-fly).
  - `[fp8_training] attention_recipe = 'mxfp8'`: fp8 attention with TE's MXFP8 attention instead of delayed scaling (B200, GB200, B300 and the other data-center Blackwell cards, cuDNN 9.21+; no calibration step; sequence lengths in multiples of 128, head sizes in multiples of 32, no padding mask or packed varlen: other calls run without fp8, counted). On compute capability 12.0 cards (RTX PRO 6000, RTX 50) TE has no fp8 attention at all: `attention` is now ignored with a warning at start-up there (it used to fail at every site's first call and run bf16 from then on). Same status as the recipe: tested on the CPU with a stand-in for TE, not run on a Blackwell GPU.
  - `[fp8_training] outside_blocks = true` runs the Linear layers outside the transformer blocks in fp8 as well (for calls of 128+ tokens), and `[fp8_training] text_encoder = true` those in the layer stacks of the text encoders that run during training (SDXL's, HiDream's Llama, and the encoders of runs with `cache_text_embeddings = false`; never the caching, so caches do not change), and `[fp8_training] teacher = true` those of the frozen `[teacher]` (forward only, attention stays bf16). All off by default, tested on the CPU with a stand-in for TE; not run on a GPU. `tools/check_fp8_training.py` has sections 2b and 2c for them.
  - `[fp8_training]` start-up checks that came out of the review of the MXFP8 attention: start-up stops when `NVTE_DPA_FP8_RECIPE` (other than empty or the recipe's own) or `NVTE_FP8_DPA_BWD=0` is set with `attention` on, since TE would then run something other than the configured attention while the calls still count as fp8; the cuDNN version of the MXFP8 attention check is the one TE loaded (printed next to PyTorch's when they differ); `attention` with `compile = true` or Cosmos is now refused at start-up, not at config time, so it conflicts with nothing on a compute capability 12.0 card, where `attention` is ignored; under `attention = 'auto'` a call too short for `attention_min_tokens` is counted as short, not as a shape that MXFP8 attention refuses; `tools/check_fp8_training.py` fails a MXFP8 attention call that TE refuses (it only passed it as bf16 before) and a training variant with attention whose attention calls never ran fp8.
  - `[fp8_training] recipe = 'mxfp8'`: the Linear GEMMs run in MXFP8 (Transformer Engine's `MXFP8BlockScaling`: every 32 consecutive values have their own power-of-two scale, e4m3 for the activations, weights and gradients), for every model, adapter and full fine-tune like the other recipes. It needs a data-center Blackwell GPU (B200, GB200, B300; compute capability 10.x) and CUDA and cuBLASLt 12.8 or newer; on Ada, Hopper and RTX 50 / RTX PRO 6000 (12.x) TE has no MXFP8 and start-up stops with its reason and suggests `'block'` or `'current'`. MXFP8's block is 32, so a layer needs in_features and out_features that are multiples of 32 (else it stays bf16, listed at startup; 16 for the stored e4m3 weights of `weights = 'direct'`, which run `'current'`) and token counts are padded to 32. Written from TE 2.21's source and docs and tested on the CPU with a stand-in for TE; not run on a Blackwell GPU yet, `python tools/check_fp8_training.py` now checks the recipe there (error against float32, speed against bf16, a small DiT trained with it).
- 2026-11-27
  - `[teacher]` with `pipeline_stages > 1` runs the teacher as a second, forward-only pipeline over the same stages (`utils/model_teacher.py` `TeacherPipeline`), so every GPU holds 1/stages of the teacher instead of the first stage holding all of it. One stage keeps the teacher on the student's GPU. MOSS-Image's own `[teacher]` (any adapter or full fine-tune, `path` too) uses the same pipeline, with the velocity delivered through the label; anima_refiner's stock-Anima form (`transformer_path` / `llm_path`) uses it too, with the teacher's tokens and the timestep carried in the label. Tested on CPU with real gloo pipeline engines (2 and 3 stages, with data parallel); speed and VRAM not measured on a GPU.
  - A setting whose feature is switched off is ignored with a warning instead of refused: `text_embedding_dtype` with `cache_text_embeddings = false`, `vae_dtype` / `latent_cache_dtype` on a model that caches no latents, `ema_*` without `ema_decay`, `[loss_scale]` without float16 compute, MOSS-Image `fp16_fix_scale` without `fp16_fix = 'online'` (and `fp16_fix = 'online'` without float16 compute), `[teacher]` `decay_steps` with `decay = 'none'`, `[fp8_training]` `attention_min_tokens` / `attention_amax_history` without the attention they tune, `[fp8_training]` `teacher = true` where no `[teacher]` runs, and MiniMax-H3-Image's `head_lr`-type keys with an adapter, `train_pdd_head` on a one-head checkpoint and `pdd_heads` outside the official layout. A key that asks for something the model cannot do (`compute_dtype` off MOSS-Image, `[model.stream_loss]` off MOSS-Image, `cfg` on a distilled model) is still refused.
  - Fix: every launch stopped with `NameError: teacher_config` (and `[teacher]` runs with an `AssertionError` before the process group existed); `--dump_dataset`, Flux 2 edit-mode control latents and `regenerate_cache` in the config; resuming the last checkpoint of a finished run no longer trains one more step; DeepSpeed 0.19.9.
- 2026-11-17
  - `[teacher]` distillation for every model: `loss = L(student, target) + lambda * L(student, teacher)`, with lambda = `loss_weight` x a `decay` ('none', 'linear', 'cosine' over `decay_steps`). The teacher is a frozen second copy of the model's own layers (any number of stages, GPUs and nodes; LoRA, LoKr, DoRA, OPLoRA and full fine-tuning): on the student's GPU with one pipeline stage, and with `pipeline_stages > 1` a second forward-only pipeline split over the same stages, so every GPU holds 1/stages of it. Its output reaches the loss on the last stage with the targets. Without `path` it is the model the run starts from; `path` names another checkpoint of the same architecture, read the way `[model]` reads its own weights. MOSS-Image keeps its own `[teacher]` (noise-level lambda) and takes `path` too; anima_refiner keeps the stock-Anima form (`transformer_path` / `llm_path`) and without them distills toward its own starting weights. See [docs/training-options.md](docs/training-options.md). Not run on a GPU yet.
  - `tools/check_moss_heal.py`: tells you whether a MOSS-Image model is healed (stream peak and float16 headroom, top-k share of the attention and FFN writes, largest weight over its tensor's RMS), optionally next to an unhealed reference.
- 2026-11-11
  - `[outlier_decay]` works with every optimizer of the project: for those whose step is not their learning rate (Prodigy, Automagic, every `pytorch_optimizer` class) set `lr`, the step size the rate refers to (the schedule still shapes it); the CPU-offload optimizer's host weights are decayed too. Optimizers that keep a second copy of the weights (schedule-free, Lookahead, Ranger, ...) are refused by name.
  - `examples/moss_image/moss_image_heal.toml`: the recipe of the [MOSS-Image-heal](https://huggingface.co/KBlueLeaf/MOSS-Image-heal) model card (full fine-tune with `[model.stream_loss.write]` and `rms`, `[teacher]` at weight 1.0 and `[outlier_decay]` at rate 12, cap 64 -> 16, text refiner frozen); the values the card does not state are marked in the file.
  - `compute_dtype = 'float16'` (storage stays in `dtype`, e.g. float32 master weights) trains MOSS-Image in float16 as the MOSS-Image-heal card's run did: a dynamic loss scale (`[loss_scale]`, steps that overflow are dropped and the scale halves) and `fp16_fix = 'online'`, which carries the residual stream at 1/16 of its size without changing the function, for the Base/SFT weights whose stream peaks near float16's limit; a healed model needs no fold. See `docs/supported_models.md`.
  - `python tools/check_moss_heal.py --model ...` measures the stream peak, the write shares and the weight outliers of a MOSS-Image model and says whether it is healed (`--reference` puts an unhealed model's numbers beside it).
  - P-H3-Image takes several pictures per sample: `control_path_2` ... `control_path_9` next to `control_path` (ComfyUI's `image_1` ... `image_9`; the prompt names them `<Picture 2>`, ...). The first is the image to edit, cropped to the target's bucket as before (a directory with only `control_path` keeps its caches); the others are scaled within the target's pixel area. Samples of a batch may have pictures of different sizes (padded and masked). Set the width and height of ComfyUI's P-H3-Image Conditioning node to the size you trained at, so it sizes the pictures the same way. MiniMax H3 video: a micro-batch mixing clips with and without audio is refused with a message.
- 2026-11-10
  - Support MiniMax-H3-Image (MiniMaxAI, 33B): text to image and editing (reference images from `control_path`, `control_path_2`, ..., each encoded at its own size as ComfyUI and AI Toolkit do; samples of a batch may have references of different sizes), with every adapter type, full fine-tune, `[fp8_training]`, block swap, per-component learning rates and every caching option. The transformer, VAE and text encoder are read from ComfyUI's files, the official repository (`transformer/` shards with `pdd_fused_heads.safetensors`, `vae/`, `text_encoder/`) or its diffusers folders (`transformer_diffusers/`, `vae_diffusers/`). Saved models are ComfyUI files; `save_dtype` leaves the output heads in float32. `timestep_sample_method = 'pdd_grid'` (the default with the PDD bank) trains on the six sigmas the sampler runs (as AI Toolkit does), each through its own output head; with the other methods a sample trains through the head of its noise interval (`train_pdd_head`). See [supported models](docs/supported_models.md#minimax-h3-image) and `examples/minimax_h3_image.toml`. ComfyUI is updated to v0.45.0 for it.
  - Fixed: MiniMax H3 samples without audio failed on ComfyUI 0.45 (its layout has no audio segment then); a full fine-tune of MiniMax H3 or P-H3-Image was saved without `rope.inv_freq` and the other buffers ComfyUI detects the model by, so ComfyUI could not load it.
- 2026-11-05
  - Support P-H3-Image (PrunaAI's MiniMax H3 fine-tune): text to image and editing (a `control_path` per directory, one reference image), with every adapter type and full fine-tune. Captions with a control image are encoded with the image as ComfyUI's P-H3-Image Conditioning node encodes them. See [supported models](docs/supported_models.md#p-h3-image) and `examples/p_h3_image.toml`. ComfyUI is updated to fb2b26fda for it.
  - Fixed: a model quantized by NVIDIA ModelOpt (ComfyUI checkpoints with `pre_quant_scale`, such as nvfp4) trained with dequantized weights (adapters on a quantized base) lost that input scale, so every such layer computed a different output than the checkpoint's. The scale now goes into the dequantized weight.
  - FP8 training with NVIDIA Transformer Engine, for every model, adapter (LoRA, LoKr, DoRA, OPLoRA) and full fine-tune: an `[fp8_training]` table. The Linear layers of the transformer blocks run their GEMMs (forward, input gradient and weight gradient) in fp8 with block scaling (`recipe = 'block'`, default), one scale per tensor (`'current'`) or MXFP8 (`'mxfp8'`, data-center Blackwell); `attention = true` (opt-in, Hopper and newer) runs attention in fp8 too. Weights, checkpoints and saved adapters stay as they are; sampling previews run bf16. `tools/check_fp8_training.py` checks a GPU, the error against float32 and the speed-up. See [FP8 training](#fp8-training).
- 2026-11-02
  - Five opt-in training settings ported from KohakuMossTrainer, all off by default (a config that does not mention them trains as before). See [docs/training-options.md](docs/training-options.md).
    - `skip_nonfinite_steps = true` (every model, every training type): an optimizer step whose gradient has a NaN or inf is dropped, leaving the weights, optimizer state and LR schedule as they were, and counted in `train/nonfinite_skipped`; `nonfinite_patience` (default 8) stops the run after that many in a row.
    - `weight_decay_target = 'start'` and `weight_decay_to_one = '<regex>'` (full fine-tune, every model): weight decay pulls each weight toward the weights the run started from instead of toward 0, and the named tensors toward 1.
    - `lora_plus_ratio` in `[adapter]` (LoRA, OPLoRA, DoRA): LoRA+, the `lora_B` factors learn that many times faster than `lora_A`.
    - `lr_scheduler_min_ratio` (`cosine` and `linear`): the schedule ends at that fraction of each group's learning rate instead of at 1e-6 (cosine) or 0 (linear).
    - `[teacher] loss_weight` (MOSS-Image, LoRA and full fine-tune): distillation toward the starting model.
  - `examples/moss_image/moss_image_lora_kohakumoss.toml` and `moss_image_full_kohakumoss.toml`: the LoRA and full fine-tune settings of KohakuMossTrainer's base recipes written as diffusion-pipe configs (batch, engine and Muon details differ; each file says where). `genericoptim` (Muon) is accepted by `weight_decay_target`.
- 2026-11-01
  - Fixed: with `[model] attention = 'sdpa'` and activation checkpointing, models built on ComfyUI (MOSS-Image, Flux 2, Z-Image, Qwen-Image 2.1, ...) could stop in the first backward with `CheckpointError: Recomputed values for the following tensors have different metadata than during the forward pass` on Hopper / Blackwell with PyTorch 2.9+, when the caches were complete. PyTorch's SDPA kernel order is now settled at startup and printed; `[model] sdpa_prefer_cudnn` (default `false`) chooses which order. `tools/check_sdpa_priority.py` checks it on a GPU. See [PyTorch SDPA kernel order](#pytorch-sdpa-kernel-order).
  - `--resume_from_checkpoint` is checked before the model loads and the datasets are scanned: a wrong run directory, a missing `latest` or checkpoint, a save that did not finish (empty files) and another `pipeline_stages` than the checkpoint's (unless `--reset_optimizer`) stop the run at once. The layer layout check runs as soon as the layers are built, before DeepSpeed and the optimizer.
  - Faster launches with complete caches and `reuse_metadata_cache = false`: the fingerprints that check the latent and text embedding caches against the metadata are read as Arrow columns and remembered next to the metadata files (`diffusion_pipe_digests.json`), instead of every rank hashing every row at every launch (about 1.5 h per process for 10M images before, a few minutes after; the first launch after updating hashes once more). Fingerprints keep their values, so no cache is re-encoded. Layout-caption models no longer read every caption at every launch on every rank. See [docs/note/warm-startup-cost.md](docs/note/warm-startup-cost.md).
  - Startup timing: `[startup] <phase>: <seconds>` lines as each phase ends, and a summary with the slowest rank per phase before the first step.
- 2026-10-31
  - `vae_dtype` and `latent_cache_dtype` in `[model]`, for every model that caches latents (`vae_dtype` was MOSS-Image's). `vae_dtype` is the precision the VAE encodes the images in; `latent_cache_dtype` is the precision the latents are stored in: `'float32'`, `'bfloat16'` or `'float16'` for both, and `latent_cache_dtype` also `'int8_rot'` (int8 after a block Hadamard rotation, a quarter of float32, error under 1%). Encode in float32 and store in float16 to halve the cache, or set only `vae_dtype` and the cache is stored in it. Left out, a model encodes and caches exactly as before, and its caches are kept; MOSS-Image keeps its default `vae_dtype = 'float16'` and its caches too. An image whose latents come out non-finite is encoded again in a wider dtype (bfloat16, then float32) with a warning, and a batch whose latents do not fit in the storage dtype is cached in float32 with a warning. A cache made with other values is rebuilt. Iris ignores both keys with a warning (it caches pixels). See [VAE precision and latent cache dtype](#vae-precision-and-latent-cache-dtype).
  - ComfyUI submodule updated to master 7c4390a6f.
  - `tools/check_flash_attention.py` lists the warnings raised while it ran. FlashAttention 4's `aux_data ... cannot be converted to a JitArgument` message comes from the CuTe DSL compiling a kernel; the checks above it say whether the results are right.
- 2026-10-29
  - FlashAttention-3 and -4 for every model: `[model] attention = 'flash3'` or `'flash4'` (default `'sdpa'`, which changes nothing). PyTorch's `scaled_dot_product_attention` is routed through FlashAttention, and the models that call flash-attn themselves (Wan, HiDream, HunyuanVideo, HunyuanImage-2.1, OmniGen2, Lumina 2) use it too; Iris maps the key onto its `attn_backend`. Calls FlashAttention cannot take run PyTorch SDPA and are counted, never dropped silently. See [FlashAttention](#flashattention). Changed: Wan and HiDream no longer pick FlashAttention-3 by themselves when it is installed; with `'sdpa'` they use flash-attn 2 if installed, else PyTorch SDPA (a line at startup says so). Fixed: Wan without flash-attn 2 ran SDPA without the text padding mask, so its cross-attention attended to the padding tokens.
  - `--cache_status`: prints how many files of each dataset directory (and of each bucket) have their latents and their text embeddings cached, counted in files, not captions, then exits. It reads what is cached, also from a run that was interrupted or is still caching, and encodes, clears and writes nothing. See [pre-caching](#pre-caching).
  - The progress bar of caching now shows the files done (`latents: 41%|... 4120/10000 [..., 4120/10000 files]`, `text_embeddings_1: ... 880/3000 files`), also for text embeddings, whose bar counts a file's captions one by one.
  - Caching shows where its time goes. The bar ends with `saving 12%, waiting 88%`: the share of the time the process that collects the results spent writing them to the cache, and waiting for the encoders and workers to send more. Each GPU rank prints a line every minute, `[CACHE] rank 0, last 60 s, 18 tasks: waiting for work 4%, encoding 71%, remembering rows 9%, moving results 16%`, which says what the GPU waited for. The results are now written by a thread of their own (at most `caching_write_queue_mb`, default 512, queued, then the process waits for the disk), and the workers run at most `2 * map_num_proc` batches ahead of what has been collected, so a slow disk can no longer pile finished batches up in memory. Two new top-level keys, next to `caching_batch_size`: `caching_write_queue_mb` (a number above 0, default `512`) and `caching_report_seconds` (0 or more, default `60`; `0` turns the per-rank lines off).
- 2026-10-28
  - `cache_path` (dataset TOML top level, or per `[[directory]]`, where it wins) writes the caches under another folder than `<directory>/cache`: each dataset directory gets its own subfolder (`<cache_path>/<directory name>_<hash of its absolute path>/<model>/...`, so equal names never collide). With several nodes the folder must be visible to every node under the same path, as the dataset is (every node resolves the string itself, with its own `~` and working directory; a path local to one node leaves the others with an empty cache). An existing cache is not moved. See `examples/dataset.toml`.
  - `use_cached_latents_only` and `use_cached_embeddings_only` (top level or per `[[directory]]`, default `false`) train on what an unfinished caching run left, without encoding more. With the latents option, only images whose latents are cached are trained; with the embeddings option, only captions whose embeddings (for every text encoder) are cached; with both, only samples that have both. The option left off still caches as usual, and with `cache_text_embeddings = false` the captions are encoded during training as ever, so the latents option alone is what limits the data. The startup log says how many samples are used (`training on the cached latents only: 41200 of 90000 samples`). The empty caption's embedding is still encoded when it is missing (one caption). A cache made for other inputs (images, captions or a setting changed since) or by another VAE or text encoder is refused, never cleared; `--regenerate_cache` is refused with these options. Data parallel ranks train on the samples every one of them can read. The cache now commits what it has written every 5 minutes, so an interrupted run keeps (and a resumed run skips) nearly everything it encoded; before, nothing was kept until a 10 GB shard was full.
  - A cache records the VAE or text encoder that fills it from its first row, not only once complete: a run resumed with another one rebuilds the cache instead of appending its rows to the other encoder's.
  - Refused: `max_cached_captions` with `online_captions` when text embeddings are not cached (the live caption was read by the wrong number), and `text_embedding_dtype` for a model that encodes its captions itself (MOSS-Image, SDXL, Wan, Cosmos-Predict2, Iris) with `cache_text_embeddings = false` is ignored with a warning.
  - float8 text embeddings: a token whose largest value is below about 6e-43 no longer decodes to NaN.
  - ComfyUI submodule updated to master 79cf64c (v0.43.0).
- 2026-10-27
  - MOSS-Image caches its latents in `vae_dtype` instead of float32 (ComfyUI's VAE always returned float32). Existing caches are kept and still work.
  - `text_embedding_dtype` in `[model]` chooses the dtype cached text embeddings are stored in, for every model: `'int8_rot'` (int8 after a block Hadamard rotation, about half the size of bfloat16 and finer than float8), `'float8'` (e4m3 with a scale per token, about half the size of bfloat16), `'bfloat16'`, `'float16'` or `'float32'`. They are read back in the text encoder's own dtype. See [text embeddings: cached or on the fly](#text-embeddings-cached-or-on-the-fly).
  - `max_cached_captions` (top level or per `[[directory]]`) keeps at most that many captions of each image, picked at random once per image; unset keeps them all. The pick is one seeded shuffle per image, so a smaller limit keeps a subset of what a larger one kept: with `reuse_metadata_cache = true`, lowering the limit re-encodes nothing and raising it encodes only the added captions.
- 2026-10-26
  - DoRA: set `use_dora = true` in a `type = "lora"` `[adapter]` table. It costs extra VRAM and step time. It cannot be combined with `oplora` (refused since 2026-10-28: the trained magnitude rescales the base weight and moves the subspace OPLoRA protects). The magnitude vector is saved as `<module>.dora_scale` (shape `(out, 1)`, the kohya name for SDXL), which ComfyUI and kohya read; ComfyUI measures the norm on the original weight, a small approximation (a few percent for a small adapter) of what PEFT trains with. Flux and SDXL resume a DoRA adapter through their own loader (diffusers would drop the magnitude); Flux's `fuse_adapters`, `tools/iris_merge_adapter.py --strength` and `tools/sample_anima_refiner.py --lora-strength` other than 1 refuse a DoRA adapter; the other models' `fuse_adapters` merge it through PEFT. Refused since 2026-10-28: `use_dora` with a float8 `transformer_dtype` or `diffusion_model_dtype`, and an `init_from_existing` of the other kind (a plain LoRA with `use_dora = true`, or a DoRA without it); EMA `ema_init_path` now reads a DoRA save.
- 2026-10-25
  - `--metadata_only`: scans the datasets, groups them into buckets and caches that metadata, prints the files per bucket, then exits, with no latents or text embeddings. See [pre-caching](#pre-caching).
  - `resolutions`, `min_ar`, `max_ar` and `num_ar_buckets` set only on a `[[directory]]` no longer fail with a `KeyError` when the top level leaves them out; a setting missing from both is named in the error.
  - Aspect ratio buckets from the images: with `enable_ar_bucket = true` and no `ar_buckets`, a `min_ar` or `max_ar` set neither on the `[[directory]]` nor at the top level is the narrowest or widest image of that directory, and a missing `num_ar_buckets` is the fewest buckets that crop no image by more than `max_ar_crop` (new, default 0.1: 10% of its width or height). Before, all three were required. See [aspect ratio buckets from the images](#aspect-ratio-buckets-from-the-images).
- 2026-10-24
  - `cache_text_embeddings = false` works for every model: the latents stay cached and each batch's captions are encoded during training with the model's own text encoders. Before, models other than Wan, Cosmos-Predict2/Anima, Iris and MOSS-Image ignored the setting and cached anyway. See [text embeddings: cached or on the fly](#text-embeddings-cached-or-on-the-fly).
  - Fixed AuraFlow's UMT5 and HunyuanImage-2.1's ByT5 text encoders running in train mode: their dropout (0.1) noised every cached embedding. Their text embedding caches are rebuilt on the next run (latents are kept). AuraFlow also no longer encodes an unused negative prompt per caption.
  - Fixed `size_buckets`: media were matched to a bucket by an index into the sorted, deduplicated aspect ratios, so unless the buckets were listed in increasing aspect ratio (each ratio once), images went to a bucket of another aspect ratio, and with image and video buckets together every image was dropped. Datasets whose buckets were affected rebuild their metadata and latent caches on the next run, `--trust_cache` included, and `tools/inherit_metadata_cache.py` refuses to copy metadata grouped before the fix.
  - Dataset caching on several nodes: the nodes take directories (metadata), then buckets (latents and text embeddings), from pools they share until none are left. See [multi-node training](#multi-node-training).
  - With `reuse_metadata_cache = false`, `--trust_cache` no longer reuses metadata grouped for other buckets: the buckets (aspect ratios, frame buckets or `size_buckets`) are recorded with the grouping, and a change rescans the dataset, as a run without `--trust_cache` does. Metadata grouped before this is checked against the current buckets, and an interrupted scan is never trusted. A train and an eval dataset reading one directory with the same caption settings must use the same buckets here (they share the cache), or set `reuse_metadata_cache = true`. `tools/inherit_metadata_cache.py` refuses a donor grouped by other buckets. Also, each caption setting of a directory keeps its own per-resolution copy of an AR bucket's metadata (rebuilt once, a quick pass); under `--trust_cache` a second setting used to read the first one's captions.
  - Faster metadata scan, on one node too: a directory is listed once without a stat per file, and image headers and caption files are read on `metadata_read_threads` threads per map process (default 16). On network storage the scan waits on each file open: measured with 3 ms per open, 16 threads scanned 5000 images 7x faster than one. On a local disk threads are slower (about 2.7x), so set `metadata_read_threads = 1` there. Cached metadata is unaffected.
- 2026-10-16
  - Support MOSS-Image (Base and SFT): LoRA, LoKr, OPLoRA and full fine-tuning, from a diffusers directory or ComfyUI single files (fp8 and comfy-quant included). See [supported models](docs/supported_models.md#moss-image) and `examples/moss_image/`. The transformer is ComfyUI's native MOSS-Image, and saved adapters and fine-tunes load in ComfyUI's own loaders.
  - Layout (JSON) captions for MOSS-Image and Ideogram4: a caption file holding the model's JSON prompt has its boxes rewritten for each bucket's crop, and tag operations skip it. Detection is per caption. The caption cache key of these two models changes, so their caption caches are rebuilt.
- 2026-10-15
  - `diffusion_model_dtype` now keeps every weight under the model's high-precision modules (e.g. `time_in`, `final_layer`, Krea2's `txtfusion`, MiniMax H3's `token_refiner`) in the base dtype, as intended; before, only weights directly in those modules were kept. This uses a little more VRAM (up to ~5% of the weights for Krea2).
  - Saved models, adapters and training checkpoints are written under a temporary name and renamed into place, so an interrupted save never leaves a torn one; a checkpoint's `latest` is written only once all its files are in place, so `--resume_from_checkpoint` always loads a complete one. A failed save now stops every rank instead of leaving them waiting. `keep_last_n_checkpoints` must be at least 2, and never removes the checkpoint `latest` names.
- 2026-09-28
  - Support Qwen-Image-2.1 (T2I training only).
- 2026-08-08
  - Add CFG-augmented training for MiniMax H3. You need to enable it, see the example TOML file. You probably always want to use either this, or a training adapter.
- 2026-08-06
  - Support MiniMax H3. Only T2I and T2VA training.
  - Modify dataset code to support audio from videos.
  - Allow training LoRAs directly on quantized models. This should theoretically work with any ComfyUI-based model (Z-Image and later, excluding Anima).
  - Simplified some latent caching code. If training Z-Image, Flux2, or Ernie-Image, make sure to `--regenerate_cache` because latent scaling is now done in the caching phase and not in the model.
- 2026-06-27
  - Add OPLoRA (orthogonal projection LoRA) to reduce catastrophic forgetting during LoRA training. Enable it with `oplora = true` and `oplora_rank` in the `[adapter]` table. See [docs/oplora.md](./docs/oplora.md).
  - Add the `cosine_with_restarts` LR scheduler (set `lr_scheduler = 'cosine_with_restarts'`, optionally `lr_scheduler_num_cycles`).
- 2026-06-24
  - Support Krea 2.
- 2026-06-07
  - Remove attention masking from Flux2. The model is supposed to take the full 512 length text embeds even with padding.
    - This gives slightly lower starting loss, but seems to make almost no difference to the final trained result. Still, it should theoretically be better now.
    - Delete cache folder or use `--regenerate_cache` or else you might get Tensor shape errors from the old cached files.
  - For ComfyUI-based models (Z-Image and later), support training directly from Comfy quantized weights, e.g. fp8_scaled.
  - Support Ideogram4.
- 2026-05-15
  - Initial LTX 2.3 support. Only T2I and T2V training for now, and no audio.
- 2026-04-23
  - Support Ernie-Image.

## Windows support
It will be difficult or impossible to make training work on native Windows. This is because Deepspeed only has [partial Windows support](https://github.com/microsoft/DeepSpeed/blob/master/blogs/windows/08-2024/README.md). Deepspeed is a hard requirement because the entire training script is built around Deepspeed pipeline parallelism. However, it will work on Windows Subsystem for Linux, specifically WSL 2. If you must use Windows I recommend trying WSL 2.

## Installing
Clone the repository:
```
git clone --recurse-submodules https://github.com/tdrussell/diffusion-pipe
```

If you alread cloned it and forgot to do --recurse-submodules:
```
git submodule init
git submodule update
```

Install uv: https://docs.astral.sh/uv/getting-started/installation/
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the environment. uv will download Python 3.12 automatically if you don't have it. Run this from the diffusion-pipe directory:
```
uv venv --python 3.12
source .venv/bin/activate
```
You need to activate the environment (`source .venv/bin/activate`) in every new shell before training.

Install PyTorch first. It is not listed in the requirements file, because certain GPUs sometimes need different versions of PyTorch or CUDA, and you might have to find a combination that works for your hardware. As of this writing (October 26, 2025), PyTorch 2.9.0 with CUDA 12.8 works on my 4090, and is compatible with the current latest flash-attn 2.8.3:
```
uv pip install torch torchvision torchaudio
```
To get a specific CUDA build, use the matching index, e.g. `uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`. See https://pytorch.org/get-started/locally/.

Install all three from the same official PyTorch CUDA index, so their versions match. All three
are required: `models/base.py` uses `torchaudio` for video-audio resampling, and the vendored
ComfyUI imports it at module scope as well, so omitting it prevents every model module from
loading. Leaving it out fails with a message naming the fix, rather than a bare import error from
inside a vendored file.

Install nvcc (the CUDA compiler). Deepspeed and Flash Attention need it to compile CUDA code. Try to match the CUDA version of PyTorch (check with `python -c "import torch; print(torch.version.cuda)"`). Any of these work:
- Your Linux distro's CUDA toolkit package, or NVIDIA's installer: https://developer.nvidia.com/cuda-downloads
- conda, if you already use it: https://anaconda.org/nvidia/cuda-nvcc

If nvcc isn't on your `PATH`, set `CUDA_HOME` to the toolkit directory (e.g. `export CUDA_HOME=/usr/local/cuda`).

Install the rest of the dependencies:
```
uv pip install -r requirements.txt
```

(Optional) Install Flash Attention. It's not in the requirements file. Some models need it. It builds against your installed PyTorch, so build isolation has to be disabled:
```
uv pip install flash-attn --no-build-isolation
```

(Optional) Install NVIDIA Transformer Engine for [FP8 training](#fp8-training) (`[fp8_training]`). It's not in the requirements file either: it compiles against the installed PyTorch and needs the CUDA toolkit (`nvcc`) and cuDNN 9.12 or newer, which a plain `pip install -r requirements.txt` cannot assume. Runs without `[fp8_training]` never import it.
```
uv pip install --no-build-isolation 'transformer_engine[pytorch]'
python tools/check_fp8_training.py
```

If you prefer conda or a plain venv, that works too: create a Python 3.12 environment and use `pip install` in place of `uv pip install` in the commands above.

## Updating
```
git pull
git submodule update
```
Make sure to run `git submodule update` in case any submodule has been updated to a new commit.

The current ComfyUI pin needs `comfy-aimdo>=0.6.0` and `comfy-kitchen>=0.2.40` (the Flux 2 VAE
runs on comfy-kitchen kernels on CUDA). After `git submodule update`, run
`pip install -r requirements.txt` inside your project environment, and run the
[upstream API audit](docs/note/upstream-api-drift-audit.md) after submodule changes.

### Updating dependencies
Most dependencies are intentionally left unpinned in the requirements.txt file. If you want to update them to the latest version, you can run ```uv pip install -r requirements.txt -U``` (with the environment activated).

## Dataset preparation
A dataset consists of one or more directories containing image or video files, and corresponding captions. You can mix images and videos in the same directory, but it's probably a good idea to separate them in case you need to specify certain settings on a per-directory basis. Caption files should be .txt files with the same base name as the corresponding media file, e.g. image1.png should have caption file image1.txt in the same directory. If a media file doesn't have a matching caption file, a warning is printed, but training will proceed with an empty caption.

For images, any image format that can be loaded by Pillow should work. For videos, any format that can be loaded by ImageIO should work. Note that this means **WebP videos are not supported**, because ImageIO can't load multi-frame WebPs.

### Multi-caption and tag augmentation

An image can have more than one caption. `captions.json` holds a list per image, and every
caption in that list becomes its own training sample — nothing is picked at random and
discarded. A `.txt` sidecar is one caption by default, newlines included; set
`multiline_captions = true` to treat each non-empty line as a separate caption instead. That
one is opt-in because turning it on changes how many samples an existing dataset produces, and
like `cache_shuffle_num` it needs `--regenerate_cache` to take effect.

Two caption augmentations, both off by default and both settable per directory or dataset-wide:

| Setting | What it does |
| --- | --- |
| `cache_shuffle_num` / `shuffle_tags` | Shuffle the tag order. `cache_shuffle_num` caches that many shuffled variants per caption. |
| `tag_dropout_rate` | Drop each tag independently with this probability. At least one tag always survives — an all-dropped caption is the *unconditional* embedding, which the trainer already produces deliberately, so minting more of them would quietly change the conditioning ratio. |

`prefix_tag_caption` says which captions those apply to. A dataset that mixes tag lists with
natural language should not have its prose shuffled on commas; mark the tag captions with a
prefix and only they are augmented:

```toml
prefix_tag_caption = "Special: "
```

The marker is **stripped before training**, so `"Special: a, b, c"` is trained as `"a, b, c"`.
Matching **ignores case**, and both the marker and what follows it are stripped of surrounding
whitespace — `"Special:"`, `"special: "` and `"SPECIAL:"` all match, and `"SPECIAL:   a, b"`
still trains as `"a, b"`. Unset (the default) means the dataset is not annotated and every
caption is treated as tags, which is how this repo behaved before the setting existed.

### Balancing rare tags (`tag_balance`)

A tag-captioned dataset is usually a long tail: a few tags on most images (`1girl`) and thousands on a handful. With
`tag_balance = true` the dataset is scanned once before training, the images carrying each tag are counted, and the
images of rare tags are repeated so that every tag is seen about as often as the tags of a mid-sized group. Off by
default; settable dataset-wide or per `[[directory]]`.

```toml
tag_balance = true
# Defaults, all optional:
tag_balance_max_repeat = 8          # a whole number: an image is repeated at most this many times (n)
tag_balance_min_tag_count = 4       # tags on fewer images than this are ignored (typos, names, noise)
tag_balance_target_percentile = 75  # the level to raise tags to is at most this percentile of the tags' image counts
tag_balance_max_growth = 2.0        # the epoch grows at most this much; the level is lowered until it fits
tag_balance_scope = "directory"     # "all": the directories that say "all" count their tags together
```

How it behaves:

- Every image of a rare tag gets the same repeats: if the level is 32 images, a tag on 4 images becomes 32 samples by
  repeating each of the four 8 times (`tag_balance_max_repeat = 8`), never one image 28 times; with a level of 12 each of the
  four is repeated 3 times. An image with several tags follows its rarest tag. The repeats are whole numbers; a fraction is
  rounded up for a share of the images chosen by a fixed draw per image (so the result does not depend on the order of the
  files), and the rounded-up repeats are given back, highest draw first, if the epoch would be longer than
  `tag_balance_max_growth` times the images.
- The level is bounded three ways, so a Danbooru-like dataset (hundreds of thousands of tags) and a dataset of real-world
  tags are treated by the same arithmetic: the percentile ignores the most common tags, `min_tag_count` ignores
  the noise, and `max_growth` spreads a fixed budget of extra samples over the tags that need it most. No dataset can turn
  into a few images repeated hundreds of times.
- The copies of an image are spread through the epoch, not placed next to each other.
- Tags are the captions split on `cache_shuffle_delimiter` (default `, `, matched exactly: `a,b` without the space is one
  tag, and the run warns when most tags look like that), lowercased and stripped; nothing is merged. An image with several
  tag captions has the union of their tags. Lines that `enable_remove_non_latin` removes are not counted. With `prefix_tag_caption` set, only the captions with the
  marker count (a prose caption is not a tag list); JSON captions (layout, boxes, palette) are skipped.
- It multiplies `num_repeats`. The statistics are the original captions, before `max_cached_captions`, `cache_shuffle_num`, `shuffle_tags`,
  `tag_dropout_rate` and `caption_prefix` (a tag of a caption the limit does not encode is still a tag of the image), so none of those changes them (or makes them be computed again). The statistics
  are of the images of the directory, not of the ones the run ends up training on: images that fit no bucket or that
  `use_cached_*_only` leaves out are still counted. With `batch_fill_strategy = "fill"` the copies of a repeated image are
  filled in as `num_repeats` copies are (masked), never as new samples.
- Nothing that was cached is invalidated: the repeats only repeat rows of the iteration order at the start of a run.
  Latents and text embeddings stay as they are, with cached or on-the-fly text embeddings, cached or on-the-fly latents,
  `use_cached_*_only` and `caption_sampling = "random_per_epoch"` (each copy draws its own caption). Adding or removing a
  folder changes only the tables of the directories that see it (every directory with the default scope counts its own
  tags; `tag_balance_scope = "all"` counts the directories that say `"all"` as one dataset, an image that is in two of them
  once, and they need the same `tag_balance_*` settings). The tables are kept next to the directory's source snapshot (with `reuse_metadata_cache = false`, in its cache directory) and
  are computed again when the source scan (`--regenerate_cache`, files added or removed), the settings that decide which
  captions are counted or the `tag_balance_*` settings change.
- It works with `reuse_metadata_cache = true` (the default: the tags are counted from the source metadata snapshot) and with
  `false` (the cached metadata has its captions shuffled, dropped and prefixed, so the captions are read again from
  `captions.json` and the caption files, once, for the images the metadata trains on; a stored table is found at the next start
  without opening a caption file, and a run without `--trust_cache`, which rescans, reads them again). `online_captions`
  and `augment_at_runtime` follow the same rule. It is ignored for eval datasets.
- Every rank loads or computes the same table (a digest is compared across ranks and the run stops if they differ), so it
  works on one GPU, many GPUs and many nodes; the scan takes seconds (3 s for a 240 000-image Danbooru subset) and is
  done once.

The start of a run prints what it does. To see it before training, or to try other numbers, run the tool with the
`pixels_round_to_multiple` of the model that will train (16 for most models, 32 for Beers, HunyuanImage and LTX-Video; the
snapshot and the tables are kept per value) and its `--framerate` for a video model:

```bash
python tools/tag_balance_report.py --dataset dataset.toml --model iris --round-to-multiple 16 --max-repeat 4 --max-growth 1.5
```

Measured with the defaults on random subsets of the Danbooru tags (long tail) and of the YFCC100M user tags (real-world
tags). "Tags that reach 80%" is the share of the tags that have fewer images than the level and end with at least 80% of
it after the repeats; the run prints the mean share of the level that the tags reach instead (on 30 000 Danbooru images:
69% before, 99% after, the rarest tenth of the tags 30% before, 98% after).

| Images | Danbooru: tags that reach 80% | growth | YFCC: tags that reach 80% | growth |
| --- | --- | --- | --- | --- |
| 3 000 | 14% -> 99% | x2.00 | 10% -> 100% | x1.64 |
| 30 000 | 11% -> 100% | x2.00 | 7% -> 100% | x1.78 |
| 200 000 | 8% -> 100% | x2.00 | 7% -> 100% | x1.89 |

The level is 10-17 images, never more than x2 samples per epoch, with at most 7% of the tags above twice the level.

Over millions of images raise `tag_balance_min_tag_count`: with 4, nearly all the added samples go to tags with 4 to 20
images, because there are so many of them. How much more often the tags are seen, on 1.5 million Danbooru posts with
`tag_balance_max_growth = 1.25` and `tag_balance_max_repeat = 4`:

| `tag_balance_min_tag_count` | tags on 4-20 images | 20-50 | 50-100 | 100-200 | 200 and more |
| --- | --- | --- | --- | --- | --- |
| 4 | x1.93 | x1.27 | x1.26 | x1.28 | x1.28 |
| 20 | x1.27 | x1.77 | x1.27 | x1.28 | x1.28 |
| 50 | x1.26 | x1.28 | x1.76 | x1.31 | x1.29 |
| 100 | x1.27 | x1.29 | x1.30 | x1.71 | x1.30 |

Both augmentations are applied when the text embeddings are **cached**, so changing either needs
`--regenerate_cache`, and each cached variant is a separate training sample. That means
`tag_dropout_rate` with `cache_shuffle_num = 0` gives exactly **one** frozen draw — permanent tag
deletion, not augmentation. Raise `cache_shuffle_num` to cache several draws; the code warns if
you don't.

They are applied fresh per sample in two cases: when the model caches no text embeddings at all
(so the caption string is what gets encoded every step — SDXL always, any model with
`cache_text_embeddings = false`), and on the `online_captions` path below. A model that caches
*some* encoders and reads the caption for others, like HiDream with cached embeddings, is
deliberately excluded: re-augmenting text whose embedding is already frozen would make the two
disagree.

### Choosing which caption an image trains on

By default **every** caption is its own training sample: an image with three captions appears
three times per epoch, and one epoch is `n_images × n_captions`. Nothing is picked at random and
discarded.

```toml
caption_sampling = "random_per_epoch"
```

switches to one sample per image, with a caption drawn at random on every access — so an epoch is
`n_images` and an image gets a different caption on each pass. Every caption's embedding is still
cached; the draw is just an index into that cache, so it costs nothing extra to cache. The same
draw selects the caption text and its embedding together, so the two can never disagree.

This also restores tag augmentation with cached embeddings: with `cache_shuffle_num = 10` the
cache holds ten shuffled/dropped variants per caption, and each epoch draws a different one.

### Whole-caption dropout and line filtering

Dataset TOML supports `caption_dropout_rate` (a probability in `[0, 1]`) and
`enable_remove_non_latin` (a boolean, default `false`), globally or per `[[directory]]`.
Whole-caption dropout is re-drawn on every sample access, including with cached embeddings:
the caption and every cached text encoder switch together to the conditioning for `""`.
An explicit rate overrides the training TOML's `uncond_fraction`; an absent rate preserves it.
Changing the rate does not invalidate caches.

Line filtering removes whole lines containing the requested non-Latin Unicode ranges in
memory before augmentation/encoding. Source caption files stay unchanged. Tag markers are
excluded from the check, and fully filtered captions remain empty without a training prefix.
Changing the filter flag separates caption metadata and refreshes text embeddings as needed,
while unchanged image latents are reused. See [caption processing](./docs/caption-processing.md)
for exact ranges, precedence, examples, cache behavior and validation commands.

To select whole images/videos, set dataset `require_non_latin_caption = true` to keep
only media with at least one non-Latin source-caption line, or `false` to exclude any
such media. All alternative captions follow the selected image. Omit the setting to keep
normal behavior. This selection runs before caption processing and also applies to corpus
export/dataset-driven distillation. Configuration profiles reference compatible existing
latent/text tensors instead of duplicating each selected subset. New caption inputs still
need text encoding. See [cache profiles](./docs/caption-processing.md#source-snapshots-and-cache-profiles).

### `online_captions`

```toml
online_captions = true
```

With `reuse_metadata_cache = false`, this reads captions from `captions.json` at access time instead of from the cached metadata, so you can
edit captions without rebuilding the metadata cache. It does **not** change how many samples an
image produces. And note the caption text only reaches the model when the model does not have a
cached embedding for it — with text embeddings cached, editing `captions.json` changes nothing
until you regenerate the cache.

The default `reuse_metadata_cache = true` freezes source captions, including online captions,
in a metadata snapshot until `--regenerate_cache`. On-the-fly text encoding still encodes
the processed snapshot caption every step; it does not require a text embedding cache.

## Supported models
See the [supported models doc](./docs/supported_models.md) for more information on how to configure each model, the options it supports, and the format of the saved LoRAs.

## Training
**Start by reading through the config files in the examples directory.** Almost everything is commented, explaining what each setting does. [This config file](./examples/main_example.toml) is the main example with all of the comments. [This dataset config file](./examples/dataset.toml) has the documentation for the dataset options.

Once you've familiarized yourself with the config file format, go ahead and make a copy and edit to your liking. At minimum, change all the paths to conform to your setup, including the paths in the dataset config file.

Launch training like this:
```
NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" deepspeed --num_gpus=1 train.py --deepspeed --config examples/hunyuan_video.toml
```
RTX 4000 series needs those 2 environment variables set. Other GPUs may not need them. You can try without them, Deepspeed will complain if it's wrong.

If you enabled checkpointing, you can resume training from the latest checkpoint by simply re-running the exact same command but with the `--resume_from_checkpoint` flag. You can also specify a specific checkpoint folder name after the flag to resume from that particular checkpoint (e.g. `--resume_from_checkpoint "20250212_07-06-40"`). This option is particularly useful if you have run multiple training sessions with different datasets and want to resume from a specific training folder.

Please note that resuming from checkpoint uses the **config file on the command line**, not the config file saved into the output directory. You are responsible for making sure that the config file you pass in matches what was previously used.

### Stopping a run
- **By hand**: create an empty file `save_quit` in the run directory (`touch <run dir>/save_quit`). The run looks for it
  once a second at the most, between two steps; it saves a training checkpoint and quits. `save` instead of `save_quit`
  saves and goes on; `save_restart` saves and quits with SIGTERM's exit code, which counts as a failure, so that a job with
  a restart policy starts again.
- **SIGTERM**, which is how Kubernetes, Slurm and the spot markets take a machine back: the same, on every rank and node,
  even when only one process got the signal. The exit code is 143, so a job with a restart policy starts again; keep
  `--resume_from_checkpoint` in its command. `save_on_sigterm = false` at the top level restores the immediate end.
  An evaluation or a round of previews under way is cut short, and the checkpoint is written before a model that is due.
- In the last step of a run neither changes anything: it saves its final model and a checkpoint and ends by itself. If it is
  killed there, the resume makes up for whichever of the two is missing.

What to know for a cluster:
- `torchrun` and DeepSpeed's per-node launcher pass the signal on and **kill the training processes 30 seconds later**; that is
  not a setting of either. (DeepSpeed's waits so for one process after the other. Since the first one it kills ends the others,
  a node is free after about a minute at the most.) A save (plus the step under way) that takes longer is cut off, and the run
  resumes from the checkpoint before it, which stays whole. For large checkpoints let the pod create `save_restart` before it is
  signalled, with a `preStop` hook that waits for the training to end:
  ```yaml
  terminationGracePeriodSeconds: 1800
  containers:
    - lifecycle:
        preStop:
          exec:
            command: ["bash", "-c", "touch \"$(ls -dt /output/run/*/ | head -1)save_restart\"; while pgrep -f '[t]rain.py' >/dev/null; do sleep 2; done"]
  ```
- `terminationGracePeriodSeconds` is 30 by default; the hook's time counts toward it.
- The launcher must get the signal: a shell that is the container's first process does not pass it on, so end the script
  with `exec`. The `deepspeed` command without a hostfile does not pass it on either: use `exec torchrun ...`, or
  `exec python -m deepspeed.launcher.launch ...`, or signal the training processes: `pkill -TERM -f '[t]rain.py'`.
- The exit code 143 is that of the training processes. `torchrun` ends with 1 then, and DeepSpeed's launcher with 1 when it got
  the signal itself; for Kubernetes either is a failure, so `restartPolicy: OnFailure` starts the job again.
- A run that hangs or was stopped with Ctrl+C and still holds GPUs: `pkill -KILL -f '[t]rain.py'` on each node. A process that
  stays after that is in state `D` (`ps -eo pid,stat,wchan:30,cmd`): it waits for a disk or network volume and ends when
  that answers, or with the container.
- Another node's volume may show `save_quit` a little later than you made it (NFS: up to a minute). One that is left when a run
  ends or starts is removed and ignored.
- `--resume_from_checkpoint` refuses to start when there is no checkpoint yet, so the first start leaves it out:
  `if ls /output/run/*/latest >/dev/null 2>&1; then RESUME=--resume_from_checkpoint; fi`, and `$RESUME` in the command.
- The refiner distillation goes on with `resume_from = 'latest'` in its `[student]` table. Without it a restarted job begins
  at step 0 again. The Turbo LoRA goes on by itself.
- Iris's own trainer for the full Turbo distillation does not save on SIGTERM (it saves every `save_every` steps and goes
  on with `--auto-resume`).

### Previews while training
```toml
[preview]
every_n_steps = 500               # and/or every_n_epochs
before_first_step = true          # also the model as it starts (default false; not repeated by a resume)
prompts = ['a red fox in the snow', 'a street at night, rain']
width = 1024
height = 1024

[[preview.sample]]                # a prompt with settings of its own and, for models that take them, reference images
prompt = 'the same person, reading in a library'
reference_images = ['/data/person.png']
seed = 7
```
They are saved as `<run dir>/previews/step<N>/00.png`, `01.png`, ... (`.mp4` for more than one frame) and logged to
TensorBoard and wandb. `previews/prompts.txt` lists the prompt and the settings behind each number. The same number has the
same noise at every step, so the pictures of two steps can be compared.

| Key | Default | |
| --- | --- | --- |
| `width`, `height` | the first size of the dataset | rounded to what the model can make |
| `frames` | 1 (33 for image-to-video models) | video models; 1 is an image |
| `seed` | 0 (MOSS-Image: `sample_seed` in `[model]`) | |
| `steps`, `cfg`, `shift`, `negative_prompt`, `guidance` | the model's own | `cfg = 1` runs one forward per step instead of two; `guidance` is the embedded guidance of FLUX.1-dev, FLUX.2-dev and HunyuanVideo |
| `weights` | `'ema'` with `ema_decay`, else `'model'` | `'both'` makes two of each |

All but `weights` can stand in `[preview]` for every sample and in a `[[preview.sample]]` for itself. A key the model has no
use for is named in the log and ignored.

- **What it costs**: `steps` forwards per sample, twice that with `cfg` other than 1 (three times for
  a Beers edit; MOSS-Image adds one in the steps of its skip-layer guidance). With several GPUs each takes some of the
  samples, so as many samples as GPUs cost no more time than one. The GPUs of a pipeline, and all GPUs with
  `[zero] stage = 3`, make every sample together.
- **What it does not change**: the weights are the same bits afterwards, the random state too, so the run goes on as it would
  have without previews. The VAE waits in RAM. The text encoder is not needed again: prompts and references are encoded once,
  at start-up. A changed `[preview]` counts from the next start.
- **Memory**: a preview runs next to the gradients' and the optimizer's memory. A sample that does not fit is skipped with a
  warning and training goes on; a VAE that does not fit decodes in tiles, or an image on the CPU. With `pipeline_stages`
  above 1 or `[zero] stage = 3` running out of memory in the model itself ends the run, because the other GPUs wait in the
  middle of it: set `before_first_step = true` to find out at the start. While the average (`weights = 'ema'` or `'both'`) is
  sampled the trained weights wait in RAM: the size of the adapter, or of the whole model in a full fine-tune.
- With `min_t` / `max_t` in `[model]` (one of the two Wan 2.2 A14B experts) the run trains a part of the noise levels, and a
  preview still takes this one model through all of them: compare the steps of the run with each other, not with the release.
- `disable_block_swap_for_eval` applies to previews. `[fp8_training]` does not: they run in the model's own dtype.
- Videos have no sound, for the models that make both.
- One sampler serves all models: Euler steps on the model's schedule (DDIM for SDXL). It is made for comparing the steps of a
  run. A model's own pipeline, with its own solver, can give somewhat better pictures from the same save.
- `cache_latents`, `cache_text_embeddings`, adapters, full fine-tuning, block swap, pipeline stages, `[zero]` and several
  nodes all work with it. Iris Turbo configs do not use it: a Turbo LoRA has `sample_every` and `sample_prompts` in `[turbo]`.
  A wrong path or setting stops the run before the caching starts, not after it.

### Which saves stay
`keep_last_n_checkpoints = 3` keeps the last three training checkpoints (`global_step<N>/`) and, counted apart, the last
three `epoch<N>/` and the last three `step<N>/` models. To treat the models otherwise:
```toml
keep_last_n_checkpoints = 3
keep_last_n_models = 5              # or 'all'; unset: the same as keep_last_n_checkpoints
keep_model_every_n_steps = 10000    # step10000, step20000, ... stay for good, on top of the last five
keep_model_every_n_epochs = 10      # the same for the epoch<N>/ models
```
Both counts are at least 2. The start-up log says what will be kept. The newest save, the checkpoint `latest` names and
everything that is not a save directory are never deleted. After a run was taken back to an earlier checkpoint, the models
of later steps stay, uncounted, until it has passed them.

## Output files
A new directory will be created in ```output_dir``` for each training run. This contains the checkpoints, saved models, and Tensorboard metrics. Saved models/LoRAs will be in directories named like epoch1, epoch2, etc. Deepspeed checkpoints are in directories named like global_step1234. These checkpoints contain all training state, including weights, optimizer, and dataloader state, but can't be used directly for inference. The saved model directory will have the safetensors weights, PEFT adapter config JSON, as well as the diffusion-pipe config file for easier tracking of training run settings.

### Step metrics
Every `logging_steps` steps Tensorboard (and wandb) get, besides `train/loss`, the size of the step; every
`steps_per_print` steps the console gets the same numbers on one line:
- `train/loss_avg`: the loss averaged over the last `loss_average_steps` steps (100 by default). One step's
  loss depends more on the timesteps and noise it drew than on the weights, so it jumps around; the average is
  the one to read for whether the loss is still going down. `train/epoch_loss`, logged at the end of each epoch,
  is the average over the epoch. The checkpoint carries both, so a resumed run goes on with them.
- `train/loss_avg_reference` and `train/loss_avg_no_reference`: the same average for the steps with reference (control)
  images and for those without, each over its own last `loss_average_steps` steps. Only in a run that has both. The two
  losses are not on one level, so `train/loss_avg` also moves with the mix of the steps.
- `train/step_time` and `train/samples_per_sec`: the wall-clock seconds of the whole step and the samples per second they
  make. `train/batch_time`, `train/teacher_time` and `train/train_time` are its parts: getting the batches (reading them and
  whatever is encoded and prepared with them in the loader: captions, images, the `[teacher]` with one pipeline stage), the
  first stage's part of the `[teacher]` with `pipeline_stages` above 1 (its captions included for the models that encode them in
  their first layer, such as Wan and Iris), and the student's forward, backward and optimizer step. With `[rl]` and `[turbo]` the first is `train/make_time`: the
  rollout with its rewards. They are rank 0's clock: GPU work that nobody waits for before the student starts counts in `train_time`.
- `train/flow_loss`, `train/teacher_loss`, `train/distill_loss`, `train/distill_lambda`, with a `[teacher]`, for every model: the
  student's loss toward the data, its loss toward the teacher (how far the two are apart), that times lambda, and lambda.
  `train/loss` is `flow_loss + distill_loss`. anima_refiner's stock-Anima teacher mixes the two targets instead: it has
  `flow_loss`, `teacher_loss` and `teacher_lambda`, and `train/loss` is the loss toward the mixed target. Once lambda has
  decayed to 0 the teacher no longer runs and `teacher_loss` ends.
- `train/grad_norm`: the norm of the whole model's gradient before clipping, over every pipeline stage. This is
  the number `gradient_clipping` is compared with.
- `train/grad_clipped`: 1 on the steps that were clipped, 0 otherwise (with `gradient_clipping` above 0), so
  its average over a window is the share of clipped steps. Clipping most steps means `gradient_clipping` is
  below the usual norm and no longer only catches spikes.
- `train/update_norm` and `train/update_ratio`: the norm of the change the step made to the trained weights,
  and that over the norm of the weights before it. The ratio is how much of the weights one step moves, what
  the learning rate (and Prodigy's `d`, or a warmup) controls in the end. A ratio that climbs and stays well
  above its usual level often comes before a loss spike; one at 0 means the updates round away in the weights'
  dtype. Measuring it keeps a copy of the trained weights through the step: `log_update_norm` is on by default
  when training an adapter and off for a full fine-tune, where the copy is as large as the model.
- `train/lr`: the first parameter group's learning rate.

### Where the time of a step goes
Every `log_step_timing` steps (100 by default, and once after the first 10) the console gets a line such as
```
step 200 time, ms per step over the last 100: data 3.1  text_encoder 41  forward 260  backward 610  optimizer 9.4 ...  | sum 931, CPU waiting for the GPU 820
```
and Tensorboard and wandb get the same numbers as `time/<phase>`. `log_step_timing = 0` turns it off. The numbers are rank 0's, in
milliseconds per step (all micro batches together); where another GPU needs more than 1.2 times as long, its time stands behind them,
with its rank, node and stage (`data 12 (slowest GPU 28630: rank 8 on node2, stage 1 of 8)`).
With `pipeline_stages` above 1, `teacher`, `make`, `forward` and `backward` are this stage's part, and the parts of all stages together
stand behind them (`teacher 900 (all 8 stages 7200)`, `time/teacher_all_stages`). That is the work of the phase, not what it adds to the step: the stages overlap, each on another micro batch, or the student's
first stages already on the `forward` while the `teacher` is in the last ones.
The first two steps, evals, previews and saves are left out. The phases add up to the time of the step:

| Phase | What it holds |
|---|---|
| `data` | waiting for the dataloader workers. More than a few ms: see below |
| `text_encoder`, `vae` | encoding captions and images on the fly, the captions a `[teacher]` or a rollout encodes included |
| `inputs` | noise, timesteps and the copy to the GPU |
| `teacher` | the forwards of the `[teacher]`, without its captions |
| `make` | the rollout of `[rl]` or `[turbo]`, with rewards and the auxiliary network; its batches count as `data`, `text_encoder` and `vae` |
| `forward`, `backward`, `optimizer` | the training itself |
| `other_gpus` | sending to and waiting for other GPUs. With `pipeline_stages` above 1 a stage waits here while the first one loads and encodes the batch and while the others run the teacher and the student, so a large number is normal: look at what the other phases say |
| `reduce` | averaging the gradients and the loss over the GPUs. A GPU that is through with its batch waits here for the slowest one, whose time stands behind the phase that makes it slow |
| `after_step`, `ema` | what follows the step: projections and decays, `log_update_norm`, the average of the weights |
| `rest` | everything else in the loop, such as logging |

**Waiting for data.** When a GPU waits for data in more than 5% of the step, a second line says what the slowest dataloader does:
`Rank 8 on node2, stage 1 of 8 reads one batch in 28.1 s (50 MB, 2 MB/s), 1 at a time (dataloader_workers)`. A step cannot be shorter than that
time divided by the workers. What helps, in this order:
- `dataloader_workers`, as long as the volume gives more to several readers; each holds two batches in host memory. `cache_read_threads` for many
  rows or large ones, `media_decode_threads` for pictures decoded while training.
- `cache_path` in the dataset config on a disk of the node, when the volume itself is slow. Every node needs its copy.
- smaller rows: `text_embedding_dtype = 'int8_rot'`, for which the text embeddings are cached again.
- one node slower than the other, with `pipeline_stages` above 1: `pipeline_placement = 'stage_major'` puts the first stages, which do all the reading, on
  the first node. The activations of each pipeline then cross the network.

**GPUs at 100% that do little.** A GPU that waits for another one spins in NCCL and shows 100% utilization: look at the power (some 100 W of an A100's 400 W is waiting). With `pipeline_stages` above 1, only the first stage of each pipeline takes batches from the dataloader. When one is at 0% and all the other GPUs, on every node, at 100% with low power, the whole run is probably waiting for the data of that pipeline: compare `data` in the line above. After 60 s the console says which dataloader workers are late and what they are doing.

`train/batch_time`, `train/teacher_time` and `train/train_time` ([Step metrics](#step-metrics)) are the same step on rank 0's clock, by what the
loop was in: `batch_time` is `data`, `vae`, `inputs` and the captions encoded in the loader; `teacher_time` ends when rank 0 is through with
its own part of the teacher. It does not wait for the later stages (but in the first step): the student follows the teacher through them.

CPU work that is done while the GPU is still busy costs nothing and is counted nowhere; work the GPU has to wait for counts in the phase
that did it. Nothing waits for the GPU to be measured. `time/host_wait` is how long the CPU stood still for the GPU (reading the loss, the
check of `skip_nonfinite_steps`, the last EMA update): when it is near 0 the GPU is probably waiting for the CPU. The lines under the first
report name what else a phase holds in this run: with `activation_checkpointing` the second forward is part of `backward`, with `[zero]` most
of the averaging is, and with `compile = true` a text encoder that is part of the model's first layer counts as `forward`.

## FlashAttention
`[model] attention` picks the attention kernel for training, for every model:
```
[model]
attention = 'flash3'   # 'sdpa' (default), 'flash3' or 'flash4'
```
- `'sdpa'`: PyTorch's `scaled_dot_product_attention`, which picks flash-attn 2, cuDNN or memory-efficient attention by itself. Models that call flash-attn directly use flash-attn 2 when it is installed.
- `'flash3'`: FlashAttention-3, the `flash_attn_3` package built from the `hopper/` directory of [flash-attention](https://github.com/Dao-AILab/flash-attention) (`cd flash-attention/hopper && python setup.py install`; the build takes a long time). Hopper GPUs (H100, H200); Ampere / Ada only if the build has those kernels, and there it is no faster than flash-attn 2.
- `'flash4'`: FlashAttention-4, `pip install flash-attn-4` (`flash_attn.cute`, written in CuTe DSL). Hopper and Blackwell. It compiles its kernels the first time each configuration runs (head size, dtype, causal or not, one length or several; not each sequence length), so the first steps are slow.

How it works: after caching, `torch.nn.functional.scaled_dot_product_attention` is replaced by a function that sends each call FlashAttention can take to FlashAttention and the rest to PyTorch SDPA. FlashAttention takes float16 / bfloat16 inputs (float32 under autocast is cast as SDPA would), head_dim a multiple of 8 up to 256 (FA4 on Blackwell: up to 128, or 256 on B200 / B300), grouped-query attention, `is_causal` when queries and keys have the same length, and a key-padding mask (a bool mask, or a float mask of 0 and -inf / very negative values, that only says which keys of each batch item count), which runs as variable-length attention. Anything else (an arbitrary mask or bias, dropout, float32 without autocast, VAE attention with head_dim 512, ...) runs PyTorch SDPA. The first call of each kind is printed (`[attention] PyTorch SDPA runs a call FlashAttention-3 cannot take: a float mask with bias values ...`), and the counts of both, summed over all GPUs, are printed after the first step and at the end of training.

- Refused: `compile = true` with `'flash3'` / `'flash4'`, and Cosmos (Transformer Engine attention). Iris Turbo distillation ignores the key with a note.
- Iris: `attention = 'flash3'` is `attn_backend = 'fa3'`, `'flash4'` is `'fa4'`; setting both to different kernels is an error.
- HiDream's code needs flash-attn 2 or FlashAttention-3 installed to import at all, and HunyuanImage-2.1's needs flash-attn 2, whichever `attention` is set.
- Deterministic training (`torch.use_deterministic_algorithms`) is passed on to FlashAttention. FA3 has no deterministic backward for heads of 256, FA4 none on RTX Blackwell (compute capability 12): there the SDPA calls run SDPA, and the models that call flash-attn directly stop with an error.
- FlashAttention starts after caching: the VAE, text encoders and image encoders cache with the attention they use with `'sdpa'`. `--cache_only`, `--cache_status` and `--metadata_only` do not need FlashAttention installed.
- Iris runs its own fa3 / fa4 kernels, which take fewer setups: fa3 needs Hopper and the `flash_attn_3` package (`flash_attn_3.flash_attn_interface`), fa4 Hopper or datacenter Blackwell (10.x). Others are refused when the model loads, except in the runs that only cache.
- With xformers or SageAttention installed, ComfyUI runs the models built on it with those instead of PyTorch SDPA, so FlashAttention does not reach them; a warning at the start of training says so.
- `--nan_check` replays a non-finite layer with the default (FlashAttention where it can) and then with each PyTorch SDPA kernel, so it shows whether a NaN comes from FlashAttention.

To check a GPU and an install before training, run `python tools/check_flash_attention.py` in the training environment (no weights needed, 5-15 minutes, longer with FA4 while it compiles its kernels; `--quick` for shorter benchmarks). It checks FA3 and FA4, whichever import, against a float32 reference, on the mask kinds above, the helpers the flash-attn models use, a short training run, determinism and each model's own attention call (Wan, HiDream, HunyuanVideo, HunyuanImage-2.1, OmniGen2, Lumina 2, Iris), then times forward + backward against PyTorch SDPA on the shapes of the models here. It writes `flash_attention_check_<host>_<time>.txt` (and a `.json`) in the current directory as it goes.

### Batches of several caption lengths (packed attention)
The captions of a batch rarely have one length, so the shorter ones are padded and the model gets a mask that hides the padding. PyTorch's flash kernel refuses every mask, also one that hides nothing: such a batch then runs a slower kernel. MOSS-Image, which takes no mask, ran one call per caption length instead, and the GPU waited between small calls. One key changes both:
```
[model]
packed_attention = true   # default; 'split' or false
```
- `true`: a mask that hides nothing is dropped, and one that only hides padding is replaced by the tokens it keeps. PyTorch's flash kernel (or FlashAttention-3 / -4 with `attention = 'flash3'` / `'flash4'`, or fp8 attention) then runs the whole batch in one call, each sample at its own length. The result is the masked call's. At start-up a small forward and backward on the GPU checks that kernel against PyTorch's usual path; where it fails or is missing, `'split'` is used on that GPU and the log says why.
- `'split'`: the samples of a batch that keep the same number of tokens share one call without a mask, inside the attention only; everything else in a block still runs the whole batch. Any PyTorch kernel can take such calls.
- `false`: PyTorch gets the masks, and MOSS-Image runs one call of a block per caption length and set of reference sizes.

`'split'` and `false` are about the calls PyTorch SDPA runs. FlashAttention-3 / -4 and fp8 attention take padded calls packed with any value, and the captions lose the padding they were cached with either way.

Who gains what:
- Models that pad captions in the attention of their blocks: Ideogram 4 / 4.6, Z-Image, Krea 2, ERNIE-Image, Qwen-Image, Qwen-Image-2.1, HunyuanVideo-1.5, LTX-Video, LTX-2, MiniMax H3 / H3 image, P-H3-Image, Chroma, Anima and its refiner (text adapter and refiner blocks). Reference images of different sizes in a batch are padded and hidden the same way.
- MOSS-Image: samples with other caption lengths and other reference sizes share a call while the padding is at most 25% of the real tokens (attention leaves the padding out of its keys, the block's Linear layers run on it); beyond that they are split into more calls. With `[zero] stage = 3` every GPU has to call a block equally often, so the GPUs agree at each batch on the most calls any of them needs.
- Models trained with their padding visible keep it so: Flux, Flux 2 (up to 512 tokens; what a longer caption of the batch adds is hidden and packed), HiDream, SD3, AuraFlow, SDXL, the text of Wan, Cosmos-Predict2 and Anima's main model. There is no mask to remove, and hiding the padding would change what the model learnt.
- Iris and Beers have no key padding to pack (Iris's masks are of another kind, Beers's are causal), and Cosmos runs its attention through Transformer Engine: setting the key there prints a warning and does nothing.
- Lumina 2, OmniGen2, HunyuanImage-2.1 and HunyuanVideo already pack their batches with flash-attn; `attention` picks the kernel.
- Batches of one length, and `micro_batch_size_per_gpu = 1`, only gain where a model made a mask that hid nothing. Chroma, LTX-Video and Anima's refiner pad to a fixed length, so they have padding to pack in every batch.
- With `gradient_accumulation_steps` above 1 each micro batch is padded to its own longest caption, not to the longest of the step.

It works with every adapter and full fine-tunes, `pipeline_stages`, `[zero]`, block swap, activation checkpointing, `[teacher]`, `[rl]`, `[turbo]`, previews and eval. The caches of latents, reference images and text embeddings do not depend on it, nor do checkpoints and saved models: change it at any time. It is ignored with `compile = true`. After the first step and at the end the log counts the packed calls and the masks that could not be packed (a causal mask, say) with the reason.

`true` runs PyTorch's flash kernel for padded batches whatever `sdpa_prefer_cudnn` says; to have cuDNN take them, use `'split'` or `false`. With `'split'`, cuDNN builds a graph for every new length, which is slow while captions keep bringing new ones; and with PyTorch 2.11 to 2.14 on Hopper its backward can give NaN for some lengths. Keep `sdpa_prefer_cudnn = false` with batches of several lengths.

Tested on the CPU with tiny models, also against ComfyUI's own forward; not timed on a GPU yet. `python tools/check_packed_attention.py` does that on yours in a few minutes without any weights: it checks the kernels and a tiny model of each kind, then prints the time and memory of a step for one call per sample, PyTorch with the mask, both packed ways and FlashAttention where installed. It writes `packed_attention_check_<host>_<time>.txt`.

### PyTorch SDPA kernel order
With `'sdpa'`, PyTorch picks among its own kernels (flash, cuDNN, memory-efficient, math) in a priority order. PyTorch 2.9 and later change that order the first time SDPA runs in a process (cuDNN first on Hopper / Blackwell with a recent cuDNN), and ComfyUI's attention wrapper undoes the change when the first call happens inside it. Before this was handled, the first attention call of a run used cuDNN and its recomputation under activation checkpointing used flash, and the first backward stopped with `CheckpointError: Recomputed values for the following tensors have different metadata than during the forward pass`. It hit the ComfyUI-based models (MOSS-Image, Flux 2, Z-Image, Qwen-Image 2.1, ...) when the caches were complete, so nothing ran SDPA before training.

`train.py` now settles the order at startup, before caching and before the model loads, and prints it (`[attention] PyTorch SDPA kernel order: ...`). One key chooses which order:
```
[model]
sdpa_prefer_cudnn = false   # default
```
- `false`: PyTorch's default order (flash, efficient, math, cuDNN), what every call after the first already ran with.
- `true`: the order PyTorch picks for the GPU (cuDNN first where PyTorch prefers it). Calls inside ComfyUI's own wrapper keep its order (flash first) either way, and batches of several caption lengths run the flash kernel unless `packed_attention` is `'split'` or `false`.

`python tools/check_sdpa_priority.py` checks it on a GPU (no weights; a minute or two): it runs a checkpointed attention layer through ComfyUI's wrapper in fresh processes, without the fix and with both settings, and prints the kernels each forward and recomputation ran. See [docs/note/sdpa-priority-checkpoint-mismatch.md](docs/note/sdpa-priority-checkpoint-mismatch.md) for the details.

### PyTorch SDPA backends and their settings
With `attention = 'sdpa'` (and for the calls FlashAttention-3 / -4 cannot take), `torch.nn.functional.scaled_dot_product_attention` runs the first backend in its priority order that accepts the call. From PyTorch's own checks (`aten/src/ATen/native/transformers/cuda/sdp_utils.cpp`):

| Backend | Takes | GPUs |
| --- | --- | --- |
| `flash` (flash-attn 2, built into PyTorch) | float16 / bfloat16, no `attn_mask` (`is_causal` only with equal query and key lengths), head_dim up to 256 (with gradients on sm86 / sm89 / sm120 / sm121: up to 192, or above 224 without dropout) | sm80 to sm121 |
| `cudnn` | float16 / bfloat16, masks, grouped-query attention; refused while `torch.use_deterministic_algorithms(True)` is on | sm80 to sm121 |
| `efficient` (memory-efficient) | float32 too, arbitrary masks; head_dim aligned to 8 (half) or 4 (float32) | sm50 to sm121 |
| `math` | anything; slowest, materialises the attention matrix | any |

What decides which one runs:
- The order. Default: flash, efficient, math, cuDNN. PyTorch 2.9 and later move cuDNN first at the first call on Hopper / Blackwell (2.9: cuDNN 9.9+, sm 9.0 / 10.0; 2.10+: cuDNN newer than 9.15, sm 9.x / 10.x). Environment variables turn that off: `TORCH_CUDNN_SDPA_PREFERRED=0` on 2.9, `TORCH_CUDNN_SDPA_DEPRIORITIZED=1` on 2.10 and later. Here `train.py` settles the order at startup instead: `[model] sdpa_prefer_cudnn` above.
- Global switches: `torch.backends.cuda.enable_flash_sdp`, `enable_mem_efficient_sdp`, `enable_math_sdp`, `enable_cudnn_sdp` (and `*_sdp_enabled()` to read them); `torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp` lets the math backend reduce in half precision.
- `torch.nn.attention.sdpa_kernel(backends, set_priority=False)`: only those backends inside the block, in that order with `set_priority=True`. ComfyUI runs every call of 128K query elements or more inside `sdpa_kernel([flash, cuDNN, efficient, math], set_priority=True)`, so the models built on ComfyUI use flash for those whatever the global order; smaller calls follow the global order.
- `torch.backends.cuda.can_use_flash_attention(params, debug=True)` (and `can_use_cudnn_attention`, `torch.nn.attention.can_use_efficient_attention`) say why a backend refuses a call.
- PyTorch 2.10 and later also have a prototype that routes the flash backend to FlashAttention-4 (2.11 and later: FlashAttention-3 too): `torch.nn.attention.activate_flash_attention_impl('FA4')`. This repo does not use it; `[model] attention = 'flash3'` / `'flash4'` replace SDPA themselves, with the routing and counting described above.

Keys in this repo that pick among them:
- `[model] attention`: `'sdpa'` (default), `'flash3'`, `'flash4'`.
- `[model] packed_attention`: `true` (default), `'split'` or `false`; how a batch of several lengths runs, above.
- `[model] sdpa_prefer_cudnn`: `false` (default) or `true`; the startup line `[attention] PyTorch SDPA kernel order: ...` shows the result.
- Iris only: `[model] attn_backend` (`sdpa`, `torch_flash`, `torch_cudnn`, `fa3`, `fa4`) forces one kernel, and `allow_cudnn_attention` (default `false`) keeps cuDNN switched off for it (see [supported models](docs/supported_models.md)).
- Tools: `tools/check_sdpa_priority.py` (the kernel order under checkpointing), `tools/sdpa_probe.py` (every kernel on Iris's shapes), `tools/check_flash_attention.py` (FlashAttention-3 / -4), `tools/check_packed_attention.py` (batches of several lengths), `tools/check_training_speed.py` (everything else that makes a step faster or slower, all models), `train.py --nan_check` (replays a non-finite layer with each kernel).

## FP8 training
FP8 training runs the GEMMs of the transformer blocks in 8-bit floating point through [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) (TE). It works with every model, every adapter type (LoRA, LoKr, DoRA, OPLoRA) and full fine-tuning, on one GPU, several GPUs and several nodes:
```
[fp8_training]
recipe = 'block'               # 'block' (default), 'current' or 'mxfp8' (data-center Blackwell)
weights = 'dequantize'         # 'dequantize' (default) or 'direct'
exclude = []                   # regexes on module names that stay bf16, e.g. ['adaLN', 'proj_out']
cache_frozen_weights = false   # adapters only: keep the fp8 copy of the frozen base weights
outside_blocks = false         # also the Linear layers outside the transformer blocks (calls of 128+ tokens)
text_encoder = false           # also the Linear layers in the text encoders that run during training
teacher = false                # also the Linear layers of the [teacher] (distillation), which runs forward only
attention = false              # fp8 attention as well (Hopper and newer): true, 'auto' or false
#attention_recipe = 'delayed'  # with attention on: 'delayed' (default) or 'mxfp8' (B200, GB200, B300)
#attention_min_tokens = 8192   # with 'auto': calls on shorter sequences run bf16
#attention_amax_history = 16   # with 'delayed' attention: steps of history behind each scale
```
Install TE in the training environment: `pip install --no-build-isolation 'transformer_engine[pytorch]'` (it compiles against the installed PyTorch; it needs the CUDA toolkit with `nvcc` and cuDNN 9.12 or newer). At startup `train.py` prints the TE, PyTorch, CUDA and cuDNN versions and the GPU, and stops with what to change if something does not fit.

Linear layers: every `nn.Linear` inside the model's transformer blocks (the classes the adapters target; SDXL: its attention transformer blocks) is replaced before the adapter is built by a layer that keeps the same weight and bias and hands the GEMM to TE. The input and the weight are quantized to fp8 e4m3 for the forward; the gradients are e5m2 (`'current'`) or e4m3 (`'block'` and `'mxfp8'`) for the backward, where the input-gradient GEMM and, for trained weights, the weight-gradient GEMM run in fp8 too. The weights themselves, the optimizer state, the checkpoints and the saved adapters do not change: an adapter trained with fp8 loads like any other. fp8 exists only inside the GEMMs: a full fine-tune trains bf16 weights and saves them in `save_dtype` (`'bfloat16'` in the examples; without it, in the dtype they trained in), never in fp8, and an adapter is saved the same way. To ship an fp8 model, quantize the saved file afterwards as for any bf16 checkpoint.
- `recipe = 'block'`: a scale per 1x128 block of activations and per 128x128 block of weights (DeepSeek-V3's recipe), closest to bf16. Needs Hopper and CUDA 12.9 or newer; where it cannot run, the error says so and suggests `'current'`.
- `recipe = 'current'`: one scale per tensor, computed from that tensor. Runs on every fp8 GPU (Ada, Hopper, Blackwell).
- `recipe = 'mxfp8'`: MXFP8, the format Blackwell's tensor cores run natively: a power-of-two scale (E8M0) for every group of 32 consecutive values, along the reduced dimension of each GEMM, e4m3 everywhere. Needs a data-center Blackwell GPU (B200, GB200, B300: compute capability 10.x; TE's check takes every capability from 10.0 up to, not including, 12.0) and CUDA and cuBLASLt 12.8 or newer; Transformer Engine has no MXFP8 for Ada, Hopper or RTX 50 / RTX PRO 6000 (12.x), where start-up stops with TE's reason and suggests `'block'` or `'current'`. The scales and the quantization are TE's, nothing to tune. Layers need in_features and out_features that are multiples of 32 (those that are only multiples of 16 stay bf16 and are listed at startup; the stored e4m3 weights of `weights = 'direct'` run `'current'` and need 16), and the token count is padded to a multiple of 32. Not run on a Blackwell GPU yet: `tools/check_fp8_training.py` compares it with float32 and bf16 there.
- Which recipe on which GPU (Transformer Engine 2.21's support matrix; the Blackwell cards share the name but not the compute capability, and TE's MXFP8 follows the capability):

  | GPU | compute capability | `'current'` | `'block'` | `'mxfp8'` | fp8 `attention` (`'delayed'` / `'mxfp8'`) |
  | --- | --- | --- | --- | --- | --- |
  | RTX 40 series, L4, L40S (Ada) | 8.9 | yes | no | no | no / no |
  | H100, H200 (Hopper) | 9.0 | yes | yes (CUDA 12.9+) | no | yes / no |
  | B200, GB200, B300 (Blackwell, data center) | 10.0, 10.3 | yes | yes (CUDA 12.9+) | yes (CUDA 12.8+) | yes / yes (cuDNN 9.21+) |
  | RTX 50 series, RTX PRO 6000 (Blackwell, workstation / consumer) | 12.0 | yes | yes (CUDA 12.9+) | no: TE stops with "MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet" | no (TE disables fp8 attention on sm120; the key is ignored with a warning) |

  On an RTX PRO 6000 or an RTX 50 card use `recipe = 'current'` (TE's own default there) or `'block'` for the Linear layers, and no fp8 attention (set `attention = false`, or leave it: it is ignored with a warning); `'mxfp8'` is for B200, GB200 and B300. TE's check can change in a later release, and `tools/check_fp8_training.py` tells you what your install accepts: it prints each recipe's start-up check first.
- TE takes a Linear layer's GEMMs in fp8 when the token count, in_features and out_features are multiples of 16 (32 with `'mxfp8'`; each is the reduced dimension of one of the three GEMMs; a multiple of 8 passed the forward and failed in the backward). Layers whose size does not fit stay bf16 (listed at startup). A call whose token count is not a multiple of 16 (32 with `'mxfp8'`) (packed text of any caption length, as MiniMax H3, P-H3-Image and Qwen-Image's text stream have) runs fp8 on rows padded with zeros to the next multiple, which add nothing to the weight gradient; the extra output rows are cut. Such calls are counted.
- `weights`: base weights stored in fp8 (`transformer_dtype = 'float8'`, ComfyUI `float8_e4m3fn` checkpoints) or another quantized format are turned into the model dtype at load with `'dequantize'`. `'direct'` (adapters only) gives an e4m3 weight with one scale per tensor to the fp8 GEMM as it is, without quantizing it again and keeping its memory at 1 byte per weight; those layers use `'current'` whatever `recipe` says. Other formats (mxfp8, nvfp4, int8, e5m2) are dequantized either way: the layers that run fp8 train from the dequantized weights, whichever recipe. A layer whose size does not fit the recipe stays bf16 with its stored weight as it is, and `'mxfp8'` leaves more layers there (those that are a multiple of 16 but not of 32).
- `cache_frozen_weights = true` (adapters only, not with `blocks_to_swap`): the fp8 copy of each frozen base weight is made once and kept, instead of at every call. Faster, and it costs GPU memory for the copy: one byte per base weight for a layer whose input needs no gradient, about two where it does (TE keeps a second copy of the weight for the input-gradient GEMM: a transposed one with `'current'` on Hopper, a column-wise one with `'block'` and with `'mxfp8'`, whose scales run along another dimension; read from TE's source, not measured; with `'current'` on Blackwell the transposed copy is not needed).
- `outside_blocks = true`: the Linear layers of the diffusion model outside its transformer blocks too (patch / image embedder, text and context projections, final projection; `exclude` and the model's own kept layers still apply). They run fp8 only for calls of 128 or more tokens (`SMALL_CALL_TOKENS` in `utils/fp8_training.py`): a per-sample layer such as the timestep embedding has one token per sample, which would pad to 16 or 32 and cost the quantization for a GEMM too small to gain, so those calls run bf16 and are counted (`calls of fewer than 128 tokens`). The 128 is a guess, not measured; the layers that are left are small next to the blocks, so expect a small gain. A layer whose size does not fit the recipe (with `'mxfp8'` a final projection of 16 outputs; one of 64 fits) stays bf16 and is listed at startup, as is a layer whose weights TE cannot take (bitsandbytes int8 / uint8). Iris keeps its `modulation_cores` (shared by the blocks) as they are. Off by default.
- `text_encoder = true`: the Linear layers inside the layer stacks of the text encoders that run in the training process: every `nn.ModuleList` of two or more layers of one class (the attention and MLP projections of a Qwen, Llama, T5 or CLIP; the embeddings, the output head and a final projection stay as they are), with the same 128-token rule and the same `recipe`, `exclude` and `weights`. Which encoders: SDXL's two (trained, so backward too), HiDream's Llama, and, with `cache_text_embeddings = false`, Wan's T5, Cosmos-Predict2's and Iris's, and for every other model the encoders its loader runs per batch (`cache_text_embeddings = false`). Not the caching: embeddings written to the cache are made in bf16 as before, so a cache stays the same whichever way you train. Where the embeddings are cached and no encoder runs in training the key is ignored with a warning. Encoders that are stored in fp8 are left as they are (dequantizing them would give each layer a second copy twice its size) unless `weights = 'direct'`, which runs them from the stored e4m3 weights (the startup line names it); `cache_frozen_weights` adds an fp8 copy of the frozen encoder weights, as for the model. Calls of fewer than 128 tokens stay bf16 and are counted apart in the report (`text encoder Linear calls`): SDXL's 77-token prompts at micro-batch 1, or one short caption encoded alone (also by an encoder that pads to a fixed length, such as Wan's T5: it runs on the longest caption of the batch), never reach fp8, so for SDXL it pays at larger micro-batches. The teacher copies stay bf16 whatever `teacher` says: Cosmos-Predict2's teacher-guidance LLM and SDXL's `[teacher]` encoders; the encoder the teacher of Wan shares with the student is converted, as the student's, and runs fp8 inside the teacher's forward only where `teacher = true` applies (otherwise the teacher's forward is bf16 throughout). Where the captions are encoded per batch by the loader, MOSS-Image's included, student and teacher read the same embeddings, fp8 ones with `text_encoder = true`. With the recipe `'current'`, which has one scale per tensor, a caption's embedding then also depends a little on the captions encoded with it; `text_encoder_batch_size = 1` avoids that. `exclude` matches the encoder's prefix as `text_encoder`, `text_encoder_2`, `text_encoder_4` or `text_encoder_<n>`; the vision towers of VL encoders that sit in a layer stack are converted too. fp8 changes the embeddings the model is conditioned on a little (LLM hidden states have large outliers: `'block'` and `'mxfp8'` have a scale for each block of values and cope with them better than `'current'`); the speed gain is real only where the encoder runs every step, and the 7B to 24B encoders of on-the-fly runs are where that is. Not run on a GPU; ComfyUI-loaded encoders (the `cond_stage_model` behind a lazy wrapper) are converted after they load, and whether ComfyUI's own weight moving (partial loads) works with the replaced layers has not been tried: `tools/check_fp8_training.py` section 2b runs a stand-in encoder, not a ComfyUI one. Off by default.
- `teacher = true`: the Linear layers inside the blocks of the frozen `[teacher]` (distillation toward a copy of the starting model or another checkpoint) run fp8 too, forward only (no gradients, eval mode). Without it the teacher is bf16 as before (in a `[turbo]` run a teacher that is no second model runs as the model does). The blocks are converted as the student's are (`recipe`, `exclude`, the model's kept layers such as MiniMax's `adaln`); a stored fp8 weight stays as it is unless `weights = 'direct'`, and `cache_frozen_weights` keeps an fp8 copy of the teacher's weights (dropped when the teacher is freed). `outside_blocks` does not reach the teacher, and neither does `text_encoder`: the teacher's layers outside its blocks can hold a text encoder (the student's own in Wan's, HiDream's and Cosmos-Predict2's first layers, or a copy of one in SDXL's and the stock Anima teacher), and `text_encoder` is what decides those. The teacher's attention stays bf16 (the fp8 attention call sites belong to the student's blocks), so with `attention = true` only the Linear layers of the teacher change. The stock-Anima `[teacher]` (`anima_refiner` / Cosmos-Predict2 with `transformer_path` or `llm_path`) is never converted, with one pipeline stage or several, and says so with a warning. MOSS-Image's own teacher is converted wherever it runs: the frozen copy (a full fine-tune's, or one made from `path`) is, and with an adapter and no `path` the teacher runs the student's own blocks with the adapter off, so those layers run fp8 inside the teacher when the key is on. Every Linear call made while the teacher runs, whichever module it belongs to (a student layer MOSS-Image's teacher runs, an encoder a teacher layer holds), is counted on the report's own `teacher Linear calls` line. `exclude` is matched against the teacher's names as `<index>.<name>`, the index counting the teacher's module layers; with MOSS-Image the names are those of the diffusion model with one pipeline stage and of the layer chain with several, so prefer an unanchored regex such as `adaLN`. The startup line names the teacher's layers, and `tools/check_fp8_training.py` section 2c prints the output error of an fp8 teacher next to a bf16 teacher's. The teacher's output is the target the student is pulled toward, so fp8 noise in it moves the target a little: how much has not been measured on a GPU; run section 2c first, and keep it off if the distillation loss matters more than the speed. Ignored with a warning where the config has no `[teacher]`, where `loss_weight` is 0 or missing, and for the stock-Anima teacher. Off by default; not run on a GPU.
- `exclude`: layers whose full name matches one of the regexes stay bf16 (`'adaLN'`, `'modulation'`, final projections, ... when a model trains worse with them in fp8). Some models keep layers out of fp8 on their own, whatever `exclude` says: MiniMax H3 and P-H3-Image their adaLN projections (`adaln`), which ComfyUI runs in the checkpoint's precision; startup prints how many.

Attention (`attention = true`): calls to PyTorch SDPA, the flash-attn calls of Wan, HiDream, HunyuanVideo, HunyuanImage-2.1, OmniGen2 and Lumina 2, and Iris's `fa3` / `fa4` kernels go to TE's fp8 attention (cuDNN) where the call fits: float16 / bfloat16, the same head size for queries and values (a multiple of 16 up to 256), no mask, `is_causal`, or a key-padding mask (the kept keys are gathered to the front, so masked keys may sit anywhere, as with padded text before image tokens); grouped-query attention too. Packed variable-length calls (flash-attn's varlen) run padded with query and key padding masks before Blackwell, where TE has no fp8 backward for the packed layout. On Hopper TE trains fp8 attention only with delayed scaling, where each call site keeps a history of the largest values it saw and takes its scales from it. The softmax scale is the exception: cuDNN quantizes the unnormalized probabilities, whose largest value is always 1, but TE takes their scale from the normalized ones, which saturated them (every call without a causal mask came out about 60% off on H200 with TE 2.20, TE on its own as well); training keeps that scale at its fp8 maximum. Head size 64 has no fp8 backend on H200 with cuDNN 9.20 and runs bf16. fp8 attention pays off only on long sequences: on H200 4096 tokens ran at 0.36x the speed of cuDNN's bf16 attention, 16384 at 1.06x, two of 8192 at 1.31x. `attention = 'auto'` therefore runs fp8 only for calls whose query or key sequence has `attention_min_tokens` (default 8192) or more, and bf16 for the rest (counted as `sequences shorter than attention_min_tokens`); `true` runs every call fp8. Here:
- each call site's first training step runs in bf16 and measures what fp8 needs (q, k, v, the output, and through gradient hooks the gradients); its fp8 steps start from those scales;
- the scales change only between optimizer steps, so the forward and its recomputation under activation checkpointing (PyTorch's, DeepSpeed's or unsloth's) use the same scales, and every micro-batch of a step uses the same ones too;
- each rank keeps its own scales (no all-reduce at every step, which would hang pipeline stages that hold different layers).

`attention_recipe = 'mxfp8'` runs the same calls through TE's MXFP8 attention instead of delayed scaling: q, k, v and the output gradient in MXFP8 (a scale for every 32 values, computed from the tensor), the output and the input gradients in bf16, the softmax inside the cuDNN kernel. It needs a data-center Blackwell GPU (B200, GB200, B300) and cuDNN 9.21 or newer (not 9.23.0 or 9.23.1, which have bugs in it; the version checked is the one Transformer Engine itself loaded, and start-up prints it next to PyTorch's when they differ); elsewhere start-up stops with TE's reason and suggests `'delayed'`. With no scales to keep there is no bf16 calibration step (every site runs fp8 from its first call), no `attention_amax_history`, and a recomputation under activation checkpointing sees the forward's numbers. The kernel takes sequence lengths (queries and keys) that are multiples of 128 and head sizes that are multiples of 32. Calls of other lengths, with a padding mask or packed (Qwen-Image, Z-Image, Krea 2 and MOSS-Image text) are padded with zeros to the next multiple of 128 and run with TE's padding masks; TE's own tests cover that only for self-attention of equal lengths, so before the first such call of each head size a small padded call is compared with PyTorch's attention, forward and backward, and when it is off by more than 15% these calls run as without fp8 from then on, with a warning. A packed call that padding would make more than 1.5 times as large (HunyuanVideo, which packs a sample's padding as a segment of its own) also runs without fp8. Other head sizes and causal calls that would need padding run as without fp8 and are counted with the reason. `'mxfp8'` goes with any Linear recipe (it does not need `recipe = 'mxfp8'`). The `attention_min_tokens` default of 8192 for `'auto'` was measured with delayed scaling on H200, not with MXFP8 on Blackwell; section 5 of the tool times `TE mxfp8` against bf16 for you to pick the value. Written from TE 2.21's source and docs, not run on a Blackwell GPU yet: `tools/check_fp8_training.py` checks it (section 3b, forward and backward of every kind of call) and times it. A site whose first call TE refuses falls back to bf16, but a backward that fails after its forward worked stops the run (the first forward is step 1 here, as there is no calibration step first), so run the tool on the GPU before a long job. On a compute capability 12.0 card (RTX PRO 6000, RTX 50) TE turns every fp8 attention backend off (its `get_attention_backend`): `attention` is then ignored with a warning, whichever recipe, and attention runs as without fp8 (TE can emulate fp8 attention there with `NVTE_UnfusedDPA_Emulate_FP8=1`, slowly; it is not used here). Two environment variables of TE's make its attention run something other than the recipe asked for while the calls still count as fp8, so start-up stops when one is set with `attention` on: `NVTE_DPA_FP8_RECIPE` (anything but empty or the recipe's own: `F16` turns fp8 attention off, `Float8CurrentScaling` or the other recipe replaces it) and `NVTE_FP8_DPA_BWD=0` (a bf16 backward).

Calls fp8 attention does not take (outside the transformer blocks, arbitrary masks or biases, dropout, float32, head size 512 of the VAEs, sliding windows, ...) run as before: FlashAttention with `[model] attention = 'flash3'` / `'flash4'`, else PyTorch SDPA. Refused: `attention = true` with `compile = true`, and with Cosmos (its attention is TE's own module); asked at start-up once the GPU is known, so on a card where `attention` is ignored (compute capability 12.0) it conflicts with neither. Eval runs fp8 (it measures the model you train), sampling previews bf16.

What it prints: `[fp8] N Linear layers run their GEMMs in fp8 ...` at startup, then after the first step and at the end of training, summed over all GPUs, how many Linear and attention calls ran fp8 and why the others did not. A layer or attention site where TE fails at its first call (a shape TE has no kernel for) prints a warning and runs bf16 from then on; a failure after it worked once stops the run.

Speed: fp8 tensor cores on H100 / H200 have twice the throughput of bf16 (about 1979 against 989 dense TFLOPS), but training does not get twice as fast: quantizing costs time, the GEMMs are only part of a step (norms, activations, attention, the optimizer, data), and small layers gain little. Expect roughly 1.2-1.5x on large models with long sequences, less on small ones; `tools/check_fp8_training.py` measures it on your GPU.

Example configs for H200 GPUs, for any model (replace `[model]` with the model's section from [docs/supported_models.md](./docs/supported_models.md)): [adapters](./examples/h200_fp8/lora.toml) and [full fine-tune](./examples/h200_fp8/full_finetune.toml), with a [dataset config](./examples/h200_fp8/dataset.toml). They give the launch commands for one GPU, one node and several nodes, and per-model notes.

To check a GPU and an install, run `python tools/check_fp8_training.py` in the training environment (no weights needed, 5-15 minutes, `--quick` for shorter; `torchrun --nproc_per_node <gpus> tools/check_fp8_training.py --distributed` checks several GPUs as well). It compares the fp8 Linear layers (both recipes, frozen and trained weights, cached weights, `'direct'`) and fp8 attention (each mask kind, grouped-query, varlen, recomputation) with a float32 reference, times them against bf16, trains a small DiT in bf16, fp8 Linear and fp8 Linear + attention with LoRA and full fine-tuning, and tries `torch.compile`. It writes `fp8_training_check_<host>_<time>.txt` (and a `.json`) as it goes; send the `.txt` back. A call kind TE cannot run in fp8 on the GPU / cuDNN (for example head_dim 64 on H200 with cuDNN 9.20) shows as `BF16` with TE's reason: training runs it in bf16 too. `python tools/diagnose_fp8_attention.py` runs TE's DotProductAttention on its own and with the scales `[fp8_training]` sets, to tell a library problem with fp8 attention from ours.

## Reducing VRAM requirements
The [wan_14b_min_vram.toml](./examples/wan_14b_min_vram.toml) example file has all of these settings enabled.
- Use AdamW8BitKahan optimizer:
  ```
  [optimizer]
  type = 'AdamW8bitKahan'
  lr = 5e-5
  betas = [0.9, 0.99]
  weight_decay = 0.01
  stabilize = false
  ```
- Use block swapping if the model supports it: ```blocks_to_swap = 32```
- Try the expandable_segments feature in the CUDA memory allocator:
  - ```PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" deepspeed --num_gpus=1 train.py --deepspeed --config /home/you/path/to/config.toml```
  - I've seen this help a lot when training on video with multiple aspect ratio buckets.
  - On my system, sometimes this causes random CUDA failures. If training gets through a few steps though, it will train indefinitely without failures. Very weird.
- Use unsloth activation checkpointing: ```activation_checkpointing = 'unsloth'```

The other way round, with VRAM to spare: `activation_checkpointing_fraction = 0.5` recomputes only half of the blocks (about 12% faster for
MOSS-Image). It is 1 unless you set it. [How to pick it](docs/training-options.md#checkpointing-only-a-part-of-the-layers).
`python tools/check_training_speed.py --only real` shows for each model what a step takes at 1, 0.5 and 0 on your GPU.

## Parallelism
This code uses hybrid data- and pipeline-parallelism. Set the ```--num_gpus``` flag appropriately for your setup. Set ```pipeline_stages``` in the config file to control the degree of pipeline parallelism. Then the data parallelism degree will automatically be set to use all GPUs (number of GPUs must be divisible by pipeline_stages). For example, with 4 GPUs and pipeline_stages=2, you will run two instances of the model, each divided across two GPUs.

Each pipeline stage runs its own optimizer over its own layers. Two optimizers that take one
statistic over the whole model share it across stages: GenericOptim's gradient norm, and Prodigy's
step size `d`. Prodigy steps every parameter group with one learning rate, so with
`pipeline_stages > 1` it is refused when a model gives its groups different ones (with one stage,
a warning says they are not applied). The DAdapt* optimizers estimate their step size from all the
parameters they update and cannot share it, so they are refused with `pipeline_stages > 1`. Other
optimizers with an option computed over all their parameters (a global gradient norm clip in
pytorch_optimizer's Adan, Lamb, AdaGC and similar) compute it per stage.

### Multi-node training
The command is the usual one on every node, through any launcher that sets `RANK`, `WORLD_SIZE`,
`LOCAL_RANK`, `MASTER_ADDR` and `MASTER_PORT`. That covers the deepspeed launcher with a hostfile (or
`--no_ssh --num_nodes N --node_rank R --master_addr ...` on each node), torchrun
(`torchrun --nnodes N --node_rank R --nproc_per_node 8 --master_addr ... --master_port ... train.py
--deepspeed --config ...`), and a Kubernetes PyTorchJob. `--master_port` is only needed to override
the launcher's port.

- `pipeline_placement` (top level, default `'node_local'`) says which ranks make one pipeline. With `'node_local'` the
  stages of a pipeline sit on consecutive ranks, so a pipeline fills a node before it uses the next one: with 2 nodes
  of 8 GPUs and `pipeline_stages = 4` or 8, every pipeline is inside one node, the activations between stages never
  cross the network, and only the data-parallel gradient all-reduce (once per step) does. A pipeline crosses a
  node boundary only when it has more stages than a node has GPUs (`pipeline_stages = 16` on 8-GPU nodes), or when
  `pipeline_stages` does not divide the GPUs of a node (3 stages on 8 GPUs: a startup warning says so). Pick a
  `pipeline_stages` that divides the GPUs per node. `'stage_major'` is DeepSpeed's own numbering (stage 0 is ranks
  `0..dp-1`, stage 1 the next `dp`, ...), the only placement before; it keeps the all-reduce inside a node and
  sends activations across nodes. Worth a try in a full fine-tune with several pipelines, where the gradients of a step
  (gigabytes) are far more than the activations that would cross; with an adapter it is the other way round. It also has
  the first node read all the data. Checkpoints are the same under both: a run saved with one resumes with the other.
  Needs the ranks to be numbered node by node, as `deepspeed` and `torchrun` do. With `pipeline_stages = 1` the
  all-reduce crosses nodes on every step. Tested with real gloo pipeline engines on CPU; not measured on several
  GPU nodes.
- `output_dir` and the dataset directories (their `cache` folders) must be on a volume that every
  node shares, such as NFS or a ReadWriteMany PVC. Training checks `output_dir` at start; pipeline
  stages pass saved weights to stage 0 through it. When the stages of a pipeline are on one node, `local_save_folder`
  (top level) names a folder on a disk of the node for that, which makes a save of a large model on a slow volume
  faster. It needs room for the model; without it, or with stages on several nodes, the weights go through `output_dir`,
  with a warning. On Kubernetes the disk counts toward the `ephemeral-storage` limit of the pod.
- Dataset caching runs on every node, from pools of work the nodes share: a node that finishes a
  unit takes the next one, so faster nodes and lighter units even out by themselves. First the
  metadata, one `[[directory]]` at a time (entries reading the same `path` count as one), then,
  once every directory's metadata is cached, the latents, one bucket at a time, largest first (a
  size bucket, or a whole aspect ratio bucket with all its resolutions), and after them the text
  embeddings, bucket by bucket again, one text encoder at a time: each round ends on every node
  before the next starts, so a GPU swaps models once per round. Every node then reads the whole cache from the
  shared folders. A directory or a bucket is the
  smallest unit, so a dataset with fewer of them than nodes leaves some nodes idle, and one very
  large directory has its metadata cached by one node. A caching failure on any node stops every
  node, a killed process or worker included, rather than leaving the others waiting; a GPU that is at one task for
  15 minutes says so with what it is doing, and goes on. `multi_node_caching = false` caches everything on global rank 0's node instead, as before.
- Network: over Ethernet, set `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the interface the
  nodes reach each other on. Over InfiniBand, give the pods the RDMA device (and `IPC_LOCK`), and set
  `NCCL_IB_HCA` if needed. With `NCCL_DEBUG=INFO`, the log shows `NET/IB` rather than `NET/Socket`
  when NCCL uses it, since NCCL silently falls back to TCP.
- Collectives time out after 30 minutes by default. Raise `DEEPSPEED_TIMEOUT` (minutes) if the ranks
  can drift further apart than that. Saving, loading and removing old saves do not count: the other ranks wait for the
  one that writes for as long as it lives, and every 5 minutes the log names the rank they wait for.
- At the start the nodes are compared: another config, dataset config, command line or code on one of them is an error that
  names it, other library versions a warning, `output_dir` on a volume that is not shared an error, and cache folders that
  are not shared a warning. Before the first step so are the batches.
- A process that fails, is killed (out of memory) or gets Ctrl+C ends the run on every node within about 20 seconds, and each
  prints which one it was and why; one whose machine is gone, after 3 to 10 minutes (up to 4 hours if it was writing a save). This is so with every kind of training
  here: data-parallel copies, pipeline stages, ZeRO, `[rl]`, `[turbo]`, `[loop]`, Iris Turbo and the refiner.
- Resuming on another number of GPUs or nodes keeps the epoch and continues it after about the same
  number of examples, with a warning: a batch then holds a different number of examples.

## Pre-caching
Latents and text embeddings are cached to disk before training happens. This way, the VAE and text encoders don't need to be kept loaded during training. The Huggingface Datasets library is used for all the caching. Cache files are reused between training runs if they exist. All cache files are written into a directory named "cache" inside each dataset directory, or under `cache_path` when the dataset TOML sets it (see `examples/dataset.toml`).

This caching also means that training LoRAs for text encoders is not currently supported.

`--cache_only` performs caching then exits. Default dataset `reuse_metadata_cache = true`
reuses source metadata without rescanning files, with or without `--trust_cache`, while
always selecting the profile for the current caption settings. Source edits require
`--regenerate_cache`, which creates a fresh snapshot/tensor generation and preserves the
old one. With `reuse_metadata_cache = false`, the legacy workflow remains available:
omitting `--trust_cache` rescans sources, and supplying it trusts existing metadata.
First migration from older caches may read sidecars and build input indexes once;
new profiles still process metadata, so startup is not constant-time on very large datasets.

`--metadata_only` does only the metadata part: it scans the datasets, groups them into
buckets, caches that, prints how many files each bucket of each directory holds (train and
eval datasets), then exits. Neither the VAE nor a text encoder runs and nothing is encoded,
so it is a quick way to check the buckets before spending GPU time. Some models still read
their weights into RAM when the pipeline is built, as for any run; nothing goes to the GPU.
It is launched like training (`deepspeed train.py --deepspeed --config ... --metadata_only`)
and splits the directories across nodes as caching does. The next run reuses this metadata
as it reuses any metadata cache (with `reuse_metadata_cache = false`, pass `--trust_cache` to
skip checking the sources again) and only caches the latents and text embeddings.
`--regenerate_cache` and `--trust_cache` work with it as with `--cache_only`; it refuses
`--cache_only`, `--dump_dataset`, `--test_sample`, `--resume_from_checkpoint` and Iris Turbo configs (`[turbo]` without a `method`).

`--cache_status` tells how much is cached. It loads the metadata like `--metadata_only`, then
reads the latent and text embedding caches of every directory (train and eval datasets) and prints,
per directory and per bucket, how many files have them:

```
/data/photos: 12000 files in 9 buckets
  latents: 8123 of 12000 files (67.7%)
  text embeddings, text encoder 1: 5000 of 12000 files (41.7%); 40 more have the embeddings of only some of their captions
  text embeddings, text encoder 2: 4980 of 12000 files (41.5%)
    1024x1024: 3000 files, latents 2400, text encoder 1 1500, text encoder 2 1490
```

It counts files, not captions: a file has its text embeddings when every one of its captions has
them, for each text encoder; a file with only some is counted apart. An aspect ratio bucket's file
has its latents when all its resolutions do. It encodes nothing, puts no model on the GPU (some models still read their weights into RAM when the
pipeline is built, as for `--metadata_only`), and does not clear or rewrite any cache: a cache made for other inputs (the images, captions or a
setting changed) or by another VAE or text encoder is reported on its bucket's line, not rebuilt.
A directory whose model reads its media while training, or with `cache_text_embeddings = false`,
says so instead of counting. A run that is caching commits what it wrote every 5 minutes, so the
count can be up to that far behind; when another run is caching the same dataset, add
`--trust_cache` so that this one does not rescan the sources (with `reuse_metadata_cache = true`
nothing is rescanned anyway). Launch it like training (`deepspeed train.py --deepspeed --config ... --cache_status`);
it refuses `--metadata_only`, `--cache_only`, `--regenerate_cache`, `--dump_dataset`,
`--test_sample` and Iris Turbo configs (`[turbo]` without a `method`). `--resume_from_checkpoint` may stay in the command: it exits
before any checkpoint is loaded, so it does nothing here.

While caching, the progress bar shows the same count for the cache it is filling:
`latents: 41%|████ | 4120/10000 [...]` ends with `4120/10000 files`, and
`text_embeddings_1` shows the files whose captions are all encoded, although its bar moves one
caption at a time (a file counts once its rows are handed to the thread that writes them, at most
512 MB behind the disk). After the files, `saving N%, waiting M%` shows what limits the speed:
a high `saving` means the disk (or network volume) is the limit; a high `waiting` means the
encoders, or the workers that feed them, are. For the GPU side, every GPU rank prints
`[CACHE] rank 0, last 60 s, 18 tasks: waiting for work 4%, encoding 71%, remembering rows 9%,
moving results 16%` once a minute: `waiting for work` high means too few CPU workers (or slow
image decoding) are feeding the GPU, `encoding` is the GPU itself, `remembering rows` is the copy
that lets repeated captions be encoded once, and `moving results` is copying results to the CPU and
sending them to the caching process. Raising `caching_batch_size` only helps the `encoding` share.

Two top-level keys, next to `caching_batch_size`, set this (both optional; a value that is not a
number in range is refused, naming the key):

```toml
caching_write_queue_mb = 512   # MB of results queued for the writing thread; default 512
caching_report_seconds = 60    # seconds between the per-rank lines; 0 turns them off; default 60
```

`caching_write_queue_mb` is how far the caching process may run ahead of the disk: raise it when a
network volume writes in bursts (the bar shows long `saving` stretches although the average is
low), lower it when RAM is short. It changes only when rows are written, never what is cached. An
Iris-3B config whose `[turbo]` table has no `method` refuses both keys, as it refuses every key it does not use.

### Text embeddings: cached or on the fly

`cache_text_embeddings` in `[model]` chooses, for every model, whether the text embeddings are
cached or the captions are encoded during training. Latents are cached either way.

**`true`** (the default for most models): the text embeddings are cached with the latents, and
the text encoders are freed before training. `caching_batch_size` is the batch size of caching
(VAE and text encoders): each caption is padded to the longest one of its group of
`caching_batch_size` captions, and its embedding is stored on its own. Training reads
`micro_batch_size_per_gpu` rows from the cache per step, so the two settings are unrelated here
(say `caching_batch_size = 32` with a micro batch of 8: caching encodes 32 at a time, training
reads 8 per step).

`text_embedding_dtype` in `[model]` sets the dtype the cached embeddings are stored in; unset
stores what the text encoder returns. The embeddings are put back in the encoder's own dtype when
read, so the model is unchanged, and masks and token ids are stored as they are. A cache in another
dtype is rebuilt, and removing the setting finds the old cache again. It needs
`cache_text_embeddings = true`.

| value | size (vs bfloat16) | precision |
|---|---|---|
| `'int8_rot'` | about half (a bit over: 8 bytes of scale and mean per 256 values) | under 1% of a token's norm; the outliers of hidden states are spread, not clipped |
| `'float8'` | about half | each value off by about 2% (up to about 6%) |
| `'bfloat16'` | same | exact for an encoder that returns bfloat16 |
| `'float16'` | same | finer than bfloat16; refused if a value is above 65504 |
| `'float32'` | double | exact |

`'float8'` stores float8_e4m3fn with each token's vector divided by a power-of-two scale (its
largest value over 448, rounded up), so the outliers of text encoder hidden states are not clipped.

`'int8_rot'` cuts each token's vector into blocks of 256 values (the largest power of two that
divides the width, 16 at least; a tensor with no such block, a mask or a pooled vector narrower
than that, is stored as it is), takes out each block's mean, rotates it with an orthonormal
Hadamard matrix, which spreads a few large values over the whole block, and stores it as int8 with
the block's float32 scale and mean. Reading is the same rotation again, one batched matrix product
per tensor in the DataLoader workers (about as long as float8 takes), so it costs the training step
nothing on one GPU, many GPUs, many nodes or pipeline stages. Values that are not finite are refused
(use `'bfloat16'`).

**`false`**: only the latents are cached. The text encoders stay loaded on the GPU and encode
each batch's captions during training, so tag shuffling and `tag_dropout_rate` draw anew for
every sample. It costs the encoders' VRAM and an encoder pass per step. The caption text still
comes from the metadata cache, so an edited caption file is picked up the same way as with
`true` (see [Pre-caching](#pre-caching)); only re-encoding is saved. How the captions are encoded
depends on the model:

| Model | How captions are encoded with `false` | `text_encoder_batch_size` |
|---|---|---|
| Wan, Cosmos-Predict2 / Anima, Iris | In the model's first layer: each micro batch is encoded at once on the GPU. Iris defaults to `false`. | Ignored with a warning. |
| SDXL | Always encoded inside its pipeline (its text encoders can be trained); text embeddings are never cached. | Ignored with a warning. |
| Every other model (Flux, Flux2, Chroma, HiDream, SD3, Lumina 2, OmniGen2, Cosmos, LTX-Video, LTX-2, HunyuanVideo, HunyuanVideo-1.5, HunyuanImage, Qwen-Image, Qwen-Image-2.1, AuraFlow, Z-Image, ERNIE-Image, Ideogram4, Ideogram 4.6, Krea2, MiniMax H3, P-H3-Image, MOSS-Image) | Each batch is encoded before the model sees it, with the same functions that fill the cache (`utils/text_encoding.py`). MOSS-Image defaults to `false`. | The most captions in one forward, 32 unless set. |

The "batch" encoded per step is `micro_batch_size_per_gpu` x `gradient_accumulation_steps`
captions on each GPU for the models of the last row, so a micro batch of 1 with 16 accumulation steps encodes 16 captions
together. They are sorted by length and split into the forwards that cost the least: long and short captions
go apart where the padding would cost more than another forward. What a forward costs is measured for each encoder on your GPU over
the first batches, without waiting for it, so two runs, or a run and the same one resumed, can group captions differently, which changes the rows by rounding (`text_encoder_batch_size = 1` does not). A forward gets `text_encoder_batch_size` captions at most (a
top-level key, 32 unless set) and 8192 tokens with the padding (2048 for LTX-2, whose encoder returns every layer),
the pictures an encoder looks at included; a longer caption goes alone. The token counts are estimates from the text and the
number of pictures. A forward the GPU has no room for is tried again in halves, with a warning, and later ones stay that
small. Equal captions of a batch (repeats, dropped captions) are encoded once.
`caching_batch_size` has no part in this.

Where the text encoders live with `pipeline_stages > 1`: the first stage encodes. For the models of
the last row, whose captions are encoded before the model (`utils/text_encoding.py`), the first stage
sends the last one the label of each batch, which is all it needs, so no other stage holds a text encoder (they empty the weights the model loaded; a ComfyUI
encoder is never loaded there). Wan, Cosmos-Predict2 / Anima, Iris and SDXL
encode in their first layer, so only the first stage's GPU holds the encoder; Wan, Cosmos-Predict2,
Iris and SDXL (both encoders) free its weights from the other stages' host memory once the pipeline is built. HiDream's Llama is its first layer too and is freed from the other stages the same way. MOSS-Image's `[teacher]` copy of a full fine-tune is made when the teacher pipeline is built, one
rank at a time, not when the model loads. The `parameters` partition counts parameters by number (frozen ones too, dtype ignored) and does not see an encoder
that is not one of the layers' parameters (the data loader's, Iris's own), so the first stage has
as many blocks as the others plus that encoder. Two ways to move blocks off stage 0: `partition_method = 'manual'` with
`partition_split`, or `partition_method = 'memory'`, which balances the stages by the bytes their layers hold:
every parameter and buffer counts at its own dtype (a block kept in fp8 weighs half a bfloat16 one), frozen weights
included, plus `partition_trainable_factor` (default 3: the gradient and two optimizer states, an Adam-like estimate)
times the bytes of the trainable parameters, plus the first stage's text encoder (a ComfyUI one that is not loaded
yet is taken from the size of its files; for MOSS-Image, of the weights it loads from them). Whatever the tool cannot see, and the activations that the first stage
holds most of, can be added as `partition_extra_first_stage_gb`. The chosen stages and their sizes are printed at
startup; check them against `nvidia-smi` on the first run and adjust. A component whose learning rate is 0 (Iris, MOSS-Image,
...) is frozen only after the partition, so it still counts as trainable there. The `[teacher]`'s own pipeline is
balanced by its own layers' bytes, a text encoder in its first layer that it shares with the student included. A checkpoint records its stage
boundaries, because the optimizer state is per stage: resuming under other boundaries (the dtype or these keys
changed under `'memory'`) stops with the `partition_split` that keeps the old ones, unless `--reset_optimizer`.
The partition covers the diffusion model's layers (the pipeline); the VAE is not in them (latents are cached before
training).

Padding, for the models of the last row: each caption is padded to the longest one of its group. No model gets to see
that padding: the text encoders pad to a fixed length whatever the group, or the model cuts what the group added before
the batch reaches it. The embeddings equal those of the caption encoded alone, which are the cache's at
`caching_batch_size = 1`, up to rounding, not bit for bit:

- ComfyUI's text encoders compute in float32: a difference of about 1e-6 of the embedding (3e-6 at most in the tests).
- The encoders of transformers run in bfloat16 where the model loads them so: up to 2e-2, less than the same encoder in
  bfloat16 is off from itself in float32.
- `text_encoder_batch_size = 1` encodes one caption per forward, padded to nothing: exactly the cache's embeddings.

With `pipeline_stages` above 1 only the first stage runs the text encoders (see above); the others free the weights
of the ones the model loaded on every rank.

How long a caption an encoder runs on, with `true` and `false` alike: Wan, Iris, Cosmos, Cosmos-Predict2 / Anima,
AuraFlow, LTX-Video, LTX-2, Lumina 2, OmniGen2 and Chroma tokenize to a fixed length, and their encoder runs on the
longest caption of the batch (rounded up to 8 tokens). What follows it is filled with zeros up to the fixed length, so the
model sees tensors of the same shape as before; LTX-2's rows are stored without padding, which makes its text cache
smaller. The model never reads the filled rows: it masks them, or cuts them off (Chroma reads one row of padding, which is
encoded). A cache written before holds other values there and is as good. These encoders keep their fixed length, because
the padding counts: the T5 of Flux and SD3 (it gets no mask, so padding changes the caption's own rows), FLUX.2 Klein and
HiDream's Llama (the model reads the rows of the padding), and CLIP (all 77 rows are read).

The encoders inside the model's own first layer (Wan, Iris, Cosmos-Predict2 / Anima, HiDream's Llama) keep the captions
they have just encoded, in host memory (at most 2 GB for each process), so they run once for a caption where they ran for every forward:
over the steps and guidance branches of a preview or of an `[rl]` / `[turbo]` rollout and the training on it, over the noise
levels of an eval, and for the student after the `[teacher]`. Ordinary training keeps nothing: its first step after a
preview or an eval drops what they left.
Switching between `true` and `false` keeps the latent caches; the text embedding cache is only
written and read with `true`.

### Latents: cached or on the fly

`cache_latents` in `[model]` chooses, for every model, whether the latents are cached or the VAE
encodes each batch during training. Text embeddings are chosen separately
(`cache_text_embeddings`).

**`true`** (the default): the latents are encoded once, stored on disk, and the VAE is freed before
training.

**`false`**: nothing is cached for the VAE. The DataLoader worker decodes and resizes the pictures of
a batch side by side in `media_decode_threads` threads (top level; the default takes the CPUs of the
machine divided by its GPU processes, less one, 8 at most; `1` decodes one after the other). Each
thread holds one full-size picture. Videos are decoded one at a time in a worker, as their frames
take gigabytes: raise `dataloader_workers` (default 1 here) for those. The pixels are made exactly as the
caching run would (the bucket's crop, the control images of an edit dataset, the audio of
MiniMax-H3), and hand them over as uint8, which loses nothing: every pixel the preprocessing makes
is a multiple of 1/255. The training process then runs the model's own VAE function on them,
`caching_batch_size` images at a time, and the batch holds the latents, `control_latents`, Wan's `y`
and `clip_context`, MiniMax-H3's `audio_latents` and so on, as the cache's rows would have, so
`prepare_inputs` sees the same keys, shapes and dtypes either way. The VAE stays on the GPU of every
data parallel rank, so it costs its weights plus the activations of encoding `caching_batch_size`
images (a fp32 VAE at 1024x1024, or a video VAE, is several GB) on top of the training memory, and
each step pays the encoding time; in exchange there is no latent cache to write, store or rebuild
when the buckets or the VAE change.

- **Precision.** The VAE runs in the dtype `vae_dtype` names, or the model's own without it: with
  `vae_dtype = 'float16'` the VAE encodes in float16 and is not raised to float32. An image whose
  latents come out non-finite is encoded again in a wider dtype with a warning, as when caching.
  `latent_cache_dtype` rounds latents for the cache and there is none, so it is ignored with a
  warning. Training autocast, the FlashAttention / fp8 attention replacement and `[fp8_training]` do
  not reach the VAE: it runs as caching ran it.
- **Augmentation.** `random_crop = true` crops each image at a random position instead of the
  middle (the part of the image the bucket's shape cuts off), and `random_flip = true` mirrors each
  sample half of the time, image and mask together (a directory with control images ignores `random_flip` with a warning: the text encoder reads those from their files, unflipped). They are drawn per image, per
  epoch and per draw (an image drawn twice, with `num_repeats` or several captions, is cut
  differently each time), the same on every rank and after a resume, and eval datasets are never
  augmented. Both are ignored with a warning with `cache_latents = true`, with a layout-caption model
  (its boxes are written for the centered, unflipped image) and, for `random_crop`, for a model whose
  preprocessing is not the stock one. A flip also mirrors left and right in the picture, not in the
  caption.
- **ComfyUI VAEs** (Flux.2, Qwen-Image 2.1, Z-Image, ERNIE, Ideogram 4, Ideogram 4.6, Krea 2, LTX-2, HunyuanVideo 1.5,
  MiniMax-H3 and its image variants, P-H3-Image, MOSS-Image) are moved to the GPU by ComfyUI on every
  call. If the GPU has no room for them ComfyUI encodes in tiles, which gives slightly different
  latents than the cache did, and it can push a ComfyUI-managed text encoder (`cache_text_embeddings =
  false`) off the GPU, which then comes back on its next call. Not seen on a GPU; if the step time jumps,
  lower `caching_batch_size` or cache the latents.
- **Pipeline stages.** The first stage runs the VAE and sends the last stage the label; the other stages drop the
  VAE weights they were built with. With `[rl]` and `[turbo]`, whose last stage works on the latents too, it gets those.
- **Models that read their media while training anyway** (Iris, with `cache_pixels = false`, its
  default) already behave like this; `cache_pixels = true` is ignored with a warning when
  `cache_latents = false`.
- **Sampling variance.** The VAEs of Chroma, Flux, HiDream, Lumina-2, OmniGen2, SD3, SDXL and
  Hunyuan Video draw a sample of the latent distribution: encoded on the fly, each pass sees a new
  sample instead of the one the cache froze (and the eval loss is a little noisier).
- **Broken files.** The scan at start-up reads the header of a picture only. One that turns out to be cut off when a batch
  wants it (or a video that has fewer frames than its header says) is replaced by the next sample of its size bucket, and
  a warning names it once per DataLoader worker. 16 in a row stop the run. Whatever is cached before the training needs
  every file: a run with `cache_text_embeddings = true` whose text encoder looks at the reference images stops at a broken
  one, and says which.
- `use_cached_latents_only` is ignored with a warning (there is no cache); `--cache_only` still
  caches the text embeddings and the metadata; `--cache_status` reports no latent cache.

Not run on a GPU or against a real VAE: the tests use a stand-in VAE and check that the batch is
byte-for-byte the cached batch, the uint8 transport, the augmentation, the pipeline relay (gloo) and
the keys of every kind of model.

### Where a batch is prepared
Before a step, the training process draws the noise level and the noise, mixes the noise with the latents, stacks and pads the
captions, and does the same kind of work for reference images. This happens on the GPU, for every model, in training,
evaluation, previews, `[rl]` and `[turbo]`, so the GPU does not wait for the CPU to do it.
```
prepare_inputs_on = 'gpu'      # default. 'cpu': on the CPU, copied to the GPU afterwards
dataloader_pin_memory = false  # default. true: the DataLoader copies its batches to pinned memory
```
- A batch is prepared in the step that trains on it. Only its data is read ahead.
- What is encoded on the fly (`cache_text_embeddings = false`, `cache_latents = false`) stays on the GPU. This includes the
  results of ComfyUI's text encoders and VAEs, which otherwise go through the CPU.
- With `gradient_accumulation_steps` above 1 the inputs of all micro batches of a step are on the GPU at once. That is done only
  when they fit in memory the run has not used so far, even at its fullest moment. The first batch of each size (of the picture
  and of its references) is prepared on the CPU, because the run does not know this yet. A batch whose captions turn out too long
  for that memory goes back to the CPU. The pixels of `cache_latents = false` follow the same rule.
- The noise of training comes from the GPU's random numbers. An evaluation and a preview still use the CPU's, so their numbers do
  not depend on the setting.
- `dataloader_pin_memory = true` makes the copy to the GPU faster, but pinning new memory can itself take long when batches
  have many sizes. Measure it before you keep it: `python tools/check_training_speed.py --only inputs` shows on your GPU
  what a step waits less and what the DataLoader works more, and for each model the time of `prepare_inputs_on = 'cpu'` and
  `'gpu'`. It is for the training DataLoader with `dataloader_workers` of 1 or more. With 0 workers, with
  `prepare_inputs_on = 'cpu'`, without a GPU, and with `[rl]` or `[turbo]` it is ignored with a warning.

### Checking a dataset for broken files
```bash
python tools/check_dataset.py --config examples/dataset.toml --workers 64 --output broken.txt
```
reads every file the training would decode to its end: the images and videos of each `[[directory]]`, members of tars, rows
of a table, masks, reference images and the pictures of a `conversations` file. `--config` takes a dataset config, or a training config
(then its eval datasets are checked too). It needs no GPU and changes nothing: `broken.txt` gets one line per broken file,
the name, a tab and the reason, and the exit code is 1 when there is one. Caching stops at the first broken file, so this
is the way to see them all before a large run.

What was in order is remembered in `broken.txt.progress`: a check that was stopped, or one after the broken files were
replaced, reads the rest only (`--recheck` reads everything). On several machines give each `--shard 0/4`, `--shard 1/4`,
...: each writes its own `broken.txt.0of4`. The disk sets the pace, so raise `--workers` on network storage. An I/O error of the
volume is waited out and then stops the check: it says nothing about the file. A worker process that dies (a decoder that
crashes, or no memory left with many workers) does not stop it: what it was reading is read again alone, and the file it dies of is listed.

### VAE precision and latent cache dtype

Two keys in `[model]`, for every model that caches latents:

- `vae_dtype`: the precision the VAE encodes the images in (and, for MOSS-Image, decodes samples in).
- `latent_cache_dtype`: the precision the latents are stored in on disk.

Both take `'float32'`, `'bfloat16'` or `'float16'`; `latent_cache_dtype` also takes `'int8_rot'` (below). Training reads the latents back in float32 either way, and `'int8_rot'` ones in the dtype the VAE made them in.

| set | the VAE encodes in | the cache stores |
| --- | --- | --- |
| neither | what the model always did | what it always did |
| `vae_dtype` | `vae_dtype` | `vae_dtype` |
| `latent_cache_dtype` | what the model always did | `latent_cache_dtype` (the latents are rounded to it) |
| both | `vae_dtype` | `latent_cache_dtype` |

`latent_cache_dtype = 'int8_rot'` stores each channel of a latent (its spatial plane, or frames and plane for a video) as int8 after the same block rotation as `text_embedding_dtype = 'int8_rot'`: blocks of 256 values with their own scale and mean, the last one padded with zeros (a plane under 16 values is stored as it is), the original shape kept beside it. It is a quarter of float32 and a bit over half of bfloat16, with an error under 1% of a block's norm, and the VAE still runs in `vae_dtype`. The latents are read back in the dtype the VAE made them in (float32 for a batch that was encoded again in a wider dtype, which an int8 cache has no reason to clip); a latent with a value that is not finite is refused. Reading is one batched matrix product per tensor, in the DataLoader workers, so it adds nothing to the step on any number of GPUs, nodes or pipeline stages. With `cache_latents = false` it is ignored with a warning like the other values.

For example `vae_dtype = 'float32'` with `latent_cache_dtype = 'float16'` encodes with the full precision VAE and keeps the cache half the size of float32. float16 keeps three more mantissa bits than bfloat16, but stops at 65504 where bfloat16 reaches float32's range.

Setting `vae_dtype` loads the VAE from its weights in that dtype (a float32 VAE is not a bfloat16 VAE cast up), and the pixels reach a ComfyUI VAE in float32. Two things are checked for every batch, as MOSS-Image always did:

- An image whose latents come out non-finite is encoded again in bfloat16, then in float32 (from float16; from bfloat16 only float32), with a warning each time; the rest of its batch is kept. Those VAEs are loaded from the weights when first needed. Latents that are non-finite in float32 too (an image with non-finite pixels) stop the caching with an error. If the warning comes up often, set `vae_dtype` to the dtype it names.
- A batch whose latents do not fit in the storage dtype (float16 overflows at 65504) is cached in float32, with a warning.

With `cache_latents = false` the VAE runs in `vae_dtype` on every batch and `latent_cache_dtype` is ignored. A latent cache records both keys, so a cache made with other values is rebuilt, and going back finds the old cache again with `reuse_metadata_cache = true`. A config that sets neither is unaffected: the cache identity, the metadata and the caches stay as they were.

Defaults: MOSS-Image encodes in float16 (`vae_dtype = 'float16'`); its caches written in float32 before the option (`vae_dtype = 'float32'`) stay valid. Every other model keeps its own precision when the keys are left out. SDXL always runs its VAE in float32 unless `vae_dtype` is set. Iris caches pixels, not latents, and ignores both keys with a warning. MiniMax-H3 applies `vae_dtype` to its audio VAE too, and `latent_cache_dtype` to the audio latents.

### Aspect ratio buckets from the images

With `enable_ar_bucket = true` and no `ar_buckets`, the buckets are spaced evenly (in log space)
from `min_ar` to `max_ar`. Each of the three settings may be left out, on the `[[directory]]`
and at the top level:

- `min_ar` / `max_ar` left out: the narrowest / widest aspect ratio among that directory's
  images, found by the metadata scan. Each directory gets its own range.
- `num_ar_buckets` left out: the fewest buckets that crop no image by more than `max_ar_crop`
  of its width or height (default `0.1`, i.e. 10%). An image halfway between two neighbouring
  buckets, whose aspect ratios differ by a factor `step`, loses `1 - 1/sqrt(step)` of one side,
  so the count follows the range: from 0.5 to 2.0 at 10% that is 8 buckets, at 5% 15.

| Range | `max_ar_crop` | Buckets |
|---|---|---|
| 0.5 to 2.0 | 0.1 | 8 |
| 0.5 to 2.0 | 0.05 | 15 |
| 0.43 to 2.4 | 0.1 | 10 |

A smaller `max_ar_crop` crops less but splits the images over more buckets, each holding fewer;
with few images per bucket, batches are filled by `batch_fill_strategy`. `max_ar_crop` is refused
beside `num_ar_buckets`, `ar_buckets` or `size_buckets` on the same level, on a directory
without `enable_ar_bucket`, and at the top level when no directory uses it. A directory that sets `num_ar_buckets` or `max_ar_crop` overrides
both top-level values. The caching log prints the buckets each directory gets; `--metadata_only`
shows how many images went into each. A change of `max_ar_crop` regroups the dataset like any
other bucket change (below). With a range from the images, each caption setting of a directory
that keeps a different set of images (`require_non_latin_caption`, `skip_empty_caption`) may get
a slightly different range.

### Changing the buckets

Each image's bucket is fixed when its metadata is scanned, so changing `num_ar_buckets`,
`min_ar`/`max_ar`, `ar_buckets`, `frame_buckets` or `size_buckets` needs a new grouping. What it
costs depends on the mode, per model (each model has its own `cache/<model>`):

- `reuse_metadata_cache = true`: each bucket setting keeps its own snapshot and tensor caches
  (`profiles/<hash>`). The first run with a new setting scans the dataset once (only the media
  that no longer fit when this model has legacy metadata to start from); switching back to a
  setting used before (16 to 64, then back to 16) loads its metadata, latents and text
  embeddings as they were, with no scan and nothing re-encoded.
  Prefer this when you switch between bucket settings.
- `reuse_metadata_cache = false`: one grouping per caption setting. Every switch rescans the
  dataset, `--trust_cache` included (the buckets are recorded with the grouping, so an old one
  is never loaded for new buckets). Latents and text embeddings are kept per bucket and checked by
  content: switching back reuses those of buckets the other setting did not also use, and
  re-encodes the rest (for 16 and 64 aspect ratios from 0.5 to 2.0, the 0.5 and 2.0 buckets).
  To scan once for several models, scan with one and copy its metadata to the others with
  `tools/inherit_metadata_cache.py`, which requires the same buckets and caption settings.

## Extra
You can check out my [qlora-pipe](https://github.com/tdrussell/qlora-pipe) project, which is basically the same thing as this but for LLMs.
