# Few-step ("turbo") models: the `[turbo]` table

A diffusion model usually needs 20 to 50 steps, each with a second forward for guidance (`cfg`). A `[turbo]` run teaches it to
give a finished picture in a few steps, 4 by default, without guidance: 10 to 25 times fewer forwards.

```toml
[turbo]
# Everything else has a default: method = 'dmd', steps = 4, and the shift and cfg the model is usually sampled with.
```

It runs with the ordinary trainer and dataset, for every model of `train.py`, text to image, reference images / editing or
both in one run, as an adapter (LoRA, LoKr, DoRA, ...) or a full fine-tune:

```bash
deepspeed --num_gpus=8 train.py --deepspeed --config my_turbo.toml
```

Start with a **LoRA**. It is cheaper, it can be weakened or taken off again, and it usually works on other fine-tunes of the same
model too.

**What has been checked and what has not.** The mathematics is tested against each method's definition and on every model's own
noise convention. Whole runs of a tiny random MOSS-Image on CPUs learn with every method; one and several replicas, two pipeline
stages, ZeRO-2 and 3, LoRA, EMA and resuming agree. The smoke test below has passed on 8 GPUs of one node: every method, full
fine-tune and LoRA, and a resume. **Nothing has been run with a real model or on several nodes yet.** Start with the smoke test. Numbers in this file that come from a paper say so.

- [Before a real run: the smoke test](#before-a-real-run-the-smoke-test)
- [Which to choose](#which-to-choose)
- [The methods](#the-methods): [dmd](#dmd), [pfm](#pfm), [piflow](#piflow), [policy = 'gmflow'](#policy--gmflow)
- [Using the result](#using-the-result)
- [All settings](#all-settings)
- [The rest of the config](#the-rest-of-the-config)
- [Cost](#cost)
- [Reading the log](#reading-the-log)
- [Trouble](#trouble)
- [Datasets](#datasets)
- [With the other features](#with-the-other-features)
- [Notes on some models](#notes-on-some-models)
- [Example configs](#example-configs)
- [Sources](#sources)

An Iris config whose `[turbo]` table has no `method` is one of the Iris Turbo trainers' ([docs/iris_turbo.md](iris_turbo.md)) and works
as before. With a `method`, Iris is trained as any other model here.

## Before a real run: the smoke test

```bash
python tools/turbo_smoke_test.py
```

A tiny model with random weights goes through the real `train.py` on your GPUs, with every method, as an adapter and in full,
and a resume. No download, no dataset, a few minutes; it needs `pip install pytest`. Then your own model and data, a few steps of one method:

```bash
python tools/turbo_smoke_test.py --config my_turbo.toml --methods dmd
```

Without `--methods` it tries all of them. It tells the time of a step and the peak GPU memory, and stops before anything is saved. The first run caches the dataset as
well; raise `--timeout` (60 minutes) if that takes longer. With several nodes, run it on one of them, then the real config with a
small `max_steps` on all.

**It seems to stand still?** Every check is a run of its own (ten or so), and each starts one Python process per GPU, which reads
PyTorch, DeepSpeed and ComfyUI from disk again. From a network volume that alone can take minutes. The script says every 30 seconds how
far a run is, and where its log lies. A first look with fewer runs:

```bash
python tools/turbo_smoke_test.py --num_gpus 2 --methods dmd --train lora
```

That is five runs: one of `dmd`, two for the resume and two that compare one pipeline stage with two.

## Which to choose

| | `dmd` (default) | `pfm` | `piflow` |
|---|---|---|---|
| learns from | the model itself, with its guidance | the pictures of your dataset | the model itself, with its guidance |
| needs good pictures | no, only captions | **yes**: it draws like them | no, only captions |
| other networks | a second trained copy of the trained weights | VGG16 and DINOv2, and the VAE with gradients | none |
| steps | 4 to 8; 1 or 2 possible | 4 to 8, free to change afterwards | 4 to 8 |
| cost of an optimizer step | highest | lowest | middle |
| usual fault | too much contrast and colour, the same picture for every seed | a little soft; the look of the dataset | closest to the model, a little soft in fine detail |
| in ComfyUI | any sampler node | any sampler node | any sampler node; `policy = 'gmflow'` needs the node of this repo |

- **Not sure:** `dmd` as a LoRA. It is the method behind most few-step models in use.
- **You want the model as it is, only faster**, with its variety: `piflow`. It is the steadiest of the three: a plain regression,
  no second network that can fall behind.
- **You have a dataset of very good pictures** and want its look, or little memory or time: `pfm`. For video it costs the most memory.
- Few-step models of 8 steps are clearly easier to get right than of 4. If 4 looks poor, try 8 before anything else.

The three can follow each other: `piflow` or `pfm` first, then a short `dmd` from there for sharpness (`init_from_existing` for an
adapter, with `[teacher]` naming the model to learn from, see [below](#another-model-as-the-teacher)). A `gmflow` run that starts from
the adapter of another one takes its `turbo_head.safetensors` along, from the same folder; the other methods cannot use that file, and
a run that starts from such an adapter without it says so. [`[rl]`](rl.md) comes before the distillation: its result is what the
few-step model learns. A short `[rl]` run of the finished few-step model is possible too.

## The methods

### dmd

Decoupled DMD. The few-step model makes pictures from noise. Two forces move them:

- **guidance**: the teacher's prediction with `cfg` minus the one without, at noise levels below the step's. This is what builds
  `cfg` into the model and most of what makes a few-step picture sharp.
- **matching**: the teacher's prediction minus that of an *auxiliary network*, which is trained all along on the few-step model's
  own pictures. The difference says how these are unlike the teacher's, and keeps the first force from running away.

The auxiliary network starts as a copy of the trained weights (of the adapter's only, in a LoRA run), takes `fake_updates` steps for
each step of the model, and `fake_warmup` before the first.

```toml
[turbo]
method = 'dmd'
steps = 4
#cfg = 4.0            # the strength of the guidance to build in; the default is what the model is usually sampled with
#fake_updates = 5     # 10 when the training is unstable
```

- `cfg` is a **strength to tune**, not a promise that pictures look like the teacher's at that cfg. Pictures too contrasty: lower it.
- **It does not get better for ever.** In papers and in our experiments with a two-dimensional toy the pictures get better for some
  hundred updates and then drift: the pictures of the first step grow ever stronger, those of the last ever duller. Save often,
  look at the previews, and take the best save, not the last. The log's `x0_std_step1`, `x0_std_step2`, ... show it: they should stay
  near each other. A warning is printed when one of them has gone up by about 30% or down by a quarter for several steps, and again
  each time it has got that much worse.
- `schedule = 'shared'` and `normalize = 'separate'` are the older DMD2's way and another way to weigh the two forces.
- Without a GAN loss, which some versions add; it would need real pictures and more memory. What it adds is fine texture.

### pfm

Perceptual Flow Matching. Ordinary training with one difference: the picture the model predicts in one go is decoded by the VAE and
compared with the dataset's picture by two vision networks (LPIPS of VGG16, DINOv2), not number by number. The mean of many
possible pictures is a blur; in the eyes of these networks it is not, so one prediction becomes a sharp picture.

```toml
[turbo]
method = 'pfm'
steps = 4             # only for the previews and turbo.json: this method learns every noise level
#cfg_baking = 2.0     # how much guidance is built in; the default is 2 (1 for editing, video and models with embedded guidance)
#decode_crop = 512    # decode a random crop of this many pixels instead of the whole picture, for less memory
```

- It draws like your dataset. Small, compressed or ugly pictures give such a model.
- It is sampled with the `lcm` sampler, which adds fresh noise at every step.
- The two networks are downloaded from Hugging Face at the first start (about 900 MB). The weights of LPIPS come with this repo.
  To have them beforehand, for a machine without internet or several nodes:

  ```bash
  hf download timm/vgg16.tv_in1k model.safetensors --local-dir /data/models/vgg16.tv_in1k
  hf download facebook/dinov2-base config.json model.safetensors --local-dir /data/models/dinov2-base
  ```

  ```toml
  [turbo]
  method = 'pfm'
  lpips_model = '/data/models/vgg16.tv_in1k'
  dino_model = '/data/models/dinov2-base'
  ```

  Without `--local-dir` they go to the Hugging Face cache (`HF_HOME`), where the defaults find them and nothing has to be set.
- The paper names no hyper-parameters. Most defaults are those of its published scripts for SD3. Our own choices are the form of the
  DINOv2 distance (1 - cosine) and its weight, the second look at a crop in full resolution (`lpips_crop`), `resize_antialias`,
  `clamp_gradient`, and all that saves memory (`decode_...`).
- Masks are used: what lies outside of a mask does not count, for `latent_mse_weight` neither.

### piflow

The model takes its own few steps; along each step the teacher, with guidance, is asked which way it would go from there, and the
model learns the mean of the answers. With the model's own output layer (`policy = 'stock'`, the default) that is the "SMD" form of
pi-Flow, and what the author's later adapters use.

```toml
[turbo]
method = 'piflow'
steps = 4
#cfg = 4.0
#states = 2           # places on the way of each step at which the teacher is asked
```

One optimizer step trains all steps of the sampler on each picture, so it has `steps` x `gradient_accumulation_steps` micro batches.

#### policy = 'gmflow'

The pi-Flow of the paper. The output layer is replaced by one that predicts a *mixture* of eight possible pictures for every pixel of
the latent, from which the direction can be worked out anew at any point of the step without asking the model again: a step is then a
curve, not a line. The paper finds more variety than with straight steps; a later paper finds the pictures of `'stock'` as good or
better in other respects, after a shorter training.

It needs a ComfyUI node, which is in this repo: copy or link the folder `tools/comfyui_turbo_gmflow` into `ComfyUI/custom_nodes`. The new layer
is saved beside the model as `turbo_head.safetensors`. It is not the format of the official pi-Flow node, and neither reads the
other's files. Previews during the training use the same sampler as the node.

Models whose output cannot be replaced so (Cosmos, Beers, Iris, MiniMax-H3-Image), and Anima with the refiner, which ComfyUI does not have, use `'stock'` and say so.

## Using the result

Next to every saved model is a `turbo.json` with everything a sampler needs. The same is in the metadata of an adapter's file. **Its line
`how` says what to set up for this model**, and is one of these:

- **KSampler**, where ComfyUI's own noise levels are the trained ones: the trained number of steps, **cfg 1**, sampler `euler` (`lcm` for
  `pfm`), scheduler `simple`, and no node that changes the shift.
- **SamplerCustomAdvanced** with BasicGuider, KSamplerSelect and **ManualSigmas** everywhere else: with the numbers of `comfyui_sigmas`,
  which are the trained noise levels as ComfyUI counts them for this model. This always works, for every model and any `shift` or
  `sigmas`, and no shift has to be translated into the number that one of ComfyUI's ModelSampling nodes would want.
- **FLUX.2 and Ideogram 4**, whose noise levels depend on the size of the picture: `comfyui_sigmas` is for 1024x1024. For other sizes the
  line names the node that works them out (Flux2Scheduler, Ideogram4Scheduler), in the place of ManualSigmas.
- **`policy = 'gmflow'`**: the node *Turbo GMFlow (pi-Flow)*, whose three outputs go to BasicGuider and SamplerCustomAdvanced. Put
  `turbo_head.safetensors` into `ComfyUI/models/loras`, under a name or in a folder that says which model it belongs to: every save
  calls it the same.
- **Beers, Iris and Anima with the refiner** are not in ComfyUI. For Beers and the refiner it is the command of `tools/beers_inference.py` or
  `tools/sample_anima_refiner.py` with the right numbers; for Iris its own
  few-step sampler, which reads the noise levels from the `distill.yaml` that is saved along (a LoRA is merged first with
  `tools/iris_merge_adapter.py`). That sampler knows `sampler = 'euler'` only.

The line also names what else a model needs, such as the ModelSamplingMiniMaxH3 of P-H3-Image, and how the two models of Wan 2.2 share the
steps (which this one was trained for is in `trained_steps`).

The base model and the LoRA are loaded at strength 1. A negative prompt does nothing at cfg 1. A model with embedded guidance
(FLUX.1-dev) also gets the FluxGuidance the line names.

`dmd` and `piflow` models know the noise levels they were trained at and no others: other steps, schedulers or shifts give blur or
noise. `pfm` models take any number of steps from about 4.

A Turbo LoRA can be used with other LoRAs; with `gmflow`, what another LoRA changes in the last layer has no effect, as that layer is
replaced. If a `pfm` result is too harsh, 0.7 to 0.9 as its strength with one or two steps more often helps. For `dmd` and `piflow` lower
the strength only and keep the steps.

## All settings

`[turbo]`, for every method:

| key | default | meaning and advice |
|---|---|---|
| `method` | `'dmd'` | `'dmd'`, `'pfm'` or `'piflow'`: [which to choose](#which-to-choose) |
| `steps` | 4 | steps of the few-step model |
| `shift` | the model's own | shift of its schedule: the noise levels at which the steps start. For four steps at shift 3: 1, 0.9, 0.75, 0.5. Many base models have a higher shift than few steps like: 3 is a good try |
| `sigmas` | none | the noise levels themselves, from at most 1 down, without the final 0; in the place of `steps` and `shift`. The usual ones are those of ComfyUI's `simple`, so that no extra node is needed. For `piflow` a last step half as long as the others was closer to the teacher in a small test, as in the paper's own releases: `[1.0, 0.882, 0.692, 0.333]` for 4 steps at shift 3 |
| `sampler` | `'euler'`; `pfm` `'lcm'` | `'lcm'` adds fresh noise at each step. `dmd` can use either; in our toy `'lcm'` drifted more slowly |
| `guidance` | the model's own | the guidance number a model like FLUX.1-dev takes as an input. The few-step model is made for this one value. `[model] guidance` is not used |
| `seed` | 0 | of all noise that is drawn. Two runs with the same seed and data are the same |

`dmd`:

| key | default | meaning and advice |
|---|---|---|
| `cfg` | the model's own | guidance to build in. For models with embedded guidance, `guidance` against 1 does the same |
| `fake_updates` | 5 | steps of the auxiliary network for each of the model. 10 when it is unstable: most of the cost |
| `fake_warmup` | 100 | its steps before the model's first. They do not count as steps or epochs of the run |
| `fake_lr_ratio` | 1.0 | its learning rate, as a share of the model's |
| `schedule` | `'hybrid'` | noise levels: `'hybrid'` takes the guidance below the step's level and the matching anywhere; `'shared'` takes one level for both |
| `normalize` | `'joint'` | `'separate'` brings each force to the same size by itself |
| `noise_shift` | that of the schedule | shift of the levels at which the two networks are compared |
| `teacher_on` | `'gpu'` | full fine-tune: `'gpu'` keeps the teacher as a second model on the GPU, `'cpu'` keeps it in main memory and swaps it in, which is slower and saves the size of the model. An adapter needs neither: the teacher is the model without it |

`pfm`:

| key | default | meaning and advice |
|---|---|---|
| `cfg_baking` | 2.0, or 1.0 for video and embedded guidance | guidance to build in; 1 turns it off and saves a forward |
| `edit_cfg_baking` | 1.0 | the same for pictures with references |
| `caption_dropout` | 0.1 | share trained without a caption, which `cfg_baking` compares with |
| `noise_shift` | that of the schedule | shift of the noise levels it is trained at |
| `lpips_weight`, `dino_weight` | 1.0 | weights of the two comparisons, whose sizes are similar. LPIPS sees texture and sharpness, DINOv2 shapes and content: 2 or 3 for more of the latter |
| `latent_mse_weight` | 0.0 | an ordinary loss beside them. It blurs |
| `sigma_weight` | `'none'` | `'inverse'` counts low noise levels more |
| `lpips_size`, `lpips_crop` | 224, 224 | LPIPS sees the picture at this size, and a crop of this size at full resolution (0: no crop) |
| `dino_size` | 518 | DINOv2 sees the picture at this size, the one it was trained at. Smaller is faster |
| `lpips_model`, `dino_model` | `'timm/vgg16.tv_in1k'`, `'facebook/dinov2-base'` | names on Hugging Face, or folders |
| `resize_antialias` | true | smooth the picture before it is made smaller for the two networks, so that fine texture does not turn into false patterns |
| `clamp_gradient` | true | a pixel brighter than white or darker than black is still pulled back into range |
| `decode_crop`, `decode_crops` | 0, 1 | decode so many random crops of so many pixels instead of the whole picture |
| `decode_frames` | 2 | latent frames of a clip that are decoded and compared: 2 are 5 frames of a Wan clip |
| `decode_checkpoint` | true | the VAE's blocks are computed a second time instead of being kept: much less memory, slower |

`piflow`:

| key | default | meaning and advice |
|---|---|---|
| `cfg` | the model's own | guidance of the teacher |
| `states` | 2; 4 with embedded guidance | questions to the teacher for each step |
| `repulsion` | 0.0 | embedded guidance only: pushes away from the prediction with guidance 1. The paper uses 0.4 for FLUX.1-dev |
| `teacher_on` | `'gpu'` | as with `dmd` |
| `policy` | `'stock'` | `'gmflow'`: see above, with the keys below |
| `components` | 8 | pictures in the mixture |
| `policy_dropout` | 0.1 | share of the mixture's parts left out while training |
| `policy_substeps` | 128 | how finely a step's curve is followed |
| `final_step_scale` | 0.5 | the last step is this much of the others. Not used with `sigmas` |
| `policy_temperature` | 0.1 x (steps - 1), at most 1: 0.3 for 4 steps, 0.7 for 8 | only for sampling: how far every step but the last goes toward the likeliest component. Lower is sharper, 1 is the mixture as trained. The previews and the ComfyUI node use it; the node can change it afterwards |

## The rest of the config

| | `dmd` | `pfm` | `piflow` | `piflow`, `gmflow` |
|---|---|---|---|---|
| LoRA rank | 64 | 64 | 64 to 256 | 256 |
| learning rate, LoRA | 5e-5 | 1e-4 | 1e-4 | 1e-4 |
| learning rate, full | 2e-6 | 1e-5 | 1e-5 | 1e-5 |
| `betas` | [0.0, 0.999] | [0.9, 0.95] | [0.9, 0.95] | [0.9, 0.95] |
| `gradient_clipping` | 1.0 | 10.0 | 10.0 | 10.0 |
| images per optimizer step (micro batch x accumulation x GPUs) | 8 or more, 32 for a full fine-tune | 8 | 16 | 16 or more |
| `max_steps` | 2000; look from 300 on | 500 to 4000 | 1000 | 3000 to 9000 |
| `ema_decay` | 0.99 | 0.99 | 0.99 | 0.999 |

Most are what the papers and other trainers used; the full fine-tune's rate of `piflow` is our guess. **At learning rates of 1e-6 to 1e-5 a
full fine-tune in bfloat16 hardly moves with an ordinary optimizer**: most updates are smaller than bfloat16's steps and round to
nothing. Use one that keeps what is rounded away (`adamw8bitkahan`, `adamw_optimi`) or `dtype = 'float32'`. An adapter is small: give it
`dtype = 'float32'`.

**Resolution** is the dataset's. Train at the size you will use; 512 first and 1024 afterwards is cheaper, but the shift of many models
depends on the size.

### Another model as the teacher

The teacher is the model the run starts from, before any training: with `init_from_existing`, the base model with that adapter. To
learn from another model of the same architecture, or the same one with LoRAs merged into it:

```toml
[teacher]
path = '/data/models/my_finetune.safetensors'
merge_adapters = [{path = '/data/loras/style.safetensors', weight = 0.8}]
```

Both keys are optional. This teacher is a second model on the GPU. With `[loop] path`, `merge_adapters` alone means the original
of `[model]` with those adapters: they do not fit the looped model. The other keys of `[teacher]` belong to the ordinary training and are
ignored. `pfm` has no teacher.

## Cost

Forwards of the model for each picture of an optimizer step, with 4 steps:

| | without gradient | with gradient |
|---|---|---|
| `dmd`, `fake_updates = 5` | about 19 (12.5 for the auxiliary network's pictures, 2.5 for the model's, 3 of the teacher, 1 of the auxiliary network) | 6 |
| `pfm` | 1 with `cfg_baking`, else 0 | 1, and the VAE's decoder and two small networks |
| `piflow` | 4, and 16 of the teacher (8 for a model without any guidance; with `repulsion` more) | 4 |
| ordinary training | 0 | 1 |

Memory, beside that of ordinary training with the same micro batch:

- `dmd`: a second set of the trained weights and of its optimizer's state. For a LoRA that is nothing much; for a full fine-tune the
  trained weights and their optimizer are there twice, and a third model with `teacher_on = 'gpu'`.
- `piflow`: with a full fine-tune the teacher; nothing for an adapter.
- `pfm`: the decoder with gradients. The VAE runs in float32; `[model] vae_dtype = 'bfloat16'` halves its memory. Added up from the sizes
  of the tensors, not measured on a GPU, in GiB:

  | VAE | 1024 x 1024, float32 | bfloat16 | `decode_crop = 512`, float32 | bfloat16 |
  |---|---|---|---|---|
  | FLUX, SD3 | 8.5 | 4.3 | 2.1 | 1.1 |
  | Qwen-Image | 9.3 | 4.9 | 2.3 | 1.2 |
  | Qwen-Image-2.1 | 10.1 | 5.1 | 2.2 | 1.1 |
  | Wan 2.1, a picture | 5.9 | 3.0 | 1.5 | 0.7 |
  | Wan 2.1, a clip (`decode_frames = 2`) | 39 | 19 | 9.7 | 4.9 |

  This memory is free again before the model's own backward pass. For clips set `decode_crop`.

## Reading the log

All under `turbo/` in TensorBoard and wandb.

| number | method | what it means |
|---|---|---|
| `x0_std`, `x0_mean` | `dmd` | spread and mean of the latents of the few-step model's pictures. The most important numbers: `x0_std` rising or falling steadily is a model running away |
| `x0_std_step1`, ... | `dmd` | the same for each step of the sampler. Drifting apart: stop at an earlier save |
| `ca_rms`, `dm_rms` | `dmd` | size of the guidance and of the matching. `dm_rms` starts near 0 (the auxiliary network is still the teacher), grows, then levels off. Growing on and on, and above `ca_rms`: the auxiliary network falls behind |
| `fake_loss` | `dmd` | the auxiliary network's loss. Should be steady |
| `fake_skipped` | `dmd` | steps of the auxiliary network that were left out for a NaN or inf in the gradient, since the start; shown when there was one |
| `normalizer` | `dmd` | what the two forces are divided by, so that the size of a step does not depend on them. Only of interest when it jumps |
| `lpips`, `lpips_crop`, `dino`, `latent_mse` | `pfm` | the comparisons. They fall slowly and jump with the noise level. `latent_mse` is shown at `latent_mse_weight = 0` too |
| `x0_spread` | `pfm` | spread of the predicted latents against that of the dataset's, below 1 where there is much noise. Rising above 1: the latents drift in a way the decoder does not show, and the trainer warns. `latent_mse_weight = 0.1` or a lower learning rate |
| `teacher_gap` | `piflow` | distance between the model's own direction and the teacher's |

Where a run mixes pictures with and without reference images, the loss is also shown for each kind.

**The loss of `dmd` says nothing**: it is normalized. Judge by `[preview]`, with fixed prompts, and look at two seeds of the same prompt:
if they become the same picture, the model has lost its variety.

## Trouble

| what you see | likely reason | try |
|---|---|---|
| too much contrast and colour, noise in fine detail (`dmd`) | the guidance wins over the matching | lower `cfg`; `fake_updates = 10`; a lower learning rate; an earlier save |
| waxy, too smooth (`dmd`) | trained too long, or `cfg` too high | an earlier save, lower `cfg`, or `[rl]` afterwards |
| the same picture for every seed (`dmd`) | `cfg` too high, trained too long | lower `cfg`; `piflow` instead |
| blurred | too few steps; another sampler, shift or number of steps than in `turbo.json`; stopped too early | check `turbo.json`; 8 steps |
| nothing changes (full fine-tune) | bfloat16 rounding | `adamw8bitkahan` or float32 weights |
| a faint grid | fp8 or quantized base at inference, other than the trained one | use the base the training used |
| like bad photos (`pfm`) | the dataset | better pictures; `dmd` |
| fine in previews, broken in ComfyUI | cfg above 1, wrong shift, LoRA strength | cfg 1 and `turbo.json`'s line `how` |
| out of memory in the first step | `dmd`, `piflow`: the teacher of a full fine-tune. `pfm`: the decoder | `teacher_on = 'cpu'`; `decode_crop = 512`, `vae_dtype = 'bfloat16'` |

## Datasets

The ordinary dataset config. Captions, tags dropped at random, buckets, reference images (`control_path`), caching or encoding on the
fly all work as in training, and text-to-image and reference folders train in one run. `caption_dropout_rate` is ignored with a warning.

`dmd` and `piflow` use the **captions, sizes and reference pictures**; the target pictures are not looked at. What matters is that the
captions are like the prompts the model will get, in all their kinds (tags, prose, JSON), and that there are many: 10,000 and up. For
prompts without pictures:

```bash
python tools/prompts_to_dataset.py prompts.txt /data/prompts --sizes 1024x1024 896x1152 1152x896
```

`pfm` learns from the target pictures: some ten thousand very good ones rather than millions of average ones.

With MOSS-Image, MiniMax-H3-Image and P-H3-Image and cached text, a `[turbo]` run also caches the empty caption together with the
reference pictures: the text cache of reference folders is made anew once. The clips of models with sound are trained without it.

## With the other features

Works as in ordinary training: adapters and full fine-tuning, `[fp8_training]`, FlashAttention, activation checkpointing, block swap,
learning rates per component, `[zero]` 2 and 3, `pipeline_stages`, several GPUs and nodes, EMA, evaluation, saving, resuming.

- **`[preview]`** draws with the few-step model as it will be used. Its keys `steps`, `cfg`, `shift`, `guidance` and `negative_prompt` are
  ignored with a warning (`steps` is free with `pfm`).
- **Resuming** goes on exactly, with the auxiliary network. After a SIGTERM the step that was under way is made again. With another
  number of `pipeline_stages`, another number of GPUs under ZeRO, or after another method, the auxiliary network starts afresh, with its
  warm-up. Changing `method`, `steps`, `shift` and the like at a resume is allowed and said in a warning. Changing `policy` needs
  `--reset_optimizer`, as the output layer is another one, and `components` cannot be changed at all.
  After a change of the steps or the noise levels the auxiliary network is kept and takes its warm-up once more. The teacher stays what it was at
  the start of the first `dmd` or `piflow` run; after a `pfm` run that went on from other weights, name it in `[teacher]`.
  With `--reset_optimizer_params` the new learning rate and the like go to the auxiliary network too, which keeps its optimizer state.
- **A NaN or inf** costs the step it happened in and not the run, for each network by itself: `skip_nonfinite_steps` is on by default in
  a `[turbo]` run, and `[zero]` does it anyway. After `nonfinite_patience` (8) such steps in a row the run stops. With
  `skip_nonfinite_steps = false` it stops at the first NaN in a forward that prepares a step, and one in the training itself does what it
  does in any run.
- **Checkpoints of `dmd`** also hold the auxiliary network and its optimizer: they are about twice as large as in ordinary training.
- **Block swap** works beside an adapter, without a `[teacher]`. With one, or in a full fine-tune, it is ignored with a warning. In
  a full fine-tune without a `[teacher]`, `teacher_on = 'cpu'` saves the memory of the teacher.
- **`[fp8_training] teacher = true`** is for a teacher that is a second model (`[teacher]`, or a full fine-tune with `teacher_on = 'gpu'`). Any
  other teacher is the trained model with other weights, and runs in the same number formats.
- `save_every_n_examples` and the epochs count the pictures of the dataset; the first only those the few-step model itself is trained on,
  while one step of `dmd` also takes `fake_updates` batches for the auxiliary network from it.
- `weight_decay_target`, `[outlier_decay]` and OPLoRA act on the few-step model. The auxiliary network is trained without them.

Ignored with a warning: `[rl]`, `[reward]`, `[teacher]` keys other than `path` and `merge_adapters`, `[model.stream_loss]`, adapter dropout (`dmd`,
`piflow`), masks (`dmd`, `piflow`), and the settings of the ordinary loss and of its noise levels (Huber, weighting, `min_snr_gamma`, ...), `[model] guidance`,
`[optimizer] gradient_release`, `[model] train_pdd_head`.

## Notes on some models

- **Models that have few steps already** (Z-Image-Turbo, P-H3-Image, MiniMax-H3-Image, distilled Klein, Ideogram 4.6): possible. The trainer
  warns where the model's type tells it; a distilled file of an ordinary type, such as Z-Image-Turbo, it cannot tell. There is little to win; to give such a model a new look, train its base and distil that.
- **FLUX.1-dev, HunyuanVideo and others with embedded guidance**: no second forward for cfg. `guidance` is what they are asked with, and the
  few-step model is asked with the same. `dmd` in this form is our own reading of the method; nobody has published it.
- **Wan 2.2**: each of the two experts is distilled by a run of its own with the same `[turbo]` table. A run says which of the steps it
  trains, and `turbo.json` how the two are used together. The low-noise expert starts from noised pictures of the dataset, so for it the pictures matter.
- **SDXL** and other models that predict noise: the first step is hard for them, as the prediction says little about the picture there,
  and with `piflow` it is by far the largest part of the loss and of the gradient: keep `gradient_clipping`.
- **Video**: `piflow` or `dmd`. `pfm` compares `decode_frames` latent frames and is short of memory soon.
- **MiniMax-H3** and LTX-2: trained without sound.
- **MiniMax-H3-Image** has an output layer for each of its steps, so `steps` is their number.

## Example configs

- [`examples/turbo/turbo_lora.toml`](../examples/turbo/turbo_lora.toml): a LoRA for any model, with the defaults.
- [`examples/turbo/turbo_pfm_lora.toml`](../examples/turbo/turbo_pfm_lora.toml): from the pictures of a dataset.
- [`examples/turbo/turbo_piflow_lora.toml`](../examples/turbo/turbo_piflow_lora.toml): with straight steps, or a mixture.
- [`examples/moss_image/moss_image_turbo_lora.toml`](../examples/moss_image/moss_image_turbo_lora.toml): MOSS-Image, text to image and references.
- [`examples/moss_image/moss_image_turbo_full_8xb200.toml`](../examples/moss_image/moss_image_turbo_full_8xb200.toml): the same as a full fine-tune
  on eight GPUs.

## Sources

dmd: Decoupled DMD ([2511.22677](https://arxiv.org/abs/2511.22677)), on DMD2 ([2405.14867](https://arxiv.org/abs/2405.14867)). pfm: Perceptual
Flow Matching ([2607.03524](https://arxiv.org/abs/2607.03524)), LPIPS ([1801.03924](https://arxiv.org/abs/1801.03924)). piflow: pi-Flow
([2510.14974](https://arxiv.org/abs/2510.14974)) and, for `'stock'`, SMD ([2610.18472](https://arxiv.org/abs/2610.18472)). The code here is written
anew for models of any noise convention, and differs from the papers where this file gives other defaults.
