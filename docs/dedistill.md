# Taking the distillation out of a model

A distilled model makes a picture in 4 to 12 steps, or without CFG (classifier-free guidance), because it was trained to imitate a slower
model. That training makes it fast and hard to fine-tune: ordinary training breaks the distillation down, in an order nobody controls.
De-distillation takes it out on purpose, and leaves a model that needs 20 to 50 steps and CFG again and can be trained like any other.

It needs no method or table of its own. **The ordinary training loss does it**: the LibreFLUX author's words are "You just train it on the
normal flow-matching objective with MSE loss and the model starts learning how to do it again" [1]. What matters is what is trained, on
which pictures, and for how long. For the opposite, making a few-step model, see [turbo.md](turbo.md).

**What has been checked and what has not.** The methods and their numbers come from the model cards under [Sources](#sources). No
de-distillation has been run with this repository, on any model: the two example configs are starting points built from those cards, not
measured recipes. What was tested here, on tiny random models: saving, continuing and merging the adapters named below, and
that ComfyUI's own code reads a Flux LoKr as it was trained.

- [First: is there an undistilled original?](#first-is-there-an-undistilled-original)
- [Two ways](#two-ways)
- [Way A: a training adapter](#way-a-a-training-adapter)
- [Way B: a base model](#way-b-a-base-model)
- [How to see that it works](#how-to-see-that-it-works)
- [What works against it](#what-works-against-it)
- [Notes for each model](#notes-for-each-model)
- [Sources](#sources)

## First: is there an undistilled original?

If its makers released one, train on that and skip the rest: it is better than anything de-distilled at home. LibreFLUX took about 1,500
hours of an H100, and its author still thinks neither it nor OpenFLUX.1 is fully de-distilled [1].

| Distilled model | What was distilled | Undistilled original | Ready-made help |
| --- | --- | --- | --- |
| Z-Image-Turbo | steps (8) and CFG | [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) [6] | [training adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter), [Z-Image-De-Turbo](https://huggingface.co/ostris/Z-Image-De-Turbo) |
| FLUX.2 klein | steps and CFG | [klein base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) [7], [9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | |
| Krea 2 Turbo | steps, by its name (the page needs a login and was not read) | [Krea 2 Raw](https://huggingface.co/krea/Krea-2-Raw), which the example in [supported_models.md](supported_models.md#krea-2) trains | |
| HiDream-I1 Dev and Fast | steps and CFG | HiDream-I1 Full | |
| FLUX.1-schnell | steps (1 to 4) and CFG | none | [LibreFLUX](https://huggingface.co/jimmycarter/LibreFLUX), [OpenFLUX.1](https://huggingface.co/ostris/OpenFLUX.1) |
| FLUX.1-dev | CFG | none | [flux-dev-de-distill](https://huggingface.co/nyanko7/flux-dev-de-distill) |
| FLUX.2-dev | CFG | none | |
| MiniMax-H3-Image | steps (6) and CFG | none | [undistill LoRA](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Undistill-Lora), [training adapter](https://huggingface.co/ostris/minimax_h3_training_adapter) |
| P-H3-Image, MiniMax H3 | steps, CFG | none | [training adapters](https://huggingface.co/ostris/minimax_h3_training_adapter) |
| Ideogram 4.6 | steps (12) and CFG | none | [training adapter](https://huggingface.co/ostris/ideogram_4_training_adapter) |
| Iris-3B Turbo | steps (4) and CFG | Iris-3B | distill your fine-tune again: `tools/iris_turbo_distill.py` |

"None" is what was found in December 2026; look again before you spend GPU time.

## Two ways

| You want | Take | Trained parameters | Pictures | Sampled with |
| --- | --- | --- | --- | --- |
| LoRAs (a style, a character) that run on the distilled model in its few steps | **A**: a training adapter, or a ready-made one | a small LoRA | thousands, made by the model itself | few steps, no CFG |
| a base to fine-tune long and far | **B**: a base model, as a large LoKr or in full | hundreds of millions, or all | 100,000s, the more diverse the better | 20 to 50 steps, CFG 2 to 5 |

A training adapter only slows the loss of the distillation down: its author calls it "really just a hack" for short runs, and long ones still
end in artifacts when it is removed [3]. For a long fine-tune take way B.

## Way A: a training adapter

A LoRA that contains the de-distillation and little else. While your own LoRA trains, the adapter is merged into the model, so your LoRA has
no distillation left to break and learns only your subject. For sampling the adapter is left out: distilled model + your LoRA, in few steps.

If the table above names one for your model, use it and go to step 3.

1. **Pictures.** Have the distilled model make thousands, in many sizes and shapes, with its own few steps, and keep each prompt as the
   caption. This is the recipe of ostris's Z-Image adapter: "This allowed the distillation to break down while preserving the model's existing
   knowledge" [3]. Other people's pictures work too, but then the adapter also learns how they look, and your LoRAs
   miss that part once it is removed. The undistill LoRA of MiniMax-H3-Image was trained on 10,000 diverse images with
   captions by a VLM, half at 512 and half at 1024, for 15 epochs [5].
2. **Train the LoRA** at a low learning rate (1e-5 in [3]), on every noise level and not only on those the few steps use:
   [examples/dedistill/training_adapter.toml](../examples/dedistill/training_adapter.toml).
   ```bash
   deepspeed --num_gpus=1 train.py --deepspeed --config examples/dedistill/training_adapter.toml
   ```
3. **Train your LoRA with it merged in**, as an ordinary run on your own dataset:
   ```toml
   [model]
   type = 'z_image'
   diffusion_model = '/data/models/z_image/z_image_turbo_bf16.safetensors'
   # ...
   merge_adapters = ['/data/diffusion_pipe_training_runs/training_adapter/20261231_10-00-00/epoch15']
   ```
   A ready-made one is named by its `.safetensors` file. The previews of this run are of the merged model, so they need many steps and CFG
   (`steps = 30`, `cfg = 3.5` in `[preview]`) and do not look like the final result.
4. **Use your LoRA without the adapter**, on the distilled model, at its own few steps.

Compare at the end: the same small LoRA trained with and without the adapter, both sampled in few steps on the distilled model. If
the first is no sharper than the second, the adapter was trained too little.

The same adapter also removes the "Turbo" when it is loaded for sampling [3]: distilled model + adapter, 20 to 30 steps, CFG.

## Way B: a base model

The weights themselves become an undistilled model. [examples/dedistill/base_model.toml](../examples/dedistill/base_model.toml) does it
to FLUX.1-schnell with a LoKr; without its `[adapter]` table it is a full fine-tune.

**A large LoKr or a full fine-tune?** LibreFLUX was made with LoKr alone, "since LoKr tends to approximate full-rank fine-tuning better than
LoRA": 600 million parameters at first, then 3.2 billion on top of the merged result [1]. A LoKr takes far less memory for the optimizer. A
full fine-tune has the most room, and its save is a whole model at once. The size is what decides, and the usual LoKr settings are much
too small. On FLUX.1 (11.9 billion parameters), counted:

| `[adapter]` | Trained parameters |
| --- | --- |
| `type = 'lokr'`, `rank = 16`, `decompose_factor = 8` | 11 million |
| `type = 'lokr'`, `rank = 100000`, `decompose_factor = 8` | 185 million |
| **`type = 'lokr'`, `rank = 100000`, `decompose_factor = 4`** | **740 million**, near LibreFLUX's first |
| `type = 'lokr'`, `rank = 100000`, `decompose_factor = 2` | 3.0 billion, near its second |
| `type = 'lora'`, `rank = 128` | 687 million |

A rank larger than the layers keeps both factors of the LoKr whole; the saved file does not become larger for it. `decompose_factor = -1`, the
default, splits every layer as evenly as possible and gives the smallest LoKr (5 million at most here).

**Pictures.** The two known de-distillations of schnell went different ways. OpenFLUX.1 was trained on schnell's own pictures, and
LibreFLUX's author thinks this "might explain why it's worse at text but also has the FLUX hyperaesthetics" [1]. LibreFLUX took 500,000 real
pictures, diverse and mostly not chosen for beauty, with at least one short and one long caption each; it lost schnell's look with the
distillation. The model's own pictures keep what it knows and how it looks; real ones take it further away.

**Settings that matter:**

- `uncond_fraction = 0.1` (or a dataset's `caption_dropout_rate`, which comes first). A model without CFG has not been trained for the empty
  caption as others are, and CFG is built on it. 5 to 10% is the usual range.
- Noise levels: a few-step model is worst at the high ones. LibreFLUX drew more of those (a Beta(2, 1.6) distribution) [1]; here `shift`
  above 1 does the same in kind. Do not limit the run to the few steps' own levels.
- Learning rate: 1e-5 was too low for LibreFLUX's second LoKr ("I'd probably raise the learning rate more") [1]. The example has 5e-5 for the
  LoKr. For a full fine-tune start at 1e-5.
- Batch size: LibreFLUX used 5, then 42. `gradient_accumulation_steps` and more GPUs count alike.
- `ema_decay`: LibreFLUX's author averaged the saved models afterwards and kept an average [1]. EMA does it during the run; use the `ema/` folder
  beside each save.
- A full fine-tune in bf16 at 1e-5 needs an optimizer that keeps what rounding loses: `adamw_optimi` or `adamw8bitkahan`. The memory of a
  full fine-tune is shared by `pipeline_stages` or [`[zero]`](training-options.md).

**Afterwards.** Train on it as on any base model, no training adapter needed:

- from a LoKr: `merge_adapters = ['.../step20000']` on the distilled model (`.../step20000/ema` for the average). This also starts a second,
  larger LoKr from the first, as LibreFLUX did.
- from a full fine-tune: the saved file as `diffusion_model` (`transformer_path` for Flux).

In ComfyUI: the distilled model with the LoKr in "Load LoRA" at strength 1, or the saved model; then 20 to 50 steps and a CFG of 2 to 5 in the
KSampler, not the distilled model's settings. LoRAs trained on the new base are meant for it (or for the distilled model with
the LoKr loaded too), not for the distilled model alone.

To have it fast again, distill your result with [`[turbo]`](turbo.md).

## How to see that it works

The training loss says little: it falls slowly from the start [1] and does not show whether CFG works. Look at pictures, with both kinds of
sampling side by side. Each `[[preview.sample]]` has its own `steps` and `cfg`:

```toml
[preview]
every_n_steps = 500
before_first_step = true

[[preview.sample]]      # as the distilled model is used
prompt = 'a photo of a red fox in the snow'
steps = 4
cfg = 1.0

[[preview.sample]]      # as an ordinary model is used
prompt = 'a photo of a red fox in the snow'
steps = 30
cfg = 3.0

[[preview.sample]]      # the hardest: what is left of the distillation shows here
prompt = 'a photo of a red fox in the snow'
steps = 30
cfg = 5.0
```

1. At the start the few-step picture is good, and the ones with CFG are bad.
2. As it goes, the few-step picture gets blurry and the one at CFG 3 becomes clean. For a training adapter this is enough.
3. Last comes CFG 5. Strange shadows or blur above CFG 4 are what LibreFLUX's author takes for the sign of distillation that is still there; both of
   the known schnell models still have it, and work best from 2 to 5 [1]. Until it is gone, leaving CFG off in the first two steps
   helps when sampling [1].

## What works against it

- **`[teacher]` without a `path`** (or with the distilled model as its `path`): it holds the model near the distilled one, which is what this is
  meant to leave. With an undistilled model of the same architecture as `path` it helps.
- **`cfg` in `[model]` of MiniMax H3** (CFG-augmented training) keeps the guidance distilled in. It is the right choice for a LoRA on the
  distilled model, and the wrong one here.
- **`[turbo]`** distills.
- **`oplora = true` and `weight_decay_target = 'start'`** protect what the starting model does, its distillation included.
- A training adapter merged in: for way B it is a head start, but then your result is only complete together with it.

## Notes for each model

- **FLUX.1-schnell**: LoRA, LoKr or full. `guidance` does nothing, as schnell has no guidance embedding. For its captions
  schnell was trained on 256 tokens [1]; this repository gives it 512 with nothing masked, as for dev, so what is learned of long captions is new
  to it.
- **FLUX.1-dev**: only the guidance is distilled, into an embedding that gets the guidance scale. `bypass_guidance_embedding = true` leaves it out, and
  the previews then default to `cfg = 3.5`. The model has never run without it, so expect worse pictures first. In ComfyUI put
  `FluxDisableGuidance` on the prompt. flux-dev-de-distill did it with another loss: the student with real CFG had to match dev at every guidance
  scale from 1 to 4, on 150,000 pictures, 6,000 steps at batch size 32, about 12 hours [4]. This repository does not have that loss;
  `[teacher]` matches at one fixed scale and without CFG.
- **FLUX.2-dev**: guidance-distilled too, with no key to leave the embedding out. It trains at guidance 1. Preview with `guidance = 1` and
  `cfg` above 1.
- **SDXL** (Turbo, Lightning and others): LoRA or full; `type = 'lokr'` is refused.
- **HunyuanVideo**: adapters only (a full fine-tune cannot be saved). `guidance` in `[model]` is 1 by default for training.
  **HunyuanVideo 1.5**: its guidance-distilled version is refused; use the undistilled one.
- **MiniMax-H3-Image**: by default only the six noise levels of its steps are trained. `timestep_sample_method = 'uniform'` with `shift = 3`
  trains all of them, each through the head of its step; the undistill LoRA [5] was made with such a continuous distribution. See [supported_models.md](supported_models.md#minimax-h3-image).
- **Ideogram 4.6**: by default the noise levels follow its 12-step schedule; set `timestep_sample_method = 'logit_normal'` or `'uniform'` with
  `shift = 3`.
- **Every other model**: the same configs with its own `[model]` table.

## Sources

1. LibreFLUX, model card with a report on de-distilling FLUX.1-schnell: https://huggingface.co/jimmycarter/LibreFLUX
2. OpenFLUX.1, FLUX.1-schnell "that has had the distillation trained out of it"; its card advises a CFG of 3.5: https://huggingface.co/ostris/OpenFLUX.1
3. Z-Image-Turbo training adapter, with how and why it was made: https://huggingface.co/ostris/zimage_turbo_training_adapter. The same author's
   Z-Image-De-Turbo, a whole model fine-tuned on Z-Image-Turbo's pictures, for CFG 2 to 3 and 20 to 30 steps: https://huggingface.co/ostris/Z-Image-De-Turbo
4. flux-dev-de-distill, after Algorithm 1 of [On Distillation of Guided Diffusion Models](https://arxiv.org/abs/2210.03142): https://huggingface.co/nyanko7/flux-dev-de-distill
5. MiniMax-H3-Image undistill LoRA: https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Undistill-Lora
6. Z-Image, "a full-capacity, undistilled transformer", CFG 3 to 5 and 28 to 50 steps: https://huggingface.co/Tongyi-MAI/Z-Image
7. FLUX.2 klein 4B Base, "trained without step or guidance distillation": https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
