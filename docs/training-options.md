# Training options: step guard, weight decay target, LoRA+, cosine floor, distillation, checkpointing, ZeRO

Opt-in settings of the config. Most were ported from KohakuMossTrainer; where each of those came from, and what was decided along
the way, is in [the port plan](note/kohakumoss-port-plan-and-recommended-configs.md). All are off unless the config turns them on, so
a config that does not mention them trains exactly as before.

| Setting | Where | Models | Training types |
| --- | --- | --- | --- |
| [`skip_nonfinite_steps`](#skipping-steps-with-a-non-finite-gradient) | top level | all | full fine-tune, LoRA, OPLoRA, LoKr, DoRA |
| [`weight_decay_target`, `weight_decay_to_one`](#weight-decay-toward-the-starting-weights) | top level | all | full fine-tune |
| [`lora_plus_ratio`](#lora) | `[adapter]` | all | LoRA, OPLoRA, DoRA (not LoKr) |
| [`lr_scheduler_min_ratio`](#cosine-and-linear-floor) | top level | all | all |
| [`[teacher]`](#distillation-toward-the-starting-model-moss-image) | top level table | MOSS-Image | LoRA, LoKr, OPLoRA, full fine-tune |
| [`[teacher]`](#distillation-toward-a-teacher-every-other-model) | top level table | every other model | LoRA, LoKr, DoRA, OPLoRA, full fine-tune |
| [`activation_checkpointing_fraction`](#checkpointing-only-a-part-of-the-layers) | top level | all (not `[turbo]` of Iris-3B) | all |
| [`[zero]`](#zero-2-and-zero-3) | top level table | all (the standard training path) | full fine-tune, LoRA, OPLoRA, LoKr, DoRA |

Each setting is written to run the same on one GPU, several GPUs and several nodes, and the CPU tests
cover the single-process and the data-parallel cases with a real DeepSpeed engine. None of it has been run
on a GPU, with a real MOSS-Image model, with pipeline stages or across nodes yet; the notes under each
setting say what it needs from a multi-process run, and `tools/test_nonfinite_guard_gpu.py` and
`tools/test_distillation_gpu.py` are the checks to run on a GPU machine.

## Skipping steps with a non-finite gradient

```toml
skip_nonfinite_steps = true   # default false; true in a [turbo] run
nonfinite_patience = 8        # stop after this many skipped steps in a row; 0 never stops
```

One batch whose gradient holds a NaN or inf, applied as it is, puts NaN into the weights (a full
fine-tune) or the adapter and the optimizer's moments (a LoRA), and the run is over with no sign until the
loss turns NaN. With the guard on, that step is dropped instead: the weights, the optimizer state and the
learning-rate schedule stay as they were, the step is counted (`train/nonfinite_skipped`) and the run goes on
with the next batch.

- The check is on the gradient norm the engine step already computes. The norm is summed over the pipeline
  stages and averaged over the data-parallel ranks, so every rank holds the same number and takes the same
  branch: nothing extra to agree on, on one node or many. With `gradient_clipping > 0` the norm is the one
  clipping uses (computed once); with clipping off it is computed once for the guard.
- A skipped step uses DeepSpeed's own protocol for an overflowed step, so the schedule does not advance and
  the engine counts it in `skipped_steps`. EMA, outlier decay and the weight-decay target do not run on it, and
  its loss is left out of the epoch average.
- After `nonfinite_patience` skipped steps in a row the run stops with an error naming `--nan_check`:
  skipping cannot cure something that produces NaN every step.
- It does not catch a non-finite loss with a finite gradient, or weights that were already non-finite.
- Refused with `gradient_release` (the gradients are freed during backward; GenericOptim has its own
  per-parameter `skip_invalid_grads`).

## Weight decay toward the starting weights

```toml
weight_decay_target = 'start'                      # default 'zero'
weight_decay_to_one = '^layers\.41\.(q_norm|k_norm)\.weight$'   # default '' (none)
```

AdamW's decay pulls every weight toward 0 a little each step: `p -= lr * wd * p`. For a pretrained model, 0
is not where the weights belong; decay steadily erodes what was learned. With `weight_decay_target = 'start'`
the pull is toward the weights the run started from instead:

    p -= lr * wd * (p - a)        a = the weights at launch

so weight decay still limits how far training can drift, but now it limits the drift away from the pretrained
model rather than shrinking it. `weight_decay_to_one` names parameters (a regular expression matched against
the parameter name, as saved) that decay toward 1 instead of the start: the norm gains of the last block, in
KohakuMoss's MOSS recipe.

- Full fine-tune only; refused next to an `[adapter]`, `gradient_release` or `blocks_to_swap`. Needs `adamw`, `adamw_optimi`,
  `adamw8bit` or `genericoptim` (whose decay is exactly `lr * wd * p`, Muon groups included) and
  `weight_decay > 0`. `stableadamw` (its decay is divided by the update's RMS) and `decouple_lr = true` are
  refused for that reason.
- The optimizer's own decay is switched off for the tensors this takes over, so nothing decays twice. A checkpoint
  saved by such a run holds those groups with a decay of 0 and remembers the decay they had; resuming it
  with the feature turned off puts that decay back. Which
  tensors: the ones `train.py` already gives weight decay (two or more dimensions), plus the ones
  `weight_decay_to_one` matches (which must be exempt from the optimizer's decay, i.e. 1D).
- The anchors `a` are a copy of the launch weights, in their own dtype, on each GPU: 2 bytes per bf16
  parameter. They are taken before a resume loads a checkpoint, so they are the weights of the model file
  the config names.
- The update is far below one bf16 step, so bf16 weights are updated in fp32 and rounded back at random
  (unbiased), from a generator seeded by the step alone: data-parallel replicas and nodes draw the same
  numbers and stay identical. No collective runs during training; the only one is a single `all_reduce`
  at startup that counts the tensors taken over on every stage.
- The run stops at startup when nothing at all is taken over, and when `weight_decay_to_one` is set but
  matches no trained parameter on any stage (a mistyped regular expression). An `lr * wd` above 1
  (the pull would pass its target) is refused at startup, on every rank at once, from the highest learning
  rate the schedule reaches.

## LoRA+

```toml
[adapter]
type = 'lora'
rank = 32
lora_plus_ratio = 16     # default 1.0 (plain LoRA); the paper uses 2 to 16
```

In `W + B @ A`, A starts random and B at zero. Hayou et al. (2024) show that one learning rate for both leaves
B under-trained on wide layers and that B should learn faster by a fixed ratio. Every `lora_B` tensor gets
`ratio` times the learning rate its group has; everything else is unchanged. The schedule, warmup, weight
decay split and OPLoRA projection act per group as before, so B follows the same curve at `ratio` times the
height with a constant, linear or `lr_scheduler_min_ratio` schedule. A plain `cosine` ends at an absolute
`1e-6` for every group, so A and B both end there and the ratio fades towards the end; set
`lr_scheduler_min_ratio` to keep it all the way. The groups it adds are named `<name>+B` when the model
names its groups.

Refused: LoKr (no A/B pair), Prodigy, Automagic and GenericOptim `automagic` (they adapt their own rates and would ignore the ratio), an `[optimizer]` without `lr`, `gradient_release`, `force_constant_lr` (it sets every group to one rate and
would undo the ratio). A resumed run keeps the learning rates its optimizer saved, and turning LoRA+ on or off
for an existing checkpoint changes the number of optimizer groups, which PyTorch refuses: use
`--reset_optimizer`. `train/lr` logs the first group (the A side).

## Cosine and linear floor

```toml
lr_scheduler = 'cosine'          # or 'linear'
lr_scheduler_min_ratio = 0.1     # end at 10% of each group's own lr
```

Without it the cosine ends at an absolute `1e-6` and the linear schedule at 0. With a ratio in `[0, 1)` both
end at that fraction of each parameter group's own learning rate, so groups with different rates keep their
ratios (KohakuMoss: `SCHEDULE min_value = 0.1`). With a warmup, the decay spans the steps after it, so it reaches
the floor on the last step of the run (without this key, a warmup shifts the cosine and the run ends before
the schedule does, as it always has). Only `cosine` and `linear` take it; any other scheduler
refuses the key.

## Distillation toward the starting model (MOSS-Image)

```toml
[teacher]
loss_weight = 0.5      # 0 or absent: off
shape = 'constant'     # 'sigmoid' weights high noise more (t_mid, width)
decay = 'none'         # 'linear' or 'cosine' fall to 0 over decay_steps
decay_steps = 0
references = false     # true: also on batches with reference images (see below)
```

    loss = L(v, target) + lambda(sigma, step) * L(v, v_teacher)

`v` is the model's velocity, `v_teacher` the velocity the *starting* model predicts for the same noisy
latent, noise level and text embedding, and `L` the loss the run already uses (MSE, or `huber_delta` /
`smooth_l1_beta`). `lambda = loss_weight * shape(sigma) * decay(step)`, the schedule helpers of the anima
refiner's teacher guidance. The second term keeps what the model predicts close to what it predicted
before fine-tuning, which limits how far a small dataset can drag it. The step log adds `train/flow_loss`
(toward the data), `train/teacher_loss` (toward the teacher), `train/distill_loss` (that times lambda) and
`train/distill_lambda`; `train/loss` is `flow_loss + distill_loss`.

- The teacher is the model the run starts from (or another transformer, see `path`). With one pipeline stage:
  LoRA/LoKr/OPLoRA use the same blocks with the adapter switched off, nothing to copy, one extra forward per
  micro-batch; a full fine-tune keeps a frozen copy of the model as loaded on the GPU. With `pipeline_stages > 1`
  (adapter or full fine-tune) the teacher is a frozen copy split over the stages as a second, forward-only
  pipeline, exactly as for the other models below: every GPU holds 1/stages of it, and the velocity reaches the
  loss through the label instead of travelling with the activations. A resumed full fine-tune distills toward the
  model file's weights, not toward the checkpoint it resumed.
- With one stage the teacher forward runs in `TextEncoderLayer`, which is never activation-checkpointed, so it is
  not recomputed in backward; it sees the same embeddings the student does (cached or encoded on the fly) and
  its velocity travels with the activations to the loss. Training batches only.
- Batches with reference images (`control_path`) have no teacher term by default: the released MOSS-Image cannot follow
  references, and its velocity would teach the student to ignore them. `references = true` turns the term on for them
  too, for a teacher that was itself trained with references: the student continues from such a model, `path` names one,
  or `merge_adapters` merges a reference LoRA. The teacher then sees the same references and the same text embedding as
  the student. It costs a second forward over the references, which are most of the tokens of such a batch.
- Refused: `compile = true`, `blocks_to_swap`, an `[adapter]` with
  `init_from_existing` (the teacher would be the base model, not the model the run starts from), unknown keys.
  `decay = 'none'` is warned about: the term never fades, so the model is held near its start for the whole
  run, which is the point of a regulariser but caps how far the fine-tune can move.
- Not part of KohakuMoss's default recipes, and no measured image-quality benefit was found; judge it from
  your own samples.

MOSS-Image also takes `path` (see below): the teacher can be another transformer instead of the starting model. With a
`path` the teacher is always a full copy of that transformer (also under an `[adapter]`), and any number of
pipeline stages works; the `init_from_existing` and adapter-with-stages refusals above apply only without it.

## Distillation toward a teacher (every other model)

```toml
[teacher]
loss_weight = 0.5      # 0 or absent: off
decay = 'cosine'       # 'none' (default), 'linear' or 'cosine'
decay_steps = 20000    # optimizer steps over which lambda falls to 0
path = '/models/other_checkpoint'   # optional: another checkpoint of the same model
```

    loss = L(student, target) + lambda(step) * L(student, teacher)

`L` is the model's own loss function, so its masking, `huber_delta` / `smooth_l1_beta` and weights apply to the
second term as they do to the first, and `lambda = loss_weight * decay(step)`. The step log has the parts: `train/flow_loss`,
`train/teacher_loss` (without lambda), `train/distill_loss` (with it) and `train/distill_lambda`. This is for every model but
MOSS-Image (which has its own table above) and works with LoRA, LoKr, DoRA, OPLoRA and full fine-tuning,
with one GPU, several, several nodes and any `pipeline_stages`. In a run with `[turbo]` the table means something else: which model is
distilled, with `path` and `merge_adapters` as its only keys ([turbo.md](turbo.md#another-model-as-the-teacher)).

- Without `path` the teacher is the model the run starts from, as loaded (before an adapter, `[fp8_training]`
  or any training touches it). With `path` it is another checkpoint of the *same architecture*, read the way
  `[model]` reads its own weights: the same key (`transformer_path`, `diffusion_model`, `diffusers_path` for
  SD3 / OmniGen2 / HiDream, `single_file_path` for LTX-Video, `checkpoint_path` for SDXL, ...), format and dtype
  handling. Adapters the student's base is merged with (`merge_adapters`, `fuse_adapters`) are not applied to a
  `path` teacher: it is the finished model (nor the student's `context_refiner_path` / `llm_adapter_path` of
  an anima, nor the `pdd_heads` / `diffusion_model_format` of a MiniMax-H3 transformer). The text encoders, the VAE and the latent space are the student's
  (SDXL aside: its text encoders train with the UNet, so its teacher is a whole second pipeline).
- The teacher is a second copy of the model's own layers (no gradients, eval mode). It runs on the same inputs
  as the student (the noisy latents, timesteps and text embeddings the batch carries; `cache_text_embeddings`
  true or false makes no difference: with false the loader encodes the captions before the batch is prepared,
  once, and the student and the teacher both read the result), and its output joins the label of the last stage
  with the targets, so no layer needs to pass anything on.
  - `pipeline_stages = 1`: the teacher sits on the same GPU as the student, one extra forward per micro batch.
  - `pipeline_stages > 1`: the teacher is a second, forward-only DeepSpeed pipeline with the student's number of
    stages (no optimizer, no gradients). Every GPU holds 1/stages of the teacher, not the whole of it on the first
    stage. Each step, before the student's `train_batch`, every rank runs the teacher over the step's micro
    batches; the last stage then has the teacher's output of each micro batch. The teacher forward is therefore
    sequential with the student's step (it fills the same GPUs one after the other) rather than overlapped.
    Host memory while it is built: every rank reads and copies the whole teacher on the CPU, so with the default
    `parameters` or `uniform` partition they do it one at a time on a node and each frees the stages it does not
    run at once (peak: the node's ranks x the student, plus one teacher). With a `manual` `partition_split` the
    split is only known once the student's layers exist, so each rank frees the stages it does not run later, after
    the engine's partition is known (the build itself is still one rank at a time).
    The teacher is balanced by its own layers' parameter counts, not by the student's weights (`uniform` and a `manual` `partition_split` are the
    student's own; `memory` balances it by the bytes of its layers). Each rank builds the teacher's layers on the CPU first, then frees the other stages' weights:
    the CPU RAM peaks by about the size of the weights in `dtype` on every rank while loading. Neither the speed
    nor the VRAM has been measured on a GPU.
  Once `decay` has brought lambda to 0 (step `decay_steps`) the teacher no longer runs: the loss ignores it from
  there on, and the label carries zeros; the teacher's weights are freed from the GPU at that point, on every path (the generic
  teacher, MOSS-Image's and anima_refiner's stock Anima, with one stage or several); a layer or module it shares
  with the student (an adapter run's blocks, a DiT the stock teacher shares) is kept, and the forward does not run.
  A run resumed from a checkpoint whose next step is already at or past `decay_steps` does not load the teacher at
  all (it is switched off before anything is built). The teacher runs in bf16, also next to the student's
  `[fp8_training]`, unless that table sets `teacher = true` (the Linear layers inside the teacher's blocks run fp8,
  forward only; its attention stays bf16; the stock-Anima teacher is never converted). MOSS-Image with `cache_text_embeddings = false` encodes each caption once per
  step, before the batch reaches either. Under `[fp8_training]` the teacher runs in bf16 (without `teacher = true`), and MOSS-Image's full
  fine-tune teacher (without `path`) is copied from the model before fp8 touches it.
- Evaluation batches (`[eval_datasets]`) report the plain loss, without the distillation term. The step log has
  the combined `train/loss`.
- `[teacher] path` and an anima_refiner: a table that names `transformer_path` or `llm_path` is the older
  form, a stock Anima mixed into the target (`docs/anima_refiner/teacher-guided-training.md`). One that names
  neither is this teacher, toward the refiner's own starting weights; a freshly initialised refiner cannot be
  its own teacher (random weights), and `path` cannot be combined with the Anima keys.
- The teacher sees the control / reference images of a batch as the student does. `references` is a key of MOSS-Image's
  table (its released model cannot follow them) and is ignored here with a warning.
- Refused, naming the key: `shape`, `t_mid` and `width` (a loss weight that follows the noise level needs the
  noise level of each sample, which only MOSS-Image hands to its loss), unknown keys, `blocks_to_swap`, an
  `[adapter]` with `init_from_existing` unless `path` is set, `decay` other than `none` without `decay_steps`, `decay_steps` with `decay = 'none'`,
  and Iris with `repa_weight > 0`. `decay = 'none'` is warned about: the term then never fades.
- `merge_adapters` of `[teacher]` (every model, see [Merging adapters, with a weight](#merging-adapters-with-a-weight)):
  LoRAs merged into the teacher, each with its own weight. With `path` they go on that checkpoint (the adapters of
  `[model]` are still left out); without `path` the teacher is the starting model, already holding `[model]`'s
  adapters, with these on top. An adapter whose file has the same SHA-256 as one of `[model] merge_adapters` is
  warned about and merged anyway (a second time). Works with LoRA, LoKr, OPLoRA, DoRA and
  full fine-tuning, any `pipeline_stages`, any number of GPUs or nodes, all read the same table.
- Wan with `cache_text_embeddings = false`: the umt5 encoder now always encodes in eval mode. DeepSpeed's `train()`
  had left its dropout on, so the student trained on dropout-noised embeddings (and a teacher sharing the encoder
  would have drawn other masks). This changes Wan runs with on-the-fly text whether or not `[teacher]` is on.
- Not run on a GPU or with real weights yet. Not measured: the speed cost of the extra forward, the memory, whether
  distillation helps image quality on your data. Judge it from your samples.

## Merging adapters, with a weight

```toml
[model]
merge_adapters = [
    '/data/loras/style',                                            # a plain path: weight 1
    {path = '/data/loras/character.safetensors', weight = 0.6},     # the LoRA scale
]
```

Adapters are merged into the weights before the run starts, in the order written, and a weight multiplies what the
adapter adds to every layer (0 adds nothing, 2 doubles it, a negative weight takes it away). Two entries with the
same path add up. A plain path keeps meaning weight 1, so existing configs read the same.

| Models | How `merge_adapters` is read | Takes |
| --- | --- | --- |
| every ComfyUI-based model: MOSS-Image, LTX-2, MiniMax-H3 and P-H3 Image, Ideogram 4 / 4.6, Z-Image, Flux 2, Krea 2, Qwen-Image 2.1, ERNIE-Image, HunyuanVideo 1.5 | merged by ComfyUI's patcher as the model loads (LoRA, LoKr and the other formats ComfyUI reads) | a file, or a saved run folder (its `adapter_model.safetensors`) |
| Iris, Beers | merged with PEFT as the model loads | a diffusion-pipe adapter folder, or its `adapter_model.safetensors`; Beers' dense heads move the same fraction of the way to the trained ones |
| every other model (Flux, Chroma, SDXL, SD3, HiDream, Cosmos, Lumina, Wan, ...) | merged right after the model loads (before `[adapter]` and `[fp8_training]`): PEFT on the transformer, `fuse_lora` for Flux and SDXL (PEFT for a LoKr of Flux) | a diffusion-pipe adapter folder, or its `adapter_model.safetensors` (SDXL and Flux: a kohya or diffusers LoRA file, which may sit in a folder with other LoRAs; a LoKr of Flux needs the `adapter_config.json` beside it) |

- Every adapter type a run trains merges: LoRA, LoKr, DoRA and OPLoRA (saved as a LoRA). A weight scales the change the
  adapter makes to the weights: for LoRA and LoKr that is the adapter's scale, for DoRA, which rescales each weight by a
  trained magnitude, it is `base + weight * (merged - base)` (ComfyUI does the same). Two DoRA merges therefore do not
  add up the way two LoRA merges do. Flux and SDXL (diffusers `fuse_lora`) refuse a DoRA one,
  as diffusers drops its magnitude vector; SDXL has no LoKr.
- SD3 and AuraFlow adapters saved before 2026-12-31 have no `adapter_config.json`, which merging needs: train on or save them once more
  with `init_from_existing`, or copy the file from a new run with the same `[adapter]` table.
- A float8 `transformer_dtype` merges too: each float8 layer is merged at 32 bit and rounded back to float8 (the same
  rounding as casting a checkpoint merged beforehand); for DoRA and for Flux and SDXL the whole denoiser is held at 32
  bit while it merges, so the host needs that memory for a moment. A quantized denoiser (int8, 4-bit) is refused.
- Merging leaves every weight as trainable as it was, so a full fine-tune starts from the merged weights.
- anima_refiner's adapter folders carry a dense `context_refiner/` next to the LoRA: it moves the same fraction of the
  way to the trained refiner, and a refiner-only run keeps its stock teacher (the merged DiT is not shared with it).
- `[adapter] fuse_adapters` (Flux, Chroma) keeps working, with its own `weight`; Chroma used to ignore that weight and
  now applies it.
- `[teacher] merge_adapters` takes the same entries, see the teacher sections above. It needs the files to exist when the
  config is read, and is checked before the dataset is cached.
- Everything is read the same on one GPU, several GPUs and several nodes: every rank merges its own copy.

## Checkpointing only a part of the layers

`activation_checkpointing = true` recomputes every block in the backward pass, which keeps little in VRAM and costs about one more
forward. A GPU with VRAM to spare can leave a part of the blocks out:

```toml
activation_checkpointing = true
activation_checkpointing_fraction = 0.5   # half of the blocks are recomputed, the other half keep their activations
```

The default is 1.0, every layer, as before. **Nothing gets faster until you set the key.** 0 is the same as
`activation_checkpointing = false`. The weights a run ends with do not depend on it, up to rounding, so it can be changed on a resume. It
works with each kind of checkpoint (`true`, `reentrant_activation_checkpointing`, `'unsloth'`), with `blocks_to_swap`, `pipeline_stages`,
`[zero]`, `[fp8_training]`, `[teacher]`, `[rl]` and `[turbo]`. The last layers of each pipeline stage are the ones left out: they are the
first the backward pass is done with, so their memory is free again before anything is recomputed. Each stage prints one line with how many
it leaves out. For SDXL it is a fraction of the layers, not of the memory: those of a UNet differ in size.
`python tools/check_partial_checkpointing.py` checks the gradients on your GPU with a small network; it needs no weights.
`python tools/check_training_speed.py --only gradients real` does it with the layers of every model, and measures at the real size of each
what every 0.1 less saves and costs, and the lowest value that fits your GPU. `--models wan flux` picks some of them, `--only inputs`
times `prepare_inputs_on` and `dataloader_pin_memory`, and `--data-dir NEW_FOLDER` also times reading cached rows and pictures from the volume that folder is on. Without options it runs all parts but that one, in about 15
minutes (an estimate from one run of 13 minutes in which some models found no memory); send the `.txt` it writes when you ask for help with speed.

An example, measured with one model (MOSS-Image) on one GPU (40 GB). Other models and GPUs give other numbers, which the check above measures:

| | 1.0 (all recomputed) | 0.5 | 0 (none) |
| --- | --- | --- | --- |
| 256 px, batch 4 | 559 ms, 20.1 GiB | 493 ms, 26.8 GiB | 431 ms, 33.8 GiB |
| 512 px, batch 2 | 773 ms, 20.2 GiB | 684 ms, 29.1 GiB | out of memory |
| 1024 px, batch 1 | 1381 ms, 21.0 GiB | 1215 ms, 36.8 GiB | out of memory |

**How to pick it.** Time and memory both go in a straight line. Note the highest VRAM use of a normal run (`nvidia-smi`), set 0.9, run a few
steps **of your largest size bucket**, and see how much the peak rose: every further 0.1 costs as much again. Keep 1 to 2 GB free. All
buckets share the one fraction, so the largest decides; evaluation and previews do not store activations. With `pipeline_stages > 1` a stage
holds the activations of as many micro batches as are in it at once, so count the rise that you see, not one batch.

What a layer that is not checkpointed keeps besides its activations:

- a bfloat16 copy of each of its weights, when they are float8 (`[model] transformer_dtype = 'float8'`) or float32 under the bfloat16
  autocast (a full fine-tune in float32);
- its quantized weights with `[fp8_training]`;
- with `[zero] stage = 3`, a gathered weight that the model uses through a view (`x @ weight.T`); `nn.Linear` does not.

Two more things to know:

- `partition_method = 'memory'` counts weights, gradients and optimizer states, not activations. If the first stage runs out of memory, give
  it less with `partition_extra_first_stage_gb`.
- With `[optimizer] gradient_release`, `pipeline_stages > 1` and `gradient_accumulation_steps > 1` this key and
  `activation_checkpointing = false` are ignored with a warning, and every checkpointable layer is checkpointed: weights are stepped while
  other micro batches are in the pipeline, and a layer that is not checkpointed still needs the ones its forward used. The first and the
  last layer of a model, which no key checkpoints, keep a copy of the weights they train for each micro batch in the pipeline. One micro
  batch per step needs neither.

## Writing a model's layers for `pipeline_stages > 1`

DeepSpeed's pipeline engine runs backward on every floating tensor a stage sends on, and the last stage asserts that
every floating tensor it received got a gradient. Two rules follow for the tuples that `to_layers()` passes
between layers (a stage can start at any layer):

- A floating tensor a layer builds (a rope table, a float mask, zeros) and returns without a graph must be marked
  `requires_grad_(True)` where it is made, or travel as a bool or integer tensor and be converted inside the block.
  Complex tensors (some rope tables) are not floating for this purpose and need nothing.
- A floating tensor that a stage receives but none of its layers reads through a differentiable op (an entry a
  layer drops from the tuple, audio entries of a video model with audio off) needs nothing from the model:
  `ManualPipelineModule.forward` (utils/pipeline.py) ties every received floating tensor that requires grad to the
  stage's output with `models.base.tie_unused`, a term that is an exact 0 (no value changes, a NaN in the tied tensor
  stays out) and gives the tensor a zero gradient. It adds no communication, so it holds for any number of stages on
  one node or several.

With a reentrant checkpoint (`reentrant_activation_checkpointing = true`, or `activation_checkpointing = 'unsloth'`),
`ManualPipelineModule.forward` also marks the first stage's floating inputs as requiring grad: such a checkpoint gives
its outputs a graph only when an input requires grad. DeepSpeed 0.19.9 marks them too, but the engine of `[zero]` is not its
pipeline engine and does not. A model's first layer has to mark its floating inputs or outputs itself as well, checkpoint or not:
`blocks_to_swap` brings a block back in the backward hook of the one after it, and a block that trains nothing (left out by
`exclude_modules`) has a backward only when its inputs require grad.

The backward runs once per micro batch, from all of a stage's floating outputs together. DeepSpeed 0.19.9 runs it once per
output on every stage but the last, which recomputes a checkpointed block for each output that leads to it (3 to 19 runs of a
block instead of 2, by the model and the kind of checkpoint) and makes `[optimizer] gradient_release` step a weight on each part
of its gradient. `utils/patches.py` (`single_backward_pass`) replaces that loop, and prints a warning instead when an installed
DeepSpeed does it in a way it does not know. `test/test_stage_backward.py` checks it.

`test/test_pipeline_stage_grads.py` pins the first rule for the models that needed it and the tie itself;
`test/test_pipeline_engine.py` runs the second in real DeepSpeed process groups (a dropped tensor, a tensor the last stage
ignores).


## ZeRO-2 and ZeRO-3

DeepSpeed's ZeRO shards the training state across the data-parallel GPUs: stage 2 shards the gradients and the
optimizer state (every GPU still holds all the weights), stage 3 the weights too (each layer is gathered just
before it runs and released after). It is for models too big for one GPU that you would rather not cut into pipeline
stages, and for runs where the optimizer state is what does not fit (a full fine-tune with AdamW keeps 8 bytes of
state per parameter next to the weights and the gradients).

```toml
pipeline_stages = 1          # ZeRO and pipeline parallelism exclude each other: every GPU is a data-parallel rank

[zero]
stage = 3                    # 2 or 3
# overlap_comm = false                 # reduce the gradients while the backward pass runs (default: false for stage 2, true for stage 3)
# reduce_bucket_size_mb = 200          # MB of gradients (in the communication dtype) moved by one reduction
# allgather_bucket_size_mb = 200
# prefetch_bucket_size_mb = 100        # stage 3: parameters fetched ahead of the layer that needs them
# param_persistence_threshold = 10000  # stage 3: parameters with fewer elements stay whole on every GPU
# max_live_parameters_mb = 2048        # stage 3: MB of whole parameters one GPU may hold at once (unset: DeepSpeed's 1e9 elements)
# max_reuse_distance_mb = 2048         # stage 3: a used parameter is kept for its next use only within this many MB of fetches
```

Launch it as always, `deepspeed --num_gpus N train.py --deepspeed --config ...` (or `--hostfile` across nodes). It
works for every model that trains through `train.py`, with a LoRA, LoKr, DoRA or any other adapter and with a full
fine-tune, with `[fp8_training]`, activation checkpointing, FlashAttention, EMA, evaluation, `[teacher]`
distillation, cached or on-the-fly text and latents, and on one GPU, several GPUs and several nodes. The gradients
are reduced in the dtype of the trained weights (the adapter's, or the model's for a full fine-tune), and the
optimizer steps float32 master copies of them, so a bfloat16 full fine-tune accumulates its updates more precisely
than the same run without ZeRO.

`overlap_comm = true` with stage 2 sends a full bucket of gradients on a CUDA stream of its own while the backward pass goes on,
instead of making the pass wait for it. The weights are the same. It takes a second buffer of `reduce_bucket_size_mb` on each GPU,
and gains nothing with one GPU or with a LoRA whose gradients fit in one bucket. DeepSpeed switches the option off for a pipeline
module, which every model here is, so until 2026-12-25 the default `true` did nothing in stage 2; now the default is `false`,
what ran before, and `true` takes effect. `tools/zero_smoke_test.py --overlap` compares the two on your GPUs.

`tools/zero_smoke_test.py` checks that it works on your machine in a few minutes, with random weights and no dataset:
it trains the same small model without ZeRO and with stage 2 and 3, compares the losses and weights, resumes from a
checkpoint, and prints the peak GPU memory of each. `deepspeed --num_gpus 2 tools/zero_smoke_test.py` (add `--full`
for a full fine-tune, `--width` / `--layers` for a bigger model, `--hostfile hostfile --scratch <shared dir>` across
nodes).

What it needs, and what it does with what cannot work:

| | |
| --- | --- |
| `pipeline_stages` | ignored with a warning (1 is used): every GPU is a data-parallel rank. |
| `[optimizer] type` | `adamw`, `adamw_optimi`, `sgd`, `adamw8bit`, `adamw8bitkahan` or `Lion` (any spelling of the name): ZeRO hands the optimizer slices of the flattened gradients, so a step that needs a parameter's shape or norm (Muon / `genericoptim`, `automagic`, `stableadamw`, Adafactor-like statistics, Prodigy) is refused with the list. The options of the accepted ones that act on a whole tensor (`percentile_clipping`, `max_unorm`, `use_gc`, `adanorm`, `stabilize`) are ignored with a warning. `gradient_release` is ignored with a warning (ZeRO steps after the reduction). |
| `blocks_to_swap` | ignored with a warning (ZeRO shards the weights across the GPUs instead). |
| `log_update_norm`, `[outlier_decay]`, `weight_decay_target` / `weight_decay_to_one`, `[adapter] oplora` | ignored with a warning: they read or edit the weights, which ZeRO keeps as shards of a float32 copy. |
| `skip_nonfinite_steps` | ignored with a warning: ZeRO leaves out a step whose gradient has a NaN or inf in it by itself. `nonfinite_patience` (8) of them in a row stop the run, as without ZeRO. The loss of such a step is not in the logged averages. |
| `--nan_check` | ignored with a warning. |
| `[fp8_training]` | kept: the fp8 GEMMs and attention quantize from the weights in place at each call, in both stages. Stage 3 ignores `weights = 'direct'` and `cache_frozen_weights` with a warning (the weights are gathered layer by layer). |
| `[teacher]` | works. Every GPU holds the whole frozen teacher (it is not sharded). With stage 3 a teacher that shares parameters with the student (a text encoder both run) is refused with the reason; use stage 2. |
| EMA | works. Stage 2 keeps it as before (on data-parallel rank 0). Stage 3 gathers each trained parameter, one at a time, to update it (a synchronous all-gather of the trained weights per update): raise `ema_update_every` to make it rarer. With stage 3 `ema_device = "gpu"` is ignored with a warning (the whole average would sit on one GPU); it lives on the CPU. |
| float8 base weights (`transformer_dtype` float8) | stage 2 works (the base is not sharded). Stage 3 is refused: there is no all-gather of float8 weights to rely on. Use stage 2, or keep the base in bfloat16. |
| trained parameters of different dtypes (a bfloat16 weight and a float32 bias, say) | stage 2 trains each dtype as its own group and reduces the gradients in float32. Stage 3 is refused (it packs the shards of all the trained parameters into one buffer): use stage 2, or give the model one dtype (`[model] dtype`, or `[adapter] dtype`). |

Saves. The model and adapter exports (`epochN/`, `stepN/`, `ema/`) are the same files whatever the mode: stage 3
gathers each weight on the way out, one at a time. The training checkpoint (what `--resume_from_checkpoint` reads)
is DeepSpeed's own ZeRO checkpoint (stage 2: `mp_rank_00_model_states.pt`; stage 3: one `zero_pp_rank_<n>_mp_rank_00_model_states.pt`
per GPU; both with one `zero_pp_rank_<n>_mp_rank_00_optim_states.pt` per GPU, and `zero_param_groups.json`, the parameters
of each optimizer group), so a checkpoint can only be resumed in the same mode: a ZeRO checkpoint with the same `[zero]`
stage and the same number of GPUs (the optimizer state is sharded by GPU; with stage 2, `--reset_optimizer` loads the
weights alone, so the run can continue on another count with a fresh optimizer; the step counter carries on). Not one
saved without `[zero]`, nor by the other stage, and the other way round. The optimizer groups must hold the same
parameters as when it was saved (stage 3 restores its weights by group even with `--reset_optimizer`): a changed
per-component learning rate or `lora_plus_ratio` is refused with the first group that differs. A resume is checked
before the datasets are cached and the model loads, and says why it cannot. To change mode, train from the exported
model (`transformer_path`, or `[adapter] init_from_existing`).

Tested on the CPU with real gloo process groups (2 ranks, both stages): the weights after a few steps equal one
process trained on the mean gradient, with a frozen bfloat16 base and a float32 adapter, with a bfloat16 full
fine-tune, with peft DoRA layers, with gradient accumulation, gradient clipping and the logged gradient norm, with
activation checkpointing (reentrant and not), the EMA, the real saver's export, evaluation, and a resume from a
checkpoint, with every stage 3 weight sharded. `tools/zero_smoke_test.py` has run on 8 GPUs of one node, a full fine-tune of its plain
stack of layers: the training peak was 49% (stage 2) and 37% (stage 3) of that without ZeRO, the losses the same to 0.005, and a
resumed run went on as the one that did not stop. Not yet measured with a real model or on several nodes.
