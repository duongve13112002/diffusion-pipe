"""FP8 training with NVIDIA Transformer Engine (TE): the `[fp8_training]` table.

    [fp8_training]
    recipe = 'block'               # 'block' (1x128 / 128x128 block scales), 'current' (one scale per tensor) or
                                   # 'mxfp8' (1x32 block scales, Blackwell data-center GPUs)
    weights = 'dequantize'         # or 'direct': base weights stored as e4m3 go into the fp8 GEMM as they are
    exclude = ['adaLN', 'proj_out']  # regexes on module names that stay in bf16
    cache_frozen_weights = false   # keep the fp8 copy of frozen base weights between steps (adapters only)
    attention = false              # fp8 attention through TE's cuDNN kernels: true, 'auto' or false
    attention_recipe = 'delayed'   # 'delayed' (scales from an amax history) or 'mxfp8' (1x32 block scales, B200)
    attention_min_tokens = 8192    # with 'auto': calls on shorter sequences run bf16
    attention_amax_history = 16    # steps of amax history behind each attention scale
    outside_blocks = false         # also the Linear layers outside the transformer blocks (calls of 128+ tokens)
    text_encoder = false           # also the Linear layers in the text encoders that run during training
    teacher = false                # also the Linear layers of the [teacher] (distillation), which runs forward only

Linear layers
-------------
Every nn.Linear inside the model's transformer blocks (the classes in `adapter_target_modules`,
or `fp8_target_modules` where a model sets its own) is replaced by Fp8Linear before the adapter is
built. Fp8Linear keeps the layer's weight and bias Parameters, so LoRA, LoKr, DoRA, OPLoRA and
full fine-tuning wrap or train it as before, and checkpoints and saved adapters do not change. Its
forward hands the GEMM to a te.Linear, which quantizes input and weight to fp8, runs the fp8 GEMM
and, in the backward, the dgrad and (for trained weights) wgrad GEMMs in fp8 as well. All three
recipes compute their scales from the tensor being quantized, so a recomputation under activation
checkpointing gives the forward's numbers again.

recipe = 'mxfp8' is TE's MXFP8BlockScaling: every group of 32 consecutive values has its own power
of two scale (E8M0), activations, weights and gradients all in e4m3. It needs a data-center
Blackwell GPU (B200, GB200, B300: compute capability 10.x; TE's check takes every capability from
10.0 up to, not including, 12.0, so Jetson Thor's 11.0 passes it too); TE refuses it on Ada,
Hopper and on the workstation / consumer Blackwell GPUs (12.x: RTX 50 series, RTX PRO 6000), and
check() passes TE's reason on. CUDA and cuBLASLt 12.8 are the first with MXFP8 GEMMs.

TE runs a GEMM in fp8 only when every dimension it reduces over is a multiple of 16: in_features
(forward), out_features (input gradient) and the tokens, all dimensions but the last (weight
gradient). A smaller multiple passes the forward and fails in the backward (block scaling:
"Leading dimension requirement on NVTE_BLOCK_SCALING GEMM. Caller must pad."). MXFP8 wants
multiples of 32 (its block size) for the same three dimensions, except for the layers 'direct'
keeps on the 'current' recipe, which need 16. Layers whose weight does not fit stay bf16 for good. A call whose token count is not a multiple of 16 (32 with mxfp8) (packed text
of any caption length, as in MiniMax H3) gets zero rows up to the next multiple, which add nothing
to the weight gradient, and its extra output rows are cut; such calls are counted.

`weights` decides what happens to base weights stored in fp8 or another quantized format:
'dequantize' (the default) turns them into the model dtype at load, so they take the same path as
bf16 weights. 'direct' keeps an e4m3 weight with one scale per tensor (ComfyUI `float8_e4m3fn`
checkpoints, or `transformer_dtype = 'float8'`, scale 1) as it is and gives it to the fp8 GEMM
without quantizing it again; those layers use the 'current' recipe whatever `recipe` says (TE
pairs a per-tensor fp8 weight with per-tensor scaling only, so recipe = 'mxfp8' leaves them on
'current' as well). Other formats (mxfp8, nvfp4, int8, w4a4, e5m2) are dequantized in either mode,
for the layers that run fp8; a layer whose size does not fit the recipe stays bf16 with its stored
weight as it is (with 'mxfp8' that is every layer that is a multiple of 16 but not of 32).

Attention
---------
`attention = true` sends attention calls (PyTorch SDPA, and the FlashAttention entry points of the
models that call flash-attn themselves) to TE's DotProductAttention with fp8 inputs. On Hopper
(H100 / H200) TE trains fp8 attention only with the DelayedScaling recipe: each call site keeps a
history of the largest values (amax) it saw and takes its scales from that history, so the scales
are state. Two things keep that state from breaking training:

* Scales change only between optimizer steps. TE normally updates them every time a call ends;
  here the whole step runs inside one outer TE context, so every forward of the step and its
  recomputation under activation checkpointing (PyTorch's, DeepSpeed's or unsloth's) use the same
  scales. step_scope() does that and updates the scales once, when the step is done.
* A call site's first step runs bf16 and measures what fp8 needs: the amax of q, k, v and the
  output in the forward, and through gradient hooks the amax of the output gradient and of the q,
  k, v gradients, plus a bound on the softmax gradient. Its first fp8 step then starts from those
  scales instead of TE's initial 1, at which the softmax probabilities and the small gradients of
  a diffusion loss would mostly round to zero.

attention_recipe = 'mxfp8' runs attention with TE's MXFP8BlockScaling instead (cuDNN, data-center
Blackwell with cuDNN 9.21 or newer): q, k, v and the output gradient in MXFP8, every group of 32
values with its own scale computed from the tensor, so there is no state to calibrate: a site runs
fp8 from its first call, and a recomputation gives the forward's numbers again. TE's kernel wants
sequence lengths that are multiples of 128 and no packed inputs: calls of another length, with a
padding mask or packed run padded to the next multiple under a query and a key padding mask, once a
small call of that kind agreed with PyTorch's attention here (_mxfp8_padding_problem). Other head
sizes than multiples of 32, causal calls that would need padding, and packed calls that padding
would make much larger run as without fp8, counted with the reason. Nothing of the delayed
machinery below applies to it.

Call sites are told apart by the transformer block they run in (a forward hook on each block)
and their order within it, so each layer has its own scales and a recomputation finds the same
site. Calls outside the blocks, with an arbitrary mask or bias, dropout, float32 inputs or head
sizes TE's fp8 kernel does not take run the existing path (FlashAttention or PyTorch SDPA) and are
counted. Sampling previews run bf16.
"""

import collections
import contextlib
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.common import ABOVE_THE_TABLES, TensorCache, on_this_rank, warn_ignored

TABLE = 'fp8_training'
RECIPES = ('block', 'current', 'mxfp8')
WEIGHT_MODES = ('dequantize', 'direct')
ATTENTION_RECIPES = ('delayed', 'mxfp8')
DEFAULTS = {
    'recipe': 'block',
    'weights': 'dequantize',
    'exclude': [],
    'cache_frozen_weights': False,
    'attention': False,
    'attention_recipe': 'delayed',
    'attention_amax_history': 16,
    'attention_min_tokens': 8192,
    'outside_blocks': False,
    'text_encoder': False,
    'teacher': False,
}
# Linear layers outside the transformer blocks and in text encoders run fp8 only for calls of at least
# this many tokens: a call of fewer (a timestep embedding has one token per sample) pads to 16 or 32 and
# costs the quantization for a GEMM too small to gain. Not measured; the layers inside the blocks keep
# running every call fp8.
SMALL_CALL_TOKENS = 128


def small_call_reason(tokens=SMALL_CALL_TOKENS):
    return f'calls of fewer than {tokens} tokens (layers outside the blocks, text encoders)'
# What a recipe's GEMMs need the dimensions to be a multiple of: 16 for TE's per-tensor and 128 x 128 block
# scaling, 32 (the scaling block) for MXFP8.
ALIGNMENT = {'block': 16, 'current': 16, 'mxfp8': 32}
# The CUDA and cuBLASLt that have MXFP8 GEMMs (the first to know Blackwell's block-scaled tensor cores).
MXFP8_MIN_CUDA = (12, 8)
MXFP8_MIN_CUBLASLT = 120800
# cuDNN's MXFP8 attention (TE's get_attention_backend): 9.21 or newer, not 9.23.0 / 9.23.1 (known bugs).
MXFP8_ATTENTION_MIN_CUDNN = 92100
MXFP8_ATTENTION_BAD_CUDNN = (92300, 92301)
# MXFP8 attention wants the sequence lengths in multiples of 128 and the head sizes in multiples of 32.
MXFP8_ATTENTION_SEQUENCE = 128
MXFP8_ATTENTION_HEAD = 32
MXFP8_CAUSAL_REASON = (f'causal calls that are packed or not a multiple of {MXFP8_ATTENTION_SEQUENCE} tokens long '
                       '(attention_recipe mxfp8)')
# Relative error of the output or a gradient over which the small padded MXFP8 call run first counts as broken. Random
# inputs round to a few percent; a mask that is ignored or misread gives tens of percent.
MXFP8_PADDING_LIMIT = 0.15
MXFP8_PADDING_REASON = 'padded calls, which failed their start-up check (attention_recipe mxfp8)'
# Packed calls whose padded form has more than this many times their tokens run without fp8: HunyuanVideo's two segments
# per sample, the padding being one of them, would run as twice the batch with every other row nearly empty.
MXFP8_PACKED_LIMIT = 1.5
MXFP8_PACKED_REASON = f'packed calls that padding makes over {MXFP8_PACKED_LIMIT} times as large (attention_recipe mxfp8)'
# fp8 attention pays off only on long sequences: on H200 (TE 2.20, cuDNN 9.20) 4096 tokens ran at
# 0.36x the speed of cuDNN's bf16 attention, 16384 at 1.06x, two of 8192 at 1.31x.
ATTENTION_MODES = (False, True, 'auto')
# counted by report() on a rank whose GPU has none, so that every rank still joins its collectives
NO_ATTENTION_RANK = 'ranks whose GPU has no fp8 attention'
INSTALL_HINT = ("pip install --no-build-isolation 'transformer_engine[pytorch]' (it compiles against the installed "
                "PyTorch and needs the CUDA toolkit (nvcc) and cuDNN 9.12 or newer)")
# TE's own minimum (docs/installation.rst).
MIN_CUDNN = 91200
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
HALF = (torch.bfloat16, torch.float16)

# Settings once configure_settings() ran; None means fp8 training is off.
_settings = None
# The TE wrapper (TransformerEngineBackend); tests put a stand-in here.
_backend = None
# Inside disabled() (sampling): everything runs bf16.
_disabled = 0
# Above 0 while the [teacher] runs with teacher = true: its Linear layers run fp8, its attention does not (the
# attention call sites count the calls of the student's own blocks).
_attention_disabled = 0
# teacher = true applies to a teacher this run has (prepare_teacher / prepare_teachers set it); _teacher_depth is above 0
# while that teacher runs, and every Linear call inside is counted on the teacher's line.
_teacher_fp8 = False
_teacher_depth = 0
# What the running attention call works on (attention_pass); None for a model with one kind.
_attention_pass = None
# The active step_scope(): None outside one, else True for a training step, False for eval.
_scope = None
_linear_counts = collections.Counter()
# The Linear calls of text encoders (text_encoder = true), apart: they would drown in the model's.
_text_encoder_counts = collections.Counter()
# The Linear calls of the [teacher] (teacher = true), apart for the same reason.
_teacher_counts = collections.Counter()
_KIND_COUNTS = {'model': _linear_counts, 'text encoder': _text_encoder_counts, 'teacher': _teacher_counts}
_attention_counts = collections.Counter()
_noted = set()


class Settings:
    def __init__(self, table):
        self.recipe = table['recipe']
        self.weights = table['weights']
        self.exclude = [re.compile(p) for p in table['exclude']]
        self.cache_frozen_weights = table['cache_frozen_weights']
        self.attention = table['attention']
        # what the config asked for; check() turns .attention off where TE has no fp8 attention, and
        # report() still has every rank take part in its collectives
        self.attention_requested = table['attention']
        self.attention_recipe = table['attention_recipe']
        self.attention_amax_history = table['attention_amax_history']
        # 'auto': calls shorter than this run bf16
        self.attention_min_tokens = table['attention_min_tokens'] if table['attention'] == 'auto' else 0
        self.outside_blocks = table['outside_blocks']
        self.text_encoder = table['text_encoder']
        self.teacher = table['teacher']


def apply_fp8_training_config_defaults(config):
    """Checks the [fp8_training] table and fills in its defaults; refuses what does not apply."""
    if TABLE not in config:
        return None
    table = config[TABLE]
    if not isinstance(table, dict):
        raise ValueError(f'[{TABLE}] must be a table, got {table!r}')
    unknown = sorted(set(table) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'[{TABLE}] has unknown keys {unknown}; the keys are {sorted(DEFAULTS)}. {ABOVE_THE_TABLES}')
    given = set(table)
    for key, value in DEFAULTS.items():
        table.setdefault(key, list(value) if isinstance(value, list) else value)
    if table['recipe'] not in RECIPES:
        raise ValueError(f"[{TABLE}] recipe must be one of {', '.join(repr(r) for r in RECIPES)}, got {table['recipe']!r}")
    if table['weights'] not in WEIGHT_MODES:
        raise ValueError(f"[{TABLE}] weights must be one of {', '.join(repr(w) for w in WEIGHT_MODES)}, "
                         f"got {table['weights']!r}")
    exclude = table['exclude']
    if isinstance(exclude, str):
        exclude = table['exclude'] = [exclude]
    if not isinstance(exclude, list) or not all(isinstance(p, str) for p in exclude):
        raise ValueError(f'[{TABLE}] exclude must be a list of regular expressions, got {exclude!r}')
    for pattern in exclude:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f'[{TABLE}] exclude: {pattern!r} is not a regular expression: {error}') from None
    if not isinstance(table['cache_frozen_weights'], bool):
        raise ValueError(f"[{TABLE}] cache_frozen_weights must be true or false, got {table['cache_frozen_weights']!r}")
    if not any(table['attention'] is mode or (isinstance(mode, str) and table['attention'] == mode)
               for mode in ATTENTION_MODES):
        raise ValueError(f"[{TABLE}] attention must be true, false or 'auto', got {table['attention']!r}")
    if table['attention_recipe'] not in ATTENTION_RECIPES:
        raise ValueError(f"[{TABLE}] attention_recipe must be one of {', '.join(repr(r) for r in ATTENTION_RECIPES)}, "
                         f"got {table['attention_recipe']!r}")
    if 'attention_recipe' in given and not table['attention']:
        warn_ignored(f"[{TABLE}] attention_recipe is ignored: it applies with attention on (true or 'auto')")
    minimum = table['attention_min_tokens']
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        raise ValueError(f'[{TABLE}] attention_min_tokens must be a whole number of tokens, got {minimum!r}')
    if 'attention_min_tokens' in given and table['attention'] != 'auto':
        warn_ignored(f"[{TABLE}] attention_min_tokens is ignored: it applies with attention = 'auto'")
    history = table['attention_amax_history']
    if isinstance(history, bool) or not isinstance(history, int) or not 1 <= history <= 1024:
        raise ValueError(f'[{TABLE}] attention_amax_history must be a whole number from 1 to 1024, got {history!r}')
    if 'attention_amax_history' in given and not table['attention']:
        warn_ignored(f"[{TABLE}] attention_amax_history is ignored: it applies with attention on (true or 'auto')")
    elif 'attention_amax_history' in given and table['attention_recipe'] == 'mxfp8':
        warn_ignored(f"[{TABLE}] attention_amax_history is ignored: attention_recipe = 'mxfp8' keeps no amax history")

    for key in ('outside_blocks', 'text_encoder', 'teacher'):
        if not isinstance(table[key], bool):
            raise ValueError(f'[{TABLE}] {key} must be true or false, got {table[key]!r}')
    # Late, for the import order. [turbo] has taken [teacher] for itself.
    from utils.turbo import config as turbo_config
    if table['teacher'] and turbo_config.is_on(config) and turbo_config.needs_teacher(config['turbo']):
        if not turbo_config.has_frozen_teacher(config):
            warn_ignored(f"[{TABLE}] teacher is ignored: the teacher is the trained model with the weights it started from, and its "
                         'forwards run in the same number formats as those of the model')
    elif table['teacher'] and 'teacher' not in config:
        warn_ignored(f"[{TABLE}] teacher is ignored: this config has no [teacher] table, so no teacher runs")

    has_adapter = 'adapter' in config
    if table['weights'] == 'direct' and not has_adapter:
        raise ValueError(f"[{TABLE}] weights = 'direct' needs an [adapter]: it keeps base weights in fp8, and a "
                         "full fine-tune trains the base weights, which cannot stay fp8. Use weights = 'dequantize'")
    if table['weights'] == 'direct' and config['adapter'].get('use_dora', False):
        raise ValueError(f"[{TABLE}] weights = 'direct' cannot be combined with [adapter] use_dora = true: DoRA "
                         "needs the norm of each base weight row, which stored fp8 weights cannot compute. Use "
                         "weights = 'dequantize' or use_dora = false")
    if table['cache_frozen_weights']:
        if not has_adapter:
            raise ValueError(f'[{TABLE}] cache_frozen_weights applies only to frozen base weights under an '
                             '[adapter]; a full fine-tune changes every weight each step')
        if config.get('blocks_to_swap', 0):
            raise ValueError(f'[{TABLE}] cache_frozen_weights cannot be combined with blocks_to_swap: the cached fp8 '
                             'copies would stay on the GPU while their blocks are swapped out')
    return table


def refuse_attention_conflicts(config, attention):
    """attention with compile or Cosmos. Asked once the GPU is known (check_environment): where TE has
    no fp8 attention the key is ignored with a warning and conflicts with nothing."""
    if not attention:
        return
    if config.get('compile', False):
        raise ValueError(f'[{TABLE}] attention = {attention!r} cannot be combined with compile = true: torch.compile would '
                         'trace through the attention replacement and its per-call checks; turn one off')
    if config['model']['type'] == 'cosmos':
        raise ValueError(f'[{TABLE}] attention = {attention!r} does not apply to cosmos: Cosmos runs its attention '
                         'through its own Transformer Engine modules, not PyTorch SDPA or flash-attn')


def configure_settings(config):
    """Turns fp8 training on for this process (after apply_fp8_training_config_defaults)."""
    global _settings
    _settings = Settings(config[TABLE]) if TABLE in config else None
    return _settings


def enabled():
    return _settings is not None


def attention_enabled():
    return _settings is not None and _settings.attention


def _is_main():
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def _print(line):
    if _is_main():
        print(f'[fp8] {line}')


def check_environment(config):
    """Imports TE and checks this GPU and software can train with the configured recipes; called
    once per process before anything loads (not by the runs that only cache)."""
    global _backend
    settings = configure_settings(config)
    if settings is None:
        return
    if _backend is None:
        try:
            _backend = TransformerEngineBackend()
        except ImportError as error:
            raise RuntimeError(f'[{TABLE}] needs NVIDIA Transformer Engine, which did not import ({error}). Install '
                               f'it with {INSTALL_HINT}') from error
    if not torch.cuda.is_available():
        raise RuntimeError(f'[{TABLE}] needs a CUDA GPU')
    _backend.check(settings)
    refuse_attention_conflicts(config, settings.attention)


def attention_environment_problem(attention_recipe):
    """What an environment variable of Transformer Engine's attention would change in the attention
    this module asks for (TE reads them in DotProductAttention), else None. Each of them runs
    something other than the configured recipe while the calls are still counted fp8."""
    taken = {'delayed': ('', 'DelayedScaling'), 'mxfp8': ('', 'MXFP8BlockScaling')}[attention_recipe]
    chosen = os.environ.get('NVTE_DPA_FP8_RECIPE', '')
    if chosen == 'F16':
        return (f"NVTE_DPA_FP8_RECIPE=F16 is set in the environment: Transformer Engine would run every attention "
                f"call without fp8 whatever attention_recipe says. Unset it, or set attention = false")
    if chosen not in taken:
        return (f"NVTE_DPA_FP8_RECIPE={chosen} is set in the environment: Transformer Engine would replace the "
                f"attention recipe {attention_recipe!r} with that one. Unset it")
    try:
        backward = int(os.environ.get('NVTE_FP8_DPA_BWD', '1'))
    except ValueError:
        backward = 1
    if not backward:
        return ('NVTE_FP8_DPA_BWD=0 is set in the environment: Transformer Engine would run the attention backward '
                'without fp8. Unset it')
    return None


class TransformerEngineBackend:
    """Everything that touches Transformer Engine, so the rest of this module can run on a stand-in."""

    def __init__(self):
        import transformer_engine
        import transformer_engine.pytorch as te
        import transformer_engine_torch as tex
        from transformer_engine.common import recipe
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager
        self.te, self.tex, self.recipe_module, self.state = te, tex, recipe, FP8GlobalStateManager
        self.version = getattr(transformer_engine, '__version__', '?')
        self._recipes = {}
        self._scope_contexts = []

    def device_ok(self, tensor):
        return tensor.is_cuda

    def check(self, settings):
        major, minor = torch.cuda.get_device_capability()
        gpu = torch.cuda.get_device_name()
        cudnn = torch.backends.cudnn.version() or 0
        # Transformer Engine's attention filters read the cuDNN TE itself loaded, which is not always
        # the one PyTorch reports (a pip wheel against a system library on LD_LIBRARY_PATH)
        te_cudnn = self.te_cudnn()
        attention_cudnn = te_cudnn or cudnn
        cudnn_note = f"cuDNN {cudnn}" + (f" (Transformer Engine's: {te_cudnn})" if te_cudnn not in (None, cudnn) else '')
        _print(f'Transformer Engine {self.version}, PyTorch {torch.__version__} (CUDA {torch.version.cuda}), '
               f'{cudnn_note}, {gpu} (compute capability {major}.{minor})')
        ok, reason = self.te.is_fp8_available(return_reason=True)
        if not ok:
            raise RuntimeError(f'[{TABLE}] {gpu} cannot run fp8: {reason}. FP8 needs Ada (8.9), Hopper (9.0) or newer')
        if cudnn < MIN_CUDNN:
            raise RuntimeError(f'[{TABLE}] Transformer Engine needs cuDNN 9.12 or newer; PyTorch here has cuDNN {cudnn}')
        if settings.recipe == 'block':
            ok, reason = self.te.is_fp8_block_scaling_available(return_reason=True)
            if not ok:
                raise RuntimeError(
                    f"[{TABLE}] recipe = 'block' cannot run here: {reason} (PyTorch's CUDA is {torch.version.cuda}; "
                    "block scaling needs Hopper and CUDA 12.9 or newer). Set recipe = 'current' (one scale per "
                    "tensor), which runs on every fp8 GPU")
        if settings.recipe == 'mxfp8':
            # TE's own answer first: it names the GPU problem, which the CUDA checks below would hide.
            ok, reason = self.te.is_mxfp8_available(return_reason=True)
            cuda = tuple(int(part) for part in (torch.version.cuda or '0.0').split('.')[:2])
            if ok and cuda < MXFP8_MIN_CUDA:
                ok, reason = False, f'MXFP8 GEMMs need CUDA {MXFP8_MIN_CUDA[0]}.{MXFP8_MIN_CUDA[1]} or newer'
            if ok and (cublaslt := self.tex.get_cublasLt_version()) < MXFP8_MIN_CUBLASLT:
                ok, reason = False, (f'MXFP8 GEMMs need cuBLASLt {MXFP8_MIN_CUBLASLT // 10000}.'
                                     f'{MXFP8_MIN_CUBLASLT // 100 % 100} or newer, this one is {cublaslt}')
            if not ok:
                raise RuntimeError(
                    f"[{TABLE}] recipe = 'mxfp8' cannot run here: {reason} (PyTorch's CUDA is {torch.version.cuda}; "
                    f"{gpu} has compute capability {major}.{minor}). MXFP8 runs on data-center Blackwell GPUs "
                    "(B200, GB200, B300); Transformer Engine does not support it on Ada, Hopper or on RTX 50 / "
                    "RTX PRO 6000. Set recipe = 'block' (Hopper and newer) or 'current' (every fp8 GPU)")
        if settings.attention and (major, minor) < (9, 0):
            raise RuntimeError(f"[{TABLE}] attention = {settings.attention!r}: {gpu} (compute capability {major}.{minor}) has no "
                               "cuDNN fp8 attention for training; it needs Hopper (9.0) or newer. Turn attention off")
        if settings.attention and (major, minor) == (12, 0):
            # TE's get_attention_backend turns every fp8 attention backend off on sm120.
            warn_ignored(f"[{TABLE}] attention = {settings.attention!r} is ignored: Transformer Engine has no fp8 "
                         f"attention for {gpu} (compute capability 12.0); attention runs as without fp8")
            settings.attention = False
            settings.attention_min_tokens = 0
        if settings.attention and settings.attention_recipe == 'mxfp8':
            ok, reason = self.te.is_mxfp8_available(return_reason=True)
            if ok and attention_cudnn < MXFP8_ATTENTION_MIN_CUDNN:
                ok, reason = False, 'MXFP8 attention needs cuDNN 9.21 or newer'
            if ok and attention_cudnn in MXFP8_ATTENTION_BAD_CUDNN:
                ok, reason = False, 'cuDNN 9.23.0 and 9.23.1 have known bugs in MXFP8 attention'
            if not ok:
                raise RuntimeError(
                    f"[{TABLE}] attention_recipe = 'mxfp8' cannot run here: {reason} ({cudnn_note}, {gpu} has "
                    f"compute capability {major}.{minor}). MXFP8 attention runs on data-center Blackwell GPUs "
                    "(B200, GB200, B300) with cuDNN 9.21 or newer. Set attention_recipe = 'delayed' (Hopper and newer)")
        if settings.attention:
            problem = attention_environment_problem(settings.attention_recipe)
            if problem:
                raise RuntimeError(f'[{TABLE}] {problem}')

    @staticmethod
    def te_cudnn():
        """The cuDNN version (92100 for 9.21.0) Transformer Engine runs on; None where it cannot tell."""
        try:
            from transformer_engine.pytorch.utils import get_cudnn_version
            major, minor, patch = get_cudnn_version()
        except Exception:
            return None
        return major * 10000 + minor * 100 + patch

    def linear_recipe(self, name):
        if name not in self._recipes:
            r = self.recipe_module
            if name == 'block':
                self._recipes[name] = r.Float8BlockScaling(fp8_format=r.Format.E4M3)
            elif name == 'current':
                self._recipes[name] = r.Float8CurrentScaling(fp8_format=r.Format.HYBRID)
            elif name == 'mxfp8':
                # E4M3 for the gradients too: the 1x32 scales keep their range, as with 'block'.
                self._recipes[name] = r.MXFP8BlockScaling(fp8_format=r.Format.E4M3)
            else:
                raise ValueError(name)
        return self._recipes[name]

    def attention_recipe(self, history, kind='delayed'):
        key = ('attention', history, kind)
        if key not in self._recipes and kind == 'mxfp8':
            r = self.recipe_module
            # Q, K, V and dO in MXFP8; TE keeps O and the input gradients in the model's precision and
            # has the kernel handle S and dP, so there is no scale to keep.
            self._recipes[key] = r.MXFP8BlockScaling(fp8_format=r.Format.E4M3, fp8_dpa=True, fp8_mha=False)
        elif key not in self._recipes:
            r = self.recipe_module
            # reduce_amax False: an all-reduce over the world group at every scale update would
            # hang pipeline stages that hold different layers; each rank keeps its own scales.
            self._recipes[key] = r.DelayedScaling(fp8_format=r.Format.HYBRID, amax_history_len=history,
                                                  amax_compute_algo='max', reduce_amax=False, fp8_dpa=True,
                                                  fp8_mha=False)
        return self._recipes[key]

    def make_linear(self, in_features, out_features, bias):
        # On the meta device: the layer's own weight and bias are put in for each call.
        return self.te.Linear(in_features, out_features, bias=bias, params_dtype=torch.bfloat16, device='meta')

    def run_linear(self, module, recipe, x, weight, bias, cache):
        placeholders = dict(module._parameters)
        module._parameters['weight'] = weight
        if bias is not None:
            module._parameters['bias'] = bias
        try:
            with self.te.autocast(enabled=True, recipe=recipe):
                # is_first_microbatch=False keeps the fp8 copy of the weight in the module's
                # workspace and reuses it from then on (frozen weights only).
                return module(x, is_first_microbatch=False if cache else None)
        finally:
            # Do not keep this call's (possibly cast) weight alive until the next call.
            module._parameters.update(placeholders)

    def fp8_weight(self, data, scale_inv, dtype):
        """A TE Float8Tensor over stored e4m3 data (dequantized value = data * scale_inv)."""
        from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer, Float8Tensor
        quantizer = Float8CurrentScalingQuantizer(self.tex.DType.kFloat8E4M3, device=data.device)
        return Float8Tensor(shape=data.shape, dtype=dtype, data=data.view(torch.uint8), fp8_scale_inv=scale_inv,
                            fp8_dtype=self.tex.DType.kFloat8E4M3, quantizer=quantizer, requires_grad=False,
                            device=data.device)

    def thd_ok(self, tensor):
        """Whether TE trains fp8 attention on packed (thd) inputs here: Blackwell (sm100) and newer with a TE on cuDNN
        9.23 or newer and head sizes up to 128 (TE's fused_attn.cpp); otherwise they run padded."""
        major, _ = torch.cuda.get_device_capability(tensor.device)
        return (major >= 10 and tensor.shape[-1] <= 128
                and (self.te_cudnn() or torch.backends.cudnn.version() or 0) >= 92300)

    def make_attention(self, heads, kv_heads, head_dim, layout, mask_type, scale):
        # A padding mask comes as (query mask, key mask): queries stay valid where only keys are
        # padded. TE reads the pair only for attention_type 'cross'; 'self' takes one mask for both
        # and fails on a pair ('tuple' object has no attribute 'squeeze').
        attention_type = 'cross' if 'padding' in mask_type else 'self'
        return self.te.DotProductAttention(heads, head_dim, num_gqa_groups=kv_heads, attention_dropout=0.0,
                                           qkv_format=layout, attn_mask_type=mask_type, softmax_scale=scale,
                                           attention_type=attention_type)

    def prime_attention(self, module, recipe, amax_fwd, amax_bwd):
        """Sets a new DotProductAttention's scales from measured amaxes before its first fp8 call."""
        from transformer_engine.pytorch.cpp_extensions.fused_attn import (META_DO, META_DP, META_DQKV, META_O,
                                                                           META_QKV, META_S)
        # no_grad: leaving an outermost TE autocast with gradients on would update every scale.
        with torch.no_grad(), self.te.autocast(enabled=True, recipe=recipe):
            module.init_fp8_metadata(num_gemms=3)
        meta = module.fp8_meta
        margin = 2.0 ** recipe.margin

        def put(state, index, amax, fp8_max):
            scale, index = state.scale, int(index)
            amax = amax.to(scale.device, torch.float32)
            scale[index] = torch.where(amax > 0, fp8_max / amax / margin, scale[index])

        fwd, bwd = meta['scaling_fwd'], meta['scaling_bwd']
        max_fwd, max_bwd = meta['fp8_max_fwd'], meta['fp8_max_bwd']
        put(fwd, META_QKV, amax_fwd[0], max_fwd)
        put(fwd, META_S, amax_fwd[1], max_fwd)
        put(fwd, META_O, amax_fwd[2], max_fwd)
        if amax_bwd is not None:
            put(bwd, META_DO, amax_bwd[0], max_bwd)
            put(bwd, META_DP, amax_bwd[1], max_bwd)
            put(bwd, META_DQKV, amax_bwd[2], max_bwd)

    def pin_softmax_scale(self, module, recipe):
        """Sets the softmax (S) scale back to fp8_max after TE's update. cuDNN's fused fp8 attention
        quantizes the unnormalized probabilities exp(s - row max), whose largest value is 1 in every
        row, but reports the amax of the normalized ones (about 0.12 for 1024 keys of random data):
        TE's update then scaled S by 448 / 0.12 and saturated it, and every call without a causal
        mask came out about 60% off (H200, TE 2.20.2, cuDNN 9.20; TE alone does the same). With a
        causal mask the first row holds a single key, the amax is 1 and nothing goes wrong."""
        from transformer_engine.pytorch.cpp_extensions.fused_attn import META_S
        meta = module.fp8_meta
        state = meta.get('scaling_fwd')
        if state is None:
            return
        state.scale[int(META_S)] = meta['fp8_max_fwd'] / 2.0 ** recipe.margin

    def run_attention(self, module, recipe, q, k, v, mask_type, attention_mask=None, cu_seqlens_q=None,
                      cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None):
        kwargs = {}
        if cu_seqlens_q is not None:
            kwargs.update(cu_seqlens_q=cu_seqlens_q, cu_seqlens_kv=cu_seqlens_kv, max_seqlen_q=int(max_seqlen_q),
                          max_seqlen_kv=int(max_seqlen_kv))
        with self.te.autocast(enabled=True, recipe=recipe):
            return module(q, k, v, attention_mask=attention_mask, attn_mask_type=mask_type, **kwargs)

    def begin_scope(self):
        context = self.te.autocast(enabled=False)
        context.__enter__()
        # Keeps TE's modules from updating scales in their backward: step_scope updates them once.
        self.state.quantization_state.is_first_fp8_module = False
        self._scope_contexts.append(context)

    def end_scope(self, update):
        self._scope_contexts.pop().__exit__(None, None, None)
        if update:
            self.state.reduce_and_update_fp8_tensors(forward=True)
            self.state.reduce_and_update_fp8_tensors(forward=False)

    def discard_amax(self, module):
        """Forgets the amaxes an attention module recorded since the last update (an eval pass):
        TE starts each update's history row at zero and fills it with the maxima it sees."""
        for key in ('scaling_fwd', 'scaling_bwd'):
            state = module.fp8_meta.get(key)
            if state is not None:
                state.amax_history[0].zero_()


@contextlib.contextmanager
def disabled():
    """bf16 for everything run inside (sampling previews)."""
    global _disabled
    _disabled += 1
    try:
        yield
    finally:
        _disabled -= 1


@contextlib.contextmanager
def attention_pass(kind):
    """Names what the block runs on inside (MOSS-Image: its reference images, or the image with their keys and values
    appended). Each kind has attention scales of its own: they are kept per call of a block, and the first call of a
    block is the image in one batch and the references in the next."""
    global _attention_pass
    before, _attention_pass = _attention_pass, kind
    try:
        yield
    finally:
        _attention_pass = before


@contextlib.contextmanager
def teacher_run():
    """Wraps one run of the [teacher]: bf16 for everything, or, where teacher = true applies to this run, bf16
    attention only (its Linear layers were converted by prepare_teacher and run fp8)."""
    global _attention_disabled, _teacher_depth
    if _teacher_fp8:
        _attention_disabled += 1
        _teacher_depth += 1
        try:
            yield
        finally:
            _attention_disabled -= 1
            _teacher_depth -= 1
    else:
        with disabled():
            yield


@contextlib.contextmanager
def step_scope(training):
    """Wraps one training step (training=True) or one eval batch: fp8 attention runs only inside,
    with the same scales throughout; a training step's end updates them and starts the call sites
    whose bf16 calibration step is complete."""
    global _scope
    if not attention_enabled() or _scope is not None:
        yield
        return
    _scope = training
    _backend.begin_scope()
    completed = False
    try:
        yield
        completed = True
    finally:
        _scope = None
        _backend.end_scope(update=training and completed)
        delayed = _settings.attention_recipe == 'delayed'
        if training and completed and delayed:
            recipe = _backend.attention_recipe(_settings.attention_amax_history)
            for site in _attention.sites.values():
                if site.state == 'active':
                    _backend.pin_softmax_scale(site.module, recipe)
        if not training and delayed:
            # Eval does not move the scales: what it measured is not kept for the next update.
            for site in _attention.sites.values():
                if site.state == 'active':
                    _backend.discard_amax(site.module)
    if training:
        _attention.after_training_step()


def _note(counter, reason, line):
    counter[reason] += 1
    if (id(counter), reason) not in _noted:
        _noted.add((id(counter), reason))
        _print(line)


class Fp8Linear(nn.Linear):
    """An nn.Linear whose GEMMs run in fp8 through a hidden te.Linear.

    Holds the original layer's weight and bias Parameters; the original module (hidden, so not in
    the state dict) runs the bf16 path for calls fp8 cannot take, with its own forward (ComfyUI's
    weight casting, quantized-weight dispatch).
    """

    def __init__(self, source, name, recipe, mode, weight=None, scale_inv=None, cache=False, min_tokens=0,
                 kind='model'):
        nn.Module.__init__(self)
        self.in_features, self.out_features = source.in_features, source.out_features
        # Through _parameters: a quantized weight is not always an nn.Parameter.
        self._parameters['weight'] = source.weight if weight is None else weight
        self._parameters['bias'] = source.bias
        self._source = (source,)
        self._dequantized = weight is not None
        self._te = None
        # The Fp8Linear of an earlier pass over the same weight (a looped model's, [loop]).
        self._same_weight = None
        self._scale_inv = scale_inv
        self.fp8_name = name
        self.fp8_recipe = recipe
        self.fp8_mode = mode
        self.fp8_cache = cache
        # Calls of fewer tokens run bf16 (outside the blocks, text encoders).
        self.fp8_min_tokens = min_tokens
        # 'model', 'text encoder' or 'teacher': which counter report() adds the layer's calls to (inside the teacher's
        # run every call goes to the teacher's).
        self.fp8_kind = kind
        # None until the first fp8 call works; False once it failed (bf16 from then on).
        self.fp8_ok = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            source = self.__dict__.get('_source')
            if source is None or name.startswith('__'):
                raise
            return getattr(source[0], name)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        # ComfyUI's model patcher marks the layers it keeps partly on the CPU (comfy_cast_weights,
        # weight_function, ...) on the modules it walks, which are these; the hidden layer's own forward
        # is what reads them when the call runs bf16.
        if name.startswith('comfy_') or name in ('weight_function', 'bias_function'):
            source = self.__dict__.get('_source')
            if source is not None:
                setattr(source[0], name, value)

    def extra_repr(self):
        return (f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, '
                f'fp8={self.fp8_recipe}, weights={self.fp8_mode}')

    def _bf16(self, x):
        if self._dequantized:
            weight, bias = self.weight, self.bias
            if not torch.is_autocast_enabled(x.device.type):
                weight = weight.to(x.device, x.dtype)
                bias = bias.to(x.device, x.dtype) if bias is not None else None
            return F.linear(x, weight, bias)
        source = self._source[0]
        # Block swapping and PEFT keep these Parameter objects, but a reassignment would not reach
        # the hidden module.
        source._parameters['weight'] = self.weight
        if 'bias' in source._parameters:
            source._parameters['bias'] = self.bias
        return source(x)

    def _skip_reason(self, x):
        if _disabled:
            return 'sampling'
        if self.fp8_ok is False:
            return 'layers where TE failed'
        if not _backend.device_ok(x) or x.dtype not in HALF + (torch.float32,):
            return 'inputs that are not float CUDA tensors'
        if x.shape[-1] != self.in_features or x.numel() == 0:
            return 'inputs of another shape or empty'
        if getattr(self.weight, 'device', x.device) != x.device:
            # Kept on the CPU by ComfyUI's partial load, block swapping or an offload: the layer's own
            # forward moves it for the call.
            return 'weights not on the input\'s device'
        if self.fp8_min_tokens and x.numel() // x.shape[-1] < self.fp8_min_tokens:
            return small_call_reason(self.fp8_min_tokens)
        return None

    def forward(self, x):
        counts = _teacher_counts if _teacher_depth else _KIND_COUNTS[self.fp8_kind]
        reason = self._skip_reason(x)
        if reason:
            _note(counts, reason, f'Linear calls that run bf16: {reason} (first: {self.fp8_name}, input '
                                          f'{tuple(x.shape)}); further ones are counted')
            return self._bf16(x)
        tokens = x.numel() // x.shape[-1]
        align = ALIGNMENT[self.fp8_recipe]
        pad = -tokens % align
        try:
            if pad:
                # The weight-gradient GEMM reduces over the tokens, which TE needs to be a multiple
                # of 16 (32 for mxfp8; "Caller must pad"): zero rows add nothing to it, and their
                # output is cut.
                rows = F.pad(x.reshape(tokens, x.shape[-1]), (0, 0, 0, pad))
                out = self._fp8(rows)[:tokens].reshape(*x.shape[:-1], self.out_features)
            else:
                out = self._fp8(x)
        except Exception as error:
            if self.fp8_ok or isinstance(error, torch.OutOfMemoryError):
                raise
            self.fp8_ok = False
            _print(f'WARNING: {self.fp8_name} cannot run in fp8 ({type(error).__name__}: {error}); it runs bf16 '
                   'from here on')
            counts['layers where TE failed'] += 1
            return self._bf16(x)
        self.fp8_ok = True
        counts['fp8'] += 1
        if pad:
            counts[f'fp8 calls padded to a multiple of {align} tokens'] += 1
        return out

    def _caches(self):
        return self.fp8_cache and self.fp8_mode != 'direct' and not self.weight.requires_grad

    def _fp8(self, x):
        if self._te is None:
            first = self._same_weight[0] if self._same_weight else None
            # With cache_frozen_weights the fp8 copy of the weight lies in the te.Linear: one for all that share the weight.
            if first is not None and first._te is not None and self._caches() and first._caches():
                self._te = first._te
            else:
                self._te = (_backend.make_linear(self.in_features, self.out_features, self.bias is not None),)
        weight, bias = self.weight, self.bias
        autocast = torch.is_autocast_enabled(x.device.type)
        if autocast:
            dtype = torch.get_autocast_dtype(x.device.type)
        elif x.dtype in HALF:
            dtype = x.dtype
        elif weight.dtype in HALF:
            dtype = weight.dtype
        else:
            dtype = torch.bfloat16
        inp = x if autocast else x.to(dtype)
        if self.fp8_mode == 'direct':
            data = weight._qdata if _is_quantized_tensor(weight) else weight.data
            if self._scale_inv.device != data.device:
                # Loaded on the CPU, moved by DeepSpeed or block swapping with the weight.
                self._scale_inv = self._scale_inv.to(data.device)
            weight = _backend.fp8_weight(data, self._scale_inv, dtype)
        elif not autocast:
            weight = weight.to(dtype)
        if bias is not None and not autocast:
            bias = bias.to(dtype)
        recipe = _backend.linear_recipe(self.fp8_recipe)
        out = _backend.run_linear(self._te[0], recipe, inp, weight, bias, self._caches())
        return out if out.dtype == x.dtype or autocast else out.to(x.dtype)


def _is_quantized_tensor(tensor):
    return hasattr(tensor, '_qdata') and hasattr(tensor, '_params')


def _pre_quant_scale(module, value):
    """ComfyUI's quantized Linear multiplies its input by pre_quant_scale (ModelOpt checkpoints):
    as a (1, in_features) factor on the weight, or 1."""
    scale = getattr(module, 'pre_quant_scale', None)
    if scale is None:
        return 1
    return scale.detach().to(value.device, torch.float32).reshape(1, -1)


def _direct_scale(module, weight):
    """(e4m3 data, scale_inv as a 1-element float32 tensor) for a weight 'direct' can use, else None."""
    if getattr(module, 'pre_quant_scale', None) is not None:
        return None
    if _is_quantized_tensor(weight):
        layout = getattr(weight, '_layout_cls', '')
        scale = getattr(weight._params, 'scale', None)
        if (layout in ('TensorCoreFP8Layout', 'TensorCoreFP8E4M3Layout') and weight._qdata.dtype == torch.float8_e4m3fn
                and scale is not None and scale.numel() == 1
                and tuple(weight._qdata.shape) == tuple(getattr(weight._params, 'orig_shape', weight._qdata.shape))):
            return weight._qdata, scale.detach().reshape(1).float()
        return None
    if weight.dtype == torch.float8_e4m3fn:
        scale = getattr(module, 'scale_weight', None)
        if scale is None:
            scale = torch.ones(1, dtype=torch.float32, device=weight.device)
        elif scale.numel() != 1:
            return None
        return weight.data, scale.detach().reshape(1).float()
    return None


def _describe(weight):
    if _is_quantized_tensor(weight):
        return str(getattr(weight, '_layout_cls', 'quantized'))
    return str(weight.dtype).replace('torch.', '')


def _dequantize(module, weight, dtype):
    if _is_quantized_tensor(weight):
        value = weight.dequantize().float()
    else:
        value = weight.data.to(torch.float32)
        scale = getattr(module, 'scale_weight', None)
        if scale is not None:
            value = value * scale.to(value.device, torch.float32)
    value = value * _pre_quant_scale(module, value)
    p = nn.Parameter(value.to(dtype), requires_grad=weight.requires_grad)
    if hasattr(weight, 'original_name'):
        p.original_name = weight.original_name
    return p


def target_classes(model):
    """The block classes whose Linear layers (and attention calls) fp8 covers for a model."""
    classes = getattr(model, 'fp8_target_modules', None) or getattr(model, 'adapter_target_modules', None)
    if not classes:
        raise ValueError(f'[{TABLE}] {type(model).__name__} names no transformer block classes '
                         '(adapter_target_modules / fp8_target_modules)')
    return list(classes)


def _convert_layers(root, names, dtype, keep, exclude, prefix='', min_tokens=0, keep_stored=False, kind='model'):
    """Replaces the Linear layers of `root` named in `names` (relative to root) with Fp8Linear where
    their size and weights allow; returns (summary, formats, unfit, skipped). `skipped` counts the layers
    left as they are for their weights: a format TE cannot take (bitsandbytes 4 / 8 bit), or, with
    `keep_stored`, a stored quantized weight that would have to be dequantized (a second, larger copy
    of the weight) unless weights = 'direct' runs it from the stored one."""
    settings = _settings
    summary = collections.Counter()
    formats = collections.Counter()
    skipped = collections.Counter()
    unfit = []
    modules = dict(root.named_modules())
    replacements, firsts = {}, {}   # of a weight several layers share
    for name in names:
        module = modules[name]
        full = prefix + name
        if any(p.search(full) for p in keep):
            summary['kept'] += 1
            continue
        if any(p.search(full) for p in exclude):
            summary['excluded'] += 1
            continue
        weight = module.weight
        recipe, mode, replacement, scale_inv = settings.recipe, 'quantize', None, None
        stored = _is_quantized_tensor(weight) or weight.dtype in FP8_DTYPES
        if not stored and weight.dtype not in HALF + (torch.float32,):
            skipped[f'with {str(weight.dtype).replace("torch.", "")} weights, a format TE cannot take'] += 1
            continue
        direct = _direct_scale(module, weight) if stored and settings.weights == 'direct' else None
        if direct is not None:
            # A stored per-tensor e4m3 weight goes through the 'current' recipe, whatever recipe says.
            mode, recipe, scale_inv = 'direct', 'current', direct[1]
        elif stored and keep_stored:
            skipped[f'with stored {_describe(weight)} weights (dequantizing them would give each a second, '
                    "larger copy; weights = 'direct' runs them as they are)"] += 1
            continue
        align = ALIGNMENT[recipe]
        if module.in_features % align or module.out_features % align:
            summary['unfit'] += 1
            unfit.append(f'{full} ({module.in_features}->{module.out_features})')
            continue
        if stored:
            if direct is not None:
                summary['direct'] += 1
            else:
                if id(weight) not in replacements:
                    replacements[id(weight)] = weight, _dequantize(module, weight, dtype)
                replacement = replacements[id(weight)][1]
                formats[_describe(weight)] += 1
                summary['dequantized'] += 1
        if replacement is not None:
            # The hidden original then holds no reference to the stored weight, which is freed.
            module._parameters['weight'] = replacement
        layer = Fp8Linear(module, full, recipe, mode, weight=replacement, scale_inv=scale_inv,
                          cache=settings.cache_frozen_weights, min_tokens=min_tokens, kind=kind)
        first = firsts.setdefault(id(layer.weight), layer)
        if first is not layer and (first.bias is None) == (layer.bias is None):
            layer._same_weight = (first,)
        parent_name, _, child = name.rpartition('.')
        parent = modules[parent_name] if parent_name else root
        parent._modules[child] = layer
        summary['fp8'] += 1
    return summary, formats, unfit, skipped


def _skipped_text(skipped):
    return f"{sum(skipped.values())} stay as they are, " + '; '.join(f'{n} {what}' for what, n in skipped.items())


def _unfit_text(unfit, direct=0):
    multiple = f'{ALIGNMENT[_settings.recipe]}'
    if direct and ALIGNMENT[_settings.recipe] != ALIGNMENT['current']:
        multiple += f", {ALIGNMENT['current']} for the stored e4m3 weights run with recipe 'current'"
    return (f"{len(unfit)} stay bf16, their sizes do not fit TE's fp8 GEMM (in_features and out_features "
            f"multiples of {multiple}): {', '.join(unfit[:4])}{', ...' if len(unfit) > 4 else ''}")


def convert(target_model, classes, dtype, keep=(), outside=False, label=None, kind='model'):
    """Replaces the Linear layers inside the blocks of `target_model` whose class name is in
    `classes`; returns a summary Counter. Layers whose name matches a regex of `keep` (the model's
    fp8_keep_modules) stay as they are whatever `exclude` says. With `outside`, the Linear layers
    outside those blocks are replaced too, running fp8 only for calls of SMALL_CALL_TOKENS tokens or
    more. `label` names a model that is not the student (the teacher): a stored quantized weight stays
    as it is there unless weights = 'direct', and a model without a layer to convert is a warning."""
    settings = _settings
    names = []
    for block_name, block in target_model.named_modules():
        if type(block).__name__ not in classes:
            continue
        for name, module in block.named_modules(prefix=block_name):
            if isinstance(module, nn.Linear) and not isinstance(module, Fp8Linear) and name not in names:
                names.append(name)
    outside_names = []
    if outside:
        inside = set(names)
        outside_names = [name for name, module in target_model.named_modules()
                         if isinstance(module, nn.Linear) and not isinstance(module, Fp8Linear)
                         and name not in inside]
    summary, formats, unfit, skipped = _convert_layers(target_model, names, dtype, keep, settings.exclude,
                                                       keep_stored=label is not None, kind=kind)
    if outside_names:
        extra, extra_formats, extra_unfit, extra_skipped = _convert_layers(
            target_model, outside_names, dtype, keep, settings.exclude, min_tokens=SMALL_CALL_TOKENS,
            keep_stored=label is not None, kind=kind)
        summary['outside'] = extra['fp8']
        summary.update(extra)
        formats.update(extra_formats)
        unfit += extra_unfit
        skipped.update(extra_skipped)
    line = (f"{summary['fp8']} Linear layers" + (f' of the {label}' if label else '')
            + f" run their GEMMs in fp8 (recipe '{settings.recipe}'")
    if summary['direct']:
        line += f", {summary['direct']} of them from their stored e4m3 weights with recipe 'current'"
    line += ')'
    if outside:
        line += (f"; {summary['outside']} of them outside the blocks, for calls of {SMALL_CALL_TOKENS} tokens or "
                 "more")
    if formats:
        line += '; dequantized at load to ' + str(dtype).replace('torch.', '') + ': ' + ', '.join(
            f'{n} {fmt}' for fmt, n in formats.most_common())
    if summary['kept']:
        line += f"; {summary['kept']} kept in their dtype by the model (fp8_keep_modules)"
    if summary['excluded']:
        line += f"; {summary['excluded']} excluded by exclude"
    if unfit:
        line += '; ' + _unfit_text(unfit, summary['direct'])
    if skipped:
        line += '; ' + _skipped_text(skipped)
    _print(line)
    if summary['fp8'] == 0:
        if label:
            _print(f'WARNING: no Linear layer of the {label} was converted to fp8 (see the sizes and the layers left as '
                   f'they are in the line above; its {", ".join(classes)} blocks were searched)')
            return summary
        raise ValueError(f'[{TABLE}] found no Linear layer to run in fp8 in the {", ".join(classes)} blocks')
    return summary


def prepare_teacher(layers, model):
    """teacher = true: the Linear layers inside the blocks of the frozen [teacher] copy (a list of layers, or
    modules) run fp8 as the student's do, forward only. Only the blocks: the teacher's layers outside them can hold a
    text encoder (the student's own, in Wan's, HiDream's and Cosmos-Predict2's first layers, or a teacher copy of
    one), which text_encoder decides, so outside_blocks does not reach the teacher. Layers that are plain functions
    are skipped. Returns the summary, or None where nothing applies."""
    global _teacher_fp8
    if _settings is None or not _settings.teacher:
        return None
    modules = [m for m in layers if isinstance(m, nn.Module)]
    if not modules:
        return None
    keep = [re.compile(p) for p in getattr(model, 'fp8_keep_modules', ())]
    summary = convert(nn.ModuleList(modules), target_classes(model), model.model_config['dtype'], keep,
                      label='teacher', kind='teacher')
    _teacher_fp8 = True
    return summary


def prepare_teachers(model, teacher):
    """teacher = true, from train.py after prepare_model: converts the teacher train.py built (None where it built
    none) and says when the key cannot apply: a model whose teacher stays bf16, or a [teacher] that runs no
    teacher (loss_weight 0 or missing). MOSS-Image's own teacher (fp8_own_teacher) converts itself where it is
    made."""
    global _teacher_fp8
    if _settings is None or not _settings.teacher:
        return
    if reason := getattr(model, 'fp8_teacher_unsupported', lambda: None)():
        warn_ignored(f'[{TABLE}] teacher is ignored: {reason}')
        return
    if teacher is not None and teacher.layers:
        prepare_teacher(teacher.layers, model)
    elif getattr(model, 'fp8_own_teacher', lambda: False)():
        _teacher_fp8 = True
    elif 'teacher' in (getattr(model, 'config', None) or {}):
        warn_ignored(f'[{TABLE}] teacher is ignored: [teacher] runs no teacher in this run (it needs loss_weight > 0)')


def _layer_stack_linears(module):
    """The Linear layers inside a stack of identical layers (an nn.ModuleList of two or more modules of one
    class): the attention and MLP projections of a text encoder's layers, not its embeddings, its output
    head or its final projection. A part marked fp8_keep_dtype (MOSS-Image's vision tower) is left out."""
    names = []
    kept = tuple(f'{name}.' for name, part in module.named_modules() if getattr(part, 'fp8_keep_dtype', False))
    for name, stack in module.named_modules():
        if kept and f'{name}.'.startswith(kept):
            continue
        if isinstance(stack, nn.ModuleList) and len(stack) >= 2 and len({type(m) for m in stack}) == 1:
            for child_name, child in stack.named_modules(prefix=name):
                if isinstance(child, nn.Linear) and not isinstance(child, Fp8Linear) and child_name not in names:
                    names.append(child_name)
    return names


def _text_encoder_module(encoder):
    """The nn.Module behind a text encoder object: itself, or what a ComfyUI CLIP or the lazy wrapper around
    one holds; None while a wrapper has not loaded it."""
    if isinstance(encoder, nn.Module):
        return encoder
    loaded = getattr(encoder, '__dict__', {}).get('_model', encoder)       # the lazy wrapper keeps what it loaded here
    inner = getattr(loaded, 'cond_stage_model', None) if loaded is not None else None
    if isinstance(inner, nn.Module):
        return inner
    return loaded if isinstance(loaded, nn.Module) else None


def prepare_text_encoder(encoder, label='text encoder', dtype=torch.bfloat16):
    """Turns the Linear layers in the layer stacks of a text encoder into fp8 ones, once: what a run
    that encodes its captions during training does (not the caching, whose embeddings stay as they
    were). `encoder` is the module or an object around it; one that has not loaded yet is left for the
    call that follows its loading. Returns whether it converted."""
    if _settings is None or not _settings.text_encoder:
        return False
    module = _text_encoder_module(encoder)
    if module is None or module.__dict__.get('_fp8_text_encoder'):
        return False
    module.__dict__['_fp8_text_encoder'] = True
    names = _layer_stack_linears(module)
    summary, formats, unfit, skipped = _convert_layers(module, names, dtype, (), _settings.exclude,
                                                       prefix=f'{label}.', min_tokens=SMALL_CALL_TOKENS,
                                                       keep_stored=True, kind='text encoder')
    line = (f"{summary['fp8']} Linear layers of the {label} run their GEMMs in fp8 (recipe '{_settings.recipe}'"
            + (f", {summary['direct']} of them from their stored e4m3 weights with recipe 'current'"
               if summary['direct'] else '') + f", calls of {SMALL_CALL_TOKENS} tokens or more)")
    if formats:
        line += '; dequantized at load to ' + str(dtype).replace('torch.', '') + ': ' + ', '.join(
            f'{n} {fmt}' for fmt, n in formats.most_common())
    if summary['excluded']:
        line += f"; {summary['excluded']} excluded by exclude"
    if unfit:
        line += '; ' + _unfit_text(unfit, summary['direct'])
    if skipped:
        line += '; ' + _skipped_text(skipped)
    if not names:
        line = f'WARNING: the {label} has no stack of identical layers, so none of its Linear layers runs fp8'
    _print(line)
    return summary['fp8'] > 0


def prepare_model(model):
    """Converts a loaded model's Linear layers (before its adapter is built) and, with attention
    on, hooks its blocks. Called by train.py after load_diffusion_model()."""
    if _settings is None:
        return None
    target = model.fp8_target_model()
    classes = target_classes(model)
    keep = [re.compile(p) for p in getattr(model, 'fp8_keep_modules', ())]
    summary = convert(target, classes, model.model_config['dtype'], keep, outside=_settings.outside_blocks)
    if _settings.attention:
        _attention.hook_blocks(target, classes)
    if _settings.text_encoder:
        prepare_text_encoders(model)
    return summary


def prepare_text_encoders(model):
    """text_encoder = true: the encoders a run has in the training process (model.fp8_text_encoders()),
    and, for a model whose captions are encoded per batch by TextEncodingOnTheFly, the ones it loads
    at its first batch (utils/text_encoding.py calls prepare_text_encoder)."""
    from utils.text_encoding import encodes_text_in_loader
    encoders = list(model.fp8_text_encoders())
    if not encoders and not encodes_text_in_loader(model):
        warn_ignored(f"[{TABLE}] text_encoder is ignored: this run's text embeddings are cached "
                     "(cache_text_embeddings = true), so no text encoder runs during training")
        return
    for label, encoder in encoders:
        prepare_text_encoder(encoder, label, model.model_config['dtype'])


class _Block:
    __slots__ = ('name', 'calls')

    def __init__(self, name):
        # calls: {kind of pass (attention_pass): attention calls so far}
        self.name, self.calls = name, {}


class _Site:
    """One attention call site: a block, the call's place in it, and the call's kind."""

    def __init__(self, key, signature, device):
        self.key, self.signature, self.device = key, signature, device
        self.state = 'calibrating'
        self.module = None
        self.amax_fwd = None
        self.amax_bwd = None
        self.forward_seen = False
        # seen in a training step, where the gradient hooks measure the backward
        self.trained = False
        self.grad_seen = False
        self.ok = False
        # why TE could not run this site, once it could not
        self.error = None

    def record_forward(self, q, k, v, out):
        with torch.no_grad():
            qkv = torch.stack([q.detach().abs().amax(), k.detach().abs().amax(), v.detach().abs().amax()]).amax()
            amax = torch.stack([qkv.float(), torch.ones((), device=qkv.device),
                                out.detach().abs().amax().float()])
            self.amax_fwd = amax if self.amax_fwd is None else torch.maximum(self.amax_fwd, amax)
        self.forward_seen = True

    def record_backward(self, index, value):
        value = value.detach().float()
        if self.amax_bwd is None:
            self.amax_bwd = torch.zeros(3, device=value.device)
        self.amax_bwd[index] = torch.maximum(self.amax_bwd[index], value)

    def hook(self, q, k, v, out):
        """Gradient hooks that measure what the fp8 backward will see (calibration only)."""
        if not out.requires_grad:
            return
        self.grad_seen = True
        with torch.no_grad():
            v_norm = v.detach().float().norm(dim=-1).amax()

        def on_output_grad(grad, v_norm=v_norm):
            with torch.no_grad():
                self.record_backward(0, grad.abs().amax())
                # The softmax gradient P * (dO V^T - D) is at most 2 max|dO V^T|, which Cauchy-Schwarz
                # bounds by 2 max|dO_i| max|V_j| (row norms): a bound, which wastes a little of e5m2's range.
                self.record_backward(1, 2 * grad.float().norm(dim=-1).amax() * v_norm)

        def on_input_grad(grad):
            with torch.no_grad():
                self.record_backward(2, grad.abs().amax())

        out.register_hook(on_output_grad)
        for t in (q, k, v):
            if t.requires_grad:
                t.register_hook(on_input_grad)

    def ready(self):
        # Not on an eval pass alone: eval measures no backward, and a site switched on from it would
        # run its first training backward on TE's default scales of 1 (with 'auto' and buckets of
        # several lengths, a long eval batch before short training steps does exactly that).
        return self.forward_seen and self.trained and (self.amax_bwd is not None or not self.grad_seen)


class AttentionSites:
    def __init__(self):
        self.sites = {}
        self.stack = []
        self.hooked = 0
        # Set while a call runs: attention that TE or a fallback runs inside it (through the SDPA
        # replacement) is that call's own, not another site.
        self.running = False
        # Per (device, head_dim, query heads per key head): the reason padded MXFP8 calls are counted under where they do
        # not run, or None; and what their check found.
        self.padding_problems = {}
        self.padding_errors = {}

    def hook_blocks(self, target_model, classes):
        def enter(module, args, name):
            self.stack.append(_Block(name))

        def leave(module, args, output):
            if self.stack:
                self.stack.pop()

        for name, module in target_model.named_modules():
            if type(module).__name__ in classes:
                module.register_forward_pre_hook(lambda m, a, name=name: enter(m, a, name))
                module.register_forward_hook(leave, always_call=True)
                self.hooked += 1

    @staticmethod
    def _make_module(site):
        heads, kv_heads, head_dim, layout, mask_type, scale = site.signature[:6]
        with torch.cuda.device(site.device) if site.device.type == 'cuda' else contextlib.nullcontext():
            return _backend.make_attention(heads, kv_heads, head_dim, layout, mask_type, scale)

    def after_training_step(self):
        started = 0
        for site in self.sites.values():
            if site.state == 'calibrating' and site.ready():
                recipe = _backend.attention_recipe(_settings.attention_amax_history)
                site.module = self._make_module(site)
                with torch.cuda.device(site.device) if site.device.type == 'cuda' else contextlib.nullcontext():
                    _backend.prime_attention(site.module, recipe, site.amax_fwd, site.amax_bwd)
                site.state = 'active'
                started += 1
        if started:
            _print(f'{started} attention call sites finished their bf16 calibration step and run fp8 from the next '
                   'step on')

    def _skip(self, reason, q):
        _note(_attention_counts, reason, f'attention calls that run without fp8: {reason} (q {tuple(q.shape)}, '
                                         f'{q.dtype}); further ones are counted')

    def skip(self, reason, q, fallback):
        """fallback(), counting the call when it would otherwise have been a candidate."""
        if not (_disabled or _attention_disabled or _scope is None or self.running):
            self._skip(reason, q)
        return fallback()

    def run(self, layout, q, k, v, fallback, mask_type='no_mask', scale=None, kv_pack=None, cu_seqlens_q=None,
            cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None, post=None, observe=None):
        """The attention output: fp8 through TE where this call can take it, else fallback().

        post() turns TE's output into the layout fallback() returns; observe is the (q, k, v)
        fallback() computes from, when not these (the calibration hooks their gradients)."""
        if _disabled or _attention_disabled or _scope is None or self.running:
            return fallback()
        self.running = True
        try:
            out = self._run(layout, q, k, v, fallback, mask_type, scale, kv_pack, cu_seqlens_q, cu_seqlens_kv,
                            max_seqlen_q, max_seqlen_kv, observe)
        finally:
            self.running = False
        if isinstance(out, _Fp8Out):
            return post(out.value) if post is not None else out.value
        return out

    def _run(self, layout, q, k, v, fallback, mask_type, scale, kv_pack, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q,
             max_seqlen_kv, observe):
        if not self.stack:
            self._skip('calls outside the transformer blocks', q)
            return fallback()
        block = self.stack[-1]
        index = block.calls.get(_attention_pass, 0)
        block.calls[_attention_pass] = index + 1
        if _attention_pass is not None:
            index = (_attention_pass, index)
        reason = self._reason(layout, q, k, v)
        if not reason and _settings.attention_min_tokens:
            if layout == 'thd':
                length = max(int(max_seqlen_q), int(max_seqlen_kv))
            else:
                axis = 2 if layout == 'bhsd' else 1
                length = max(q.shape[axis], k.shape[axis])
            if length < _settings.attention_min_tokens:
                reason = 'sequences shorter than attention_min_tokens'
        # after the length: a call 'auto' runs bf16 for its length is not reported as a shape to fix
        if not reason and _settings.attention_recipe == 'mxfp8':
            reason, mask_type = self._mxfp8_call(layout, q, k, mask_type, cu_seqlens_q, cu_seqlens_kv)
        if reason:
            self._skip(reason, q)
            return fallback()
        heads, head_dim = (q.shape[1], q.shape[3]) if layout == 'bhsd' else (q.shape[-2], q.shape[-1])
        kv_heads = k.shape[1] if layout == 'bhsd' else k.shape[-2]
        signature = (heads, kv_heads, head_dim, self._te_layout(layout, q), mask_type, scale, q.dtype)
        key = (block.name, index, signature)
        site = self.sites.get(key)
        if site is None:
            site = self.sites[key] = _Site(key, signature, q.device)
            if _settings.attention_recipe == 'mxfp8':
                # per-block scales computed from the tensors: nothing to calibrate
                site.state = 'active'
        if site.state == 'calibrating':
            out = fallback()
            seen = observe if observe is not None else (q, k, v)
            site.record_forward(*seen, out)
            if _scope:
                site.trained = True
                site.hook(*seen, out)
            _attention_counts['bf16 calibration'] += 1
            return out
        if site.state == 'off':
            _attention_counts['sites where TE failed'] += 1
            return fallback()
        try:
            out = self._fp8(site, layout, q, k, v, kv_pack, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
        except Exception as error:
            if site.ok or isinstance(error, torch.OutOfMemoryError):
                raise
            site.state = 'off'
            site.error = f'{type(error).__name__}: {error}'
            _print(f'WARNING: attention in {block.name} (call {index}, {mask_type}, q {tuple(q.shape)}) cannot run '
                   f'in fp8 ({type(error).__name__}: {error}); it runs without fp8 from here on')
            _attention_counts['sites where TE failed'] += 1
            return fallback()
        site.ok = True
        _attention_counts['fp8'] += 1
        return _Fp8Out(out)

    def _reason(self, layout, q, k, v):
        if any(type(t) is not torch.Tensor for t in (q, k, v)):
            return 'tensor subclasses'
        if not all(_backend.device_ok(t) for t in (q, k, v)):
            return 'inputs not on the GPU'
        if not (q.dtype == k.dtype == v.dtype and q.dtype in HALF):
            return 'inputs that are not all bfloat16 / float16'
        d = q.shape[-1]
        if k.shape[-1] != d or v.shape[-1] != d:
            return 'different query and value head sizes'
        if d % 16 or d > 256:
            return f'head_dim {d}'
        heads = q.shape[1] if layout == 'bhsd' else q.shape[-2]
        kv_heads = k.shape[1] if layout == 'bhsd' else k.shape[-2]
        if heads % kv_heads:
            return 'query heads that are not a multiple of key heads'
        return None

    def _mxfp8_call(self, layout, q, k, mask_type, cu_seqlens_q=None, cu_seqlens_kv=None):
        """(why TE's MXFP8 attention cannot take a call or None, the mask type to run it with). TE's
        combine_and_quantize wants sequence lengths in multiples of 128 and head sizes in multiples of 32, and its
        backends take no packed (thd) input: a call of another length, with a padding mask or packed runs padded to the
        next multiple, with a query and a key padding mask."""
        if q.shape[-1] % MXFP8_ATTENTION_HEAD:
            return f'head_dim {q.shape[-1]} (attention_recipe mxfp8 needs a multiple of {MXFP8_ATTENTION_HEAD})', mask_type
        axis = 2 if layout == 'bhsd' else 1
        whole = layout != 'thd' and not (q.shape[axis] % MXFP8_ATTENTION_SEQUENCE or k.shape[axis] % MXFP8_ATTENTION_SEQUENCE)
        if mask_type == 'padding_causal' or (mask_type == 'causal' and not whole):
            return MXFP8_CAUSAL_REASON, mask_type
        if whole and mask_type != 'padding':
            return None, mask_type
        if layout == 'thd':
            for cu in _with_tokens(cu_seqlens_q, cu_seqlens_kv):
                offsets = _offsets(cu)
                longest = max((b - a for a, b in zip(offsets, offsets[1:])), default=0)
                if longest * (len(offsets) - 1) > MXFP8_PACKED_LIMIT * offsets[-1]:
                    return MXFP8_PACKED_REASON, mask_type
        return self._mxfp8_padding_problem(layout, q, k), 'padding'

    def _mxfp8_padding_problem(self, layout, q, k):
        """Why padded MXFP8 calls stay bf16, or None: TE's own tests of padded MXFP8 attention have queries and keys of
        one length and one mask, so before the first call of each head layout a small one is compared with PyTorch's."""
        heads, kv_heads = (q.shape[1], k.shape[1]) if layout == 'bhsd' else (q.shape[-2], k.shape[-2])
        key = (q.device, q.shape[-1], heads // kv_heads)
        if key not in self.padding_problems:
            try:
                error = self._padded_error(*key)
                problem = None if error < MXFP8_PADDING_LIMIT else f'a small padded call is {error:.0%} off'
            except torch.OutOfMemoryError:
                raise
            except Exception as failure:
                problem = f'{type(failure).__name__}: {failure}'
            if problem:
                # On whichever rank it happens, whose GPU may be the only one with it.
                print(f'[fp8] WARNING: padded MXFP8 attention (head_dim {key[1]}) does not work with the Transformer '
                      f'Engine on {q.device}{on_this_rank()} ({problem}); calls with padding or of a length that is not a '
                      f'multiple of {MXFP8_ATTENTION_SEQUENCE} run without fp8')
                self.padding_errors[key] = problem
                problem = MXFP8_PADDING_REASON
            self.padding_problems[key] = problem
        return self.padding_problems[key]

    def _padded_error(self, device, head_dim, ratio):
        """The largest relative error of the output and of each gradient of a padded MXFP8 call against PyTorch's."""
        generator = torch.Generator('cpu').manual_seed(0)
        lq, counts = 150, (1, 33, 200)
        longest = max(counts)
        # Not under a surrounding no_grad or inference mode (a preview, an eval pass), nor its autocast. The hooks take the
        # place of an activation checkpoint's: what is saved here is not the block's, whose recomputation has no check.
        with (torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False),
              torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)):
            keep = torch.arange(longest)[None] < torch.tensor(counts)[:, None]
            batch, keys = (i.to(device) for i in keep.nonzero(as_tuple=True))
            cu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32, device=device)

            def random(heads, length):
                return torch.randn(len(counts), heads, length, head_dim, generator=generator).to(device, torch.bfloat16)

            q, k, v = random(2 * ratio, lq), random(2, longest), random(2, longest)
            grad = random(2 * ratio, lq)
            site = _Site('padding check', (2 * ratio, 2, head_dim, 'bshd', 'padding', None, q.dtype), device)

            def step(run):
                leaves = [t.clone().requires_grad_() for t in (q, k, v)]
                out = run(*leaves)
                return [out.detach().float(), *(g.float() for g in torch.autograd.grad(out, leaves, grad))]

            got = step(lambda q, k, v: self._fp8(site, 'bhsd', q, k, v, (batch, keys, cu, longest), None, None, None, None))
            mask = keep[:, None, None].to(device)
            want = step(lambda q, k, v: _plain_attention(q, k, v, mask))
            # torch's maximum: Python's max() passes over a NaN that is not the first value
            return float(torch.stack([(g - w).norm() / w.norm() for g, w in zip(got, want)]).max())

    @staticmethod
    def _te_layout(layout, q):
        """The qkv_format TE runs a call in. Packed (thd) calls run padded (bshd) where TE has no
        fp8 backward for thd (before Blackwell, and with MXFP8)."""
        if layout == 'bhsd' or (layout == 'thd' and (_settings.attention_recipe == 'mxfp8' or not _backend.thd_ok(q))):
            return 'bshd'
        return layout

    def _fp8(self, site, layout, q, k, v, kv_pack, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
        recipe = _backend.attention_recipe(_settings.attention_amax_history, _settings.attention_recipe)
        if site.module is None:
            site.module = self._make_module(site)
        mask_type = site.signature[4]
        multiple = MXFP8_ATTENTION_SEQUENCE if _settings.attention_recipe == 'mxfp8' else 1
        if layout == 'thd' and site.signature[3] == 'bshd':
            return self._fp8_padded(site, recipe, mask_type, q, k, v, cu_seqlens_q, cu_seqlens_kv,
                                    _round_up(int(max_seqlen_q), multiple), _round_up(int(max_seqlen_kv), multiple))
        if layout == 'bhsd':
            qt, kt, vt = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        else:
            qt, kt, vt = q.contiguous(), k.contiguous(), v.contiguous()
        mask = None
        lq = qt.shape[1]
        if mask_type == 'padding' and layout != 'thd':
            # MXFP8's padding to a multiple: queries and keys of zeros, masked. (Its scales are shared by 32 consecutive
            # tokens, so what stands in the padding matters to the last real ones.)
            qt = _pad_to(qt, _round_up(lq, multiple))
        if kv_pack is None and mask_type == 'padding' and layout != 'thd':
            lk = kt.shape[1]
            kt, vt = (_pad_to(t, _round_up(lk, multiple)) for t in (kt, vt))
            mask = (_padded_after(lq, qt), _padded_after(lk, kt))
        if kv_pack is not None:
            # TE reads only how many keys each item keeps from a padding mask (the first ones), so
            # the kept keys are gathered to the front, as FlashAttention's varlen path does.
            batch, keys, cu_seqlens_kv, max_seqlen_kv = kv_pack
            b = qt.shape[0]
            max_seqlen_kv = _round_up(max_seqlen_kv, multiple)
            rows, mask_kv = _padding(cu_seqlens_kv, max_seqlen_kv, batch.shape[0])

            def gather(t):
                packed = t[batch, keys]
                full = packed.new_zeros((b * max_seqlen_kv, *packed.shape[1:])).index_copy(0, rows, packed)
                return full.view(b, max_seqlen_kv, *packed.shape[1:])

            kt, vt = gather(kt), gather(vt)
            mask = (_padded_after(lq, qt), mask_kv)
        out = _backend.run_attention(site.module, recipe, qt, kt, vt, mask_type, attention_mask=mask,
                                     cu_seqlens_q=cu_seqlens_q, cu_seqlens_kv=cu_seqlens_kv,
                                     max_seqlen_q=max_seqlen_q, max_seqlen_kv=max_seqlen_kv)
        out = out.view(*qt.shape[:-2], qt.shape[-2], vt.shape[-1])
        if layout != 'thd':
            out = out[:, :lq]
        return out.transpose(1, 2) if layout == 'bhsd' else out

    def _fp8_padded(self, site, recipe, mask_type, q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
        """A packed (total, H, D) call run as padded (B, S, H, D) with a query and a key padding
        mask; returns the packed output."""
        cu_seqlens_q, cu_seqlens_kv = _with_tokens(cu_seqlens_q, cu_seqlens_kv)
        rows_q, mask_q = _padding(cu_seqlens_q, max_seqlen_q, q.shape[0])
        rows_kv, mask_kv = _padding(cu_seqlens_kv, max_seqlen_kv, k.shape[0])
        b = cu_seqlens_q.shape[0] - 1

        def pad(t, rows, length):
            full = t.new_zeros((b * length, *t.shape[1:])).index_copy(0, rows, t)
            return full.view(b, length, *t.shape[1:])

        qp = pad(q, rows_q, max_seqlen_q)
        kp, vp = pad(k, rows_kv, max_seqlen_kv), pad(v, rows_kv, max_seqlen_kv)
        out = _backend.run_attention(site.module, recipe, qp, kp, vp, mask_type, attention_mask=(mask_q, mask_kv))
        return out.reshape(b * max_seqlen_q, q.shape[-2], v.shape[-1]).index_select(0, rows_q)


def _round_up(n, multiple):
    return -(-n // multiple) * multiple


def _pad_to(t, length):
    """t (B, S, H, D) with rows of zeros up to `length`; itself where it has them (F.pad would copy it)."""
    return t if t.shape[1] == length else F.pad(t, (0, 0, 0, 0, 0, length - t.shape[1]))


# The offsets of packed calls, which the blocks of a forward share: read back from the GPU once.
_packed_offsets = TensorCache()


def _offsets(cu_seqlens):
    return _packed_offsets.get(cu_seqlens, 'offsets', cu_seqlens.tolist)


def _with_tokens(cu_seqlens_q, cu_seqlens_kv):
    """The offsets without the samples that have neither queries nor keys (HunyuanVideo's padding segment of a caption
    that needs none): cuDNN would get a row that is all padding."""
    q, kv = _offsets(cu_seqlens_q), _offsets(cu_seqlens_kv)
    kept = [0, *(i for i in range(1, len(q)) if q[i] > q[i - 1] or kv[i] > kv[i - 1])]
    if len(kept) == len(q):
        return cu_seqlens_q, cu_seqlens_kv
    return tuple(_packed_offsets.get(cu, ('with tokens', tuple(kept)), lambda cu=cu: cu[torch.tensor(kept, device=cu.device)])
                 for cu in (cu_seqlens_q, cu_seqlens_kv))


def _padded_after(length, t):
    """The padding mask (B, 1, 1, S), True where padded, of t (B, S, H, D) whose first `length` rows are real."""
    mask = torch.zeros((t.shape[0], 1, 1, t.shape[1]), dtype=torch.bool, device=t.device)
    mask[..., length:] = True
    return mask


def _plain_attention(q, k, v, mask):
    # imported here: utils/attention.py imports this module
    from utils import attention
    return attention._plain_sdpa(q, k, v, mask, enable_gqa=q.shape[1] != k.shape[1])


def _padding(cu_seqlens, max_seqlen, total):
    """For packed sequences: the row of each packed token in the padded (B * max_seqlen) layout,
    and the padding mask (B, 1, 1, max_seqlen), True where padded, as TE takes it."""
    cu = cu_seqlens.long()
    lengths = cu[1:] - cu[:-1]
    b = lengths.shape[0]
    batch = torch.repeat_interleave(torch.arange(b, device=cu.device), lengths, output_size=total)
    rows = batch * max_seqlen + torch.arange(total, device=cu.device) - cu[:-1][batch]
    positions = torch.arange(max_seqlen, device=cu.device)
    mask = (positions[None, :] >= lengths[:, None]).view(b, 1, 1, max_seqlen)
    return rows, mask


class _Fp8Out:
    # TE's output, which post() turns into the fallback's layout once the call is done.
    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value


_attention = AttentionSites()


def sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, extra, fallback, mask_info):
    """For utils/attention.py's SDPA replacement: TE fp8 where the call fits. mask_info(attn_mask)
    gives the key padding of a mask (an object with .dense / .batch, .key) or the reason it is none."""
    if extra:
        return fallback()
    if dropout_p:
        return _attention.skip('attention dropout', query, fallback)
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return _attention.skip('inputs that are not 4-D', query, fallback)
    lq, lk = query.shape[2], key.shape[2]
    if key.shape[1] != query.shape[1] and not enable_gqa:
        return _attention.skip('different numbers of query and key heads', query, fallback)
    mask_type, keep = 'no_mask', None
    if is_causal:
        if attn_mask is not None or lq != lk:
            return _attention.skip('is_causal with a mask or different query and key lengths', query,
                                          fallback)
        mask_type = 'causal'
    elif attn_mask is not None:
        info = mask_info(attn_mask, query.shape[0], query.shape[1], lq, lk)
        if isinstance(info, str):
            return _attention.skip(info, query, fallback)
        if not info.dense:
            keep = (info.batch, info.key, info.cu_seqlens_k, int(info.max_seqlen_k))
            mask_type = 'padding'
    return _attention.run('bhsd', query, key, value, fallback, mask_type=mask_type, scale=scale, kv_pack=keep)


def dense(q, k, v, softmax_scale, causal, fallback):
    """(B, L, H, D) attention: TE fp8 where the call fits, else fallback()."""
    if not attention_enabled():
        return fallback()
    if causal and q.shape[1] != k.shape[1]:
        return _attention.skip('causal with different query and key lengths', q, fallback)
    return _attention.run('bshd', q, k, v, fallback, mask_type='causal' if causal else 'no_mask', scale=softmax_scale)


def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal, fallback,
           post=None, observe=None):
    """Packed (total, H, D) attention with flash-attn's varlen arguments: TE fp8 where it fits."""
    if not attention_enabled():
        return fallback()
    if causal and not torch.equal(cu_seqlens_q, cu_seqlens_k):
        return _attention.skip('causal with different query and key lengths', q, fallback)
    return _attention.run('thd', q, k, v, fallback, mask_type='padding_causal' if causal else 'padding',
                          scale=softmax_scale, cu_seqlens_q=cu_seqlens_q, cu_seqlens_kv=cu_seqlens_k,
                          max_seqlen_q=max_seqlen_q, max_seqlen_kv=max_seqlen_k, post=post, observe=observe)


def counts():
    return dict(_linear_counts), dict(_attention_counts)


def text_encoder_counts():
    return dict(_text_encoder_counts)


def reset(backend=None):
    """Back to the state of a fresh process (fp8 off), with `backend` as the TE wrapper."""
    global _settings, _backend, _disabled, _attention_disabled, _scope, _attention, _teacher_fp8, _teacher_depth
    global _attention_pass
    _settings, _backend, _disabled, _scope, _attention_pass = None, backend, 0, None, None
    _attention_disabled = 0
    _teacher_fp8, _teacher_depth = False, 0
    _attention = AttentionSites()
    reset_counts()


def reset_counts():
    _linear_counts.clear()
    _text_encoder_counts.clear()
    _teacher_counts.clear()
    _attention_counts.clear()
    _noted.clear()


def _world_size():
    return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1


def _gather(counter):
    total = collections.Counter(counter)
    if torch.distributed.is_initialized():
        gathered = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, dict(counter))
        total = collections.Counter()
        for c in gathered:
            total.update(c)
    return total


def report():
    """Prints, for all ranks together, how many Linear and attention calls ran fp8 and why the
    others did not."""
    if _settings is None:
        return
    for what, counter in (('Linear', _linear_counts), ('text encoder Linear', _text_encoder_counts),
                          ('teacher Linear', _teacher_counts), ('attention', _attention_counts)):
        if not {'text encoder Linear': _settings.text_encoder, 'teacher Linear': _settings.teacher}.get(what, True):
            continue
        if what == 'attention':
            if not _settings.attention_requested:
                continue
            # every rank takes part, also the ones whose GPU has no fp8 attention (mixed clusters)
            counter = collections.Counter(counter)
            if not _settings.attention:
                counter[NO_ATTENTION_RANK] += 1
        totals = _gather(counter)
        if what == 'attention' and totals[NO_ATTENTION_RANK] == _world_size():
            continue
        if not _is_main():
            continue
        fp8 = totals.pop('fp8', 0)
        if what in ('text encoder Linear', 'teacher Linear') and not fp8 and not totals:
            continue            # no call yet (the first batch has not come, or none runs in this process)
        padded = {align: totals.pop(f'fp8 calls padded to a multiple of {align} tokens', 0)
                  for align in sorted(set(ALIGNMENT.values()))}
        line = f'so far, all ranks: {fp8} {what} calls ran fp8'
        padded = [f'{n} of them padded to a multiple of {align} tokens' for align, n in padded.items() if n]
        if padded:
            line += f' ({", ".join(padded)})'
        if totals:
            line += '; without fp8: ' + ', '.join(f'{n} {reason}' for reason, n in totals.most_common())
        _print(line)
        # Only when no call came at all: calls that came and were skipped (too short for 'auto',
        # head_dim 64, ...) are listed above with their reason.
        if what == 'attention' and fp8 == 0 and not totals:
            _print('WARNING: no attention call reached fp8 attention: this model\'s attention does not go through '
                   'PyTorch SDPA or the flash-attn entry points it covers')
