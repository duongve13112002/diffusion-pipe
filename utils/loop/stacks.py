"""Where the blocks of each model are, and what a loop has to know of them.

A Stack is one list of blocks of a model that run one after another with the same inputs. `condition` names the argument of the
block's forward that carries the timestep (in the pipelines and in ComfyUI, which call it differently in a few models): the
embedding that tells the passes of a block without LoRAs apart is added to it. A block that holds its modulation offsets
itself (`own`) keeps those for every pass instead, which is the same thing.

`state` are the entries of the pipeline layer's output tuple the block changes, its hidden states.
"""

import dataclasses
from collections.abc import Callable

from torch import nn


def _linear_width(*names):
    """The input width of the first Linear below one of these submodules: the width of the condition they read."""
    def size(block):
        for name, module in block.named_modules():
            if any(part in name.split('.') for part in names) and isinstance(module, nn.Linear):
                return module.in_features
        raise ValueError(f'[loop]: no Linear named {" / ".join(names)} in {type(block).__name__}')
    return size


def _times_width(count, name):
    """`count` tensors as wide as the hidden states, which the Linear `name` reads."""
    return lambda block: count * block.get_submodule(name).in_features


@dataclasses.dataclass(frozen=True)
class Stack:
    name: str
    path: str                       # of the ModuleList from the pipeline object
    state: tuple = (0,)
    condition: tuple = ()           # possible names of the argument
    width: Callable | None = None   # block -> how many numbers the condition holds a sample
    own: tuple = ()                 # tensors every pass keeps its own of, LoRA or not
    hook: bool = True               # False: the pipeline's layer adds the embedding itself (MOSS-Image)
    offset: str | None = None       # the stack whose blocks come first in the model's numbering of all of them
    fixed_last: bool = False        # the last block is built differently and has to stay the last

    @property
    def root(self):
        return self.path.split('.')[0]

    def get(self, pipeline):
        blocks = pipeline
        for part in self.path.split('.'):
            blocks = getattr(blocks, part)
        if blocks is None:
            return []
        return list(blocks.values()) if isinstance(blocks, nn.ModuleDict) else list(blocks)

    def put(self, pipeline, blocks):
        *parents, last = self.path.split('.')
        owner = pipeline
        for part in parents:
            owner = getattr(owner, part)
        before = getattr(owner, last)
        if isinstance(before, nn.ModuleDict):
            setattr(owner, last, nn.ModuleDict({f'block{i}': b for i, b in enumerate(blocks)}))
        else:
            setattr(owner, last, nn.ModuleList(blocks))


class IrisHalf(Stack):
    """The two kinds of blocks of an Iris, which lie in one list: cfg.dual_depth says where the second begins."""

    def _halves(self, pipeline):
        blocks, split = list(pipeline.transformer.blocks), pipeline.transformer.cfg.dual_depth
        return blocks[:split], blocks[split:]

    def get(self, pipeline):
        return self._halves(pipeline)[self.name == 'single']

    def put(self, pipeline, blocks):
        double, single = self._halves(pipeline)
        double, single = (double, list(blocks)) if self.name == 'single' else (list(blocks), single)
        transformer = pipeline.transformer
        # The last block leaves out its text half (models/iris.py): that is of the place, not of the block.
        without_text = getattr(transformer.blocks[-1], 'text_out', True) is False
        transformer.blocks = nn.ModuleList(double + single)
        transformer.cfg.dual_depth, transformer.cfg.depth = len(double), len(double) + len(single)
        if without_text:
            for block in transformer.blocks:
                block.text_out = True
            transformer.blocks[-1].text_out = False


TEMB = ('temb', 'c', 'vec', 'global_cond', 'adaln_input')
_adaln = _linear_width('adaLN_modulation', 'adaln_modulation', 'adaln_proj')
_norm1 = _linear_width('norm1')
_nextdit = (Stack('layers', 'diffusion_model.layers', condition=('adaln_input',), width=_adaln),)
_ideogram = _nextdit
_minimax = (Stack('blocks', 'diffusion_model.blocks', condition=('t_emb',), width=_adaln),)
_predict2 = (Stack('blocks', 'transformer.blocks', condition=('emb_B_T_D',),
                   width=_linear_width('adaln_modulation_self_attn')),)

STACKS = {
    'z_image': _nextdit,
    'lumina_2': (Stack('layers', 'transformer.layers', condition=('adaln_input',), width=_adaln),),
    'omnigen2': (Stack('layers', 'transformer.layers', condition=('temb',), width=_norm1),),
    'krea2': (Stack('blocks', 'diffusion_model.blocks', own=('mod.lin',)),),
    'ernie_image': (Stack('layers', 'diffusion_model.layers', condition=('temb',), width=_times_width(6, 'self_attention.to_q')),),
    'ideogram4': _ideogram,
    'ideogram46': _ideogram,
    'flux': (Stack('double', 'transformer.transformer_blocks', (0, 1), TEMB, _norm1),
             Stack('single', 'transformer.single_transformer_blocks', (0, 1), TEMB, _linear_width('norm'))),
    # The modulation is made once for all blocks: what a block receives is its shifts, scales and gates.
    'flux2': (Stack('double', 'diffusion_model.double_blocks', (0, 1), ('vec',), _times_width(12, 'img_attn.qkv')),
              Stack('single', 'diffusion_model.single_blocks', (0,), ('vec',), _times_width(3, 'linear1'))),
    # A block takes its modulation by its number from a table for all of them.
    'chroma': (Stack('double', 'transformer.double_blocks', (0, 1), ('distill_vec', 'vec'), _times_width(12, 'img_attn.qkv')),
               Stack('single', 'transformer.single_blocks', (0,), ('distill_vec', 'vec'), _times_width(3, 'linear1'))),
    'auraflow': (Stack('double', 'transformer.joint_transformer_blocks', (0, 1), TEMB, _norm1),
                 Stack('single', 'transformer.single_transformer_blocks', (0,), TEMB, _norm1)),
    'hidream': (Stack('double', 'transformer.double_stream_blocks', (0, 1), ('adaln_input',), _adaln),
                Stack('single', 'transformer.single_stream_blocks', (0,), ('adaln_input',), _adaln, offset='double')),
    'hunyuan_image': (Stack('double', 'transformer.double_blocks', (0, 1), ('vec',), _linear_width('img_mod')),
                      Stack('single', 'transformer.single_blocks', (0,), ('vec',), _linear_width('modulation'))),
    'qwen_image': (Stack('blocks', 'transformer.transformer_blocks', (0, 1), ('temb',), _linear_width('img_mod')),),
    'qwen_image21': (Stack('blocks', 'diffusion_model.transformer_blocks', (0,), ('mod',), _times_width(8, 'attn.to_q')),),
    'sd3': (Stack('blocks', 'transformer.transformer_blocks', (0, 3), TEMB, _norm1, fixed_last=True),),
    'wan': (Stack('blocks', 'transformer.blocks', own=('modulation',)),),
    'hunyuan_video': (Stack('double', 'transformer.double_blocks', (0, 1), ('vec',), _linear_width('img_mod')),
                      Stack('single', 'transformer.single_blocks', (0,), ('vec',), _linear_width('modulation'))),
    'hunyuan_video_15': (Stack('double', 'diffusion_model.double_blocks', (0, 1), ('vec',), _linear_width('img_mod')),),
    'ltx_video': (Stack('blocks', 'transformer.transformer_blocks', own=('scale_shift_table',)),),
    'ltx2': (Stack('blocks', 'diffusion_model.transformer_blocks', (0, 1),
                   own=('scale_shift_table', 'audio_scale_shift_table', 'prompt_scale_shift_table', 'audio_prompt_scale_shift_table',
                        'scale_shift_table_a2v_ca_audio', 'scale_shift_table_a2v_ca_video')),),
    'cosmos': (Stack('blocks', 'transformer.blocks', condition=('emb_B_D',), width=_adaln),),
    'cosmos_predict2': _predict2,
    'anima': _predict2,
    'anima_refiner': _predict2,
    'minimax_h3': _minimax,
    'minimax_h3_image': _minimax,
    'p_h3_image': _minimax,
    'moss_image': (Stack('layers', 'diffusion_model.layers', condition=('mod',), width=_times_width(6, 'proj.q'), hook=False),),
    # Time is a token of the sequence: the embedding goes on the hidden states.
    'beers': (Stack('layers', 'transformer.lm.layers', condition=('x',), width=_times_width(1, 'self_attn.q_proj')),),
    'iris': (IrisHalf('double', 'transformer.blocks', (0, 1), own=('adaln_img.bias', 'adaln_txt.bias')),
             IrisHalf('single', 'transformer.blocks', (0, 1), own=('adaln.bias',), offset='double'),
             Stack('pixel', 'transformer.pixel_blocks', (0,), ('cond',), _linear_width('adaln'))),
}

# Models without a list of equal blocks.
NOT_LOOPED = {
    'sdxl': "SDXL is a UNet: its down and up layers pass each other skip connections and differ in width and resolution, so none "
            'of them can run in the place of another',
}


def canonical(model_type):
    return str(model_type).replace('-', '_')


def stacks_of(model_type):
    """The stacks of a model type, empty for one that cannot loop."""
    return STACKS.get(canonical(model_type), ())
