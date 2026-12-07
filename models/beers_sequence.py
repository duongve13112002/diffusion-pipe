"""Token sequences of Beers / Cheers-V2: what the language model reads for each task, and how it reads it.

A sequence is text tokens and image blocks. Every image block is

    <|vision_start|> <time> <|image_pad|> x (H/32 * W/32) <|vision_end|>

and the language model sees the pads as one token per 2x2 patches of 16 px. This module builds, per sample:

    - the token ids, and which tokens the text loss trains,
    - the image blocks (where they are, their patch grid, what role they play),
    - the 3-row M-RoPE position ids,
    - the attention mask: causal, plus bidirectional inside one block's pads, plus (editing) the noisy copy of the
      target hidden from everything after it.

The layouts follow the Beers training code (ernie-research/Beers, data/transfusion/transfusion_task_encoder.py),
which the released checkpoints were trained with. Nothing here needs a GPU or a model.
"""

import random
from dataclasses import dataclass, field

import torch

from models.beers_modeling import BOI_ID, EOI_ID, IM_END_ID, IM_START_ID, IMG_PAD_ID, TIME_TOKEN_ID

# The generation instructions of the Beers task encoder (Apache-2.0, ernie-research/Beers).
GEN_INSTRUCTION_PROMPTS = [
    "请根据以下描述生成一张图片：",
    "根据下面的描述生成图片：",
    "生成图片：",
    "请画一张图：",
    "帮我生成一张图片：",
    "根据描述创建图像：",
    "请根据文字描述绘制图片：",
    "按照以下内容生成图片：",
    "生成一张符合描述的图片：",
    "请为以下内容创作一张图片：",
    "根据提示生成图像：",
    "图片生成：",
    "Generate an image based on the following description: ",
    "Create an image: ",
    "Please generate an image: ",
    "Draw an image based on: ",
    "Create a picture: ",
    "Generate: ",
    "Please draw: ",
    "Create an image from the description: ",
    "Generate a picture: ",
    "Please create an image based on: ",
]

# Roles of an image block.
REF = 'ref'
NOISE = 'noise'
CLEAN = 'clean'
UND = 'und'


@dataclass
class Block:
    """One image block of a sequence. `boi` is the index of <|vision_start|>; the <time> token is boi + 1, the pads
    boi + 2 ... boi + 1 + pads, and <|vision_end|> the index after the last pad."""
    kind: str
    boi: int
    grid: tuple  # raw patch grid (height, width) in units of 16 px
    twin: int = -1  # for a CLEAN copy of a target, the index of the NOISE block whose positions it shares
    time: bool = True  # whether the block has a <time> token (the Qwen layout of understanding images has none)

    @property
    def pads(self):
        return (self.grid[0] // 2) * (self.grid[1] // 2)

    @property
    def pad_start(self):
        return self.boi + 1 + self.time

    @property
    def eoi(self):
        return self.pad_start + self.pads


@dataclass
class Sequence:
    ids: list = field(default_factory=list)
    trained: list = field(default_factory=list)  # per token: the text loss predicts this token
    blocks: list = field(default_factory=list)

    def __len__(self):
        return len(self.ids)

    def add(self, ids, trained=False):
        self.ids.extend(ids)
        self.trained.extend([trained] * len(ids))

    def add_block(self, kind, grid, twin=-1, time=True):
        if grid[0] % 2 or grid[1] % 2:
            raise ValueError(f'an image of {grid[0]}x{grid[1]} patches of 16 px does not fill 2x2 merges: its sides '
                             'must be multiples of 32 px')
        block = Block(kind, len(self.ids), tuple(grid), twin, time)
        self.blocks.append(block)
        self.add([BOI_ID] + [TIME_TOKEN_ID] * time + [IMG_PAD_ID] * block.pads + [EOI_ID])
        return len(self.blocks) - 1


class Encoder:
    """Tokenizer fragments the layouts need, encoded once."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.nl = self.encode('\n')
        self.user = self.encode('user')
        self.assistant = self.encode('assistant')

    def encode(self, text):
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def header(self, role):
        return [IM_START_ID] + (self.user if role == 'user' else self.assistant) + self.nl

    def switch(self, role):
        """Close the turn before and open `role`'s."""
        return [IM_END_ID] + self.nl + self.header(role)


def resolve_instruction(setting, rng=random):
    """The instruction placed before a T2I prompt. setting: False / None (none), True (one of the Beers
    instructions, drawn at random), or a string (that one)."""
    if setting is None or setting is False:
        return ''
    if setting is True:
        return rng.choice(GEN_INSTRUCTION_PROMPTS)
    return str(setting)


def generation(enc, prompt, grid, instruction='', cfg_drop=False, struct=None):
    """Text to image. With cfg_drop the whole sequence is the bare image block (no chat tokens, no prompt)."""
    seq = Sequence()
    if not cfg_drop:
        seq.add([IM_START_ID] + enc.user + enc.nl)
        if instruction:
            seq.add(enc.encode(instruction))
        seq.add(enc.encode(prompt))
        seq.add([IM_END_ID] + enc.nl + [IM_START_ID] + enc.assistant + enc.nl)
        if struct:
            seq.add(enc.encode(f'<think>\n{struct}\n</think>\n'))
    seq.add_block(NOISE, grid)
    if not cfg_drop:
        seq.add([IM_END_ID])
    return seq


def editing(enc, items, target_grid, cfg_drop=False, clean_copy=True):
    """Image editing with one target. items: the user side in order, each ('text', str) or ('image', grid) (a
    reference). The target is written twice: a noisy copy the model denoises and a clean copy later turns read.
    clean_copy=False (sampling) leaves the clean copy and the closing token out: nothing after the noisy copy can reach it."""
    seq = Sequence()
    if cfg_drop:
        for kind, value in items:
            if kind == 'image':
                seq.add_block(REF, value)
        noise = seq.add_block(NOISE, target_grid)
        if clean_copy:
            seq.add_block(CLEAN, target_grid, twin=noise)
        return seq
    seq.add([IM_START_ID] + enc.user + enc.nl)
    for kind, value in items:
        if kind == 'image':
            seq.add_block(REF, value)
        elif value:
            seq.add(enc.encode(value))
    seq.add([IM_END_ID] + enc.nl + [IM_START_ID] + enc.assistant + enc.nl)
    noise = seq.add_block(NOISE, target_grid)
    if clean_copy:
        seq.add_block(CLEAN, target_grid, twin=noise)
        seq.add([IM_END_ID])
    return seq


def conversation(enc, fragments, max_length=None, time=True):
    """Image understanding and chat. fragments: (kind, value, assistant) in order: kind 'text' (a string) or 'image'
    (a patch grid); assistant False for the user side (no loss), True for the answer (the loss). Role headers
    are inserted wherever the side changes, as the Beers task encoder does for fragments without a chat template.
    The <|im_end|> that closes the whole conversation is trained when it ends on the assistant side.
    time: the images carry a <time> token (the pretraining layout, with bidirectional attention inside an image); false
    is the plain Qwen3-VL layout (no <time> token, causal attention) of the supervised fine-tuning stage."""
    seq = Sequence()
    role = None
    for kind, value, assistant in fragments:
        if kind == 'text' and not value:
            continue
        want = 'assistant' if assistant else 'user'
        if kind == 'image':
            extra = 1 + time + (value[0] // 2) * (value[1] // 2) + 1
            opener = [] if role == want else (enc.header(want) if role is None else enc.switch(want))
            if max_length is not None and len(seq) + len(opener) + extra + 1 > max_length:
                break
            seq.add(opener)
            role = want
            seq.add_block(UND, value, time=time)
            continue
        opener = [] if role == want else (enc.header(want) if role is None else enc.switch(want))
        ids = enc.encode(value)
        if max_length is not None:
            room = max_length - len(seq) - len(opener) - 1
            if room <= 0:
                break
            ids = ids[:room]
        seq.add(opener)
        role = want
        seq.add(ids, trained=assistant)
    if role is not None:
        seq.add([IM_END_ID], trained=role == 'assistant')
    return seq


def text_chunks(enc, text, max_length):
    """Plain text pretraining: no chat template, the text cut into chunks of at most max_length tokens each ending
    in a trained <|im_end|>."""
    ids = enc.encode(text)
    step = max_length - 1
    out = []
    for start in range(0, max(len(ids), 1), step):
        seq = Sequence()
        seq.add(ids[start:start + step], trained=True)
        seq.add([IM_END_ID], trained=True)
        out.append(seq)
    return out


def position_ids(seq):
    """M-RoPE positions [3, L]. Text advances all three rows together; an image's pads take (t, h, w) = offset + their
    (0, row, column) in the merged grid, after which the position moves on by the grid's longest side. The clean copy of
    an edit target repeats its noisy twin's positions and does not advance the position."""
    n = len(seq)
    pos = torch.zeros(3, n, dtype=torch.long)
    p = 0
    i = 0
    starts = {block.boi: block for block in seq.blocks}
    while i < n:
        block = starts.get(i)
        if block is None:
            pos[:, i] = p
            p += 1
            i += 1
            continue
        end = block.eoi
        if block.kind == CLEAN and block.twin >= 0:
            twin = seq.blocks[block.twin]
            pos[:, block.boi:end + 1] = pos[:, twin.boi:twin.eoi + 1]
            i = end + 1
            continue
        pos[:, i] = p
        if block.time:
            pos[:, i + 1] = p + 1
        p += 1 + block.time
        rows, cols = block.grid[0] // 2, block.grid[1] // 2
        r = torch.arange(rows).repeat_interleave(cols)
        c = torch.arange(cols).repeat(rows)
        pos[0, block.pad_start:end] = p
        pos[1, block.pad_start:end] = p + r
        pos[2, block.pad_start:end] = p + c
        p += max(1, rows, cols)
        pos[:, end] = p
        p += 1
        i = end + 1
    return pos


def attention_mask(seq):
    """Boolean [L, L], True where a query row may attend to a key column: causal, the pads of one block see each
    other, and no query after the NOISE block of an edit target (the one with a clean copy) sees any of it."""
    n = len(seq)
    mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
    copied = {block.twin for block in seq.blocks if block.kind == CLEAN and block.twin >= 0}
    for index, block in enumerate(seq.blocks):
        a, b = block.pad_start, block.eoi
        if block.time:
            mask[a:b, a:b] = True
        if index in copied:
            mask[b + 1:, block.boi:b + 1] = False
    return mask


def ce_labels(seq):
    """Next-token targets [L] (-100 where there is no loss): position i predicts token i + 1 when that token is trained."""
    n = len(seq)
    ids = torch.tensor(seq.ids, dtype=torch.long)
    trained = torch.tensor(seq.trained, dtype=torch.bool)
    labels = torch.full((n,), -100, dtype=torch.long)
    if n > 1:
        labels[:-1] = torch.where(trained[1:], ids[1:], torch.full_like(ids[1:], -100))
    return labels
