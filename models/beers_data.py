"""What a Beers training step is fed: conversation sources, and the assembly of a batch (token sequence, noisy pixels,
targets and loss weights) for the three kinds of micro-batch the model trains on:

    gen   text to image: a prompt, one image the model denoises
    edit  image editing: reference images and an instruction, one target image the model denoises
    conv  image understanding and chat: images and text in, the answer's tokens trained (also plain text)

Everything here is plain tensors and python, so it runs without a GPU or the model. The randomness of a step (the noise
level, the noise, the dropped prompts) is all drawn in build_*; the shapes of the targets depend on the data alone,
because pipeline stages other than the first build the same batch only to learn the label's shapes.
"""

import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from utils.media_ahead import decode_ahead
from utils.broken_media import MAX_BROKEN_IN_A_ROW, BrokenMedia, read_or_find_broken
from utils.table_source import open_media

from models import beers_sequence as bs
from models.beers_modeling import (SIGMA_MIN, pixels_to_tokens, tokens_to_vit_input)

PAD_ID = 151643
IMAGE_TAG = '<image>'
NOISE_REF_TOKENS = 256
NOISE_MAX_SCALE = 4.0
SIGMA_LOSS_FLOOR = 0.05
GRID_STEPS = 1000
DEFAULT_UND_MAX_PIXELS = 4194304

USER_ROLES = {'user', 'human'}
ASSISTANT_ROLES = {'assistant', 'gpt', 'bot'}


def smart_resize(height, width, factor=32, min_pixels=50176, max_pixels=1048576):
    """Qwen's smart_resize: both sides rounded to a multiple of `factor`, the area inside [min_pixels, max_pixels]."""
    if min(height, width) < 1:
        raise ValueError(f'an image of {width}x{height} pixels')
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    return h, w


def load_image(path, min_pixels, max_pixels):
    """The image at `path` (RGB, transparency dropped) resized with smart_resize: uint8 [3, H, W]."""
    with Image.open(open_media(path)) as img:
        img = img.convert('RGB')
        h, w = smart_resize(img.height, img.width, 32, min_pixels, max_pixels)
        if (h, w) != (img.height, img.width):
            img = img.resize((w, h), Image.BICUBIC)
        data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    return data.view(h, w, 3).permute(2, 0, 1).contiguous()


@dataclass
class DataSettings:
    """The [model] keys that shape what the data side builds."""
    und_min_pixels: int = 50176
    und_max_pixels: int = DEFAULT_UND_MAX_PIXELS
    max_length: int = 8192
    text_chunk_chars: int = 8192


def _split_images(content, images_available):
    """Pieces of a message: ('text', str) and ('image', None), by the <image> placeholders in it."""
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(('text', part))
            elif part.get('type') == 'text':
                pieces.append(('text', part.get('text', '')))
            elif part.get('type') in ('image', 'image_url'):
                pieces.append(('image', None))
            else:
                raise ValueError(f'unknown content part {part!r}')
        return pieces
    pieces = []
    for n, chunk in enumerate(str(content).split(IMAGE_TAG)):
        if n:
            pieces.append(('image', None))
        if chunk:
            pieces.append(('text', chunk))
    return pieces


def parse_row(row, where):
    """A conversation row -> ('chat', [(kind, value, assistant)], image paths) or ('text', text).

    Accepted rows: {"text": ...}; {"images": [...], "conversations" | "messages": [{"role" | "from": ..., "content" |
    "value": ...}, ...]} with <image> in the content where an image goes (images without a placeholder go in front of the
    first user message)."""
    if 'text' in row and not any(k in row for k in ('conversations', 'messages')):
        return 'text', str(row['text'])
    messages = row.get('conversations', row.get('messages'))
    if not isinstance(messages, list) or not messages:
        raise ValueError(f'{where}: a row needs "text", or "conversations" (a list of messages)')
    images = list(row.get('images') or ([row['image']] if row.get('image') else []))
    fragments = []
    used = 0
    for number, message in enumerate(messages):
        role = str(message.get('role', message.get('from', ''))).lower()
        content = message.get('content', message.get('value', ''))
        if role in USER_ROLES:
            assistant = False
        elif role in ASSISTANT_ROLES:
            assistant = True
        else:
            raise ValueError(f'{where}: message {number} has the role {role!r}; expected user/human or assistant/gpt')
        for kind, value in _split_images(content, images):
            if kind == 'image':
                if assistant:
                    raise ValueError(f'{where}: an <image> in an assistant message: the answers of understanding data '
                                     'are text')
                used += 1
            fragments.append((kind, value, assistant))
    placeholders = sum(1 for kind, _, _ in fragments if kind == 'image')
    if placeholders == 0 and images:
        first = next((i for i, f in enumerate(fragments) if not f[2]), 0)
        fragments[first:first] = [('image', None, False)] * len(images)
        placeholders = len(images)
    if placeholders != len(images):
        raise ValueError(f'{where}: {placeholders} <image> placeholders but {len(images)} images')
    if not any(assistant and kind == 'text' and value for kind, value, assistant in fragments):
        raise ValueError(f'{where}: no assistant text to train on')
    return 'chat', fragments, images


class ConversationBucket:
    """A [[directory]] with `conversations = "file.jsonl"`: image understanding and text data. Stands in for the
    bucket of a size-bucketed image directory in utils/dataset.py's Dataset: batches of micro_batch_size rows. Rows with
    images and rows of plain text may share a batch; the sequences are padded to the longest.

    The workers read a row, decode and resize its images (uint8) and hand over the fragments; the tokens are built by the
    model's prepare_inputs, where the tokenizer is."""

    # The DataLoader / Dataset interface of ConcatenatedBatchedDataset that Dataset reads.
    fill_report = None
    mask_shape = (1, 1)
    augments_pixels = False
    size_bucket = (0, 0, 1)

    def __init__(self, directory_config, dataset_config, settings: DataSettings, model_name='beers'):
        self.settings = settings
        self.directory_config = directory_config
        self.name = directory_config['conversations']
        path = Path(self.name)
        if not path.is_file():
            raise FileNotFoundError(f'conversations = {self.name!r} is not a file')
        root = directory_config.get('path')
        self.root = Path(root) if root else path.parent
        self.path = path
        self.offsets = []
        with open(path, 'rb') as f:
            position = 0
            for line in f:
                if line.strip():
                    self.offsets.append(position)
                position += len(line)
        if not self.offsets:
            raise ValueError(f'{path} has no rows')
        self.num_repeats = float(directory_config.get('num_repeats', dataset_config.get('num_repeats', 1)))
        self.nominal_size = float(directory_config.get('nominal_size', math.sqrt(settings.und_max_pixels)))
        self.pixels_needed = True
        # {entry: why} of the conversations with a picture that cannot be decoded.
        self.broken = {}
        self.post_init_called = False
        # Row i of the source: (line, character window of the text rows).
        self.entries = self._entries()

    def _entries(self):
        entries = []
        chunk = self.settings.text_chunk_chars
        for line, offset in enumerate(self.offsets):
            row = self._read(offset)
            if 'text' in row and not any(k in row for k in ('conversations', 'messages')):
                length = len(str(row['text']))
                for start in range(0, max(length, 1), chunk):
                    entries.append((line, start))
            else:
                parse_row(row, f'{self.path} line {line + 1}')
                entries.append((line, None))
        return entries

    def _read(self, offset):
        with open(self.path, 'rb') as f:
            f.seek(offset)
            return json.loads(f.readline())

    def post_init(self, global_batch_size, global_batch_size_image, data_parallel_rank, data_parallel_world_size,
                  batch_fill=None):
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_world_size = data_parallel_world_size
        sizes = global_batch_size_image
        if None in sizes:
            self.global_batch_size = sizes[None]
        else:
            self.global_batch_size = min(sizes.items(), key=lambda item: abs(item[0] - self.nominal_size))[1]
        assert self.global_batch_size % data_parallel_world_size == 0
        self.batch_size = self.global_batch_size // data_parallel_world_size
        order = list(range(len(self.entries)))
        # As an image directory repeats its rows: int(rows * num_repeats) of them, the list read round again.
        order = [order[i % len(order)] for i in range(max(1, int(len(order) * self.num_repeats)))]
        random.Random(0).shuffle(order)
        usable = len(order) // self.global_batch_size * self.global_batch_size
        if usable == 0 and int(os.environ.get('RANK', 0)) == 0:
            print(f'WARNING: {self.name} has {len(order)} rows, fewer than one global batch of {self.global_batch_size}: '
                  'it is dropped')
        self.order = order[:usable]
        self.post_init_called = True

    def __len__(self):
        assert self.post_init_called
        return len(self.order) // self.global_batch_size

    def set_epoch(self, epoch):
        pass

    # Conversations ask about their pictures: those are not references to draw from.
    has_references = False

    def set_pixels_needed(self, needed):
        self.pixels_needed = needed

    def _is_static(self):
        return True

    def __getitem__(self, idx):
        assert self.post_init_called
        start = idx * self.global_batch_size + self.data_parallel_rank * self.batch_size
        first = [self.order[i] for i in range(start, start + self.batch_size)]
        with_pictures = [index for index in first if index not in self.broken and self.entries[index][1] is None]
        ready = {}
        for index, result in decode_ahead(self.sample, with_pictures):
            ready.setdefault(index, []).append(result)
        return [self._readable_sample(i, ready) for i in range(start, start + self.batch_size)]

    def _readable_sample(self, position, ready):
        """The sample at `position` of the order, or the next one whose pictures can all be decoded. `ready` holds what
        decode_ahead gave for some of them."""
        found = 0
        for step in range(len(self.order)):
            index = self.order[(position + step) % len(self.order)]
            if index in self.broken:
                continue
            try:
                if not ready.get(index):
                    return self.sample(index)
                sample, error = ready[index].pop()
                if error is not None:
                    raise error
                return sample
            except BrokenMedia as broken:
                self.broken[index] = str(broken)
                found += 1
                print(f'WARNING: {broken}. It cannot be decoded, so another conversation takes its place. Replace or '
                      'remove the file.', flush=True)
            if found == MAX_BROKEN_IN_A_ROW:
                break
        raise RuntimeError(f'{self.path}: no conversation left whose pictures can be decoded, after {found} more that '
                           f'cannot, the last one {list(self.broken.values())[-1]}. Is the directory still there?')

    def sample(self, index):
        line, start = self.entries[index]
        where = f'{self.path} line {line + 1}'
        row = self._read(self.offsets[line])
        kind, *rest = parse_row(row, where) if start is None else ('text', str(row['text']))
        out = {'mask': None, 'caption': '', 'image_spec': (str(self.path), line),
               '_vae_pixels': torch.zeros(1, dtype=torch.uint8)}
        if kind == 'text':
            text = rest[0] if start is None else rest[0][start:start + self.settings.text_chunk_chars]
            out['conversation'] = {'text': text}
            return out
        fragments, paths = rest
        images, sizes = [], []
        low, high = self.settings.und_min_pixels, self.settings.und_max_pixels
        for relative in paths:
            file = Path(relative)
            file = file if file.is_absolute() else self.root / file
            # Decoded where only the size is needed as well: every pipeline stage has to see alike which pictures are broken.
            image = read_or_find_broken(lambda: load_image(file, low, high), [(None, str(file))])
            sizes.append(tuple(image.shape[-2:]))
            images.append(image if self.pixels_needed else None)
        out['conversation'] = {'fragments': fragments, 'images': images, 'sizes': sizes}
        return out


@dataclass
class BuildSettings:
    """What the batch builder reads from [model]."""
    instruction: object = True
    cfg_drop_rate: float = 0.1
    editing_cfg_drop_rate: float = 0.1
    diff_weight: float = 1.0
    edit_weight: float = 1.0
    sigma_mean: float = 0.8
    sigma_std: float = 0.8
    und_time_token: bool = True
    max_length: int = 8192
    noise_ref_tokens: int = NOISE_REF_TOKENS
    noise_max_scale: float = NOISE_MAX_SCALE


def draw_sigmas(count, settings, quantile=None, generator=None):
    """sigma = sigmoid(mean + std * eps) with eps ~ N(0, 1) (Beers' shift_logit_norm with its two numbers, sigma =
    sigmoid(0.8 - 0.8 eps) as eps is symmetric), clamped to [SIGMA_MIN, 1]. With `quantile` (an evaluation pass) every
    image gets the sigma at that quantile of the distribution."""
    if quantile is not None:
        eps = torch.distributions.Normal(0.0, 1.0).icdf(torch.full((count,), float(quantile)))
    else:
        eps = torch.randn(count, generator=generator)
    return torch.sigmoid(settings.sigma_mean + settings.sigma_std * eps).clamp(SIGMA_MIN, 1.0)


def noise_scale(raw_patches, settings):
    return min(math.sqrt(raw_patches / settings.noise_ref_tokens), settings.noise_max_scale)


def grid_sigma(sigma):
    """The sigma of the 1000-step training grid nearest to `sigma`, which is the one the loss weight reads."""
    index = min(max(round((1.0 - sigma) * GRID_STEPS / (1.0 - SIGMA_MIN)), 0), GRID_STEPS - 1)
    return 1.0 - index * (1.0 - SIGMA_MIN) / GRID_STEPS


def to_unit(pixels_u8):
    """uint8 [3, H, W] -> float32 in [-1, 1]."""
    return pixels_u8.float() / 127.5 - 1.0


@dataclass
class Item:
    """One sample of a micro-batch: its sequence, the pixels of each of its image blocks and what it trains."""
    seq: object
    pixels: list = field(default_factory=list)   # per block, [h*w, 768] in the ViT's merge-block order
    times: list = field(default_factory=list)    # per block: sigma * 1000, 0 for a clean one, -1 without a <time> token
    gen: int = -1                                # the NOISE block, or -1
    x0: object = None                            # [h*w, 768] clean target in raster order
    weights: object = None                       # [h*w] loss weight of each target token


def image_block(image_u8, noisy=None):
    """(vit rows, raster tokens, grid) of an image: noisy = (sigma, scale) draws the noisy version."""
    height, width = image_u8.shape[-2:]
    h, w = height // 16, width // 16
    x0 = pixels_to_tokens(to_unit(image_u8)[None])
    if noisy is None:
        return tokens_to_vit_input(x0, h, w), x0[0], (h, w)
    sigma, scale = noisy
    eps = torch.randn_like(x0)
    xt = (1.0 - sigma) * x0 + sigma * scale * eps
    return tokens_to_vit_input(xt, h, w), x0[0], (h, w)


def target_weights(sigma, count, weight, device=None):
    """Loss weight of each token of a target: weight / (max(sigma_grid, 0.05)^2 * count), zero where sigma is 0 or 1."""
    if not 0.0 < sigma < 1.0:
        return torch.zeros(count, device=device)
    floor = max(grid_sigma(sigma), SIGMA_LOSS_FLOOR)
    return torch.full((count,), weight / (floor * floor * count), device=device)


def generation_item(enc, image_u8, caption, settings, sigma, rng):
    height, width = image_u8.shape[-2:]
    grid = (height // 16, width // 16)
    drop = rng.random() < settings.cfg_drop_rate
    instruction = bs.resolve_instruction(settings.instruction, rng)
    seq = bs.generation(enc, caption, grid, instruction=instruction, cfg_drop=drop)
    rows, x0, _ = image_block(image_u8, (sigma, noise_scale(grid[0] * grid[1], settings)))
    weights = target_weights(sigma, x0.shape[0], settings.diff_weight, x0.device)
    return Item(seq, [rows], [sigma * 1000.0], 0, x0, weights)


def edit_items(caption, references):
    """The user side of an edit: the references and the instruction in order. <image> in the caption places a
    reference; without it the references come first."""
    parts = caption.split(IMAGE_TAG)
    if len(parts) - 1 == len(references) and len(parts) > 1:
        items = []
        for n, text in enumerate(parts):
            if text.strip():
                items.append(('text', text.strip()))
            if n < len(references):
                items.append(('image', references[n]))
        return items
    items = [('image', ref) for ref in references]
    if caption.strip():
        items.append(('text', caption.replace(IMAGE_TAG, '').strip()))
    return items


def editing_item(enc, target_u8, reference_u8, caption, settings, sigma, rng):
    height, width = target_u8.shape[-2:]
    grid = (height // 16, width // 16)
    drop = rng.random() < settings.editing_cfg_drop_rate
    refs = [(ref.shape[-2] // 16, ref.shape[-1] // 16) for ref in reference_u8]
    seq = bs.editing(enc, edit_items(caption, refs), grid, cfg_drop=drop)
    item = Item(seq)
    for ref in reference_u8:
        rows, _, _ = image_block(ref)
        item.pixels.append(rows)
        item.times.append(0.0)
    scale = noise_scale(grid[0] * grid[1], settings)
    rows, x0, _ = image_block(target_u8, (sigma, scale))
    clean_rows = tokens_to_vit_input(x0[None], *grid)
    item.pixels.extend([rows, clean_rows])
    item.times.extend([sigma * 1000.0, 0.0])
    item.gen = len(item.pixels) - 2
    item.x0 = x0
    item.weights = target_weights(sigma, x0.shape[0], settings.edit_weight, x0.device)
    return item


def sampling_item(enc, tokens, grid, sigma, prompt='', instruction='', references=(), drop='none'):
    """One forward of the sampler as an Item: the noisy tokens `tokens` [1, N, 768] (raster, already at sigma) as the
    target block. drop: 'none' keeps the prompt (and the references of an edit), 'text' keeps only the references (the
    image-only branch of an edit's guidance), 'all' is the bare target block (the unconditional branch)."""
    h, w = grid
    refs = [(ref.shape[-2] // 16, ref.shape[-1] // 16) for ref in references]
    if references:
        seq = bs.editing(enc, edit_items(prompt, refs), grid, cfg_drop=drop != 'none', clean_copy=False)
        if drop == 'all':
            seq = bs.generation(enc, '', grid, cfg_drop=True)
    else:
        seq = bs.generation(enc, prompt, grid, instruction=instruction, cfg_drop=drop != 'none')
    item = Item(seq)
    for ref in references if len(seq.blocks) > 1 else ():
        item.pixels.append(image_block(ref)[0])
        item.times.append(0.0)
    item.pixels.append(tokens_to_vit_input(tokens, h, w))
    item.times.append(sigma * 1000.0)
    item.gen = len(item.pixels) - 1
    item.x0 = torch.zeros(h * w, 768)
    item.weights = torch.zeros(h * w)
    return item


_WARNED = set()


def _warn_once(message):
    if message not in _WARNED:
        _WARNED.add(message)
        if int(os.environ.get('RANK', 0)) == 0:
            print('WARNING:', message, flush=True)


def conversation_item(enc, sample, settings):
    """An Item from a conversation sample of ConversationBucket (no diffusion target)."""
    if 'text' in sample:
        chunks = bs.text_chunks(enc, sample['text'], settings.max_length)
        if len(chunks) > 1:
            _warn_once('a text row is longer than max_length tokens: each pass trains one random piece of it. Lower '
                       'text_chunk_chars (characters per row) so that a row fits.')
        return Item(random.choice(chunks))
    fragments = []
    sizes = iter(sample['sizes'])
    for kind, value, assistant in sample['fragments']:
        if kind == 'image':
            height, width = next(sizes)
            fragments.append(('image', (height // 16, width // 16), assistant))
        else:
            fragments.append((kind, value, assistant))
    seq = bs.conversation(enc, fragments, settings.max_length, time=settings.und_time_token)
    if not any(seq.trained):
        _warn_once('a conversation lost all of its answer to max_length (the question and its images fill the sequence): '
                   'it trains nothing. Raise max_length or lower und_max_pixels.')
    item = Item(seq)
    images = [image for image in sample['images']]
    for block, image in zip(seq.blocks, images):
        if image is None:
            # A pipeline stage that does not run the first layer reads only the label: the pixels are never used there.
            rows = torch.zeros(0, 768)
        else:
            rows, _, _ = image_block(image)
        item.pixels.append(rows)
        item.times.append(0.0 if block.time else -1.0)
    return item


def prompt_item(enc, text, images_u8, time=True, max_length=None):
    """The prompt of a text answer: the user turn (the images where <image> stands in `text`, or in front of it) and the
    assistant header the answer follows. Returns the Item and its sequence length."""
    fragments, grids, count = [], [], 0
    pieces = _split_images(text, images_u8)
    placed = sum(1 for kind, _ in pieces if kind == 'image')
    if placed == 0 and images_u8:
        pieces = [('image', None)] * len(images_u8) + pieces
        placed = len(images_u8)
    if placed != len(images_u8):
        raise ValueError(f'{placed} <image> placeholders but {len(images_u8)} images')
    for kind, value in pieces:
        if kind == 'image':
            image = images_u8[count]
            count += 1
            grids.append(image)
            fragments.append(('image', (image.shape[-2] // 16, image.shape[-1] // 16), False))
        else:
            fragments.append(('text', value, False))
    seq = bs.conversation(enc, fragments, max_length, time=time)
    seq.add(enc.nl + enc.header('assistant'))
    item = Item(seq)
    for block, image in zip(seq.blocks, grids):
        item.pixels.append(image_block(image)[0])
        item.times.append(0.0 if block.time else -1.0)
    return item


def collate(items):
    """Features and label of a micro-batch of Items, every tensor batch-first.

    features: input_ids [B, L], position_ids [B, 3, L], attn_mask [B, 1, L, L] bool, pixels [B, P, 768],
    grid [B, K, 3], times [B, K], ce_labels [B, L], gen_idx [B, M], gen_hw [B, 2], gen_block [B].
    label (targets): x0 [B, N, 768], weights [B, N] (one zero row when there is no target image)."""
    count = len(items)
    length = max(len(item.seq) for item in items)
    ids = torch.full((count, length), PAD_ID, dtype=torch.long)
    position = torch.zeros(count, 3, length, dtype=torch.long)
    mask = torch.zeros(count, 1, length, length, dtype=torch.bool)
    ce = torch.full((count, length), -100, dtype=torch.long)
    patches = max(sum(rows.shape[0] for rows in item.pixels) for item in items)
    blocks = max(len(item.seq.blocks) for item in items)
    # The images' patches stay where the images are; what describes the sequence is built from Python lists, on the CPU.
    device = next((rows.device for item in items for rows in item.pixels if rows.numel()), None)
    pixels = torch.zeros(count, patches, 768, device=device)
    grid = torch.zeros(count, blocks, 3, dtype=torch.long)
    times = torch.full((count, blocks), -1.0)
    gen_idx, gen_hw, gen_block = [], torch.zeros(count, 2, dtype=torch.long), torch.full((count,), -1, dtype=torch.long)
    targets = [item for item in items if item.gen >= 0]
    if targets and len(targets) != count:
        raise ValueError('a micro-batch mixes samples with and without a target image')
    for b, item in enumerate(items):
        n = len(item.seq)
        ids[b, :n] = torch.tensor(item.seq.ids)
        position[b, :, :n] = bs.position_ids(item.seq)
        mask[b, 0, :n, :n] = bs.attention_mask(item.seq)
        pad = torch.arange(n, length)
        mask[b, 0, pad, pad] = True
        ce[b, :n] = bs.ce_labels(item.seq)
        if len(item.pixels) != len(item.seq.blocks):
            raise RuntimeError(f'{len(item.pixels)} images for {len(item.seq.blocks)} image blocks')
        offset = 0
        for k, (block, rows, t) in enumerate(zip(item.seq.blocks, item.pixels, item.times)):
            pixels[b, offset:offset + rows.shape[0]] = rows
            offset += rows.shape[0]
            grid[b, k] = torch.tensor([1, *block.grid])
            times[b, k] = t
        if item.gen >= 0:
            block = item.seq.blocks[item.gen]
            gen_idx.append(torch.arange(block.pad_start, block.eoi))
            gen_hw[b] = torch.tensor(block.grid)
            gen_block[b] = item.gen
    if targets:
        if len({tuple(item.seq.blocks[item.gen].grid) for item in items}) != 1:
            raise ValueError('a micro-batch needs target images of one size')
        gen_idx = torch.stack(gen_idx)
        x0 = torch.stack([item.x0 for item in items])
        weights = torch.stack([item.weights for item in items])
    else:
        gen_idx = torch.zeros(count, 0, dtype=torch.long)
        # one dummy row: a pipeline label tensor is sent between stages and is not allowed to be empty
        x0 = torch.zeros(count, 1, 768)
        weights = torch.zeros(count, 1)
    if not (ce != -100).any():
        # no text loss in this batch: no sequence-length-sized tensor, which would depend on the dropped prompts
        ce = torch.zeros(count, 0, dtype=torch.long)
    features = (ids, position, mask, pixels, grid, times, ce, gen_idx, gen_hw, gen_block)
    return features, (x0, weights)
