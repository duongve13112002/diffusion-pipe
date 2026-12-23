"""Scores how well the tags of a caption are in the picture, with an image tagger run in the training process ([rl.tags]).

Made for the SmilingWolf wd-*-tagger-v3 models (Apache-2.0), which know 8106 general tags and 2751 characters of anime and
illustration, and run through the timm package."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils.common import DTYPE_MAP
from utils.rl.rewards.base import Reward
from utils.rl.rewards.http import number_between, spread_frames, wanted, whole_number

TAGGER_FILES = ('config.json', 'model.safetensors', 'selected_tags.csv')
INSTALL = 'the tags reward needs the timm package, version 1.0.16 or later: pip install -U timm'
# selected_tags.csv: 0 general, 4 character, 9 rating.
RATING = '9'
# Tags for what is stamped on a picture rather than drawn in it. A caption that carries one tells where the training picture
# came from; asking for more of it would teach the model watermarks.
STAMPS = re.compile(r'(artist|character|copyright|company|group|circle|song)_name|(\w+_)?(signature|watermark|username)'
                    r'|artist_logo|(twitter|patreon|weibo|pixiv|instagram|tumblr|fanbox|deviantart)_logo|web_address|dated'
                    r'|copyright_notice|content_rating|page_number|meta|tag|bad_(anatomy|hands|feet|proportions|perspective)'
                    r'|artistic_error')
# Where the evidence for a tag ends, as a log-odds: 4 is a probability of 0.982, -4 of 0.018.
SURE = 4.0
# An unnamed tag counts as extra from this probability on.
CONFIDENT = 0.5
WEIGHT = re.compile(r':\s*[-+]?\d*\.?\d+\s*(?=[)\]}]*$)')
# "Special: 1girl, solo": what stands before the first tag of a line.
LINE_LABEL = re.compile(r'^[^:]{1,40}:\s*(?=\S)')
OPENERS, CLOSERS = '([{', ')]}'
# Stand in for escaped brackets, which belong to the tag's name, while the brackets of emphasis are taken off.
ESCAPED = {'\\(': '\ue000', '\\)': '\ue001', '\\[': '\ue002', '\\]': '\ue003', '\\{': '\ue004', '\\}': '\ue005'}


def tag_key(text):
    """The one way of writing a tag that this file compares: lower case, single underscores for spaces."""
    text = text.replace('\u2019', "'").replace('\u2018', "'")
    return re.sub(r'\s+', '_', text.strip().lower())


def _spellings(text, line_start):
    """What a piece of a caption may be a tag's name with around it, least changed first."""
    protected = text
    for written, mark in ESCAPED.items():
        protected = protected.replace(written, mark)

    def plain(piece):
        for written, mark in ESCAPED.items():
            piece = piece.replace(mark, written[1])
        return piece

    starts = [protected]
    if line_start and (label := LINE_LABEL.match(protected)):
        starts.append(protected[label.end():])
    for start in starts:
        for piece in (start, WEIGHT.sub('', start)):
            # (tag), ((tag)), [tag], (tag:1.2), and the halves of (tag, other tag:1.2). A bracket that is part of the name
            # stays: fewer brackets are taken off first.
            openers = len(piece) - len(piece.lstrip(OPENERS + ' '))
            closers = len(piece) - len(piece.rstrip(CLOSERS + ' '))
            cuts = sorted(((i, j) for i in range(openers + 1) for j in range(closers + 1)), key=sum)
            for i, j in cuts[:64]:
                yield plain(piece[i:len(piece) - j])
            yield plain(piece).rstrip(' .;')


def _json_texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _json_texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_texts(item)


def caption_tags(caption, vocabulary):
    """The numbers of the tags in `vocabulary` ({tag_key: number}) that a caption names, in order, each once. A tag is a
    whole piece between commas or lines, or in the texts of a JSON caption: words of a sentence are never taken for tags."""
    texts = [caption]
    if caption.lstrip()[:1] in ('{', '['):
        try:
            texts = list(_json_texts(json.loads(caption)))
        except ValueError:
            # Emphasis such as "[tag], other" begins like JSON too.
            pass
    found = {}
    for text in texts:
        for line in re.split(r'[\r\n]+', text):
            for position, piece in enumerate(re.split(r'[,\uff0c\u3001]|\bBREAK\b', line)):
                if not (piece := piece.strip()):
                    continue
                for spelling in _spellings(piece, position == 0):
                    if (number := vocabulary.get(tag_key(spelling))) is not None:
                        found[number] = None
                        break
    return list(found)


def read_vocabulary(path):
    """(the tag of each output of the tagger, {tag_key: number} of those a caption may ask for, the numbers of those that may
    count as extra: everything but the ratings)."""
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'name', 'category'} <= set(rows[0]):
        raise ValueError(f'{path} is not a tag list with the columns name and category')
    names = [row['name'] for row in rows]
    drawn = [i for i, row in enumerate(rows) if row['category'] != RATING]
    return names, {tag_key(names[i]): i for i in drawn if not STAMPS.fullmatch(names[i])}, drawn


def square(pixels, size):
    """A uint8 [H, W, 3] picture in the middle of a white square, brought to size x size, as in the taggers' training."""
    image = Image.fromarray(np.asarray(pixels))
    side = max(image.size)
    canvas = Image.new('RGB', (side, side), (255, 255, 255))
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    if side != size:
        canvas = canvas.resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(canvas)


def evidence(logits):
    """The tagger's log-odds as a number from 0 (surely not there) to 1 (surely there). Unlike the probability it does not
    flatten between 'probably' and 'surely', which is where the images of one prompt differ, and unlike the bare log-odds it
    ends: one tag at -20 does not outweigh the rest of the caption, and nothing is gained by pleasing the tagger beyond
    being sure."""
    return (logits.clamp(-SURE, SURE) + SURE) / (2 * SURE)


class TagReward(Reward):
    """The mean evidence for the caption's tags. NaN for a caption with fewer than min_tags tags the tagger knows."""

    defaults = {
        'path': 'SmilingWolf/wd-eva02-large-tagger-v3',
        'min_tags': 2,
        'batch_size': 16,
        'dtype': 'float32',
        'frames': 3,
        'extra_tags_penalty': 0.0,
        'std_floor': 0.01,
    }
    std_floor = 0.01

    def __init__(self, table, name):
        table = {**self.defaults, **table}
        super().__init__(table, name)
        self.path = table['path']
        if not isinstance(self.path, str) or not self.path:
            raise ValueError(f'{name}: path must be a Hugging Face model or a local folder, got {self.path!r}')
        if not Path(self.path).expanduser().is_dir() and not re.fullmatch(r'[\w.-]+/[\w.-]+', self.path):
            raise ValueError(f'{name}: path is neither a folder that exists here nor a Hugging Face model (owner/name): '
                             f'{self.path!r}')
        self.min_tags = whole_number(name, 'min_tags', table['min_tags'], 1)
        self.batch_size = whole_number(name, 'batch_size', table['batch_size'], 1)
        self.frames = whole_number(name, 'frames', table['frames'], 1)
        self.penalty = number_between(name, 'extra_tags_penalty', table['extra_tags_penalty'], 0)
        if table['dtype'] not in ('float32', 'float16', 'bfloat16'):
            raise ValueError(f'{name}: dtype must be float32, float16 or bfloat16, got {table["dtype"]!r}')
        self.dtype = DTYPE_MAP[table['dtype']]
        self.model = None
        self.last = {}
        self.warned = False

    def prepare(self, context):
        super().prepare(context)
        try:
            import timm
        except ImportError as e:
            raise ImportError(INSTALL) from e
        folder = Path(self.path).expanduser()
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(self.path, allow_patterns=list(TAGGER_FILES)))
        if missing := [file for file in TAGGER_FILES if not (folder / file).is_file()]:
            raise ValueError(f'{self.name}: {self.path} has no {", ".join(missing)}: it is not one of the taggers that run '
                             'in timm (the SmilingWolf/wd-*-tagger-v3 models do, the v2 ones do not)')
        try:
            model = timm.create_model(f'local-dir:{folder}', pretrained=True)
        except RuntimeError as e:
            # Versions before 1.0.16 take the folder for the name of an architecture.
            if 'nknown model' in str(e):
                raise ImportError(f'{INSTALL} (this is {timm.__version__}): {e}') from e
            raise
        self.names, self.vocabulary, drawn = read_vocabulary(folder / 'selected_tags.csv')
        if len(self.names) != model.num_classes:
            raise ValueError(f'{self.name}: selected_tags.csv of {self.path} has {len(self.names)} tags, the model '
                             f'{model.num_classes}')
        self.drawn = torch.tensor(drawn)
        settings = model.pretrained_cfg
        self.size = settings['input_size'][-1]
        self.mean, self.std = (torch.tensor(settings[key], dtype=torch.float32).view(3, 1, 1) for key in ('mean', 'std'))
        self.model = model.eval().requires_grad_(False).to(context.device, self.dtype)

    @torch.no_grad()
    def _logits(self, pictures):
        """float32 [n, tags] on the CPU."""
        device = self.context.device
        rows = []
        for start in range(0, len(pictures), self.batch_size):
            pixels = np.stack([square(picture, self.size) for picture in pictures[start:start + self.batch_size]])
            x = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2).float() / 255
            x = (x - self.mean.to(device)) / self.std.to(device)
            # These taggers take blue, green, red.
            rows.append(self.model(x.flip(1).to(self.dtype)).float().cpu())
        return torch.cat(rows)

    def score(self, batch):
        scores = torch.full((len(batch),), float('nan'))
        indices = wanted(self, batch)
        tags = {caption: caption_tags(caption, self.vocabulary) for caption in {batch.captions[i] for i in indices}}
        scored = [i for i in indices if len(tags[batch.captions[i]]) >= self.min_tags]
        self.last = {}
        if not indices:
            return scores
        self.last['scored'] = len(scored) / len(indices)
        if len(scored) < len(indices) / 2 and not self.warned:
            self.warned = True
            print(f'WARNING: {self.name}: only {len(scored)} of {len(indices)} images have a caption with at least '
                  f'{self.min_tags} tags the tagger knows; the others get no score. Tags are read between commas or lines, '
                  'or from the texts of a JSON caption, never out of sentences.', flush=True)
        if not scored:
            return scores
        pictures, owner = [], []
        for i in scored:
            frames = spread_frames(len(batch.images[i]), self.frames)
            pictures += [batch.images[i][f] for f in frames]
            owner += [i] * len(frames)
        logits, owner = self._logits(pictures), torch.tensor(owner)
        seen, extra, number = [], [], []
        for i in scored:
            of_image, asked = logits[owner == i], torch.tensor(tags[batch.captions[i]])
            named = evidence(of_image[:, asked])
            # From 0 at CONFIDENT to 1 when sure, so that a tag does not jump in and out.
            unnamed = ((of_image.sigmoid() - CONFIDENT) / (1 - CONFIDENT)).clamp(min=0)
            unnamed[:, asked] = 0
            amount = unnamed[:, self.drawn].sum(1)
            share = float((amount / (amount + len(asked))).mean())
            scores[i] = float(named.mean()) - self.penalty * share
            seen.append(float((of_image[:, asked].sigmoid() > CONFIDENT).float().mean()))
            extra.append(share)
            number.append(len(asked))
        self.last.update({'tags_found': float(np.mean(seen)), 'extra_tags': float(np.mean(extra)),
                          'tags_per_caption': float(np.mean(number))})
        return scores

    def metrics(self):
        return dict(self.last)
