"""Turn a list of prompts into a dataset folder for a run without pictures: [rl] (docs/rl.md, real_images = false), or [turbo]
with method = 'dmd' or 'piflow' (docs/turbo.md).

    python tools/prompts_to_dataset.py prompts.txt /data/prompts
    python tools/prompts_to_dataset.py prompts.jsonl /data/prompts --sizes 512x512 448x576 576x448

The trainer reads its prompts off a dataset of pictures, whose shapes are the shapes it makes images in. So every prompt gets
a blank picture (a few hundred bytes) in one of --sizes, in turn, and its text in a .txt file beside it. prompts.txt has one
prompt a line; prompts.jsonl one JSON object a line with the text under "prompt" or "caption", which may have line breaks,
and optionally "width" and "height". Files already in the folder are left alone; new ones are numbered on.

In the dataset config, resolutions has to go with --sizes (512 for the ones above):

    resolutions = [512]
    enable_ar_bucket = true
    min_ar = 0.5
    max_ar = 2.0
    num_ar_buckets = 9
    [[directory]]
    path = '/data/prompts'
    num_repeats = 1
"""

import argparse
import json
import re
from pathlib import Path

from PIL import Image


def read_prompts(path):
    """[(text, (width, height) or None)]"""
    found = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        if path.suffix != '.jsonl':
            found.append((line.strip(), None))
            continue
        try:
            entry = json.loads(line)
            text = entry.get('prompt') or entry['caption']
            size = (int(entry['width']), int(entry['height'])) if 'width' in entry else None
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise SystemExit(f'{path}, line {number}: not an object with a "prompt" (and "width" and "height" together): {e!r}')
        # A caption that is JSON itself stays JSON.
        found.append((text if isinstance(text, str) else json.dumps(text, ensure_ascii=False), size))
    return found


def size_of(text):
    match = re.fullmatch(r'(\d+)x(\d+)', text)
    if not match or not all(int(side) >= 16 for side in match.groups()):
        raise argparse.ArgumentTypeError(f'{text!r} is not a size like 512x768')
    return tuple(map(int, match.groups()))


def write(prompts, folder, sizes):
    folder.mkdir(parents=True, exist_ok=True)
    taken = [int(file.stem) for file in folder.glob('*.png') if file.stem.isdigit()]
    first = max(taken, default=-1) + 1
    for number, (text, size) in enumerate(prompts):
        name = f'{first + number:08d}'
        # The text first: a picture without one would be taken for a picture without a caption.
        (folder / f'{name}.txt').write_text(text, encoding='utf-8')
        Image.new('RGB', size or sizes[number % len(sizes)], (128, 128, 128)).save(folder / f'{name}.png', optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('prompts', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--sizes', nargs='+', type=size_of, default=[(512, 512)], help='width x height (default: 512x512)')
    args = parser.parse_args()
    prompts = read_prompts(args.prompts)
    if not prompts:
        raise SystemExit(f'{args.prompts} has no prompts')
    write(prompts, args.folder, args.sizes)
    print(f'{len(prompts)} prompts are in {args.folder}. In the config: [rl] real_images = false')


if __name__ == '__main__':
    main()
