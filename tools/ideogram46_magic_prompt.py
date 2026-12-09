"""Captions for an Ideogram 4.6 dataset, written by ComfyUI's Magic Prompt (Qwen3-VL-8B with the magic prompt LoRA).

Ideogram 4.6 reads a structured JSON caption. The magic prompt LoRA turns a short prompt into one; with reference
images it writes the edit caption ({"instruction_caption": {...}}) from a short edit request. This runs the same code as
ComfyUI's "Ideogram 4.6 Magic Prompt" node (comfy_extras/nodes_ideogram4.py), so a caption is what ComfyUI would make.

Text to image: a folder of short prompts, one <name>.txt per image; the image of that name (--images, optional) gives the
aspect ratio the caption is written for, else the model picks the framing itself.

    python tools/ideogram46_magic_prompt.py --text-encoder qwen3vl_8b_bf16.safetensors \\
        --lora qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors \\
        --prompts prompts/ --images images/ --output captions/

Editing: the short edit requests (<name>.txt in --prompts) with the image being edited in --control (the dataset's
control_path) and, for further reference images, --control again (control_path_2, ...; a folder per reference, the
same file names). The target image is not shown to the model, as in ComfyUI.

    python tools/ideogram46_magic_prompt.py ... --prompts requests/ --control control/ --control subject/ --output captions/

Each caption is written to <output>/<name>.txt as one line of JSON: put those files next to the dataset's images (the
dataset reads <name>.txt), or point the directory's path at the output folder with the images copied in. A name that
already has a caption is skipped (--overwrite redoes it). --seed + the name make a caption reproducible; a caption the
model did not write as valid JSON is reported and skipped, so run again (another --seed) to retry those.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils.common  # noqa: E402,F401  (before ComfyUI's own utils package)
sys.path.insert(0, str(ROOT / 'submodules' / 'ComfyUI'))

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}


def files_by_stem(folder, extensions):
    return {p.stem: p for p in sorted(Path(folder).iterdir()) if p.is_file() and p.suffix.lower() in extensions}


def read_image(path):
    """[1, H, W, 3] in 0..1, as ComfyUI's LoadImage hands an RGB image to a node; transparency is composited as the
    dataset does (convert_to_rgb), so the model reads the picture training shows as the reference."""
    from models.base import convert_to_rgb
    with Image.open(path) as img:
        array = np.array(convert_to_rgb(img)).astype(np.float32) / 255.0
    return torch.from_numpy(array)[None]


def seed_for(seed, name):
    """The generation seed of one caption: the run's seed and the name, so a caption does not depend on the others."""
    digest = hashlib.blake2b(f'{seed}|{name}'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'little')


def plan(prompts, images, controls):
    """[(name, prompt path, image path or None, [reference paths])] for every prompt; a missing image or reference file
    is an error naming it (a reference is needed for each name once --control is given)."""
    prompt_files = files_by_stem(prompts, {'.txt'})
    if not prompt_files:
        raise ValueError(f'{prompts} has no .txt prompts')
    image_files = files_by_stem(images, IMAGE_EXTENSIONS) if images is not None else {}
    control_files = [files_by_stem(folder, IMAGE_EXTENSIONS) for folder in controls]
    rows = []
    for name, path in prompt_files.items():
        references = []
        for number, files in enumerate(control_files, 1):
            if name not in files:
                raise ValueError(f'no reference image {name} in {controls[number - 1]}')
            references.append(files[name])
        rows.append((name, path, image_files.get(name), references))
    return rows


def caption_for(node, clip, prompt, seed, image, references, options):
    """One caption: ComfyUI's Magic Prompt node run on this prompt, the edit one when there are references."""
    kwargs = dict(max_length=options.max_length, temperature=options.temperature, top_k=options.top_k, top_p=options.top_p)
    if references:
        images = {f'image{n}': read_image(path) for n, path in enumerate(references, 1)}
        return node.execute(clip, prompt, seed, images=images, **kwargs).args[0]
    width = height = None
    if image is not None:
        with Image.open(image) as img:
            width, height = img.size
    return node.execute(clip, prompt, seed, width=width, height=height, **kwargs).args[0]


def magic_prompt_node():
    """ComfyUI's Ideogram46MagicPrompt. Its module does `from utils.json_util import ...` and `utils` is this repo's package,
    so ComfyUI's json_util is registered under that name first."""
    import importlib.util
    if 'utils.json_util' not in sys.modules:
        spec = importlib.util.spec_from_file_location('utils.json_util', ROOT / 'submodules' / 'ComfyUI' / 'utils' / 'json_util.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules['utils.json_util'] = module
    from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt
    return Ideogram46MagicPrompt


def run(clip, rows, output, seed, options, overwrite=False, node=None):
    """Writes the captions; returns (written, skipped because they exist, failed names)."""
    if node is None:
        node = magic_prompt_node()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    failed = []
    for name, prompt_path, image, references in rows:
        target = output / f'{name}.txt'
        if target.exists() and not overwrite:
            skipped += 1
            continue
        prompt = prompt_path.read_text(encoding='utf-8').strip()
        try:
            caption = caption_for(node, clip, prompt, seed_for(seed, name), image, references, options)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            # the node raises ValueError for text that is no JSON; a JSON without the keys it reads is a KeyError
            print(f'{name}: no caption ({type(error).__name__}: {str(error)[:300]})', flush=True)
            failed.append(name)
            continue
        parsed = json.loads(caption)
        if not parsed or parsed.get('instruction_caption', True) == {}:
            # the node keeps only the keys of the caption format: a reply with none of them is no caption
            print(f'{name}: no caption (the reply has none of the caption keys)', flush=True)
            failed.append(name)
            continue
        temporary = target.with_suffix('.txt.tmp')
        temporary.write_text(caption, encoding='utf-8')
        os.replace(temporary, target)
        written += 1
        print(f'{name}: {caption[:100]}', flush=True)
    return written, skipped, failed


def load_clip(text_encoder, lora):
    """Qwen3-VL-8B as ComfyUI loads it for Ideogram 4 (its vision tower included), with the magic prompt LoRA."""
    import comfy.sd
    import comfy.utils
    clip = comfy.sd.load_clip(ckpt_paths=[str(text_encoder)], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    state = comfy.utils.load_torch_file(str(lora), safe_load=True)
    _, clip = comfy.sd.load_lora_for_models(None, clip, state, 0.0, 1.0)
    return clip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--text-encoder', required=True, help='qwen3vl_8b_bf16.safetensors (or the int8_convrot file)')
    parser.add_argument('--lora', required=True, help='the magic prompt LoRA, qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors')
    parser.add_argument('--prompts', required=True, help='folder of <name>.txt short prompts (edit requests with --control)')
    parser.add_argument('--images', help='folder of the images the prompts are for: only their aspect ratio is used (text to image)')
    parser.add_argument('--control', action='append', default=[], help='folder of reference images, the first is the image being edited; repeat for more')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-length', type=int, default=2048)
    parser.add_argument('--temperature', type=float, default=0.7, help='0 is greedy')
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--top-p', type=float, default=0.8)
    parser.add_argument('--overwrite', action='store_true')
    options = parser.parse_args(argv)
    if options.control and options.images:
        parser.error('--images (text to image) and --control (editing) do not go together: an edit comes out at the size of its image')
    rows = plan(options.prompts, options.images, options.control)
    clip = load_clip(options.text_encoder, options.lora)
    written, skipped, failed = run(clip, rows, options.output, options.seed, options)
    print(f'{written} captions written, {skipped} already there, {len(failed)} failed' + (f': {", ".join(failed)}' if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
