"""Run Beers (ernie-research/Beers-*, or a model fine-tuned here) from the command line.

    text to image        python -m tools.beers_inference t2i  --model ernie-research/Beers-SFT --prompt "a red fox" \\
                             --width 1024 --height 1024 --output out/
    image editing        python -m tools.beers_inference edit --model ernie-research/Beers-SFT --image in.png \\
                             --prompt "make the sky orange" --output out/
    understanding / chat python -m tools.beers_inference chat --model ernie-research/Beers-SFT --image in.png \\
                             --prompt "what is in this picture?"

--model is a Beers (or dense Qwen3-VL) checkpoint folder or Hugging Face repo id; for a full fine-tune it is the
`epochN` / `global_stepN` folder diffusion-pipe saved. --adapter is the folder of an adapter run (adapter_model.safetensors
and the heads/ folder next to it): the adapter is merged into the weights and the trained pixel heads are loaded.

Several prompts: --prompts-file (one per line). Several GPUs: launch with torchrun, each process takes every
world_size-th prompt and one GPU:

    torchrun --nproc_per_node 4 -m tools.beers_inference t2i --model ... --prompts-file prompts.txt --output out/

Text answers are generated token by token with the whole sequence re-run for each token (there is no KV cache), which is
fine for the short answers of an image description and slow for long ones.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import beers, beers_data as bd, beers_modeling as bm, beers_sampling  # noqa: E402

DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}


class Runner:
    """A Beers model on one device and the three things it does."""

    def __init__(self, model, adapter=None, device='cuda', dtype=torch.bfloat16, instruction=True, und_time_token=None,
                 max_length=8192, und_min_pixels=50176, und_max_pixels=1048576):
        config = {'model': {'type': 'beers', 'transformer_path': str(model), 'dtype': dtype, 'text_loss': False,
                            'generation_instruction': instruction, 'max_length': max_length,
                            'und_min_pixels': und_min_pixels, 'und_max_pixels': und_max_pixels,
                            'cache_latents': False, 'cache_text_embeddings': False},
                  'optimizer': {'lr': 1e-4}, 'reentrant_activation_checkpointing': False, 'pipeline_stages': 1}
        if adapter:
            config['model']['merge_adapters'] = [str(adapter)]
        self.pipe = beers.BeersPipeline(config)
        self.pipe.load_diffusion_model()
        self.device = torch.device(device)
        self.pipe.transformer.to(self.device).eval().requires_grad_(False)
        self.layers = self.pipe.to_layers()
        for layer in self.layers:
            layer.eval()
        self.encoder = self.pipe.encoder
        self.tokenizer = self.pipe.tokenizer
        self.settings = self.pipe.build_settings
        self.data = self.pipe.data_settings
        name = str(model).lower()
        # The supervised fine-tuning stage reads understanding images in the plain Qwen3-VL layout; the earlier stages
        # put a <time> token (at 0) in front of every image.
        self.und_time_token = ('sft' not in name) if und_time_token is None else und_time_token
        tied = self.pipe.beers_config.text.tie_word_embeddings
        self.lm_head = (self.pipe.transformer.lm.embed_tokens if tied else self.pipe.transformer.lm_head).weight

    def _run(self, items):
        features, _ = bd.collate(items)
        features = tuple(f.to(self.device) for f in features)
        with torch.no_grad():
            out = features
            for layer in self.layers[:-1]:
                out = layer(out)
            return out, self.layers[-1]

    def _predict(self, make_item):
        def fn(x, t):
            item = make_item(x.cpu(), float(t[0]) / 1000.0)
            out, final = self._run([item])
            return final(out)[0].float()
        return fn

    def load_reference(self, image, min_pixels, max_pixels):
        """An image (a path, a PIL image or a uint8 [3, H, W] tensor) as the model reads it: sides a multiple of 32, its
        pixel count inside [min_pixels, max_pixels]."""
        if torch.is_tensor(image):
            return image
        if not isinstance(image, Image.Image):
            return bd.load_image(image, min_pixels, max_pixels)
        image = image.convert('RGB')
        h, w = bd.smart_resize(image.height, image.width, 32, min_pixels, max_pixels)
        if (h, w) != (image.height, image.width):
            image = image.resize((w, h), Image.BICUBIC)
        return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(h, w, 3).permute(2, 0, 1).contiguous()

    def generate_image(self, prompt, references=(), width=None, height=None, seed=0, steps=beers_sampling.DEFAULT_STEPS,
                       shift=beers_sampling.DEFAULT_SHIFT, kappa=beers_sampling.DEFAULT_KAPPA,
                       cfg=beers_sampling.DEFAULT_CFG, image_cfg=1.0, ssg=1.0, callback=None):
        """One image: text to image without references, editing with them. Returns a PIL image.

        cfg guides toward the prompt; for an edit it is applied against the prediction that keeps only the references,
        and image_cfg > 1 adds guidance toward the references against the bare prediction (InstructPix2Pix's two scales).
        ssg > 1 turns on Self-Scheduled Guidance (the prediction is pushed away from the one for a pixel-swapped image)."""
        # As in training, the references are scaled to fit the target's area (they are never enlarged).
        limit = width * height if width and height else self.data.und_max_pixels
        references = [self.load_reference(r, 0, limit) for r in references]
        if references and (width is None or height is None):
            height, width = references[0].shape[-2:]
        height, width = height or 1024, width or 1024
        if height % 32 or width % 32 or min(height, width) < 32:
            raise ValueError(f'the image sides must be multiples of 32 pixels, got {width}x{height}')
        hp, wp = height // 16, width // 16
        instruction = bd_instruction(self.settings.instruction, seed)
        generator = torch.Generator().manual_seed(seed)

        def branch(drop):
            return self._predict(lambda x, sigma: bd.sampling_item(
                self.encoder, x, (hp, wp), sigma, prompt, instruction, references, drop=drop))

        edit = bool(references)
        tokens = beers_sampling.sample(
            branch('none'), hp, wp, generator, 'cpu', steps=steps, shift=shift, kappa=kappa, cfg_scale=cfg,
            uncond_fn=branch('all'), image_only_fn=branch('text') if edit else None, image_cfg_scale=image_cfg,
            ssg_scale=ssg, callback=callback)
        image = beers_sampling.tokens_to_image(tokens, hp, wp)[0]
        return Image.fromarray((image * 255).round().clamp(0, 255).to(torch.uint8).numpy())

    def answer(self, prompt, images=(), max_new_tokens=256, temperature=0.0, top_p=1.0, seed=0):
        """The text the model answers to `prompt` (with `images` in front of it, or where <image> stands)."""
        images = [self.load_reference(i, self.data.und_min_pixels, self.data.und_max_pixels) for i in images]
        generator = torch.Generator().manual_seed(seed)
        item = bd.prompt_item(self.encoder, prompt, images, time=self.und_time_token, max_length=self.settings.max_length)
        stop = {bm.IM_END_ID}
        produced = []
        for _ in range(max_new_tokens):
            out, final = self._run([item])
            with torch.no_grad():
                hidden = final.norm(out[0])[0, len(item.seq) - 1]
                logits = (hidden @ self.lm_head.T).float()
            token = pick_token(logits, temperature, top_p, generator)
            if token in stop:
                break
            produced.append(token)
            item.seq.add([token])
        return self.tokenizer.decode(produced, skip_special_tokens=True)


def bd_instruction(setting, seed):
    from models import beers_sequence as bs
    return bs.resolve_instruction(setting, random.Random(seed))


def pick_token(logits, temperature, top_p, generator):
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.cpu() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, order = probs.sort(descending=True)
        keep = sorted_probs.cumsum(0) - sorted_probs < top_p
        sorted_probs = sorted_probs * keep
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
    return int(torch.multinomial(probs / probs.sum(), 1, generator=generator))


def read_prompts(args):
    prompts = list(args.prompt or [])
    if args.prompts_file:
        prompts += [line.strip() for line in Path(args.prompts_file).read_text().splitlines() if line.strip()]
    if not prompts:
        raise SystemExit('give --prompt or --prompts-file')
    return prompts


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('task', choices=['t2i', 'edit', 'chat'])
    parser.add_argument('--model', required=True, help='checkpoint folder or Hugging Face repo id')
    parser.add_argument('--adapter', help='folder of an adapter run (merged into the weights)')
    parser.add_argument('--prompt', action='append', help='may be given several times')
    parser.add_argument('--prompts-file', help='one prompt per line')
    parser.add_argument('--image', action='append', default=[], help='reference / understanding image, may repeat')
    parser.add_argument('--output', default='beers_out', help='folder for the images (text goes to stdout and answers.txt)')
    parser.add_argument('--device', help='default: cuda (cuda:LOCAL_RANK under torchrun), or cpu without a GPU')
    parser.add_argument('--dtype', choices=list(DTYPES), default='bf16')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-images', type=int, default=1, help='images per prompt, seeds seed, seed + 1, ...')
    parser.add_argument('--width', type=int, help='multiple of 32; for an edit the first image\'s width by default')
    parser.add_argument('--height', type=int)
    parser.add_argument('--steps', type=int, default=beers_sampling.DEFAULT_STEPS)
    parser.add_argument('--shift', type=float, default=beers_sampling.DEFAULT_SHIFT)
    parser.add_argument('--kappa', type=float, default=beers_sampling.DEFAULT_KAPPA)
    parser.add_argument('--cfg', type=float, default=beers_sampling.DEFAULT_CFG)
    parser.add_argument('--image-cfg', type=float, default=1.0, help='edit: guidance toward the reference images')
    parser.add_argument('--ssg', type=float, default=1.0, help='Self-Scheduled Guidance scale (1 = off)')
    parser.add_argument('--no-instruction', action='store_true',
                        help='t2i: leave the generation instruction ("Generate an image: ...") out of the prompt')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.0, help='chat: 0 is greedy')
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--und-time-token', choices=['auto', 'yes', 'no'], default='auto',
                        help='chat: images with a <time> token (Beers-base/CPT) or the plain Qwen layout (Beers-SFT)')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    device = args.device or (f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if args.task == 'edit' and not args.image:
        raise SystemExit('edit needs --image')
    prompts = read_prompts(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    time_token = {'auto': None, 'yes': True, 'no': False}[args.und_time_token]
    runner = Runner(args.model, args.adapter, device, DTYPES[args.dtype], instruction=not args.no_instruction,
                    und_time_token=time_token)
    answers = []
    for index, prompt in enumerate(prompts):
        if index % world != rank:
            continue
        if args.task == 'chat':
            text = runner.answer(prompt, args.image, args.max_new_tokens, args.temperature, args.top_p, args.seed)
            print(f'[{index}] {prompt}\n{text}\n', flush=True)
            answers.append(f'[{index}] {prompt}\n{text}\n')
            continue
        for n in range(args.num_images):
            seed = args.seed + n
            image = runner.generate_image(
                prompt, args.image if args.task == 'edit' else (), args.width, args.height, seed, args.steps,
                args.shift, args.kappa, args.cfg, args.image_cfg, args.ssg)
            path = out_dir / f'{index:04d}_s{seed}.png'
            image.save(path)
            print(f'[{index}] {path}', flush=True)
    if answers:
        (out_dir / f'answers_rank{rank}.txt').write_text('\n'.join(answers))


if __name__ == '__main__':
    main()
