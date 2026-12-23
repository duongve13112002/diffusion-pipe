"""Serves a reward model to the [rl.hpsv3] and [[rl.http]] rewards of the trainer.

HPSv3, EditReward and EditScore pin versions of transformers and other packages that do not go with the trainer's, so this
script runs in the Python environment of the reward: it needs only that package, Pillow and the standard library, and
nothing of this repository. Copy it wherever you like.

    pip install hpsv3
    python tools/reward_server.py --backend hpsv3 --port 9000
    python tools/reward_server.py --backend editreward --port 9001 --checkpoint TIGER-Lab/EditReward-MiMo-VL-7B-SFT-2508
    python tools/reward_server.py --backend editscore --port 9002 --passes 4
    python tools/reward_server.py --backend custom --port 9003 --function /path/my_reward.py:score --options '{"scale": 2}'

GET /health tells whether the model is loaded; POST /score takes {"items": [{"prompt", "image", "references", "frames"}]}
with base64 pictures and answers {"scores": [{"score": 1.5}, {"score": null, "error": "why"}]}. One GPU, one model, one
request at a time on it: start one server per GPU and list them all in `endpoints`. There is no password: keep it on this
machine (the default) or in a private network."""

import argparse
import base64
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
import select
import socket
import statistics
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

BACKENDS = ('hpsv3', 'editreward', 'editscore', 'custom')
INSTALL = {
    'hpsv3': 'pip install hpsv3',
    'editreward': 'pip install git+https://github.com/TIGER-AI-Lab/EditReward',
    'editscore': 'pip install -U editscore vllm',
}


class NoScore(Exception):
    """An item this reward cannot judge, with the reason for the trainer's log."""


class HPSv3:
    """Human preference for a picture given its prompt; a video gets the mean over its frames."""

    def __init__(self, args):
        from hpsv3 import HPSv3RewardInferencer
        self.model = HPSv3RewardInferencer(config_path=args.config, checkpoint_path=args.checkpoint, device=args.device)

    def score(self, items):
        import torch
        pictures = [(picture, item['prompt']) for item in items for picture in item['frames'] or [item['image']]]
        with torch.no_grad():
            # By name: the package on PyPI takes the pictures first, the one on GitHub the prompts.
            answer = self.model.reward(prompts=[prompt for _, prompt in pictures],
                                       image_paths=[picture for picture, _ in pictures])
        # Mean and spread of the preference; the mean is the score.
        values = iter(answer[:, 0].float().tolist())
        return [statistics.fmean(next(values) for _ in item['frames'] or [None]) for item in items]


class EditReward:
    """How good an edit of one source picture is: instruction followed and picture quality together."""

    def __init__(self, args):
        checkpoint = args.checkpoint or 'TIGER-Lab/EditReward-MiMo-VL-7B-SFT-2508'
        config = args.config
        if config is None:
            known = {'mimo': 'EditReward-MiMo-VL-7B-SFT-2508.yaml', 'qwen2.5': 'EditReward-Qwen2.5-7B-VL.yaml',
                     'qwen3': 'EditReward-Qwen3-VL.yaml'}
            config = next((file for key, file in known.items() if key in checkpoint.lower()), None)
            if config is None:
                raise SystemExit(f'--config is needed for {checkpoint}: one of {", ".join(known.values())}')
            config = f'config/{config}'
        if not os.path.isdir(checkpoint):
            from huggingface_hub import snapshot_download
            checkpoint = snapshot_download(checkpoint)
        if 'qwen3' in config.lower():
            from EditReward.inference_vl_edit import EditRewardVLInferencer as Inferencer
        else:
            from EditReward import EditRewardInferencer as Inferencer
        self.model = Inferencer(config_path=config, checkpoint_path=checkpoint, device=args.device,
                                reward_dim='overall_detail', rm_head_type='ranknet_multi_head')

    def score(self, items):
        import torch
        with torch.no_grad():
            answer = self.model.reward(prompts=[item['prompt'] for item in items],
                                       image_src=[source_picture(item) for item in items],
                                       image_paths=[item['image'] for item in items])
        return [float(row[0]) for row in answer]


class EditScore:
    """0 to 10: was the edit done and nothing else changed, and is the picture sound. A judge that writes its answer."""

    def __init__(self, args):
        # The package puts its inputs on "cuda", whatever it is told.
        if args.device.startswith('cuda:'):
            visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            number = int(args.device.split(':')[1])
            os.environ['CUDA_VISIBLE_DEVICES'] = visible.split(',')[number] if visible else str(number)
        from editscore import EditScore as Scorer
        fast = importlib.util.find_spec('vllm') is not None
        self.passes = args.passes
        self.model = Scorer(backbone='qwen3vl_vllm' if fast else 'qwen3vl',
                            model_name_or_path=args.model or 'Qwen/Qwen3-VL-8B-Instruct',
                            lora_path=args.checkpoint or 'EditScore/EditScore-Qwen3-VL-8B-Instruct',
                            score_range=25, num_pass=1, max_model_len=args.max_model_len,
                            max_num_batched_tokens=args.max_model_len)
        self.seed = self.model.seed

    def score(self, items):
        return [self._one(item) for item in items]

    def _one(self, item):
        source, edited = source_picture(item), item['image']
        # As its authors do; pictures of another shape are left alone, they would be squashed.
        if source.size != edited.size and abs(math.log(source.width * edited.height / source.height / edited.width)) < 0.1:
            edited = edited.resize(source.size)
        values = []
        for i in range(self.passes):
            # One pass at a time: the package puts a random score in the place of an answer it cannot read, and tells so only
            # in the reasoning of the last pass.
            self.model.seed = self.seed + i
            answer = self.model.evaluate([source, edited], item['prompt'])
            guessed = any('guess_if_cannot_parse' in str(answer.get(key)) for key in ('SC_reasoning', 'PQ_reasoning'))
            if not guessed and 0 <= answer['overall'] <= 10:
                values.append(float(answer['overall']))
        if not values:
            raise NoScore(f'the judge gave no readable answer in {self.passes} passes')
        return statistics.fmean(values)


class Custom:
    """Your own function(images, captions, references, **options) or class, the same one [rl.custom] takes: images as uint8
    arrays, [H, W, 3] or [F, H, W, 3] for a video, and one number or None per image as the answer."""

    def __init__(self, args):
        where, _, name = (args.function or '').rpartition(':')
        if not where or not name:
            raise SystemExit('--backend custom needs --function "/path/file.py:name" or "package.module:name"')
        if where.endswith('.py'):
            path = Path(where).expanduser().resolve()
            sys.path.append(str(path.parent))
            spec = importlib.util.spec_from_file_location(f'custom_reward_{path.stem}', path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        else:
            sys.path.append(os.getcwd())
            module = importlib.import_module(where)
        self.function, self.options = getattr(module, name), args.options
        if inspect.isclass(self.function):
            self.function, self.options = self.function(**self.options), {}

    def score(self, items):
        import numpy as np
        images = [np.stack([np.array(frame) for frame in item['frames']]) if item['frames'] else np.array(item['image'])
                  for item in items]
        values = self.function(images, [item['prompt'] for item in items],
                               [[np.array(picture) for picture in item['references']] for item in items], **self.options)
        return values.tolist() if hasattr(values, 'tolist') else list(values)


def source_picture(item):
    if not item['references']:
        raise NoScore('this reward compares with a source picture, and the prompt has no reference picture')
    return item['references'][0]


def decode_picture(text):
    if text.startswith('data:'):
        text = text.partition(',')[2]
    return Image.open(io.BytesIO(base64.b64decode(text, validate=True))).convert('RGB')


def decode_item(item):
    """The item with its pictures decoded, or the reason why it cannot be scored."""
    try:
        return {'prompt': str(item['prompt']), 'image': decode_picture(item['image']),
                'references': [decode_picture(picture) for picture in item.get('references') or []],
                'frames': [decode_picture(picture) for picture in item.get('frames') or []]}
    except Exception as e:
        return NoScore(f'the item cannot be read: {type(e).__name__}: {e}')


class Scorer:
    """Runs the reward on batches of items, one batch at a time. An item that fails gets the reason instead of a score, and
    does not take the others of its batch with it."""

    def __init__(self, reward, batch_size):
        self.reward = reward
        self.batch_size = batch_size
        self.lock = threading.Lock()

    def __call__(self, items, gone=lambda: False):
        """The results, or None when gone() says that nobody waits for them any more."""
        decoded = [decode_item(item) for item in items]
        results = [{'score': None, 'error': str(item)} if isinstance(item, NoScore) else None for item in decoded]
        todo = [i for i, item in enumerate(decoded) if not isinstance(item, NoScore)]
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            with self.lock:
                if gone():
                    return None
                for i, result in zip(batch, self._batch([decoded[i] for i in batch])):
                    results[i] = result
        return results

    def _batch(self, items):
        try:
            values = self.reward.score(items)
            if len(values) != len(items):
                raise ValueError(f'the reward gave {len(values)} scores for {len(items)} images')
            return [self._result(value) for value in values]
        except Exception as e:
            if len(items) > 1:
                return [self._batch([item])[0] for item in items]
            if not isinstance(e, NoScore):
                traceback.print_exc()
            return [{'score': None, 'error': f'{type(e).__name__}: {e}' if not isinstance(e, NoScore) else str(e)}]

    @staticmethod
    def _result(value):
        value = float('nan') if value is None else float(value)
        return {'score': value} if math.isfinite(value) else {'score': None, 'error': 'the reward gave no number'}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def answer(self, status, body):
        content = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path.split('?')[0].rstrip('/') != '/health':
            return self.answer(404, {'error': 'GET /health or POST /score'})
        ready = self.server.scorer is not None
        self.answer(200 if ready else 503, {'name': self.server.name, 'ready': ready})

    def do_POST(self):
        try:
            content = self.rfile.read(int(self.headers['Content-Length']))
        except (TypeError, ValueError):
            self.close_connection = True
            return self.answer(411, {'error': 'Content-Length is missing'})
        if self.path.rstrip('/') != '/score':
            return self.answer(404, {'error': 'GET /health or POST /score'})
        if self.server.scorer is None:
            return self.answer(503, {'error': 'the model is still loading'})
        try:
            items = json.loads(content)['items']
            if not isinstance(items, list):
                raise TypeError('items is not a list')
        except (ValueError, KeyError, TypeError) as e:
            return self.answer(400, {'error': f'expected {{"items": [...]}}: {type(e).__name__}: {e}'})
        scores = self.server.scorer(items, self.gone)
        if scores is None:
            self.close_connection = True
            return
        self.answer(200, {'name': self.server.name, 'scores': scores})

    def gone(self):
        """Whether the client has closed the connection: a trainer that waited too long and has asked again."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address, name):
        super().__init__(address, Handler)
        self.name = name
        self.scorer = None

    def handle_error(self, request, client_address):
        # A trainer that was stopped, or gave up waiting, is no error of the server.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def try_out(scorer):
    """Scores a drawing and noise for the drawing's prompt, so that a package that does not work shows now and not in the
    first rollout. Returns what to say about it."""
    source = Image.new('RGB', (448, 448), (235, 235, 235))
    drawing = source.copy()
    ImageDraw.Draw(drawing).ellipse((124, 124, 324, 324), fill=(210, 30, 30))
    noise = Image.frombytes('RGB', (448, 448), os.urandom(448 * 448 * 3))

    def encode(picture):
        buffer = io.BytesIO()
        picture.save(buffer, 'PNG')
        return base64.b64encode(buffer.getvalue()).decode('ascii')

    results = scorer([{'prompt': 'Add a red circle in the middle of the plain grey background', 'image': encode(picture),
                       'references': [encode(source)]} for picture in (drawing, noise)])
    if errors := [result['error'] for result in results if result['score'] is None]:
        raise SystemExit(f'the reward could not score a test picture: {errors[0]}')
    drawn, noisy = (result['score'] for result in results)
    warning = '' if drawn > noisy else ' WARNING: noise should score lower than the drawing'
    return f'; tried out: a drawing of its prompt scores {drawn:.2f}, noise {noisy:.2f}{warning}'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backend', required=True, choices=BACKENDS)
    parser.add_argument('--port', type=int, default=9000)
    parser.add_argument('--host', default='127.0.0.1', help='address to listen on; 0.0.0.0 for other machines too')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch_size', type=int, default=8, help='pictures the model sees at a time')
    parser.add_argument('--function', help='custom: "/path/file.py:name" or "package.module:name"')
    parser.add_argument('--options', type=json.loads, default={}, help='custom: options for the function, a JSON object')
    parser.add_argument('--name', help='what /health says is served (default: the backend)')
    parser.add_argument('--checkpoint', help="the reward's weights: a file (hpsv3), a folder or Hub model (editreward), a "
                                             'LoRA (editscore); default: the published ones')
    parser.add_argument('--config', help="hpsv3, editreward: the package's YAML file; default: the one of the checkpoint")
    parser.add_argument('--model', help='editscore: the model under the LoRA (default Qwen/Qwen3-VL-8B-Instruct)')
    parser.add_argument('--passes', type=int, default=1, help='editscore: answers to average; its authors train with 4')
    parser.add_argument('--max_model_len', type=int, default=4096, help='editscore with vLLM: tokens of a request')
    args = parser.parse_args(argv)
    for key in ('batch_size', 'passes'):
        if getattr(args, key) < 1:
            parser.error(f'--{key} must be at least 1')
    if not isinstance(args.options, dict):
        parser.error('--options must be a JSON object, for example \'{"scale": 2}\'')
    return args


def main(argv=None):
    args = parse_args(argv)
    # Takes the port before the model, which needs minutes, and answers "not ready" until then.
    server = Server((args.host, args.port), args.name or args.backend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reward = {'hpsv3': HPSv3, 'editreward': EditReward, 'editscore': EditScore, 'custom': Custom}[args.backend](args)
    except ModuleNotFoundError as e:
        if args.backend not in INSTALL:
            raise
        raise SystemExit(f'{e}. {args.backend} needs a Python environment of its own, not the trainer\'s, with: '
                         f'{INSTALL[args.backend]}') from e
    scorer = Scorer(reward, args.batch_size)
    said = '' if args.backend == 'custom' else try_out(scorer)
    server.scorer = scorer
    print(f'{server.name} is ready on http://{args.host}:{server.server_port} ({args.device}){said}', flush=True)
    try:
        thread.join()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == '__main__':
    main()
