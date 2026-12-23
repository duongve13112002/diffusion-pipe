"""The VLM judge: a vision-language model is shown the picture and asked yes/no questions about it; the score is how
probable "Yes" is as the first word of its answer. It runs on servers of its own (vLLM, or anything with the same HTTP
interface and log-probabilities) or inside the training process."""

import base64
import io
import math
import os
import random
import threading
import time
from collections import Counter
from urllib.parse import urlsplit

import torch
from PIL import Image

from utils.common import warn_ignored
from utils.rl.rewards.base import Failures, Reward, RunContext, group_statistics
from utils.rl.rewards.endpoints import EndpointError, EndpointPool, EndpointRefused, EndpointUnusable
from utils.rl.rewards.questions import caption_questions, finish, own_questions, whole_question

# An answer that puts less than this on yes and no together was about to say something else and is not used.
MIN_MASS = 0.5
# The log-odds of a sure answer are limited to this: beyond it they say nothing about the picture.
MAX_LOGIT = 8.0
JPEG_QUALITY = 95
# Every spelling of the two answers; which token ids they are differs from model to model.
YES = ('Yes', 'yes', 'YES', ' Yes', ' yes', ' YES')
NO = ('No', 'no', 'NO', ' No', ' no', ' NO')

REFERENCE_QUESTIONS = (
    'Is every character or main subject that the request takes from the reference images recognisably the same one in the '
    'output {what} (face, hair, body, clothes, colours), except for what the request changes?',
    'Does the output {what} keep the art style and rendering of the reference images, except for what the request changes?',
)
DTYPES = ('bfloat16', 'float16', 'float32')
SERVED_ONLY = ('model', 'api_key_env', 'timeout', 'max_retries', 'max_concurrent', 'wait_minutes')
LOCAL_ONLY = ('batch_size', 'dtype', 'offload')
# Without thinking the probabilities of the first word are read, whatever would be drawn from them.
THINKING_ONLY = ('thinking_effort', 'temperature', 'top_p', 'seed', 'max_tokens')
THINKING_TOKENS = 2048
# What ends the thinking, by family of models.
THINKING_ENDS = ('</think>', '[/THINK]', '</thinking>', '<channel|>')
# The keys of extra_body a judge in the training process has too.
LOCAL_EXTRAS = ('chat_template_kwargs', 'top_k', 'min_p', 'repetition_penalty')
# Asked about a red picture before the run, to see that the judge answers in one word and sees the picture.
PROBE_QUESTIONS = tuple(map(finish, ('Is this picture plain red?', 'Is this picture plain blue?')))


def _red_picture():
    return [('image', Image.new('RGB', (256, 256), (230, 20, 20)))]


def _is_number(value, low, high=math.inf, above=False):
    return (type(value) in (int, float) and math.isfinite(value) and value <= high
            and (value > low if above else value >= low))


def _picture(array, max_side):
    """A uint8 [H, W, 3] picture as PIL, its longer side at most max_side."""
    image = Image.fromarray(torch.as_tensor(array).contiguous().cpu().numpy())
    longest = max(image.size)
    if longest > max_side:
        size = [max(1, round(side * max_side / longest)) for side in image.size]
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def _log_sum(values):
    top = max(values)
    return top + math.log(sum(math.exp(value - top) for value in values))


def _mass(answer):
    # In this order NaN stays NaN.
    return min(math.exp(answer[0]) + math.exp(answer[1]), 1.0)


def _is_answer(answer):
    return _mass(answer) >= MIN_MASS


def _yes(answer):
    """P(yes) among yes and no."""
    return 1 / (1 + math.exp(min(700.0, max(-700.0, answer[1] - answer[0]))))


def comparable(answered):
    """Which images of a prompt can be ranked against each other, and on which questions: every image kept has an answer to
    each question kept. answered: bool [images, questions]. At least half of the questions have to be left, for which images
    with few answers are given up, as few as possible. Returns (image numbers, question numbers)."""
    needed = (answered.shape[1] + 1) // 2
    rows = [i for i in range(len(answered)) if answered[i].sum() >= needed]
    while rows:
        common = answered[rows].all(0)
        if common.sum() >= needed:
            return rows, common.nonzero().flatten().tolist()
        without = {row: int(answered[[r for r in rows if r != row]].all(0).sum()) for row in rows}
        rows.remove(max(rows, key=lambda row: (without[row], -int(answered[row].sum()))))
    return [], []


def _side(text):
    """0 for a word that says yes, 1 for no, None for any other."""
    return {'yes': 0, 'no': 1}.get(text.strip(' \t\r\n*"\'`.,!:_\u0120\u2581').lower())


class _Tally:
    """Counts the images that can no longer be scored, from many threads. `over` is set as soon as there are more than
    allowed, which saves the hours a broken server would take to fail every request one by one."""

    def __init__(self, questions, allowed):
        self.spare = [count - (count + 1) // 2 for count in questions]
        self.allowed = allowed
        self.lost = 0
        self.over = False
        self.reasons = Counter()
        self.lock = threading.Lock()

    def failed(self, image, reason):
        with self.lock:
            self.reasons[reason] += 1
            self.spare[image] -= 1
            if self.spare[image] == -1:
                self.lost += 1
                self.over = self.over or self.lost > self.allowed

    def check_mass(self, image, answer):
        """The answer, or None if it is neither yes nor no."""
        if _is_answer(answer):
            return answer
        self.failed(image, 'the answer was neither yes nor no')
        return None


class _Served:
    """The judge behind one or more servers of the same model."""

    def __init__(self, table, name):
        self.table = table
        self.name = name
        self.pool = None
        self.model = table['model']
        self.thinking = table['thinking']
        self.wait = table['wait_minutes'] * 60
        self.length_key = 'max_tokens'

    def prepare(self, context):
        table = self.table
        headers = None
        if variable := table['api_key_env']:
            key = os.environ.get(variable, '').strip()
            if not key:
                # Shown only if it looks like a name: it may be the key itself.
                shown = f' {variable}' if variable.isupper() else ''
                raise ValueError(f'{self.name}: the environment variable{shown} of api_key_env is not set on this machine')
            headers = {'Authorization': f'Bearer {key}'}
        self.pool = EndpointPool(table['endpoints'], self.name, timeout=table['timeout'], max_retries=table['max_retries'],
                                 max_concurrent=table['max_concurrent'], headers=headers)
        try:
            served = self.pool.check(self._models, seconds=self.wait)
        except EndpointError as e:
            raise EndpointError(
                f'{e}\nIs the server running? For example, in an environment of its own:\n  '
                'vllm serve Qwen/Qwen3-VL-8B-Instruct --served-model-name judge --port 8000 --max-model-len 16384') from None
        self._choose_model(served)
        probes = self.pool.check(self._probe, served)
        if len({(probe['yes'], probe['no']) for probe in probes.values() if probe['yes']}) > 1:
            raise ValueError(f'{self.name}: the endpoints {", ".join(probes)} have different tokenizers, so they are not '
                             'the same model; give each model a [[rl.vlm]] table of its own')
        # A server of another version may refuse what the first one takes: all get the request that works everywhere.
        while len(routes := {probe['route'] for probe in probes.values()}) > 1:
            probes = self.pool.check(lambda url: self._probe(url, max(routes)), probes)
        self.probe = next(iter(probes.values()))
        self.start = context.rank
        self.pool.test = self._late
        return [probe['answers'] for probe in probes.values()]

    def _late(self, url):
        """The test of a server that was not up yet at the start: it has to take the same requests as the others."""
        models = self._models(url)
        if models is not None and self.model not in models:
            raise EndpointUnusable(f'it does not serve {self.model!r} but {", ".join(models) or "nothing"}')
        probe = self._probe(url, self.probe['route'])
        if any(probe[key] != self.probe[key] for key in ('route', 'yes', 'no')):
            raise EndpointUnusable('it needs other requests than the servers the run began with (another version or tokenizer)')

    def _models(self, url):
        try:
            answer = self.pool.get(url, '/models')
        except EndpointRefused as e:
            if e.status in (404, 405) and self.model:
                return None
            raise
        return [entry['id'] for entry in answer.get('data', []) if entry.get('id')]

    def _choose_model(self, served):
        known = {url: models for url, models in served.items() if models is not None}
        if self.model:
            for url, models in known.items():
                if self.model not in models:
                    raise ValueError(f'{self.name}: {url} does not serve the model {self.model!r} but '
                                     f'{", ".join(models) or "none"} (vLLM: the name of --served-model-name)')
            return
        names = {url: models[0] if models else None for url, models in known.items()}
        if None in names.values() or len(set(names.values())) != 1:
            found = ', '.join(f'{name} ({url})' for url, name in names.items())
            raise ValueError(f'{self.name}: the endpoints of one judge share the work and have to serve the same model, but '
                             f'they serve {found}; give each model a [[rl.vlm]] table of its own')
        self.model = next(iter(names.values()))

    def _token_ids(self, url):
        """The ids of the yes and the no spellings that are one token, asked from the server; None if it does not tell (only
        vLLM does)."""
        if not url.endswith('/v1'):
            return None
        found = []
        for words in (YES, NO):
            ids = set()
            for word in words:
                try:
                    answer = self.pool.post('/tokenize', {'model': self.model, 'prompt': word, 'add_special_tokens': False},
                                            url=url[:-len('/v1')])
                    tokens = answer['tokens']
                except (EndpointError, KeyError, TypeError):
                    return None
                if len(tokens) == 1:
                    ids.add(tokens[0])
            found.append(ids)
        yes, no = found
        return (tuple(sorted(yes)), tuple(sorted(no))) if yes and no and not yes & no else None

    def _extras(self, route, yes, no):
        """Ways to ask for the probabilities of the answers, best first: by token id, which nothing can cut off (newer vLLM),
        or the likeliest 20 or 5; each with the switch for thinking, and without it for servers that do not know it. A judge
        that thinks is found in its text, so the tokens have to come as words; without probabilities its answer counts as
        sure."""
        ways = [{'logprobs': True, 'top_logprobs': 20}, {'logprobs': True, 'top_logprobs': 5}]
        if self.thinking:
            ways.append({})
        else:
            by_id = {'logprobs': True, 'logprob_token_ids': [*yes, *no], 'return_tokens_as_token_ids': True}
            ways.insert(0, by_id if yes else None)
        way = ways[route // 2]
        return way if way is None or route % 2 else {**way, 'chat_template_kwargs': {'enable_thinking': self.thinking}}

    def _payload(self, content, extras):
        table = self.table
        payload = {'model': self.model, 'messages': [{'role': 'user', 'content': content}], 'temperature': 0.0,
                   self.length_key: 1}
        if self.thinking:
            payload.update({'temperature': table['temperature'], self.length_key: table['max_tokens']})
            payload.update({field: table[key] for field, key in (('top_p', 'top_p'), ('seed', 'seed'),
                                                                 ('reasoning_effort', 'thinking_effort'))
                            if table[key] not in (None, '')})
        own = dict(table['extra_body'])
        options = {**extras.get('chat_template_kwargs', {}), **own.pop('chat_template_kwargs', {})}
        return {**payload, **extras, **({'chat_template_kwargs': options} if options else {}), **own}

    def _probe(self, url, start=0):
        """Asks one server two questions about a red picture, trying the ways of _extras from `start` on."""
        yes, no = ((), ()) if self.thinking else self._token_ids(url) or ((), ())
        reason = None
        for route in range(start, 6):
            if (extras := self._extras(route, yes, no)) is None:
                continue
            try:
                answers = []
                for question in PROBE_QUESTIONS:
                    payload = self._payload(self._content(_red_picture(), question, {}), extras)
                    try:
                        answer = self.pool.post('/chat/completions', payload, url=url)
                    except EndpointRefused as e:
                        if 'max_completion_tokens' not in str(e) or self.length_key not in payload:
                            raise
                        # Newer public models know the limit by this name only.
                        payload['max_completion_tokens'] = payload.pop(self.length_key)
                        answer = self.pool.post('/chat/completions', payload, url=url)
                        self.length_key = 'max_completion_tokens'
                    read = self._read_after_thinking(answer) if self.thinking else self._read(answer, yes, no)
                    if read is None or not _is_answer(read):
                        choice = (answer.get('choices') or [{}])[0]
                        begins = str((choice.get('message') or {}).get('content'))[:40]
                        share = self._unread(answer) if read is None else \
                            f'yes and no have a probability of {_mass(read):.3f} together'
                        # Said of the first way that got an answer: that is how the model is meant to be asked.
                        reason = reason or f'{share}; the answer begins with {begins!r}'
                        break
                    answers.append(read)
                else:
                    return {'route': route, 'extras': extras, 'yes': yes, 'no': no, 'answers': answers}
            except EndpointRefused as e:
                if e.status in (401, 403, 404):
                    raise
                refusal = str(e)
        needs = 'end its thinking with yes or no' if self.thinking else \
            'return log-probabilities and answer without thinking first (or set thinking = true)'
        raise EndpointUnusable(f'{url} does not answer a yes/no question about a picture{"" if self.thinking else " in one word"}'
                               f': {reason or refusal}. The judge has to read pictures, {needs}')

    def _unread(self, answer):
        """Why _read found no yes or no."""
        if not self.thinking:
            return 'no probabilities of yes or no came back'
        if (answer.get('choices') or [{}])[0].get('finish_reason') == 'length':
            return f'it was still thinking after max_tokens = {self.table["max_tokens"]}'
        return 'the answer after the thinking was neither yes nor no'

    def _read_after_thinking(self, answer):
        """_read for a judge that thinks first: at the first word after the thinking."""
        try:
            choice = answer['choices'][0]
            text = choice['message'].get('content') or ''
        except (KeyError, IndexError, TypeError, AttributeError):
            return None
        # A server without a reasoning parser leaves the thinking in the text.
        ended = [text.rfind(end) + len(end) for end in THINKING_ENDS if end in text]
        if not ended and choice.get('finish_reason') == 'length':
            return None
        text = text[max(ended, default=0):].strip()
        words = text.split()
        side = _side(words[0]) if words else None
        if side is None:
            return None
        sure = (0.0, -9999.0) if side == 0 else (-9999.0, 0.0)
        entries = (choice.get('logprobs') or {}).get('content') or []
        # The entries may begin with those of the thinking: the answer's are the last ones that spell it.
        spelled, start = '', len(entries)
        while start and text not in spelled:
            start -= 1
            spelled = str(entries[start].get('token', '')) + spelled
        if text not in spelled:
            return sure
        entry = next((entry for entry in entries[start:] if _side(str(entry.get('token', ''))) is not None), None)
        read = None if entry is None or not entry.get('top_logprobs') else self._read(
            {'choices': [{'logprobs': {'content': [entry]}}]}, (), ())
        return sure if read is None else read

    def _read(self, answer, yes, no):
        """(log P(yes), log P(no)) of the first token of a chat completion; None if neither was among the likeliest."""
        try:
            entries = answer['choices'][0]['logprobs']['content'][0]['top_logprobs']
            values = [(str(entry['token']), max(-9999.0, float(entry['logprob']))) for entry in entries]
        except (KeyError, IndexError, TypeError, ValueError):
            return None
        sides = ([], [])
        ids = {f'token_id:{i}': side for side, group in enumerate((yes, no)) for i in group}
        for token, value in values:
            side = ids.get(token, {'yes': 0, 'no': 1}.get(token.strip().lower()))
            if side is not None and not math.isnan(value):
                sides[side].append(value)
        if not any(sides):
            return None
        # A side that is not among the likeliest is no likelier than the last of them.
        least = min(value for _, value in values)
        return tuple(_log_sum(side) if side else least for side in sides)

    def _content(self, parts, question, encoded):
        content = []
        for kind, value in parts:
            if kind == 'text':
                content.append({'type': 'text', 'text': value})
            else:
                url = encoded.get(id(value)) or self._encode(value)
                content.append({'type': 'image_url', 'image_url': {'url': url}})
        return content + [{'type': 'text', 'text': question}]

    @staticmethod
    def _encode(image):
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=JPEG_QUALITY, subsampling=0)
        return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()

    def _alive(self, url):
        try:
            self.pool.get(url, '/models')
        except EndpointRefused:
            pass

    def answer(self, parts, jobs, tally):
        """The (log P(yes), log P(no)) of each job (image number, question), None where there is none. parts: what each image
        is shown as."""
        images = {id(value): value for shown in parts for kind, value in shown if kind == 'image'}
        encoded = {}
        for key, url in zip(images, self.pool.map(self._encode, images.values())):
            if isinstance(url, Exception):
                raise url
            encoded[key] = url
        urls = self.pool.urls
        down = []

        def ask(job):
            image, question = job
            if tally.over or down:
                return None
            payload = self._payload(self._content(parts[image], question, encoded), self.probe['extras'])
            outages = self.pool.outages
            for _ in range(3):
                try:
                    # The questions about one picture go to one server where possible: it has read the picture already.
                    answer = self.pool.post('/chat/completions', payload, prefer=urls[(self.start + image) % len(urls)])
                except EndpointRefused as e:
                    tally.failed(image, str(e))
                    return None
                except EndpointError as e:
                    try:
                        self.pool.wait_until_alive(self._alive, self.wait)
                    except EndpointError as gone:
                        down.append(gone)
                        return None
                    if self.pool.outages == outages:
                        # The servers are well: it was this request.
                        tally.failed(image, str(e))
                        return None
                    outages = self.pool.outages
                    reason = str(e)
                    continue
                read = self._read_after_thinking(answer) if self.thinking else \
                    self._read(answer, self.probe['yes'], self.probe['no'])
                if read is None:
                    tally.failed(image, self._unread(answer) if self.thinking else 'the answer was neither yes nor no')
                    return None
                return tally.check_mass(image, read)
            tally.failed(image, reason)
            return None

        answers = self.pool.map(ask, jobs)
        for answer in answers:
            if isinstance(answer, Exception):
                raise answer
        if down:
            raise down[0]
        return answers


class _AnswerReader:
    """A logits processor that watches a batch being generated: notes for each row the log-probabilities of yes and no where
    its answer begins, and ends the thinking of a row that has no room left for an answer."""

    def __init__(self, prompt, room, end, close, blank, yes, no):
        self.prompt, self.room, self.end, self.close, self.blank = prompt, room, end, close, blank
        self.yes, self.no = yes, no
        self.answers = {}
        self.forced = {}

    def __call__(self, ids, scores):
        done = ids[:, self.prompt:]
        for row in range(len(ids)):
            if row in self.answers:
                continue
            tokens = done[row].tolist()
            if row in self.forced and self.forced[row]:
                self._force(scores, row)
            elif self.end in tokens:
                if set(tokens[tokens.index(self.end) + 1:]) <= self.blank:
                    logp = scores[row].float().log_softmax(-1)
                    likeliest = int(logp.argmax())
                    # Not drawn: the answer is read from its probabilities.
                    scores[row] = -math.inf
                    scores[row, likeliest] = 0
                    if likeliest not in self.blank:
                        self.answers[row] = (float(logp[self.yes].logsumexp(-1)), float(logp[self.no].logsumexp(-1)))
            elif len(tokens) + len(self.close) + 2 >= self.room:
                self.forced[row] = list(self.close)
                self._force(scores, row)
        return scores

    def _force(self, scores, row):
        token = self.forced[row].pop(0)
        scores[row] = -math.inf
        scores[row, token] = 0

    def finished(self, ids, scores, **kwargs):
        """The stopping criterion: which rows have answered."""
        return torch.tensor([row in self.answers for row in range(len(ids))], device=ids.device)


class _Local:
    """The judge in the training process, one copy on the GPU of every replica."""

    def __init__(self, table, name):
        self.table = table
        self.name = name

    def prepare(self, context):
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:
            raise ImportError(f'{self.name}: a judge in the training process needs transformers 5 or later '
                              f'(pip install -U transformers): {e}') from e
        from utils.isolate_rng import isolate_rng
        self.device = context.device
        path = self.table['path']
        with isolate_rng(include_cuda=self.device.type == 'cuda'):
            self.processor = AutoProcessor.from_pretrained(path)
            # Straight to the GPU: every replica of a machine would otherwise hold a copy in main memory for a while.
            self.model = AutoModelForImageTextToText.from_pretrained(
                path, dtype=getattr(torch, self.table['dtype']), attn_implementation='sdpa',
                device_map={'': str(self.device)})
        self.model.requires_grad_(False).eval()
        tokenizer = self.processor.tokenizer
        ids = [sorted({tokens[0] for word in words if len(tokens := tokenizer.encode(word, add_special_tokens=False)) == 1})
               for words in (YES, NO)]
        if not all(ids) or set(ids[0]) & set(ids[1]):
            raise ValueError(f'{self.name}: yes and no are not single tokens of their own for the model in {path}')
        self.yes, self.no = ids
        template = str(getattr(self.processor, 'chat_template', None) or tokenizer.chat_template)
        table = self.table
        # Qwen3.5 and later think first unless told not to; a template without the switch would warn about it.
        self.template_options = {'enable_thinking': table['thinking']} if 'enable_thinking' in template else {}
        if table['thinking_effort'] and table['thinking']:
            if 'reasoning_effort' in template:
                self.template_options['reasoning_effort'] = table['thinking_effort']
            else:
                warn_ignored(f'{self.name}: thinking_effort is ignored: the chat template of {path} has no reasoning_effort')
        self.template_options.update(table['extra_body'].get('chat_template_kwargs', {}))
        if table['thinking']:
            self._prepare_thinking(tokenizer)
        self.rollout = 0
        answers = self._ask([(_red_picture(), question) for question in PROBE_QUESTIONS])
        if not all(answer is not None and _is_answer(answer) for answer in answers):
            if table['thinking']:
                raise ValueError(f'{self.name}: the model in {path} does not end its thinking about a picture with yes or '
                                 'no; is it a model that thinks?')
            shares = ' and '.join(f'{_mass(answer):.3f}' for answer in answers)
            raise ValueError(f'{self.name}: the model in {path} does not answer a yes/no question about a picture in one '
                             f'word (yes and no together have probabilities of {shares}); it has to be an instruction '
                             'model that reads pictures and answers without thinking first (or set thinking = true)')
        self._rest()
        return [answers]

    def _rest(self):
        if self.table['offload'] and self.device.type != 'cpu':
            self.model.to('cpu')
            torch.cuda.empty_cache()

    def _prepare_thinking(self, tokenizer):
        known = tokenizer.get_vocab()
        end = next((end for end in THINKING_ENDS if end in known), None)
        if end is None:
            raise ValueError(f'{self.name}: thinking = true, and the model in {self.table["path"]} has none of the words that '
                             f'end the thinking of other models ({", ".join(THINKING_ENDS)})')
        self.end = known[end]
        self.close = [self.end, *tokenizer.encode('\n\n', add_special_tokens=False)]
        self.blank = {tokens[0] for text in ('\n', '\n\n', ' ', '**', ' **', '"')
                      if len(tokens := tokenizer.encode(text, add_special_tokens=False)) == 1}

    def _ask(self, asked):
        return self._think(asked) if self.table['thinking'] else self._forward(asked)

    @torch.no_grad()
    def _think(self, asked):
        """_forward for a judge that thinks first; None for an answer that did not come."""
        from transformers import LogitsProcessorList, StoppingCriteriaList

        from utils.isolate_rng import isolate_rng
        table = self.table
        batch = self._batch(asked)
        reader = _AnswerReader(batch['input_ids'].shape[1], table['max_tokens'], self.end, self.close, self.blank, self.yes,
                               self.no)
        options = {key: value for key, value in table['extra_body'].items() if key in LOCAL_EXTRAS[1:]}
        draws = table['temperature'] > 0
        if draws:
            options.update(temperature=table['temperature'], top_p=1.0 if table['top_p'] is None else table['top_p'])
            # The model's own generation_config may have one.
            options.setdefault('top_k', 0)
        else:
            options = {key: value for key, value in options.items() if key == 'repetition_penalty'}
            options.update(temperature=None, top_p=None, top_k=None)
        with isolate_rng(include_cuda=self.device.type == 'cuda'), torch.autocast(self.device.type, enabled=False):
            # Without a seed another draw in every batch, and the same ones when the run is repeated.
            torch.manual_seed(table['seed'] if table['seed'] is not None else self.rollout)
            self.model.generate(**batch, max_new_tokens=table['max_tokens'], do_sample=draws, **options,
                                logits_processor=LogitsProcessorList([reader]),
                                stopping_criteria=StoppingCriteriaList([reader.finished]))
        self.rollout += 1
        return [reader.answers.get(row) for row in range(len(asked))]

    def _batch(self, asked):
        conversations = [[{'role': 'user', 'content': [
            {'type': 'text', 'text': value} if kind == 'text' else {'type': 'image', 'image': value} for kind, value in parts
        ] + [{'type': 'text', 'text': question}]}] for parts, question in asked]
        # Padded on the left, so that the last position is the answer's in every row.
        return self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt',
            **self.template_options, processor_kwargs={
                'padding': True, 'padding_side': 'left', 'device': str(self.device)}).to(self.device)

    @torch.no_grad()
    def _forward(self, asked):
        batch = self._batch(asked)
        with torch.autocast(self.device.type, enabled=False):
            logits = self.model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        logp = logits.log_softmax(-1)
        sides = torch.stack([logp[:, self.yes].logsumexp(-1), logp[:, self.no].logsumexp(-1)], 1)
        return [tuple(row) for row in sides.tolist()]

    def answer(self, parts, jobs, tally):
        if self.table['offload']:
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            self.model.to(self.device)
        answers = []
        try:
            size = self.table['batch_size']
            for start in range(0, len(jobs), size):
                RunContext.leave_on_sigterm()
                if tally.over:
                    return answers + [None] * (len(jobs) - len(answers))
                asked = jobs[start:start + size]
                read = self._ask([(parts[image], question) for image, question in asked])
                for (image, _), answer in zip(asked, read):
                    if answer is None:
                        tally.failed(image, 'the thinking did not end with an answer')
                    answers.append(None if answer is None else tally.check_mass(image, answer))
        finally:
            self._rest()
        return answers


class VLMJudge(Reward):
    """How well a picture shows its caption, as a vision-language model sees it. Each [[rl.vlm]] table is one judge."""

    defaults = {
        'model': '', 'endpoints': [], 'path': '', 'api_key_env': '', 'questions': 'auto', 'reference_questions': True,
        'max_questions': 8, 'max_side': 1024, 'frames': 4, 'score': 'prob', 'thinking': False, 'thinking_effort': '',
        # None: 2048.
        'max_tokens': None, 'temperature': 0.0, 'top_p': None, 'seed': None, 'extra_body': {},
        # None: 60 seconds, or 600 for a judge that thinks.
        'timeout': None, 'max_retries': 4,
        'max_concurrent': 32, 'max_failure_ratio': 0.1, 'wait_minutes': 10, 'batch_size': 4, 'dtype': 'bfloat16',
        'offload': False,
        # None: 0.02 for score = 'prob', 0.25 for 'logit', about what bf16 rounding does to each.
        'std_floor': None,
    }

    def __init__(self, table, name):
        table = dict(table)
        if table['std_floor'] is None:
            table['std_floor'] = 0.25 if table['score'] == 'logit' else 0.02
        given = {key for key in THINKING_ONLY if table[key] != self.defaults[key]}
        if table['timeout'] is None:
            table['timeout'] = 600 if table['thinking'] is True else 60
        if table['max_tokens'] is None:
            table['max_tokens'] = THINKING_TOKENS
        self._check(table, name)
        if isinstance(table['endpoints'], str):
            table['endpoints'] = [table['endpoints']] if table['endpoints'] else []
        super().__init__(table, name)
        served = bool(table['endpoints'])
        if served == bool(table['path']):
            raise ValueError(f'{name}: exactly one of endpoints (servers that run the judge) and path (a model to run in '
                             f'the training process) is needed, got {"both" if served else "neither"}')
        if served:
            table['endpoints'] = [self._base_url(url, name) for url in table['endpoints']]
            EndpointPool(table['endpoints'], name)
        unused = [key for key in (LOCAL_ONLY if served else SERVED_ONLY)
                  if table[key] != self.defaults[key] and not (key == 'timeout' and table[key] in (60, 600))]
        if given and not table['thinking']:
            warn_ignored(f'{name}: {", ".join(key for key in THINKING_ONLY if key in given)} ignored: with thinking = false the '
                         'judge says one word, whose probability is the score; nothing is drawn')
        if not served and (extras := [key for key in table['extra_body'] if key not in LOCAL_EXTRAS]):
            warn_ignored(f'{name}: {", ".join(extras)} of extra_body are for a server and ignored for a judge in the training '
                         f'process, which knows {", ".join(LOCAL_EXTRAS)}')
        extra_body = table['extra_body']
        idle = []
        if not table['thinking'] and not served:
            idle = [f'{key} of extra_body' for key in LOCAL_EXTRAS[1:] if key in extra_body]
        elif table['thinking'] and table['temperature'] == 0:
            idle = ['top_p'] * (table['top_p'] is not None) + [f'{key} of extra_body' for key in ('top_k', 'min_p')
                                                               if key in extra_body]
        if idle:
            warn_ignored(f'{name}: {", ".join(idle)} ignored: nothing is drawn with '
                         f'{"temperature = 0" if table["thinking"] else "thinking = false"}')
        if table['questions'] != 'auto' and table['max_questions'] != self.defaults['max_questions']:
            unused.append('max_questions')
        if self.applies_to == 'no_reference' and table['reference_questions'] is not True:
            unused.append('reference_questions')
        if unused:
            why = 'endpoints' if served else 'path'
            warn_ignored(f'{name}: {", ".join(unused)} do not apply here and are ignored (the judge is given by {why}; '
                         "max_questions is for questions = 'auto'; reference_questions is for prompts with references)")
        self.remote = served
        self.judge = (_Served if served else _Local)(table, self.name)
        self._metrics = {}
        self.failures = Failures(self.name, table['max_failure_ratio'])

    @staticmethod
    def _base_url(url, name):
        if not isinstance(url, str):
            raise ValueError(f'{name}: endpoints must be a list of addresses like "http://10.0.0.2:8000/v1", got {url!r}')
        url = url.strip().rstrip('/')
        if url.endswith('/chat/completions'):
            raise ValueError(f'{name}: an endpoint ends in /v1, without /chat/completions, got {url!r}')
        # 'http://host:8000' can only mean the usual place.
        return url if urlsplit(url).path else url + '/v1'

    def _check(self, table, name):
        def need(key, fine, allowed):
            if not fine:
                raise ValueError(f'{name}: {key} must be {allowed}, got {table[key]!r}')

        for key in ('model', 'path'):
            need(key, isinstance(table[key], str), 'a string')
        need('endpoints', isinstance(table['endpoints'], (str, list)), 'a list of addresses like "http://10.0.0.2:8000/v1"')
        variable = table['api_key_env']
        if not isinstance(variable, str) or (variable and not (variable.isidentifier() and variable.isascii()
                                                               and len(variable) <= 64)):
            # Not repeated: it may be the key itself.
            raise ValueError(f'{name}: api_key_env must be the name of an environment variable that holds the key, not the '
                             'key itself')

        def texts(value):
            return isinstance(value, list) and value and all(isinstance(text, str) and text.strip() for text in value)

        need('questions', table['questions'] in ('auto', 'caption') or texts(table['questions']),
             "'auto', 'caption' or a list of questions, which may contain {caption}")
        need('reference_questions', type(table['reference_questions']) is bool or texts(table['reference_questions']),
             'true, false or a list of questions')
        for key, low in (('max_questions', 1), ('max_side', 64), ('frames', 1), ('max_retries', 0), ('max_concurrent', 1),
                         ('batch_size', 1), ('max_tokens', 16)):
            need(key, type(table[key]) is int and table[key] >= low, f'a whole number of at least {low}')
        need('score', table['score'] in ('prob', 'logit'), "'prob' or 'logit'")
        need('timeout', _is_number(table['timeout'], 0, above=True), 'a number of seconds above 0')
        need('wait_minutes', _is_number(table['wait_minutes'], 0), 'a number of at least 0')
        need('max_failure_ratio', _is_number(table['max_failure_ratio'], 0, 1), 'between 0 and 1')
        need('std_floor', _is_number(table['std_floor'], 0, above=True), 'a number above 0')
        need('dtype', table['dtype'] in DTYPES, f'one of {", ".join(DTYPES)}')
        for key in ('offload', 'thinking'):
            need(key, type(table[key]) is bool, 'true or false')
        need('thinking_effort', isinstance(table['thinking_effort'], str), "a word the model knows, like 'low', 'medium', 'high'")
        need('temperature', _is_number(table['temperature'], 0), 'a number of at least 0')
        need('top_p', table['top_p'] is None or _is_number(table['top_p'], 0, 1, above=True), 'above 0 and at most 1')
        need('seed', table['seed'] is None or type(table['seed']) is int, 'a whole number')
        need('extra_body', isinstance(table['extra_body'], dict)
             and isinstance(table['extra_body'].get('chat_template_kwargs', {}), dict), 'a table')

    def prepare(self, context):
        super().prepare(context)
        for red, blue in self.judge.prepare(context):
            if _yes(red) <= _yes(blue):
                print(f'WARNING: {self.name}: asked about a plain red picture, the judge finds red (P(yes) {_yes(red):.2f}) '
                      f'no likelier than blue ({_yes(blue):.2f}): it may not see the pictures', flush=True)

    def _questions(self, caption, rollout, what, request):
        """(questions about the caption, questions about the references) for one prompt, the same on every replica."""
        table = self.table
        about = []
        if request and (own := table['reference_questions']):
            about = [q.replace('{what}', what) for q in REFERENCE_QUESTIONS] if own is True else own
            about = own_questions(about, caption)
        if table['questions'] == 'caption':
            return whole_question(caption, what, request), about
        if table['questions'] != 'auto':
            return own_questions(table['questions'], caption), about
        # Another choice in every rollout, so that a long caption is covered over time.
        rng = random.Random(f'{self.context.seed}/{rollout}/{caption}')
        limit = max(1, table['max_questions'] - len(about))
        return caption_questions(caption, limit, rng, what, request), about

    def _show(self, frames, references):
        """What the judge is shown before the question, as ('text', ...) and ('image', ...) in order."""
        parts = []
        for number, picture in enumerate(references, 1):
            parts += [('text', f'Reference image {number}:'), ('image', picture)]
        if len(frames) == 1:
            return parts + ([('text', 'Output image:')] if references else []) + [('image', frames[0])]
        parts.append(('text', f'{"Output video" if references else "A video"}, shown as {len(frames)} frames in order.'))
        for number, frame in enumerate(frames, 1):
            parts += [('text', f'Frame {number} of {len(frames)}:'), ('image', frame)]
        return parts

    def _frames(self, video):
        count = min(self.table['frames'], len(video))
        picks = [round(i * (len(video) - 1) / (count - 1)) for i in range(count)] if count > 1 else [(len(video) - 1) // 2]
        return [_picture(video[i], self.table['max_side']) for i in picks]

    def score(self, batch):
        started = time.monotonic()
        scores = torch.full((len(batch),), float('nan'))
        prompts, parts, jobs = [], [], []
        for group in batch.groups.unique(sorted=True).tolist():
            rows = (batch.groups == group).nonzero().flatten().tolist()
            references = batch.references[rows[0]]
            if not self.applies(references):
                continue
            what = 'video' if min(self.table['frames'], len(batch.images[rows[0]])) > 1 else 'image'
            about_caption, about_references = self._questions(batch.captions[rows[0]], batch.rollout, what, bool(references))
            questions = about_caption + about_references
            if not questions:
                continue
            pictures = [_picture(picture, self.table['max_side']) for picture in references]
            first = len(parts)
            parts += [self._show(self._frames(batch.images[row]), pictures) for row in rows]
            jobs += [(number, first + i, question) for number, question in enumerate(questions) for i in range(len(rows))]
            prompts.append((rows, first, len(about_caption), len(questions)))
        self._metrics = {}
        if not jobs:
            return scores
        # Each picture's first question before any second one, by which time the server has read the picture.
        jobs.sort(key=lambda job: job[0])
        counts = [count for rows, _, _, count in prompts for _ in rows]
        most = max(len(rows) for rows, _, _, _ in prompts)
        tally = _Tally(counts, max(self.failures.share_at_once() * len(parts), most))
        answers = self.judge.answer(parts, [job[1:] for job in jobs], tally)
        table = torch.full((len(parts), max(counts), 2), float('nan'), dtype=torch.float64)
        for (number, image, _), answer in zip(jobs, answers):
            if answer is not None:
                table[image, number] = torch.tensor(answer, dtype=torch.float64)
        for rows, first, split, count in prompts:
            block = table[first:first + len(rows), :count]
            kept, common = comparable(~block.isnan().any(-1))
            for i in kept:
                scores[rows[i]] = self._combine(block[i, common], [number < split for number in common])
        asked = [row for rows, _, _, _ in prompts for row in rows]
        self._report(batch, scores, table, asked, len(jobs), tally, time.monotonic() - started)
        return scores

    def _combine(self, answers, about_caption):
        """One number of an image's answers [questions, 2]. With references, the caption's questions and the references' are
        two parts: a mean of all would reward copying a reference and ignoring the request."""
        odds = answers[:, 0] - answers[:, 1]
        logit = self.table['score'] == 'logit'
        values = odds.clamp(-MAX_LOGIT, MAX_LOGIT) if logit else odds.sigmoid()
        about_caption = torch.tensor(about_caption)
        parts = [part.mean() for part in (values[about_caption], values[~about_caption]) if len(part)]
        if len(parts) == 1:
            return float(parts[0])
        return float(min(parts) if logit else (parts[0] * parts[1]).sqrt())

    def _report(self, batch, scores, table, rows, asked, tally, seconds):
        """rows: the images the judge was asked about; asked: how many questions."""
        images = len(rows)
        lost = [int(batch.groups[row]) for row in rows if not math.isfinite(scores[row])]
        reasons = [f'{count} x {reason}' for reason, count in tally.reasons.most_common(3)]
        if tally.over:
            # The rest was not asked any more once there were too many.
            raise RuntimeError(f'{self.name}: at least {tally.lost} of {images} images got no score, more than '
                               f'max_failure_ratio = {self.failures.ratio:g} allows, although a server is up: '
                               + '; '.join(reasons))
        self.failures.judge(lost, images, reasons)
        known = table[~table.isnan().any(-1)]
        _, spread, number = group_statistics(scores, batch.groups, int(batch.groups.max()) + 1)
        spread = spread[number > 1]
        nan = float('nan')
        self._metrics = {
            'p_yes': known.diff(dim=-1).neg().sigmoid().mean().item(),
            'yes_no_mass': known.exp().sum(-1).clamp(max=1).mean().item(),
            'failures': len(lost) / images,
            'lost_answers': 1 - len(known) / asked,
            'spread': spread.mean().item() if len(spread) else nan,
            'no_difference': (spread < self.std_floor).double().mean().item() if len(spread) else nan,
            'questions': asked / images,
            'seconds': seconds,
        }

    def metrics(self):
        return self._metrics
