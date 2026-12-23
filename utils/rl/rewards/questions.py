"""Turns a caption into yes/no questions about a picture, for the VLM judge. "Yes" is always the good answer.

A caption may be prose, a list of tags, JSON, or lines of the first two, all in one dataset. One question about 20 facts
is answered "no" for every image of the prompt or "yes" for every one, which ranks nothing, so each sentence, small group of
tags or JSON element becomes a question of its own. What cannot be seen in a picture (quality, rating, artist, year) is left
out."""

import json
import math
import re

from utils.common import warn_ignored

ANSWER = 'Answer with only Yes or No.'
# A caption or a part of it that is longer is cut: a server refuses a request longer than its context.
MAX_CHARS = 4000
MAX_TAGS_PER_QUESTION = 5
MAX_TEXT_QUESTIONS = 3

# Tags that say nothing a picture shows. Compared in lower case with spaces for underscores.
_QUALITY = {
    'masterpiece', 'best quality', 'high quality', 'highest quality', 'great quality', 'good quality', 'amazing quality',
    'normal quality', 'average quality', 'medium quality', 'low quality', 'bad quality', 'worst quality', 'top quality',
    'very aesthetic', 'aesthetic', 'displeasing', 'very displeasing', 'highres', 'absurdres', 'incredibly absurdres',
    'lowres', 'high resolution', 'low resolution', 'ultra detailed', 'extremely detailed', 'highly detailed',
    'intricate details', 'ultra high res', 'uhd', 'hdr', 'hd', '4k', '8k', '16k', 'huge filesize',
    'trending on artstation', 'award winning', 'award-winning', 'commentary', 'english commentary', 'commentary request',
    'partial commentary', 'translated', 'translation request', 'source request', 'artist request', 'character request',
    'copyright request', 'commission', 'bad id', 'bad pixiv id', 'bad twitter id', 'md5 mismatch', 'revision',
    'duplicate', 'nsfw', 'sfw', 'resized', 'upscaled', 'third-party edit',
}
# Tags for what is stamped on a picture rather than drawn in it, and for its faults. A caption that carries one tells where
# the training picture came from; asking for more of it would teach the model watermarks and bad hands.
STAMPS = re.compile(r'(artist|character|copyright|company|group|circle|song)_name|(\w+_)?(signature|watermark|username)'
                    r'|artist_logo|(twitter|patreon|weibo|pixiv|instagram|tumblr|fanbox|deviantart)_logo|web_address|dated'
                    r'|copyright_notice|content_rating|page_number|meta|tag|bad_(anatomy|hands|feet|proportions|perspective)'
                    r'|artistic_error|(jpeg|compression|scan|video|upscaling)_artifacts|artifacts|moire')
# Words that are such tags between commas, but may well be part of a sentence.
_ONLY_AS_TAG = {'newest', 'recent', 'mid', 'early', 'late', 'old', 'oldest', 'new', 'safe', 'sensitive', 'questionable',
                'explicit', 'general', 'suggestive'}
_INVISIBLE = re.compile(r'score \d+( up| down)?|(year )?(19|20)\d\d|(19|20)\d\ds|@.+|by (?!the |a |an )[\w .-]{1,40}|'
                        r'(artist|rating|source|year|meta|quality|copyright|series|character|lora|date|model|user) ?:.*|'
                        r'<.*>')
_INVISIBLE_LABELS = {'artist', 'artists', 'rating', 'source', 'year', 'meta', 'metadata', 'quality', 'copyright', 'score',
                     'resolution', 'aspect ratio', 'aspect_ratio', 'date', 'url'}
# What a picture is not to show, up to the end of the line.
_NEGATIVE_LINE = re.compile(r'\s*(?:[-*•#]+\s+)?\**negatives?([ _]?(prompts?|tags?))?\**\s*[:：]\**\s*(.*)', re.IGNORECASE)
# The last line of the text image generators write into their files.
_GENERATOR_LINE = re.compile(r'\s*Steps: \d+, .*')
# In front of a line, these only say what kind of text follows.
_LABELS = {'special', 'tag', 'tags', 'keywords', 'danbooru', 'danbooru tags', 'general', 'general tags', 'booru', 'caption',
           'description', 'prompt', 'image description', 'natural language', 'nl', 'content'}
_LABEL = re.compile(r'\s*([A-Za-z][\w -]{0,30}?)\s*[:：](\s*)(?=\S)')
_COUNT = re.compile(r'(\d+)(\+?) ?(girl|boy)s?')
_NUMBERS = ('no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')
_CJK = re.compile(r'[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]')
_ABBREVIATION = re.compile(r'(?:^|[\s(])(?:mr|mrs|ms|dr|st|vs|e\.g|i\.e|etc|no|jr|sr|approx|[ap]\.m|\w)\.$', re.IGNORECASE)
_QUOTED = re.compile(r'"([^"\n]{1,80})"|“([^”\n]{1,80})”|「([^」\n]{1,80})」')
_WRITING = re.compile(r'\b(text|texts|sign|signs|reads?|reading|says|saying|written|writes|letters?|lettering|caption|title|'
                      r'titled|words?|labels?|labell?ed|logo|slogan|inscription|printed|headline|'
                      r'speech bubble)\b|写着|文字|字样',
                      re.IGNORECASE)


def _clean(text):
    """One line, without the control tokens of a chat template, which would break the judge's own prompt."""
    return ' '.join(re.sub(r'<\|[^|<>]*\|>', ' ', text).split())


def _cut(text):
    text = _clean(text)
    if len(text) <= MAX_CHARS:
        return text
    warn_ignored(f'a caption is longer than {MAX_CHARS} characters; the VLM judge is asked about its beginning')
    return text[:MAX_CHARS].rsplit(' ', 1)[0]


def finish(question):
    """The question with the instruction to answer in one word, unless it has one."""
    question = question.strip()
    return question if re.search(r'yes or no', question, re.IGNORECASE) else f'{question} {ANSWER}'


def _words(text):
    """About how many words: Chinese and Japanese have no spaces, two characters there are about a word."""
    return math.ceil(len(_CJK.findall(text)) / 2) + len(re.findall(r'[^\W_]+(?:[\'’-][^\W_]+)*', _CJK.sub(' ', text)))


def _pieces(text):
    return [piece for piece in (p.strip() for p in re.split(r'[,，、\n]', text)) if piece]


def _tag(piece):
    """A tag as words: 'red_hair' -> 'red hair', '(sword:1.2)' -> 'sword', 'miku \\(cosplay\\)' -> 'miku (cosplay)'."""
    weighted = re.fullmatch(r'[(\[]+([^()]*?)(?::\s*[\d.]+)?[)\]]+', piece)
    piece = weighted[1] if weighted else piece
    # '(red hair, blue eyes:1.2)' was cut at the comma.
    bare = re.sub(r'\\[()\[\]]', '', piece)
    opened, closed = (sum(map(bare.count, pair)) for pair in ('([', ')]'))
    if opened > closed:
        piece = piece.lstrip('([')
    elif closed > opened and re.search(r'[^\W\d_]', piece):
        piece = re.sub(r'(:\s*[\d.]+)?\s*(?<!\\)[)\]]+$', '', piece)
    piece = piece.replace('\\(', '(').replace('\\)', ')').strip(' .;')
    # '^_^' has no letters and stays as it is.
    return piece.replace('_', ' ') if re.search(r'[^\W\d_]', piece) else piece


def is_visible(tag):
    """Whether a picture can show it."""
    tag = tag.lower().strip()
    if tag in _QUALITY or tag in _ONLY_AS_TAG or _INVISIBLE.fullmatch(tag) or STAMPS.fullmatch(re.sub(r'[\s_]+', '_', tag)):
        return False
    # Emoticons (':d', '^_^') and other tags without a word in them mean nothing to a judge.
    return bool(re.search(r'[^\W\d_]{2}', tag) or _CJK.search(tag) or _COUNT.fullmatch(tag))


def _known_tag(piece):
    tag = _tag(piece).lower()
    return bool('_' in piece or _COUNT.fullmatch(tag) or tag == 'solo' or tag in _QUALITY or _INVISIBLE.fullmatch(tag))


def split_tags(text):
    """The tags of a line, or None for prose."""
    words = text.split()
    if not re.search('[,，、]', text) and len(words) > 1 and sum('_' in w for w in words) * 2 >= len(words):
        return words
    pieces = _pieces(text)
    if len(pieces) < 3:
        # Too short to tell by its shape: "a cat, sleeping" is prose.
        return pieces if pieces and all(_words(p) <= 4 for p in pieces) and any(_known_tag(p) for p in pieces) else None
    ends = re.findall(r'[.!?。！？]["”)]?(?=\s|$)', text.strip())
    if len(ends) > 1 or (ends and not any(_known_tag(p) for p in pieces)):
        return None
    lengths = sorted(_words(piece) for piece in pieces)
    if lengths[len(lengths) // 2] > 3 or sum(n > 5 for n in lengths) * 4 >= len(lengths):
        return None
    return pieces


def _leading_tags(line):
    """(tags, prose) of '1girl, solo, red hair, A girl with red hair stands in a garden.'"""
    pieces = [p.strip() for p in re.split('[,，]', line)]
    for i, piece in enumerate(pieces):
        words = _words(piece)
        if words > 5 or (words > 3 and piece[:1].isupper()):
            known = sum(_known_tag(p) for p in pieces[:i])
            if known and (known * 2 >= i or i >= 3):
                rest = re.split('[,，]', line, maxsplit=i)[i]
                return [p for p in pieces[:i] if p], rest.strip()
            break
    return [], line


def _sentences(text):
    parts = []
    for part in re.split(r'(?<=[.!?])\s+|(?<=[.!?]["”’)])\s+|(?<=[。！？])\s*', text):
        if not part:
            continue
        short = _words(part) < 2 and not _ABBREVIATION.search(part)
        if parts and (short or _ABBREVIATION.search(parts[-1]) or _words(parts[-1]) < 2):
            parts[-1] = f'{parts[-1]} {part}'
        else:
            parts.append(part)
    return parts


def _without_quality(sentence):
    """A sentence without the quality tags in front of it or behind it."""
    pieces = re.split(r'([,，]\s*)', sentence)
    while pieces and _tag(pieces[0]).lower() in _QUALITY:
        pieces = pieces[2:]
    while pieces and _tag(pieces[-1]).lower() in _QUALITY:
        pieces = pieces[:-2]
    return ''.join(pieces).strip()


def wanted_lines(caption):
    """The lines of a caption that say what the picture is to show: not its negative prompt or a generator's settings."""
    skip = False
    for line in caption.splitlines():
        if negative := _NEGATIVE_LINE.fullmatch(line):
            # Alone on its line, it speaks of the next one.
            skip = not negative[3].strip()
        elif _GENERATOR_LINE.fullmatch(line):
            pass
        elif line.strip():
            if not skip:
                yield line
            skip = False


def split_caption(caption):
    """(tags, sentences) of a caption that is not JSON. Tags keep their order, without repeats and invisible ones."""
    tags, sentences = [], []
    for line in wanted_lines(caption):
        line = _clean(re.sub(r'^\s*(?:[-*•#]+|\d+[.)])\s+', '', line)).replace('**', '')
        labelled = False
        while label := _LABEL.match(line):
            name, rest = label[1].lower(), line[label.end():]
            if name in _INVISIBLE_LABELS:
                # 'Artist: a, b' is all about the artist, 'artist:a, 1girl, smile' only up to the comma.
                more = _pieces(rest)[1:]
                line = ', '.join(more) if not label[2] or any(_known_tag(p) for p in more) else ''
            elif name in _LABELS or any(_known_tag(p) for p in split_tags(rest) or ()):
                line = rest
            else:
                # 'Colours: red, blue, green' loses its meaning without its label.
                labelled = bool(label[2])
                break
        found, rest = _leading_tags(line)
        if not (found and rest[:1].isupper()):
            found = None if labelled else split_tags(line)
            found, rest = ([], line) if found is None else (found, '')
        for sentence in _sentences(rest):
            more = None if labelled else split_tags(sentence)
            if more is not None:
                found = found + more
            elif sentence := _without_quality(sentence):
                sentences.append(sentence)
        tags += [_tag(piece) for piece in found]
    seen = {}
    for tag in tags:
        if tag and is_visible(tag):
            seen.setdefault(tag.lower(), tag)
    return list(seen.values()), list(dict.fromkeys(sentences))


def _describe_counts(tags):
    """'1girl', 'solo' -> 'exactly one girl and nobody else'."""
    counts = [tag for tag in tags if _COUNT.fullmatch(tag.lower())]
    solo = any(tag.lower() == 'solo' for tag in tags)
    phrases, out = {}, []
    for tag in counts:
        number, more, kind = _COUNT.fullmatch(tag.lower()).groups()
        n = int(number)
        word = _NUMBERS[n] if n < len(_NUMBERS) else number
        phrases[tag] = f'{word} or more {kind}s' if more else f'exactly {word} {kind}{"" if n == 1 else "s"}'
    for tag in tags:
        if tag in phrases:
            out.append(phrases[tag] + (' and nobody else' if solo and len(counts) == 1 else ''))
        elif tag.lower() == 'solo':
            if len(counts) != 1:
                out.append('only one character')
        else:
            out.append(tag)
    return out


class _Wording:
    """The questions for a picture made from a description, or, with references, on request."""

    def __init__(self, what, request):
        self.this = f'the output {what}' if request else f'this {what}'
        self.the = f'the output {what}' if request else f'the {what}'
        self.request = request

    def whole(self, text):
        if self.request:
            return f'Does {self.this} follow this request: "{text}"?'
        return f'Does {self.this} show "{text}"?'

    def sentence(self, text):
        if self.request:
            return f'Does {self.this} carry out this part of the request, or match it where it is a description: "{text}"?'
        return f'Does this statement describe {self.the} correctly: "{text}"?'

    def tags(self, tags):
        if len(tags) == 1:
            return f'Does {self.this} show this: {tags[0]}?'
        return f'Does {self.this} show all of these: {", ".join(tags)}?'

    def element(self, text, where):
        return f'Does {self.this} show this{where}: "{text}"?'

    def text(self, text):
        return f'Is the text "{text}" written in {self.this}, spelled exactly like this?'

    def background(self, text):
        return f'Does the background of {self.this} match this description: "{text}"?'

    def style(self, text):
        return f'Does the style of {self.this} match this description: "{text}"?'

    def change(self, text):
        return f'Does {self.this} carry out this instruction: "{text}"?'

    def kept(self, text):
        return f'Is this the same in {self.this} as in the reference image: "{text}"?'


def _tag_questions(tags, limit, wording):
    tags = _describe_counts(tags)
    if not tags:
        return []
    size = min(MAX_TAGS_PER_QUESTION, max(1, math.ceil(len(tags) / max(1, limit))))
    return [wording.tags(tags[i:i + size]) for i in range(0, len(tags), size)]


def _prose_questions(sentences, wording):
    questions = [wording.whole(_cut(sentences[0]))] if len(sentences) == 1 else \
        [wording.sentence(_cut(sentence)) for sentence in sentences]
    written = []
    for sentence in sentences:
        if _WRITING.search(_QUOTED.sub(' ', sentence)):
            written += [_clean(next(filter(None, match.groups()))) for match in _QUOTED.finditer(sentence)]
    return questions + [wording.text(text) for text in list(dict.fromkeys(filter(None, written)))[:MAX_TEXT_QUESTIONS]]


def parse_json(caption):
    """The dict or list a caption is the JSON of, else None."""
    text = caption.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
    text = fenced[1] if fenced else text
    if text[:1] + text[-1:] not in ('{}', '[]'):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


# Fields that say nothing a picture shows: by one of the words of their name, or by all of it.
_JSON_SKIP_WORDS = {'bbox', 'bboxes', 'box', 'boxes', 'coord', 'coords', 'coordinates', 'palette', 'ratio', 'resolution',
                    'canvas', 'negative', 'quality', 'score', 'rating', 'artist', 'url', 'copyright', 'license', 'language',
                    'confidence', 'seed', 'metadata', 'hash', 'filename', 'id'}
_JSON_SKIP_NAMES = {'type', 'index', 'source', 'image_source', 'year', 'date', 'model', 'width', 'height', 'size', 'version',
                    'fps', 'duration', 'audio', 'sound', 'file', 'file_name', 'path', 'layer', 'z_order'}
_NOTHING = {'none', 'n/a', 'na', 'null', 'unknown', 'unspecified', 'no', 'nothing', '-'}
_JSON_OVERALL = ('high_level_description', 'high_level_instruction', 'caption', 'summary', 'description', 'prompt', 'brief',
                 'gen_brief', 'short_caption', 'long_caption', 'detailed_caption', 'short_description', 'long_description',
                 'overall', 'scene', 'scene_description', 'instruction')
_JSON_DESCRIPTION = ('desc', 'description', 'caption')
_JSON_NAME = ('name', 'label', 'object', 'subject')


# Names of an element that say nothing about it.
_JSON_NO_NAME = {'obj', 'object', 'text', 'item', 'element', 'other'}


def _skipped(key):
    # negativePrompt -> negative_prompt
    key = re.sub(r'(?<=[a-z])(?=[A-Z])', '_', str(key).strip())
    name = re.sub(r'[\s-]+', '_', key.lower())
    return name in _JSON_SKIP_NAMES or not _JSON_SKIP_WORDS.isdisjoint(name.split('_'))


def json_texts(value):
    """The strings of a JSON value without their keys, but for the fields that say nothing a picture shows. The keys of a
    table of numbers are texts themselves: {'1girl': 0.98}."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if type(item) in (int, float) and all(type(v) in (int, float) for v in value.values()):
                yield str(key)
            elif not _skipped(key):
                yield from json_texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from json_texts(item)


def _where(box, space):
    """' in its upper left part' for a [top, left, bottom, right] box that lies on one side of the middle."""
    middle = 0 if space == 'abs_centralized' else 500
    if not (isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) for v in box)):
        return ''
    top, left, bottom, right = box
    rows = 'upper' if bottom <= middle else 'lower' if top >= middle else ''
    columns = 'left' if right <= middle else 'right' if left >= middle else ''
    side = ' '.join(filter(None, (rows, columns)))
    return f' in its {side} part' if side else ''


def _scalars(value):
    """The strings below a JSON value in one line, each with its key: 'lighting: warm; medium: photograph'."""
    if isinstance(value, str):
        text = _clean(value)
        return '' if text.lower() in _NOTHING else text
    if isinstance(value, list):
        return ', '.join(filter(None, map(_scalars, value)))
    if isinstance(value, dict):
        parts = [(key, _scalars(v)) for key, v in value.items() if not _skipped(key)]
        return '; '.join(f'{_clean(str(key)).replace("_", " ")}: {text}' for key, text in parts if text)
    return ''


class _JSONCaption:
    """The facts of a JSON caption, whatever its keys are: MOSS-Image's summary and items, Ideogram's description, elements
    and edit instructions, or a data set's own fields. `overall` holds texts about the whole picture, `facts` questions."""

    def __init__(self, value, wording):
        self.wording = wording
        self.overall, self.tags, self.facts, self.statements = [], [], [], []
        space = value.get('bbox_coord_space') if isinstance(value, dict) else None
        known = isinstance(value, dict) and (space in ('abs_centralized', 'normalized_1000') or (space is None and (
            'compositional_deconstruction' in value or ('summary' in value and 'items' in value))))
        # Any other layout may count its boxes in another way.
        self.boxes = known and value.get('bbox_format', 'yxyx') == 'yxyx'
        self.space = space
        self.walk('', value)

    def fact(self, question, statement):
        if question not in self.facts:
            self.facts.append(question)
            self.statements.append(statement)

    def walk(self, key, value):
        if _skipped(key):
            return
        name = re.sub(r'[\s-]+', '_', key.strip().lower())
        if name.endswith('_that_stay_the_same') or name.endswith('_change_instructions'):
            kept = name.endswith('_that_stay_the_same')
            for entry in value if isinstance(value, list) else [value]:
                text = _cut(entry.get('description') or '') if isinstance(entry, dict) else _cut(str(entry))
                if text and (self.wording.request or not kept):
                    self.fact((self.wording.kept if kept else self.wording.change)(text), '' if kept else text)
        elif isinstance(value, str):
            self.string(name, value)
        elif 'tag' in name.split('_') or 'tags' in name.split('_'):
            self.string('tags', ', '.join(json_texts(value)))
        elif 'style' in name and (text := _cut(_scalars(value))):
            self.fact(self.wording.style(text), text)
        elif isinstance(value, dict):
            for inner, below in value.items():
                self.walk(str(inner), below)
        elif isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict):
                    self.element(entry)
                elif isinstance(entry, str) and is_visible(_tag(entry)):
                    text = _cut(_tag(entry))
                    self.fact(self.wording.element(text, ''), text)
                elif isinstance(entry, list):
                    self.walk(key, entry)

    def string(self, name, value):
        text = _cut(value)
        if not text or text.lower() in _NOTHING:
            return
        if 'tag' in name or 'keyword' in name:
            self.tags += [_tag(piece) for piece in _pieces(text)]
        elif name in _JSON_OVERALL:
            self.overall.append(value)
        elif name in ('text', 'texts', 'ocr', 'visible_text'):
            self.fact(self.wording.text(text), f'the text "{text}"')
        elif 'style' in name:
            self.fact(self.wording.style(text), text)
        elif name == 'background':
            self.fact(self.wording.background(text), f'background: {text}')
        elif is_visible(text):
            text = f'{name.replace("_", " ")}: {text}' if name else text
            self.fact(self.wording.sentence(text), text)

    def element(self, entry):
        entry = {str(key).lower(): value for key, value in entry.items()}
        box = entry.get('bbox') if self.boxes else None
        where = _where(box, self.space)
        filled = [key for key in _JSON_DESCRIPTION + _JSON_NAME if isinstance(entry.get(key), str) and entry[key].strip()
                  and not (key in _JSON_NAME and entry[key].strip().lower() in _JSON_NO_NAME)]
        text = next((_cut(entry[key]) for key in filled if key in _JSON_DESCRIPTION), '')
        written = entry.get('text')
        if isinstance(written, str) and (written := _cut(written)) and written.lower() not in _NOTHING:
            self.fact(self.wording.text(written), f'the text "{written}"')
        if not text:
            # A name with attributes: 'cup (color: red)'.
            name = next(iter(filled), None)
            rest = _scalars({key: value for key, value in entry.items() if key not in ('text', name)
                             and str(value).strip().lower() not in _JSON_NO_NAME})
            text = _cut(f'{entry[name]} ({rest})' if name and rest else entry[name] if name else rest)
        if text:
            self.fact(self.wording.element(text, where), text)


def plain_caption(caption):
    """A caption as one readable line, for a question about all of it: without markers, invisible tags and JSON syntax. An
    empty string when nothing visible is left."""
    if (value := parse_json(caption)) is not None:
        found = _JSONCaption(value, _Wording('image', False))
        tags = _describe_counts([tag for tag in found.tags if is_visible(tag)])
        parts = [_clean(text) for text in found.overall] + [s for s in found.statements if s] + [', '.join(tags)]
        return _cut('; '.join(part.rstrip('. ') for part in parts if part))
    tags, sentences = split_caption(caption)
    return _cut('. '.join(part for part in [', '.join(_describe_counts(tags)), ' '.join(sentences)] if part))


def whole_question(caption, what='image', request=False):
    """One question about the whole caption, in a list; an empty list for a caption with nothing to see in it."""
    text = plain_caption(caption)
    return [finish(_Wording(what, request).whole(text))] if text else []


def caption_questions(caption, limit, rng, what='image', request=False):
    """Up to `limit` questions, one fact or a few each. rng chooses when there are more; the same rng state gives the same
    questions. request: the picture was made with reference pictures, so the caption may be an instruction."""
    wording = _Wording(what, request)
    first, facts = [], []
    if (value := parse_json(caption)) is not None:
        found = _JSONCaption(value, wording)
        tags, sentences, facts = [], [], found.facts
        for text in found.overall:
            more_tags, more = split_caption(text)
            tags += more_tags
            sentences += more
        tags = list(dict.fromkeys(tags + [tag for tag in found.tags if is_visible(tag)]))
    else:
        tags, sentences = split_caption(caption)
    sentences = list(dict.fromkeys(sentences))
    if sentences:
        prose = _prose_questions(sentences, wording)
        first, facts = prose[:1], prose[1:] + facts
    others = len(first) + len(facts)
    facts += _tag_questions(tags, max(limit // 2, limit - others), wording)
    facts = [question for question in dict.fromkeys(facts) if question not in first]
    room = max(0, limit - len(first))
    if len(facts) > room:
        facts = [facts[i] for i in sorted(rng.sample(range(len(facts)), room))]
    return [finish(question) for question in (first + facts)[:limit]]


def own_questions(questions, caption):
    """The run's own questions about one prompt. {caption} stands for the caption in plain words; a question with it is left
    out when the caption has nothing to see in it."""
    text = plain_caption(caption)
    return [finish(question.replace('{caption}', text)) for question in questions if text or '{caption}' not in question]
