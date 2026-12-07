"""Tag balance: repeat the images that carry rare tags so that the tags of a tag-captioned dataset are seen about as often.

The dataset is read once: every caption that is a tag list is split into tags, each image gets the union of the tags of
all its captions, and the number of images carrying each tag is counted. Every tag that has fewer images than a level F
is raised towards F: each image is repeated F / (the number of images of its rarest tag) times, capped at
`max_repeat`. All the images of one rare tag get the same amount (unless they carry an even rarer tag), so a tag with four
images and a level of 32 becomes 32 samples by repeating each of the four eight times, never by repeating one image 28
times.

F is the highest level that the guards allow, the same arithmetic for every dataset:
  min_tag_count        a tag with fewer images than this is ignored: it is a typo, a name or noise, and repeating its
                       image only makes the model memorise it.
  target_percentile    F is at most this percentile of the image counts of the eligible tags, never the most common tag
                       ("1girl" is on most images of a Danbooru-like dataset).
  max_growth           the epoch has at most this many times the images it had; F is lowered (bisection) until it does.
A dataset with a very long tail (tens of thousands of tags with a few images each) therefore cannot turn into a few
heavily repeated images: the budget `max_growth` is spread over the tags that need it most.

Pure numpy and pyarrow: no torch, so the statistics can also be run on a machine without a GPU. The result depends only
on the captions and the settings, never on the rank that computes it.
"""

import dataclasses
import hashlib
import json
import math

import numpy as np

from utils.captions import tag_markers
from utils.common import _write_atomic
from utils.layout_captions import parse_layout_caption

DEFAULTS = {
    'max_repeat': 8,
    'min_tag_count': 4,
    'target_percentile': 75.0,
    'max_growth': 2.0,
}

# Bumped when the way repeats are computed changes, so a stored result is not reused.
VERSION = 1


@dataclasses.dataclass(frozen=True)
class TagBalanceSettings:
    max_repeat: int = DEFAULTS['max_repeat']
    min_tag_count: int = DEFAULTS['min_tag_count']
    target_percentile: float = DEFAULTS['target_percentile']
    max_growth: float = DEFAULTS['max_growth']
    delimiter: str = ', '
    prefix_tag_caption: str = ''
    seed: int = 0

    def validate(self):
        def number(value):
            return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)

        if isinstance(self.max_repeat, bool) or not isinstance(self.max_repeat, int) or self.max_repeat < 1:
            raise ValueError(f'tag_balance max_repeat must be a whole number >= 1, got {self.max_repeat!r}')
        if isinstance(self.min_tag_count, bool) or not isinstance(self.min_tag_count, int) or self.min_tag_count < 1:
            raise ValueError(f'tag_balance min_tag_count must be an integer >= 1, got {self.min_tag_count!r}')
        if not number(self.target_percentile) or not 0 <= self.target_percentile <= 100:
            raise ValueError(f'tag_balance target_percentile must be between 0 and 100, got {self.target_percentile!r}')
        if not number(self.max_growth) or self.max_growth < 1:
            raise ValueError(f'tag_balance max_growth must be a number >= 1, got {self.max_growth!r}')
        if not isinstance(self.delimiter, str) or not self.delimiter:
            raise ValueError('tag_balance needs a delimiter (cache_shuffle_delimiter) that is not empty')

    def key(self):
        """The settings as one string; 75 and 75.0 are the same setting."""
        settings = dataclasses.asdict(self)
        for name in ('target_percentile', 'max_growth'):
            settings[name] = float(settings[name])
        return json.dumps(settings, sort_keys=True) + f'|v{VERSION}'


@dataclasses.dataclass
class Incidence:
    """Which tags each image has: image i has the tags indices[indptr[i]:indptr[i + 1]] (distinct, sorted)."""
    indptr: np.ndarray
    indices: np.ndarray
    vocabulary: list
    counted_captions: int = 0
    skipped_json: int = 0
    skipped_untagged: int = 0
    long_tag_fraction: float = 0.0
    delimiter_inside_fraction: float = 0.0

    @property
    def num_images(self):
        return len(self.indptr) - 1

    @property
    def num_tags(self):
        return len(self.vocabulary)


def _tag_caption_filter(captions, prefix_tag_caption):
    """(bodies of the captions that are tag lists, how many were JSON, how many had no tag marker). `captions` is a
    pyarrow string array."""
    import pyarrow as pa
    import pyarrow.compute as pc

    n = len(captions)
    keep = np.ones(n, dtype=bool)
    skipped_json = skipped_untagged = 0
    body = captions
    if n == 0:
        return body, keep, 0, 0
    starts = pc.starts_with(pc.utf8_ltrim_whitespace(captions), '{').fill_null(False).to_numpy(zero_copy_only=False)
    if starts.any():
        for i in np.flatnonzero(starts):
            if parse_layout_caption(captions[int(i)].as_py()) is not None:
                keep[i] = False
        skipped_json = int((~keep).sum())
    markers = tag_markers(prefix_tag_caption)
    if markers:
        matched = np.zeros(n, dtype=bool)
        for marker in markers:
            # As training matches it (utils/captions.split_tag_prefix): the first len(marker) characters, casefolded.
            encoded = pc.dictionary_encode(pc.utf8_slice_codeunits(captions, 0, len(marker)))
            if isinstance(encoded, pa.ChunkedArray):
                encoded = encoded.combine_chunks()
            wanted = marker.casefold()
            same = np.array([(prefix or '').casefold() == wanted for prefix in encoded.dictionary.to_pylist()], dtype=bool)
            indices = encoded.indices.fill_null(0).to_numpy(zero_copy_only=False)
            hit = same[indices] if len(same) else np.zeros(n, dtype=bool)
            take = hit & ~matched
            if take.any():
                body = pc.if_else(pa.array(take), pc.utf8_slice_codeunits(captions, len(marker)), body)
            matched |= hit
        skipped_untagged = int((keep & ~matched).sum())
        keep &= matched
    return body, keep, skipped_json, skipped_untagged


def build_incidence(captions, settings):
    """The incidence of `captions`, one entry per image: a list of that image's captions (strings).

    `captions` is a pyarrow list<string> array or chunked array, or a Python list of lists of strings. Only captions that
    are tag lists count: the ones with the `prefix_tag_caption` marker (every caption when it is unset), never a JSON
    object (a layout caption). Tags are split on the delimiter, lower-cased and stripped; an image's tags are the union
    over its captions.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    large = pa.large_list(pa.large_string())
    if isinstance(captions, list):
        captions = pa.array(captions, type=large)
    elif isinstance(captions, pa.ChunkedArray):
        # 64-bit offsets: a dataset of millions of captions has more than 2 GiB of text.
        captions = pa.chunked_array([chunk.cast(large) for chunk in captions.chunks], type=large).combine_chunks()
    else:
        captions = captions.cast(large)
    num_images = len(captions)
    parents = pc.list_parent_indices(captions).to_numpy(zero_copy_only=False)
    flat = pc.list_flatten(captions)
    flat = pc.fill_null(flat, '')
    body, keep, skipped_json, skipped_untagged = _tag_caption_filter(flat, settings.prefix_tag_caption)
    counted = int(keep.sum())
    if not keep.all():
        rows = pa.array(np.flatnonzero(keep))
        body = body.take(rows)
        parents = parents[keep]
    split = pc.split_pattern(body, settings.delimiter)
    tag_parents = pc.list_parent_indices(split).to_numpy(zero_copy_only=False)
    tags = pc.utf8_lower(pc.utf8_trim_whitespace(pc.list_flatten(split)))
    nonempty = pc.greater(pc.utf8_length(tags), 0).to_numpy(zero_copy_only=False)
    tags = tags.filter(pa.array(nonempty))
    images = parents[tag_parents][nonempty]
    encoded = pc.dictionary_encode(tags)
    if isinstance(encoded, pa.ChunkedArray):
        encoded = encoded.combine_chunks()
    ids = encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    vocabulary = encoded.dictionary
    num_tags = len(vocabulary)
    long_fraction = 0.0
    inside_fraction = 0.0
    if num_tags:
        lengths = pc.utf8_length(vocabulary).to_numpy(zero_copy_only=False)
        long_fraction = float((lengths > 40).mean())
        stripped = settings.delimiter.strip()
        if stripped and stripped != settings.delimiter:
            inside_fraction = float(pc.match_substring(vocabulary, stripped).to_numpy(zero_copy_only=False).mean())
    # Sort and compare neighbours: np.unique is several times slower than this on millions of pairs.
    key = np.sort(images.astype(np.int64) * max(num_tags, 1) + ids)
    if key.size:
        distinct = np.empty(key.size, dtype=bool)
        distinct[0] = True
        np.not_equal(key[1:], key[:-1], out=distinct[1:])
        key = key[distinct]
    image_of = key // max(num_tags, 1)
    tag_of = key % max(num_tags, 1)
    indptr = np.zeros(num_images + 1, dtype=np.int64)
    np.cumsum(np.bincount(image_of, minlength=num_images), out=indptr[1:])
    return Incidence(indptr, tag_of.astype(np.int64), vocabulary, counted, skipped_json, skipped_untagged, long_fraction,
                     inside_fraction)


def tag_counts(incidence):
    return np.bincount(incidence.indices, minlength=incidence.num_tags)


def rarest_counts(incidence, counts, eligible):
    """Per image, the number of images of its rarest eligible tag (inf for an image with none)."""
    num_images = incidence.num_images
    out = np.full(num_images, np.inf)
    if incidence.indices.size == 0:
        return out
    values = np.where(eligible[incidence.indices], counts[incidence.indices].astype(np.float64), np.inf)
    sizes = np.diff(incidence.indptr)
    nonempty = np.flatnonzero(sizes > 0)
    out[nonempty] = np.minimum.reduceat(values, incidence.indptr[:-1][nonempty])
    return out


def repeats_at(rarest, level, max_repeat):
    """Repeats per image that raise every tag below `level` towards it: level / rarest, within [1, max_repeat]."""
    return np.clip(level / rarest, 1.0, float(max_repeat))


def continuous_repeats(incidence, settings):
    """(repeats per image as floats in [1, max_repeat], report dict)."""
    settings.validate()
    counts = tag_counts(incidence)
    n = incidence.num_images
    eligible = counts >= settings.min_tag_count
    report = {'images': n, 'tags': incidence.num_tags, 'eligible_tags': int(eligible.sum()), 'target': 0.0}
    if not eligible.any() or n == 0:
        return np.ones(n, dtype=np.float64), report
    rarest = rarest_counts(incidence, counts, eligible)
    ceiling = max(float(np.percentile(counts[eligible], settings.target_percentile)), float(settings.min_tag_count))
    level = ceiling
    if repeats_at(rarest, level, settings.max_repeat).mean() > settings.max_growth:
        low, high = float(settings.min_tag_count), ceiling
        for _ in range(60):
            mid = (low + high) / 2
            if repeats_at(rarest, mid, settings.max_repeat).mean() > settings.max_growth:
                high = mid
            else:
                low = mid
        level = low
    report['target'] = level
    report['ceiling'] = ceiling
    return repeats_at(rarest, level, settings.max_repeat), report


def key_draws(keys, seed=0):
    """One number in [0, 1) per image key (a pyarrow string array or a list of strings), a function of the key and the seed
    only, so the draw of an image does not depend on which other images the dataset has or in which order they are."""
    salt = str(seed).encode()
    out = np.empty(len(keys), dtype=np.float64)
    for i, key in enumerate(keys.to_pylist() if hasattr(keys, 'to_pylist') else keys):
        out[i] = int.from_bytes(hashlib.blake2b(str(key).encode(), digest_size=8, key=salt).digest(), 'big') / 2.0 ** 64
    return out


def integer_repeats(repeats, keys, settings):
    """Whole repeats from the continuous ones: the integer part, plus one more for the images whose draw (a function of
    the image's key) falls in the fractional part. The extra repeats are given back, those with the highest draws first,
    while the epoch would be longer than max_growth times the images; the integer parts alone never are."""
    import pyarrow as pa

    whole = np.floor(repeats).astype(np.int64)
    fraction = repeats - whole
    candidates = np.flatnonzero(fraction > 0)
    if len(candidates) == 0:
        return whole
    draw = key_draws(keys.take(pa.array(candidates)), settings.seed)
    bumped = candidates[draw < fraction[candidates]]
    bumped_draw = draw[draw < fraction[candidates]]
    limit = math.floor(settings.max_growth * len(repeats) + 1e-9)
    excess = int(whole.sum() + len(bumped) - limit)
    if excess > 0:
        bumped = bumped[np.argsort(bumped_draw, kind='stable')[:max(len(bumped) - excess, 0)]]
    whole[bumped] += 1
    return whole


def compute(incidence, settings, keys):
    """(integer repeats per image, report). `keys`: the image keys (a pyarrow string array), which the draws follow, so
    that the result does not depend on the order of the images."""
    repeats, report = continuous_repeats(incidence, settings)
    whole = integer_repeats(repeats, keys, settings)
    counts = tag_counts(incidence)
    effective = np.bincount(incidence.indices, weights=whole[np.repeat(np.arange(incidence.num_images),
                                                                       np.diff(incidence.indptr))],
                            minlength=incidence.num_tags)
    report.update(summarize(incidence, counts, effective, whole, report.get('target', 0.0), settings))
    return whole, report


def _fill(counts, target, eligible):
    """Mean over the eligible tags of min(count, target) / target: 1 when every eligible tag reaches the target."""
    if target <= 0 or not eligible.any():
        return 1.0, 1.0
    ratio = np.minimum(counts[eligible], target) / target
    return float(ratio.mean()), float(np.percentile(ratio, 10))


def summarize(incidence, counts, effective, whole, target, settings):
    eligible = counts >= settings.min_tag_count
    before_mean, before_p10 = _fill(counts, target, eligible)
    after_mean, after_p10 = _fill(effective, target, eligible)
    n = max(incidence.num_images, 1)
    return {
        'growth': float(whole.sum() / n),
        'repeated_images': int((whole > 1).sum()),
        'max_repeat_used': int(whole.max()) if len(whole) else 1,
        'fill_before': before_mean, 'fill_after': after_mean,
        'fill_p10_before': before_p10, 'fill_p10_after': after_p10,
    }


def stable_hash(*parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part).encode())
        digest.update(b'\x00')
    return digest.hexdigest()[:20]


@dataclasses.dataclass
class TagSource:
    """The source captions of a directory, as the counting of tags sees them: `fingerprint` and `length` tell which
    captions they are without reading them (so a stored table is found before any caption file is opened), and `load()`
    reads them: a datasets.Dataset with the columns image_spec, caption (the captions as they are on disk, markers
    intact), _caption_missing and _caption_sidecar."""
    fingerprint: str
    length: int
    load: object

    def __len__(self):
        return self.length


def image_keys(image_spec_column):
    """One string per image from a pyarrow list<string> column of [tar, file] pairs (tar is null for a plain file)."""
    import pyarrow.compute as pc

    if hasattr(image_spec_column, 'combine_chunks'):
        image_spec_column = image_spec_column.combine_chunks()
    return pc.binary_join_element_wise(pc.list_element(image_spec_column, 0), pc.list_element(image_spec_column, 1),
                                       '\x00', null_handling='replace', null_replacement='')


def spread_order(repeats):
    """Row indices of a list whose row j is repeated repeats[j] times, with the copies of a row as far apart as they can
    be: copy c of row j is at the fraction (c + (j + 0.5) / M) / repeats[j] of the sequence, so a row repeated once keeps
    its place relative to the other rows repeated once, and the copies of a row are 1 / repeats[j] of the epoch apart (a
    batch never holds two of them unless the dataset is smaller than a few batches)."""
    repeats = np.asarray(repeats, dtype=np.int64)
    rows = np.repeat(np.arange(len(repeats)), repeats)
    if len(rows) == len(repeats):
        return rows
    starts = np.cumsum(repeats) - repeats
    copy = np.arange(len(rows)) - np.repeat(starts, repeats)
    position = (copy + (rows + 0.5) / len(repeats)) / repeats[rows]
    return rows[np.argsort(position, kind='stable')]


@dataclasses.dataclass
class RepeatTable:
    """The repeat count of every image of a directory, by image key, and the numbers that describe it."""
    keys: object
    repeats: np.ndarray
    report: dict
    _index: object = dataclasses.field(default=None, init=False, repr=False, compare=False)

    @staticmethod
    def _hashes(keys, step=1 << 20):
        """Python hashes of the strings of a pyarrow array, a slice at a time (no Python string list of all the keys)."""
        out = np.empty(len(keys), dtype=np.int64)
        for start in range(0, len(keys), step):
            out[start:start + step] = np.fromiter(map(hash, keys.slice(start, step).to_pylist()), dtype=np.int64)
        return out

    def _build_index(self):
        """Hashes of the keys, sorted: built once per process (the size buckets of a directory each look their images
        up, and a hash table of all the keys per bucket would cost the number of buckets times the size of the dataset).
        Python's str hash is fine here: it is only compared inside this process, and a match is verified."""
        hashes = self._hashes(self.keys)
        order = np.argsort(hashes, kind='stable')
        self._index = (hashes[order], order)
        return self._index

    def lookup(self, keys):
        """Repeats per entry of `keys` (a pyarrow string array): 1 for an image the table does not know."""
        import pyarrow as pa
        import pyarrow.compute as pc

        out = np.ones(len(keys), dtype=np.int64)
        if len(keys) == 0 or len(self.keys) == 0:
            return out
        sorted_hashes, order = self._index or self._build_index()
        wanted = self._hashes(keys)
        slot = np.minimum(np.searchsorted(sorted_hashes, wanted), len(sorted_hashes) - 1)
        candidate = order[slot]
        found = sorted_hashes[slot] == wanted
        same = pc.equal(self.keys.take(pa.array(candidate)), keys).fill_null(False).to_numpy(zero_copy_only=False)
        known = found & same
        out[known] = self.repeats[candidate[known]]
        for i in np.flatnonzero(found & ~same):
            # Two keys with one hash: ask for this one by its text.
            position = pc.index_in(keys.slice(int(i), 1), value_set=self.keys)[0].as_py()
            if position is not None:
                out[i] = self.repeats[position]
        return out

    def digest(self):
        """A hash of the keys and the repeats, to compare between ranks."""
        keys = hashlib.sha256()
        for buffer in self.keys.buffers():
            if buffer is not None:
                keys.update(memoryview(buffer))
        return stable_hash(len(self.repeats), hashlib.sha256(self.repeats.astype(np.int32).tobytes()).hexdigest(),
                           keys.hexdigest())

    def save(self, path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({'key': self.keys, 'repeat': pa.array(self.repeats.astype(np.int32))})
        table = table.replace_schema_metadata({b'report': json.dumps(self.report).encode()})
        _write_atomic(path, lambda handle: pq.write_table(table, handle))

    @classmethod
    def load(cls, path):
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        report = json.loads((table.schema.metadata or {}).get(b'report', b'{}'))
        return cls(table.column('key').combine_chunks(), table.column('repeat').to_numpy().astype(np.int64), report)


def build_table(keys, captions, settings):
    """The RepeatTable of images `keys` (a pyarrow string array) whose captions are `captions` (a pyarrow list<string>
    array or a list of lists of strings, one per image)."""
    settings.validate()
    incidence = build_incidence(captions, settings)
    repeats, report = compute(incidence, settings, keys)
    report.update(captions=incidence.counted_captions, skipped_json=incidence.skipped_json,
                  skipped_untagged=incidence.skipped_untagged, long_tag_fraction=incidence.long_tag_fraction,
                  delimiter_inside_fraction=incidence.delimiter_inside_fraction)
    return RepeatTable(keys, repeats, report)


def describe(path, report, settings):
    """What the table of directory `path` does, as (is_warning, text) lines for the log."""
    r = report
    if not r.get('eligible_tags'):
        return [(True, f'{path}: tag_balance found no tag with {settings.min_tag_count} images or more ({r.get("tags", 0)} '
                       f'tags in {r.get("captions", 0)} tag captions): nothing is repeated. Mark the tag captions with '
                       'prefix_tag_caption if the dataset also has prose captions.')]
    took = f'{r["seconds"]:.1f}s' if 'seconds' in r else 'from the cache'
    limit = f', lowered to fit max_growth {settings.max_growth:g}' if r['target'] < r['ceiling'] - 1e-6 else ''
    lines = [(False,
              f'{path}: tag_balance: {r["images"]} images, {r["tags"]} tags ({r["eligible_tags"]} with at least '
              f'{settings.min_tag_count} images). Every tag is raised towards {r["target"]:.1f} images (the '
              f'p{settings.target_percentile:g} of the tag counts is {r["ceiling"]:.1f}{limit}); {r["repeated_images"]} images repeated, up to {r["max_repeat_used"]}x, the epoch '
              f'is x{r["growth"]:.2f} as long. Share of the target the tags reach on average: {r["fill_before"]:.0%} -> '
              f'{r["fill_after"]:.0%} (the rarest tenth: {r["fill_p10_before"]:.0%} -> {r["fill_p10_after"]:.0%}) [{took}].')]
    if r.get('skipped_json'):
        lines.append((False, f'{path}: tag_balance skipped {r["skipped_json"]} JSON captions (layout captions are not '
                             'tag lists).'))
    if r.get('skipped_untagged'):
        lines.append((False, f'{path}: tag_balance skipped {r["skipped_untagged"]} captions without the '
                             'prefix_tag_caption marker.'))
    if r.get('long_tag_fraction', 0) > 0.2:
        lines.append((True, f'{path}: {r["long_tag_fraction"]:.0%} of what tag_balance reads as tags are longer than 40 '
                            'characters: these captions look like sentences, not tag lists. Set prefix_tag_caption to '
                            'mark the tag captions, and the others are left alone.'))
    if r.get('delimiter_inside_fraction', 0) > 0.2:
        lines.append((True, f'{path}: {r["delimiter_inside_fraction"]:.0%} of what tag_balance reads as tags contain '
                            f'"{settings.delimiter.strip()}": the tags look separated by "{settings.delimiter.strip()}" without '
                            f'the space of cache_shuffle_delimiter = {settings.delimiter!r}, so every caption is one or '
                            'two tags. Set cache_shuffle_delimiter to what separates your tags.'))
    return lines
