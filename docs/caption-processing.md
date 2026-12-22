# Whole-caption dropout, line filtering and media selection

These settings belong in the **dataset TOML**, before the first `[[directory]]` for dataset-wide
defaults, or inside an individual `[[directory]]` to override those defaults. They apply to
diffusion training datasets regardless of whether text embeddings are cached or computed
on-the-fly. They do not modify source `.txt` files, `captions.json`, images, or model weights.

```toml
resolutions = [512]
caption_dropout_rate = 0.1
enable_remove_non_latin = true

[[directory]]
path = '/data/filtered'
# Inherits both settings above.

[[directory]]
path = '/data/multilingual'
caption_dropout_rate = 0.0
enable_remove_non_latin = false
```

## Whole-caption dropout

`caption_dropout_rate` accepts a finite number from `0` through `1`. Each sample access draws
again: `0.1` means a 10% probability of empty conditioning, not a permanently selected 10% of
files. The image and latent stay the same. At `1`, every accessed caption becomes exactly `""`,
even when `caption_prefix` is configured. At `0`, this feature does not consume RNG.

The effective probability is the first **declared** value in this order:

1. The current `[[directory]]`'s `caption_dropout_rate`.
2. The dataset TOML's top-level `caption_dropout_rate`.
3. The training TOML's existing `uncond_fraction`, defaulting to zero.

An explicit zero overrides the fallback. The old and new probabilities are never combined.
Use a separate eval dataset with `caption_dropout_rate = 0.0` when evaluating conditional loss
without dropout; absent settings keep the existing `uncond_fraction` behavior.

For cached text encoders, the same decision selects both the caption `""` and the existing
unconditional embedding **for every cached encoder**, including its associated masks/features.
These are encoder outputs for the empty string, not zeroed versions of a conditional tensor.
For on-the-fly or hybrid models, the live caption also becomes `""`, so their live encoders
receive the same conditioning. The decision is never baked into metadata or embedding caches.
Changing the dropout rate requires no recache, including when `--trust_cache` is not set.

This differs from `tag_dropout_rate`, which removes individual tags and always keeps at least
one tag. Its existing cache-time/runtime behavior remains unchanged.

## Line filtering

`enable_remove_non_latin` is a boolean, default `false`. With it enabled, processing is:

1. Remove the configured `prefix_tag_caption` annotation before checking the caption body.
2. Remove each entire line containing a character in any of the ranges below. A mixed line
   such as `blue eyes, 制服` is removed in full, including its Latin words.
3. Shuffle/drop tags according to the existing settings.
4. Add `caption_prefix` to a non-empty body. A body with no remaining content stays `""`.
5. At sample access, whole-caption dropout can replace the resulting conditioning with `""`.

| Range | Covered characters |
| --- | --- |
| U+4E00–U+9FFF | CJK Unified Ideographs |
| U+3400–U+4DBF | CJK Extension A |
| U+3040–U+30FF | Hiragana and Katakana |
| U+AC00–U+D7AF | Hangul syllables |
| U+0400–U+04FF | Cyrillic |
| U+0600–U+06FF | Arabic |
| U+0590–U+05FF | Hebrew |

This uses precisely the requested range detector, not language detection or a comprehensive
Unicode script classifier. Latin Extended remains valid (`Pokémon`, `résumé`, Vietnamese
letters); scripts outside these ranges also remain valid. Digits, punctuation and emoji alone
do not trigger removal. The training prefix is added after checking and is not itself filtered.

For `prefix_tag_caption = 'Special:'` and `caption_prefix = 'anime, '`:

| Source caption | Processed caption |
| --- | --- |
| `Special: blue eyes` | `anime, blue eyes` |
| `Special: 制服` | `""` |
| `a girl` followed by `blue eyes, 制服` followed by `outdoor` on separate lines | `anime, a girl` followed by `outdoor` |

With the normal `.txt` format, the file is one caption and only offending lines inside that
caption disappear. With `multiline_captions = true`, each original non-empty line remains a
sample; a removed line becomes an empty caption for that sample. Each `captions.json` list
element is processed independently. All-filtered captions remain samples rather than removing
their images. An existing blank `.txt` also produces an empty caption with filtering enabled,
including in multiline mode. Missing caption files still follow `skip_empty_caption`.

## Whole-media selection by source captions

`require_non_latin_caption` belongs in the dataset TOML, globally or per `[[directory]]`.
It accepts `true` or `false`; omitting it globally defaults to `None` internally and preserves
normal selection. Directories inherit the global value unless they declare an override.
TOML has no literal `None`/`null` value. This selects whole images/videos rather than editing
caption lines:

| Setting | Media selection |
| --- | --- |
| `true` | Keep a media item only if at least one source line in any alternative caption contains a detected non-Latin character. Keep all its alternative captions. |
| `false` | Exclude the entire media item if any source line in any alternative caption contains a detected non-Latin character. |
| Unset | Do not select media by script. |

For an image with `a girl`, `制服`, and `blue eyes` on separate lines, `true` keeps the
image and all three lines, while `false` drops the image. The same rule applies to a
`captions.json` list: one matching element selects/excludes the entire image and every
alternative caption, including the Latin ones. It also applies with `multiline_captions`
and `caption_sampling = 'random_per_epoch'`; a random Latin caption cannot let an excluded
image back into training. Missing captions still follow `skip_empty_caption`; an empty
caption has no detected non-Latin character.

Selection uses the seven Unicode ranges listed above. Vietnamese/Latin Extended, emoji,
and scripts outside those ranges (such as Thai) do not trigger it. Configured
`prefix_tag_caption` markers are excluded from each line's check, and `caption_prefix` is
not part of the source caption. Selection precedes line removal, tag augmentation and
whole-caption dropout. These settings remain independent: combining `true` with
`enable_remove_non_latin = true` first selects the multilingual images, then removes their
offending caption lines; captions can become empty under the existing rules.

```toml
resolutions = [512]
require_non_latin_caption = true

[[directory]]
path = '/data/multilingual'

[[directory]]
path = '/data/latin-only'
require_non_latin_caption = false
```

With `reuse_metadata_cache = false`, selection changes the media rows used to index latents. Enabled modes
therefore isolate all caches under `cache/<model>/require_non_latin_caption_true/` or
`cache/<model>/require_non_latin_caption_false/`. Metadata, conditional/unconditional text
embeddings, image latents, and iteration order all belong to that mode. The first run of
each enabled mode builds its own cache; this costs extra disk space and does not project
an existing full-dataset latent cache onto the subset. Switching modes preserves other
modes' caches. Unset retains the original `cache/<model>/` paths and fingerprint inputs.
`keep_latent_cache` cannot reuse another mode's rows. Compatible caches within a mode retain
their normal reuse behavior, including trusted grouped metadata.
Within enabled modes, an image-spec digest also prevents `keep_latent_cache` from retaining
the wrong latents if caption edits swap selected images while keeping the same row count.
Cache-only loading without an encoder refuses mismatched recorded content/row counts;
run caching with the encoder available to regenerate the affected cache.

With on-the-fly text encoding, the same source-caption selection happens before media
caching, and kept captions are encoded during training. With cached text, only the kept
images' captions are embedded. Selection is fixed when metadata is built, including with
`online_captions`; it is not re-drawn per step. After source caption edits, rebuild metadata
following the existing source-edit rules rather than trusting an old selection cache.

Caption-only enumeration applies the same whole-media rule even with `apply_shuffle=False`,
so raw corpus export and dataset-driven distillation see the same selected media. A corpus
already flattened into independent captions has lost image boundaries: re-export it from
the filtered dataset to change selection. Metadata logs report retained/skipped media
after selection and validation; an empty selected directory gets a warning. Caption-only
enumeration and export also report the exact number excluded by the script condition.

## Source snapshots and cache profiles

Dataset `reuse_metadata_cache = true` is now the default, with directory overrides. This
declares source files unchanged until an explicit `--regenerate_cache`. Both with and
without `--trust_cache`, caption config changes choose profiles built from a snapshot of
original captions and media attributes. Changing whole-caption dropout does not create a
new profile; changing selection or caption preprocessing does. Runtime-only training
settings never invalidate tensors. Sampling/repeats/batch settings still affect training
order, epoch length, and any dropped/padded batch tail.

Profiles live below `cache/<model>/profiles/<geometry>/<caption-profile>/`. They hold selected
metadata, iteration order and compact tensor references, not full copies of selected
latent/embedding shards. Compatible old tensors are indexed by their exact inputs:
image/mask/control/bucket/video context for latents, and that context plus processed caption
for text. Different VAE/text encoder identities cannot donate tensors. Unknown identities
are not accepted when the current model declares an identity. Missing inputs are encoded
into new shards; a cache-only load without the required encoder fails explicitly.
Non-empty text-encoder cache keys (for example, encoding/template settings) must also match;
an old donor without that key is conservatively encoded again, even with matching weights.

Migration reads the actual SQLite/shard format from `abd164e` without moving or deleting it.
Legacy size-bucket tensors use a shuffled row order, recovered from the saved `iteration_order`
mapping, not guessed from metadata order. The old format does not record complete source
geometry settings: keep bucketing/media preprocessing unchanged for the initial import;
use regeneration when changing those settings without a known compatible source snapshot.
The first legacy import records its declared geometry; other geometries do not borrow
those legacy tensors. Mask/control metadata is rescanned conservatively during migration.
Missing/incomplete/ambiguous legacy mappings are not reused. Caption manifests must agree.
Legacy sidecars may need one read to recover raw text; JSON captions are already available
in intermediate metadata. This one-time import/index construction is O(N), as is building
a never-used selection/caption profile. Warm profiles avoid source enumeration, image
dimension reads and donor-index reconstruction. This is not a measured 30M-sample benchmark;
training still constructs its sampling/batch structures, and first profile grouping retains
the existing in-memory grouping cost.

`online_captions = true` uses the snapshot in this mode, including with uncached encoders.
On-the-fly **encoding** still runs each step on the resulting runtime string, with fresh
tag augmentation/dropout where configured. It does not require disk text embeddings.
Image/caption additions, edits and deletions are invisible until regeneration. Refresh
publishes a fresh generation and conservatively rebuilds its tensors; it preserves old
snapshots/shards because existing runs/profiles may reference them. A donor that is later
rebuilt or removed (a `reuse_metadata_cache = false` run may clear legacy caches) makes
the profile rebind its references and encode only inputs no remaining donor holds; never
remove a donor while a run is reading it. Changing the selected dataset or caption sampling
does not make an old dataloader checkpoint position transferable; start a new training
run rather than assuming identical resume behavior after such changes.

Set `reuse_metadata_cache = false` to retain the previous rescan/live-online-caption workflow
and per-mode full caches. Corpus export and text-only distillation enumeration still read
their source datasets directly; this snapshot option belongs to the image/video dataset path.

## Legacy caches and online captions

The following details apply with `reuse_metadata_cache = false`.

| Change/path | Caption metadata / iteration order | Text embeddings | Image latents |
| --- | --- | --- | --- |
| Change `caption_dropout_rate` | Reused; no frozen dropout | Reused; select unconditional at access | Reused |
| Toggle `enable_remove_non_latin` | Separate caption-settings suffix, including under `--trust_cache` | Refresh when the caption metadata changes | Reuse when image rows, masks, controls, buckets and VAE are unchanged |
| Set/change `require_non_latin_caption` | Separate mode directory for selected media | Separate mode directory | Separate mode directory; first run caches the selected subset |
| On-the-fly text encoding | Caption is filtered before runtime augmentation/encoding | Encode the resulting string each access | Existing latent caching behavior |

The new filter suffix is empty at its default. Caption text is excluded from the latent
fingerprint. Changing filtering on a dataset with unchanged image rows therefore does not
re-encode its images through the VAE. Changes that actually add/remove media rows, change a
mask/control/bucket, or change the VAE still require compatible latents. For example, preserving
a previously skipped blank multiline file adds a media row that needs a latent.

An explicit `--regenerate_cache` still rebuilds all caches as it did before. It is not needed
merely to switch either of these new settings; omit it when reusing image latents.

`online_captions = true` continues to use the in-memory `captions.json` dictionary for models
with no cached text encoders. Raw captions there are filtered at access. When any encoder is
cached, the caption and its embedding come from the **same cached variant** instead. This
prevents live edits or cache-shuffled indices from desynchronizing cached and live encoders in
hybrid models. To apply source caption edits to cached embeddings, rebuild the caption/text
cache according to the existing source-edit rules.
For uncached online captions with `cache_shuffle_num > 1`, a sampled variant index is mapped
back to its original caption before applying the fresh augmentation; it is not used as an
index into the shorter raw caption list.

Caption-only enumeration with `apply_shuffle=True` uses the same deterministic filter and
per-directory inheritance. Whole-caption dropout is never applied during enumeration.
`export_caption_corpus.py` uses `apply_shuffle=False` and intentionally preserves raw caption
text/markers: it is a source corpus, not a frozen training augmentation. The new dataset
sampling settings do not configure the separate text-only distillation trainer.

## Tag balance

`tag_balance` (README, "Balancing rare tags") repeats the images of rare tags. This is how it fits the caches above.

| Change | Tag balance table | Caption metadata / iteration order | Text embeddings / latents |
| --- | --- | --- | --- |
| Any `tag_balance_*` setting | Computed again, the old table stays on disk | Reused; the repeats are applied to the rows when the run starts | Reused |
| `cache_shuffle_num`, `shuffle_tags`, `tag_dropout_rate`, `caption_prefix`, `caption_dropout_rate` | Reused (it counts the source captions) | As before | As before |
| `max_cached_captions` | Reused (every original caption is counted: a tag of a caption the limit drops is still in the image) | As before | As before |
| `enable_remove_non_latin`, `multiline_captions`, `skip_empty_caption`, `require_non_latin_caption` | Computed again (they change which captions are counted: removed lines are not counted) | As before | As before |
| `--regenerate_cache`, files added or removed | Computed again (a new source snapshot) | As before | As before |
| `num_repeats` | Reused | Multiplies the repeats | Reused |

The tables are `tag_balance_<hash>.parquet` in a `tag_balance/` directory next to the directory's `source_metadata`
snapshot (so they are shared by every caption profile of that snapshot): one row per image (a key and its repeats) and the
report in the file's metadata. They are written atomically (temporary file, fsync, rename, fsync of the directory), so an
interrupted run leaves no half-written table. A file that is not a table (cut short, other columns) is computed again; an
I/O error while reading it is a volume problem and stops the run, nothing is renamed or deleted.

With `reuse_metadata_cache = false` the cached metadata holds captions already shuffled, dropped and prefixed (or, with
`augment_at_runtime`, raw ones expanded `cache_shuffle_num` times), so the tags are not counted from it: the captions are
read again from `captions.json` and the caption files, the same way the source snapshot of `reuse_metadata_cache = true`
reads them, for the images the metadata keeps (an image that could not be opened, or that no bucket takes, is not counted).
The tables are `tag_balance_<hash>.parquet` in a `tag_balance/` directory of the directory's cache directory. What a table is
of is known from the metadata listing and the kept images alone, so a start that finds its table opens no caption file;
the files are read (in threads, once) only to compute a table. A run without `--trust_cache` rescans and so reads
them again (that is how an edited caption file is noticed here, as with `--regenerate_cache` for the snapshot), and
`--trust_cache` keeps the stored table. `online_captions` (which exists only with `reuse_metadata_cache = false`) needs
nothing more: the tags come from `captions.json` as for any other directory.

Runtime: the captions are read from the source snapshot as Arrow columns (64-bit offsets, so a dataset of more than 2 GiB of
caption text is fine) and split with Arrow; a 240 000-image subset of the Danbooru tags (8.2 million image-tag pairs) takes
3 s, 788 000 YFCC images 1.5 s, one million images about 7 s and 3 GB, 1.5 million
Danbooru posts with 36 tags each 12 s and 7 GB (the memory grows with the number of image-tag pairs). The repeats themselves cost under 0.3 s at 200 000
images. A directory with `skip_empty_caption`, `require_non_latin_caption`, `multiline_captions` or
`enable_remove_non_latin` is read image by image, which is slower (0.3 s per 200 000 images for the profile plus the Arrow
conversion). The counts are of the images the caption profile keeps, not of the ones the run trains on after `use_cached_*_only`
or a bucket that is dropped. All ranks need the same table, so each loads it (or computes it once if the caching process has
not) and the ranks compare a digest of it; a mismatch stops the run on every rank rather than let their batches drift apart.

## Validation

The migration matrix executes the actual dataset and cache implementations from commit
`abd164e`, replacing only heavyweight encoder forwards and using threads for the tiny mock
encoder transport (a dynamically loaded historical module cannot be imported by Windows
spawn workers). It verifies JSON/sidecars, size/AR buckets, both trust settings, all three
selection modes, line removal, dropout, cached/runtime encoding, and untouched old cache
file hashes. Extra cases check fresh-cache donation, warm reuse, refresh generation publication,
new resolution, changed encoder identity and runtime augmentation. All fixture/temp artifacts
remain under the explicitly project-local pytest base directory.
The historical matrix requires the `abd164e` Git object; shallow/source-only checkouts skip
that matrix explicitly while current-format tests still run. Tests never fetch history or models.
Run:

```bash
mkdir -p .tmp .cache/pip .cache/huggingface .cache/torch
TMPDIR="$PWD/.tmp" TMP="$PWD/.tmp" TEMP="$PWD/.tmp" PIP_CACHE_DIR="$PWD/.cache/pip" \
HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch" CUDA_VISIBLE_DEVICES=-1 \
.venv/bin/python -m pytest test/test_cache_profiles.py -q --basetemp .tmp/pytest-cache-profiles
```

Whole-media selection tests use real metadata and tensor-cache paths with tiny CPU-only
encoder maps. Run inside the project venv; no model downloads or GPU allocation are needed:

```bash
mkdir -p .tmp .cache/pip
TMPDIR="$PWD/.tmp" TMP="$PWD/.tmp" TEMP="$PWD/.tmp" PIP_CACHE_DIR="$PWD/.cache/pip" \
CUDA_VISIBLE_DEVICES=-1 \
.venv/bin/python -m pytest test/test_non_latin_dataset_selection.py -q --basetemp .tmp/pytest-selection
```

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DIFFUSION_PIPE_NUM_PROC=1 \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled \
TMPDIR="$PWD/.tmp" TMP="$PWD/.tmp" TEMP="$PWD/.tmp" PIP_CACHE_DIR="$PWD/.cache/pip" \
HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch" CUDA_VISIBLE_DEVICES=-1 \
.venv/bin/python -m pytest test/test_caption_filter_dropout.py -q --basetemp .tmp/pytest-caption-legacy
```

The tests use actual dataset metadata, iteration orders and SQLite tensor shards; only VAE
and encoder forward calls use small deterministic tensor maps. They cover Unicode boundaries,
whole mixed-line removal, marker/prefix ordering, source preservation, empty captions,
global/directory precedence, legacy fallback, rate validation, per-access RNG, multiple cached
encoders, hybrid/online paths, both caption sampling modes, and cache reuse with and without
`--trust_cache`. GPU training with real model weights is not part of the CPU checks.
