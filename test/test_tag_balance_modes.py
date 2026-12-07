"""Tag balance through the whole caching and loading path, in every mode the data can be prepared in: text embeddings
cached or encoded on the fly, latents cached or encoded on the fly, only what is cached, a caption drawn each epoch."""

from collections import Counter
from pathlib import Path

import pytest
import torch

import utils.dataset as dataset_util
from test import test_cached_only as cached_only
from test import test_text_encoding_on_the_fly as text_fly
from test import test_vae_on_the_fly as vae_fly
from test.test_text_encoding_on_the_fly import (  # noqa: F401  (local_workers is an autouse fixture)
    Model, dataset_config, encode_text, local_workers, make_images)

BALANCE = {'tag_balance': True, 'tag_balance_max_growth': 3.0}


@pytest.fixture(autouse=True, params=[True, False], ids=['snapshot', 'legacy'])
def metadata_cache(request):
    """Every mode with the source snapshot (reuse_metadata_cache = true) and without it."""
    BALANCE['reuse_metadata_cache'] = request.param
    yield request.param
    del BALANCE['reuse_metadata_cache']


def tag_captions(total=24):
    return [', '.join(['common'] + (['mid'] if i < 12 else []) + (['rare'] if i < 4 else [])) for i in range(total)]


def batches(model, config, encoder=None):
    """Every sample of an epoch, one per batch (a batch of several would drop the tail of the epoch)."""
    ds = dataset_util.Dataset(config, model)
    text_fly.run_caching(model, ds, config)
    ds.post_init(0, 1, {None: 1}, 1, {None: 1})
    return [ds[k] if encoder is None else encoder(ds[k]) for k in range(len(ds))]


def names_of(batches):
    counts = Counter()
    for batch in batches:
        for spec in batch['image_spec']:
            counts[Path(spec[1]).stem] += 1
    return counts


def assert_rare_images_repeated(counts):
    rare = [counts[str(i)] for i in range(4)]
    plain = [counts[str(i)] for i in range(12, 24)]
    assert max(rare) - min(rare) <= 1 and min(rare) > max(plain) >= 1
    assert set(counts) == {str(i) for i in range(24)}


def test_cached_text_embeddings(tmp_path):
    images = make_images(tmp_path / 'images', tag_captions())
    result = batches(Model(), dataset_config(images, **BALANCE))
    assert_rare_images_repeated(names_of(result))
    for batch in result:
        for caption, embedding, length in zip(batch['caption'], batch['emb1'], batch['len1']):
            assert length == len(caption)
            expected = encode_text([caption], [False], 1)['emb1'][0]
            assert torch.equal(embedding[:len(caption)], expected[:len(caption)])


def test_text_embeddings_encoded_on_the_fly(tmp_path):
    images = make_images(tmp_path / 'images', tag_captions())
    model = Model(cache_text_embeddings=False)
    result = batches(model, dataset_config(images, **BALANCE), text_fly.TextEncodingOnTheFly(model, 1))
    assert_rare_images_repeated(names_of(result))
    for batch in result:
        for caption, length in zip(batch['caption'], batch['len1']):
            assert length == len(caption)


def test_latents_encoded_on_the_fly(tmp_path):
    images = vae_fly.make_images(tmp_path / 'images', 24)
    for i, caption in enumerate(tag_captions()):
        (images / f'{i}.txt').write_text(caption)
    config = vae_fly.dataset_config(images, **BALANCE)
    model = vae_fly.Model(cache_latents=False)
    result = batches(model, config, vae_fly.VaeOnTheFly(model, 1))
    assert_rare_images_repeated(names_of(result))
    assert all(batch['latents'].dtype == torch.float16 for batch in result)


def test_only_what_is_cached_keeps_the_repeats_of_the_images_that_have_their_cache(tmp_path, metadata_cache):
    balance = {k: v for k, v in BALANCE.items() if k != 'reuse_metadata_cache'}
    images = cached_only.full_caches(tmp_path, metadata_cache, captions=tag_captions(), **balance)
    model = cached_only.CountingModel()
    config = cached_only.dataset_config(images, reuse_metadata_cache=metadata_cache, use_cached_latents_only=True,
                                        **balance)
    ds = dataset_util.Dataset(config, model)
    cached_only.run_caching(model, ds, config)
    ds.restrict_to_cached()
    assert model.vae_calls == 0
    assert_rare_images_repeated(Counter(Path(name).stem for name in cached_only.trained_names(ds)))


def test_a_caption_is_drawn_for_each_copy_with_random_per_epoch(tmp_path):
    images = make_images(tmp_path / 'images', tag_captions())
    result = batches(Model(), dataset_config(images, caption_sampling='random_per_epoch', cache_shuffle_num=3,
                                              shuffle_tags=True, **BALANCE))
    assert_rare_images_repeated(names_of(result))


def test_runtime_augmentation(tmp_path):
    images = make_images(tmp_path / 'images', tag_captions())
    model = Model(cache_text_embeddings=False)
    result = batches(model, dataset_config(images, augment_at_runtime=True, shuffle_tags=True, tag_dropout_rate=0.3,
                                           **BALANCE), text_fly.TextEncodingOnTheFly(model, 1))
    assert_rare_images_repeated(names_of(result))
