"""int8_rot (utils/int8_rotation.py): text_embedding_dtype and latent_cache_dtype stored as int8 after a block
Hadamard rotation."""

import time

import pytest
import torch

import utils.dataset as dataset_util
from models.base import CommonPipeline
from utils import int8_rotation as rot
from utils import vae_dtype as vd
from utils.embedding_dtype import DTYPE, FLOAT8, SCALE, check_text_embedding_dtype, decode_row, encode_results
from test.test_cached_only import build
from test.test_text_embedding_dtype import Float8Model
from test.test_text_encoding_on_the_fly import CAPTIONS, batches, dataset_config, local_workers, make_images  # noqa: F401
from test.test_vae_dtype import DtypeModel, dtypes, latents_of


def row(results, i):
    return {k: v[i] for k, v in results.items()}


def relative_error(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


class TestHadamard:
    @pytest.mark.parametrize('size', [16, 32, 256])
    def test_orthonormal_symmetric_and_its_own_inverse(self, size):
        h = rot.hadamard(size, 'cpu')
        assert torch.allclose(h @ h, torch.eye(size), atol=1e-5)
        assert torch.equal(h, h.T)

    def test_block_size_is_the_largest_power_of_two_divisor_up_to_256(self):
        assert [rot.block_size(n) for n in (4096, 3072, 768, 48, 1000, 7, 0, 256, 512)] == [256, 256, 256, 16, 8, 1, 0, 256, 256]

    def test_a_block_of_zeros_and_a_underflowing_scale_do_not_give_nan(self):
        x = torch.zeros(2, 32)
        x[1, :16] = 1e-43
        q, scale = rot.quantize(x, 16)
        assert torch.isfinite(rot.dequantize(q, scale)).all() and (scale[..., 0] > 0).all()


class TestText:
    def test_round_trip_keeps_dtype_and_shape_and_is_closer_than_float8(self):
        torch.manual_seed(0)
        x = torch.randn(4, 9, 512, dtype=torch.bfloat16)
        x[1, 3, 7] = 2500
        x[:, :, 5] *= 100
        encoded = encode_results({'e': x}, torch.int8)
        assert encoded['e'].dtype == torch.int8 and encoded['e'].shape == x.shape
        assert encoded['e' + SCALE].shape == (4, 9, 2, 2) and encoded['e' + SCALE].dtype == torch.float32
        assert encoded['e' + DTYPE].dtype == torch.bfloat16 and encoded['e' + DTYPE].shape == (4, 0)
        float8 = encode_results({'e': x}, FLOAT8)
        for i in range(4):
            back = decode_row(row(encoded, i))['e']
            assert back.dtype == torch.bfloat16 and back.shape == x[i].shape
            assert relative_error(back, x[i]) < 0.01
            assert relative_error(back, x[i]) < relative_error(decode_row(row(float8, i))['e'], x[i])
        # The outlier is neither clipped nor lost.
        assert abs(decode_row(row(encoded, 1))['e'][3, 7].item() - 2500) / 2500 < 0.05

    def test_a_row_is_its_own_slice_of_the_batch(self):
        x = torch.randn(3, 5, 64)
        encoded = encode_results({'e': x}, torch.int8)
        whole = rot.dequantize_text(encoded['e'], encoded['e' + SCALE])
        for i in range(3):
            assert torch.equal(decode_row(row(encoded, i))['e'], whole[i])

    def test_masks_ids_pooled_vectors_and_narrow_tensors_are_stored_as_they_are(self):
        mask = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
        ids = torch.tensor([[5, 6, 7], [8, 9, 10]])
        pooled = torch.randn(2, 768)
        narrow = torch.randn(2, 4, 8)
        encoded = encode_results({'mask': mask, 'ids': ids, 'pooled': pooled, 'narrow': narrow}, torch.int8)
        assert all(encoded[k] is v for k, v in (('mask', mask), ('ids', ids), ('pooled', pooled), ('narrow', narrow)))
        assert sorted(encoded) == ['ids', 'mask', 'narrow', 'pooled']
        assert decode_row(row(encoded, 1)) is not None and torch.equal(decode_row(row(encoded, 1))['pooled'], pooled[1])

    def test_a_width_that_is_not_a_multiple_of_16_is_stored_as_it_is(self):
        x = torch.randn(2, 3, 1000)
        assert encode_results({'e': x}, torch.int8)['e'] is x

    def test_a_width_that_is_a_multiple_of_16_but_not_256_uses_a_smaller_block(self):
        x = torch.randn(2, 3, 48)
        encoded = encode_results({'e': x}, torch.int8)
        assert encoded['e' + SCALE].shape == (2, 3, 3, 2)
        assert relative_error(decode_row(row(encoded, 0))['e'], x[0]) < 0.02

    def test_lists_of_per_row_tensors_of_different_lengths(self):
        rows_in = [torch.randn(3, 256), torch.randn(5, 256, dtype=torch.float16).float()]
        encoded = encode_results({'e': rows_in, 'name': ['a', 'b']}, torch.int8)
        assert encoded['name'] == ['a', 'b'] and all(q.dtype == torch.int8 for q in encoded['e'])
        for i in range(2):
            back = decode_row(row(encoded, i))
            assert set(back) == {'e', 'name'} and back['e'].shape == rows_in[i].shape
            assert relative_error(back['e'], rows_in[i]) < 0.01

    def test_a_list_with_a_row_that_cannot_be_rotated_is_stored_as_it_is(self):
        rows_in = [torch.randn(3, 256), torch.randn(3, 5)]
        assert encode_results({'e': rows_in}, torch.int8)['e'] is rows_in

    def test_non_finite_values_are_refused_naming_bfloat16(self):
        x = torch.randn(1, 2, 256)
        x[0, 0, 3] = float('inf')
        with pytest.raises(ValueError, match="not finite.*text_embedding_dtype = 'bfloat16'"):
            encode_results({'e': x}, torch.int8)

    def test_an_all_zero_token_comes_back_zero(self):
        x = torch.zeros(1, 2, 256)
        x[0, 1] = torch.randn(256)
        back = decode_row(row(encode_results({'e': x}, torch.int8), 0))['e']
        assert torch.equal(back[0], torch.zeros(256))

    def test_float16_values_next_to_its_largest_do_not_come_back_infinite(self):
        torch.manual_seed(0)
        x = (torch.randn(200, 8, 256) * 3000).clamp(-65504, 65504)
        x[:, :, 0] = 65504
        x[:, :, 1] = -65504
        x = x.to(torch.float16)
        encoded = encode_results({'e': x}, torch.int8)
        back = torch.stack([decode_row(row(encoded, i))['e'] for i in range(200)])
        assert back.dtype == torch.float16 and torch.isfinite(back).all()
        assert (back[:, :, 0] == 65504).float().mean() > 0.5

    def test_the_embeddings_of_repeated_captions_go_through_the_per_row_lists(self):
        # _RecentTextEncodings hands the encoder's rows back merged, as a list of per-row tensors.
        same = torch.randn(3, 256)
        as_list = encode_results({'e': [same, same, torch.randn(5, 256)]}, torch.int8)
        as_batch = encode_results({'e': torch.stack([same, same])}, torch.int8)
        assert torch.equal(decode_row(row(as_list, 0))['e'], decode_row(row(as_batch, 0))['e'])

    def test_config(self):
        assert check_text_embedding_dtype({'text_embedding_dtype': 'int8_rot'}, True) == torch.int8
        with pytest.raises(ValueError, match='must be one of float8, bfloat16, float16, float32, int8_rot'):
            check_text_embedding_dtype({'text_embedding_dtype': 'int8'}, True)

    def test_ignored_with_a_warning_without_cached_text(self, capsys):
        assert check_text_embedding_dtype({'text_embedding_dtype': 'int8_rot'}, False) is None
        assert 'text_embedding_dtype is ignored' in capsys.readouterr().out


class TestLatents:
    @pytest.mark.parametrize('shape', [(3, 16, 64, 64), (2, 16, 5, 30, 52), (2, 4, 8, 8), (2, 16, 17, 23)])
    def test_round_trip_for_images_and_videos_keeps_shape_and_dtype(self, shape):
        torch.manual_seed(0)
        x = torch.randn(*shape).to(torch.bfloat16)
        encoded = vd.encode_latents({'latents': x.float(), 'name': 'kept'}, {'latents': torch.bfloat16}, ['latents'])
        assert encoded['name'] == 'kept' and encoded['latents'].dtype == torch.int8
        assert encoded['latents' + rot.SHAPE].tolist() == [list(shape[1:])] * shape[0]
        assert encoded['latents' + DTYPE].dtype == torch.bfloat16
        for i in range(shape[0]):
            back = decode_row(row({k: v for k, v in encoded.items() if k != 'name'}, i))['latents']
            assert back.dtype == torch.bfloat16 and back.shape == x[i].shape
            assert relative_error(back, x[i]) < 0.01
        # Nothing but the latents is left in a row read back.
        assert set(decode_row(row({k: v for k, v in encoded.items() if k != 'name'}, 0))) == {'latents'}

    def test_a_plane_that_is_not_a_multiple_of_the_block_is_padded_and_cut_back(self):
        x = torch.randn(1, 3, 17, 23)
        encoded = vd.encode_latents({'latents': x}, {'latents': torch.float32}, ['latents'])
        assert encoded['latents'].shape == (1, 3, 512) and encoded['latents' + SCALE].shape == (1, 3, 2, 2)
        assert decode_row(row(encoded, 0))['latents'].shape == (3, 17, 23)

    def test_a_plane_smaller_than_16_values_is_stored_as_it_is(self):
        x = torch.randn(2, 3, 2, 2)
        encoded = vd.encode_latents({'latents': x}, {'latents': torch.bfloat16}, ['latents'])
        assert encoded['latents'].dtype == torch.bfloat16 and 'latents' + SCALE not in encoded
        assert torch.equal(encoded['latents'], x.to(torch.bfloat16))

    def test_a_list_of_latents_of_different_sizes_with_an_image_without_one(self):
        rows_in = [torch.randn(4, 16, 16), None, torch.randn(4, 24, 32), torch.randn(4, 2, 2)]
        encoded = vd.encode_latents({'audio': rows_in}, {'audio': torch.float16}, ['audio'])
        for i, original in enumerate(rows_in):
            back = decode_row(row(encoded, i))['audio']
            if original is None:
                assert back is None
            else:
                assert back.shape == original.shape and back.dtype == torch.float16
                assert relative_error(back, original) < 0.01
        # The rows that could not be rotated are kept as they are.
        assert decode_row(row(encoded, 3))['audio'].tolist() == rows_in[3].to(torch.float16).tolist()

    def test_a_list_with_nothing_to_rotate_is_only_cast_but_keeps_its_companions(self):
        encoded = vd.encode_latents({'audio': [None, torch.randn(2, 2)]}, {'audio': torch.bfloat16}, ['audio'])
        assert encoded['audio'][0] is None and encoded['audio'][1].dtype == torch.bfloat16
        # The batches of one caching run are concatenated: every one has all four entries, one per image.
        for suffix in (SCALE, rot.SHAPE, DTYPE):
            assert len(encoded['audio' + suffix]) == 2
        assert decode_row(row(encoded, 1))['audio'].dtype == torch.bfloat16 and decode_row(row(encoded, 0))['audio'] is None

    def test_a_batch_of_images_without_any_latent_concatenates_with_one_that_has_them(self):
        none = vd.encode_latents({'audio': [None, None]}, {'audio': torch.float32}, ['audio'])
        some = vd.encode_latents({'audio': [torch.randn(4, 16, 16)] * 2}, {'audio': torch.float32}, ['audio'])
        for key in none:
            assert len(none[key]) == len(some[key]) == 2
        merged = {key: none[key] + some[key] for key in none}
        assert [decode_row(row(merged, i))['audio'] is None for i in range(4)] == [True, True, False, False]

    def test_non_finite_latents_are_refused_telling_to_set_vae_dtype(self):
        x = torch.randn(1, 3, 32, 32)
        x[0, 0, 0, 0] = float('nan')
        with pytest.raises(ValueError, match='latent.*not finite.*Set vae_dtype'):
            vd.encode_latents({'latents': x}, {'latents': torch.float32}, ['latents'])

    def test_every_channel_has_its_own_scale(self):
        x = torch.randn(1, 2, 32, 32)
        x[0, 1] *= 1000
        encoded = vd.encode_latents({'latents': x}, {'latents': torch.float32}, ['latents'])
        back = decode_row(row(encoded, 0))['latents']
        assert relative_error(back[0], x[0, 0]) < 0.01 and relative_error(back[1], x[0, 1]) < 0.01


class TestDtypes:
    def test_parse_and_flags(self):
        both = dtypes(vae_dtype='float16', latent_cache_dtype='int8_rot')
        assert both.int8 and both.cache is None and both.encode == torch.float16 and both.active
        only = dtypes(latent_cache_dtype='int8_rot')
        assert only.int8 and only.active and only.encode is None and only.store is None
        assert not dtypes(latent_cache_dtype='float16').int8 and not dtypes().int8

    def test_int8_rot_is_only_for_latent_cache_dtype(self):
        with pytest.raises(ValueError, match='vae_dtype must be one of'):
            dtypes(vae_dtype='int8_rot')
        with pytest.raises(ValueError, match='latent_cache_dtype must be one of.*int8_rot'):
            dtypes(latent_cache_dtype='int8')

    def test_cache_key_is_its_own(self):
        assert dtypes(latent_cache_dtype='int8_rot').cache_key() == '|latent_cache_dtype=int8_rot'
        assert dtypes(vae_dtype='float16', latent_cache_dtype='int8_rot').cache_key() == \
            '|vae_dtype=float16|latent_cache_dtype=int8_rot'
        assert dtypes(vae_dtype='float32', latent_cache_dtype='int8_rot').cache_key(float32_is_default=True) == \
            '|latent_cache_dtype=int8_rot'
        assert dtypes(latent_cache_dtype='int8_rot').cache_key() != dtypes(latent_cache_dtype='float16').cache_key()

    def test_the_loader_vae_fn_ignores_it_with_a_warning(self, capsys):
        model = type('M', (), {'vae_dtypes': dtypes(latent_cache_dtype='int8_rot'), 'vae_latent_keys': ('latents',),
                               'get_call_vae_fn': lambda self, vae: (lambda x: {'latents': x}),
                               'fallback_call_vae_fn': None, 'model_config': {}})()
        # A run that caches its latents: only the previews encode with it, and the key does its work in the cache.
        CommonPipeline.get_loader_vae_fn(model, None)
        assert 'is ignored' not in capsys.readouterr().out
        model.model_config['cache_latents'] = False
        fn = CommonPipeline.get_loader_vae_fn(model, None)
        assert 'latent_cache_dtype in [model] is ignored' in capsys.readouterr().out
        x = torch.randn(2, 3, 4, 4)
        assert torch.equal(fn(x)['latents'], x)


class TestWrapper:
    @staticmethod
    def fn(pixels):
        return {'latents': (pixels * 3).to(torch.bfloat16), 'other': 'kept'}

    def test_latents_come_back_in_the_dtype_the_vae_made_them(self):
        wrapped = vd.wrap_call_vae_fn(self.fn, dtypes(latent_cache_dtype='int8_rot'), ('latents',), lambda d: pytest.fail())
        pixels = torch.rand(2, 4, 32, 32)
        out = wrapped(pixels)
        assert out['latents'].dtype == torch.int8 and out['other'] == 'kept'
        back = decode_row({k: v[1] for k, v in out.items() if k != 'other'})['latents']
        assert back.dtype == torch.bfloat16 and relative_error(back, self.fn(pixels)['latents'][1]) < 0.01

    def test_vae_dtype_still_decides_the_dtype_the_vae_runs_in(self):
        again, tried = [], []

        def make(dtype):
            tried.append(dtype)
            return lambda x: {'latents': (x * 1000).to(dtype)}

        wrapped = vd.wrap_call_vae_fn(lambda x: {'latents': (x * 1000).to(torch.float16)},
                                      dtypes(vae_dtype='float16', latent_cache_dtype='int8_rot'), ('latents',), make)
        out = wrapped(torch.tensor([0.5, 100.0]).view(2, 1, 1, 1).expand(2, 3, 8, 8).contiguous())
        assert tried == [torch.bfloat16]
        # One image overflowed float16 and was encoded again: the batch is read back in float32, not clipped.
        assert out['latents' + DTYPE].dtype == torch.float32
        back = decode_row({k: v[1] for k, v in out.items()})['latents']
        assert torch.isfinite(back).all() and abs(back.mean().item() - 100000) / 100000 < 0.02

    def test_without_a_fallback_the_dtype_of_the_batch_is_the_vaes(self):
        wrapped = vd.wrap_call_vae_fn(lambda x: {'latents': x.to(torch.float16)},
                                      dtypes(vae_dtype='float16', latent_cache_dtype='int8_rot'), ('latents',),
                                      lambda d: pytest.fail())
        out = wrapped(torch.rand(1, 2, 16, 16))
        assert out['latents' + DTYPE].dtype == torch.float16


class TestSpeed:
    def test_reading_a_row_is_about_as_fast_as_float8(self):
        torch.set_num_threads(1)
        x = torch.randn(1, 512, 4096, dtype=torch.bfloat16)
        lat = torch.randn(1, 16, 5, 60, 104)
        int8_text = row(encode_results({'e': x}, torch.int8), 0)
        float8_text = row(encode_results({'e': x}, FLOAT8), 0)
        int8_latent = row(vd.encode_latents({'latents': lat}, {'latents': torch.bfloat16}, ['latents']), 0)

        def best(row_in):
            decode_row(row_in)
            times = []
            for _ in range(5):
                start = time.perf_counter()
                decode_row(row_in)
                times.append(time.perf_counter() - start)
            return min(times)

        # One batched matrix product per tensor: no loop over tokens, channels or blocks.
        assert best(int8_text) < max(4 * best(float8_text), 0.2)
        assert best(int8_latent) < 0.2


@pytest.mark.parametrize('reuse_metadata_cache', [True, False])
def test_cached_int8_embeddings_train_like_the_plain_ones(tmp_path, reuse_metadata_cache):
    images = make_images(tmp_path / 'images', ['a red bus', 'two dogs', 'x y', 'sunset over water'])
    config = dataset_config(images, reuse_metadata_cache=reuse_metadata_cache)
    plain, _ = batches(Float8Model(), config)
    quantized, _ = batches(Float8Model('int8_rot'), config)
    assert len(plain) == len(quantized) > 0
    for a, b in zip(plain, quantized):
        assert sorted(a) == sorted(b)
        for key in ('emb1', 'emb2'):
            xs, ys = (a[key], b[key]) if isinstance(a[key], list) else ([a[key]], [b[key]])
            for x, y in zip(xs, ys):
                assert y.dtype == x.dtype and y.shape == x.shape
                assert relative_error(y, x) < 0.02, key
        assert torch.equal(a['len1'], b['len1'])
    # Another cache of its own: the plain one is found again untouched.
    again, _ = batches(Float8Model(), config)
    for a, b in zip(plain, again):
        xs, ys = (a['emb1'], b['emb1']) if isinstance(a['emb1'], list) else ([a['emb1']], [b['emb1']])
        assert all(torch.equal(x, y) for x, y in zip(xs, ys))
    # And float8 is not mistaken for it.
    float8, manager = batches(Float8Model('float8'), config)
    assert manager is not None


@pytest.mark.parametrize('reuse_metadata_cache', [True, False])
def test_cached_int8_latents_are_read_back_in_the_dtype_they_were_made(tmp_path, reuse_metadata_cache):
    images = make_images(tmp_path / 'images', CAPTIONS)
    plain_ds, _ = build(images, model=DtypeModel(), reuse_metadata_cache=reuse_metadata_cache, restrict=False)
    plain = latents_of(plain_ds)
    ds, rebuilt = build(images, model=DtypeModel(latent_cache_dtype='int8_rot'),
                        reuse_metadata_cache=reuse_metadata_cache, restrict=False)
    assert rebuilt.vae_calls > 0
    quantized = latents_of(ds)
    assert len(quantized) == len(plain) == len(CAPTIONS)
    for a, b in zip(plain, quantized):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert relative_error(b, a) < 0.02
    # Found again, with nothing encoded; the plain cache is not touched either.
    _, again = build(images, model=DtypeModel(latent_cache_dtype='int8_rot'),
                     reuse_metadata_cache=reuse_metadata_cache, restrict=False)
    assert again.vae_calls == 0
    plain_again, back = build(images, model=DtypeModel(latent_cache_dtype='float16'),
                              reuse_metadata_cache=reuse_metadata_cache, restrict=False)
    assert back.vae_calls > 0


def test_the_cache_files_are_smaller_than_the_plain_ones(tmp_path):
    def size(root):
        return sum(p.stat().st_size for p in root.rglob('shard_*.bin') if 'latent' in str(p))

    plain_images = make_images(tmp_path / 'plain', CAPTIONS)
    build(plain_images, model=DtypeModel(), reuse_metadata_cache=False, restrict=False)
    int8_images = make_images(tmp_path / 'int8', CAPTIONS)
    build(int8_images, model=DtypeModel(latent_cache_dtype='int8_rot'), reuse_metadata_cache=False, restrict=False)
    assert 0 < size(int8_images) < size(plain_images)


class ListLatentModel(DtypeModel):
    """A VAE that also returns per-image latents with some images having none (MiniMax's audio latents)."""
    vae_latent_keys = ('latents', 'audio_latents')

    def get_call_vae_fn(self, vae):
        inner = super().get_call_vae_fn(vae)
        seen = []

        def fn(tensor):
            result = inner(tensor)
            audio = []
            for _ in range(len(tensor)):
                audio.append(None if len(seen) % 2 else torch.randn(4, 16, 16))
                seen.append(0)
            result['audio_latents'] = audio
            return result
        return fn


def test_per_image_latents_with_missing_ones_go_through_the_cache(tmp_path):
    images = make_images(tmp_path / 'images', CAPTIONS)
    ds, model = build(images, model=ListLatentModel(latent_cache_dtype='int8_rot'), reuse_metadata_cache=False,
                      restrict=False)
    ds.post_init(0, 1, {None: 1}, 1, {None: 1})
    audio = [x for k in range(len(ds)) for x in ds[k]['audio_latents']]
    assert len(audio) == len(CAPTIONS)
    assert any(x is None for x in audio) and any(x is not None and x.shape == (4, 16, 16) for x in audio)
