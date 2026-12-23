"""What [turbo] method = 'pfm' compares: decoding with a gradient for every kind of VAE, the networks that compare, the loss."""

import ast
import concurrent.futures
import copy
import sys
import types
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import models.base as base
from models import qwen_image
from tools import turbo_smoke_test as smoke
from utils.turbo.config import apply_turbo_config_defaults
from utils.turbo.decoding import CHECKPOINTED, checkpoint_blocks, comfy_pixels, differentiable
from utils.turbo.perceptual import Perceptual, crop_box, fitted
from utils.turbo.picture_loss import PictureLoss, straight_clamp
from utils.turbo.schedule import sample_for

SUBMODULES = Path(__file__).parents[1] / 'submodules'


def filled(module, dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    for tensor in [*module.parameters(), *(b for b in module.buffers() if b.is_floating_point())]:
        wide = tensor.ndim > 1
        scale = 1 / max(1, tensor[0].numel()) ** 0.5 if wide else 0.1
        tensor.data = torch.randn(tensor.shape, generator=generator) * scale + (not wide)
    return module.requires_grad_(False).eval().to(dtype)


def in_comfyui(module, dimensions=2, signed=True):
    """The module in ComfyUI's wrapper, and how a ComfyPipeline prepares and decodes it."""
    import comfy.model_patcher
    import comfy.sd
    vae = comfy.sd.VAE(no_init=True)
    cpu = torch.device('cpu')
    vae.first_stage_model, vae.latent_dim, vae.vae_dtype = module, dimensions, torch.float32
    vae.memory_used_decode, vae.output_channels, vae.upscale_ratio = lambda shape, dtype: 1, 3, 8
    vae.handles_tiling = vae.disable_offload = False
    vae.extra_1d_channel = None
    vae.device = vae.output_device = cpu
    vae.process_output = (lambda image: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0)) if signed else (lambda image: image)
    vae.patcher = module.current_patcher = comfy.model_patcher.ModelPatcher(module, load_device=cpu, offload_device=cpu)
    return vae


def comfy_case(module, dimensions=2, signed=True):
    vae = in_comfyui(filled(module), dimensions, signed)
    untouched = in_comfyui(copy.deepcopy(module), dimensions, signed)
    differentiable(module)
    return module, lambda latents: comfy_pixels(vae, latents), lambda latents: untouched.decode(latents.clone())


def kl():
    from comfy.ldm.models.autoencoder import AutoencoderKL
    return comfy_case(AutoencoderKL(embed_dim=4, ddconfig=dict(
        double_z=True, z_channels=4, resolution=32, in_channels=3, out_ch=3, ch=32, ch_mult=[1, 2], num_res_blocks=1,
        attn_resolutions=[], dropout=0.0)))


WAN = dict(z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0)


def wan21():
    import comfy.ldm.wan.vae
    return comfy_case(comfy.ldm.wan.vae.WanVAE(dim=8, **WAN), 3)


def wan22():
    import comfy.ldm.wan.vae2_2
    return comfy_case(comfy.ldm.wan.vae2_2.WanVAE(dim=16, **WAN), 3)


def qwen21():
    import comfy.ldm.wan.vae2_2
    module, decode, stock = comfy_case(comfy.ldm.wan.vae2_2.WanVAE(
        dim=8, dec_dim=16, z_dim=4, dim_mult=[1, 2, 2, 2, 2], num_res_blocks=1, attn_scales=[],
        temperal_downsample=[False, True, True, True], dropout=0.0, image_channels=4, patch_size=1, temporal_kernel=1))
    return module, decode, lambda latents: stock(latents)[..., :3]


def flux2():
    from comfy.ldm.models.autoencoder import AutoencoderKL
    module, decode, _ = comfy_case(AutoencoderKL(embed_dim=4, ddconfig=dict(
        double_z=True, z_channels=4, resolution=32, in_channels=3, out_ch=3, ch=32, ch_mult=[1, 2], num_res_blocks=1,
        attn_resolutions=[], dropout=0.0, batch_norm_latent=True, fused_norm=True)))
    module.bn.running_var.abs_()
    return module, decode, None


def hunyuan_video_15():
    from comfy.ldm.models.autoencoder import AutoencodingEngine
    settings = dict(block_out_channels=[32, 64, 64], in_channels=3, out_channels=3, num_res_blocks=1, ffactor_spatial=4,
                    ffactor_temporal=4, downsample_match_channel=True, upsample_match_channel=True, z_channels=32)
    return comfy_case(AutoencodingEngine(
        regularizer_config={'target': 'comfy.ldm.models.autoencoder.EmptyRegularizer'},
        encoder_config={'target': 'comfy.ldm.hunyuan_video.vae_refiner.Encoder', 'params': settings},
        decoder_config={'target': 'comfy.ldm.hunyuan_video.vae_refiner.Decoder', 'params': settings}), 3)


def ltx2(timestep=False, noise=False):
    from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE
    module, decode, stock = comfy_case(VideoVAE(config=dict(
        dims=3, in_channels=3, out_channels=3, latent_channels=128, decoder_base_channels=16, encoder_base_channels=16,
        decoder_blocks=[['res_x', {'num_layers': 1, 'inject_noise': noise}],
                        ['compress_all', {'residual': True, 'multiplier': 2}], ['res_x', {'num_layers': 1}]],
        encoder_blocks=[['res_x', {'num_layers': 1}], ['compress_all', {}]], norm_layer='pixel_norm', patch_size=4,
        latent_log_var='uniform', causal_decoder=False, timestep_conditioning=timestep)), 3)

    def seeded(decode):
        def run(latents):
            torch.manual_seed(5)
            return decode(latents)
        return run
    return module, seeded(decode), seeded(stock)


def minimax(name, **settings):
    import comfy.ldm.minimax.vae
    module = getattr(comfy.ldm.minimax.vae, name)(num_layers=1, **settings)
    for part in ('encoder', 'quant_conv'):
        if hasattr(module, part):
            delattr(module, part)
    return comfy_case(module, 3, signed=False)


def diffusers_kl(**settings):
    import diffusers
    vae = filled(diffusers.AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=('DownEncoderBlock2D',) * 2, up_block_types=('UpDecoderBlock2D',) * 2,
        block_out_channels=(32, 32), layers_per_block=1, latent_channels=4, **settings))
    return vae, lambda latents: base.BasePipeline.preview_decode(None, latents, vae), None


def qwen():
    import diffusers
    vae = filled(diffusers.AutoencoderKLQwenImage(
        base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[], temperal_downsample=[False, True, True],
        latents_mean=[0.0] * 4, latents_std=[1.0] * 4))
    vae.latents_mean_tensor, vae.latents_std_tensor = torch.full((1, 4, 1, 1, 1), 0.1), torch.full((1, 4, 1, 1, 1), 1.5)
    decode = qwen_image.QwenImagePipeline.turbo_decode

    def stock(latents):
        return qwen_image.QwenImagePipeline.preview_decode(None, latents, vae).clamp(0, 1)
    return vae, lambda latents: decode(None, latents, vae, None), stock


def ltx(timestep):
    from models import ltx_video
    from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
    blocks = [['res_x', 1], ['compress_all', 1]]
    vae = filled(CausalVideoAutoencoder.from_config({
        '_class_name': 'CausalVideoAutoencoder', 'dims': 3, 'in_channels': 3, 'out_channels': 3, 'latent_channels': 128,
        'encoder_blocks': blocks, 'decoder_blocks': blocks, 'scaling_factor': 1.0, 'norm_layer': 'pixel_norm', 'patch_size': 4,
        'latent_log_var': 'uniform', 'use_quant_conv': False, 'causal_decoder': False, 'timestep_conditioning': timestep}))
    vae.register_buffer('std_of_means', torch.ones(128))
    vae.register_buffer('mean_of_means', torch.zeros(128))

    def decode(latents):
        # It adds noise.
        torch.manual_seed(5)
        return ltx_video.LTXVideoPipeline.preview_decode(None, latents, vae)
    return vae, decode, None


def hunyuan_video():
    import models.hunyuan_video  # noqa: F401
    from hyvideo.vae.autoencoder_kl_causal_3d import AutoencoderKLCausal3D
    vae = filled(AutoencoderKLCausal3D(
        in_channels=3, out_channels=3, down_block_types=('DownEncoderBlockCausal3D',) * 4,
        up_block_types=('UpDecoderBlockCausal3D',) * 4, block_out_channels=(32,) * 4, layers_per_block=1, latent_channels=4,
        sample_size=32, sample_tsize=8, time_compression_ratio=4, mid_block_add_attention=True))
    vae.enable_tiling()
    return vae, lambda latents: vae.decode(latents).sample, None


def hunyuan_image():
    # Not through models.hunyuan_image, which imports flash-attn 2.
    if str(SUBMODULES / 'HunyuanImage-2.1') not in sys.path:
        sys.path.append(str(SUBMODULES / 'HunyuanImage-2.1'))
    from hyimage.models.vae.hunyuanimage_vae import HunyuanVAE2D
    vae = filled(HunyuanVAE2D(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32, 64), layers_per_block=1,
                              ffactor_spatial=4, sample_size=32, sample_tsize=4, scaling_factor=0.7))
    return vae, lambda latents: vae.decode(latents).sample, None


def cosmos():
    """The classes of models/cosmos.py without its imports, which need packages the tests do without."""
    if str(SUBMODULES / 'Cosmos') not in sys.path:
        sys.path.insert(0, str(SUBMODULES / 'Cosmos'))
    from cosmos1.models.autoregressive.tokenizer.modules import CausalConv3d, DecoderFactorized, EncoderFactorized
    names = dict(torch=torch, nn=torch.nn, SIGMA_DATA=0.5, EncoderFactorized=EncoderFactorized,
                 DecoderFactorized=DecoderFactorized, CausalConv3d=CausalConv3d)
    source = ast.parse((SUBMODULES.parent / 'models/cosmos.py').read_text())
    classes = [node for node in source.body if isinstance(node, ast.ClassDef) and node.name.startswith('Causal')]
    exec(compile(ast.Module(classes, []), 'cosmos', 'exec'), names)
    vae = filled(names['CausalContinuousVideoTokenizer'](
        attn_resolutions=[4], channels=16, channels_mult=[2, 2, 2], dropout=0.0, in_channels=3, num_res_blocks=1, out_channels=3,
        resolution=64, patch_size=4, patch_method='haar', z_channels=4, z_factor=1, num_groups=1, legacy_mode=False,
        spatial_compression=8, temporal_compression=8, embedding_dim=4))
    return vae, vae.decode, None


VAES = {
    'kl': (kl, (2, 4, 6, 6)),
    'wan21-image': (wan21, (2, 4, 1, 4, 4)),
    'wan21-video': (wan21, (1, 4, 3, 4, 4)),
    'wan22-video': (wan22, (1, 4, 2, 4, 4)),
    'minimax-h3-video': (lambda: minimax('MiniMaxH3VideoVAE', encoder=False, tile_size=64, tile_overlap_min=32), (1, 24, 7, 6, 6)),
    'minimax-h3-video-noncausal': (lambda: minimax('MiniMaxH3VideoVAE', encoder=False, noncausal_decoder=True, tile_size=64,
                                                   tile_overlap_min=32), (1, 24, 9, 4, 4)),
    'minimax-h3-image': (lambda: minimax('MiniMaxH3ImageVAE'), (1, 24, 1, 4, 4)),
    'p-h3-image': (lambda: minimax('PH3ImageVAE'), (1, 24, 1, 4, 4)),
    'flux': (lambda: diffusers_kl(use_quant_conv=False, use_post_quant_conv=False, shift_factor=0.1), (1, 4, 6, 6)),
    'sdxl': (diffusers_kl, (1, 4, 6, 6)),
    'qwen-image': (qwen, (1, 4, 1, 4, 4)),
    'qwen-frames': (qwen, (1, 4, 3, 4, 4)),
    'qwen-image-2.1': (qwen21, (1, 4, 4, 4)),
    'flux2': (flux2, (1, 16, 4, 4)),
    'hunyuan-video-1.5-image': (hunyuan_video_15, (1, 32, 1, 4, 4)),
    'hunyuan-video-1.5': (hunyuan_video_15, (1, 32, 5, 4, 4)),
    'ltx2': (ltx2, (1, 128, 3, 3, 3)),
    'ltx2-timestep-noise': (lambda: ltx2(True, True), (1, 128, 3, 3, 3)),
    'ltx': (lambda: ltx(False), (1, 128, 2, 2, 2)),
    'ltx-timestep': (lambda: ltx(True), (1, 128, 2, 2, 2)),
    'hunyuan-video-tiled': (hunyuan_video, (1, 4, 5, 6, 6)),
    'hunyuan-image': (hunyuan_image, (1, 4, 4, 4)),
    'cosmos': (cosmos, (1, 4, 2, 4, 4)),
}


@pytest.mark.parametrize('name', VAES)
def test_a_vae_decodes_with_the_right_gradient(name):
    build, shape = VAES[name]
    module, decode, stock = build()
    draw = torch.Generator().manual_seed(3)
    latents = torch.randn(shape, generator=draw)
    if stock is not None:
        with torch.no_grad():
            shown = stock(latents)
            mine = decode(latents)
        assert mine.max() > 1.01, 'clamped'
        torch.testing.assert_close(mine.clamp(0, 1), shown.float().reshape(mine.shape), atol=2e-3, rtol=0)

    def gradient():
        leaf = latents.clone().requires_grad_()
        pixels = decode(leaf)
        weights = torch.randn(pixels.shape, generator=torch.Generator().manual_seed(4))
        return pixels, weights, torch.autograd.grad((pixels * weights).sum(), leaf)[0]

    pixels, weights, found = gradient()
    way, small = torch.randn(shape, generator=draw), 3e-3
    with torch.no_grad():
        there, back = ((decode(latents + sign * small * way).double() * weights).sum() for sign in (1, -1))
    slope = float((there - back) / (2 * small))
    # The way is a random one: what counts is the size of the gradient, not that of its small part along the way.
    assert float((found * way).sum()) == pytest.approx(slope, abs=0.02 * float(found.norm()))
    assert found.norm() > 0

    # The same with the blocks computed again.
    kinds = {type(part).__name__ for part in module.modules()} & set(CHECKPOINTED)
    checkpoint_blocks(module)
    # The backward of a GPU has a thread of its own.
    with torch.enable_grad(), concurrent.futures.ThreadPoolExecutor(1) as other:
        leaf = latents.clone().requires_grad_()
        again = decode(leaf)
        repeated = other.submit(torch.autograd.grad, (again * weights).sum(), leaf).result()[0]
    torch.testing.assert_close(again, pixels)
    torch.testing.assert_close(repeated, found, atol=1e-4 * float(found.abs().max()), rtol=1e-4)
    assert kinds, 'nothing is computed again'


@pytest.fixture(scope='module')
def networks(tmp_path_factory):
    folder = tmp_path_factory.mktemp('networks')
    smoke.write_networks(folder)
    return {'lpips_model': str(folder / 'vgg.safetensors'), 'dino_model': str(folder / 'dino')}


def table_of(networks, **settings):
    config = {'model': {}, 'turbo': {'method': 'pfm', **networks, 'lpips_size': 48, 'lpips_crop': 0, 'dino_size': 28, **settings}}
    apply_turbo_config_defaults(config)
    return config['turbo']


class Decoder(torch.nn.Module):
    """Eight times the size, smooth, and one pixel sees no farther than a few latents."""

    def __init__(self):
        super().__init__()
        self.mix = torch.nn.Conv2d(4, 3, 3, padding=1)
        filled(self)

    def forward(self, latents):
        return torch.tanh(F.interpolate(self.mix(latents), scale_factor=8, mode='bilinear'))


class Model:
    name = 'toy'

    def __init__(self):
        self.vae, self.sizes = Decoder(), []

    def turbo_vae(self, device):
        return self.vae.to(device)

    def turbo_vae_module(self, vae):
        return vae

    def turbo_decode(self, states, vae, sample):
        self.sizes.append((sample['width'], sample['height']))
        if states.ndim == 5:
            return torch.stack([vae(frame) for frame in states.unbind(2)], 1).movedim(2, -1) / 2 + 0.5
        return vae(states).movedim(1, -1) / 2 + 0.5


def rest_of(x, clean, null=None, share=0.6, bake=1.0, mask=None, frames=1):
    """What picture_label() hands on, for y = noise - x0."""
    s = share
    numbers = torch.tensor([1 - s, s, -1.0, 1.0, share, bake], dtype=torch.float64)
    whole = torch.tensor([x.shape[-1] * 8, x.shape[-2] * 8, frames, 7])
    nothing = torch.zeros(0)
    return [x, clean, nothing if null is None else null, numbers, whole, nothing if mask is None else mask,
            torch.arange(x.numel()).reshape(x.shape), torch.tensor(x.shape)]


def run_loss(loss, y, rest):
    notes = {}
    value = loss(y, rest, lambda name, number, weight: notes.setdefault(name, []).append(float(number)))
    return value, notes


@pytest.mark.parametrize('settings', [
    {'clamp_gradient': False}, {'clamp_gradient': False, 'sigma_weight': 'inverse', 'latent_mse_weight': 0.7},
    {'clamp_gradient': False, 'decode_crop': 48, 'decode_crops': 2, 'lpips_crop': 32}, {'clamp_gradient': False, 'dino_weight': 0.0},
], ids=['plain', 'weights', 'crops', 'lpips-only'])
@pytest.mark.parametrize('baked', [False, True])
def test_the_gradient_is_that_of_the_value(networks, settings, baked):
    torch.manual_seed(0)
    x, clean, null, y, way = (torch.randn(2, 4, 8, 6) for _ in range(5))
    loss = PictureLoss(table_of(networks, **settings), Model(), 'cpu')
    rest = rest_of(x, clean, null if baked else None, bake=0.5 if baked else 1.0)
    leaf = y.clone().requires_grad_()
    value, notes = run_loss(loss, leaf, rest)
    found = torch.autograd.grad(value, leaf)[0]
    assert set(notes) == {'lpips', 'latent_mse', 'x0_spread', *(['dino'] if settings.get('dino_weight') is None else []),
                          *(['lpips_crop'] if 'lpips_crop' in settings else [])}
    small = 1e-2
    there, back = (float(run_loss(loss, y + sign * small * way, rest)[0]) for sign in (1, -1))
    assert (there - back) / (2 * small) == pytest.approx(float((found * way).sum()), abs=0.03 * float(found.norm()))
    assert found.norm() > 0


def test_the_right_prediction_costs_nothing_and_going_down_leads_there(networks):
    torch.manual_seed(0)
    clean, noise = torch.randn(1, 4, 6, 6) * 0.5, torch.randn(1, 4, 6, 6)
    share = 0.8
    rest = rest_of((1 - share) * clean + share * noise, clean, share=share)
    loss = PictureLoss(table_of(networks), Model(), 'cpu')
    value, notes = run_loss(loss, noise - clean, rest)
    assert float(value) == pytest.approx(0, abs=1e-6)
    assert notes['x0_spread'] == pytest.approx([1.0], rel=1e-3) and notes['latent_mse'] == pytest.approx([0], abs=1e-6)
    y = torch.nn.Parameter(noise - clean + 0.5 * torch.randn(1, 4, 6, 6))
    optimizer, values = torch.optim.Adam([y], 0.02), []
    for _ in range(40):
        value = run_loss(loss, y, rest)[0]
        values.append(float(value.detach()))
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
    assert values[-1] < 0.3 * values[0]


def test_only_what_the_mask_shows_is_compared(networks):
    torch.manual_seed(0)
    x, clean, y = (torch.randn(1, 4, 8, 8) for _ in range(3))
    mask = torch.zeros(1, 64, 64)
    mask[..., :32] = 1
    loss = PictureLoss(table_of(networks), Model(), 'cpu')
    leaf = y.clone().requires_grad_()
    value = run_loss(loss, leaf, rest_of(x, clean, mask=mask))[0]
    found = torch.autograd.grad(value, leaf)[0]
    # A latent farther than the decoder looks.
    assert found[..., :4].abs().sum() > 0 and not found[..., 6:].any()
    other = y.clone()
    other[..., 6:] += 1
    assert float(run_loss(loss, other, rest_of(x, clean, mask=mask))[0]) == float(value)
    # Two pictures that are the same inside are the same.
    a, b, c, d = rest_of(x, clean)[3].tolist()[:4]
    right = c * clean + d * (x - a * clean) / b
    right[..., 6:] += 1
    assert float(run_loss(loss, right, rest_of(x, clean, mask=mask))[0]) < 1e-5 < float(run_loss(loss, right, rest_of(x, clean))[0])


@pytest.mark.parametrize('counts', [0.0, 1.5, 4.0])
def test_a_mask_says_how_much_a_sample_counts(networks, counts):
    """batch_fill_strategy = 'fill' puts it there."""
    torch.manual_seed(0)
    x, clean, y = (torch.randn(1, 4, 8, 8) for _ in range(3))
    half = torch.zeros(1, 64, 64)
    half[..., :32] = 1
    loss, seen = PictureLoss(table_of(networks, latent_mse_weight=0.5), Model(), 'cpu'), []
    for mask in (half, counts * half):
        leaf = y.clone().requires_grad_()
        value = run_loss(loss, leaf, rest_of(x, clean, mask=mask))[0]
        seen.append((float(value), torch.autograd.grad(value, leaf)[0]))
    assert seen[1][0] == pytest.approx(counts * seen[0][0], rel=1e-5) and seen[0][0] > 0
    torch.testing.assert_close(seen[1][1], counts * seen[0][1])


def test_the_distance_of_the_latents_ends_at_the_mask_too(networks):
    torch.manual_seed(0)
    x, clean, y, way = (torch.randn(1, 4, 8, 8) for _ in range(4))
    mask = torch.zeros(1, 64, 64)
    mask[..., :32] = 1
    loss = PictureLoss(table_of(networks, latent_mse_weight=3.0, clamp_gradient=False), Model(), 'cpu')
    leaf, rest = y.clone().requires_grad_(), rest_of(x, clean, mask=mask)
    found = torch.autograd.grad(run_loss(loss, leaf, rest)[0], leaf)[0]
    assert not found[..., 6:].any()
    there, back = (float(run_loss(loss, y + sign * 1e-2 * way, rest)[0]) for sign in (1, -1))
    assert (there - back) / 2e-2 == pytest.approx(float((found * way).sum()), abs=0.03 * float(found.norm()))
    # Beers' latents are tokens.
    sample = {'width': 128, 'height': 64}
    tokens = PictureLoss._latent_mask(torch.arange(2.).repeat_interleave(64).expand(1, 64, 128), torch.zeros(1, 32, 5), sample)
    assert tokens.flatten().tolist() == [0, 0, 0, 0, 1, 1, 1, 1] * 4


def test_nan_of_the_model_is_a_step_like_any_other(networks):
    x = torch.randn(1, 4, 4, 4)
    y = x.clone()
    y[0, 0, 0, 0] = float('nan')
    y.requires_grad_()
    value, _ = run_loss(PictureLoss(table_of(networks), Model(), 'cpu'), y, rest_of(x, x))
    assert value.isnan() and torch.autograd.grad(value, y)[0].isnan().all()


def test_a_decoder_that_adds_noise_adds_the_same_to_both(networks):
    model = Model()
    quiet = model.turbo_decode
    model.turbo_decode = lambda *args: (pixels := quiet(*args)) + 0.3 * torch.randn_like(pixels)
    clean, noise = torch.randn(1, 4, 6, 6) * 0.2, torch.randn(1, 4, 6, 6)
    loss, state = PictureLoss(table_of(networks), model, 'cpu'), torch.get_rng_state()
    value, _ = run_loss(loss, noise - clean, rest_of(0.4 * clean + 0.6 * noise, clean))
    assert float(value) == pytest.approx(0, abs=1e-5) and torch.equal(torch.get_rng_state(), state)


def test_a_piece_starts_at_whole_patches_of_the_decoder(networks):
    loss = PictureLoss(table_of(networks, decode_crop=32, decode_crops=40), Model(), 'cpu')
    pieces = loss._pieces(torch.zeros(1, 4, 11, 9), sample_for({}, (72, 88, 1)), torch.Generator().manual_seed(0))
    starts = {(region[-2].start, region[-1].start) for region, _ in pieces}
    # The last row of an odd height is seen as often as the others.
    assert {a for a, _ in starts} == {0, 2, 4, 6, 7} and {b for _, b in starts} == {0, 2, 4, 5}
    assert all(region[-2].stop - region[-2].start == region[-1].stop - region[-1].start == 4 for region, _ in pieces)


def test_the_weight_of_a_clean_state_has_an_end(networks):
    torch.manual_seed(0)
    x, clean, y = (torch.randn(1, 4, 8, 6) for _ in range(3))
    rest = rest_of(x, clean)
    rest[3] = torch.tensor([0.99, 0.01, *rest[3][2:4], 0.01, 1.0], dtype=torch.float64)
    plain, inverse = (float(run_loss(PictureLoss(table_of(networks, sigma_weight=weight), Model(), 'cpu'), y, rest)[0])
                      for weight in ('none', 'inverse'))
    assert inverse == pytest.approx(20 * plain, rel=1e-4)


def test_what_has_no_effect_on_a_model_is_told(networks, capsys):
    loss = PictureLoss(table_of(networks, decode_frames=5, decode_checkpoint=False), Model(), 'cpu')
    run_loss(loss, torch.randn(1, 4, 8, 6), rest_of(torch.randn(1, 4, 8, 6), torch.randn(1, 4, 8, 6)))
    assert 'decode_frames ignored' in capsys.readouterr().out

    class Without(Model):
        def turbo_vae(self, device):
            return None
    PictureLoss(table_of(networks, decode_checkpoint=False), Without(), 'cpu')
    assert 'decode_checkpoint ignored' in capsys.readouterr().out


def test_a_piece_of_a_video_is_decoded(networks):
    torch.manual_seed(0)
    x, clean, y = (torch.randn(1, 4, 5, 8, 6) for _ in range(3))
    model = Model()
    loss = PictureLoss(table_of(networks, decode_crop=32, decode_frames=2), model, 'cpu')
    leaf = y.requires_grad_()
    found = torch.autograd.grad(run_loss(loss, leaf, rest_of(x, clean, frames=17))[0], leaf)[0]
    assert model.sizes == [(32, 32)] * 2
    seen = found.abs().sum((0, 1)) > 0
    assert seen.any((1, 2)).sum() == 2 and seen.any((0, 2)).sum() <= 4 and seen.any((0, 1)).sum() <= 4


def test_a_pixel_out_of_range_finds_its_way_back():
    pixels = torch.tensor([-3.0, 0.2, 2.0], requires_grad=True)
    kept = straight_clamp(pixels)
    assert kept.tolist() == pytest.approx([-1, 0.2, 1])
    assert torch.autograd.grad(kept.sum(), pixels)[0].tolist() == [1, 1, 1]


def test_nan_of_the_vae_is_named(networks, capsys):
    model = Model()
    loss = PictureLoss(table_of(networks), model, 'cpu')
    x = torch.randn(1, 4, 4, 4)
    model.vae.mix.weight.data.fill_(float('nan'))
    with pytest.raises(FloatingPointError, match='vae_dtype'):
        run_loss(loss, x.clone().requires_grad_(), rest_of(x, x))
    # Where steps with NaN are left out it is one of those, and said.
    loss.skips_nan, y = True, x.clone().requires_grad_()
    value, _ = run_loss(loss, y, rest_of(x, x))
    assert value.isnan() and torch.autograd.grad(value, y)[0].isnan().all() and 'vae_dtype' in capsys.readouterr().out


def test_a_flat_picture_has_a_finite_gradient(networks):
    """Where every feature is 0, the slope of a square root is infinite."""
    perceptual = Perceptual(table_of(networks), 'cpu')
    # What VGG's mean and spread turn to 0.
    flat = torch.tensor([-.030, -.088, -.188]).view(1, 3, 1, 1).expand(1, 3, 32, 32).clone().requires_grad_()
    views = perceptual.views(32, 32, torch.Generator())
    parts, total = perceptual.compare(flat, perceptual.look(torch.rand(1, 3, 32, 32), views), views)
    assert set(parts) == {'lpips', 'dino'} and torch.isfinite(torch.autograd.grad(total, flat)[0]).all()


def test_sizes_and_crops():
    assert fitted(512, 512, 224) == (224, 224) and fitted(1024, 256, 224) == (448, 112)
    assert fitted(768, 1344, 518, 14) == (392, 686)
    for _ in range(20):
        top, left, height, width = crop_box(300, 100, 224, torch.Generator().manual_seed(_))
        assert (height, width, left) == (224, 100, 0) and 0 <= top <= 76


def test_a_table_without_one_network_loads_the_other_only(networks):
    table = table_of({**networks, 'dino_model': '/nowhere'}, dino_weight=0.0)
    assert Perceptual(table, 'cpu').dino is None
    with pytest.raises(RuntimeError, match='dino_model'):
        Perceptual({**table, 'dino_weight': 1.0, 'lpips_weight': 0.0}, 'cpu')


def test_the_networks_may_lie_in_the_home_directory(networks, monkeypatch):
    lpips, dino = Path(networks['lpips_model']), Path(networks['dino_model'])
    monkeypatch.setenv('HOME', str(dino.parent))
    both = Perceptual(table_of({'lpips_model': f'~/{lpips.name}', 'dino_model': f'~/{dino.name}'}), 'cpu')
    assert both.lpips is not None and both.dino is not None
    assert types.SimpleNamespace(**table).lpips_model == networks['lpips_model']
