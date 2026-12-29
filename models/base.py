import contextlib
import io
from pathlib import Path
import re
import tarfile
import threading
import json
import os
import sys
from collections import defaultdict
import types
import copy

# Import diffusion-pipe's own utils package before ComfyUI joins sys.path below. utils/ has no
# __init__.py (it's a namespace package), while submodules/ComfyUI/utils/ is a regular package
# (it has one) -- and a regular package always wins a namespace package for the same top-level
# name, regardless of which sys.path entry comes first. Importing it now caches 'utils' and
# 'utils.common' in sys.modules, so the 'from utils.common import ...' below is served from
# that cache instead of triggering a fresh path search once ComfyUI is on sys.path. Any entry
# point that imports a model module before importing anything under utils/ itself would
# otherwise hit 'ModuleNotFoundError: No module named utils.common'.
from utils.adapter_merge import adapter_file, parse_merge_adapters, repeated_adapters
from utils.broken_media import BrokenMedia, media_name
from utils.loop.convert import adapter_for_passes
from utils.loop.files import PLAN_FILE, adapter_is_of_the_original
from utils.loop.layers import LoopLinear, around_loops, names_in_file
from utils.common import warn_ignored, is_main_process, VIDEO_EXTENSIONS, round_to_nearest_multiple, round_down_to_multiple, AUTOCAST_DTYPE, empty_cuda_cache, TensorCache
from utils.table_source import is_table_file, open_media, open_member
from utils.text_encoding import MAX_TOKENS
from utils.vae_on_the_fly import cache_latents_setting

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

import peft
from utils.dora import DORA_SCALE, check_dora_matches_model, saved_key

import numpy as np
import torch

FLOAT8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
from utils import delta_rule, vae_dtype as vae_dtype_lib
# torchaudio is required, and not only for the one resample call further down. The vendored
# ComfyUI imports it at module scope in several places -- comfy.sd pulls in
# comfy.ldm.lightricks.vae.audio_vae, which does -- so the `import comfy.sd` below needs it
# too, and there is no configuration in which this module loads without it.
#
# It is absent from requirements.txt for the same reason torch and torchvision are: all three
# have to come from the same PyTorch index, chosen for the machine's CUDA version, so the
# README has the user install them together. Leaving one out is therefore a normal install
# slip. This import is kept ahead of the comfy imports, and guarded, so that slip produces a
# message naming the fix instead of a bare ModuleNotFoundError raised from inside a vendored
# file the user did not know was involved.
try:
    import torchaudio
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        'torchaudio is required by diffusion-pipe (for video audio) and by the vendored ComfyUI, '
        'and is not installed. Install it from the same PyTorch index as torch and torchvision -- '
        "'pip install torch torchvision torchaudio' -- so that all three versions match. "
        'See the Installing section of README.md.'
    ) from e
from torch import nn
import torch.nn.functional as F
import safetensors.torch
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms
import accelerate
from diffusers import FlowMatchEulerDiscreteScheduler
from tqdm import tqdm

from utils.common import select_local_gpu
select_local_gpu()
import comfy.utils
import comfy.sd
import comfy.sd1_clip
from comfy.sd1_clip import SD1Tokenizer
from comfy import model_management
from comfy.text_encoders.llama import rope_matrix
from comfy.text_encoders.minimax import token_tags_from_embeds_info
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids, smart_resize
from comfy_api.latest import InputImpl

# Avoids using comfy_kitchen RoPE implementations that don't have backward defined
model_management.in_training = True
# Increase this from the default. I OOM on text embedding caching on Minimax without this.
model_management.EXTRA_RESERVED_VRAM = 2000 * 1024 * 1024


def make_contiguous(*values):
    return tuple(x.contiguous() if torch.is_tensor(x) else x for x in values)


def last_real_rows(masks):
    """How many rows of each mask [..., L] reach its last kept one, read from the GPU all at once."""
    return torch.stack([((m != 0) * torch.arange(1, m.shape[-1] + 1, device=m.device)).amax() if m.numel()
                        else torch.zeros((), dtype=torch.long, device=m.device) for m in masks]).tolist()


def last_real(mask):
    return last_real_rows([mask])[0]


def longest_real(mask, extra=0):
    """How many tokens of a right padded batch an encoder has to run on: up to the longest caption's last real one
    (and `extra` more), rounded up to 8. With the mask, the tokens after it change no row before them. One read from
    the GPU when the mask is there."""
    length = mask.shape[-1]
    last = int(((mask != 0) * torch.arange(1, length + 1, device=mask.device)).max())
    return min(max(-(-(last + extra) // 8), 1) * 8, length)


def zero_rows_after(rows, length):
    """Encoded captions [B, n, ...] with zero rows up to the tokenizer's fixed `length`."""
    return F.pad(rows, (0, 0) * (rows.ndim - 2) + (0, length - rows.shape[1]))


def pad_text_rows(embeds, masks, least=1):
    """(embeddings [B, L, D], masks [B, L]) of captions of several lengths, padded with zeros to the longest real one.

    A caption cached in a batch (caching_batch_size > 1) is stored padded to the longest of that batch: what follows its
    last real token is cut off first, so a batch is no longer than its captions and one of equal lengths has no padding.
    A batch without any real token keeps `least` rows of what it has."""
    lengths = [max(rows, min(least, m.shape[0])) for rows, m in zip(last_real_rows(masks), masks)]
    longest = max(lengths)
    embeds = torch.stack([F.pad(e[:n], (0, 0, 0, longest - n)) for e, n in zip(embeds, lengths)])
    masks = torch.stack([F.pad(m[:n], (0, longest - n)) for m, n in zip(masks, lengths)])
    return embeds, masks


def tie_unused(out, *unused):
    """`out` (a tensor, or a list or tuple of them) with a zero-weight dependency on the floating tensors in
    `unused` that require grad, added to the first floating tensor of `out` that requires grad.

    DeepSpeed's pipeline engine asserts that every floating tensor a stage received got a gradient to send back
    (engine.py, _exec_send_grads), so a tuple entry that no layer of the stage reads (LTX-2's audio entries with audio
    off, the entries a layer drops from the tuple) would stop the first backward. The empty slice sums to an exact 0,
    so no value changes (a NaN or inf in `unused` stays out of the result) and the tensor gets a zero gradient."""
    if not torch.is_grad_enabled():
        return out

    def floating(t):
        return torch.is_tensor(t) and torch.is_floating_point(t)

    if torch.is_tensor(out):
        index, first = None, out
    else:
        found = [i for i, t in enumerate(out) if floating(t) and t.requires_grad]
        if not found:
            return out
        index, first = found[0], out[found[0]]
    if not (floating(first) and first.requires_grad):
        return out
    tied = first
    for t in unused:
        if floating(t) and t.requires_grad:
            flat = t if t.ndim else t.reshape(1)
            tied = tied + flat.narrow(0, 0, 0).sum().to(tied.dtype)
    if tied is first:
        return out
    if index is None:
        return tied
    result = list(out)
    result[index] = tied
    return type(out)(result) if isinstance(out, (list, tuple)) else result


def convert_to_rgb(pil_img):
    """RGB as the dataset reads every image: transparency composited onto white."""
    if pil_img.mode not in ['RGB', 'RGBA'] and 'transparency' in pil_img.info:
        pil_img = pil_img.convert('RGBA')

    # add white background for transparent images
    if pil_img.mode == 'RGBA':
        canvas = Image.new('RGBA', pil_img.size, (255, 255, 255))
        canvas.alpha_composite(pil_img)
        return canvas.convert('RGB')
    return pil_img.convert('RGB')


def convert_crop_and_resize(pil_img, width_and_height, centering=(0.5, 0.5)):
    return ImageOps.fit(convert_to_rgb(pil_img), width_and_height, centering=centering)


class PreprocessMediaFile:
    def __init__(self, config, support_video=False, support_audio=False, framerate=None, audio_sample_rate=None, round_height=16, round_width=16, round_frames=4):
        self.config = config
        self.video_clip_mode = config.get('video_clip_mode', 'single_beginning')
        print(f'using video_clip_mode={self.video_clip_mode}')
        self.pil_to_tensor = transforms.Compose([transforms.ToTensor()])
        self.support_video = support_video
        self.support_audio = support_audio
        if self.support_audio:
            self.support_video = True
        self.framerate = framerate
        print(f'using framerate={self.framerate}')
        self.audio_sample_rate = audio_sample_rate
        print(f'using audio_sample_rate={self.audio_sample_rate}')
        self.round_height = round_height
        self.round_width = round_width
        self.round_frames = round_frames
        if self.support_video:
            assert self.framerate
        if self.support_audio:
            assert self.audio_sample_rate
        self.tarfile_map = {}
        # Held while a member is read and while the tars are closed: threads share them (media_decode_threads).
        self.tar_lock = threading.Lock()

    def __del__(self):
        self.close_tars()

    def __getstate__(self):
        return {**self.__dict__, 'tarfile_map': {}, 'tar_lock': None}

    def __setstate__(self, state):
        self.__dict__.update(state, tar_lock=threading.Lock())

    def close_tars(self):
        """Close the tars, which are opened again when the next member is read."""
        with self.tar_lock:
            while self.tarfile_map:
                self.tarfile_map.popitem()[1].close()

    def read_tar_member(self, tar_filename, name):
        """A member of a tar as a file in memory, so that it can be decoded while another thread reads the next one."""
        with self.tar_lock:
            if tar_filename not in self.tarfile_map:
                self.tarfile_map[tar_filename] = tarfile.TarFile(tar_filename)
            return io.BytesIO(self.tarfile_map[tar_filename].extractfile(name).read())

    def align_frames(self, frames):
        return round_down_to_multiple(frames - 1, self.round_frames) + 1

    # Resamples video tensor to convert to self.framerate
    def convert_framerate(self, video: torch.Tensor, source_fps: float):
        num_frames = video.shape[0]
        max_frame_index = num_frames - 1
        new_num_frames = int(num_frames * self.framerate / source_fps)
        frames_to_sample = torch.linspace(0, max_frame_index, new_num_frames).to(torch.int32)
        return video[frames_to_sample]

    def convert_audio_sample_rate(self, audio: torch.Tensor, source_sample_rate: int):
        if source_sample_rate != self.audio_sample_rate:
            audio = torchaudio.functional.resample(audio, source_sample_rate, self.audio_sample_rate)
        return audio

    def extract_clips(self, video, audio, target_frames, video_clip_mode):
        # video is (channels, num_frames, height, width)
        frames = video.shape[1]
        if frames < target_frames:
            # Dataset code has long since required a 1-to-1 mapping (assert checked). So just fail here if this ever happens (I think maybe it can't happen anymore).
            raise ValueError(f'video with shape {video.shape} has less frames ({frames}) than the target_frames {target_frames}')

        if audio is not None:
            target_audio_samples = int(target_frames / self.framerate * self.audio_sample_rate)
            # TODO: can we handle this better? Probably caused by rounding, variable frame rate, framerate conversion, audio track that is a tiny bit too short in the underlying video, etc.
            if audio.shape[-1] < target_audio_samples:
                print(f'WARNING: audio length {audio.shape[-1]} is shorter than the required {target_audio_samples}. This can rarely happen. Padding with silence.')
                audio = F.pad(audio, (0, target_audio_samples - audio.shape[-1]))

        if video_clip_mode == 'single_beginning':
            if audio is not None:
                audio = audio[:, :, :target_audio_samples]
            return [(video[:, :target_frames, ...], audio)]
        elif video_clip_mode == 'single_middle':
            if audio is not None:
                audio_start = int((audio.shape[-1] - target_audio_samples) / 2)
                audio = audio[:, :, audio_start:audio_start+target_audio_samples]
            start = int((frames - target_frames) / 2)
            assert frames-start >= target_frames
            return [(video[:, start:start+target_frames, ...], audio)]
        # elif video_clip_mode == 'multiple_overlapping':
        #     # Extract multiple clips so we use the whole video for training.
        #     # The clips might overlap a little bit. We never cut anything off the end of the video.
        #     num_clips = ((frames - 1) // target_frames) + 1
        #     start_indices = torch.linspace(0, frames-target_frames, num_clips).int()
        #     return [video[:, i:i+target_frames, ...] for i in start_indices]
        else:
            raise NotImplementedError(f'video_clip_mode={video_clip_mode} is not recognized')

    def __call__(self, spec, mask_filepath, size_bucket=None, centering=(0.5, 0.5), as_uint8=False):
        """[(pixels in 0..1, audio, mask)] of an image or video. `centering` is the part the crop to the bucket's shape keeps,
        as ImageOps.fit takes it: the middle, or what [[directory]] random_crop drew for the sample. as_uint8: the pixels
        as the uint8 they are decoded to, 255 times the floats."""
        extension = Path(spec[1]).suffix
        is_video = (extension in VIDEO_EXTENSIONS)

        if spec[0] is None:
            # A control image or mask of a table is a cell reference (utils/table_source.py), opened from the table.
            filepath_or_file = open_media(str(spec[1]))
        elif is_table_file(spec[0]):
            filepath_or_file = open_member(spec)
        else:
            filepath_or_file = self.read_tar_member(spec[0], str(spec[1]))

        audio = None
        if is_video:
            assert self.support_video
            comfy_video = InputImpl.VideoFromFile(filepath_or_file)
            components = comfy_video.get_components()
            video = components.images  # [f, h, w, c]
            video = video.movedim(-1, 1)  # need [f, c, h, w]
            video = self.convert_framerate(video, float(components.frame_rate))
            num_frames, _, height, width = video.shape
            if self.support_audio and components.audio is not None:
                audio = components.audio['waveform']
                sample_rate = components.audio['sample_rate']
                audio = self.convert_audio_sample_rate(audio, sample_rate)
        else:
            num_frames = 1
            pil_img = Image.open(filepath_or_file)
            height, width = pil_img.height, pil_img.width
            video = [pil_img]

        if size_bucket is not None:
            size_bucket_width, size_bucket_height, size_bucket_frames = size_bucket
        else:
            size_bucket_width, size_bucket_height, size_bucket_frames = width, height, num_frames

        height_rounded = round_to_nearest_multiple(size_bucket_height, self.round_height)
        width_rounded = round_to_nearest_multiple(size_bucket_width, self.round_width)
        frames_rounded = self.align_frames(size_bucket_frames)
        if is_video and num_frames < frames_rounded:
            # The scan counted enough of them in the header. A download that broke off decodes without an error up to
            # where it ends.
            raise BrokenMedia(media_name(*spec), f'only {num_frames} frames can be decoded and the size bucket has '
                                                 f'{frames_rounded}')
        resize_wh = (width_rounded, height_rounded)

        if mask_filepath:
            mask_img = Image.open(open_media(mask_filepath)).convert('RGB')
            img_hw = (height, width)
            mask_hw = (mask_img.height, mask_img.width)
            if mask_hw != img_hw:
                raise ValueError(
                    f'Mask shape {mask_hw} was not the same as image shape {img_hw}.\n'
                    f'Image path: {spec[1]}\n'
                    f'Mask path: {mask_filepath}'
                )
            mask_img = ImageOps.fit(mask_img, resize_wh, centering=centering)
            mask = torchvision.transforms.functional.to_tensor(mask_img)[0].to(torch.float16)  # use first channel
        else:
            mask = None

        resized_video = torch.empty((num_frames, 3, height_rounded, width_rounded), dtype=torch.uint8 if as_uint8 else torch.float32)
        for i, frame in enumerate(video):
            if not isinstance(frame, Image.Image):
                frame = torchvision.transforms.functional.to_pil_image(frame)
            cropped_image = convert_crop_and_resize(frame, resize_wh, centering)
            if as_uint8:
                resized_video[i].numpy()[:] = np.asarray(cropped_image).transpose(2, 0, 1)
            else:
                resized_video[i] = self.pil_to_tensor(cropped_image)

        if hasattr(filepath_or_file, 'close'):
            filepath_or_file.close()

        if not self.support_video:
            return [(resized_video.squeeze(0), None, mask)]

        # (num_frames, channels, height, width) -> (channels, num_frames, height, width)
        resized_video = torch.permute(resized_video, (1, 0, 2, 3))
        if not is_video:
            return [(resized_video, None, mask)]
        else:
            items = self.extract_clips(resized_video, audio, frames_rounded, self.video_clip_mode)
            assert len(items) <= 1  # only support 0 or 1 extracted clip; dataset limitation
            return [(item[0], item[1], mask) for item in items]


# shared functionality between BasePipeline and ComfyPipeline
class CommonPipeline:
    # What prepare_inputs pads to the longest caption of the batch under a mask that hides the padding, by its place in
    # the features: ((embeddings, mask, *others with a row per token), the fewest rows to keep).
    padded_captions = ()

    framerate = None
    # The LoopPlan (utils/loop/plan.py) of a model whose blocks [loop] has made to run several times.
    loop_plan = None
    # The weight of the loss toward the data next to a [teacher] ([loop] data_weight).
    data_loss_weight = 1.0
    # Whether the model's own loss function applies it.
    weighs_data_loss = False
    # True for a model that encodes its captions itself during training (in its layers, when
    # cache_text_embeddings = false or always). Any other model with cache_text_embeddings =
    # false has each batch's captions encoded by utils/text_encoding.py with its text encoders.
    encodes_text_on_the_fly = False
    # How utils/text_encoding.py sizes the groups of captions it encodes together: the tokens every caption is padded to
    # at least, those of one reference image for a text encoder that sees them, and the most one forward gets.
    text_encoder_min_tokens = 0
    text_encoder_picture_tokens = 1400
    text_batch_tokens = MAX_TOKENS
    # True for a model that reads its media while training and has no VAE to cache (Iris).
    load_media_on_the_fly = False
    pixels_round_to_multiple = 16
    keep_in_high_precision = []
    spatial_compression = 8
    channels = 16
    is_video_vae = False
    # Substrings of module names OPLoRA must leave alone. OPLoRA protects a pretrained
    # weight's dominant singular directions, which is meaningless for a module that has no
    # pretrained weights to protect. Empty for every model that trains adapters purely on
    # pretrained layers.
    oplora_exclude_names = ()

    # Config keys naming the checkpoint this model's VAE is loaded from. They differ per model
    # -- vae_path, diffusers_path, ckpt_path, checkpoint_path -- and there is no rule that
    # derives them, because plenty of other keys also name a file without affecting what the
    # cache holds (transformer_path is the clear case: swapping the DiT changes nothing about
    # the latents). So each model declares its own, and an empty tuple means no identity is
    # recorded and every existing cache stays valid.
    vae_config_keys = ()

    def trim_micro_batch(self, features):
        """The features of one micro batch without the padding that only the others need: prepare_inputs pads the captions
        of all micro batches of a step (gradient_accumulation_steps) to one length."""
        features = list(features)
        for (embeds, mask, *others), least in self.padded_captions:
            rows = max(last_real(features[mask]), min(least, features[mask].shape[1]))
            if rows < features[mask].shape[1]:
                for place in (embeds, mask, *others):
                    features[place] = features[place][:, :rows].contiguous()
        return tuple(features)

    def vae_cache_key(self):
        """Identity of the VAE, recorded in the latent cache's manifest.

        Latents are fingerprinted over the images and the bucketing, never over the VAE, so
        without this a run pointed at a different VAE silently reuses latents that belong to
        the old one. Recorded rather than fingerprinted, so adding it invalidates nothing.
        """
        suffix = self.vae_dtypes.cache_key(self.vae_float32_is_default)
        if not self.vae_config_keys:
            return suffix
        parts = [str(self.model_config.get(key, '')) for key in self.vae_config_keys]
        parts.append(str(self.model_config.get('dtype', '')))
        return '|'.join(parts) + suffix

    # vae_dtype / latent_cache_dtype in [model] (see utils/vae_dtype.py). A model whose VAE caches
    # in float32 whatever the settings were before them sets this, so that float32 adds nothing
    # to its caches' identity and the caches made before the keys stay valid.
    vae_float32_is_default = False
    # What the model's VAE encodes by default when vae_dtype is left out (a name), None for the
    # model's own dtype.
    default_vae_dtype = None
    # The entries of call_vae_fn's result that the VAE produced (the rest are not rounded).
    vae_latent_keys = ('latents',)
    # How many control / reference images a sample may have (control_path, control_path_2, ... in a [[directory]]):
    # 0 for a model without them, which the dataset then refuses at start-up. A model that raises it also belongs in
    # MODELS_WITH_CONTROL_IMAGES (utils/dataset.py), the list the message names.
    max_control_images = 0
    # Why the model cannot take vae_dtype / latent_cache_dtype (it has no latents to cache).
    vae_dtype_refusal = None

    @property
    def vae_dtypes(self):
        if '_vae_dtypes' not in self.__dict__:
            if self.vae_dtype_refusal:
                vae_dtype_lib.ignore(self.model_config, type(self).__name__, self.vae_dtype_refusal)
            self.__dict__['_vae_dtypes'] = vae_dtype_lib.LatentDtypes(self.model_config, self.default_vae_dtype)
        return self.__dict__['_vae_dtypes']

    @property
    def comfy_vae_pixel_dtype(self):
        """The dtype the pixels reach a ComfyUI VAE in. With vae_dtype set they stay float32:
        ComfyUI maps them to -1..1 before casting to the VAE's dtype, so a float32 VAE rounds
        nothing, as in the reference pipelines."""
        return torch.float32 if self.vae_dtypes.encode is not None else self.dtype

    def vae_identity_required(self):
        """Whether a latent cache that records no VAE may not be reused. Only when the config sets
        one of the dtypes: nothing else changes the caches of a config that does not."""
        return any(key in self.model_config for key in vae_dtype_lib.KEYS)

    def load_vae(self, dtype):
        """The VAE as get_call_vae_fn takes it, loaded from its weights in dtype (None: the model's
        own). Called again for a wider dtype when an image's latents overflow."""
        raise NotImplementedError(f'{type(self).__name__} cannot load its VAE in another dtype')

    def get_cached_vae_fn(self, vae):
        """get_call_vae_fn for the latent cache, with vae_dtype and latent_cache_dtype applied."""
        fn = self.get_call_vae_fn(vae)
        if not self.vae_dtypes.active:
            return fn
        return vae_dtype_lib.wrap_call_vae_fn(fn, self.vae_dtypes, self.vae_latent_keys, self.fallback_call_vae_fn)

    def get_loader_vae_fn(self, vae):
        """get_call_vae_fn for [model] cache_latents = false: the VAE runs on each batch in the dtype vae_dtype
        names (the model's own without it), and the latents come out as it makes them. There is no cache to
        round them for, so latent_cache_dtype is ignored."""
        fn = self.get_call_vae_fn(vae)
        dtypes = self.vae_dtypes
        # Previews encode their reference images with this too, in runs whose latents are cached.
        if (dtypes.cache is not None or dtypes.int8) and not cache_latents_setting(self.model_config):
            warn_ignored('latent_cache_dtype in [model] is ignored: cache_latents = false stores no latents, so there '
                         'is nothing to round. vae_dtype still sets the dtype the VAE runs in.')
        if dtypes.encode is None:
            return fn
        return vae_dtype_lib.wrap_call_vae_fn(fn, dtypes, self.vae_latent_keys, self.fallback_call_vae_fn, store_latents=False)

    def fallback_call_vae_fn(self, dtype):
        fns = self.__dict__.setdefault('_fallback_vae_fns', {})
        if dtype not in fns:
            # Kept once loaded, as one overflow is seldom the last.
            vae = self.load_vae(dtype)
            if isinstance(vae, nn.Module):
                vae.to('cuda')
            fns[dtype] = self.get_call_vae_fn(vae)
        return fns[dtype]

    def text_encoder_cache_key(self, i):
        """Identity of text encoder `i`, recorded in that encoder's cache manifest.

        Default is empty, which records nothing: a model that has not declared what identifies
        its text encoder keeps exactly the behaviour it had. cosmos_predict2 overrides this.
        """
        return ''

    def text_encoder_identity(self, i):
        """Identity of text encoder `i` for the manifest, when it differs from the fingerprint.

        The two answer different questions. The fingerprint decides whether to rebuild, so
        adding to it moves the cache path of every existing install. The manifest only records
        whose contents these are, and a cache with no manifest is treated as compatible -- so a
        model can declare an identity here that it deliberately keeps out of its fingerprint.
        Defaults to the fingerprint key, which is the right answer whenever they agree.
        """
        return self.text_encoder_cache_key(i)

    def text_encoder_requires_identity(self, i):
        """Whether a text cache that records no identity holds something other than what this
        run encodes. A model that changed how it encodes says so here: its old caches are then
        rebuilt even with keep_text_embedding_cache, which otherwise keeps a cache whose
        fingerprint moved whenever the cache claims nothing about who built it.
        """
        return False

    def __init__(self, *args, **kwargs):
        # sampling only
        self.sample_steps = 20
        self.sample_shift = 3
        self.scheduler = FlowMatchEulerDiscreteScheduler(shift=self.sample_shift)
        sigmas = torch.linspace(1.0, 1 / self.sample_steps, self.sample_steps)
        self.scheduler.set_timesteps(sigmas=sigmas, device='cuda')

    @torch.no_grad()
    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def prepare_sample_test(self, prompt, negative_prompt='', cfg=1):
        inputs = {}
        inputs_uncond = {}
        for te in self.get_text_encoders():
            if isinstance(te, nn.Module):
                te = te.to('cuda')
            else:
                te.load_model_if_needed()
            call_text_encoder_fn = self.get_call_text_encoder_fn(te)
            inputs.update(call_text_encoder_fn([prompt], is_video=[False]))
            if cfg > 1:
                inputs_uncond.update(call_text_encoder_fn([negative_prompt], is_video=[False]))
            if isinstance(te, nn.Module):
                te = te.to('cpu')
            else:
                model_management.unload_all_models()
        if not hasattr(self, 'get_conds'):
            # Only a couple of models implement it, and without it this line raises a bare
            # AttributeError partway through setup -- after the text encoders have already been
            # loaded and run. Say which flag is unsupported instead.
            raise RuntimeError(
                f'--test_sample is not supported for {type(self).__name__}: it needs a '
                'get_conds() implementation, which this model does not provide. Sample with '
                'the model in ComfyUI or another inference tool instead.'
            )
        self.conds = tuple(tensor.cuda() for tensor in self.get_conds(inputs))
        if cfg > 1:
            self.unconds = tuple(tensor.cuda() for tensor in self.get_conds(inputs_uncond))
        self.sample_cfg = cfg

    def get_call_vae_fn(self, vae):
        def fn(images):
            images = images.to('cuda', self.comfy_vae_pixel_dtype)
            latents = self.vae_encode(images, vae)
            return {'latents': latents}
        return fn

    def fp8_target_model(self):
        """The network whose transformer blocks [fp8_training] converts (utils/fp8_training.py)."""
        for name in ('diffusion_model', 'transformer', 'unet'):
            module = getattr(self, name, None)
            if isinstance(module, nn.Module):
                return module
        raise ValueError(f'[fp8_training] found no diffusion model on {type(self).__name__}')

    def get_target_modules(self, target_model):
        target_modules = set()
        for name, module in target_model.named_modules():
            if module.__class__.__name__ not in self.adapter_target_modules:
                continue
            for full_submodule_name, submodule in module.named_modules(prefix=name):
                if isinstance(submodule, nn.Linear):
                    target_modules.add(full_submodule_name)
        return list(target_modules)

    def configure_adapter(self, target_model, adapter_config):
        target_modules = self.get_target_modules(target_model)
        exclude_modules = adapter_config.get('exclude_modules', None)
        # A looped model ([loop] path) names its modules otherwise than its files do.
        in_file = names_in_file(target_model)
        if in_file is not None and exclude_modules:
            def excluded(name):     # as PEFT decides it
                if isinstance(exclude_modules, str):
                    return re.fullmatch(exclude_modules, name) is not None
                return any(name == e or name.endswith(f'.{e}') for e in exclude_modules)
            target_modules = [name for name in target_modules if not excluded(in_file(name))]

        adapter_type = adapter_config['type']
        dora_on_passes = in_file is not None and adapter_type == 'lora' and adapter_config.get('use_dora', False)
        if dora_on_passes:
            target_modules = around_loops(target_model, target_modules)
        if adapter_type == 'lora':
            peft_config = peft.LoraConfig(
                r=adapter_config['rank'],
                lora_alpha=adapter_config['alpha'],
                lora_dropout=adapter_config['dropout'],
                use_dora=adapter_config.get('use_dora', False),
                bias='none',
                target_modules=target_modules,
                exclude_modules=None if in_file else exclude_modules,
            )
        elif adapter_type == 'lokr':
            peft_config = peft.LoKrConfig(
                r=adapter_config['rank'],
                decompose_factor=adapter_config['decompose_factor'],
                alpha=adapter_config['alpha'],
                rank_dropout=adapter_config['rank_dropout'],
                target_modules=target_modules,
                exclude_modules=None if in_file else exclude_modules,
            )
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')
        self.peft_config = peft_config
        if dora_on_passes:
            peft_config._register_custom_module({LoopLinear: peft.tuners.lora.Linear})
        self.lora_model = peft.get_peft_model(target_model, peft_config)
        if is_main_process():
            self.lora_model.print_trainable_parameters()
        if in_file is not None:
            # What adapter_config.json says.
            peft_config.target_modules = {in_file(name) for name in target_modules}
            peft_config.exclude_modules = exclude_modules
        for name, p in target_model.named_parameters():
            p.original_name = name if in_file is None else in_file(name)
            if p.requires_grad:
                p.data = p.data.to(adapter_config['dtype'])

        # Better init for LoKr, avoids very small starting gradients that takes a long time to recover from.
        # TODO: decide if we want to do this
        # for name, p in self.lora_model.named_parameters():
        #     if 'lokr_w1.' in name:
        #         nn.init.ones_(p)
        #     elif 'lokr_w2.' in name:
        #         nn.init.zeros_(p)

    def load_adapter_weights_into(self, target_model, adapter_path, rename_key=None):
        """Load a saved adapter into target_model, inverting exactly what the saver wrote.

        utils/saver.py stores each trainable parameter under its own name with PEFT's adapter
        segment ('.default') and '.modules_to_save' removed, so the way back is to build the
        same mapping from the model's parameters rather than to guess where the segment sat.

        The rule this replaces -- insert '.default' before a trailing '.weight' -- only ever
        described LoRA. LoKr keeps its factors in ParameterDicts, so its parameters are named
        '...lokr_w1.default' with no '.weight' anywhere, and every LoKr adapter raised here
        instead of loading. Both subclasses had their own copy of the rule, which is why one
        defect existed twice.

        rename_key runs before the prefix strip, for a model whose ComfyUI names differ beyond
        the shared prefix. It only ever rewrites module path fragments, never the adapter
        suffix, so it composes with the lookup rather than competing with it.
        """
        if is_main_process():
            print(f'Loading adapter weights from path {adapter_path}')
        safetensors_files = list(Path(adapter_path).glob('*.safetensors'))
        if len(safetensors_files) == 0:
            raise RuntimeError(f'No safetensors file found in {adapter_path}')
        if len(safetensors_files) > 1:
            raise RuntimeError(f'Multiple safetensors files found in {adapter_path}')
        adapter_state_dict = safetensors.torch.load_file(safetensors_files[0])
        self.load_adapter_state_dict_into(target_model, adapter_state_dict, safetensors_files[0], rename_key=rename_key)

    def load_adapter_state_dict_into(self, target_model, adapter_state_dict, source, rename_key=None):
        """load_adapter_weights_into for an adapter state dict already read from the file `source`."""
        check_dora_matches_model(target_model, adapter_state_dict, source)
        of_the_original = adapter_is_of_the_original(getattr(self, 'loop_plan', None), source)
        by_saved_key = {}
        shapes = {}
        in_file = names_in_file(target_model) or str
        for name, p in target_model.named_parameters():
            by_saved_key[saved_key(in_file(name).replace('.default', '').replace('.modules_to_save', ''))] = name
            shapes[name] = p.shape
        modified_state_dict, named = {}, {}
        for k, v in adapter_state_dict.items():
            if rename_key is not None:
                k = rename_key(k)
            # Replace Diffusers or ComfyUI prefix
            k = re.sub(r'^(transformer|diffusion_model)\.', '', k)
            named[k] = v
        if of_the_original:
            if is_main_process():
                print(f'[loop] {source} has no {PLAN_FILE} beside it: taken for an adapter of the original model. Every pass gets the part of '
                      'the block it stands for.')
            named = adapter_for_passes(self, target_model, by_saved_key, named)
        for k, v in named.items():
            if k not in by_saved_key:
                raise RuntimeError(f'modified_state_dict key {k} is not in the model parameters')
            name = by_saved_key[k]
            modified_state_dict[name] = v.reshape(shapes[name]) if k.endswith(DORA_SCALE) else v
        target_model.load_state_dict(modified_state_dict, strict=False)

    @torch.no_grad()
    def sample(self, w=512, h=512):
        x = torch.randn((1, self.channels, h//self.spatial_compression, w//self.spatial_compression), device='cuda')
        if self.is_video_vae:
            x = x.unsqueeze(2)
        timesteps = self.scheduler.timesteps
        for i, step in enumerate(tqdm(timesteps, desc='Sampling')):
            t = step / 1000
            t = t.float().view(1)
            inputs = (x, t, *self.conds)
            v = self.pipeline_model(inputs).float()
            if self.sample_cfg > 1:
                inputs_uncond = (x, t, *self.unconds)
                v_uncond = self.pipeline_model(inputs_uncond).float()
                v = v_uncond + self.sample_cfg*(v - v_uncond)
            x = self.scheduler.step(v, step, x, return_dict=False)[0]
        vae = self.get_vae()
        if isinstance(vae, nn.Module):
            vae = vae.to('cuda')
        else:
            vae.load_model_if_needed()
        img = self.vae_decode(x)
        if isinstance(vae, nn.Module):
            vae = vae.to('cpu')
        else:
            model_management.unload_all_models()
        if img.ndim == 5:
            # in case of video VAE
            img = img.squeeze(1)
        return img

    def free_vae_and_te(self, keep_vae=False):
        pass

    def fp8_text_encoders(self):
        """[(label, encoder)] for [fp8_training] text_encoder = true: the text encoders this run holds in
        the training process (the module, or the lazy wrapper around a ComfyUI one) because a pipeline
        layer runs them each step. Not the ones TextEncodingOnTheFly loads, which it hands over itself."""
        return []

    def fp8_teacher_unsupported(self):
        """The reason [fp8_training] teacher = true cannot apply to this model's teacher, or None."""
        return None

    def fp8_own_teacher(self):
        """Whether the model runs a [teacher] of its own, outside utils/model_teacher's generic one (MOSS-Image's
        TeacherForward): [fp8_training] teacher = true applies to it where the model converts it itself."""
        return False

    # What utils/preview.py needs to know of a model to sample from it during training. preview_defaults: the settings
    # of a sample that names none (steps, cfg, shift of a flow schedule, guidance). preview_unused: the settings that do
    # nothing for this model.
    preview_defaults = {}
    preview_unused = ('guidance',)
    # The [model] key prepare_inputs reads the embedded guidance from.
    preview_guidance_key = 'guidance'
    encoding_previews = False

    def preview_settings(self, edits):
        """The defaults of a sample's settings; `edits`: it has reference images."""
        return {'frames': 1, 'steps': 30, 'cfg': 4.0, 'shift': 3.0, 'negative_prompt': '', **self.preview_defaults}

    def preview_trained_levels(self):
        """The lowest and the highest noise level the run trains."""
        return self.model_config.get('min_t', 0), self.model_config.get('max_t', 1)

    def preview_check(self, sample):
        """Raise ValueError for a sample this model cannot make, or utils.preview.Unsupported when it can make none."""

    def preview_starts_from_references(self):
        """Whether reference images are frames of the video, for a model that takes no control images."""
        return False

    def preview_start_image(self, pixels, sample, preprocess):
        """(the pixels the latents' shape and an image-to-video model's conditioning come from, the reference images the
        model takes as control images)."""
        return pixels, sample.reference_images

    def preview_text_encoders(self, references):
        """The text encoders that encode the prompts at start-up; the others run inside the layers."""
        return self.get_text_encoders()

    def preview_noise_levels(self):
        """Context in which prepare_inputs(batch, timestep_quantile=q) gives the noise level q itself."""
        return contextlib.nullcontext()

    def preview_sigmas(self, sample):
        """The noise levels of the steps, from pure noise down, without the final 0."""
        from utils.preview import flow_sigmas
        return flow_sigmas(sample['steps'], sample['shift'])

    def preview_quantile(self, sigma):
        """The timestep_quantile at which prepare_inputs gives this noise level."""
        return sigma

    def preview_latents(self, state):
        """The batch's `latents` for a sampler state. They differ where prepare_inputs maps them before it adds noise."""
        return state

    def preview_noisy_input(self, features):
        """The noisy latents among prepare_inputs' features."""
        return features[0]

    def preview_guidance(self, predict, step, steps, sample):
        """The guided prediction of a step. predict(branch, conditioning) runs the layers on the sample's 'cond' or
        'uncond' batch inside preview_branch(branch, step)."""
        prediction = predict('cond')
        if sample['cfg'] == 1:
            return prediction
        unconditional = predict('uncond', 'uncond')
        return unconditional + sample['cfg'] * (prediction - unconditional)

    def preview_branch(self, branch, step):
        """Context around every forward, on every pipeline stage."""
        return contextlib.nullcontext()

    def rl_denoiser(self, batches):
        """What gives [rl] this model's noise levels, inputs and targets for the rows of {'cond': batch, 'uncond': batch}:
        utils.preview.Denoiser, or something with its methods."""
        from utils.preview import Denoiser
        return Denoiser(self, batches)

    def rl_branch(self, branch, step, fresh):
        """Context around every forward without gradients of an [rl] run, on every pipeline stage. `fresh`: its images are not
        those of the forward before, so nothing a model keeps between the steps of a sample applies."""
        return self.preview_branch(branch, step)

    def rl_check(self, sample):
        """Raise ValueError for a setting that would stop the first rollout."""

    def rl_row(self, batch):
        """A row of the dataset without what images made from its caption cannot know."""
        return batch

    def rl_trained_levels(self):
        """The lowest and the highest noise level an [rl] run trains."""
        return 0, 1

    def rl_decode(self, states, vae, sample):
        """preview_decode for a clean state of rl_denoiser."""
        return self.preview_decode(states, vae)

    def turbo_check(self, table):
        """Warn about settings of [turbo] this model cannot follow, or raise ValueError."""

    def turbo_teacher_branch(self, branch, step, fresh):
        """rl_branch for the layers make_teacher_layers() gave last."""
        return self.teacher_copy.rl_branch(branch, step, fresh)

    def turbo_vae(self, device):
        """The VAE of a run that decodes with a gradient ([turbo] method = 'pfm'), frozen and on this GPU; None for a model that
        works on pixels. In vae_dtype, or float32."""
        return self.load_vae(self.turbo_vae_dtype).requires_grad_(False).eval().to(device)

    @property
    def turbo_vae_dtype(self):
        dtype = self.vae_dtypes.encode or torch.float32
        # The gradient of a decoder in float16 rounds to 0.
        return torch.bfloat16 if dtype == torch.float16 else dtype

    def turbo_vae_module(self, vae):
        """The network in what turbo_vae() gave."""
        return vae

    def turbo_decode(self, states, vae, sample):
        """rl_decode with a gradient, which has to reach pixels outside 0..1 too: they are not clamped."""
        return self.rl_decode(states, vae, sample)

    # [turbo] policy = 'gmflow' replaces the output layer (utils/turbo/mixture.py): its path in the denoiser, and that of the
    # Linear whose input conditions the norm before it, or None where there is none. None: the model cannot take it.
    turbo_head = None
    # The same two in ComfyUI's class of the model, where they differ.
    turbo_head_comfy = None
    # How many pixels of the latents one token of the output layer holds.
    turbo_head_pixels = 4
    # Its channels go through all of one pixel before the next (p, p, C), not the other way round (C, p, p).
    turbo_head_pixels_first = False
    # Flux.2's VAE packs 2 x 2 smaller pixels into the channels of each.
    turbo_head_unfold = 1

    def turbo_shift(self, sample):
        """The shift a few-step ("turbo") model is sampled with when [turbo] names none: for most models what ComfyUI samples them
        with, so that the LoRA needs no node for it there."""
        return self.preview_settings(bool(sample.reference_images))['shift']

    def turbo_comfyui_shift(self, sample):
        """The shift with which ComfyUI's 'simple' scheduler makes the noise levels of this model as it loads it, None if none
        does."""
        return self.turbo_shift(sample)

    # Whether the noise levels ComfyUI takes for it are shares of noise. Of the other models they are the noise beside a whole
    # picture.
    turbo_comfyui_share = True

    # ComfyUI's node for a model whose noise levels go by the picture's size. They are shares of noise.
    turbo_comfyui_scheduler = None

    @property
    def turbo_comfyui_nodes(self):
        """What else a few-step model needs in ComfyUI to run as it was trained: sentences, each after a space."""
        return ''

    def turbo_how(self, recipe):
        """How a few-step model of a kind ComfyUI does not have is sampled, or None."""
        return None

    def turbo_saved(self, folder, recipe):
        """Add what the model's own sampler reads to the folder of a saved few-step model."""

    def turbo_sigmas(self, sample):
        """The noise levels of the few steps, from pure noise down, without the final 0, as preview_quantile() takes them.
        ComfyUI's 'simple' scheduler: many models' own schedules end near 0, a step without use when there are four."""
        from utils.preview import flow_sigmas
        shift = sample.settings.get('shift')
        if shift is None:
            # A model with a schedule instead of a shift.
            return self.preview_sigmas(sample)
        if sample.settings.get('mixture'):
            from tools.comfyui_turbo_gmflow.gmflow import grid
            from utils.turbo.schedule import shifted
            return [shifted(p, shift) for p in grid(sample['steps'], sample['final_step_scale'])]
        return flow_sigmas(sample['steps'], shift)

    def preview_probe(self, sample):
        """Find out at start-up whether this model can be sampled from (utils.preview.Unsupported if not)."""
        from utils.preview import Denoiser, step_quantiles
        denoiser = Denoiser(self, sample.batches)
        first = step_quantiles(self, sample, denoiser)[0]
        denoiser.features(denoiser.like, first, 'cond')
        denoiser.unpack(denoiser.like.new_zeros(denoiser._prepare(denoiser.like, 0.0, 0.0, 0.5)[1][0].shape))

    def preview_sample(self, sample, run):
        """The clean latents of a sample. run(features, branch, step) is one forward of the layers."""
        from utils.preview import denoise
        if sample.settings.get('mixture'):
            from utils.turbo.mixture import sample_mixture
            return sample_mixture(self, sample, run)
        return denoise(self, sample, run)

    def preview_decode(self, latents, vae):
        """Pixels in 0..1, [1, H, W, 3] or [1, F, H, W, 3], of one sample's latents; vae is what get_vae gives."""
        raise NotImplementedError(f'{self.name} has no decoder for previews')

    def free_unused_text_encoder(self, engine):
        """Called once the pipeline engine exists. A model whose first layer encodes the captions (it has no
        cached text embeddings) frees the text encoder's weights on the stages that never run it."""
        pass

    def first_stage_extra_bytes(self):
        """Bytes of text encoder the first stage's GPU holds while training that no layer carries as parameters
        and the data loader does not run (partition_method = 'memory' adds them to the first layer): a model that
        holds its encoder in a layer in a list overrides this. Read on every rank, which then share the largest."""
        return 0

    def text_encoder_file_bytes(self):
        """The size of the text encoder files, for a loader-run encoder that is not loaded yet. 0 when unknown."""
        return 0

    # [teacher] (utils/model_teacher.py). The pipeline attributes that hold the denoiser to_layers() wraps: a
    # teacher built from the model as loaded deep-copies them, so its layers share nothing the student trains.
    teacher_denoiser_attrs = ()

    # How many of the label's targets, from the first, the teacher's output stands in for; None: all of them. The others (the weights of
    # Beers' patches) are the same toward the data and toward the teacher.
    teacher_label_targets = None

    def get_teacher_loss_fn(self):
        """The distance of an output from the teacher's: the model's loss without the parts the teacher gives no target for."""
        return self.get_loss_fn()

    def teacher_unsupported(self):
        """Why [teacher] cannot run with this configuration of the model, or None."""
        return None

    def batches_without_teacher(self):
        """A test for the batches the model's own teacher leaves out, by what a layer hands on; None when it leaves out none."""
        return None

    def own_teacher_layers(self, layers):
        """The teacher's layers in a chain that runs its teacher itself (MOSS-Image with one stage); [] on any other model."""
        return []

    def teacher_targets_of(self, output):
        """The tensors of a layer chain's output that stand in for the label's targets, in the label's order.
        A model whose last layer returns more than the prediction says which part is."""
        if torch.is_tensor(output):
            return (output,)
        raise NotImplementedError(f'{self.name}: its layers return {type(output).__name__}, so teacher_targets_of '
                                  'has to say which of the tensors stand in for the targets')

    def load_teacher_denoiser(self, path):
        """On a copy of the pipeline (see make_teacher_layers): load the denoiser from `path` instead."""
        raise NotImplementedError(f'[teacher] path is not available for {self.name} yet: its checkpoint is read by '
                                  'the pipeline\'s constructor, which a teacher cannot reuse. Remove path to '
                                  'distill toward the starting model.')

    # `merge_adapters` of [model] and [teacher]. A pipeline whose load_diffusion_model reads `merge_adapters` and
    # merges the adapters as it loads (ComfyUI's patcher, Iris, Beers) sets this: a teacher with adapters is then
    # loaded again with the list. Every other pipeline merges after the load (merge_adapters_after_load), and a
    # teacher's adapters are merged into its copy of the denoiser.
    merges_adapters_on_load = False
    # True for a pipeline whose load_and_fuse_adapter reads an adapter file itself (Flux, SDXL): a file path stays a file.
    merge_adapter_is_a_file = False
    # The adapters a teacher's own load_diffusion_model merges (set on the teacher's copy of the pipeline).
    teacher_adapters = ()

    def teacher_own_path(self):
        """The weights the student itself was loaded from, which a teacher with adapters and no `path` loads again."""
        raise NotImplementedError(f'{self.name}: the weights of the starting model cannot be read again')

    def merge_adapters_after_load(self):
        """[model] merge_adapters for a pipeline whose load_diffusion_model does not read it: merged into the
        denoiser right after it is loaded, before the adapter or fp8 training touch it."""
        adapters = parse_merge_adapters(self.model_config.get('merge_adapters'))
        if adapters and not self.merges_adapters_on_load:
            self.fuse_adapters_into_denoiser(adapters)

    def fuse_adapters_into_denoiser(self, adapters):
        """Merge the adapters into the denoiser this pipeline holds (a teacher's copy, or the student after its load).
        A float8 weight cannot take the small change an adapter makes, so it is merged at 32 bit and rounded back to
        float8 (what loading a checkpoint merged beforehand and cast to float8 gives). Other 8-bit weights
        (quantized: int8, 4-bit packed) cannot be merged into."""
        modules = [getattr(self, attr) for attr in self.teacher_denoiser_attrs]
        for module in modules:
            for name, p in (module.named_parameters() if hasattr(module, 'named_parameters') else ()):
                if p.dtype.itemsize == 1 and p.dtype not in FLOAT8_DTYPES:
                    raise NotImplementedError(
                        f'merge_adapters cannot merge into a quantized weight ({name} is {p.dtype}): merge the adapters '
                        'into the checkpoint beforehand, or load it in 16 or 32 bit.')
        with self.float8_weights_as_float32(modules) if self.merge_adapter_is_a_file else contextlib.nullcontext():
            for adapter in adapters:
                if is_main_process():
                    print(f'Merging adapter {adapter}')
                path = Path(adapter.path)
                if path.is_file() and not self.merge_adapter_is_a_file:
                    path = path.parent
                self.load_and_fuse_adapter(str(path), adapter.weight)

    @staticmethod
    @contextlib.contextmanager
    def float8_weights_as_float32(modules):
        """For a merge that works on the whole denoiser at once (a diffusers fuse_lora): its float8 weights are held at
        32 bit while it runs and rounded back to float8 after."""
        held = []
        for module in modules:
            for p in (module.parameters() if hasattr(module, 'parameters') else ()):
                if p.dtype in FLOAT8_DTYPES:
                    held.append((p, p.dtype))
                    p.data = p.data.to(torch.float32)
        try:
            yield
        finally:
            for p, dtype in held:
                p.data = p.data.to(dtype)

    def teacher_source(self, path, adapters):
        """Where a teacher's denoiser comes from and what is merged into it: (path, adapters_to_merge_on_load,
        adapters_to_merge_into_the_copy). `path` None is the model as loaded, which already holds the adapters of
        [model] merge_adapters; an adapter [teacher] names that [model] merges too is merged a second time (a warning)."""
        adapters = list(adapters)
        if not adapters:
            return path, [], []
        if path is None:
            student = parse_merge_adapters(self.model_config.get('merge_adapters'))
            for repeated in repeated_adapters(student, adapters):
                warn_ignored(f'[teacher] merge_adapters: {repeated.path} has the same weights (SHA-256) as an adapter '
                             'of [model] merge_adapters, which the teacher already holds (it is the starting model), '
                             'so it is merged into the teacher twice.')
            if self.merges_adapters_on_load:
                return self.teacher_own_path(), student + adapters, []
            return None, [], adapters
        if self.merges_adapters_on_load:
            return path, adapters, []
        return path, [], adapters

    def teacher_copy_of(self, attr):
        """The teacher's copy of the denoiser attribute `attr` (a deep copy; a model overrides it to leave out what
        the teacher can share with the student)."""
        return copy.deepcopy(getattr(self, attr))

    def make_teacher_layers(self, path=None, merge_adapters=()):
        """The layers of a frozen teacher: the model's to_layers() over a copy of the denoiser as loaded, or over
        the denoiser read from `path`, with the adapters of [teacher] merge_adapters merged in. Built on a shallow
        copy of the pipeline, so what to_layers() and the loader assign (final_layer_module, a reloaded
        diffusion_model) never reaches the student's pipeline."""
        # Not copy.copy: several pipelines forward unknown attributes to diffusers_pipeline in __getattr__, which
        # copy's lookup of __setstate__ on the blank copy turns into endless recursion.
        teacher = object.__new__(type(self))
        teacher.__dict__.update(self.__dict__)
        path, on_load, into_copy = self.teacher_source(path, parse_merge_adapters(merge_adapters, '[teacher] merge_adapters'))
        if path is None:
            for attr in self.teacher_denoiser_attrs:
                setattr(teacher, attr, self.teacher_copy_of(attr))
        else:
            teacher.teacher_adapters = on_load
            teacher.load_teacher_denoiser(path)
        if into_copy:
            teacher.fuse_adapters_into_denoiser(into_copy)
        layers = teacher.to_layers()
        # What a forward sets on a pipeline (an output head by the step) has to reach the layers of this one.
        self.teacher_copy = teacher
        return layers


def shallow_clone(obj):
    """A new object of the same class with the same attributes (not copy.copy: see make_teacher_layers).
    An nn.Module's own containers of children, parameters and buffers are copied too, so assigning a submodule on
    the clone does not write into the original's."""
    clone = object.__new__(type(obj))
    clone.__dict__.update(obj.__dict__)
    for name in ('_modules', '_parameters', '_buffers'):
        if name in clone.__dict__:
            clone.__dict__[name] = type(clone.__dict__[name])(clone.__dict__[name])
    return clone


class BasePipeline(CommonPipeline):
    teacher_denoiser_attrs = ('transformer',)
    # [teacher] path: the [model] key that names the denoiser's weights (the pipeline's own
    # load_diffusion_model reads it), and the attributes whose objects that method assigns the denoiser on (a
    # diffusers pipeline, say), which the teacher gets a shallow clone of so the student's are left alone.
    teacher_path_key = 'transformer_path'
    teacher_shell_attrs = ('diffusers_pipeline',)

    def teacher_own_path(self):
        return self.model_config[self.teacher_path_key]

    def load_teacher_denoiser(self, path):
        # Runs on the teacher's shallow copy of the pipeline (make_teacher_layers). The pipeline's own
        # load_diffusion_model then reads `path` where it reads its checkpoint, so the format, dtype handling and
        # post-load steps are the ones the student's weights went through; text encoders and the VAE stay the
        # student's.
        for attr in self.teacher_shell_attrs:
            if attr in self.__dict__:
                self.__dict__[attr] = shallow_clone(self.__dict__[attr])
        # `path` is the finished teacher: the adapters the student's base is merged with are not applied to it, only
        # the ones [teacher] names.
        self.model_config = {**{k: v for k, v in self.model_config.items() if k != 'merge_adapters'},
                             self.teacher_path_key: path}
        if self.teacher_adapters:
            self.model_config['merge_adapters'] = list(self.teacher_adapters)
        self.config = {**self.config, 'model': self.model_config}
        if isinstance(self.config.get('adapter'), dict):
            self.config['adapter'] = {k: v for k, v in self.config['adapter'].items() if k != 'fuse_adapters'}
        self.load_diffusion_model()

    def __init__(self, *args, **kwargs):
        super().__init__()

    def load_diffusion_model(self):
        pass

    def preview_decode(self, latents, vae):
        """The way back of the diffusers VAEs' encoding (get_call_vae_fn): scale, shift, pixels in -1..1."""
        latents = latents.to(vae.device, vae.dtype) / vae.config.scaling_factor
        if getattr(vae.config, 'shift_factor', None) is not None:
            latents = latents + vae.config.shift_factor
        return (vae.decode(latents).sample.movedim(1, -1).float() + 1) / 2

    def get_vae(self):
        raise NotImplementedError()

    def get_text_encoders(self):
        raise NotImplementedError()

    def configure_adapter(self, adapter_config):
        super().configure_adapter(self.transformer, adapter_config)

    def save_adapter(self, save_dir, peft_state_dict):
        raise NotImplementedError()

    def load_adapter_weights(self, adapter_path):
        self.load_adapter_weights_into(self.transformer, adapter_path)

    def load_and_fuse_adapter(self, path, weight=1.0):
        # PeftConfig dispatches on the peft_type recorded in adapter_config.json, so this reads
        # a LoKr run as well as a LoRA one. LoraConfig.from_pretrained happens to dispatch the
        # same way, but naming LoRA here read as though LoKr were unsupported.
        peft_config = peft.PeftConfig.from_pretrained(path)
        # get_peft_model freezes the whole model and merge_and_unload does not undo it: a full fine-tune that starts
        # from the merged weights would be left with nothing to train.
        trainable = {p: p.requires_grad for p in self.transformer.parameters()}
        # DoRA reads every weight it wraps when the adapter is attached, which a float8 weight cannot be asked for: the
        # whole denoiser is held at 32 bit for the merge.
        as_float32 = (self.float8_weights_as_float32([self.transformer]) if getattr(peft_config, 'use_dora', False)
                      else contextlib.nullcontext())
        with as_float32:
            lora_model = peft.get_peft_model(self.transformer, peft_config)
            self.load_adapter_weights(path)
            try:
                self._merge_loaded_adapter(lora_model, peft_config, weight)
            finally:
                for p, flag in trainable.items():
                    p.requires_grad_(flag)

    def _merge_loaded_adapter(self, lora_model, peft_config, weight):
        """Merge each adapted layer at `weight`, one at a time (a float8 layer is held at 32 bit while it merges and is
        rounded back after), then take the adapter layers out."""
        use_dora = getattr(peft_config, 'use_dora', False)
        with torch.no_grad():
            for m in [m for m in lora_model.modules() if hasattr(m, 'base_layer') and hasattr(m, 'merge')]:
                weight_param = m.base_layer.weight
                stored = weight_param.dtype
                if stored in FLOAT8_DTYPES:
                    weight_param.data = weight_param.data.to(torch.float32)
                if use_dora and weight != 1.0:
                    # DoRA rescales each weight by a trained magnitude, so its change is not linear in the layers' scale.
                    # What the weight scales is the change the adapter makes to the weights: the merge at weight 1,
                    # then base + weight * (merged - base).
                    start = weight_param.detach().clone()
                    m.merge()
                    weight_param.copy_(start + weight * (weight_param - start))
                    del start
                else:
                    if weight != 1.0 and hasattr(m, 'scale_layer'):
                        # The adapter's change to a layer is linear in the layer's scale (LoRA, LoKr and the other
                        # LyCORIS layers all have scale_layer), so scaling the layer scales the change.
                        m.scale_layer(weight)
                    m.merge()
                if stored in FLOAT8_DTYPES:
                    weight_param.data = weight_param.data.to(stored)
        lora_model.unload()

    def save_model(self, save_dir, diffusers_sd):
        raise NotImplementedError()

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(self.config, support_video=False)

    def get_call_text_encoder_fn(self, text_encoder):
        raise NotImplementedError()

    def prepare_inputs(self, inputs, timestep_quantile=None):
        raise NotImplementedError()

    def to_layers(self):
        raise NotImplementedError()

    def model_specific_dataset_config_validation(self, dataset_config):
        pass

    # Get param groups that will be passed into the optimizer. Models can override this, e.g. SDXL
    # supports separate learning rates for unet and text encoders.
    def get_param_groups(self, parameters):
        return [{'params': parameters}]

    # Default loss_fn. MSE between output and target, with mask support.
    def get_loss_fn(self):
        def loss_fn(output, label):
            target, mask = label
            with torch.autocast('cuda', enabled=False):
                output = output.to(torch.float32)
                target = target.to(output.device, torch.float32)
                if 'huber_delta' in self.config:
                    loss = F.huber_loss(output, target, reduction='none', delta=self.config['huber_delta'])
                elif 'smooth_l1_beta' in self.config:
                    loss = F.smooth_l1_loss(output, target, reduction='none', beta=self.config['smooth_l1_beta'])
                else:
                    loss = F.mse_loss(output, target, reduction='none')
                # empty tensor means no masking
                if mask.numel() > 0:
                    mask = mask.to(output.device, torch.float32)
                    loss *= mask
                loss = loss.mean()
            return loss
        return loss_fn

    def enable_block_swap(self, blocks_to_swap):
        raise NotImplementedError('Block swapping is not implemented for this model')

    def prepare_block_swap_training(self):
        pass

    def prepare_block_swap_inference(self, disable_block_swap=False):
        pass


def encode_token_weights(self, token_weight_pairs):
    to_encode = list()
    max_token_len = 0
    has_weights = False
    for x in token_weight_pairs:
        tokens = list(map(lambda a: a[0], x))
        max_token_len = max(len(tokens), max_token_len)
        has_weights = has_weights or not all(map(lambda a: a[1] == 1.0, x))
        to_encode.append(tokens)

    sections = len(to_encode)
    if has_weights or sections == 0:
        if hasattr(self, "gen_empty_tokens"):
            to_encode.append(self.gen_empty_tokens(self.special_tokens, max_token_len))
        else:
            to_encode.append(comfy.sd1_clip.gen_empty_tokens(self.special_tokens, max_token_len))

    o = self.encode(to_encode)
    out, pooled = o[:2]

    # if pooled is not None:
    #     first_pooled = pooled[0:1].to(model_management.intermediate_device())
    # else:
    #     first_pooled = pooled
    assert pooled is None
    first_pooled = None

    output = []
    for k in range(0, sections):
        z = out[k:k+1]
        if has_weights:
            z_empty = out[-1]
            for i in range(len(z)):
                for j in range(len(z[i])):
                    weight = token_weight_pairs[k][j][1]
                    if weight != 1.0:
                        z[i][j] = (z[i][j] - z_empty[j]) * weight + z_empty[j]
        output.append(z)

    if (len(output) == 0):
        r = (out[-1:].to(model_management.intermediate_device()), first_pooled)
    else:
        r = (torch.cat(output, dim=0).to(model_management.intermediate_device()), first_pooled)

    if len(o) > 2:
        extra = {}
        for k in o[2]:
            v = o[2][k]
            extra[k] = v

        r = r + (extra,)
    return r

# Handle batch of different prompts.
comfy.sd1_clip.ClipTokenWeightEncoder.encode_token_weights = encode_token_weights
delta_rule.patch_comfyui()


def vision_tokens(picture):
    """How many tokens Qwen3.5's and Qwen3-VL's vision tower makes of a [1, H, W, 3] picture: one per 32 x 32 pixels of the
    size ComfyUI resizes it to."""
    height, width = smart_resize(picture.shape[1], picture.shape[2], 32, 3136, 12845056)
    return height * width // 32 ** 2


def prompt_length(row):
    """The tokens of a prompt as ComfyUI's tokenizer gives them, the ones its pictures become included."""
    return sum(vision_tokens(item[0]['data']) if isinstance(item[0], dict) else 1 for item in row)


class RowsOfAnyLength:
    """Put before SDClipModel in the bases of a Qwen3.5 or Qwen3-VL text encoder: takes the tokens of prompts of any
    length, with pictures or not, in one forward, where ComfyUI needs equal lengths and the pictures of one prompt. The
    shorter ones are padded on the right, which no token before the padding sees: a row is what the prompt gives alone.
    The extra output has the length of each in row_lengths."""

    def forward(self, tokens):
        if len(tokens) > 1 and any(isinstance(token, dict) for row in tokens for token in row):
            return self._forward_pictures(tokens)
        lengths = [len(row) for row in tokens]
        pad = self.special_tokens['pad']
        z, pooled, extra = super().forward([[*row, *[pad] * (max(lengths) - len(row))] for row in tokens])
        return z, pooled, {**extra, 'row_lengths': lengths if len(tokens) > 1 else [z.shape[1]]}

    def _forward_pictures(self, tokens):
        encoder = self.transformer
        device = self.execution_device or encoder.get_input_embeddings().weight.device
        # Each alone: the pictures take the place of one token each.
        embeds, masks, _, infos = zip(*(self.process_tokens([row], device) for row in tokens))
        lengths = [row.shape[1] for row in embeds]
        longest = max(lengths)
        embeds = torch.cat([F.pad(row, (0, 0, 0, longest - row.shape[1])) for row in embeds])
        mask = torch.cat([F.pad(row, (0, longest - row.shape[1])) for row in masks])
        # A picture moves the positions of what follows it, so every row has a rotary table of its own.
        freqs = []
        for info in infos:
            positions = qwen2vl_mrope_position_ids(info, longest, device)
            if positions is None:
                positions = torch.arange(longest, device=device).expand(3, -1)
            freqs.append(rope_matrix(encoder.model.compute_freqs_cis(positions, device)))
        inputs = {'position_ids': positions, 'freqs_cis': torch.cat(freqs)[:, None]}
        pictures = [(row, picture) for row, info in enumerate(infos) for picture in info if picture['type'] == 'image']
        if pictures and isinstance(pictures[0][1]['extra'], dict):
            # Qwen3-VL adds the vision tower's inner states to the pictures' tokens in its first layers.
            visual = torch.zeros((len(tokens), longest), dtype=torch.bool, device=device)
            for row, picture in pictures:
                visual[row, picture['index']:picture['index'] + picture['size']] = True
            deepstack = [torch.cat(states) for states in zip(*(picture['extra']['deepstack'] for _, picture in pictures))]
            inputs.update(visual_pos_masks=visual, deepstack_embeds=deepstack)
        out = encoder(
            None, attention_mask=mask, embeds=embeds, num_tokens=mask.sum(1).tolist(), dtype=torch.float32,
            intermediate_output=self.layer if isinstance(self.layer, list) else self.layer_idx,
            final_layer_norm_intermediate=self.layer_norm_hidden_state, **inputs)
        if hasattr(encoder, 'last_token_tags'):
            encoder.last_token_tags = torch.stack([token_tags_from_embeds_info(longest, info) for info in infos])
        z = out[0] if self.layer == 'last' else out[1]
        return z.float(), None, {'attention_mask': mask, 'row_lengths': lengths}


class ModelWrapper:
    '''Simple wrapper that delays loading the model, since the model isn't needed if the training data is already cached.'''
    def __init__(self, load_fn):
        self._load_fn = load_fn
        self._model = None

    def __getattr__(self, name):
        if self._model is None:
            raise RuntimeError("Model wasn't loaded, this shouldn't ever happen.")
        return getattr(self._model, name)

    def load_model_if_needed(self):
        if self._model is None:
            self._model = self._load_fn()


def tokenize_with_weights(self, text:str, return_word_ids=False, **kwargs):
    kwargs['disable_weights'] = True
    out = {}
    out[self.clip_name] = getattr(self, self.clip).tokenize_with_weights(text, return_word_ids, **kwargs)
    return out
# patch to always disable weights, even if the child class doesn't
SD1Tokenizer.tokenize_with_weights = tokenize_with_weights


def maybe_pad(tokens, min_length, tokenizer):
    amount = min_length - len(tokens)
    if amount <= 0:
        return
    if tokenizer.pad_left:
        for _ in range(amount):
            tokens.insert(0, (tokenizer.pad_token, 1.0))
    else:
        tokens.extend([(tokenizer.pad_token, 1.0)] * amount)


def read_diffusion_model_header(path):
    """The tensor shapes (by name, without the state dict prefix ComfyUI strips) and the
    metadata of a safetensors diffusion model, read from its header without loading a tensor.
    None for another format."""
    import comfy.model_detection
    if not str(path).endswith('.safetensors'):
        return None
    with safetensors.safe_open(path, framework='pt', device='cpu') as f:
        names = list(f.keys())
        prefix = comfy.model_detection.unet_prefix_from_state_dict(dict.fromkeys(names))
        shapes = {name[len(prefix):]: f.get_slice(name).get_shape() for name in names if name.startswith(prefix)}
        if not shapes:
            # A diffusion-model-only file has no prefix at all (ComfyUI keeps its names when stripping the prefix would
            # leave nothing, and unet_prefix_from_state_dict then answers "model."): read it whole, or a checkpoint
            # check would see no tensor and refuse a valid file.
            shapes = {name: f.get_slice(name).get_shape() for name in names}
        metadata = f.metadata() or {}
    return shapes, metadata


def checkpoint_transformer_config(metadata):
    """The 'transformer' table of a checkpoint's config metadata, as ComfyUI reads it."""
    try:
        return json.loads(metadata['config']).get('transformer', {})
    except (KeyError, ValueError, AttributeError):
        return {}


class ComfyPipeline(CommonPipeline):
    teacher_denoiser_attrs = ('diffusion_model',)
    checkpoint_metadata = None
    merges_adapters_on_load = True

    def teacher_own_path(self):
        return self.model_config['diffusion_model']

    def load_teacher_denoiser(self, path):
        # Runs on a copy of the pipeline, so the student's diffusion_model is untouched; the pipeline's own
        # loading (format detection, dtype, whatever a subclass adds) reads the other checkpoint. What belongs to
        # the student's checkpoint is left out: the adapters its base is merged with and the explicit layout and
        # heads of a MiniMax-H3 transformer (`path` is a finished model). When `path` is the student's own checkpoint
        # (a teacher with adapters and no path) the layout and heads are the student's too, so they stay.
        own = ('merge_adapters',) if path == self.model_config['diffusion_model'] else (
            'merge_adapters', 'pdd_heads', 'diffusion_model_format')
        self.model_config = {**{k: v for k, v in self.model_config.items() if k not in own}, 'diffusion_model': path}
        if self.teacher_adapters:
            self.model_config['merge_adapters'] = list(self.teacher_adapters)
        self.config = {**self.config, 'model': self.model_config}
        header = read_diffusion_model_header(path)
        if header is not None and (reason := self.unsupported_checkpoint(*header)):
            raise NotImplementedError(f'[teacher] path {path}: {reason}')
        self.load_diffusion_model()

    def refuse_unsupported_checkpoint(self):
        """Refuse a diffusion model this pipeline cannot train before the dataset is cached
        (train.py caches first and loads the model after), rather than once caching is done.
        The model's layers check again when they are built."""
        header = read_diffusion_model_header(self.model_config['diffusion_model'])
        self.checkpoint_metadata = header[1] if header is not None else {}
        if header is not None and (reason := self.unsupported_checkpoint(*header)):
            raise NotImplementedError(reason)

    def unsupported_checkpoint(self, shapes, metadata):
        """Why the checkpoint with these tensor shapes and metadata cannot be trained, or None."""
        return None

    # Tokens of a prompt, template included as ComfyUI tokenizes it, that the model's official
    # pipeline keeps: it cuts (or refuses) longer prompts. ComfyUI keeps them whole, and so does
    # training, so the trained model matches ComfyUI sampling; warn_long_captions says so.
    official_max_text_tokens = None

    def warn_long_captions(self, token_lengths):
        limit = self.official_max_text_tokens
        if limit is None or getattr(self, '_warned_long_captions', False):
            return
        longest = max(token_lengths, default=0)
        if longest > limit:
            self._warned_long_captions = True
            print(f'WARNING: a caption is {longest} tokens long (template included). The official {self.name} '
                  f'pipeline keeps only {limit}; ComfyUI and training keep the whole caption. '
                  f'Sampling such a caption outside ComfyUI will not match what was trained.')

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model_config = self.config['model']
        self.dtype = self.model_config['dtype']
        self.latent_format = None

        # VAE
        self.vae = ModelWrapper(lambda: self.load_vae(self.vae_dtypes.encode))

        # Text encoders
        self.text_encoders = []
        for te_config in self.model_config['text_encoders']:
            if 'paths' in te_config:
                paths = te_config['paths']
            elif 'path' in te_config:
                paths = te_config['path']
            else:
                raise ValueError('need text encoder path in config')
            if isinstance(paths, str):
                paths = [paths]
            clip_type = getattr(comfy.sd.CLIPType, te_config['type'].upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)

            # Bound as defaults: the wrapper loads later, after this loop has moved on to the next encoder.
            def load_fn(paths=paths, clip_type=clip_type):
                return self.load_text_encoder(paths, clip_type)

            self.text_encoders.append(ModelWrapper(load_fn))

    def load_text_encoder(self, paths, clip_type):
        return comfy.sd.load_clip(ckpt_paths=paths, clip_type=clip_type, disable_dynamic=True)

    def text_encoder_file_bytes(self):
        from utils.memory_partition import text_files_bytes
        total = 0
        for te_config in self.model_config.get('text_encoders', []):
            total += text_files_bytes(te_config.get('paths', te_config.get('path', [])))
        return total

    def load_model_patcher(self, model_options):
        """The diffusion model's ModelPatcher. A pipeline whose checkpoints come in layouts ComfyUI does not
        read overrides this."""
        return comfy.sd.load_diffusion_model(self.model_config['diffusion_model'], model_options=model_options, disable_dynamic=True)

    def dequantize(self, model, diffusion_model_dtype, prefix=''):
        operations = comfy.ops.disable_weight_init
        for mod_name, module in model.named_children():
            is_quantized = False
            for p_name, p in module.named_parameters(recurse=False):
                if p.__class__.__name__ == 'QuantizedTensor':
                    value = p.dequantize()
                    pre_quant_scale = getattr(module, 'pre_quant_scale', None)
                    if p_name == 'weight' and pre_quant_scale is not None:
                        # ComfyUI's quantized Linear scales its input by it (ModelOpt checkpoints); the
                        # plain Linear that replaces it takes it in the weight.
                        scale = pre_quant_scale.to(value.device, torch.float32).reshape(1, -1)
                        value = (value.float() * scale).to(value.dtype)
                    module.register_parameter(p_name, nn.Parameter(value))
                    p = getattr(module, p_name)
                    is_quantized = True

                # Matched against the full path: the keywords name modules such as time_in or
                # final_layer, whose weights sit in children (time_in.in_layer.weight).
                name = f'{prefix}{mod_name}.{p_name}'
                if any(keyword in name for keyword in self.keep_in_high_precision) or p.ndim == 1:
                    continue
                p.data = p.data.to(diffusion_model_dtype)

            if is_quantized:
                bias = module.bias is not None
                with accelerate.init_empty_weights():
                    new_linear = operations.Linear(module.in_features, module.out_features, bias=bias)
                    new_linear.comfy_cast_weights = True  # model_patcher.set_model_compute_dtype() would normally set this
                new_linear.weight = module.weight
                if bias:
                    new_linear.bias = module.bias
                model._modules[mod_name] = new_linear

            self.dequantize(module, diffusion_model_dtype, prefix=f'{prefix}{mod_name}.')

    def patch_quantized_modules(self, model):
        # For every class that acts like a Linear but isn't a nn.Linear (e.g. quant linear), force it to be a nn.Linear
        # subclass so that we can target it with LoRA.
        linear_classes = set()
        for module in model.modules():
            if module.__class__.__name__ == 'Linear' and not isinstance(module, nn.Linear):
                linear_classes.add(module.__class__)
        for klass in linear_classes:
            bases = klass.__bases__
            assert bases[0] == nn.Module
            klass.__bases__ = (nn.Linear, *bases[1:])
            # Get rid of the special quant state dict saving/loading so Deepspeed checkpointing works. We only can train adapters on top
            # of quantized weights, so the base model weights never need to be saved / loaded in checkpoints anyway.
            del klass.state_dict
            del klass._load_from_state_dict
        return len(linear_classes) > 0

    def load_diffusion_model(self):
        # For the files the run saves: the checkpoint may be gone by then.
        self.read_checkpoint_metadata()
        dtype = self.model_config['dtype']
        model_options = {}
        model_options['dtype'] = dtype
        model_patcher = self.load_model_patcher(model_options)

        merging_adapter = False
        for adapter in parse_merge_adapters(self.model_config.get('merge_adapters')):
            merging_adapter = True
            if is_main_process():
                print(f'Merging adapter {adapter}')
            sd = comfy.utils.load_torch_file(adapter_file(adapter.path) or adapter.path, safe_load=True)
            model_patcher, _ = comfy.sd.load_lora_for_models(model_patcher, None, sd, adapter.weight, 0.0)
            del sd

        model_patcher.set_model_compute_dtype(dtype)
        with torch.no_grad():
            # Use a few GB of VRAM in case we are merging an adapter (compute intensive).
            if merging_adapter:
                model_patcher.patch_model(device_to='cuda', lowvram_model_memory=4*(1024**3))
            # But ONLY if we have an adapter to merge, else block swapping fails with a CUDA error (???)
            else:
                model_patcher.patch_model()
        self.diffusion_model = model_patcher.model.diffusion_model
        # If we merged an adapter, this object stores an entire extra copy of the weights, so delete it now.
        del model_patcher

        if diffusion_model_dtype := self.model_config.get('diffusion_model_dtype', None):
            self.dequantize(self.diffusion_model, diffusion_model_dtype)

        self.diffusion_model.train()
        for name, p in self.diffusion_model.named_parameters():
            p.original_name = name
            p.requires_grad_(True)

        patched_something = self.patch_quantized_modules(self.diffusion_model)
        if patched_something:
            assert 'adapter' in self.config, 'You are trying to full finetune a quantized model which will not work'

    def load_vae(self, dtype):
        sd = comfy.utils.load_torch_file(self.model_config['vae'])
        vae = comfy.sd.VAE(sd=sd, dtype=dtype)
        vae.throw_exception_if_invalid()

        def vae_encode_crop_pixels(self, pixels):
            if self.crop_input:
                downscale_ratio = self.spacial_compression_encode()

                dims = pixels.shape[-3:-1]  # only change from source
                for d in range(len(dims)):
                    x = (dims[d] // downscale_ratio) * downscale_ratio
                    x_offset = (dims[d] % downscale_ratio) // 2
                    if x != dims[d]:
                        pixels = pixels.narrow(d + 1, x_offset, x)

            if pixels.shape[-1] > self.output_channels:
                pixels = pixels[..., :self.output_channels]
            elif pixels.shape[-1] < self.output_channels:
                if self.pad_channel_value is not None:
                    if isinstance(self.pad_channel_value, str):
                        mode = self.pad_channel_value
                        value = None
                    else:
                        mode = "constant"
                        value = self.pad_channel_value

                    pixels = torch.nn.functional.pad(pixels, (0, self.output_channels - pixels.shape[-1]), mode=mode, value=value)
            return pixels

        # patch this to handle 5D video tensor (original code expects 4D even for video)
        vae.vae_encode_crop_pixels = types.MethodType(vae_encode_crop_pixels, vae)
        return vae

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return self.text_encoders

    def free_vae_and_te(self, keep_vae=False):
        # keep_vae: [model] cache_latents = false, whose VAE encodes every batch.
        if not keep_vae:
            del self.vae
        del self.text_encoders
        empty_cuda_cache()

    def vae_encode(self, img, vae=None):
        # move channel dim to end
        # works for both images (b c h w) and video (b c f h w)
        img = img.movedim(1, -1)
        latents = (self.vae if vae is None else vae).encode(img)
        latents = self.latent_format.process_in(latents)
        return latents

    def vae_decode(self, latents, vae=None):
        if self.latent_format is not None:
            latents = self.latent_format.process_out(latents)
        return (self.vae if vae is None else vae).decode(latents)

    def preview_decode(self, latents, vae):
        return self.vae_decode(latents, vae)

    def turbo_vae(self, device):
        from utils.turbo.decoding import differentiable
        vae = self.load_vae(self.turbo_vae_dtype)
        vae = vae[0] if isinstance(vae, (list, tuple)) else vae
        differentiable(vae.first_stage_model.requires_grad_(False).eval().to(device))
        return vae

    def turbo_vae_module(self, vae):
        return vae.first_stage_model

    def turbo_decode(self, states, vae, sample):
        # Without the wrapper: it clamps in place, moves the weights and splits the batch by the memory it thinks is free.
        from utils.turbo.decoding import comfy_pixels
        if self.latent_format is not None:
            states = self.latent_format.process_out(states)
        return comfy_pixels(vae, states)

    def configure_adapter(self, adapter_config):
        super().configure_adapter(self.diffusion_model, adapter_config)

    def save_adapter(self, save_dir, sd):
        self.peft_config.save_pretrained(save_dir)
        # ComfyUI format.
        sd = {'diffusion_model.'+k: v for k, v in sd.items()}
        safetensors.torch.save_file(sd, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})

    def load_adapter_weights(self, adapter_path):
        self.load_adapter_weights_into(self.diffusion_model, adapter_path)

    def load_and_fuse_adapter(self, path):
        raise NotImplementedError()

    def read_checkpoint_metadata(self):
        if self.checkpoint_metadata is None:
            header = read_diffusion_model_header(self.model_config.get('diffusion_model'))
            self.checkpoint_metadata = header[1] if header is not None else {}

    def exported(self, sd):
        """(tensors, metadata) of the file of a full fine-tune. The metadata keeps the 'config' of the checkpoint the run started
        from: without it ComfyUI builds another network for some models (LTX 2.3) and cannot load the file."""
        config = (self.checkpoint_metadata or {}).get('config')
        return sd, {'format': 'pt', **({'config': config} if config else {})}

    def from_exported(self, name, value):
        """The tensor of an exported file as the network being trained holds it."""
        return value

    def save_model(self, save_dir, sd):
        sd, metadata = self.exported(sd)
        safetensors.torch.save_file(sd, save_dir / 'model.safetensors', metadata=metadata)

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(self.config, support_video=False)

    def get_call_text_encoder_fn(self, text_encoder):
        te_idx = None
        for i, te in enumerate(self.text_encoders):
            if text_encoder == te:
                te_idx = i
                break
        if te_idx is None:
            raise RuntimeError('Unknown text encoder')

        @torch.inference_mode()
        def fn(captions: list[str], is_video: list[bool]):
            tokenizer = getattr(text_encoder.tokenizer, text_encoder.tokenizer.clip)
            # Each looks like {'qwen3_4b': [[(0, 1.0), (1, 1.0), (2, 1.0)]], 'keep_vision': False}
            # keep_vision key first appeared for qwen image 2.1
            tokenized = [text_encoder.tokenize(text) for text in captions]
            keep_vision = [tokens.pop('keep_vision') for tokens in tokenized if 'keep_vision' in tokens]
            self.warn_long_captions([len(v[0]) for tokens in tokenized for v in tokens.values()])

            # Pad to max length in the batch. We need to do this ourselves or the ComfyUI backend code will fail (it concats tensors assumed to be the same length).
            max_length = max(len(v[0]) for tokens in tokenized for v in tokens.values())
            tokens_dict = defaultdict(list)
            for tokens in tokenized:
                for k, v in tokens.items():
                    maybe_pad(v[0], max_length, tokenizer)
                    tokens_dict[k].append(v[0])
            if keep_vision:
                tokens_dict['keep_vision'] = keep_vision[-1]

            o = text_encoder.encode_from_tokens_scheduled(tokens_dict)

            text_embeds = o[0][0].to(self.dtype)
            extra = o[0][1]
            if 'attention_mask' in extra:
                attention_mask = extra['attention_mask']
            else:
                # Krea2 (maybe others) removes attention_mask if it is all 1s (e.g. batch size 1)
                attention_mask = torch.ones(text_embeds.shape[:2], dtype=torch.int64, device=text_embeds.device)

            return {
                f'text_embeds_{te_idx}': text_embeds,
                f'attention_mask_{te_idx}': attention_mask,
            }

        return fn

    def prepare_inputs(self, inputs, timestep_quantile=None):
        raise NotImplementedError()

    def to_layers(self):
        raise NotImplementedError()

    def model_specific_dataset_config_validation(self, dataset_config):
        pass

    # Get param groups that will be passed into the optimizer. Models can override this, e.g. SDXL
    # supports separate learning rates for unet and text encoders.
    def get_param_groups(self, parameters):
        return [{'params': parameters}]

    # Default loss_fn. MSE between output and target, with mask support.
    def get_loss_fn(self):
        def loss_fn(output, label):
            target, mask = label
            with torch.autocast('cuda', enabled=False):
                output = output.to(torch.float32)
                target = target.to(output.device, torch.float32)
                if 'huber_delta' in self.config:
                    loss = F.huber_loss(output, target, reduction='none', delta=self.config['huber_delta'])
                elif 'smooth_l1_beta' in self.config:
                    loss = F.smooth_l1_loss(output, target, reduction='none', beta=self.config['smooth_l1_beta'])
                else:
                    loss = F.mse_loss(output, target, reduction='none')
                # empty tensor means no masking
                if mask.numel() > 0:
                    mask = mask.to(output.device, torch.float32)
                    loss *= mask
                loss = loss.mean()
            return loss
        return loss_fn

    def enable_block_swap(self, blocks_to_swap):
        raise NotImplementedError('Block swapping is not implemented for this model')

    def prepare_block_swap_training(self):
        pass

    def prepare_block_swap_inference(self, disable_block_swap=False):
        pass