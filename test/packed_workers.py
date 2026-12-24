"""[model] packed_attention in the processes a test starts: they share no monkeypatch with it, only the environment."""

import contextlib
import os

ASK = 'DIFFUSION_PIPE_TEST_PACKED'


@contextlib.contextmanager
def packed_if_asked(some=True):
    """Runs a worker with packed_attention when the test asked for it, and fails it when no call was packed
    (some=False: when one was, for a rank whose batches have one length)."""
    if not os.environ.get(ASK):
        yield
        return
    import comfy.ldm.modules.attention as comfy_attention
    import comfy.ldm.moss_image.model as comfy_model
    from utils import attention
    comfy_model.optimized_attention = comfy_attention.attention_pytorch
    attention._backend, attention._packed = 'sdpa', 'split'
    attention.install()
    try:
        yield
        assert bool(attention.packed_counts()) == some, dict(attention.packed_counts())
    finally:
        attention.uninstall()
