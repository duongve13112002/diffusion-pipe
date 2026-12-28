"""ComfyUI nodes for the looped models of [loop] (docs/loop.md). Copy or link this folder into ComfyUI/custom_nodes."""


def __getattr__(name):
    # Only ComfyUI asks for these: the training takes looped.py alone.
    if name in ('NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS'):
        from . import nodes
        return getattr(nodes, name)
    raise AttributeError(name)
