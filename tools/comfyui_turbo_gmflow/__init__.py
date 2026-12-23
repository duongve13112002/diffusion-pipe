"""ComfyUI nodes for the few-step models of [turbo] method = 'piflow' with policy = 'gmflow' (docs/turbo.md). Copy or link this
folder into ComfyUI/custom_nodes."""


def __getattr__(name):
    # Only ComfyUI asks for these: the training takes gmflow.py alone.
    if name in ('NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS'):
        from . import nodes
        return getattr(nodes, name)
    raise AttributeError(name)
