"""The prompts of an [rl] run, off the training dataset."""

from utils.row_loader import RowLoader


class PromptLoader(RowLoader):
    """Gives one prompt per replica at a time, as {'batch', 'null', 'size', 'references', 'name', 'edits'}."""

    def _item(self, item):
        (references,), (name,) = item.pop('references'), item.pop('names')
        return {**item, 'references': references, 'name': name}
