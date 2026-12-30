"""Rows of the training dataset for a run that makes its own training items ([rl], [turbo]): each with its reference images and
its dropped caption."""

import torch

from utils.common import warn_ignored
from utils.dataset import PipelineDataLoader, _handed_over
from utils.nan_check import describe_batch
from utils.step_timing import phase
from utils.text_encoding import CONTROL_FILE_KEY, IS_VIDEO_KEY, _batched

# What the dataset adds to a row (SizeBucketDataset.for_rl): the files of its reference images, and what the text encoders
# give for its dropped caption.
FILES_KEY = '_rl_reference_files'
NULL_KEY = '_rl_null'
# The file of its picture: the same whatever caption is drawn for it.
NAME_KEY = '_rl_name'


def expand(batch, rows):
    """A batch of one row as one of `rows` equal rows. Everything a data loader collates is a tensor or a list by row."""
    wide = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            wide[key] = value.expand(rows, *value.shape[1:]).clone() if value.ndim and value.shape[0] == 1 else value
        elif isinstance(value, list) and len(value) == 1:
            wide[key] = value * rows
        else:
            wide[key] = value
    return wide


class RowLoader(PipelineDataLoader):
    """Gives the batches of the dataset as {'batch', 'null', 'size', 'references', 'names', 'edits'}: the rows as the model's
    prepare_inputs takes them, the same rows without their captions, the (width, height, frames) of their bucket, the
    reference files and the name of each."""

    # The table of the config the messages name.
    table = 'rl'
    label_from_first_stage = False
    keeps_masks = False

    def __init__(self, dataset, model_engine, model, **kwargs):
        # Before the workers get their copy of it.
        dataset.set_for_rl(self.table)
        self._null = None
        self._epoch = 1
        # The epoch the run is in while the items of a step (a rollout) are made and trained on, which the rows pulled for
        # them may have ended.
        self._held = None
        # What a checkpoint holds instead of the place after the last row pulled.
        self._marked = self._loaded = None
        super().__init__(dataset, model_engine, 1, model, **kwargs)

    def _dropped(self, files_shown):
        """What the text encoders give for the dropped captions of rows with these reference images."""
        rows = len(files_shown)
        if not any(files_shown):
            if self._null is None:
                self._null = self.text_encoding({'caption': [''], IS_VIDEO_KEY: [False], CONTROL_FILE_KEY: [None]})
            return expand(self._null, rows)
        return self.text_encoding({'caption': [''] * rows, IS_VIDEO_KEY: [False] * rows, CONTROL_FILE_KEY: list(files_shown)})

    def _pull_batches_from_dataloader(self):
        keeps_references = getattr(self.model, 'keeps_references_on_caption_dropout', False)
        batches = self._batches()
        while (batch := next(batches, None)) is not None:
            index = self.num_batches_pulled
            size = tuple(int(n) for n in self.dataset.batch_size_bucket(index)[-3:])
            files = batch.pop(FILES_KEY)
            rows = len(files)
            nulls = batch.pop(NULL_KEY, [None] * rows)
            names = batch.pop(NAME_KEY)
            empty = {'caption': [''] * rows}
            if self.text_encoding is not None:
                files_shown = list(batch[CONTROL_FILE_KEY]) if keeps_references else [None] * rows
                with phase('text_encoder'):
                    batch = self.text_encoding(batch)
                    empty.update(self._dropped(files_shown))
            elif nulls[0] is not None:
                empty.update({key: _batched([null[key] for null in nulls]) for key in nulls[0]})
            if self.vae_encoding is not None:
                with phase('vae'):
                    batch = self.vae_encoding(batch)
            batch = self.model.rl_row(batch)
            if (mask := batch.get('mask')) is not None and not self.keeps_masks:
                # batch_fill_strategy = 'fill' weighs whole rows with it: the repeated ones are prompts like the others here.
                if (mask.amax(tuple(range(1, mask.ndim))) != mask.amin(tuple(range(1, mask.ndim)))).any():
                    warn_ignored(f'[{self.table}] the masks of the dataset ignored: the images made have none.')
                batch['mask'] = None
            batch.setdefault('mask', None)
            self.num_batches_pulled += 1
            item = [self._item({'batch': batch, 'null': {**batch, **empty}, 'size': size, 'references': files, 'names': names,
                                'edits': self.dataset.batch_kind(index) == 'reference'})]
            batch = empty = None
            yield None, _handed_over(item)

    def _prepare(self, item):
        # The run makes its own noise levels and labels from the item.
        check = getattr(self.model, 'nan_check', None)
        if check is not None and self.model_engine.is_pipe_parallel and not self.model_engine.is_first_stage():
            # The first stage tells it of the batch in prepare_inputs, which the last one does not call.
            names = item['names'] if 'names' in item else [item['name']]
            check.add_batch([*describe_batch(item['batch']), f'images {names}'], names)
        return [item]

    def _item(self, item):
        return item

    @property
    def epoch(self):
        return self._epoch if self._held is None else self._held

    @epoch.setter
    def epoch(self, value):
        if self._held is None:
            self._epoch = value

    def mark(self):
        """The rows of a step (a rollout) are about to be pulled. Until release() a checkpoint resumes from here, with the same
        rows."""
        # Right after a load it is what was loaded: a checkpoint of another number of GPUs has another epoch length.
        self._marked, self._loaded = self._loaded or super().state_dict(), None

    def hold(self):
        """They are pulled. The epoch they may have ended goes on until release()."""
        self._held = self._marked['epoch']

    def release(self):
        """The last update on them is about to be made."""
        self._held = self._marked = None

    def go_back(self):
        """To where mark() was: what was pulled since then was not for the run's own steps."""
        state = self._marked
        self.release()
        self.iter_called = False
        self.load_state_dict(state)

    def state_dict(self):
        return self._marked or self._loaded or super().state_dict()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._loaded = dict(state_dict)
