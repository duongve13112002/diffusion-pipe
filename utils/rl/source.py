"""The prompts of an [rl] run, off the training dataset: every row with its reference images and its dropped caption."""

from utils.common import warn_ignored
from utils.dataset import PipelineDataLoader
from utils.text_encoding import CONTROL_FILE_KEY, IS_VIDEO_KEY, _batched

# What the dataset adds to a row (SizeBucketDataset.for_rl): the files of its reference images, and what the text encoders
# give for its dropped caption.
FILES_KEY = '_rl_reference_files'
NULL_KEY = '_rl_null'
# The file of its picture: the same whatever caption is drawn for it.
NAME_KEY = '_rl_name'


class PromptLoader(PipelineDataLoader):
    """Gives one prompt per replica at a time, as {'batch', 'null', 'size', 'references', 'name', 'edits'}: the row as the model's
    prepare_inputs takes it, the same row without its caption, and the (width, height, frames) of its bucket."""

    def __init__(self, dataset, model_engine, model, **kwargs):
        # Before the workers get their copy of it.
        dataset.set_for_rl()
        self._null = None
        self._epoch = 1
        # The epoch the run is in while a rollout is made and trained on, which the prompts pulled for it may have ended.
        self._held = None
        # What a checkpoint holds instead of the place after the last prompt pulled.
        self._marked = self._loaded = None
        super().__init__(dataset, model_engine, 1, model, **kwargs)

    def _pull_batches_from_dataloader(self):
        keeps_references = getattr(self.model, 'keeps_references_on_caption_dropout', False)
        for batch in self.dataloader:
            index = self.num_batches_pulled
            size = tuple(int(n) for n in self.dataset.batch_size_bucket(index)[-3:])
            files = batch.pop(FILES_KEY)[0]
            null = batch.pop(NULL_KEY, [None])[0]
            name = batch.pop(NAME_KEY)[0]
            empty = {'caption': ['']}
            if self.text_encoding is not None:
                files_shown = batch[CONTROL_FILE_KEY][0] if keeps_references else None
                batch = self.text_encoding(batch)
                if files_shown or self._null is None:
                    asked = self.text_encoding({'caption': [''], IS_VIDEO_KEY: [False], CONTROL_FILE_KEY: [files_shown]})
                    if not files_shown:
                        self._null = asked
                empty.update(asked if files_shown else self._null)
            elif null is not None:
                empty.update({key: _batched([value]) for key, value in null.items()})
            if self.vae_encoding is not None:
                batch = self.vae_encoding(batch)
            batch = self.model.rl_row(batch)
            if batch.get('mask') is not None:
                warn_ignored('[rl] the masks of the dataset ignored: the images made have none.')
            batch['mask'] = None
            self.num_batches_pulled += 1
            yield {'batch': batch, 'null': {**batch, **empty}, 'size': size, 'references': files, 'name': name,
                   'edits': self.dataset.batch_kind(index) == 'reference'}

    @property
    def epoch(self):
        return self._epoch if self._held is None else self._held

    @epoch.setter
    def epoch(self, value):
        if self._held is None:
            self._epoch = value

    def mark(self):
        """A rollout starts. Until release() a checkpoint resumes from here, with the same prompts."""
        # Nothing is pulled ahead right after a load, which state_dict() would take for granted.
        self._marked, self._loaded = self._loaded or super().state_dict(), None

    def hold(self):
        """Its prompts are pulled. The epoch they may have ended goes on until release()."""
        self._held = self._marked['epoch']

    def release(self):
        """The last update of the rollout is about to be made."""
        self._held = self._marked = None

    def state_dict(self):
        return self._marked or self._loaded or super().state_dict()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._loaded = dict(state_dict)
