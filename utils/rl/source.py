"""The prompts of an [rl] run, off the training dataset: every row with its reference images and its dropped caption."""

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
        self._marked = None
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
                asked = {'caption': [''], IS_VIDEO_KEY: [batch[IS_VIDEO_KEY][0] and keeps_references],
                         CONTROL_FILE_KEY: [batch[CONTROL_FILE_KEY][0] if keeps_references else None]}
                batch = self.text_encoding(batch)
                if keeps_references or self._null is None:
                    self._null = self.text_encoding(asked)
                empty.update(self._null)
            elif null is not None:
                empty.update({key: _batched([value]) for key, value in null.items()})
            if self.vae_encoding is not None:
                batch = self.vae_encoding(batch)
            batch['mask'] = None
            self.num_batches_pulled += 1
            yield {'batch': batch, 'null': {**batch, **empty}, 'size': size, 'references': files, 'name': name,
                   'edits': self.dataset.batch_kind(index) == 'reference'}

    def mark(self):
        """A rollout starts: a checkpoint of a run that is stopped in the middle of it resumes from here."""
        self._marked = super().state_dict()

    def rewind(self):
        """The rollout that has begun is given up: the state is the one from before it."""
        self._rewound = self._marked

    _rewound = None

    def state_dict(self):
        return self._rewound or super().state_dict()
