"""[loop] in a training run: what train.py asks for, from the loaded model to the saved one."""

from torch import nn

from models.teacher_guidance import decay_at
from utils.common import is_main_process
from utils.loop import config as loop_config
from utils.loop import files
from utils.loop.convert import block_counts, convert, linears_of, looped_blocks, make_plan, number_by_original, roots_of
from utils.loop.layers import LoopLinear
from utils.loop.plan import ADDED
from utils.loop.stacks import stacks_of
from utils.loop.taps import Features, LoopTap
from utils.loop.ties import StageTies


def layers_of_blocks(layers, block_classes, counts):
    """{stack: [the number of the layer that runs its block i]} of a chain of layers. Found by the class of the blocks, as the layers
    of a teacher hold blocks of their own; a layer that holds others of that class (Z-Image's first, the refiners) is of another
    class than the ones that run a stack."""
    found, taken = {}, set()
    for stack, block_class in block_classes.items():
        by_layer_class = {}
        for i, layer in enumerate(layers):
            if i not in taken and isinstance(layer, nn.Module) and any(type(m).__name__ == block_class for m in layer.modules()):
                by_layer_class.setdefault(type(layer).__name__, []).append(i)
        layer_class = next((name for name, n in by_layer_class.items() if len(n) == counts[stack]), None)
        if layer_class is None:
            raise RuntimeError(f'[loop]: no layer for each of the {counts[stack]} blocks {stack!r} ({block_class}) in the chain: '
                               f'{ {name: len(n) for name, n in by_layer_class.items()} }')
        found[stack] = by_layer_class[layer_class]
        # HiDream has one class of blocks for both of its stacks, which can be of the same length.
        taken.update(found[stack])
    return found


class LoopRun:
    def __init__(self, config):
        self.config = config
        self.settings = loop_config.parse(config)
        self.stages = int(config.get('pipeline_stages', 1))
        self.plan = None
        self.block_classes = {}     # stack -> the class of its blocks
        self.original = 0           # parameters of the original
        # Whether the chain has taps: from the config alone, so a run has the same layers when it is resumed.
        self.taps = 'teacher' in config and 'rl' not in config and 'turbo' not in config
        self.features = Features(self.settings.feature_weight if self.taps else 0.0, 0)
        self.ties = None

    def make_plan(self, model):
        """Which blocks run, from the loaded model. Raises on a plan the model has no blocks for."""
        if self.settings.path is None:
            self.plan = make_plan(model, self.settings)
            if not self.plan.loops:
                raise ValueError('[loop]: no block runs more than once. times has to be at least 2 in one of the segments.')
        else:
            self.plan = files.read_plan(self.settings.path)
            if self.plan is None:
                raise ValueError(f'[loop] path: {files.file_of(self.settings.path)} is not a looped model: its metadata has no plan')
            if self.plan.model_type != self.settings.model_type:
                raise ValueError(f'[loop] path: the file is a looped {self.plan.model_type}, and [model] type is {self.settings.model_type}')
            counts = block_counts(model, self.settings.model_type)
            if counts != self.plan.counts:
                raise ValueError(f'[loop] path: the file is made from a model with {self.plan.counts} blocks, and [model] names one with '
                                 f'{counts}. [model] has to be the original it was made from.')
        self.block_classes = {s.name: type(s.get(model)[0]).__name__ for s in stacks_of(self.plan.model_type) if s.name in self.plan.stacks}
        self.original = sum(p.numel() for root in roots_of(model, self.plan.model_type) for p in root.parameters())
        self.features.count = sum(e.ends_group for executions in self.plan.stacks.values() for e in executions)

    def convert(self, model):
        """After the teacher has its copy of the original, before fp8 training and the adapter replace layers."""
        start = self.settings.path is None
        convert(model, self.plan, start=start, trained='adapter' not in self.config)
        if not start:
            kept = files.load(model, self.plan, self.settings.path)
            if getattr(model, '_refiner_is_fresh', False) and not any('context_refiner.' in name for name in kept):
                # The Anima refiner's was made at random, as [model] names none. The file has a trained one.
                model._refiner_is_fresh = False
            if kept and is_main_process():
                print(f'[loop] {len(kept)} weights that are not in the file keep the values of [model] (e.g. {kept[0]})')
        self.freeze(model)
        # What the pipeline would write by its own names for the blocks.
        model.data_loss_weight = self.settings.data_weight if self.taps else 1.0
        model.save_model = lambda save_dir, state_dict: files.save(model, self.plan, save_dir, state_dict)
        save_adapter = model.save_adapter

        def save_adapter_of_passes(save_dir, state_dict):
            save_adapter(save_dir, state_dict)
            files.write_plan(save_dir, self.plan)   # what numbers its blocks: files.adapter_is_of_the_original
        model.save_adapter = save_adapter_of_passes
        if is_main_process():
            print('\n'.join(self.report(model)))

    def number_adapter(self, model):
        number_by_original(model, self.plan)

    def freeze(self, model):
        if self.settings.train == 'all' or 'adapter' in self.config:
            return
        chosen = set()
        for _, _, block in looped_blocks(model, self.plan.model_type):
            if block.loop_execution.shared:
                chosen.update(id(p) for name, p in block.named_parameters()
                              if self.settings.train == 'looped' or name.endswith(ADDED))
        if not chosen:
            raise ValueError(loop_config.NOTHING_TO_TRAIN)
        for root in roots_of(model, self.plan.model_type):
            for p in root.parameters():
                if id(p) not in chosen:
                    p.requires_grad_(False)

    def report(self, model):
        now = sum(p.numel() for root in roots_of(model, self.plan.model_type) for p in root.parameters())
        trained = sum(p.numel() for root in roots_of(model, self.plan.model_type) for p in root.parameters() if p.requires_grad)
        lines = ['[loop] ' + line for line in self.plan.describe()]
        for name, executions in self.plan.stacks.items():
            if gone := self.plan.dropped(name):
                lines.append(f'[loop] {name}: blocks {gone} of the original are not kept and no segment stands for them: nothing runs in their place')
        shared, whole = set(), 0
        for stack, _, block in looped_blocks(model, self.plan.model_type):
            if block.loop_execution.shared and block.loop_execution.rank:
                bases = [m.base for m in block.modules() if isinstance(m, LoopLinear)]
                shared.update(id(base.weight) for base in bases)
                whole += len(linears_of(block, stack.own)) - len(bases)
        if shared or whole:
            lines.append(f'[loop] passes with LoRAs share {len(shared)} matrices' + (
                f'; {whole} more are whole in every pass, as a LoRA of the rank would take more than half of such a matrix' if whole else ''))
        lines.append(f'[loop] {now / 1e6:,.1f}M parameters, {100 * now / self.original:.1f}% of the original\'s {self.original / 1e6:,.1f}M; '
                     f'{trained / 1e6:,.1f}M of them trained')
        if now >= self.original:
            lines.append('WARNING: [loop] the looped model is not smaller than the original: lower rank, or keep fewer blocks')
        return lines

    def _chain(self, layers, positions):
        """The student's chain in terms of the original's: [(kind, number of the original's layer, weight)] with kind 'layer', 'block' or
        'tap'. `layers`: the original's, `positions`: layers_of_blocks of it."""
        def size(i):
            return sum(p.numel() for p in layers[i].parameters()) if isinstance(layers[i], nn.Module) else 0
        first = {numbers[0]: name for name, numbers in positions.items()}
        blocks = {i for numbers in positions.values() for i in numbers}
        chain = []
        for i in range(len(layers)):
            if i in first:
                numbers = positions[first[i]]
                for e in self.plan.stacks[first[i]]:
                    until = e.until if e.until is not None else e.source
                    chain.append(('block', numbers[until], size(numbers[e.block])))
                    if self.taps and e.ends_group:
                        chain.append(('tap', numbers[e.until], 0))
            elif i not in blocks:
                chain.append(('layer', i, size(i)))
        return chain

    def split_without_teacher(self, model, partition_method, split):
        """The student's stage boundaries in a run whose [teacher] is not loaded (its decay is over when the run resumes, loss_weight = 0):
        those `splits` gave when it was, as a checkpoint resumes only with the same. Before `convert`. `split`: what is settled already."""
        if split is not None or not self.features.active or self.stages == 1 or str(partition_method).lower() != 'parameters':
            return split
        return self.splits(model.to_layers())[0]

    def splits(self, teacher_layers, given=None):
        """(the student's stage boundaries, the teacher's), so that every tap is on the stage that runs the layer of the original
        it is compared with. Boundaries without the 0 and the end. `given`: the student's, else balanced by the weights."""
        chain = self._chain(teacher_layers, layers_of_blocks(teacher_layers, self.block_classes, self.plan.counts))
        if given is None:
            from deepspeed.runtime.utils import partition_balanced
            given = partition_balanced([weight for *_, weight in chain], self.stages)[1:-1]
        student = [int(b) for b in given]
        teacher, last = [], 0
        for boundary in student:
            before = [n for kind, n, _ in chain[:boundary] if kind == 'tap']
            after = [n for kind, n, _ in chain[boundary:] if kind == 'tap']
            # After the original's layer that the stage reaches, which a tap that is still to come has to be behind.
            at = chain[boundary - 1][1] + 1
            at = max(at, (before[-1] if before else 0) + 1, last)
            if after:
                at = min(at, after[0])
            teacher.append(at)
            last = at
        return student, teacher

    def add_taps(self, layers):
        """The student's layers with a LoopTap after every pass that ends a group."""
        if not self.taps:
            return layers
        stacks = [s for s in stacks_of(self.plan.model_type) if s.name in self.plan.stacks]
        positions = layers_of_blocks(layers, self.block_classes, {name: len(executions) for name, executions in self.plan.stacks.items()})
        after = {}
        for stack in stacks:
            for i, (number, e) in enumerate(zip(positions[stack.name], self.plan.stacks[stack.name])):
                if e.ends_group:
                    after[number] = LoopTap(self.features, f'{stack.name}.{e.until}', stack.state)
        out = []
        for i, layer in enumerate(layers):
            out.append(layer)
            if i in after:
                out.append(after[i])
        return out

    def listen(self, teacher_layers, module=None):
        """Hooks on the layers of the original this rank runs. `module`: the student's pipeline, whose stage has the taps."""
        if not self.features.active or not teacher_layers:
            return
        stacks = [s for s in stacks_of(self.plan.model_type) if s.name in self.plan.stacks]
        positions = layers_of_blocks(teacher_layers, self.block_classes, self.plan.counts)
        mine = {m.key for m in module.modules() if isinstance(m, LoopTap)} if module is not None else None
        for stack in stacks:
            for e in self.plan.stacks[stack.name]:
                key = f'{stack.name}.{e.until}'
                if e.ends_group and (mine is None or key in mine):
                    self.features.listen(teacher_layers[positions[stack.name][e.until]], key, stack.state)

    def attach(self, micro_batches, scaler=None, teacher=None, skips=None):
        """How the engine scales a loss, and the decay of [teacher], which the features follow. `teacher`: () -> (step, its config),
        None in a run whose teacher is not loaded any more. `skips`: whether the teacher has nothing to say about a batch, by its entries."""
        def decay():
            return decay_at(*teacher()) if teacher is not None else 0.0
        self.features.scale = lambda: decay() * (scaler.scale if scaler is not None else 1.0) / micro_batches
        self.features.expected = lambda: decay() > 0
        if skips is not None:
            self.features.skips = skips

    def after_optimizer(self):
        if self.ties is not None:
            self.ties.agree_on_trained()

    def tie_stages(self, module):
        """Before the engine is built."""
        if self.stages > 1:
            self.ties = StageTies(module)
            self.ties.broadcast()
            module.loop_ties = self.ties

    def stepped_here(self, parameters):
        """Those of a stage's trained parameters its own optimizer steps."""
        return [p for p in parameters if self.ties is None or id(p) not in self.ties.copies]

    def before_step(self):
        self.features.clear()

    def after_step(self):
        if self.ties is not None:
            self.ties.broadcast(trained_only=True)

    def scalars(self, logged):
        """What the step's log gets. A collective on the steps that are logged."""
        if not self.features.active:
            return {}
        if not logged:
            self.features.metrics.drop()
            return {}
        return self.features.metrics.reduce()
