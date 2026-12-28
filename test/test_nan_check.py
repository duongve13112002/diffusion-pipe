"""utils/nan_check.py (train.py --nan_check) names the first non-finite value and the batch."""

import pytest
import torch
from torch import nn

from utils.nan_check import NanCheck, NonFiniteError


class Scale(nn.Module):
    def __init__(self, value=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value))

    def forward(self, inputs):
        x, label = inputs
        return x * self.weight, label


class Pipeline(nn.Module):
    """The two things NanCheck reads from a deepspeed PipelineModule."""

    def __init__(self, *layers):
        super().__init__()
        self.forward_funcs = list(layers)
        for i, layer in enumerate(layers):
            self.add_module(str(i), layer)


class Model:
    def prepare_inputs(self, inputs):
        return (inputs['latents'], torch.zeros(1)), None


def setup(*layers):
    pipeline = Pipeline(*layers)
    model = Model()
    check = NanCheck(pipeline, model, rank=3)
    check.before_step(7)
    batch = {'latents': torch.ones(2, 3), 'caption': ['a b', ''],
             'image_spec': [(None, '/data/x/one.png'), (None, '/data/x/two.png')]}
    features, _ = model.prepare_inputs(batch)
    return pipeline, check, features


def run(pipeline, features):
    out = features
    for layer in pipeline.forward_funcs:
        out = layer(out)
    return out


def test_finite_training_passes_untouched():
    pipeline, check, features = setup(Scale(2.0), Scale(0.5))
    out = run(pipeline, features)
    out[0].sum().backward()
    check.after_step(7, 1.25)
    assert torch.equal(out[0], features[0])


def test_first_non_finite_layer_is_named_with_step_rank_and_images(capsys):
    pipeline, check, features = setup(Scale(1.0), Scale(float('inf')), Scale(0.0))
    with pytest.raises(NonFiniteError) as error:
        run(pipeline, (features[0] * 0, features[1]))  # 0 * inf = NaN in layer 1
    message = str(error.value)
    assert 'rank 3, step 7: layer 1 Scale output 0 is non-finite (its inputs were finite)' in message
    assert "images ['one.png', 'two.png']" in message and 'caption lengths (chars) [3, 0]' in message
    assert message in capsys.readouterr().out


def test_non_finite_gradient_is_named():
    pipeline, check, features = setup(Scale(1.0), Scale(1.0))
    out = run(pipeline, features)
    with pytest.raises(NonFiniteError, match=r'gradient of 1\.weight is non-finite'):
        (out[0].sum() * float('nan')).backward()


def test_weight_broken_by_the_update_is_named():
    pipeline, check, features = setup(Scale(1.0), Scale(1.0))
    with torch.no_grad():
        pipeline.forward_funcs[0].weight.fill_(float('nan'))
    with pytest.raises(NonFiniteError, match=r'weight 0\.weight became non-finite in the optimizer step'):
        check.after_step(7, 0.5)


def test_non_finite_loss_without_a_local_cause_is_reported():
    pipeline, check, features = setup(Scale(1.0))
    with pytest.raises(NonFiniteError, match='loss is nan although no layer output'):
        check.after_step(7, float('nan'))


def test_caption_lengths_in_tokens_with_the_model_tokenizer():
    from utils.nan_check import describe_batch

    def tokenizer(captions, add_special_tokens):
        assert add_special_tokens is False
        return {'input_ids': [c.split() for c in captions]}
    lines = describe_batch({'caption': ['a b c', '', 'word']}, tokenizer)
    assert 'caption lengths (chars) [5, 0, 4]' in lines
    assert 'caption lengths (tokens, before truncation) [3, 0, 1]' in lines


class SqrtLinear(nn.Module):
    """Finite forward; the gradient is infinite for a sample whose pre-activation is exactly 0."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, inputs):
        x, label = inputs
        return self.linear(x).abs().sqrt(), label


def test_non_finite_gradient_is_replayed_per_sample(capsys):
    pipeline, check, _ = setup(Scale(1.0), SqrtLinear(), Scale(1.0))
    latents = torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]])  # sample 1 hits sqrt(0)
    check.batches, check.names = [['latents (2, 3)']], ['one.png', 'two.png']
    out = run(pipeline, (latents, torch.zeros(1)))
    with pytest.raises(NonFiniteError) as error:
        out[0].sum().backward()
    message = str(error.value)
    assert 'gradient of 1.linear.weight is non-finite' in message
    assert 'replay of layer 1 SqrtLinear with its recorded inputs:' in message
    assert "whole batch, default kernel: NaN/inf in ['linear.weight', 'input 0']" in message
    assert 'each sample alone, default kernel: 1 of 2 non-finite' in message
    assert "sample 1 two.png: NaN/inf in ['linear.weight', 'input 0']" in message


class LengthSqrt(SqrtLinear):
    """Also takes the lengths of the samples and a size that is the batch's, both integer tensors of one entry per sample."""

    def forward(self, inputs):
        x, lengths, size = inputs
        assert lengths.shape == (len(x),), 'one length per sample'
        assert size.tolist() == [7, 9], 'the size is not per sample'
        return self.linear(x).abs().sqrt(), lengths, size


@pytest.mark.parametrize('declared', [True, False], ids=['shared inputs declared', 'not declared'])
def test_replay_of_a_sample_takes_its_integer_inputs_along(declared):
    layer = LengthSqrt()
    if declared:
        layer.batch_shared_inputs = (2,)
    pipeline, check, _ = setup(layer)
    check.names = ['one.png', 'two.png']
    out = run(pipeline, (torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]]), torch.tensor([3, 2]), torch.tensor([7, 9])))
    with pytest.raises(NonFiniteError) as error:
        out[0].sum().backward()
    message = str(error.value)
    if declared:
        assert 'each sample alone, default kernel: 1 of 2 non-finite' in message
    else:
        # neither guess fits this layer (two integer tensors, one of each kind): said, not raised over the report
        assert 'gradient of 0.linear.weight is non-finite' in message and message.count('unavailable (') == 2


class NeedsTheBatch(SqrtLinear):
    def forward(self, inputs):
        if len(inputs[0]) != 2:
            raise AssertionError
        return super().forward(inputs)


def test_a_replay_error_without_a_message_is_named():
    pipeline, check, _ = setup(NeedsTheBatch())
    out = run(pipeline, (torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]]), torch.zeros(1)))
    with pytest.raises(NonFiniteError) as error:
        out[0].sum().backward()
    assert str(error.value).count('unavailable (AssertionError)') == 2


def test_a_replay_out_of_memory_is_not_tried_the_other_way():
    pipeline, check, _ = setup(Scale())
    run(pipeline, (torch.ones(2, 3), torch.zeros(1)))
    check.output_grads = {0: {0: torch.ones(2, 3)}}
    tried = []

    def out_of_memory(index, kernel=None, sample=None, slice_integers=False):
        tried.append((sample, slice_integers))
        raise torch.cuda.OutOfMemoryError('out of memory')
    check._replay = out_of_memory
    assert 'out of memory' in '\n'.join(check._replay_report(0))
    assert (0, False) in tried and not any(other_way for _, other_way in tried)


class NeedsImageTokens(SqrtLinear):
    def forward(self, inputs):
        x, tokens = inputs
        assert tokens.shape == (len(x), 2, 2)
        return self.linear(x).abs().sqrt(), tokens


def test_replay_of_a_sample_takes_its_integer_input_of_three_dims_along():
    """No guess needed: a tensor of three dims with the batch in front is the samples'."""
    pipeline, check, _ = setup(NeedsImageTokens())
    run(pipeline, (torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]), torch.zeros(2, 2, 2, dtype=torch.long)))
    check.output_grads = {0: {0: torch.ones(2, 3)}}
    assert check._replay(0, sample=1) == []


class NeedsSampleMask(SqrtLinear):
    def forward(self, inputs):
        x, lengths = inputs
        assert lengths.shape == (len(x),)
        return self.linear(x).abs().sqrt(), lengths


def test_replay_of_a_sample_tries_its_integer_inputs_both_ways():
    pipeline, check, _ = setup(NeedsSampleMask())
    out = run(pipeline, (torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]]), torch.tensor([3, 2])))
    with pytest.raises(NonFiniteError, match='each sample alone, default kernel: 1 of 2 non-finite'):
        out[0].sum().backward()


def test_replay_reports_a_gradient_that_arrives_non_finite():
    pipeline, check, features = setup(Scale(1.0), Scale(1.0))
    out = run(pipeline, features)
    with pytest.raises(NonFiniteError) as error:
        (out[0].sum() * float('nan')).backward()
    assert 'the gradient arriving at its outputs [0] is already non-finite' in str(error.value)


class SharedVector(nn.Module):
    """A second output of one row for the whole batch, whose gradient has nothing to slice."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4))

    def forward(self, inputs):
        x, label = inputs
        return x * self.weight[:x.shape[1]], self.weight[None].repeat(2, 1), label


@pytest.mark.parametrize('bad', [False, True])
def test_replay_of_a_sample_takes_shared_outputs_whole(bad):
    pipeline, check, _ = setup(SharedVector())
    x, vector, _ = run(pipeline, (torch.ones(2, 3), torch.zeros(1)))
    check.output_grads = {0: {0: torch.ones(2, 3), 1: torch.ones(2, 4)}}
    if bad:
        check.output_grads[0][1][1, 3] = float('nan')
    found = check._replay(0, sample=0)
    assert ('weight' in found) == bad


def test_replays_that_cannot_run_are_not_counted_as_non_finite():
    pipeline, check, _ = setup(Scale())
    run(pipeline, (torch.ones(2, 3), torch.zeros(1)))
    check.output_grads = {0: {0: torch.ones(2, 3)}}

    def no_sample_alone(index, kernel=None, sample=None, slice_integers=False):
        if sample is not None:
            raise RuntimeError('needs the whole batch')
        return []
    check._replay = no_sample_alone
    report = '\n'.join(check._replay_report(0))
    assert '0 of 2 non-finite, 2 could not run' in report and 'needs the whole batch' in report


def test_the_pass_of_a_looped_model_that_spoiled_a_gradient_is_found():
    """Layers 1 and 3 share their weight (utils/loop): its gradient comes once both are done, and NaN reaches layer 2 before."""
    def spoiled(first_after):
        passes = [SqrtLinear(), SqrtLinear()]
        passes[1].linear.weight = passes[0].linear.weight
        # Of the second pass's inputs, a sample is 0 only where the first pass's was not.
        pipeline, check, _ = setup(Scale(1.0), passes[0], first_after, passes[1], Scale(1.0))
        out = run(pipeline, (torch.tensor([[1.0, 4.0, 9.0], [1.0, 1.0, 1.0]]), torch.zeros(1)))
        with pytest.raises(NonFiniteError) as error:
            out[0].sum().backward()
        return str(error.value)

    class Zero(nn.Module):
        def forward(self, inputs):
            return inputs[0] - 1, inputs[1]

    # Nothing between has a weight: the shared one is the first to be looked at.
    message = spoiled(Zero())
    assert 'gradient of 1.linear.weight is non-finite' in message and 'shared by layers [1, 3], whose gradients it sums' in message
    assert message.index('replay of layer 3') < message.index('replay of layer 1')
    assert "whole batch, default kernel: NaN/inf in ['linear.weight', 'input 0']" in message.split('replay of layer 1')[0]

    class ZeroWithWeight(Zero):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, inputs):
            return inputs[0] * self.weight - 1, inputs[1]

    message = spoiled(ZeroWithWeight())
    assert 'gradient of 2.weight is non-finite' in message
    assert "NaN/inf in ['linear.weight', 'input 0']" in message.split('replay of layer 3')[1].split('replay of layer 2')[0]
    assert 'is already non-finite' in message.split('replay of layer 2')[1]
