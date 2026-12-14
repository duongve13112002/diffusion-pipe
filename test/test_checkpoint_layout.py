"""utils/checkpoint_layout.py: a resume refuses a checkpoint of another pipeline layout."""

import pytest
import torch
from torch import nn
from deepspeed.runtime.checkpoint_engine import TorchCheckpointEngine
from deepspeed.runtime.pipe import LayerSpec
from deepspeed.runtime.pipe.module import PipelineModule, TiedLayerSpec

from utils.checkpoint_layout import check_checkpoint_files, check_checkpoint_layers, shift_checkpoint_layers


def checkpoint(tmp_path, indices, tag='global_step7', ranks=('model_00',)):
    (tmp_path / tag).mkdir(parents=True)
    for i in indices:
        for rank in ranks:
            torch.save({}, tmp_path / tag / f'layer_{i:02d}-{rank}-model_states.pt')
    (tmp_path / tag / 'mp_rank_00_model_states.pt').write_bytes(b'')
    (tmp_path / 'latest').write_text(tag + '\n')
    return tmp_path


class TextEncoderLayer(nn.Module):
    pass


def layers(n):
    return [TextEncoderLayer()] + [nn.Linear(2, 2) for _ in range(n - 1)]


def test_the_same_layout_loads(tmp_path):
    check_checkpoint_layers(checkpoint(tmp_path, range(45), ranks=('model_00', 'model_01')), layers(45))


def test_a_layer_added_in_front_is_refused(tmp_path):
    run = checkpoint(tmp_path, range(44))
    with pytest.raises(RuntimeError, match=r'layer files 0-43, this run builds layers 0-44 \(TextEncoderLayer first, 45 in all\)'):
        check_checkpoint_layers(run, layers(45))
    with pytest.raises(RuntimeError, match='another pipeline layout'):
        check_checkpoint_layers(run, layers(43))


def test_the_old_layout_of_a_model_that_put_layers_in_front_loads_shifted(tmp_path):
    # A MOSS-Image checkpoint from before its text encoder layer: 44 layers, this run builds 45.
    run = checkpoint(tmp_path, range(44))
    assert check_checkpoint_layers(run, layers(45), added_in_front=1) == 1
    assert check_checkpoint_layers(checkpoint(tmp_path / 'new', range(45)), layers(45), added_in_front=1) == 0
    # Only parameterless layers, and only exactly that shift.
    with pytest.raises(RuntimeError, match='another pipeline layout'):
        check_checkpoint_layers(run, [nn.Linear(2, 2)] + layers(44), added_in_front=1)
    with pytest.raises(RuntimeError, match='another pipeline layout'):
        check_checkpoint_layers(run, layers(46), added_in_front=1)


class Grid:
    def get_slice_parallel_rank(self):
        return 0

    def get_slice_parallel_world_size(self):
        return 1


class Stage:
    """The parts of DeepSpeed's PipelineModule its load_state_dir uses, on one pipeline stage."""
    load_state_dir = PipelineModule.load_state_dir
    ckpt_layer_path_list = PipelineModule.ckpt_layer_path_list

    def __init__(self, forward_funcs, local_start=0):
        self.forward_funcs = forward_funcs
        self._local_start = local_start
        self._grid = Grid()

    def _synchronize_tied_weights(self):
        pass


@pytest.mark.parametrize('stage_start', [0, 2], ids=['first stage', 'later stage'])
def test_deepspeed_loads_the_shifted_files_into_the_right_layers(tmp_path, stage_start):
    torch.manual_seed(0)
    old = [nn.Linear(2, 3), nn.Linear(3, 3), nn.Linear(3, 3), nn.Linear(3, 1)]
    run = tmp_path / 'global_step3'
    run.mkdir()
    for i, layer in enumerate(old):
        torch.save(layer.state_dict(), run / f'layer_{i:02d}-model_states.pt')
    new = [TextEncoderLayer()] + [type(layer)(layer.in_features, layer.out_features) for layer in old]
    stage = Stage(new[stage_start:], stage_start)
    restore = shift_checkpoint_layers(stage, 1)
    stage.load_state_dir(str(run), TorchCheckpointEngine(), strict=False)
    restore()
    for i, layer in enumerate(new):
        if i >= max(stage_start, 1):
            torch.testing.assert_close(layer.weight, old[i - 1].weight, rtol=0, atol=0)
    # Restored: the next load reads each layer's own file again.
    assert stage.ckpt_layer_path_list(str(run), 0)[0].endswith(f'layer_{stage_start:02d}-model_states.pt')


def test_functions_have_no_files_and_layer_specs_do(tmp_path):
    run = checkpoint(tmp_path, [0, 2, 3])
    check_checkpoint_layers(run, [nn.Linear(2, 2), lambda x: x, LayerSpec(nn.Linear, 2, 2), nn.ReLU()])
    # A tied layer with a forward_fn becomes a function in DeepSpeed's layer list.
    check_checkpoint_layers(run, [nn.Linear(2, 2), TiedLayerSpec('t', nn.Linear, 2, 2, forward_fn=lambda m, x: x),
                                  TiedLayerSpec('t', nn.Linear, 2, 2), nn.ReLU()])
    with pytest.raises(RuntimeError, match='0, 2, 3'):
        check_checkpoint_layers(run, [nn.Linear(2, 2), nn.ReLU(), LayerSpec(nn.Linear, 2, 2), nn.ReLU()])


def test_the_checkpoint_latest_names_is_the_one_checked(tmp_path):
    checkpoint(tmp_path, range(3), tag='global_step1')
    checkpoint(tmp_path, range(4), tag='global_step2')
    check_checkpoint_layers(tmp_path, layers(4))
    (tmp_path / 'latest').write_text('global_step1')
    with pytest.raises(RuntimeError, match='global_step1'):
        check_checkpoint_layers(tmp_path, layers(4))


def test_a_run_without_a_checkpoint_is_left_to_deepspeed(tmp_path):
    check_checkpoint_layers(tmp_path, layers(4))


def saved(tmp_path, stages=1, layers_per_stage=3, zero=False, tag='global_step7'):
    """The files a pipeline save writes: each layer's, and one per stage (ZeRO: per stage and rank)."""
    (tmp_path / tag).mkdir(parents=True)
    for i in range(stages * layers_per_stage):
        torch.save({}, tmp_path / tag / f'layer_{i:02d}-model_00-model_states.pt')
    for stage in range(stages):
        name = f'zero_pp_rank_0_mp_rank_{stage:02d}_model_states.pt' if zero else f'mp_rank_{stage:02d}_model_states.pt'
        torch.save({}, tmp_path / tag / name)
    return tmp_path, tag


@pytest.mark.parametrize('zero', [False, True])
@pytest.mark.parametrize('stages', [1, 4])
def test_a_complete_checkpoint_resumes_with_its_stages(tmp_path, stages, zero):
    check_checkpoint_files(*saved(tmp_path, stages=stages, zero=zero), stages)


@pytest.mark.parametrize('saved_stages, stages', [(1, 2), (4, 2), (2, 1)])
def test_other_pipeline_stages_are_refused(tmp_path, saved_stages, stages):
    with pytest.raises(RuntimeError, match=rf'saved with {saved_stages} pipeline stage\(s\); this run has '
                                           rf'pipeline_stages = {stages}'):
        check_checkpoint_files(*saved(tmp_path, stages=saved_stages), stages)


def test_a_missing_stage_file_is_named(tmp_path):
    run, tag = saved(tmp_path, stages=3)
    (run / tag / 'mp_rank_01_model_states.pt').unlink()
    with pytest.raises(RuntimeError, match='stage files 0, 2'):
        check_checkpoint_files(run, tag, 3)


def test_an_unfinished_save_is_refused(tmp_path):
    run, tag = saved(tmp_path)
    (run / tag / 'layer_01-model_00-model_states.pt').write_bytes(b'')
    with pytest.raises(RuntimeError, match='empty files, so its save did not finish: layer_01'):
        check_checkpoint_files(run, tag, 1)


def test_a_directory_without_layer_files_is_refused(tmp_path):
    (tmp_path / 'global_step7').mkdir()
    torch.save({}, tmp_path / 'global_step7' / 'mp_rank_00_model_states.pt')
    with pytest.raises(RuntimeError, match='has no layer files'):
        check_checkpoint_files(tmp_path, 'global_step7', 1)


def test_a_reset_optimizer_resume_leaves_other_stages_to_deepspeed(tmp_path):
    check_checkpoint_files(*saved(tmp_path, stages=4), 2, loads_optimizer=False)


from utils.checkpoint_layout import check_zero_checkpoint_files


def zero_checkpoint(tmp_path, stage, world_size=2, optimizer_ranks=None, tag='global_step7', prefix='bf16_'):
    (tmp_path / tag).mkdir(parents=True)
    for rank in range(world_size):
        model = f'zero_pp_rank_{rank}_mp_rank_00_model_states.pt' if stage == 3 else 'mp_rank_00_model_states.pt'
        if stage == 3 or rank == 0:
            torch.save({}, tmp_path / tag / model)
    for rank in (range(world_size) if optimizer_ranks is None else optimizer_ranks):
        torch.save({}, tmp_path / tag / f'{prefix}zero_pp_rank_{rank}_mp_rank_00_optim_states.pt')
    return tmp_path


@pytest.mark.parametrize('stage', [2, 3])
def test_a_complete_zero_checkpoint_loads(tmp_path, stage):
    check_zero_checkpoint_files(zero_checkpoint(tmp_path, stage), 'global_step7', stage, 2)


def test_a_pipeline_checkpoint_is_refused_by_a_zero_run(tmp_path):
    run = checkpoint(tmp_path, range(4))
    with pytest.raises(RuntimeError, match='saved by a run without \\[zero\\]'):
        check_zero_checkpoint_files(run, 'global_step7', 2, 2)


def test_a_zero_checkpoint_of_other_gpus_is_refused_unless_the_optimizer_is_reset(tmp_path):
    run = zero_checkpoint(tmp_path, 2, world_size=4)
    with pytest.raises(RuntimeError, match=r'optimizer state of 0-3; this run has 2 GPUs'):
        check_zero_checkpoint_files(run, 'global_step7', 2, 2)
    check_zero_checkpoint_files(run, 'global_step7', 2, 2, loads_optimizer=False)


def test_stage_3_weight_shards_need_the_same_number_of_gpus_even_without_the_optimizer(tmp_path):
    run = zero_checkpoint(tmp_path, 3, world_size=4)
    with pytest.raises(RuntimeError, match='weight shards of 0-3'):
        check_zero_checkpoint_files(run, 'global_step7', 3, 2, loads_optimizer=False)


def test_an_empty_or_missing_zero_file_is_refused(tmp_path):
    run = zero_checkpoint(tmp_path, 2, tag='a')
    (run / 'a' / 'mp_rank_00_model_states.pt').write_bytes(b'')
    with pytest.raises(RuntimeError, match='has empty files'):
        check_zero_checkpoint_files(run, 'a', 2, 2)
    (run / 'a' / 'mp_rank_00_model_states.pt').unlink()
    with pytest.raises(RuntimeError, match='no model state file'):
        check_zero_checkpoint_files(run, 'a', 2, 2)


def test_the_ranks_of_a_zero_checkpoints_optimizer_files_are_read(tmp_path):
    from utils.checkpoint_layout import zero_optimizer_ranks
    run = zero_checkpoint(tmp_path, 2, world_size=4, optimizer_ranks=[0, 1, 3])
    assert zero_optimizer_ranks(run, 'global_step7') == {0, 1, 3}


def test_a_checkpoint_of_the_other_zero_stage_is_refused(tmp_path):
    run = zero_checkpoint(tmp_path, 3)
    with pytest.raises(RuntimeError, match='saved with \\[zero\\] stage = 3; this run has stage = 2'):
        check_zero_checkpoint_files(run, 'global_step7', 2, 2)
    run = zero_checkpoint(tmp_path / 'b', 2, world_size=1)
    with pytest.raises(RuntimeError, match='saved with \\[zero\\] stage = 2; this run has stage = 3'):
        check_zero_checkpoint_files(run, 'global_step7', 3, 1)


@pytest.mark.parametrize('stage', [2, 3])
def test_a_zero_checkpoint_resumed_without_zero_says_so(tmp_path, stage):
    run = zero_checkpoint(tmp_path, stage)
    with pytest.raises(RuntimeError, match=f'saved by a run with \\[zero\\] stage = {stage}'):
        check_checkpoint_files(run, 'global_step7', 1)


def test_param_groups_of_a_zero_checkpoint_must_match_the_run(tmp_path):
    import json
    from utils.checkpoint_layout import PARAM_GROUPS_FILE, check_zero_param_groups
    run = zero_checkpoint(tmp_path, 3)
    saved_groups = [['a', 'b'], ['c']]
    # A checkpoint without the record (saved before it existed) is not checked.
    check_zero_param_groups(run, 'global_step7', [['c'], ['a', 'b']], 3, True)
    (run / 'global_step7' / PARAM_GROUPS_FILE).write_text(json.dumps(saved_groups))
    check_zero_param_groups(run, 'global_step7', saved_groups, 3, True)
    with pytest.raises(RuntimeError, match='2 param group\\(s\\), this run builds 1'):
        check_zero_param_groups(run, 'global_step7', [['a', 'b', 'c']], 3, True)
    with pytest.raises(RuntimeError, match='param group 0 of 2 parameter'):
        check_zero_param_groups(run, 'global_step7', [['a'], ['b', 'c']], 3, True)
    # Stage 3 puts the weights back by position even with a fresh optimizer; stage 2 only with the optimizer state.
    with pytest.raises(RuntimeError, match='Restore it\\.'):
        check_zero_param_groups(run, 'global_step7', [['a'], ['b', 'c']], 3, False)
    check_zero_param_groups(run, 'global_step7', [['a'], ['b', 'c']], 2, False)
    with pytest.raises(RuntimeError, match='--reset_optimizer'):
        check_zero_param_groups(run, 'global_step7', [['a'], ['b', 'c']], 2, True)


@pytest.mark.parametrize('stage', [2, 3])
def test_the_optimizer_files_without_a_dtype_prefix_are_found(tmp_path, stage):
    """A run whose DeepSpeed config has no bf16 section (train.py's) writes zero_pp_rank_<n>_mp_rank_00_optim_states.pt."""
    run = zero_checkpoint(tmp_path, stage, prefix='')
    check_zero_checkpoint_files(run, 'global_step7', stage, 2)
    from utils.checkpoint_layout import zero_optimizer_ranks
    assert zero_optimizer_ranks(run, 'global_step7') == {0, 1}


def test_stage_3_needs_every_optimizer_file_even_without_the_optimizer(tmp_path):
    """Its float32 weights are in them; stage 2 restores the weights from the model file and does not."""
    run = zero_checkpoint(tmp_path, 3, optimizer_ranks=[0])
    with pytest.raises(RuntimeError, match='keeps the weights in them'):
        check_zero_checkpoint_files(run, 'global_step7', 3, 2, loads_optimizer=False)
    run = zero_checkpoint(tmp_path / 'b', 2, optimizer_ranks=[0])
    check_zero_checkpoint_files(run, 'global_step7', 2, 2, loads_optimizer=False)
