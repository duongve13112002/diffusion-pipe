"""tools/distill_refiner.py with a tiny teacher and student, for test_multinode_trainers.py:
python test/train_tiny_refiner.py CONFIG [the step whose training state only the first machine has]"""

import hashlib
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'test')]
os.chdir(ROOT)
os.environ.setdefault('DS_ACCELERATOR', 'cpu')

import conftest  # noqa: E402,F401
import torch  # noqa: E402
import transformers  # noqa: E402

config, *lost = sys.argv[1:]
socket.gethostname = lambda: os.environ['TINY_NODE']
if torch.cuda.is_available():
    raise SystemExit('this is for the CPU')

import deepspeed.ops  # noqa: E402

for name in deepspeed.ops.__compatible_ops__:
    if 'shm' in name.lower():
        deepspeed.ops.__compatible_ops__[name] = False

from models.cosmos_predict2_modeling import MiniTrainDIT  # noqa: E402
from models.llm_adapter import LLMAdapter  # noqa: E402
from tools import distill_refiner as refiner  # noqa: E402

DIT = dict(max_img_h=64, max_img_w=64, max_frames=8, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
           model_channels=64, num_blocks=2, num_heads=4, crossattn_emb_channels=32, concat_padding_mask=True,
           pos_emb_cls='rope3d', pos_emb_learnable=True, pos_emb_interpolation='crop', min_fps=1, max_fps=30,
           use_adaln_lora=True, adaln_lora_dim=16)


def build_teacher(config, dtype, device):
    torch.manual_seed(1)
    settings = transformers.Qwen3Config.from_pretrained('configs/qwen3_06b', local_files_only=True)
    settings.update({'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1, 'num_attention_heads': 2,
                     'num_key_value_heads': 2, 'head_dim': 16, 'layer_types': ['full_attention']})
    tokenizer = transformers.AutoTokenizer.from_pretrained('configs/qwen3_06b', local_files_only=True)
    llm = transformers.Qwen3ForCausalLM(settings).model
    adapter = LLMAdapter(32, 32, 32, num_layers=1, num_heads=2, self_attn=True)
    dit = MiniTrainDIT(**DIT)
    # Its last layer starts at zero, and nothing would come out of it.
    for parameter in dit.parameters():
        if parameter.ndim > 1 and not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    for module in (llm, adapter, dit):
        module.to(device, dtype).eval().requires_grad_(False)
    return tokenizer, llm, adapter, torch.nn.ModuleList(block.cross_attn for block in dit.blocks), 64, 32, dit, DIT


def build_student(config, dtype, device, model_dim):
    tokenizer, llm, *_ = build_teacher(config, dtype, device)
    student = refiner.ContextRefiner(cap_feat_dim=32, model_dim=model_dim, num_layers=1)
    student.init_weights()
    if resume := config['student'].get('resume_from'):
        student.load_state_dict(refiner.extract_refiner_state_dict(refiner.load_state_dict(resume)))
    global trained
    trained = student.to(device=device, dtype=torch.float32).train()
    return tokenizer, llm, trained, 32


refiner.build_teacher, refiner.build_student = build_teacher, build_student
drawn = []
trajectory = refiner.teacher_trajectory


def noted(*args):
    visited = trajectory(*args)
    drawn.append(hashlib.sha256(torch.cat([x.flatten() for x in torch.utils._pytree.tree_leaves(visited)
                                           if torch.is_tensor(x)]).float().numpy().tobytes()).hexdigest()[:12])
    return visited


refiner.teacher_trajectory = noted
if lost and os.environ['TINY_NODE'] != 'node0':
    path = refiner.training_state_path
    refiner.training_state_path = lambda file, rank=None: Path(str(path(file, rank)) + ('.lost' if lost[0] in str(file) else ''))
sys.argv = ['distill_refiner.py', '--config', config]
refiner.main()
print('NOISE', *drawn)
print('WEIGHTS', hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in trained.parameters())).hexdigest()[:16])
print('TRAINED TO THE END')
