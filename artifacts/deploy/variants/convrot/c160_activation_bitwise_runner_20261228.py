"""C160 runner: disable HF32/JIT exactly like run_i8_micro.py, then run the act_fused probe.

The staged probe calls `_run(torch, npu, ...)` and `_time(torch, npu, ...)` but never binds
`npu` in main(); this runner injects `probe.npu = torch.npu` instead of editing the
subagent file.
"""
import sys

sys.path.insert(0, '/home/h3-convrot-i8-e2e20261210c160/act_fused')
sys.path.insert(0, '/home/h3-convrot-i8-e2e20261210c160/e2e')
import torch
import torch_npu

torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
torch.npu.set_compile_mode(jit_compile=False)
assert (torch.npu.matmul.allow_hf32, torch.npu.conv.allow_hf32,
        torch.npu.is_jit_compile_false()) == (False, False, True), 'cannot_disable_hf32_or_jit'

import probe_npu_bitwise_ab as probe

probe.npu = torch.npu
sys.argv = ['probe_npu_bitwise_ab.py', '--json', 'out.json', '--reps', '7']
raise SystemExit(probe.main())
