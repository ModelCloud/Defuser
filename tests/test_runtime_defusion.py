# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from textwrap import dedent


def test_transformers_integration_reports_missing_extra():
    script = dedent('''
        import importlib.abc
        import sys

        class MissingTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'transformers':
                    raise ModuleNotFoundError(name=fullname)

        sys.meta_path.insert(0, MissingTransformers())
        from defuser import convert_model, replace_fused_blocks

        for call, args in ((convert_model, (object(),)), (replace_fused_blocks, ('mixtral',))):
            try:
                call(*args)
            except ModuleNotFoundError as error:
                assert error.name == 'transformers'
                assert 'Defuser[transformers]' in str(error)
            else:
                raise AssertionError(f'{call.__name__} accepted an unavailable integration')
    ''')
    subprocess.run([sys.executable, "-c", script], check=True)


def test_runtime_defusion_with_transformers_unavailable():
    script = dedent('''
        import importlib.abc
        import sys

        import torch
        from torch import nn
        from torch.nn import functional as F

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition('.')[0] == 'transformers':
                    raise AssertionError(f'Unexpected import of {fullname}')

        sys.meta_path.insert(0, BlockTransformers())
        from defuser.modeling.runtime_defusion import patch_parallel_experts, patch_split_gate_up_mlp

        class ParallelExperts(nn.Module):
            num_experts = 2
            input_size = 3
            output_size = 4

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(self.num_experts, self.output_size, self.input_size))

            def forward(self, hidden, expert_size):
                return torch.cat([F.linear(rows, weight) for rows, weight in zip(hidden.split(expert_size), self.weight)])

        class GatedMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_up_proj = nn.Linear(3, 8)
                self.down_proj = nn.Linear(4, 3)
                self.act_fn = F.silu

            def forward(self, hidden):
                gate, up = self.gate_up_proj(hidden).chunk(2, dim=-1)
                return self.down_proj(self.act_fn(gate) * up)

        torch.manual_seed(0)
        hidden = torch.randn(5, 3)
        experts = ParallelExperts()
        expert_sizes = (2, 3)
        expected = experts(hidden, expert_sizes)
        assert patch_parallel_experts(experts)
        assert not patch_parallel_experts(experts)
        assert set(experts.state_dict()) == {'0.linear.weight', '1.linear.weight'}
        assert experts[0] is next(iter(experts))
        torch.testing.assert_close(experts(hidden, expert_sizes), expected)

        mlp = GatedMLP()
        expected = mlp(hidden)
        assert patch_split_gate_up_mlp(mlp)
        assert not patch_split_gate_up_mlp(mlp)
        assert 'gate_up_proj.weight' not in mlp.state_dict()
        torch.testing.assert_close(mlp(hidden), expected)
    ''')
    subprocess.run([sys.executable, "-c", script], check=True)
