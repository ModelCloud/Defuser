# SPDX-License-Identifier: Apache-2.0
"""Public conversion must split each routed bank and preserve its trained activation."""
from importlib import import_module

import pytest
import torch
from torch import nn
from transformers import AutoConfig

from decoder_expert_cases import DECODER_EXPERT_CASES
from defuser import convert_model




@pytest.mark.parametrize(("model_type", "family", "config_prefix", "class_name"), DECODER_EXPERT_CASES)
def test_public_conversion_preserves_routed_outputs(model_type, family, config_prefix, class_name):
    module = pytest.importorskip(f"transformers.models.{family}.modeling_{family}")
    root = nn.Module()
    root.config = AutoConfig.for_model(model_type)
    config = getattr(root.config, "text_config", root.config)
    config.hidden_size = 16
    config.moe_intermediate_size = 12
    config.intermediate_size = 12
    for key in ("n_routed_experts", "num_local_experts", "num_experts"):
        if hasattr(config, key):
            setattr(config, key, 3)
    config.num_experts_per_tok = 1 if model_type == "zaya" else 2
    config._experts_implementation = "eager"
    if hasattr(config, "swiglu_limit"):
        config.swiglu_limit = 1.25
    root.experts = getattr(module, class_name)(config)
    generator = torch.Generator().manual_seed(717)
    with torch.no_grad():
        for p in root.experts.parameters():
            p.normal_(generator=generator)
        hidden = torch.randn(6, 16, generator=generator)
        indices = torch.tensor([[0, 1], [2, 0], [1, 2], [1, 0], [2, 1], [0, 2]])[:, :config.num_experts_per_tok]
        weights = torch.rand(indices.shape, generator=generator)
        expected = root.experts(hidden, indices, weights)
        assert convert_model(root, cleanup_original=True)
        assert not hasattr(root.experts, "gate_up_proj")
        for i in range(3):
            expert = root.experts.get_submodule(str(i))
            assert all(isinstance(getattr(expert, proj), nn.Linear) for proj in ("gate_proj", "up_proj", "down_proj"))
        torch.testing.assert_close(root.experts(hidden, indices, weights), expected, rtol=1e-5, atol=1e-5)
