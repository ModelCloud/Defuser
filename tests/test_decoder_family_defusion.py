# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from defuser import convert_model


EXPERT_CONFIGS = {
    "aria_text": {"moe_num_experts": 2, "moe_topk": 2},
    "mellum": {"num_local_experts": 2, "num_experts_per_tok": 2, "head_dim": 8,
               "layer_types": ["full_attention"], "mlp_layer_types": ["sparse"]},
    "axk1": {"n_routed_experts": 2, "num_experts_per_tok": 2, "first_k_dense_replace": 0, "n_group": 1,
             "topk_group": 1, "q_lora_rank": 16, "kv_lora_rank": 16, "qk_rope_head_dim": 8,
             "qk_nope_head_dim": 8, "v_head_dim": 8},
    "beam": {"num_experts": 2, "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1, "head_dim": 8,
             "layer_types": ["full_attention"], "mlp_layer_types": ["sparse"]},
}


@pytest.mark.parametrize("family", EXPERT_CONFIGS)
def test_public_convert_preserves_routed_decoder(family):
    torch.manual_seed(63)
    config = AutoConfig.for_model(family, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                                  num_key_value_heads=4, intermediate_size=64, moe_intermediate_size=32,
                                  vocab_size=64, **EXPERT_CONFIGS[family])
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    experts = [(n, m) for n, m in model.named_modules() if isinstance(getattr(m, "gate_up_proj", None), torch.Tensor)
               and m.gate_up_proj.ndim == 3]
    assert len(experts) == 1
    ids = torch.tensor([[1, 3, 8, 7]])
    with torch.inference_mode():
        before = model(ids, use_cache=False).logits
        assert convert_model(model, cleanup_original=True)
        name, _ = experts[0]
        converted = model.get_submodule(name)
        for index in range(2):
            for leaf in ("gate_proj", "up_proj", "down_proj"):
                assert isinstance(converted.get_submodule(f"{index}.{leaf}"), torch.nn.Linear)
        assert "gate_up_proj" not in converted._parameters
        torch.testing.assert_close(model(ids, use_cache=False).logits, before, atol=2e-6, rtol=1e-5)
