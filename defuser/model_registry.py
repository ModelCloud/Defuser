# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from enum import Enum

from transformers.core_model_loading import WeightConverter, WeightRenaming

from defuser.checkpoint_ops import OwnedChunk, SplitFusedExpertDownProj, SplitFusedExpertGateUpProj
from defuser.utils.common import MIN_SUPPORTED_TRANSFORMERS_VERSION


class PATCH(str, Enum):
    REPLACE_MODULE = "replace_module"
    EXPERTS_DEFUSE = "experts_defuse"


MODEL_CONFIG = {
    "aria_text": {"min_transformers_version": "5.25.1"},
    "axk1": {"min_transformers_version": "5.25.1"},
    "beam": {"min_transformers_version": "5.25.1"},
    "mellum": {"min_transformers_version": "5.25.1"},
    "afmoe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "transformers.models.afmoe.modeling_afmoe.AfmoeExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "axk2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "bailing_hybrid": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "transformers.models.bailing_hybrid.modeling_bailing_hybrid.BailingHybridExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "cohere2_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "dbrx": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "deepseek_v2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "deepseek_ocr2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "inkling_mm_model": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "inkling2_loop": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                # Inkling 2 Mini keeps routed experts as 3-D gate_up_proj /
                # down_proj parameters. Expand them into per-expert Linear
                # modules so quantizers can discover and quantize each expert.
                "module_class": "transformers.models.inkling2_loop.modeling_inkling2_loop.Inkling2LoopExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "deepseek_v3": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "deepseek_v32": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "deepseek_v4": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "dia": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "diffusion_gemma": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                # DiffusionGemma's fused experts need an instance-level
                # implementation after defusion so their per-expert Linear
                # leaves remain compatible with the upstream routing call.
                "module_class": (
                    "transformers.models.diffusion_gemma.modeling_diffusion_gemma."
                    "DiffusionGemmaTextExperts"
                ),
                "forward_impl": "linear_loop",
            }
        ],
    },
    "dots1": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "ernie4_5_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "ernie4_5_vl_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "exaone_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "flex_olmo": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "flint": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                # Flint keeps gate/up and down projections as 3-D expert
                # parameters. Expand them into per-expert Linear modules so
                # GPTQModel can discover and quantize every routed expert.
                "module_class": "transformers.models.flint.modeling_flint.FlintExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "glm": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "glm4": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "mixtral": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.mixtral.modeling_mixtral.MixtralSparseMoeBlock",
                "defuser.modeling.unfused_moe.mixtral.LinearMixtralSparseMoeBlock",
            )
        ],
        "checkpoint_mapping": [
            WeightRenaming(".block_sparse_moe.", ".mlp."),
            WeightRenaming(
                r".experts.(\d+).w1.weight", r".experts.\1.gate_proj.weight"
            ),
            WeightRenaming(
                r".experts.(\d+).w2.weight", r".experts.\1.down_proj.weight"
            ),
            WeightRenaming(r".experts.(\d+).w3.weight", r".experts.\1.up_proj.weight"),
            WeightConverter(
                source_patterns=".experts.gate_up_proj",
                target_patterns=[
                    ".experts.0.gate_proj.weight",
                    ".experts.0.up_proj.weight",
                ],
                operations=[SplitFusedExpertGateUpProj()],
            ),
            WeightConverter(
                source_patterns=".experts.down_proj",
                target_patterns=".experts.0.down_proj.weight",
                operations=[SplitFusedExpertDownProj()],
            ),
        ],
    },
    "qwen2_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.qwen2_moe.modeling_qwen2_moe.Qwen2MoeSparseMoeBlock",
                "defuser.modeling.unfused_moe.qwen2_moe.LinearQwen2MoeSparseMoeBlock",
            )
        ],
    },
    "qwen3_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        # structure path only replaces modeling structure
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock",
                "defuser.modeling.unfused_moe.qwen3_moe.LinearQwen3MoeSparseMoeBlock",
            )
        ],
    },
    "qwen3_5_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "qwen3_5_moe_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "qwen3_next": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.qwen3_next.modeling_qwen3_next.Qwen3NextSparseMoeBlock",
                "defuser.modeling.unfused_moe.qwen3_next.LinearQwen3NextSparseMoeBlock",
            )
        ],
    },
    "qwen3_omni_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeThinkerTextSparseMoeBlock",
                "defuser.modeling.unfused_moe.qwen3_omni_moe.LinearQwen3OmniMoeThinkerTextSparseMoeBlock",
            ),
            (
                "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeTalkerTextSparseMoeBlock",
                "defuser.modeling.unfused_moe.qwen3_omni_moe.LinearQwen3OmniMoeTalkerTextSparseMoeBlock",
            ),
        ],
    },
    "qwen4_exp": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "qwen4_exp_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "glm4_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.glm4_moe.modeling_glm4_moe.Glm4MoeMoE",
                "defuser.modeling.unfused_moe.glm4_moe.LinearGlm4MoeMoE",
            )
        ],
    },
    "glm4_moe_lite": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.glm4_moe_lite.modeling_glm4_moe_lite.Glm4MoeLiteMoE",
                "defuser.modeling.unfused_moe.glm4_moe_lite.LinearGlm4MoeLiteMoE",
            )
        ],
    },
    "glm4v": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.REPLACE_MODULE: [
            (
                "transformers.models.glm4v.modeling_glm4v.Glm4vTextMLP",
                "defuser.modeling.glm4v.LinearGlm4vTextMLP",
            )
        ],
        # Split HF checkpoints that still store `gate_up_proj` as one fused tensor.
        "checkpoint_mapping": [
            WeightConverter(
                source_patterns="mlp.gate_up_proj.weight",
                target_patterns=[
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                ],
                operations=[OwnedChunk(dim=0)],
            ),
        ],
    },
    "glm4v_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "glm4v_moe_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "glm_image": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "glm5_next": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "transformers.models.glm5_next.modeling_glm5_next.Glm5NextTextExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "glm_moe_dsa": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "glm_ocr": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "gpt_oss": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "granitemoe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "granitemoehybrid": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "granitemoe_swa": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "granitemoeshared": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "hunyuan_v1_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "hy_v3": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "jamba": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "jetmoe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    # Native Transformers MoE backbones whose fused 3-D expert tensors the
    # generic experts pass already splits. Registering them lets
    # ``convert_model()`` report the conversion instead of returning False and
    # leaving routed experts fused.
    "kimi_k25": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "kimi_linear": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "laguna": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "llama4": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "transformers.models.llama4.modeling_llama4.Llama4TextExperts",
                "forward_impl": "batched_input",
            }
        ],
    },
    "llama4_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "transformers.models.llama4.modeling_llama4.Llama4TextExperts",
                "forward_impl": "batched_input",
            }
        ],
    },
    "lfm2_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "longcat_flash": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "mimo_v2_flash": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "minimax": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "minimax_m2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "minimax_m3_vl": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "nemotron_h": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "olmoe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "phi3": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "phi4_multimodal": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "phimoe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "qwen3_vl_moe": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "solar_open": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "solar_open2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "unlimited_ocr": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "hy_v4": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "hy_v4_vl": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "hy_v4_vl_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "inkling2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "inkling2_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "inkling2_loop_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "minimax_m3_vl_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "dots3_note": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "dots3_note_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "inkling_text": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "zaya": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
    "zamba2": {
        "min_transformers_version": MIN_SUPPORTED_TRANSFORMERS_VERSION,
    },
}
