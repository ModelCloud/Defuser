# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from importlib import import_module

import pytest
import torch

from decoder_expert_cases import DECODER_EXPERT_CASES
from defuser import convert_model, replace_fused_blocks
from defuser.model_registry import MODEL_CONFIG


def _load(module_path: str, attr_name: str):
    """Import one symbol lazily so the model case table stays readable."""
    return getattr(import_module(module_path), attr_name)


def _normalize_attr_value(obj, attr: str, value):
    """Preserve list-valued config fields when shrinking configs for meta tests."""
    current = getattr(obj, attr)
    if isinstance(current, list) and not isinstance(value, list):
        width = len(current) or 1
        return [value for _ in range(width)]
    return value


def _set_if_has(obj, **kwargs) -> None:
    """Apply overrides only to attributes exposed by the current config node."""
    for attr, value in kwargs.items():
        if hasattr(obj, attr):
            setattr(obj, attr, _normalize_attr_value(obj, attr, value))


def _mutate_common_config_tree(config, visited: set[int] | None = None) -> None:
    """Shrink nested configs recursively so meta-model construction stays lightweight."""
    if config is None or isinstance(config, (int, float, str, bool, list, tuple, dict)):
        return

    if visited is None:
        visited = set()
    if id(config) in visited:
        return
    visited.add(id(config))

    _set_if_has(
        config,
        vocab_size=128,
        hidden_size=64,
        hidden_dim=64,
        d_model=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        expert_ffn_hidden_size=32,
        ffn_hidden_size=128,
        num_hidden_layers=2,
        num_layers=2,
        n_layers=2,
        decoder_layers=2,
        encoder_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        num_heads=4,
        encoder_attention_heads=4,
        num_local_experts=4,
        num_experts=4,
        moe_num_experts=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        top_k=2,
        hidden_act="silu",
        activation="silu",
        activation_function="silu",
        mlp_hidden_act="silu",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        image_size=16,
        patch_size=4,
        num_channels=3,
        out_hidden_size=64,
        depth=1,
        num_position_embeddings=64,
        n_shared_experts=1,
        num_shared_experts=1,
        n_group=1,
        topk_group=1,
        use_bias=False,
        mlp_bias=False,
        add_bias_linear=False,
        zero_expert_num=1,
        adapter_rank=8,
        hybrid_layer_ids=[0],
        num_mem_blocks=1,
        dropout_rate=0.0,
        conv_chunksize=16,
        n_window=4,
        n_window_infer=4,
        max_source_positions=32,
        num_mel_bins=16,
        encoder_ffn_dim=128,
        output_dim=64,
        downsample_hidden_size=32,
        max_position_embeddings=64,
        initializer_range=0.02,
    )

    for attr in (
        "text_config",
        "vision_config",
        "audio_config",
        "decoder_config",
        "thinker_config",
        "talker_config",
        "language_config",
        "llm_config",
        "attn_config",
        "ffn_config",
        "code_predictor_config",
    ):
        _mutate_common_config_tree(getattr(config, attr, None), visited)

    thinker = getattr(config, "thinker_config", None)
    if thinker is not None:
        for attr in ("text_config", "vision_config", "audio_config"):
            _mutate_common_config_tree(getattr(thinker, attr, None), visited)

    talker = getattr(config, "talker_config", None)
    if talker is not None:
        for attr in ("text_config", "speech_config", "code_predictor_config"):
            _mutate_common_config_tree(getattr(talker, attr, None), visited)


def _build_model_config(case: dict):
    """Construct a small config tree for one registered public model type."""
    config_cls = _load(case["config_module"], case["config_class"])
    if case["model_type"] == "diffusion_gemma":
        # Unlike the generic cases, DiffusionGemma validates its nested text /
        # vision configs during construction; provide a minimal valid pair so
        # this registry test remains a meta-only structural check.
        return config_cls(
            text_config={
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 16,
                "global_head_dim": 16,
                "num_experts": 4,
                "top_k_experts": 1,
                "max_position_embeddings": 64,
                "sliding_window": 8,
                "layer_types": ["sliding_attention", "full_attention"],
                "use_bidirectional_attention": "vision",
            },
            vision_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "max_position_embeddings": 64,
                "patch_size": 4,
                "pooling_kernel_size": 1,
                "position_embedding_size": 16,
            },
            canvas_length=4,
            image_token_id=124,
            boi_token_id=125,
            eoi_token_id=126,
        )

    if case["model_type"] in {"dots3_note", "dots3_note_text"}:
        # The released config overrides head widths per layer. Construct an
        # explicit homogeneous tiny decoder so the structural test can resize it.
        tiny_text = {"per_layer_config": {}, "num_hidden_layers": 2, "mlp_layer_types": ["sparse", "sparse"]}
        if case["model_type"] == "dots3_note":
            text_cls = _load(case["config_module"], "Dots3NoteTextConfig")
            return config_cls(text_config=text_cls(**tiny_text))
        config = config_cls(**tiny_text)
    else:
        config = config_cls()
    _mutate_common_config_tree(config)

    model_type = case["model_type"]
    if model_type in {"beam", "mellum", "axk1"}:
        config.mlp_layer_types = ["sparse"] * config.num_hidden_layers
        config.layer_types = ["full_attention"] * config.num_hidden_layers
        if model_type == "axk1":
            config.first_k_dense_replace = 0
    elif model_type == "dbrx":
        config.max_seq_len = 64
        config.resid_pdrop = 0.0
        config.emb_pdrop = 0.0
        config.attn_config.kv_n_heads = 1
        config.attn_config.clip_qkv = None
        config.attn_config.rope_theta = 10000.0
        config.ffn_config.ffn_hidden_size = 128
        config.ffn_config.moe_num_experts = 4
        config.ffn_config.moe_top_k = 2
        config.ffn_config.ffn_act_fn = {"name": "silu"}
    elif model_type == "deepseek_v3":
        config.first_k_dense_replace = 0
    elif model_type == "bailing_hybrid":
        # The default config keeps the first layers dense, so the routed
        # experts would not be constructed. Force every tiny layer onto MoE.
        config.first_k_dense_replace = 0
        config.mlp_layer_types = ["sparse"] * config.num_hidden_layers
    elif model_type == "deepseek_v32":
        config.mlp_layer_types = ["sparse"] * config.num_hidden_layers
    elif model_type == "ernie4_5_vl_moe":
        config.text_config.moe_intermediate_size = [32, 32]
        config.text_config.rope_parameters = {
            "rope_theta": 10000.0,
            "rope_type": "default",
            "mrope_section": [2, 2, 4],
        }
    elif model_type == "glm4_moe":
        config.first_k_dense_replace = -1
    elif model_type == "glm5_next":
        config.text_config.mlp_layer_types = ["sparse"] * config.text_config.num_hidden_layers
    elif model_type == "glm_moe_dsa":
        config.mlp_layer_types = ["sparse"] * config.num_hidden_layers
    elif model_type == "granitemoehybrid":
        # Keep this meta-structure test on the attention path. The mamba path
        # lazy-loads optional hub kernels during construction, which is outside
        # the Defuser behavior being validated here.
        config.layer_types = ["attention", "attention"]
        config.shared_intermediate_size = 64
        config.mamba_n_heads = 8
    elif model_type == "granitemoe_swa":
        config.layer_types = ["full_attention", "sliding_attention"]
        config.shared_intermediate_size = 32
    elif model_type == "jamba":
        # Keep this meta-structure test on the attention path. The mamba path
        # lazy-loads optional hub kernels during construction, which is outside
        # the Defuser behavior being validated here.
        config.attn_layer_period = 1
        config.attn_layer_offset = 0
        config.expert_layer_period = 1
        config.expert_layer_offset = 0
    elif model_type == "lfm2_moe":
        config.layer_types = ["full_attention", "short_conv"]
        config.num_dense_layers = 0
    elif model_type == "kimi_k25":
        # The DeepSeek-V3 text backbone starts with dense layers; force every
        # tiny layer onto the routed-expert path.
        config.text_config.first_k_dense_replace = 0
    elif model_type == "kimi_linear":
        config.mlp_layer_types = ["sparse"] * config.num_hidden_layers
    elif model_type == "mimo_v2_flash":
        config.mlp_layer_types = ["dense", "sparse"]
    elif model_type == "unlimited_ocr":
        config.text_config.mlp_layer_types = ["sparse"] * config.text_config.num_hidden_layers
    elif model_type == "laguna":
        config.layer_types = ["full_attention"] * config.num_hidden_layers
        config.mlp_layer_types = ["dense"] + ["sparse"] * (config.num_hidden_layers - 1)
        config.num_attention_heads_per_layer = [config.num_attention_heads] * config.num_hidden_layers
    elif model_type == "nemotron_h":
        # Keep this meta-structure test on MoE blocks. Mamba blocks lazy-load
        # optional hub kernels during construction, which is outside the
        # Defuser behavior being validated here.
        config.layers_block_type = ["moe"] * config.num_hidden_layers
    elif model_type == "qwen3_omni_moe":
        config.enable_audio_output = True
        config.talker_config.spatial_merge_size = 2
        config.talker_config.thinker_hidden_size = 64
        config.talker_config.text_config.shared_expert_intermediate_size = 32
        code_predictor = getattr(config.talker_config, "code_predictor_config", None)
        _set_if_has(
            code_predictor,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=16,
        )
    elif model_type == "zamba2":
        # Zamba2 always constructs Mamba layers, even for hybrid blocks. Keep
        # the optional hub kernels disabled while preserving hybrid MLP targets.
        config.use_mamba_kernels = False
        config.layers_block_type = ["hybrid"] * config.num_hidden_layers
        config.hybrid_layer_ids = list(range(config.num_hidden_layers))

    return config


def _find_module_hits(model, class_paths: tuple[str, ...]) -> list[tuple[str, str]]:
    """Collect modules whose class path matches one of the expected targets."""
    hits = []
    wanted = set(class_paths)
    for name, module in model.named_modules():
        class_path = f"{module.__class__.__module__}.{module.__class__.__name__}"
        if class_path in wanted:
            hits.append((name, class_path))
    return hits


def _assert_meta_parameters(module) -> None:
    """Assert that one module keeps all of its parameters on meta."""
    for _, param in module.named_parameters(recurse=True):
        assert param.is_meta


def _assert_all_model_parameters_meta(model) -> None:
    """Assert that conversion does not materialize weights during meta tests."""
    for _, param in model.named_parameters():
        assert param.is_meta


def _validate_defused_module(case: dict, module) -> None:
    """Run the case-specific structural checks on one converted module."""
    kind = case["validator"]

    if kind == "experts":
        assert hasattr(module, "0")
        expert0 = getattr(module, "0")
        assert hasattr(expert0, "gate_proj")
        assert hasattr(expert0, "up_proj")
        assert hasattr(expert0, "down_proj")
        assert not hasattr(module, "gate_up_proj")
        _assert_meta_parameters(expert0)
        return

    if kind == "nongated_experts":
        assert hasattr(module, "0")
        expert0 = getattr(module, "0")
        assert hasattr(expert0, "up_proj")
        assert hasattr(expert0, "down_proj")
        assert not hasattr(expert0, "gate_proj")
        _assert_meta_parameters(expert0)
        return

    if kind == "parallel":
        assert hasattr(module, "0")
        assert hasattr(getattr(module, "0"), "linear")
        assert not hasattr(module, "weight")
        _assert_meta_parameters(getattr(module, "0"))
        return

    if kind == "dense_split":
        assert hasattr(module, "gate_proj")
        assert hasattr(module, "up_proj")
        assert hasattr(module, "down_proj")
        assert not hasattr(module, "gate_up_proj")
        _assert_meta_parameters(module)
        return

    if kind == "longcat":
        assert hasattr(module, "0")
        assert hasattr(getattr(module, "0"), "gate_proj")
        assert not hasattr(module, "gate_up_proj")
        if hasattr(module, "total_experts"):
            assert any(hasattr(getattr(module, str(idx)), "identity") for idx in range(module.total_experts))
        else:
            assert module.num_experts == module.config.n_routed_experts
            assert not hasattr(module, str(module.num_experts))
        _assert_meta_parameters(getattr(module, "0"))
        return

    if kind == "sparse_block":
        expert0 = module.experts[0]
        assert hasattr(expert0, "gate_proj")
        assert hasattr(expert0, "up_proj")
        assert hasattr(expert0, "down_proj")
        assert not hasattr(module.experts, "gate_up_proj")
        _assert_meta_parameters(expert0)
        return

    raise AssertionError(f"Unsupported validator kind: {kind}")


META_MODEL_CASES = [
    {
        "model_type": "aria_text",
        "mode": "convert",
        "model_module": "transformers.models.aria.modeling_aria",
        "model_class": "AriaTextForCausalLM",
        "config_module": "transformers.models.aria.configuration_aria",
        "config_class": "AriaTextConfig",
        "target_class_paths": ("transformers.models.aria.modeling_aria.AriaExperts",),
        "validator": "experts",
    },
    {
        "model_type": "axk1",
        "mode": "convert",
        "model_module": "transformers.models.axk1.modeling_axk1",
        "model_class": "AXK1ForCausalLM",
        "config_module": "transformers.models.axk1.configuration_axk1",
        "config_class": "AXK1Config",
        "target_class_paths": ("transformers.models.axk1.modeling_axk1.AXK1Experts",),
        "validator": "experts",
    },
    {
        "model_type": "beam",
        "mode": "convert",
        "model_module": "transformers.models.beam.modeling_beam",
        "model_class": "BeamForCausalLM",
        "config_module": "transformers.models.beam.configuration_beam",
        "config_class": "BeamConfig",
        "target_class_paths": ("transformers.models.beam.modeling_beam.BeamExperts",),
        "validator": "experts",
    },
    {
        "model_type": "mellum",
        "mode": "convert",
        "model_module": "transformers.models.mellum.modeling_mellum",
        "model_class": "MellumForCausalLM",
        "config_module": "transformers.models.mellum.configuration_mellum",
        "config_class": "MellumConfig",
        "target_class_paths": ("transformers.models.mellum.modeling_mellum.MellumExperts",),
        "validator": "experts",
    },
    {
        "model_type": "afmoe",
        "mode": "convert",
        "model_module": "transformers.models.afmoe.modeling_afmoe",
        "model_class": "AfmoeForCausalLM",
        "config_module": "transformers.models.afmoe.configuration_afmoe",
        "config_class": "AfmoeConfig",
        "target_class_paths": ("transformers.models.afmoe.modeling_afmoe.AfmoeExperts",),
        "validator": "experts",
    },
    {
        "model_type": "bailing_hybrid",
        "mode": "convert",
        "model_module": "transformers.models.bailing_hybrid.modeling_bailing_hybrid",
        "model_class": "BailingHybridForCausalLM",
        "config_module": "transformers.models.bailing_hybrid.configuration_bailing_hybrid",
        "config_class": "BailingHybridConfig",
        "target_class_paths": (
            "transformers.models.bailing_hybrid.modeling_bailing_hybrid.BailingHybridExperts",
        ),
        "validator": "experts",
    },
    {
        "model_type": "axk2",
        "mode": "convert",
        "model_module": "transformers.models.axk2.modeling_axk2",
        "model_class": "AXK2ForCausalLM",
        "config_module": "transformers.models.axk2.configuration_axk2",
        "config_class": "AXK2Config",
        "target_class_paths": ("transformers.models.axk2.modeling_axk2.AXK2Experts",),
        "validator": "experts",
        "min_targets": 1,
    },
    {
        "model_type": "dbrx",
        "mode": "convert",
        "model_module": "transformers.models.dbrx.modeling_dbrx",
        "model_class": "DbrxForCausalLM",
        "config_module": "transformers.models.dbrx.configuration_dbrx",
        "config_class": "DbrxConfig",
        "target_class_paths": ("transformers.models.dbrx.modeling_dbrx.DbrxExperts",),
        "validator": "experts",
    },
    {
        "model_type": "deepseek_v2",
        "mode": "convert",
        "model_module": "transformers.models.deepseek_v2.modeling_deepseek_v2",
        "model_class": "DeepseekV2ForCausalLM",
        "config_module": "transformers.models.deepseek_v2.configuration_deepseek_v2",
        "config_class": "DeepseekV2Config",
        "target_class_paths": ("transformers.models.deepseek_v2.modeling_deepseek_v2.DeepseekV2Experts",),
        "validator": "experts",
    },
    {
        "model_type": "deepseek_v3",
        "mode": "convert",
        "model_module": "transformers.models.deepseek_v3.modeling_deepseek_v3",
        "model_class": "DeepseekV3ForCausalLM",
        "config_module": "transformers.models.deepseek_v3.configuration_deepseek_v3",
        "config_class": "DeepseekV3Config",
        "target_class_paths": ("transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3NaiveMoe",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "deepseek_v32",
        "mode": "convert",
        "model_module": "transformers.models.deepseek_v32.modeling_deepseek_v32",
        "model_class": "DeepseekV32ForCausalLM",
        "config_module": "transformers.models.deepseek_v32.configuration_deepseek_v32",
        "config_class": "DeepseekV32Config",
        "target_class_paths": (
            "transformers.models.deepseek_v32.modeling_deepseek_v32.DeepseekV32Experts",
        ),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "deepseek_v4",
        "mode": "convert",
        "model_module": "transformers.models.deepseek_v4.modeling_deepseek_v4",
        "model_class": "DeepseekV4ForCausalLM",
        "config_module": "transformers.models.deepseek_v4.configuration_deepseek_v4",
        "config_class": "DeepseekV4Config",
        "target_class_paths": ("transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4Experts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "dia",
        "mode": "convert",
        "model_module": "transformers.models.dia.modeling_dia",
        "model_class": "DiaForConditionalGeneration",
        "config_module": "transformers.models.dia.configuration_dia",
        "config_class": "DiaConfig",
        "target_class_paths": ("transformers.models.dia.modeling_dia.DiaMLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "dots1",
        "mode": "convert",
        "model_module": "transformers.models.dots1.modeling_dots1",
        "model_class": "Dots1ForCausalLM",
        "config_module": "transformers.models.dots1.configuration_dots1",
        "config_class": "Dots1Config",
        "target_class_paths": ("transformers.models.dots1.modeling_dots1.Dots1NaiveMoe",),
        "validator": "experts",
    },
    {
        "model_type": "diffusion_gemma",
        "mode": "convert",
        "model_module": "transformers.models.diffusion_gemma.modeling_diffusion_gemma",
        "model_class": "DiffusionGemmaForBlockDiffusion",
        "config_module": "transformers.models.diffusion_gemma.configuration_diffusion_gemma",
        "config_class": "DiffusionGemmaConfig",
        "target_class_paths": (
            "transformers.models.diffusion_gemma.modeling_diffusion_gemma.DiffusionGemmaTextExperts",
        ),
        "validator": "experts",
        # There are separate experts blocks in the encoder and decoder; seeing
        # both ensures the declarative class-path patch is applied everywhere.
        "min_targets": 2,
    },
    {
        "model_type": "ernie4_5_moe",
        "mode": "convert",
        "model_module": "transformers.models.ernie4_5_moe.modeling_ernie4_5_moe",
        "model_class": "Ernie4_5_MoeForCausalLM",
        "config_module": "transformers.models.ernie4_5_moe.configuration_ernie4_5_moe",
        "config_class": "Ernie4_5_MoeConfig",
        "target_class_paths": ("transformers.models.ernie4_5_moe.modeling_ernie4_5_moe.Ernie4_5_MoeExperts",),
        "validator": "experts",
    },
    {
        "model_type": "ernie4_5_vl_moe",
        "mode": "convert",
        "model_module": "transformers.models.ernie4_5_vl_moe.modeling_ernie4_5_vl_moe",
        "model_class": "Ernie4_5_VLMoeForConditionalGeneration",
        "config_module": "transformers.models.ernie4_5_vl_moe.configuration_ernie4_5_vl_moe",
        "config_class": "Ernie4_5_VLMoeConfig",
        "target_class_paths": (
            "transformers.models.ernie4_5_vl_moe.modeling_ernie4_5_vl_moe.Ernie4_5_VLMoeMoeExperts",
        ),
        "validator": "experts",
    },
    {
        "model_type": "exaone_moe",
        "mode": "convert",
        "model_module": "transformers.models.exaone_moe.modeling_exaone_moe",
        "model_class": "ExaoneMoeForCausalLM",
        "config_module": "transformers.models.exaone_moe.configuration_exaone_moe",
        "config_class": "ExaoneMoeConfig",
        "target_class_paths": ("transformers.models.exaone_moe.modeling_exaone_moe.ExaoneMoeExperts",),
        "validator": "experts",
    },
    {
        "model_type": "flex_olmo",
        "mode": "convert",
        "model_module": "transformers.models.flex_olmo.modeling_flex_olmo",
        "model_class": "FlexOlmoForCausalLM",
        "config_module": "transformers.models.flex_olmo.configuration_flex_olmo",
        "config_class": "FlexOlmoConfig",
        "target_class_paths": ("transformers.models.flex_olmo.modeling_flex_olmo.FlexOlmoExperts",),
        "validator": "experts",
    },
    {
        "model_type": "glm",
        "mode": "convert",
        "model_module": "transformers.models.glm.modeling_glm",
        "model_class": "GlmForCausalLM",
        "config_module": "transformers.models.glm.configuration_glm",
        "config_class": "GlmConfig",
        "target_class_paths": ("transformers.models.glm.modeling_glm.GlmMLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "glm4",
        "mode": "convert",
        "model_module": "transformers.models.glm4.modeling_glm4",
        "model_class": "Glm4ForCausalLM",
        "config_module": "transformers.models.glm4.configuration_glm4",
        "config_class": "Glm4Config",
        "target_class_paths": ("transformers.models.glm4.modeling_glm4.Glm4MLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "glm4_moe",
        "mode": "replace",
        "model_module": "transformers.models.glm4_moe.modeling_glm4_moe",
        "model_class": "Glm4MoeForCausalLM",
        "config_module": "transformers.models.glm4_moe.configuration_glm4_moe",
        "config_class": "Glm4MoeConfig",
        "target_class_paths": ("defuser.modeling.unfused_moe.glm4_moe.LinearGlm4MoeMoE",),
        "validator": "sparse_block",
    },
    {
        "model_type": "glm4_moe_lite",
        "mode": "replace",
        "model_module": "transformers.models.glm4_moe_lite.modeling_glm4_moe_lite",
        "model_class": "Glm4MoeLiteForCausalLM",
        "config_module": "transformers.models.glm4_moe_lite.configuration_glm4_moe_lite",
        "config_class": "Glm4MoeLiteConfig",
        "target_class_paths": ("defuser.modeling.unfused_moe.glm4_moe_lite.LinearGlm4MoeLiteMoE",),
        "validator": "sparse_block",
    },
    {
        "model_type": "glm4v",
        "mode": "replace",
        "model_module": "transformers.models.glm4v.modeling_glm4v",
        "model_class": "Glm4vForConditionalGeneration",
        "config_module": "transformers.models.glm4v.configuration_glm4v",
        "config_class": "Glm4vConfig",
        "target_class_paths": ("defuser.modeling.glm4v.LinearGlm4vTextMLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "glm4v_moe",
        "mode": "convert",
        "model_module": "transformers.models.glm4v_moe.modeling_glm4v_moe",
        "model_class": "Glm4vMoeForConditionalGeneration",
        "config_module": "transformers.models.glm4v_moe.configuration_glm4v_moe",
        "config_class": "Glm4vMoeConfig",
        "target_class_paths": ("transformers.models.glm4v_moe.modeling_glm4v_moe.Glm4vMoeTextNaiveMoe",),
        "validator": "experts",
    },
    {
        "model_type": "glm_image",
        "mode": "convert",
        "model_module": "transformers.models.glm_image.modeling_glm_image",
        "model_class": "GlmImageForConditionalGeneration",
        "config_module": "transformers.models.glm_image.configuration_glm_image",
        "config_class": "GlmImageConfig",
        "target_class_paths": ("transformers.models.glm_image.modeling_glm_image.GlmImageTextMLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "glm5_next",
        "mode": "convert",
        "model_module": "transformers.models.glm5_next.modeling_glm5_next",
        "model_class": "Glm5NextForConditionalGeneration",
        "config_module": "transformers.models.glm5_next.configuration_glm5_next",
        "config_class": "Glm5NextConfig",
        "target_class_paths": (
            "transformers.models.glm5_next.modeling_glm5_next.Glm5NextTextExperts",
        ),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "glm_moe_dsa",
        "mode": "convert",
        "model_module": "transformers.models.glm_moe_dsa.modeling_glm_moe_dsa",
        "model_class": "GlmMoeDsaForCausalLM",
        "config_module": "transformers.models.glm_moe_dsa.configuration_glm_moe_dsa",
        "config_class": "GlmMoeDsaConfig",
        "target_class_paths": ("transformers.models.glm_moe_dsa.modeling_glm_moe_dsa.GlmMoeDsaNaiveMoe",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "glm_ocr",
        "mode": "convert",
        "model_module": "transformers.models.glm_ocr.modeling_glm_ocr",
        "model_class": "GlmOcrForConditionalGeneration",
        "config_module": "transformers.models.glm_ocr.configuration_glm_ocr",
        "config_class": "GlmOcrConfig",
        "target_class_paths": ("transformers.models.glm_ocr.modeling_glm_ocr.GlmOcrTextMLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "gpt_oss",
        "mode": "convert",
        "model_module": "transformers.models.gpt_oss.modeling_gpt_oss",
        "model_class": "GptOssForCausalLM",
        "config_module": "transformers.models.gpt_oss.configuration_gpt_oss",
        "config_class": "GptOssConfig",
        "target_class_paths": ("transformers.models.gpt_oss.modeling_gpt_oss.GptOssExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "granitemoe",
        "mode": "convert",
        "model_module": "transformers.models.granitemoe.modeling_granitemoe",
        "model_class": "GraniteMoeForCausalLM",
        "config_module": "transformers.models.granitemoe.configuration_granitemoe",
        "config_class": "GraniteMoeConfig",
        "target_class_paths": ("transformers.models.granitemoe.modeling_granitemoe.GraniteMoeParallelExperts",),
        "validator": "parallel",
        "min_targets": 4,
    },
    {
        "model_type": "granitemoehybrid",
        "mode": "convert",
        "model_module": "transformers.models.granitemoehybrid.modeling_granitemoehybrid",
        "model_class": "GraniteMoeHybridForCausalLM",
        "config_module": "transformers.models.granitemoehybrid.configuration_granitemoehybrid",
        "config_class": "GraniteMoeHybridConfig",
        "target_class_paths": (
            "transformers.models.granitemoehybrid.modeling_granitemoehybrid.GraniteMoeHybridParallelExperts",
        ),
        "validator": "parallel",
        "min_targets": 4,
    },
    {
        "model_type": "granitemoe_swa",
        "mode": "convert",
        "model_module": "transformers.models.granitemoe_swa.modeling_granitemoe_swa",
        "model_class": "GraniteMoeSWAForCausalLM",
        "config_module": "transformers.models.granitemoe_swa.configuration_granitemoe_swa",
        "config_class": "GraniteMoeSWAConfig",
        "target_class_paths": ("transformers.models.granitemoe_swa.modeling_granitemoe_swa.GraniteMoeSWAExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "granitemoeshared",
        "mode": "convert",
        "model_module": "transformers.models.granitemoeshared.modeling_granitemoeshared",
        "model_class": "GraniteMoeSharedForCausalLM",
        "config_module": "transformers.models.granitemoeshared.configuration_granitemoeshared",
        "config_class": "GraniteMoeSharedConfig",
        "target_class_paths": (
            "transformers.models.granitemoeshared.modeling_granitemoeshared.GraniteMoeSharedParallelExperts",
        ),
        "validator": "parallel",
        "min_targets": 4,
    },
    {
        "model_type": "hunyuan_v1_moe",
        "mode": "convert",
        "model_module": "transformers.models.hunyuan_v1_moe.modeling_hunyuan_v1_moe",
        "model_class": "HunYuanMoEV1ForCausalLM",
        "config_module": "transformers.models.hunyuan_v1_moe.configuration_hunyuan_v1_moe",
        "config_class": "HunYuanMoEV1Config",
        "target_class_paths": ("transformers.models.hunyuan_v1_moe.modeling_hunyuan_v1_moe.HunYuanMoEV1Experts",),
        "validator": "experts",
    },
    {
        "model_type": "jamba",
        "mode": "convert",
        "model_module": "transformers.models.jamba.modeling_jamba",
        "model_class": "JambaForCausalLM",
        "config_module": "transformers.models.jamba.configuration_jamba",
        "config_class": "JambaConfig",
        "target_class_paths": ("transformers.models.jamba.modeling_jamba.JambaExperts",),
        "validator": "experts",
    },
    {
        "model_type": "jetmoe",
        "mode": "convert",
        "model_module": "transformers.models.jetmoe.modeling_jetmoe",
        "model_class": "JetMoeForCausalLM",
        "config_module": "transformers.models.jetmoe.configuration_jetmoe",
        "config_class": "JetMoeConfig",
        "target_class_paths": ("transformers.models.jetmoe.modeling_jetmoe.JetMoeParallelExperts",),
        "validator": "parallel",
        "min_targets": 4,
    },
    {
        "model_type": "kimi_k25",
        "mode": "convert",
        "model_module": "transformers.models.kimi_k25.modeling_kimi_k25",
        "model_class": "Kimi_K25ForConditionalGeneration",
        "config_module": "transformers.models.kimi_k25.configuration_kimi_k25",
        "config_class": "Kimi_K25Config",
        "target_class_paths": ("transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3Experts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "kimi_linear",
        "mode": "convert",
        "model_module": "transformers.models.kimi_linear.modeling_kimi_linear",
        "model_class": "KimiLinearForCausalLM",
        "config_module": "transformers.models.kimi_linear.configuration_kimi_linear",
        "config_class": "KimiLinearConfig",
        "target_class_paths": ("transformers.models.kimi_linear.modeling_kimi_linear.KimiLinearExperts",),
        "validator": "experts",
    },
    {
        "model_type": "laguna",
        "mode": "convert",
        "model_module": "transformers.models.laguna.modeling_laguna",
        "model_class": "LagunaForCausalLM",
        "config_module": "transformers.models.laguna.configuration_laguna",
        "config_class": "LagunaConfig",
        "target_class_paths": ("transformers.models.laguna.modeling_laguna.LagunaExperts",),
        "validator": "experts",
    },
    {
        "model_type": "lfm2_moe",
        "mode": "convert",
        "model_module": "transformers.models.lfm2_moe.modeling_lfm2_moe",
        "model_class": "Lfm2MoeForCausalLM",
        "config_module": "transformers.models.lfm2_moe.configuration_lfm2_moe",
        "config_class": "Lfm2MoeConfig",
        "target_class_paths": ("transformers.models.lfm2_moe.modeling_lfm2_moe.Lfm2MoeExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "llama4",
        "mode": "convert",
        "model_module": "transformers.models.llama4.modeling_llama4",
        "model_class": "Llama4ForConditionalGeneration",
        "config_module": "transformers.models.llama4.configuration_llama4",
        "config_class": "Llama4Config",
        "target_class_paths": ("transformers.models.llama4.modeling_llama4.Llama4TextExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "longcat_flash",
        "mode": "convert",
        "model_module": "transformers.models.longcat_flash.modeling_longcat_flash",
        "model_class": "LongcatFlashForCausalLM",
        "config_module": "transformers.models.longcat_flash.configuration_longcat_flash",
        "config_class": "LongcatFlashConfig",
        "target_class_paths": ("transformers.models.longcat_flash.modeling_longcat_flash.LongcatFlashExperts",),
        "validator": "longcat",
        "min_targets": 2,
    },
    {
        "model_type": "mimo_v2_flash",
        "mode": "convert",
        "model_module": "transformers.models.mimo_v2_flash.modeling_mimo_v2_flash",
        "model_class": "MiMoV2FlashForCausalLM",
        "config_module": "transformers.models.mimo_v2_flash.configuration_mimo_v2_flash",
        "config_class": "MiMoV2FlashConfig",
        "target_class_paths": ("transformers.models.mimo_v2_flash.modeling_mimo_v2_flash.MiMoV2FlashExperts",),
        "validator": "experts",
    },
    {
        "model_type": "minimax",
        "mode": "convert",
        "model_module": "transformers.models.minimax.modeling_minimax",
        "model_class": "MiniMaxForCausalLM",
        "config_module": "transformers.models.minimax.configuration_minimax",
        "config_class": "MiniMaxConfig",
        "target_class_paths": ("transformers.models.minimax.modeling_minimax.MiniMaxExperts",),
        "validator": "experts",
    },
    {
        "model_type": "minimax_m2",
        "mode": "convert",
        "model_module": "transformers.models.minimax_m2.modeling_minimax_m2",
        "model_class": "MiniMaxM2ForCausalLM",
        "config_module": "transformers.models.minimax_m2.configuration_minimax_m2",
        "config_class": "MiniMaxM2Config",
        "target_class_paths": ("transformers.models.minimax_m2.modeling_minimax_m2.MiniMaxM2Experts",),
        "validator": "experts",
    },
    {
        "model_type": "mixtral",
        "mode": "replace",
        "model_module": "transformers.models.mixtral.modeling_mixtral",
        "model_class": "MixtralForCausalLM",
        "config_module": "transformers.models.mixtral.configuration_mixtral",
        "config_class": "MixtralConfig",
        "target_class_paths": ("defuser.modeling.unfused_moe.mixtral.LinearMixtralSparseMoeBlock",),
        "validator": "sparse_block",
    },
    {
        "model_type": "nemotron_h",
        "mode": "convert",
        "model_module": "transformers.models.nemotron_h.modeling_nemotron_h",
        "model_class": "NemotronHForCausalLM",
        "config_module": "transformers.models.nemotron_h.configuration_nemotron_h",
        "config_class": "NemotronHConfig",
        "target_class_paths": ("transformers.models.nemotron_h.modeling_nemotron_h.NemotronHExperts",),
        "validator": "nongated_experts",
        "min_targets": 2,
    },
    {
        "model_type": "olmoe",
        "mode": "convert",
        "model_module": "transformers.models.olmoe.modeling_olmoe",
        "model_class": "OlmoeForCausalLM",
        "config_module": "transformers.models.olmoe.configuration_olmoe",
        "config_class": "OlmoeConfig",
        "target_class_paths": ("transformers.models.olmoe.modeling_olmoe.OlmoeExperts",),
        "validator": "experts",
    },
    {
        "model_type": "phi3",
        "mode": "convert",
        "model_module": "transformers.models.phi3.modeling_phi3",
        "model_class": "Phi3ForCausalLM",
        "config_module": "transformers.models.phi3.configuration_phi3",
        "config_class": "Phi3Config",
        "target_class_paths": ("transformers.models.phi3.modeling_phi3.Phi3MLP",),
        "validator": "dense_split",
    },
    {
        "model_type": "phi4_multimodal",
        "mode": "convert",
        "model_module": "transformers.models.phi4_multimodal.modeling_phi4_multimodal",
        "model_class": "Phi4MultimodalForCausalLM",
        "config_module": "transformers.models.phi4_multimodal.configuration_phi4_multimodal",
        "config_class": "Phi4MultimodalConfig",
        "target_class_paths": (
            "transformers.models.phi4_multimodal.modeling_phi4_multimodal.Phi4MultimodalMLP",
            "transformers.models.phi4_multimodal.modeling_phi4_multimodal.Phi4MultimodalAudioMLP",
        ),
        "validator": "dense_split",
        "min_targets": 4,
    },
    {
        "model_type": "phimoe",
        "mode": "convert",
        "model_module": "transformers.models.phimoe.modeling_phimoe",
        "model_class": "PhimoeForCausalLM",
        "config_module": "transformers.models.phimoe.configuration_phimoe",
        "config_class": "PhimoeConfig",
        "target_class_paths": ("transformers.models.phimoe.modeling_phimoe.PhimoeExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "qwen2_moe",
        "mode": "replace",
        "model_module": "transformers.models.qwen2_moe.modeling_qwen2_moe",
        "model_class": "Qwen2MoeForCausalLM",
        "config_module": "transformers.models.qwen2_moe.configuration_qwen2_moe",
        "config_class": "Qwen2MoeConfig",
        "target_class_paths": ("defuser.modeling.unfused_moe.qwen2_moe.LinearQwen2MoeSparseMoeBlock",),
        "validator": "sparse_block",
    },
    {
        "model_type": "qwen3_5_moe",
        "mode": "convert",
        "model_module": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "model_class": "Qwen3_5MoeForConditionalGeneration",
        "config_module": "transformers.models.qwen3_5_moe.configuration_qwen3_5_moe",
        "config_class": "Qwen3_5MoeConfig",
        "target_class_paths": ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "qwen4_exp",
        "mode": "convert",
        "model_module": "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "model_class": "Qwen4ExpForConditionalGeneration",
        "config_module": "transformers.models.qwen4_exp.configuration_qwen4_exp",
        "config_class": "Qwen4ExpConfig",
        "target_class_paths": ("transformers.models.qwen4_exp.modeling_qwen4_exp.Qwen4ExpTextExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "qwen4_exp_text",
        "mode": "convert",
        "model_module": "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "model_class": "Qwen4ExpForCausalLM",
        "config_module": "transformers.models.qwen4_exp.configuration_qwen4_exp",
        "config_class": "Qwen4ExpTextConfig",
        "target_class_paths": ("transformers.models.qwen4_exp.modeling_qwen4_exp.Qwen4ExpTextExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "qwen3_moe",
        "mode": "replace",
        "model_module": "transformers.models.qwen3_moe.modeling_qwen3_moe",
        "model_class": "Qwen3MoeForCausalLM",
        "config_module": "transformers.models.qwen3_moe.configuration_qwen3_moe",
        "config_class": "Qwen3MoeConfig",
        "target_class_paths": ("defuser.modeling.unfused_moe.qwen3_moe.LinearQwen3MoeSparseMoeBlock",),
        "validator": "sparse_block",
    },
    {
        "model_type": "qwen3_next",
        "mode": "replace",
        "model_module": "transformers.models.qwen3_next.modeling_qwen3_next",
        "model_class": "Qwen3NextForCausalLM",
        "config_module": "transformers.models.qwen3_next.configuration_qwen3_next",
        "config_class": "Qwen3NextConfig",
        "target_class_paths": ("defuser.modeling.unfused_moe.qwen3_next.LinearQwen3NextSparseMoeBlock",),
        "validator": "sparse_block",
    },
    {
        "model_type": "qwen3_omni_moe",
        "mode": "replace",
        "model_module": "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe",
        "model_class": "Qwen3OmniMoeForConditionalGeneration",
        "config_module": "transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe",
        "config_class": "Qwen3OmniMoeConfig",
        "target_class_paths": (
            "defuser.modeling.unfused_moe.qwen3_omni_moe.LinearQwen3OmniMoeThinkerTextSparseMoeBlock",
            "defuser.modeling.unfused_moe.qwen3_omni_moe.LinearQwen3OmniMoeTalkerTextSparseMoeBlock",
        ),
        "validator": "sparse_block",
        "min_targets": 2,
    },
    {
        "model_type": "qwen3_vl_moe",
        "mode": "convert",
        "model_module": "transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe",
        "model_class": "Qwen3VLMoeForConditionalGeneration",
        "config_module": "transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe",
        "config_class": "Qwen3VLMoeConfig",
        "target_class_paths": ("transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeTextExperts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "solar_open",
        "mode": "convert",
        "model_module": "transformers.models.solar_open.modeling_solar_open",
        "model_class": "SolarOpenForCausalLM",
        "config_module": "transformers.models.solar_open.configuration_solar_open",
        "config_class": "SolarOpenConfig",
        "target_class_paths": ("transformers.models.solar_open.modeling_solar_open.SolarOpenNaiveMoe",),
        "validator": "experts",
    },
    {
        "model_type": "solar_open2",
        "mode": "convert",
        "model_module": "transformers.models.solar_open2.modeling_solar_open2",
        "model_class": "SolarOpen2ForCausalLM",
        "config_module": "transformers.models.solar_open2.configuration_solar_open2",
        "config_class": "SolarOpen2Config",
        "target_class_paths": ("transformers.models.solar_open2.modeling_solar_open2.SolarOpen2Experts",),
        "validator": "experts",
        "min_targets": 2,
    },
    {
        "model_type": "unlimited_ocr",
        "mode": "convert",
        "model_module": "transformers.models.unlimited_ocr.modeling_unlimited_ocr",
        "model_class": "UnlimitedOcrForConditionalGeneration",
        "config_module": "transformers.models.unlimited_ocr.configuration_unlimited_ocr",
        "config_class": "UnlimitedOcrConfig",
        "target_class_paths": ("transformers.models.unlimited_ocr.modeling_unlimited_ocr.UnlimitedOcrTextExperts",),
        "validator": "experts",
    },
    {
        "model_type": "zamba2",
        "mode": "convert",
        "model_module": "transformers.models.zamba2.modeling_zamba2",
        "model_class": "Zamba2ForCausalLM",
        "config_module": "transformers.models.zamba2.configuration_zamba2",
        "config_class": "Zamba2Config",
        "target_class_paths": ("transformers.models.zamba2.modeling_zamba2.Zamba2MLP",),
        "validator": "dense_split",
    },
]


for model_type, family, name, experts in DECODER_EXPERT_CASES:
    family_module = f"transformers.models.{family}"
    model_module = f"{family_module}.modeling_{family}"
    META_MODEL_CASES.append({
        "model_type": model_type,
        "mode": "convert",
        "model_module": model_module,
        "model_class": name + "Model",
        "config_module": f"{family_module}.configuration_{family}",
        "config_class": name + "Config",
        "target_class_paths": (f"{model_module}.{experts}",),
        "validator": "experts",
    })


def test_meta_model_cases_cover_registered_public_models():
    """Meta-model coverage should stay aligned with the public registry."""
    assert {case["model_type"] for case in META_MODEL_CASES} == set(MODEL_CONFIG) - {"qwen3_5_moe_text"}


@pytest.mark.parametrize("case", META_MODEL_CASES, ids=[case["model_type"] for case in META_MODEL_CASES])
def test_each_model_defuses_direct_meta_model(case):
    """Each registered public model should expose the expected defused modules on meta."""
    if case["mode"] == "replace":
        replace_fused_blocks(case["model_type"])

    config = _build_model_config(case)
    model_cls = _load(case["model_module"], case["model_class"])
    with torch.device("meta"):
        model = model_cls(config)

    _assert_all_model_parameters_meta(model)

    hits = _find_module_hits(model, case["target_class_paths"])
    assert hits
    assert set(case["target_class_paths"]).issubset({class_path for _, class_path in hits})
    assert len(hits) >= case.get("min_targets", 1)

    if case["mode"] == "replace":
        for path, _ in hits:
            _validate_defused_module(case, model.get_submodule(path))
        assert convert_model(model) is False
        _assert_all_model_parameters_meta(model)
        return

    target_paths = [path for path, _ in hits]
    assert convert_model(model) is True
    _assert_all_model_parameters_meta(model)
    for path in target_paths:
        _validate_defused_module(case, model.get_submodule(path))
