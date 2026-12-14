# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Built-in model architectures for MAX pipelines.

Importing this package registers each architecture with
:class:`~max.pipelines.lib.registry.PipelineRegistry`; the registry imports
an architecture's module lazily, the first time that architecture is
requested.
"""

import importlib
from dataclasses import dataclass

from max.pipelines.lib.registry import PIPELINE_REGISTRY

_MODELS_ALREADY_REGISTERED = False


@dataclass(frozen=True)
class _LazyArch:
    """Describes *how* to import a built-in architecture without importing it.

    Each entry pairs an architecture name with the module and symbol that
    define its :class:`~max.pipelines.SupportedArchitecture`. The module is
    imported lazily the first time the architecture is requested; see
    :meth:`max.pipelines.lib.registry.PipelineRegistry.register_lazy`.
    """

    name: str
    """The architecture name, which must match the ``name`` of the
    :class:`SupportedArchitecture` that ``module``.``symbol`` resolves to
    (including any ``_ModuleV3`` suffix)."""

    module: str
    """``.``-relative module path the architecture is defined in."""

    symbol: str
    """The attribute on ``module`` holding the :class:`SupportedArchitecture`."""


def register_all_models() -> None:
    """Register all built-in model architectures with the global registry.

    Rather than importing every architecture module up front, this records
    *how* to import each supported model architecture (Llama, Mistral, Qwen,
    Gemma, DeepSeek and so on) with :obj:`~max.pipelines.PIPELINE_REGISTRY`. The
    module backing a given :class:`~max.pipelines.SupportedArchitecture` is
    imported lazily the first time that architecture is requested, so importing
    :mod:`max.pipelines` no longer pulls in the model code for every
    architecture.

    The table below pairs each architecture name (which must match the ``name``
    of the corresponding :class:`SupportedArchitecture`) with the module and
    symbol it is defined by. A module may appear more than once when it defines
    several architectures.

    The community architectures that :mod:`max_contrib` declares are recorded
    the same way when ``max[contrib]`` is installed. A community architecture
    takes precedence over a built-in one with the same name.

    This function is called automatically when :mod:`max.pipelines` is imported,
    so you typically don't need to call it manually. It uses an internal flag to
    ensure architectures are only registered once, making repeated calls safe but
    unnecessary.
    """
    global _MODELS_ALREADY_REGISTERED

    if _MODELS_ALREADY_REGISTERED:
        return

    # Register HuggingFace AutoConfig shims for model_types that the installed
    # version of transformers does not recognize natively.
    from . import hf_config_shims as hf_config_shims

    lazy_architectures = [
        _LazyArch(
            "BeamForCausalLM_ModuleV3", ".beam_modulev3", "beam_modulev3_arch"
        ),
        _LazyArch("BertModel", ".bert", "bert_arch"),
        _LazyArch("D1Model", ".d1", "d1_arch"),
        _LazyArch("DeepseekV2ForCausalLM", ".deepseekV2", "deepseekV2_arch"),
        _LazyArch(
            "DeepseekV2ForCausalLM_ModuleV3",
            ".deepseekV2_modulev3",
            "deepseekV2_modulev3_arch",
        ),
        _LazyArch("DeepseekV3ForCausalLM", ".deepseekV3", "deepseekV3_arch"),
        _LazyArch(
            "DeepseekV32ForCausalLM", ".deepseekV3_2", "deepseekV3_2_arch"
        ),
        _LazyArch("DeepseekV4ForCausalLM", ".deepseekV4", "deepseekV4_arch"),
        _LazyArch(
            "DeepseekV4ForCausalLM_ModuleV3",
            ".deepseekV4_modulev3",
            "deepseekV4_modulev3_arch",
        ),
        _LazyArch("DeepseekV41ForCausalLM", ".deepseekV41", "deepseekV41_arch"),
        _LazyArch(
            "DeepseekV32ForCausalLM_ModuleV3",
            ".deepseekV3_2_modulev3",
            "deepseekV3_2_modulev3_arch",
        ),
        _LazyArch(
            "DeepseekV3ForCausalLM_ModuleV3",
            ".deepseekV3_modulev3",
            "deepseekV3_modulev3_arch",
        ),
        _LazyArch(
            "DeepseekV3ForCausalLMNextN",
            ".deepseekV3_nextn",
            "deepseekV3_nextn_arch",
        ),
        _LazyArch("DFlashDraftModel", ".dflash_llama3", "dflash_llama_arch"),
        _LazyArch(
            "DFlashDraftModel_ModuleV3",
            ".dflash_llama3",
            "dflash_llama_modulev3_arch",
        ),
        _LazyArch(
            "DFlash2BeamDraftModel",
            ".dflash2_beam_modulev3",
            "dflash2_beam_modulev3_draft_arch",
        ),
        _LazyArch(
            "DFlash2DraftModel", ".dflash2_qwen3_5", "dflash2_qwen3_5_arch"
        ),
        _LazyArch(
            "DFlash2DraftModel_ModuleV3",
            ".dflash2_qwen3_5_modulev3",
            "dflash2_qwen3_5_modulev3_draft_arch",
        ),
        _LazyArch(
            "DFlyHYV4VLDraftModel", ".hy_v4.dfly_arch", "hy_v4_dfly_draft_arch"
        ),
        _LazyArch(
            "DSpineDraftModel_ModuleV3",
            ".dspine_modulev3",
            "dspine_modulev3_draft_arch",
        ),
        _LazyArch(
            "DFlyGlm53DraftModel_ModuleV3",
            ".glm5_next.dfly_arch",
            "glm5_next_dfly_draft_arch",
        ),
        _LazyArch(
            "DFlashKimiK25DraftModel",
            ".dflash_kimi_k25",
            "dflash_kimi_k25_draft_arch",
        ),
        _LazyArch(
            "DFlashLagunaForCausalLM",
            ".dflash_laguna_modulev3",
            "dflash_laguna_modulev3_draft_arch",
        ),
        _LazyArch(
            "DFlashMiMoV2DraftModel",
            ".mimo_v2_modulev3.dflash",
            "mimo_v2_dflash_draft_arch",
        ),
        _LazyArch(
            "DFlyHYV4FlashDraftModel",
            ".dfly_hy_v4_flash",
            "dfly_hy_v4_flash_draft_arch",
        ),
        _LazyArch(
            "DSparkDeepseekV4DraftModel",
            ".dspark_deepseekV4",
            "dspark_deepseekV4_draft_arch",
        ),
        _LazyArch(
            "DSparkDeepseekV41DraftModel",
            ".dspark_deepseekV41",
            "dspark_deepseekV41_draft_arch",
        ),
        _LazyArch(
            "DFlyDeepseekV41DraftModel_ModuleV3",
            ".deepseekV41.dfly_arch",
            "deepseekV41_dfly_draft_arch",
        ),
        _LazyArch(
            "DSparkMistralLarge4DraftModel_ModuleV3",
            ".dspark_mistral_large4_modulev3",
            "dspark_mistral_large4_modulev3_draft_arch",
        ),
        _LazyArch(
            "DSparkDraftModel", ".dspark_draft", "dspark_speculators_draft_arch"
        ),
        _LazyArch(
            "DSparkDraftModel_ModuleV3",
            ".dspark_draft",
            "dspark_speculators_draft_modulev3_arch",
        ),
        _LazyArch(
            "DiffusionGemmaForBlockDiffusion",
            ".diffusion_gemma",
            "diffusion_gemma_arch",
        ),
        _LazyArch(
            "Eagle3DeepseekV3DraftModel",
            ".eagle3_deepseekV3",
            "eagle3_deepseekV3_draft_arch",
        ),
        _LazyArch(
            "Eagle3MHADeepseekV3DraftModel",
            ".eagle3_deepseekV3",
            "eagle3_mha_deepseekV3_draft_arch",
        ),
        _LazyArch(
            "Eagle3DraftModel_ModuleV3",
            ".eagle3_modulev3",
            "eagle3_draft_arch",
        ),
        _LazyArch(
            "LlamaForCausalLMEagle3", ".eagle_llama3", "eagle3_llama_arch"
        ),
        _LazyArch("LlamaForCausalLMEagle", ".eagle_llama3", "eagle_llama_arch"),
        _LazyArch(
            "ErgoForCausalLM_ModuleV3", ".ergo_modulev3", "ergo_modulev3_arch"
        ),
        _LazyArch("FlintForCausalLM_ModuleV3", ".flint", "flint_arch"),
        _LazyArch(
            "RicursiveForCausalLM",
            ".ricursiveforcausallm",
            "ricursiveforcausallm_arch",
        ),
        _LazyArch("Flux2Pipeline", ".flux2", "flux2_arch"),
        _LazyArch("Flux2KleinPipeline", ".flux2", "flux2_klein_arch"),
        _LazyArch(
            "Flux2Pipeline_ModuleV3",
            ".flux2_modulev3",
            "flux2_modulev3_arch",
        ),
        _LazyArch(
            "Flux2KleinPipeline_ModuleV3",
            ".flux2_modulev3",
            "flux2_klein_modulev3_arch",
        ),
        _LazyArch("Gemma4ForConditionalGeneration", ".gemma4", "gemma4_arch"),
        _LazyArch(
            "Gemma4UnifiedForConditionalGeneration",
            ".gemma4",
            "gemma4_unified_arch",
        ),
        _LazyArch(
            "Gemma4AssistantForCausalLM",
            ".gemma4_assistant",
            "gemma4_assistant_arch",
        ),
        _LazyArch(
            "Gemma4AssistantForCausalLM_ModuleV3",
            ".gemma4_modulev3",
            "gemma4_assistant_modulev3_arch",
        ),
        _LazyArch(
            "Gemma4DSparkModel",
            ".dspark_gemma4",
            "gemma4_dspark_draft_arch",
        ),
        _LazyArch(
            "Qwen3DSparkModel",
            ".dspark_qwen3",
            "qwen3_dspark_draft_arch",
        ),
        _LazyArch(
            "Gemma4ForConditionalGeneration_ModuleV3",
            ".gemma4_modulev3",
            "gemma4_modulev3_arch",
        ),
        _LazyArch(
            "Gemma4UnifiedForConditionalGeneration_ModuleV3",
            ".gemma4_modulev3",
            "gemma4_unified_modulev3_arch",
        ),
        _LazyArch(
            "Glm5NextForConditionalGeneration_ModuleV3",
            ".glm5_next",
            "glm5_next_arch",
        ),
        _LazyArch(
            "GlmMoeDsaForCausalLM",
            ".glm5_1_modulev3",
            "glm5_1_modulev3_arch",
        ),
        _LazyArch("GptOssForCausalLM", ".gpt_oss", "gpt_oss_arch"),
        _LazyArch(
            "GptOssForCausalLM_ModuleV3",
            ".gpt_oss_modulev3",
            "gpt_oss_modulev3_arch",
        ),
        _LazyArch("GraniteForCausalLM", ".granite", "granite_arch"),
        _LazyArch(
            "GraniteForCausalLM_ModuleV3",
            ".granite_modulev3",
            "granite_modulev3_arch",
        ),
        _LazyArch("HYV3ForCausalLM", ".hy_v3", "hy_v3_arch"),
        _LazyArch("HYV4ForCausalLM_ModuleV3", ".hy_v4", "hy_v4_arch"),
        _LazyArch(
            "HYV4VLForConditionalGeneration_ModuleV3",
            ".hy_v4",
            "hy_v4_vl_arch",
        ),
        _LazyArch(
            "HYV4FlashForConditionalGeneration_ModuleV3",
            ".hy_v4_flash",
            "hy_v4_flash_arch",
        ),
        _LazyArch(
            "Idefics3ForConditionalGeneration", ".idefics3", "idefics3_arch"
        ),
        _LazyArch(
            "Idefics3ForConditionalGeneration_ModuleV3",
            ".idefics3_modulev3",
            "idefics3_modulev3_arch",
        ),
        _LazyArch("Ideogram4Pipeline", ".ideogram4", "ideogram4_arch"),
        _LazyArch(
            "Inkling2ForConditionalGeneration_ModuleV3",
            ".inkling2",
            "inkling2_arch",
        ),
        _LazyArch(
            "Inkling2LoopForConditionalGeneration_ModuleV3",
            ".inkling2",
            "inkling2_loop_arch",
        ),
        _LazyArch(
            "Inkling2DSparkDraftModel_ModuleV3",
            ".inkling2",
            "inkling2_dspark_draft_arch",
        ),
        _LazyArch(
            "InklingForConditionalGeneration",
            ".inkling",
            "inkling_arch",
        ),
        _LazyArch("InternVLChatModel", ".internvl", "internvl_arch"),
        _LazyArch(
            "KimiK25ForConditionalGeneration", ".kimik2_5", "kimik2_5_arch"
        ),
        _LazyArch("KimiVLForConditionalGeneration", ".kimik2_5", "kimivl_arch"),
        _LazyArch(
            "KimiK25ForConditionalGeneration_ModuleV3",
            ".kimik2_5_modulev3",
            "kimik2_5_modulev3_arch",
        ),
        _LazyArch(
            "KimiVLForConditionalGeneration_ModuleV3",
            ".kimik2_5_modulev3",
            "kimivl_modulev3_arch",
        ),
        _LazyArch(
            "KimiK3ForConditionalGeneration_ModuleV3",
            ".kimi_k3_modulev3",
            "kimi_k3_modulev3_arch",
        ),
        # K3.1 Pro: the same package, over a gated-DSA checkpoint. Both names
        # are the arch's own, so the checkpoint's `architectures` entry picks
        # the matching one and no model name is ever inspected.
        _LazyArch(
            "KimiK31ForConditionalGeneration_ModuleV3",
            ".kimi_k3_modulev3",
            "kimi_k31_modulev3_arch",
        ),
        _LazyArch(
            "K3DSparkModel",
            ".kimi_k3_modulev3.dspark",
            "k3_dspark_draft_arch",
        ),
        _LazyArch("LagunaForCausalLM", ".laguna", "laguna_arch"),
        _LazyArch(
            "LagunaForCausalLM_ModuleV3",
            ".laguna_modulev3",
            "laguna_modulev3_arch",
        ),
        _LazyArch("Lfm2ForCausalLM", ".lfm2", "lfm2_arch"),
        _LazyArch(
            "Lfm2VlForConditionalGeneration",
            ".lfm2_vl",
            "lfm2_vl_arch",
        ),
        _LazyArch("Lfm3ForCausalLM", ".lfm3", "lfm3_arch"),
        _LazyArch(
            "Lfm3AudioForConditionalGeneration",
            ".lfm3_audio",
            "lfm3_audio_arch",
        ),
        _LazyArch(
            "Lfm3OmniForConditionalGeneration", ".lfm3_omni", "lfm3_omni_arch"
        ),
        _LazyArch("Lfm3VlForConditionalGeneration", ".lfm3_vl", "lfm3_vl_arch"),
        _LazyArch("LlamaForCausalLM", ".llama3", "llama_arch"),
        _LazyArch(
            "LlamaForCausalLM_ModuleV3",
            ".llama3_modulev3",
            "llama_modulev3_arch",
        ),
        _LazyArch("Llama4ForCausalLM", ".llama4", "llama4_arch"),
        _LazyArch(
            "Llama4ForConditionalGeneration",
            ".llama4",
            "llama4_conditional_arch",
        ),
        _LazyArch("MambaForCausalLM", ".mamba", "mamba_arch"),
        _LazyArch(
            "MTPDeepseekV3DraftModel",
            ".mtp_deepseekV3",
            "mtp_deepseekV3_draft_arch",
        ),
        _LazyArch("MTPHYV4DraftModel", ".mtp_hy_v4", "mtp_hy_v4_draft_arch"),
        _LazyArch(
            "MTPGlm5NextDraftModel_ModuleV3",
            ".mtp_glm5_next",
            "mtp_glm5_next_draft_arch",
        ),
        _LazyArch(
            "MTPGlmMoeDsaDraftModel",
            ".glm5_1_modulev3",
            "glm5_1_mtp_draft_arch",
        ),
        _LazyArch(
            "MTPInklingDraftModel",
            ".mtp_inkling",
            "mtp_inkling_draft_arch",
        ),
        _LazyArch(
            "MTPQwen3_5DraftModel", ".mtp_qwen3_5", "mtp_qwen3_5_draft_arch"
        ),
        _LazyArch(
            "MTPQwen3_5DraftModel_ModuleV3",
            ".mtp_qwen3_5_modulev3",
            "mtp_qwen3_5_modulev3_draft_arch",
        ),
        _LazyArch(
            "MiMoV2ForCausalLM",
            ".mimo_v2_modulev3",
            "mimo_v2_modulev3_arch",
        ),
        _LazyArch("MiniMaxM2ForCausalLM", ".minimax_m2", "minimax_m2_arch"),
        _LazyArch(
            "MiniMaxMusic3ModularPipeline",
            ".minimax_music3",
            "minimax_music3_arch",
        ),
        _LazyArch("NemotronHForCausalLM", ".nemotron_h", "nemotron_h_arch"),
        _LazyArch(
            "NemotronHForCausalLM_ModuleV3",
            ".nemotron_h_modulev3",
            "nemotron_h_modulev3_arch",
        ),
        _LazyArch("MistralForCausalLM", ".mistral", "mistral_arch"),
        _LazyArch(
            "Mistral3ForConditionalGeneration", ".mistral3", "mistral3_arch"
        ),
        _LazyArch(
            "MistralLarge4ForConditionalGeneration_ModuleV3",
            ".mistral_large4_modulev3",
            "mistral_large4_modulev3_arch",
        ),
        _LazyArch("MPNetForMaskedLM", ".mpnet", "mpnet_arch"),
        _LazyArch(
            "MPNetForMaskedLM_ModuleV3",
            ".mpnet_modulev3",
            "mpnet_modulev3_arch",
        ),
        _LazyArch(
            "MuseGlimmerForConditionalGeneration_ModuleV3",
            ".muse_glimmer",
            "muse_glimmer_arch",
        ),
        _LazyArch(
            "MuseSparkForConditionalGeneration_ModuleV3",
            ".muse_spark",
            "muse_spark_arch",
        ),
        _LazyArch(
            "MuseSparkDSparkModel",
            ".dspark_muse_spark",
            "muse_spark_dspark_draft_arch",
        ),
        _LazyArch("OlmoForCausalLM", ".olmo", "olmo_arch"),
        _LazyArch("Olmo2ForCausalLM", ".olmo2", "olmo2_arch"),
        _LazyArch(
            "Olmo2ForCausalLM_ModuleV3",
            ".olmo2_modulev3",
            "olmo2_modulev3_arch",
        ),
        _LazyArch("Olmo3ForCausalLM", ".olmo3", "olmo3_arch"),
        _LazyArch(
            "OlmoForCausalLM_ModuleV3", ".olmo_modulev3", "olmo_modulev3_arch"
        ),
        _LazyArch("Phi3ForCausalLM", ".phi3", "phi3_arch"),
        _LazyArch(
            "Phi3ForCausalLM_ModuleV3", ".phi3_modulev3", "phi3_modulev3_arch"
        ),
        _LazyArch("LlavaForConditionalGeneration", ".pixtral", "pixtral_arch"),
        _LazyArch(
            "LlavaForConditionalGeneration_ModuleV3",
            ".pixtral_modulev3",
            "pixtral_modulev3_arch",
        ),
        _LazyArch("Qwen2ForCausalLM", ".qwen2", "qwen2_arch"),
        _LazyArch(
            "Qwen2ForCausalLM_ModuleV3",
            ".qwen2_modulev3",
            "qwen2_modulev3_arch",
        ),
        _LazyArch(
            "Qwen2_5_VLForConditionalGeneration",
            ".qwen2_5vl",
            "qwen2_5_vl_arch",
        ),
        _LazyArch(
            "Qwen3_5ForConditionalGeneration", ".qwen3_5", "qwen3_5_arch"
        ),
        _LazyArch("Qwen3_5ForCausalLM", ".qwen3_5", "qwen3_5_text_arch"),
        _LazyArch(
            "Qwen3_5ForConditionalGeneration_ModuleV3",
            ".qwen3_5_modulev3",
            "qwen3_5_modulev3_arch",
        ),
        _LazyArch(
            "Qwen3_5ForCausalLM_ModuleV3",
            ".qwen3_5_modulev3",
            "qwen3_5_text_modulev3_arch",
        ),
        _LazyArch(
            "Qwen3ForCausalLM", ".qwen3_embedding", "qwen3_embedding_arch"
        ),
        _LazyArch(
            "Qwen3VLForConditionalGeneration", ".qwen3vl_moe", "qwen3vl_arch"
        ),
        _LazyArch(
            "Qwen3VLMoeForConditionalGeneration",
            ".qwen3vl_moe",
            "qwen3vl_moe_arch",
        ),
        _LazyArch("QwenImagePipeline", ".qwen_image", "qwen_image_arch"),
        _LazyArch(
            "QwenImageEditPipeline", ".qwen_image_edit", "qwen_image_edit_arch"
        ),
        _LazyArch(
            "QwenImageEditPlusPipeline",
            ".qwen_image_edit",
            "qwen_image_edit_plus_arch",
        ),
        _LazyArch("Step3p5ForCausalLM", ".step3p5", "step3p5_arch"),
        _LazyArch("WanPipeline", ".wan", "wan_arch"),
        _LazyArch("WanImageToVideoPipeline", ".wan", "wan_i2v_arch"),
        _LazyArch("ZImagePipeline", ".z_image_modulev3", "z_image_arch"),
    ]

    # Community architectures, when `max[contrib]` is installed. They are
    # recorded before the built-in table so `materialize` imports them first
    # and keeps a community declaration over the built-in one of the same name.
    try:
        import max_contrib  # type: ignore[import-not-found]
    except ModuleNotFoundError as error:
        if error.name != "max_contrib":
            raise
    else:
        for name, module, symbol in max_contrib.LAZY_ARCHITECTURES:
            PIPELINE_REGISTRY._register_builtin_lazy(name, module, symbol)

    for entry in lazy_architectures:
        PIPELINE_REGISTRY._register_builtin_lazy(
            entry.name,
            entry.module,
            entry.symbol,
            package=__name__,
        )

    # Optional: pull in private tool parsers.
    try:
        import tool_parsers  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        pass

    # Optional: pull in private EP backends.
    try:
        import moccl_backend  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        pass

    # Optional: import the Qwen4-Exp model if available.
    try:
        from qwen4_exp import qwen4_exp_arch  # type: ignore[import-not-found]

        PIPELINE_REGISTRY.register(qwen4_exp_arch)
    except ModuleNotFoundError:
        pass

    # Optional: import the Qwen4-Exp MTP head if available.
    try:
        qwen4_exp_mtp = importlib.import_module("qwen4_exp_spec.mtp")
        PIPELINE_REGISTRY.register(qwen4_exp_mtp.mtp_qwen4_exp_draft_arch)
    except ModuleNotFoundError:
        pass

    # Optional: import the MiniMax-M3 model if available.
    try:
        from minimax_m3 import minimax_m3_arch  # type: ignore[import-not-found]

        PIPELINE_REGISTRY.register(minimax_m3_arch)
    except ModuleNotFoundError:
        pass

    # Optional: import the unified MiniMax-M3 + MTP model if available.
    try:
        from minimax_m3_mtp import (  # type: ignore[import-not-found]
            unified_mtp_minimax_m3_arch,
        )

        PIPELINE_REGISTRY.register(unified_mtp_minimax_m3_arch)
    except ModuleNotFoundError:
        pass

    # Optional: import the Eagle3 + MiniMax-M3 unified model if available.
    try:
        from minimax_m3 import (
            eagle3_mha_minimax_m3_arch,
        )

        PIPELINE_REGISTRY.register(eagle3_mha_minimax_m3_arch)
    except ModuleNotFoundError:
        pass

    # Optional: import the DSpark + MiniMax-M3 unified model if available.
    try:
        from minimax_m3_dspark import (  # type: ignore[import-not-found]
            dspark_minimax_m3_draft_arch,
            unified_dspark_minimax_m3_arch,
        )

        PIPELINE_REGISTRY.register(unified_dspark_minimax_m3_arch)
        PIPELINE_REGISTRY.register(dspark_minimax_m3_draft_arch)
    except ModuleNotFoundError:
        pass

    _MODELS_ALREADY_REGISTERED = True


__all__ = ["register_all_models"]
