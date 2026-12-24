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

"""How a target and a draft architecture resolve into one fused architecture.

Resolution decides whether a request runs through ``SpecDecodePipelineModel``
or falls back to the legacy per-pairing architectures, so a wrong answer
either serves the wrong graph or refuses a pairing that should work.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal, cast

from max.pipelines.context.context_validators import validate_no_images
from max.pipelines.lib import MAXModelConfig
from max.pipelines.lib.config import SpeculativeConfig
from max.pipelines.lib.config import config as config_module
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodeArchConfig,
    SpecDecodePipelineModel,
    _SpecDecodeModuleV3VisionCachePipelineModel,
    spec_decode_architecture,
)
from max.pipelines.modeling.types import InputModality, PipelineTask

TARGET = "LlamaForCausalLM"
# An EAGLE checkpoint declares its target's own architecture; the target maps
# it to the draft architecture.
EAGLE_DRAFT = "LlamaForCausalLM"
# A ModuleV3 target that pairs with the generic DFlash draft on ModuleV3.
DFLASH_TARGET = "MiMoV2ForCausalLM"
DFLASH_DRAFT = "DFlashDraftModel"


def test_a_pairing_takes_images_exactly_when_its_target_encodes_them() -> None:
    """A pairing serves images when its target encodes them for a pairing,
    and refuses them at admission otherwise; its draft has no say.

    These targets encode for a pairing, so theirs serve images, though no
    draft declares image input.
    """
    vision_pairings: list[tuple[str, Literal["mtp", "dspark"]]] = [
        ("InklingForConditionalGeneration", "mtp"),
        ("DeepseekV41ForCausalLM", "dspark"),
        ("Glm5NextForConditionalGeneration", "mtp"),
    ]
    for target, method in vision_pairings:
        pairing = spec_decode_architecture(target, method, None)
        assert pairing is not None, (target, method)
        assert validate_no_images not in pairing.context_validators, target
        assert InputModality.IMAGE in pairing.input_modalities, target


def test_a_target_and_its_draft_resolve_to_the_fused_architecture() -> None:
    arch = spec_decode_architecture(TARGET, "eagle", EAGLE_DRAFT)
    assert arch is not None
    assert arch.name == f"{TARGET}+eagle"
    assert arch.pipeline_model is SpecDecodePipelineModel
    assert arch.config is SpecDecodeArchConfig


def test_the_fused_architecture_is_named_for_its_method() -> None:
    eagle = spec_decode_architecture(TARGET, "eagle", EAGLE_DRAFT)
    dflash = spec_decode_architecture(DFLASH_TARGET, "dflash", DFLASH_DRAFT)
    assert eagle is not None and dflash is not None
    assert dflash.name == f"{DFLASH_TARGET}+dflash"
    assert eagle.name != dflash.name


def test_only_a_block_method_serves_mixed_prefill_and_decode_batches() -> None:
    """The block driver commits per row, so a prefill row riding a decode
    batch commits its whole chunk; the sequential driver cannot."""
    eagle = spec_decode_architecture(TARGET, "eagle", EAGLE_DRAFT)
    dflash = spec_decode_architecture(DFLASH_TARGET, "dflash", DFLASH_DRAFT)
    assert eagle is not None and dflash is not None
    assert not eagle.supports_spec_decode_mixed_batches
    assert dflash.supports_spec_decode_mixed_batches


def test_the_fused_architecture_runs_one_text_only_device() -> None:
    arch = spec_decode_architecture(TARGET, "eagle", EAGLE_DRAFT)
    assert arch is not None
    assert not arch.multi_gpu_supported
    assert arch.cascade_pipeline_factory is None


def test_no_method_or_no_draft_does_not_pair() -> None:
    assert spec_decode_architecture(TARGET, None, EAGLE_DRAFT) is None
    assert spec_decode_architecture(TARGET, "eagle", None) is None


def test_an_unregistered_draft_does_not_pair() -> None:
    assert spec_decode_architecture(TARGET, "eagle", "NoSuchDraftModel") is None


def test_an_unregistered_target_does_not_pair() -> None:
    assert (
        spec_decode_architecture("NoSuchTarget", "eagle", EAGLE_DRAFT) is None
    )


def test_a_draft_only_architecture_is_never_the_target() -> None:
    """A draft registers without a pipeline model, so there is nothing to
    serve as the main model. Resolution must refuse it, not crash on it."""
    assert (
        spec_decode_architecture(DFLASH_DRAFT, "dflash", DFLASH_DRAFT) is None
    )


def test_a_pairing_neither_side_caps_stays_uncapped() -> None:
    arch = spec_decode_architecture(TARGET, "eagle", EAGLE_DRAFT)
    assert arch is not None
    assert not arch.requires_max_batch_context_length


def test_a_modulev3_target_pairs_with_its_modulev3_draft() -> None:
    arch = spec_decode_architecture(
        "Gemma4ForConditionalGeneration",
        "mtp",
        "Gemma4AssistantForCausalLM",
        prefer_module_v3=True,
    )
    assert arch is not None
    assert arch.name == "Gemma4ForConditionalGeneration_ModuleV3+mtp"
    assert arch.pipeline_model is _SpecDecodeModuleV3VisionCachePipelineModel
    assert InputModality.IMAGE in arch.input_modalities


def test_a_modulev3_block_target_pairs_with_its_modulev3_drafter() -> None:
    # The checkpoint names its drafter as Llama 3's, which the target renames.
    arch = spec_decode_architecture(
        "MiMoV2ForCausalLM", "dflash", "DFlashDraftModel", prefer_module_v3=True
    )
    assert arch is not None
    # The plain name: the ModuleV3 registration is the only MiMo-V2 variant.
    assert arch.name == "MiMoV2ForCausalLM+dflash"
    # MiMo-V2 takes images, so the pair reserves a vision cache.
    assert arch.pipeline_model is _SpecDecodeModuleV3VisionCachePipelineModel
    assert InputModality.IMAGE in arch.input_modalities
    assert arch.multi_gpu_supported
    assert arch.supports_spec_decode_mixed_batches


def test_a_target_that_builds_both_pairs_on_the_graph_api_by_default() -> None:
    arch = spec_decode_architecture(
        "Gemma4ForConditionalGeneration", "mtp", "Gemma4AssistantForCausalLM"
    )
    assert arch is not None
    assert arch.name == "Gemma4ForConditionalGeneration+mtp"


def _prefers_module_v3(
    method: Literal["eagle", "dflash"] | None, draft: str
) -> bool:
    """Resolves the default ModuleV3 preference for the target and ``draft``.

    A ``method`` of ``None`` resolves it with no speculative config.
    """
    target = SimpleNamespace(
        quantization_encoding="bfloat16",
        _resolved_dtype_cast=(None, None),
        huggingface_config=SimpleNamespace(architectures=[TARGET]),
    )
    checkpoint = SimpleNamespace(
        huggingface_config=SimpleNamespace(architectures=[draft])
    )
    return config_module._resolve_prefer_module_v3(
        True,
        {
            "main": cast(MAXModelConfig, target),
            "draft": cast(MAXModelConfig, checkpoint),
        },
        TARGET,
        PipelineTask.TEXT_GENERATION,
        None
        if method is None
        else SpeculativeConfig(
            speculative_method=method, num_speculative_tokens=2
        ),
    )


def test_a_draft_only_the_graph_api_pairs_with_clears_the_preference() -> None:
    """A ModuleV3 target pairs only with a ModuleV3 draft. The EAGLE draft
    has none, so its pairing resolves on the graph API; the DFlash draft has
    one, so its pairing keeps ModuleV3. A draft neither variant pairs with,
    or no draft at all, keeps ModuleV3 too."""
    # The name the target maps the EAGLE checkpoint's architecture to.
    assert not _prefers_module_v3("eagle", "LlamaForCausalLMEagle")
    assert _prefers_module_v3("dflash", DFLASH_DRAFT)
    assert _prefers_module_v3("eagle", "NoSuchDraftModel")
    assert _prefers_module_v3(None, "LlamaForCausalLMEagle")
