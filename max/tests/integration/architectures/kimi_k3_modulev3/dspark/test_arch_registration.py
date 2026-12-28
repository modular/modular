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
"""Pins how the K3 DSpark draft registers and pairs with its target."""

from __future__ import annotations

import pytest
from max._artifact.export import serves_prefix_caching
from max.pipelines import PIPELINE_REGISTRY
from max.pipelines.architectures.kimi_k3_modulev3.arch import (
    kimi_k31_modulev3_arch,
)
from max.pipelines.lib import SupportedArchitecture
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _SpecDecodeModuleV3PipelineModel,
    spec_decode_architecture,
)
from max.pipelines.speculative import spec_adapters


def test_draft_arch_is_registered() -> None:
    arch = PIPELINE_REGISTRY.retrieve_architecture("K3DSparkModel")
    assert arch is not None
    assert arch.pipeline_model is None
    assert "bfloat16" in arch.supported_encodings
    # A registered draft loads through rules, so an export names its weights.
    assert arch.draft is not None
    assert arch.use_weight_rules


def _paired_arch(monkeypatch: pytest.MonkeyPatch) -> SupportedArchitecture:
    """The fused architecture of the ModuleV3 target and its DSpark draft.

    The target registers its ``DECODER``, so the pairing gate reads the
    adapter registry's key for the target's exact ModuleV3 name. The test
    registers that key -- all ``spec_decode_architecture`` reads of it --
    and the adapter module itself lands with the target's wiring.
    """
    monkeypatch.setitem(
        spec_adapters._TARGET_ADAPTERS,
        "KimiK3ForConditionalGeneration_ModuleV3",
        "",
    )
    arch = spec_decode_architecture(
        "KimiK3ForConditionalGeneration_ModuleV3", "dspark", "K3DSparkModel"
    )
    assert arch is not None
    return arch


def test_pairs_with_the_modulev3_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch = _paired_arch(monkeypatch)
    assert arch.name == "KimiK3ForConditionalGeneration_ModuleV3+dspark"
    assert arch.checkpoint_draft_width is not None
    # The fused ModuleV3 model compiles the target and the drafter as one
    # module and registers it as the ``spec_decoder`` role, which is the only
    # graph an artifact serves speculative decoding from.
    assert arch.pipeline_model is not None
    assert issubclass(arch.pipeline_model, _SpecDecodeModuleV3PipelineModel)
    # The block driver commits per row, and K3's KDA verify commits prompt
    # rows at their last real token while folding decode rows from the ring.
    assert arch.supports_spec_decode_mixed_batches is True


def test_keeps_prefix_caching_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # K3 checkpoints its KDA state, and a ModuleV3 pairing keeps prefix
    # caching on over a target that does.
    arch = _paired_arch(monkeypatch)
    assert arch.checkpoints_recurrent_state
    assert "enable_prefix_caching" not in arch.required_arguments


def test_only_k3_requires_a_batch_context_window() -> None:
    """K3.1's base arch takes no prefill window; K3's dense MLA still does.

    Every K3.1 attention layer is gated sparse DSA, so the target plans no
    dense one-shot MLA prefill and `max export` records no
    `max_batch_total_tokens` cap for it. K3's layers are dense, so its arch
    keeps the requirement; a pairing resolves a window either way.
    """
    assert not kimi_k31_modulev3_arch.requires_max_batch_context_length
    k3 = PIPELINE_REGISTRY.retrieve_architecture(
        "KimiK3ForConditionalGeneration_ModuleV3"
    )
    assert k3 is not None
    assert k3.requires_max_batch_context_length


def test_k31_declares_the_same_checkpointed_state() -> None:
    """K3.1's pools are K3's, so it declares the one fact the same way.

    MAX Serve reads the ``enable_prefix_caching`` default from this
    declaration, so no per-model override is needed.
    """
    arch = kimi_k31_modulev3_arch
    assert arch.checkpoints_recurrent_state
    assert "enable_prefix_caching" not in arch.required_arguments
    assert serves_prefix_caching(arch)
