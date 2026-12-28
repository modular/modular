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
"""Checks MiMo's role boundary without compiling a model."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, NonCallableMock

import pytest
from max.pipelines.architectures.mimo_v2_modulev3.arch import (
    mimo_v2_modulev3_arch,
)
from max.pipelines.architectures.mimo_v2_modulev3.batch_processor import (
    MiMoV2BatchProcessor,
)
from max.pipelines.architectures.mimo_v2_modulev3.dflash.arch import (
    mimo_v2_dflash_draft_arch,
)
from max.pipelines.architectures.mimo_v2_modulev3.mimo_v2 import MiMoV2Decoder
from max.pipelines.context.context_validators import validate_no_images
from max.pipelines.lib import PIPELINE_REGISTRY
from max.pipelines.lib.module_registration import ModuleV3DecoderPipelineModel
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_architecture,
)
from max.pipelines.lib.role_contracts import RowDecoderInputs, VisionInputs
from max.pipelines.modeling.types import InputModality
from max.tensor import Tensor


def _tensor() -> Tensor:
    return cast(Tensor, NonCallableMock(spec=Tensor))


def _vision() -> VisionInputs[Tensor]:
    return VisionInputs(embeddings=_tensor(), scatter_indices=_tensor())


class _Stop(Exception):
    """Ends a verify pass once the call under test has been made."""


@pytest.mark.parametrize("data_parallel", [False, True])
@pytest.mark.parametrize("with_ep", [False, True])
@pytest.mark.parametrize("with_vision", [False, True])
def test_semantic_inputs_preserve_the_positional_abi(
    data_parallel: bool,
    with_ep: bool,
    with_vision: bool,
) -> None:
    tokens, count, rows, offsets, splits, host, kv0, kv1, ep = (
        _tensor() for _ in range(9)
    )
    inputs = RowDecoderInputs[Tensor](
        tokens=tokens,
        return_n_logits=count,
        logit_rows=rows,
        input_row_offsets=offsets,
        data_parallel_splits=splits if data_parallel else None,
        host_input_row_offsets=host if data_parallel else None,
        kv=(kv0, kv1),
        ep=(ep,) if with_ep else None,
        vision=_vision() if with_vision else None,
    )
    decoder: Any = SimpleNamespace(dp_attention=data_parallel, _forward=Mock())
    MiMoV2Decoder.forward(decoder, inputs)
    expected = (
        tokens,
        rows,
        offsets,
        *((splits, host) if data_parallel else ()),
        kv0,
        kv1,
    )
    decoder._forward.assert_called_once_with(
        *expected, ep=inputs.ep, vision=inputs.vision
    )


def test_spec_verify_merges_vision_before_the_replica_split() -> None:
    tokens, offsets, host, splits, embedded = (_tensor() for _ in range(5))
    vision = _vision()
    target: Any = SimpleNamespace(
        dp_attention=True,
        _place=Mock(return_value=(tokens, offsets)),
        _embed=Mock(return_value=embedded),
        _split_replica_batch=Mock(side_effect=_Stop),
    )
    with pytest.raises(_Stop):
        MiMoV2Decoder._verify_stream(
            target,
            tokens,
            offsets,
            {},
            None,
            host_merged_offsets=host,
            data_parallel_splits=splits,
            vision=vision,
        )
    target._embed.assert_called_once_with(tokens, vision)
    target._split_replica_batch.assert_called_once_with(
        embedded, offsets, host, splits
    )


def test_registration_uses_the_mimo_batch_processor() -> None:
    model = mimo_v2_modulev3_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.batch_processor_cls is MiMoV2BatchProcessor
    assert model.decoder_cls is MiMoV2Decoder
    assert MiMoV2Decoder.input_layout == (
        "tokens",
        "return_n_logits",
        "logit_rows",
        "input_row_offsets",
        "data_parallel_splits",
        "host_input_row_offsets",
        "kv",
        "vision",
        "ep",
    )


def test_the_dflash_pairing_takes_images() -> None:
    PIPELINE_REGISTRY.register(mimo_v2_modulev3_arch, allow_override=True)
    PIPELINE_REGISTRY.register(mimo_v2_dflash_draft_arch, allow_override=True)
    pairing = spec_decode_architecture(
        mimo_v2_modulev3_arch.name,
        "dflash",
        "DFlashDraftModel",
        prefer_module_v3=True,
    )
    assert pairing is not None
    assert InputModality.IMAGE in pairing.input_modalities
    assert validate_no_images not in pairing.context_validators
