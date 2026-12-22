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
"""The input types of decoders that take the batch's logit rows.

An int32 ``logit_rows`` input takes the slot of ``return_n_logits``, and the
graph takes no logit count.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.legacy.graph_groups import RaggedBatch
from max.nn.outputs import LogitRows
from max.pipelines.architectures.llama3_modulev3.llama3 import Llama3Decoder
from max.pipelines.architectures.muse_glimmer.modules import MuseGlimmerDecoder
from max.pipelines.architectures.muse_spark.modules import MuseSparkDecoder
from max.pipelines.architectures.qwen3_5_modulev3.qwen3_5 import Qwen3_5Decoder
from max.pipelines.lib.interfaces import modulev3_ragged_kv_symbolic_input_tree
from max.pipelines.lib.module_registration import decoder_input_types
from max.pipelines.lib.output_tail import build_logit_rows
from max.pipelines.lib.role_contracts import DecoderInputs

_ROW_TAKERS = (MuseGlimmerDecoder, MuseSparkDecoder)

_CANONICAL_ORDER = tuple(
    field.name for field in dataclasses.fields(DecoderInputs)
)


def _kv_params(device: DeviceRef) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=2,
        head_dim=8,
        num_layers=1,
        devices=(device,),
    )


@pytest.mark.parametrize(
    "decoder", _ROW_TAKERS, ids=lambda cls: cls.__qualname__
)
def test_logit_rows_takes_the_logit_count_slot(decoder: type) -> None:
    """Every registered decoder takes the rows, and they take the slot."""
    device = DeviceRef.GPU(0)
    layout = getattr(decoder, "input_layout", None)
    inputs = decoder_input_types(
        _kv_params(device),
        device,
        logit_rows=True,
        input_layout=layout,
    )

    produced = list(inputs)
    assert "return_n_logits" not in produced
    rows = inputs["logit_rows"]
    assert isinstance(rows, TensorType)
    assert (rows.dtype, rows.rank, rows.device) == (
        DType.int32,
        1,
        device,
    )
    built = build_logit_rows(np.array([0, 1], np.uint32), LogitRows.LAST)
    assert DType.from_numpy(built.dtype) == rows.dtype

    order = _CANONICAL_ORDER if layout is None else tuple(layout)
    slot = order.index("return_n_logits")
    fields_before = sum(1 for name in order[:slot] if name in produced)
    assert produced.index("logit_rows") == fields_before


def test_modulev3_tree_puts_the_rows_in_the_logit_count_slot() -> None:
    """The compile-path tree swaps the count for the rows, nothing moves."""
    device = DeviceRef.GPU(0)
    tree = modulev3_ragged_kv_symbolic_input_tree(
        kv_params=_kv_params(device), device_refs=[device], logit_rows=True
    )
    batch = tree["batch"]
    assert isinstance(batch, RaggedBatch)
    assert list(batch) == ["tokens", "logit_rows", "row_offsets"]
    for name, dtype, expected_device in (
        ("tokens", DType.int64, device),
        ("logit_rows", DType.int32, device),
        ("row_offsets", DType.uint32, device),
    ):
        entry = batch[name]
        assert isinstance(entry, TensorType)
        assert (entry.dtype, entry.device) == (dtype, expected_device)


def test_llama3_rows_sit_between_the_offsets_and_the_kv() -> None:
    """The registered Llama3 decoder takes the rows in the count's slot,
    between the row offsets and the KV tree."""
    device = DeviceRef.GPU(0)
    inputs = decoder_input_types(
        _kv_params(device),
        device,
        logit_rows=True,
        input_layout=getattr(Llama3Decoder, "input_layout", None),
    )
    assert list(inputs) == [
        "tokens",
        "input_row_offsets",
        "logit_rows",
        "kv",
    ]
    rows = inputs["logit_rows"]
    assert isinstance(rows, TensorType)
    assert (rows.dtype, rows.device) == (DType.int32, device)


def test_the_spec_pairs_target_carries_rows_not_a_count() -> None:
    """The Qwen3.5 speculative pair's target decoder exports the rows in
    the count's slot: its own input tree names no ``return_n_logits``."""
    device = DeviceRef.GPU(0)
    inputs = decoder_input_types(
        _kv_params(device),
        device,
        logit_rows=True,
        input_layout=Qwen3_5Decoder.input_layout,
    )
    produced = list(inputs)
    assert "return_n_logits" not in produced
    # The count's slot is third in this layout.
    assert produced.index("logit_rows") == 2
    rows = inputs["logit_rows"]
    assert isinstance(rows, TensorType)
    assert (rows.dtype, rows.device) == (DType.int32, device)
