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
"""ops.vocab_shard_lookup tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, ops
from max.graph.graph import KernelLibrary

CPU = DeviceRef.CPU()
GPU = DeviceRef.GPU()


@pytest.mark.parametrize(
    "weight_dtype", [DType.float32, DType.bfloat16, DType.float16]
)
@pytest.mark.parametrize("indices_dtype", [DType.int32, DType.int64])
@pytest.mark.parametrize("indices_shape", [["n"], ["batch", 3]])
def test_vocab_shard_lookup_gathers_without_a_kernel(
    weight_dtype: DType, indices_dtype: DType, indices_shape: list[int | str]
) -> None:
    with Graph(
        "vocab_shard_lookup",
        input_types=[
            TensorType(weight_dtype, [4, 16], CPU),
            TensorType(indices_dtype, indices_shape, CPU),
        ],
    ) as graph:
        weight, indices = (v.tensor for v in graph.inputs)
        out = ops.vocab_shard_lookup(weight, indices, 4, 8)
        assert out.type == TensorType(weight_dtype, [*indices_shape, 16], CPU)
        graph.output(out)
    ir = str(graph)
    assert ir.count("mo.gather(") == 1
    assert "mo.custom" not in ir


@pytest.mark.parametrize("indices_shape", [["n"], ["batch", 3]])
def test_vocab_shard_lookup_stages_the_registered_kernel(
    indices_shape: list[int | str],
) -> None:
    with (
        patch.object(
            KernelLibrary,
            "resolves",
            side_effect=lambda kernel, *_: kernel == "vocab_shard_lookup",
        ),
        patch.object(KernelLibrary, "verify_custom_op"),
        Graph(
            "vocab_shard_lookup",
            input_types=[
                TensorType(DType.bfloat16, [4, 16], GPU),
                TensorType(DType.int64, indices_shape, GPU),
            ],
        ) as graph,
    ):
        weight, indices = (v.tensor for v in graph.inputs)
        out = ops.vocab_shard_lookup(weight, indices, 4, 8)
        assert out.type == TensorType(DType.bfloat16, [*indices_shape, 16], GPU)
        graph.output(out)
    ir = str(graph)
    assert "mo.gather" not in ir
    (custom,) = [line for line in ir.splitlines() if "mo.custom" in line]
    assert 'symbol = "vocab_shard_lookup"' in custom
    assert "vocab_start = 4" in custom
    assert "vocab_end = 8" in custom


def test_vocab_shard_lookup_symbolic_rows() -> None:
    with Graph(
        "vocab_shard_lookup",
        input_types=[
            TensorType(DType.float32, ["rows", 16], CPU),
            TensorType(DType.int64, ["n"], CPU),
        ],
    ) as graph:
        weight, indices = (v.tensor for v in graph.inputs)
        out = ops.vocab_shard_lookup(weight, indices, 0, 4)
        assert out.type == TensorType(DType.float32, ["n", 16], CPU)
        graph.output(out)


@pytest.mark.parametrize(
    "weight_type, indices_type, vocab_start, vocab_end, match",
    [
        (
            TensorType(DType.float32, [4], GPU),
            TensorType(DType.int64, [3], GPU),
            0,
            4,
            "rank-2 weight",
        ),
        (
            TensorType(DType.float32, [4, 16], GPU),
            TensorType(DType.float32, [3], GPU),
            0,
            4,
            "integer indices",
        ),
        (
            TensorType(DType.float32, [4, 16], GPU),
            TensorType(DType.int64, [3], CPU),
            0,
            4,
            "same device",
        ),
        (
            TensorType(DType.float32, [4, 16], GPU),
            TensorType(DType.int64, [3], GPU),
            -1,
            3,
            "0 <= vocab_start <= vocab_end",
        ),
        (
            TensorType(DType.float32, ["rows", 16], GPU),
            TensorType(DType.int64, [3], GPU),
            8,
            4,
            "0 <= vocab_start <= vocab_end",
        ),
        (
            TensorType(DType.float32, [4, 16], GPU),
            TensorType(DType.int64, [3], GPU),
            4,
            12,
            r"has 4 rows, but \[4, 12\) spans 8",
        ),
    ],
)
def test_vocab_shard_lookup_rejects(
    weight_type: TensorType,
    indices_type: TensorType,
    vocab_start: int,
    vocab_end: int,
    match: str,
) -> None:
    with Graph(
        "vocab_shard_lookup", input_types=[weight_type, indices_type]
    ) as graph:
        weight, indices = (v.tensor for v in graph.inputs)
        with pytest.raises(ValueError, match=match):
            ops.vocab_shard_lookup(weight, indices, vocab_start, vocab_end)
