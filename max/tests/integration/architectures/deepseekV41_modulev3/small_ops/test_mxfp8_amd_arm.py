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
"""The dense MXFP8 projections' AMD arm, traced on CPU.

The SM100 block-scaled matmul and its scale interleave do not compile for
AMD, so on AMD every projection runs the AMD block-scaled matmul on
row-major scales, with N and K zero-padded to whole 128-element tiles, and
Engram's ``wkv`` de-interleaves its gather's atom-layout scales. These
check the wiring without compiling a graph; the padding's numerics were
measured on MI355.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.pipelines.architectures.deepseekV41_modulev3.layers import (
    engram,
    mxfp8_linear,
)
from max.tensor import Tensor

_ROWS = 8


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize(("group_rows", "padded_n"), [(128, 128), (64, 128)])
@pytest.mark.parametrize(("k", "padded_k"), [(128, 128), (96, 128)])
def test_amd_projection_reads_row_major_scales(
    groups: int,
    group_rows: int,
    padded_n: int,
    k: int,
    padded_k: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each group's matmul is the AMD op, and nothing is interleaved."""
    amd_matmul = MagicMock(wraps=mxfp8_linear.dynamic_block_scaled_matmul_amd)
    interleave = MagicMock(wraps=mxfp8_linear.block_scales_interleave)
    monkeypatch.setattr(mxfp8_linear, "_is_amd_gpu", lambda: True)
    monkeypatch.setattr(
        mxfp8_linear, "dynamic_block_scaled_matmul_amd", amd_matmul
    )
    monkeypatch.setattr(mxfp8_linear, "block_scales_interleave", interleave)
    with F.lazy():
        x = Tensor.zeros([_ROWS, groups * k], dtype=DType.bfloat16)
        weight = Tensor.zeros(
            [groups * group_rows, k],
            dtype=DType.float8_e4m3fn,
            device=x.device,
        )
        scale = Tensor.zeros(
            [groups * group_rows // 32, k // 32],
            dtype=DType.float8_e8m0fnu,
            device=x.device,
        )
        out = mxfp8_linear.grouped_dense_op(x, weight, scale, group_rows)

        assert out.dtype == DType.bfloat16
        assert list(out.shape) == [_ROWS, groups * group_rows]

    assert amd_matmul.call_count == groups
    interleave.assert_not_called()
    for call in amd_matmul.call_args_list:
        codes, weight_codes, a_scales, b_scales = call.args
        assert list(codes.shape) == [_ROWS, padded_k]
        assert list(weight_codes.shape) == [padded_n, padded_k]
        assert list(a_scales.shape) == [_ROWS, padded_k // 32]
        assert list(b_scales.shape) == [padded_n, padded_k // 32]


def test_engram_atom_scales_reach_rows_in_kernel_order() -> None:
    """The de-interleave permutation inverts the gather's atom indexing."""
    tiles, k_blocks = 2, 8
    rows = np.arange(tiles * 128 * k_blocks, dtype=np.int32).reshape(
        tiles * 128, k_blocks
    )
    atoms = np.empty((tiles, k_blocks // 4, 32, 4, 4), dtype=np.int32)
    for m in range(tiles * 128):
        for k in range(k_blocks):
            atoms[m // 128, k // 4, m % 32, (m % 128) // 32, k % 4] = rows[m, k]

    np.testing.assert_array_equal(
        atoms.transpose(engram._ATOM_TO_ROWS).reshape(-1, k_blocks), rows
    )
    with F.lazy():
        traced = F.functional(engram._atom_scales_to_rows)(
            Tensor.zeros(atoms.shape, dtype=DType.int32)
        )

        assert list(traced.shape) == [tiles * 128, k_blocks]


def test_engram_project_runs_the_amd_matmul_on_row_major_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On AMD, ``Engram._project`` sends row-major scales to the AMD op."""
    amd_matmul = MagicMock(wraps=engram.dynamic_block_scaled_matmul_amd)
    interleave = MagicMock(wraps=engram._interleave_op)
    monkeypatch.setattr(engram, "_is_amd_gpu", lambda: True)
    monkeypatch.setattr(engram, "dynamic_block_scaled_matmul_amd", amd_matmul)
    monkeypatch.setattr(engram, "_interleave_op", interleave)
    tokens, k, n = 200, 256, 128
    with F.lazy():
        codes = Tensor.zeros([tokens, k], dtype=DType.float8_e4m3fn)
        # Only ``wkv`` is read; the hash layout the constructor builds is not.
        layer = engram.Engram.__new__(engram.Engram)
        Module.__init__(layer)
        layer.wkv = engram._WkvWeight()
        layer.wkv.weight = Tensor.zeros([n, k], dtype=DType.float8_e4m3fn)
        # One E8M0 scale per 32x32 weight block.
        layer.wkv.scale = Tensor.zeros(
            [n // 32, k // 32], dtype=DType.float8_e8m0fnu
        )
        out = layer._project(
            codes,
            # Two 128-row atom groups of [32, 4, 4] scales over k / 128 tiles.
            Tensor.zeros([2, k // 128, 32, 4, 4], dtype=DType.float8_e8m0fnu),
        )

        assert list(out.shape) == [tokens, n]

    interleave.assert_not_called()
    amd_matmul.assert_called_once()
    a_scales, b_scales = amd_matmul.call_args.args[2:4]
    assert list(a_scales.shape) == [256, k // 32]
    assert list(b_scales.shape) == [n, k // 32]
