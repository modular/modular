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
"""Graph-build test for the verify-row builder on an accelerator.

``return_n_logits`` is a host input while the row offsets live on the
device, so a builder that makes its row range on the host fails at trace
time with "Input values must be on the same device". An eager CPU run
cannot see this, so this traces ``verify_rows`` with device-resident offsets
and lengths.
"""

from __future__ import annotations

from max import functional as F
from max.driver import CPU, Accelerator
from max.dtype import DType
from max.pipelines.speculative.draft_prefix import verify_rows
from max.tensor import Tensor, compilation
from max.tensor.sharding import TensorLayout


def test_verify_rows_trace_with_device_offsets() -> None:
    device = Accelerator(0)

    def rows(
        input_row_offsets: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
    ) -> Tensor:
        return verify_rows(
            input_row_offsets, return_n_logits, lengths=verify_lengths
        )

    staged = compilation.stage(rows)(
        TensorLayout(DType.uint32, ["offsets_len"], device),
        TensorLayout(DType.int64, [1], CPU()),
        TensorLayout(DType.int32, ["requests"], device),
    )
    assert staged is not None


def test_the_gather_of_the_verify_rows_keeps_device_dtype_and_width() -> None:
    device = Accelerator(0)
    gathered: list[Tensor] = []

    def gather(
        hidden: Tensor,
        input_row_offsets: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
    ) -> Tensor:
        rows = verify_rows(
            input_row_offsets, return_n_logits, lengths=verify_lengths
        )
        out = F.gather(hidden, rows, axis=0)
        gathered.append(out)
        return out

    staged = compilation.stage(gather)(
        TensorLayout(DType.bfloat16, ["rows", 8], device),
        TensorLayout(DType.uint32, ["offsets_len"], device),
        TensorLayout(DType.int64, [1], CPU()),
        TensorLayout(DType.int32, ["requests"], device),
    )
    assert staged is not None
    (out,) = gathered
    assert out.device == device
    assert out.dtype == DType.bfloat16
    assert int(out.shape[-1]) == 8
