# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""`compute_log_probabilities_ragged` on dragonfly.

Every stock pipeline model with log probabilities compiles this op on load,
and the built-in kernel has no dragonfly target.
This one runs the built-in per-token computation on the dragonfly compute threads:
per output token, the log probabilities of the `2**levels - 1` largest logits,
then of the sampled token.

Each compute thread owns whole output tokens
and reads their logits from DDR with scalar loads.
The op runs only for requests that ask for log probabilities,
so it favors simple code over speed.
"""

from std.math import min

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.logprobs import compute_log_probabilities_1tok
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceContext

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)

from ._device import DRAGONFLY
from .utils import DRAGONFLY_NUM_CORES

comptime _NUM_COMPUTE_THREADS = num_hvx_threads()


# TODO(HWB-1261): Read the logits with HVX once dragonfly serves log probabilities.
def _log_probabilities_kernel[
    in_dtype: DType, levels: Int
](
    lp_logits: Pointer[Float32, MutUnsafeUntrackedOrigin],
    lp_tokens: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    logits: Pointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    tokens: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    sampled_tokens: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    logit_row_offsets: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    token_row_offsets: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    lp_output_offsets: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    num_output_tokens: Int,
    num_logit_rows: Int,
    vocab_size: Int,
    num_tokens: Int,
    batch_size: Int,
    num_cores: Int,
):
    var thread = npu_thread_idx()
    if thread >= _NUM_COMPUTE_THREADS:
        return
    comptime out_per_token = 2**levels if levels > 0 else 1
    var lp_logits_tensor = TileTensor(
        lp_logits, row_major((num_output_tokens, Idx[out_per_token]))
    )
    var lp_tokens_tensor = TileTensor(
        lp_tokens, row_major((num_output_tokens, Idx[out_per_token]))
    )
    var logits_tensor = TileTensor(
        logits, row_major((num_logit_rows, vocab_size))
    )
    var tokens_tensor = TileTensor(tokens, row_major((num_tokens,)))
    var sampled_tokens_tensor = TileTensor(
        sampled_tokens, row_major((batch_size,))
    )
    var logit_row_offsets_tensor = TileTensor(
        logit_row_offsets, row_major((batch_size + 1,))
    )
    var token_row_offsets_tensor = TileTensor(
        token_row_offsets, row_major((batch_size + 1,))
    )
    var lp_output_offsets_tensor = TileTensor(
        lp_output_offsets, row_major((batch_size + 1,))
    )
    for output_index in range(
        npu_core_idx() * _NUM_COMPUTE_THREADS + thread,
        num_output_tokens,
        num_cores * _NUM_COMPUTE_THREADS,
    ):
        compute_log_probabilities_1tok[levels](
            output_index,
            lp_logits_tensor,
            lp_tokens_tensor,
            logits_tensor,
            tokens_tensor,
            sampled_tokens_tensor,
            logit_row_offsets_tensor,
            token_row_offsets_tensor,
            lp_output_offsets_tensor,
        )


@extensibility.register("compute_log_probabilities_ragged", DRAGONFLY)
struct LogProbabilitiesRagged:
    """Computes per-token log probabilities over ragged batches."""

    @staticmethod
    def execute[
        levels: Int
    ](
        lp_logits: Some[Output & Tensor],
        lp_tokens: Some[Output & Tensor],
        logits: Some[Input & Tensor],
        tokens: Some[Input & Tensor],
        sampled_tokens: Some[Input & Tensor],
        logit_row_offsets: Some[Input & Tensor],
        token_row_offsets: Some[Input & Tensor],
        lp_output_offsets: Some[Input & Tensor],
        lp_output_offsets_host: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises -> None:
        comptime assert conforms_to(type_of(lp_logits), TileTensorable)
        comptime assert conforms_to(type_of(lp_tokens), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(type_of(sampled_tokens), TileTensorable)
        comptime assert conforms_to(type_of(logit_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(token_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(lp_output_offsets), TileTensorable)
        comptime assert type_of(lp_logits).rank == 2
        comptime assert type_of(lp_tokens).rank == 2
        comptime assert type_of(logits).rank == 2
        comptime assert type_of(tokens).rank == 1
        comptime assert type_of(sampled_tokens).rank == 1
        comptime assert type_of(logit_row_offsets).rank == 1
        comptime assert type_of(token_row_offsets).rank == 1
        comptime assert type_of(lp_output_offsets).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                t"compute_log_probabilities_ragged: unsupported target"
                t" {ctx.target.device_kind_label()}"
            )

        comptime out_per_token = 2**levels if levels > 0 else 1
        var num_output_tokens = Int(lp_logits.shape()[0].value())
        if Int(lp_tokens.shape()[0].value()) != num_output_tokens:
            raise Error("Mismatch in axis 0 of lp_logits and lp_tokens")
        if Int(lp_logits.shape()[1].value()) != out_per_token:
            raise Error("Axis 1 of lp_logits inconsistent with level setting")
        if Int(lp_tokens.shape()[1].value()) != out_per_token:
            raise Error("Axis 1 of lp_tokens inconsistent with level setting")
        if num_output_tokens == 0:
            return

        var num_cores = min(DRAGONFLY_NUM_CORES, num_output_tokens)
        comptime kernel = _log_probabilities_kernel[
            type_of(logits).dtype, levels
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            lp_logits.to_tile_tensor[DType.float32]()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            lp_tokens.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            logits.to_tile_tensor()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            tokens.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            sampled_tokens.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            logit_row_offsets.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            token_row_offsets.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            lp_output_offsets.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            num_output_tokens,
            Int(logits.shape()[0].value()),
            Int(logits.shape()[1].value()),
            Int(tokens.shape()[0].value()),
            Int(sampled_tokens.shape()[0].value()),
            num_cores,
        )
