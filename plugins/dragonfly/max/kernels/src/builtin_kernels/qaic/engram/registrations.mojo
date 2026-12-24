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
"""`engram.dragonfly.gate` and `engram.dragonfly.gate_masked` registrations. See
`.gate`'s module docstring for the math and the work split."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from .gate import ENGRAM_HC_MULT, ENGRAM_HIDDEN, ENGRAM_KV_COLS, engram_gate


@always_inline
def _ptr[
    dtype: DType
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[dtype]()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


def _check(
    name: StaticString,
    output: Some[Tensor],
    hidden: Some[Tensor],
    kv: Some[Tensor],
    q_weight: Some[Tensor],
    k_weight: Some[Tensor],
) raises:
    """Raises unless the shapes are the gate's, dense and contiguous."""
    comptime assert type_of(output).rank == 3
    comptime assert type_of(hidden).rank == 3
    comptime assert type_of(kv).rank == 2
    comptime assert type_of(q_weight).rank == 2
    comptime assert type_of(k_weight).rank == 2
    var tokens = Int(hidden.shape()[0].value())
    if (
        Int(hidden.shape()[1].value()) != ENGRAM_HC_MULT
        or Int(hidden.shape()[2].value()) != ENGRAM_HIDDEN
    ):
        raise Error(name, ": hidden must be [T, 4, 5120]")
    if (
        Int(output.shape()[0].value()) != tokens
        or Int(output.shape()[1].value()) != ENGRAM_HC_MULT
        or Int(output.shape()[2].value()) != ENGRAM_HIDDEN
    ):
        raise Error(name, ": output must match hidden's shape")
    if (
        Int(kv.shape()[1].value()) != ENGRAM_KV_COLS
        or Int(kv.shape()[0].value()) > tokens
    ):
        raise Error(name, ": kv must be [kv_tokens <= T, 25600]")
    if (
        Int(q_weight.shape()[0].value()) != ENGRAM_HC_MULT
        or Int(q_weight.shape()[1].value()) != ENGRAM_HIDDEN
        or Int(k_weight.shape()[0].value()) != ENGRAM_HC_MULT
        or Int(k_weight.shape()[1].value()) != ENGRAM_HIDDEN
    ):
        raise Error(name, ": q_weight and k_weight must be [4, 5120]")


@extensibility.register("engram.dragonfly.gate", DRAGONFLY)
struct EngramDragonflyGate:
    """Adds each token's gated Engram value into its four residual copies:
    `output [T, 4, 5120]` from `hidden [T, 4, 5120]`, the `wkv` output
    `kv [kv_tokens, 25600]` (`kv_tokens <= T`; later tokens pass through),
    `q_weight [4, 5120]` and `k_weight [4, 5120]`, all fp16 or all bf16."""

    @staticmethod
    def execute[
        epsilon: Float32,
    ](
        output: Some[Output & Tensor],
        hidden: Some[Input & Tensor],
        kv: Some[Input & Tensor],
        q_weight: Some[Input & Tensor],
        k_weight: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output).dtype
        comptime assert type_of(hidden).dtype == dtype
        comptime assert type_of(kv).dtype == dtype
        comptime assert type_of(q_weight).dtype == dtype
        comptime assert type_of(k_weight).dtype == dtype
        _check("engram.dragonfly.gate", output, hidden, kv, q_weight, k_weight)
        var tokens = Int(hidden.shape()[0].value())
        engram_gate[masked=False, epsilon=epsilon](
            _ptr[dtype](output),
            _ptr[dtype](hidden),
            _ptr[dtype](kv),
            _ptr[dtype](q_weight),
            _ptr[dtype](k_weight),
            _ptr[dtype](hidden).unsafe_bitcast[UInt8](),
            tokens,
            Int(kv.shape()[0].value()),
            ENGRAM_HC_MULT * ENGRAM_HIDDEN,
            ENGRAM_HIDDEN,
            ENGRAM_KV_COLS,
            ENGRAM_HIDDEN,
            0,
            ENGRAM_HC_MULT * ENGRAM_HIDDEN,
            ENGRAM_HIDDEN,
            ctx,
        )


@extensibility.register("engram.dragonfly.gate_masked", DRAGONFLY)
struct EngramDragonflyGateMasked:
    """`engram.dragonfly.gate` with `token_mask [kv_tokens]` bool: a token whose
    entry is false passes through."""

    @staticmethod
    def execute[
        epsilon: Float32,
    ](
        output: Some[Output & Tensor],
        hidden: Some[Input & Tensor],
        kv: Some[Input & Tensor],
        q_weight: Some[Input & Tensor],
        k_weight: Some[Input & Tensor],
        token_mask: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output).dtype
        comptime assert type_of(hidden).dtype == dtype
        comptime assert type_of(kv).dtype == dtype
        comptime assert type_of(q_weight).dtype == dtype
        comptime assert type_of(k_weight).dtype == dtype
        comptime assert type_of(token_mask).dtype == DType.bool
        comptime assert type_of(token_mask).rank == 1
        _check(
            "engram.dragonfly.gate_masked",
            output,
            hidden,
            kv,
            q_weight,
            k_weight,
        )
        var kv_tokens = Int(kv.shape()[0].value())
        if Int(token_mask.shape()[0].value()) != kv_tokens:
            raise Error(
                "engram.dragonfly.gate_masked: token_mask must have one entry"
                " per kv row"
            )
        engram_gate[masked=True, epsilon=epsilon](
            _ptr[dtype](output),
            _ptr[dtype](hidden),
            _ptr[dtype](kv),
            _ptr[dtype](q_weight),
            _ptr[dtype](k_weight),
            _ptr[DType.bool](token_mask).unsafe_bitcast[UInt8](),
            Int(hidden.shape()[0].value()),
            kv_tokens,
            ENGRAM_HC_MULT * ENGRAM_HIDDEN,
            ENGRAM_HIDDEN,
            ENGRAM_KV_COLS,
            ENGRAM_HIDDEN,
            1,
            ENGRAM_HC_MULT * ENGRAM_HIDDEN,
            ENGRAM_HIDDEN,
            ctx,
        )
