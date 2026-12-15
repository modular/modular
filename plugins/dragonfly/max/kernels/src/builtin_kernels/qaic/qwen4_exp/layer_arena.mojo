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
"""The scratch arena of the Dragonfly `qwen4_exp` layer ops (decode, and prefill per
row class), allocated once per (device, kind, size) and kept for the process."""

from std.ffi import _get_global_or_null, external_call
from std.memory.alloc import Layout, alloc

from max.gpu.host import DeviceBuffer, DeviceContext

from ..glm53.layer_common import PREFILL_ROWS


def prefill_row_class(tokens: Int) -> Int:
    """The power-of-two multiple of `PREFILL_ROWS` that holds `tokens` rows:
    the row count every prefill arena and scratch is sized for."""
    var rows_cap = PREFILL_ROWS
    while rows_cap < tokens:
        rows_cap *= 2
    return rows_cap


struct _HeldArena(Movable):
    """One device's decode arena of one kind and size, kept for the
    process."""

    var buffer: DeviceBuffer[DType.uint8]

    def __init__(out self, var buffer: DeviceBuffer[DType.uint8]):
        self.buffer = buffer^


def dragonfly_layer_decode_arena(
    ctx: DeviceContext, kind: StaticString, bytes: Int
) raises -> DeviceBuffer[DType.uint8]:
    """A `bytes`-byte decode arena for the `kind` layer op on `ctx`'s device:
    the same buffer on every call with the same (device, kind, bytes)."""
    var name = String(
        t"DRAGONFLY_QWEN4_EXP_{kind}_ARENA_{Int(ctx.device().id)}_{bytes}"
    )
    var found = _get_global_or_null(name)
    if case .some(found) = found:
        var held = found.unsafe_bitcast[_HeldArena]().unsafe_origin_cast[
            MutUnsafeAnyOrigin
        ]()
        return held[].buffer
    var held = (
        alloc(Layout[_HeldArena](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )
    held.unsafe_write(_HeldArena(ctx.enqueue_create_buffer[DType.uint8](bytes)))
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(name), held.unsafe_bitcast[NoneType]()
    )
    return held[].buffer
