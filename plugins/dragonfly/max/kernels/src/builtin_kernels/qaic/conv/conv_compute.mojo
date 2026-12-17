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
"""HMX computation for FP16 implicit-GEMM Conv2D tiles."""

from qaic_std.hmx import hmx_crouton_matmul_16b, hmx_matmul_bias_init_16b
from ..tile.hmx_crouton import (
    hmx_matmul_crouton_to_rm_16b,
)
from qaic_max.sync import sync_threads
from qaic_std.target import num_hvx_threads

from .conv_vtcm import Conv2DVtcm


comptime _NUM_HVX: Int = num_hvx_threads()
comptime _FP16_PER_VECTOR: Int = 64
# TODO(dragonfly): the Mojo converters have no caller limit; lift this cap once a
# v81 device can run the kernels.
comptime _NUM_CROUTON_HVX: Int = min(_NUM_HVX, 4)
comptime _CONVERT_REPLICATION: Int = _NUM_HVX // _NUM_CROUTON_HVX


@inline(.always)
def compute_product_tile(
    vtcm: Conv2DVtcm,
    b_crouton: ImmPointer[UInt8, _],
    is_hmx: Bool,
):
    """Computes one K-tile product into the temporary C crouton."""
    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
        _ = hmx_crouton_matmul_16b(
            vtcm.Cc_crouton,
            vtcm.Ac_crouton,
            b_crouton,
            Pointer(to=vtcm.dims),
            clear_acc=True,
            write_dst=True,
        )


@inline(.never)
def accumulate_product_tile(
    vtcm: Conv2DVtcm,
    MC: Int,
    NC: Int,
    is_first_k: Bool,
    thread_id: UInt32,
):
    """Folds one temporary C crouton into its output accumulator."""
    debug_assert(MC % 32 == 0 and NC % 32 == 0, "MC and NC must be HMX aligned")
    if thread_id < UInt32(_NUM_HVX):
        var product = vtcm.Cc_crouton.unsafe_bitcast[Float16]()
        var accumulator = vtcm.Cc_out.unsafe_bitcast[Float16]()
        var num_chunks = (MC * NC) // _FP16_PER_VECTOR
        for chunk in range(Int(thread_id), num_chunks, _NUM_HVX):
            var offset = chunk * _FP16_PER_VECTOR
            var partial = product.unsafe_offset(offset).unsafe_load[
                width=_FP16_PER_VECTOR
            ]()
            if is_first_k:
                accumulator.unsafe_offset(offset).unsafe_store(partial)
            else:
                var accumulator_chunk = accumulator.unsafe_offset(offset)
                accumulator_chunk.unsafe_store(
                    accumulator_chunk.unsafe_load[width=_FP16_PER_VECTOR]()
                    + partial
                )


@inline(.always)
def _convert_crouton_tile(
    vtcm: Conv2DVtcm,
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    thread_id: UInt32,
):
    if thread_id < UInt32(_NUM_CROUTON_HVX):
        comptime for rep in range(_CONVERT_REPLICATION):
            var converter_thread = Int32(
                Int(thread_id) + rep * _NUM_CROUTON_HVX
            )
            _ = hmx_matmul_crouton_to_rm_16b(
                dst,
                src,
                Pointer(to=vtcm.dims.out_flat).unsafe_bitcast[UInt8](),
                Pointer(to=vtcm.dims.out_crouton).unsafe_bitcast[UInt8](),
                converter_thread,
            )
    sync_threads(thread_id)


@inline(.always)
def finalize_product_tile(
    vtcm: Conv2DVtcm,
    thread_id: UInt32,
):
    """Unpacks the current HMX product directly into row-major staging."""
    _convert_crouton_tile(vtcm, vtcm.Cc_out, vtcm.Cc_crouton, thread_id)


@inline(.always)
def finalize_accumulator_tile(
    vtcm: Conv2DVtcm,
    thread_id: UInt32,
):
    """Unpacks one crouton accumulator into the shared row-major C tile."""
    _convert_crouton_tile(
        vtcm,
        vtcm.Cc_crouton,
        vtcm.Cc_out,
        thread_id,
    )
