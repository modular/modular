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
"""Tensor Memory Accelerator descriptor encoding (`M_driver_tma.h`)."""

from std.memory import MutOpaquePointer

from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    HALFunction,
    HALSymbolGroup,
    PluginResultCode,
)
from ..status import STATUS_SUCCESS, HALError


trait TensorMapV1(TrivialRegisterPassable):
    """Encodes the 128-byte descriptors a TMA engine copies through.

    The integer enum arguments use the encodings of the `max.gpu.host` TMA
    enums, which the plugin maps to its vendor's.
    """

    # Status messages are driver-scoped, hence the `RawDriver` argument.
    def encode_tiled(
        self,
        driver: RawDriver,
        context: ContextHandle,
        tensor_map: MutOpaquePointer[_],
        data_type: Int32,
        rank: Int32,
        global_device_address: UInt64,
        global_dim: Pointer[mut=False, UInt64, _],
        global_strides: Pointer[mut=False, UInt64, _],
        box_dim: Pointer[mut=False, UInt32, _],
        element_strides: Pointer[mut=False, UInt32, _],
        interleave: Int32,
        swizzle: Int32,
        l2_promotion: Int32,
        oob_fill: Int32,
    ) raises HALError:
        """Encodes a tiled descriptor into `tensor_map` (128 host bytes)."""
        ...

    def encode_im2col(
        self,
        driver: RawDriver,
        context: ContextHandle,
        tensor_map: MutOpaquePointer[_],
        data_type: Int32,
        rank: Int32,
        global_device_address: UInt64,
        global_dim: Pointer[mut=False, UInt64, _],
        global_strides: Pointer[mut=False, UInt64, _],
        pixel_box_lower_corner: Pointer[mut=False, Int32, _],
        pixel_box_upper_corner: Pointer[mut=False, Int32, _],
        channels_per_pixel: Int32,
        pixels_per_column: Int32,
        element_strides: Pointer[mut=False, UInt32, _],
        interleave: Int32,
        swizzle: Int32,
        l2_promotion: Int32,
        oob_fill: Int32,
    ) raises HALError:
        """Encodes an im2col descriptor into `tensor_map` (128 host bytes)."""
        ...


struct RawPluginTensorMap(HALSymbolGroup, TensorMapV1):
    """The `tensor_map` group of `M_driver_tma.h` (CUDA)."""

    comptime manifest_group = "tensor_map"
    comptime manifest_required = False

    # The array parameters mirror the C header's `const uint64_t *` /
    # `const uint32_t *` types; the device address is a `uint64_t` like the
    # other device-address parameters in the ABI.
    var tensor_map_encode_tiled: HALFunction[
        "M_driver_tensor_map_encode_tiled",
        def[
            tensor_map_origin: MutOrigin,
            global_dim_origin: ImmOrigin,
            global_strides_origin: ImmOrigin,
            box_dim_origin: ImmOrigin,
            element_strides_origin: ImmOrigin,
        ](
            context: ContextHandle,
            tensor_map: OpaquePointer[tensor_map_origin],
            data_type: Int32,
            rank: Int32,
            global_device_address: UInt64,
            global_dim: Pointer[UInt64, global_dim_origin],
            global_strides: Pointer[UInt64, global_strides_origin],
            box_dim: Pointer[UInt32, box_dim_origin],
            element_strides: Pointer[UInt32, element_strides_origin],
            interleave: Int32,
            swizzle: Int32,
            l2_promotion: Int32,
            oob_fill: Int32,
        ) thin abi("C") -> PluginResultCode,
    ]
    var tensor_map_encode_im2col: HALFunction[
        "M_driver_tensor_map_encode_im2col",
        def[
            tensor_map_origin: MutOrigin,
            global_dim_origin: ImmOrigin,
            global_strides_origin: ImmOrigin,
            lower_corner_origin: ImmOrigin,
            upper_corner_origin: ImmOrigin,
            element_strides_origin: ImmOrigin,
        ](
            context: ContextHandle,
            tensor_map: OpaquePointer[tensor_map_origin],
            data_type: Int32,
            rank: Int32,
            global_device_address: UInt64,
            global_dim: Pointer[UInt64, global_dim_origin],
            global_strides: Pointer[UInt64, global_strides_origin],
            pixel_box_lower_corner: Pointer[Int32, lower_corner_origin],
            pixel_box_upper_corner: Pointer[Int32, upper_corner_origin],
            channels_per_pixel: Int32,
            pixels_per_column: Int32,
            element_strides: Pointer[UInt32, element_strides_origin],
            interleave: Int32,
            swizzle: Int32,
            l2_promotion: Int32,
            oob_fill: Int32,
        ) thin abi("C") -> PluginResultCode,
    ]

    def encode_tiled(
        self,
        driver: RawDriver,
        context: ContextHandle,
        tensor_map: MutOpaquePointer[_],
        data_type: Int32,
        rank: Int32,
        global_device_address: UInt64,
        global_dim: Pointer[mut=False, UInt64, _],
        global_strides: Pointer[mut=False, UInt64, _],
        box_dim: Pointer[mut=False, UInt32, _],
        element_strides: Pointer[mut=False, UInt32, _],
        interleave: Int32,
        swizzle: Int32,
        l2_promotion: Int32,
        oob_fill: Int32,
    ) raises HALError:
        var status = self.tensor_map_encode_tiled.get()(
            context,
            tensor_map,
            data_type,
            rank,
            global_device_address,
            global_dim,
            global_strides,
            box_dim,
            element_strides,
            interleave,
            swizzle,
            l2_promotion,
            oob_fill,
        )
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to encode tiled tensor map: {err.message}"
                ),
            )

    def encode_im2col(
        self,
        driver: RawDriver,
        context: ContextHandle,
        tensor_map: MutOpaquePointer[_],
        data_type: Int32,
        rank: Int32,
        global_device_address: UInt64,
        global_dim: Pointer[mut=False, UInt64, _],
        global_strides: Pointer[mut=False, UInt64, _],
        pixel_box_lower_corner: Pointer[mut=False, Int32, _],
        pixel_box_upper_corner: Pointer[mut=False, Int32, _],
        channels_per_pixel: Int32,
        pixels_per_column: Int32,
        element_strides: Pointer[mut=False, UInt32, _],
        interleave: Int32,
        swizzle: Int32,
        l2_promotion: Int32,
        oob_fill: Int32,
    ) raises HALError:
        var status = self.tensor_map_encode_im2col.get()(
            context,
            tensor_map,
            data_type,
            rank,
            global_device_address,
            global_dim,
            global_strides,
            pixel_box_lower_corner,
            pixel_box_upper_corner,
            channels_per_pixel,
            pixels_per_column,
            element_strides,
            interleave,
            swizzle,
            l2_promotion,
            oob_fill,
        )
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to encode im2col tensor map: {err.message}"
                ),
            )
