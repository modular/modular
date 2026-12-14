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
"""Defines the compile-time hooks a backend implements to customize `layout`.
"""

from std._plugin.selector import Plugin
from std.collections.string.string_span import _get_kgen_string
from std.memory import AddressSpace

from ..layout import TensorLayout
from ..owned_tensor import OwnedGPUEngine, OwnedTensorEngine
from ..tensor_engine import DefaultEngine, TensorEngine


trait LayoutPluginHooks(Plugin):
    """Defines compile-time hooks for target-specific `layout` behavior."""

    comptime name: __mlir_type.`!kgen.string`
    """The stable plugin identifier used by the target selector."""

    comptime TensorEngineFor[
        L: TensorLayout, A: AddressSpace
    ]: TensorEngine = DefaultEngine[element_width=1]
    """The `TensorEngine` backing a tile of layout `L` in address space `A`.

    Some targets want one engine for every space; others need a different one
    per space -- an accelerator whose global memory is a memref but whose
    scratch is an ordinary pointer, say. A backend whose handle bakes in the
    tile's static extents reads them from `L`.
    """

    # TODO(GPUA-172): Delete once a backend's plugin defines what the built-in
    # address space names mean on it.
    comptime global_address_space: AddressSpace = AddressSpace.generic
    """The address space a kernel sees device global memory in."""

    comptime OwnedEngineFor[
        LayoutType: TensorLayout, address_space: AddressSpace
    ]: OwnedTensorEngine = OwnedGPUEngine[]
    """The `OwnedTensorEngine` that allocates a tile of layout `LayoutType` that
    a kernel owns, in address space `address_space`."""

    @staticmethod
    def tile_shape[
        OutLayout: TensorLayout, elem_bytes: Int
    ]() -> Tuple[Int, Int]:
        """The `(rows, cols)` of one tile, for an output of layout `OutLayout`
        whose widest tile element has `elem_bytes` bytes. The tile must divide
        the output's extents."""
        return (16, 16)

    comptime stage_shape[tile_shape: Tuple[Int, Int]]: Tuple[Int, Int] = (1, 1)
    """The shape of the part of a `tile_shape` tile that one thread stages.

    By default, each thread of a block stages one element of the tile, so the
    shape is `(1, 1)`.
    """


struct DefaultLayoutPlugin(LayoutPluginHooks):
    """Provides the default `layout` behavior."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["default"]()
