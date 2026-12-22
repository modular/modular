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
"""Traits of the tile-based fusion structs that the graph compiler generates."""

from layout import TensorLayout, TileTensor
from layout.coord import DynamicCoord
from layout.tile_io import TileCopier


trait ComputeOutputFusionTile(Deinitable, ImplicitlyCopyable, RegisterPassable):
    """Trait for tile-based compute-output fusion structs that transform a
    TileTensor before storing."""

    def compute[
        dtype: DType,
        rank: Int,
        LayoutType: TensorLayout,
        Copier: TileCopier,
    ](
        self,
        tile_coords: DynamicCoord[DType.int, rank],
        copier: Copier,
        val: TileTensor[dtype, LayoutType, MutAnyOrigin],
    ) -> TileTensor[dtype, LayoutType, MutAnyOrigin]:
        ...


trait OutputFusionTile(Deinitable, ImplicitlyCopyable, RegisterPassable):
    """Trait for tile-based output fusion structs that provide custom store
    behavior for a `TileTensor`.

    `store` is terminal (owns the store and
    returns nothing), where `ComputeOutputFusionTile.compute` transforms a tile
    and returns it for the primary kernel to store.

    Takes two copiers, both chosen by the calling kernel: `copier` loads any aux
    epilogue inputs (e.g. a broadcast bias) into local, and `store_copier`
    writes the transformed tile out to the output. Passing the store copier
    (rather than having the graph compiler synthesize one) keeps the copier
    choice with the kernel author.
    """

    def store[
        dtype: DType,
        rank: Int,
        LayoutType: TensorLayout,
        Copier: TileCopier,
        StoreCopier: TileCopier,
    ](
        self,
        tile_coords: DynamicCoord[DType.int, rank],
        copier: Copier,
        store_copier: StoreCopier,
        val: TileTensor[dtype, LayoutType, MutAnyOrigin],
    ):
        ...
