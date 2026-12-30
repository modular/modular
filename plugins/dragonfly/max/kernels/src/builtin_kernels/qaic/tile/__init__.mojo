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
"""TileTensor integration surface for Dragonfly kernels."""

from ..dma import copy, wait, copy_async, copy_sync
from .alloc import alloc, VTCMAllocator
from .crouton_packing import (
    crouton_pack,
    crouton_pack4,
    crouton_unpack,
    crouton_unpack4,
)
from .crouton_convert import from_crouton, to_crouton
from .crouton_layout import (
    CROUTON_DEPTH,
    CROUTON_SUBTILE_BYTES,
    CROUTON_TILE_BYTES,
    CroutonAtomLayout,
    CroutonGridOrder,
    CroutonLayout,
    CroutonOrder,
    DynamicCroutonLayout,
    assert_one_crouton,
    crouton_atom_layout,
    crouton_layout,
    crouton_row_group,
    crouton_tile_cols,
    crouton_tile_elements,
    crouton_tile_rows,
)
