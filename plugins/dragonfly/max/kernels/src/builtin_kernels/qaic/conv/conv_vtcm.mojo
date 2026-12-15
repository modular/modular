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
"""VTCM allocation for the FP16 implicit-GEMM Conv2D kernel."""

from qaic_std.hmx import HMX_ALIGNMENT, HMXMatmulDims
from qaic_std.vtcm import VTCMAllocator


comptime CONV_VTCM_TOTAL: Int = 8 * 1024 * 1024
comptime CONV_VTCM_SLACK: Int = 256 * 1024


@inline(.always)
def conv_vtcm_fits(mc: Int, kc: Int, nc: Int) -> Bool:
    """Returns whether one Conv2D tile fits the single-B VTCM layout."""
    var footprint = 4 * mc * kc + 4 * kc * nc + 4 * mc * nc
    return footprint <= CONV_VTCM_TOTAL - CONV_VTCM_SLACK


struct Conv2DVtcm:
    """Owns one NSP's VTCM buffers for the Conv2D execution loop."""

    @__allow_legacy_any_origin_fields
    var Ac_raw: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Ac_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc_out: Pointer[UInt8, MutUnsafeAnyOrigin]

    var dims: HMXMatmulDims

    def __init__(out self, mc: Int, kc: Int, nc: Int):
        assert conv_vtcm_fits(mc, kc, nc), "Conv2D VTCM tile exceeds capacity"
        var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
        var ac_bytes = mc * kc * 2
        var bc_bytes = kc * nc * 2
        var cc_bytes = mc * nc * 2

        self.Ac_raw = vtcm.alloc(ac_bytes)
        self.Ac_crouton = vtcm.alloc(ac_bytes)
        self.Bc_raw = vtcm.alloc(bc_bytes)
        self.Bc_crouton = vtcm.alloc(bc_bytes)
        self.Cc_crouton = vtcm.alloc(cc_bytes)
        self.Cc_out = vtcm.alloc(cc_bytes)

        self.dims = HMXMatmulDims(mc, nc, kc)
