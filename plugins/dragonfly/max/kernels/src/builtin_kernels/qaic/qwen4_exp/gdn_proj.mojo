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
"""`qwen4_exp.gdn_proj`: the GDN decode layer's MXFP8 projection GEMVs on a
prestaged activation ."""

from qaic_std.sync import _syncht

from ..gemv_mxfp8 import (
    MXFP8_PRESTAGED_WIN_CHUNKS,
    gemv_mxfp8_prestaged_kernel,
    gemv_mxfp8_prestaged_vtcm_bytes,
)
from ..glm53.layer_common import F16Ptr, U8Ptr
from .vtcm_map import assert_below_resident


@always_inline
def gdn_gemv_mxfp8_prestaged[
    num_cores: Int, max_rows: Int
](
    c0: F16Ptr,
    w0: U8Ptr,
    n0: Int,
    c1: F16Ptr,
    w1: U8Ptr,
    n1: Int,
    a_vtcm: F16Ptr,
    rows: Int,
    K: Int,
    core_lo: Int = 0,
    core_cnt: Int = 0,
):
    """`c0[rows, n0] = a @ dequant(w0)^T` and `c1[rows, n1] = a @ dequant(w1)^T`
    (`n1 == 0` for one weight) on `a_vtcm[rows, K]` already in this core's
    VTCM."""
    assert_below_resident(
        gemv_mxfp8_prestaged_vtcm_bytes(K, n0 + n1, max_rows, core_cnt)
    )
    comptime for m in range(1, max_rows + 1):
        if rows == m:
            # One row applies each block's scale once (fp32 association only).
            gemv_mxfp8_prestaged_kernel[
                num_cores,
                m,
                MXFP8_PRESTAGED_WIN_CHUNKS,
                m == 1,
            ](c0, w0, n0, c1, w1, n1, a_vtcm, K, core_lo, core_cnt)
    _syncht()
