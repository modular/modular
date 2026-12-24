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
# Host-only: the resident shared-expert layout deals every gate|up tile and
# down row tile once, inside the reservation and the handle store.

from std.math import ceildiv
from std.testing import assert_equal, assert_true

from builtin_kernels.qaic.ffn_mega_moe.ffn_layer_gemv import FFN_W_MXFP8
from builtin_kernels.qaic.gemv_mxfp6 import _TILE_ROWS
from builtin_kernels.qaic.glm53.common import NUM_COMPUTE_THREADS
from builtin_kernels.qaic.qwen4_exp.moe_layer import (
    _SHARED_GU_SLOTS_MAX,
    _SHARED_HANDLE_WORDS,
    _SHARED_PREFETCH_BYTES,
    _shared_gu_tile,
    _shared_resident_geometry,
    moe_shared_prefetch_fits,
)

# Qwen3.8-Flash-Next at TP8: shared_dim 640 / 8.
comptime HIDDEN = 2560
comptime SHARED_DIM = 80


def _check[cores: Int]() raises:
    var g = _shared_resident_geometry[FFN_W_MXFP8, cores](HIDDEN, SHARED_DIM)
    assert_true(
        moe_shared_prefetch_fits[FFN_W_MXFP8, cores](HIDDEN, SHARED_DIM)
    )
    assert_true(g[5] <= _SHARED_GU_SLOTS_MAX)
    assert_true(NUM_COMPUTE_THREADS + g[5] <= _SHARED_HANDLE_WORDS)
    assert_true(
        g[5] * g[1] + NUM_COMPUTE_THREADS * g[2] <= 2 * _SHARED_PREFETCH_BYTES
    )
    var gu = List(length=g[4], fill=0)
    var row_tiles = ceildiv(HIDDEN, _TILE_ROWS)
    var down = List(length=row_tiles, fill=0)
    for core in range(cores):
        for j in range(g[5]):
            var u = _shared_gu_tile(core, cores, j)
            if u < g[4]:
                gu[u] += 1
        for t in range(NUM_COMPUTE_THREADS):
            var first = min((core + cores * t) * g[3], row_tiles)
            for r in range(first, min(first + g[3], row_tiles)):
                down[r] += 1
    for u in range(g[4]):
        assert_equal(gu[u], 1)
    for r in range(row_tiles):
        assert_equal(down[r], 1)


def main() raises:
    _check[4]()
    _check[16]()
