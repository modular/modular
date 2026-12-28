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

from layout import TileTensor, row_major
from layout.atoms import (
    MODE_LANE,
    MODE_WARP,
    AddressEncoding,
    HasBarrier,
    HasCount,
    HasGroups,
    HasHandles,
    Synchronous,
    registers_map,
)
from layout.owned_tensor import OwnedGPUTensor
from layout.atoms.pointer import PointerLoad, PointerStore
from layout.atoms.tmem import TMemLoad, TMemStore
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def test_round_trip_through_registers() raises:
    var mem = OwnedGPUTensor[.float32, .generic](row_major[1, 4]())
    var regs = OwnedGPUTensor[.float32, .generic](row_major[1, 4]())
    var out = OwnedGPUTensor[.float32, .generic](row_major[1, 4]())
    for i in range(4):
        TileTensor(mem)[0, i] = Float32(i + 1)
        TileTensor(out)[0, i] = 0.0
    PointerLoad[.float32, 4]()(regs, TileTensor(mem))
    PointerStore[.float32, 4]()(out, TileTensor(regs))
    for i in range(4):
        assert_equal(TileTensor(out)[0, i][0], Float32(i + 1))


def test_maps() raises:
    comptime load = PointerLoad[.float32, 4]
    assert_true(load.mem_map.encoding == AddressEncoding.BYTES)
    # Value v is 4 v bytes past the thread's address; lanes are free but
    # keep clear of the 16 bytes one access covers.
    assert_equal(load.mem_map.extent(0), 4)
    assert_equal(load.mem_map.stride(0), 4)
    assert_equal(load.mem_map.extent(1), 1)
    assert_equal(load.mem_map.extent(MODE_LANE), 1)
    assert_equal(load.mem_map.extent(MODE_WARP), 1)
    assert_equal(load.mem_map.avoid, UInt64(15))
    comptime regs_match = load.reg_map == registers_map(4)
    assert_true(regs_match)
    comptime store_matches = PointerStore[.float32, 4].mem_map == load.mem_map
    assert_true(store_matches)


def test_shape() raises:
    comptime s = PointerLoad[.bfloat16, 8].shape
    assert_equal(s.length, 1)
    assert_equal(s[0], 8)


def test_async_engines() raises:
    # Pointer accesses are synchronous: their engine has no routes.
    comptime P = PointerLoad[.float32, 4].AsyncEngine
    assert_true(P.in_order)
    assert_true(P == Synchronous)
    assert_false(conforms_to(P, HasCount))
    assert_false(conforms_to(P, HasGroups))
    assert_false(conforms_to(P, HasBarrier))
    assert_false(conforms_to(P, HasHandles))
    assert_true(PointerStore[.float32, 4].AsyncEngine == Synchronous)
    # tcgen05 loads and stores have only a count route, whose wait covers
    # all of this thread's outstanding issues. As in Moka's `tcgen05ld` row:
    # issuer only, out of order, not partial.
    comptime L = TMemLoad[.float32, 16].AsyncEngine
    comptime S = TMemStore[.float32, 16].AsyncEngine
    assert_false(L == Synchronous)
    assert_false(S == Synchronous)
    assert_false(L.in_order)
    assert_false(L.partial)
    assert_false(S.in_order)
    assert_false(S.partial)
    assert_true(conforms_to(L, HasCount))
    assert_true(conforms_to(S, HasCount))
    assert_false(conforms_to(L, HasBarrier))
    assert_false(conforms_to(L, HasGroups))
    assert_false(conforms_to(L, HasHandles))
    assert_equal(L.Count.Wait.max_pending, 0)
    assert_equal(S.Count.Wait.max_pending, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
