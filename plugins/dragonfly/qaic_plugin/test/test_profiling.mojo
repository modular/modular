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
"""Tests QAIC profiling APIs without executing a kernel on hardware."""

from qaic_max.profiling import Profile
from qaic_max.target import compile_info_npu
from std.testing import TestSuite, assert_equal, assert_true


def _profile_kernel[enabled: Bool](output: Pointer[UInt64, MutAnyOrigin]):
    var profile = Profile[enabled]()
    profile.start["profiling region"](0)
    var started = profile.start_cycle()
    output[] = profile.end_cycle(started)
    profile.end["profiling region"](0)
    profile.start["literal"](0)
    profile.end["literal"](0)


def test_disabled_profile() raises:
    var cycles: UInt64 = 1
    _profile_kernel[False](Pointer(to=cycles).as_unsafe_any_origin())
    assert_equal(cycles, 0)
    assert_equal(Profile[False]().end_cycle(123), 0)


def test_qaic_profile_codegen() raises:
    var enabled_ir = String(
        compile_info_npu[_profile_kernel[True], emission_kind="llvm"]().asm
    )
    var disabled_ir = String(
        compile_info_npu[_profile_kernel[False], emission_kind="llvm"]().asm
    )
    for symbol in [
        "qshimProfilingEntryStart",
        "qshimProfilingEntryEnd",
        "llvm.readcyclecounter",
    ]:
        assert_true(symbol in enabled_ir)
        assert_true(symbol not in disabled_ir)


def _scoped_kernel[enabled: Bool](output: Pointer[UInt64, MutAnyOrigin]):
    var profile = Profile[enabled]()
    with profile.scope["outer"]():
        if output[] == 0:
            output[] = 1
            return
        with profile.scope["inner"]():
            output[] = 2


def test_disabled_scope() raises:
    for initial in range(3):
        var value = UInt64(initial)
        _scoped_kernel[False](Pointer(to=value).as_unsafe_any_origin())
        assert_equal(value, UInt64(1 if initial == 0 else 2))


def test_qaic_scope_codegen() raises:
    var enabled_ir = String(
        compile_info_npu[_scoped_kernel[True], emission_kind="llvm"]().asm
    )
    var disabled_ir = String(
        compile_info_npu[_scoped_kernel[False], emission_kind="llvm"]().asm
    )
    for symbol in ["qshimProfilingEntryStart", "qshimProfilingEntryEnd"]:
        assert_true(symbol in enabled_ir)
        assert_true(symbol not in disabled_ir)
    assert_true("llvm.readcyclecounter" not in enabled_ir)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
