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
"""Tests that the OpenCL MAX plugin, which keeps the default dump hooks, dumps
its kernels as SPIR-V assembly and optimized LLVM IR. No device is needed."""

from std.os import getenv
from std.pathlib import Path
from std.sys.info import _accelerator_arch
from std.testing import TestSuite, assert_equal, assert_true

from std._gpu.host.info import TargetAccelerator
from max._plugin import MaxPluginForTarget
from max._plugin._overlay import TARGETS
from max.gpu import global_idx

# The target `--config=opencl-<dev>` selects, resolved the way `DeviceContext`
# resolves its default device.
comptime _TARGET = TargetAccelerator.FromArch[
    _accelerator_arch(), TARGETS
].target


def _assert_contains(path: Path, marker: StaticString) raises:
    var text = path.read_text()
    assert_true(marker in text, String(t"no `{marker}` in {path}:\n{text}"))


def test_opencl_dumps_spirv_and_llvm() raises:
    # Nested, since test discovery compiles module-level functions for the
    # host.
    def kernel(x: Pointer[Int32, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(global_idx.x)[] = 861

    comptime Hooks = MaxPluginForTarget[_TARGET]
    assert_equal(Hooks.dump_form_names, "asm,llvm")
    var stem = Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / "opencl"
    comptime for form in ["asm", "llvm"]:
        Hooks.dump_form[
            kernel,
            form=form,
            target=_TARGET,
            compile_options=_TARGET.default_compile_options(),
            link_options="",
        ](stem)
    _assert_contains(Path(String(stem, ".s")), "OpEntryPoint Kernel")
    _assert_contains(Path(String(stem, ".ll")), "define ")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
