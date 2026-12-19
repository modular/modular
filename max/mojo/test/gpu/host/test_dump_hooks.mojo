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
"""Tests the forms each plugin lists and writes. The forms are passed
directly and the targets are named, so no define and no GPU are needed."""

from std.os import getenv, listdir, makedirs
from std.pathlib import Path
from std.testing import TestSuite, assert_equal, assert_true

from max._plugin._trait import DefaultMaxPluginHooks
from max.gpu import thread_idx
from max.gpu.host.info import get_gpu_target

comptime _AMD = get_gpu_target["gfx942"]()
comptime _Default = DefaultMaxPluginHooks


def _out_dir(name: StringSpan) raises -> Path:
    """Returns the directory for one test's dumps."""
    var dir = Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / name
    makedirs(dir, exist_ok=True)
    return dir


def _assert_files(dir: Path, expected: List[String]) raises:
    var names = listdir(dir)
    sort(names)
    assert_equal(names, expected)


def _assert_contains(path: Path, marker: StaticString) raises:
    var text = path.read_text()
    assert_true(marker in text, String(t"no `{marker}` in {path}:\n{text}"))


# Kernels are nested, since test discovery compiles module-level functions for
# the host.


def test_each_plugin_lists_its_forms() raises:
    assert_equal(_Default.dump_form_names, "asm,llvm")


def test_the_default_dump_writes_what_the_compiler_emits() raises:
    def kernel(x: Pointer[Int, MutUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    var dir = _out_dir("default")
    comptime for form in ["asm", "llvm"]:
        _Default.dump_form[
            kernel,
            form=form,
            target=_AMD,
            compile_options=_AMD.default_compile_options(),
            link_options="",
        ](dir / "amd")
    _assert_files(dir, ["amd.ll", "amd.s"])
    _assert_contains(dir / "amd.s", ".amdgcn_target")
    _assert_contains(dir / "amd.ll", "define ")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
