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
# Built with `-D DUMP_ACCEL=TRUE -D DUMP_ACCEL_FORMS=asm,llvm
# -D DUMP_ACCEL_PATH=./pathless_%`.
"""Tests that `dump_kernel` writes the forms the defines select, to its path
or to `DUMP_ACCEL_PATH`, and that `%` names each kernel's files. The targets
are named, so no GPU is needed."""

from std.os import getenv, listdir, makedirs
from std.pathlib import Path
from std.reflection import get_function_name
from std.sys import get_defined_string
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
)

from max.gpu import thread_idx
from max.gpu.host import dump_kernel
from max.gpu.host._dump import _dump_launch, _dump_tag, _symbol_name
from max.gpu.host._launch_args import _IdentityWrapper
from max.gpu.host.info import get_gpu_target

comptime _AMD = get_gpu_target["gfx942"]()


def _check_defines():
    comptime assert get_defined_string["DUMP_ACCEL", ""]() == "TRUE"
    comptime assert get_defined_string["DUMP_ACCEL_FORMS", ""]() == "asm,llvm"
    comptime assert (
        get_defined_string["DUMP_ACCEL_PATH", ""]() == "./pathless_%"
    ), "build this test with the defines in its BUILD rule"


def _stem(name: StringSpan) -> Path:
    return Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / name


def _assert_contains(path: StringSpan, marker: StaticString) raises:
    var text = Path(path).read_text()
    assert_true(marker in text, String(t"no `{marker}` in {path}:\n{text}"))


# Kernels are nested, since test discovery compiles module-level functions for
# the host.


@fieldwise_init
struct _CallableKernel(TrivialRegisterPassable):
    var x: Pointer[Int, MutUnsafeUntrackedOrigin]

    def __call__(self):
        self.x.unsafe_offset(0)[] = thread_idx.x


struct _NamedKernels[desc: StaticString]:
    @__name(t"{Self.desc}_r1.gs.False")
    @staticmethod
    def __call__(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    @__name(t"gemm_{Self.desc}")
    @staticmethod
    def run(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x + 1


def test_dumps_the_selected_forms_to_its_path() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    _check_defines()
    var stem = String(_stem("amd"))
    dump_kernel[kernel, target=_AMD](stem)
    _assert_contains(stem + ".s", ".amdgcn_target")
    _assert_contains(stem + ".ll", "define ")


def test_percent_names_each_kernel() raises:
    def first(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    def second(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x + 1

    # The kernel of a callable struct is `__call__`, so the struct names it.
    comptime callable = _CallableKernel.__call__
    dump_kernel[first, target=_AMD](_stem("named_%"))
    dump_kernel[second, target=_AMD](_stem("named_%"))
    dump_kernel[callable, target=_AMD](_stem("named_%"))
    var first_tag = _dump_tag[first, target=_AMD]()
    var second_tag = _dump_tag[second, target=_AMD]()
    var callable_tag = _dump_tag[callable, target=_AMD]()
    assert_true(first_tag.startswith("first."), first_tag)
    assert_true(second_tag.startswith("second."), second_tag)
    assert_true(callable_tag.startswith("_CallableKernel."), callable_tag)
    var first_file = String(_stem(String("named_", first_tag, ".ll")))
    assert_true(
        "first" in Path(first_file).read_text(),
        "the first kernel's file holds another kernel",
    )
    _assert_contains(
        String(_stem(String("named_", second_tag, ".ll"))), "define "
    )
    _assert_contains(
        String(_stem(String("named_", callable_tag, ".ll"))), "define "
    )


def test_percent_names_a_kernel_by_its_symbol() raises:
    # A graph's fused kernels put the fusion in their `@__name`.
    comptime fused = _NamedKernels[
        "Epilogue(mo.range, View(mo.x), operandIndices=[0])"
    ].__call__
    comptime gemm = _NamedKernels["128x16"].run
    var fused_tag = _dump_tag[fused, target=_AMD]()
    var gemm_tag = _dump_tag[gemm, target=_AMD]()
    assert_true(
        fused_tag.startswith(
            "Epilogue_mo_range_View_mo_x_operandIndices_0__r1_gs_False_"
        ),
        fused_tag,
    )
    assert_true(gemm_tag.startswith("gemm_128x16_"), gemm_tag)
    dump_kernel[fused, target=_AMD](_stem("symbol_%"))
    _assert_contains(
        String(_stem(String("symbol_", fused_tag, ".ll"))), "define "
    )


def test_a_long_name_keeps_its_hash() raises:
    var name = String()
    for _ in range(300):
        name += "x"
    name += "_0123abcd"
    var short = _symbol_name(name)
    assert_equal(short.byte_length(), 200)
    assert_true(short.endswith("x_0123abcd"), short)


def test_percent_tells_apart_compile_options() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    # The module's name is the same for every set of options.
    comptime options: StaticString = "amdgpu-igrouplp-exact-solver=true"
    dump_kernel[kernel, target=_AMD](_stem("options_%"))
    dump_kernel[kernel, target=_AMD, compile_options=options](
        _stem("options_%")
    )
    var default_tag = _dump_tag[kernel, target=_AMD]()
    var options_tag = _dump_tag[kernel, target=_AMD, compile_options=options]()
    assert_not_equal(default_tag, options_tag)
    _assert_contains(
        String(_stem(String("options_", default_tag, ".ll"))), "define "
    )
    _assert_contains(
        String(_stem(String("options_", options_tag, ".ll"))), "define "
    )


def test_no_path_writes_to_the_define_path() raises:
    def pathless(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    dump_kernel[pathless, target=_AMD]()
    _assert_contains(
        String("./pathless_", _dump_tag[pathless, target=_AMD](), ".s"),
        ".amdgcn_target",
    )


def test_a_failed_form_does_not_stop_the_others() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    var stem = String(_stem("failing"))
    # A directory where the `asm` file goes makes that form fail.
    makedirs(stem + ".s")
    var error = String()
    try:
        dump_kernel[kernel, target=_AMD](stem)
    except e:
        error = String(e)
    _assert_contains(stem + ".ll", "define ")
    assert_true("asm: " in error, String(t"no error for asm: '{error}'"))
    assert_false("llvm: " in error, String(t"llvm failed too: '{error}'"))


def test_a_form_the_target_lacks_is_skipped() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    # Apple GPUs have no assembly.
    var stem = String(_stem("apple"))
    dump_kernel[kernel, target=get_gpu_target["apple-m4"]()](stem)
    _assert_contains(stem + ".ll", "define ")
    assert_false(Path(stem + ".s").exists())


def test_a_launch_dumps_nothing_under_true() raises:
    def launched(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    # Only `ALL` dumps launched kernels, even with `DUMP_ACCEL_PATH` set.
    _dump_launch[
        launched,
        _IdentityWrapper,
        target=_AMD,
        compile_options=_AMD.default_compile_options(),
        link_options="",
    ]()
    for name in listdir("."):
        assert_false(
            name.startswith("pathless_launched"), String(t"dumped {name}")
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
