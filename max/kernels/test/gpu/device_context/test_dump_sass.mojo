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

import std.subprocess
import std.tempfile
from std.os import setenv, unsetenv
from std.pathlib import Path
from std.sys._assembly import inlined_assembly
from std.testing import assert_raises, assert_true

from max.gpu.host import dump_kernel
from max.gpu.host.info import default_accelerator, get_gpu_target

comptime ptxas_path = Path("/usr/local/cuda/bin/ptxas")
comptime nvdisasm_path = Path("/usr/local/cuda/bin/nvdisasm")
comptime ptxas_env = "MODULAR_PTXAS_PATH"
comptime nvdisasm_env = "MODULAR_NVDISASM_PATH"
# A target the test is not built for, so `ptxas` running for the host's GPU
# fails the check on every runner.
comptime other_arch: StaticString = (
    "sm_90a" if default_accelerator()._eq_triple_and_arch[
        get_gpu_target["sm_80"]()
    ]() else "sm_80"
)


def dump_sass() raises:
    def kernel_inlined_assembly():
        inlined_assembly["nanosleep.u32 $0;", NoneType, constraints="r"](
            UInt32(100)
        )

    dump_kernel[kernel_inlined_assembly]()


def test__dump_sass_writes_the_reports() raises:
    _ = unsetenv(ptxas_env)
    _ = unsetenv(nvdisasm_env)

    def kernel():
        inlined_assembly["nanosleep.u32 $0;", NoneType, constraints="r"](
            UInt32(100)
        )

    with std.tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        var stem = Path(tmpdir) / "kernel"
        dump_kernel[kernel](stem)
        var sass = (Path(tmpdir) / "kernel.sass").read_text()
        var ptxas_info = (Path(tmpdir) / "kernel.ptxas").read_text()
        assert_true("NANOSLEEP" in sass, String(t"SASS dump: {sass}"))
        assert_true(
            "Used" in ptxas_info and "registers" in ptxas_info,
            String(t"ptxas -v dump: {ptxas_info}"),
        )


def check_missing_tool(env_var: String) raises:
    _ = setenv(env_var, "/nonexistent/tool")
    try:
        with assert_raises(contains=env_var):
            dump_sass()
    finally:
        _ = unsetenv(env_var)


def test__dump_sass_ptxas_path_missing() raises:
    check_missing_tool(ptxas_env)


def test__dump_sass_nvdisasm_path_missing() raises:
    check_missing_tool(nvdisasm_env)


def check_failing_tool(env_var: String, tool: String) raises:
    with std.tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        var wrapper = Path(tmpdir) / tool
        wrapper.write_text(
            String(t"#!/bin/sh\necho {tool}-wrapper-error >&2\nexit 3\n")
        )
        _ = std.subprocess.run(String(t"chmod +x {wrapper}"))
        _ = setenv(env_var, String(wrapper))
        var failure = String()
        try:
            dump_sass()
        except e:
            failure = String(e)
        finally:
            _ = unsetenv(env_var)
        assert_true(
            String(t"{tool} failed with exit status 3") in failure
            and String(t"{tool}-wrapper-error") in failure,
            String(t"dump error: {failure}"),
        )


def test__dump_sass_ptxas_failure_raises() raises:
    check_failing_tool(ptxas_env, "ptxas")


def test__dump_sass_nvdisasm_failure_raises() raises:
    check_failing_tool(nvdisasm_env, "nvdisasm")


def test__dump_sass_compiles_for_the_named_target() raises:
    # `ptxas` must take its architecture from `target`, not from the GPU the
    # test is built for.
    def kernel():
        inlined_assembly["nanosleep.u32 $0;", NoneType, constraints="r"](
            UInt32(100)
        )

    with std.tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        var args = Path(tmpdir) / "args"
        var wrapper = Path(tmpdir) / "ptxas"
        wrapper.write_text(
            String(
                t"#!/bin/sh\necho \"$@\" > {args}\nexec {ptxas_path} \"$@\"\n"
            )
        )
        _ = std.subprocess.run(String(t"chmod +x {wrapper}"))
        _ = setenv(ptxas_env, String(wrapper))
        try:
            dump_kernel[kernel, target=get_gpu_target[other_arch]()]()
        finally:
            _ = unsetenv(ptxas_env)
        var used = args.read_text()
        assert_true(
            String(t"--gpu-name {other_arch} ") in used,
            String(t"ptxas ran with: {used}"),
        )


def main() raises:
    if ptxas_path.exists() and nvdisasm_path.exists():
        test__dump_sass_writes_the_reports()
        test__dump_sass_ptxas_failure_raises()
        test__dump_sass_nvdisasm_failure_raises()
        test__dump_sass_ptxas_path_missing()
        test__dump_sass_nvdisasm_path_missing()
        test__dump_sass_compiles_for_the_named_target()
