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
"""Dragonfly device-profiling marker ops for MAX graphs.

`profile_start` and `profile_stop` are tiny custom ops that toggle the
device JIT profiler on the `DeviceContext` they run on. They exist so a
Python caller can bracket the device work of a separately-compiled graph
(e.g. a GPT-2 forward) with profiling, without holding a raw
`DeviceContext` itself.

Because every graph compiled in a process shares one `InferenceSession`
(and therefore one `DeviceContext` per device), starting the profiler in
a `profile_start` graph keeps it active across subsequent graph
executions until a `profile_stop` graph stops it and writes the data
file. This mirrors the standalone Mojo example
(`examples/models/qualcomm_gpt2_fused/main.mojo`), which brackets prefill
and decode with the same start/stop calls.

Each op is a pure side effect plus an identity passthrough of a small
dummy tensor; the passthrough only gives the single-op graph a defined
output (the value is ignored by the caller).
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from ._device import DRAGONFLY

from max.gpu.host import DeviceContext

from qaic_max.host._qaic_profiling import (
    qaic_start_profiling,
    qaic_stop_profiling,
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
)


@extensibility.register("profile_start", DRAGONFLY)
struct ProfileStart:
    """Starts device JIT profiling on the op's `DeviceContext`.

    The `prefix` and `profile_dir` compile-time parameters are supplied
    from Python via ``ops.custom(..., parameters={...})`` and become the
    output file name prefix and directory.
    """

    @staticmethod
    def execute[
        prefix: StaticString,
        profile_dir: StaticString,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 1
        comptime assert type_of(input).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "profile_start: unsupported target ",
                ctx.target.device_kind_label(),
            )

        # Pure host-side side effect: no device command buffer is enqueued
        # here, so the MAX executor has nothing to wait on for this marker
        # (a profiled+waited marker buffer is the suspected hang trigger).
        # The output buffer is left as-is; the caller ignores its value.
        _ = input
        _ = output
        qaic_start_profiling(
            ctx,
            profiling_level=1,
            profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            file_name_prefix=String(prefix),
            profiling_dir=String(profile_dir),
        )


@extensibility.register("profile_stop", DRAGONFLY)
struct ProfileStop:
    """Stops device JIT profiling and writes the collected data file."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 1
        comptime assert type_of(input).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "profile_stop: unsupported target ",
                ctx.target.device_kind_label(),
            )

        # Pure host-side side effect (see ProfileStart): no device work.
        _ = input
        _ = output
        qaic_stop_profiling(ctx)
