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
"""Compile-time optional trace markers and cycle timing for QAIC kernels."""

from std.sys import get_defined_bool
from std.sys.intrinsics import llvm_intrinsic

from qaic_max.qshim import (
    qshim_profiling_entry_end,
    qshim_profiling_entry_start,
)
from qaic_max.target import is_qaic, npu_thread_idx


@fieldwise_init
struct Profile[
    enabled: Bool = get_defined_bool["QAIC_KERNEL_PROFILING", False](),
](TrivialRegisterPassable):
    """Instruments QAIC device code with qshim events and cycle measurements.

    Parameters:
        enabled: Whether to emit profiling operations. Defaults to the
            `QAIC_KERNEL_PROFILING` compiler define, or `False` if undefined.

    Example:
        ```mojo
        from qaic_max.profiling import Profile

        # Inside a QAIC kernel.
        var profile = Profile()
        profile.start["matmul"](thread_id)
        var started = profile.start_cycle()
        # ... perform the work being measured ...
        var elapsed_cycles = profile.end_cycle(started)
        profile.end["matmul"](thread_id)
        ```

    Note:
        Trace collection must also be enabled through the host profiling API
        to capture qshim events. Each qshim marker writes a timestamp, which
        is too costly for fine-grained regions; use cycle measurements
        there. Counter reads
        do not synchronize threads or wait for asynchronous DMA completion.
    """

    @inline(.always)
    def start[event_name: StringLiteral](self, thread_id: UInt32):
        """Starts a named qshim trace event when profiling is enabled.

        Parameters:
            event_name: The compile-time event name.

        Args:
            thread_id: The calling thread's ID.
        """
        comptime if Self.enabled:
            comptime assert is_qaic(), "Profiling requires a QAIC target"
            qshim_profiling_entry_start(
                thread_id,
                event_name.as_c_string_span().ptr().unsafe_bitcast[UInt8](),
            )

    @inline(.always)
    def end[event_name: StringLiteral](self, thread_id: UInt32):
        """Ends a named qshim trace event when profiling is enabled.

        Parameters:
            event_name: The compile-time event name passed to `start`.

        Args:
            thread_id: The same thread ID passed to `start`.
        """
        comptime if Self.enabled:
            comptime assert is_qaic(), "Profiling requires a QAIC target"
            qshim_profiling_entry_end(
                thread_id,
                event_name.as_c_string_span().ptr().unsafe_bitcast[UInt8](),
            )

    @inline(.always)
    def start_cycle(self) -> UInt64:
        """Reads the Hexagon cycle counter to begin a measurement.

        Returns:
            The `llvm.readcyclecounter` timestamp, or zero when disabled.
            Retain this value and pass it to `end_cycle` on the same core.
        """
        comptime if Self.enabled:
            comptime assert is_qaic(), "Profiling requires a QAIC target"
            return llvm_intrinsic[
                "llvm.readcyclecounter",
                UInt64,
                has_side_effect=True,
            ]()
        else:
            return 0

    @inline(.always)
    def end_cycle(self, started: UInt64) -> UInt64:
        """Reads the cycle counter and returns the elapsed cycle count.

        Args:
            started: A timestamp from `start_cycle` on the same core.

        Returns:
            The unsigned 64-bit difference from `started`, including counter
            read overhead, or zero when disabled. Subtraction wraps modulo
            2**64. Cycle counts from different cores must not be subtracted.
        """
        comptime if Self.enabled:
            return self.start_cycle() - started
        else:
            return 0

    @inline(.always)
    def scope[
        event_name: StringLiteral
    ](self) -> ProfileScope[Self.enabled, event_name]:
        """Creates a context manager for a named trace region.

        Parameters:
            event_name: The compile-time event name.

        Returns:
            A scope that records matching start/end markers when enabled.

        Example:
            ```mojo
            with profile.scope["compute"]():
                # ... work being traced ...
                pass
            ```
        """
        return ProfileScope[Self.enabled, event_name]()


struct ProfileScope[enabled: Bool, event_name: StringLiteral]:
    @inline(.always)
    def __init__(out self):
        """Prepares a region without starting it until scope entry."""
        comptime if Self.enabled:
            comptime assert is_qaic(), "Profiling requires a QAIC target"

    @inline(.always)
    def __enter__(mut self):
        """Emits the start marker when profiling is enabled."""
        comptime if Self.enabled:
            qshim_profiling_entry_start(
                UInt32(npu_thread_idx()),
                Self.event_name.as_c_string_span()
                .ptr()
                .unsafe_bitcast[UInt8](),
            )

    @inline(.always)
    def __exit__(mut self):
        """Emits the matching end marker when profiling is enabled."""
        comptime if Self.enabled:
            qshim_profiling_entry_end(
                UInt32(npu_thread_idx()),
                Self.event_name.as_c_string_span()
                .ptr()
                .unsafe_bitcast[UInt8](),
            )
