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

from std.collections import BitSet
from max.gpu.host import (
    ExecutionConfig,
    NearComputeGeneralPurposeScratchpadExecutionConfig,
)
from max._driver.max_license.hal.execution_config import (
    CoresExecutionConfig,
    ParticularCoresExecutionConfig,
    ThreadsPerCoreExecutionConfig,
    ThreadCountExecutionConfig,
    ThreadMaskExecutionConfig,
    OptionalMatrixUnitExecutionConfig,
)

from max._driver.max_license.hal.status import (
    STATUS_ARGUMENT_OUT_OF_RANGE,
    HALError,
)
from . import OptionalVectorUnitExecutionConfig


comptime AI100ExecutionConfiguration = DragonflyExecutionConfiguration[
    max_core_count=16, max_threads_per_core=5
]
"""The execution configuration of a dragonfly v68 device: 16 NSP cores of four
HVX threads and one HMX/DMA thread. An AI100 Ultra card holds four devices,
each with its own 16 cores."""

comptime AI200ExecutionConfiguration = DragonflyExecutionConfiguration[
    max_core_count=4, max_threads_per_core=10
]
"""The execution configuration of a dragonfly v81 device."""


struct DragonflyExecutionConfiguration[
    max_core_count: Int, max_threads_per_core: Int
](
    Copyable,
    CoresExecutionConfig,
    ExecutionConfig,
    Movable,
    NearComputeGeneralPurposeScratchpadExecutionConfig,
    OptionalMatrixUnitExecutionConfig,
    OptionalVectorUnitExecutionConfig,
    ParticularCoresExecutionConfig,
    ThreadCountExecutionConfig,
    ThreadMaskExecutionConfig,
    ThreadsPerCoreExecutionConfig,
):
    """Describes the execution configuration of a kernel launch on a dragonfly
    device with `max_core_count` cores of `max_threads_per_core` threads.

    The launch is tracked at thread granularity: a single `thread_mask` records
    exactly which hardware threads are enabled, giving finer-grained control
    than a per-core mask. Cores are contiguous groups of `MAX_THREADS_PER_CORE`
    threads, so the core-level views (`get_core_mask`, `get_num_cores`) are
    derived from the thread mask: a core counts as enabled when any of its
    threads are enabled.
    """

    comptime MAX_CORE_COUNT: Int = Self.max_core_count
    """The number of NSP cores on one device."""

    comptime MAX_THREADS_PER_CORE: Int = Self.max_threads_per_core
    """The number of hardware threads per NSP core."""

    comptime MAX_THREAD_COUNT: Int = (
        Self.MAX_CORE_COUNT * Self.MAX_THREADS_PER_CORE
    )
    """The total number of hardware threads across all cores."""

    var thread_mask: BitSet[Self.MAX_THREAD_COUNT]
    var scratchpad_usage: Int
    var enable_vector_unit: Bool
    var enable_matrix_unit: Bool

    def __init__[
        bit_mask_size: Int, //
    ](
        out self,
        var thread_mask: BitSet[bit_mask_size],
        *,
        var scratchpad_usage: Int = 0,
        var enable_vector_unit: Bool = True,
        var enable_matrix_unit: Bool = True,
    ):
        """The 'all members' constructor with reasonable defaults set.

        The thread mask is resized to `MAX_THREAD_COUNT`, dropping any bits set
        at or above `MAX_THREAD_COUNT`.

        Parameters:
            bit_mask_size: The size of the source thread mask.

        Args:
            thread_mask: The mask of threads to enable for the kernel launch.
            scratchpad_usage: The near-compute scratchpad usage in bytes.
            enable_vector_unit: Whether to use the vector units.
            enable_matrix_unit: Whether to use the matrix units.
        """
        self.thread_mask = BitSet[Self.MAX_THREAD_COUNT](
            resized_from=thread_mask
        )
        self.scratchpad_usage = scratchpad_usage
        self.enable_vector_unit = enable_vector_unit
        self.enable_matrix_unit = enable_matrix_unit

    def __init__(out self, *, thread_mask: BitSet[Self.MAX_THREAD_COUNT]):
        """Initializes the execution config with the given thread mask.

        Args:
            thread_mask: The mask of threads to enable for the kernel launch.
        """
        self = Self(thread_mask.copy())

    def __init__(out self, *, num_threads: Int):
        """Initializes the execution config with the given number of threads.

        Enables the first `num_threads` threads.

        Args:
            num_threads: The number of threads to use for the kernel launch.
        """
        debug_assert(
            num_threads <= Self.MAX_THREAD_COUNT,
            "num_threads exceeds MAX_THREAD_COUNT",
        )

        var thread_mask = BitSet[Self.MAX_THREAD_COUNT]()
        for i in range(num_threads):
            thread_mask.set(i)
        self = Self(thread_mask^)

    def __init__(out self, *, num_cores: Int):
        """Initializes the execution config with the given number of cores.

        Enables every thread of the first `num_cores` cores.

        `num_cores` is clamped to `MAX_CORE_COUNT`.

        Args:
            num_cores: The number of cores to use for the kernel launch.
        """
        var real_num_cores = min(num_cores, Self.MAX_CORE_COUNT)
        self = Self(
            num_cores=real_num_cores,
            num_threads_per_core=Self.MAX_THREADS_PER_CORE,
        )

    def __init__(out self, *, num_cores: Int, num_threads_per_core: Int):
        """Initializes the execution config with the given threads per core.

        Enables the first `num_threads_per_core` threads of each of the first
        `num_cores` cores. `num_threads_per_core` is clamped to
        `MAX_THREADS_PER_CORE`.

        `num_cores` is clamped to `MAX_CORE_COUNT`.

        Args:
            num_cores: The number of cores to use for the kernel launch.
            num_threads_per_core: The number of threads per core to use for the
                kernel launch.
        """
        var real_num_cores = min(num_cores, Self.MAX_CORE_COUNT)
        var threads_per_core = min(
            num_threads_per_core, Self.MAX_THREADS_PER_CORE
        )
        var thread_mask = BitSet[Self.MAX_THREAD_COUNT]()
        for core in range(real_num_cores):
            var base = core * Self.MAX_THREADS_PER_CORE
            for thread in range(threads_per_core):
                thread_mask.set(base + thread)
        self = Self(thread_mask^)

    def __init__(
        out self, *, num_cores: Int, core_thread_mask: UInt32
    ) raises HALError:
        """Initializes the execution config with the given threads on each of
        the first `num_cores` cores.

        Args:
            num_cores: The number of cores to use for the kernel launch.
            core_thread_mask: The threads to enable on each core, one bit per
                thread with bit `i` for thread `i`, as `get_core_thread_mask()`
                returns it.

        Raises:
            Nothing yet; see the `FIXME` below.
        """
        # FIXME: Add these checks later. They aren't enforced yet because the
        # limits differ between targets.
        #
        # if num_cores < 0 or num_cores > Self.MAX_CORE_COUNT:
        #     raise HALError(
        #         STATUS_ARGUMENT_OUT_OF_RANGE,
        #         message="num_cores exceeds MAX_CORE_COUNT",
        #     )
        # if core_thread_mask >> UInt32(Self.MAX_THREADS_PER_CORE) != 0:
        #     raise HALError(
        #         STATUS_ARGUMENT_OUT_OF_RANGE,
        #         message="core_thread_mask exceeds MAX_THREADS_PER_CORE",
        #     )

        var thread_mask = BitSet[Self.MAX_THREAD_COUNT]()
        for core in range(num_cores):
            var base = core * Self.MAX_THREADS_PER_CORE
            for thread in range(Self.MAX_THREADS_PER_CORE):
                if (core_thread_mask >> UInt32(thread)) & 1 != 0:
                    thread_mask.set(base + thread)
        self = Self(thread_mask^)

    def __init__(out self, *, core_mask: BitSet[Self.MAX_CORE_COUNT]):
        """Initializes the execution config with the given core mask.

        Enables every thread of each core set in `core_mask`.

        Args:
            core_mask: The mask of cores to enable for the kernel launch.
        """
        var thread_mask = BitSet[Self.MAX_THREAD_COUNT]()
        for core in range(Self.MAX_CORE_COUNT):
            if core_mask.test(core):
                var base = core * Self.MAX_THREADS_PER_CORE
                for thread in range(Self.MAX_THREADS_PER_CORE):
                    thread_mask.set(base + thread)
        self = Self(thread_mask^)

    def get_near_compute_scratchpad_usage(self) -> Int:
        """Gets the near-compute scratchpad usage configuration.

        Returns:
            The amount of scratchpad used in bytes.
        """
        return self.scratchpad_usage

    def set_near_compute_scratchpad_usage(mut self, var usage: Int):
        """Sets the near-compute scratchpad usage configuration.

        Args:
            usage: The amount of scratchpad to use in bytes.
        """
        self.scratchpad_usage = usage

    def get_num_threads(self) -> Int:
        """Gets the number of threads to use for the kernel launch.

        Returns:
            The number of enabled threads.
        """
        return len(self.thread_mask)

    def set_num_threads(mut self, var num_threads: Int):
        """Sets the number of threads to use for the kernel launch.

        Enables the first `num_threads` threads and disables the rest.

        Args:
            num_threads: The number of threads to use.
        """
        self.thread_mask.clear_all()
        for i in range(num_threads):
            self.thread_mask.set(i)

    def set_num_threads_per_core(mut self, var num_threads_per_core: Int):
        """Sets the number of threads per core to use for the kernel launch.

        For every core that currently has at least one enabled thread, enables
        exactly its first `num_threads_per_core` threads (clamped to
        `MAX_THREADS_PER_CORE`) and disables the rest.

        Args:
            num_threads_per_core: The number of threads per core to use.
        """
        var active = self.get_core_mask()
        var threads_per_core = min(
            num_threads_per_core, Self.MAX_THREADS_PER_CORE
        )
        self.thread_mask.clear_all()
        for core in range(Self.MAX_CORE_COUNT):
            if active.test(core):
                var base = core * Self.MAX_THREADS_PER_CORE
                for thread in range(threads_per_core):
                    self.thread_mask.set(base + thread)

    def get_num_cores(self) -> Int:
        """Gets the number of cores to use for the kernel launch.

        A core counts as enabled when any of its threads are enabled.

        Returns:
            The number of enabled cores.
        """
        return len(self.get_core_mask())

    def set_num_cores(mut self, var num_cores: Int):
        """Sets the number of cores to use for the kernel launch.

        Enables every thread of the first `num_cores` cores and disables the
        rest.

        Args:
            num_cores: The number of cores to use.
        """
        self.thread_mask.clear_all()
        for i in range(num_cores * Self.MAX_THREADS_PER_CORE):
            self.thread_mask.set(i)

    def request_all_cores(mut self):
        """Requests all cores to be used for the kernel launch."""
        self.thread_mask.set_all()

    def get_core_mask(self) -> BitSet[Self.MAX_CORE_COUNT]:
        """Gets the core mask to use for the kernel launch.

        A core's bit is set when any of its threads are enabled.

        Returns:
            The core mask derived from the thread mask.
        """
        var core_mask = BitSet[Self.MAX_CORE_COUNT]()
        for core in range(Self.MAX_CORE_COUNT):
            var base = core * Self.MAX_THREADS_PER_CORE
            for thread in range(Self.MAX_THREADS_PER_CORE):
                if self.thread_mask.test(base + thread):
                    core_mask.set(core)
                    break
        return core_mask^

    def set_core_mask(mut self, var core_mask: BitSet[Self.MAX_CORE_COUNT]):
        """Sets the core mask to use for the kernel launch.

        Enables every thread of each core set in `core_mask` and disables the
        threads of every other core.

        Args:
            core_mask: The core mask to use.
        """
        self.thread_mask.clear_all()
        for core in range(Self.MAX_CORE_COUNT):
            if core_mask.test(core):
                var base = core * Self.MAX_THREADS_PER_CORE
                for thread in range(Self.MAX_THREADS_PER_CORE):
                    self.thread_mask.set(base + thread)

    def get_core_thread_mask(self, core: Int) -> UInt32:
        """Gets the threads enabled on one core.

        Args:
            core: The core, below `MAX_CORE_COUNT`.

        Returns:
            One bit per thread of `core`, bit `i` for its thread `i`.
        """
        debug_assert(
            0 <= core < Self.MAX_CORE_COUNT, "core exceeds MAX_CORE_COUNT"
        )
        var mask = UInt32(0)
        var base = core * Self.MAX_THREADS_PER_CORE
        for thread in range(Self.MAX_THREADS_PER_CORE):
            if self.thread_mask.test(base + thread):
                mask |= UInt32(1) << UInt32(thread)
        return mask

    def get_thread_mask(self) -> BitSet[Self.MAX_THREAD_COUNT]:
        """Gets the thread mask to use for the kernel launch.

        Returns:
            The thread mask to use.
        """
        return self.thread_mask.copy()

    def set_thread_mask(
        mut self, var thread_mask: BitSet[Self.MAX_THREAD_COUNT]
    ):
        """Sets the thread mask to use for the kernel launch.

        Args:
            thread_mask: The thread mask to use.
        """
        self.thread_mask = thread_mask^

    def request_all_threads(mut self):
        """Requests all threads to be used for the kernel launch."""
        self.thread_mask.set_all()

    def get_vector_unit_usage(self) -> Bool:
        """Gets the vector unit usage configuration.

        Returns:
            Whether to use vector units.
        """
        return self.enable_vector_unit

    def set_vector_unit_usage(mut self, var usage: Bool):
        """Sets the vector unit usage configuration.

        Args:
            usage: Whether to use vector units.
        """
        self.enable_vector_unit = usage

    def get_matrix_unit_usage(self) -> Bool:
        """Gets the matrix unit usage configuration.

        Returns:
            Whether to use matrix units.
        """
        return self.enable_matrix_unit

    def set_matrix_unit_usage(mut self, var usage: Bool):
        """Sets the matrix unit usage configuration.

        Args:
            usage: Whether to use matrix units.
        """
        self.enable_matrix_unit = usage
