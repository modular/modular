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
from max.gpu.host import Dim, ExecutionConfig, GridBlockExecutionConfig
from max._driver.max_license.hal.execution_config import (
    CoresExecutionConfig,
    ParticularCoresExecutionConfig,
    ThreadsPerCoreExecutionConfig,
    ThreadCountExecutionConfig,
    ThreadMaskExecutionConfig,
)

from max._driver.max_license.hal.status import (
    HALError,
)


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
    Defaultable,
    ExecutionConfig,
    GridBlockExecutionConfig,
    Movable,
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

    # TODO(HWABS-611): Remove this constructor. The default
    # `_normalize_config()` needs an empty config of the plugin's type to fill
    # in. Find a way to build that config without a default constructor.
    @doc_hidden
    def __init__(out self):
        """Creates a configuration that enables no threads."""
        self = Self(num_threads=0)

    def __init__[
        bit_mask_size: Int, //
    ](out self, var thread_mask: BitSet[bit_mask_size],):
        """The 'all members' constructor with reasonable defaults set.

        The thread mask is resized to `MAX_THREAD_COUNT`, dropping any bits set
        at or above `MAX_THREAD_COUNT`.

        Parameters:
            bit_mask_size: The size of the source thread mask.

        Args:
            thread_mask: The mask of threads to enable for the kernel launch.
        """
        self.thread_mask = BitSet[Self.MAX_THREAD_COUNT](
            resized_from=thread_mask
        )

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

    def normalize_to[
        U: Defaultable & Deinitable & Movable
    ](self) raises HALError -> U:
        """Makes a `U` with this thread mask, which `U` must have.

        Threads beyond `U`'s thread count are dropped.

        Parameters:
            U: The type of the destination configuration.

        Returns:
            The destination configuration, filled in.

        Raises:
            If `U` refuses the mask.
        """
        comptime assert conforms_to(
            U, ThreadMaskExecutionConfig
        ), "the destination of `normalize_to` must take a thread mask"
        var canonical = U()
        canonical.set_thread_mask(self.thread_mask.copy())
        return canonical^

    def get_grid_dim(self) -> Dim:
        """Gets the grid dimensions, which count the enabled cores.

        Portable launch code asks for a grid and a block. On this device the
        grid's x dimension is the number of cores to run.

        Returns:
            A grid whose x dimension is the number of enabled cores.
        """
        return Dim(self.get_num_cores())

    def set_grid_dim(mut self, var grid_dim: Dim) raises HALError:
        """Enables every thread of the first `grid_dim.x()` cores.

        Only the x dimension counts. Call `set_block_dim()` next to choose the
        threads each core runs.

        Args:
            grid_dim: A grid whose x dimension is the number of cores to run.
        """
        self.set_num_cores(grid_dim.x())

    def get_block_dim(self) -> Dim:
        """Gets the block dimensions: the threads that core 0 runs.

        Unlike a block on other devices, the x dimension is a mask with one bit
        per thread, not a thread count. The value is exact when every enabled
        core runs the same threads.

        Returns:
            A block whose x dimension is the thread mask of core 0.
        """
        return Dim(Int(self.get_core_thread_mask(0)))

    def set_block_dim(mut self, var block_dim: Dim) raises HALError:
        """Makes every enabled core run the threads in `block_dim.x()`.

        The x dimension is a mask with one bit per thread, not a thread count.
        Set the grid first: the mask applies to the cores that are enabled when
        this runs.

        Args:
            block_dim: A block whose x dimension is the thread mask of each core.
        """
        self = Self(
            num_cores=self.get_num_cores(),
            core_thread_mask=UInt32(block_dim.x()),
        )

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
