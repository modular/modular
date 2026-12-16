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
"""Grid Dependent Control primitives for NVIDIA Hopper (SM90+) GPUs.

This module provides low-level primitives for managing grid dependencies on NVIDIA
Hopper architecture and newer GPUs. It enables efficient orchestration of multi-grid
workloads by allowing grids to launch dependent grids and synchronize with them.

The module includes functions that map directly to CUDA grid dependency control
instructions, providing fine-grained control over grid execution order:

- `launch_dependent_grids()`: Triggers execution of grids that depend on the
  current grid
- `wait_on_dependent_grids()`: Blocks until all dependent grids complete execution

These primitives are essential for implementing complex GPU execution pipelines where
multiple kernels need to execute in a specific order with minimal overhead. They
eliminate the need for host-side synchronization when orchestrating dependent GPU work.
"""
from max.gpu.host import (
    Dim,
    GridBlockLaunchConfig,
    LaunchAttribute,
    LaunchAttributeID,
    LaunchAttributeValue,
)
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from std._gpu.host.info import TargetAccelerator
from std.sys import CompilationTarget

from max._plugin._overlay import TARGETS

from ..host.info import H100

comptime _SUPPORT_PDL_LAUNCH = _support_pdl_launch()


@doc_hidden
@inline(.nodebug)
def _support_pdl_launch() -> Bool:
    """Determines if programmatic dependency launch (PDL) is supported.

    Checks if the current GPU supports PDL (Hopper SM90+ architecture).
    Returns False for unsupported GPUs

    Returns:
        True if PDL is supported and enabled, False otherwise.
    """

    comptime default = TargetAccelerator.DefaultAccelerator[TARGETS]()

    comptime if (
        default.target.is_nvidia_gpu()
        and default.gpu_info.compute >= H100.compute
    ):
        return True
    else:
        return False


@doc_hidden
@inline(.nodebug)
def pdl_launch_attributes(
    pdl_level: PDLLevel = PDLLevel(),
) -> List[LaunchAttribute]:
    """Returns launch attributes for programmatic dependency launch (PDL).

    This function configures launch attributes to enable programmatic stream
    serialization on supported GPUs. When PDL is enabled, it returns a list
    containing a single launch attribute that enables grid dependency control.

    Returns:
        A list of launch attributes. Contains the PDL attribute if enabled,
        otherwise returns an empty list.

    Note:
        - Only supported on NVIDIA SM90+ (Hopper architecture and newer) GPUs.
        - When disabled, returns an empty list for compatibility with older GPUs.
    """

    if _SUPPORT_PDL_LAUNCH and pdl_level != PDLLevel.OFF:
        return [
            LaunchAttribute(
                LaunchAttributeID.PROGRAMMATIC_STREAM_SERIALIZATION,
                LaunchAttributeValue(True),
            )
        ]
    else:
        return List[LaunchAttribute]()


comptime _DEFAULT_ACCELERATOR_IS_NVIDIA = (
    TargetAccelerator.DefaultAccelerator[TARGETS]().target.is_nvidia_gpu()
)

comptime PDLLaunchConfig = (
    GridBlockAttributeLaunchConfig if _DEFAULT_ACCELERATOR_IS_NVIDIA else GridBlockLaunchConfig
)
"""The launch configuration type `pdl_launch_config()` returns.

On NVIDIA targets it carries launch attributes; elsewhere it is the portable
`GridBlockLaunchConfig`, since PDL only exists on NVIDIA. Like
`pdl_launch_attributes()`, it follows the default accelerator, not the target
of a given `DeviceContext`.
"""


@doc_hidden
@inline(.nodebug)
def pdl_launch_config(
    *,
    grid_dim: Dim,
    block_dim: Dim,
    shared_mem_bytes: Int = 0,
    pdl_level: PDLLevel = PDLLevel(),
) -> PDLLaunchConfig:
    """Returns a grid/block launch configuration that requests programmatic
    dependency launch (PDL) where the target supports it.

    Vendor-generic kernels launch with this instead of choosing between
    `GridBlockAttributeLaunchConfig` and `GridBlockLaunchConfig` themselves.
    Where PDL is unavailable, `pdl_launch_attributes()` is empty, so the
    launch is the same plain grid/block launch on every target.

    Args:
        grid_dim: The grid dimensions.
        block_dim: The block dimensions.
        shared_mem_bytes: The dynamic shared memory per thread block, in bytes.
        pdl_level: The PDL level to request.

    Returns:
        A `PDLLaunchConfig` with the given dimensions and the attributes from
        `pdl_launch_attributes(pdl_level)`.
    """
    comptime if _DEFAULT_ACCELERATOR_IS_NVIDIA:
        return GridBlockAttributeLaunchConfig(
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=pdl_launch_attributes(pdl_level),
        )
    else:
        return GridBlockLaunchConfig(
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes,
        )


@inline(.nodebug)
def launch_dependent_grids():
    """Launches dependent grids that were previously configured to depend on the
    current grid.

    This function triggers the execution of dependent grids that have been configured
    with a dependency on the current grid. It maps directly to the CUDA grid
    dependency control instruction for launching dependent grids.

    Note:
        - Only supported on NVIDIA SM90+ (Hopper architecture and newer) GPUs.
        - Must be called by all threads in a thread block to avoid undefined behavior.
        - Typically used in multi-grid pipeline scenarios where one grid's completion
          should trigger the execution of other grids.
    """

    # `_SUPPORT_PDL_LAUNCH` reads the default accelerator, which is the host's
    # device even when this function is cross-compiled for another target.
    # `griddepcontrol` only exists for NVPTX, so gate on the compilation
    # target: emitting it in an AMD module fails instruction selection.
    comptime if (
        _SUPPORT_PDL_LAUNCH and CompilationTarget.current().is_nvidia_gpu()
    ):
        comptime kind_attr = __mlir_attr.`#nvvm.grid_dep_action<launch_dependents>`
        __mlir_op.`nvvm.griddepcontrol`[kind=kind_attr, _type=None]()


@doc_hidden
@inline(.never)
def _griddepcontrol_wait():
    """Issues `griddepcontrol.wait` from a function `ptxas` does not inline.

    `ptxas` treats `ld.global.nc` data as invariant, so it schedules those
    loads (`LDG.E.CONSTANT`) above an inlined `griddepcontrol.wait`
    (`ACQBULK`), where they read what the predecessor grid has not written yet.
    A CTA barrier or a fence after the wait does not reliably stop that.
    `ptxas` does not move them above a call, so the loads on a path through
    this call stay below the wait. That is observed `ptxas` behaviour, not a
    documented guarantee; `test_pdl_wait_sass.mojo` checks it in the SASS.
    """

    comptime if (
        _SUPPORT_PDL_LAUNCH and CompilationTarget.current().is_nvidia_gpu()
    ):
        comptime kind_attr = __mlir_attr.`#nvvm.grid_dep_action<wait>`
        __mlir_op.`nvvm.griddepcontrol`[kind=kind_attr, _type=None]()


@inline(.nodebug)
def wait_on_dependent_grids():
    """Waits for the prerequisite grids of this grid to complete.

    This function blocks the calling grid until every grid it was launched
    behind with programmatic dependent launch (the prerequisite grids) has
    completed and its memory operations are performed and visible to this grid.
    It does not wait on, or make visible the output of, a grid this grid
    launches with `launch_dependent_grids`.

    Note:
        - Only supported on NVIDIA SM90+ (Hopper architecture and newer) GPUs.
        - Must be called by all threads in a thread block to avoid undefined behavior.
        - Reads of data a prerequisite grid produces belong below the wait,
          including loads through immutable origins (`ld.global.nc`). Only
          the loads on a path through this call stay below it. A warp that
          skips the wait and relies on a CTA barrier after another warp's wait
          is not protected: `ptxas` can move its `ld.global.nc` loads above
          that barrier, so such a warp must read the data through a mutable
          origin.
        - LLVM can merge an immutable-origin load below the wait with a load of
          the same address above it, leaving only the load above. Do not read
          data a prerequisite grid produces through an immutable origin before
          the wait, even when it is read again after it.
    """

    comptime if _SUPPORT_PDL_LAUNCH:
        _griddepcontrol_wait()


@fieldwise_init
struct PDLLevel(Defaultable, Equatable, TrivialRegisterPassable):
    """Programmatic Dependency Launch (PDL) level."""

    var _level: Int

    comptime OFF = PDLLevel(0)
    """PDL disabled."""

    comptime ON = PDLLevel(1)
    """PDL enabled with default behavior."""

    comptime OVERLAP_AT_END = PDLLevel.ON
    """PDL overlap at end of kernel."""

    comptime OVERLAP_AT_BEGINNING = PDLLevel(2)
    """PDL overlap at beginning of kernel."""

    comptime NO_WAIT_OVERLAP_AT_END = PDLLevel(3)
    """PDL no-wait overlap at end of kernel."""

    @inline(.always)
    def __init__(out self):
        """Initialize the PDL level to `OVERLAP_AT_BEGINNING`.

        Programmatic dependent launch is on by default: a kernel that does not
        opt out waits for its predecessor before its first dependent read and
        releases its own dependents as soon as it has done so. Pass
        `PDLLevel.OFF` to launch without PDL.
        """
        self = PDLLevel.OVERLAP_AT_BEGINNING

    @inline(.always)
    def __eq__(self, other: Int) -> Bool:
        """Check if the PDL level is equal to another PDL level.

        Args:
            other: The other PDL level to compare against.

        Returns:
            True if the PDL level is equal to the other PDL level, False otherwise.
        """
        return self._level == other

    @inline(.always)
    def __gt__(self, other: PDLLevel) -> Bool:
        """Check if the PDL level is greater than another PDL level.

        Args:
            other: The other PDL level to compare against.

        Returns:
            True if the PDL level is greater than the other PDL level, False otherwise.
        """
        return self._level > other._level

    @inline(.always)
    def __ge__(self, other: PDLLevel) -> Bool:
        """Check if the PDL level is greater than or equal to another PDL level.

        Args:
            other: The other PDL level to compare against.

        Returns:
            True if the PDL level is greater or equal to the other PDL level,
            False otherwise.
        """
        return self._level >= other._level


struct PDL[overlap_at_beginning: Bool = False](Defaultable):
    """Programmatic Dependency Launch (PDL) control structure.

    This struct provides a way to manage programmatic stream serialization on
    NVIDIA GPUs. It waits on the predecessor grids on entry and releases the
    dependent grids on exit.

    `overlap_at_beginning` (`PDLLevel.OVERLAP_AT_BEGINNING`) releases the
    dependents on *entry* instead, so they turn resident while this kernel is
    still running and overlap it with their predecessor-independent work (weight
    loads, descriptor setup). Releasing early cannot expose unwritten output: a
    dependent's own `wait_on_dependent_grids` blocks until the predecessor grids
    have completed and their stores are visible, so the release only decides
    when the dependent is scheduled. It is unsafe only for a dependent that
    writes memory this grid still reads, before its own wait.

    Parameters:
        overlap_at_beginning: Release the dependent grids on entry rather than
            on exit.

    Note:
        - Only supported on NVIDIA SM90+ (Hopper architecture and newer) GPUs.
    """

    @inline(.always)
    def __init__(out self):
        """Initialize the PDL control structure."""
        pass

    @inline(.always)
    def __enter__(self):
        """Wait for the predecessor grids to complete."""
        wait_on_dependent_grids()
        comptime if Self.overlap_at_beginning:
            launch_dependent_grids()

    @inline(.always)
    def __exit__(self):
        """Release the grids that depend on this one."""
        comptime if not Self.overlap_at_beginning:
            launch_dependent_grids()
