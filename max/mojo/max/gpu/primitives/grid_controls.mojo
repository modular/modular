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
"""Programmatic dependent launch (PDL) primitives.

PDL lets a kernel start while the kernel ahead of it on the stream is still
running. A target supports it when its MAX plugin provides the PDL hooks; today
that is NVIDIA sm_90 (Hopper) and newer. Elsewhere these primitives compile to
nothing and launches go out without the PDL attribute.

- `launch_dependent_grids()`: Lets the grids launched behind the current grid
  start.
- `wait_on_dependent_grids()`: Blocks until the grids the current grid was
  launched behind have completed.
- `pdl_launch_config()`: Builds a launch configuration that requests PDL where
  the launch target supports it.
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

from max._plugin import CurrentMaxPlugin, MaxPluginForTarget
from max._plugin._overlay import TARGETS

from ..host.info import default_accelerator

comptime _GridDependencyPluginHookFnType = def() thin -> None

comptime _SUPPORT_PDL_LAUNCH = _support_pdl_launch()


@doc_hidden
@inline(.nodebug)
def _support_pdl_launch() -> Bool:
    """Determines if programmatic dependency launch (PDL) is supported.

    Checks the accelerator the build targets by default. That is the answer
    for host code that launches on that accelerator. Device code asks
    `_device_supports_pdl()` instead, which checks the target it compiles for.

    Returns:
        True if PDL is supported, False otherwise.
    """
    return _target_supports_pdl[
        TargetAccelerator.DefaultAccelerator[TARGETS]().target
    ]()


@doc_hidden
@inline(.nodebug)
def _target_supports_pdl[target: CompilationTarget]() -> Bool:
    """Returns whether `target` supports programmatic dependent launch (PDL).

    The target's MAX plugin decides, by providing the PDL hooks.

    Parameters:
        target: The target a kernel launches on.

    Returns:
        True if `target` supports PDL, False otherwise.
    """
    comptime hooks = MaxPluginForTarget[target]
    return (
        hooks.launch_dependent_grids_fn is not None
        and hooks.wait_on_dependent_grids_fn is not None
    )


@doc_hidden
@inline(.nodebug)
def _device_supports_pdl() -> Bool:
    """Returns whether the target this function compiles for supports PDL.

    `launch_dependent_grids()` and `wait_on_dependent_grids()` emit their
    instructions only where this is True, so device code that adds ordering
    around them asks this rather than `_SUPPORT_PDL_LAUNCH`.

    Returns:
        True if the current compilation target supports PDL.
    """
    return _target_supports_pdl[CompilationTarget.current()]()


@doc_hidden
@inline(.nodebug)
def pdl_launch_attributes[
    target: CompilationTarget = default_accelerator()
](pdl_level: PDLLevel = PDLLevel()) -> List[LaunchAttribute]:
    """Returns launch attributes for programmatic dependency launch (PDL).

    This function configures launch attributes to enable programmatic stream
    serialization on supported GPUs. When PDL is enabled, it returns a list
    containing a single launch attribute that enables grid dependency control.

    Parameters:
        target: The target the kernel launches on. Generic code passes the
            target of its `DeviceContext`, for example `ctx.target`.

    Args:
        pdl_level: The PDL level to request.

    Returns:
        A list of launch attributes. Contains the PDL attribute if enabled,
        otherwise returns an empty list.

    Note:
        Returns an empty list on a target whose MAX plugin has no PDL hooks.
    """

    comptime if _target_supports_pdl[target]():
        if pdl_level != PDLLevel.OFF:
            return [
                LaunchAttribute(
                    LaunchAttributeID.PROGRAMMATIC_STREAM_SERIALIZATION,
                    LaunchAttributeValue(True),
                )
            ]
    return List[LaunchAttribute]()


comptime PDLLaunchConfig[target: CompilationTarget = default_accelerator()] = (
    GridBlockAttributeLaunchConfig if _target_supports_pdl[
        target
    ]() else GridBlockLaunchConfig
)
"""The launch configuration type `pdl_launch_config()` returns for `target`.

It carries launch attributes where `target` supports PDL, and is the portable
`GridBlockLaunchConfig` elsewhere.

Parameters:
    target: The target the kernel launches on.
"""


@doc_hidden
@inline(.nodebug)
def pdl_launch_config[
    target: CompilationTarget = default_accelerator()
](
    *,
    grid_dim: Dim,
    block_dim: Dim,
    shared_mem_bytes: Int = 0,
    pdl_level: PDLLevel = PDLLevel(),
) -> PDLLaunchConfig[target]:
    """Returns a grid/block launch configuration that requests programmatic
    dependency launch (PDL) where the target supports it.

    Vendor-generic kernels launch with this instead of choosing between
    `GridBlockAttributeLaunchConfig` and `GridBlockLaunchConfig` themselves.
    Where PDL is unavailable, `pdl_launch_attributes()` is empty, so the
    launch is the same plain grid/block launch on every target.

    Parameters:
        target: The target the kernel launches on. Generic code passes the
            target of its `DeviceContext`, for example `ctx.target`.

    Args:
        grid_dim: The grid dimensions.
        block_dim: The block dimensions.
        shared_mem_bytes: The dynamic shared memory per thread block, in bytes.
        pdl_level: The PDL level to request.

    Returns:
        A `PDLLaunchConfig[target]` with the given dimensions and the
        attributes from `pdl_launch_attributes[target](pdl_level)`.
    """
    # Construct the concrete type in each branch: `PDLLaunchConfig[target]`
    # is only known once `target` is.
    comptime if _target_supports_pdl[target]():
        return rebind_var[PDLLaunchConfig[target]](
            GridBlockAttributeLaunchConfig(
                grid_dim=grid_dim,
                block_dim=block_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=pdl_launch_attributes[target](pdl_level),
            )
        )
    else:
        return rebind_var[PDLLaunchConfig[target]](
            GridBlockLaunchConfig(
                grid_dim=grid_dim,
                block_dim=block_dim,
                shared_mem_bytes=shared_mem_bytes,
            )
        )


@inline(.nodebug)
def launch_dependent_grids():
    """Launches dependent grids that were previously configured to depend on the
    current grid.

    This function triggers the execution of dependent grids that have been configured
    with a dependency on the current grid. It maps directly to the CUDA grid
    dependency control instruction for launching dependent grids.

    Note:
        - Compiles to nothing on a target without PDL.
        - Must be called by all threads in a thread block to avoid undefined behavior.
        - Typically used in multi-grid pipeline scenarios where one grid's completion
          should trigger the execution of other grids.
    """

    # The plugin of the target this compiles for is the one
    # `pdl_launch_attributes` asks on the host, so a kernel emits the control
    # exactly when its launch requests PDL.
    comptime plugin = CurrentMaxPlugin
    comptime if _device_supports_pdl():
        comptime if case .some(_launch) = plugin.launch_dependent_grids_fn:
            _launch()


@inline(.nodebug)
def wait_on_dependent_grids():
    """Waits for the prerequisite grids of this grid to complete.

    This function blocks the calling grid until every grid it was launched
    behind with programmatic dependent launch (the prerequisite grids) has
    completed and its memory operations are performed and visible to this grid.
    It does not wait on, or make visible the output of, a grid this grid
    launches with `launch_dependent_grids`.

    Note:
        - Compiles to nothing on a target without PDL.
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

    comptime plugin = CurrentMaxPlugin
    comptime if _device_supports_pdl():
        comptime if case .some(_wait) = plugin.wait_on_dependent_grids_fn:
            _wait()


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
        """Initializes the PDL level to `OVERLAP_AT_BEGINNING`.

        Programmatic dependent launch is on by default: a kernel that does not
        opt out waits for its predecessor before its first dependent read and
        releases its own dependents as soon as it has done so. Pass
        `PDLLevel.OFF` to launch without PDL.
        """
        self = PDLLevel.OVERLAP_AT_BEGINNING

    @inline(.always)
    def __eq__(self, other: Int) -> Bool:
        """Checks if the PDL level is equal to another PDL level.

        Args:
            other: The other PDL level to compare against.

        Returns:
            True if the PDL level is equal to the other PDL level, False otherwise.
        """
        return self._level == other

    @inline(.always)
    def __gt__(self, other: PDLLevel) -> Bool:
        """Checks if the PDL level is greater than another PDL level.

        Args:
            other: The other PDL level to compare against.

        Returns:
            True if the PDL level is greater than the other PDL level, False otherwise.
        """
        return self._level > other._level

    @inline(.always)
    def __ge__(self, other: PDLLevel) -> Bool:
        """Checks if the PDL level is greater than or equal to another PDL
        level.

        Args:
            other: The other PDL level to compare against.

        Returns:
            True if the PDL level is greater or equal to the other PDL level,
            False otherwise.
        """
        return self._level >= other._level


struct PDL[overlap_at_beginning: Bool = False](Defaultable):
    """Programmatic Dependency Launch (PDL) control structure.

    This struct provides a way to manage programmatic stream serialization. It
    waits on the predecessor grids on entry and releases the dependent grids on
    exit.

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
        - Compiles to nothing on a target without PDL.
    """

    @inline(.always)
    def __init__(out self):
        """Initializes the PDL control structure."""
        pass

    @inline(.always)
    def __enter__(self):
        """Waits for the predecessor grids to complete."""
        wait_on_dependent_grids()
        comptime if Self.overlap_at_beginning:
            launch_dependent_grids()

    @inline(.always)
    def __exit__(self):
        """Releases the grids that depend on this one."""
        comptime if not Self.overlap_at_beginning:
            launch_dependent_grids()
