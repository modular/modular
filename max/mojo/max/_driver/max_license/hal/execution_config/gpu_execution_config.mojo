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
"""Placeholder configuration to start to prototype the API with."""

from std.collections.optional import OptionalReg

from max.gpu.host import (
    BlockExecutionConfig,
    ClusterExecutionConfig,
    ConstantMemoryMapping,
    Dim,
    ExecutionConfig,
    GridBlockExecutionConfig,
    LaunchAttribute,
    NearComputeGeneralPurposeScratchpadExecutionConfig,
)
from max.gpu.host.nvidia import LaunchAttributeHolderExecutionConfig
from max.gpu.host.nvidia.launch_config import (
    _CLUSTER_DIM_ATTRIBUTE_ERROR,
    _holds_cluster_dim_attribute,
)
from ..plugins import M_driver_dim, M_driver_queue_execute_config_gpu
from ..status import STATUS_INVALID_ARG, STATUS_UNSUPPORTED, HALError
from . import ConstantMemoryMappingExecutionConfig


@fieldwise_init
struct _DriverGPULaunchConfig(Movable):
    """A launch in the driver's terms, owning the attributes it launches with.
    """

    var grid: M_driver_dim
    var block: M_driver_dim
    var shared_mem_bytes: UInt32
    var attributes: List[LaunchAttribute]

    def driver_config_gpu(
        self,
    ) -> M_driver_queue_execute_config_gpu[origin_of(self.attributes[0])]:
        """Gets the driver's launch config, which borrows from this object.

        Returns:
            The driver config.
        """
        return M_driver_queue_execute_config_gpu(
            grid=self.grid,
            block=self.block,
            shared_mem_bytes=self.shared_mem_bytes,
            attributes=Optional(Span(self.attributes)),
        )


# ===-----------------------------------------------------------------------===#
# GPUExecutionConfiguration
# ===-----------------------------------------------------------------------===#


struct GPUExecutionConfiguration[
    *,
    has_cluster_dim: Bool = False,
    has_launch_attributes: Bool = False,
    has_constant_memory: Bool = False,
    has_shared_memory: Bool = True,
](
    BlockExecutionConfig,
    ClusterExecutionConfig where has_cluster_dim,
    ConstantMemoryMappingExecutionConfig where has_constant_memory,
    Copyable,
    Defaultable,
    ExecutionConfig,
    GridBlockExecutionConfig,
    LaunchAttributeHolderExecutionConfig where has_launch_attributes,
    Movable,
    NearComputeGeneralPurposeScratchpadExecutionConfig where has_shared_memory,
):
    """Describes the execution configuration of a GPU kernel launch.

    Each feature a target supports adds a field, its accessors and the matching
    trait conformance. A feature the target lacks adds nothing, so a launch
    that asks for it fails to compile.

    Parameters:
        has_cluster_dim: Whether the target supports thread block clusters.
            If so, the configuration holds a cluster dimension and conforms to
            `ClusterExecutionConfig`.
        has_launch_attributes: Whether the target supports launch attributes.
            If so, the configuration holds them and conforms to
            `LaunchAttributeHolderExecutionConfig`.
        has_constant_memory: Whether the target supports constant memory
            mappings. If so, the configuration holds them and conforms to
            `ConstantMemoryMappingExecutionConfig`.
        has_shared_memory: Whether the target supports dynamic shared memory.
            If so, the configuration holds a size in bytes and conforms to
            `NearComputeGeneralPurposeScratchpadExecutionConfig`. Unlike the
            other flags, this one defaults to `True`.
    """

    comptime _SharedMemory = Int if Self.has_shared_memory else NoneType
    """The type of the shared memory size: `Int`, or `NoneType` without it."""

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var grid_dim: Dim
    var block_dim: Dim
    var cluster_dim: Dim if Self.has_cluster_dim else NoneType
    var shared_mem_bytes: Self._SharedMemory
    var attributes: (
        List[LaunchAttribute] if Self.has_launch_attributes else NoneType
    )
    var constant_memory: (
        List[ConstantMemoryMapping] if Self.has_constant_memory else NoneType
    )

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    # TODO(HWABS-611): Remove this constructor. `normalize_to()` builds the
    # plugin's config type with it. Find a way to build that config without a
    # default constructor.
    @doc_hidden
    def __init__(out self):
        """Creates a configuration with a 1x1x1 grid and block."""
        self = Self(grid_dim=Dim(1, 1, 1), block_dim=Dim(1, 1, 1))

    def __init__(
        out self,
        *,
        var grid_dim: Dim,
        var block_dim: Dim,
        var shared_mem_bytes: Self._SharedMemory = Self._SharedMemory(),
    ):
        """The 'all members' constructor with reasonable defaults set."""
        self.grid_dim = grid_dim
        self.block_dim = block_dim
        comptime if Self.has_cluster_dim:
            self.cluster_dim = Dim(1, 1, 1)
        else:
            self.cluster_dim = None
        self.shared_mem_bytes = shared_mem_bytes
        comptime if Self.has_launch_attributes:
            self.attributes = []
        else:
            self.attributes = None
        comptime if Self.has_constant_memory:
            self.constant_memory = []
        else:
            self.constant_memory = None

    def __init__(out self, *, block_dim: Dim):
        """Initializes the execution config with the given block dimensions.

        Args:
            block_dim: The block dimensions as a `Dim` value.
        """
        self = Self(grid_dim=Dim(1, 1, 1), block_dim=block_dim)

    def __init__(
        out self: GPUExecutionConfiguration[
            has_cluster_dim=Self.has_cluster_dim,
            has_launch_attributes=True,
            has_constant_memory=Self.has_constant_memory,
        ],
        *,
        var grid_dim: Dim,
        var block_dim: Dim,
        var shared_mem_bytes: Int = 0,
        var attributes: List[LaunchAttribute],
    ) where Self.has_shared_memory:
        """Creates a configuration with launch attributes.

        Args:
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            shared_mem_bytes: The dynamic shared memory per thread block, in
                bytes.
            attributes: The launch attributes, for example the result of
                `pdl_launch_attributes()`. A cluster dimension isn't allowed
                here; a launch with one raises.
        """
        self = type_of(self)(
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes,
        )
        self.attributes = attributes^

    def __init__(out self, *, cluster_dim: Dim) where Self.has_cluster_dim:
        """Initializes the execution config with the given cluster dimensions.

        Args:
            cluster_dim: The cluster dimensions as a `Dim` value.
        """
        self = Self(grid_dim=Dim(1, 1, 1), block_dim=Dim(1, 1, 1))
        self.cluster_dim = cluster_dim

    def __init__(
        out self,
        *,
        var grid_dim: Dim,
        var block_dim: Dim,
        var cluster_dim: Dim,
        var shared_mem_bytes: Int = 0,
    ) where Self.has_cluster_dim and Self.has_shared_memory:
        """The 'all members' constructor with a cluster dimension."""
        self = Self(
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes,
        )
        self.cluster_dim = cluster_dim

    def __init__(
        out self,
        *,
        var grid_dim: Dim,
        var block_dim: Dim,
        var cluster_dim: Dim,
        var shared_mem_bytes: Int = 0,
        var attributes: List[LaunchAttribute],
    ) where (
        Self.has_cluster_dim
        and Self.has_launch_attributes
        and Self.has_shared_memory
    ):
        """Creates a cluster configuration with launch attributes.

        Args:
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: The dynamic shared memory per thread block, in
                bytes.
            attributes: The launch attributes, for example the result of
                `pdl_launch_attributes()`. A cluster dimension isn't allowed
                here; a launch with one raises.
        """
        self = Self(
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes,
        )
        self.attributes = attributes^
        self.cluster_dim = cluster_dim

    @doc_hidden
    @inline(.always)
    def __init__(
        out self: GPUExecutionConfiguration[
            has_cluster_dim=True,
            has_launch_attributes=True,
            has_constant_memory=True,
        ],
        *,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim],
        shared_mem_bytes: OptionalReg[Int],
        var attributes: List[LaunchAttribute],
        var constant_memory: List[ConstantMemoryMapping],
    ):
        """Constructs a GPU launch config from loose launch arguments."""
        debug_assert(
            shared_mem_bytes.or_else(0) >= 0,
            "shared_mem_bytes must be non-negative",
        )
        self = type_of(self)(
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes.or_else(0),
            attributes=attributes^,
        )
        if case .some(cluster_dim) = cluster_dim:
            self.cluster_dim = cluster_dim
        self.constant_memory = constant_memory^

    # ===-------------------------------------------------------------------===#
    # Normalization
    # ===-------------------------------------------------------------------===#

    def normalize_to[
        U: Defaultable & Deinitable & Movable
    ](self) raises HALError -> U:
        """Makes a `U` with the grid, block and shared memory sizes, and the
        cluster dimension, launch attributes and constant memory mappings this
        type holds.

        `U` must have a grid and block, and a field for each of the cluster
        dimension, launch attributes and constant memory mappings that this
        type declares. It can lack shared memory if this configuration asks for
        none.

        Parameters:
            U: The type of the destination configuration.

        Returns:
            The destination configuration, filled in.

        Raises:
            If `U` refuses a value, such as a shared memory size it cannot hold.
        """
        return self._normalize_to[U, strict=True]()

    def _normalize_to[
        U: Defaultable & Deinitable & Movable, *, strict: Bool
    ](self) raises HALError -> U:
        """Does the work of `normalize_to()`, optionally accepting a `U` that
        lacks a field this configuration does not use.

        Parameters:
            U: The type of the destination configuration.
            strict: If true, `U` must have a field for the cluster dimension,
                the launch attributes and the constant memory mappings when
                this type declares one. If false, `U` can lack any of them, and
                this raises when the value is set.

        Returns:
            The destination configuration, filled in.

        Raises:
            If `U` cannot hold a value of this configuration.
        """
        comptime assert conforms_to(
            U, GridBlockExecutionConfig
        ), "the destination of `normalize_to` must take a grid and block"
        var canonical = U()
        canonical.set_grid_dim(self.get_grid_dim())
        canonical.set_block_dim(self.get_block_dim())

        # TODO(HWABS-611): Fail to compile when `canonical` statically can't
        #   hold a field, even if the runtime value of the source field is at
        #   its default value, and drop the runtime checks below. Fields that
        #   are not statically supported should always statically be rejected.
        comptime if Self.has_shared_memory:
            comptime if conforms_to(
                U, NearComputeGeneralPurposeScratchpadExecutionConfig
            ):
                canonical.set_near_compute_scratchpad_usage(
                    self.shared_mem_bytes
                )
            else:
                if self.shared_mem_bytes != 0:
                    raise HALError(
                        STATUS_UNSUPPORTED,
                        message=(
                            "this target doesn't take dynamic shared memory"
                        ),
                    )

        comptime if Self.has_cluster_dim:
            comptime if conforms_to(U, ClusterExecutionConfig):
                canonical.set_cluster_dim(self.get_cluster_dim())
            else:
                comptime assert not strict, (
                    "the destination launch configuration does not support"
                    " cluster dimensions"
                )
                # A 1x1x1 cluster is the same as no cluster.
                var cluster_dim = self.get_cluster_dim()
                if (
                    cluster_dim.x() != 1
                    or cluster_dim.y() != 1
                    or cluster_dim.z() != 1
                ):
                    raise HALError(
                        STATUS_UNSUPPORTED,
                        message="this target doesn't take cluster dims",
                    )

        comptime if Self.has_launch_attributes:
            comptime if conforms_to(U, LaunchAttributeHolderExecutionConfig):
                # When one config converts to another, the cluster dimension
                # goes through `ClusterExecutionConfig`, with
                # `get_cluster_dim()` and `set_cluster_dim()`. It never goes as
                # a launch attribute. A cluster attribute in this list would
                # skip that conversion, and `Queue.execute_grid_block()` would
                # add a second one for the cluster field.
                if _holds_cluster_dim_attribute(self.get_launch_attributes()):
                    raise HALError(
                        STATUS_INVALID_ARG,
                        message=String(_CLUSTER_DIM_ATTRIBUTE_ERROR),
                    )
                canonical.set_launch_attributes(
                    List(self.get_launch_attributes())
                )
            else:
                comptime assert not strict, (
                    "the destination launch configuration does not support"
                    " launch attributes"
                )
                if self.get_launch_attributes():
                    raise HALError(
                        STATUS_UNSUPPORTED,
                        message="this target doesn't take launch attributes",
                    )

        comptime if Self.has_constant_memory:
            comptime if conforms_to(U, ConstantMemoryMappingExecutionConfig):
                canonical.set_constant_memory_mappings(
                    List(self.get_constant_memory_mappings())
                )
            else:
                comptime assert not strict, (
                    "the destination launch configuration does not support"
                    " constant memory"
                )
                if self.get_constant_memory_mappings():
                    raise HALError(
                        STATUS_UNSUPPORTED,
                        message=(
                            "the destination launch configuration does not"
                            " support constant memory"
                        ),
                    )

        return canonical^

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    def _to_full_config(
        self,
    ) -> GPUExecutionConfiguration[
        has_cluster_dim=True,
        has_launch_attributes=True,
        has_constant_memory=True,
    ]:
        """Copies this configuration into one that has every field.

        Returns:
            The same launch, with the cluster dimension, launch attributes and
            constant memory mappings that this type lacks left empty.
        """
        var cluster_dim: Optional[Dim] = None
        comptime if Self.has_cluster_dim:
            cluster_dim = self.get_cluster_dim()
        var shared_mem_bytes: OptionalReg[Int] = None
        comptime if Self.has_shared_memory:
            shared_mem_bytes = self.get_near_compute_scratchpad_usage()
        var attributes = List[LaunchAttribute]()
        comptime if Self.has_launch_attributes:
            attributes = List(self.get_launch_attributes())
        var constant_memory = List[ConstantMemoryMapping]()
        comptime if Self.has_constant_memory:
            constant_memory = List(self.get_constant_memory_mappings())
        return GPUExecutionConfiguration(
            grid_dim=self.grid_dim,
            block_dim=self.block_dim,
            cluster_dim=cluster_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
            constant_memory=constant_memory^,
        )

    def into_driver_gpu_launch_config(
        self,
    ) raises HALError -> Tuple[
        _DriverGPULaunchConfig, List[ConstantMemoryMapping]
    ]:
        """Converts this config into a launch in the driver's terms.

        The driver config has no field for constant memory mappings, so they
        come back next to the launch.

        Returns:
            The launch, which owns its launch attributes, and the constant
            memory mappings.

        Raises:
            If this config sets a cluster dimension both directly and as a
            launch attribute.
        """
        var grid_dim = self.get_grid_dim()
        var block_dim = self.get_block_dim()

        var attributes = List[LaunchAttribute]()
        comptime if Self.has_launch_attributes:
            attributes.extend(self.get_launch_attributes())
        comptime if Self.has_cluster_dim:
            var config_cluster_dim = self.get_cluster_dim()
            if (
                config_cluster_dim.x() != 1
                or config_cluster_dim.y() != 1
                or config_cluster_dim.z() != 1
            ):
                # The driver takes a cluster as a launch attribute, so the
                # config's own attributes must not already hold one.
                if _holds_cluster_dim_attribute(attributes):
                    raise HALError(
                        STATUS_INVALID_ARG,
                        message=String(_CLUSTER_DIM_ATTRIBUTE_ERROR),
                    )
                attributes.append(
                    LaunchAttribute.from_cluster_dim(config_cluster_dim)
                )

        var shared_mem_bytes = UInt32(0)
        comptime if Self.has_shared_memory:
            shared_mem_bytes = UInt32(self.get_near_compute_scratchpad_usage())

        var constant_memory = List[ConstantMemoryMapping]()
        comptime if Self.has_constant_memory:
            constant_memory = List(self.get_constant_memory_mappings())

        var launch = _DriverGPULaunchConfig(
            grid=M_driver_dim(unchecked=grid_dim),
            block=M_driver_dim(unchecked=block_dim),
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
        )
        return (launch^, constant_memory^)

    def get_grid_dim(self) -> Dim:
        """Gets the grid dimensions for the kernel launch.

        Returns:
            The grid dimensions as a `Dim` value.
        """
        return self.grid_dim

    def set_grid_dim(mut self, var grid_dim: Dim) raises HALError:
        """Sets the grid dimensions for the kernel launch.

        Args:
            grid_dim: The grid dimensions as a `Dim` value.

        Raises:
            If a dimension is outside `[1, Int32.max]`.
        """
        _check_launch_dims(grid_dim, "grid_dim")
        self.grid_dim = grid_dim

    def get_block_dim(self) -> Dim:
        """Gets the block dimensions for the kernel launch.

        Returns:
            The block dimensions as a `Dim` value.
        """
        return self.block_dim

    def set_block_dim(mut self, var block_dim: Dim) raises HALError:
        """Sets the block dimensions for the kernel launch.

        Args:
            block_dim: The block dimensions as a `Dim` value.

        Raises:
            If a dimension is outside `[1, Int32.max]`.
        """
        _check_launch_dims(block_dim, "block_dim")
        self.block_dim = block_dim

    def get_near_compute_scratchpad_usage(
        self,
    ) -> Int where Self.has_shared_memory:
        """Gets the near-compute scratchpad usage configuration.

        Returns:
            The amount of scratchpad used in bytes.
        """
        return self.shared_mem_bytes

    def set_near_compute_scratchpad_usage(
        mut self, var usage: Int
    ) raises HALError where Self.has_shared_memory:
        """Sets the near-compute scratchpad usage configuration.

        Args:
            usage: The amount of scratchpad to use in bytes.

        Raises:
            If `usage` is outside `[0, UInt32.max]`.
        """
        _check_scratchpad_usage(usage)
        self.shared_mem_bytes = usage

    # ===-------------------------------------------------------------------===#
    # Conditional methods
    # ===-------------------------------------------------------------------===#

    def get_cluster_dim(self) -> Dim where Self.has_cluster_dim:
        """Gets the cluster dimensions for the kernel launch.

        Returns:
            The cluster dimensions as a `Dim` value.
        """
        return self.cluster_dim

    def set_cluster_dim(
        mut self, var cluster_dim: Dim
    ) raises HALError where Self.has_cluster_dim:
        """Sets the cluster dimensions for the kernel launch.

        Args:
            cluster_dim: The cluster dimensions as a `Dim` value.
        """
        self.cluster_dim = cluster_dim

    def get_launch_attributes[
        o: ImmOrigin
    ](ref[o] self) -> Span[LaunchAttribute, o] where Self.has_launch_attributes:
        """Gets the launch attributes configured for kernel launch.

        Returns:
            The configured launch attributes.
        """
        return rebind[Span[LaunchAttribute, o]](
            Span[LaunchAttribute, _](self.attributes)
        )

    def set_launch_attributes(
        mut self, var attributes: List[LaunchAttribute]
    ) raises HALError where Self.has_launch_attributes:
        """Sets launch attributes used for kernel launch.

        Args:
            attributes: Launch attributes to apply.
        """
        self.attributes = attributes^

    def get_constant_memory_mappings[
        o: ImmOrigin
    ](ref[o] self) -> Span[
        ConstantMemoryMapping, o
    ] where Self.has_constant_memory:
        """Gets the constant memory mappings configured for the execution config.

        Returns:
            The constant memory mappings.
        """
        return rebind[Span[ConstantMemoryMapping, o]](
            Span[ConstantMemoryMapping, _](self.constant_memory)
        )

    def set_constant_memory_mappings(
        mut self,
        var mappings: List[ConstantMemoryMapping],
    ) where Self.has_constant_memory:
        """Sets the constant memory mappings for the execution config.

        Args:
            mappings: The constant memory mappings to apply.
        """
        self.constant_memory = mappings^


# ===-----------------------------------------------------------------------===#
# Conversion
# ===-----------------------------------------------------------------------===#


def _check_launch_dims(dim: Dim, name: StaticString) raises HALError:
    # Drivers take launch dims as 32-bit values, so a larger one would be
    # truncated.
    _check_launch_dim(dim.x(), name, "x")
    _check_launch_dim(dim.y(), name, "y")
    _check_launch_dim(dim.z(), name, "z")


def _check_scratchpad_usage(usage: Int) raises HALError:
    # Drivers take the scratchpad usage as a 32-bit value too.
    if usage < 0 or usage > Int(UInt32.max):
        raise HALError(
            STATUS_INVALID_ARG,
            message=String(
                (
                    "near-compute scratchpad usage must be in [0, UInt32.max],"
                    " but it is "
                ),
                usage,
            ),
        )


def _check_launch_dim(
    value: Int, name: StaticString, axis: StaticString
) raises HALError:
    if value <= 0 or value > Int(Int32.max):
        raise HALError(
            STATUS_INVALID_ARG,
            message=String(
                name, ".", axis, " must be in [1, Int32.max], but it is ", value
            ),
        )
