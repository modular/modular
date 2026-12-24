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

"""Tensor-to-mesh bindings: :class:`DeviceMapping` and JAX-style :class:`NamedMapping` sugar."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sized
from dataclasses import dataclass

from max.driver import Device
from max.graph import DeviceRef

from .mesh import DeviceMesh, get_default_mesh
from .placements import (
    Partial,
    Placement,
    Replicated,
    Sharded,
)


class ConversionError(Exception):
    """Raised when a named spec cannot be represented on its mesh.

    That is, when one mesh axis shards more than one tensor dimension, or an
    axis appears as both unreduced and sharded.
    """


SpecEntry = str | tuple[str, ...] | None
"""One entry in a named spec: a mesh axis name, a tuple of names
(multi-axis sharding), or ``None`` for replicated."""


@dataclass(frozen=True)
class DeviceMapping:
    """How a tensor is distributed across a device mesh.

    Args:
        mesh: The device mesh.
        placements: One :class:`Placement` per mesh axis, in mesh-axis
            order.
    """

    mesh: DeviceMesh
    placements: tuple[Placement, ...]

    @classmethod
    def replicated(cls, mesh: DeviceMesh) -> DeviceMapping:
        """Builds a mapping that replicates a tensor on every axis of ``mesh``.

        Args:
            mesh: The device mesh to replicate over.

        Returns:
            A mapping with :class:`Replicated` on each of ``mesh``'s axes.
        """
        return cls(mesh, (Replicated(),) * mesh.ndim)

    def __post_init__(self) -> None:
        if len(self.placements) != self.mesh.ndim:
            raise ValueError(
                f"Need one placement per mesh axis ({self.mesh.ndim}), "
                f"got {len(self.placements)}."
            )

    def check_shape(self, shape: Sized) -> None:
        """Raises if this mapping shards an axis ``shape`` does not have.

        A negative axis counts from the end of ``shape``, so ``Sharded(-1)``
        names the last axis, matching how the rest of the sharding code
        normalizes axes. This checks range only: an axis that would split into
        empty shards passes here, and
        :func:`~max.functional.transfer_to` refuses it later.

        Args:
            shape: The global shape to check against.

        Raises:
            ValueError: If a :class:`Sharded` axis is below ``-len(shape)``
                or at least ``len(shape)``.
        """
        for placement in self.placements:
            if isinstance(placement, Sharded) and not (
                0 <= placement.axis < len(shape)
            ):
                raise ValueError(
                    f"Sharded(axis={placement.axis}) is out of range for a "
                    f"rank-{len(shape)} shape."
                )

    @property
    def is_fully_replicated(self) -> bool:
        """``True`` when every mesh axis is :class:`Replicated`."""
        return all(isinstance(p, Replicated) for p in self.placements)

    def __repr__(self) -> str:
        placement_str = ", ".join(repr(p) for p in self.placements)
        return f"{type(self).__name__}({self.mesh}, [{placement_str}])"


def as_device_mapping(
    device: Device | DeviceRef | DeviceMesh | DeviceMapping,
) -> DeviceMapping:
    """Coerces any way of naming where a value sits into a mapping.

    Args:
        device: A single device, a ``DeviceRef``, a mesh to replicate over,
            or a mapping.

    Returns:
        The equivalent :class:`DeviceMapping`.

    Raises:
        TypeError: If ``device`` is none of those.
    """
    if isinstance(device, DeviceMapping):
        return device
    if isinstance(device, DeviceRef):
        device = device.to_device()
    if isinstance(device, Device):
        device = DeviceMesh.single(device)
    if isinstance(device, DeviceMesh):
        return DeviceMapping(device, (Replicated(),) * device.ndim)
    raise TypeError(
        f"expected a Device, DeviceRef, DeviceMesh or DeviceMapping, got "
        f"{type(device).__name__}: {device!r}"
    )


class NamedMapping(DeviceMapping):
    """Builds a :class:`DeviceMapping` from a JAX-style named spec.

    Each spec entry corresponds to a tensor dim and names the mesh
    axis that shards it (or ``None`` for replicated). Mesh-axis names
    not present on the target mesh resolve to :class:`Replicated`.
    ``unreduced`` names mesh axes carrying a pending reduction; each
    becomes a :class:`Partial` placement. ``blocks`` gives the
    :attr:`Sharded.block` of a sharded tensor dim, for every mesh axis that
    splits it.

    The resolved placements are stored on the instance, so it behaves as a
    regular :class:`DeviceMapping`. It also keeps the original spec, which
    ``_resolve`` uses to rebuild the mapping on another mesh.

    Args:
        mesh: The target device mesh, or :obj:`None` to take the one set by
            :func:`~max.tensor.default_device`.
        spec: One entry per tensor dimension.
        unreduced: Mesh axes carrying pending reductions.
        blocks: The block size of each tensor dim that ``spec`` shards and
            whose split must keep blocks whole. Other dims split with a
            block of 1.

    Raises:
        ValueError: If ``mesh`` is :obj:`None` and no
            :func:`~max.tensor.default_device` is active, leaving
            the spec with nothing to resolve against, or if ``blocks``
            names a tensor dim that ``spec`` does not shard.
        ConversionError: If one mesh axis is named for more than one tensor
            dimension, or if an axis appears in both ``spec`` and
            ``unreduced``.
    """

    # Kept so :meth:`_resolve` can rebind the spec against another mesh.
    _original_spec: tuple[SpecEntry, ...]
    _original_unreduced: tuple[str, ...]
    _original_blocks: dict[int, int]

    def __init__(
        self,
        mesh: DeviceMesh | None = None,
        spec: tuple[SpecEntry, ...] = (),
        *,
        unreduced: Iterable[str] = (),
        blocks: Mapping[int, int] | None = None,
    ) -> None:
        if mesh is None:
            if (mesh := get_default_mesh()) is None:
                raise ValueError(
                    "NamedMapping needs a mesh to resolve its spec against: "
                    "pass one, or construct inside a default_device()."
                )
        unreduced_t = tuple(unreduced)
        blocks_d = dict(blocks or {})
        # Checked against the spec and not the mesh: a mesh axis that this
        # mesh lacks can split the dim after ``_resolve``.
        unsharded = [
            dim for dim in blocks_d if not (0 <= dim < len(spec) and spec[dim])
        ]
        if unsharded:
            raise ValueError(
                f"blocks names tensor dims {unsharded}, which spec {spec} "
                "does not shard."
            )
        placements = _spec_to_placements(mesh, spec, unreduced_t, blocks_d)
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "placements", placements)
        object.__setattr__(self, "_original_spec", tuple(spec))
        object.__setattr__(self, "_original_unreduced", unreduced_t)
        object.__setattr__(self, "_original_blocks", blocks_d)

    def _resolve(self, mesh: DeviceMesh) -> NamedMapping:
        """Rebinds this mapping's original spec against ``mesh``.

        Axis names in the spec that are not present in ``mesh`` become
        ``Replicated``, as they do at construction. Use this when you move a
        tensor off the placeholder mesh it was declared on and onto its real
        target mesh.

        Args:
            mesh: The mesh to resolve the spec against.
        """
        return NamedMapping(
            mesh,
            self._original_spec,
            unreduced=self._original_unreduced,
            blocks=self._original_blocks,
        )

    def __repr__(self) -> str:
        """Renders the underlying placements in JAX-style named form."""
        names = self.mesh.axis_names
        spec_parts: list[str] = []
        unreduced: list[str] = []
        mesh_names_by_tensor_dim: dict[int, list[str]] = {}
        for axis, p in enumerate(self.placements):
            if isinstance(p, Sharded):
                mesh_names_by_tensor_dim.setdefault(p.axis, []).append(
                    names[axis]
                )
            elif isinstance(p, Partial):
                unreduced.append(names[axis])
        max_tensor_dim = max(mesh_names_by_tensor_dim, default=-1) + 1
        for tensor_dim in range(max_tensor_dim):
            mesh_names = mesh_names_by_tensor_dim.get(tensor_dim, [])
            if not mesh_names:
                spec_parts.append("None")
            elif len(mesh_names) == 1:
                spec_parts.append(repr(mesh_names[0]))
            else:
                spec_parts.append(
                    "(" + ", ".join(repr(n) for n in mesh_names) + ")"
                )
        spec_str = ", ".join(spec_parts) if spec_parts else ""
        parts = [repr(self.mesh), f"({spec_str})"]
        if unreduced:
            parts.append(
                f"unreduced={{{', '.join(repr(n) for n in unreduced)}}}"
            )
        blocks = {
            p.axis: p.block
            for p in self.placements
            if isinstance(p, Sharded) and p.block > 1
        }
        if blocks:
            parts.append(f"blocks={blocks}")
        return f"NamedMapping({', '.join(parts)})"


def _spec_to_placements(
    mesh: DeviceMesh,
    spec: tuple[SpecEntry, ...],
    unreduced: Iterable[str],
    blocks: Mapping[int, int],
) -> tuple[Placement, ...]:
    """Resolves a JAX-style spec into mesh-axis-indexed placements."""
    mesh_axes = set(mesh.axis_names)
    placements: list[Placement] = [Replicated() for _ in range(mesh.ndim)]

    for tensor_dim, entry in enumerate(spec):
        if entry is None:
            continue
        names = (entry,) if isinstance(entry, str) else entry
        for name in names:
            if name not in mesh_axes:
                continue
            ax = mesh.axis_names.index(name)
            if not isinstance(placements[ax], Replicated):
                raise ConversionError(
                    f"Mesh axis {name!r} is already assigned to another "
                    f"tensor dimension; each mesh axis can shard at most one."
                )
            placements[ax] = Sharded(tensor_dim, blocks.get(tensor_dim, 1))

    for name in unreduced:
        if name not in mesh_axes:
            continue
        ax = mesh.axis_names.index(name)
        if not isinstance(placements[ax], Replicated):
            raise ConversionError(
                f"Mesh axis {name!r} is both unreduced and used for sharding."
            )
        placements[ax] = Partial()

    return tuple(placements)
