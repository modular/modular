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

"""Selects layer input mappings and restores each rank's tokens after the layer runs.

Decoder hidden states have shape ``(tokens, hidden_size)``. A mapping gives
one placement per mesh axis. For example, ``Sharded(0)`` divides the tokens
across ranks on that axis, and ``Replicated()`` gives each rank a copy.
A feed-forward layer may need a different mapping to run. Afterward, the
decoder needs each output token on the ranks that held its input so it can
add the residual for that same token.
"""

from collections.abc import Collection
from itertools import product
from typing import Any, Protocol, runtime_checkable

from max import functional as F
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Placement,
    Replicated,
    Sharded,
)
from max.tensor.sharding.action import PerShard


@runtime_checkable
class SupportsInputMapping(Protocol):
    """A callable layer that declares which input mappings it can consume.

    Decoders use this protocol to check which mappings a layer accepts
    before moving hidden states across devices. For example, an
    expert-parallel MoE takes token shards with peer exchange and
    replicated tokens with all-reduce exchange.
    """

    def __call__(self, h: Tensor, /, *args: Any, **kwargs: Any) -> Tensor: ...

    def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
        """Whether forward accepts its hidden states with this mapping."""
        ...


def is_hidden_state_mapping_compatible(
    mapping: DeviceMapping,
    mesh: DeviceMesh,
    *,
    replicated_axes: Collection[str] = (),
) -> bool:
    """Checks whether each rank receives a full hidden vector for each of its tokens.

    On each axis in ``replicated_axes``, ranks in the group must also receive
    the same tokens.
    """
    # Tracing a local tensor can give it an anonymous single-device mesh
    # even when the layer calls that axis "tp". Both name the same input
    # device. On a distributed mesh, axis names identify collective groups.
    if mapping.mesh != mesh and (
        mesh.num_devices != 1 or mapping.mesh.devices != mesh.devices
    ):
        return False
    return all(
        p == Replicated()
        or (p == Sharded(0) and (axis not in replicated_axes or size == 1))
        for axis, size, p in zip(
            mapping.mesh.axis_names,
            mapping.mesh.mesh_shape,
            mapping.placements,
            strict=True,
        )
    )


def select_input_mapping(
    layer: SupportsInputMapping, current_input: DeviceMapping
) -> DeviceMapping:
    """Chooses where to place hidden states before calling a layer.

    Args:
        layer: The consumer that declares which input mappings it accepts.
        current_input: The input's mapping, which can describe a pending
            residual sum. On a partial axis each rank holds a contribution
            that must be summed before the layer sees the hidden states.

    Returns:
        A mapping that keeps existing replicas or token shards where possible.
        For a partial sum, prefers a reduce-scatter when the consumer accepts
        token shards. The caller performs the selected transfer.

    Raises:
        TypeError: The layer is missing the callable input-mapping contract.
        ValueError: The layer accepts none of the candidate mappings.
        NotImplementedError: Every accepted candidate requires a multi-axis
            transfer that would lose the input's token boundaries.
    """
    if not isinstance(layer, SupportsInputMapping):
        raise TypeError(
            f"{type(layer).__name__} must be callable and implement "
            "accepts_input_mapping(mapping)"
        )
    mesh = current_input.mesh
    shard, replicate = Sharded(0), Replicated()
    options: list[tuple[Placement, ...]] = []
    for placement, size in zip(
        current_input.placements, mesh.mesh_shape, strict=True
    ):
        if size == 1:
            options.append(
                (placement,)
                if placement in (shard, replicate)
                else (replicate,)
            )
        elif placement in (shard, Partial()):
            options.append((shard, replicate))
        else:
            options.append((replicate, shard))
    needs_multi_axis_restore = False
    for placements in product(*options):
        candidate = DeviceMapping(mesh, placements)
        if layer.accepts_input_mapping(candidate):
            if _can_restore_input_mapping(candidate, current_input):
                return candidate
            needs_multi_axis_restore = True
    if needs_multi_axis_restore:
        raise NotImplementedError(_MULTI_AXIS_RESTORE_ERROR)
    raise ValueError(
        f"{type(layer).__name__} accepts none of the supported input mappings on {mesh}"
    )


def _slice_tokens_like(y: Tensor, like: Tensor) -> Tensor:
    """Cuts each device's rows of ``like`` out of its copy of the gathered ``y``."""
    counts = [F.shape_to_tensor(shard.shape)[0] for shard in like.local_shards]
    row_dims = [shard.shape[0] for shard in like.local_shards]
    stops: list[Tensor] = []
    for count in counts:
        stops.append(count if not stops else stops[-1] + count)

    def cut(rows: Tensor, device: int) -> Tensor:
        start = stops[device - 1] if device else None
        return F.slice_tensor(
            rows, [(slice(start, stops[device]), row_dims[device]), ...]
        )

    return F.call_on_mesh(cut, like.mesh, out_specs=like.mapping)(
        y, PerShard(range(like.mesh.num_devices))
    )


_MULTI_AXIS_RESTORE_ERROR = (
    "Restoring gathered replica rows requires a one-axis mesh"
)


def _can_restore_input_mapping(
    source: DeviceMapping, original: DeviceMapping
) -> bool:
    """Checks whether a transfer from ``source`` can restore the original input mapping.

    ``moe_forward`` returns each token's output to the ranks that supplied
    its input. ``select_input_mapping`` checks the proposed mapping before
    moving the input. ``restore_input_mapping`` checks the actual output
    mapping before moving the result.

    This guard applies to transfers within a multi-axis mesh. A transfer
    must preserve the original shard boundaries or recreate them with a
    reduce-scatter whose balanced boundaries match the original input.
    """
    if source.mesh != original.mesh or source.mesh.ndim == 1:
        return True

    def axes_sharding_tokens(mapping: DeviceMapping) -> tuple[int, ...]:
        # Tokens are dimension 0 of (tokens, hidden_size). Only Sharded(0)
        # on a multi-rank axis changes which tokens a rank owns.
        return tuple(
            axis
            for axis, (placement, size) in enumerate(
                zip(mapping.placements, mapping.mesh.mesh_shape, strict=True)
            )
            if size > 1 and placement == Sharded(0)
        )

    source_token_axes = axes_sharding_tokens(source)
    original_token_axes = axes_sharding_tokens(original)
    # When the original axes are a prefix, gathering along the remaining
    # source axes joins pieces of the same original shard.
    if source_token_axes[: len(original_token_axes)] == original_token_axes:
        return True
    # Reduce-scatter creates balanced shards. The caller must know the
    # original uses that split. The residual alignment check catches static
    # mismatches, but symbolic token counts cannot establish that guarantee.
    return original_token_axes[
        : len(source_token_axes)
    ] == source_token_axes and all(
        source.placements[axis] == Partial()
        for axis in original_token_axes[len(source_token_axes) :]
    )


def restore_input_mapping(y: Tensor, like: Tensor) -> Tensor:
    """Places the result on the input mapping for the corresponding tokens.

    Args:
        y: Values to redistribute, with tokens in the same global order as
            ``like``. A feed-forward result can have a different feature width.
        like: The input tensor that supplies the destination mapping. When
            the input was token-sharded on a one-axis mesh and ``y`` is now
            replicated, each rank takes its slice using the original input
            shard lengths, even for uneven batches.

    Returns:
        The values of ``y`` on ``like.mapping``. If the mappings already match,
        the caller is responsible for ensuring corresponding shards align.
        A reduce-scatter requires the destination to use its balanced split.

    Raises:
        NotImplementedError: Restoring on a multi-axis mesh would recreate
            token boundaries that the mapping does not record.
    """
    if y.mapping == like.mapping:
        return y
    if not _can_restore_input_mapping(y.mapping, like.mapping):
        raise NotImplementedError(_MULTI_AXIS_RESTORE_ERROR)
    if (
        y.placements == (Replicated(),)
        and like.placements == (Sharded(0),)
        and like.mesh == y.mesh
    ):
        return _slice_tokens_like(y, like)
    return y.to(like.mapping)
