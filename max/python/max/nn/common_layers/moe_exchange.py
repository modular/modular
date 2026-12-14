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
"""Feed-forward execution with an explicit activation mapping."""

from __future__ import annotations

from collections.abc import Callable

from max import functional as F
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Partial, Replicated, Sharded

from ._layer_distribution import (
    SupportsInputMapping,
    restore_input_mapping,
    select_input_mapping,
)

__all__ = ["SupportsInputMapping", "moe_forward"]


def moe_forward(
    mlp: SupportsInputMapping,
    h: Tensor,
    *args: object,
    call: Callable[..., Tensor] | None = None,
    **kwargs: object,
) -> Tensor:
    """Runs a feed-forward layer and puts each token's output back on its input ranks.

    The layer can run on a different mapping from the surrounding decoder.
    For example, when two ranks hold the same tokens and the layer can
    process them independently, each rank can compute half the batch.
    Gathering the outputs gives both ranks the full batch for the residual.

    Args:
        mlp: The callable layer that declares which input mappings it accepts.
        h: Hidden states with tokens along dimension 0.
        *args: Additional positional arguments for the forward pass.
        call: Optional callable that runs the forward pass in place of
            ``mlp``. The layer still declares the accepted input mappings.
        **kwargs: Additional keyword arguments for the forward pass.

    Returns:
        Output values on ``h.mapping``. Returning a
        :class:`~max.tensor.sharding.Partial` placement asks the helper
        to sum contributions for the same tokens on that axis. A layer
        with a custom combine performs it in its forward pass and returns
        the resulting mapping.

    Raises:
        TypeError: The layer lacks the input-mapping contract, or its partial
            outputs require a different mesh or a sum over different tokens.
        ValueError: The layer accepts none of the candidate mappings.
        NotImplementedError: The required transfer cannot restore the input's
            token boundaries on a multi-axis mesh.
    """
    target = select_input_mapping(mlp, h.mapping)
    if (
        target == h.mapping
        and h.placements == (Replicated(),)
        and h.mesh.num_devices > 1
    ):
        # On one axis, let each rank compute its share of replicated tokens.
        token_shards = DeviceMapping(h.mesh, (Sharded(0),))
        if mlp.accepts_input_mapping(token_shards):
            target = token_shards
    run = mlp if call is None else call
    y = run(h.to(target), *args, **kwargs)
    if any(isinstance(p, Partial) for p in y.placements):
        if y.mesh != target.mesh or any(
            isinstance(out, Partial) and inp != Replicated()
            for inp, out in zip(target.placements, y.placements, strict=True)
        ):
            raise TypeError(
                "Partial outputs require replicated inputs on their reduction axes"
            )
        if h.placements == (Sharded(0),) and target.placements == (
            Replicated(),
        ):
            # Complete the sum before restoring a potentially uneven split.
            y = y.to(target)
    result = restore_input_mapping(y, h)
    if y.mesh == h.mesh and any(
        size > 1 and out == Sharded(0) and original == Replicated()
        for size, out, original in zip(
            h.mesh.mesh_shape, y.placements, h.placements, strict=True
        )
    ):
        # Gathering token shards can lose the input's symbolic row count.
        return F.rebind(result, [h.shape[0], *result.shape[1:]])
    return result
