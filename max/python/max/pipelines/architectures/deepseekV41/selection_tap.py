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
"""A capture-only tap of the paired layers' top-k selections.

A V4.1 DFly2 drafter pairs with the target's selecting layers and reads
each one's top-k selection. The selection is what
:meth:`~.layers.block.DecoderLayer._attention` already produces -- the
indexer's ``comp_indices``, the entry ids of the selected compressed
groups, on the rows the layer ran on: each rank's shard under data
parallelism, the kept rows under replay -- so the tap only records it:
no op is added, and with no consumer registered the plain and DSpark
paths run exactly as before.
"""

from __future__ import annotations

from collections.abc import Sequence

from .layers.block import SELECTING_GROUPS, DecoderLayer

__all__ = [
    "paired_layers",
]


def paired_layers(
    layers: Sequence[DecoderLayer], kv_layers: Sequence[int]
) -> tuple[DecoderLayer, ...]:
    """Returns each paired target layer, in drafter-layer order.

    A DFly2 drafter's plan names its paired layers by their target ids;
    only the selecting layers publish a top-k selection, and a draft
    row reads ratio-1 entries from compressed slot 0, so a paired layer
    outside that set, at another ratio or on another slot is a config
    error.

    Raises:
        ValueError: If a paired layer is out of range, selects nothing,
            selects at a ratio other than 1, reads a compressed slot
            other than 0, or is paired twice.
    """
    by_id = {layer.layer_id: layer for layer in layers}
    paired = []
    for layer_id in kv_layers:
        if layer_id not in by_id:
            raise ValueError(
                f"no layer {layer_id} in a {len(layers)}-layer trunk"
            )
        layer = by_id[layer_id]
        if layer.group not in SELECTING_GROUPS:
            raise ValueError(
                f"layer {layer_id} is a {layer.group} layer, which"
                " publishes no top-k selection"
            )
        if layer.compress_ratio != 1:
            raise ValueError(
                f"layer {layer_id} selects at ratio {layer.compress_ratio},"
                " but a draft row reads ratio-1 entries"
            )
        if layer.plan.slots[layer.plan.comp] != 0:
            raise ValueError(
                f"layer {layer_id} reads compressed slot"
                f" {layer.plan.slots[layer.plan.comp]}, but a draft row"
                " reads slot 0"
            )
        if layer in paired:
            raise ValueError(f"layer {layer_id} is paired twice")
        paired.append(layer)
    return tuple(paired)
