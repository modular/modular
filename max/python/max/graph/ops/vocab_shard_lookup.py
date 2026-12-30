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
"""Op implementation for vocab_shard_lookup."""

from __future__ import annotations

from ..dim import StaticDim
from ..type import TensorType
from ..value import TensorValue, TensorValueLike
from .custom import custom
from .gather import gather
from .unsqueeze import unsqueeze
from .utils import _kernel_resolves
from .validation import assert_same_device

_KERNEL = "vocab_shard_lookup"


def vocab_shard_lookup(
    weight: TensorValueLike,
    indices: TensorValueLike,
    vocab_start: int,
    vocab_end: int,
) -> TensorValue:
    """Looks up embeddings in one shard of a vocabulary.

    ``weight`` holds rows ``[vocab_start, vocab_end)`` of an embedding
    table. An index ``i`` in that range reads row ``i - vocab_start`` of
    ``weight``, and any other index reads a row of zeros, so summing the
    lookups of every shard of the table gives the full lookup.

    Where the device of ``weight`` registers a kernel named
    ``vocab_shard_lookup``, this stages a custom op that runs it, with
    ``vocab_start`` and ``vocab_end`` as parameters. Elsewhere it stages a
    gather and a mask.

    Args:
        weight: The ``[vocab_end - vocab_start, D]`` vocabulary shard.
        indices: The integer token ids, on the device of ``weight``.
        vocab_start: The first vocabulary row ``weight`` holds.
        vocab_end: One past the last vocabulary row ``weight`` holds.

    Returns:
        A tensor of shape ``[*indices.shape, D]`` in the dtype of
        ``weight``.

    Raises:
        ValueError: If ``weight`` is not rank 2, ``indices`` are not
            integers, the two are on different devices, ``vocab_start`` is
            negative, ``vocab_end`` is less than ``vocab_start``, or the
            range does not span the rows of ``weight``.
    """
    weight, indices = TensorValue(weight), TensorValue(indices)
    if weight.rank != 2:
        raise ValueError(
            f"vocab_shard_lookup needs a rank-2 weight, got {weight.shape}"
        )
    if not indices.dtype.is_integral():
        raise ValueError(
            f"vocab_shard_lookup needs integer indices, got {indices.dtype}"
        )
    assert_same_device(weight=weight, indices=indices)
    if not 0 <= vocab_start <= vocab_end:
        raise ValueError(
            "vocab_shard_lookup needs 0 <= vocab_start <= vocab_end, got "
            f"{vocab_start=} and {vocab_end=}"
        )
    rows = weight.shape[0]
    if isinstance(rows, StaticDim) and int(rows) != vocab_end - vocab_start:
        raise ValueError(
            f"vocab_shard_lookup weight has {int(rows)} rows, but "
            f"[{vocab_start}, {vocab_end}) spans {vocab_end - vocab_start}"
        )

    if _kernel_resolves(_KERNEL, [weight.device]):
        return custom(
            _KERNEL,
            weight.device,
            [weight, indices],
            [
                TensorType(
                    weight.dtype,
                    [*indices.shape, weight.shape[1]],
                    weight.device,
                )
            ],
            parameters={"vocab_start": vocab_start, "vocab_end": vocab_end},
        )[0].tensor

    in_range = (indices >= vocab_start) & (indices < vocab_end)
    gathered = gather(weight, (indices - vocab_start) * in_range, axis=0)
    return gathered * unsqueeze(in_range, -1).cast(gathered.dtype)
