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
"""Driver-buffer helpers shared by the FLUX.2 executors' host loops."""

from __future__ import annotations

from max.driver import Buffer
from max.tensor import Tensor


def repeat_per_image(buffer: Buffer, num_images: int) -> Buffer:
    """Repeat a one-row buffer to ``num_images`` rows on its device."""
    if num_images == 1:
        return buffer
    if buffer.shape[0] != 1:
        raise ValueError(
            f"Expected a buffer with one row, got shape {buffer.shape}."
        )
    repeated = Buffer(
        shape=(num_images, *buffer.shape[1:]),
        dtype=buffer.dtype,
        device=buffer.device,
    )
    if buffer.num_elements == 0:
        return repeated
    # MAX takes one index per axis.
    rest = (slice(None),) * (buffer.rank - 1)
    for row in range(num_images):
        repeated[(slice(row, row + 1), *rest)].inplace_copy_from(buffer)
    return repeated


def as_buffer(out: object) -> Buffer:
    """Unwrap a compiled callable's output into a driver ``Buffer``.

    ``Module.compile`` returns a ``CompiledCallable`` whose outputs are
    ``Tensor``s; the executors' host loops work in ``Buffer``s, so unwrap
    the single output here.  A 1-tuple return (single-output Modules) is
    flattened; a raw ``Buffer`` passes through.
    """
    if isinstance(out, tuple) and len(out) == 1:
        out = out[0]
    if isinstance(out, Tensor):
        return out.driver_tensor
    if isinstance(out, Buffer):
        return out
    raise TypeError(f"Unexpected compiled output type: {type(out)!r}")
