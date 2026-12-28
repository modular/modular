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

"""MXINT8 KV scale block size shared by the Dragonfly host code and tests.

Mirrors ``mxint8_block[head_dim]()`` in the QAIC ``rope_split_store.mojo``,
which the write and FA read kernels use to address the paged fp16 scale ring.
The host scale-buffer granularity must equal the kernel block, or the ring is
overrun at depth.
"""

from __future__ import annotations

import math

MXINT8_BLOCK_MAX = 128
"""Widest MXINT8 scale block, in head-dim elements."""


def mxint8_block(head_dim: int) -> int:
    """Returns the MXINT8 scale block for a ``head_dim``-wide KV row.

    The block is ``gcd(MXINT8_BLOCK_MAX, head_dim)``, so it always divides the
    row: 128 for head dims 256 and 512, 64 for a 576-wide MLA latent row.

    Args:
        head_dim: Width of one KV head row, in elements.

    Returns:
        The number of head-dim elements covered by one fp16 scale.
    """
    return math.gcd(MXINT8_BLOCK_MAX, head_dim)
