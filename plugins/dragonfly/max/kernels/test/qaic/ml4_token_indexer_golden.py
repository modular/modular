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
"""The token-level indexer golden (`glm53_token_indexer_golden.py`) at
Mistral Large 4's two layer kinds: a rope width of 64 (its rope layers) or 0
(its NoPE layers, `dsa.match_nope`: nothing rotates), and the selection read
as request-local positions, which `attention.glm53.mla.sparse` takes.

Positions come from the select's physical-row path through an identity page
table (page `p` to block `p`), so `block * 128 + offset` is the position. A
position is the same number in every sequence, so the physical-row golden's
row-to-sequence map only works for one sequence: `positions_case` takes the
cases with one sequence."""

from __future__ import annotations

import glm53_token_indexer_golden as g
import numpy as np


def set_rope(rope: int) -> None:
    """Sets the rope width every later case is built and checked with."""
    g.ROPE = rope


def positions_case(name: str) -> g.Case:
    """`g.case(name)` whose MLA page table is the identity, so the select
    writes positions; one sequence only."""
    c = g.case(name)
    if c.batch != 1:
        raise ValueError(f"{name}: positions cases take one sequence")
    width = c.mla_lut.shape[1]
    c.mla_lut = c.identity_lut()
    c.mla_blocks = width
    c.row_seq = np.zeros(width * g.PAGE, dtype=np.int64)
    c.row_pos = np.arange(width * g.PAGE, dtype=np.int64)
    return c


def bit_identical(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two arrays hold the same bytes."""
    return a.tobytes() == b.tobytes()
