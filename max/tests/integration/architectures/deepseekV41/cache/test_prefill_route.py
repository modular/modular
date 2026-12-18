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
"""How big a CSA2 call's prefill workspace is, and which path a step takes.

A call's prefill workspace holds ``T + 128 * B`` window slots and, on a
layer with a compressed cache, the lesser of ``512 * T`` and
``PREFILL_COMPRESSED_ROWS`` compressed slots. It depends on the step's shape
alone, so the warmup at the widest chunk allocates the largest one. A step
whose lists could name more compressed slots runs the decode attention.
Everything here traces; nothing compiles.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, cast

import pytest
from max.dtype import DType
from max.graph import AlgebraicDim, DeviceRef, Dim, Graph, TensorType
from max.pipelines.architectures.deepseekV41.layers.attention import (
    _DECODE_MAX_QUERY_TOKENS,
    Attention,
    _use_prefill,
)
from max.pipelines.architectures.deepseekV41.layers.csa2 import (
    PREFILL_COMPRESSED_ROWS,
    call_workspace_rows,
    compressed_slots_bound,
)

_STEPS = [
    # (tokens, batch, the served step)
    (8216, 1, "one chunk"),
    (8216, 2, "two chunks"),
    (8239, 25, "two chunks and 23 decode rows"),
    (16528, 1, "a 16K budget's chunk"),
    (16528, 25, "a 16K chunk and 24 verify requests"),
    (24, 24, "a decode step"),
]


def _rows(tokens: int, batch: int, compressed: bool) -> int:
    window = tokens + 128 * batch
    if not compressed:
        return window
    return window + min(512 * tokens, PREFILL_COMPRESSED_ROWS)


@pytest.mark.parametrize(("tokens", "batch", "what"), _STEPS)
@pytest.mark.parametrize("compressed", [False, True])
def test_static_rows_cap_compressed_slots(
    tokens: int, batch: int, what: str, compressed: bool
) -> None:
    """Static sizes fold to the window slots plus the capped compressed ones."""
    rows = call_workspace_rows(tokens, batch, compressed)
    assert int(rows) == _rows(tokens, batch, compressed), what


def test_symbolic_rows_take_the_lesser_at_runtime() -> None:
    """With symbolic sizes the cap is a ``min`` the runtime evaluates."""
    with Graph("rows", input_types=[]):
        rows = call_workspace_rows(Dim("tokens"), Dim("batch"), True)
        assert isinstance(rows, AlgebraicDim)
        assert "min" in str(rows)
        for t, b in [(8216, 2), (16528, 25), (24, 24)]:
            got = rows.substitute({"tokens": t, "batch": b})
            assert int(got) == _rows(t, b, True), (t, b)


@pytest.mark.parametrize("ratio", [1, 4])
@pytest.mark.parametrize(
    ("tokens", "batch", "longest", "cached", "what"),
    [
        (8216, 1, 8216, 16384, "an 8K chunk at a 16K context"),
        (8216, 2, 4108, 132_000, "two chunks at a 132K context"),
        (16528, 1, 16528, 1 << 19, "a 16K chunk at a 512K context"),
        (8216 + 1792, 449, 8216, 16384, "a chunk and 448 requests x 4 tokens"),
    ],
)
def test_served_steps_fit_the_workspace(
    tokens: int, batch: int, longest: int, cached: int, ratio: int, what: str
) -> None:
    """The steps we serve name no more compressed slots than the cap."""
    named = compressed_slots_bound(tokens, batch, longest, cached, ratio)
    assert named <= PREFILL_COMPRESSED_ROWS, what
    assert named <= 512 * tokens


@pytest.mark.parametrize(
    ("tokens", "batch", "longest", "cached", "what"),
    [
        (16528, 1, 16528, 1 << 20, "a 16K chunk at a 1M context"),
        (8216 + 2048, 2049, 8216, 1 << 20, "a chunk and 2048 decode rows"),
    ],
)
def test_an_oversized_step_runs_the_decode(
    tokens: int, batch: int, longest: int, cached: int, what: str
) -> None:
    """On a ratio-1 layer these steps can name more compressed slots than
    the workspace holds, so they take the decode attention."""
    named = compressed_slots_bound(tokens, batch, longest, cached, 1)
    assert named > PREFILL_COMPRESSED_ROWS, what


class _Layer:
    """Stands in for an attention layer: its sizing reads only the ratio."""

    _layer_ratio = Attention._layer_ratio

    def __init__(self, ratio: int) -> None:
        self.compress_ratio = ratio


# A window-only layer still gets a placeholder compressed leaf.
_LEAF: Any = object()


@pytest.mark.parametrize("ratio", [0, 1, 4])
def test_prefill_steps_fit_the_layer_workspace(ratio: int) -> None:
    """Every step the flag sends to the prefill names no more slots than the
    layer's own workspace rows: ``T + 128 * B`` window slots and, on a
    compressed layer, the bound the flag checks."""
    layer = cast(Attention, _Layer(ratio))
    steps = itertools.product(
        [9, 512, 8216, 8216 + 1792, 16528],  # tokens
        [1, 2, 25, 449],  # requests
        [9, 4108, 8216, 16528],  # the longest request's tokens
        [0, 16384, 132_000, 1 << 20],  # the longest cached context
    )
    checked = 0
    for tokens, batch, longest, cached in steps:
        if longest > tokens or tokens - longest < batch - 1:
            continue
        rows = int(Attention._workspace_rows(layer, _LEAF, tokens, batch))
        named = tokens + 128 * batch
        fits = longest > _DECODE_MAX_QUERY_TOKENS
        if ratio:
            bound = compressed_slots_bound(
                tokens, batch, longest, cached, ratio
            )
            fits = fits and bound <= PREFILL_COMPRESSED_ROWS
            named += bound
        if fits:
            assert named <= rows, (tokens, batch, longest, cached)
            checked += 1
    assert checked


def _trace_flag(ratio: int | None) -> str:
    cpu = DeviceRef.CPU()
    scalar = TensorType(DType.int64, [], cpu)
    with Graph("flag", input_types=[scalar] * 4) as graph:
        tokens, batch, longest, cached = (v.tensor for v in graph.inputs)
        flag = _use_prefill(tokens, batch, longest, cached, ratio)
        assert flag.dtype == DType.bool
        graph.output(flag)
    return str(graph)


def _flag_ops(ratio: int | None) -> set[str]:
    """Returns the ``rmo`` ops the traced flag prints."""
    return set(re.findall(r"\b(rmo\.[a-z_]+)", _trace_flag(ratio)))


def test_flag_checks_the_bound_on_a_compressed_layer() -> None:
    """A compressed layer's flag also compares the bound with the cap."""
    ops = _flag_ops(4)
    # rmo.div is the floor division's integer divide.
    assert {"rmo.greater", "rmo.min", "rmo.div", "rmo.and"} <= ops, ops


def test_flag_reads_the_query_length_alone_without_compressed_slots() -> None:
    """A window-only layer's flag compares the longest query with 8 alone."""
    assert _flag_ops(None) == {"rmo.greater"}
