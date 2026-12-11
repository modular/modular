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
"""Static KV pages: fixed page extents for a static-shape backend.

Without static pages the page dims stay symbolic and the pool follows the
budget. With them, the graph inputs declare the pool and lookup table as
static dims, the Jenga manager allocates and stages exactly those extents,
and an export records what the engine needs to plan the same pool.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from max._artifact.export import pipeline_kv_cache
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Dim, SymbolicDim, TensorType
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    KVCacheParams,
    KVCacheQuantizationConfig,
    MHAKVCacheParams,
    MLAKVCacheParams,
    MultiKVCacheParams,
    StaticKVPages,
)
from max.nn.kv_cache.utils import padded_lut_cols
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.kv_cache import JengaKVCacheManager
from max.pipelines.lib.shape_dispatch import pin_static_dims
from max.pipelines.modeling.types import RequestID

PAGE_SIZE = 128
TABLE_PAGES = 4
HUGE_BLOCKS = 9
BUDGET = 1 << 30
MAX_BATCH = 2

_FIXTURE = "static_kv_pages.json"
_CHECKED_IN_FIXTURE = Path("max/tests/tests/kv_cache/testdata") / _FIXTURE
"""The checked-in copy the engine's fixed-plan test parses."""


def _mha(
    num_layers: int, head_dim: int, window: int | None
) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        num_layers=num_layers,
        n_kv_heads=2,
        head_dim=head_dim,
        page_size=PAGE_SIZE,
        devices=[DeviceRef.CPU()],
        window_size=window,
    )


def _mla() -> MLAKVCacheParams:
    return MLAKVCacheParams(
        dtype=DType.bfloat16,
        num_layers=2,
        head_dim=576,
        num_q_heads=16,
        page_size=PAGE_SIZE,
        devices=[DeviceRef.CPU()],
    )


def _hybrid() -> MultiKVCacheParams:
    """A sliding plus full tree, as Gemma 4 builds it."""
    return MultiKVCacheParams.from_params(
        {
            "sliding_attention": _mha(5, 256, 1024),
            "full_attention": _mha(1, 512, None),
        }
    )


def _static(params: MultiKVCacheParams) -> MultiKVCacheParams:
    """Fixes every child to one pool of ``HUGE_BLOCKS`` packed huge blocks."""
    leaves = params.leaves()
    huge = math.lcm(*(leaf.bytes_per_page for leaf in leaves.values()))
    children = {}
    for key, child in params.children.items():
        assert isinstance(child, KVCacheParams)
        ratio = huge // leaves[child.leaf_id(f"{key}.")].bytes_per_page
        children[key] = dataclasses.replace(
            child,
            static_pages=StaticKVPages(
                lookup_table_pages=TABLE_PAGES,
                pool_pages=ratio * HUGE_BLOCKS,
            ),
        )
    return MultiKVCacheParams.from_params(children)


_Entry = KVCacheInputsPerDevice[TensorType, BufferType]


def _entries(types: object) -> list[tuple[str, _Entry]]:
    """Returns each (namespace, per-device KV input) in the tree."""
    if isinstance(types, Mapping):
        return [
            (f"{key}_{ns}", entry)
            for key, child in types.items()
            for ns, entry in _entries(child)
        ]
    assert isinstance(types, tuple)
    entries: list[tuple[str, _Entry]] = []
    for entry in types:
        assert isinstance(entry, KVCacheInputsPerDevice)
        entries.append(("", entry))
    return entries


def _kv_shapes(entry: _Entry) -> tuple[list[Dim], list[Dim], list[Dim]]:
    return (
        list(entry.kv_blocks.shape),
        list(entry.cache_lengths.shape),
        list(entry.lookup_table.shape),
    )


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(_hybrid(), id="sliding-plus-full"),
        pytest.param(_mla(), id="mla"),
    ],
)
def test_default_page_dims_stay_symbolic(
    params: KVCacheParams | MultiKVCacheParams,
) -> None:
    """Without static pages the inputs keep the names the pool binds."""
    for ns, entry in _entries(params.get_symbolic_inputs()):
        blocks, lengths, table = _kv_shapes(entry)
        assert blocks[0] == SymbolicDim(f"{ns}total_num_pages")
        assert lengths == [SymbolicDim("replica_0_batch_size")]
        assert table == [
            SymbolicDim("replica_0_batch_size"),
            SymbolicDim(f"replica_0_{ns}max_num_pages"),
        ]
    for leaf in params.leaves().values():
        assert leaf.num_pages is None
        shapes = leaf.staged_input_shapes(2, 3)
        assert shapes[leaf.leaf_id][0] == (2, padded_lut_cols(3))


def test_static_pages_fix_the_page_dims() -> None:
    """Static pages fix the pool and table, and the batch is fixed by name."""
    params = _static(_hybrid())
    types = params.get_symbolic_inputs()
    pools = {}
    for ns, entry in _entries(types):
        blocks, lengths, table = _kv_shapes(entry)
        child = params.children[ns.removesuffix("_")]
        assert isinstance(child, KVCacheParams)
        assert child.static_pages is not None
        assert int(blocks[0]) == child.static_pages.pool_pages
        pools[ns] = int(blocks[0])
        assert lengths == [SymbolicDim("replica_0_batch_size")]
        assert table[0] == SymbolicDim("replica_0_batch_size")
        assert int(table[1]) == TABLE_PAGES
    # Leaves with different page bytes hold different page counts of one pool.
    assert len(set(pools.values())) == 2

    for _, entry in _entries(
        pin_static_dims(types, {"replica_0_batch_size": 4})
    ):
        blocks, lengths, table = _kv_shapes(entry)
        assert not any(
            isinstance(d, SymbolicDim) for d in (*blocks, *lengths, *table)
        )
        assert int(lengths[0]) == int(table[0]) == 4


def test_jenga_allocates_and_stages_the_static_extents() -> None:
    """The runtime inputs match the extents the graph declared."""
    params = _static(_hybrid())
    assert (
        JengaKVCacheManager.max_seq_len_fitting_in_cache(params, BUDGET)
        == TABLE_PAGES * PAGE_SIZE
    )
    manager = JengaKVCacheManager.create(
        params=params,
        available_bytes=BUDGET,
        max_batch_size=MAX_BATCH,
        max_seq_len=TABLE_PAGES * PAGE_SIZE,
    )
    ctx = TextContext(
        request_id=RequestID(),
        max_length=TABLE_PAGES * PAGE_SIZE,
        tokens=TokenBuffer(np.ones(200, dtype=np.int64)),
    )
    manager.claim(ctx)
    manager.alloc(ctx)
    inputs = manager.runtime_inputs([[ctx]])
    assert isinstance(inputs, Mapping)
    for key, child in params.children.items():
        assert isinstance(child, KVCacheParams)
        assert child.static_pages is not None
        per_device = inputs[key]
        assert isinstance(per_device, tuple)
        (entry,) = per_device
        assert isinstance(entry, KVCacheInputsPerDevice)
        assert entry.kv_blocks.shape[0] == child.static_pages.pool_pages
        assert tuple(entry.lookup_table.shape) == (1, TABLE_PAGES)


def test_static_table_refuses_a_longer_max_seq_len() -> None:
    with pytest.raises(ValueError, match="fixed at 4"):
        JengaKVCacheManager.create(
            params=_static(_hybrid()),
            available_bytes=BUDGET,
            max_batch_size=MAX_BATCH,
            max_seq_len=TABLE_PAGES * PAGE_SIZE + 1,
        )


def test_static_pool_must_fit_the_budget() -> None:
    params = _static(_hybrid())
    huge = math.lcm(*(leaf.bytes_per_page for leaf in params.leaves().values()))
    with pytest.raises(ValueError, match="static pool needs 9 huge blocks"):
        JengaKVCacheManager.create(
            params=params,
            available_bytes=(HUGE_BLOCKS - 1) * huge,
            max_batch_size=MAX_BATCH,
            max_seq_len=TABLE_PAGES * PAGE_SIZE,
        )


def test_every_leaf_has_static_pages_or_none() -> None:
    plain = _hybrid()
    static = _static(plain)
    mixed = MultiKVCacheParams.from_params(
        {
            "sliding_attention": static.children["sliding_attention"],
            "full_attention": plain.children["full_attention"],
        }
    )
    with pytest.raises(ValueError, match="every leaf"):
        JengaKVCacheManager.create(
            params=mixed,
            available_bytes=BUDGET,
            max_batch_size=MAX_BATCH,
            max_seq_len=TABLE_PAGES * PAGE_SIZE,
        )


def test_static_pages_refuse_a_quantized_cache() -> None:
    with pytest.raises(ValueError, match="scale pages"):
        MHAKVCacheParams(
            dtype=DType.float8_e4m3fn,
            num_layers=1,
            n_kv_heads=2,
            head_dim=256,
            page_size=PAGE_SIZE,
            devices=[DeviceRef.CPU()],
            kvcache_quant_config=KVCacheQuantizationConfig(
                scale_dtype=DType.float32, quantization_granularity=64
            ),
            static_pages=StaticKVPages(lookup_table_pages=4, pool_pages=8),
        )


def test_export_records_static_pages_as_it_records_symbolic_ones() -> None:
    """The artifact's KV component does not change: the engine reads the
    fixed extents from the graphs' input layouts."""
    plain = pipeline_kv_cache(_hybrid())
    static = pipeline_kv_cache(_static(_hybrid()))
    assert static.__serialize__() == plain.__serialize__()


def test_the_engine_fixture_matches_the_static_export() -> None:
    """Writes what the engine reads for a pool of static pages.

    The fixture holds the export's KV component, each cache's block count
    and lookup width as its graph inputs declare them, and the pool bytes
    the Jenga manager allocates. The engine's fixed-plan test parses the
    checked-in copy and plans the same pool from it. The test writes the
    fixture to ``TEST_UNDECLARED_OUTPUTS_DIR`` and fails when the checked-in
    copy differs.
    """
    params = _static(_hybrid())
    blocks: dict[str, int] = {}
    widths: dict[str, int] = {}
    for ns, entry in _entries(params.get_symbolic_inputs()):
        blocks[ns.removesuffix("_")] = int(entry.kv_blocks.shape[0])
        widths[ns.removesuffix("_")] = int(entry.lookup_table.shape[1])
    layout = pipeline_kv_cache(params)
    assert [cache.name for cache in layout.caches] == list(blocks)
    max_seq_len = TABLE_PAGES * PAGE_SIZE
    fixture = {
        "kv_cache": dict(layout.__serialize__()),
        "kv_blocks": blocks,
        "lookup_table_width": widths,
        "max_batch_size": MAX_BATCH,
        "max_seq_len": max_seq_len,
        "pool_bytes": JengaKVCacheManager.memory_size(
            params, BUDGET, MAX_BATCH, max_seq_len
        ),
    }
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    out = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if out is not None:
        (Path(out) / _FIXTURE).write_text(text)
    assert text == _CHECKED_IN_FIXTURE.read_text(), (
        "the checked-in fixture drifted from this export; copy this test's"
        " TEST_UNDECLARED_OUTPUTS_DIR copy over it"
    )
