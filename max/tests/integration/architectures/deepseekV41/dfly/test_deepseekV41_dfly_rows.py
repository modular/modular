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
"""CPU surface checks of the V4.1 DFly2 drafter's config block and rows.

The config block is parsed from the checkpoint card and narrowed to the
served drafter; the mixed and context row builders trace to 640 keys
per block row and refuse widths the leaves cannot hold. The anchor-bound
and per-request-pages cases run eagerly under the ``fallback-internal``
executor, and the warm store's ``MAX_EAGER_ALLOW_LAZY_COMPILE=0`` keeps
them from compiling.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from dfly_test_support import FixtureWidths, cached_leaf
from max.driver import CPU
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn.common_layers.kv_cache import PagedCacheValues as EagerCacheValues
from max.nn.kv_cache import PagedCacheValues
from max.pipelines.architectures.deepseekV41.dfly import (
    V41DFlyConfig,
    context_rows,
    draft_config,
    draft_context_rows,
    draft_index_rows,
    draft_plan,
    mixed_index_rows,
)
from max.pipelines.architectures.deepseekV41.interface import (
    PAGE_SIZE,
    V41Config,
    build_kv_params,
)
from max.pipelines.architectures.deepseekV41.layers.csa2 import (
    MAX_COMPRESSED,
    WINDOW_ENTRIES,
)
from max.pipelines.architectures.deepseekV41.model_config import (
    DeepseekV41Config,
    RoutedExpertFormat,
)
from max.pipelines.lib import KVCacheConfig
from max.tensor import Tensor, default_device

WIDTH = 6  # the served block: one anchor and five draft tokens
WINDOW_LAYERS = 2  # layers sharing the window leaf
WINDOW_LAYER = 1  # the drafter's paired layer inside that leaf
WINDOW_SLOTS = 4  # records per window page
COMP_SLOTS = 4  # records per compressed page
ROW_WIDTH = MAX_COMPRESSED + WINDOW_ENTRIES

CARD_PATH = Path(__file__).parent / "testdata" / "config.json"


def _card_block() -> dict[str, object]:
    """The shipped drafter's ``dfly_config`` block, off its real card."""
    card = json.loads(CARD_PATH.read_text())
    block = card["dfly_config"]
    assert isinstance(block, dict)
    return block


CARD_DFLY = _card_block()


def _checkpoint(block: dict[str, object]) -> SimpleNamespace:
    """A checkpoint config carrying ``block`` as its ``dfly_config``."""
    return SimpleNamespace(dfly_config=block)


def _leaf(
    blocks: BufferValue,
    *,
    table: np.ndarray,
    lengths: TensorValue,
    cpu: DeviceRef,
) -> PagedCacheValues:
    """One paged leaf over ``blocks``, with ``table`` as its page table."""
    return cached_leaf(
        blocks, lengths, ops.constant(table.tolist(), DType.int64, cpu), cpu
    )


def _tables(
    anchors: list[int], batch: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Page tables with a distinct block per (request, page), and shapes."""
    pages = max(-(-(a + WIDTH) // WINDOW_SLOTS) for a in anchors)
    window = np.array(
        [[100 * r + p for p in range(pages)] for r in range(batch)], np.int64
    )
    comp = np.array(
        [[1000 + 100 * r + p for p in range(pages)] for r in range(batch)],
        np.int64,
    )
    window_shape = (
        int(window.max()) + 1,
        1,
        WINDOW_LAYERS,
        WINDOW_SLOTS,
        1,
        528,
    )
    comp_shape = (int(comp.max()) + 1, 1, 1, COMP_SLOTS, 1, 288)
    return window, comp, window_shape, comp_shape


def test_both_row_lists_trace_to_640_keys_per_block_row() -> None:
    """Each builder traces to one int32 list of 640 slots per block row."""
    batch, columns = 2, 3
    window, comp, window_shape, comp_shape = _tables([200, 5], batch)
    cpu = DeviceRef.CPU()
    inputs: list[TensorType | BufferType] = [
        TensorType(DType.int32, [batch, columns], cpu),
        TensorType(DType.int64, [batch], cpu),
        BufferType(DType.uint8, list(window_shape), cpu),
        BufferType(DType.uint8, list(comp_shape), cpu),
    ]
    with Graph("dfly_rows_trace", input_types=inputs) as g:
        selected, anchor = g.inputs[0].tensor, g.inputs[1].tensor
        window_leaf = _leaf(
            g.inputs[2].buffer, table=window, lengths=anchor, cpu=cpu
        )
        comp_leaf = _leaf(
            g.inputs[3].buffer, table=comp, lengths=anchor, cpu=cpu
        )
        for build in (mixed_index_rows, context_rows):
            rows = build(
                selected,
                window_leaf,
                comp_leaf,
                anchor,
                window_layer=WINDOW_LAYER,
                comp_layer=0,
                width=WIDTH,
            )
            assert rows.dtype == DType.int32
            assert [int(d) for d in rows.shape] == [batch * WIDTH, ROW_WIDTH]


def _slot(
    table: np.ndarray, layers: int, layer: int, slots: int, entry: int
) -> int:
    """The absolute slot of logical entry ``entry``, per the leaf contract."""
    return int((table[entry // slots] * layers + layer) * slots + entry % slots)


def _expected(
    anchors: list[int],
    selections: np.ndarray,
    window: np.ndarray,
    comp: np.ndarray,
    *,
    context: bool = False,
) -> np.ndarray:
    """The row of each block row, as the row builders document.

    A selection is kept through the position before the anchor. The mixed
    window ends at ``anchor + width - 1``, the context window at
    ``anchor - 1``; every row of a request carries the same list.
    """
    out = np.full((len(anchors) * WIDTH, ROW_WIDTH), -1, np.int64)
    for r, anchor in enumerate(anchors):
        row = out[r * WIDTH]
        for column, closing in enumerate(selections[r]):
            if 0 <= closing < anchor:
                row[column] = _slot(comp[r], 1, 0, COMP_SLOTS, int(closing))
        for i in range(WINDOW_ENTRIES):
            entry = anchor - 1 - i if context else anchor + WIDTH - 1 - i
            if entry >= 0:
                row[MAX_COMPRESSED + i] = _slot(
                    window[r], WINDOW_LAYERS, WINDOW_LAYER, WINDOW_SLOTS, entry
                )
        out[r * WIDTH : (r + 1) * WIDTH] = row
    return out


def _tensor(array: np.ndarray) -> Tensor:
    return Tensor.from_dlpack(np.ascontiguousarray(array))


def _eager_leaf(
    shape: tuple[int, ...], table: np.ndarray, lengths: np.ndarray
) -> EagerCacheValues:
    return EagerCacheValues(
        kv_blocks=_tensor(np.zeros(shape, np.uint8)),
        cache_lengths=_tensor(lengths),
        lookup_table=_tensor(table),
        max_prompt_length=_tensor(np.array(1, np.int64)),
        max_cache_length=_tensor(np.array(1, np.int64)),
        page_stride=_tensor(np.array([-1], np.int64)),
    )


def _eager_rows(
    anchors: list[int], selections: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Both row lists over leaves holding ``anchor + width`` tokens, run
    eagerly; returns them and the page tables."""
    window, comp, window_shape, comp_shape = _tables(anchors, len(anchors))
    lengths = np.array([a + WIDTH for a in anchors], np.int64)
    with default_device(CPU()):
        window_leaf = _eager_leaf(window_shape, window, lengths)
        comp_leaf = _eager_leaf(comp_shape, comp, lengths)
        selected = _tensor(selections.astype(np.int32))
        anchor = _tensor(np.array(anchors, np.int64))
        built = [
            build(
                selected,
                window_leaf,
                comp_leaf,
                anchor,
                window_layer=WINDOW_LAYER,
                comp_layer=0,
                width=WIDTH,
            ).to_numpy()
            for build in (draft_index_rows, draft_context_rows)
        ]
    return built[0], built[1], window, comp


def test_a_selection_at_or_past_the_anchor_is_dropped() -> None:
    """A selection naming the block's own positions reads nothing.

    The anchor sits at 200, so 200 and 205 are the block's rows: both
    lists drop them and keep 199, the last committed position.
    """
    selections = np.array([[200, 205, 199]], np.int32)
    rows, context, window, comp = _eager_rows([200], selections)
    np.testing.assert_array_equal(
        rows, _expected([200], selections, window, comp)
    )
    np.testing.assert_array_equal(
        context, _expected([200], selections, window, comp, context=True)
    )
    for built in (rows, context):
        assert (built[0, :2] == -1).all()
        assert built[0, 2] == _slot(comp[0], 1, 0, COMP_SLOTS, 199)


def test_each_request_reads_its_own_anchor_and_pages() -> None:
    """Two requests with unequal anchors build their rows apart: each
    bounds its selection by its own anchor and reads its own pages."""
    selections = np.array([[3, 70, 200], [0, 3, 5]], np.int32)
    rows, context, window, comp = _eager_rows([200, 5], selections)
    np.testing.assert_array_equal(
        rows, _expected([200, 5], selections, window, comp)
    )
    np.testing.assert_array_equal(
        context, _expected([200, 5], selections, window, comp, context=True)
    )
    assert rows[WIDTH, 1] == _slot(comp[1], 1, 0, COMP_SLOTS, 3)
    assert rows[WIDTH, 2] == -1
    first = set(rows[0][rows[0] >= 0].tolist())
    assert first.isdisjoint(rows[WIDTH][rows[WIDTH] >= 0].tolist())


def test_a_selection_wider_than_the_compressed_leaf_is_refused() -> None:
    """The row has 512 selection columns; a wider tap cannot be padded."""
    cpu = DeviceRef.CPU()
    _, _, window_shape, comp_shape = _tables([200], 1)
    inputs: list[TensorType | BufferType] = [
        TensorType(DType.int32, [1, MAX_COMPRESSED + 1], cpu),
        TensorType(DType.int64, [1], cpu),
        TensorType(DType.int64, [1], cpu),
        BufferType(DType.uint8, list(window_shape), cpu),
        BufferType(DType.uint8, list(comp_shape), cpu),
    ]
    window = np.array([[100]], np.int64)
    comp = np.array([[1000]], np.int64)
    with Graph("dfly_rows_wide", input_types=inputs) as g:
        selected, anchor, lengths = (
            g.inputs[0].tensor,
            g.inputs[1].tensor,
            g.inputs[2].tensor,
        )
        with pytest.raises(ValueError, match=str(MAX_COMPRESSED)):
            mixed_index_rows(
                selected,
                _leaf(
                    g.inputs[3].buffer, table=window, lengths=lengths, cpu=cpu
                ),
                _leaf(g.inputs[4].buffer, table=comp, lengths=lengths, cpu=cpu),
                anchor,
                window_layer=WINDOW_LAYER,
                comp_layer=0,
                width=WIDTH,
            )


def test_a_missing_field_is_refused_by_name() -> None:
    """A checkpoint that leaves out a field is refused, naming the field
    and its block, top level or nested."""
    without_size = {k: v for k, v in CARD_DFLY.items() if k != "block_size"}
    with pytest.raises(ValueError, match="block_size in its dfly_config "):
        V41DFlyConfig.from_hf(_checkpoint(without_size), routed_experts=128)
    attentive = CARD_DFLY["attentive_correction"]
    assert isinstance(attentive, dict)
    without_slots = {
        **CARD_DFLY,
        "attentive_correction": {
            k: v for k, v in attentive.items() if k != "max_block_slots"
        },
    }
    with pytest.raises(
        ValueError,
        match=re.escape(
            "max_block_slots in its dfly_config.attentive_correction "
        ),
    ):
        V41DFlyConfig.from_hf(_checkpoint(without_slots), routed_experts=128)


def test_a_declared_top_k_other_than_three_is_refused() -> None:
    """Six experts per token routes silently wrongly against 128 gate rows."""
    with pytest.raises(ValueError, match="num_experts_per_tok 3"):
        V41DFlyConfig.from_hf(
            _checkpoint({**CARD_DFLY, "num_experts_per_tok": 6}),
            routed_experts=128,
        )


def _target_config(*, experts: int, per_tok: int) -> DeepseekV41Config:
    """A target config that misstates the MoE the way the drafter's does."""
    interface = V41Config.from_hf(
        FixtureWidths(
            hidden=512,
            heads=2,
            q_lora=64,
            o_groups=2,
            o_lora=64,
            moe=128,
            experts=experts,
            top_k=per_tok,
        ).text()
    )
    return DeepseekV41Config(
        dtype=DType.bfloat16,
        kv_params=build_kv_params(
            interface,
            KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
            [DeviceRef.CPU()],
        ),
        devices=[DeviceRef.CPU()],
        max_seq_len=1024,
        num_hidden_layers=4,
        compress_ratios=[0, 1, 1, 0],
        n_routed_experts=experts,
        num_experts_per_tok=per_tok,
        dspark_n_routed_experts=experts,
        dspark_num_experts_per_tok=per_tok,
        dspark_target_layer_ids=[1, 2, 3],
        index_topk=512,
    )


def test_draft_config_takes_the_gate_row_count_and_pins_the_top_k() -> None:
    """A config claiming 384/6 with 128 gate rows narrows to 128/3, BF16."""
    target = _target_config(experts=384, per_tok=6)
    assert (target.n_routed_experts, target.num_experts_per_tok) == (384, 6)
    dfly = V41DFlyConfig.from_hf(_checkpoint(CARD_DFLY), routed_experts=128)
    narrowed = draft_config(target, dfly, num_draft_tokens=WIDTH - 1)
    assert (
        narrowed.n_routed_experts,
        narrowed.num_experts_per_tok,
    ) == (128, 3)
    assert (
        narrowed.dspark_n_routed_experts,
        narrowed.dspark_num_experts_per_tok,
    ) == (128, 3)
    assert narrowed.num_hidden_layers == 3
    assert narrowed.compress_ratios == [1, 1, 1]
    assert narrowed.index_topk == 512
    assert narrowed.dtype == DType.bfloat16
    assert narrowed.quantization_encoding == "bfloat16"
    assert narrowed.routed_expert_format is RoutedExpertFormat.MXFP4


def test_a_kv_and_index_layer_mismatch_is_refused() -> None:
    """The drafter's layers pair one-for-one, so the two lists must agree."""
    dfly = V41DFlyConfig.from_hf(
        _checkpoint({**CARD_DFLY, "target_index_layers": [28, 32]}),
        routed_experts=128,
    )
    with pytest.raises(ValueError, match="one-for-one"):
        draft_plan(dfly, WIDTH - 1)


def test_a_block_outside_the_window_is_refused() -> None:
    """The rows read a 128-entry window, so a zero-width block, the
    boundary the window guard refuses, cannot build them."""
    width = 0
    cpu = DeviceRef.CPU()
    window = np.array([[100]], np.int64)
    comp = np.array([[1000]], np.int64)
    window_shape = (101, 1, WINDOW_LAYERS, WINDOW_SLOTS, 1, 528)
    comp_shape = (1001, 1, 1, COMP_SLOTS, 1, 288)
    inputs: list[TensorType | BufferType] = [
        TensorType(DType.int32, [1, 2], cpu),
        TensorType(DType.int64, [1], cpu),
        BufferType(DType.uint8, list(window_shape), cpu),
        BufferType(DType.uint8, list(comp_shape), cpu),
    ]
    with Graph("dfly_rows_fit", input_types=inputs) as g:
        selected, lengths = g.inputs[0].tensor, g.inputs[1].tensor
        with pytest.raises(ValueError, match="does not fit the"):
            mixed_index_rows(
                selected,
                _leaf(
                    g.inputs[2].buffer, table=window, lengths=lengths, cpu=cpu
                ),
                _leaf(g.inputs[3].buffer, table=comp, lengths=lengths, cpu=cpu),
                lengths,
                window_layer=WINDOW_LAYER,
                comp_layer=0,
                width=width,
            )
        with pytest.raises(ValueError, match="does not fit the"):
            context_rows(
                selected,
                _leaf(
                    g.inputs[2].buffer, table=window, lengths=lengths, cpu=cpu
                ),
                _leaf(g.inputs[3].buffer, table=comp, lengths=lengths, cpu=cpu),
                lengths,
                window_layer=WINDOW_LAYER,
                comp_layer=0,
                width=width,
            )
