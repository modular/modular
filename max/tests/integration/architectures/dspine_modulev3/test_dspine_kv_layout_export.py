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
"""Pins the KV layout a DSpine export records for the engine.

The layout comes from the export's own producer, ``pipeline_kv_cache``,
over the fused pairing's KV tree, so the fixture under the ``testdata``
package beside this test is generated rather than written by hand; the test
fails when the checked-in copy drifts from the export, and the engine's own
layout test reads the same copy. The test writes it to
``TEST_UNDECLARED_OUTPUTS_DIR`` named ``dspine_tiny_tp1_kv_layout.json``
for extraction.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from block_pair_fixtures import (
    MAX_LENGTH,
    pipeline_config,
    tiny_draft_hf_config,
)
from fixture import HEAD_DIM, KV_HEADS, L, T
from max._artifact.export import pipeline_kv_cache
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodeArchConfig,
    spec_decode_architecture,
)
from max.pipelines.speculative import SpeculativeConfig

WIDTH = T - 1
"""The checkpoint's drafted slots, which an export must record in full."""

_LAYOUT_FILE = "dspine_tiny_tp1_kv_layout.json"

_CHECKED_IN_LAYOUT = Path(
    "max/tests/integration/architectures/dspine_modulev3/testdata/"
    "dspine_tiny_tp1_kv_layout.json"
)
"""The checked-in copy of the fixture the engine's layout test parses."""


def export_kv_layout() -> dict[str, object]:
    """Returns the ``kv_cache`` component a DSpine export records."""
    draft_hf = tiny_draft_hf_config()
    draft_name = draft_hf.architectures[0]
    pipeline = pipeline_config(
        draft_name,
        draft_hf,
        SpeculativeConfig(
            speculative_method="dspine", num_speculative_tokens=WIDTH
        ),
    )
    # The export builds a copy with this set; the mock's is a property.
    vars(pipeline)["artifact_export"] = True
    fused = spec_decode_architecture(
        pipeline.models.main_architecture_name,
        "dspine",
        draft_name,
        prefer_module_v3=pipeline.runtime.prefer_module_v3,
    )
    assert fused is not None
    config = SpecDecodeArchConfig.initialize(pipeline, max_seq_len=MAX_LENGTH)
    layout = pipeline_kv_cache(config.get_kv_params())
    return dict(layout.__serialize__())


def _cache(layout: dict[str, object], name: str) -> dict[str, object]:
    caches = layout["caches"]
    assert isinstance(caches, list)
    for cache in caches:
        assert isinstance(cache, dict)
        if cache["name"] == name:
            return cache
    raise AssertionError(f"the export records no {name!r} cache")


def test_the_export_records_the_draft_blocks_cache() -> None:
    layout = export_kv_layout()
    caches = layout["caches"]
    assert isinstance(caches, list)
    # The graph takes the target's attention, its state, then the draft.
    assert [cache["name"] for cache in caches] == [
        "target.attn",
        "target.state",
        "draft",
    ]

    draft = _cache(layout, "draft")
    assert draft["kind"] == "mha"
    assert draft["dtype"] == "bfloat16"
    assert draft["n_kv_heads"] == KV_HEADS
    assert draft["head_dim"] == HEAD_DIM
    assert draft["num_layers"] == L
    # The draft cache reserves the checkpoint's whole block, not the
    # serving width.
    assert draft["num_draft_tokens"] == T
    assert draft["slots_per_page"] == 128
    window = tiny_draft_hf_config().sliding_window
    assert draft["window_size"] == window
    leaves = draft["leaves"]
    assert isinstance(leaves, list)
    assert [(leaf["group"], leaf["window_size"]) for leaf in leaves] == [
        ("sliding_window", window)
    ]
    # The fused graph takes one dispatch record per cache, so no cache is
    # marked as read by a separate draft forward.
    assert draft["speculative_method"] is None

    target = _cache(layout, "target.attn")
    assert target["kind"] == "mha"
    # The target's attention cache holds its full-attention layers alone.
    assert target["num_layers"] == 1
    assert target["num_draft_tokens"] == T
    assert target["speculative_method"] is None
    assert _cache(layout, "target.state")["kind"] == "recurrent"

    text = json.dumps(layout, indent=2, sort_keys=True) + "\n"
    print(text)
    out = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if out is not None:
        (Path(out) / _LAYOUT_FILE).write_text(text)

    # The pairing resolves fp32 state pools; the engine sizes its pool from
    # these bytes, so a bf16 record would under-reserve it twofold.
    state = _cache(layout, "target.state")
    state_regions = state["regions"]
    assert isinstance(state_regions, list)
    assert [region["dtype"] for region in state_regions] == [
        "float32",
        "float32",
        "float32",
    ]
    state_leaves = state["leaves"]
    assert isinstance(state_leaves, list)
    assert [
        (leaf["leaf_id"], leaf["bytes_per_page"]) for leaf in state_leaves
    ] == [
        ("linear_attn/conv", 9_216),
        ("linear_attn/recurrent", 131_072),
        ("linear_attn/ring", 36_864),
    ]
    assert text == _CHECKED_IN_LAYOUT.read_text(), (
        "the checked-in layout drifted from this export; copy this test's"
        " TEST_UNDECLARED_OUTPUTS_DIR copy over it"
    )
