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
"""The GLM-5.3-Flash DFly2 drafter's units, on synthetic fixtures.

The row builder itself is the shared suite's case
(``test_dfly_shared.py``); this file pins the model's own narrowing:
the schedule it spells, the paired cache slots it resolves and the
checkpoint keys it refuses, plus the sparse-family cache-slot resolver
the drafter's model-layer indices pair with. The fixtures hand-build
the config; no checkpoint is loaded.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from dfly_fixtures import target_config
from max.pipelines.architectures.glm5_next.dfly import (
    draft_config,
)
from max.pipelines.architectures.glm5_next.hybrid_layout import (
    sparse_cache_indices,
)
from max.pipelines.architectures.glm5_next.model_config import (
    Glm5NextDFlyConfig,
)
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from transformers import AutoConfig


def test_draft_config_narrows_to_the_drafter() -> None:
    """The narrowing spells the drafter's own schedule and resolves its
    paired cache slots against the target's.

    The fixture mirrors the pinned checkpoint: three drafter layers, the
    mask token, the paired target layer, and the correction head's
    intermediate size.
    """
    narrowed = draft_config(target_config(), 5)
    assert narrowed.dfly is not None
    # The drafter's own schedule: three sparse-MLA-family layers.
    assert narrowed.num_hidden_layers == 3
    assert narrowed.layer_types == ["deepseek_sparse_attention"] * 3
    # The block is the bonus token plus the five masks.
    assert narrowed.dfly.block_size == 6
    # The paired target layer 3 is cache slot 0, the only sparse layer.
    assert narrowed.dfly.kv_layers == (0,)
    # The sparse row width: round_up(64 + 5 + 1, 128) = 128.
    assert narrowed.index_topk == 128
    # The drafter is BF16.
    assert narrowed.quant_config is None
    assert narrowed.quant_scheme is None
    assert narrowed.dfly_draft


def test_draft_config_refuses_a_checkpoint_that_disagrees_with_the_graph() -> (
    None
):
    """The drafter bakes the slot-0 fusion and causal attention, so a
    checkpoint declaring another is refused at load."""
    config = target_config()
    assert config.dfly is not None
    fusion = replace(config, dfly=replace(config.dfly, mtp_fusion="slot1"))
    with pytest.raises(ValueError, match="dfly_mtp_fusion"):
        draft_config(fusion, 5)
    bidirectional = replace(config, dfly=replace(config.dfly, causal=False))
    with pytest.raises(ValueError, match="dfly_attn_causal"):
        draft_config(bidirectional, 5)


def _dflash_hf(*, index_layers: bool = True) -> SimpleNamespace:
    """A drafter checkpoint's config, with its ``dflash_config`` block."""
    block: dict[str, Any] = {
        "block_size": 6,
        "mask_token_id": 511,
        "causal": True,
        "target_index_topk": 64,
        "target_kv_layers": [3],
        "mtp_fusion": "slot0",
        "hidden_correction": {
            "intermediate_size": 64,
            "attentive": {"source_layer": -1},
        },
    }
    if index_layers:
        block["target_index_layers"] = [3]
    return SimpleNamespace(num_hidden_layers=4, dflash_config=block)


def test_from_hf_and_finalize_read_the_dflash_config_block() -> None:
    """``from_hf`` reads each field from the block, and ``finalize``
    carries it onto a config built without ``dfly``."""
    with_layers = Glm5NextDFlyConfig.from_hf(_dflash_hf())
    assert with_layers.num_hidden_layers == 4
    assert with_layers.block_size == 6
    assert with_layers.mask_token_id == 511
    assert with_layers.target_index_topk == 64
    assert with_layers.target_kv_layers == [3]
    assert with_layers.hidden_correction_intermediate_size == 64
    assert with_layers.mtp_fusion == "slot0"
    assert with_layers.causal is True
    # A block without target_index_layers reads the same as one that
    # repeats the paired KV layers.
    without = Glm5NextDFlyConfig.from_hf(_dflash_hf(index_layers=False))
    assert without == with_layers

    config = target_config()
    config.dfly = None
    finalized = config.finalize(
        cast("AutoConfig", _dflash_hf()),
        cast("Mapping[str, Any]", {}),
        cast("ModelOutputConfig", SimpleNamespace()),
    )
    assert finalized.dfly is not None
    assert finalized.dfly.block_size == 6
    assert finalized.dfly.mask_token_id == 511
    # A checkpoint without the block leaves the field unset: the plain
    # and MTP paths never read it.
    plain = target_config()
    plain.dfly = None
    plain = plain.finalize(
        cast("AutoConfig", SimpleNamespace(num_hidden_layers=4)),
        cast("Mapping[str, Any]", {}),
        cast("ModelOutputConfig", SimpleNamespace()),
    )
    assert plain.dfly is None


def test_from_hf_reads_the_attentive_source_layer_and_window() -> None:
    """The correction's source layer and the context window come from the
    checkpoint, not from a hard-coded last layer and no window."""
    hf = _dflash_hf()
    declared = Glm5NextDFlyConfig.from_hf(hf)
    assert declared.source_layer == -1
    assert declared.context_local_window is None

    hf.dflash_config["target_kv_layers"] = [1, 3]
    hf.dflash_config["target_index_layers"] = [1, 3]
    hf.dflash_config["hidden_correction"]["attentive"] = {"source_layer": 1}
    hf.dflash_config["context_local_window"] = 0
    read = Glm5NextDFlyConfig.from_hf(hf)
    assert read.source_layer == 1
    assert read.context_local_window == 0

    # A config built without the keys bakes the last layer and no window.
    defaults = Glm5NextDFlyConfig(
        num_hidden_layers=4,
        block_size=6,
        mask_token_id=511,
        target_index_topk=64,
        target_kv_layers=[3],
        hidden_correction_intermediate_size=64,
    )
    assert defaults.source_layer == -1
    assert defaults.context_local_window is None


def test_index_layers_that_differ_from_the_kv_layers_are_refused() -> None:
    """The tap and the cache slots both follow ``target_kv_layers``, so a
    checkpoint indexing other layers is refused rather than misread."""
    hf = _dflash_hf()
    hf.dflash_config["target_index_layers"] = [2]
    with pytest.raises(ValueError, match="target_index_layers must equal"):
        Glm5NextDFlyConfig.from_hf(hf)


def test_a_source_layer_past_the_drafter_is_refused() -> None:
    """A source layer names one of the drafter's paired cache layers,
    ``-n`` through ``n - 1``."""
    hf = _dflash_hf()
    hf.dflash_config["hidden_correction"]["attentive"] = {"source_layer": 1}
    with pytest.raises(ValueError, match="source_layer"):
        Glm5NextDFlyConfig.from_hf(hf)
    hf.dflash_config["hidden_correction"]["attentive"] = {"source_layer": -2}
    with pytest.raises(ValueError, match="source_layer"):
        Glm5NextDFlyConfig.from_hf(hf)


def test_a_non_mapping_correction_block_is_refused() -> None:
    """A malformed correction block fails with the config error, not an
    attribute error."""
    hf = _dflash_hf()
    hf.dflash_config["hidden_correction"]["attentive"] = [1]
    with pytest.raises(ValueError, match="attentive"):
        Glm5NextDFlyConfig.from_hf(hf)


def test_a_block_with_no_checked_key_is_refused() -> None:
    """A dflash_config that ships none of the checked keys is refused
    rather than passing an empty check."""
    cfg = target_config()
    assert cfg.dfly is not None
    cfg = replace(
        cfg,
        dfly=replace(
            cfg.dfly, mtp_fusion=None, causal=None, context_local_window=None
        ),
    )
    with pytest.raises(ValueError, match="carries none"):
        draft_config(cfg, 5)


def test_a_declared_context_window_is_refused() -> None:
    """The drafter's context read has no local-window band, so a checkpoint
    declaring a non-zero window fails at config time."""
    cfg = target_config()
    assert cfg.dfly is not None
    cfg = replace(cfg, dfly=replace(cfg.dfly, context_local_window=128))
    with pytest.raises(ValueError, match="context_local_window"):
        draft_config(cfg, 5)


# A KDA/sparse/KDA/sparse schedule, so the cache-index mapping sees a
# gap between the sparse layers.
_TAP_LAYER_TYPES = [
    "linear_attention",
    "deepseek_sparse_attention",
    "linear_attention",
    "deepseek_sparse_attention",
]
_TAP_SPARSE_LAYERS = (1, 3)


def test_the_cache_index_is_not_the_model_index() -> None:
    """The drafter's model layers resolve to their sparse-family slots;
    a KDA layer holds no cache slot and a layer past the depth is
    refused."""
    assert sparse_cache_indices(_TAP_LAYER_TYPES, _TAP_SPARSE_LAYERS) == (0, 1)
    with pytest.raises(ValueError, match="not a sparse-attention layer"):
        sparse_cache_indices(_TAP_LAYER_TYPES, (0,))
    with pytest.raises(ValueError, match="no layer 12 in a 4-layer"):
        sparse_cache_indices(_TAP_LAYER_TYPES, (12,))
