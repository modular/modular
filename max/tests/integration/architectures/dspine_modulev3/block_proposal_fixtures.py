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
"""Supplies checkpoint tensors and seeded inputs for block proposal tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from fixture import H, T, V, bf16, golden, state_dict
from max.dtype import DType
from max.pipelines.architectures.dspine_modulev3.dspine import DSpineDraft
from module_fixture import draft_module

if TYPE_CHECKING:
    # Imported in `fused_pair`'s body: a module-level import would cycle.
    from block_pair_fixtures import BlockPair
    from max.pipelines.speculative import SpeculativeConfig

BLOCKS = 4

_TESTDATA = Path(__file__).parent / "testdata"
CONFIG_8B = _TESTDATA / "dspine_qwen3_8b_config.json"
CONFIG_27B = _TESTDATA / "dspine_qwen3_8_27b_config.json"
_TENSORS_8B = _TESTDATA / "dspine_qwen3_8b_tensors.json"

_SAFETENSORS_DTYPES = {"BF16": DType.bfloat16, "I64": DType.int64}

_MANIFEST = json.loads(_TENSORS_8B.read_text())
STORED_TENSORS = {
    name: (_SAFETENSORS_DTYPES[dtype], tuple(shape))
    for name, (dtype, shape) in _MANIFEST["tensors"].items()
}
CHECKED_TENSORS = (
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
    "selected_prefix_bridge.out.weight",
)


def raw_checkpoint() -> dict[str, torch.Tensor]:
    """Creates fresh tensors so each case can mutate its checkpoint independently."""
    raw = {
        name: torch.ones((), dtype=torch.int64) for name in CHECKED_TENSORS[:-1]
    }
    raw[CHECKED_TENSORS[-1]] = torch.zeros(
        STORED_TENSORS[CHECKED_TENSORS[-1]][1], dtype=torch.bfloat16
    )
    return raw


@dataclass(frozen=True)
class HeadCase:
    """The staged draft and the seeded inputs it was built from."""

    draft: DSpineDraft
    u: np.ndarray
    anchors: np.ndarray

    def chain(self, width: int) -> np.ndarray:
        """Returns the captured reference chain at ``width``."""
        return golden(f"head/chains/{width}")["chain"].numpy()


@pytest.fixture(scope="module")
def head_case() -> HeadCase:
    sd = state_dict(torch.Generator().manual_seed(3))
    # Strengthen the sender term so replacing the anchor changes the walk.
    for name in ("codebook", "prev.weight", "predecessor_gate.weight"):
        key = "selected_prefix_bridge." + name
        sd[key] = (sd[key].float() * 10.0).bfloat16()
    u = bf16(np.random.default_rng(4), BLOCKS * T, H, scale=1.0)
    anchors = np.random.default_rng(5).permutation(V)[:BLOCKS].astype(np.int64)
    sd["norm.weight"] = torch.from_numpy(
        bf16(np.random.default_rng(6), H, scale=1.0)
    ).view(torch.bfloat16)
    sd["lm_head.weight"] = torch.from_numpy(
        bf16(np.random.default_rng(7), V, H, scale=1.0)
    ).view(torch.bfloat16)
    sd["embed_tokens.weight"] = torch.from_numpy(
        bf16(np.random.default_rng(8), V, H, scale=1.0)
    ).view(torch.bfloat16)
    return HeadCase(
        draft_module(sd),
        u,
        anchors,
    )


def fused_pair(speculative: SpeculativeConfig) -> BlockPair:
    """Stages the fused DSpine pair a block test drives.

    The resolver assert pins the registration's width agreeing with the
    request before the pair builds.
    """
    from block_pair_fixtures import (
        BlockPair,
        pipeline_config,
        tiny_draft_hf_config,
    )
    from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
        spec_decode_architecture,
    )

    hf = tiny_draft_hf_config()
    draft_name = hf.architectures[0]
    config = pipeline_config(draft_name, hf, speculative)
    # The seeded draft weights must fit the real target slots the loader shares.
    config.model.huggingface_config.update({"hidden_size": H, "vocab_size": V})
    fused = spec_decode_architecture(
        config.models.main_architecture_name,
        speculative.speculative_method,
        draft_name,
        prefer_module_v3=config.runtime.prefer_module_v3,
    )
    assert fused is not None
    resolver = fused.checkpoint_draft_width
    assert resolver is not None
    assert (
        resolver(speculative, config.model.huggingface_config, hf)
        == speculative.draft_width
    )
    return BlockPair(config)
