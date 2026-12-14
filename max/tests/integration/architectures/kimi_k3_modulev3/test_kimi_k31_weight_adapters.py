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
"""Kimi K3.1's indexer weights under Kimi K3's weight rules.

CPU-only: the rules over the checkpoint's real indexer key list, then over
real (small, synthetic) tensors. K3.1 adds no rule of its own; these pin that
K3's generic renames already land every indexer tensor on the module tree.

``testdata/kimi_k31_pro_index_census.json`` is the real
``model.safetensors.index.json``'s indexer census for
``moonshotai/Kimi-K3.1-Pro``: every key holding ``.indexer.`` (120 of them: 5
per DSA layer over 24 layers) plus the index's total key count (497,340). The
other 497,220 keys are Kimi K3's, key for key, which is why only these need a
map of their own; the census records that equality too.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph.weights import WeightData, Weights
from max.graph.weights.weights import Shape
from max.pipelines.architectures.kimi_k3_modulev3.weight_adapters import (
    kimi_k3_weight_rules,
)
from max.pipelines.lib import WeightTransform

_HIDDEN_SIZE = 16
_VOCAB_SIZE = 32
_NUM_HIDDEN_LAYERS = 2
_FIRST_K_DENSE_REPLACE = 1
# 1-indexed, as the checkpoint states them: layer 0 is KDA plus a dense MLP,
# layer 1 is the gated-DSA MLA layer over a MoE.
_KDA_LAYERS = [1]
_FULL_ATTN_LAYERS = [2]
_KDA_NUM_HEADS = 2
_KDA_HEAD_DIM = 4
_KDA_CONV_KERNEL_SIZE = 4

_NUM_ATTENTION_HEADS = 2
_QK_NOPE_HEAD_DIM = 4
_QK_ROPE_HEAD_DIM = 2
_V_HEAD_DIM = 4
_Q_LORA_RANK = 8
_KV_LORA_RANK = 8

# The indexer quantizes its query and keys in 128-element blocks, so its
# head dim is a whole number of them even in a fixture this small.
_INDEX_NUM_HEADS = 4
_INDEX_HEAD_DIM = 128

_INTERMEDIATE_SIZE = 12
_ROUTED_EXPERT_HIDDEN_SIZE = 8
_MOE_INTERMEDIATE_SIZE = 8
_NUM_EXPERTS = 1
_NUM_EXPERTS_PER_TOKEN = 1
_NUM_SHARED_EXPERTS = 1

_TEXT = "language_model.model"
_RNG = np.random.default_rng(0)

# The five indexer tensors per DSA layer, verbatim as the checkpoint stores
# them and as the reused `Indexer` module names them.
_INDEXER_LEAVES = (
    "wq_b.weight",
    "wk.weight",
    "weights_proj.weight",
    "k_norm.weight",
    "k_norm.bias",
)

# The published 1-indexed DSA layers of `moonshotai/Kimi-K3.1-Pro`, which the
# census's tensor names are laid out over.
_PUBLISHED_DSA_LAYERS = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    92,
    93,
)


class _FakeTextConfig(dict[str, Any]):
    """The HuggingFace text sub-config as a dict.

    A dict, not a namespace: that is the shape the real ``config.json``
    parses to and the shape the adapter, ``KimiK3ModelConfig`` and
    ``KimiDSAConfig`` all read it in. ``to_dict`` mirrors the config object's
    method, which ``KimiK3Config._get_text_config``'s callers use.
    """

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


def _testdata_dir() -> Path:
    return Path(os.environ["KIMI_K31_TESTDATA"])


def _census() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (_testdata_dir() / "kimi_k31_pro_index_census.json").read_text()
    )
    return data


def _text_config() -> _FakeTextConfig:
    text_config = _FakeTextConfig(
        hidden_size=_HIDDEN_SIZE,
        vocab_size=_VOCAB_SIZE,
        num_hidden_layers=_NUM_HIDDEN_LAYERS,
        first_k_dense_replace=_FIRST_K_DENSE_REPLACE,
        linear_attn_config={
            "kda_layers": _KDA_LAYERS,
            "full_attn_layers": _FULL_ATTN_LAYERS,
            "num_heads": _KDA_NUM_HEADS,
            "head_dim": _KDA_HEAD_DIM,
            "short_conv_kernel_size": _KDA_CONV_KERNEL_SIZE,
        },
        num_attention_heads=_NUM_ATTENTION_HEADS,
        qk_nope_head_dim=_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        q_lora_rank=_Q_LORA_RANK,
        kv_lora_rank=_KV_LORA_RANK,
        attn_res_block_size=4,
        intermediate_size=_INTERMEDIATE_SIZE,
        routed_expert_hidden_size=_ROUTED_EXPERT_HIDDEN_SIZE,
        moe_intermediate_size=_MOE_INTERMEDIATE_SIZE,
        num_experts=_NUM_EXPERTS,
        num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
        num_shared_experts=_NUM_SHARED_EXPERTS,
        rms_norm_eps=1e-5,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        max_position_embeddings=4096,
        dsa_config={
            "dsa_layers": _FULL_ATTN_LAYERS,
            "index_topk": 2048,
            "index_head_dim": _INDEX_HEAD_DIM,
            "index_num_heads": _INDEX_NUM_HEADS,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
    )
    return text_config


def _fp32(shape: tuple[int, ...]) -> np.ndarray:
    return _RNG.standard_normal(shape).astype(np.float32)


def _weight(array: np.ndarray, name: str, dtype: DType = DType.float32) -> Any:
    """A stand-in ``Weights`` whose ``data()`` returns real ``WeightData``."""
    if dtype == DType.bfloat16:
        # Truncate each fp32 value to its bf16 bit pattern, the same
        # round-to-16-bits a real bf16 checkpoint stores -- built without a
        # numpy bfloat16 dtype.
        bits = (array.astype(np.float32).view(np.uint32) >> 16).astype(
            np.uint16
        )
        shape = tuple(int(d) for d in array.shape)
        weight_data = WeightData(
            data=Buffer.from_dlpack(bits).view(
                dtype=DType.bfloat16, shape=shape
            ),
            name=name,
            dtype=DType.bfloat16,
            shape=Shape(shape),
        )
    else:
        weight_data = WeightData.from_numpy(array.astype(np.float32), name)
    weights = MagicMock(spec=Weights)
    weights.data.return_value = weight_data
    return weights


def _to_numpy(data: WeightData) -> np.ndarray:
    """Decodes a (possibly bf16) ``WeightData`` back to fp32 numpy."""
    buffer = Buffer.from_dlpack(data.data)
    if data.dtype == DType.bfloat16:
        bits = np.from_dlpack(buffer.view(DType.uint16)).astype(np.uint32)
        return (bits << 16).view(np.float32)
    return np.from_dlpack(buffer)


def _indexer_shapes() -> dict[str, tuple[int, ...]]:
    return {
        "wq_b.weight": (_INDEX_NUM_HEADS * _INDEX_HEAD_DIM, _Q_LORA_RANK),
        "wk.weight": (_INDEX_HEAD_DIM, _HIDDEN_SIZE),
        "weights_proj.weight": (_INDEX_NUM_HEADS, _HIDDEN_SIZE),
        "k_norm.weight": (_INDEX_HEAD_DIM,),
        "k_norm.bias": (_INDEX_HEAD_DIM,),
    }


def _checkpoint() -> dict[str, Any]:
    """The five indexer tensors of one DSA layer, stored bf16 as the checkpoint
    stores them (`self_attn` is in the quantization `ignore` list), so the
    adapter's dtype resolution is a no-op on them and byte identity can be
    asserted. The KDA/MoE limbs of a full checkpoint exercise only K3's generic
    renames, which main's ``test_weight_adapters.py`` already covers.
    """
    ck: dict[str, Any] = {}
    for leaf, shape in _indexer_shapes().items():
        ck[f"{_TEXT}.layers.1.self_attn.indexer.{leaf}"] = _weight(
            _fp32(shape), f"indexer.{leaf}", DType.bfloat16
        )
    return ck


def _convert(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    return WeightTransform(kimi_k3_weight_rules(_text_config()))(checkpoint)


def test_the_real_indexer_key_list_maps_onto_the_module_tree() -> None:
    """Every real indexer key lands on its layer's reused indexer names."""
    census = _census()
    checkpoint = {
        key: _weight(_fp32((1,)), key) for key in census["indexer_keys"]
    }

    converted = _convert(checkpoint)

    expected = set()
    for key in census["indexer_keys"]:
        layer = key.split(".")[3]
        leaf = key.split("self_attn.indexer.", 1)[1]
        assert leaf in _INDEXER_LEAVES
        expected.add(f"layers.{layer}.attention.indexer.{leaf}")
    assert set(converted) == expected
    assert len(converted) == 5 * len(_PUBLISHED_DSA_LAYERS) == 120
    assert census["total_keys"] == 497340
    # The rest of the checkpoint is Kimi K3's, key for key; see the census.
    assert census["non_indexer_keys_match_k3"]


def test_the_rules_load_every_indexer_tensor_verbatim() -> None:
    """Over small synthetic tensors: all five land, byte-identical, bf16."""
    checkpoint = _checkpoint()

    converted = _convert(checkpoint)

    for leaf in _INDEXER_LEAVES:
        source = checkpoint[f"{_TEXT}.layers.1.self_attn.indexer.{leaf}"]
        landed = converted[f"layers.1.attention.indexer.{leaf}"]
        # Not quantized, so they keep the checkpoint's bfloat16; an fp32
        # upcast would pass the byte comparison below.
        assert landed.dtype == DType.bfloat16
        np.testing.assert_array_equal(
            _to_numpy(landed),
            _to_numpy(source.data()),
        )
