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

"""What a K3.1 export records of its cache: the leaves and the split.

Mach allocates and stages every KV input from these records alone, so a
missing split is a model the artifact path cannot serve correctly. Nothing
here compiles or opens a device.
"""

from __future__ import annotations

from typing import Any

from max._artifact.export import pipeline_kv_cache
from max._artifact.kv_cache import (
    CheckpointNone,
    CheckpointWritten,
    MLAKVCache,
    RecurrentStateCache,
)
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import (
    KVCacheContextParallel,
    MLAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.pipelines.architectures.kimi_k3_modulev3.state_cache import (
    ATTN_CACHE_KEY,
    CONV_LEAF_ID,
    INDEXER_CACHE_KEY,
    KDA_CHECKPOINT_GRANULARITY,
    KDA_CHECKPOINT_SLOTS,
    RECURRENT_LEAF_ID,
    STATE_CACHE_KEY,
    indexer_cache_params,
    kda_state_regions,
    sparse_mla_cache,
)

_KDA_LAYERS = 2
_HEADS = 8
_HEAD_DIM = 32
_KERNEL = 4
_LATENT = 576
_INDEX_HEAD_DIM = 128
_DCP_DEGREE = 2
_DEVICES = 4


def _mla(devices: list[DeviceRef]) -> MLAKVCacheParams:
    """The MLA latent leaf, split across a decode-context-parallel group."""
    return MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=_LATENT,
        num_layers=2,
        devices=devices,
        page_size=128,
        num_q_heads=_HEADS,
        context_parallel=KVCacheContextParallel(
            degree=_DCP_DEGREE, interleave=128
        ),
    )


def _tree(
    *, indexer: bool = True, in_forward: bool = False
) -> MultiKVCacheParams:
    """A tiny K3.1 cache tree: the latent, the indexer and the KDA state.

    ``in_forward`` declares the KDA leaves written in the forward."""
    devices = [DeviceRef.GPU(index) for index in range(_DEVICES)]
    attn = sparse_mla_cache(_mla(devices), index_topk=16)
    children: dict[str, Any] = {
        ATTN_CACHE_KEY: attn,
        STATE_CACHE_KEY: RecurrentStateParams(
            regions=kda_state_regions(
                num_kda_layers=_KDA_LAYERS,
                conv_dim=3 * _HEADS * _HEAD_DIM,
                conv_kernel_size=_KERNEL,
                num_heads=_HEADS,
                head_dim=_HEAD_DIM,
                conv_dtype=DType.bfloat16,
                recurrent_dtype=DType.float32,
                num_devices=_DEVICES,
                in_forward_checkpoints=in_forward,
            ),
            devices=devices,
            checkpoint_slots=KDA_CHECKPOINT_SLOTS if in_forward else 0,
        ),
    }
    if indexer:
        children[INDEXER_CACHE_KEY] = indexer_cache_params(
            attn,
            num_layers=2,
            index_head_dim=_INDEX_HEAD_DIM,
            dtypes=(DType.float8_e4m3fn, DType.float32),
        )
    return MultiKVCacheParams.from_params(children)


def _records(*, in_forward: bool = False) -> dict[str, Any]:
    layout = pipeline_kv_cache(_tree(in_forward=in_forward))
    return {cache.name: cache for cache in layout.caches}


def test_the_kda_state_records_its_in_forward_checkpoints() -> None:
    """With in-forward checkpoints, the state record declares the conv leaf
    written at every token, the recurrent leaf written at the KDA chunk, and
    two checkpoint slots a row."""
    state = _records(in_forward=True)[STATE_CACHE_KEY]
    assert isinstance(state, RecurrentStateCache)
    assert {r.leaf_id: r.checkpoint for r in state.regions} == {
        CONV_LEAF_ID: CheckpointWritten(granularity=1),
        RECURRENT_LEAF_ID: CheckpointWritten(
            granularity=KDA_CHECKPOINT_GRANULARITY
        ),
    }
    assert state.checkpoint_slots == KDA_CHECKPOINT_SLOTS


def test_the_kda_state_records_the_cut_by_default() -> None:
    """Without in-forward checkpoints the engine cuts the prefill."""
    state = _records()[STATE_CACHE_KEY]
    assert isinstance(state, RecurrentStateCache)
    assert all(r.checkpoint == CheckpointNone() for r in state.regions)
    assert state.checkpoint_slots == 0


def test_the_indexer_records_last_in_tree_order() -> None:
    """Mach feeds the caches in record order, which is the graph's order."""
    assert list(_records()) == [
        ATTN_CACHE_KEY,
        STATE_CACHE_KEY,
        INDEXER_CACHE_KEY,
    ]


def test_the_indexer_is_an_mla_record_of_the_latent_leaf() -> None:
    """The indexer K cache is the MLA record GLM-5.3's DSA export writes.

    One key head of ``index_head_dim`` FP8 keys, one fp32 scale per token
    (quantization granularity = the key width), the MLA leaf's sparse form --
    and not a separate ``msa_index`` kind, which is MiniMax's attention's
    index cache and a different record.
    """
    records = _records()
    attn = records[ATTN_CACHE_KEY]
    indexer = records[INDEXER_CACHE_KEY]
    assert isinstance(attn, MLAKVCache)
    assert isinstance(indexer, MLAKVCache)
    assert indexer.kind == "mla"
    assert indexer.dtype == DType.float8_e4m3fn
    assert indexer.head_dim == _INDEX_HEAD_DIM
    assert indexer.kvcache_quant_config is not None
    assert indexer.kvcache_quant_config.scale_dtype == DType.float32
    assert (
        indexer.kvcache_quant_config.quantization_granularity == _INDEX_HEAD_DIM
    )
    # The sparse dispatch the DSA layer reads is the latent leaf's.
    assert indexer.sparse_indices_stride == attn.sparse_indices_stride
    assert indexer.sparse_kv_form == attn.sparse_kv_form
    assert indexer.speculative_method == attn.speculative_method
    assert indexer.num_draft_tokens == attn.num_draft_tokens


def test_both_attention_leaves_record_the_context_parallel_split() -> None:
    """A DCP build's positions split on the latent leaf and the indexer's.

    The indexer scores the keys of the positions its own leaf holds, so a
    leaf that held every position while the latent held half would select
    rows the attention cannot read. The artifact's page stays one device's
    (the tree is built at one page, one slot a token per rank), and the engine
    derives the scheduler page the group schedules in from it and the split.
    """
    layout = pipeline_kv_cache(_tree())
    assert layout.page_size == 128
    records = {cache.name: cache for cache in layout.caches}
    for name in (ATTN_CACHE_KEY, INDEXER_CACHE_KEY):
        cache = records[name]
        assert isinstance(cache, MLAKVCache), name
        split = cache.context_parallel
        assert split is not None, name
        assert (split.degree, split.interleave) == (_DCP_DEGREE, 128)
        assert cache.slots_per_page == 128


def test_a_dense_tree_records_no_indexer() -> None:
    """K3's dense tree is the latent leaf and the state, and nothing else."""
    layout = pipeline_kv_cache(_tree(indexer=False))
    assert [cache.name for cache in layout.caches] == [
        ATTN_CACHE_KEY,
        STATE_CACHE_KEY,
    ]
