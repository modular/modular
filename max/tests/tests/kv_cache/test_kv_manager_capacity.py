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

"""Per-manager request capacity: uniform pages versus a Jenga slab."""

from __future__ import annotations

import math

import pytest
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import (
    KVCacheQuantizationConfig,
    MHAKVCacheParams,
    MLAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
    RecurrentStateRegion,
    cache_params,
    compute_max_seq_len_fitting_in_cache,
    compute_num_device_blocks,
)
from max.pipelines.kv_cache import (
    JengaKVCacheManager,
    max_seq_len_fitting_in_cache,
)
from max.pipelines.kv_cache.paged_kv_cache.jenga_block_manager import (
    _max_seq_len_fitting_in_geometry,
)
from max.pipelines.kv_cache.paged_kv_cache.jenga_block_pool import (
    JengaBlockPool,
    _pristine_pool_can_satisfy,
)
from max.support.math import ceildiv

PAGE_SIZE = 128
# Small enough to build the pool the plan describes.
BUDGET = 64 * 1024 * 1024


def _attention(window_size: int | None = None) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        num_layers=8,
        n_kv_heads=4,
        head_dim=128,
        enable_prefix_caching=False,
        page_size=PAGE_SIZE,
        devices=[DeviceRef.CPU()],
        window_size=window_size,
    )


def _hybrid() -> MultiKVCacheParams:
    """A global group, a sliding-window group, and conv state."""
    return MultiKVCacheParams.from_params(
        {
            "full_attention": _attention(),
            "sliding_attention": _attention(window_size=512),
            "conv_state": RecurrentStateParams(
                regions=(
                    RecurrentStateRegion(
                        leaf_id="conv/k",
                        num_layers=8,
                        row_shape=(4, 4),
                        dtype=DType.float32,
                    ),
                ),
                devices=[DeviceRef.CPU()],
            ),
        }
    )


def _measured_hybrid() -> MultiKVCacheParams:
    """One device of a hybrid whose pages tile a 25 MiB huge block as one
    sliding and ten full pages: a 1024-token window beside a full group,
    prefix caching on.
    """
    return MultiKVCacheParams.from_params(
        {
            "sliding_attention": MHAKVCacheParams(
                dtype=DType.bfloat16,
                num_layers=40,
                n_kv_heads=10,
                head_dim=128,
                enable_prefix_caching=True,
                page_size=PAGE_SIZE,
                devices=[DeviceRef.CPU()],
                window_size=1024,
            ),
            "full_attention": MHAKVCacheParams(
                dtype=DType.bfloat16,
                num_layers=8,
                n_kv_heads=5,
                head_dim=128,
                enable_prefix_caching=True,
                page_size=PAGE_SIZE,
                devices=[DeviceRef.CPU()],
            ),
        }
    )


def _uniform_cap(params: MultiKVCacheParams | MHAKVCacheParams) -> int:
    cap = compute_max_seq_len_fitting_in_cache(
        params=params, available_cache_memory=BUDGET, include_null_block=True
    )
    assert cap is not None
    return cap


def test_create_refuses_a_max_seq_len_past_its_own_bound() -> None:
    """The create guard counts the prefill chunk like the clamp: a max
    sequence length one token past the manager's own bound is refused."""
    params = _hybrid()
    chunk = 512
    effective = JengaKVCacheManager.max_seq_len_fitting_in_cache(
        params, BUDGET, chunk
    )
    assert effective is not None
    manager = JengaKVCacheManager.create(
        params=params,
        available_bytes=BUDGET,
        max_batch_size=1,
        max_seq_len=effective,
        max_num_input_tokens=chunk,
    )
    assert manager.effective_max_seq_length == effective
    with pytest.raises(RuntimeError, match="Insufficient cache memory"):
        JengaKVCacheManager.create(
            params=params,
            available_bytes=BUDGET,
            max_batch_size=1,
            max_seq_len=effective + 1,
            max_num_input_tokens=chunk,
        )


def test_a_hybrid_is_capped_at_exactly_what_its_slab_admits() -> None:
    """A window and a state plateau under a chunked prefill, so the slab
    holds a longer request than uniform pages; the cap must match the
    pool's own mid-chunk fit check. A prompt encoded whole holds every page
    it writes, windowed leaf included, so the plateau needs the chunk."""
    params = _hybrid()
    chunk = 512
    cap = JengaKVCacheManager.max_seq_len_fitting_in_cache(
        params, BUDGET, chunk
    )
    assert cap is not None
    assert cap > _uniform_cap(params)

    geometry = JengaKVCacheManager._plan_geometry(params, BUDGET)
    pool = JengaBlockPool(geometry.num_huge_blocks, geometry.ratios)

    def admits(seq_len: int) -> bool:
        num_blocks = ceildiv(seq_len, PAGE_SIZE)
        demand = {
            leaf_id: leaf.blocks_to_reserve_during_prefill(
                num_blocks,
                enable_prefix_caching=params.enable_prefix_caching,
                max_num_input_tokens=chunk,
            )
            for leaf_id, leaf in params.leaves().items()
        }
        return pool.can_satisfy_demand(demand, at_capacity=True)

    assert admits(cap)
    assert not admits(cap + 1)

    # A state can only live on a slab, so the legacy opt-out does not apply.
    assert (
        max_seq_len_fitting_in_cache(
            params,
            BUDGET,
            model_name="Qwen/Qwen3-8B",
            max_num_input_tokens=chunk,
        )
        == cap
    )


def test_a_homogeneous_cache_is_capped_the_same_either_way() -> None:
    """With only full leaves both managers price a slot the same, and both
    spend a page of the budget on the null block."""
    params = _attention()
    uniform = _uniform_cap(params)
    slab = JengaKVCacheManager.max_seq_len_fitting_in_cache(params, BUDGET)
    assert slab is not None
    assert uniform - PAGE_SIZE <= slab <= uniform


def test_the_uniform_cap_reserves_the_null_block() -> None:
    """Reserving the null block lowers the reported capacity by one page."""
    params = _attention()
    without = compute_max_seq_len_fitting_in_cache(
        params=params, available_cache_memory=BUDGET, include_null_block=False
    )
    assert without is not None
    assert _uniform_cap(params) == without - PAGE_SIZE


def test_the_advertised_cap_fits_the_pool_the_manager_builds() -> None:
    """The cap must fit the pool ``load_kv_manager`` allocates.

    ``load_kv_manager`` spends one block on the null block before sizing the
    pool, so a cap computed without that page fails the pool's own fit
    check on the auto-clamped path.
    """
    params = _attention()
    cap = _uniform_cap(params)
    budget = BUDGET - params.bytes_per_block * params.data_parallel_degree
    # Raises when the cap overcommits the allocable blocks.
    num_blocks = compute_num_device_blocks(
        params=params,
        available_cache_memory=budget,
        max_batch_size=1,
        max_seq_len=cap,
        require_max_seq_len_fits=True,
    )
    assert num_blocks == ceildiv(cap, PAGE_SIZE)


def test_the_slab_holds_no_more_pages_than_a_leaf_can_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A budget past what the kernels' int32 row ids reach caps the slab
    rather than failing when the views are built."""
    params = _attention()
    uncapped = JengaKVCacheManager._plan_geometry(params, BUDGET)
    (leaf,) = params.leaves().values()
    assert leaf.max_pages is not None
    assert leaf.max_pages >= uncapped.num_huge_blocks

    rows_per_page = math.prod(params.shape_per_block[:-1])
    ratio = uncapped.ratios[leaf.leaf_id]
    cap = 3
    monkeypatch.setattr(
        cache_params, "_MAX_INT32_ROW_ID", cap * ratio * rows_per_page - 1
    )
    (leaf,) = params.leaves().values()
    assert leaf.max_pages == cap * ratio
    cache_params._check_paged_row_ids(
        leaf.leaf_id,
        leaf.max_pages,
        rows_per_page,
        cache_params._MAX_INT32_ROW_ID,
    )

    capped = JengaKVCacheManager._plan_geometry(params, BUDGET)
    assert capped.num_huge_blocks == cap
    assert capped.huge_page_bytes == uncapped.huge_page_bytes


def _pooled_index(*, int32_value_row_ids: bool) -> MLAKVCacheParams:
    """Hy4-flash's pooled FP8 indexer cache: 12 layers of 32-wide rows."""
    return MLAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        num_layers=12,
        head_dim=32,
        num_q_heads=32,
        page_size=PAGE_SIZE,
        devices=[DeviceRef.CPU()],
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float32, quantization_granularity=32
        ),
        int32_value_row_ids=int32_value_row_ids,
    )


def test_a_cache_read_at_64_bits_is_not_capped_at_int32_rows() -> None:
    """A cache whose kernels do not fold rows into int32 keeps its budget.

    Hy4-flash's index pool has 1,536 rows a page, so the int32 cap is
    1,398,101 pages, about 69 GB, which a B200's budget exceeds.
    """
    budget = 90 * 1024**3
    folded = _pooled_index(int32_value_row_ids=True)
    leaf = folded.leaves()["full_group"]
    assert leaf.max_pages == 1_398_101
    capped = JengaKVCacheManager._plan_geometry(folded, budget)

    wide = _pooled_index(int32_value_row_ids=False)
    assert all(leaf.max_pages is None for leaf in wide.leaves().values())
    geometry = JengaKVCacheManager._plan_geometry(wide, budget)
    assert capped.num_huge_blocks < geometry.num_huge_blocks
    pages = geometry.num_huge_blocks * geometry.ratios["full_group"]
    assert pages * 1536 > 2**31


def test_a_one_page_budget_raises_rather_than_advertising_one_token() -> None:
    """A budget that holds only the null block cannot serve a request.

    Clamping the empty pool's capacity to one token would let memory
    planning accept a config whose manager cannot reserve a request page.
    """
    params = _attention()
    with pytest.raises(RuntimeError, match="null block plus"):
        compute_max_seq_len_fitting_in_cache(
            params=params,
            available_cache_memory=params.bytes_per_block,
            include_null_block=True,
        )
    two_pages = compute_max_seq_len_fitting_in_cache(
        params=params,
        available_cache_memory=params.bytes_per_block * 2,
        include_null_block=True,
    )
    assert two_pages == PAGE_SIZE


def test_the_clamp_counts_a_sliding_windows_prefill_chunk() -> None:
    """A windowed leaf holds the chunk's pages on top of its window.

    The pool: page 128, window 1024, chunk 2048, prefix caching on, 102
    huge blocks of one sliding and ten full pages.
    """
    params = _measured_hybrid()
    leaves = params.leaves()
    (sliding_id,) = [
        leaf_id
        for leaf_id, leaf in leaves.items()
        if leaf.group_id.is_sliding_window()
    ]
    (full_id,) = [
        leaf_id for leaf_id, leaf in leaves.items() if leaf.group_id.is_full()
    ]
    ratios = {sliding_id: 1, full_id: 10}
    huge_blocks = 102
    chunk = 2048

    def fitting(max_num_input_tokens: int | None) -> int | None:
        return _max_seq_len_fitting_in_geometry(
            leaves,
            PAGE_SIZE,
            huge_blocks,
            ratios,
            enable_prefix_caching=True,
            max_num_input_tokens=max_num_input_tokens,
        )

    # A prompt prefilled whole holds every page it writes, windowed leaf
    # included: the forward frees the slid-past pages only once it has run.
    assert fitting(None) == 11_648
    sliding = leaves[sliding_id]
    # 909 pages: past the window and the chunk both.
    long_prompt = 116_352
    num_blocks = ceildiv(long_prompt, PAGE_SIZE)
    # The chunk's 16 pages ride on the window's 8, the partial page and the
    # prefix-caching page: 26 huge blocks instead of 10.
    assert (
        sliding.blocks_to_reserve_during_prefill(
            num_blocks,
            enable_prefix_caching=True,
            max_num_input_tokens=chunk,
        )
        == 26
    )
    # A full leaf holds every page whether or not the prefill is chunked.
    assert (
        leaves[full_id].blocks_to_reserve_during_prefill(
            num_blocks,
            enable_prefix_caching=True,
            max_num_input_tokens=chunk,
        )
        == num_blocks
    )

    cap = fitting(chunk)
    assert cap == 95_872
    # The cap is tight: one page more than it does not fit.
    demand = {
        leaf_id: leaf.blocks_to_reserve_during_prefill(
            ceildiv(cap, PAGE_SIZE) + 1,
            enable_prefix_caching=True,
            max_num_input_tokens=chunk,
        )
        for leaf_id, leaf in leaves.items()
    }
    assert not _pristine_pool_can_satisfy(huge_blocks, ratios, demand)

    # The clamp callers reach the same fit through the manager, whose slab
    # the budget below plans at exactly the measured geometry.
    budget = huge_blocks * 25 * 1024 * 1024
    geometry = JengaKVCacheManager._plan_geometry(params, budget)
    assert geometry.num_huge_blocks == huge_blocks
    assert geometry.ratios == ratios
    assert (
        JengaKVCacheManager.max_seq_len_fitting_in_cache(params, budget, chunk)
        == cap
    )
    assert (
        JengaKVCacheManager.max_seq_len_fitting_in_cache(params, budget)
        == 11_648
    )
    assert (
        max_seq_len_fitting_in_cache(
            params,
            budget,
            model_name="Qwen/Qwen3-8B",
            max_num_input_tokens=chunk,
        )
        == cap
    )
