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
# Copied from max/python/max/pipelines/architectures/qwen3_5/state_cache.py
# at main 4df8111afba.
"""The shape of a Qwen3.5 Gated DeltaNet state.

Both the pool's leaves and the graph's input types are sized from the
geometry, so it is derived here once, with the order the leaves are declared
in.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from max.driver import accelerator_api
from max.dtype import DType
from max.nn._graph_ops.state_space.kimi_delta import (
    KDA_BT16_CHECKPOINT_GRANULARITY,
    has_blackwell_tcgen05,
    kda_bt16_checkpoints_servable,
    kda_chunk_is_built,
    kda_chunk_rows_servable,
    kda_chunk_supports_head_dims,
)
from max.nn.kv_cache import (
    CheckpointNone,
    CheckpointWritten,
    KVCacheParamInterface,
    KVCacheParams,
    MHAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateRegion,
)

ATTN_CACHE_KEY = "attn"
STATE_CACHE_KEY = "state"
"""The two children of a Qwen3.5 cache tree."""

CONV_LEAF_ID = "linear_attn/conv"
RECURRENT_LEAF_ID = "linear_attn/recurrent"
"""The two leaves one Gated DeltaNet state spans.

Separate leaves because the kernels want each as its own uniformly-strided
tensor. They are allocated, published and evicted together.
"""

RING_LEAF_ID = "linear_attn/ring"
"""The scratch leaf of a speculative verify ring.

A scratch-group leaf of the state cache. Each request draws one block when it
is admitted and holds it until it is released, and it is never published.
"""

_LEAF_IDS = (CONV_LEAF_ID, RECURRENT_LEAF_ID)
"""Declaration order of the leaves every Gated DeltaNet state has.

:func:`linear_state_regions` checks its leading regions against this. The ring
leaf, when declared, comes after these.
"""

RING_DTYPE = DType.float32
"""Dtype of the ring pool. Float32 keeps the fold bit-exact against a
forward over the accepted prefix alone."""

COMPILED_RING_LENS = (2, 4, 8, 16)
"""Ring lengths the ring kernels are compiled for."""

GDN_CHECKPOINT_GRANULARITY = KDA_BT16_CHECKPOINT_GRANULARITY
"""Token multiple a recurrent-state checkpoint lands on: the chunk of the
SM100 bt16 chain the chunked prefill runs. The token-serial recurrence
writes one at any token, as the conv does."""

GDN_CHECKPOINT_SLOTS = 2
"""Checkpoints the linear layers write per row inside one forward: the
engine asks for at most a branch point and the prompt's last page
boundary."""


def gated_delta_chunk_servable(
    key_head_dim: int, value_head_dim: int, registered: Callable[[], bool]
) -> bool:
    """Returns whether a prompt row's recurrence runs through ``kda_chunk``.

    The chunk op's speed is in its tcgen05 scan and chain bodies, so a part
    without tcgen05 keeps the token-serial recurrence. A build without the
    closed-source kernels doesn't register the op either. The layer and the
    cache declaration both decide with this, so the two can't disagree.

    Args:
        key_head_dim: Head width of the linear layers' keys.
        value_head_dim: Head width of the linear layers' values.
        registered: Whether the build registers ``kda_chunk``: the current
            graph's library in the layer, the default one before any graph
            exists. Asked last, as it can parse the kernel library.
    """
    return (
        accelerator_api() == "cuda"
        and has_blackwell_tcgen05()
        and kda_chunk_supports_head_dims(key_head_dim, value_head_dim)
        and registered()
    )


def gated_delta_in_forward_checkpoints(
    *,
    key_head_dim: int,
    value_head_dim: int,
    state_dtype: DType,
    page_size: int,
    staged: bool,
    speculative: bool,
    per_row_verify: bool = False,
) -> bool:
    """Returns whether the linear layers write prompt checkpoints inline.

    A plain forward runs the conv as ``gated_delta_conv1d_fwd_checkpoint``,
    which writes a window at any token. Its recurrence runs a prompt row
    through ``kda_chunk`` where the layer's chunk predicate holds (SM100
    with the closed-source kernels), which writes checkpoints only on the
    bt16 chain, so the pool must be bf16; elsewhere it runs
    ``gated_delta_recurrence_fwd_checkpoint``, which writes them at any
    token. A speculative graph runs a draft-free prefill through the verify
    conv and ``kda_chunk``, and a mixed verify's prompt rows through the
    verify conv and ``kda_chunk_rows``, which write them on the same bt16
    chain; without the chunk op its verify rings write none, so there only
    a non-speculative graph checkpoints. The engine lands checkpoints on
    page boundaries. A pipeline stage takes none, since the engine stamps no
    in-forward checkpoint across stages.

    Temporary, as the checkpoint declaration is: it goes away with the
    engine's page-boundary cut (MXSERV-1534).

    Args:
        key_head_dim: Head width of the linear layers' keys.
        value_head_dim: Head width of the linear layers' values.
        state_dtype: Storage dtype of the state pools.
        page_size: Tokens per KV page.
        staged: Whether this export is one pipeline stage.
        speculative: Whether the graph verifies drafts.
        per_row_verify: Whether a verify's rows each take their own draft
            count. Its graph does not compile with the checkpoint ops in
            (the scheduler finds a cycle), so it keeps the cut.
    """
    # TODO(MXSERV-1534): the per-row verify graph keeps the cut until it
    # compiles with the checkpoint ops in.
    if staged or per_row_verify or page_size % GDN_CHECKPOINT_GRANULARITY:
        return False
    # The layer's predicate, asked of the library every graph starts from:
    # where it holds the layer's graph registers the op too. Without the op
    # the layer runs the token-serial recurrence, which writes them in a
    # prefill but not in a verify.
    if not gated_delta_chunk_servable(
        key_head_dim, value_head_dim, kda_chunk_is_built
    ):
        return not speculative
    # TODO(MXSERV-1534): SM100 writes checkpoints only on the bt16 chain,
    # so a non-bf16 pool keeps the cut there; the gate goes away with the
    # engine's page-boundary cut.
    return kda_bt16_checkpoints_servable(
        key_head_dim, value_head_dim, state_dtype
    ) and (
        not speculative or kda_chunk_rows_servable(key_head_dim, value_head_dim)
    )


_RING_RECORD_ALIGN = 32
"""Elements a ring record's stride is a multiple of, one 128-byte line."""


def ring_len_for_window(window: int) -> int:
    """Returns the shortest compiled ring length that fits ``window``.

    Args:
        window: Tokens one verify advances a request by, ``K + 1``.

    Returns:
        The smallest entry of :data:`COMPILED_RING_LENS` that is at least
        ``window``.

    Raises:
        ValueError: If no compiled ring length is long enough.
    """
    for compiled in COMPILED_RING_LENS:
        if window <= compiled:
            return compiled
    raise ValueError(
        f"a {window}-token verify window needs a ring longer than any the "
        f"gated-delta ring kernels are compiled for ({COMPILED_RING_LENS}); "
        "add the length to both the kernel dispatch and COMPILED_RING_LENS"
    )


def linear_conv_dim(
    *,
    key_head_dim: int,
    num_key_heads: int,
    value_head_dim: int,
    num_value_heads: int,
) -> int:
    """Returns the width of the causal convolution, unsharded.

    The conv kernel indexes a Q and a K over every key head, then a V over
    every value head.
    """
    return key_head_dim * num_key_heads * 2 + value_head_dim * num_value_heads


def linear_state_regions(
    *,
    num_linear_layers: int,
    key_head_dim: int,
    num_key_heads: int,
    value_head_dim: int,
    num_value_heads: int,
    conv_kernel_dim: int,
    dtype: DType,
    num_devices: int,
    ring_len: int = 0,
    in_forward_checkpoints: bool = False,
) -> tuple[RecurrentStateRegion, ...]:
    """Returns the pool leaves one request's state occupies, per device.

    Sharded here: a device holds only its own slice of the heads.

    Args:
        num_linear_layers: How many linear-attention layers the model has.
        key_head_dim: Head width of the linear layers' key projection.
        num_key_heads: How many key heads the linear layers have.
        value_head_dim: Head width of the linear layers' value projection.
        num_value_heads: How many value heads the linear layers have.
        conv_kernel_dim: Width of the convolution kernel the linear layers
            run.
        dtype: Element type of the state buffers.
        num_devices: How many devices the state is sharded over.
        ring_len: Record capacity of the speculative verify ring, or zero to
            declare no ring. One of :data:`COMPILED_RING_LENS`.
        in_forward_checkpoints: Whether every path a prompt row takes writes
            the live leaves' checkpoints inside the forward
            (:func:`gated_delta_in_forward_checkpoints`): the conv at any
            token, the recurrence at :data:`GDN_CHECKPOINT_GRANULARITY`.
            Otherwise the engine cuts the prefill at a page boundary to
            checkpoint there.

    Raises:
        ValueError: If ``ring_len`` is neither zero nor a compiled length.
    """
    if ring_len and ring_len not in COMPILED_RING_LENS:
        raise ValueError(
            f"ring_len must be zero or one of {COMPILED_RING_LENS}, got "
            f"{ring_len}"
        )
    conv_checkpoint: CheckpointNone | CheckpointWritten = CheckpointNone()
    recurrent_checkpoint: CheckpointNone | CheckpointWritten = CheckpointNone()
    if in_forward_checkpoints:
        conv_checkpoint = CheckpointWritten(granularity=1)
        recurrent_checkpoint = CheckpointWritten(
            granularity=GDN_CHECKPOINT_GRANULARITY
        )
    conv_dim = (
        linear_conv_dim(
            key_head_dim=key_head_dim,
            num_key_heads=num_key_heads,
            value_head_dim=value_head_dim,
            num_value_heads=num_value_heads,
        )
        // num_devices
    )
    regions = (
        RecurrentStateRegion(
            leaf_id=CONV_LEAF_ID,
            num_layers=num_linear_layers,
            row_shape=(conv_dim, conv_kernel_dim - 1),
            dtype=dtype,
            checkpoint=conv_checkpoint,
        ),
        RecurrentStateRegion(
            leaf_id=RECURRENT_LEAF_ID,
            num_layers=num_linear_layers,
            row_shape=(
                num_value_heads // num_devices,
                key_head_dim,
                value_head_dim,
            ),
            dtype=dtype,
            checkpoint=recurrent_checkpoint,
        ),
    )
    assert tuple(region.leaf_id for region in regions) == _LEAF_IDS
    if not ring_len:
        return regions

    num_key_heads_per_device = num_key_heads // num_devices
    ring_row_records = num_key_heads_per_device * ring_len
    record_stride = ring_record_stride(
        record_elements=key_head_dim
        + (num_value_heads // num_key_heads) * (value_head_dim + 1),
        bytes_per_element=num_linear_layers
        * ring_row_records
        * RING_DTYPE.size_in_bytes,
        page_multiple_of=math.lcm(
            *(region.bytes_per_page for region in regions)
        ),
    )
    ring = RecurrentStateRegion(
        leaf_id=RING_LEAF_ID,
        num_layers=num_linear_layers,
        row_shape=(num_key_heads_per_device, ring_len, record_stride),
        dtype=RING_DTYPE,
        scratch=True,
    )
    return (*regions, ring)


def ring_record_stride(
    *, record_elements: int, bytes_per_element: int, page_multiple_of: int
) -> int:
    """Returns the padded stride of one ring record.

    A huge block is the least common multiple of every leaf's page, so the
    ring's page is padded to divide ``page_multiple_of``, the live leaves'
    least common multiple, and never enlarges it. The kernels lay a record
    out as ``gated_delta_ring_record_elements`` does, the raw key and then
    each value head's delta row and decay, which ``record_elements`` counts.

    Args:
        record_elements: Elements one record holds before padding.
        bytes_per_element: Page bytes one element of stride costs.
        page_multiple_of: Bytes the ring's page must divide.

    Returns:
        The smallest aligned stride whose page divides ``page_multiple_of``,
        or the aligned record itself when no stride that small does.
    """
    aligned = -(-record_elements // _RING_RECORD_ALIGN) * _RING_RECORD_ALIGN
    for stride in range(
        aligned,
        page_multiple_of // bytes_per_element + 1,
        _RING_RECORD_ALIGN,
    ):
        if page_multiple_of % (stride * bytes_per_element) == 0:
            return stride
    return aligned


def attn_cache(params: KVCacheParamInterface) -> KVCacheParams:
    """Returns the attention half of a Qwen3.5 cache.

    A cache with no linear-attention layers is already that leaf.
    """
    if isinstance(params, KVCacheParams):
        return params
    assert isinstance(params, MultiKVCacheParams), (
        "A Qwen3.5 cache is either an attention leaf or a tree holding one,"
        f" got {type(params).__name__}"
    )
    return params.child(ATTN_CACHE_KEY, MHAKVCacheParams)
