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

"""KV cache parameter types and layout helpers."""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from typing import (
    Any,
    ClassVar,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

import numpy as np
from max import tree
from max._kv_cache_ops import (
    ATTN_DISPATCH_UNSET,
    AttnDispatch,
    AttnDispatchDesc,
    AttnDispatchFlag,
    AttnKVDType,
    MLASparseKVForm,
    attn_dispatch_resolve,
)
from max._kv_core import LeafShape
from max.driver import Buffer, Device
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    TensorType,
    TensorValue,
    ops,
)
from max.support.human_readable_formatter import to_human_readable_bytes
from max.support.math import ceildiv
from max.tensor.sharding import TensorLayout

from .data_parallelism_utils import split_into_groups
from .input_types import (
    MIXED_STEP_SPLIT_SIZE,
    KVCacheInputs,
    KVCacheInputsPerDevice,
    RecurrentLeafInputs,
    RecurrentStateInputsPerDevice,
    SplitKVHeadDims,
    _mixed_step_decode_view,
)
from .utils import (
    ATTN_DISPATCH_METADATA,
    DRAFT_ATTN_DISPATCH_METADATA,
    AttnKeyInterface,
    DispatchMetadataSpec,
    GraphInputStagingInterface,
    MHAAttnKey,
    MLAAttnKey,
    MSAAttnKey,
    MSAIndexAttnKey,
    MultiAttnKey,
    padded_lut_cols,
)

# Mirror of max.pipelines.speculative.config.SpeculativeMethod. Defined
# inline rather than imported because max.pipelines.speculative depends
# on max.nn.kv_cache (BUILD.bazel), so importing back would create a circular
# bazel dependency. The two definitions are structurally identical
# Literals, so mypy treats them as the same type at use sites.
SpeculativeMethod = Literal[
    "eagle", "mtp", "dflash", "dflash2", "dspark", "dfly", "dspine"
]

KVHashAlgo = Literal["ahash64", "sha256"]
"""Supported hash algorithms for KV-cache block identity."""

HostStagingAlloc = Literal["registered", "driver"]
"""How a tiered KV connector allocates its pinned host staging region."""

logger = logging.getLogger("max.pipelines")


def _filter_tiny_cache_lengths(
    probe_lengths: list[int], num_draft_tokens: int
) -> list[int]:
    min_cache_length = 1 + 2 * num_draft_tokens
    return [cl for cl in probe_lengths if cl >= min_cache_length]


@dataclass(frozen=True)
class KVCacheGroupId:
    """Identifies the caches a model reuses and evicts together.

    Caches behind the same attention pattern share a prefix-cache hit and an
    external tier namespace, so this doubles as the key for both.

    ``recurrent`` names a cache whose entry is a state rather than a span of
    tokens. It shares the page pool, the prefix cache and the eviction order
    with the attention caches.

    ``scratch`` names a cache that is never published: one block per request,
    drawn when the request first grows and freed when it is released. It
    draws from the same page pool as the others, so its bytes stay fungible
    with theirs and admission counts them, but it carries no hash and so
    takes no part in prefix hits, commits, eviction order or an external
    tier.
    """

    type: Literal["full", "sliding_window", "recurrent", "scratch"]
    window_size: int = -1

    def __post_init__(self):
        if self.type == "full":
            if self.window_size != -1:
                raise ValueError("Window size must be -1 for full groups.")
        elif self.type == "sliding_window":
            # A window of 1 reads no history back: the query token attends to
            # itself alone, so every block is a prefix hit that attention
            # never looks at. The prefix rules used to serve that as a 100%
            # hit; they no longer carry the case, so it is rejected here
            # instead (SERVOPT-1627).
            if self.window_size <= 1:
                raise ValueError(
                    "Window size must be greater than 1 for sliding window"
                    f" groups, got {self.window_size}."
                )
        elif self.type == "recurrent":
            if self.window_size != -1:
                raise ValueError("Window size must be -1 for recurrent groups.")
        elif self.type == "scratch":
            if self.window_size != -1:
                raise ValueError("Window size must be -1 for scratch groups.")

    def is_sliding_window(self) -> bool:
        """Whether this group is a sliding window."""
        return self.type == "sliding_window"

    def is_full(self) -> bool:
        """Whether this group is the full cache."""
        return self.type == "full"

    def blocks_in_window(self, page_size: int) -> int:
        """Returns how many blocks fit in the window."""
        if self.is_scratch():
            raise ValueError(
                "a scratch group has no window: it holds one block per request,"
                " and nothing downstream of a window should reach it"
            )
        if self.is_full():
            return -1
        return ceildiv(self.window_size - 1, page_size)

    def prefix_hit_shape(self, page_size: int) -> LeafShape:
        """Returns the prefix-hit rule a leaf of this shape answers with.

        Args:
            page_size: Tokens per block, which turns ``window_size`` into a
                block count.

        Returns:
            The shape :mod:`max._kv_core`'s prefix-hit functions take.
        """
        if self.is_scratch():
            return LeafShape.scratch()
        if self.is_recurrent():
            return LeafShape.recurrent()
        if self.is_full():
            return LeafShape.full()
        return LeafShape.sliding_window(self.blocks_in_window(page_size))

    def longest_hit(self, page_size: int, resident: Sequence[bool]) -> int:
        """How much of ``resident`` a leaf of this shape can reuse.

        Residency in, prefix length out. The answer is counted from the start
        even for a shape that only reads the tail of it, so the caller can
        compare shapes against one another, which
        :func:`max._kv_core.longest_joint_prefix_hit` does to settle what a
        whole tree serves at once.

        ``len(resident)`` bounds the candidate, so narrowing means passing a
        shorter view, not recomputing residency.

        Computing eligible Prefix Cache hits for sliding window differs greatly
        from full attn. Recall that the window size includes the query token.
        Say the query token is idx=42 and the window size is 10. This means
        that the query token will attend to tokens from idx=32 to idx=41.

        For a concrete example:

        .. code-block:: text

            [X]: Token is in Prefix Cache
             . : Token is not in Prefix Cache
             ^ : Eligible Prefix Cache hit

              Tokens [A]  [B]   .   [D]  [E]  [F]   .    .   [I]  [J]  [K]  [L]  [M]
            w_size=2  ^    ^         ^    ^    ^              ^    ^    ^    ^    ^
            w_size=3  ^    ^              ^    ^                   ^    ^    ^    ^
            w_size=4  ^    ^                   ^                        ^    ^    ^
            w_size=5  ^    ^                                                 ^    ^
            w_size=6  ^    ^                                                      ^
            w_size=7  ^    ^

        Notice that as window_size increases, the number of indices eligible for
        a cache hit decreases. Additionally, we can count consecutive runs of
        window_size-1 tokens to determine eligibility. For example, [DEF] is a
        run of 3 tokens so token F is a valid cache hit for w_size=4 and below.

        Additionally, partial window cache hits is possible if the run starts from
        the start of sequence. For example, [A] and [AB] are valid cache hits for
        any window size.

        window_size=1 is not a case this has to serve: ``__post_init__``
        rejects it, since a query token attending to no historical tokens
        would make every block a hit attention never reads back.

        The rule itself is
        :meth:`max._kv_core.LeafShape.longest_hit`, applied to
        :meth:`prefix_hit_shape`.

        Args:
            page_size: Tokens per block, which turns ``window_size`` into a
                block count.
            resident: Whether each block of the chain is held, positionally.
        """
        return self.prefix_hit_shape(page_size).longest_hit(resident)

    def is_recurrent(self) -> bool:
        """Whether this group holds recurrent state."""
        return self.type == "recurrent"

    def is_scratch(self) -> bool:
        """Whether this group is scratch."""
        return self.type == "scratch"

    @classmethod
    def full(cls) -> KVCacheGroupId:
        """Returns the full-cache group id."""
        return cls(type="full")

    @classmethod
    def recurrent(cls) -> KVCacheGroupId:
        """Returns the recurrent-state group id."""
        return cls(type="recurrent")

    @classmethod
    def scratch(cls) -> KVCacheGroupId:
        """Returns the scratch group id."""
        return cls(type="scratch")

    def __repr__(self) -> str:
        if self.type == "full":
            return "full_group"
        elif self.type == "sliding_window":
            return f"sliding_window_group({self.window_size})"
        elif self.type == "recurrent":
            return "recurrent_group"
        elif self.type == "scratch":
            return "scratch_group"


class KVConnectorType(str, Enum):
    """Identifies which off-device backing store the KV cache uses.

    Set on the connector config's ``type`` field to control whether evicted
    cache pages stay on device only, tier across host memory and disk, or route
    through a distributed block store. MAX currently supports only
    :attr:`null`, the default.
    """

    null = "null"
    """No off-device backing store. Pages live on device only."""

    tiered = "tiered"
    """Tiers evicted pages across host memory and disk, as an alias for
    :attr:`rust_tiered`.

    MAX currently doesn't support this connector type.

    .. deprecated:: 26.6
        Use :attr:`rust_tiered` instead.
    """

    rust_tiered = "rust_tiered"
    """Tiers evicted pages across host memory and disk.

    MAX currently doesn't support this connector type. If you set it,
    ``max serve`` fails at startup.
    """

    dkv = "dkv"
    """Routes pages through a distributed KV block store."""

    @classmethod
    def _missing_(cls, value: object) -> KVConnectorType | None:
        if value == "mojo_tiered":
            raise ValueError(
                "The 'mojo_tiered' KV connector was removed. Use "
                "'rust_tiered' instead."
            )
        return None


TIERED_CONNECTOR_TYPES = frozenset(
    {KVConnectorType.tiered, KVConnectorType.rust_tiered}
)
"""The host/disk tiered connector types: :attr:`KVConnectorType.rust_tiered`
and its deprecated alias :attr:`KVConnectorType.tiered`."""


@runtime_checkable
class KVConnectorConfigInterface(Protocol):
    """The KV connector configuration contract: a type plus per-tier settings.

    Declared here because :class:`KVCacheParams` carries it, and implemented by
    the Pydantic ``KVConnectorConfig`` in the pipelines layer (which owns CLI
    and config-file parsing). Structural typing keeps ``max.nn.legacy`` free of a
    Pydantic dependency, which the base ``max`` wheel does not ship, while
    still giving every consumer a checked type instead of ``Any``.
    """

    @property
    def type(self) -> KVConnectorType:
        """Which off-device backing store to use."""
        ...

    @property
    def host_offload_max_gb(self) -> float | None:
        """Host budget in GiB."""
        ...

    @property
    def host_staging_alloc(self) -> HostStagingAlloc:
        """Whether the host tier registers host memory or driver-allocates it."""
        ...

    @property
    def host_staging_mlock(self) -> bool:
        """Whether the registered host staging region is locked with ``mlock``."""
        ...

    @property
    def disk_offload_max_gb(self) -> float | None:
        """Disk budget in GiB; ``None`` sizes it from the device pool."""
        ...

    @property
    def disk_offload_dir(self) -> str | None:
        """Disk cache directory; ``None`` means auto-create one."""
        ...

    @property
    def num_disk_workers(self) -> int:
        """Disk I/O worker threads for the tiered connector."""
        ...

    @property
    def num_h2d_onload_lanes(self) -> int:
        """Concurrent H2D onload lanes for the rust_tiered connector."""
        ...

    @property
    def use_disk_direct_io(self) -> bool:
        """Whether the disk tier's file I/O bypasses the page cache."""
        ...

    @property
    def block_store_endpoint(self) -> str | None:
        """Endpoint for the co-located dKV service."""
        ...

    @property
    def sequence_major_striping(self) -> bool:
        """Whether dKV keeps a sequence's blocks in the same region."""
        ...


@dataclass(frozen=True)
class NullKVConnectorConfig:
    """Connector config for no off-device backing store.

    The default for :attr:`KVCacheParams.kv_connector_config`, so the field is
    never ``None`` and every reader can go straight to ``.type``.
    """

    type: KVConnectorType = KVConnectorType.null
    host_offload_max_gb: float | None = None
    host_staging_alloc: HostStagingAlloc = "registered"
    host_staging_mlock: bool = False
    disk_offload_max_gb: float | None = None
    disk_offload_dir: str | None = None
    num_disk_workers: int = 32
    num_h2d_onload_lanes: int = 1
    use_disk_direct_io: bool = False
    block_store_endpoint: str | None = None
    sequence_major_striping: bool = False


def _validate_is_2d_uint8_buffer(buffer: Buffer) -> None:
    if len(buffer.shape) != 2:
        raise ValueError("KVCacheMemory buffer must have 2 dimensions")
    if buffer.dtype != DType.uint8:
        raise ValueError("KVCacheMemory buffer must have dtype uint8")
    # The offload and transfer paths address a page as
    # `base + idx * bytes_per_page` and copy `bytes_per_page`, so a padded leaf
    # must hand them its whole padded grid, pad included.
    if not buffer.is_contiguous:
        raise ValueError(
            "KVCacheMemory buffer must be contiguous, but this one has "
            f"shape {tuple(buffer.shape)} with strides "
            f"{tuple(buffer.strides)}. A padded leaf's memory is its "
            "contiguous [num_pages, page_stride] grid, not its strided view."
        )


# The flat scale TMA starts a copy at a key index, so the scale pool's
# page-to-page stride has to stay 16-byte aligned; see `scale_align_elems` and
# the `create_index_scale_tma_tile` assert in `kv_cache/types.mojo`.
_SCALE_TMA_ALIGN_BYTES = 16

# Recurrent-state kernels take pool row ids as int32.
_MAX_INT32_ROW_ID = 2**31 - 1

# The sparse MLA kernels on an NVFP4 cache read a key's scale-pool row as a
# uint32 whose all-ones value marks an unused slot.
_MAX_UINT32_SCALE_ROW_ID = 2**32 - 2


def _check_paged_row_ids(
    leaf_id: str, num_pages: int, rows_per_page: int, max_row_id: int
) -> None:
    """Raises if a paged leaf has more rows than its kernels can address.

    A kernel that folds ``page * rows_per_page + row`` into a 32-bit id
    aliases or drops rows past its limit without an error, and only once the
    pool fills into its highest pages, so a short eval never sees it.

    Args:
        leaf_id: The leaf, for the error message.
        num_pages: Pages the leaf's view holds on one device.
        rows_per_page: The finest rows a kernel may fold into one page.
        max_row_id: The highest row id those kernels address.

    Raises:
        ValueError: If the last row's id is past ``max_row_id``.
    """
    num_rows = num_pages * rows_per_page
    if num_rows - 1 > max_row_id:
        raise ValueError(
            f"leaf {leaf_id!r} would have {num_rows} rows ({num_pages} pages"
            f" of {rows_per_page}), but its kernels address rows up to"
            f" {max_row_id}, so rows past it would silently alias or read as"
            " unused; reduce the KV cache memory budget"
        )


def _max_paged_pages(rows_per_page: int, max_row_id: int) -> int:
    """Returns the most pages whose rows all have ids up to ``max_row_id``.

    The bound :func:`_check_paged_row_ids` holds a leaf's view to.
    """
    return (max_row_id + 1) // max(1, rows_per_page)


PACKED_PAGE_STRIDE = -1
"""``page_stride`` sentinel meaning the pages are packed."""


def packed_page_stride(like: Any) -> Any:
    """Returns the packed ``page_stride`` sentinel, typed to match ``like``."""
    if isinstance(like, Buffer):
        return Buffer.from_numpy(np.array([PACKED_PAGE_STRIDE], dtype=np.int64))
    if isinstance(like, BufferType):
        return TensorType(DType.int64, shape=[1], device=DeviceRef.CPU())
    if isinstance(like, TensorLayout):
        return TensorLayout(DType.int64, [1], DeviceRef.CPU())
    return ops.constant(
        [PACKED_PAGE_STRIDE], DType.int64, device=DeviceRef.CPU()
    )


def _page_stride_buffer(pages: Buffer) -> Buffer:
    """Wraps a page view's stride as the rank-1 int64 tensor the ops take."""
    return Buffer.from_numpy(np.array([page_stride_of(pages)], dtype=np.int64))


def page_view(
    slab: Buffer,
    shape: Sequence[int],
    dtype: DType,
    padded_page_bytes: int | None = None,
) -> Buffer:
    """Views ``slab`` as ``[num_pages, *shape]`` pages.

    A padded leaf gets a strided view sliced out of the padded grid, so its
    dim-0 stride is the padded distance while its extent is only the data.

    Args:
        slab: The backing allocation, typically the raw ``uint8`` arena.
        shape: One page's data shape, without the leading page dimension.
        dtype: Element type of the page data.
        padded_page_bytes: The pool's padded page size, or ``None`` if packed.

    Returns:
        The page view, strided iff the leaf was padded.
    """
    data_bytes = math.prod(shape) * dtype.size_in_bytes
    total_bytes = slab.num_elements * slab.dtype.size_in_bytes

    if padded_page_bytes is None or padded_page_bytes == data_bytes:
        num_pages = total_bytes // data_bytes
        if num_pages * data_bytes != total_bytes:
            raise ValueError(
                f"Packed pages must tile the slab exactly, but {total_bytes} "
                f"bytes does not divide into pages of {data_bytes}."
            )
        return slab.view(shape=(num_pages, *shape), dtype=dtype)

    if padded_page_bytes < data_bytes:
        raise ValueError(
            f"A padded page cannot be smaller than the data it holds: "
            f"{padded_page_bytes} < {data_bytes}."
        )
    if padded_page_bytes % dtype.size_in_bytes:
        raise ValueError(
            f"Padded page of {padded_page_bytes} bytes is not a whole number "
            f"of {dtype} elements, so it has no stride in elements."
        )

    num_pages = total_bytes // padded_page_bytes
    # Slicing keeps the grid's dim-0 stride, which is exactly the page-to-page
    # distance this view needs to carry.
    grid = slab.view(
        dtype=dtype,
        shape=(num_pages, padded_page_bytes // dtype.size_in_bytes),
    )
    return grid[:, : data_bytes // dtype.size_in_bytes].view(
        dtype=dtype, shape=(num_pages, *shape)
    )


def _padded_page_view(slab: Buffer, padded_page_bytes: int) -> Buffer:
    """Views ``slab`` as contiguous ``[num_pages, padded_page_bytes]`` bytes.

    These are the whole padded pages that byte movers copy.

    Args:
        slab: The backing allocation, typically the raw ``uint8`` arena.
        padded_page_bytes: The pool's padded page size.

    Returns:
        The padded page view.
    """
    total_bytes = slab.num_elements * slab.dtype.size_in_bytes
    return slab.view(
        dtype=DType.uint8,
        shape=(total_bytes // padded_page_bytes, padded_page_bytes),
    )


def page_stride_of(pages: Buffer) -> int:
    """Returns the page-to-page distance a page view carries, in elements.

    ``PACKED_PAGE_STRIDE`` when the view is contiguous.
    """
    return PACKED_PAGE_STRIDE if pages.is_contiguous else pages.strides[0]


def contiguous_page_view_and_stride(
    slab: Buffer,
    shape: Sequence[int],
    dtype: DType,
    padded_page_bytes: int | None = None,
) -> tuple[Buffer, int]:
    """Builds a contiguous page view for model execution, plus its stride.

    Model execution rejects non-contiguous buffers, so a padded leaf is bound
    as a packed view with the stride passed beside it. That view is shorter
    than the span the stride reaches; the memory past it belongs to the arena.

    Args:
        slab: The backing allocation, typically the raw ``uint8`` arena.
        shape: One page's data shape, without the leading page dimension.
        dtype: Element type of the page data.
        padded_page_bytes: The pool's padded page size, or ``None`` if packed.

    Returns:
        A contiguous ``[num_pages, *shape]`` buffer, and the page stride in
        elements -- ``PACKED_PAGE_STRIDE`` when the leaf was never padded.
    """
    data_bytes = math.prod(shape) * dtype.size_in_bytes
    if padded_page_bytes is None or padded_page_bytes == data_bytes:
        return page_view(slab, shape, dtype), PACKED_PAGE_STRIDE

    total_bytes = slab.num_elements * slab.dtype.size_in_bytes
    num_pages = total_bytes // padded_page_bytes
    flat = slab.view(dtype=dtype, shape=(total_bytes // dtype.size_in_bytes,))
    packed = math.prod(shape)
    return (
        flat[: num_pages * packed].view(dtype=dtype, shape=(num_pages, *shape)),
        padded_page_bytes // dtype.size_in_bytes,
    )


def _mixed_step_split_type() -> TensorType:
    """Returns the type of a paged leaf's mixed-step split record."""
    return TensorType(
        DType.uint32, shape=[MIXED_STEP_SPLIT_SIZE], device=DeviceRef.CPU()
    )


def _scales_leaf_id(leaf_id: str) -> str:
    """Returns the id of the leaf holding ``leaf_id``'s quantization scales."""
    return leaf_id + "/scales"


def _view_as_uint8_pages(buffer: Buffer) -> Buffer:
    """Re-view a KV buffer as a 2-D ``[num_pages, bytes_per_page]`` uint8 array.

    The original dtype and per-page element count are folded into a flat
    per-page byte stride so the offload engine and transfer engine can treat
    every cache uniformly regardless of dtype or shape.
    """
    return buffer.view(
        dtype=DType.uint8,
        shape=[
            buffer.shape[0],
            buffer.num_elements * buffer.dtype.size_in_bytes // buffer.shape[0],
        ],
    )


@dataclass
class KVCacheMemory:
    """One logical ``(child, kind)`` KV tensor as per-TP-shard ``uint8`` views.

    A unit is one logical tensor — a cache's ``values`` or its ``scales`` —
    holding a 2-D ``[num_pages, bytes_per_page]`` view per TP shard in canonical
    device order.

    ``replicated`` indicates that all buffers hold identical bytes. This is true
    for certain cases like TP + MLA, TP + MSA's index-K cache, and so on.
    """

    replicated: bool
    buffers: list[Buffer]

    def __post_init__(self) -> None:
        if len(self.buffers) == 0:
            raise ValueError("KVCacheMemory must have at least one buffer")
        for buffer in self.buffers:
            _validate_is_2d_uint8_buffer(buffer)
        first_shape = self.buffers[0].shape
        for i, buffer in enumerate(self.buffers):
            if buffer.shape != first_shape:
                raise ValueError(
                    f"All buffers in a KVCacheMemory must share a shape, "
                    f"but shard {i} has shape {buffer.shape} vs shard 0's "
                    f"{first_shape}. bytes_per_page/total_num_pages are read "
                    f"off shard 0 and would silently report the wrong value "
                    f"for a mismatched shard."
                )
        if self.replicated and len(self.buffers) <= 1:
            raise ValueError(
                "replicated=True requires at least 2 TP-shard buffers"
            )

    @property
    def bytes_per_page(self) -> int:
        """Returns the per-page byte stride shared by every shard."""
        return self.buffers[0].shape[1]

    @property
    def host_bytes_per_page(self) -> int:
        """Returns the width of one host block row holding this unit's page.

        A replicated (MLA) unit contributes its stride once -- one copy is
        stored and broadcast back on load, so counting its peers would double
        the pinned host allocation. Must match across replicas, so a block
        written by one is readable by another.
        """
        return self.bytes_per_page * (
            1 if self.replicated else len(self.buffers)
        )

    @property
    def total_num_pages(self) -> int:
        """Returns the total number of pages (including the null block)."""
        return self.buffers[0].shape[0]


@runtime_checkable
class KVCacheBufferInterface(Protocol):
    """Interface for a KV cache buffer (single leaf or a tree of leaves)."""

    @property
    def all_buffers(self) -> list[Buffer]:
        """Returns all buffers."""
        ...

    def to_memory(self) -> Mapping[str, KVCacheMemory]:
        """Returns the offload-ready memory units, keyed by pool leaf id."""
        ...


@dataclass
class MultiKVCacheBuffer(KVCacheBufferInterface):
    """A tree of KVCache buffers for one data-parallel replica.

    ``children`` maps a cache name (such as ``"target"``/``"draft"`` for
    speculative decoding, or ``"sliding"``/``"global"`` for hybrid models) to
    that cache's buffer for this replica.
    """

    children: dict[str, KVCacheBufferInterface]

    @property
    def all_buffers(self) -> list[Buffer]:
        """Returns all buffers across every child cache."""
        bufs: list[Buffer] = []
        for child in self.children.values():
            bufs.extend(child.all_buffers)
        return bufs

    def to_memory(self) -> Mapping[str, KVCacheMemory]:
        """Returns the offload-ready memory units for all children.

        Raises:
            ValueError: If two children claim the same leaf.
        """
        memories: dict[str, KVCacheMemory] = {}
        for child in self.children.values():
            for leaf_id, memory in child.to_memory().items():
                if leaf_id in memories:
                    raise ValueError(f"Duplicate cache leaf {leaf_id!r}")
                memories[leaf_id] = memory
        return memories


@dataclass
class KVCacheBuffer(KVCacheBufferInterface):
    """A collection of KVCache buffers for one data-parallel replica.

    Two buffer kinds are supported: ``values`` and (optionally, for FP8
    quantization) ``scales``. The length of each list corresponds to the
    tensor-parallel degree, with one buffer per TP shard.

    ``replicates_kv_across_tp`` is ``True`` when the KV data is replicated
    identically across TP shards and ``False`` when it is sharded. The data is
    replicated in certain cases like TP + MLA, TP + MSA's index-K cache, and so
    on.
    """

    leaf_id: str = field(kw_only=True)
    """The pool leaf these pages belong to, as ``leaves()`` names it."""

    replicates_kv_across_tp: bool
    values: list[Buffer]
    """Page views, strided when the pool padded this leaf. The canonical form:
    the page stride is read off these."""
    values_packed: list[Buffer] | None = None
    """Contiguous aliases of :attr:`values`, for binding as graph inputs.

    Model execution rejects a non-contiguous buffer, so a padded leaf cannot be
    bound as its strided view. These cover the same allocation packed, and are
    deliberately *shorter* than the span their stride reaches -- see
    ``contiguous_page_view_and_stride``. ``None`` when nothing was padded,
    in which case :attr:`values` is already contiguous."""
    scales: list[Buffer] | None = None
    """Per-TP-shard scale buffers for a quantized cache; ``None`` when
    unquantized."""
    scales_packed: list[Buffer] | None = None
    """Contiguous aliases of :attr:`scales`; see :attr:`values_packed`."""
    values_padded: list[Buffer] | None = None
    """Contiguous ``[num_pages, page_stride]`` ``uint8`` under :attr:`values`,
    pad included, for :meth:`to_memory`. ``None`` when the pool did not pad
    this leaf."""
    scales_padded: list[Buffer] | None = None
    """The same as :attr:`values_padded`, for :attr:`scales`."""

    def __post_init__(self) -> None:
        all_buffers = self.all_buffers

        if len(self.values) == 0:
            raise ValueError("List of values must be non-empty")

        if self.replicates_kv_across_tp and len(self.values) <= 1:
            raise ValueError(
                "replicates_kv_across_tp=True requires at least 2 TP shards "
                "(len(values) > 1)"
            )

        unique_dtype = {b.dtype for b in self.values}
        if len(unique_dtype) > 1:
            raise ValueError("All values must have the same dtype")

        unique_shapes = {b.shape for b in self.values}
        if len(unique_shapes) > 1:
            raise ValueError("All values must have the same shape")

        unique_is_pinned = {b.pinned for b in all_buffers}
        if len(unique_is_pinned) > 1:
            raise ValueError(
                "All values (and scales if present) must be either all pinned "
                "or all non-pinned"
            )

        if self.scales is None:
            return

        if len(self.scales) != len(self.values):
            raise ValueError("Scales must be the same length as values")

        unique_dtype = {b.dtype for b in self.scales}
        if len(unique_dtype) > 1:
            raise ValueError("All scales must have the same dtype")

        unique_shapes = {b.shape for b in self.scales}
        if len(unique_shapes) > 1:
            raise ValueError("All scales must have the same shape")

        for value, scale in zip(self.values, self.scales, strict=True):
            if value.device != scale.device:
                raise ValueError(
                    "Corresponding values and scales must be on the same device"
                )

    @property
    def all_buffers(self) -> list[Buffer]:
        """Returns all value and scale buffers in a single flat list.

        Returns:
            A list containing every value buffer followed by every scale
            buffer (if scales are present).
        """
        return [
            *self.values,
            *(self.scales if self.scales is not None else []),
        ]

    def to_memory(self) -> Mapping[str, KVCacheMemory]:
        """Converts to offload-ready memory units, keyed by pool leaf id.

        Every buffer is re-viewed as 2-D ``uint8`` pages so consumers can treat
        all caches uniformly regardless of dtype or shape. A padded leaf hands
        over its padded grid instead, so a page's pad travels with it.

        Returns:
            This cache's values leaf, plus its scales leaf when quantized.
        """
        shards_by_leaf: dict[str, list[Buffer]] = {
            self.leaf_id: self.values_padded
            or [_view_as_uint8_pages(b) for b in self.values]
        }
        if self.scales is not None:
            shards_by_leaf[_scales_leaf_id(self.leaf_id)] = (
                self.scales_padded
                or [_view_as_uint8_pages(b) for b in self.scales]
            )
        return {
            leaf_id: KVCacheMemory(
                replicated=self.replicates_kv_across_tp, buffers=shards
            )
            for leaf_id, shards in shards_by_leaf.items()
        }


@dataclass
class RecurrentStateBuffer(KVCacheBufferInterface):
    """One replica's recurrent state pool, viewed as the pages it holds."""

    pages: dict[str, list[Buffer]]
    """Each state leaf's ``[num_blocks, bytes_per_page]`` uint8 pages, one
    buffer per device."""

    def __post_init__(self) -> None:
        if not self.pages:
            raise ValueError("RecurrentStateBuffer needs at least one leaf")
        for leaf_id, buffers in self.pages.items():
            if not buffers:
                raise ValueError(f"state leaf {leaf_id!r} has no device pages")

    @property
    def all_buffers(self) -> list[Buffer]:
        """Returns every leaf's pages, leaf-major then device order."""
        return [buffer for buffers in self.pages.values() for buffer in buffers]

    def to_memory(self) -> Mapping[str, KVCacheMemory]:
        """Returns one unit per state leaf, keyed as ``leaves()`` names it."""
        return {
            leaf_id: KVCacheMemory(replicated=False, buffers=list(buffers))
            for leaf_id, buffers in self.pages.items()
        }


FP4_KV_CACHE_QUANTIZATION_GRANULARITY = 16


@dataclass
class KVCacheQuantizationConfig:
    """Configuration for KVCache quantization.

    Supports FP8 and int8 values with per-block scales, and NVFP4: ``uint8``
    storage packing two E2M1 values per byte with E4M3 scales.
    """

    scale_dtype: DType = DType.float32
    """Data type of quantization scales, if quantization is enabled"""

    quantization_granularity: int = 128
    """Block-size used for KVCache quantization along head-dimension, such as 128.

    Counted in logical elements, so a packed NVFP4 cache uses 16."""

    fp8_tail_dim: int = 0
    """Trailing elements of each head row that a packed NVFP4 cache stores as
    raw FP8 bytes instead of E2M1 pairs.

    They carry no scales. An MLA latent cache keeps its rope dims here, which
    dominate the attention scores and lose accuracy in E2M1."""


@dataclass(frozen=True)
class KVCacheContextParallel:
    """How a cache splits each request's token positions across ranks.

    The positions split across ``degree`` consecutive ranks of a replica's
    tensor-parallel group, the cache's decode context parallel (DCP) group:
    position ``p`` lives on rank ``(p // interleave) % degree``. A page of the
    cache still holds :attr:`KVCacheParams.page_size` rows on one device, so
    one logical page spans ``page_size * degree`` positions.
    """

    degree: int
    """The ranks that split the positions, more than one."""

    interleave: int = 1
    """The consecutive positions one rank owns before the next rank's turn."""


@dataclass(frozen=True)
class StaticKVPages:
    """Page extents a cache's graph inputs fix when the graph is built.

    For a backend that compiles only static shapes. The graph inputs declare
    these extents as static dims, the KV manager allocates exactly this pool,
    and it stages every lookup table at exactly this width, unpadded. The
    batch dim stays symbolic, and each graph fixes it by name.
    """

    lookup_table_pages: int
    """The columns of every lookup table. A request addresses at most this
    many pages."""

    pool_pages: int
    """The pages of this cache one device's view of the pool holds, the null
    block's included."""

    def __post_init__(self) -> None:
        if self.lookup_table_pages < 1:
            raise ValueError(
                "A static lookup table needs at least one column, got"
                f" {self.lookup_table_pages}."
            )
        if self.pool_pages < 2:
            raise ValueError(
                "A static pool needs a page past the null block, got"
                f" {self.pool_pages} pages."
            )


@dataclass(frozen=True)
class BatchCharacteristics:
    """Upper-bound batch shape used to prepare decode attention metadata.

    Captures the ``(batch_size, max_prompt_length, max_cache_valid_length)`` a
    decode forward should prepare its attention dispatch metadata *for*, which
    may exceed the batch's real per-request values.

    :meth:`~max.pipelines.kv_cache.PagedKVCacheManager.runtime_inputs` uses
    it to resolve the dispatch
    key once. For example, for graph-capture replay, ``max_cache_valid_length`` is
    aligned up to a cache length recorded during capture and every data-parallel
    replica must run the identical captured graph. The batch's real values must
    not exceed these.
    """

    batch_size: int
    """Upper bound on requests in the decode batch."""
    max_prompt_length: int
    """Upper bound on the batch's prompt length."""
    max_cache_valid_length: int
    """Upper bound on the batch's valid cache length."""


@dataclass
class KVCacheAssignments:
    """Assignments of request blocks to KV cache pages for a replica.

    ``batch_characteristics`` carries the effective ``(batch_size,
    max_prompt_length, max_cache_valid_length)`` used to build this
    assignment (after any graph-capture upper-bound override) so that
    :meth:`KVCacheParamInterface.build_runtime_inputs` can resolve the decode
    attention dispatch keys from the same values.
    """

    cache_lengths_by_device: list[Buffer]

    staged_by_device: list[dict[str, Buffer]]
    """Each leaf's own inputs, per device.

    A leaf's own key holds the table its ops index the pool by. A leaf
    wanting more than one keys them under itself, the way quantized
    attention keys ``<leaf>/scales``.
    """

    max_prompt_length: Buffer
    max_cache_length: Buffer
    batch_characteristics: BatchCharacteristics
    mixed_step_split: Buffer
    """The replica's mixed-step split record, a view of its host max lengths
    after ``max_prompt_length`` and ``max_cache_length``."""


@dataclass(frozen=True)
class KVLeafRegion:
    """One addressable region of the cache pool."""

    leaf_id: str
    group_id: KVCacheGroupId
    bytes_per_page: int
    stride_alignment: int | None = field(default=None, kw_only=True)
    """The bytes a padded page stride of this leaf must be a multiple of, or
    ``None`` if some reader needs packed pages.

    Setting it promises every kernel reading the leaf takes a page stride, so
    the pool may pad the page to tile a smaller huge block. A leaf read
    through ``PagedKVCache`` must declare a multiple of its row."""

    max_pages: int | None = field(default=None, kw_only=True)
    """The most pages one device's view of this leaf may hold, or ``None``
    for no limit.

    A kernel that folds ``page * rows_per_page + row`` into a fixed-width id
    addresses only so many rows, so the pool holds no more pages than that,
    whatever the budget."""

    num_pages: int | None = field(default=None, kw_only=True)
    """The pages one device's view of this leaf holds, fixed when the graph
    is built, or ``None`` for the pool to size them from its budget. See
    ``StaticKVPages``."""

    @property
    def cacheable(self) -> bool:
        """Whether this leaf's blocks are addressed by content.

        False makes the leaf invisible to everything keyed on a hash: prefix
        hits, commits, and both directions of an external tier. It still
        draws from the pool and still counts against admission.
        """
        return not self.group_id.is_scratch()

    def blocks_to_reserve(
        self, num_blocks: int, *, enable_prefix_caching: bool
    ) -> int:
        """Returns how many blocks one request draws to fill ``num_blocks`` slots.

        Fewer than ``num_blocks`` when some slots hold the null block: a
        sliding window keeps only its span, and a state keeps only its live
        block and one checkpoint. With prefix caching on, this includes what
        the leaf keeps so a request can resume where it may be checkpointed.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def blocks_to_reserve_during_prefill(
        self,
        num_blocks: int,
        *,
        enable_prefix_caching: bool,
        max_num_input_tokens: int | None,
    ) -> int:
        """Returns the most blocks one request draws at once, chunks included.

        A leaf that frees pages as the request grows reaches, while a prefill
        chunk runs, more than :meth:`blocks_to_reserve` counts: the chunk's
        pages are drawn before the pages it slides past are freed. Leaves
        that never free mid-request draw no more mid-chunk, so the default
        is :meth:`blocks_to_reserve`.
        """
        return self.blocks_to_reserve(
            num_blocks, enable_prefix_caching=enable_prefix_caching
        )

    def staged_input_shapes(
        self, batch_size: int, num_blocks: int
    ) -> Mapping[str, tuple[tuple[int, ...], DType]]:
        """Returns the shape and dtype of each input a forward stages.

        Called once at the widest bounds a forward can reach, to allocate the
        tensors the graph binds, and again per forward to size host staging.

        Args:
            batch_size: Requests the forward runs.
            num_blocks: Blocks the deepest row of the batch reaches.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def write_staged_inputs(
        self,
        plans: Sequence[Sequence[int]],
        into: Mapping[str, np.ndarray],
        null_bid: int,
    ) -> None:
        """Writes one forward's blocks into the arrays declared for them.

        Args:
            plans: The blocks each row touches, in batch-row order.
            into: The array to fill, per staged key.
            null_bid: The leaf's null block, which pads slots no row reaches.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def bound_row_copies(
        self, src: int, dst: int
    ) -> Mapping[str, tuple[range, range]]:
        """Returns the rows to copy between, per bound input.

        Empty for a leaf the graph reaches through a per-forward table, whose
        blocks are never overwritten in place.

        Args:
            src: The block to copy.
            dst: The block to copy it to.
        """
        return {}

    def bound_row_span(self, block: int) -> Mapping[str, range]:
        """Returns the rows one block occupies, per bound input.

        Empty for the same leaves :meth:`bound_row_copies` is empty for.

        Args:
            block: The block whose rows to name.
        """
        return {}


@dataclass(frozen=True)
class PagedKVLeafRegion(KVLeafRegion):
    """A leaf the graph reaches through a per-forward page table."""

    page_size: int
    """Number of tokens per page."""

    lookup_table_pages: int | None = field(default=None, kw_only=True)
    """The columns of every lookup table, fixed when the graph is built, or
    ``None`` to size each forward's table to its deepest row. See
    ``StaticKVPages``."""

    def blocks_to_reserve(
        self, num_blocks: int, *, enable_prefix_caching: bool
    ) -> int:
        """Returns ``num_blocks``, capped by the window when the leaf has one.

        A sliding-window leaf only needs the pages holding the tokens its
        window looks back at, plus the page it is writing now. With prefix
        caching on, it keeps one extra page, so a replay of a prompt that ends
        exactly on a page boundary can resume one page earlier.
        """
        if self.group_id.is_full():
            return num_blocks
        window = self.group_id.blocks_in_window(self.page_size) + 1
        return min(num_blocks, window + int(enable_prefix_caching))

    def blocks_to_reserve_during_prefill(
        self,
        num_blocks: int,
        *,
        enable_prefix_caching: bool,
        max_num_input_tokens: int | None,
    ) -> int:
        """Returns the window's pages plus the prefill forward's, its peak.

        The coordinator frees the pages a chunk slides past only once the
        chunk's forward has run, so while it runs the leaf holds the window
        plus every page the chunk writes. A chunk long enough to cover the
        request holds all of it, hence the cap at ``num_blocks``; a prompt
        encoded whole (``max_num_input_tokens is None``) is one such
        forward, holding every page it writes.
        """
        reserved = self.blocks_to_reserve(
            num_blocks, enable_prefix_caching=enable_prefix_caching
        )
        if not self.group_id.is_sliding_window():
            return reserved
        if max_num_input_tokens is None:
            return num_blocks
        return min(
            num_blocks,
            reserved + ceildiv(max_num_input_tokens, self.page_size),
        )

    def staged_input_shapes(
        self, batch_size: int, num_blocks: int
    ) -> Mapping[str, tuple[tuple[int, ...], DType]]:
        """Returns this leaf's lookup table.

        Raises:
            ValueError: If a static table is narrower than ``num_blocks``.
        """
        if (width := self.lookup_table_pages) is not None:
            if num_blocks > width:
                raise ValueError(
                    f"A request reaches {num_blocks} pages of"
                    f" {self.leaf_id!r}, but its lookup table is fixed at"
                    f" {width}."
                )
            return {self.leaf_id: ((batch_size, width), DType.uint32)}
        # Padded so ``PagedKVCache``'s SIMD ``populate`` can load 16 uint32s
        # past any valid ``first_lut_idx`` without leaving the allocation.
        shape = (batch_size, padded_lut_cols(num_blocks))
        return {self.leaf_id: (shape, DType.uint32)}

    def write_staged_inputs(
        self,
        plans: Sequence[Sequence[int]],
        into: Mapping[str, np.ndarray],
        null_bid: int,
    ) -> None:
        """Writes each row's block ids, padding the rest with the null block."""
        table = into[self.leaf_id]
        table.fill(null_bid)
        for batch_idx, blocks in enumerate(plans):
            table[batch_idx, : len(blocks)] = blocks


@dataclass(frozen=True)
class CheckpointNone:
    """A state the engine can publish only where a forward ends.

    To land a checkpoint at a page boundary inside a prompt, the engine cuts
    the prefill forward there.
    """


@dataclass(frozen=True)
class CheckpointEmptyAtPageBoundary:
    """A state that is empty at every page boundary.

    A zeroed page is its checkpoint there, as for an indexer's tail ring
    that a page boundary flushes, so the engine zeroes the page instead of
    asking the graph to write it.
    """


@dataclass(frozen=True)
class CheckpointWritten:
    """A state the graph writes at page boundaries inside a forward.

    The region takes ``checkpoint_row_ids`` beside its live rows, and its
    cache takes ``checkpoint_tokens``. Every kernel that runs a prompt row
    through the state writes each requested checkpoint or traps: a skipped
    write would publish a stale state.
    """

    granularity: int
    """Tokens every checkpoint offset is a multiple of, counted from the
    row's first token in the forward. The engine refuses to boot when a page
    is not a multiple of it."""


RegionCheckpoint: TypeAlias = (
    CheckpointNone | CheckpointEmptyAtPageBoundary | CheckpointWritten
)
"""What a recurrent state holds at a page boundary inside a forward.

Temporary: the declaration exists only while recurrent-state kernels move
to writing checkpoints inside the forward. Once every one writes them, it
goes away with the engine's page-boundary cut.
"""


@dataclass(frozen=True)
class RecurrentStateRegion:
    """Shape and dtype of one kind of recurrent state, for one pool leaf."""

    leaf_id: str
    num_layers: int
    row_shape: tuple[int, ...]
    """Shape of one layer's state, per device."""
    dtype: DType
    scratch: bool = False
    """Whether the region is per-request scratch rather than a checkpoint.

    A scratch region is drawn once per request and never published, so it is
    invisible to prefix hits, to eviction order and to an external tier, and
    its block does not rotate at a page boundary. Its rows are addressed
    exactly like a published state's, so a kernel reads it the same way.
    """
    checkpoint: RegionCheckpoint = CheckpointNone()
    """What the state holds at a page boundary inside a forward.

    Temporary, as :data:`RegionCheckpoint` says. Within one recurrent group
    the engine refuses to mix :class:`CheckpointWritten` and
    :class:`CheckpointNone`, and it refuses a plan where some groups write
    checkpoints and others do not.
    """
    held_layers: int | None = None
    """As :attr:`KVCacheParams.held_layers`, for this state's layers."""

    @property
    def rows_dim(self) -> str:
        """Symbolic dim naming this leaf's row count."""
        return f"{self.leaf_id.replace('/', '_')}_rows"

    @property
    def row_elements(self) -> int:
        """Elements in one layer's state."""
        return math.prod(self.row_shape)

    @property
    def pool_key(self) -> str:
        """Key the leaf's flat pool view is staged under."""
        return f"{self.leaf_id}/pool"

    @property
    def writes_checkpoints(self) -> bool:
        """Whether the graph writes this state inside a forward."""
        return isinstance(self.checkpoint, CheckpointWritten)

    @property
    def checkpoint_rows_key(self) -> str:
        """Key the leaf's in-forward checkpoint rows are staged under."""
        return f"{self.leaf_id}/checkpoint_rows"

    @property
    def checkpoint_tokens_key(self) -> str:
        """Key the in-forward checkpoint offsets are staged under."""
        return f"{self.leaf_id}/checkpoint_tokens"

    @property
    def bytes_per_page(self) -> int:
        """Bytes one page of this leaf holds on one device."""
        return self.num_layers * self.row_elements * self.dtype.size_in_bytes

    def rows_of(self, page: int) -> range:
        """Returns the rows a page's layers occupy, layer ``l`` at index ``l``."""
        base = page * self.num_layers
        return range(base, base + self.num_layers)


@dataclass(frozen=True)
class _ScratchPagedKVLeafRegion(PagedKVLeafRegion):
    """A paged leaf a request holds one block of and never publishes.

    The request holds the block for its whole life; the kernel addresses the
    block's slots as a ring.
    """

    def blocks_to_reserve(
        self, num_blocks: int, *, enable_prefix_caching: bool
    ) -> int:
        """Returns one: the block the request holds for its whole life."""
        return 1


@dataclass(frozen=True)
class RecurrentKVLeafRegion(KVLeafRegion):
    """A leaf addressed by row: one block holds one request's whole state."""

    region: RecurrentStateRegion
    """The state region that names this leaf and sizes its rows."""

    checkpoint_slots: int = 0
    """As :attr:`RecurrentStateParams.checkpoint_slots`."""

    def blocks_to_reserve(
        self, num_blocks: int, *, enable_prefix_caching: bool
    ) -> int:
        """Returns the live block, and a checkpoint behind it with caching on.

        Without prefix caching a state never checkpoints.
        """
        return 2 if enable_prefix_caching else 1

    def staged_input_shapes(
        self, batch_size: int, num_blocks: int
    ) -> Mapping[str, tuple[tuple[int, ...], DType]]:
        """Returns the row table each layer slices.

        The table is layer-major, one layer per row, so a layer's slice is a
        contiguous row and the graph keeps it a view instead of materializing
        a gather kernel. ``num_blocks`` is unused: a state is addressed by
        row, not by block.
        """
        rows = (self.region.num_layers, batch_size)
        shapes: dict[str, tuple[tuple[int, ...], DType]] = {
            self.region.leaf_id: (rows, DType.uint32)
        }
        if self.region.writes_checkpoints:
            shapes[self.region.checkpoint_rows_key] = (
                (*rows, self.checkpoint_slots),
                DType.uint32,
            )
            shapes[self.region.checkpoint_tokens_key] = (
                (batch_size, self.checkpoint_slots),
                DType.int32,
            )
        return shapes

    def write_staged_inputs(
        self,
        plans: Sequence[Sequence[int]],
        into: Mapping[str, np.ndarray],
        null_bid: int,
    ) -> None:
        """Folds each request's block into the rows its layers index.

        This manager schedules no checkpoint inside a forward, so a region
        that takes them gets every slot unused: offset -1, the null block's
        rows.
        """
        live = into[self.region.leaf_id]
        for batch_idx, blocks in enumerate(plans):
            (block,) = blocks
            live[:, batch_idx] = self.region.rows_of(block)
        if self.region.writes_checkpoints:
            null_rows = np.asarray(self.region.rows_of(null_bid), np.uint32)
            into[self.region.checkpoint_rows_key][...] = null_rows[
                :, None, None
            ]
            into[self.region.checkpoint_tokens_key].fill(-1)

    def bound_row_copies(
        self, src: int, dst: int
    ) -> Mapping[str, tuple[range, range]]:
        """Returns the state rows to copy, keyed where the pool is bound."""
        return {
            self.region.pool_key: (
                self.region.rows_of(src),
                self.region.rows_of(dst),
            )
        }

    def bound_row_span(self, block: int) -> Mapping[str, range]:
        """Returns the rows one block's layers occupy."""
        return {self.region.pool_key: self.region.rows_of(block)}


@dataclass(frozen=True)
class ScratchRecurrentKVLeafRegion(RecurrentKVLeafRegion):
    """A row-addressed leaf drawn once per request and never published.

    Addressed exactly like :class:`RecurrentKVLeafRegion`, one row per layer,
    but its block does not rotate at a page boundary and carries no hash, so
    a request holds the same one from its first forward to its release.
    """

    def blocks_to_reserve(
        self, num_blocks: int, *, enable_prefix_caching: bool
    ) -> int:
        """Returns one: the block the request holds for its whole life."""
        return 1


class CacheLeafKind(Enum):
    """What a child of a cache tree holds."""

    ATTENTION = "attention"
    """Keys and values a span of tokens wrote, read through an attention op."""

    RECURRENT = "recurrent"
    """One fixed-size state carrying every token before it."""


@runtime_checkable
class CacheLeafParamInterface(Protocol):
    """What every child of a cache tree contributes: leaves, inputs, cost."""

    data_parallel_degree: int
    """Degree of data parallelism."""
    devices: Sequence[DeviceRef]
    """Devices to use for the cache."""

    page_size: int
    """Tokens a block covers, or zero where this child declares no pool."""

    @property
    def bytes_per_block(self) -> int:
        """Number of bytes per cache block.

        Zero for a cache whose entry is not a span of tokens.
        """
        ...

    kv_connector_config: KVConnectorConfigInterface
    speculative_method: SpeculativeMethod | None
    num_draft_tokens: int

    @property
    def enable_prefix_caching(self) -> bool:
        """Whether prefix caching is on for this leaf."""
        ...

    @property
    def enable_dp_cross_replica_prefix_copy(self) -> bool:
        """Whether a cross-replica prefix hit may be copied over."""
        ...

    @property
    def kv_hash_algo(self) -> KVHashAlgo:
        """The hash algorithm used for block keys."""
        ...

    @property
    def kv_hash_seed(self) -> bytes | None:
        """The 32-byte cluster seed for ``sha256``, or ``None`` for ``ahash64``."""
        ...

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether the KV cache is replicated across TP devices."""
        ...

    @property
    def leaf_kind(self) -> CacheLeafKind:
        """What this child holds."""
        ...

    @property
    def n_devices(self) -> int:
        """Returns the total number of devices."""
        ...

    def get_symbolic_inputs(
        self, namespace: str = ""
    ) -> KVCacheInputs[TensorType, BufferType]:
        """Returns the symbolic inputs for this cache.

        Args:
            namespace: Prefix that disambiguates this cache's page-pool
                symbolic dim from sibling caches in a multi-group tree. Empty
                for a single-group cache, leaving its names unchanged.
        """
        ...

    def flattened_kv_inputs(self) -> list[TensorType | BufferType]:
        """Flattens the symbolic inputs for this cache."""
        return tree.leaves(self.get_symbolic_inputs())

    def unflatten_kv_inputs(
        self, it: Iterator[Any]
    ) -> KVCacheInputs[TensorValue, BufferValue]:
        """Unflattens the symbolic inputs for this cache."""
        ...

    def build_runtime_inputs(
        self,
        assignments: Sequence[KVCacheAssignments],
        buffers: Sequence[KVCacheBufferInterface],
        _prefix: str = "",
        *,
        staging: GraphInputStagingInterface | None = None,
    ) -> KVCacheInputs[Buffer, Buffer]:
        """Builds the runtime cache inputs spanning all replicas.

        ``assignments`` and ``buffers`` are indexed by data-parallel replica.
        Returns the :class:`KVCacheInputs` pytree (a tuple of per-device
        leaves, or a dict of named subtrees for multi-cache models) whose
        leaves each hold one ``(replica, TP shard)`` device's inputs.
        """
        ...

    def staged_dispatch_metadata(
        self, _prefix: str = ""
    ) -> Mapping[str, DispatchMetadataSpec]:
        """The dispatch metadata this tree stages, keyed by name in a replica.

        Empty for a kernel that reads it on the host: nothing is transferred,
        so there is nothing to stage. ``_prefix`` keeps the leaves of a tree
        apart, the same way :meth:`leaves` does.
        """
        ...

    def leaves(self, _prefix: str = "") -> Mapping[str, KVLeafRegion]:
        """Returns the leaves this cache contributes to the pool."""
        ...

    def allocate_buffers(
        self, total_num_pages: int, _prefix: str = ""
    ) -> Sequence[KVCacheBufferInterface]:
        """Allocates the buffers for the cache, one per replica.

        Empty for a cache with no buffer an op indexes.

        Args:
            total_num_pages: Pages the pool holds, including the null block.
            _prefix: Names the buffers' leaves the way :meth:`leaves` does.
        """
        ...

    def slab_to_bound_views(
        self, slabs: Sequence[Buffer]
    ) -> Mapping[str, list[Buffer]]:
        """Returns the views this cache binds once and never restages.

        Keyed the way its leaves read them back. Empty for a cache whose
        pages the graph reaches through a per-forward table.

        Args:
            slabs: One replica's slab per device.
        """
        ...

    def slab_to_buffer_views(
        self,
        buffers: Sequence[Buffer],
        padded_page_bytes: Mapping[str, int] | None = None,
        _prefix: str = "",
    ) -> KVCacheBufferInterface:
        """Converts one replica's slabs into the pages its leaves occupy.

        Args:
            buffers: One replica's slab per device.
            padded_page_bytes: Each padded leaf's page stride, or ``None``.
            _prefix: Names the views' leaves the way :meth:`leaves` does.
        """
        ...


@runtime_checkable
class KVCacheParamInterface(CacheLeafParamInterface, Protocol):
    """A cache leaf a model reads through an attention op.

    It resolves a dispatch shape, names the cache lengths worth probing at
    graph capture, and hands out the paged buffers the op indexes. It also
    defines the pool: its page size, external tier, and block hash.
    """

    page_size: int
    """Number of tokens per page (block)."""
    kv_connector_config: KVConnectorConfigInterface
    """The KV connector's type and settings."""
    speculative_method: SpeculativeMethod | None = None
    num_draft_tokens: int = 0

    @property
    def enable_prefix_caching(self) -> bool:
        """Whether prefix caching is enabled."""
        ...

    @property
    def enable_dp_cross_replica_prefix_copy(self) -> bool:
        """Whether a remote prefix-cache hit may be served by a D2D copy.

        The hit is resident on another data-parallel replica's device.
        """
        ...

    @property
    def num_draft_tokens_per_step(self) -> int:
        """Number of draft tokens written per draft forward.

        Zero when speculative decoding is disabled; one for autoregressive
        drafts (``eagle``, ``mtp``); equal to ``num_draft_tokens`` for block
        drafts (``dflash``, ``dflash2``, ``dspark``, ``dfly``, ``dspine``).
        """
        if self.speculative_method is None:
            return 0
        elif self.speculative_method in (
            "dflash",
            "dflash2",
            "dspark",
            "dfly",
            "dspine",
        ):
            return self.num_draft_tokens
        elif self.speculative_method in ("mtp", "eagle"):
            return 1
        else:
            raise ValueError(
                f"Unrecognized speculative_method: {self.speculative_method!r}"
            )

    @property
    def maps_pages_on_demand(self) -> bool:
        """Whether the cache's kernels map only the pages they touch.

        Such a cache is exempt from the
        :attr:`max.driver.Device.max_single_alloc_size` cap. Set it only on
        devices whose largest reported allocation is a per-launch mapping
        budget.
        """
        ...

    @property
    def kv_hash_algo(self) -> KVHashAlgo:
        """Hash algorithm used for KV-cache block identity."""
        ...

    @property
    def kv_hash_seed(self) -> bytes | None:
        """Resolved 32-byte cluster seed for ``sha256``.

        ``None`` for ``ahash64``.
        """
        ...

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether every device holds identical KV state."""
        ...

    @property
    def tensor_parallel_degree(self) -> int:
        """Returns the tensor parallel degree."""
        ...

    def dispatch_metadata_spec(self) -> DispatchMetadataSpec | None:
        """Returns the spec of the metadata :meth:`resolve_attn_key` packs.

        ``None`` when this cache resolves a tree of keys rather than one, so
        a caller cannot size a single input for it.
        """
        return None

    def staged_dispatch_metadata(
        self, _prefix: str = ""
    ) -> Mapping[str, DispatchMetadataSpec]:
        """The dispatch metadata this cache stages, keyed by name.

        Empty for a kernel that reads it on the host. A draft key under
        speculative decoding is a second input of the same shape.
        """
        spec = self.dispatch_metadata_spec()
        if spec is None or not spec.on_device:
            return {}
        staged = {_prefix + ATTN_DISPATCH_METADATA: spec}
        if self.speculative_method is not None:
            staged[_prefix + DRAFT_ATTN_DISPATCH_METADATA] = spec
        return staged

    def resolve_attn_key(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnKeyInterface:
        """Resolves the decode dispatch shape for the given shape.

        Returns an :class:`AttnKeyInterface` for a single cache, or a
        ``MultiAttnKey`` tree mirroring the cache tree.
        """
        ...

    def graph_capture_probe_cache_lengths(
        self, max_cache_length: int, q_max_seq_len: int = 1
    ) -> list[int]:
        """Returns the cache lengths to probe during decode graph capture."""
        ...

    def unflatten_basic_kv_tree(
        self, it: Iterator[Any]
    ) -> tuple[list[KVCacheInputsPerDevice[TensorValue, BufferValue]], ...]:
        """Unflattens a basic KV tree from a graph-input iterator.

        Requires that the model is a basic height-1 tree. This method does not work
        on nested trees.
        """
        ...


@dataclass
class KVCacheParams(KVCacheParamInterface):
    """Configuration parameters for key-value cache management in transformer models.

    This class encapsulates all configuration options for managing KV caches during
    inference, including parallelism settings, and memory management.
    """

    dtype: DType
    """Data type for storing key and value tensors in the cache."""

    head_dim: int
    """Dimensionality of each attention head; the key (and query) head dim
    when :attr:`v_head_dim` differs."""

    leaf_kind: ClassVar[CacheLeafKind] = CacheLeafKind.ATTENTION

    nvfp4_max_scale_row_id: ClassVar[int | None] = _MAX_UINT32_SCALE_ROW_ID
    """The highest NVFP4 scale-pool row id this cache's kernels address, or
    ``None`` when they address scales with 64-bit offsets."""

    num_layers: int
    """Number of layers in the model."""

    devices: Sequence[DeviceRef]
    """Devices to use for the KV cache."""

    enable_prefix_caching: bool = False
    """Whether to enable prefix caching for efficient reuse of common prompt prefixes."""

    enable_dp_cross_replica_prefix_copy: bool = True
    """Whether a prefix-cache block resident on another data-parallel (DP)
    replica's device may be materialized locally via a device-to-device copy
    to serve a cache hit. When False, cross-replica reuse is only served from
    the shared external tier via the KV connector (or recomputed). Only
    relevant when ``data_parallel_degree > 1`` and prefix caching is enabled."""

    kv_hash_algo: KVHashAlgo = "ahash64"
    """Hash algorithm used for KV-cache block identity."""

    kv_hash_seed: bytes | None = None
    """Resolved 32-byte cluster seed for ``sha256``. ``None``
    for ``ahash64``.

    Set by ``KVCacheConfig.to_params`` via ``resolve_kv_hash_seed``.
    """

    kv_connector_config: KVConnectorConfigInterface = field(
        default_factory=NullKVConnectorConfig
    )
    """Holds the connector type and its settings. The default is a ``null``
    connector (no external caching)."""

    page_size: int = 128
    """Number of tokens per page (block).

    This value is expressed in tokens, not bytes. The byte footprint of a page is
    derived from pipeline configuration.

    Current constraints: the page size must be a multiple of 128 and at least 128.
    """

    slots_per_page: int | None = None
    """Number of storage slots a page holds, which may be fewer than the
    :attr:`page_size` tokens it covers.

    ``None`` (the default) means one slot per token; construction resolves it
    to ``page_size``, so every later reader sees an ``int``. An architecture
    whose attention compresses a run of tokens into a single cached entry -- a
    pooled key, a compressed latent -- sets this to the number of entries a
    page's tokens compress into, and gets a page that many slots deep instead.
    It must divide :attr:`page_size` evenly, so a page never ends mid-slot.

    Only the physical buffer shape and the kernels reading it are affected:
    block allocation, the page table and prefix caching stay in tokens, and a
    block still covers ``page_size`` of them.
    """

    data_parallel_degree: int = 1
    """Degree of data parallelism. Devices are grouped replica-major, with
    ``n_devices // data_parallel_degree`` TP shards per replica."""

    kvcache_quant_config: KVCacheQuantizationConfig | None = None
    """KVCache quantization config. Currently only FP8 quantization supported."""

    speculative_method: SpeculativeMethod | None = None
    """Speculative decoding method propagated from
    ``SpeculativeConfig``."""

    num_draft_tokens: int = 0
    """Total draft tokens generated per speculative iteration.

    Zero when no speculative decoding is configured."""

    window_size: int | None = None
    """Window size for the sliding window attention. None for global attention."""

    stride_alignment: int | None = None
    """The page stride alignment this cache's leaves declare, or ``None`` to
    keep them packed. See :attr:`KVLeafRegion.stride_alignment`."""

    held_layers: int | None = None
    """On a pipeline stage whose :attr:`num_layers` pads to the widest
    stage's, the layers the stage holds, in its first slots. ``None`` when
    every slot holds a layer. An exported artifact records it, so an engine
    can hand a stage's layers to a whole decoder."""

    int32_value_row_ids: bool = True
    """Whether a kernel reading this cache folds ``page * rows_per_page + row``
    into an int32 row id, which caps the pages its value leaf may hold.

    ``False`` lifts the cap for a cache whose every reader addresses the page
    and the row within it apart, or at 64 bits, such as a pooled FP8 indexer
    cache, whose scorers take ``PagedKVCache.kv_tma_coords``.

    Nothing checks this at the kernels. A cache with ``False`` must not be read
    through the folded paths of ``PagedKVCache`` in ``kv_cache/types.mojo``:
    ``row_idx`` and ``populate`` (``UInt32``), ``get_tma_row`` and
    ``sparse_tma_row`` (``Int32``), and the flat ``create_tma_tile`` and
    ``create_gather4_tma_tile`` descriptors, whose row coordinate is ``Int32``.
    ``test_mla_index_kpool_past_int32_rows.mojo`` runs the Hy4-flash indexer
    past 2^31 rows."""

    maps_pages_on_demand: bool = False
    """See :attr:`KVCacheParamInterface.maps_pages_on_demand`."""

    scratch: bool = False
    """Whether the cache is one block a request, kept until release and never
    published. Excludes :attr:`window_size`."""

    request_private: bool = False
    """Whether a prefix hit rebuilds this window cache's pages instead of
    sharing them: the engine replays up to :attr:`window_size` tokens below
    the hit into fresh pages, bounding the graph's window reads and its
    writes to shared caches with the request's ``window_start`` and
    ``write_floor`` inputs. Needs :attr:`window_size`.

    A pipeline artifact records it for the Mach engine. MAX's own KV manager
    shares every window's pages, so a model that sets it serves with prefix
    caching off there."""

    replayed_window: bool = False
    """Whether this window cache is a drafter's, which the drafter fills from
    the target's state at each position and reads only from the prompt end
    on. A prefix hit then needs only the part of the window that ends at the
    prompt end and lies below the hit, and stops where that part starts when
    its pages are gone. Needs :attr:`window_size` and excludes
    :attr:`request_private`.

    A pipeline artifact records it for the Mach engine: the speculative
    decoding pipeline sets it on a block draft's window caches when it
    exports. MAX's own KV manager shares every window's pages."""

    v_head_dim: int | None = None
    """Dimensionality of each value head.

    ``None`` (the default) means :attr:`head_dim`, and construction turns a
    value equal to :attr:`head_dim` into ``None``. It stays unresolved so that
    ``dataclasses.replace(params, head_dim=...)`` on an unsplit cache leaves it
    unsplit. When it differs (:attr:`has_split_head_dims`), each cache slot
    holds one packed row per KV head, the key in its first :attr:`head_dim`
    columns and the value in the next ``v_head_dim``, so neither is padded to
    the other's width.
    """

    context_parallel: KVCacheContextParallel | None = None
    """How the cache splits token positions across a DCP group, or ``None``
    when every rank of a replica holds them all."""

    static_pages: StaticKVPages | None = None
    """The page extents fixed when the graph is built, or ``None`` to leave
    them symbolic and size the pool from the budget."""

    def __post_init__(self):
        """Validates configuration and computes derived fields after initialization.

        Raises:
            ValueError: If configuration parameters are invalid or incompatible.
        """
        if self.stride_alignment is not None and self.stride_alignment <= 0:
            raise ValueError(
                f"Stride alignment ({self.stride_alignment}) must be positive"
            )

        if self.data_parallel_degree < 1:
            raise ValueError(
                f"Data parallelism degree ({self.data_parallel_degree})"
                " must be at least 1"
            )

        if self.n_devices < self.data_parallel_degree:
            raise ValueError(
                f"Data parallelism degree ({self.data_parallel_degree})"
                " cannot be greater than the number of devices"
                f" ({self.n_devices})"
            )

        if self.n_devices % self.data_parallel_degree != 0:
            raise ValueError(
                f"Number of devices ({self.n_devices}) must be divisible by"
                " data parallelism degree"
                f" ({self.data_parallel_degree})"
            )

        if self.scratch and self.window_size is not None:
            raise ValueError("A scratch cache has no window size.")

        if self.request_private and self.window_size is None:
            raise ValueError("Only a window cache can be request-private.")

        if self.replayed_window and (
            self.window_size is None or self.request_private
        ):
            raise ValueError(
                "Only a window cache that is not request-private can be"
                " replayed."
            )

        if (cp := self.context_parallel) is not None:
            tp = self.n_devices // self.data_parallel_degree
            if cp.degree < 2 or tp % cp.degree:
                raise ValueError(
                    f"A context parallel degree ({cp.degree}) must be more"
                    " than 1 and divide the devices of a replica"
                    f" ({tp})."
                )
            if cp.interleave < 1 or self.page_size % cp.interleave:
                raise ValueError(
                    f"A context parallel interleave ({cp.interleave}) must"
                    f" be a positive divisor of the page size"
                    f" ({self.page_size})."
                )

        if self.slots_per_page is None:
            self.slots_per_page = self.page_size
        if (
            self.slots_per_page <= 0
            or self.page_size % self.slots_per_page != 0
        ):
            raise ValueError(
                f"Slots per page ({self.slots_per_page}) must be a positive"
                f" divisor of the page size ({self.page_size})."
            )

        if self.v_head_dim == self.head_dim:
            self.v_head_dim = None
        if self.v_head_dim is not None and self.v_head_dim <= 0:
            raise ValueError(
                f"V head dim ({self.v_head_dim}) must be positive."
            )
        if self.has_split_head_dims and (
            self.kvcache_quant_config is not None
            or self.is_fp8_kv_dtype
            or self.dtype == DType.uint8
        ):
            raise ValueError(
                "A KV cache with key head dim"
                f" {self.head_dim} and value head dim {self.v_head_dim} must"
                f" be unquantized, got dtype {self.dtype}."
            )
        if (
            self.has_split_head_dims
            and self.stride_alignment is not None
            and self.stride_alignment % self.row_bytes != 0
        ):
            raise ValueError(
                f"Stride alignment ({self.stride_alignment}) must be a"
                f" multiple of a split KV cache row ({self.row_bytes} bytes)."
            )

        # Validate connector configuration
        connector = self.kv_connector_config.type
        if connector in TIERED_CONNECTOR_TYPES:
            if not self.enable_prefix_caching:
                raise ValueError(
                    f"KV connector '{connector.value}' requires prefix"
                    " caching to be enabled"
                )

        if self.is_nvfp4_kv_cache:
            assert self.kvcache_quant_config is not None
            if (
                self.kvcache_quant_config.quantization_granularity
                != FP4_KV_CACHE_QUANTIZATION_GRANULARITY
            ):
                raise ValueError(
                    "An NVFP4 KV cache has one scale per"
                    f" {FP4_KV_CACHE_QUANTIZATION_GRANULARITY} elements, got a"
                    " quantization granularity of"
                    f" {self.kvcache_quant_config.quantization_granularity}."
                )

        if self.quantized_kv_cache and self.kvcache_quant_config is not None:
            # Validate FP8 KVCache quantization granularity.
            if (
                self.head_dim - self._fp8_tail_dim
            ) % self.kvcache_quant_config.quantization_granularity != 0:
                raise ValueError(
                    "KVCache quantization granularity must evenly divide KV"
                    " head dimension."
                )
            if self.kvcache_quant_config is None:
                raise ValueError("KVCache quantization config required.")

        if self.static_pages is not None and self.quantized_kv_cache:
            raise ValueError(
                "Static pages do not cover a quantized cache's scale pages."
            )

    def _page_dims(
        self, prefix: str, page_namespace: str
    ) -> tuple[int | str, int | str]:
        """Returns the pool's page dim and the lookup table's page dim.

        Sibling cache groups may size their page pools independently, so
        both are named under the group's namespace unless static.
        """
        if (pages := self.static_pages) is not None:
            return pages.pool_pages, pages.lookup_table_pages
        return (
            page_namespace + "total_num_pages",
            prefix + page_namespace + "max_num_pages",
        )

    @cached_property
    def devices_per_replica(self) -> Sequence[Sequence[DeviceRef]]:
        """Returns the devices per replica."""
        return split_into_groups(self.devices, self.data_parallel_degree)

    @cached_property
    def _primary_device(self) -> Device | None:
        """Concrete primary device for decode-dispatch kernels.

        The decode dispatch custom ops are GPU kernels needing a concrete
        :class:`~max.driver.Device`. Built lazily (and cached) so constructing
        params for a GPU ``DeviceRef`` on a CPU-only host does not require a
        device context. Returns ``None`` on a CPU-only host; callers then fall
        back to the sentinel dispatch key (``num_partitions=1``).
        """
        device_ref = self.devices[0]
        if device_ref.is_cpu():
            return None
        return device_ref.to_device()

    @property
    def dispatch_desc(self) -> AttnDispatchDesc:
        """Returns what the decode dispatch reads of this cache."""
        raise NotImplementedError

    def _resolve_dispatch(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnDispatch | None:
        """Resolves the kernels' decode dispatch, the same way for every kind.

        Returns:
            The dispatch, or ``None`` for an empty replica or a CPU-only
            host, where no decode kernel launches.
        """
        device = self._primary_device
        if batch_size <= 0 or device is None:
            return None
        return attn_dispatch_resolve(
            device,
            self.dispatch_desc,
            batch_size,
            max_prompt_length,
            max_cache_valid_length,
        )

    @property
    def is_fp8_kv_dtype(self) -> bool:
        """Whether the KV cache stores FP8 data, for dispatch resolution.

        Unlike ``quantized_kv_cache`` (which also requires valid scale config),
        this checks only the storage dtype—matching the compile-time detection
        in the MLA decode kernel.

        TODO(SERVOPT-1094): Once SnapMLA uses a valid scale_dtype, this
        can be replaced by ``quantized_kv_cache``.
        """
        return self.dtype in (DType.float8_e4m3fn, DType.float8_e4m3fnuz)

    @property
    def is_nvfp4_kv_cache(self) -> bool:
        """Whether the cache stores packed NVFP4.

        Each ``uint8`` value holds two E2M1 elements, with E4M3 scales.
        Scales stored as ``uint8`` are the same one-byte E4M3 values.
        """
        return (
            self.dtype == DType.uint8
            and self.kvcache_quant_config is not None
            and self.kvcache_quant_config.scale_dtype
            in (DType.float8_e4m3fn, DType.uint8)
        )

    @property
    def has_split_head_dims(self) -> bool:
        """Whether the key and value heads have different dims.

        When they differ, one packed row holds both (see :attr:`v_head_dim`).
        """
        return self.v_head_dim is not None and self.v_head_dim != self.head_dim

    @property
    def storage_head_dim(self) -> int:
        """Returns the stored width of one head row in ``dtype`` elements.

        Equals :attr:`head_dim` except for packed NVFP4, which stores two
        elements per byte, apart from its trailing FP8 elements (see
        :attr:`KVCacheQuantizationConfig.fp8_tail_dim`), and for split head
        dims, whose row holds the key and then the value.
        """
        if self.is_nvfp4_kv_cache:
            tail = self._fp8_tail_dim
            return (self.head_dim - tail) // 2 + tail
        if self.has_split_head_dims:
            assert self.v_head_dim is not None
            return self.head_dim + self.v_head_dim
        return self.head_dim

    @property
    def _fp8_tail_dim(self) -> int:
        """Trailing elements per row stored as unscaled FP8 (NVFP4 only)."""
        if self.is_nvfp4_kv_cache:
            assert self.kvcache_quant_config is not None
            return self.kvcache_quant_config.fp8_tail_dim
        return 0

    @property
    def quantized_kv_cache(self) -> bool:
        """Returns whether KV cache quantization is enabled."""
        # Supported quantized-KV storage schemes: FP8_E4M3 (fp32 / e8m0 scales)
        # and int8 (fp16 per-block absmax scales).
        if self.kvcache_quant_config is None:
            return False
        if self.is_nvfp4_kv_cache:
            return True
        value_dtypes = (
            DType.float8_e4m3fn,
            DType.float8_e4m3fnuz,
            DType.int8,
        )
        scale_dtypes = (
            DType.float32,
            DType.float8_e8m0fnu,
            DType.float16,
        )
        return (
            self.dtype in value_dtypes
            and self.kvcache_quant_config.scale_dtype in scale_dtypes
        )

    @property
    def kv_cache_scale_dtype(self) -> DType:
        """Returns the dtype of the KV cache scales.

        Returns:
            The dtype of the KV cache scales.
        """
        if self.quantized_kv_cache and self.kvcache_quant_config is not None:
            return self.kvcache_quant_config.scale_dtype
        else:
            return DType.float32

    @property
    def n_devices(self) -> int:
        """Returns the number of devices.

        Returns:
            The number of devices.
        """
        return len(self.devices)

    @n_devices.setter  # Required for protocol.
    def n_devices(self, value: int) -> None:
        raise ValueError("n_devices is read-only")

    @property
    def tensor_parallel_degree(self) -> int:
        """Returns the tensor parallel degree.

        Returns:
            The tensor parallel degree.
        """
        return self.n_devices // self.data_parallel_degree

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether every device holds identical KV state."""
        raise NotImplementedError

    @property
    def dtype_shorthand(self) -> str:
        """Returns a shorthand textual representation of the data type.

        Returns:
            "bf16" for bfloat16 dtype, "f32" otherwise.
        """
        if self.dtype == DType.bfloat16:
            return "bf16"
        elif self.dtype == DType.float8_e4m3fn:
            return "f8_m4e3fn"
        elif self.is_nvfp4_kv_cache:
            return "nvfp4"
        else:
            return "f32"

    @property
    def kv_dim(self) -> int:
        """Returns the number of key/value tensors each cache slot holds."""
        raise NotImplementedError

    @property
    def n_kv_heads_per_device(self) -> int:
        """Returns the number of KV attention heads on one device."""
        raise NotImplementedError

    @property
    def shape_per_block(self) -> list[int]:
        """Returns the shape of each cache block.

        The slot dimension is :attr:`slots_per_page`, which equals
        :attr:`page_size` unless the architecture stores a page's tokens
        compressed.

        Returns:
            The shape of the cache block.
        """
        assert self.slots_per_page is not None
        # split k and v caches across a single dim
        # 0 = key
        # 1 = value
        return [
            self.kv_dim,
            self.num_layers,
            self.slots_per_page,
            self.n_kv_heads_per_device,
            self.storage_head_dim,
        ]

    @property
    def shape_per_scale_block(self) -> list[int]:
        """Returns the shape of each quantization scale block.

        Returns:
            The shape of the KVCache quantization scales block.
        """
        assert self.kvcache_quant_config is not None
        shape_per_block = self.shape_per_block
        # The final dimension is ceil(head_dim / quantization_granularity),
        # both in logical elements; unscaled FP8 tail elements have no scale.
        granularity = self.kvcache_quant_config.quantization_granularity
        shape_per_block[4] = math.ceil(
            (self.head_dim - self._fp8_tail_dim) / granularity
        )
        return shape_per_block

    @property
    def bytes_per_block(self) -> int:
        """Returns the number of bytes per cache block.

        When TP>1, each block is sharded across the devices in the tensor parallel group.
        This method returns the total memory needed to store a block across these devices.
        Includes memory needed for scales if quantization is enabled.

        Returns:
            The number of bytes per cache block.
        """
        return self.bytes_per_value_block + self.bytes_per_scale_block

    @property
    def bytes_per_value_block(self) -> int:
        """Returns the number of bytes per value block."""
        return (
            math.prod(self.shape_per_block)
            * self.dtype.size_in_bytes
            * self.tensor_parallel_degree
        )

    @property
    def row_bytes(self) -> int:
        """Returns one value row, ``num_heads * head_size * dtype_size``."""
        return (
            self.n_kv_heads_per_device
            * self.storage_head_dim
            * self.dtype.size_in_bytes
        )

    @property
    def scale_row_bytes(self) -> int:
        """Returns one scale row; see :attr:`row_bytes`."""
        if not (
            self.quantized_kv_cache and self.kvcache_quant_config is not None
        ):
            return 1
        *_, n_kv_heads, granular_dim = self.shape_per_scale_block
        return (
            n_kv_heads
            * granular_dim
            * self.kvcache_quant_config.scale_dtype.size_in_bytes
        )

    @property
    def bytes_per_scale_block(self) -> int:
        """Returns the number of bytes per scale block."""
        if not (
            self.quantized_kv_cache and self.kvcache_quant_config is not None
        ):
            return 0
        return (
            math.prod(self.shape_per_scale_block)
            * self.kvcache_quant_config.scale_dtype.size_in_bytes
            * self.tensor_parallel_degree
        )

    def _get_symbolic_inputs_for_replica(
        self, replica_idx: int, prefix: str, page_namespace: str = ""
    ) -> list[KVCacheInputsPerDevice[TensorType, BufferType]]:
        raise NotImplementedError

    def get_symbolic_inputs(
        self, namespace: str = ""
    ) -> tuple[KVCacheInputsPerDevice[TensorType, BufferType], ...]:
        """Computes the symbolic inputs for the KV cache.

        Args:
            namespace: Prefix disambiguating this cache's per-pool page-count
                dim from sibling caches in a multi-group tree (empty for a
                single-group cache).

        Returns:
            The symbolic inputs for the KV cache.
        """
        input_symbols: list[KVCacheInputsPerDevice[TensorType, BufferType]] = []
        for replica_idx in range(len(self.devices_per_replica)):
            prefix = f"replica_{replica_idx}_"
            symbols = self._get_symbolic_inputs_for_replica(
                replica_idx, prefix, namespace
            )
            input_symbols.extend(symbols)
        return tuple(input_symbols)

    @cached_property
    def _kv_symbolic_treedef(self) -> tree.TreeDef:
        # TODO(SERVOPT-1505): avoid flattening symbolic inputs only to retain TreeDef for unflatten.
        return tree.flatten(self.get_symbolic_inputs())[1]

    def unflatten_kv_inputs(
        self, it: Iterator[Any]
    ) -> tuple[KVCacheInputsPerDevice[TensorValue, BufferValue], ...]:
        """Unflattens the KV cache inputs from a graph-input iterator."""
        return tuple(
            tree.leaves(
                tree.unflatten(self._kv_symbolic_treedef, it, exact=False),
                leaf=KVCacheInputsPerDevice,
            )
        )

    def allocate_buffers(
        self, total_num_pages: int, _prefix: str = ""
    ) -> list[KVCacheBuffer]:
        """Allocates the buffers for the KV cache."""
        # ``Buffer.zeros`` needs concrete devices, so materialize the per-replica
        # device groups from the ``DeviceRef``s here.
        devices_per_replica = split_into_groups(
            x=[d.to_device() for d in self.devices],
            groups=self.data_parallel_degree,
        )
        kv_cache_buffers: list[KVCacheBuffer] = []
        for devices in devices_per_replica:
            values: list[Buffer] = []
            for device in devices:
                value = Buffer.zeros(
                    shape=[total_num_pages, *self.shape_per_block],
                    dtype=self.dtype,
                    device=device,
                )
                values.append(value)

            scales: list[Buffer] | None = None
            if self.quantized_kv_cache:
                scales = []
                assert self.kvcache_quant_config is not None
                scale_dtype = self.kvcache_quant_config.scale_dtype
                for device in devices:
                    scale = Buffer.zeros(
                        shape=[
                            total_num_pages,
                            *self.shape_per_scale_block,
                        ],
                        dtype=scale_dtype,
                        device=device,
                    )
                    scales.append(scale)

            kv_cache_buffer = KVCacheBuffer(
                leaf_id=self.leaf_id(_prefix),
                values=values,
                scales=scales,
                replicates_kv_across_tp=self.replicates_kv_across_tp,
            )
            kv_cache_buffers.append(kv_cache_buffer)
        return kv_cache_buffers

    def _build_kvcache_inputs_per_device(
        self,
        blocks: Buffer,
        cache_lengths: Buffer,
        lookup_table: Buffer,
        max_prompt_length: Buffer,
        max_cache_length: Buffer,
        kv_scales: Buffer | None,
        scales_lookup_table: Buffer | None,
        target_key: AttnKeyInterface,
        draft_key: AttnKeyInterface | None,
        *,
        page_stride: Buffer,
        scales_page_stride: Buffer | None = None,
        attention_dispatch_metadata: Buffer,
        draft_attention_dispatch_metadata: Buffer | None,
        mixed_step_split: Buffer,
    ) -> KVCacheInputsPerDevice[Buffer, Buffer]:
        raise NotImplementedError

    def _resolve_target_key(
        self, assignment: KVCacheAssignments
    ) -> AttnKeyInterface:
        """Resolves the target dispatch key for one replica's assignment."""
        bc = assignment.batch_characteristics
        return self.resolve_attn_key(
            bc.batch_size, bc.max_prompt_length, bc.max_cache_valid_length
        )

    def build_runtime_inputs(
        self,
        assignments: Sequence[KVCacheAssignments],
        buffers: Sequence[KVCacheBufferInterface],
        _prefix: str = "",
        *,
        staging: GraphInputStagingInterface | None = None,
    ) -> tuple[KVCacheInputsPerDevice[Buffer, Buffer], ...]:
        """Builds the runtime KV-cache leaf spanning all replicas.

        ``assignments`` and ``buffers`` are indexed by data-parallel replica.
        The returned :class:`KVCacheInputs` lists one
        :class:`KVCacheInputsPerDevice` per ``(replica, TP shard)``, in the
        same replica-major order as :meth:`get_symbolic_inputs`.
        """
        tp_shards: list[KVCacheInputsPerDevice[Buffer, Buffer]] = []
        for replica_idx, (assignment, buffer) in enumerate(
            zip(assignments, buffers, strict=True)
        ):
            assert isinstance(buffer, KVCacheBuffer)
            bc = assignment.batch_characteristics
            batch_size = bc.batch_size
            max_cl = bc.max_cache_valid_length

            target_key = self._resolve_target_key(assignment)
            draft_key = (
                self.resolve_attn_key(
                    batch_size, self.num_draft_tokens_per_step, max_cl
                )
                if self.speculative_method is not None
                else None
            )

            # Staged once per replica rather than per shard: the shards
            # of a replica read the same dispatch shape, so it is one host
            # write fanned out to each of them.
            devices = [blocks.device for blocks in buffer.values]
            attn_metadata = target_key.dispatch_metadata_buffers(
                staging,
                name=f"{replica_idx}/{_prefix}{ATTN_DISPATCH_METADATA}",
                devices=devices,
                max_cache_valid_length=max_cl,
            )
            draft_attn_metadata = (
                draft_key.dispatch_metadata_buffers(
                    staging,
                    name=(
                        f"{replica_idx}/{_prefix}{DRAFT_ATTN_DISPATCH_METADATA}"
                    ),
                    devices=devices,
                    max_cache_valid_length=max_cl,
                )
                if draft_key is not None
                else None
            )

            for i, (cl, luts, blocks) in enumerate(
                zip(
                    assignment.cache_lengths_by_device,
                    assignment.staged_by_device,
                    buffer.values,
                    strict=True,
                )
            ):
                lut = luts[buffer.leaf_id]
                kv_scales = (
                    buffer.scales[i] if buffer.scales is not None else None
                )
                scales_lut = (
                    luts[_scales_leaf_id(buffer.leaf_id)]
                    if buffer.scales is not None
                    else None
                )
                tp_shards.append(
                    self._build_kvcache_inputs_per_device(
                        # A padded leaf binds its contiguous alias, since
                        # model execution rejects the strided view.
                        buffer.values_packed[i]
                        if buffer.values_packed is not None
                        else blocks,
                        cl,
                        lut,
                        assignment.max_prompt_length,
                        assignment.max_cache_length,
                        buffer.scales_packed[i]
                        if buffer.scales_packed is not None
                        else kv_scales,
                        scales_lut,
                        target_key,
                        draft_key,
                        attention_dispatch_metadata=attn_metadata[i],
                        draft_attention_dispatch_metadata=(
                            draft_attn_metadata[i]
                            if draft_attn_metadata is not None
                            else None
                        ),
                        # Read off the buffers rather than recomputed, so the
                        # distance the kernel addresses with is the one the
                        # allocation was built with.
                        page_stride=_page_stride_buffer(blocks),
                        scales_page_stride=(
                            _page_stride_buffer(kv_scales)
                            if kv_scales is not None
                            else None
                        ),
                        mixed_step_split=assignment.mixed_step_split,
                    )
                )
        return tuple(tp_shards)

    def unflatten_basic_kv_tree(
        self, it: Iterator[Any]
    ) -> tuple[list[KVCacheInputsPerDevice[TensorValue, BufferValue]], ...]:
        """Unflattens a basic KV tree from a graph-input iterator.

        Requires that the model is a basic height-1 tree. This method does not work
        on nested trees.
        """
        raise ValueError(
            "Unflattening a basic KV tree is only supported for MultiKVCacheParams"
        )

    @property
    def group_id(self) -> KVCacheGroupId:
        """Returns the group id this cache pools under.

        That is ``scratch`` for a scratch cache, ``sliding_window`` with the
        window size when one is set, else ``full``.
        """
        if self.scratch:
            return KVCacheGroupId.scratch()
        if self.window_size is not None:
            return KVCacheGroupId(
                type="sliding_window", window_size=self.window_size
            )
        else:
            return KVCacheGroupId(type="full")

    def leaf_id(self, _prefix: str = "") -> str:
        """Returns the id this cache's pages are pooled under."""
        return _prefix + str(self.group_id)

    def leaves(self, _prefix: str = "") -> Mapping[str, KVLeafRegion]:
        """Returns the leaves of the KV cache.

        A leaf reports what one device holds, the unit a slab tiles in, where
        :attr:`bytes_per_block` counts a block across the whole replica. The
        division is exact: that figure is this one times the degree.
        """
        leaf_id = self.leaf_id(_prefix)
        region_cls = (
            _ScratchPagedKVLeafRegion if self.scratch else PagedKVLeafRegion
        )
        pages = self.static_pages
        leaves = {
            leaf_id: region_cls(
                leaf_id=leaf_id,
                group_id=self.group_id,
                bytes_per_page=self.bytes_per_value_block
                // self.tensor_parallel_degree,
                stride_alignment=self.stride_alignment,
                page_size=self.page_size,
                # The paged TMA and gather paths fold value rows into int32.
                max_pages=_max_paged_pages(
                    math.prod(self.shape_per_block[:-1]), _MAX_INT32_ROW_ID
                )
                if self.int32_value_row_ids
                else None,
                num_pages=None if pages is None else pages.pool_pages,
                lookup_table_pages=None
                if pages is None
                else pages.lookup_table_pages,
            )
        }

        if self.quantized_kv_cache:
            scales_id = _scales_leaf_id(leaf_id)
            leaves[scales_id] = PagedKVLeafRegion(
                leaf_id=scales_id,
                group_id=self.group_id,
                bytes_per_page=self.bytes_per_scale_block
                // self.tensor_parallel_degree,
                # The scales' page stride is a whole number of scale rows and
                # keeps the flat scale TMA's 16-byte start.
                stride_alignment=None
                if self.stride_alignment is None
                else math.lcm(
                    self.stride_alignment,
                    self.scale_row_bytes,
                    _SCALE_TMA_ALIGN_BYTES,
                ),
                page_size=self.page_size,
                max_pages=(
                    _max_paged_pages(
                        math.prod(self.shape_per_scale_block[:-1]),
                        self.nvfp4_max_scale_row_id,
                    )
                    if self.is_nvfp4_kv_cache
                    and self.nvfp4_max_scale_row_id is not None
                    else None
                ),
            )

        return leaves

    def slab_to_bound_views(
        self, slabs: Sequence[Buffer]
    ) -> Mapping[str, list[Buffer]]:
        """Returns nothing: these pages are addressed by the lookup table."""
        return {}

    def slab_to_buffer_views(
        self,
        buffers: Sequence[Buffer],
        padded_page_bytes: Mapping[str, int] | None = None,
        _prefix: str = "",
    ) -> KVCacheBufferInterface:
        """Converts a slab of memory into per-leaf page views.

        Each view carries its own page-to-page distance in its dim-0 stride,
        so nothing downstream -- the pool, the connector, the transfer engine
        -- has to be told whether this pool padded its pages.

        Args:
            buffers: One raw arena slab per TP shard.
            padded_page_bytes: The pool's padded page size per leaf, keyed as
                :meth:`leaves` keys it. ``None`` means nothing was padded.
            _prefix: Leaf-id prefix identifying this node in a params tree.

        Returns:
            The buffer views for this cache.
        """
        padded_bytes = padded_page_bytes or {}
        quant_config = self.kvcache_quant_config
        values_id = self.leaf_id(_prefix)
        scales_id = _scales_leaf_id(values_id)
        quantized = self.quantized_kv_cache and quant_config is not None

        def views(
            shape: Sequence[int], dtype: DType, leaf_id: str
        ) -> tuple[list[Buffer], list[Buffer] | None, list[Buffer] | None]:
            page_bytes = padded_bytes.get(leaf_id)
            strided = [page_view(b, shape, dtype, page_bytes) for b in buffers]
            if page_bytes is None:
                return strided, None, None
            packed = [
                contiguous_page_view_and_stride(b, shape, dtype, page_bytes)[0]
                for b in buffers
            ]
            if page_bytes == math.prod(shape) * dtype.size_in_bytes:
                return strided, packed, None
            padded = [_padded_page_view(b, page_bytes) for b in buffers]
            return strided, packed, padded

        values, values_packed, values_padded = views(
            self.shape_per_block, self.dtype, values_id
        )
        # The paged TMA and gather paths fold value rows into int32.
        for pages in values if self.int32_value_row_ids else ():
            _check_paged_row_ids(
                values_id,
                pages.shape[0],
                math.prod(self.shape_per_block[:-1]),
                _MAX_INT32_ROW_ID,
            )
        scales, scales_packed, scales_padded = (
            views(
                self.shape_per_scale_block,
                quant_config.scale_dtype,
                scales_id,
            )
            if quantized and quant_config is not None
            else (None, None, None)
        )
        max_scale_row_id = self.nvfp4_max_scale_row_id
        if (
            scales is not None
            and self.is_nvfp4_kv_cache
            and max_scale_row_id is not None
        ):
            for pages in scales:
                _check_paged_row_ids(
                    scales_id,
                    pages.shape[0],
                    math.prod(self.shape_per_scale_block[:-1]),
                    max_scale_row_id,
                )
        return KVCacheBuffer(
            leaf_id=values_id,
            replicates_kv_across_tp=self.replicates_kv_across_tp,
            values=values,
            values_packed=values_packed,
            scales=scales,
            scales_packed=scales_packed,
            values_padded=values_padded,
            scales_padded=scales_padded,
        )


@dataclass(kw_only=True)
class MHAKVCacheParams(KVCacheParams):
    """KV cache parameters for multi-head attention (MHA)."""

    n_kv_heads: int
    """Total number of key-value attention heads across all devices."""

    num_q_heads: int | None = None
    """The global query-head count of the attention that reads this cache,
    or ``None`` when the model does not record it."""

    attention_mask_window: int | None = None
    """The causal mask window, in tokens, of the attention that reads this
    cache, which can differ from the storage window, or ``None`` when the
    model does not record it. MAX records it for a serving engine and does
    not read it."""

    allow_kv_head_replication: bool = False
    """Allows TP wider than ``n_kv_heads``. When set and ``n_devices`` is a
    multiple of ``n_kv_heads``, each KV head is replicated across a group of
    devices (``n_kv_heads_per_device == 1``)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        tp_degree = self.tensor_parallel_degree
        if self.n_kv_heads % tp_degree == 0:
            return
        # Fewer heads than devices: replicate each head across a device group.
        if self.allow_kv_head_replication and tp_degree % self.n_kv_heads == 0:
            return
        raise ValueError(
            f"Number of KV heads ({self.n_kv_heads}) must be divisible by"
            f" the tensor parallel degree ({tp_degree})"
        )

    @property
    def kv_dim(self) -> int:
        """Returns two, a key and a value tensor per slot, or one.

        One is returned when each head's row holds both
        (:attr:`has_split_head_dims`).
        """
        return 1 if self.has_split_head_dims else 2

    @property
    def n_kv_heads_per_device(self) -> int:
        """Returns the KV heads on one device.

        That is ``1`` per device group when heads are replicated
        (``allow_kv_head_replication``).
        """
        tp_degree = self.tensor_parallel_degree
        if self.n_kv_heads % tp_degree == 0:
            return max(self.n_kv_heads // tp_degree, 1)
        # ``allow_kv_head_replication``: each head spans a group of devices.
        return 1

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether every device holds identical KV state."""
        return False

    def dispatch_metadata_spec(self) -> DispatchMetadataSpec:
        """Returns the spec :class:`MHAAttnKey` packs into."""
        return MHAAttnKey.dispatch_metadata_spec()

    @property
    def dispatch_desc(self) -> AttnDispatchDesc:
        """Returns what the decode dispatch reads of this cache."""
        # The window the attention applies, which can be narrower than the
        # storage window: SM100 FA4 sizes its split by the keys it shows.
        window = (
            self.attention_mask_window
            if self.attention_mask_window is not None
            else self.window_size
        )
        return AttnDispatchDesc(
            kind="mha",
            num_q_heads=(
                ATTN_DISPATCH_UNSET
                if self.num_q_heads is None
                else max(self.num_q_heads // self.tensor_parallel_degree, 1)
            ),
            num_kv_heads=self.n_kv_heads_per_device,
            head_dim=self.head_dim,
            page_size=self.page_size,
            window_size=ATTN_DISPATCH_UNSET if window is None else window,
            kv_dtype=(
                AttnKVDType.FP8 if self.is_fp8_kv_dtype else AttnKVDType.OTHER
            ),
            flags=(
                AttnDispatchFlag.SPLIT_HEAD_DIMS
                if self.has_split_head_dims
                else AttnDispatchFlag.NONE
            ),
        )

    def resolve_attn_key(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnKeyInterface:
        """Resolves the decode attention dispatch shape for the given shape.

        Args:
            batch_size: Number of requests in the decode batch.
            max_prompt_length: Per-step query width (``1`` for plain decode,
                ``1 + num_spec_tokens`` for speculative verify).
            max_cache_valid_length: Maximum valid cache length in the batch.

        Returns:
            The resolved :class:`AttnKeyInterface`.
        """
        dispatch = self._resolve_dispatch(
            batch_size, max_prompt_length, max_cache_valid_length
        )
        # The sentinel of an empty replica or a CPU-only host is one partition.
        num_partitions = 1 if dispatch is None else dispatch.key[0]
        return MHAAttnKey(
            batch_size=batch_size,
            max_prompt_length=max_prompt_length,
            num_partitions=num_partitions,
        )

    def graph_capture_probe_cache_lengths(
        self, max_cache_length: int, q_max_seq_len: int = 1
    ) -> list[int]:
        """Returns cache lengths to probe for distinct num_partitions."""
        granularity = 256
        probe_lengths = (
            [1]
            + list(range(granularity, max_cache_length, granularity))
            + [max_cache_length]
        )
        return _filter_tiny_cache_lengths(probe_lengths, self.num_draft_tokens)

    def _attn_metadata_buffer(self, device: DeviceRef) -> TensorType:
        return MHAAttnKey.dispatch_metadata_spec().tensor_type(device)

    def _get_symbolic_inputs_for_replica(
        self, replica_idx: int, prefix: str, page_namespace: str = ""
    ) -> list[KVCacheInputsPerDevice[TensorType, BufferType]]:
        devices = self.devices_per_replica[replica_idx]
        page_dim, max_pages_dim = self._page_dims(prefix, page_namespace)
        # A Jenga pool tiles one slab at every leaf's own page size, so a
        # quantized leaf holds more scale pages than value pages. A legacy pool
        # binds the two counts equal, which a separate symbol still accepts.
        scale_page_dim = page_namespace + "total_num_scale_pages"

        def _lookup_table(device: DeviceRef) -> TensorType:
            return TensorType(
                DType.uint32,
                shape=[prefix + "batch_size", max_pages_dim],
                device=device,
            )

        return [
            KVCacheInputsPerDevice(
                kv_blocks=BufferType(
                    self.dtype,
                    shape=[page_dim, *self.shape_per_block],
                    device=device,
                ),
                # Read off the buffer's stride when the inputs are bound.
                page_stride=TensorType(
                    DType.int64, shape=[1], device=DeviceRef.CPU()
                ),
                cache_lengths=TensorType(
                    DType.uint32,
                    shape=[prefix + "batch_size"],
                    device=device,
                ),
                lookup_table=_lookup_table(device),
                max_prompt_length=TensorType(
                    DType.uint32,
                    shape=[1],
                    device=DeviceRef.CPU(),
                ),
                max_cache_length=TensorType(
                    DType.uint32,
                    shape=[1],
                    device=DeviceRef.CPU(),
                ),
                kv_scales=BufferType(
                    self.kv_cache_scale_dtype,
                    shape=[scale_page_dim, *self.shape_per_scale_block],
                    device=device,
                )
                if self.quantized_kv_cache
                else None,
                # Present exactly when the scales are.
                scales_page_stride=TensorType(
                    DType.int64, shape=[1], device=DeviceRef.CPU()
                )
                if self.quantized_kv_cache
                else None,
                # Scales share the values' block-id space, so their lookup table
                # matches ``lookup_table``. Present exactly when the scales are.
                scales_lookup_table=_lookup_table(device)
                if self.quantized_kv_cache
                else None,
                attention_dispatch_metadata=self._attn_metadata_buffer(device),
                draft_attention_dispatch_metadata=self._attn_metadata_buffer(
                    device
                )
                if self.speculative_method is not None
                else None,
                split_head_dims=self._split_head_dims_marker,
                mixed_step_split=_mixed_step_split_type(),
            )
            for device in devices
        ]

    def _build_kvcache_inputs_per_device(
        self,
        blocks: Buffer,
        cache_lengths: Buffer,
        lookup_table: Buffer,
        max_prompt_length: Buffer,
        max_cache_length: Buffer,
        kv_scales: Buffer | None,
        scales_lookup_table: Buffer | None,
        target_key: AttnKeyInterface,
        draft_key: AttnKeyInterface | None,
        *,
        page_stride: Buffer,
        scales_page_stride: Buffer | None = None,
        attention_dispatch_metadata: Buffer,
        draft_attention_dispatch_metadata: Buffer | None,
        mixed_step_split: Buffer,
    ) -> KVCacheInputsPerDevice[Buffer, Buffer]:
        return KVCacheInputsPerDevice(
            kv_blocks=blocks,
            page_stride=page_stride,
            cache_lengths=cache_lengths,
            lookup_table=lookup_table,
            max_prompt_length=max_prompt_length,
            max_cache_length=max_cache_length,
            kv_scales=kv_scales,
            scales_page_stride=scales_page_stride,
            scales_lookup_table=scales_lookup_table,
            attention_dispatch_metadata=attention_dispatch_metadata,
            draft_attention_dispatch_metadata=draft_attention_dispatch_metadata,
            split_head_dims=self._split_head_dims_marker,
            mixed_step_split=mixed_step_split,
        )

    @property
    def _split_head_dims_marker(self) -> SplitKVHeadDims | None:
        return SplitKVHeadDims() if self.has_split_head_dims else None


# The cache length past which a sparse MLA dispatch key no longer changes,
# for index strides up to this length: the SM100 split's cache-length rules
# end at 6144 keys, and its split length is the stride once the cache covers
# it. AMD's sparse key ignores the cache.
_SPARSE_MLA_KEY_SATURATION = 8192


@dataclass(kw_only=True)
class MLAKVCacheParams(KVCacheParams):
    """KV cache parameters for multi-latent attention (MLA)."""

    num_q_heads: int
    """Number of query attention heads, required so the MLA decode kernel can
    resolve its dispatch metadata."""

    sparse_indices_stride: int | None = None
    """Selected cache rows per token for sparse MLA, the row stride of the
    indexer's selection; ``None`` for dense MLA. AMD sparse decode splits
    these rows rather than the context. SM100 sparse decode keys follow the
    selected work and its launch policy at supported head counts."""

    sparse_kv_form: MLASparseKVForm | None = None
    """The cache form the SM100 sparse dispatch key assumes, one of
    the :class:`MLASparseKVForm` values; ``None`` derives it from this
    cache's dtype and scales. A leaf whose key only joins another leaf's
    capture identity, such as the indexer's, sets that leaf's form."""

    sparse_fixed_topk: bool = True
    """Whether the sparse decode passes neither per-token top-k lengths nor an
    attention sink. Either one keeps the 128-head NVIDIA split off its relaxed
    page floor, so the dispatch key must know."""

    sparse_row_invariant_verify: bool = False
    """Whether the sparse decode is the row-invariant pin's own verify, whose
    split count the dispatcher sizes from the shape instead of the live cache.
    The key must take the same count as the launch, so only a model that pins
    the split sets this."""

    sparse_physical_indices: bool = False
    """Whether sparse indices already name physical cache rows. NVFP4 always
    uses physical value and scale rows. Other caches default to logical
    positions, keeping policies measured for physical rows off that form."""

    sparse_dispatch_head_dim: int | None = None
    """The MLA row width the sparse dispatch key assumes; ``None`` uses this
    cache's head dimension. An indexer leaf joining an MLA capture identity
    copies that MLA leaf's width."""

    dispatch_kind: str = "mla"
    """The attention kind whose kernel policy resolves this cache's decode
    dispatch. An indexer cache whose kernels size their own launches from the
    host cache bound names its indexer's kind here, so that a capture keys on
    the launch those kernels pick."""

    sparse_offload: bool = False
    """Whether a decoding request may give up this sparse latent cache's older
    pages to a pinned host mirror (Hybrid HiSparse), reading back only the rows
    its indexer selects through a hot buffer. Needs
    :attr:`sparse_indices_stride` and no context parallelism.

    A pipeline artifact records it on the cache's pool leaf for the Mach
    engine. MAX's own KV manager does not read it."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sparse_offload and (
            self.sparse_indices_stride is None
            or self.context_parallel is not None
        ):
            raise ValueError(
                "Only a sparse MLA cache without context parallelism can"
                " offload pages to a host mirror."
            )
        if self.has_split_head_dims:
            raise ValueError(
                "MLA caches one latent per token and has no separate value"
                f" head; got v_head_dim {self.v_head_dim} for head_dim"
                f" {self.head_dim}."
            )
        tp_degree = self.tensor_parallel_degree
        if self.num_q_heads % tp_degree != 0:
            raise ValueError(
                f"Number of query heads ({self.num_q_heads}) must be"
                " divisible by the tensor parallel degree"
                f" ({tp_degree})"
            )

    @property
    def kv_dim(self) -> int:
        """Returns one, the single latent tensor each cache slot holds."""
        return 1

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether every device holds identical KV state."""
        return self.tensor_parallel_degree > 1

    @property
    def n_kv_heads_per_device(self) -> int:
        """Returns one, the single latent head every device holds."""
        return 1

    @property
    def num_q_heads_per_device(self) -> int:
        """Returns the query attention heads on one device."""
        return max(self.num_q_heads // self.tensor_parallel_degree, 1)

    def dispatch_metadata_spec(self) -> DispatchMetadataSpec:
        """Returns the spec :class:`MLAAttnKey` packs into."""
        return MLAAttnKey.dispatch_metadata_spec()

    @property
    def resolved_sparse_kv_form(self) -> MLASparseKVForm:
        """Returns the sparse cache form the dispatch key passes on."""
        if self.sparse_kv_form is not None:
            return self.sparse_kv_form
        if self.is_nvfp4_kv_cache:
            return MLASparseKVForm.NVFP4
        if self.is_fp8_kv_dtype and self.quantized_kv_cache:
            return MLASparseKVForm.SCALED_FP8
        return MLASparseKVForm.PLAIN

    @property
    def resolved_sparse_physical_indices(self) -> bool:
        """Returns whether the sparse dispatch key assumes physical rows."""
        return self.is_nvfp4_kv_cache or self.sparse_physical_indices

    @property
    def resolved_sparse_dispatch_head_dim(self) -> int:
        """Returns the cache row width the sparse dispatch key assumes."""
        if self.sparse_dispatch_head_dim is not None:
            return self.sparse_dispatch_head_dim
        return self.head_dim

    def joining_sparse_dispatch_of(
        self, mla: MLAKVCacheParams
    ) -> MLAKVCacheParams:
        """Returns these params keyed on another MLA leaf's sparse dispatch.

        No kernel reads an indexer leaf's dispatch metadata, but it is part of
        the composite capture key, so it must follow the MLA leaf's key rather
        than move with its own context.

        Args:
            mla: The MLA leaf whose sparse dispatch fields to copy.

        Returns:
            A copy of these params with ``mla``'s resolved sparse dispatch.
        """
        return replace(
            self,
            sparse_indices_stride=mla.sparse_indices_stride,
            sparse_kv_form=mla.resolved_sparse_kv_form,
            sparse_fixed_topk=mla.sparse_fixed_topk,
            sparse_row_invariant_verify=mla.sparse_row_invariant_verify,
            sparse_physical_indices=mla.resolved_sparse_physical_indices,
            sparse_dispatch_head_dim=mla.resolved_sparse_dispatch_head_dim,
        )

    @property
    def dispatch_desc(self) -> AttnDispatchDesc:
        """Returns what the decode dispatch reads of this cache."""
        flags = AttnDispatchFlag.NONE
        if self.sparse_fixed_topk:
            flags |= AttnDispatchFlag.FIXED_TOPK
        if self.resolved_sparse_physical_indices:
            flags |= AttnDispatchFlag.PHYSICAL_INDICES
        if self.sparse_row_invariant_verify:
            flags |= AttnDispatchFlag.ROW_INVARIANT_VERIFY
        if self.dispatch_kind != "mla":
            # Such a policy reads only the step shape and the device.
            return AttnDispatchDesc(kind=self.dispatch_kind)
        return AttnDispatchDesc(
            kind="mla",
            num_q_heads=self.num_q_heads_per_device,
            head_dim=self.resolved_sparse_dispatch_head_dim,
            page_size=self.page_size,
            sparse_indices_stride=(
                self.sparse_indices_stride or ATTN_DISPATCH_UNSET
            ),
            kv_dtype=(
                AttnKVDType.FP8 if self.is_fp8_kv_dtype else AttnKVDType.OTHER
            ),
            kv_form=self.resolved_sparse_kv_form,
            flags=flags,
        )

    def resolve_attn_key(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnKeyInterface:
        """Resolves the decode attention dispatch shape for the given shape.

        Args:
            batch_size: Number of requests in the decode batch.
            max_prompt_length: Per-step query width (``1`` for plain decode,
                ``1 + num_spec_tokens`` for speculative verify).
            max_cache_valid_length: Maximum valid cache length in the batch.

        Returns:
            The resolved :class:`AttnKeyInterface`.
        """
        dispatch = self._resolve_dispatch(
            batch_size, max_prompt_length, max_cache_valid_length
        )
        if dispatch is None:
            # The sentinel of an empty replica or a CPU-only host.
            return MLAAttnKey(
                batch_size=batch_size,
                max_prompt_length=max_prompt_length,
                num_partitions=1,
            )
        if not dispatch.metadata:
            # No kernel reads this cache's record, so only the key holds the
            # launch. Such a policy's key is one scalar, kept as the variant.
            return MLAAttnKey(
                batch_size=batch_size,
                max_prompt_length=max_prompt_length,
                num_partitions=1,
                kernel_variant=dispatch.key[0] if dispatch.key else 0,
            )
        # The dispatch may adjust the batch size and the query width along
        # with the partition count; the record carries the adjusted values.
        adj_batch_size, adj_max_prompt_length, num_partitions = (
            dispatch.metadata
        )
        return MLAAttnKey(
            batch_size=adj_batch_size,
            max_prompt_length=adj_max_prompt_length,
            num_partitions=num_partitions,
            kernel_variant=dispatch.key[1],
        )

    def _resolve_target_key(
        self, assignment: KVCacheAssignments
    ) -> AttnKeyInterface:
        """Resolves the target key with the record's decode view filled in."""
        bc = assignment.batch_characteristics
        whole_batch = self.resolve_attn_key(
            bc.batch_size, bc.max_prompt_length, bc.max_cache_valid_length
        )
        assert isinstance(whole_batch, MLAAttnKey)
        record = assignment.mixed_step_split.to_numpy()
        view = _mixed_step_decode_view(record, bc.batch_size)
        if view is None:
            return whole_batch
        rows, max_query_length, max_cache_length = view
        decode_key = self.resolve_attn_key(
            rows, max_query_length, max_cache_length
        )
        assert isinstance(decode_key, MLAAttnKey)
        return replace(
            whole_batch,
            decode_batch_size=decode_key.batch_size,
            decode_max_prompt_length=decode_key.max_prompt_length,
            decode_num_partitions=decode_key.num_partitions,
        )

    def graph_capture_probe_cache_lengths(
        self, max_cache_length: int, q_max_seq_len: int = 1
    ) -> list[int]:
        """Returns cache lengths to probe for distinct num_partitions.

        A sparse key stops changing once the cache covers both the index
        stride and the split policy's cache-length rules, so probes stop
        there and ``max_cache_length`` stands for every longer cache.
        """
        granularity = 64
        grid_end = max_cache_length
        if self.sparse_indices_stride:
            grid_end = min(
                grid_end,
                max(self.sparse_indices_stride, _SPARSE_MLA_KEY_SATURATION) + 1,
            )
        probe_lengths = (
            [1]
            + list(range(granularity, grid_end, granularity))
            + [max_cache_length]
        )
        return _filter_tiny_cache_lengths(probe_lengths, self.num_draft_tokens)

    def _get_symbolic_inputs_for_replica(
        self, replica_idx: int, prefix: str, page_namespace: str = ""
    ) -> list[KVCacheInputsPerDevice[TensorType, BufferType]]:
        devices = self.devices_per_replica[replica_idx]
        page_dim, max_pages_dim = self._page_dims(prefix, page_namespace)
        # A Jenga pool tiles one slab at every leaf's own page size, so a
        # quantized leaf holds more scale pages than value pages. A legacy pool
        # binds the two counts equal, which a separate symbol still accepts.
        scale_page_dim = page_namespace + "total_num_scale_pages"

        def _lookup_table(device: DeviceRef) -> TensorType:
            return TensorType(
                DType.uint32,
                shape=[prefix + "batch_size", max_pages_dim],
                device=device,
            )

        return [
            KVCacheInputsPerDevice(
                kv_blocks=BufferType(
                    self.dtype,
                    shape=[page_dim, *self.shape_per_block],
                    device=device,
                ),
                # Read off the buffer's stride when the inputs are bound.
                page_stride=TensorType(
                    DType.int64, shape=[1], device=DeviceRef.CPU()
                ),
                cache_lengths=TensorType(
                    DType.uint32,
                    shape=[prefix + "batch_size"],
                    device=device,
                ),
                lookup_table=_lookup_table(device),
                max_prompt_length=TensorType(
                    DType.uint32,
                    shape=[1],
                    device=DeviceRef.CPU(),
                ),
                max_cache_length=TensorType(
                    DType.uint32,
                    shape=[1],
                    device=DeviceRef.CPU(),
                ),
                kv_scales=BufferType(
                    self.kv_cache_scale_dtype,
                    shape=[scale_page_dim, *self.shape_per_scale_block],
                    device=device,
                )
                if self.quantized_kv_cache
                else None,
                # Present exactly when the scales are.
                scales_page_stride=TensorType(
                    DType.int64, shape=[1], device=DeviceRef.CPU()
                )
                if self.quantized_kv_cache
                else None,
                # Scales share the values' block-id space, so their lookup table
                # matches ``lookup_table``. Present exactly when the scales are.
                scales_lookup_table=_lookup_table(device)
                if self.quantized_kv_cache
                else None,
                # The MLA leaf declares a 6-int dispatch buffer; the decode
                # kernels read a 3-value view of it.
                attention_dispatch_metadata=MLAAttnKey.dispatch_metadata_spec().tensor_type(
                    device
                ),
                draft_attention_dispatch_metadata=MLAAttnKey.dispatch_metadata_spec().tensor_type(
                    device
                )
                if self.speculative_method is not None
                else None,
                mla_num_partitions=TensorType(
                    DType.int64, shape=[2], device=DeviceRef.CPU()
                ),
                draft_mla_num_partitions=TensorType(
                    DType.int64, shape=[2], device=DeviceRef.CPU()
                )
                if self.speculative_method is not None
                else None,
                mixed_step_split=_mixed_step_split_type(),
            )
            for device in devices
        ]

    def _build_kvcache_inputs_per_device(
        self,
        blocks: Buffer,
        cache_lengths: Buffer,
        lookup_table: Buffer,
        max_prompt_length: Buffer,
        max_cache_length: Buffer,
        kv_scales: Buffer | None,
        scales_lookup_table: Buffer | None,
        target_key: AttnKeyInterface,
        draft_key: AttnKeyInterface | None,
        *,
        page_stride: Buffer,
        scales_page_stride: Buffer | None = None,
        attention_dispatch_metadata: Buffer,
        draft_attention_dispatch_metadata: Buffer | None,
        mixed_step_split: Buffer,
    ) -> KVCacheInputsPerDevice[Buffer, Buffer]:
        assert isinstance(target_key, MLAAttnKey)
        assert draft_key is None or isinstance(draft_key, MLAAttnKey)
        return KVCacheInputsPerDevice(
            kv_blocks=blocks,
            page_stride=page_stride,
            cache_lengths=cache_lengths,
            lookup_table=lookup_table,
            max_prompt_length=max_prompt_length,
            max_cache_length=max_cache_length,
            kv_scales=kv_scales,
            scales_page_stride=scales_page_stride,
            scales_lookup_table=scales_lookup_table,
            attention_dispatch_metadata=attention_dispatch_metadata,
            draft_attention_dispatch_metadata=draft_attention_dispatch_metadata,
            mla_num_partitions=Buffer.from_numpy(
                np.array(
                    [
                        target_key.num_partitions,
                        target_key.decode_num_partitions,
                    ],
                    dtype=np.int64,
                )
            ),
            draft_mla_num_partitions=Buffer.from_numpy(
                np.array(
                    [draft_key.num_partitions, draft_key.decode_num_partitions],
                    dtype=np.int64,
                )
            )
            if draft_key is not None
            else None,
            mixed_step_split=mixed_step_split,
        )


@dataclass(kw_only=True)
class MSAKVCacheParams(MHAKVCacheParams):
    """KV cache parameters for MiniMax Sparse Attention (MSA).

    A multi-head attention cache whose decode dispatch resolves to an
    :class:`MSAAttnKey`.
    """

    # The MSA kernels address NVFP4 scales with 64-bit offsets.
    nvfp4_max_scale_row_id: ClassVar[int | None] = None

    # TODO(SERVOPT-1502): MSA does not actually consume attention dispatch
    # metadata in its kernel. Once the indexer graph is migrated to a dedicated
    # MSA input record, drop ``attention_dispatch_metadata`` from the symbolic
    # and runtime inputs entirely.
    @property
    def dispatch_desc(self) -> AttnDispatchDesc:
        """Returns what the decode dispatch reads of this cache."""
        return AttnDispatchDesc(kind="msa")

    def dispatch_metadata_spec(self) -> DispatchMetadataSpec:
        """Returns the spec :class:`MSAAttnKey` packs into."""
        return MSAAttnKey.dispatch_metadata_spec()

    def resolve_attn_key(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnKeyInterface:
        """Resolves the decode attention dispatch shape for the given shape."""
        return MSAAttnKey(batch_size=int(batch_size))

    def graph_capture_probe_cache_lengths(
        self, max_cache_length: int, q_max_seq_len: int = 1
    ) -> list[int]:
        """Returns the cache lengths to capture: MSA has one launch shape."""
        return [1, max_cache_length]

    def _attn_metadata_buffer(self, device: DeviceRef) -> TensorType:
        return MSAAttnKey.dispatch_metadata_spec().tensor_type(device)


@dataclass(kw_only=True)
class MSAIndexKVCacheParams(MHAKVCacheParams):
    """KV cache parameters for the MSA indexer's index-K cache.

    The cache holds one key head and no values. Every tensor-parallel device
    holds the whole head, so the head count needn't divide the devices.
    """

    # The MSA kernels address NVFP4 scales with 64-bit offsets.
    nvfp4_max_scale_row_id: ClassVar[int | None] = None

    def __post_init__(self) -> None:
        # Skips the MHA check that the heads divide the devices.
        KVCacheParams.__post_init__(self)

    @property
    def kv_dim(self) -> int:
        """Returns one: the cache holds keys only."""
        return 1

    @property
    def n_kv_heads_per_device(self) -> int:
        """Returns one: every device holds the whole head."""
        return 1

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether more than one tensor-parallel device holds the head."""
        return self.tensor_parallel_degree > 1

    @property
    def dispatch_desc(self) -> AttnDispatchDesc:
        """Returns what the decode dispatch reads of this cache."""
        return AttnDispatchDesc(kind="msa_index")

    def dispatch_metadata_spec(self) -> DispatchMetadataSpec:
        """Returns the spec :class:`MSAIndexAttnKey` packs into."""
        return MSAIndexAttnKey.dispatch_metadata_spec()

    def resolve_attn_key(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnKeyInterface:
        """Resolves the decode attention dispatch shape for the given shape."""
        return MSAIndexAttnKey(batch_size=int(batch_size))

    def graph_capture_probe_cache_lengths(
        self, max_cache_length: int, q_max_seq_len: int = 1
    ) -> list[int]:
        """Returns the cache lengths to capture: one launch shape."""
        return [1, max_cache_length]

    def _attn_metadata_buffer(self, device: DeviceRef) -> TensorType:
        return MSAIndexAttnKey.dispatch_metadata_spec().tensor_type(device)


@dataclass
class RecurrentStateParams(CacheLeafParamInterface):
    """A cache leaf whose entry is a state rather than a span of tokens.

    One fixed-size value carrying every token before it, drawn from the same
    slab, prefix index and eviction order as the attention caches.

    A cache may hold more than one -- a speculative pair keeps a state for
    the target and one for the draft. They are told apart by their regions'
    leaf ids, which name both the pool entry a state binds and the symbolic
    dim it declares, so each state chooses its own.
    """

    leaf_kind: ClassVar[CacheLeafKind] = CacheLeafKind.RECURRENT

    regions: tuple[RecurrentStateRegion, ...]
    """The state leaves one request occupies, in flatten order."""

    devices: Sequence[DeviceRef]
    """Devices to use for the cache."""

    data_parallel_degree: int = 1
    """Degree of data parallelism."""

    page_size: int = 0
    """Tokens a block covers, set only by a cache with no attention leaf.

    Zero otherwise: the attention leaves beside a state declare the pool, and
    no page covers zero tokens, so nothing real collides with it.
    """

    kv_connector_config: KVConnectorConfigInterface = field(
        default_factory=NullKVConnectorConfig
    )
    enable_prefix_caching: bool = False
    enable_dp_cross_replica_prefix_copy: bool = True
    kv_hash_algo: KVHashAlgo = "ahash64"
    kv_hash_seed: bytes | None = None
    speculative_method: SpeculativeMethod | None = None
    num_draft_tokens: int = 0
    """Read only from the leaf a tree takes its pool configuration off."""
    checkpoint_slots: int = 0
    """Checkpoints a forward writes per row at most, into the regions whose
    checkpoint is :class:`CheckpointWritten`: the last dimension of
    ``checkpoint_tokens`` and ``checkpoint_row_ids``. Nonzero exactly when
    a region is written. Temporary, as :data:`RegionCheckpoint` says."""

    def __post_init__(self) -> None:
        if not self.regions:
            raise ValueError("RecurrentStateParams needs at least one region")
        leaf_ids = [region.leaf_id for region in self.regions]
        if len(set(leaf_ids)) != len(leaf_ids):
            raise ValueError(f"Region leaf ids must be unique, got: {leaf_ids}")
        self.regions = tuple(self.regions)
        written = any(region.writes_checkpoints for region in self.regions)
        if written != (self.checkpoint_slots > 0):
            raise ValueError(
                f"{self.checkpoint_slots} checkpoint slots, but"
                f" {'a' if written else 'no'} region writes checkpoints"
            )
        for region in self.regions:
            if region.scratch and not isinstance(
                region.checkpoint, CheckpointNone
            ):
                raise ValueError(
                    f"scratch region {region.leaf_id!r} is never published,"
                    f" so it declares no checkpoint, got {region.checkpoint}"
                )

    @property
    def n_devices(self) -> int:
        """The number of devices the state is spread over."""
        return len(self.devices)

    @property
    def tensor_parallel_degree(self) -> int:
        """The tensor-parallel degree."""
        return self.n_devices // self.data_parallel_degree

    @property
    def replicates_kv_across_tp(self) -> bool:
        """False: a state's rows hold one device's shard of the heads."""
        return False

    @cached_property
    def devices_per_replica(self) -> Sequence[Sequence[DeviceRef]]:
        """The devices each replica holds, grouped by replica."""
        return split_into_groups(self.devices, self.data_parallel_degree)

    @property
    def bytes_per_state(self) -> int:
        """Bytes one request's state occupies on one device, every layer."""
        return sum(region.bytes_per_page for region in self.regions)

    def slab_to_row_views(
        self, slabs: Sequence[Buffer]
    ) -> dict[str, list[Buffer]]:
        """Converts one replica's slabs into the rows its kernels index.

        Args:
            slabs: That replica's ``[num_huge_blocks, huge_page_bytes]``
                uint8 slab, one per device.

        Returns:
            One entry per leaf, holding a view per device in the order
            ``slabs`` came in.
        """
        views: dict[str, list[Buffer]] = {}
        for region in self.regions:
            row_bytes = region.row_elements * region.dtype.size_in_bytes
            views[region.leaf_id] = []
            for slab in slabs:
                num_rows, remainder = divmod(slab.num_elements, row_bytes)
                # A page is a whole number of rows, so the flat view a
                # kernel indexes is uniformly strided.
                assert remainder == 0, (
                    f"leaf {region.leaf_id!r} has {row_bytes} B rows, which"
                    f" do not tile a {slab.num_elements} B slab"
                )
                # The pool itself is indexed at 64 bits, but the row ids the
                # kernels take are int32 (see the KDA ops in
                # max.nn._graph_ops.state_space.kimi_delta), so a slab with more rows
                # than that would silently alias deep rows onto the front.
                if num_rows > _MAX_INT32_ROW_ID:
                    raise ValueError(
                        f"leaf {region.leaf_id!r} would have {num_rows} rows"
                        f" of {row_bytes} B in a {slab.num_elements} B slab,"
                        f" but kernels address rows with int32 ids, so at most"
                        f" {_MAX_INT32_ROW_ID} fit; reduce the KV cache memory"
                        " budget or use a larger row"
                    )
                views[region.leaf_id].append(
                    slab.view(region.dtype, [num_rows, *region.row_shape])
                )
        return views

    def slab_to_bound_views(
        self, slabs: Sequence[Buffer]
    ) -> Mapping[str, list[Buffer]]:
        """Returns each leaf's rows, keyed where its layers read them."""
        rows = self.slab_to_row_views(slabs)
        return {
            region.pool_key: rows[region.leaf_id] for region in self.regions
        }

    @property
    def bytes_per_block(self) -> int:
        """Returns zero: a state's page is a per-request cost.

        It is not a cost per token.
        """
        return 0

    def allocate_buffers(
        self, total_num_pages: int, _prefix: str = ""
    ) -> list[KVCacheBufferInterface]:
        """Returns nothing: a state draws from a slab it does not allocate."""
        return []

    def slab_to_buffer_views(
        self,
        buffers: Sequence[Buffer],
        padded_page_bytes: Mapping[str, int] | None = None,
        _prefix: str = "",
    ) -> KVCacheBufferInterface:
        """Returns each leaf's pages, one state per page."""
        padded = padded_page_bytes or {}
        return RecurrentStateBuffer(
            pages={
                region.leaf_id: [
                    page_view(
                        slab,
                        (region.bytes_per_page,),
                        DType.uint8,
                        padded.get(region.leaf_id),
                    )
                    for slab in buffers
                ]
                for region in self.regions
            }
        )

    def get_symbolic_inputs(
        self, namespace: str = ""
    ) -> tuple[RecurrentStateInputsPerDevice[TensorType, BufferType], ...]:
        """Returns the symbolic inputs for the state leaves.

        ``namespace`` is unused: the region ids are already distinct.
        """

        def leaf(
            region: RecurrentStateRegion, device: DeviceRef, batch_dim: str
        ) -> RecurrentLeafInputs[TensorType, BufferType]:
            pool_shape: list[str | int] = [region.rows_dim]
            pool_shape.extend(region.row_shape)
            rows_shape: list[str | int] = [region.num_layers, batch_dim]
            checkpoint_shape = [*rows_shape, self.checkpoint_slots]
            return RecurrentLeafInputs(
                pool=BufferType(region.dtype, shape=pool_shape, device=device),
                live_row_ids=TensorType(
                    DType.uint32, shape=rows_shape, device=device
                ),
                checkpoint_row_ids=TensorType(
                    DType.uint32, shape=checkpoint_shape, device=device
                )
                if region.writes_checkpoints
                else None,
            )

        per_device: list[
            RecurrentStateInputsPerDevice[TensorType, BufferType]
        ] = []
        for replica_idx, devices in enumerate(self.devices_per_replica):
            batch_dim = f"replica_{replica_idx}_batch_size"
            for device in devices:
                per_device.append(
                    RecurrentStateInputsPerDevice(
                        leaves=tuple(
                            leaf(region, device, batch_dim)
                            for region in self.regions
                        ),
                        checkpoint_tokens=TensorType(
                            DType.int32,
                            shape=[batch_dim, self.checkpoint_slots],
                            device=device,
                        )
                        if self.checkpoint_slots
                        else None,
                    )
                )
        return tuple(per_device)

    @cached_property
    def _kv_symbolic_treedef(self) -> tree.TreeDef:
        # TODO(SERVOPT-1505): avoid flattening symbolic inputs only to retain TreeDef for unflatten.
        return tree.flatten(self.get_symbolic_inputs())[1]

    def unflatten_kv_inputs(
        self, it: Iterator[Any]
    ) -> tuple[RecurrentStateInputsPerDevice[TensorValue, BufferValue], ...]:
        """Rebuilds the per-leaf KV inputs from the flattened list."""
        return tuple(
            tree.leaves(
                tree.unflatten(self._kv_symbolic_treedef, it, exact=False),
                leaf=RecurrentStateInputsPerDevice,
            )
        )

    def build_runtime_inputs(
        self,
        assignments: Sequence[KVCacheAssignments],
        buffers: Sequence[KVCacheBufferInterface],
        _prefix: str = "",
        *,
        staging: GraphInputStagingInterface | None = None,
    ) -> tuple[RecurrentStateInputsPerDevice[Buffer, Buffer], ...]:
        """Gathers this forward's state rows, replica-major.

        ``buffers`` is unused: a state's pool is staged in the assignment
        alongside the rows that address it.
        """
        inputs: list[RecurrentStateInputsPerDevice[Buffer, Buffer]] = []
        for replica_idx, assignment in enumerate(assignments):
            for staged in assignment.staged_by_device:
                leaves: list[RecurrentLeafInputs[Buffer, Buffer]] = []
                tokens: Buffer | None = None
                for region in self.regions:
                    keys = [region.leaf_id, region.pool_key]
                    if region.writes_checkpoints:
                        keys += [
                            region.checkpoint_rows_key,
                            region.checkpoint_tokens_key,
                        ]
                    missing = [key for key in keys if key not in staged]
                    if missing:
                        raise ValueError(
                            f"Replica {replica_idx} staged no {missing} for"
                            f" state leaf {region.leaf_id!r}"
                        )
                    checkpoint_rows = None
                    if region.writes_checkpoints:
                        checkpoint_rows = staged[region.checkpoint_rows_key]
                        if tokens is None:
                            tokens = staged[region.checkpoint_tokens_key]
                    leaves.append(
                        RecurrentLeafInputs(
                            pool=staged[region.pool_key],
                            live_row_ids=staged[region.leaf_id],
                            checkpoint_row_ids=checkpoint_rows,
                        )
                    )
                inputs.append(
                    RecurrentStateInputsPerDevice(
                        leaves=tuple(leaves), checkpoint_tokens=tokens
                    )
                )
        return tuple(inputs)

    def staged_dispatch_metadata(
        self, _prefix: str = ""
    ) -> Mapping[str, DispatchMetadataSpec]:
        """Nothing: a state cache resolves no attention dispatch."""
        return {}

    def leaves(self, _prefix: str = "") -> Mapping[str, KVLeafRegion]:
        """Returns one pool leaf per state leaf, each one state wide.

        A region marked ``scratch`` lands in the scratch group rather than the
        recurrent one, so the same tree can declare a published state and the
        per-request scratch that rides beside it.

        ``_prefix`` is unused, so the pool key and the name a layer asks for
        stay the same string.
        """

        def leaf(region: RecurrentStateRegion) -> KVLeafRegion:
            cls = (
                ScratchRecurrentKVLeafRegion
                if region.scratch
                else RecurrentKVLeafRegion
            )
            group_id = (
                KVCacheGroupId.scratch()
                if region.scratch
                else KVCacheGroupId.recurrent()
            )
            return cls(
                leaf_id=region.leaf_id,
                group_id=group_id,
                bytes_per_page=region.bytes_per_page,
                region=region,
                checkpoint_slots=self.checkpoint_slots,
            )

        return {region.leaf_id: leaf(region) for region in self.regions}


def recurrent_leaves(
    params: CacheLeafParamInterface,
) -> list[RecurrentStateParams]:
    """Returns every state a cache keeps, in tree order."""
    if isinstance(params, RecurrentStateParams):
        return [params]
    if isinstance(params, MultiKVCacheParams):
        return [
            state
            for child in params.children.values()
            for state in recurrent_leaves(child)
        ]
    return []


def recurrent_leaf(
    params: CacheLeafParamInterface,
) -> RecurrentStateParams | None:
    """Returns the first state a cache keeps, or ``None`` if it keeps none."""
    states = recurrent_leaves(params)
    return states[0] if states else None


def _is_attention(
    child: CacheLeafParamInterface,
) -> TypeGuard[KVCacheParamInterface]:
    """Returns whether an attention op reads this child of a cache tree."""
    return child.leaf_kind is CacheLeafKind.ATTENTION


def _agreed_pool(
    children: Mapping[str, CacheLeafParamInterface],
) -> CacheLeafParamInterface:
    """Returns a child the pool's configuration is read off.

    Every child that declares one must agree, so which is returned cannot
    matter.

    Raises:
        ValueError: If no child declares a pool, or if two disagree.
    """
    params = [child for child in children.values() if child.page_size]
    if not params:
        raise ValueError(
            "A cache tree takes its page size and pool configuration from a"
            " child that declares one, and none of these does."
        )
    first = params[0]
    page_sizes = {p.page_size for p in params}
    if len(page_sizes) > 1:
        raise ValueError(
            f"All params must use the same page size, got: {page_sizes}"
        )

    data_parallel_degrees = {p.data_parallel_degree for p in params}
    if len(data_parallel_degrees) > 1:
        raise ValueError(
            "All params must use the same data parallel degree, got:"
            f" {data_parallel_degrees}"
        )

    devices = {tuple(p.devices) for p in params}
    if len(devices) > 1:
        raise ValueError(
            f"All params must use the same number of devices, got: {devices}"
        )

    enable_prefix_caching = {p.enable_prefix_caching for p in params}
    if len(enable_prefix_caching) > 1:
        raise ValueError(
            "All params must use the same enable_prefix_caching, got:"
            f" {enable_prefix_caching}"
        )

    enable_dp_cross_replica_prefix_copy = {
        p.enable_dp_cross_replica_prefix_copy for p in params
    }
    if len(enable_dp_cross_replica_prefix_copy) > 1:
        raise ValueError(
            "All params must use the same"
            " enable_dp_cross_replica_prefix_copy, got:"
            f" {enable_dp_cross_replica_prefix_copy}"
        )

    # ``KVConnectorConfig`` is not hashable, so compare by equality against
    # the first rather than collapsing into a set.
    if any(p.kv_connector_config != first.kv_connector_config for p in params):
        raise ValueError(
            "All params must use the same kv_connector_config, got:"
            f" {[p.kv_connector_config for p in params]}"
        )

    speculative_methods = {p.speculative_method for p in params}
    if len(speculative_methods) > 1:
        raise ValueError(
            "All params must use the same speculative_method, got:"
            f" {speculative_methods}"
        )

    num_draft_tokens_set = {p.num_draft_tokens for p in params}
    if len(num_draft_tokens_set) > 1:
        raise ValueError(
            "All params must use the same num_draft_tokens, got:"
            f" {num_draft_tokens_set}"
        )

    kv_hash_algos = {p.kv_hash_algo for p in params}
    if len(kv_hash_algos) > 1:
        raise ValueError(
            f"All params must use the same kv_hash_algo, got: {kv_hash_algos}"
        )

    kv_hash_seeds = {p.kv_hash_seed for p in params}
    if len(kv_hash_seeds) > 1:
        raise ValueError(
            f"All params must use the same kv_hash_seed, got: {kv_hash_seeds}"
        )
    return first


_Child = TypeVar("_Child", bound=CacheLeafParamInterface)


@dataclass(frozen=True)
class MultiKVCacheParams(KVCacheParamInterface):
    """Aggregates multiple cache parameter sets into a recursive tree.

    Children may be leaf :class:`KVCacheParams` instances or nested
    :class:`MultiKVCacheParams` subtrees, so arbitrarily deep hierarchies
    are supported (such as ``{target: {sliding, mla}, draft: mha}``). The
    whole tree is consumed through the :class:`KVCacheParamInterface` —
    callers never need to know how many blocks that is.

    A :class:`RecurrentStateParams` is a child like any other, but answers
    fewer questions, so attention-only aggregates run over
    ``_attention_children``.
    """

    children: dict[str, CacheLeafParamInterface]
    """Cache parameter sets to aggregate. Values may be leaf
    :class:`KVCacheParams` or :class:`RecurrentStateParams` instances, or
    nested :class:`MultiKVCacheParams` trees."""

    @property
    def leaf_kind(self) -> CacheLeafKind:
        """Attention where the subtree holds any, else recurrent."""
        return (
            CacheLeafKind.ATTENTION
            if self._attention_children
            else CacheLeafKind.RECURRENT
        )

    page_size: int
    """Number of tokens per page, a value every child cache must share."""
    data_parallel_degree: int
    """Degree of data parallelism, a value every child cache must share."""
    devices: Sequence[DeviceRef]
    """Devices to use for the KV caches."""
    kv_connector_config: KVConnectorConfigInterface
    """The KV connector's type and settings, a value every child must
    share."""
    enable_prefix_caching: bool = False
    """Whether prefix caching is enabled, a value every child must share."""
    enable_dp_cross_replica_prefix_copy: bool = True
    """Whether a DP cross-replica prefix copy may serve a hit."""
    kv_hash_algo: KVHashAlgo = "ahash64"
    """Hash algorithm used for block identity."""
    kv_hash_seed: bytes | None = None
    """Resolved cluster seed for ``sha256``."""
    speculative_method: SpeculativeMethod | None = None
    """Speculative decoding method propagated from ``SpeculativeConfig``."""
    num_draft_tokens: int = 0
    """Total draft tokens generated per speculative iteration."""

    @classmethod
    def from_params(
        cls,
        params: Mapping[str, CacheLeafParamInterface],
    ) -> MultiKVCacheParams:
        """Creates a :class:`MultiKVCacheParams` from one or more param sets.

        Children may be leaf :class:`KVCacheParams` instances, one
        :class:`RecurrentStateParams`, or nested
        :class:`MultiKVCacheParams` trees, enabling arbitrarily deep KV
        cache hierarchies (such as ``{target: {sliding, mla}, draft: mha}``).
        All children must share the same ``page_size``,
        ``data_parallel_degree``, ``n_devices``, and
        ``kv_connector_config`` values.

        Args:
            params: Named mapping of :class:`CacheLeafParamInterface`
                instances to aggregate. At least one must be a cache an
                attention op reads, since the pool's configuration is read
                off one.

        Returns:
            A new :class:`MultiKVCacheParams` aggregating all provided params.

        Raises:
            ValueError: If no params are provided, or if none of them is a
                cache an attention op reads.
        """
        if len(params) == 0:
            raise ValueError("MultiKVCacheParams requires at least one param.")
        first = _agreed_pool(params)
        return cls(
            children=dict(params),
            page_size=first.page_size,
            data_parallel_degree=first.data_parallel_degree,
            devices=first.devices,
            kv_connector_config=first.kv_connector_config,
            enable_prefix_caching=first.enable_prefix_caching,
            enable_dp_cross_replica_prefix_copy=(
                first.enable_dp_cross_replica_prefix_copy
            ),
            kv_hash_algo=first.kv_hash_algo,
            kv_hash_seed=first.kv_hash_seed,
            speculative_method=first.speculative_method,
            num_draft_tokens=first.num_draft_tokens,
        )

    def __post_init__(self) -> None:
        """Validates that all params have consistent page size."""
        if not self.children:
            raise ValueError(
                "MultiKVCacheParams requires at least one param set."
            )

        # A leaf id keys the pool's leaves and names the symbolic dim sizing
        # its rows, so a duplicate collides in both.
        seen: dict[str, str] = {}
        for key, child in self.children.items():
            for state in recurrent_leaves(child):
                for region in state.regions:
                    clash = seen.setdefault(region.leaf_id, key)
                    if clash != key:
                        raise ValueError(
                            f"Recurrent states {clash!r} and {key!r} both"
                            f" declare leaf {region.leaf_id!r}; give each"
                            " state its own leaf ids."
                        )

    def child(self, key: str, kind: type[_Child]) -> _Child:
        """Returns the child at ``key`` as the ``kind`` it must be.

        Raises:
            KeyError: If the tree has no child at ``key``.
            TypeError: If the child at ``key`` is not a ``kind``.
        """
        child = self.children[key]
        if not isinstance(child, kind):
            raise TypeError(
                f"Cache child {key!r} is a {type(child).__name__}, but the"
                f" caller reads it as a {kind.__name__}."
            )
        return child

    @cached_property
    def _attention_children(self) -> dict[str, KVCacheParamInterface]:
        """The children an attention op reads."""
        return {
            key: child
            for key, child in self.children.items()
            if _is_attention(child)
        }

    @property
    def n_devices(self) -> int:
        """Returns the number of devices."""
        return len(self.devices)

    @property
    def bytes_per_block(self) -> int:
        """Total bytes per block across all KV caches.

        Since all caches allocate memory for the same sequence, the total
        memory cost per block is the sum across all param sets.
        """
        return sum(p.bytes_per_block for p in self.children.values())

    def get_symbolic_inputs(
        self, namespace: str = ""
    ) -> dict[str, KVCacheInputs[TensorType, BufferType]]:
        """Returns the symbolic inputs for the KV cache tree.

        Each child inherits a distinct namespace so sibling groups' page-pool
        dims stay independent; nested subtrees compose the prefix.
        """
        # OrderedDict: the graph declares its inputs in child-declaration order
        # (children, then state), and tree.flatten preserves an OrderedDict's
        # order rather than sorting keys like a plain dict.
        return OrderedDict(
            (k, p.get_symbolic_inputs(namespace=f"{namespace}{k}_"))
            for k, p in self.children.items()
        )

    @cached_property
    def _kv_symbolic_treedef(self) -> tree.TreeDef:
        # TODO(SERVOPT-1505): avoid flattening symbolic inputs only to retain TreeDef for unflatten.
        return tree.flatten(self.get_symbolic_inputs())[1]

    def unflatten_kv_inputs(
        self, it: Iterator[Any]
    ) -> dict[str, KVCacheInputs[TensorValue, BufferValue]]:
        """Unflattens the KV cache inputs from a graph-input iterator."""
        inputs = tree.unflatten(self._kv_symbolic_treedef, it, exact=False)
        assert isinstance(inputs, dict)
        return inputs

    def unflatten_basic_kv_tree(
        self, it: Iterator[Any]
    ) -> tuple[list[KVCacheInputsPerDevice[TensorValue, BufferValue]], ...]:
        """Unflattens a basic KV tree from a graph-input iterator.

        Requires that the model is a basic height-1 tree. This method does not work
        on nested trees.

        Returns one entry per attention child, in declaration order.
        """
        kv_tree = self.unflatten_kv_inputs(it)
        out: list[list[KVCacheInputsPerDevice[TensorValue, BufferValue]]] = []
        for key in self._attention_children:
            child = kv_tree[key]
            # A nested (height > 1) child unflattens to a dict subtree, not the
            # flat per-device tuple this shortcut requires.
            if not isinstance(child, tuple):
                raise ValueError("Unable to flatten nested KV tree")
            out.append(tree.leaves(child, leaf=KVCacheInputsPerDevice))
        return tuple(out)

    @property
    def maps_pages_on_demand(self) -> bool:
        """Whether every child is an attention cache that maps on demand."""
        return all(
            _is_attention(child) and child.maps_pages_on_demand
            for child in self.children.values()
        )

    @property
    def replicates_kv_across_tp(self) -> bool:
        """Whether every device holds identical KV state.

        A leaf's own answer, not the tree's: an MHA leaf shards its heads
        where an MLA one replicates its latent, so siblings can differ.
        """
        attention = list(self._attention_children.values())
        if attention:
            return attention[0].replicates_kv_across_tp
        states = recurrent_leaves(self)
        assert states, "a cache tree holds attention leaves or state leaves"
        return states[0].replicates_kv_across_tp

    @property
    def tensor_parallel_degree(self) -> int:
        """Returns the tensor parallel degree."""
        return self.n_devices // self.data_parallel_degree

    def resolve_attn_key(
        self,
        batch_size: int,
        max_prompt_length: int,
        max_cache_valid_length: int,
    ) -> AttnKeyInterface:
        """Resolves the dispatch shape tree mirroring the attention caches."""
        return MultiAttnKey.from_dict(
            {
                k: p.resolve_attn_key(
                    batch_size, max_prompt_length, max_cache_valid_length
                )
                for k, p in self._attention_children.items()
            }
        )

    def graph_capture_probe_cache_lengths(
        self, max_cache_length: int, q_max_seq_len: int = 1
    ) -> list[int]:
        """Returns the union of probe cache lengths across all child caches."""
        lengths: set[int] = set()
        for p in self._attention_children.values():
            lengths.update(
                p.graph_capture_probe_cache_lengths(
                    max_cache_length, q_max_seq_len
                )
            )
        return sorted(lengths)

    def allocate_buffers(
        self, total_num_pages: int, _prefix: str = ""
    ) -> list[KVCacheBufferInterface]:
        """Allocates per-replica buffers for every cache in the tree.

        Returns one :class:`MultiKVCacheBuffer` per data-parallel replica,
        each holding that replica's :class:`KVCacheBuffer` for every child
        that allocates one.
        """
        per_key = {
            k: p.allocate_buffers(total_num_pages, _prefix + k + ".")
            for k, p in self.children.items()
        }
        return [
            MultiKVCacheBuffer(
                children={
                    k: buffers[replica_idx]
                    for k, buffers in per_key.items()
                    if buffers
                }
            )
            for replica_idx in range(self.data_parallel_degree)
        ]

    def build_runtime_inputs(
        self,
        assignments: Sequence[KVCacheAssignments],
        buffers: Sequence[KVCacheBufferInterface],
        _prefix: str = "",
        *,
        staging: GraphInputStagingInterface | None = None,
    ) -> KVCacheInputs[Buffer, Buffer]:
        """Builds the runtime KV-cache tree spanning all replicas.

        Each child builds itself from every replica's assignment plus that
        replica's child buffer, if it allocated one; the per-replica
        assignment (cache lengths / lookup table / dispatch shape / state
        rows) is shared across child caches since they all map the same
        sequence. The tree comes out in the order the graph declared its
        inputs.
        """
        multi_buffers: list[MultiKVCacheBuffer] = []
        for buffer in buffers:
            assert isinstance(buffer, MultiKVCacheBuffer)
            multi_buffers.append(buffer)
        # OrderedDict so the runtime tree flattens in the same
        # child-declaration order the graph declared its inputs (see
        # get_symbolic_inputs).
        return OrderedDict(
            (
                k,
                p.build_runtime_inputs(
                    assignments,
                    [b.children[k] for b in multi_buffers if k in b.children],
                    _prefix=_prefix + k + ".",
                    # The prefix is what keeps the children's metadata apart;
                    # without it they would stage under the one name.
                    staging=staging,
                ),
            )
            for k, p in self.children.items()
        )

    def staged_dispatch_metadata(
        self, _prefix: str = ""
    ) -> Mapping[str, DispatchMetadataSpec]:
        """The metadata every child stages, under the child's own prefix."""
        staged: dict[str, DispatchMetadataSpec] = {}
        for name, child in self.children.items():
            staged.update(child.staged_dispatch_metadata(_prefix + name + "."))
        return staged

    def leaves(self, _prefix: str = "") -> Mapping[str, KVLeafRegion]:
        """Returns the leaves of every child, prefixed by the child's name."""
        contributions = [
            v.leaves(_prefix + k + ".") for k, v in self.children.items()
        ]

        leaves: dict[str, KVLeafRegion] = {}
        for contribution in contributions:
            for leaf_id, leaf in contribution.items():
                if leaf_id in leaves:
                    raise ValueError(f"Duplicate cache leaf {leaf_id!r}")
                leaves[leaf_id] = leaf
        return leaves

    def slab_to_bound_views(
        self, slabs: Sequence[Buffer]
    ) -> Mapping[str, list[Buffer]]:
        """Returns whatever the children bind, in one mapping.

        Keys come from the leaves, which are unique across the tree.
        """
        bound: dict[str, list[Buffer]] = {}
        for child in self.children.values():
            bound.update(child.slab_to_bound_views(slabs))
        return bound

    def slab_to_buffer_views(
        self,
        buffers: Sequence[Buffer],
        padded_page_bytes: Mapping[str, int] | None = None,
        _prefix: str = "",
    ) -> KVCacheBufferInterface:
        """Converts a slab of memory into every child's view of it."""
        return MultiKVCacheBuffer(
            children={
                child_id: child.slab_to_buffer_views(
                    buffers, padded_page_bytes, _prefix + child_id + "."
                )
                for child_id, child in self.children.items()
            },
        )


def spec_decode_cache_slack(params: KVCacheParamInterface) -> int:
    """Computes the extra KV positions a request may occupy past ``max_seq_len``.

    A speculative-decode step can over-speculate past the per-request
    ``max_seq_len`` cap into this slack (the KV pool reserves it beyond
    ``max_seq_len``), so any per-request sizing derived from ``max_seq_len``
    -- the pool's page budget, the sparse-indexer score scratch and so on -- must
    add it. Centralized here so ``_compute_seq_len``, pool sizing, and
    ``OverlapTextGenerationPipeline._effective_max_cache_length`` stay in sync.

    Args:
        params: The KV cache parameters. The speculative-decoding fields
            (``num_draft_tokens`` and ``num_draft_tokens_per_step``) determine
            the slack.

    Returns:
        The number of extra KV positions to reserve past ``max_seq_len``, or
        ``0`` when speculative decoding is off.
    """
    if params.num_draft_tokens <= 0:
        return 0
    # Worst case matching ``_compute_seq_len``: drafts verified and written next
    # batch (2x), the prior overlap batch's drafts assumed accepted (1x), the
    # DFlash block-draft slot, and the FUTURE_TOKEN placeholder.
    block_draft_extra = (
        1 if params.num_draft_tokens_per_step == params.num_draft_tokens else 0
    )
    return 3 * params.num_draft_tokens + block_draft_extra + 1


def max_pages_per_request(
    params: KVCacheParamInterface, max_seq_len: int
) -> int:
    """Returns the most KV pages one request can address.

    This is the width of a request's row in the page lookup table: its
    longest sequence plus the speculative-decode slack, in pages.

    Args:
        params: The KV cache parameters.
        max_seq_len: The longest request, before speculative slack.

    Returns:
        The page count.
    """
    return ceildiv(
        max_seq_len + spec_decode_cache_slack(params), params.page_size
    )


def compute_num_device_blocks(
    params: KVCacheParamInterface,
    available_cache_memory: int,
    max_batch_size: int | None,
    max_seq_len: int | None,
    require_max_seq_len_fits: bool = False,
    include_null_block: bool = False,
) -> int:
    """Computes the number of blocks that can be allocated based on the available cache memory.

    The number of blocks returned is for a single replica. Each replica will
    have the same number of blocks.

    Args:
        params: The KV cache parameters to allocate blocks for.
        available_cache_memory: The amount of cache memory available across all devices.
        max_batch_size: The maximum batch size, or None.
        max_seq_len: The maximum sequence length, or None.
        require_max_seq_len_fits: When True, raise if a single request at
            ``max_seq_len`` cannot fit in the allocable device blocks. Set
            only when allocating a uniform pool; memory estimation probes
            oversized configs on purpose.
        include_null_block: Whether to include room for the null block. The
            limited path adds it to the required total; the unlimited path
            reserves one allocable block for it. A budget that leaves no
            request page after the null block raises.

    Returns:
        The number of blocks that can be allocated for a single replica.
    """
    # Compute upper bound of total number of pages required. A speculative
    # step can grow a request past max_seq_len into the pool's draft-token
    # slack, so budget the per-request pages on that same bound; otherwise the
    # pool caps short of what the scheduler is allowed to reserve.
    max_blocks_per_req: int | None = None
    max_total_blocks: int | None = None
    if max_seq_len is not None and max_batch_size is not None:
        max_seq_len_with_slack = max_seq_len + spec_decode_cache_slack(params)
        max_blocks_per_req = math.ceil(
            max_seq_len_with_slack / params.page_size
        )
        max_total_blocks = max_blocks_per_req * max_batch_size
        if include_null_block:
            max_total_blocks += 1

    if params.bytes_per_block == 0:
        # Nothing here costs per token, so memory does not divide into equal
        # blocks. Every leaf plateaus instead -- a state keeps its live block
        # and one checkpoint however long a request runs.
        slots = ceildiv(max_seq_len, params.page_size) if max_seq_len else 1
        per_request = max(
            (
                leaf.blocks_to_reserve(
                    slots, enable_prefix_caching=params.enable_prefix_caching
                )
                for leaf in params.leaves().values()
            ),
            default=0,
        )
        blocks = per_request * (max_batch_size or 1)
        return blocks + 1 if include_null_block else blocks

    # Compute total number of blocks allocatable based on available memory.
    available_cache_memory_per_replica = (
        available_cache_memory // params.data_parallel_degree
    )
    num_allocable_blocks = (
        available_cache_memory_per_replica // params.bytes_per_block
    )

    if max_total_blocks is not None:
        num_blocks = min(num_allocable_blocks, max_total_blocks)
    elif include_null_block:
        # The unlimited path sizes the whole pool for requests. Reserve the
        # null block's page so the capacity it reports leaves room for it.
        num_blocks = num_allocable_blocks - 1
    else:
        num_blocks = num_allocable_blocks

    # Check if we are allocating sufficient blocks.
    # If not, raise a warning or error.
    single_page_size_bytes_str = to_human_readable_bytes(params.bytes_per_block)
    cache_memory_str = to_human_readable_bytes(
        available_cache_memory_per_replica
    )
    devices_per_replica = params.n_devices // params.data_parallel_degree
    across_x_devices_str = (
        f" across {devices_per_replica} devices"
        if devices_per_replica > 1
        else ""
    )
    if num_allocable_blocks == 0:
        raise RuntimeError(
            "Insufficient cache memory to allocate even a single page.\n"
            f"One page requires {single_page_size_bytes_str} but only "
            f"{cache_memory_str} are available{across_x_devices_str}."
        )

    if include_null_block:
        # The null block holds no request. The limited path counts it in
        # num_blocks; the unlimited path already reserved its page out.
        request_blocks = (
            num_blocks - 1 if max_total_blocks is not None else num_blocks
        )
        if request_blocks < 1:
            two_pages_str = to_human_readable_bytes(2 * params.bytes_per_block)
            raise RuntimeError(
                "Insufficient cache memory to allocate the null block plus"
                " a single request page.\nThe null block and one request page"
                f" require {two_pages_str} but only {cache_memory_str} are"
                f" available{across_x_devices_str}."
            )

    if max_batch_size is not None and max_batch_size > num_allocable_blocks:
        memory_needed_str = to_human_readable_bytes(
            max_batch_size * params.bytes_per_block
        )
        logger.warning(
            "Insufficient cache memory to support a batch containing"
            f" {max_batch_size} requests with one token per request. Need to"
            f" allocate at least {max_batch_size} pages ({memory_needed_str}),"
            f" but only have enough memory for {num_allocable_blocks} pages"
            f" ({cache_memory_str}{across_x_devices_str})."
        )

    # A page of every leaf per slot is the uniform pool's cost model, so only
    # its allocator may judge whether a request fits.
    if (
        require_max_seq_len_fits
        and max_blocks_per_req is not None
        and max_blocks_per_req > num_allocable_blocks
    ):
        memory_needed_str = to_human_readable_bytes(
            max_blocks_per_req * params.bytes_per_block
        )
        slack = spec_decode_cache_slack(params)
        slack_str = (
            f" (plus {slack} speculative-decode slack tokens)"
            if slack > 0
            else ""
        )
        raise RuntimeError(
            "Insufficient cache memory to support a batch containing one"
            f" request at the max sequence length of {max_seq_len} tokens"
            f"{slack_str}. Need to allocate at least {max_blocks_per_req} pages"
            f" ({memory_needed_str}), but only have enough memory for"
            f" {num_allocable_blocks} pages"
            f" ({cache_memory_str}{across_x_devices_str})."
            " A request approaching the max sequence length would"
            " exhaust the KV cache and crash the model worker. Reduce"
            " --max-length to at most"
            f" {num_allocable_blocks * params.page_size} or increase the"
            " available KV cache memory (e.g. raise"
            " --device-memory-utilization)."
        )

    return num_blocks


def estimated_memory_size(
    params: KVCacheParamInterface,
    available_cache_memory: int,
    max_batch_size: int,
    max_seq_len: int,
    include_null_block: bool = False,
) -> int:
    """Computes the estimated memory size of the KV cache used by all replicas.

    Args:
        params: The KV cache parameters to size.
        available_cache_memory: The amount of cache memory available across all devices.
        max_batch_size: The maximum batch size.
        max_seq_len: The maximum sequence length.
        include_null_block: Whether to include room for the null block.

    Returns:
        The estimated memory usage of the KV cache in bytes.
    """
    num_device_blocks = compute_num_device_blocks(
        available_cache_memory=available_cache_memory,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        params=params,
        include_null_block=include_null_block,
    )
    bytes_per_block = params.bytes_per_block or (
        sum(leaf.bytes_per_page for leaf in params.leaves().values())
        * params.tensor_parallel_degree
    )
    return num_device_blocks * bytes_per_block * params.data_parallel_degree


def compute_max_seq_len_fitting_in_cache(
    params: KVCacheParamInterface,
    available_cache_memory: int,
    include_null_block: bool = False,
) -> int | None:
    """Computes the maximum sequence length that can fit in the available memory.

    Args:
        params: The KV cache parameters to size for.
        available_cache_memory: The amount of cache memory available across
            all devices.
        include_null_block: Whether to include room for the null block.
            Reserves one page of the reported capacity for it.

    Returns:
        The maximum sequence length that fits, or None where no length
        exhausts the cache. A recurrent state costs the same however long a
        request runs, which is what the manager reports once it exists.
    """
    if params.bytes_per_block == 0:
        return None
    num_blocks = compute_num_device_blocks(
        params=params,
        available_cache_memory=available_cache_memory,
        max_batch_size=1,
        # Do not limit the sequence length.
        max_seq_len=None,
        include_null_block=include_null_block,
    )
    # Reserve the speculative-decode slack a request may occupy past its
    # advertised max_seq_len (see spec_decode_cache_slack). Without this the
    # auto-derived cap would equal the whole pool, so _effective_max_cache_length
    # (min(max_seq_len + slack, pool)) collapses back to max_seq_len and
    # over-speculation is silently disabled near the top of context. No-op when
    # speculative decoding is off (slack == 0).
    max_seq_len = num_blocks * params.page_size - spec_decode_cache_slack(
        params
    )
    return max(1, max_seq_len)
