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
"""MAX KVCache configuration."""

from __future__ import annotations

__all__ = ["KVCacheConfig", "KVConnectorConfig", "cache_dtype_for_encoding"]

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from max.config import ConfigFileModel, ConfigModel
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache.cache_params import (
    HostStagingAlloc,
    KVCacheParams,
    KVCacheQuantizationConfig,
    KVConnectorType,
    KVHashAlgo,
    MHAKVCacheParams,
    MLAKVCacheParams,
    SpeculativeMethod,
)
from max.pipelines.kv_cache.paged_kv_cache._seed_helpers import (
    resolve_kv_hash_seed,
)
from pydantic import ConfigDict, Field, PrivateAttr, field_validator

if TYPE_CHECKING:
    from max.pipelines.modeling.config_enums import SupportedEncoding

# KV-cache dtype by explicit `kv_cache_format` override. FP4 (NVFP4) is
# stored as packed uint8; an architecture opts in by also giving its cache
# params NVFP4 scales. Kernels reject a uint8 cache that arrives without them.
_KV_CACHE_FORMAT_TO_DTYPE: dict[str, DType] = {
    "float32": DType.float32,
    "bfloat16": DType.bfloat16,
    "float16": DType.float16,
    "float8_e4m3fn": DType.float8_e4m3fn,
    "float4_e2m1fn": DType.uint8,
    "float4_e2m1": DType.uint8,
}


def is_fp4_kv_cache_format(kv_cache_format: str | None) -> bool:
    """Returns whether ``kv_cache_format`` names the NVFP4 KV cache format.

    Args:
        kv_cache_format: A ``kv_cache_format`` or ``indexer_kv_cache_format``
            value, or ``None``.

    Returns:
        ``True`` for ``float4_e2m1fn`` and its alias ``float4_e2m1``.
    """
    return (
        kv_cache_format is not None
        and _KV_CACHE_FORMAT_TO_DTYPE.get(kv_cache_format.lower())
        == DType.uint8
    )


# Default KV-cache dtype for each quantization encoding. Quantized weight
# formats keep the cache in a compute dtype (bf16/f32) rather than the weight
# dtype.
_ENCODING_TO_KV_CACHE_DTYPE: dict[str, DType] = {
    "float32": DType.float32,
    "float16": DType.float16,
    "bfloat16": DType.bfloat16,
    "float8_e4m3fn": DType.bfloat16,
    "float6_e2m3fn": DType.bfloat16,
    "float4_e2m1fnx2": DType.bfloat16,
    "q4_k": DType.float32,
    "q4_0": DType.float32,
    "q6_k": DType.float32,
    "gptq": DType.bfloat16,
}


def cache_dtype_for_encoding(
    quantization_encoding: SupportedEncoding | None,
    kv_cache_format: str | None,
) -> DType:
    """Returns the KV-cache dtype for a quantization encoding.

    An explicit ``kv_cache_format`` override takes precedence; otherwise the
    dtype is derived from ``quantization_encoding`` (``float32`` when unset).

    Args:
        quantization_encoding: The resolved weight encoding, or ``None``.
        kv_cache_format: An explicit override string, or ``None``.

    Returns:
        The KV-cache ``DType``.

    Raises:
        ValueError: If the override string or encoding is unrecognized.
    """
    if kv_cache_format is not None:
        dtype = _KV_CACHE_FORMAT_TO_DTYPE.get(kv_cache_format.lower())
        if dtype is None:
            raise ValueError(
                f"Unrecognized kv_cache_format override: '{kv_cache_format}'. "
                "Supported values are 'float32', 'bfloat16', 'float16',"
                " 'float8_e4m3fn', and 'float4_e2m1fn'."
            )
        return dtype
    if not quantization_encoding:
        return DType.float32
    try:
        return _ENCODING_TO_KV_CACHE_DTYPE[quantization_encoding]
    except KeyError:
        raise ValueError(
            "Unsupported quantization encoding for KV cache dtype resolution: "
            f"{quantization_encoding}"
        ) from None


class KVConnectorConfig(ConfigFileModel):
    """KV cache connector configuration: the connector type and its settings.

    The type travels with its settings so the two are configured as one
    object. MAX currently supports only the ``null`` connector type, the
    default, so the fields after ``type`` configure connector types that MAX
    doesn't support yet. See :class:`~max.nn.kv_cache.KVConnectorType` for
    each type.

    Common fields are typed. Additional connector-specific fields pass through
    via ``extra="allow"`` and are accessible via ``model_extra``.
    """

    model_config = ConfigDict(strict=False, extra="allow", frozen=True)

    type: KVConnectorType = Field(
        default=KVConnectorType.null,
        description=(
            "Type of KV cache connector to use. MAX currently supports only "
            "``null`` (no external caching), the default."
        ),
    )
    """Type of KV cache connector to use."""

    @field_validator("type", mode="before")
    @classmethod
    def _resolve_type(cls, value: object) -> object:
        # Pydantic's enum validator never calls `KVConnectorType._missing_`,
        # so raise the removed-type error here. Every other value passes
        # through, so pydantic's own enum error lists the valid choices.
        if value == "mojo_tiered":
            KVConnectorType(value)
        return value

    host_offload_max_gb: float | None = Field(
        default=None,
        description=(
            "Maximum host memory (GiB) for KV cache offloading, used by the "
            "tiered connector."
        ),
    )
    """Maximum host memory in GiB for KV cache offloading."""

    host_staging_alloc: HostStagingAlloc = Field(
        default="registered",
        description=(
            "How the tiered connector allocates its pinned host staging "
            "region. ``registered`` maps ordinary host memory and registers it "
            "with the GPU. ``driver`` allocates it from the GPU driver in "
            "chunks, so kernel memory compaction cannot migrate it; on AMD "
            "this also needs ``HSA_USERPTR_FOR_PAGED_MEM=0`` in the "
            "environment."
        ),
    )
    """How the tiered connector allocates its pinned host staging region.

    ``registered`` (the default) maps ordinary anonymous host memory and
    registers it with the GPU. Those pages stay movable, so when the kernel
    compacts memory it can migrate them, and on AMD each migration evicts the
    process's GPU queues until the registration is revalidated.

    ``driver`` allocates the region as pinned host memory from the GPU driver,
    in chunks of whole huge blocks. On AMD the HIP runtime still backs such
    allocations with movable user pages unless ``HSA_USERPTR_FOR_PAGED_MEM=0``
    is set before it initializes; with it set they are driver-owned and count
    against the driver's system memory limit, which every process on the node
    shares. Only the tiered connector (``rust_tiered``) reads this.
    """

    host_staging_mlock: bool = Field(
        default=False,
        description=(
            "``mlock`` the registered host staging region. Only protects it "
            "from compaction when the node sets "
            "vm.compact_unevictable_allowed=0. Not allowed with "
            "host_staging_alloc='driver'."
        ),
    )
    """Whether the registered host staging region is locked with ``mlock``."""

    disk_offload_dir: str | None = Field(
        default=None,
        description=(
            "Directory for disk-based KV cache offloading. "
            "When unset, a temporary directory is created at startup."
        ),
    )
    """Directory for disk-based KV cache offloading."""

    disk_offload_max_gb: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Maximum disk space (GiB) for KV cache offloading. When unset, "
            "sized to hold twice the device page pool. 0 drops the disk tier, "
            "leaving a host-only connector."
        ),
    )
    """Maximum disk space in GiB for KV cache offloading.

    ``None`` sizes it to twice the device page pool. ``0`` builds the connector
    with no disk last level: nothing is written to disk and no offload
    directory is created. 0 cannot mean "unlimited" here, because the disk tier
    derives its block capacity from this budget -- a 0 that still opened a disk
    tier would disable eviction and grow without bound.
    """

    num_disk_workers: int = Field(
        default=32,
        gt=0,
        description=(
            "Number of disk I/O worker threads for the tiered / rust_tiered "
            "connector's disk offload tier. Higher values drain the disk-op "
            "queue faster under load; returns diminish past ~32."
        ),
    )
    """Number of disk I/O worker threads for the tiered connector."""

    num_h2d_onload_lanes: int = Field(
        default=1,
        gt=0,
        description=(
            "Number of concurrent host-to-device KV onload copies for the "
            "rust_tiered connector. Each lane owns an H2D aux stream and "
            "does one memcpy+sync at a time. 1 is the historical single-copy "
            "FIFO. 2 overlaps two host-hit onloads so they do not queue on "
            "one copy."
        ),
    )
    """Concurrent H2D onload lanes for the rust_tiered connector."""
    use_disk_direct_io: bool = Field(
        default=False,
        description=(
            "Open the disk cache files with O_DIRECT so offload bypasses the "
            "page cache. There is no buffered fallback: startup fails if "
            "direct I/O does not work. Host rows and disk slots are padded "
            "to a multiple of 4096 bytes. Incompatible with "
            "host_staging_alloc='driver' on AMD."
        ),
    )
    """Whether the disk tier's reads and writes bypass the page cache (O_DIRECT)."""
    use_disk_encryption: bool = Field(
        default=False,
        description=(
            "Encrypt the rust_tiered disk tier with AES-256-GCM under a "
            "per-process key that is held only in memory, so no KV cache "
            "bytes reach the disk in the clear."
        ),
    )
    """Whether the disk tier encrypts the blocks it writes."""

    sequence_major_striping: bool = Field(
        default=False,
        description=(
            "Place new blocks with the same request placement key in one "
            "dkv storage region per TP shard. Existing blocks keep their "
            "original placement. Not available in open-source MAX."
        ),
    )
    """Whether the dkv connector groups new placements by request key.

    Not available in open-source MAX.
    """

    block_store_endpoint: str | None = Field(
        default=None,
        description=(
            "Endpoint for the co-located dKV service that the ``dkv`` "
            "connector uses. Not available in open-source MAX."
        ),
    )
    """Endpoint for the co-located dKV service.

    Not available in open-source MAX.
    """


class KVCacheConfig(ConfigModel):
    """Configuration for the paged KV cache."""

    model_config = ConfigDict(frozen=True)

    kv_cache_page_size: int = Field(
        default=128,
        description=(
            "The number of tokens in a single page in the paged KV cache. "
            "Defaults to ``128``."
        ),
    )
    """The number of tokens in a single page in the paged KV cache."""

    enable_prefix_caching: bool = Field(
        default=True,
        description=(
            "Whether to enable prefix caching for the paged KV cache. "
            "Enabled by default, except on architectures that don't "
            "support it."
        ),
    )
    """Whether to enable prefix caching for the paged KV cache."""

    enable_dp_cross_replica_prefix_copy: bool = Field(
        default=True,
        description=(
            "Whether a prefix-cache block resident on another data-parallel "
            "(DP) replica's GPU may be copied device-to-device onto the "
            "request's replica to serve a cache hit. When disabled, "
            "cross-replica reuse is only served from the shared host/disk "
            "tier via the KV connector (or recomputed). Only relevant when "
            "``data_parallel_degree > 1`` and prefix caching is enabled. "
            "Enabled by default."
        ),
    )
    """Whether DP cross-replica prefix-cache hits may be served by
    device-to-device copies."""

    kv_connector_config: KVConnectorConfig = Field(
        default_factory=KVConnectorConfig,
        description=(
            "KV cache connector configuration as inline JSON or a path to a "
            "YAML or JSON file. The ``type`` field picks the connector. MAX "
            "currently supports only ``null`` (no external caching), the "
            "default. Merges field-wise over a config file's value, so "
            "overriding one field on the command line preserves the rest."
        ),
    )
    """KV cache connector configuration, including the connector ``type``."""

    device_memory_utilization: float = Field(
        default=0.95,
        description=(
            "The fraction of device memory the process may use. The KV "
            "cache gets what is left of it after the weights, the measured "
            "warmup peaks, graph capture and a fixed margin. Defaults to "
            "``0.95``."
        ),
    )
    """The fraction of available device memory the process should consume."""

    kv_cache_format: str | None = Field(
        default=None,
        description=(
            "Override the default data type for the KV cache. By default, "
            "the KV cache matches a ``float32``, ``float16`` or ``bfloat16`` "
            "model's weight dtype, and uses ``bfloat16`` for FP8, FP6, FP4 "
            "and GPTQ weights and ``float32`` for GGUF ``q4_k``, ``q4_0`` "
            "and ``q6_k`` weights. "
            "Supported values: ``float32``, ``bfloat16``, ``float16``, "
            "``float8_e4m3fn``, ``float4_e2m1fn`` (alias ``float4_e2m1``). "
            "``float4_e2m1fn`` "
            "is NVFP4: two E2M1 values per byte with an E4M3 scale per 16 "
            "values. It is supported only by architectures that implement "
            "it, on NVIDIA SM100 and AMD MI355X (gfx950) GPUs. For an "
            "architecture with a sparse-attention indexer, it also puts the "
            "indexer cache in NVFP4 unless ``indexer_kv_cache_format`` says "
            "otherwise."
        ),
    )
    """An override for the default data type of the KV cache."""

    indexer_kv_cache_format: str | None = Field(
        default=None,
        description=(
            "Override the sparse-attention indexer (IndexK) cache dtype, "
            "independent of ``kv_cache_format``. "
            "Supported values: ``bfloat16``, ``float8_e4m3fn``, "
            "``float4_e2m1fn`` (alias ``float4_e2m1``). ``None`` (default) "
            "follows the main cache when it is ``float4_e2m1fn`` and is "
            "bfloat16 otherwise, so ``--kv-cache-format=float8_e4m3fn`` "
            "still means main GQA FP8 plus indexer BF16. Ignored by "
            "architectures without an indexer cache. FP8 IndexK is "
            "scale-free and AMD-only. FP4 IndexK runs on NVIDIA SM100 and "
            "AMD MI355X (gfx950) and needs "
            "``--kv-cache-format=float4_e2m1fn``."
        ),
    )
    """Independent IndexK cache dtype for sparse-attention indexers."""

    state_pool_dtype: str | None = Field(
        default=None,
        description=(
            "Override the storage dtype of a hybrid model's recurrent state "
            "pools (SSM/linear-attention conv and recurrent state). The "
            "architecture, and for some pairings the selected speculative "
            "method, determines the default. An architecture that keeps "
            "convolution history and recurrence in separate pools applies "
            "the override to recurrence only; one with a shared pool dtype "
            "applies it to both. Float32 storage preserves recurrent "
            "accumulations across model calls and increases state memory. "
            "Supported values: ``bfloat16``, ``float32``."
        ),
    )
    """An override for the storage dtype of recurrent (SSM) state pools."""

    kv_cache_hash_algo: KVHashAlgo = Field(
        default="ahash64",
        description=(
            "Hash algorithm used for KV-cache block identity. "
            "``ahash64`` (default) is fast and non-cryptographic; "
            "``sha256`` is a cryptographic 256-bit hasher. Both "
            "support an optional seed for prefix-cache isolation."
        ),
    )
    """Hash algorithm used for KV-cache block identity."""

    kv_cache_hash_seed: str | None = Field(
        default=None,
        description=(
            "Optional 64-character hex string (32 bytes), a cluster-wide "
            "seed for kv_cache_hash_algo. If omitted, sha256 "
            "generates a random seed at startup; ahash64 does not, so "
            "existing deployments are unaffected unless set explicitly."
        ),
    )
    """Optional 32-byte hex seed for KV-cache hashing."""

    hisparse_offload: bool = Field(
        default=False,
        description=(
            "Build the graph for Hybrid HiSparse, which lets a decoding "
            "request give up the GPU copy of its older latent pages to a "
            "pinned host mirror and read back only the rows its indexer "
            "selects, through a per-request hot buffer. Only the GLM-5.x "
            "and DeepSeek-V3.2 ModuleV3 architectures read it, with an FP8 "
            "latent and no context parallelism. ``max serve`` takes it with "
            "``--hisparse-host-gb``, and ``max generate`` refuses it. "
            "Disabled by default."
        ),
    )
    """Whether the graph takes Hybrid HiSparse's host and hot tables.

    ``max export --hisparse-offload`` and gen-mef's ``--hisparse`` set it.
    gen-mef records the sizes it implies in the input-spec sidecar; a
    pipeline artifact marks the offloaded pool leaf, and its hot table's
    width carries the hot pages.
    """

    hisparse_host_gb: float | None = Field(
        default=None,
        description=(
            "The GiB of pinned host memory Hybrid HiSparse offloads latent "
            "pages to, which ``--hisparse-offload`` needs on ``max serve``. "
            "``max serve`` pins it at startup."
        ),
    )
    """The size of Hybrid HiSparse's pinned host mirror, in GiB.

    Read at engine boot, not by the graph, so it is no part of an exported
    artifact.
    """

    _config_file_section_name: str = PrivateAttr(default="kv_cache_config")
    """The section name to use when loading this config from a MAXConfig file.
    This is used to differentiate between different config sections in a single
    MAXConfig file."""

    def to_params(
        self,
        dtype: DType,
        n_kv_heads: int,
        head_dim: int,
        num_layers: int,
        devices: Sequence[DeviceRef],
        data_parallel_degree: int = 1,
        is_mla: bool = False,
        num_q_heads: int | None = None,
        kvcache_quant_config: KVCacheQuantizationConfig | None = None,
        speculative_method: SpeculativeMethod | None = None,
        num_draft_tokens: int = 0,
        allow_kv_head_replication: bool = False,
        page_size: int | None = None,
        slots_per_page: int | None = None,
        window_size: int | None = None,
        stride_alignment: int | None = None,
        scratch: bool = False,
        v_head_dim: int | None = None,
        int32_value_row_ids: bool = True,
        *,
        request_private: bool = False,
        replayed_window: bool = False,
        mha_num_q_heads: int | None = None,
        mha_attention_mask_window: int | None = None,
    ) -> KVCacheParams:
        """Returns :class:`~max.nn.kv_cache.cache_params.KVCacheParams` built from this config.

        Selects the attention-type-specific subclass: a
        :class:`~max.nn.kv_cache.cache_params.MLAKVCacheParams` when ``is_mla``
        is set, otherwise a
        :class:`~max.nn.kv_cache.cache_params.MHAKVCacheParams`.

        Args:
            dtype: Data type for KV cache storage.
            n_kv_heads: Total number of KV heads across all devices.
            head_dim: Dimension of each attention head.
            num_layers: Number of model layers.
            devices: Devices that host the KV cache.
            data_parallel_degree: Degree of data parallelism.
            is_mla: Whether the model uses Multi-Latent Attention.
            num_q_heads: Number of query attention heads. Required when
                ``is_mla`` is True.
            mha_num_q_heads: The global query heads of the attention that
                reads an MHA cache, recorded on its params. Ignored when
                ``is_mla`` is set.
            mha_attention_mask_window: The causal mask window in tokens of
                the attention that reads an MHA cache, which can differ
                from ``window_size``, recorded on its params. Ignored when
                ``is_mla`` is set.
            kvcache_quant_config: KV cache quantization configuration.
            speculative_method: Speculative decoding method propagated from
                :class:`~max.pipelines.speculative.SpeculativeConfig`.
                ``None`` when speculative decoding is disabled.
            num_draft_tokens: Total draft tokens generated per
                speculative iteration. Zero when no speculative decoding.
            allow_kv_head_replication: Replicate KV heads for TP wider than
                the KV head count. An architecture fact: implementations of
                ``construct_kv_params`` pass it for the head layouts that
                need it.
            page_size: Tokens per KV cache page. Defaults to ``None`` (falls
                back to the config's :attr:`kv_cache_page_size`). Architectures
                with a kernel-imposed minimum page size pass their effective
                value here instead of mutating the shared config.
            slots_per_page: Storage slots per KV cache page, which must divide
                the page size evenly. Defaults to ``None``, one slot per token.
                An architecture whose attention compresses a run of tokens into
                one cached entry passes the entries a page compresses into.
            window_size: Window size for the attention layer.
            stride_alignment: The page stride alignment the cache's kernels
                honor, letting the pool pad its pages, or ``None`` to keep
                them packed. See
                :attr:`~max.nn.kv_cache.cache_params.KVLeafRegion.stride_alignment`.
            scratch: Whether the cache is per-request scratch: one block a
                request, never published (see
                :attr:`~max.nn.kv_cache.cache_params.KVCacheParams.scratch`).
            v_head_dim: Dimension of each value head, when it differs from
                ``head_dim``. Defaults to ``None``, the same as ``head_dim``.
                See :attr:`~max.nn.kv_cache.cache_params.KVCacheParams.v_head_dim`.
            int32_value_row_ids: Whether the cache's kernels fold a value row
                into an int32 id, which caps the pages the pool holds. See
                :attr:`~max.nn.kv_cache.cache_params.KVCacheParams.int32_value_row_ids`.
            request_private: Whether a prefix hit rebuilds the window cache's
                pages instead of sharing them (see
                :attr:`~max.nn.kv_cache.cache_params.KVCacheParams.request_private`).
            replayed_window: Whether the window cache is a drafter's, which a
                prefix hit needs only from the prompt end on (see
                :attr:`~max.nn.kv_cache.cache_params.KVCacheParams.replayed_window`).

        Returns:
            The constructed KV cache parameters.
        """
        kv_hash_seed = resolve_kv_hash_seed(
            self.kv_cache_hash_algo, self.kv_cache_hash_seed
        )
        shared_kwargs: dict[str, Any] = dict(
            dtype=dtype,
            head_dim=head_dim,
            num_layers=num_layers,
            page_size=(
                page_size if page_size is not None else self.kv_cache_page_size
            ),
            slots_per_page=slots_per_page,
            enable_prefix_caching=self.enable_prefix_caching,
            enable_dp_cross_replica_prefix_copy=(
                self.enable_dp_cross_replica_prefix_copy
            ),
            kv_connector_config=self.kv_connector_config,
            devices=devices,
            data_parallel_degree=data_parallel_degree,
            kvcache_quant_config=kvcache_quant_config,
            speculative_method=speculative_method,
            num_draft_tokens=num_draft_tokens,
            kv_hash_algo=self.kv_cache_hash_algo,
            kv_hash_seed=kv_hash_seed,
            window_size=window_size,
            stride_alignment=stride_alignment,
            scratch=scratch,
            v_head_dim=v_head_dim,
            int32_value_row_ids=int32_value_row_ids,
            request_private=request_private,
            replayed_window=replayed_window,
        )
        if is_mla:
            if num_q_heads is None:
                raise ValueError("num_q_heads is required when is_mla=True.")
            return MLAKVCacheParams(num_q_heads=num_q_heads, **shared_kwargs)
        return MHAKVCacheParams(
            num_q_heads=mha_num_q_heads,
            attention_mask_window=mha_attention_mask_window,
            n_kv_heads=n_kv_heads,
            allow_kv_head_replication=allow_kv_head_replication,
            **shared_kwargs,
        )
