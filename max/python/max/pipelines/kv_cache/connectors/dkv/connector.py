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

"""Distributed KV cache connector via the dKV service.

A thin :class:`~max.pipelines.kv_cache.kv_connector.KVConnector` shim over the
``dkv_connector`` Rust client (``dkv_connector.DkvConnector``). The Rust client
owns the NIXL agent, all block transfers, the control-plane RPCs, inline
reconnection, and metrics; this shim only adapts the MAX-side types (device
``KVCacheMemory``, ``KVCacheMetrics``) to the client's API.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from max.driver import Buffer, Device
from max.nn.kv_cache import KVCacheGroupId
from max.nn.kv_cache.cache_params import (
    KVCacheMemory,
    KVCacheParamInterface,
    KVCacheParams,
    MultiKVCacheParams,
)
from max.nn.kv_cache.data_parallelism_utils import split_into_groups
from max.nn.kv_cache.metrics import KVCacheMetrics
from max.pipelines.kv_cache._nixl_backend import (
    NIXL_BACKEND_ENV_VAR,
    SUPPORTED_NIXL_BACKENDS,
    NixlBackendType,
    validate_nixl_backend,
)
from max.pipelines.kv_cache._nixl_plugin_deps import preload_nixl_plugin_deps
from max.pipelines.kv_cache.kv_connector import (
    CompletedLookup,
    CompletedProbe,
    KVConnector,
    KVConnectorTransfer,
    KVLoadAbandoned,
    KVLoadFailed,
    KVLoadRefused,
    KVLookup,
    KVProbe,
    KVTransfer,
)
from max.profiler import traced

__all__ = ["DKVConnector", "DkvClientTooOldError"]

_logger = logging.getLogger("max.pipelines")

# Entries a dkv extension gained after the blocking ones. An older extension
# lacks them, so each client is checked once and driven through the blocking
# calls it has rather than failing on the first request.
_ASYNC_LOOKUP_ENTRIES = ("start_prepare_load", "load_lookup", "abandon_lookup")
_PRESENCE_ENTRIES = ("presence", "presence_supported", "start_presence")
# Lookup entries that gained ``chain_start`` later. pyo3 rejects an unknown
# keyword, so each entry is passed it only where its signature names it.
_CHAIN_START_ENTRIES = ("prepare_load", "start_prepare_load")

# The extension's ``DkvConnector.API_LEVEL`` this shim needs: 1 takes the
# per-block ``placement_keys`` on ``offload`` (required only under striping)
# and the ``sequence_major_striping`` constructor argument.
_MIN_CLIENT_API_LEVEL = 1


class DkvClientTooOldError(RuntimeError):
    """The installed ``dkv_connector`` extension lacks the API this shim requires."""


def _require_client_api_level(client_cls: type) -> None:
    """Refuses an extension older than the shim at construction.

    Without this an old extension fails on its first offload, mid-serve,
    with a ``TypeError`` that names neither side's version.

    Raises:
        DkvClientTooOldError: If the extension's ``API_LEVEL`` is below
            ``_MIN_CLIENT_API_LEVEL``, or it has none.
    """
    level = getattr(client_cls, "API_LEVEL", 0)
    if level < _MIN_CLIENT_API_LEVEL:
        raise DkvClientTooOldError(
            f"the dkv_connector extension is at API level {level}, but this "
            f"MAX needs API level {_MIN_CLIENT_API_LEVEL} or later (per-block "
            "offload placement keys); install a dkv-connector wheel built "
            "with them"
        )


class _DkvLookup(Protocol):
    """One leaf's leased read in flight, as ``start_prepare_load`` returns it.

    The lease lives in this handle rather than in the client's single
    prepared slot, so any number of requests can each hold one on the same
    client. Dropping it unconsumed hands the lease back on its own.
    """

    def is_complete(self) -> bool: ...

    def resident_mask(self) -> Sequence[bool]: ...


class _DkvPresence(Protocol):
    """One presence call in flight, as ``start_presence`` returns it.

    It pins nothing and stages nothing, so there is nothing to hand back.
    ``masks`` is ``None`` when the server or a hinted peer predates presence,
    or when the query went unanswered because the server shed it or the
    co-located dKV timed out, answered not ready, or never received it.
    ``colocated_runs`` is each group's leading run on the co-located dKV, or
    ``None`` unless that dKV looked at every key. An extension that predates
    it lacks the entry.
    """

    def is_complete(self) -> bool: ...

    def masks(self) -> Sequence[Sequence[bool]] | None: ...

    def colocated_runs(self) -> Sequence[int] | None: ...


class _DkvLoadTransfer(KVTransfer, Protocol):
    """A load's ``dkv_connector.DkvTransfer``, which names what a peer filled.

    ``peer_block_ids`` are the device blocks of the load that a hinted peer
    filled rather than the co-located dKV, fixed when the load posted.
    """

    @property
    def peer_block_ids(self) -> Sequence[int]: ...


class _DkvClient(Protocol):
    """The ``dkv_connector.DkvConnector`` surface this shim drives.

    The concrete class is a pyo3 extension type imported lazily inside
    :meth:`DKVConnector.__init__`, so this is the only place the FFI surface is
    written down. One client owns one leaf's buffers and that leaf's store
    namespace; ``group_id`` selects the leaf on every call.
    """

    def prepare_load(
        self,
        *,
        group_id: int,
        block_hashes: Sequence[int],
        hint: bytes | None = ...,
        chain_start: int | None = ...,
    ) -> Sequence[bool]: ...

    def load_prepared(
        self,
        *,
        group_id: int,
        block_ids: Sequence[int],
        end: int,
        num_blocks: int,
    ) -> tuple[int, _DkvLoadTransfer]: ...

    def abandon_prepared(self) -> None: ...

    def start_prepare_load(
        self,
        *,
        group_id: int,
        block_hashes: Sequence[int],
        hint: bytes | None = ...,
        chain_start: int | None = ...,
        colocated_run: int | None = ...,
    ) -> _DkvLookup: ...

    def load_lookup(
        self,
        *,
        lookup: _DkvLookup,
        group_id: int,
        block_ids: Sequence[int],
        end: int,
        num_blocks: int,
    ) -> tuple[int, _DkvLoadTransfer]: ...

    def abandon_lookup(self, *, lookup: _DkvLookup) -> None: ...

    def presence(
        self,
        *,
        group_ids: Sequence[int],
        block_hashes: Sequence[int],
        hint: bytes | None = ...,
    ) -> Sequence[Sequence[bool]] | None: ...

    def presence_supported(self) -> bool: ...

    def start_presence(
        self,
        *,
        group_ids: Sequence[int],
        block_hashes: Sequence[int],
        hint: bytes | None = ...,
    ) -> _DkvPresence: ...

    def is_healthy(self) -> bool: ...

    def attached_peers(self) -> int: ...

    def lookup(
        self,
        *,
        group_ids: Sequence[int],
        block_hashes: Sequence[int],
        hint: bytes | None = ...,
    ) -> Sequence[Sequence[bool]]: ...

    def offload(
        self,
        *,
        group_id: int,
        block_ids: Sequence[int],
        block_hashes: Sequence[int],
        placement_keys: Sequence[int],
    ) -> KVTransfer: ...

    def touch(self, *, group_id: int, block_hashes: Sequence[int]) -> None: ...

    def poll_transfers(self) -> None: ...

    def metrics(self) -> Mapping[str, Any]: ...

    def take_metrics(self) -> Mapping[str, Any]: ...

    def broadcast_peer_count(self) -> int: ...


_DKV_RECENCY_FULL_SEQUENCE = 1
_DKV_RECENCY_SLIDING_WINDOW = 2


def _validate_dkv_leaves(leaves: Mapping[str, KVCacheGroupId]) -> None:
    """Rejects leaf trees the dKV connector cannot serve.

    Called once, from ``DKVConnector.__init__``. Every caller reaches the
    connector through that constructor, so neither ``create_connector`` nor a
    cache manager repeats the check -- a cache manager especially should not,
    since it would have to know which connector is configured.

    Sliding-window leaves may mix widths (DISTINF-792: MiMo-V2 DFlash serves
    the target's 128-token window beside the drafter's 1,024): the cache
    manager sizes each leaf's share off that leaf's own group, and
    :meth:`touch` windows each sliding leaf by its own ``_window_blocks``
    entry, so no width is shared on either side of the store.

    Args:
        leaves: Leaf id to attention group, as ``params.leaves()`` names them.

    Raises:
        ValueError: If the tree is empty, or holds a group that is neither
            full attention nor sliding window.
    """
    if not leaves:
        raise ValueError("DKVConnector requires at least one KV cache leaf")
    if not all(
        group_id.is_full() or group_id.is_sliding_window()
        for group_id in leaves.values()
    ):
        raise ValueError(
            "DKVConnector supports full-attention and sliding-window leaves "
            f"only. Found: {leaves}"
        )


def _leaf_wire_ids(leaves: Mapping[str, KVCacheGroupId]) -> dict[str, int]:
    """Dense unique store ids in ``leaves()`` order, starting at 1.

    Positional, and safe to be positional: the id only has to mean the same
    leaf to everyone sharing a store, and a store is keyed by
    ``(tenant_id, kv_config_hash, kv_shard_id)``. :func:`_layout_fields` folds
    every child's INDEX AND NAME into ``kv_config_hash``, so adding, removing
    or reordering a leaf flips the fingerprint and dKV purges and rebuilds the
    share instead of reattaching. A reader therefore can never resolve id 2 to
    a different leaf than the writer meant -- across a restart, across DP
    replicas, or across instances a cache hint names -- because a leaf set that
    would renumber cannot present the same hash.

    Ids must fit ``u16``: ``StoreFacade::negotiate_groups`` narrows to one and
    rejects anything wider, because a truncated id silently aliases two leaves
    onto one store namespace. Numbering from 1 also keeps 0 --
    ``GROUP_ID_UNSPECIFIED``, which names no leaf -- off the wire, and makes a
    single-leaf tree present the same id (1 == ``GroupId::FullAttention``) that
    every pre-per-leaf client sent. Recency is independent of the id, so extra
    SWA leaves (values and scales) can all slide without the id encoding the
    kind.
    """
    return {leaf_id: i for i, leaf_id in enumerate(leaves, start=1)}


def _group_recency(group_id: KVCacheGroupId) -> int:
    if group_id.is_sliding_window():
        return _DKV_RECENCY_SLIDING_WINDOW
    return _DKV_RECENCY_FULL_SEQUENCE


def _takes_keyword(client: object, entry: str, keyword: str) -> bool:
    """Returns whether ``client``'s ``entry`` accepts ``keyword``.

    An entry the client lacks, or one whose signature cannot be read, does
    not.
    """
    method = getattr(client, entry, None)
    if method is None:
        return False
    try:
        return keyword in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def _to_dkv_u64(h: bytes) -> int:
    """Packs a connector-level block hash into the 64-bit dkv wire key.

    The dkv proto stays ``uint64 seq_hash``. Accepts the canonical bytes
    forms the block hasher produces:

    * 8 bytes (``ahash64``): used as-is, big-endian unsigned.
    * 32 bytes (full ``sha256``): truncated to the first 8 bytes (big-endian
      unsigned), because the dkv wire key is 64 bits wide.

    Args:
        h: Canonical block-hash bytes, length 8 or 32.

    Returns:
        Unsigned 64-bit integer the Rust client carries on the wire.

    Raises:
        ValueError: If ``h`` is not exactly 8 or 32 bytes long.
    """
    if len(h) not in (8, 32):
        raise ValueError(
            f"DKVConnector block hash must be 8 or 32 bytes, got {len(h)}"
        )
    return int.from_bytes(h[:8], "big", signed=False)


def _buffer_nbytes(buffer: Buffer) -> int:
    """Returns the byte length of a device buffer.

    Computed as the element count times the element width, matching what the
    Rust client divides by ``total_num_pages`` to derive the per-page stride.
    """
    return buffer.num_elements * buffer.dtype.size_in_bytes


def _check_handle_source(buffer: Buffer) -> None:
    """Raises if ``buffer`` cannot cross to the dKV client as a driver buffer.

    Mirrors the refusals of ``Buffer._driver_buffer_handle`` that Python can
    see, so the shim can check every unit before it makes the first handle.

    Args:
        buffer: One shard's KV buffer unit.

    Raises:
        ValueError: If the buffer is strided, empty, or host hazard tracked.
    """
    device_id = buffer.device.id
    if not buffer.is_contiguous:
        raise ValueError(
            f"dKV takes a KV buffer as a driver buffer handle, which names "
            f"contiguous memory, and the KV buffer on device {device_id} is "
            "strided"
        )
    if buffer.num_elements == 0:
        raise ValueError(
            f"dKV cannot take the empty KV buffer on device {device_id}"
        )
    if buffer._host_hazard_tracked:
        raise ValueError(
            f"the KV buffer on device {device_id} is host hazard tracked, "
            "and dKV copies it on its own streams, outside that tracking"
        )


def _group_units_by_shard(
    kv_memory: Sequence[KVCacheMemory],
) -> tuple[list[tuple[int, list[Buffer]]], bool]:
    """Groups one replica's KV memory units into per-shard unit lists.

    Each unit carries every TP shard, so shard ``s`` is ``mem.buffers[s]``
    whether the unit is replicated or sharded; the two layouts need no separate
    handling. The Rust client concatenates each shard's units in this order
    into one dKV block. That block matches the CPU block the tiered connector
    builds only when every unit is sharded, because the tiered connector
    stores a replicated unit once while dKV stores it once per shard.

    Args:
        kv_memory: One replica's offload-ready KV memory units.

    Returns:
        A ``(shards, shards_are_identical)`` pair, where ``shards`` has one
        ``(device_id, [buffer, ...])`` entry per TP shard in canonical device
        order, and ``shards_are_identical`` reports whether every unit is
        replicated.

    Raises:
        ValueError: If unit page counts disagree, or if units span different
            device topologies.
    """
    if not kv_memory:
        raise ValueError("kv_memory must contain at least one unit")

    # every unit must agree on the page count because the Rust client derives
    # each unit's per-page stride by dividing its length by one shared count
    unique_total_num_pages = {mem.total_num_pages for mem in kv_memory}
    if len(unique_total_num_pages) > 1:
        raise ValueError(
            "all kv_memory units must have the same total_num_pages; got "
            f"{unique_total_num_pages}"
        )

    # every unit replicated makes each shard's block byte-identical, so the
    # client may store shard 0 alone; one sharded unit makes them differ.
    shards_are_identical = all(mem.replicated for mem in kv_memory)

    # every unit must span the same device topology so shard s names the same
    # device in every unit (mirrors BlockOffloadEngine)
    topologies = {
        tuple(buffer.device.id for buffer in mem.buffers) for mem in kv_memory
    }
    if len(topologies) > 1:
        raise ValueError(
            "all KVCacheMemory units must share the same TP device topology; "
            f"got {sorted(topologies)}"
        )

    topology = next(iter(topologies))
    shards = [
        (device_id, [mem.buffers[rank] for mem in kv_memory])
        for rank, device_id in enumerate(topology)
    ]
    return shards, shards_are_identical


def _shard_unit_strides(kv_memory: Sequence[KVCacheMemory]) -> list[int]:
    """Derives one shard's per-unit page strides in canonical order.

    A dKV block holds one shard's buffer units concatenated, so the layout
    fingerprint folds the strides of a single shard's unit list rather than
    the flat per-physical-buffer list. This keeps the folded shape identical
    between replicated and sharded layouts, where the flat list would
    otherwise repeat each unit once per shard. Shard 0 stands in for every
    shard because each shard carries one entry per unit by construction and
    the Rust config validates that the stride vectors match.

    Args:
        kv_memory: One replica's offload-ready KV memory units.

    Returns:
        The per-page byte stride of each of shard 0's units in canonical
        order.
    """
    shards, _ = _group_units_by_shard(kv_memory)

    # every unit length is the page count times the stride because the
    # grouping validated a uniform page count over 2-D [pages, stride] views
    total_num_pages = kv_memory[0].total_num_pages
    _, units = shards[0]

    return [_buffer_nbytes(buffer) // total_num_pages for buffer in units]


# Default wall-clock budget for admitting (connect + handshake) one per-replica
# dKV client. dKV is co-located and usually up within seconds, but a still-
# starting server (connection refused), a cold slab warm-up (deferred region
# carve), or a node with no room until a departed tenant's pages drain can all
# take much longer; admission retries transient failures until this budget is
# spent, then fails model load. Override via MODULAR_DKV_ADMISSION_TIMEOUT_S.
#
# Sized above a worst-case cold carve, which budgets to roughly 600s for a
# 1.6 TiB slab. A single attempt does not have to cover that carve, because the
# server builds a share single-flight and answers NotReady within about 10s
# while it builds, and a retry joins the in-flight build rather than starting a
# second one, so what matters is that the budget spans enough attempts to
# outlast it.
_DEFAULT_ADMISSION_TIMEOUT_S = 600.0

# The Rust client's default per-attempt handshake bound, mirrored from
# DEFAULT_HANDSHAKE_REQUEST_TIMEOUT in dkv-connector/src/transport.rs, purely to
# size the admission floor below.
#
# Deliberately the constant and not MODULAR_DKV_HANDSHAKE_TIMEOUT_S. That
# variable belongs to the transport, which reads it permissively (anything
# unparsable, non-positive, or above its 3600s cap silently falls back), and a
# second parser here would disagree with it in both directions: rejecting values
# the transport accepts, and sizing the floor off values the transport ignores.
_DEFAULT_HANDSHAKE_TIMEOUT_S = 60.0

# An admission budget has to cover several whole attempts. At or just above the
# per-attempt timeout it is spent inside the first attempt and retries nothing,
# so a refusal that would clear in seconds fails model load instead. That is the
# shape of CLIN-1842.
#
# The floor is computed against the DEFAULT per-attempt timeout, not the
# configured one. An operator raising the handshake timeout is covering one long
# cold carve on a dKV that builds inside the RPC (one that predates its 10s
# NotReady answer), not asking for a proportionally longer budget: a retry joins
# the in-flight single-flight build rather than starting a second one, so the
# per-attempt bound does not multiply the work. Scaling the floor by it would
# reject configurations that raise both together, as the in-tree kimi26
# deployment does.
_MIN_ADMISSION_ATTEMPTS = 4


# Env-var overrides for the Rust client's background heartbeat poller, mapped to
# the constructor keywords they feed. Every one is optional: an unset variable is
# omitted from the call so the Rust default applies, which keeps the poller on the
# timings it has always used. A shorter interval detects a dKV restart sooner at
# the cost of one more probe per interval from every replica.
_HEARTBEAT_ENV_KWARGS = {
    "MODULAR_DKV_HEARTBEAT_INTERVAL_MS": "heartbeat_interval_ms",
    "MODULAR_DKV_HEARTBEAT_REQUEST_TIMEOUT_MS": "heartbeat_request_timeout_ms",
    "MODULAR_DKV_HEARTBEAT_RECONNECT_TIMEOUT_MS": "heartbeat_reconnect_timeout_ms",
    "MODULAR_DKV_HEARTBEAT_RECONNECT_COOLDOWN_MS": (
        "heartbeat_reconnect_cooldown_ms"
    ),
    "MODULAR_DKV_HEARTBEAT_MAX_FAILURES": "heartbeat_max_failures",
    "MODULAR_DKV_HEARTBEAT_DEGRADED_WARN_EVERY": (
        "heartbeat_degraded_warn_every"
    ),
}


def _env_truthy(name: str) -> bool:
    """Returns whether the switch ``name`` is set to 1, true, yes or y.

    The connector's on/off switches all read this one set, any case, so they
    cannot drift apart. Unset reads as off.
    """
    return os.getenv(name, "0").lower() in ("1", "true", "yes", "y")


def _writeback_supported(extension: object) -> bool:
    """Returns whether ``extension``'s load transfer names peer-filled blocks.

    An extension predating ``DkvTransfer.peer_block_ids`` raises out of every
    load that posted once write-back reads it, so it is checked for once, at
    construction, rather than on every load.
    """
    return hasattr(getattr(extension, "DkvTransfer", None), "peer_block_ids")


def _heartbeat_overrides() -> dict[str, int]:
    """Collects the heartbeat-poller overrides set in the environment.

    Returns:
        The Rust client constructor keywords for the variables in
        :data:`_HEARTBEAT_ENV_KWARGS` that are set, keyed by keyword name. An
        unset variable is absent, leaving the Rust default in place.

    Raises:
        ValueError: If a variable is set to something other than a non-negative
            integer. Failing model load beats silently polling on an unintended
            cadence, and a negative value is worth catching here rather than at
            the extension, whose keywords are unsigned and so reject it with an
            ``OverflowError`` about converting a negative int that names no
            variable. Which non-negative values are meaningful is deliberately
            not checked here, because that is per-field and belongs to
            ``HeartbeatConfig::validate`` on the Rust side, where the reasons
            live: a zero cooldown means no spacing between reconnects and is
            legitimate, while a zero interval would spin the poll loop.
    """
    overrides: dict[str, int] = {}
    for env_var, keyword in _HEARTBEAT_ENV_KWARGS.items():
        value = _env_non_negative_int(env_var)
        if value is not None:
            overrides[keyword] = value

    return overrides


def _env_non_negative_int(env_var: str) -> int | None:
    """Reads ``env_var`` as a non-negative integer.

    Returns:
        The value, or ``None`` when the variable is unset or blank.

    Raises:
        ValueError: If the variable is set to something other than a
            non-negative integer.
    """
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{env_var} must be an integer number, got {raw!r}"
        ) from exc
    if value < 0:
        raise ValueError(f"{env_var} must not be negative, got {value}")
    return value


_PEER_ATTACH_WAIT_ENV_VAR = "MODULAR_DKV_PEER_ATTACH_WAIT_MS"

# The block manager gives up on a connector lookup after 5 s and serves the
# whole request as a miss, which loses its co-located hits too. A wait near
# that bound makes a slow attach cost more than no wait, so it stops at half
# of it. Fixed rather than read from `_CONNECTOR_LOOKUP_TIMEOUT_S`, because
# this module cannot import the block manager without a dependency cycle.
_PEER_ATTACH_WAIT_MAX_MS = 2000


def _peer_attach_wait_ms() -> int:
    """Reads ``MODULAR_DKV_PEER_ATTACH_WAIT_MS``, 0 when unset.

    Returns:
        How long, in ms, an async lookup waits for a peer attach its hint
        needs. 0 never waits.

    Raises:
        ValueError: If the variable is not a non-negative integer, or exceeds
            :data:`_PEER_ATTACH_WAIT_MAX_MS`.
    """
    value = _env_non_negative_int(_PEER_ATTACH_WAIT_ENV_VAR)
    if value is None:
        return 0
    if value > _PEER_ATTACH_WAIT_MAX_MS:
        raise ValueError(
            f"{_PEER_ATTACH_WAIT_ENV_VAR} must be at most "
            f"{_PEER_ATTACH_WAIT_MAX_MS} ms, half of MAX's dKV lookup "
            f"timeout, got {value}"
        )
    return value


def _required_nixl_backend() -> NixlBackendType:
    """The validated NIXL transfer backend this connector must use.

    Reads ``MODULAR_NIXL_TRANSFER_BACKEND``, which is mandatory: dKV has no
    auto-select mode, so there is nothing for an unset variable to mean. An
    unset, empty, or unknown value fails model load naming the variable and
    the accepted set, rather than surfacing later as a handshake mismatch or a
    transfer against a transport that cannot do the job. ``auto`` reaches the
    validator like any other unknown name — it was the dKV server's own
    spelling for the mode that was removed, so an operator mirroring
    ``DKV_MEMXFER_BACKEND`` gets a clear error instead of a silent fallback.

    This deliberately differs from the KV transfer engine, which assumes
    ``"ucx"`` when the variable is unset. The two consumers share the
    validator, not the default.

    Returns:
        The transport to hand the Rust client, normalized to lowercase.

    Raises:
        ValueError: If the variable is unset, empty, or not a supported
            backend.
    """
    raw = os.getenv(NIXL_BACKEND_ENV_VAR, "").strip()
    if not raw:
        raise ValueError(
            f"{NIXL_BACKEND_ENV_VAR} must be set to the NIXL transport this "
            "host's fabric needs (libfabric on EFA, ucx on InfiniBand). The "
            "dKV connector has no auto-select mode, so there is no default. "
            f"Supported backends: {sorted(SUPPORTED_NIXL_BACKENDS)}"
        )
    return validate_nixl_backend(raw)


def _required_operator_env() -> tuple[NixlBackendType, str]:
    """The operator-injected settings dKV refuses to start without.

    Both the NIXL transport and the tenant identity are the deployment
    operator's to set, and a pod missing one is usually missing both, so they
    are validated in one pass: an operator learns every missing variable from
    a single model load instead of discovering the next one after fixing the
    first. A lone problem is reported on its own, so the common
    one-variable-missing message stays as direct as it was.

    Returns:
        The transport to hand the Rust client and the tenant identity.

    Raises:
        ValueError: If either variable is unset or empty, or the transport is
            not a supported backend, naming every problem found.
    """
    problems: list[str] = []

    backend: NixlBackendType | None = None
    try:
        backend = _required_nixl_backend()
    except ValueError as exc:
        problems.append(str(exc))

    # MODULAR_DKV_TENANT_ID is injected by the operator (the trust boundary —
    # not a user-facing override flag, which would be forgeable). It is
    # REQUIRED: dKV has no default/legacy single-tenant path, so an unset or
    # empty value fails model load rather than silently keying an unfenced
    # shared store. Every DP replica handshakes the same per-tenant identity
    # (kv_shard_id/replica_id zeroed), so the server keys ONE region-sharded
    # store per tenant_id (backend dedup).
    tenant_id = os.getenv("MODULAR_DKV_TENANT_ID", "")
    if not tenant_id:
        problems.append(
            "dKV requires MODULAR_DKV_TENANT_ID to be set to a non-empty "
            "tenant identity (the operator injects it); the legacy "
            "empty-tenant default path has been removed."
        )

    if problems:
        raise ValueError(" ".join(problems))

    assert backend is not None  # no problems recorded means it parsed
    return backend, tenant_id


def _dtype_tag(dtype: object) -> str:
    """Returns a stable, restart-invariant text tag for a ``DType``.

    Uses the enum member ``name`` (such as ``"bfloat16"``) when present, else
    ``str(dtype)``. Never uses Python's per-process-randomized ``hash``, so the
    fingerprint it feeds is identical across process restarts.
    """
    return getattr(dtype, "name", None) or str(dtype)


def _layout_fields(
    params: KVCacheParams | MultiKVCacheParams,
) -> list[tuple[str, str]]:
    """Folds one cache's byte-layout into ordered ``key=value`` fields.

    A leaf :class:`KVCacheParams` contributes its per-shard geometry; a
    :class:`MultiKVCacheParams` tree contributes a ``multi`` marker, its child
    count, and each child's fields recursively, prefixed by the child's index
    and name in the tree's insertion order. That order is deterministic for a
    fixed model config and matches the declared leaf order the concatenated
    block (and thus ``unit_strides``) follows, so folding the index and name
    makes any child add/remove/reorder flip the fingerprint.

    Excludes the contract version and the concatenated ``unit_strides``, which
    :func:`_kv_config_hash` owns at the top level so a multi-cache tree folds
    one stride list spanning all its leaves.
    """
    if isinstance(params, MultiKVCacheParams):
        fields: list[tuple[str, str]] = [
            ("multi", "1"),
            ("child_count", str(len(params.children))),
        ]
        for i, (name, child) in enumerate(params.children.items()):
            # children are leaf KVCacheParams or nested MultiKVCacheParams
            assert isinstance(child, (KVCacheParams, MultiKVCacheParams))
            fields.append((f"c{i}.name", name))
            fields += [(f"c{i}.{k}", v) for k, v in _layout_fields(child)]
        return fields

    quant = params.kvcache_quant_config
    if params.quantized_kv_cache and quant is not None:
        quant_desc = (
            f"{_dtype_tag(quant.scale_dtype)}:{quant.quantization_granularity}"
        )
    else:
        quant_desc = "none"
    block_value_bytes = (
        math.prod(params.shape_per_block) * params.dtype.size_in_bytes
    )
    fields = [
        ("dtype", _dtype_tag(params.dtype)),
        ("dtype_bytes", str(params.dtype.size_in_bytes)),
        ("kv_dim", str(params.kv_dim)),
        ("head_dim", str(params.head_dim)),
        ("num_layers", str(params.num_layers)),
        ("page_size", str(params.page_size)),
        ("n_kv_heads_per_device", str(params.n_kv_heads_per_device)),
        ("tensor_parallel_degree", str(params.tensor_parallel_degree)),
        ("quant", quant_desc),
        ("block_value_bytes", str(block_value_bytes)),
        # Folded because it is what makes this leaf windowed, and so what
        # decides the GroupRecency it advertises (`_group_recency` reads the
        # same windowing off the leaf's `KVCacheGroupId`). Recency is NOT part
        # of the negotiated geometry the reattach path compares -- so without
        # it two configs differing only in whether a leaf is windowed hash
        # identically while advertising a different eviction policy for the
        # same id. A share built under the other one keeps its GroupKind forever
        # (`build_loaded` never re-runs), and a FullAttention share handed a
        # tail-anchored window reverse-walks it, making the NEWEST in-window
        # block the coldest. That is an inversion, not a degradation. Free to
        # add here because v=3 already purges every share. A real
        # `KVCacheParams` always carries the field -- `None` on a full leaf, an
        # int on a sliding one -- so the `getattr` default is reached only by a
        # params stand-in that predates it, which is why it is not `None`: the
        # fold has to stay a stable string for whatever a caller hands over.
        ("window_size", str(getattr(params, "window_size", -1))),
    ]
    # Appended only for a split layout, so every other fingerprint is
    # unchanged. A params stand-in that predates the field is unsplit.
    if getattr(params, "has_split_head_dims", False):
        fields.append(("v_head_dim", str(params.v_head_dim)))
    return fields


def _kv_config_hash(
    params: KVCacheParams | MultiKVCacheParams, unit_strides: Sequence[int]
) -> int:
    """Computes the stable 64-bit KV-cache layout fingerprint.

    This is the producer of ``ExchangeMetadataRequest.kv_config_hash``. Two KV
    shares hold byte-identical KV only when their ``(tenant_id, kv_config_hash,
    kv_shard_id)`` all match, so this value must capture everything that makes
    two KV blocks byte-incompatible and must be byte-stable across restarts (the
    dKV reattach / compatibility consumer, CLIN-1474, compares it).

    Contract (bump the ``v`` field on any change). The fields below are folded,
    in this order, into a canonical newline-joined ``key=value`` UTF-8 string;
    the hash is the first 8 bytes of that string's SHA-256 as a big-endian
    unsigned integer — the same 64-bit convention as the dkv ``seq_hash`` and
    :func:`_to_dkv_u64`:

    * ``v`` — contract version (``3``; see the bump note below).
    * the cache geometry from :func:`_layout_fields`: for a single-group leaf,
      its dtype/kv_dim/head_dim/num_layers/page_size/head-count/TP/quant/value
      bytes (unchanged from the ``v=2`` leaf encoding, so single-group
      fingerprints stay byte-identical); for a :class:`MultiKVCacheParams` tree
      (speculative draft+target, quantized values+scales), a ``multi`` marker
      plus each child's fields folded recursively under its index and name.
    * ``unit_strides`` — comma-joined per-page byte stride of one shard's
      buffer units in declared leaf order (values, quant scales, indexer,
      draft, and so on), derived by :func:`_shard_unit_strides`. A
      shard's dKV block is these strides concatenated across the WHOLE cache
      tree, so any change to the unit set or its ordering makes stored blocks
      byte-incompatible and must flip the hash. Folding one shard's subsequence
      rather than the flat physical buffer list keeps the folded shape identical
      between replicated and sharded layouts; the shard count is already
      pinned by ``tensor_parallel_degree``.

    Model/weights identity is deliberately NOT folded here: a different model is
    a different Mammoth deployment, hence a different ``tenant_id`` (already part
    of the dedup key). Reattaching persisted shares across a same-``tenant_id``
    weights swap (CLIN-1474) must additionally fold a weights/version fingerprint
    threaded from the pipeline config — a documented follow-up, out of scope for
    this handshake.

    ``v=3`` marks the per-leaf group geometry. Before it, a shard advertised no
    groups and the server fell back to ``ShardBuffers::bytes_per_page``, so a
    values+scales tree stored ONE group of ``V+S`` bytes; now it advertises
    ``[(1, V), (2, S)]`` and stores one group per leaf. ``_layout_fields`` and
    ``unit_strides`` do not move under that change -- both encode the same
    per-unit strides either way -- so without the bump a live share would take
    the matching-hash reattach branch in ``prepare_share_slot``, find a
    different geometry, and return ``StorageError::Config``. That surfaces as a
    ``ValueError``, which admission does not retry, so the pod would crashloop
    rather than rebuild the share. (``v=2`` was itself the bump for the block
    layout becoming the concatenation of every buffer unit rather than the
    value buffer alone.)

    The bump invalidates EVERY share, not only the multi-unit trees whose
    geometry actually moved: ``v`` is folded for every config, so a
    single-full-leaf llama share is purged and rebuilt too even though it
    advertises byte-identically before and after. That is the intended trade --
    purge and cold-start beats crashloop, and a per-field bump would have to be
    read by a server that does not have one -- but it means the rollout cost is
    one cold start per TENANT, not per hybrid model.

    Rollout note for a deployment with G2 enabled: ``build_g2`` handles a stamp
    mismatch with an inline ``remove_dir_all(disk_dir)`` ON THE HANDSHAKE PATH,
    which is exactly the work ``unlink_condemned_g2`` exists to keep off it
    ("releasing the extents of a preallocated pool is far too slow to hold up a
    restart"). Every tenant's first post-upgrade handshake pays that delete
    synchronously, against an admission budget sized for a 1.6 TiB carve rather
    than for deleting a multi-TiB pool. Clearing the G2 subtree before rolling
    this out removes the delete entirely, since the ``fallocate`` was going to
    happen either way.

    Args:
        params: The KV-cache parameters for this deployment — a single-group
            leaf or a multi-cache tree.
        unit_strides: Per-page byte stride of one shard's buffer units in
            canonical order, from :func:`_shard_unit_strides`.

    Returns:
        The 64-bit layout fingerprint.
    """
    fields = [
        ("v", "3"),
        *_layout_fields(params),
        ("unit_strides", ",".join(str(s) for s in unit_strides)),
    ]
    canonical = "\n".join(f"{k}={v}" for k, v in fields).encode("utf-8")
    return int.from_bytes(
        hashlib.sha256(canonical).digest()[:8], "big", signed=False
    )


def _resolve_replica_identities(
    num_replicas: int,
    params: KVCacheParamInterface,
    unit_strides: Sequence[int],
) -> tuple[int, list[tuple[int, int]]]:
    """Resolves the per-DP-replica dKV handshake identity.

    Returns the shared ``kv_config_hash`` and, per DP replica in order, its
    ``(kv_shard_id, replica_id)``. Under backend dedup one store is keyed per
    tenant: every DP replica handshakes the same zeroed store-key identity
    ``(kv_shard_id, replica_id) == (0, 0)`` and registers its full TP GPU set in
    one client, so the dKV server keys a single (region-sharded) store per
    ``tenant_id``. Every topology is admitted — single-group and shallow
    multi-cache (speculative / quantized) alike; the layout hash folds the whole
    cache tree (:func:`_kv_config_hash`).

    The MHA/GQA-vs-MLA distinction is deliberately NOT in the store key — it
    lives in the per-block ``BlockKey`` ``tp_shard_id`` the Rust client derives
    from ``num_participating_shards`` — so identical-KV shards (DP replicas, or
    MLA's replicated latent) dedup while distinct head shards co-reside in the
    one store, never deduped against each other.

    Args:
        num_replicas: Number of DP replicas (one dKV client each, registering
            that replica's full TP GPU set).
        params: KV-cache parameters, folded into the shared layout hash.
        unit_strides: Per-page byte stride of one shard's buffer units in
            canonical order, folded into the layout hash.

    Returns:
        ``(kv_config_hash, [(kv_shard_id, replica_id), ...])`` — one zeroed
        identity per DP replica.

    Raises:
        ValueError: If ``num_replicas`` disagrees with ``data_parallel_degree``.
    """
    # Every KV topology resolves here: single-group and shallow multi-cache
    # (speculative draft+target, quantized values+scales) alike. A multi-cache
    # block rides as the concatenated-unit block _group_units_by_shard builds,
    # and the layout hash folds the whole cache tree (_kv_config_hash). True
    # per-group tagging for independent hybrid/SWA groups is a separate
    # block-manager effort (the connector keys every op under the full-attention
    # group today), out of scope here.
    assert isinstance(params, (KVCacheParams, MultiKVCacheParams))
    if num_replicas != params.data_parallel_degree:
        raise ValueError(
            f"replica count {num_replicas} does not match data_parallel_degree "
            f"{params.data_parallel_degree}; the per-replica client mapping "
            "would be wrong"
        )
    # One store per tenant: every DP replica handshakes the same zeroed store-key
    # identity ((kv_shard_id, replica_id) == (0, 0)); the shard/replica
    # distinctions are carried in the per-block BlockKey, not here.
    return _kv_config_hash(params, unit_strides), [(0, 0)] * num_replicas


def _resolve_admission_timeout_s(env: Mapping[str, str] | None = None) -> float:
    """Resolves the admission retry budget, raising it to cover several attempts.

    A budget too small to retry is corrected with a warning rather than
    rejected. The point of the floor is to guarantee that a transient refusal is
    retried; failing model load at construction would trade one broken outcome
    for another, and would do it to deployments that merely pinned the old
    default.

    Args:
        env: Environment to read; defaults to :data:`os.environ`. Injectable for
            tests.

    Returns:
        The admission budget in seconds, never below the floor.

    Raises:
        ValueError: If ``MODULAR_DKV_ADMISSION_TIMEOUT_S`` is set but not a
            positive, finite number. This shim is its only reader, so there is
            no permissive parser to mirror and a typo is worth surfacing.
    """
    env = os.environ if env is None else env

    raw = env.get("MODULAR_DKV_ADMISSION_TIMEOUT_S")
    if raw is None:
        admission_s = _DEFAULT_ADMISSION_TIMEOUT_S
    else:
        try:
            admission_s = float(raw)
        except ValueError:
            raise ValueError(
                f"MODULAR_DKV_ADMISSION_TIMEOUT_S={raw!r} is not a number"
            ) from None
        if not (0 < admission_s < float("inf")):
            raise ValueError(
                f"MODULAR_DKV_ADMISSION_TIMEOUT_S={raw!r} must be a positive, "
                f"finite number"
            )

    minimum = _MIN_ADMISSION_ATTEMPTS * _DEFAULT_HANDSHAKE_TIMEOUT_S
    if admission_s < minimum:
        _logger.warning(
            "dKV admission budget %gs is below %.0fs, the time %d handshake "
            "attempts can take, so a transient refusal would fail model load "
            "instead of being retried; using %.0fs. Set "
            "MODULAR_DKV_ADMISSION_TIMEOUT_S at or above %.0fs to silence this.",
            admission_s,
            minimum,
            _MIN_ADMISSION_ATTEMPTS,
            minimum,
            minimum,
        )
        return minimum
    return admission_s


def _left_copy_in_flight(err: BaseException) -> bool:
    """Returns whether ``err`` gave up on a copy that may still write its pages.

    The binding marks such a failure with a true ``copy_in_flight``
    attribute, and :func:`_as_load_failure` turns it into a
    :class:`KVLoadAbandoned`.
    """
    return isinstance(err, KVLoadAbandoned) or bool(
        getattr(err, "copy_in_flight", False)
    )


def _failure_to_raise(
    kept: BaseException | None, err: BaseException, what: str
) -> BaseException:
    """Picks which of two failures one transfer raises and logs the other.

    The first failure wins unless only the later one left a copy running,
    because the caller has to keep the pages of such a copy out of use, and
    the failure it is handed is all it decides that from. A keyboard
    interrupt or a system exit kept first still wins, so a copy left running
    never swallows it.
    """
    if kept is None:
        return err
    if (
        not isinstance(kept, (KeyboardInterrupt, SystemExit))
        and _left_copy_in_flight(err)
        and not _left_copy_in_flight(kept)
    ):
        kept, err = err, kept
    _logger.error(what, exc_info=err)
    return kept


def _drain(transfers: Sequence[KVTransfer]) -> None:
    """Waits for every transfer in ``transfers``, draining all of them.

    Guarded per transfer with the first failure re-raised at the END rather
    than immediately: this is what stands between a short delivery and the
    caller freeing a page with an H2D still landing in it, so one leaf's
    transport error must not skip the leaves after it. A failure that left a
    copy running is raised ahead of the others, since the caller must then
    keep the pages.

    ``synchronize`` takes its handles out, so draining the same transfer twice
    is a no-op and the unwind path can drain blindly.
    """
    first: BaseException | None = None
    for transfer in transfers:
        try:
            transfer.synchronize()
        except BaseException as err:
            first = _failure_to_raise(
                first, err, "dkv transfer synchronize failed"
            )
    if first is not None:
        raise first


def _as_load_failure(err: BaseException) -> BaseException:
    """Types a transport error from the client as :class:`KVLoadFailed`.

    The binding raises a plain ``RuntimeError`` for a transport or transfer
    condition and ``ValueError`` for a caller bug. Anything else comes back
    unchanged, a ``RuntimeError`` subclass included, so a bug in the shim or
    the binding still crashes rather than reading as a copy the manager can
    recompute. A failure the binding marks as having left its copy running
    becomes :class:`KVLoadAbandoned`, so the manager keeps its pages.
    """
    if type(err) is not RuntimeError:
        return err
    failure = (
        KVLoadAbandoned(str(err))
        if _left_copy_in_flight(err)
        else KVLoadFailed(str(err))
    )
    failure.__cause__ = err
    return failure


class _DkvBatchTransfer:
    """One :class:`DKVConnector` call's transfers, polled as one.

    One per leaf that posted, because a leaf's transfer settles that leaf's
    own lease or writes. The manager pins the device blocks and defers what
    depends on the copy -- committing an onloaded prefix, freeing an offload's
    source -- until this reads complete, and the scheduler holds an onloading
    request out of the batch meanwhile, so the GPU runs other ready work while
    the copy drains.

    ``g0_blocks_per_leaf`` is what an offload took; a load is handed the exact
    blocks to fill. ``writeback_blocks_per_leaf`` is which of those a hinted
    peer filled, listed for write-back only with
    ``MODULAR_DKV_OFFLOAD_PEER_LOADS`` on.
    """

    def __init__(
        self,
        transfers: Sequence[KVTransfer],
        g0_blocks_per_leaf: Mapping[str, Sequence[int]] | None = None,
        writeback_blocks_per_leaf: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        self._pending = list(transfers)
        self._g0_blocks_per_leaf: Mapping[str, Sequence[int]] = (
            g0_blocks_per_leaf or {}
        )
        self._writeback_blocks_per_leaf: Mapping[str, Sequence[int]] = (
            writeback_blocks_per_leaf or {}
        )
        # A terminal failure, kept so every later poll reports it too. The
        # scheduler's cordon sweep and the block manager poll the SAME object,
        # in either order: if the failure were consumed by the first, the
        # second would read complete and commit blocks the copy never filled
        # into the device prefix cache.
        self._failure: BaseException | None = None

    @property
    def g0_blocks_per_leaf(self) -> Mapping[str, Sequence[int]]:
        """The device blocks this transfer pins until it completes, per leaf."""
        return self._g0_blocks_per_leaf

    @property
    def writeback_blocks_per_leaf(self) -> Mapping[str, Sequence[int]]:
        """Blocks a hinted peer filled, to write back, per leaf."""
        return self._writeback_blocks_per_leaf

    def is_complete(self) -> bool:
        """Whether every leaf's copy has landed. Never blocks.

        Polls every outstanding leaf rather than stopping at the first one
        still in flight, since settling is what releases a read's reader pin
        and marks a write readable. A read whose transfer failed raises
        :class:`KVLoadFailed` rather than reading complete, because its
        destination blocks hold garbage; a write's failure is kept local,
        since the engine cannot remediate a batch that was not cached.

        A failure is sticky: it is re-raised to every later caller, so a
        transfer cannot report failure to one poller and completion to the
        next.
        """
        if self._failure is not None:
            raise self._failure
        if not self._pending:
            return True
        pending = self._pending
        self._pending = []
        first: BaseException | None = None
        for transfer in pending:
            try:
                if not transfer.is_complete():
                    self._pending.append(transfer)
            except BaseException as err:
                first = _failure_to_raise(
                    first, err, "dkv transfer poll failed"
                )
        if first is not None:
            # The caller unpins this transfer's blocks on the failure, so a
            # leaf still in flight has to be waited out first or its copy
            # lands in a page that has been freed and reused. A leaf the drain
            # gives up on while it still runs makes the whole load abandoned.
            still_flying = self._pending
            self._pending = []
            try:
                _drain(still_flying)
            except BaseException as err:
                first = _failure_to_raise(
                    first,
                    err,
                    "draining the surviving leaves of a failed dkv load failed",
                )
            self._failure = _as_load_failure(first)
            raise self._failure
        return not self._pending

    def synchronize(self) -> None:
        """Blocks until every leaf's copy has landed. Drain and teardown only.

        Idempotent in what it waits on: a drained transfer keeps no handle, so
        a second call waits on nothing. A failure still surfaces every time,
        for the same reason :meth:`is_complete` re-raises it.
        """
        pending = self._pending
        self._pending = []
        try:
            _drain(pending)
        except BaseException as err:
            if self._failure is None:
                self._failure = _as_load_failure(err)
        if self._failure is not None:
            raise self._failure


class _DkvPendingLookup:
    """One request's leased reads, one per leaf, polled as one.

    Each leaf's read runs on that leaf's own client, so every one is started
    before any is polled and the reads overlap. The lease lives in the
    per-leaf handles rather than in a client's single prepared slot, so any
    number of requests can hold one on the same clients at once, and
    ``depths`` is how :meth:`DKVConnector.load_lookup` addresses the lease
    from the hashes the manager hands back.
    """

    def __init__(
        self,
        replica_idx: int,
        handles: Mapping[str, _DkvLookup],
        dkv_hashes: Sequence[int],
    ) -> None:
        self.replica_idx = replica_idx
        self.handles = dict(handles)
        self.depths = {
            dkv_hash: depth for depth, dkv_hash in enumerate(dkv_hashes, 1)
        }
        self._width = len(dkv_hashes)
        self._complete = False

    def is_complete(self) -> bool:
        """Returns whether every leaf's read has answered. Never blocks.

        An answer never goes back to unanswered, so once every leaf has
        answered this stops polling them. A cordoned request is polled on
        every scheduler iteration, and each poll is a call into the
        extension per leaf.
        """
        if not self._complete:
            self._complete = all(
                handle.is_complete() for handle in self.handles.values()
            )
        return self._complete

    def masks(self) -> Mapping[str, Sequence[bool]]:
        """Returns each leaf's residency, once every leaf has answered.

        A read that failed or was skipped answers all false, which is a miss
        and never an error.
        """
        if not self.is_complete():
            raise RuntimeError("dkv lookup has not answered on every leaf yet")
        resident = {
            leaf_id: list(handle.resident_mask())
            for leaf_id, handle in self.handles.items()
        }
        # O(leaves), not O(blocks), because the manager indexes these masks
        # positionally, so a mis-sized one has to fail here rather than as an
        # IndexError inside a serving request.
        short_mask = {
            leaf_id: len(mask)
            for leaf_id, mask in resident.items()
            if len(mask) != self._width
        }
        if short_mask:
            raise ValueError(
                f"dkv start_prepare_load answered {short_mask} blocks wide "
                f"over {self._width} blocks"
            )
        return resident


class _DkvPendingProbe:
    """One pricing's presence calls, one per shard layout, polled as one.

    Answers per replica asked, as :meth:`DKVConnector.probe` does. A
    replica the calls did not price answers an empty mapping, so its own
    lease decides what it loads. Reads ``None`` when any call was shed, timed
    out, or reached a server without presence.
    """

    def __init__(
        self,
        leaf_ids: Sequence[str],
        handles: Sequence[tuple[Sequence[str], _DkvPresence]],
        width: int,
        replica_idxs: Sequence[int],
        able: Sequence[int],
    ) -> None:
        self._leaf_ids = list(leaf_ids)
        self._handles = list(handles)
        self._width = width
        self._replica_idxs = list(replica_idxs)
        self._able = set(able)
        self._complete = False

    def is_complete(self) -> bool:
        """Returns whether every layout's call has answered. Never blocks."""
        if not self._complete:
            self._complete = all(
                handle.is_complete() for _, handle in self._handles
            )
        return self._complete

    def masks(self) -> list[Mapping[str, Sequence[bool]]] | None:
        """Returns each replica's residency, once every layout has answered."""
        if not self.is_complete():
            raise RuntimeError("dkv presence has not answered on every layout")
        answered: dict[str, Sequence[bool]] = {}
        for leaf_ids, handle in self._handles:
            answer = handle.masks()
            if answer is None:
                return None
            if len(answer) != len(leaf_ids) or any(
                len(mask) != self._width for mask in answer
            ):
                raise ValueError(
                    f"dkv start_presence answered {len(answer)} leaves "
                    f"{[len(mask) for mask in answer]} blocks wide for "
                    f"leaves {leaf_ids} over {self._width} blocks"
                )
            answered.update(
                zip(leaf_ids, [list(mask) for mask in answer], strict=True)
            )
        resident: Mapping[str, Sequence[bool]] = {
            leaf_id: answered[leaf_id] for leaf_id in self._leaf_ids
        }
        unknown: Mapping[str, Sequence[bool]] = {}
        return [
            resident if r in self._able else unknown for r in self._replica_idxs
        ]

    def colocated_runs(self) -> list[Mapping[str, int]] | None:
        """Returns each replica's co-located run per leaf, once answered.

        Read apart from :meth:`masks`, so a call a peer left unanswered still
        reports the run the co-located dKV found. A layout whose call reports
        no run, or whose extension predates it, leaves its leaves out, and
        ``None`` means no leaf has one.
        """
        if not self.is_complete():
            raise RuntimeError("dkv presence has not answered on every layout")
        runs: dict[str, int] = {}
        for leaf_ids, handle in self._handles:
            if not hasattr(handle, "colocated_runs"):
                continue
            answer = handle.colocated_runs()
            if answer is None:
                continue
            if len(answer) != len(leaf_ids):
                raise ValueError(
                    f"dkv start_presence answered {len(answer)} co-located "
                    f"runs for leaves {leaf_ids}"
                )
            runs.update(zip(leaf_ids, answer, strict=True))
        if not runs:
            return None
        return [runs if r in self._able else {} for r in self._replica_idxs]


class _DkvSyncLookup(CompletedLookup):
    """A lookup answered in place by an extension without the async entries.

    Its lease sits in each client's single prepared slot, so the next lookup
    on the same replica supersedes it. ``depths`` is the map this lookup
    recorded, which is how :meth:`DKVConnector.load_lookup` tells its own
    lease from a later request's.
    """

    def __init__(
        self,
        masks: Mapping[str, Sequence[bool]],
        replica_idx: int,
        depths: Mapping[int, int] | None,
    ) -> None:
        super().__init__(masks)
        self.replica_idx = replica_idx
        self.depths = depths


class DKVConnector(KVConnector):
    """``KVConnector`` backed by the ``dkv_connector`` Rust client.

    A single instance serves every DP replica. The underlying Rust client is
    inherently per-endpoint (its ``load``/``offload`` reference block ids into
    one registered device-buffer set and carry no replica/group key), so this
    shim owns one client per leaf per DP replica in ``self._clients`` and routes
    each call to the matching leaf client for the request's processing replica.

    Under backend dedup there is one client per DP replica. Each client
    registers its replica's FULL TP GPU set (so MLA keeps
    ``device_buffers.len() == tp`` and NVLink broadcast stays engaged), and every
    DP replica of a tenant handshakes the same per-tenant store identity
    (``kv_shard_id`` / ``replica_id`` zeroed), so the server keys ONE
    region-sharded store per ``tenant_id``. :meth:`load` / :meth:`offload`
    therefore issue exactly one call, to the processing replica's client. The
    MHA/GQA-vs-MLA distinction is carried by the per-block ``BlockKey``
    ``tp_shard_id`` the Rust client builds, not by the store key: identical-KV
    shards dedup, distinct head shards co-reside.
    """

    @traced
    def __init__(
        self,
        leaves: Mapping[str, KVCacheGroupId],
        replica_kv_memory: Sequence[Mapping[str, KVCacheMemory]],
        local_block_store_endpoint: str,
        devices: Sequence[Device],
        params: KVCacheParamInterface,
        sequence_major_striping: bool = False,
    ) -> None:
        """Constructs and admits one dKV client per leaf and data-parallel replica.

        Args:
            leaves: Mapping from leaf identity to attention group.
            replica_kv_memory: Per-replica offload-ready KV memory by leaf.
            local_block_store_endpoint: Co-located dKV control-plane endpoint.
            devices: The pipeline's flat, ordered device list across replicas.
            params: KV-cache parameters, folded into the tenant store's layout
                ``kv_config_hash``.
            sequence_major_striping: Whether dKV targets new blocks with equal
                placement keys to one dKV region per tensor-parallel shard.
                Deduplicated blocks keep their stored locations. The Rust
                client advertises this setting in the handshake. Defaults to
                ``False``.

        Raises:
            DkvClientTooOldError: If the installed ``dkv_connector`` extension
                has no ``API_LEVEL`` or its value is below
                ``_MIN_CLIENT_API_LEVEL``.
            ValueError: If a connector argument or environment variable is
                invalid. This includes an empty or unsupported leaf tree,
                mismatched replica KV memory, an unsupported NIXL transport,
                and missing ``MODULAR_NIXL_TRANSFER_BACKEND`` or
                ``MODULAR_DKV_TENANT_ID``. The constructor reports missing
                operator variables together.
        """
        # First, and before the deferred import below: this is a pure check on
        # the leaf tree, it is the cheapest thing here, and an unsupported tree
        # is a config error nothing further can make serviceable. Running it
        # ahead of the import also means a bad tree reports itself as such on a
        # host where the optional extension is missing, rather than as a
        # confusing ModuleNotFoundError. The ONLY place the tree is validated:
        # every caller builds through this constructor, so neither
        # create_connector nor a cache manager repeats it.
        _validate_dkv_leaves(leaves)

        # Deferred so importing this module (e.g. by a non-dKV pipeline) does
        # not require the optional, runtime-provided dkv_connector extension to
        # be installed.
        import dkv_connector as _dkv_extension

        _DkvConnectorClient = _dkv_extension.DkvConnector

        _require_client_api_level(_DkvConnectorClient)

        # The Rust client creates a NIXL agent, which dlopens the transport
        # plugin RTLD_LOCAL; the UCX flavors carry unresolved CUDA/NVML (and,
        # for the verbs flavors, rdma-core) symbols that must already be
        # RTLD_GLOBAL in this process or the plugin faults as it loads. The
        # libfabric flavor links its stack and needs none of this, but the
        # preload skips absent libraries, so it stays backend-agnostic here
        # rather than duplicating the backend dispatch.
        preload_nixl_plugin_deps()

        if not replica_kv_memory or not all(replica_kv_memory):
            raise ValueError(
                "DKVConnector requires at least one KV cache buffer per replica"
            )
        if any(set(memory) != set(leaves) for memory in replica_kv_memory):
            raise ValueError(
                "DKVConnector leaf mapping must match every replica's KV memory"
            )
        self._leaves = dict(leaves)
        self._wire_ids = _leaf_wire_ids(self._leaves)
        self._page_size = params.page_size
        self._derive_leaf_shape()

        listen_port = int(os.getenv("MODULAR_DKV_NIXL_LISTEN_PORT", "0"))
        # Both operator-injected variables at once, so a pod missing both is
        # told about both (CLIN-1730 made the transport required alongside the
        # tenant identity, and reading them separately reported only the first).
        backend, tenant_id = _required_operator_env()

        # Kill-switch (CLIN-1534): a G0 prefix-cache hit refreshes dKV recency
        # via touch(). Set MODULAR_DKV_DISABLE_G0_TOUCH to make touch() a no-op
        # so the behavior can be backed out with an env var + restart, no code
        # revert. Read once here (not per call); BlockManager always calls
        # touch, the connector decides. Same truthy convention as block_manager's
        # MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE flag.
        self._g0_touch_disabled = _env_truthy("MODULAR_DKV_DISABLE_G0_TOUCH")
        # Opt-in (CLIN-2163): a hinted lookup asks its first peer while the
        # co-located dKV is still answering. Read once here like the touch
        # kill-switch above, with the same truthy set, because MAX takes
        # connector settings from engine-pod env rather than CLI flags.
        overlap_peer_lookups = _env_truthy("MODULAR_DKV_OVERLAP_PEER_LOOKUPS")
        # Opt-in (CLIN-2228): an async lookup whose hint names a peer not yet
        # attached, past what the co-located dKV holds, waits this long for
        # the attach, so the first request naming a peer can load from it.
        # The scheduler holds the prompts queued behind that request for as
        # long, so keep it to about one attach.
        peer_attach_wait_ms = _peer_attach_wait_ms()
        if peer_attach_wait_ms:
            _logger.warning(
                "%s=%d: a hinted dKV lookup may wait up to %d ms for a peer "
                "attach, holding the prompts queued behind it on this replica "
                "for as long",
                _PEER_ATTACH_WAIT_ENV_VAR,
                peer_attach_wait_ms,
                peer_attach_wait_ms,
            )
        # Opt-in: a load reports the blocks a hinted peer filled, so the block
        # manager writes them back to the co-located dKV at release. Read once
        # here with the same truthy set as the switches above.
        self._offload_peer_loads = _env_truthy("MODULAR_DKV_OFFLOAD_PEER_LOADS")

        num_replicas = len(replica_kv_memory)
        # one shard's per-unit page strides in canonical order, from replica 0
        # because every DP replica runs the same model and config and so the
        # same layout; folded into the layout hash because a shard's dKV block
        # is these strides concatenated
        unit_strides = [
            stride
            for leaf_id in leaves
            for stride in _shard_unit_strides([replica_kv_memory[0][leaf_id]])
        ]
        # No mixed replicated/sharded warning here any more: with one client
        # per leaf, ``_group_units_by_shard`` computes ``shards_are_identical``
        # over a single leaf, so a replicated leaf gets its own ``is_mla=True``
        # client and is stored once rather than once per TP shard. A mixed tree
        # no longer rides the per-shard path, so the footprint multiplier the
        # warning described is gone.
        #
        # That is a pure win only where the NVLink broadcast arms. ``is_mla``
        # makes the client mint one key per hash and fill device buffer 0; the
        # other shards are filled by the broadcast, which needs a same-host
        # endpoint, peer access and tp >= 2, and which the Rust side arms
        # best-effort. Where it does not arm, shards 1..tp-1 keep stale KV --
        # the loop after admission warns on exactly that combination.
        kv_config_hash, replica_identities = _resolve_replica_identities(
            num_replicas, params, unit_strides
        )
        # Total GPUs this tenant occupies across the node (dp * tp), sent in every
        # replica's handshake so the server sizes the ONE per-tenant store to
        # per_gpu_slice * tenant_gpu_count and region-shards it into that many
        # per-GPU NUMA-local regions.
        tenant_gpu_count = num_replicas * params.tensor_parallel_degree
        # The full per-GPU device ordinals this tenant occupies (all dp * tp
        # GPUs, in region order), threaded to every replica's client so each
        # handshake conveys the tenant's WHOLE per-socket NUMA layout. A DP
        # replica's own client registers only its 1/tp of the GPUs, so without
        # this the server would region-shard the store from one replica's
        # single-socket view and bind every region to that socket, breaking
        # NUMA-awareness on the DP path. dKV resolves each ordinal's NUMA node
        # the same way the connector resolves its own.
        tenant_gpu_device_ids = [device.id for device in devices]

        # ``devices`` is the pipeline's flat, ordered device list across every
        # replica; split it into each replica's canonical device order so a
        # client can bind its shard ids to that order. This is the same split the
        # cache manager applies, and it is sourced independently of
        # ``to_memory``, so it is a real cross-check on the buffer ordering rather
        # than a restatement of it.
        devices_per_replica = split_into_groups(list(devices), num_replicas)

        admission_timeout_s = _resolve_admission_timeout_s()

        heartbeat_overrides = _heartbeat_overrides()
        if heartbeat_overrides:
            _logger.info(
                "dKV heartbeat poller overridden from the environment: %s",
                heartbeat_overrides,
            )

        # Each client retries its own connect and handshake ("admission") on
        # transient failures within ``admission_timeout_s``, on the one NIXL
        # agent it builds; model readiness is gated on ALL clients admitting, so
        # a client whose budget runs out raises here and fails model load rather
        # than serving with a partial dKV.
        # ``self._clients[replica_idx][leaf_id]`` is one client per leaf per DP
        # replica: ``load`` / ``offload`` / ``touch`` index both, and the
        # client-wide fan-outs (wait_for_*, metrics, take_metrics) iterate
        # every client of every replica.
        self._clients: list[dict[str, _DkvClient]] = []
        # Per replica, the candidate its outstanding lookup leased, as depths:
        # dkv hash -> how many blocks of the candidate end at it. `load` reads
        # it to turn the manager's per-leaf hashes back into the depth
        # `load_prepared` wants, and every path out of `load` pops it.
        # One entry per replica at most: a replica's lookup is answered before
        # the next one is asked, on the one scheduler thread.
        self._leased_depths: dict[int, dict[int, int]] = {}
        # Loads refused since the last take_metrics, as TierConnector counts
        # its own, so both reach connector_loads_refused.
        self._loads_refused = 0
        # Each client registers its replica's FULL TP GPU set (that leaf's units
        # concatenated per shard by _make_client). For MLA this restores
        # device_buffers.len() == tp, so the Rust client's NVLink broadcast +
        # NUMA-local first hop re-engage (the CLIN-1512 per-GPU split had made
        # them inert). The store key stays per-tenant — replica_identities zeros
        # kv_shard_id/replica_id, so every DP replica of a tenant resolves to
        # ONE store — and the per-block BlockKey tp_shard_id carries the
        # MHA/GQA-vs-MLA distinction.
        for (
            replica_memory,
            replica_devices,
            (kv_shard_id, replica_id),
        ) in zip(
            replica_kv_memory,
            devices_per_replica,
            replica_identities,
            strict=True,
        ):
            clients_for_replica: dict[str, _DkvClient] = {}
            # One geometry per leaf so dKV pages are lcm(each leaf's
            # block_bytes), not lcm of concatenated values+scales. Each entry is
            # the whole triple (id, block bytes, recency) -- the shape
            # ``dkv_connector::GroupSpec`` carries end to end, so nothing
            # downstream re-joins a recency to an id by index.
            group_specs = [
                (
                    self._wire_ids[leaf_id],
                    sum(_shard_unit_strides([replica_memory[leaf_id]])),
                    recency,
                )
                for leaf_id, recency in zip(
                    self._leaves, self._group_recencies, strict=True
                )
            ]
            for leaf_id in self._leaves:
                clients_for_replica[leaf_id] = self._make_client(
                    _DkvConnectorClient,
                    [replica_memory[leaf_id]],
                    local_block_store_endpoint,
                    listen_port,
                    backend,
                    replica_devices,
                    groups=group_specs if self._advertise_groups else [],
                    owner_group_id=self._wire_ids[leaf_id],
                    tenant_id=tenant_id,
                    kv_config_hash=kv_config_hash,
                    kv_shard_id=kv_shard_id,
                    replica_id=replica_id,
                    tenant_gpu_count=tenant_gpu_count,
                    tenant_gpu_device_ids=tenant_gpu_device_ids,
                    heartbeat_overrides=heartbeat_overrides,
                    overlap_peer_lookups=overlap_peer_lookups,
                    peer_attach_wait_ms=peer_attach_wait_ms,
                    admission_timeout_s=admission_timeout_s,
                    sequence_major_striping=sequence_major_striping,
                )
            self._clients.append(clients_for_replica)
        # One client per leaf per DP replica. load/offload index
        # self._clients[replica_idx][leaf_id]; each Rust client owns one leaf's
        # buffers and that leaf's store namespace. Guard the mapping fail-loud.
        if len(self._clients) != num_replicas or any(
            set(clients) != set(self._leaves) for clients in self._clients
        ):
            raise RuntimeError(
                "dKV connector client topology does not match its leaf mapping"
            )
        self._group_presence_layouts(
            {
                leaf_id: replica_kv_memory[0][leaf_id].replicated
                for leaf_id in self._leaves
            }
        )
        self._detect_client_entries()
        if self._offload_peer_loads and not _writeback_supported(
            _dkv_extension
        ):
            _logger.warning(
                "MODULAR_DKV_OFFLOAD_PEER_LOADS is set, but this dkv_connector extension does not report which load blocks a peer filled, so peer-loaded blocks are not written back. Install the dkv_connector wheel built with this MAX to write them back."
            )
            self._offload_peer_loads = False

        # Surface the Rust connector's MLA NVLink-broadcast status to the serve
        # process: the Rust side logs it through ``tracing`` at ``info``, and the
        # subscriber the connector now installs defaults to ``warn``, so it stays
        # quiet unless ``RUST_LOG`` raises it. ``broadcast_peer_count`` is
        # ``tp - 1`` once the broadcast armed at handshake, and 0 for a non-MLA
        # model, a single device, or a topology without peer access, so log only
        # when it engaged.
        for idx, clients in enumerate(self._clients):
            for leaf_id, client in clients.items():
                peers = client.broadcast_peer_count()
                if peers:
                    _logger.info(
                        "dKV MLA NVLink broadcast enabled: replica %d, leaf %s "
                        "broadcast_peer_count=%d",
                        idx,
                        leaf_id,
                        peers,
                    )
                elif (
                    params.tensor_parallel_degree > 1
                    and replica_kv_memory[idx][leaf_id].replicated
                ):
                    # A replicated leaf takes the is_mla path, which mints ONE
                    # key per hash and fills device buffer 0. Shards 1..tp-1
                    # are filled by the NVLink broadcast -- and only by it. The
                    # Rust side arms that best-effort: a peer-access or stream
                    # failure warns and leaves the connector on
                    # source-device-only behavior without failing the
                    # handshake. So this combination (replicated leaf, TP>1, no
                    # broadcast) is the one where shard 0 is the only shard
                    # that gets real KV, and every other shard reads whatever
                    # was in its buffer. Loud, because nothing downstream can
                    # tell.
                    _logger.warning(
                        "dKV replicated leaf %s on replica %d has "
                        "broadcast_peer_count=0 at tensor_parallel_degree=%d: "
                        "loads fill device buffer 0 only and shards 1..%d keep "
                        "stale KV. Requires a same-host (ipc://) endpoint and "
                        "a full peer-access mesh; check the connector's "
                        "broadcast-setup warnings.",
                        leaf_id,
                        idx,
                        params.tensor_parallel_degree,
                        params.tensor_parallel_degree - 1,
                    )

        _logger.info(
            "dKV admitted all %d handshake(s) across %d replica(s) for "
            "tenant %r",
            sum(len(clients) for clients in self._clients),
            num_replicas,
            tenant_id,
        )

    @property
    def leaves(self) -> Mapping[str, KVCacheGroupId]:
        """Returns the leaf IDs this connector services."""
        return self._leaves

    @staticmethod
    def _make_client(
        client_cls: type,
        kv_memory: Sequence[KVCacheMemory],
        local_block_store_endpoint: str,
        listen_port: int,
        backend: str | None,
        expected_devices: Sequence[Device],
        *,
        groups: Sequence[tuple[int, int, int]],
        owner_group_id: int,
        tenant_id: str,
        kv_config_hash: int,
        kv_shard_id: int,
        replica_id: int,
        tenant_gpu_count: int,
        tenant_gpu_device_ids: Sequence[int],
        heartbeat_overrides: Mapping[str, int],
        overlap_peer_lookups: bool,
        peer_attach_wait_ms: int,
        admission_timeout_s: float,
        sequence_major_striping: bool,
    ) -> _DkvClient:
        # Group the per-leaf units into one (device_id, units) entry
        # per TP shard. The Rust client concatenates each shard's units, in
        # this order, into one dKV block, so a quantized cache's scale buffers
        # and a multi-cache buffer's extra caches (speculative draft and
        # target) all land inside the block rather than being dropped. The
        # stored bytes are the shard's portion of the CPU block the local and
        # tiered connectors build (CLIN-1460) only for an all-sharded tree;
        # those connectors keep one copy of a replicated unit, dKV one per
        # shard.
        shards, shards_are_identical = _group_units_by_shard(kv_memory)

        # MAX's compute stream per device ordinal, so the same-host offload can
        # order each device's D2H after the forward pass that wrote its blocks
        # via a CUDA event in that device's own context. Events and streams are
        # per context, so multi-device TP needs a handle per device rather than
        # one shared handle. A device whose stream has no native handle (e.g. a
        # CPU stream) maps to 0, which routes that device's transfers over NIXL.
        compute_streams: dict[int, int] = {}
        for mem in kv_memory:
            for buffer in mem.buffers:
                compute_streams[buffer.device.id] = (
                    buffer.device.default_queue.native_stream_handle
                )

        # Bind ``tp_shard_id`` to device identity rather than to registration
        # luck. A remote peer fetches a block by the ``(tp_shard_id, group,
        # seq_hash)`` key, so its shard ids must line up with ours by device
        # rank. ``expected_devices`` is the replica's device order sourced from
        # the pipeline config, so comparing it against the shard order the
        # grouping derived catches a future change that reorders buffers
        # before it silently shifts every key.
        registered_order = [device_id for device_id, _ in shards]
        expected_order = [device.id for device in expected_devices]
        if registered_order != expected_order:
            raise ValueError(
                "dKV grouped KV buffers into shard device order "
                f"{registered_order}, which does not match the replica's "
                f"canonical device order {expected_order}. tp_shard_id is bound "
                "to that order, so a mismatch would mis-key blocks across peers."
            )

        # ``total_num_pages`` is the buffer's physical page count
        # (``buffer.shape[0]``), which already includes MAX's trailing "null"
        # page beyond the logical block count. The Rust client divides each
        # registered unit's length by this to derive that unit's per-page byte
        # stride, so it must be the physical count; valid-block offsets are
        # unaffected since the null page is last and is never transferred.
        total_num_pages = kv_memory[0].total_num_pages

        # Each unit crosses as a driver buffer handle rather than an address,
        # so the Rust client copies through views of the buffer. An extension
        # older than that takes (address, length) pairs, and would refuse the
        # handles with pyo3's bare TypeError after they exist, with nothing
        # left to release them.
        if not getattr(client_cls, "TAKES_DRIVER_BUFFER_HANDLES", False):
            raise RuntimeError(
                "The installed dkv_connector extension takes KV buffers as "
                "(address, length) pairs, but this MAX hands them over as "
                "driver buffer handles. Install the dkv_connector wheel "
                "built with this MAX, which has the same version as the max "
                "package."
            )

        # Every unit is checked before the first handle exists, because a
        # refusal partway through would strand the handles made before it.
        # TODO(pprovins): a refusal Python cannot see, such as a sub-byte view
        # that does not start on a byte, still strands them. Once such a
        # buffer can reach dKV, release the made handles on that path.
        for _, units in shards:
            for buffer in units:
                _check_handle_source(buffer)

        # The client owns the handles from here and releases them, also when
        # its construction fails.
        device_buffers = [
            (device_id, [buffer._driver_buffer_handle() for buffer in units])
            for device_id, units in shards
        ]

        try:
            return client_cls(
                local_block_store_endpoint,
                device_buffers,
                0,  # page_size (tokens): unused by the Rust client
                total_num_pages,
                len(shards),
                # the client's parameter is still named ``is_mla``, but
                # replication is not MLA-specific: M3's index-K cache
                # replicates.
                shards_are_identical,
                listen_port=listen_port,
                backend=backend,
                compute_streams=compute_streams,
                groups=list(groups),
                owner_group_id=owner_group_id,
                tenant_id=tenant_id,
                kv_config_hash=kv_config_hash,
                kv_shard_id=kv_shard_id,
                replica_id=replica_id,
                tenant_gpu_count=tenant_gpu_count,
                tenant_gpu_device_ids=list(tenant_gpu_device_ids),
                overlap_peer_lookups=overlap_peer_lookups,
                admission_timeout_s=admission_timeout_s,
                sequence_major_striping=sequence_major_striping,
                # passed only when set, so an extension that predates the
                # keyword still builds with the wait off
                **(
                    {"peer_attach_wait_ms": peer_attach_wait_ms}
                    if peer_attach_wait_ms
                    else {}
                ),
                **heartbeat_overrides,
            )
        except TypeError as exc:
            # The wait was asked for explicitly, so an extension without it
            # fails model load rather than serving with the wait silently off.
            if peer_attach_wait_ms and "peer_attach_wait_ms" in str(exc):
                raise RuntimeError(
                    f"{_PEER_ATTACH_WAIT_ENV_VAR} is set, but the installed "
                    "dkv_connector extension predates it. Install the "
                    "dkv_connector wheel built with this MAX, or unset "
                    f"{_PEER_ATTACH_WAIT_ENV_VAR}."
                ) from exc
            raise

    @property
    def name(self) -> str:
        """Reports the name ``dkv`` in logs and metrics."""
        return "dkv"

    def _derive_leaf_shape(self) -> None:
        """Caches what ``load`` and ``touch`` need from the leaf tree.

        Everything here depends only on ``_leaves``, ``_wire_ids`` and
        ``_page_size``, all fixed for the life of the connector, so deriving it
        per admission would put two comprehensions and a ``ceildiv`` on the
        scheduler's hot path for values that cannot change (SERVOPT-1526).

        Called from ``__init__`` once those three are bound. Tests that
        construct through ``__new__`` bind them by hand and call this, so the
        derived shape cannot drift from the real one.
        """
        # Reset here rather than only in __init__: this is the hook a test
        # that bypasses __init__ calls to finish construction, and `lookup`,
        # `load` and the metrics reads all assume these exist.
        self._leased_depths = {}
        self._loads_refused = 0
        self._full_leaf_ids = [
            leaf_id
            for leaf_id, group_id in self._leaves.items()
            if group_id.is_full()
        ]
        self._sliding_leaf_ids = [
            leaf_id
            for leaf_id, group_id in self._leaves.items()
            if group_id.is_sliding_window()
        ]
        # The pricing fallback asks one leaf and its mask is read as a
        # full-attention run, which only a full leaf answers.
        self._probe_leaf_id: str | None = (
            self._full_leaf_ids[0] if self._full_leaf_ids else None
        )
        # Each sliding leaf's own window, in blocks: a tree may mix widths
        # (DISTINF-792), and ``touch`` posts every sliding leaf its own-width
        # tail of the root-anchored chain. Empty only when there is no sliding
        # leaf at all.
        self._window_blocks = {
            leaf_id: self._leaves[leaf_id].blocks_in_window(self._page_size)
            for leaf_id in self._sliding_leaf_ids
        }
        # A sliding leaf always spans a whole block: ``KVCacheGroupId``
        # refuses ``window_size <= 1`` (SERVOPT-1627), and every window above
        # that leaves at least one block once the query token's own page comes
        # off. That is what the leased path needs -- a leaf spanning none
        # would take a lease and hand it straight back on every request
        # without ever posting a block, because
        # the sliding-window rule would return the whole candidate unread and
        # :func:`max._kv_core.blocks_held_of_hit` would then make its share 0.
        # Recency is a property of the leaf's attention group, so it is fixed
        # here rather than rebuilt inside the per-replica admission loop.
        self._group_recencies = [
            _group_recency(group_id) for group_id in self._leaves.values()
        ]
        # A single sliding leaf must still advertise, or the server sees no
        # recency, infers from wire id 1 (== GroupId::FullAttention) and gives a
        # pure-SWA model full-sequence LRU. A lone full leaf keeps the
        # pre-existing empty-groups wire shape.
        self._advertise_groups = len(self._leaves) > 1 or bool(
            self._sliding_leaf_ids
        )

    def _group_presence_layouts(self, replicated: Mapping[str, bool]) -> None:
        """Groups the leaves by the shard layout their clients key blocks with.

        A client mints one key per hash when its leaf is replicated across
        the TP shards and one per shard otherwise, and a ``presence`` call
        keys every group it covers with the calling client's layout. Every
        leaf of a replica spans the same TP shards, so replication alone
        tells the layouts apart.
        """
        layouts: dict[bool, list[str]] = {}
        for leaf_id in self._leaves:
            layouts.setdefault(replicated[leaf_id], []).append(leaf_id)
        self._presence_layouts = list(layouts.values())

    def _detect_client_entries(self) -> None:
        """Records which newer entries each client's extension carries.

        An extension without the handle carried lookup and presence entries
        is driven through the blocking calls instead, and one whose lookups
        predate ``chain_start`` or ``colocated_run`` is called without them.
        """
        self._async_lookup_replicas = [
            all(
                hasattr(client, entry)
                for client in clients.values()
                for entry in _ASYNC_LOOKUP_ENTRIES
            )
            for clients in self._clients
        ]
        self._presence_clients = [
            {
                leaf_id: all(
                    hasattr(client, entry) for entry in _PRESENCE_ENTRIES
                )
                for leaf_id, client in clients.items()
            }
            for clients in self._clients
        ]
        self._peer_count_replicas = [
            all(
                hasattr(client, "attached_peers") for client in clients.values()
            )
            for clients in self._clients
        ]
        self._chain_start_entries = [
            {
                leaf_id: frozenset(
                    entry
                    for entry in _CHAIN_START_ENTRIES
                    if _takes_keyword(client, entry, "chain_start")
                )
                for leaf_id, client in clients.items()
            }
            for clients in self._clients
        ]
        self._colocated_run_clients = [
            {
                leaf_id: _takes_keyword(
                    client, "start_prepare_load", "colocated_run"
                )
                for leaf_id, client in clients.items()
            }
            for clients in self._clients
        ]

    def _chain_start_kwargs(
        self,
        replica_idx: int,
        leaf_id: str,
        entry: str,
        chain_start: int | None,
    ) -> dict[str, int | None]:
        """Returns ``chain_start`` as a keyword if ``entry`` takes it."""
        if entry in self._chain_start_entries[replica_idx][leaf_id]:
            return {"chain_start": chain_start}
        return {}

    def _colocated_run_kwargs(
        self,
        replica_idx: int,
        leaf_id: str,
        colocated_runs: Mapping[str, int] | None,
    ) -> dict[str, int]:
        """Returns ``leaf_id``'s run as ``start_prepare_load``'s keyword.

        Empty when the leaf has no run or its client predates the keyword.
        """
        run = (colocated_runs or {}).get(leaf_id)
        if run is None or not self._colocated_run_clients[replica_idx][leaf_id]:
            return {}
        return {"colocated_run": run}

    def lookup(
        self,
        block_hashes: Sequence[bytes],
        replica_idx: int = 0,
        hint: bytes | None = None,
        chain_start: int | None = None,
    ) -> Mapping[str, Sequence[bool]]:
        """Reports which of ``block_hashes`` dkv holds, per leaf, under a lease.

        One leased read per leaf, because the lease has to live on the client
        that will post the transfer. That is what lets :meth:`load` re-read
        nothing, so a leaf falling short there is a fault rather than a race.

        The lease is ours, not the caller's: the protocol has no release. A
        lookup no load follows leaves one candidate's pins outstanding until
        the next lookup abandons them, or the client's ``plan_ttl`` (10 s)
        expires them. Bounded, and never a correctness problem.

        ``hint`` routes the read to the peer that may hold the blocks;
        :meth:`load` inherits it from the lease. See :meth:`_usable_hint`.
        ``chain_start`` goes with it to an extension that takes it, so the
        client can tell a hint that cannot serve this read from one that
        describes another chain.
        """
        # `prepare_load` may well supersede its own plan, but that is the Rust
        # client's business and not written down on this side of the FFI.
        self._abandon_leases(replica_idx)
        if not block_hashes:
            return {leaf_id: [] for leaf_id in self._leaves}
        dkv_hashes = [_to_dkv_u64(h) for h in block_hashes]
        leaf_ids = list(self._leaves)
        clients = self._clients[replica_idx]
        resident = {
            leaf_id: clients[leaf_id].prepare_load(
                group_id=self._wire_ids[leaf_id],
                block_hashes=dkv_hashes,
                hint=self._usable_hint(hint),
                **self._chain_start_kwargs(
                    replica_idx, leaf_id, "prepare_load", chain_start
                ),
            )
            for leaf_id in leaf_ids
        }
        # O(leaves), not O(blocks): the manager indexes these masks
        # positionally, so a mis-sized one has to fail here rather than as an
        # IndexError inside a serving request.
        short_mask = {
            leaf_id: len(mask)
            for leaf_id, mask in resident.items()
            if len(mask) != len(dkv_hashes)
        }
        if short_mask:
            self._abandon_leases(replica_idx)
            raise ValueError(
                f"dkv prepare_load answered {short_mask} blocks wide over "
                f"{len(dkv_hashes)} blocks"
            )
        # `load_prepared` addresses the lease by DEPTH, and the manager hands
        # `load` a suffix instead. See :meth:`_leased_end`.
        self._leased_depths[replica_idx] = {
            dkv_hash: depth for depth, dkv_hash in enumerate(dkv_hashes, 1)
        }
        return resident

    def probe(
        self,
        block_hashes: Sequence[bytes],
        replica_idxs: Sequence[int],
        hint: bytes | None = None,
    ) -> list[Mapping[str, Sequence[bool]]] | None:
        """Reports what each replica could load of ``block_hashes``, for pricing.

        One ``presence`` call per shard layout in the tree, for pricing a
        request before it is bound. A client keys every group it is asked
        about with its own layout, so each layout's leaves are asked on a
        client of that layout, which is one call for a uniform tree. Every
        replica of a tenant shares one store, so one healthy replica's
        clients answer for every replica that can load, and a replica with
        a degraded leaf client loads nothing from that store until it
        reconnects, so it answers all misses. When no replica can load,
        a hint can still be served by the peers it names, so the first
        replica whose clients have a peer attached is priced through its own
        client instead (see :meth:`_pricing_replicas`). Those answers share
        two masks mappings, one for every replica priced and one for every
        other, so a caller reads them and never changes them in place. Presence
        pins nothing, stages no disk block and bumps no read tally, all
        three of which a leased ``lookup`` does, so it leaves every
        request's outstanding lease alone.

        Without presence on any layout's client, its server or a hinted
        peer, prices with one client ``lookup`` on the first full-attention
        leaf, which pins and releases inline and stages disk blocks. It
        takes no hint, so pricing never dials a peer on the scheduler
        thread, and a degraded replica priced through its peers answers
        misses without that lookup. ``None`` only for a tree without a
        full-attention leaf.
        """
        misses: Mapping[str, Sequence[bool]] = {
            leaf_id: [False] * len(block_hashes) for leaf_id in self._leaves
        }
        usable_hint = self._usable_hint(hint)
        able = self._pricing_replicas(replica_idxs, usable_hint)
        if not block_hashes or not able:
            return [misses for _ in replica_idxs]

        clients = self._clients[able[0]]
        has_presence = self._presence_clients[able[0]]
        dkv_hashes = [_to_dkv_u64(h) for h in block_hashes]
        # Checked for every layout before any call, so a fallback wastes no RPC.
        if not all(
            has_presence[leaf_ids[0]]
            and clients[leaf_ids[0]].presence_supported()
            for leaf_ids in self._presence_layouts
        ):
            return self._probe_without_presence(
                dkv_hashes, replica_idxs, able, misses
            )

        answered: dict[str, Sequence[bool]] = {}
        for leaf_ids in self._presence_layouts:
            answer = clients[leaf_ids[0]].presence(
                group_ids=[self._wire_ids[leaf_id] for leaf_id in leaf_ids],
                block_hashes=dkv_hashes,
                hint=usable_hint,
            )
            if answer is None:
                return self._probe_without_presence(
                    dkv_hashes, replica_idxs, able, misses
                )
            if len(answer) != len(leaf_ids) or any(
                len(mask) != len(dkv_hashes) for mask in answer
            ):
                raise ValueError(
                    f"dkv presence answered {len(answer)} leaves "
                    f"{[len(mask) for mask in answer]} blocks wide for "
                    f"leaves {leaf_ids} over {len(dkv_hashes)} blocks"
                )
            answered.update(
                zip(leaf_ids, [list(mask) for mask in answer], strict=True)
            )

        resident: Mapping[str, Sequence[bool]] = {
            leaf_id: answered[leaf_id] for leaf_id in self._leaves
        }
        return [resident if r in able else misses for r in replica_idxs]

    def start_probe(
        self,
        block_hashes: Sequence[bytes],
        replica_idxs: Sequence[int],
        hint: bytes | None = None,
    ) -> KVProbe | None:
        """Starts :meth:`probe`'s presence calls and returns at once.

        Returns a handle that answers as :meth:`probe` does for the replicas
        it priced when it started, and ``None`` when some layout's client or
        server lacks presence, which leaves the manager on :meth:`probe`.
        """
        if not block_hashes:
            return CompletedProbe(
                [
                    {leaf_id: [] for leaf_id in self._leaves}
                    for _ in replica_idxs
                ]
            )
        usable_hint = self._usable_hint(hint)
        able = self._pricing_replicas(replica_idxs, usable_hint)
        if not able:
            return CompletedProbe(None)

        clients = self._clients[able[0]]
        has_presence = self._presence_clients[able[0]]
        if not all(
            has_presence[leaf_ids[0]]
            and clients[leaf_ids[0]].presence_supported()
            for leaf_ids in self._presence_layouts
        ):
            return None

        dkv_hashes = [_to_dkv_u64(h) for h in block_hashes]
        handles = [
            (
                leaf_ids,
                clients[leaf_ids[0]].start_presence(
                    group_ids=[self._wire_ids[leaf_id] for leaf_id in leaf_ids],
                    block_hashes=dkv_hashes,
                    hint=usable_hint,
                ),
            )
            for leaf_ids in self._presence_layouts
        ]
        return _DkvPendingProbe(
            list(self._leaves), handles, len(dkv_hashes), replica_idxs, able
        )

    def _probe_without_presence(
        self,
        dkv_hashes: Sequence[int],
        replica_idxs: Sequence[int],
        able: Sequence[int],
        misses: Mapping[str, Sequence[bool]],
    ) -> list[Mapping[str, Sequence[bool]]] | None:
        """Prices :meth:`probe` where presence cannot answer.

        A degraded replica is priced only through the peers its hint names,
        and the client lookup takes no hint, so its client would answer that
        lookup all misses behind the connector lock. Every replica then
        answers misses and no client is asked.
        """
        if not self._can_load(able[0]):
            return [misses for _ in replica_idxs]
        return self._probe_one_leaf(dkv_hashes, replica_idxs, able)

    def _probe_one_leaf(
        self,
        dkv_hashes: Sequence[int],
        replica_idxs: Sequence[int],
        able: Sequence[int],
    ) -> list[Mapping[str, Sequence[bool]]] | None:
        """Prices :meth:`probe` with one client ``lookup`` without presence.

        Asks the first full-attention leaf on the first replica that can
        load, and answers for that leaf alone, which the manager reconciles
        as the one leaf the answer covers. A replica that cannot load
        answers all misses. ``None`` for a tree without a full-attention
        leaf.
        """
        probe_leaf_id = self._probe_leaf_id
        if probe_leaf_id is None:
            return None

        (mask,) = self._clients[able[0]][probe_leaf_id].lookup(
            group_ids=[self._wire_ids[probe_leaf_id]],
            block_hashes=dkv_hashes,
        )
        if len(mask) != len(dkv_hashes):
            raise ValueError(
                f"dkv lookup answered {len(mask)} blocks wide over "
                f"{len(dkv_hashes)} blocks"
            )

        resident: Mapping[str, Sequence[bool]] = {probe_leaf_id: list(mask)}
        misses: Mapping[str, Sequence[bool]] = {
            probe_leaf_id: [False] * len(dkv_hashes)
        }
        return [resident if r in able else misses for r in replica_idxs]

    def _can_load(self, replica_idx: int) -> bool:
        """Whether every leaf client of ``replica_idx`` is serving."""
        return all(
            client.is_healthy()
            for client in self._clients[replica_idx].values()
        )

    def _pricing_replicas(
        self, replica_idxs: Sequence[int], hint: bytes | None
    ) -> list[int]:
        """Returns the replicas one presence answer prices.

        Every replica that can load, or, when none can, the first whose
        clients have a peer attached that ``hint`` could name. A degraded
        client still serves those peers and misses what it leaves to the
        co-located dKV, so its presence answer is what its own lease would
        find. Which peers a client has attached, and which it remembers as
        failed, is its own, so that answer prices its replica alone. A
        degraded replica without a hint or an attached peer would answer all
        misses, so it is not asked and its connector lock is not taken.

        TODO(CLIN-1918): pricing a degraded replica takes its connector lock
        on the scheduler thread, so it waits out the teardown RPCs a
        reconnect issues under that lock. They are quick on a real restart,
        but a dKV that answers probes and stalls block operations stalls
        pricing with them.
        """
        able = [r for r in replica_idxs if self._can_load(r)]
        if able or hint is None:
            return able
        return next(([r] for r in replica_idxs if self._reaches_peers(r)), [])

    def _reaches_peers(self, replica_idx: int) -> bool:
        """Whether a leaf client of ``replica_idx`` has a peer attached."""
        return self._peer_count_replicas[replica_idx] and any(
            client.attached_peers() > 0
            for client in self._clients[replica_idx].values()
        )

    def _abandon_leases(self, replica_idx: int) -> None:
        """Hands back whatever leases this replica is still holding.

        Runs at the top of every :meth:`lookup` and on every raising path out
        of :meth:`lookup` and :meth:`load`. ``abandon_prepared`` is a no-op on
        a client holding nothing, so this runs blindly over the tree; guarded
        per leaf so one failure strands nothing after it.
        """
        self._leased_depths.pop(replica_idx, None)
        for leaf_id, client in self._clients[replica_idx].items():
            try:
                client.abandon_prepared()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException:
                # A pyo3 PanicException is not an Exception, and this runs on
                # unwind paths whose callers must finish their own cleanup.
                _logger.exception(
                    "dkv abandon_prepared failed for leaf %s; its pins wait "
                    "on the lease TTL",
                    leaf_id,
                )

    def _usable_hint(self, hint: bytes | None) -> bytes | None:
        """The hint to put on the wire, which a hybrid tree cannot carry.

        A v2 hint is group-major and names the producer's ids, so a peer
        predating per-leaf ids has no id for a sliding leaf. On a hybrid tree
        a hinted full leaf would read remotely while the sliding leaf reads
        locally and misses, throwing the result away. Until a hint can name
        per-leaf ids (SERVOPT-1617), a hybrid tree stays local on every leaf.
        """
        return None if self._sliding_leaf_ids else hint

    def routes_hint(self, hint: bytes) -> bool:
        """Returns whether ``hint`` reaches the wire, per :meth:`_usable_hint`."""
        return self._usable_hint(hint) is not None

    @staticmethod
    def _leased_end(
        depths: Mapping[int, int],
        block_hashes: Mapping[str, Sequence[bytes]],
    ) -> int:
        """How deep into the leased candidate the rows reach.

        ``load_prepared`` takes the depth, not the hashes: it moves
        ``num_blocks`` ending at ``end`` out of the plan its own
        ``prepare_load`` built. The manager hands out a suffix per leaf
        instead, so the depth comes back off the last hash of a row, which is
        the block sitting at it.

        Every non-empty row ends at the same depth, because the groups splice
        them onto rows that stay in lockstep. Disagreement is a manager bug
        worth failing on rather than loading through: the leaves would come
        back holding KV from different prefixes, which no later check catches.
        """
        ends = {
            leaf_id: depths[_to_dkv_u64(hashes[-1])]
            for leaf_id, hashes in block_hashes.items()
            if hashes
        }
        if len(set(ends.values())) > 1:
            raise ValueError(
                f"DKVConnector.load rows end at different depths: {ends}. "
                "Every leaf's row has to end where the joint hit does."
            )
        return next(iter(ends.values()), 0)

    def load(
        self,
        block_ids: Mapping[str, Sequence[int]],
        block_hashes: Mapping[str, Sequence[bytes]],
        replica_idx: int = 0,
        hint: bytes | None = None,
    ) -> KVTransfer:
        """Moves each leaf's share out of the lease its :meth:`lookup` took.

        One ``load_prepared`` per leaf, reading out of the locations that
        leaf's own lookup already found. Which hashes each leaf gets -- the
        whole prefix for a full leaf, the window for a windowed one -- the
        cache manager settled from the lookup's masks; this only has to find
        where they sit in the leased candidate.

        ``hint`` is ignored: it rode in on the lease, and honouring a different
        one here would mean re-reading, which is what the lease exists to
        avoid. The manager passes the same one either way.

        Consumes the lease however this exits, raising included.

        Returns:
            A :class:`_DkvBatchTransfer` over the posted READs. It polls
            complete once every leaf's H2D has landed, so the manager pins the
            destination blocks and the scheduler holds the request out of the
            batch until then, rather than ordering the copies on a pre-forward
            barrier that stalls batch construction.

        Raises:
            ValueError: If the rows do not match the leaf tree one block per
                hash, if no lookup leased this replica, or if the rows
                disagree about where they end.
            KVLoadRefused: If a leaf delivered less than its own lease
                promised.
            KVLoadFailed: If posting a leaf's copy failed, or a copy that a
                short delivery drained did. Every leaf that posted has been
                drained by then, and it is a :class:`KVLoadAbandoned` when the
                drain gave up on a copy that was still running.
        """
        clients = self._clients[replica_idx]
        depths = self._leased_depths.pop(replica_idx, None)

        def post(
            leaf_id: str, bids: list[int], end: int, share: int
        ) -> tuple[int, _DkvLoadTransfer]:
            return clients[leaf_id].load_prepared(
                group_id=self._wire_ids[leaf_id],
                block_ids=bids,
                end=end,
                num_blocks=share,
            )

        return self._load_leased(
            block_ids,
            block_hashes,
            depths,
            post=post,
            abandon_leaf=lambda leaf_id: clients[leaf_id].abandon_prepared(),
            abandon_all=lambda: self._abandon_leases(replica_idx),
        )

    def start_lookup(
        self,
        block_hashes: Sequence[bytes],
        replica_idx: int = 0,
        hint: bytes | None = None,
        chain_start: int | None = None,
        colocated_runs: Mapping[str, int] | None = None,
    ) -> KVLookup:
        """Starts one leased read per leaf and returns before any answers.

        The reads run concurrently because each leaf has its own client, and
        the handle rather than a client slot carries their leases, so one
        request's lookup never cancels another's. :meth:`load_lookup` reads
        out of the handle and :meth:`abandon_lookup` hands it back, and a
        handle the manager drops does the same on its own. ``hint`` and
        ``chain_start`` go to the reads as in :meth:`lookup`. Each leaf's
        ``colocated_runs`` entry goes to its read, which starts an overlapped
        peer read past it.

        An extension without the async entries answers through the blocking
        :meth:`lookup` here instead. That lease lives in the prepared slot,
        so a later lookup on the replica supersedes it and the request it
        belonged to is then served as a miss.

        A leaf whose read fails to start hands back the reads already
        started and answers a miss, the way a lookup that fails while it is
        polled does.
        """
        if not block_hashes:
            return CompletedLookup({leaf_id: [] for leaf_id in self._leaves})
        if not self._async_lookup_replicas[replica_idx]:
            masks = self.lookup(
                block_hashes,
                replica_idx=replica_idx,
                hint=hint,
                chain_start=chain_start,
            )
            return _DkvSyncLookup(
                masks, replica_idx, self._leased_depths.get(replica_idx)
            )
        dkv_hashes = [_to_dkv_u64(h) for h in block_hashes]
        clients = self._clients[replica_idx]
        usable_hint = self._usable_hint(hint)
        handles: dict[str, _DkvLookup] = {}
        try:
            for leaf_id in self._leaves:
                handles[leaf_id] = clients[leaf_id].start_prepare_load(
                    group_id=self._wire_ids[leaf_id],
                    block_hashes=dkv_hashes,
                    hint=usable_hint,
                    **self._chain_start_kwargs(
                        replica_idx, leaf_id, "start_prepare_load", chain_start
                    ),
                    **self._colocated_run_kwargs(
                        replica_idx, leaf_id, colocated_runs
                    ),
                )
        except Exception:
            _logger.exception(
                "dkv start_prepare_load failed on replica %d, so its "
                "request is served as a cache miss",
                replica_idx,
            )
            self.abandon_lookup(
                _DkvPendingLookup(replica_idx, handles, dkv_hashes)
            )
            return CompletedLookup(
                {
                    leaf_id: [False] * len(block_hashes)
                    for leaf_id in self._leaves
                }
            )

        return _DkvPendingLookup(replica_idx, handles, dkv_hashes)

    def defers_lookup(self, replica_idx: int = 0) -> bool:
        """Returns whether ``replica_idx``'s extension has the async entries.

        Without them :meth:`start_lookup` answers through the blocking
        :meth:`lookup` before it returns.
        """
        return self._async_lookup_replicas[replica_idx]

    def load_lookup(
        self,
        lookup: KVLookup,
        block_ids: Mapping[str, Sequence[int]],
        block_hashes: Mapping[str, Sequence[bytes]],
        replica_idx: int = 0,
        hint: bytes | None = None,
    ) -> KVTransfer:
        """Moves each leaf's share out of the lease ``lookup`` holds.

        As :meth:`load`, except that the lease comes from the handle its
        :meth:`start_lookup` returned rather than from the client's prepared
        slot. ``hint`` is ignored for the same reason. Consumes the handle
        however this exits, raising included. Any other handle, which is
        what an extension without the async entries answers with, goes to
        :meth:`load` and its prepared slot lease.

        Raises:
            ValueError: As :meth:`load`, or if ``lookup`` is a handle this
                connector leased on another replica.
            KVLoadRefused: As :meth:`load`, or if a later lookup on the
                replica superseded the prepared slot lease ``lookup`` took.
            KVLoadFailed: As :meth:`load`.
        """
        if not isinstance(lookup, _DkvPendingLookup):
            if (
                isinstance(lookup, _DkvSyncLookup)
                and self._leased_depths.get(replica_idx) is not lookup.depths
            ):
                self._loads_refused += 1
                raise KVLoadRefused(
                    "dkv lookup lease was superseded by a later lookup on "
                    f"replica {replica_idx} before it was loaded"
                )
            return self.load(
                block_ids, block_hashes, replica_idx=replica_idx, hint=hint
            )
        if lookup.replica_idx != replica_idx:
            self.abandon_lookup(lookup)
            raise ValueError(
                f"DKVConnector.load_lookup on replica {replica_idx} with a "
                f"lookup replica {lookup.replica_idx} took"
            )
        clients = self._clients[replica_idx]
        handles = lookup.handles

        def post(
            leaf_id: str, bids: list[int], end: int, share: int
        ) -> tuple[int, _DkvLoadTransfer]:
            return clients[leaf_id].load_lookup(
                lookup=handles[leaf_id],
                group_id=self._wire_ids[leaf_id],
                block_ids=bids,
                end=end,
                num_blocks=share,
            )

        return self._load_leased(
            block_ids,
            block_hashes,
            lookup.depths,
            post=post,
            abandon_leaf=lambda leaf_id: clients[leaf_id].abandon_lookup(
                lookup=handles[leaf_id]
            ),
            abandon_all=lambda: self.abandon_lookup(lookup),
        )

    def abandon_lookup(self, lookup: KVLookup) -> None:
        """Hands back every leaf's lease in ``lookup`` without waiting.

        A no-op on an empty lookup and on a handle already loaded from.
        Guarded per leaf so one failure strands nothing after it. A lookup
        answered in place hands back the prepared slot lease only while it
        is still that lookup's, so it never cancels a later request's.
        """
        if isinstance(lookup, _DkvSyncLookup):
            replica_idx = lookup.replica_idx
            if self._leased_depths.get(replica_idx) is lookup.depths:
                self._abandon_leases(replica_idx)
            return
        if not isinstance(lookup, _DkvPendingLookup):
            return
        clients = self._clients[lookup.replica_idx]
        for leaf_id, handle in lookup.handles.items():
            try:
                clients[leaf_id].abandon_lookup(lookup=handle)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException:
                # A pyo3 PanicException is not an Exception, and the block
                # manager hands lookups back from release after freeing pages.
                _logger.exception(
                    "dkv abandon_lookup failed for leaf %s, so its pins wait "
                    "on the lease TTL",
                    leaf_id,
                )

    def _load_leased(
        self,
        block_ids: Mapping[str, Sequence[int]],
        block_hashes: Mapping[str, Sequence[bytes]],
        depths: Mapping[int, int] | None,
        *,
        post: Callable[
            [str, list[int], int, int], tuple[int, _DkvLoadTransfer]
        ],
        abandon_leaf: Callable[[str], None],
        abandon_all: Callable[[], None],
    ) -> KVTransfer:
        """Posts each leaf's share of a lease and unwinds the same way for both.

        ``post`` moves one leaf's share out of whichever lease the caller
        holds, ``abandon_leaf`` hands one leaf's lease back and
        ``abandon_all`` every leaf's, so :meth:`load` and :meth:`load_lookup`
        differ only in where the lease lives.
        """
        leaf_ids = list(self._leaves)
        # Transfers of the leaves whose post went through, in call order.
        # Filled as it goes, because an H2D landing in a staging row the caller
        # is about to free has to be waited on however this returns.
        posted_transfers: list[KVTransfer] = []
        writeback_blocks: dict[str, Sequence[int]] = {}
        try:
            wanted = {
                leaf_id: len(hashes) for leaf_id, hashes in block_hashes.items()
            }
            if set(wanted) != set(self._leaves) or any(
                len(block_ids[leaf_id]) != n
                for leaf_id, n in wanted.items()
                if leaf_id in block_ids
            ):
                raise ValueError(
                    "DKVConnector.load needs one destination block per hash "
                    f"on every leaf of {sorted(self._leaves)}; got blocks "
                    f"{ {k: len(v) for k, v in block_ids.items()} } and "
                    f"hashes {wanted}"
                )
            if depths is None:
                raise ValueError(
                    "DKVConnector.load ran without a lease, and every load "
                    "reads out of the plan its own lookup built."
                )
            end = self._leased_end(depths, block_hashes)

            posted = {}
            for leaf_id in leaf_ids:
                share = wanted[leaf_id]
                if not share:
                    # Unreachable: `_derive_leaf_shape` asserts every sliding
                    # leaf spans a whole block, so a share of a non-zero hit
                    # cannot be 0. Kept because the alternative is posting
                    # `num_blocks=0` against a live lease.
                    abandon_leaf(leaf_id)
                    posted[leaf_id] = 0
                    continue
                posted[leaf_id], transfer = post(
                    leaf_id, list(block_ids[leaf_id]), end, share
                )
                # A zero post is exact: that leaf released its plan before
                # anything went in flight, so its transfer holds nothing and
                # collecting it would only cost a poll per scheduler iteration.
                if posted[leaf_id]:
                    posted_transfers.append(transfer)
                    if self._offload_peer_loads and (
                        filled := transfer.peer_block_ids
                    ):
                        writeback_blocks[leaf_id] = filled
            if posted != wanted:
                short_leaves = [
                    leaf_id
                    for leaf_id in leaf_ids
                    if posted[leaf_id] != wanted[leaf_id]
                ]
                # Not an eviction race: the lease held across both halves.
                # What is left is a fault -- degraded mid-request, an expired
                # lease, or a hinted peer leaving the table. Drain the
                # leaves that posted, and only those: each transfer covers one
                # request's own reads, so this waits on nothing else. They
                # come off the list first so the unwind does not drain them
                # again, since a failed transfer re-raises on every drain.
                drained, posted_transfers = posted_transfers, []
                _drain(drained)
                self._loads_refused += 1
                raise KVLoadRefused(
                    "dkv load_prepared fell short of its own lease: leaves "
                    f"{short_leaves} delivered "
                    f"{[posted[leaf_id] for leaf_id in short_leaves]} of "
                    f"{[wanted[leaf_id] for leaf_id in short_leaves]}. The "
                    "connector degraded, the lease expired mid-request, or a "
                    "hinted peer left the table."
                )
            return _DkvBatchTransfer(
                posted_transfers, writeback_blocks_per_leaf=writeback_blocks
            )
        except BaseException as err:
            # Every leaf leased before anything was decided, so any raise
            # above has to hand those pins back rather than wait for the TTL.
            abandon_all()
            # A leaf that posted has reads landing into rows the caller frees
            # as soon as this raises. Swallowing: the original exception is
            # the one worth propagating, except that a drain which gave up on
            # a copy still running makes the load abandoned, so the caller
            # keeps the rows that copy may write.
            left_running = False
            try:
                _drain(posted_transfers)
            except BaseException as drain_err:
                left_running = _left_copy_in_flight(drain_err)
                _logger.exception(
                    "dkv transfer drain failed while unwinding a load; its "
                    "reads may still be landing"
                )
            failure = _as_load_failure(err)
            if left_running and isinstance(
                failure, (KVLoadFailed, KVLoadRefused)
            ):
                raise KVLoadAbandoned(str(err)) from err
            if failure is err:
                raise
            raise failure from err

    def offload(
        self,
        block_ids: Mapping[str, Sequence[int]],
        block_hashes: Mapping[str, Sequence[bytes]],
        replica_idx: int = 0,
        *,
        placement_key: int,
    ) -> KVConnectorTransfer:
        """Offloads ``replica_idx``'s device blocks to the dkv service by hash.

        Each hash follows the same 8-or-32 byte contract as :meth:`load`
        (truncated to its first 8 bytes at the dkv boundary; see
        :func:`_to_dkv_u64`).

        The dKV store dedups by composite key ``(tp_shard_id, group,
        seq_hash)`` and does not chain blocks under a parent, so the Rust
        client builds the keys (and the NUMA striping plan) from the hashes
        alone.

        Routes to the processing replica's per-leaf clients, one call per leaf.
        Every block of the call is one request's, so each takes
        ``placement_key``.

        Returns:
            A :class:`_DkvBatchTransfer` over the posted WRITEs, reporting
            ``block_ids`` as the device sources it pins. dKV marks a block
            readable only when its write settles, so the manager holds the
            source out of the eviction path until this reads complete rather
            than letting a D2H drain into a page that has been reused.
        """
        if set(block_ids) != set(self._leaves) or set(block_hashes) != set(
            self._leaves
        ):
            raise ValueError(
                "DKVConnector.offload block IDs and hashes must match its leaf "
                f"mapping. Expected {self._leaves}, got {block_ids} and "
                f"{block_hashes}"
            )
        # Ids and hashes pair positionally within a leaf, so a leaf given a
        # different number of each would write blocks under the wrong keys.
        ragged = {
            leaf_id: (len(ids), len(block_hashes[leaf_id]))
            for leaf_id, ids in block_ids.items()
            if len(ids) != len(block_hashes[leaf_id])
        }
        if ragged:
            raise ValueError(
                "DKVConnector.offload needs one block per hash on every leaf; "
                f"got (blocks, hashes) of {ragged}"
            )
        clients = self._clients[replica_idx]
        # Offload every block in the run for every leaf, sliding ones included.
        # The caller hands us one newly committed run (BlockManager slices
        # ``req_hashes[first:last]``), NOT the sequence from its root, so a
        # run-local ``[-blocks_in_window:]`` tail is not the sequence's window:
        # it drops blocks a later request with a shorter shared prefix needs,
        # and that request then misses its window and discards the full leaf's
        # hit with it. Capacity is the server's job -- GROUP_RECENCY_SLIDING_WINDOW
        # is what makes dKV evict slid-out blocks first.
        posted = [
            clients[leaf_id].offload(
                group_id=self._wire_ids[leaf_id],
                block_ids=list(block_ids[leaf_id]),
                block_hashes=[_to_dkv_u64(h) for h in block_hashes[leaf_id]],
                placement_keys=[placement_key] * len(block_hashes[leaf_id]),
            )
            for leaf_id in self._leaves
        ]
        return _DkvBatchTransfer(posted, block_ids)

    def touch(
        self,
        block_hashes: Sequence[bytes],
        replica_idx: int = 0,
    ) -> None:
        """Refreshes ``replica_idx``'s dkv recency for blocks it served.

        A block served from MAX's on-device (G0) prefix cache issues no other
        dkv traffic, so its dkv LRU recency can freeze and dkv can evict it
        while it is still hot on device. This forwards the served blocks'
        hashes to the Rust client's ``touch``, which the server treats as an
        access that bumps recency.

        Touch contract: the CALLER passes the full root-anchored sequence, and
        this narrows it per leaf before it goes on the wire.
        ``RegionLru::touch`` forward-touches exactly the keys it is handed and
        states that obligation (``region_lru.rs``, ``GroupKind::Sliding``), so:

        * a full-attention leaf takes the whole sequence, which the server
          walks in REVERSE so the shared prefix ends most-recently-used, and
        * a sliding leaf takes only its active window, which the server walks
          FORWARD so the window ends most-recently-used and slid-out blocks
          age toward eviction.

        Handing a sliding leaf the whole chain would bump every slid-out block
        back to MRU on each admission and erase the pressure
        ``GROUP_RECENCY_SLIDING_WINDOW`` exists to create -- roughly 780 blocks
        touched to protect 8 for gemma-4 at 100k tokens with a 1k window. The
        offload path leaves capacity to the server precisely because that
        pressure exists, so the two have to agree.

        Each ``block_hashes`` element follows the same 8-or-32 byte contract as
        :meth:`load` (truncated to its first 8 bytes at the dkv boundary; see
        :func:`_to_dkv_u64`). Best-effort and fire-and-forget: the Rust client
        queues the touch RPC behind the settles queued before it and returns
        immediately, so this never blocks the caller and a missed touch costs
        at most a later refetch, never correctness. A no-op when
        ``MODULAR_DKV_DISABLE_G0_TOUCH`` is set (the kill-switch, read once at
        construction).

        Not chunked. ``shard_keys`` mints one key per TP shard, so a long
        sequence on a full leaf is a large request (TP=8 over 780 blocks is
        ~6k keys). Touches run in the order they are sent, so chunks would
        land in order, but splitting here costs a Python call and a queued
        RPC per chunk; chunking belongs in ``Toucher::send``, which queues the
        whole walk (SERVOPT-1615). Windowing the sliding leaves removes the
        pathological case (a 1k window is 8 blocks however long the sequence
        is).

        Routes to the processing replica's per-leaf clients, one call per leaf.
        """
        if self._g0_touch_disabled:
            return
        # Honor the KVConnector.touch contract ("never raises into the caller").
        # This runs on the scheduler thread BEFORE the Rust client queues the
        # touch, so a bad hash length (_to_dkv_u64 -> ValueError) or an
        # out-of-range replica_idx (IndexError) would otherwise propagate here.
        # A missed recency touch is never a correctness issue, so swallow and
        # log at debug (matches offload's swallow posture; design section 4).
        try:
            dkv_hashes = [_to_dkv_u64(h) for h in block_hashes]
            clients = self._clients[replica_idx]
            # The whole root-anchored chain: the reverse walk over all of it is
            # what protects a shared prefix, so this one cannot be truncated.
            for leaf_id in self._full_leaf_ids:
                clients[leaf_id].touch(
                    group_id=self._wire_ids[leaf_id],
                    block_hashes=dkv_hashes,
                )
            # The active window only, per the contract above. The window is the
            # sequence TAIL, and dkv_hashes is root-anchored, so each leaf's
            # last ``_window_blocks[leaf_id]`` entries are its window. Never 0
            # for a sliding leaf (see ``_derive_leaf_shape``), but guarded
            # because ``[-0:]`` is the whole list.
            for leaf_id in self._sliding_leaf_ids:
                blocks = self._window_blocks[leaf_id]
                window = dkv_hashes[-blocks:] if blocks else []
                clients[leaf_id].touch(
                    group_id=self._wire_ids[leaf_id],
                    block_hashes=window,
                )
        except Exception as exc:
            _logger.debug("dKV touch skipped: %s", exc)

    def poll_transfers(self) -> None:
        """Drains what each leaf's settled transfers left behind.

        One call per leaf client, because each owns its own connector: a
        transfer dropped before it settled defers its reader-pin release onto
        that client's orphan queue, which nothing else in a MAX worker drains,
        and a settled one records its throughput sample off to the side for a
        live caller to land.
        """
        for clients in self._clients:
            for client in clients.values():
                client.poll_transfers()

    def shutdown(self) -> None:
        """Does nothing: the Rust client frees its NIXL agent when dropped.

        Dropping the object also releases the heartbeat poller and RPC
        connection. Per-batch transfer throughput reaches the scheduler
        through :attr:`metrics`, so no background logger runs here.
        """

    def reset_prefix_cache(self) -> None:
        """Does nothing: dKV manages block lifetime on the server."""

    @property
    def metrics(self) -> KVCacheMetrics:
        """Reports transfer counters without resetting them."""
        return self._aggregate_metrics(lambda client: client.metrics())

    def take_metrics(self) -> KVCacheMetrics:
        """Reports transfer counters and resets the refusal counter."""
        metrics = self._aggregate_metrics(lambda client: client.take_metrics())
        self._loads_refused = 0
        return metrics

    def _aggregate_metrics(
        self, snapshot: Callable[[_DkvClient], Mapping[str, Any]]
    ) -> KVCacheMetrics:
        total = KVCacheMetrics(connector_loads_refused=self._loads_refused)
        for clients in self._clients:
            leaf_clients = list(clients.values())
            # One snapshot per client. It crosses into Rust and the scheduler
            # calls this every batch, so reading twice would double the FFI cost
            # and could straddle a reconnect, pairing a connected flag with
            # transfer counts from a different moment.
            snapshots = [snapshot(client) for client in leaf_clients]
            # dkv_total_clients counts DP REPLICAS, not leaf clients. It
            # predates the per-leaf split and the scheduler reports it as "how
            # many replicas are up"; counting leaves instead would multiply
            # every deployment's reading by its leaf count and silently move
            # anything alerting on the ratio. A replica is up only when every
            # leaf it owns is up, because one dead leaf cannot serve a block.
            replica_connected = all(m["connected"] for m in snapshots)
            # dkv_reconnect_attempts is per REPLICA for the same reason
            # dkv_total_clients is: summing it over leaves would multiply every
            # deployment's reading by its leaf count and move anything alerting
            # on the current shape. A replica's leaves share one server and one
            # network path, so they lose and recover it together; the max is
            # "how many times this replica had to reconnect".
            total = total + KVCacheMetrics(
                dkv_connected_clients=1 if replica_connected else 0,
                dkv_total_clients=1,
                dkv_reconnect_attempts=max(
                    m["reconnect_attempts"] for m in snapshots
                ),
            )
            for m in snapshots:
                # Transfer volume is a per-client sum: every leaf moves its own
                # bytes.
                total = total + KVCacheMetrics(
                    nixl_read_blocks=m["read_blocks"],
                    nixl_write_blocks=m["write_blocks"],
                    nixl_read_bytes=m["read_bytes"],
                    nixl_write_bytes=m["write_bytes"],
                    nixl_read_latency_total_ms=m[
                        "read_transfer_latency_total_ms"
                    ],
                    nixl_read_latency_count=m["read_transfer_latency_count"],
                    nixl_read_latency_max_ms=m["read_transfer_latency_max_ms"],
                    # The lookup RPCs, which the transfer pairs above exclude by
                    # construction: they bracket the copies, these bracket the
                    # round trip that finds and pins the blocks. Unfed until
                    # CLIN-1844, which is why the scheduler log used to print
                    # "acquire 0.0ms, pin 0.0ms" on every line.
                    rpc_read_latency_total_ms=m["rpc_read_latency_total_ms"],
                    rpc_read_latency_count=m["rpc_read_latency_count"],
                    rpc_acquire_latency_total_ms=m[
                        "rpc_acquire_latency_total_ms"
                    ],
                    rpc_acquire_latency_count=m["rpc_acquire_latency_count"],
                    nixl_write_latency_total_ms=m[
                        "write_transfer_latency_total_ms"
                    ],
                    nixl_write_latency_count=m["write_transfer_latency_count"],
                    # Cross-node pull. Ordinary per-window deltas that
                    # take_metrics clears, unlike the health keys above, so
                    # they fold in the same way as the transfer keys: per leaf
                    # client, because each leaf pulls its own bytes from its
                    # own peers. The dict also carries attached_peers, a level
                    # neither engine exports yet.
                    dkv_peer_attaches=m["peer_attaches"],
                    dkv_peer_attach_failures=m["peer_attach_failures"],
                    dkv_peers_dropped=m["peers_dropped"],
                    dkv_peer_loads=m["peer_loads"],
                    dkv_peer_load_failures=m["peer_load_failures"],
                    dkv_peer_transfer_failures=m["peer_transfer_failures"],
                    dkv_peer_metadata_refreshes=m["peer_metadata_refreshes"],
                    dkv_peer_metadata_refresh_failures=m[
                        "peer_metadata_refresh_failures"
                    ],
                    dkv_hints_rejected=m["hints_rejected"],
                    dkv_hints_rejected_by_reason=dict(
                        m["hints_rejected_by_reason"]
                    ),
                    # An extension predating these reports none, which folds
                    # as no unused hint rather than as a missing key.
                    dkv_hints_unused=m.get("hints_unused", 0),
                    dkv_hints_unused_by_reason=dict(
                        m.get("hints_unused_by_reason", {})
                    ),
                    dkv_hints_received=m.get("hints_received", 0),
                    dkv_hint_blocks_forgone_by_reason=dict(
                        m.get("hint_blocks_forgone_by_reason", {})
                    ),
                    # A per-window delta like its neighbours. An extension
                    # predating it reports none, which folds as nothing
                    # dropped rather than as a missing key.
                    dkv_touches_deduplicated=m.get("touches_deduplicated", 0),
                    # Fail-opens, per-window deltas the same way: answered
                    # as misses, so a hit rate alone cannot tell them from a
                    # cold cache.
                    dkv_prepare_load_degraded=m["prepare_load_degraded"],
                    dkv_load_with_plan_degraded=m["load_with_plan_degraded"],
                    dkv_load_with_plan_expired=m["load_with_plan_expired"],
                    # leases of lookups held past their deadline that the
                    # per step poll released, which an extension predating
                    # them reports as none
                    dkv_expired_leases_released=m.get(
                        "expired_leases_released", 0
                    ),
                    dkv_expired_lease_keys_released=m.get(
                        "expired_lease_keys_released", 0
                    ),
                    # What the peers covered of those fail-opens. An
                    # extension predating it reports none, read as no round.
                    dkv_peer_rounds_while_degraded=m.get(
                        "peer_rounds_while_degraded", 0
                    ),
                    # The overlapped hinted lookup (CLIN-2163), per-window
                    # deltas like the peer counters. An extension predating
                    # them reports none, read as no hinted lookup.
                    dkv_own_runs_short_of_hint=m.get(
                        "own_runs_short_of_hint", 0
                    ),
                    dkv_own_run_blocks_short_of_hint=m.get(
                        "own_run_blocks_short_of_hint", 0
                    ),
                    dkv_peer_blocks_short_of_hint=m.get(
                        "peer_blocks_short_of_hint", 0
                    ),
                    dkv_hint_blocks_unserved=m.get("hint_blocks_unserved", 0),
                    dkv_split_loads=m.get("split_loads", 0),
                    dkv_overlapped_peer_lookups=m.get(
                        "overlapped_peer_lookups", 0
                    ),
                    dkv_overlap_reads_moved_by_probe=m.get(
                        "overlap_reads_moved_by_probe", 0
                    ),
                    dkv_overlap_blocks_moved_by_probe=m.get(
                        "overlap_blocks_moved_by_probe", 0
                    ),
                    dkv_own_runs_short_of_probe=m.get(
                        "own_runs_short_of_probe", 0
                    ),
                    dkv_own_run_blocks_short_of_probe=m.get(
                        "own_run_blocks_short_of_probe", 0
                    ),
                    dkv_hinted_lookups=m.get("hinted_lookups", 0),
                    dkv_hinted_lookup_ms_total=m.get(
                        "hinted_lookup_ms_total", 0.0
                    ),
                    # The peer attach wait (MODULAR_DKV_PEER_ATTACH_WAIT_MS).
                    # An extension predating it reports none, read as no wait.
                    dkv_hinted_attach_waits=m.get("hinted_attach_waits", 0),
                    dkv_hinted_attach_wait_ms_total=m.get(
                        "hinted_attach_wait_ms_total", 0.0
                    ),
                    dkv_hinted_attach_wait_timeouts=m.get(
                        "hinted_attach_wait_timeouts", 0
                    ),
                    # The orphan queue, folded per leaf client like the settle
                    # worker below: per-window outcome counts and a depth
                    # level. An extension predating them reports none.
                    dkv_orphan_cleanups_reissued=m.get(
                        "orphan_cleanups_reissued", 0
                    ),
                    dkv_orphan_cleanups_abandoned=m.get(
                        "orphan_cleanups_abandoned", 0
                    ),
                    dkv_orphan_cleanups_dropped=m.get(
                        "orphan_cleanups_dropped", 0
                    ),
                    dkv_orphan_cleanups_refused=m.get(
                        "orphan_cleanups_refused", 0
                    ),
                    dkv_orphan_cleanups_expired=m.get(
                        "orphan_cleanups_expired", 0
                    ),
                    dkv_orphan_queue_depth=m.get("orphan_queue_depth", 0),
                    # The settle worker, which every leaf client runs for
                    # itself, so these fold per leaf client and KVCacheMetrics
                    # sums the depth and the finished count and maxes the age
                    # and the halt. The depth, the age and the halt are levels
                    # the client reads fresh on every snapshot, so they survive
                    # take_metrics like the health keys above. An extension
                    # predating them reports none, which reads as an idle
                    # worker rather than as a missing key.
                    dkv_settle_queue_depth=m.get("settle_queue_depth", 0),
                    dkv_settle_queue_oldest_age_ms=m.get(
                        "settle_queue_oldest_age_ms", 0.0
                    ),
                    dkv_settle_jobs_finished=m.get("settle_jobs_finished", 0),
                    dkv_offloads_capacity_refused=m.get(
                        "offload_capacity_refused", 0
                    ),
                    dkv_owner_releases_halted=int(
                        m.get("owner_releases_halted", False)
                    ),
                    # Per-call counters: summed per leaf client, since each
                    # client issues its own RPCs on its own socket and lock.
                    dkv_rpc_calls=dict(m["rpc_calls"]),
                    dkv_rpc_time_ms=dict(m["rpc_time_ms"]),
                    dkv_rpc_socket_wait_ms=dict(m["rpc_socket_wait_ms"]),
                    dkv_lock_waits=dict(m["lock_waits"]),
                    dkv_lock_wait_ms=dict(m["lock_wait_ms"]),
                    # Wall time the calling thread spent inside each entry,
                    # lock wait and RPC included. An extension predating them
                    # reports neither, which reads as nothing blocked rather
                    # than as a missing key.
                    dkv_blocked_calls=dict(m.get("blocked_calls", {})),
                    dkv_blocked_ms=dict(m.get("blocked_ms", {})),
                )
        return total
