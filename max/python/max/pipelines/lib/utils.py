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
"""Utility functions for MAX pipelines."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import numpy.typing as npt
from max import functional as F
from max.driver import is_virtual_device_mode
from max.graph.weights import WeightData, Weights, WeightsAdapter

# Re-exported for back-compat with callers that import CompilationTimer from
# max.pipelines.lib.utils. The canonical home is max.nn so that
# Module.compile() can use it without max.experimental depending on
# max.pipelines.
from max.nn._compilation_timer import (  # noqa: F401
    CompilationTimer,
)
from max.nn.common_layers.mesh_axis import DP, replica_size
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Replicated, Sharded
from max.tensor.sharding.action import PerShard
from transformers import AutoConfig

from .weight_transform import WeightTransform

# Break circular import by importing PipelineConfig under TYPE_CHECKING.
if TYPE_CHECKING:
    from max.pipelines.lib.config import MAXModelConfig, PipelineConfig
    from max.tensor.sharding import DeviceMesh

logger = logging.getLogger("max.pipelines")

K = TypeVar("K")
V = TypeVar("V")


class BoundedCache(OrderedDict[K, V]):
    """An LRU-evicting cache backed by :class:`OrderedDict`.

    When the cache exceeds ``maxsize`` entries, the least-recently-used
    entry is evicted.  This is intended for GPU-resident tensors where
    unbounded caching can lead to OOM.

    Args:
        maxsize: Maximum number of entries to retain.
    """

    def __init__(self, maxsize: int = 32) -> None:
        super().__init__()
        self.maxsize = maxsize

    def __getitem__(self, key: K) -> V:
        # Move to end on access so LRU ordering is maintained.
        self.move_to_end(key)
        return super().__getitem__(key)

    def __setitem__(self, key: K, value: V) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > self.maxsize:
            self.popitem(last=False)


def compute_data_parallel_splits(
    replica_batches: Sequence[Sequence[Any]],
) -> npt.NDArray[np.int64]:
    """Constructs splits for the data parallel execution.

    Args:
        replica_batches: A list of batches, each containing a sequence of contexts
        that are on the same replica.

    Returns:
        Buffer: An int64 tensor with shape (self.num_replicas + 1) that
        contains the number of requests on each device:
        [0, num_requests_on_replica_0, num_requests_on_replica_1, ...]
        or None if there is only one replica.
    """
    dp = len(replica_batches)
    splits = np.zeros(dp + 1, dtype=np.int64)
    for replica_idx, replica_batch in enumerate(replica_batches):
        splits[replica_idx + 1] += len(replica_batch)
    splits_summed = np.cumsum(splits)

    return splits_summed


def split_replicated_batch(
    h: Tensor,
    input_row_offsets: Tensor,
    input_row_offsets_i64: Tensor,
    data_parallel_splits: Tensor,
    mapping: DeviceMapping,
    group_size: int = 1,
    prefix: str = "",
) -> tuple[Tensor, Tensor]:
    """Splits a replicated ragged batch into each replica's rows.

    Each device cuts its replica's rows out of its own copy of ``h``, so no
    device receives another's data. ``group_size`` consecutive devices form
    one replica and take the same rows. It is built from tensor ops, so it
    runs the same way traced and eagerly.

    Args:
        h: The batch, replicated on every device of ``mapping``.
        input_row_offsets: The batch's row offsets, replicated likewise.
        input_row_offsets_i64: The row offsets as int64, on the host.
        data_parallel_splits: The first request of each replica, then the
            batch size, on the host.
        mapping: How the split tensors lie on the devices.
        group_size: Devices per replica.
        prefix: Prepended to the split dimensions' names.

    Returns:
        Each device's rows of ``h``, and their row offsets starting from zero.

    Raises:
        ValueError: If ``group_size`` doesn't evenly divide the devices.
    """
    num_devices = mapping.mesh.num_devices
    if group_size < 1 or num_devices % group_size:
        raise ValueError(
            f"group_size {group_size} must evenly divide the {num_devices}"
            " devices"
        )
    num_replicas = num_devices // group_size

    def split(
        rows: Tensor, row_offsets: Tensor, replica: int
    ) -> tuple[Tensor, Tensor]:
        first = data_parallel_splits[replica]
        last = data_parallel_splits[replica + 1]
        rows = F.slice_tensor(
            rows,
            [
                (
                    slice(
                        input_row_offsets_i64[first],
                        input_row_offsets_i64[last],
                    ),
                    f"{prefix}_input_split_{replica}",
                ),
                ...,
            ],
        )
        # The last replica's offsets run to the end of the batch's.
        stop = None if replica + 1 == num_replicas else last + 1
        rebased = F.slice_tensor(
            row_offsets,
            [(slice(first, stop), f"{prefix}_offset_split_{replica}")],
        )
        return rows, rebased - row_offsets[first]

    return F.call_on_mesh(split, mapping.mesh, out_specs=[mapping, mapping])(
        h,
        input_row_offsets,
        PerShard([index // group_size for index in range(num_devices)]),
    )


def _split_replicated_row_values(
    values: Tensor,
    row_offsets: Tensor,
    data_parallel_splits: Tensor,
    mapping: DeviceMapping,
    group_size: int = 1,
    prefix: str = "",
) -> Tensor:
    """Splits per-row position values into each replica's rows, rebased.

    Each device keeps ``values[splits[r]:splits[r + 1]]`` shifted by its
    replica's first row offset, so the values address the rank's own
    rebased rows the way :func:`split_replicated_batch`'s offsets do.
    The values must never precede their row's own offset, so the shift
    keeps every value nonnegative.

    Args:
        values: Per-row positions in the global frame, replicated on
            every device of ``mapping``.
        row_offsets: The rows' global offsets, replicated likewise.
        data_parallel_splits: The first request of each replica, then the
            batch size, on the host.
        mapping: How the split values lie on the devices.
        group_size: Devices per replica.
        prefix: Prepended to the split dimensions' names.

    Returns:
        Each device's rows of ``values``, starting from its own base.

    Raises:
        ValueError: If ``group_size`` doesn't evenly divide the devices.
    """
    num_devices = mapping.mesh.num_devices
    if group_size < 1 or num_devices % group_size:
        raise ValueError(
            f"group_size {group_size} must evenly divide the {num_devices}"
            " devices"
        )

    def split(positions: Tensor, offsets: Tensor, replica: int) -> Tensor:
        first = data_parallel_splits[replica]
        last = data_parallel_splits[replica + 1]
        kept = F.slice_tensor(
            positions,
            [(slice(first, last), f"{prefix}_value_split_{replica}")],
        )
        return kept - offsets[first]

    return F.call_on_mesh(split, mapping.mesh, out_specs=[mapping])(
        values,
        row_offsets,
        PerShard([index // group_size for index in range(num_devices)]),
    )


def _replica_live_ends(
    live_ends: Tensor,
    row_offsets: Tensor,
    data_parallel_splits: Tensor | None,
    mesh: DeviceMesh,
    data_parallel_degree: int,
) -> Tensor:
    """Places global merged live ends the way the rows' offsets lie.

    Args:
        live_ends: ``[batch]`` merged live ends in the global frame.
        row_offsets: The batch's global merged offsets, replicated on
            the mesh.
        data_parallel_splits: The host replica row boundaries; required
            under data parallelism.
        mesh: The mesh the verify step runs on.
        data_parallel_degree: The replicas the batch splits across.

    Returns:
        The live ends on every device, each replica's own rows rebased
        to its local frame under data parallelism.
    """
    if mesh.num_devices > 1:
        live_ends = F.distributed_broadcast(live_ends, mesh)
    else:
        live_ends = live_ends.to(mesh)
    if data_parallel_degree == 1:
        return live_ends
    assert data_parallel_splits is not None
    return _split_replicated_row_values(
        live_ends,
        row_offsets,
        data_parallel_splits,
        DeviceMapping(
            mesh,
            tuple(
                Sharded(0) if name == DP else Replicated()
                for name in mesh.axis_names
            ),
        ),
        group_size=replica_size(mesh),
        prefix="verify_live_ends",
    )


def upper_bounded_default(upper_bound: int, default: int | None) -> int:
    """Returns a value not exceeding the upper bound.

    Given an upper bound and an optional default value, returns the default
    if it is within bound, otherwise the upper bound (or raises if default
    exceeds the bound).

    Args:
        upper_bound: The upper bound to use.
        default: The default value to use, or None to use the upper bound.

    Raises:
        ValueError: If the provided default value exceeds the upper bound.

    Returns:
        The final value.
    """
    if default is None:
        return upper_bound
    elif default > upper_bound:
        raise ValueError(
            f"default value provided ({default}) exceeds the upper bound ({upper_bound})"
        )
    return default


def parse_state_dict_from_weights(
    pipeline_config: PipelineConfig,
    weights: Weights,
    adapter: WeightsAdapter | None = None,
    hf_config: AutoConfig | None = None,
    model_config: MAXModelConfig | None = None,
) -> dict[str, WeightData]:
    """Parse the state dict from the weights, using the adapter if provided.

    A draft's checkpoint passes its own ``model_config``, which an adapter
    that reads the encoding takes in place of the target's.
    """
    if isinstance(adapter, WeightTransform):
        return adapter(dict(weights.items()))
    if adapter:
        if hf_config is None:
            hf_config = pipeline_config.model.huggingface_config
        extra = {} if model_config is None else {"model_config": model_config}
        return adapter(
            dict(weights.items()),
            huggingface_config=hf_config,
            pipeline_config=pipeline_config,
            **extra,
        )
    return {key: value.data() for key, value in weights.items()}


# Measured over Kimi K3's 1.56 TB checkpoint on 8x MI355X from a cold page
# cache: 54 GB/s with 64 MiB reads, where an init's own 4 KiB mmap faults
# reach about 1.4 GB/s. Doubling the workers adds nothing.
_PREFETCH_WORKERS = 32
_PREFETCH_CHUNK = 64 << 20


def weights_reach_devices(model_config: Any) -> bool:
    """Whether loading ``model_config`` copies real checkpoint bytes to devices.

    A compile-only load (header-only weights, virtual devices) never reads
    them, and a forced download has just written them through the page cache,
    so neither gains from :func:`prefetch_checkpoint`.
    """
    return not (
        model_config.force_download
        or model_config.header_only_weights
        or is_virtual_device_mode()
    )


def start_checkpoint_prefetch(*model_configs: Any) -> None:
    """Prefetches the checkpoints of ``model_configs`` on a daemon thread.

    Skips configs that are ``None`` or whose weights never reach the devices
    (see :func:`weights_reach_devices`), and reads a file that several
    configs share once.
    """
    configs = [
        config
        for config in model_configs
        if config is not None and weights_reach_devices(config)
    ]
    if not configs:
        return

    def run() -> None:
        paths = dict.fromkeys(
            os.path.realpath(path)
            for config in configs
            for path in config.resolved_weight_paths()
        )
        prefetch_checkpoint(list(paths))

    threading.Thread(target=run, daemon=True).start()


def prefetch_checkpoint(paths: Sequence[str | os.PathLike[str]]) -> int:
    """Reads every byte of ``paths`` once, leaving them in the page cache.

    The weights reach the graph as views of the checkpoint's mapping, so the
    init that copies them to the devices then reads memory rather than
    faulting the files in a page at a time.

    Args:
        paths: The checkpoint files; symlinks (as in the Hugging Face cache)
            are followed.

    Returns:
        The number of bytes read.
    """
    files = [os.path.realpath(path) for path in paths]
    jobs: queue.SimpleQueue[tuple[str, int]] = queue.SimpleQueue()
    for path in files:
        for offset in range(0, os.path.getsize(path), _PREFETCH_CHUNK):
            jobs.put((path, offset))
    read_bytes = [0] * _PREFETCH_WORKERS

    def read(worker: int) -> None:
        buffer = bytearray(_PREFETCH_CHUNK)
        while True:
            try:
                path, offset = jobs.get_nowait()
            except queue.Empty:
                return
            with open(path, "rb", buffering=0) as f:
                f.seek(offset)
                read_bytes[worker] += f.readinto(buffer) or 0

    start = time.perf_counter()
    # Daemon threads rather than an executor, whose workers interpreter exit
    # would join: a process that stops early must not wait for the read.
    workers = [
        threading.Thread(target=read, args=(i,), daemon=True)
        for i in range(_PREFETCH_WORKERS)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    total = sum(read_bytes)
    logger.info(
        "Prefetched %.1f GB of checkpoint into the page cache in %.1f s",
        total / 1e9,
        time.perf_counter() - start,
    )
    return total
