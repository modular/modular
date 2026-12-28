# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""The greedy token from vocab-sharded logits, without gathering them.

`dragonfly.vocab_shard_argmax` runs on every tensor-parallel rank over that rank's
logits shard and reduces each row to one packed key, `_pack(monotone key,
vocab index)`, so an unsigned max over the ranks' keys is the global greedy
token with ties to the smallest index: the token the sampler's argmax takes
over the gathered row. `dragonfly.pick_greedy_token` takes that max on one rank.
The exception is a tie between an element of a vector loop and an element of a
scalar tail, which goes to the vector element (see `_monotone_bits_vec`).

The keys travel as fp16 `[key_rows, 4]`, one uint64 per row, because the
allgather between the two ops moves fp16. `key_rows` is fixed when the graph is
built, a multiple of `GREEDY_KEY_ROW_ALIGN` covering the largest batch; rows
past the batch are zero, which no real key equals or beats.
"""

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
    Workspace,
    workspace_to_tile_tensor,
)

from std.math import ceildiv
from std.sys import size_of

from qaic_max.target import npu_core_idx, npu_thread_idx

from ._device import DRAGONFLY
from .declarative import LaunchConfig
from .fused_token_sampling import (
    _NUM_COMPUTE_THREADS,
    _PACKED_EMPTY,
    _W,
    _first_with_key,
    _max_key,
    _pack,
    _unpack_idx,
    _work_split,
)
from .utils import DRAGONFLY_NUM_CORES, global_barrier

comptime GREEDY_KEY_ROW_ALIGN = 32
"""A rank's key rows are a multiple of this, so its keys fill whole 256-byte
units."""


# The copy stays out of line with the scans: vector loops written inline in a
# kernel entry can hang it.


@inline(.never)
def _copy_span[
    dtype: DType
](
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    start: Int,
    vec_end: Int,
    end: Int,
):
    """Copies `src[start:end]` to `dst[start:end]`."""
    var i = start
    while i < vec_end:
        dst.unsafe_store(i, src.unsafe_load[width=_W](i))
        i += _W
    while i < end:
        dst.unsafe_store(i, src.unsafe_load(i))
        i += 1


@inline(.never)
def vocab_shard_argmax_kernel[
    dtype: DType, //, num_cores: Int
](
    keys: Pointer[UInt64, MutUnsafeAnyOrigin],
    logits_copy: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[UInt64, MutUnsafeAnyOrigin],
    batch: Int,
    key_rows: Int,
    vocab: Int,
    vocab_start: Int,
    vocab_limit: Int,
):
    """Each row's packed (max logit, `vocab_start` + its index) in `keys[b]`,
    with `logits` copied to `logits_copy` on the way.

    Columns whose index `vocab_start` + j is `vocab_limit` or more are padding:
    copied, never picked.

    Every compute thread of every core scans a slice of each row into its own
    scratch slot; after a barrier, core 0 folds the slots.
    """
    comptime slots = num_cores * _NUM_COMPUTE_THREADS
    var core = Int(npu_core_idx())
    var thread = Int(npu_thread_idx())
    if thread < _NUM_COMPUTE_THREADS:
        var cols = ceildiv(vocab, num_cores)
        var c0 = min(core * cols, vocab)
        var c1 = min(c0 + cols, vocab)
        var copy_start, copy_vec_end, copy_end = _work_split(
            UInt32(thread), c0, c1 - c0
        )
        var valid = min(vocab, max(0, vocab_limit - vocab_start))
        var vcols = ceildiv(valid, num_cores)
        var v0 = min(core * vcols, valid)
        var v1 = min(v0 + vcols, valid)
        var start, vec_end, end = _work_split(UInt32(thread), v0, v1 - v0)
        for b in range(batch):
            var row = logits.unsafe_offset(b * vocab)
            var best = _PACKED_EMPTY
            if copy_start < copy_end:
                _copy_span[dtype](
                    logits_copy.unsafe_offset(b * vocab),
                    row,
                    copy_start,
                    copy_vec_end,
                    copy_end,
                )
            if start < end:
                var key = _max_key[dtype](row, start, vec_end, end)
                best = _pack(
                    key,
                    vocab_start
                    + _first_with_key[dtype](row, start, vec_end, end, key),
                )
            scratch.unsafe_offset(
                b * slots + core * _NUM_COMPUTE_THREADS + thread
            )[] = best

    global_barrier[num_cores]()

    if core != 0 or thread != 0:
        return
    for b in range(batch):
        var best = _PACKED_EMPTY
        for s in range(slots):
            best = max(best, scratch.unsafe_offset(b * slots + s)[])
        keys.unsafe_offset(b)[] = best
    for b in range(batch, key_rows):
        keys.unsafe_offset(b)[] = _PACKED_EMPTY


@inline(.never)
def pick_greedy_token_kernel(
    out_ids: Pointer[Int64, MutUnsafeAnyOrigin],
    keys: Pointer[UInt64, MutUnsafeAnyOrigin],
    num_ranks: Int,
    rows_per_rank: Int,
    batch: Int,
):
    """`out_ids[b]` is the token of the largest of the ranks' `b`-th keys."""
    if npu_core_idx() != 0 or npu_thread_idx() != 0:
        return
    for b in range(batch):
        var best = keys.unsafe_offset(b)[]
        for r in range(1, num_ranks):
            best = max(best, keys.unsafe_offset(r * rows_per_rank + b)[])
        out_ids.unsafe_offset(b)[] = Int64(_unpack_idx(best))


comptime _ARGMAX_SLOTS = DRAGONFLY_NUM_CORES * _NUM_COMPUTE_THREADS
"""The partial keys per row, one for each compute thread of every core.

It must equal `vocab_shard_argmax_kernel`'s `slots` at
`num_cores=DRAGONFLY_NUM_CORES`, which sets the kernel's workspace layout.
"""


@extensibility.register("dragonfly.vocab_shard_argmax", DRAGONFLY)
struct VocabShardArgmaxOp:
    """This rank's greedy pick over its logits shard, as packed keys.

    Operands:
      keys:        (key_rows, 4) fp16, one packed uint64 per row; `key_rows`
                   is a multiple of `GREEDY_KEY_ROW_ALIGN` and at least the
                   batch.
      logits_copy: (>= batch, shard_vocab), caller-owned; its first `batch`
                   rows get `logits`, for a step that samples instead.
      logits:      (batch, shard_vocab), this rank's logits.
      vocab_start: vocab index of `logits`' first column.
      vocab_limit: columns at vocab index `vocab_limit` or above are padding
                   and never picked; the vocab size when nothing is padded.

    The workspace holds the per-thread partial keys that core 0 folds.
    """

    @staticmethod
    def workspace_size(logits_copy: Some[Tensor], logits: Some[Tensor]) -> Int:
        """Returns the bytes of one partial key per row and compute thread,
        at least 1: a launch rejects a buffer at address 0."""
        var batch = Int(logits.shape()[0].value())
        return max(1, batch * _ARGMAX_SLOTS * size_of[UInt64]())

    @staticmethod
    def execute_configuration(
        keys: Some[Tensor],
        logits_copy: Some[Tensor],
        logits: Some[Tensor],
        vocab_start: Int64,
        vocab_limit: Int64,
    ) raises -> LaunchConfig:
        """Returns a launch on every core at every nonzero batch: the kernel
        splits the columns, not the rows, over the cores, and every core
        reaches its barrier. A batch of 0 (an idle replica) launches nothing.

        Raises:
            If `keys` isn't `[32 * n, 4]`, the batch isn't in `[0, n * 32]`,
            or `logits_copy` isn't `[>= batch, vocab]`.
        """
        var batch = Int(logits.shape()[0].value())
        var vocab = Int(logits.shape()[1].value())
        var key_rows = Int(keys.shape()[0].value())
        if (
            key_rows % GREEDY_KEY_ROW_ALIGN != 0
            or Int(keys.shape()[1].value()) != 4
        ):
            raise Error(
                "dragonfly.vocab_shard_argmax: keys must be [32 * n, 4]"
            )
        if batch > key_rows:
            raise Error(
                "dragonfly.vocab_shard_argmax: batch must be in [0, key rows]"
            )
        if (
            Int(logits_copy.shape()[0].value()) < batch
            or Int(logits_copy.shape()[1].value()) != vocab
        ):
            raise Error(
                "dragonfly.vocab_shard_argmax: logits_copy must be [>= batch,"
                " vocab]"
            )
        if batch == 0:
            return LaunchConfig(num_cores=0)
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device(
        keys: Some[Output & TileTensorable],
        logits_copy: Some[MutableInput & TileTensorable],
        logits: Some[Input & TileTensorable],
        vocab_start: Int64,
        vocab_limit: Int64,
        workspace: Some[Workspace],
    ):
        comptime assert (
            type_of(keys).rank == 2
            and type_of(logits_copy).rank == 2
            and type_of(logits).rank == 2
        ), "dragonfly.vocab_shard_argmax: keys, logits_copy and logits are 2D"
        comptime assert (
            type_of(keys).dtype == DType.float16
            and type_of(logits_copy).dtype == DType.float16
            and type_of(logits).dtype == DType.float16
        ), "dragonfly.vocab_shard_argmax: float16 only"
        var batch = Int(logits.shape()[0].value())
        comptime T = Pointer[Scalar[DType.float16], MutUnsafeAnyOrigin]
        # TODO(HWB-505): Drop the mutable cast of `logits` and the unsafe
        # origins once `vocab_shard_argmax_kernel` takes untracked-origin
        # pointers, immutable for `logits`.
        vocab_shard_argmax_kernel[
            dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES
        ](
            rebind[Pointer[UInt64, MutUnsafeAnyOrigin]](
                keys.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_bitcast[UInt64]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                logits_copy.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                logits.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[UInt64, MutUnsafeAnyOrigin]](
                workspace_to_tile_tensor[DType.uint64](
                    workspace, batch * _ARGMAX_SLOTS
                )
                .unsafe_ptr()
                .as_unsafe_any_origin()
            ),
            batch,
            Int(keys.shape()[0].value()),
            Int(logits.shape()[1].value()),
            Int(vocab_start),
            Int(vocab_limit),
        )


@extensibility.register("dragonfly.pick_greedy_token", DRAGONFLY)
struct PickGreedyTokenOp:
    """The greedy token per row from every rank's `dragonfly.vocab_shard_argmax`
    keys.

    Operands:
      out_ids:   (batch,) int64.
      keys:      (num_ranks * key_rows, 4) fp16, the ranks' keys stacked
                 rank-major, as an allgather along axis 0 leaves them.
      num_ranks: how many ranks' keys `keys` stacks.
    """

    @staticmethod
    def execute_configuration(
        out_ids: Some[Tensor],
        keys: Some[Tensor],
        num_ranks: Int64,
    ) raises -> LaunchConfig:
        """Returns a launch on one core; one thread of it picks every row.
        A batch of 0 (an idle replica) launches nothing.

        Raises:
            If `num_ranks` is below 1, `keys` isn't `[num_ranks * n, 4]`, or
            the batch isn't in `[0, n]`.
        """
        var batch = Int(out_ids.shape()[0].value())
        var rows = Int(keys.shape()[0].value())
        var ranks = Int(num_ranks)
        if ranks < 1 or rows % ranks != 0 or Int(keys.shape()[1].value()) != 4:
            raise Error(
                "dragonfly.pick_greedy_token: keys must be [num_ranks *"
                " rows, 4]"
            )
        if batch > rows // ranks:
            raise Error(
                "dragonfly.pick_greedy_token: batch exceeds a rank's keys"
            )
        return LaunchConfig(num_cores=1 if batch > 0 else 0)

    @staticmethod
    def execute_device(
        out_ids: Some[Output & TileTensorable],
        keys: Some[Input & TileTensorable],
        num_ranks: Int64,
    ):
        comptime assert (
            type_of(out_ids).dtype == DType.int64 and type_of(out_ids).rank == 1
        ), "dragonfly.pick_greedy_token: out_ids is 1D int64"
        comptime assert (
            type_of(keys).dtype == DType.float16 and type_of(keys).rank == 2
        ), "dragonfly.pick_greedy_token: keys is 2D float16"
        var ranks = Int(num_ranks)
        # TODO(HWB-505): Drop the mutable cast of `keys` and the unsafe origins
        # once `pick_greedy_token_kernel` takes untracked-origin pointers,
        # immutable for `keys`.
        pick_greedy_token_kernel(
            rebind[Pointer[Int64, MutUnsafeAnyOrigin]](
                out_ids.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Pointer[UInt64, MutUnsafeAnyOrigin]](
                keys.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[UInt64]()
                .as_unsafe_any_origin()
            ),
            ranks,
            Int(keys.shape()[0].value()) // ranks,
            Int(out_ids.shape()[0].value()),
        )
