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
"""The token sampler that also returns the distribution it drew from.

`sampler.fused_token_sampling_with_dist` samples one token per row under
temperature, top-k and top-p, and writes the masked, renormalized distribution
of that row. Speculative decoding builds its rejection residual from the
distribution and reads the token's own probability out of it, so the token is
drawn from the stored values, not from a second evaluation of them.

The threshold search is the one `sampler.fused_token_sampling` runs (steps A
to C of `fused_token_sampling`). A row then takes three more passes:

- Every compute thread writes its slice of the unnormalized kept
  probabilities, zero for a masked token, and stages the slice's mass.
- Core 0 folds the masses, picks the slice the draw falls in, and walks only
  that slice. Slices are in token order, so this is one inverse-CDF walk in
  token order with the row's first uniform, as the stock kernel does.
- Every compute thread divides its slice by the kept mass.

A row without a positive, finite mass gets token 0 and an all-zero
distribution, as it does from the stock kernel.

The kept set is not the stock kernel's on every input. The search stops at
1/4096 of the largest probability, and it keeps the largest set whose mass is
at most `top_p`, where the stock kernel takes the smallest set that reaches
it. A row with neither filter skips the search and keeps every token.
"""

import extensibility
from extensibility import (
    Input,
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
    _DEFAULT_BISECT_ITERS,
    _DEFAULT_NUM_PIVOTS,
    _MAX_PIVOTS,
    _NUM_COMPUTE_THREADS,
    _NUM_SCALARS,
    _SCALAR_KEPT_MASS,
    _SCALAR_TOTAL_SUM,
    _W,
    _lanes,
    _mass_base,
    _row_threshold,
    _scalar_base,
    _shifted_prob,
    _work_split,
    philox_uniform,
)
from .utils import DRAGONFLY_NUM_CORES, global_barrier


@inline(.never)
def _write_kept[
    dtype: DType, //, num_cores: Int
](
    dist: MutPointer[Float32, _],
    logits: ImmPointer[Scalar[dtype], _],
    scratch: MutPointer[Float32, _],
    inv_t: Float32,
    row_max: Float32,
    tau: Float32,
    core: Int,
    thread: UInt32,
    row_start: Int,
    row_end: Int,
):
    """Writes this thread's slice of the unnormalized kept probabilities to
    `dist`, and the slice's mass to its mass slot in `scratch`.

    A NaN probability fails the comparison with `tau`, so it is masked.
    """
    if thread >= UInt32(_NUM_COMPUTE_THREADS):
        return
    var mass = Float32(0)
    if row_start < row_end:
        var i, vec_end, thread_end = _work_split(
            thread, row_start, row_end - row_start
        )
        var tau_vec = SIMD[.float32, _W](tau)
        var zeros = SIMD[.float32, _W](0)
        var mass_acc = SIMD[.float32, _W](0)
        while i < vec_end:
            var p = _shifted_prob(
                logits.unsafe_load[width=_W](i), inv_t, row_max
            )
            var kept = p.ge(tau_vec).select(p, zeros)
            dist.unsafe_store(i, kept)
            mass_acc += kept
            i += _W
        mass = mass_acc.reduce_add()

        while i < thread_end:
            var p = _shifted_prob[width=1](
                logits.unsafe_offset(i)[], inv_t, row_max
            )
            var kept = p if p >= tau else Float32(0)
            dist.unsafe_offset(i)[] = kept
            mass += kept
            i += 1
    scratch.unsafe_offset(
        _mass_base(num_cores) + core * _NUM_COMPUTE_THREADS + Int(thread)
    )[] = mass


@inline(.never)
def _draw[
    num_cores: Int
](
    out_tokens: MutPointer[Int64, _],
    dist: MutPointer[Float32, _],
    scratch: MutPointer[Float32, _],
    seed: UInt64,
    b: Int,
    vocab: Int,
):
    """Draws row `b`'s token from the unnormalized `dist` and stores the kept
    mass, or 0 for a row with no distribution, in its scalar slot.

    Runs on one thread of core 0, after every slice of `dist` is written.
    """
    var sbase = _scalar_base(num_cores)
    var mass_base = _mass_base(num_cores)
    var kept_mass = Float32(0)
    for lane in range(_lanes(num_cores)):
        kept_mass += scratch.unsafe_offset(mass_base + lane)[]

    # A NaN total fails the comparison, so that row has no distribution.
    if not (
        scratch.unsafe_offset(sbase + _SCALAR_TOTAL_SUM)[] > 0 and kept_mass > 0
    ):
        scratch.unsafe_offset(sbase + _SCALAR_KEPT_MASS)[] = 0
        out_tokens.unsafe_offset(b)[] = 0
        return
    scratch.unsafe_offset(sbase + _SCALAR_KEPT_MASS)[] = kept_mass

    # The row's first uniform: the offset is 0 for every row, so the draw
    # depends on the row's seed and not on its batch slot.
    var u = philox_uniform(seed, 0) * kept_mass

    # The last slice with mass takes the draw when rounding leaves `u` at or
    # past the folded total.
    var lane = 0
    var cdf = Float32(0)
    var lane_cdf = Float32(0)
    for l in range(_lanes(num_cores)):
        var mass = scratch.unsafe_offset(mass_base + l)[]
        if mass > 0:
            lane = l
            lane_cdf = cdf
            if cdf + mass > u:
                break
            cdf += mass

    var cols = ceildiv(vocab, num_cores)
    var core_start = min((lane // _NUM_COMPUTE_THREADS) * cols, vocab)
    var core_end = min(core_start + cols, vocab)
    var begin, _vec_end, end = _work_split(
        UInt32(lane % _NUM_COMPUTE_THREADS), core_start, core_end - core_start
    )
    cdf = lane_cdf
    var token = 0
    for i in range(begin, end):
        var p = dist.unsafe_offset(i)[]
        if p > 0:
            token = i
            cdf += p
            if cdf > u:
                break
    out_tokens.unsafe_offset(b)[] = Int64(token)


@inline(.never)
def _normalize[
    num_cores: Int
](
    dist: MutPointer[Float32, _],
    scratch: MutPointer[Float32, _],
    thread: UInt32,
    row_start: Int,
    row_end: Int,
):
    """Divides this thread's slice of `dist` by the kept mass.

    The slice of a row with no distribution is all zeros already, or finite
    values that the zero scale clears.
    """
    if thread >= UInt32(_NUM_COMPUTE_THREADS) or row_start >= row_end:
        return
    var kept_mass = scratch.unsafe_offset(
        _scalar_base(num_cores) + _SCALAR_KEPT_MASS
    )[]
    var scale = Float32(1) / kept_mass if kept_mass > 0 else Float32(0)
    var i, vec_end, thread_end = _work_split(
        thread, row_start, row_end - row_start
    )
    while i < vec_end:
        dist.unsafe_store(i, dist.unsafe_load[width=_W](i) * scale)
        i += _W
    while i < thread_end:
        dist.unsafe_offset(i)[] = dist.unsafe_offset(i)[] * scale
        i += 1


@inline(.never)
def fused_token_sampling_with_dist_kernel[
    dtype: DType, //, num_cores: Int, num_pivots: Int = _DEFAULT_NUM_PIVOTS
](
    out_tokens: Pointer[Int64, MutUnsafeAnyOrigin],
    out_dist: Pointer[Float32, MutUnsafeAnyOrigin],
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    K: Pointer[Int64, MutUnsafeAnyOrigin],
    temperature: Pointer[Float32, MutUnsafeAnyOrigin],
    top_p: Pointer[Float32, MutUnsafeAnyOrigin],
    seed: Pointer[UInt64, MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
    max_k: Int,
    bisect_iters: Int,
):
    """Samples one token per row and writes the distribution it came from.

    Parameters:
        dtype: DType of the logits.
        num_cores: The number of cores the vocabulary is split over.
        num_pivots: The thresholds one pass of the search tests.

    Args:
        out_tokens: The sampled tokens, `[batch]`.
        out_dist: The masked, renormalized distributions, `[batch, vocab]`.
        logits: The logits, `[batch, vocab]`.
        scratch: `_scalar_base(num_cores) + _NUM_SCALARS` floats, shared by
            every core.
        K: Each row's top-k, `[batch]`. `-1` takes `max_k`, and a value
            outside `[1, vocab]` keeps every token.
        temperature: Each row's temperature, `[batch]`.
        top_p: Each row's nucleus threshold, `[batch]`.
        seed: Each row's seed, `[batch]`.
        batch: The number of rows.
        vocab: The number of tokens.
        max_k: The top-k of a row whose `K` is `-1`.
        bisect_iters: The passes of the threshold search.
    """
    comptime assert (
        1 <= num_pivots <= _MAX_PIVOTS
    ), "num_pivots must be in [1, _MAX_PIVOTS]"
    var core = Int(npu_core_idx())
    var thread = UInt32(npu_thread_idx())

    var cols = ceildiv(vocab, num_cores)
    var row_start = min(core * cols, vocab)
    var row_end = min(row_start + cols, vocab)

    for b in range(batch):
        var inv_t = Float32(1) / max(
            temperature.unsafe_offset(b)[], Float32(1e-6)
        )
        var k = Int(K.unsafe_offset(b)[])
        if k == -1:
            k = max_k
        if k <= 0 or k > vocab:
            k = vocab
        var p = top_p.unsafe_offset(b)[]
        var row = logits.unsafe_offset(b * vocab)
        var dist = out_dist.unsafe_offset(b * vocab)

        # The search cannot reach a threshold of 0, so a row with neither
        # filter would lose its tail to it.
        var unfiltered = k == vocab and p >= 1
        var row_max, _, searched_tau = _row_threshold[
            num_cores=num_cores, num_pivots=num_pivots
        ](
            row,
            scratch,
            inv_t,
            k,
            p,
            core,
            thread,
            row_start,
            row_end,
            0 if unfiltered else bisect_iters,
        )
        var tau = Float32(0) if unfiltered else searched_tau

        _write_kept[num_cores=num_cores](
            dist,
            row,
            scratch,
            inv_t,
            row_max,
            tau,
            core,
            thread,
            row_start,
            row_end,
        )
        global_barrier[num_cores]()

        if core == 0 and thread == 0:
            _draw[num_cores](
                out_tokens, dist, scratch, seed.unsafe_offset(b)[], b, vocab
            )
        global_barrier[num_cores]()

        _normalize[num_cores](dist, scratch, thread, row_start, row_end)
        global_barrier[num_cores]()


@extensibility.register("sampler.fused_token_sampling_with_dist", DRAGONFLY)
struct FusedTokenSamplingWithDistOp:
    """Samples a token per row and returns the distribution it came from:
    `sampler.fused_token_sampling_with_dist`.

    Operands:
      out_tokens:  (batch,) int64.
      out_dist:    (batch, vocab) float32.
      K:           (batch,) int64 top-k per row.
      max_k:       the top-k of a row whose `K` is -1.
      temperature: (batch,) float32.
      top_p:       (batch,) float32.
      seed:        (batch,) uint64.
      input:       (batch, vocab) logits.

    The workspace holds the partial results the cores share.
    """

    @staticmethod
    def workspace_size(
        K: Some[Tensor],
        temperature: Some[Tensor],
        top_p: Some[Tensor],
        seed: Some[Tensor],
        input: Some[Tensor],
    ) -> Int:
        return (_scalar_base(DRAGONFLY_NUM_CORES) + _NUM_SCALARS) * size_of[
            Float32
        ]()

    @staticmethod
    def execute_configuration(
        out_tokens: Some[Tensor],
        out_dist: Some[Tensor],
        K: Some[Tensor],
        max_k: Int64,
        temperature: Some[Tensor],
        top_p: Some[Tensor],
        seed: Some[Tensor],
        input: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on every core at every batch: the kernel splits
        the columns, not the rows, over the cores.

        Raises:
            If `out_dist` doesn't have the shape of the logits, or an operand
            with a value per row doesn't have one for every row.
        """
        var batch = Int(input.shape()[0].value())
        if Int(out_dist.shape()[0].value()) != batch or Int(
            out_dist.shape()[1].value()
        ) != Int(input.shape()[1].value()):
            raise Error(
                "sampler.fused_token_sampling_with_dist: out_dist must have"
                " the shape of the logits"
            )
        if (
            Int(out_tokens.shape()[0].value()) != batch
            or Int(K.shape()[0].value()) != batch
            or Int(temperature.shape()[0].value()) != batch
            or Int(top_p.shape()[0].value()) != batch
            or Int(seed.shape()[0].value()) != batch
        ):
            raise Error(
                "sampler.fused_token_sampling_with_dist: out_tokens, K,"
                " temperature, top_p and seed take one value per row"
            )
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device(
        out_tokens: Some[Output & TileTensorable],
        out_dist: Some[Output & TileTensorable],
        K: Some[Input & TileTensorable],
        max_k: Int64,
        temperature: Some[Input & TileTensorable],
        top_p: Some[Input & TileTensorable],
        seed: Some[Input & TileTensorable],
        input: Some[Input & TileTensorable],
        workspace: Some[Workspace],
    ):
        comptime assert (
            type_of(out_tokens).rank == 1
            and type_of(out_dist).rank == 2
            and type_of(K).rank == 1
            and type_of(temperature).rank == 1
            and type_of(top_p).rank == 1
            and type_of(seed).rank == 1
            and type_of(input).rank == 2
        ), (
            "sampler.fused_token_sampling_with_dist: out_dist and the logits"
            " are 2D, every other operand is 1D"
        )
        comptime assert (
            type_of(out_tokens).dtype == DType.int64
            and type_of(out_dist).dtype == DType.float32
        ), (
            "sampler.fused_token_sampling_with_dist: out_tokens is int64 and"
            " out_dist is float32"
        )
        comptime dtype = type_of(input).dtype
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once the sampler steps take untracked-origin pointers,
        # immutable for the inputs.
        fused_token_sampling_with_dist_kernel[
            dtype=dtype, num_cores=DRAGONFLY_NUM_CORES
        ](
            out_tokens.to_tile_tensor[DType.int64]()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            out_dist.to_tile_tensor[DType.float32]()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            input.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            workspace_to_tile_tensor[DType.float32](
                workspace, _scalar_base(DRAGONFLY_NUM_CORES) + _NUM_SCALARS
            )
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            K.to_tile_tensor[DType.int64]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            temperature.to_tile_tensor[DType.float32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            top_p.to_tile_tensor[DType.float32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            seed.to_tile_tensor[DType.uint64]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            Int(input.shape()[0].value()),
            Int(input.shape()[1].value()),
            Int(max_k),
            _DEFAULT_BISECT_ITERS,
        )
