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

from std.math import exp, isclose
from std.random import rand, seed

from layout import (
    TileTensor,
    Coord,
    CoordLike,
    ComptimeInt,
    row_major,
    UNKNOWN_VALUE,
)
from layout.layout import RowMajorLayout
from layout.coord import coord_to_index_list
from std.sys import align_of
from std.builtin.variadics import TypeList
from nn.attention.cpu.mha import flash_attention, flash_attention_split_kv
from nn.attention.mha_mask import MASK_VALUE, CausalMask
from std.testing import assert_equal

from std.utils import IndexList
from std.utils.index import Index


def reference_attention_bshd[
    dtype: DType
](
    q_nd: TileTensor[dtype, address_space=.generic, ...],
    k_nd: TileTensor[dtype, address_space=.generic, ...],
    v_nd: TileTensor[dtype, address_space=.generic, ...],
    mask_nd: TileTensor[dtype, address_space=.generic, ...],
    output_nd: TileTensor[mut=True, dtype, address_space=.generic, ...],
    scale: Float32,
) raises:
    comptime assert dtype.is_floating_point(), "dtype must be floating point"
    comptime Layout4D = RowMajorLayout[Int, Int, Int, Int]

    def reshape_4d(
        buf: TileTensor[dtype, ...]
    ) -> TileTensor[
        dtype,
        Layout4D,
        buf.origin,
        address_space=buf.address_space,
        Engine=buf.Engine,
    ]:
        comptime assert buf.is_row_major
        comptime assert buf.rank == buf.flat_rank
        var shape = coord_to_index_list(buf.layout.shape_coord())
        var num_heads = shape[buf.rank - 2] if buf.rank == 4 else 1
        var shape_4d = (shape[0], shape[1], num_heads, shape[buf.rank - 1])
        return buf.reshape(Coord(shape_4d))

    def reshape_mask_4d(
        buf: TileTensor[dtype, ...]
    ) -> TileTensor[
        dtype,
        Layout4D,
        buf.origin,
        address_space=buf.address_space,
        Engine=buf.Engine,
    ]:
        comptime assert buf.is_row_major
        comptime assert buf.rank == buf.flat_rank
        var shape = coord_to_index_list(buf.layout.shape_coord())
        var num_heads = shape[1] if buf.rank == 4 else 1
        var shape_4d = (
            shape[0],
            num_heads,
            shape[buf.rank - 2],
            shape[buf.rank - 1],
        )
        return buf.reshape(Coord(shape_4d))

    var q_4d = reshape_4d(q_nd)
    var k_4d = reshape_4d(k_nd)
    var v_4d = reshape_4d(v_nd)
    var mask_4d = reshape_mask_4d(mask_nd)
    var output_4d = reshape_4d(output_nd)

    var batch_count = Int(q_4d.dim[0]())
    var seq_len = Int(q_4d.dim[1]())
    var num_heads = Int(q_4d.dim[2]())
    var depth_dim = Int(q_4d.dim[3]())
    var kv_seq_len = Int(v_4d.dim[1]())
    var kv_num_heads = Int(v_4d.dim[2]())

    assert_equal(num_heads % kv_num_heads, 0)

    var kv_group_count = num_heads // kv_num_heads

    assert_equal(batch_count, Int(k_4d.dim[0]()))
    assert_equal(kv_seq_len, Int(k_4d.dim[1]()))
    assert_equal(kv_num_heads, Int(k_4d.dim[2]()))
    assert_equal(depth_dim, Int(k_4d.dim[3]()))

    assert_equal(batch_count, Int(v_4d.dim[0]()))
    assert_equal(depth_dim, Int(v_4d.dim[3]()))

    assert_equal(batch_count, Int(mask_4d.dim[0]()))
    assert_equal(num_heads, Int(mask_4d.dim[1]()))
    assert_equal(seq_len, Int(mask_4d.dim[2]()))
    assert_equal(kv_seq_len, Int(mask_4d.dim[3]()))

    assert_equal(
        coord_to_index_list(q_4d.layout.shape_coord()),
        coord_to_index_list(output_4d.layout.shape_coord()),
    )

    var score_ptr = List(length=seq_len * kv_seq_len, fill=Scalar[dtype](0))
    var score_2d = TileTensor(
        Span(score_ptr), row_major(len(score_ptr))
    ).reshape(Coord(seq_len, kv_seq_len))

    for b in range(batch_count):
        for h in range(num_heads):
            var kv_h = h // kv_group_count

            # Compute: `score = Q @ K`
            for m in range(seq_len):
                for n in range(kv_seq_len):
                    var accum = Scalar[dtype](0)
                    for k in range(depth_dim):
                        accum = q_4d[b, m, h, k][0].fma(
                            k_4d[b, n, kv_h, k][0], accum
                        )
                    score_2d[m, n] = accum

            # Apply scaling and masking to the score buffer
            for m in range(seq_len):
                for n in range(kv_seq_len):
                    score_2d[m, n] = (
                        score_2d[m, n][0] * scale.cast[dtype]()
                        + mask_4d[b, h, m, n][0]
                    )

            # Compute: `score = softmax(score)`
            for m in range(seq_len):
                var max_val = Scalar[dtype].min
                for n in range(kv_seq_len):
                    max_val = max(max_val, score_2d[m, n][0])

                var sum_val = Scalar[dtype](0)
                for n in range(kv_seq_len):
                    var exp_val = exp(score_2d[m, n][0] - max_val)
                    score_2d[m, n] = exp_val
                    sum_val += exp_val

                for n in range(kv_seq_len):
                    score_2d[m, n] = score_2d[m, n][0] / sum_val

            # Compute: `output = score @ V`
            for m in range(seq_len):
                for n in range(depth_dim):
                    var accum = Scalar[dtype](0)
                    for k in range(kv_seq_len):
                        accum = score_2d[m, k][0].fma(
                            v_4d[b, k, kv_h, n][0], accum
                        )
                    output_4d[b, m, h, n] = accum
    _ = score_ptr^


def reference_attention_bshd_with_sinks[
    dtype: DType
](
    q_nd: TileTensor[dtype, ...],
    k_nd: TileTensor[dtype, ...],
    v_nd: TileTensor[dtype, ...],
    mask_nd: TileTensor[dtype, ...],
    sink_weights_nd: TileTensor[dtype, ...],
    output_nd: TileTensor[mut=True, dtype, ...],
    scale: Float32,
) raises:
    """Reference implementation of attention with sink weights."""
    comptime assert dtype.is_floating_point(), "dtype must be floating point"

    comptime Layout4D = RowMajorLayout[Int, Int, Int, Int]

    def reshape_4d(
        buf: TileTensor[dtype, ...]
    ) -> TileTensor[
        dtype,
        Layout4D,
        buf.origin,
        address_space=buf.address_space,
        Engine=buf.Engine,
    ]:
        comptime assert buf.is_row_major
        comptime assert buf.rank == buf.flat_rank
        var shape = coord_to_index_list(buf.layout.shape_coord())
        var num_heads = shape[buf.rank - 2] if buf.rank == 4 else 1
        var shape_4d = (shape[0], shape[1], num_heads, shape[buf.rank - 1])
        return buf.reshape(Coord(shape_4d))

    def reshape_mask_4d(
        buf: TileTensor[dtype, ...]
    ) -> TileTensor[
        dtype,
        Layout4D,
        buf.origin,
        address_space=buf.address_space,
        Engine=buf.Engine,
    ]:
        comptime assert buf.is_row_major
        comptime assert buf.rank == buf.flat_rank
        var shape = coord_to_index_list(buf.layout.shape_coord())
        var num_heads = shape[1] if buf.rank == 4 else 1
        var shape_4d = (
            shape[0],
            num_heads,
            shape[buf.rank - 2],
            shape[buf.rank - 1],
        )
        return buf.reshape(Coord(shape_4d))

    var q_4d = reshape_4d(q_nd)
    var k_4d = reshape_4d(k_nd)
    var v_4d = reshape_4d(v_nd)
    var mask_4d = reshape_mask_4d(mask_nd)
    var output_4d = reshape_4d(output_nd)

    var batch_count = Int(q_4d.dim[0]())
    var seq_len = Int(q_4d.dim[1]())
    var num_heads = Int(q_4d.dim[2]())
    var depth_dim = Int(q_4d.dim[3]())
    var kv_seq_len = Int(v_4d.dim[1]())
    var kv_num_heads = Int(v_4d.dim[2]())
    # Note: sink_weights has one weight per head, not per token
    _ = min(Int(sink_weights_nd.dim[0]()), num_heads)

    assert_equal(num_heads % kv_num_heads, 0)

    var kv_group_count = num_heads // kv_num_heads

    var score_ptr = List(length=seq_len * kv_seq_len, fill=Scalar[dtype](0))
    var score_2d = TileTensor(
        Span(score_ptr), row_major(len(score_ptr))
    ).reshape(Coord(seq_len, kv_seq_len))

    for b in range(batch_count):
        for h in range(num_heads):
            var kv_h = h // kv_group_count

            # Compute: `score = Q @ K`
            for m in range(seq_len):
                for n in range(kv_seq_len):
                    var accum = Scalar[dtype](0)
                    for k in range(depth_dim):
                        accum = q_4d[b, m, h, k][0].fma(
                            k_4d[b, n, kv_h, k][0], accum
                        )
                    score_2d[m, n] = accum

            # Apply scaling and masking to the score buffer
            for m in range(seq_len):
                for n in range(kv_seq_len):
                    var score = score_2d[m, n][0] * scale.cast[dtype]()
                    score += mask_4d[b, h, m, n][0]
                    score_2d[m, n] = score

            # Compute softmax with sink tokens (following PyTorch reference)
            for m in range(seq_len):
                # Find max among attention logits
                var logits_max = Scalar[dtype].min
                for n in range(kv_seq_len):
                    logits_max = max(logits_max, score_2d[m, n][0])

                # Get sink logit for this head and compute joint max
                var sink_logit = sink_weights_nd[h][0]
                var joint_max = max(logits_max, sink_logit)

                # Compute normalized scores including sink in denominator
                var attention_sum = Scalar[dtype](0)
                for n in range(kv_seq_len):
                    var exp_val = exp(score_2d[m, n][0] - joint_max)
                    score_2d[m, n] = exp_val
                    attention_sum += exp_val

                # Add sink contribution to normalizer
                var sink_contribution = exp(sink_logit - joint_max)
                var normalizer = attention_sum + sink_contribution

                # Normalize only the attention scores (sink doesn't contribute to output)
                for n in range(kv_seq_len):
                    score_2d[m, n] = score_2d[m, n] / normalizer

            # Compute: `output = score @ V`
            for m in range(seq_len):
                for n in range(depth_dim):
                    var accum = Scalar[dtype](0)
                    for k in range(kv_seq_len):
                        accum = score_2d[m, k][0].fma(
                            v_4d[b, k, kv_h, n][0], accum
                        )
                    output_4d[b, m, h, n] = accum
    _ = score_ptr^


@fieldwise_init
struct TestCaseConfig[batch_rank: Int](TrivialRegisterPassable):
    """Test case workload configuration hyperparameters."""

    comptime rank = Self.batch_rank + 2
    comptime kv_cache_rank = Self.rank + 1

    var batch_dims: IndexList[Self.batch_rank]
    var seq_len: Int
    var kv_num_heads: Int
    var kv_seq_len: Int
    """Total KV sequence length including previous and current forwards."""
    var depth_dim: Int
    var scale: Float32

    @inline(.always)
    def prev_seq_len(self) -> Int:
        """Returns the KV cache length from previous iterations."""
        return self.kv_seq_len - self.seq_len

    @inline(.always)
    def build_shape[
        *, shape_rank: Int = Self.rank, is_kv: Bool = False
    ](self, x: Int, y: Int) -> IndexList[shape_rank]:
        var shape = IndexList[shape_rank]()

        comptime if shape_rank == self.kv_cache_rank:
            # Unsqueeze the output shape with a 1-dim.
            shape[0] = 1

            comptime for i in range(Self.batch_rank):
                shape[i + 1] = self.batch_dims[i]
        else:
            # Copy the batch dims without unsqueezing.
            comptime for i in range(Self.batch_rank):
                shape[i] = self.batch_dims[i]

        # Replace the number of query heads with the number of KV heads.
        comptime if is_kv and Self.batch_rank == 2:
            shape[shape_rank - 3] = self.kv_num_heads

        shape[shape_rank - 2] = x
        shape[shape_rank - 1] = y

        return shape

    @inline(.always)
    def build_shape_bshd[
        *, shape_rank: Int = Self.rank, is_kv: Bool = False
    ](self, x: Int, y: Int) -> IndexList[shape_rank]:
        var shape = IndexList[shape_rank]()

        comptime if shape_rank == self.kv_cache_rank:
            # Unsqueeze the output shape with a 1-dim.
            shape[0] = 1
            shape[1] = self.batch_dims[0]

            comptime for i in range(1, Self.batch_rank):
                shape[i + 2] = self.batch_dims[i]
        else:
            shape[0] = self.batch_dims[0]

            # Copy the batch dims without unsqueezing.
            comptime for i in range(1, Self.batch_rank):
                shape[i + 1] = self.batch_dims[i]

        # Replace the number of query heads with the number of KV heads.
        comptime if is_kv and Self.batch_rank == 2:
            shape[shape_rank - 2] = self.kv_num_heads

        shape[1] = x
        shape[shape_rank - 1] = y

        return shape


def verify_output[
    dtype: DType, batch_rank: Int
](
    output: TileTensor[dtype, ...],
    ref_output: TileTensor[dtype, ...],
    cfg: TestCaseConfig[batch_rank],
) raises -> None:
    """Checks output against the reference, printing at most six mismatches."""
    var mismatches = 0
    for i in range(output.num_elements()):
        var crd = output.layout.idx2crd(i)
        var idx = Int(output.layout(crd))
        var actual = output.load[width=1](crd)
        var expected = ref_output.load[width=1](crd)
        if not isclose(
            actual,
            expected,
            atol=1e-5,
            rtol=1e-4,
        ):
            if mismatches == 0:
                print(
                    "Found mismatches for",
                    cfg.batch_dims,
                    cfg.seq_len,
                    cfg.kv_num_heads,
                    cfg.kv_seq_len,
                    cfg.depth_dim,
                )

            print(
                "Mismatch at",
                idx,
                actual,
                expected,
            )

            mismatches = mismatches + 1
            if mismatches > 5:
                break
    assert_equal(mismatches, 0, "Flash attention output differs from reference")


comptime _ShapeMode[
    rank: Int, static_shape: IndexList[rank], i: Int
]: CoordLike = ComptimeInt[static_shape[i]] if static_shape[
    i
] != UNKNOWN_VALUE else Int
"""Maps one entry of a static-shape list to a shape-element type.

Known extents become `ComptimeInt`, `UNKNOWN_VALUE` entries become runtime
`Int` extents.
"""


comptime _ShapeTypes[
    rank: Int, static_shape: IndexList[rank]
] = TypeList.Tabulate[rank, _ShapeMode[rank, static_shape, _]]()
"""Shape-element types for a `build_ndbuffer` result layout."""


def build_ndbuffer[
    dtype: DType,
    rank: Int,
    *,
    static_shape: IndexList[rank] = IndexList[rank](fill=UNKNOWN_VALUE),
](mut buffer: List[Scalar[dtype]], shape: IndexList[rank]) raises -> TileTensor[
    dtype,
    RowMajorLayout[*_ShapeTypes[rank, static_shape]],
    type_of(Span(buffer)).origin,
]:
    """Fills `buffer` with random values and returns a `shape` view of it."""
    buffer = List(length=shape.flattened_length(), fill=Scalar[dtype](0))
    rand(buffer.unsafe_ptr(), shape.flattened_length())
    comptime ShapeTypes = _ShapeTypes[rank, static_shape]
    var native_shape = Coord[*ShapeTypes]()
    comptime for i in range(rank):
        comptime if static_shape[i] == UNKNOWN_VALUE:
            native_shape[i] = rebind[ShapeTypes[i]](shape[i])
    return TileTensor(
        Span(buffer), row_major(shape.flattened_length())
    ).reshape(native_shape)


def test_case[
    dtype: DType,
    batch_rank: Int,
    *,
    output_static_shape: IndexList[batch_rank + 2] = IndexList[batch_rank + 2](
        fill=UNKNOWN_VALUE
    ),
](cfg: TestCaseConfig[batch_rank]) raises:
    seed(42)

    # Allocate the QKV tensors.
    var q_shape = cfg.build_shape_bshd(cfg.seq_len, cfg.depth_dim)
    var kv_shape = cfg.build_shape_bshd[is_kv=True](
        cfg.kv_seq_len, cfg.depth_dim
    )
    var q_buf = List[Scalar[dtype]]()
    var q = build_ndbuffer[dtype](q_buf, q_shape)
    var k_buf = List[Scalar[dtype]]()
    var k = build_ndbuffer[dtype](k_buf, kv_shape)
    var v_buf = List[Scalar[dtype]]()
    var v = build_ndbuffer[dtype](v_buf, kv_shape)

    # Allocate the attention mask.
    var mask_buf = List[Scalar[dtype]]()
    var mask = build_ndbuffer[dtype](
        mask_buf, cfg.build_shape(cfg.seq_len, cfg.kv_seq_len)
    )

    # Allocate output and reference output buffers.
    var output_buf = List[Scalar[dtype]]()
    var output = build_ndbuffer[dtype, static_shape=output_static_shape](
        output_buf, q_shape
    )
    comptime assert output.is_row_major
    var ref_output_buf = List[Scalar[dtype]]()
    var ref_output = build_ndbuffer[dtype](ref_output_buf, q_shape)

    reference_attention_bshd(q, k, v, mask, ref_output, cfg.scale)

    @inline(.always)
    def input_k_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return k.load[width=simd_width, alignment=align_of[dtype]()](idx)

    @inline(.always)
    def input_v_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return v.load[width=simd_width, alignment=align_of[dtype]()](idx)

    @inline(.always)
    def mask_fn[simd_width: Int](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return mask.load[width=simd_width, alignment=align_of[dtype]()](idx)

    flash_attention(
        input_k_fn,
        input_v_fn,
        mask_fn,
        q.as_imm(),
        k.layout.shape_coord(),
        v.layout.shape_coord(),
        mask.layout.shape_coord(),
        output.reshape(output.layout.shape_coord()),
        cfg.scale,
    )

    verify_output(output, ref_output, cfg)


def test_flash_attention[dtype: DType]() raises:
    test_case[dtype](
        TestCaseConfig(
            batch_dims=Index(1, 8),
            seq_len=1,
            kv_num_heads=8,
            kv_seq_len=503,
            depth_dim=128,
            scale=0.125,
        )
    )
    test_case[dtype](
        TestCaseConfig(
            batch_dims=Index(4, 12),
            seq_len=1,
            kv_num_heads=4,
            kv_seq_len=503,
            depth_dim=64,
            scale=0.125,
        )
    )
    test_case[dtype](
        TestCaseConfig(
            batch_dims=Index(2, 3),
            seq_len=128,
            kv_num_heads=3,
            kv_seq_len=128,
            depth_dim=63,
            scale=0.25,
        )
    )
    test_case[dtype](
        TestCaseConfig(
            batch_dims=Index(8),
            seq_len=64,
            kv_num_heads=1,
            kv_seq_len=64,
            depth_dim=384,
            scale=0.25,
        )
    )
    test_case[
        dtype,
        batch_rank=1,
        output_static_shape=(UNKNOWN_VALUE, UNKNOWN_VALUE, 128),
    ](
        TestCaseConfig(
            batch_dims=Index(1),
            seq_len=55,
            kv_num_heads=1,
            kv_seq_len=127,
            depth_dim=128,
            scale=0.2,
        )
    )
    test_case[
        dtype,
        batch_rank=1,
        output_static_shape=(UNKNOWN_VALUE, UNKNOWN_VALUE, 160),
    ](
        TestCaseConfig(
            batch_dims=Index(1),
            seq_len=100,
            kv_num_heads=1,
            kv_seq_len=300,
            depth_dim=160,
            scale=0.1,
        )
    )
    test_case[
        dtype,
        batch_rank=1,
        output_static_shape=(UNKNOWN_VALUE, UNKNOWN_VALUE, 300),
    ](
        TestCaseConfig(
            batch_dims=Index(1),
            seq_len=100,
            kv_num_heads=1,
            kv_seq_len=64,
            depth_dim=300,
            scale=0.1,
        )
    )


def test_case_split_kv[
    dtype: DType,
    batch_rank: Int,
    output_static_shape: IndexList[batch_rank + 2] = IndexList[batch_rank + 2](
        fill=UNKNOWN_VALUE
    ),
](cfg: TestCaseConfig[batch_rank]) raises:
    # For now only allow Q.shape = [B, S, H, D].
    comptime assert batch_rank == 2

    seed(42)

    # Allocate the QKV tensors.
    var q_shape = cfg.build_shape_bshd(cfg.seq_len, cfg.depth_dim)
    var kv_shape = cfg.build_shape_bshd[is_kv=True](
        cfg.kv_seq_len, cfg.depth_dim
    )
    var q_buf = List[Scalar[dtype]]()
    var q = build_ndbuffer[dtype](q_buf, q_shape)
    var k_buf = List[Scalar[dtype]]()
    var k = build_ndbuffer[dtype](k_buf, kv_shape)
    var v_buf = List[Scalar[dtype]]()
    var v = build_ndbuffer[dtype](v_buf, kv_shape)

    # Allocate the attention mask.
    var mask_buf = List[Scalar[dtype]]()
    var mask = build_ndbuffer[dtype](
        mask_buf, cfg.build_shape(cfg.seq_len, cfg.kv_seq_len)
    )

    # Allocate output and reference output buffers.
    var output_buf = List[Scalar[dtype]]()
    var output = build_ndbuffer[dtype, static_shape=output_static_shape](
        output_buf, q_shape
    )
    comptime assert output.is_row_major
    var ref_output_buf = List[Scalar[dtype]]()
    var ref_output = build_ndbuffer[dtype](ref_output_buf, q_shape)

    # Compute reference outputs for comparison.
    reference_attention_bshd(q, k, v, mask, ref_output, cfg.scale)

    # The k and v closures read through immutable views, so passing two
    # closures over the same tensor does not alias a mutable origin.
    var k_in = k.as_imm()
    var v_in = v.as_imm()

    # Define input lambdas for split KV cache attn `flash_attention_split_kv`.
    @inline(.always)
    def input_k_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return k_in.load[width=simd_width, alignment=align_of[dtype]()](
            (
                Int(idx[0]),
                Int(idx[1]) + cfg.prev_seq_len(),
                Int(idx[2]),
                Int(idx[3]),
            )
        )

    @inline(.always)
    def input_v_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return v_in.load[width=simd_width, alignment=align_of[dtype]()](
            (
                Int(idx[0]),
                Int(idx[1]) + cfg.prev_seq_len(),
                Int(idx[2]),
                Int(idx[3]),
            )
        )

    @inline(.always)
    def input_k_cache_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return k_in.load[width=simd_width, alignment=align_of[dtype]()](
            (idx[1], idx[3], idx[2], idx[4])
        )

    @inline(.always)
    def input_v_cache_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return v_in.load[width=simd_width, alignment=align_of[dtype]()](
            (idx[1], idx[3], idx[2], idx[4])
        )

    @inline(.always)
    def mask_fn[simd_width: Int](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return mask.load[width=simd_width, alignment=align_of[dtype]()](idx)

    var kv_present_shape = cfg.build_shape_bshd[is_kv=True](
        cfg.seq_len, cfg.depth_dim
    )
    var kv_past_shape = cfg.build_shape[
        shape_rank=cfg.kv_cache_rank, is_kv=True
    ](cfg.prev_seq_len(), cfg.depth_dim)

    flash_attention_split_kv(
        input_k_fn,
        input_v_fn,
        input_k_cache_fn,
        input_v_cache_fn,
        mask_fn,
        q.as_imm(),
        Coord(kv_present_shape),
        Coord(kv_present_shape),
        Coord(kv_past_shape),
        Coord(kv_past_shape),
        mask.layout.shape_coord(),
        output.reshape(output.layout.shape_coord()),
        cfg.scale,
    )

    verify_output(output, ref_output, cfg)


def test_flash_attention_split_kv[dtype: DType]() raises:
    for kv_seq_len in range(1, 128):
        test_case_split_kv[dtype](
            TestCaseConfig(
                batch_dims=Index(1, 1),
                seq_len=1,
                kv_num_heads=1,
                kv_seq_len=kv_seq_len,
                depth_dim=1,
                scale=0.125,
            )
        )
    test_case_split_kv[dtype](
        TestCaseConfig(
            batch_dims=Index(1, 8),
            seq_len=1,
            kv_num_heads=8,
            kv_seq_len=503,
            depth_dim=128,
            scale=0.125,
        )
    )
    test_case_split_kv[dtype](
        TestCaseConfig(
            batch_dims=Index(1, 8),
            seq_len=1,
            kv_num_heads=2,
            kv_seq_len=503,
            depth_dim=128,
            scale=0.125,
        )
    )
    test_case_split_kv[dtype](
        TestCaseConfig(
            batch_dims=Index(5, 24),
            seq_len=23,
            kv_num_heads=8,
            kv_seq_len=57,
            depth_dim=128,
            scale=0.125,
        )
    )
    test_case_split_kv[dtype](
        TestCaseConfig(
            batch_dims=Index(2, 3),
            seq_len=128,
            kv_num_heads=3,
            kv_seq_len=128,
            depth_dim=63,
            scale=0.25,
        )
    )


def test_flash_attention_with_sinks[dtype: DType]() raises:
    """Test flash attention with and without sink weights."""
    print("Testing flash attention with sink weights...")

    # Simple test configuration
    var batch_size = 1
    var seq_len = 4
    var kv_seq_len = 8
    var num_heads = 2
    var depth_dim = 16
    var scale = Float32(0.125)

    seed(42)

    # Create test tensors in BSHD format
    var q_shape = Index(batch_size, seq_len, num_heads, depth_dim)
    var kv_shape = Index(batch_size, kv_seq_len, num_heads, depth_dim)
    var mask_shape = Index(batch_size, num_heads, seq_len, kv_seq_len)

    var q_buf = List[Scalar[dtype]]()
    var q = build_ndbuffer[dtype](q_buf, q_shape)
    var k_buf = List[Scalar[dtype]]()
    var k = build_ndbuffer[dtype](k_buf, kv_shape)
    var v_buf = List[Scalar[dtype]]()
    var v = build_ndbuffer[dtype](v_buf, kv_shape)
    var mask_buf = List[Scalar[dtype]]()
    var mask = build_ndbuffer[dtype](mask_buf, mask_shape)

    # Create sink weights (one per head)
    var sink_weights_shape = Index(num_heads)
    var sink_weights_buf = List[Scalar[dtype]]()
    var sink_weights_owner = build_ndbuffer[dtype](
        sink_weights_buf, sink_weights_shape
    )
    comptime assert sink_weights_owner.is_row_major
    var sink_weights = sink_weights_owner.reshape(Coord(Int64(num_heads)))

    # Fill sink weights with known values
    for i in range(num_heads):
        sink_weights[i] = Scalar[dtype](
            0.5 * Float64((i + 1))
        )  # 0.5, 1.0 for heads 0, 1

    # Test 1: Regular attention without sinks
    var output_no_sinks_buf = List[Scalar[dtype]]()
    var output_no_sinks = build_ndbuffer[dtype](output_no_sinks_buf, q_shape)
    var ref_output_no_sinks_buf = List[Scalar[dtype]]()
    var ref_output_no_sinks = build_ndbuffer[dtype](
        ref_output_no_sinks_buf, q_shape
    )

    # Compute reference without sinks
    reference_attention_bshd(q, k, v, mask, ref_output_no_sinks, scale)

    # Test flash attention without sinks
    @inline(.always)
    def input_k_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return k.load[width=simd_width, alignment=align_of[dtype]()](idx)

    @inline(.always)
    def input_v_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return v.load[width=simd_width, alignment=align_of[dtype]()](idx)

    @inline(.always)
    def mask_fn[simd_width: Int](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return mask.load[width=simd_width, alignment=align_of[dtype]()](idx)

    # Call without sink weights
    flash_attention(
        input_k_fn,
        input_v_fn,
        mask_fn,
        q.as_imm(),
        k.layout.shape_coord(),
        v.layout.shape_coord(),
        mask.layout.shape_coord(),
        output_no_sinks,
        scale,
    )

    # Verify no-sinks result
    var mismatches_no_sinks = 0
    for i in range(output_no_sinks.num_elements()):
        var coord = output_no_sinks.layout.idx2crd(i)
        if not isclose(
            output_no_sinks[coord],
            ref_output_no_sinks[coord],
            atol=1e-5,
            rtol=1e-4,
        ):
            if mismatches_no_sinks < 3:
                print(
                    t"No-sinks mismatch at {i} : {output_no_sinks[coord]} vs"
                    t" {ref_output_no_sinks[coord]}"
                )
            mismatches_no_sinks += 1

    if mismatches_no_sinks == 0:
        print("✓ Flash attention without sinks passed")
    else:
        print(
            "✗ Flash attention without sinks failed with",
            mismatches_no_sinks,
            "mismatches",
        )

    assert_equal(
        mismatches_no_sinks,
        0,
        "Flash attention without sinks differs from reference",
    )

    # Test 2: Attention with sinks
    var output_with_sinks_buf = List[Scalar[dtype]]()
    var output_with_sinks = build_ndbuffer[dtype](
        output_with_sinks_buf, q_shape
    )
    var ref_output_with_sinks_buf = List[Scalar[dtype]]()
    var ref_output_with_sinks = build_ndbuffer[dtype](
        ref_output_with_sinks_buf, q_shape
    )

    # Compute reference with sinks
    reference_attention_bshd_with_sinks(
        q,
        k,
        v,
        mask,
        sink_weights,
        ref_output_with_sinks,
        scale,
    )

    flash_attention(
        input_k_fn,
        input_v_fn,
        mask_fn,
        q.as_imm(),
        k.layout.shape_coord(),
        v.layout.shape_coord(),
        mask.layout.shape_coord(),
        output_with_sinks,
        scale,
        sink_weights=sink_weights.as_imm().as_unsafe_any_origin(),
    )

    # Verify sinks result
    var mismatches_with_sinks = 0
    for i in range(output_with_sinks.num_elements()):
        var coord = output_with_sinks.layout.idx2crd(i)
        if not isclose(
            output_with_sinks[coord],
            ref_output_with_sinks[coord],
            atol=1e-5,
            rtol=1e-4,
        ):
            if mismatches_with_sinks < 3:
                print(
                    t"With-sinks mismatch at {i} :"
                    t" {output_with_sinks[coord]} vs"
                    t" {ref_output_with_sinks[coord]}"
                )
            mismatches_with_sinks += 1

    if mismatches_with_sinks == 0:
        print("✓ Flash attention with sinks passed")
    else:
        print(
            "✗ Flash attention with sinks failed with",
            mismatches_with_sinks,
            "mismatches",
        )

    assert_equal(
        mismatches_with_sinks,
        0,
        "Flash attention with sinks differs from reference",
    )

    # The flash_attention call reads this list only through its address;
    # keep it alive past the call.
    _ = sink_weights_buf^


def test_flash_attention_causal_mask[dtype: DType]() raises:
    """Checks the `MHAMask` overload against an explicit causal mask, with KV
    extents passed as a `Coord` that mixes static and dynamic dims."""
    comptime kv_num_heads = 2
    comptime depth_dim = 32
    var cfg = TestCaseConfig(
        batch_dims=Index(2, 4),
        seq_len=5,
        kv_num_heads=kv_num_heads,
        kv_seq_len=12,
        depth_dim=depth_dim,
        scale=0.25,
    )
    seed(42)

    var q_shape = cfg.build_shape_bshd(cfg.seq_len, cfg.depth_dim)
    var kv_shape = cfg.build_shape_bshd[is_kv=True](
        cfg.kv_seq_len, cfg.depth_dim
    )
    comptime kv_static_shape = (
        UNKNOWN_VALUE,
        UNKNOWN_VALUE,
        kv_num_heads,
        depth_dim,
    )
    var q_buf = List[Scalar[dtype]]()
    var q = build_ndbuffer[dtype](q_buf, q_shape)
    var k_buf = List[Scalar[dtype]]()
    var k = build_ndbuffer[dtype, static_shape=kv_static_shape](k_buf, kv_shape)
    var v_buf = List[Scalar[dtype]]()
    var v = build_ndbuffer[dtype, static_shape=kv_static_shape](v_buf, kv_shape)
    var mask_buf = List[Scalar[dtype]]()
    var mask = build_ndbuffer[dtype](
        mask_buf, cfg.build_shape(cfg.seq_len, cfg.kv_seq_len)
    )
    var output_buf = List[Scalar[dtype]]()
    var output = build_ndbuffer[dtype](output_buf, q_shape)
    var ref_output_buf = List[Scalar[dtype]]()
    var ref_output = build_ndbuffer[dtype](ref_output_buf, q_shape)

    for i in range(mask.num_elements()):
        var crd = mask.layout.idx2crd(i)
        var q_pos = Int(crd[2]) + cfg.prev_seq_len()
        mask[crd] = 0 if q_pos >= Int(crd[3]) else MASK_VALUE

    reference_attention_bshd(q, k, v, mask, ref_output, cfg.scale)

    @inline(.always)
    def input_k_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return k.load[width=simd_width, alignment=align_of[dtype]()](idx)

    @inline(.always)
    def input_v_fn[
        simd_width: Int
    ](idx: Coord) {imm} -> SIMD[dtype, simd_width]:
        return v.load[width=simd_width, alignment=align_of[dtype]()](idx)

    flash_attention(
        input_k_fn,
        input_v_fn,
        q.as_imm(),
        k.layout.shape_coord(),
        v.layout.shape_coord(),
        output,
        CausalMask(),
        cfg.scale,
    )

    verify_output(output, ref_output, cfg)


def main() raises:
    test_flash_attention[.float32]()
    test_flash_attention_split_kv[.float32]()
    test_flash_attention_with_sinks[.float32]()
    test_flash_attention_causal_mask[.float32]()
