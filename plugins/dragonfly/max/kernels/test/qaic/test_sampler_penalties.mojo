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
# Device tests of the stock kernels behind `sampler.apply_penalties`,
# `sampler.update_frequency_data` and
# `sampler.apply_packed_bitmask_with_penalties`. Dragonfly has no kernels of its
# own for these ops, so each test runs the stock kernel on the device and
# compares every element with the same kernel on the host.
from layout import TileTensor, row_major
from max.gpu.host import DeviceBuffer
from nn.gather_scatter import apply_packed_bitmask
from nn.sampling.sampling import (
    apply_masked_penalties_to_logits,
    apply_penalties_to_logits,
    update_frequency_data,
)
from qaic_max import DeviceContext  # extend DeviceContext
from std.math import ceildiv
from std.memory import bitcast
from std.sys import exit
from std.utils.numerics import neg_inf

# Entries each row of the frequency data can hold, padding included.
comptime _ROW_ENTRIES = 24
comptime _PADDING = Int32(-1)


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def to_device[
    dtype: DType
](ctx: DeviceContext, host: List[Scalar[dtype]]) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](len(host))
    ctx.enqueue_copy(buffer, host.unsafe_ptr())
    return buffer^


def fill_frequency_data(
    mut data: List[Int32], mut offsets: List[UInt32], rows: Int, vocab: Int
):
    """Fills `[rows * _ROW_ENTRIES, 2]` entries of `[token, count]`.

    A row holds each of its tokens once, and padding after them. Of every five
    rows, the second is full, the third is all padding and the others are
    partly filled, so three rows are enough to cover the two ends.
    """
    for r in range(rows):
        offsets[r] = UInt32(r * _ROW_ENTRIES)
        var used = (r * 5 + 3) % (_ROW_ENTRIES + 1)
        if r % 5 == 1:
            used = _ROW_ENTRIES
        elif r % 5 == 2:
            used = 0
        for j in range(_ROW_ENTRIES):
            var e = r * _ROW_ENTRIES + j
            if j < used:
                # 37 has no factor in common with the test vocabularies, so
                # the tokens of a row are distinct.
                data[2 * e] = Int32((r * 17 + j * 37) % vocab)
                data[2 * e + 1] = Int32(1 + (j % 5))
            else:
                data[2 * e] = _PADDING
                data[2 * e + 1] = 0
    offsets[rows] = UInt32(rows * _ROW_ENTRIES)


def fill_logits[
    dtype: DType
](mut logits: List[Scalar[dtype]], mut rng: Rng, excluded_every: Int):
    """Fills logits in [-4, 4), with `-inf` at every `excluded_every`-th
    position when it is not zero."""
    for i in range(len(logits)):
        var value = Scalar[dtype](rng.next_unit() * Float32(8.0) - Float32(4.0))
        if excluded_every > 0 and i % excluded_every == 0:
            value = neg_inf[dtype]()
        logits[i] = value


def count_mismatches[
    dtype: DType
](
    label: String, got: List[Scalar[dtype]], expected: List[Scalar[dtype]]
) -> Int:
    var mismatches = 0
    for i in range(len(expected)):
        if got[i] != expected[i]:
            if mismatches < 5:
                print(
                    label, ": [", i, "] = ", got[i], ", expected ", expected[i]
                )
            mismatches += 1
    return mismatches


def count_changed[
    dtype: DType
](after: List[Scalar[dtype]], before: List[Scalar[dtype]]) -> Int:
    var changed = 0
    for i in range(len(before)):
        if after[i] != before[i]:
            changed += 1
    return changed


def report(label: String, mismatches: Int, changed: Int) raises:
    print(label, ": mismatches=", mismatches, " changed=", changed)
    if mismatches != 0:
        raise Error(label, ": the device differs from the host")
    # A kernel that does nothing on both sides would also match.
    if changed == 0:
        raise Error(label, ": the kernel changed nothing")


def test_apply_penalties[
    dtype: DType, rows: Int, vocab: Int
](label: String) raises:
    comptime entries = rows * _ROW_ENTRIES
    var rng = Rng(s=0x9E3779B9)
    var logits = List[Scalar[dtype]](length=rows * vocab, fill=0)
    fill_logits(logits, rng, 0)
    var data = List[Int32](length=entries * 2, fill=0)
    var offsets = List[UInt32](length=rows + 1, fill=0)
    fill_frequency_data(data, offsets, rows, vocab)

    # Row 0 has the API's defaults, which the kernel skips. The others use
    # each penalty alone, then together, with both signs.
    var frequency = List[Float32](length=rows, fill=0)
    var presence = List[Float32](length=rows, fill=0)
    var repetition = List[Float32](length=rows, fill=1)
    for r in range(rows):
        if r % 5 == 1:
            repetition[r] = 1.3
        elif r % 5 == 2:
            frequency[r] = 0.5
        elif r % 5 == 3:
            presence[r] = -0.75
        elif r % 5 == 4:
            repetition[r] = 0.8
            frequency[r] = -0.25
            presence[r] = 1.5

    var before = logits.copy()
    var expected = logits.copy()
    apply_penalties_to_logits(
        TileTensor(expected.unsafe_ptr(), row_major[rows, vocab]()),
        TileTensor(data.unsafe_ptr(), row_major[entries, 2]()).as_imm(),
        TileTensor(offsets.unsafe_ptr(), row_major[rows + 1]()).as_imm(),
        TileTensor(frequency.unsafe_ptr(), row_major[rows]()).as_imm(),
        TileTensor(presence.unsafe_ptr(), row_major[rows]()).as_imm(),
        TileTensor(repetition.unsafe_ptr(), row_major[rows]()).as_imm(),
        DeviceContext.cpu(),
    )

    with DeviceContext.qaic() as ctx:
        var logits_dev = to_device(ctx, logits)
        var data_dev = to_device(ctx, data)
        var offsets_dev = to_device(ctx, offsets)
        var frequency_dev = to_device(ctx, frequency)
        var presence_dev = to_device(ctx, presence)
        var repetition_dev = to_device(ctx, repetition)
        apply_penalties_to_logits(
            TileTensor(logits_dev, row_major[rows, vocab]()),
            TileTensor(data_dev, row_major[entries, 2]()).as_imm(),
            TileTensor(offsets_dev, row_major[rows + 1]()).as_imm(),
            TileTensor(frequency_dev, row_major[rows]()).as_imm(),
            TileTensor(presence_dev, row_major[rows]()).as_imm(),
            TileTensor(repetition_dev, row_major[rows]()).as_imm(),
            ctx,
        )
        ctx.enqueue_copy(logits.unsafe_ptr(), logits_dev)
        ctx.synchronize()

    report(
        label,
        count_mismatches(label, logits, expected),
        count_changed(expected, before),
    )


def test_update_frequency_data[rows: Int, vocab: Int](label: String) raises:
    comptime entries = rows * _ROW_ENTRIES
    comptime steps = 3
    var data = List[Int32](length=entries * 2, fill=0)
    var offsets = List[UInt32](length=rows + 1, fill=0)
    fill_frequency_data(data, offsets, rows, vocab)

    # Each step gives every row one token. By step, a row gets its first
    # token again, a token it does not hold, and that new token again. The
    # full row has no room for the new token and the empty row starts from
    # padding only.
    var new_tokens = List[List[Int64]]()
    for step in range(steps):
        var tokens = List[Int64](length=rows, fill=0)
        for r in range(rows):
            if step == 0:
                tokens[r] = Int64((r * 17) % vocab)
            else:
                tokens[r] = Int64((r * 17 + 11) % vocab)
        new_tokens.append(tokens^)

    var before = data.copy()
    var expected = data.copy()
    for step in range(steps):
        update_frequency_data(
            TileTensor(expected.unsafe_ptr(), row_major[entries, 2]()),
            TileTensor(offsets.unsafe_ptr(), row_major[rows + 1]()).as_imm(),
            TileTensor(
                new_tokens[step].unsafe_ptr(), row_major[rows]()
            ).as_imm(),
            DeviceContext.cpu(),
        )

    with DeviceContext.qaic() as ctx:
        var data_dev = to_device(ctx, data)
        var offsets_dev = to_device(ctx, offsets)
        for step in range(steps):
            var tokens_dev = to_device(ctx, new_tokens[step])
            update_frequency_data(
                TileTensor(data_dev, row_major[entries, 2]()),
                TileTensor(offsets_dev, row_major[rows + 1]()).as_imm(),
                TileTensor(tokens_dev, row_major[rows]()).as_imm(),
                ctx,
            )
            ctx.synchronize()
        ctx.enqueue_copy(data.unsafe_ptr(), data_dev)
        ctx.synchronize()

    report(
        label,
        count_mismatches(label, data, expected),
        count_changed(expected, before),
    )


def test_packed_bitmask_with_penalties[
    dtype: DType, rows: Int, vocab: Int
](label: String) raises:
    """Runs the two kernels `sampler.apply_packed_bitmask_with_penalties`
    calls, in the op's order."""
    comptime entries = rows * _ROW_ENTRIES
    comptime words = ceildiv(vocab, 32)
    comptime fill_value = Scalar[dtype](-10000.0)
    var rng = Rng(s=0x51ED270B)
    var logits = List[Scalar[dtype]](length=rows * vocab, fill=0)
    # The mask must leave a `-inf` logit as it is.
    fill_logits(logits, rng, 13)
    var packed = List[Int32](length=rows * words, fill=0)
    for i in range(rows * words):
        packed[i] = Int32(
            bitcast[DType.int32, 1](SIMD[DType.uint32, 1](rng.next_u32()))
        )
    # The last row allows no token.
    for w in range(words):
        packed[(rows - 1) * words + w] = 0
    var data = List[Int32](length=entries * 2, fill=0)
    var offsets = List[UInt32](length=rows + 1, fill=0)
    fill_frequency_data(data, offsets, rows, vocab)
    var frequency = List[Float32](length=rows, fill=0)
    var presence = List[Float32](length=rows, fill=0)
    for r in range(rows):
        if r % 3 == 1:
            frequency[r] = 0.5
            presence[r] = 0.25
        elif r % 3 == 2:
            # A negative penalty must not raise a masked token.
            presence[r] = -2.0

    var masked_only = List[Scalar[dtype]](length=rows * vocab, fill=0)
    var expected = List[Scalar[dtype]](length=rows * vocab, fill=0)
    apply_packed_bitmask(
        TileTensor(masked_only.unsafe_ptr(), row_major[rows, vocab]()),
        TileTensor(logits.unsafe_ptr(), row_major[rows, vocab]()).as_imm(),
        TileTensor(packed.unsafe_ptr(), row_major[rows, words]()).as_imm(),
        fill_value,
        DeviceContext.cpu(),
    )
    apply_packed_bitmask(
        TileTensor(expected.unsafe_ptr(), row_major[rows, vocab]()),
        TileTensor(logits.unsafe_ptr(), row_major[rows, vocab]()).as_imm(),
        TileTensor(packed.unsafe_ptr(), row_major[rows, words]()).as_imm(),
        fill_value,
        DeviceContext.cpu(),
    )
    apply_masked_penalties_to_logits(
        TileTensor(expected.unsafe_ptr(), row_major[rows, vocab]()),
        TileTensor(packed.unsafe_ptr(), row_major[rows, words]()).as_imm(),
        TileTensor(data.unsafe_ptr(), row_major[entries, 2]()).as_imm(),
        TileTensor(offsets.unsafe_ptr(), row_major[rows + 1]()).as_imm(),
        TileTensor(frequency.unsafe_ptr(), row_major[rows]()).as_imm(),
        TileTensor(presence.unsafe_ptr(), row_major[rows]()).as_imm(),
        DeviceContext.cpu(),
    )

    # A value neither kernel writes, so an element the device skipped is a
    # mismatch.
    var output = List[Scalar[dtype]](length=rows * vocab, fill=77)
    with DeviceContext.qaic() as ctx:
        var output_dev = to_device(ctx, output)
        var logits_dev = to_device(ctx, logits)
        var packed_dev = to_device(ctx, packed)
        var data_dev = to_device(ctx, data)
        var offsets_dev = to_device(ctx, offsets)
        var frequency_dev = to_device(ctx, frequency)
        var presence_dev = to_device(ctx, presence)
        apply_packed_bitmask(
            TileTensor(output_dev, row_major[rows, vocab]()),
            TileTensor(logits_dev, row_major[rows, vocab]()).as_imm(),
            TileTensor(packed_dev, row_major[rows, words]()).as_imm(),
            fill_value,
            ctx,
        )
        apply_masked_penalties_to_logits(
            TileTensor(output_dev, row_major[rows, vocab]()),
            TileTensor(packed_dev, row_major[rows, words]()).as_imm(),
            TileTensor(data_dev, row_major[entries, 2]()).as_imm(),
            TileTensor(offsets_dev, row_major[rows + 1]()).as_imm(),
            TileTensor(frequency_dev, row_major[rows]()).as_imm(),
            TileTensor(presence_dev, row_major[rows]()).as_imm(),
            ctx,
        )
        ctx.enqueue_copy(output.unsafe_ptr(), output_dev)
        ctx.synchronize()

    report(
        label,
        count_mismatches(label, output, expected),
        # Counts the penalties alone: the mask changes most of the logits.
        count_changed(expected, masked_only),
    )


def main() raises:
    var failures = 0
    try:
        test_apply_penalties[.float32, 10, 1031]("apply_penalties f32")
    except e:
        print("FAIL ", e)
        failures += 1
    try:
        test_apply_penalties[.float16, 10, 1031]("apply_penalties f16")
    except e:
        print("FAIL ", e)
        failures += 1
    try:
        test_apply_penalties[.float16, 3, 262144]("apply_penalties f16 large")
    except e:
        print("FAIL ", e)
        failures += 1
    try:
        test_update_frequency_data[10, 1031]("update_frequency_data")
    except e:
        print("FAIL ", e)
        failures += 1
    try:
        test_packed_bitmask_with_penalties[.float32, 6, 1031](
            "packed_bitmask_with_penalties f32"
        )
    except e:
        print("FAIL ", e)
        failures += 1
    try:
        test_packed_bitmask_with_penalties[.float16, 6, 1031](
            "packed_bitmask_with_penalties f16"
        )
    except e:
        print("FAIL ", e)
        failures += 1
    try:
        test_packed_bitmask_with_penalties[.float16, 3, 262144](
            "packed_bitmask_with_penalties f16 large"
        )
    except e:
        print("FAIL ", e)
        failures += 1
    if failures != 0:
        print(failures, " case(s) failed")
        exit(1)
    print("PASS")
