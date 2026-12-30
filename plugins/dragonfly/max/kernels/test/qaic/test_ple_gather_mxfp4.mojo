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

"""Device gate for `mo.ple.gather.mxfp4` (`qaic.ple.gather.ple_gather_mxfp4`).

The table is packed on the host exactly as the checkpoint converter's
`pack_rows` does: per row, `K // 32` raw E8M0 scale bytes, then `K // 2` nibble-packed
E2M1 codes (low nibble = even column, high nibble = odd column). The expected
output is decoded on the host with the 16-entry OCP E2M1 table
{0, .5, 1, 1.5, 2, 3, 4, 6} (code bit 3 = sign) times 2**(scale_byte - 127),
the same decode as the host-side `dequantize_mxfp4`.

Every product is a small power of two times a 1-bit-mantissa value, so it is
exact in fp16 and the comparison is exact (`-0.0 == 0.0`, as code 8 is -0).
Covered: all 16 codes at both nibble positions (code = (7 * k + row) & 15 over
16 rows), scales 2**-7, 2**-2, 2**-1, 1 and 2**3 rotating across rows and
blocks (so a row has different scales per block and neighbouring rows differ),
K = 32, 64 and 256, and an index list with the first and last row, repeats and
an out-of-order tail. Also K = 96, 160 with 1 to 65536 indices, ragged across
the workers' row quanta. The output is pre-filled with a poison value so a row
the kernel skips fails.

Run with:
  ./bazelw test --config=local-ai100 --test_output=errors \\
    //plugins/dragonfly/max/kernels/test/qaic:test_ple_gather_mxfp4.mojo.test
"""

from std.testing import assert_true

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ple.gather import (
    ple_gather_mxfp4,
    ple_mxfp4_bytes_per_row,
)

comptime _ROWS = 16


def _e2m1_value(code: Int) -> Float32:
    """OCP E2M1: bit 3 sign, bits 2:1 exponent (bias 1), bit 0 mantissa."""
    var m = code & 7
    var mag = Float32(0)
    if m == 1:
        mag = 0.5
    elif m == 2:
        mag = 1.0
    elif m == 3:
        mag = 1.5
    elif m == 4:
        mag = 2.0
    elif m == 5:
        mag = 3.0
    elif m == 6:
        mag = 4.0
    elif m == 7:
        mag = 6.0
    return -mag if (code & 8) != 0 else mag


def _pow2(e: Int) -> Float32:
    var v = Float32(1)
    for _ in range(abs(e)):
        v = v * 2 if e > 0 else v / 2
    return v


def _code(row: Int, k: Int) -> Int:
    return (7 * k + row) & 15


def _scale_byte(row: Int, block: Int) -> Int:
    # E8M0 bytes for 2**0, 2**-1, 2**-2, 2**3, 2**-7.
    var i = (row + block) % 5
    if i == 0:
        return 127
    if i == 1:
        return 126
    if i == 2:
        return 125
    if i == 3:
        return 130
    return 120


def _check[K: Int](ids: List[Int32]) raises:
    comptime row_bytes = ple_mxfp4_bytes_per_row(K)
    comptime n_blocks = K // 32
    var n = len(ids)

    # Host pack, mirroring `convert_fp16_to_mxfp4.pack_rows`.
    var table_h = List(length=_ROWS * row_bytes, fill=UInt8(0))
    for r in range(_ROWS):
        for b in range(n_blocks):
            table_h[r * row_bytes + b] = UInt8(_scale_byte(r, b))
        for j in range(K // 2):
            var even = _code(r, 2 * j) & 0xF
            var odd = _code(r, 2 * j + 1) & 0xF
            table_h[r * row_bytes + n_blocks + j] = UInt8(even | (odd << 4))

    var ids_h = List(length=n, fill=Int32(0))
    var want = List(length=n * K, fill=Float16(0))
    for i in range(n):
        ids_h[i] = ids[i]
        var r = Int(ids[i])
        for k in range(K):
            var s = _pow2(_scale_byte(r, k // 32) - 127)
            want[i * K + k] = Float16(_e2m1_value(_code(r, k)) * s)
    var got = List(length=n * K, fill=Float16(0))
    var poison = List(length=n * K, fill=Float16(7))

    with DeviceContext.qaic() as ctx:
        var table_d = ctx.enqueue_create_buffer[.uint8](_ROWS * row_bytes)
        var ids_d = ctx.enqueue_create_buffer[.int32](n)
        var out_d = ctx.enqueue_create_buffer[.float16](n * K)
        ctx.enqueue_copy(table_d, table_h)
        ctx.enqueue_copy(ids_d, ids_h)
        ctx.enqueue_copy(out_d, poison)
        ctx.synchronize()
        ple_gather_mxfp4[K=K](
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            table_d.unsafe_ptr().as_unsafe_any_origin(),
            ids_d.unsafe_ptr().as_unsafe_any_origin(),
            n,
            _ROWS,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, out_d)
        ctx.synchronize()

    var bad = 0
    for i in range(n * K):
        if got[i] != want[i]:
            if bad < 5:
                print(
                    "  mismatch idx=", i // K, "col=", i % K,
                    "got=", got[i], "want=", want[i],
                )  # fmt: skip
            bad += 1
    print("K=", K, "indices=", n, "-> mismatches:", bad)
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = table_h^
    _ = ids_h^
    _ = poison^
    assert_true(bad == 0, String("K=", K, ": ", bad, " elements differ"))


def _ids_for(n: Int, rows: Int) -> List[Int32]:
    """`n` row ids over `rows` rows: repeats, first/last row, out-of-order
    tail, deterministic pseudo-random fill."""
    var ids: List[Int32] = []
    if n >= 1:
        ids.append(Int32(0))
    if n >= 2:
        ids.append(Int32(rows - 1))
    if n >= 3:
        ids.append(Int32(rows - 1))
    if n >= 4:
        ids.append(Int32(0))
    var i = 0
    while len(ids) < n:
        ids.append(Int32((i * 2654435761 + 12345) % rows))
        i += 1
    return ids^


def main() raises:
    var ids: List[Int32] = [0, 15, 3, 3, 7, 0, 12, 1]
    _check[32](ids)
    _check[64](ids)
    _check[256](ids)
    # The real row width (160) plus the worker-dealing shapes: 1, 2, 16,
    # 8192, 8193 (ragged, not a row-quantum multiple) and 65536 indices
    # over the 16-row table, with repeats.
    _check[160](_ids_for(1, _ROWS))
    _check[160](_ids_for(2, _ROWS))
    _check[160](_ids_for(16, _ROWS))
    _check[160](_ids_for(8192, _ROWS))
    _check[160](_ids_for(8193, _ROWS))
    _check[160](_ids_for(65536, _ROWS))
    _check[32](_ids_for(8192, _ROWS))
    _check[96](_ids_for(16, _ROWS))
    _check[64](_ids_for(8192, _ROWS))
    print("All PLE MXFP4 gather tests passed.")
