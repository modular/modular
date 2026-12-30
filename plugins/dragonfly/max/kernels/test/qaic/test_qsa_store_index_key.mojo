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
"""Differential test for `qsa_store_index_key_npu`, the QSA raw-key store.

A ragged batch of three sequences, each already holding `cache_lengths[b]`
keys from an earlier step (one starts fresh at 0, one continues a
decode-style prefix, one is empty), writes this step's raw keys into one
layer of a multi-layer pool through a shuffled page table. Checks:

- Every newly written row (plane 0, absolute position
  `cache_lengths[b] + i`) matches `x_k` exactly.
- Plane 1 and every other layer are never touched.
- Rows before `cache_lengths[b]` (an earlier step's keys) are left
  exactly as they were; the kernel only appends.
- Rows past this step's writes, anywhere in the allocated pages, are left
  exactly as they were too (no over-write past the written span).
- The deferred-KV launch (the pool as a `DeferredBuffer` the launch maps
  none of) writes the same bits as the pointer launch.

Head widths cover whole HVX vectors and a scalar tail.
"""

from std.math import ceildiv, sin
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.qsa import qsa_store_index_key_npu

comptime DTYPE = DType.float16
comptime PAGE_SIZE = 8
comptime POISON = Float32(-77.0)


def _fill_xk[
    head_dim: Int
](total_tokens: Int, dst: MutPointer[Scalar[DTYPE], _]):
    for i in range(total_tokens * head_dim):
        dst.unsafe_offset(i)[] = (
            sin(Float32(i + 1) * Float32(0.0417)) * Float32(0.6)
        ).cast[DTYPE]()


def run_case[
    head_dim: Int
](name: String, num_layers: Int, layer_idx: Int) raises -> Bool:
    # Sequence 2 is a zero-row ragged-batch entry (no cache yet, no tokens
    # this step either): no `x_k` row maps to it and it owns no pages.
    comptime batch = 3
    var cache_lengths = [5, 3, 0]
    var step_lens = [6, 4, 0]
    var total_tokens = step_lens[0] + step_lens[1] + step_lens[2]

    var max_pages = 0
    var total_pages = 0
    for b in range(batch):
        var pages_b = ceildiv(cache_lengths[b] + step_lens[b], PAGE_SIZE)
        max_pages = max(max_pages, pages_b)
        total_pages += pages_b

    var x_k = List(length=total_tokens * head_dim, fill=Scalar[DTYPE](0))
    _fill_xk[head_dim](total_tokens, x_k.unsafe_ptr())

    var row_offsets = List(length=batch + 1, fill=UInt32(0))
    row_offsets[0] = 0
    var cum = UInt32(0)
    for b in range(batch):
        cum += UInt32(step_lens[b])
        row_offsets[b + 1] = cum

    var cache_lengths_d = List(length=batch, fill=UInt32(0))
    for b in range(batch):
        cache_lengths_d[b] = UInt32(cache_lengths[b])

    # Pages assigned to each sequence in reverse global order, as the other
    # QSA tests do, so no two logical pages are physically adjacent.
    var lookup_table = List(length=batch * max_pages, fill=UInt32(0))
    var next_page = total_pages
    for b in range(batch):
        var pages_b = ceildiv(cache_lengths[b] + step_lens[b], PAGE_SIZE)
        for p in range(pages_b):
            next_page -= 1
            lookup_table[b * max_pages + p] = UInt32(next_page)

    # Pool: [pages, 2, layers, page_size, head_dim], fully poisoned.
    var pool_elems = total_pages * 2 * num_layers * PAGE_SIZE * head_dim
    var pool = List(length=pool_elems, fill=POISON.cast[DTYPE]())

    with DeviceContext.qaic() as ctx:
        var xk_d = ctx.enqueue_create_buffer[DTYPE](total_tokens * head_dim)
        var roff_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
        var clen_d = ctx.enqueue_create_buffer[.uint32](batch)
        var lut_d = ctx.enqueue_create_buffer[.uint32](batch * max_pages)
        var pool_d = ctx.enqueue_create_buffer[DTYPE](pool_elems)
        ctx.enqueue_copy(xk_d, x_k)
        ctx.enqueue_copy(roff_d, row_offsets)
        ctx.enqueue_copy(clen_d, cache_lengths_d)
        ctx.enqueue_copy(lut_d, lookup_table)
        ctx.enqueue_copy(pool_d, pool)

        qsa_store_index_key_npu[head_dim=head_dim](
            pool_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            xk_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total_tokens,
            PAGE_SIZE,
            max_pages,
            num_layers,
            layer_idx,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(pool, pool_d)
        ctx.synchronize()

        # The deferred-KV launch: the same step over a pool the launch maps
        # none of, into a freshly poisoned copy, must give the same bits.
        var pool_def = List(length=pool_elems, fill=POISON.cast[DTYPE]())
        ctx.enqueue_copy(pool_d, pool_def)
        ctx.synchronize()
        qsa_store_index_key_npu[head_dim=head_dim, deferred_kv=True](
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=pool_d.unsafe_ptr().as_unsafe_any_origin(),
                count=pool_elems,
            ),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            xk_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            total_tokens,
            PAGE_SIZE,
            max_pages,
            num_layers,
            layer_idx,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(pool_def, pool_d)
        ctx.synchronize()
        var deferred_mismatches = 0
        for i in range(pool_elems):
            if pool_def[i].to_bits() != pool[i].to_bits():
                deferred_mismatches += 1
        print(name, " deferred-vs-pointer mismatches=", deferred_mismatches)
        # This list's last use is an async copy; keep it alive past the sync.
        _ = pool_def^
        if deferred_mismatches != 0:
            return False

    var mismatches = 0
    # Every row of every page, plane, and layer is rebuilt from first
    # principles: written iff it is plane 0 of `layer_idx` and its absolute
    # position is in [cache_lengths[b], cache_lengths[b] + step_lens[b]) for
    # the sequence that owns that physical page, else untouched (poison).
    for b in range(batch):
        var pages_b = ceildiv(cache_lengths[b] + step_lens[b], PAGE_SIZE)
        for logical_page in range(pages_b):
            var physical_page = Int(lookup_table[b * max_pages + logical_page])
            for plane in range(2):
                for layer in range(num_layers):
                    for page_offset in range(PAGE_SIZE):
                        var abs_pos = logical_page * PAGE_SIZE + page_offset
                        var written = (
                            plane == 0
                            and layer == layer_idx
                            and abs_pos >= cache_lengths[b]
                            and abs_pos < cache_lengths[b] + step_lens[b]
                        )
                        var base = (
                            ((physical_page * 2 + plane) * num_layers + layer)
                            * PAGE_SIZE
                            + page_offset
                        ) * head_dim
                        var token = Int(row_offsets[b]) + (
                            abs_pos - cache_lengths[b]
                        )
                        for d in range(head_dim):
                            var got = Float32(pool[base + d])
                            var want = POISON
                            if written:
                                want = Float32(x_k[token * head_dim + d])
                            if got != want:
                                if mismatches < 8:
                                    print(
                                        name,
                                        ": mismatch at b=",
                                        b,
                                        "plane=",
                                        plane,
                                        "layer=",
                                        layer,
                                        "pos=",
                                        abs_pos,
                                        "d=",
                                        d,
                                        "got=",
                                        got,
                                        "want=",
                                        want,
                                    )
                                mismatches += 1

    print(name, " mismatches=", mismatches)

    # This list's last use is an async copy; keep it alive past the sync.
    _ = cache_lengths_d^
    return mismatches == 0


def main() raises:
    print("== test_qsa_store_index_key: QSA raw-key store ==")
    var ok = run_case[128]("head_dim_128_one_layer", 1, 0)
    ok = run_case[64]("head_dim_64_last_of_two_layers", 2, 1) and ok
    ok = run_case[256]("head_dim_256_middle_of_three_layers", 3, 1) and ok
    ok = run_case[96]("head_dim_96_scalar_tail", 2, 0) and ok
    print("==== summary:", "PASS" if ok else "FAIL", "====")
    if not ok:
        exit(1)
