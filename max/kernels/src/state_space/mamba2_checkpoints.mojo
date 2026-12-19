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

"""In-forward checkpoints of the Mamba-2 conv window and SSD state.

A checkpoint launch of `causal_conv1d_varlen_fwd` or
`mamba2_ssd_chunk_scan_varlen_fwd_inplace` also writes, for each requested
`(row b, slot c)`, the state row `b` would have left had its forward ended
after its first `t = checkpoint_tokens[b, c]` tokens into the pool row
`checkpoint_rows[layer, b, c]` (see
`max.nn._graph_ops.state_space.checkpoints`). Both tables are dense: the
tokens `[batch, C]`, the rows the leaf's whole `[num_layers, batch, C]`
table, read at the op's layer row so no per-layer slice is materialized.

The kernels take the two tables by address (0 for a plain launch) with `C`
and the layer, the `Checkpoints` fields.
"""

from std.sys import llvm_intrinsic

from state_space.row_rule import commit_len, is_prefill_row

comptime MAX_CHECKPOINTS = 4
"""The most checkpoint slots per row a launch takes."""


@fieldwise_init
struct Checkpoints(TrivialRegisterPassable):
    """The checkpoint operands of one launch, by address.

    `slots` is `C`, 0 for a plain launch, which reads neither table.
    """

    var slots: Int
    var layer: Int
    var batch: Int
    var tokens_addr: Int
    var rows_addr: Int

    @staticmethod
    def none() -> Self:
        """No checkpoints: a plain launch."""
        return Self(0, 0, 0, 0, 0)

    @always_inline
    def token(self, b: Int, c: Int) -> Int:
        """The `t` of row `b`'s slot `c`, or -1."""
        return Int(
            Pointer[Int32, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=self.tokens_addr
            ).unsafe_offset(b * self.slots + c)[]
        )

    @always_inline
    def row(self, b: Int, c: Int) -> Int:
        """The pool row that takes row `b`'s slot `c`."""
        return Int(
            Pointer[UInt32, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=self.rows_addr
            ).unsafe_offset((self.layer * self.batch + b) * self.slots + c)[]
        )

    @staticmethod
    @always_inline
    def _step(prev: Int, t: Int, bound: Int) -> Int:
        """One slot of the walk `ok` and `pair_ok` share.

        `prev` is the last used slot's `t`, 0 before any, -1 after an unused
        slot and -2 once the row broke the rule. Returns the next `prev`.
        """
        if prev == -2:
            return -2
        if t == -1:
            return -1
        if prev == -1 or t <= prev or t >= bound:
            return -2
        return t

    @always_inline
    def ok(self, b: Int, bound: Int) -> Bool:
        """Whether row `b`'s tokens are well formed: each used slot
        `0 < t < bound` and after the previous one, unused slots (-1) last."""
        var prev = 0
        for c in range(self.slots):
            prev = Checkpoints._step(prev, self.token(b, c), bound)
        return prev != -2

    @always_inline
    def pair(self, b: Int) -> SIMD[DType.int32, 2]:
        """Row `b`'s tokens as one load, for `slots == 2`: a kernel issues it
        early and checks it late (`pair_ok`), off its critical path."""
        return (
            Pointer[Int32, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=self.tokens_addr
            )
            .unsafe_offset(b * 2)
            .unsafe_load[width=2, alignment=8](0)
        )

    @staticmethod
    @always_inline
    def pair_ok(tokens: SIMD[DType.int32, 2], bound: Int) -> Bool:
        """`ok` for a row of two slots, on its tokens."""
        var prev = Checkpoints._step(0, Int(tokens[0]), bound)
        return Checkpoints._step(prev, Int(tokens[1]), bound) != -2

    def check_late(self, b: Int, bound: Int, tokens: SIMD[DType.int32, 2]):
        """`check` from tokens a kernel loaded early (`pair`) when the row has
        two slots, so the check's loads stay off the row's critical path; it
        reads the tokens itself otherwise."""
        if self.slots == 2:
            if not Checkpoints.pair_ok(tokens, bound):
                llvm_intrinsic["llvm.trap", NoneType]()
        else:
            self.check(b, bound)

    def check(self, b: Int, bound: Int):
        """Traps unless row `b`'s tokens are well formed, since a requested
        checkpoint must never go unwritten silently.

        A bare trap, with no report: a `print` costs register and instruction
        budget in every kernel that holds it, even when never taken.
        """
        if not self.ok(b, bound):
            llvm_intrinsic["llvm.trap", NoneType]()


@always_inline
def checkpoint_bound(row_len: Int, num_draft_tokens: Int) -> Int:
    """The tokens a row's checkpoints lie strictly inside.

    A prefill row's real tokens (its tokens before a mixed verify's
    placeholder drafts); 0 for a decode or verify row, which takes none.
    """
    if is_prefill_row(row_len, num_draft_tokens):
        return commit_len(row_len, num_draft_tokens)
    return 0
