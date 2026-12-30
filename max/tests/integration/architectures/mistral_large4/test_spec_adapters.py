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
"""The Mistral Large 4 DSpark proposer's block boundary.

The block driver lays a block out request-major, ``block_size`` rows per
request, and fills the rows past each anchor with the proposer's
``mask_token_id``. Mistral Large 4's drafter has no mask token -- its rows past
the anchor are the checkpoint's trained ``backbone.mask_embedding`` parameters
-- so the value the proposer reports there is a placeholder drawn from the
model's own vocabulary. A placeholder is only safe while nothing reads it, and
what makes that true is structural: :func:`block_anchors` takes column 0 alone,
and the proposer embeds *that* through the target's token embedding rather than
the block. Both are pinned here, on eager CPU tensors, with a stub target and
drafter: the filler id never becomes an embedding row. The other half of that
boundary -- the pack and unpack between the proposer's two block phases -- is
pinned here too, on a two-rank mesh where the halves are told apart. So is the
boundary's other exit: the head hands the engine int64 tokens even though the
chain drafts in int32 for its own gather.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.mistral_large4_modulev3.mistral_large4 import (
    MistralLarge4,
    MistralLarge4TextModel,
)
from max.pipelines.architectures.mistral_large4_modulev3.modules import (
    MistralLarge4Decoder,
)
from max.pipelines.architectures.mistral_large4_modulev3.spec_adapters import (
    MASK_TOKEN_ID,
    DSparkMistralLarge4Proposer,
    MistralLarge4BlockTarget,
    block_anchors,
    verify,
)
from max.tensor import Tensor
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import DeviceMesh

BATCH = 2
"""Requests in the batch: two blocks of ``DEPTH`` rows each."""

DEPTH = 3
"""The drafter's block width, the deployment's ``--num-speculative-tokens``."""

HIDDEN = 4
"""The embedding width: the test reads shapes and ids, so it stays small."""

ANCHORS = [5, 11]
"""The tokens each block commits, one per request."""

_MESH = DeviceMesh((CPU(),), (1,), ("tp",))

_TP2 = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
"""Two ranks, so a packed block's two halves are told apart by their values."""


def _tensor(array: np.ndarray[Any, Any]) -> Tensor:
    return Tensor(torch.from_numpy(array), device=CPU())


def _block_ids() -> np.ndarray[Any, Any]:
    """The driver's flattened block: each anchor, then its filler rows."""
    rows = [[anchor, MASK_TOKEN_ID, MASK_TOKEN_ID] for anchor in ANCHORS]
    return np.array(rows, dtype=np.int64).reshape(-1)


class _RecordingEmbedding:
    """The target's token embedding, recording the ids it is asked for."""

    def __init__(self) -> None:
        self.looked_up: list[Tensor] = []

    def __call__(self, ids: Tensor) -> Tensor:
        self.looked_up.append(ids)
        # One row per id, so a filler row would show up in what the drafter
        # receives. Built as graph ops: the ambient realization context
        # rejects a value read while it is still open.
        rows = F.cast(ids, DType.float32).reshape([ids.shape[0], 1])
        return F.broadcast_to(rows, [ids.shape[0], HIDDEN])


def test_block_anchors_reads_only_the_blocks_first_row() -> None:
    """Column 0 of the request-major block, and nothing else."""
    with ensure_context():
        anchors = block_anchors(_tensor(_block_ids()), DEPTH)
    assert anchors.to_numpy().tolist() == ANCHORS


def test_the_mask_token_is_inert() -> None:
    """The proposer embeds the anchors, never a block's filler rows.

    ``embed_block`` runs the target's own token embedding over the anchors --
    one row per request, not one per block row -- and hands the drafter the
    block built from them. A filler id reaching that lookup would be a real
    token of the vocabulary, and would change the draft.
    """
    rows_seen: list[Tensor] = []

    def block_from_anchors(embeds: Tensor) -> Tensor:
        rows_seen.append(embeds)
        return embeds

    with ensure_context():
        embedding = _RecordingEmbedding()
        target = SimpleNamespace(
            config=SimpleNamespace(mesh=_MESH),
            language_model=SimpleNamespace(tok_embeddings=embedding),
        )
        proposer = DSparkMistralLarge4Proposer(
            cast(Any, SimpleNamespace(block_from_anchors=block_from_anchors)),
            cast(Any, target),
            block_size=DEPTH,
        )
        embeds = proposer.embed_block(cast(Any, None), _tensor(_block_ids()))

    # One lookup, of the anchors alone: no filler id is in it, and its row
    # count is the batch's rather than the block's.
    assert [rows.to_numpy().tolist() for rows in embedding.looked_up] == [
        ANCHORS
    ]
    # The block crosses to the block forward as one packed per-rank list, so
    # on this one-device mesh it is the anchors and then the rows.
    anchors, _ = embeds
    assert anchors.to_numpy().tolist() == ANCHORS
    # The drafter's block rows are the embeddings of those anchors, so the
    # filler id reached no table on the way either.
    (embedded,) = rows_seen
    np.testing.assert_array_equal(
        embedded.to_numpy()[:, 0], np.array(ANCHORS, np.float32)
    )


def test_the_mask_token_is_a_real_id() -> None:
    """The placeholder is an ordinary vocabulary entry, which is why it matters.

    The checkpoint declares no mask token of its own, so the placeholder has to
    be a value the block driver can lay out. Keeping it inside the vocabulary
    is what makes an accidental lookup an ordinary token rather than an
    out-of-range id -- which is why the inertness above is a correctness
    property and not a bounds check.
    """
    assert 0 <= MASK_TOKEN_ID < 204_800


def test_forward_block_takes_the_first_half_as_anchors_and_the_second_as_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The block forward splits the packed block in ``embed_block``'s order.

    ``embed_block`` packs one per-rank list of anchors and then one of embedded
    rows, and the driver threads the result through as a single opaque value.
    A flipped or offset split would score the drafter's rows against the wrong
    half, so the two are given distinct contents on a two-rank mesh and read
    back where the block forward hands them over.
    """
    anchors = [_tensor(np.array([anchor], np.int32)) for anchor in ANCHORS]
    rows = [
        _tensor(np.full((BATCH * DEPTH, HIDDEN), fill, np.float32))
        for fill in (1.0, 2.0)
    ]
    handed_over: list[tuple[Tensor, Tensor]] = []

    def forward_block_paged(
        block_input: Tensor,
        anchor_ids: Tensor,
        anchor_positions: Tensor,
        kv: object,
        head: object,
    ) -> tuple[Tensor, Tensor]:
        handed_over.append((anchor_ids, block_input))
        return _tensor(np.zeros((BATCH, HIDDEN), np.float32)), _tensor(
            np.zeros((BATCH, DEPTH), np.int32)
        )

    with ensure_context():
        proposer = DSparkMistralLarge4Proposer(
            cast(Any, SimpleNamespace(forward_block_paged=forward_block_paged)),
            cast(
                Any,
                SimpleNamespace(
                    config=SimpleNamespace(mesh=_TP2),
                    # ``_draft_block`` reads the target's LM head and hands it
                    # to the drafter; nothing here scores through it.
                    language_model=SimpleNamespace(lm_head=None),
                ),
            ),
            block_size=DEPTH,
        )
        # The leaf is the block's cache, which the split does not touch: only
        # its lengths are read, for the row positions.
        monkeypatch.setattr(
            proposer,
            "_leaf",
            lambda caches: SimpleNamespace(
                cache_lengths=_tensor(np.array([2], np.int32))
            ),
        )
        proposer.forward_block(
            cast(Any, SimpleNamespace(n_devs=2)),
            [*anchors, *rows],
            [],
            cast(Any, []),
        )

    ((anchor_ids, block_input),) = handed_over
    assert [shard.to_numpy().tolist() for shard in anchor_ids.local_shards] == [
        [anchor] for anchor in ANCHORS
    ]
    assert [
        shard.to_numpy().tolist() for shard in block_input.local_shards
    ] == [
        [[1.0] * HIDDEN] * (BATCH * DEPTH),
        [[2.0] * HIDDEN] * (BATCH * DEPTH),
    ]


def test_the_head_leaves_the_block_as_int32_drafts() -> None:
    """The head returns the block as the chain drafted it, in int32.

    The chain's own tokens are int32 -- the Markov gather indexes with the
    token it drafted -- and draft tokens leave the graph as int32, so the head
    adds no cast of its own.
    """
    # One rank's graph value: the whole block, flattened request-major.
    drafts = np.arange(BATCH * DEPTH, dtype=np.int32)
    proposer = DSparkMistralLarge4Proposer(
        cast(Any, SimpleNamespace()),
        cast(Any, SimpleNamespace(config=SimpleNamespace(mesh=_MESH))),
        block_size=DEPTH,
    )
    with ensure_context():
        # The logits half is unread: the block's tokens are the drafter's own.
        head_tokens = proposer.head(
            cast(Any, SimpleNamespace(num_draft_seqs=BATCH)),
            ([], [_tensor(drafts)]),
            cast(Any, None),
            cast(Any, None),
        )

    assert head_tokens.dtype == DType.int32
    assert list(head_tokens.shape) == [BATCH, DEPTH]
    np.testing.assert_array_equal(
        head_tokens.to_numpy(), drafts.reshape(BATCH, DEPTH)
    )


def test_forward_block_refuses_a_packed_block_of_the_wrong_length() -> None:
    """A pack that is not two per-rank lists fails at the split, not later.

    The rank count is the batch's, so the halves are that many values each. A
    pack that lost or gained one would otherwise pair the anchors of one rank
    with the rows of another, which compiles into a graph that drafts wrong.
    """
    proposer = DSparkMistralLarge4Proposer(
        cast(Any, SimpleNamespace()),
        cast(Any, SimpleNamespace(config=SimpleNamespace(mesh=_TP2))),
        block_size=DEPTH,
    )
    with pytest.raises(ValueError, match="one value per rank"):
        proposer.forward_block(
            cast(Any, SimpleNamespace(n_devs=2)),
            [_tensor(np.array([ANCHORS[0]], np.int32))],
            [],
            cast(Any, []),
        )


def test_mixed_prefill_and_decode_positions_in_materialize_and_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins proposer context and anchor position arithmetic for ragged rows.

    Mocks pre-iteration cache lengths [10, 20] and post-commit cache lengths
    [15, 23] (representing a 5-token prefill chunk with 3 dummy drafts and a
    decode row with 3 drafts accepting 2) and checks that materialize writes
    positions 10..17 and 20..23 while forward_block anchors at cache_lengths - 1
    ([14, 22]).
    """
    written_positions: list[Tensor] = []
    block_anchor_positions: list[Tensor] = []

    def write_context(
        taps: Tensor, positions: Tensor, row_offsets: Tensor, kv: object
    ) -> None:
        del taps, row_offsets, kv
        written_positions.append(positions)

    def forward_block_paged(
        block_input: Tensor,
        anchor_ids: Tensor,
        anchor_positions: Tensor,
        kv: object,
        head: object,
    ) -> tuple[Tensor, Tensor]:
        del block_input, anchor_ids, kv, head
        block_anchor_positions.append(anchor_positions)
        return _tensor(np.zeros((BATCH, HIDDEN), np.float32)), _tensor(
            np.zeros((BATCH, DEPTH), np.int32)
        )

    with ensure_context():
        proposer = DSparkMistralLarge4Proposer(
            cast(
                Any,
                SimpleNamespace(
                    write_context=write_context,
                    forward_block_paged=forward_block_paged,
                ),
            ),
            cast(
                Any,
                SimpleNamespace(
                    config=SimpleNamespace(mesh=_MESH),
                    language_model=SimpleNamespace(lm_head=None),
                ),
            ),
            block_size=DEPTH,
        )
        # materialize sees pre-iteration cache lengths [10, 20];
        # forward_block sees post-commit cache lengths [15, 23].
        leaf_lengths = iter(
            [
                _tensor(np.array([10, 20], np.uint32)),
                _tensor(np.array([15, 23], np.uint32)),
            ]
        )
        monkeypatch.setattr(
            proposer,
            "_leaf",
            lambda caches: SimpleNamespace(cache_lengths=next(leaf_lengths)),
        )
        proposer.materialize(
            cast(
                Any,
                SimpleNamespace(
                    merged_tokens=_tensor(np.arange(12, dtype=np.int64)),
                    merged_offsets_per_dev=[
                        _tensor(np.array([0, 8, 12], np.uint32))
                    ],
                ),
            ),
            [_tensor(np.zeros((12, HIDDEN), np.float32))],
            cast(Any, []),
        )
        proposer.forward_block(
            cast(Any, SimpleNamespace(n_devs=1)),
            [
                _tensor(np.array(ANCHORS, np.int32)),
                _tensor(np.zeros((BATCH * DEPTH, HIDDEN), np.float32)),
            ],
            [],
            cast(Any, []),
        )

    (ctx_pos,) = written_positions
    assert ctx_pos.to_numpy().tolist() == [*range(10, 18), *range(20, 24)]
    (anchor_pos,) = block_anchor_positions
    assert anchor_pos.to_numpy().tolist() == [14, 22]


_SELECTED_TAP = TapSpec((1, 3), rows=LogitRows.ALL, per_device=True)


def _decoder(
    layers: tuple[int, ...] = (1, 3),
    taps: tuple[TapSpec, ...] | None = None,
) -> MistralLarge4Decoder:
    """A built decoder with a real tower carrying the given taps."""
    tower = object.__new__(MistralLarge4TextModel)
    tower.target_layer_ids = layers
    tower.taps = (
        (TapSpec(layers, rows=LogitRows.ALL, per_device=True),)
        if taps is None
        else taps
    )
    model = object.__new__(MistralLarge4)
    model.language_model = tower
    decoder = object.__new__(MistralLarge4Decoder)
    decoder.model = model
    return decoder


def test_verify_accepts_the_registered_tower_tap() -> None:
    decoder = _decoder()
    verify_fn = verify(
        decoder, SimpleNamespace(vocab_size=32), _SELECTED_TAP, None
    )
    assert isinstance(verify_fn, MistralLarge4BlockTarget)
    assert verify_fn.target is decoder.model


@pytest.mark.parametrize(
    "tap",
    [
        TapSpec((3, 1), rows=LogitRows.ALL, per_device=True),
        TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=True),
        TapSpec((1, 3), rows=LogitRows.ALL, per_device=False),
    ],
    ids=["reversed", "norm", "placement"],
)
def test_verify_refuses_an_unsupported_tap(tap: TapSpec) -> None:
    with pytest.raises(ValueError):
        verify(_decoder(), SimpleNamespace(vocab_size=32), tap, None)


@pytest.mark.parametrize(
    "taps",
    [
        (),
        (TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=True),),
        (TapSpec((1,), rows=LogitRows.ALL, per_device=True),),
    ],
    ids=["absent", "norm", "layers"],
)
def test_verify_refuses_a_mismatched_tower_tap(
    taps: tuple[TapSpec, ...],
) -> None:
    with pytest.raises(ValueError):
        verify(
            _decoder(taps=taps),
            SimpleNamespace(vocab_size=32),
            _SELECTED_TAP,
            None,
        )
