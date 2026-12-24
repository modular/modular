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
"""Exercises the GLM-5.x ModuleV3 MTP adapters under data parallelism on a
simulated CPU mesh.

The decoder and caches are boundary doubles. Splitting, row selection and
collective concatenation execute the production Tensor/graph operations.
These tests do not establish sparse-attention or EP kernel correctness.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from max.driver import CPU
from max.dtype import DType
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.glm5_1_modulev3 import spec_adapters
from max.pipelines.architectures.glm5_1_modulev3.glm5_1 import Glm5_1Decoder
from max.pipelines.architectures.glm5_1_modulev3.model_config import (
    Glm5_1Config,
)
from max.pipelines.architectures.glm5_1_modulev3.nextn import (
    Glm5_1NextN,
)
from max.pipelines.architectures.glm5_1_modulev3.text_model import (
    Glm5_1Trunk,
)
from max.pipelines.lib.output_tail import (
    LogitsHead,
    TailOutputs,
    build_logit_rows,
    gather_per_shard,
)
from max.pipelines.lib.utils import split_replicated_batch
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import (
    DraftStepInput,
    ReuseSpec,
)
from max.tensor.sharding import (
    DeviceMapping,
    Replicated,
    Sharded,
    Unknown,
)
from max.tensor.tensor import Tensor
from mtp_contract_helpers import (
    batch_shards,
    check_decode_replica_rows,
    check_verified_prefix,
    cpu_config,
    cpu_mesh,
    expect_values,
    make_batch,
    text_model,
)
from mtp_contract_helpers import realize_contract as realize_contract


def _check_host_lengths(lengths: Tensor, dp: int) -> None:
    """Each replica's own context length, on the host as the base DP
    decoder builds it so the graph stays capturable."""
    assert lengths.mapping.placements == (Replicated(),)
    assert all(d == CPU() for d in lengths.mapping.mesh.devices)
    for rank, shard in enumerate(lengths.local_shards):
        expect_values(shard, [rank + 3])


def _check_cache_mapping(
    cache: spec_adapters.PagedCacheValues, dp: int
) -> None:
    placement = Unknown() if dp > 1 else Replicated()
    assert cache.kv_blocks.mapping.placements == (placement,)
    for rank, shard in enumerate(cache.kv_blocks.local_shards):
        expect_values(shard, [float(rank)])


@pytest.mark.parametrize("counts", [[2], [2, 0, 1, 0, 3, 0, 1, 0]])
def test_variable_logits_gather_rows_before_vocab_projection(
    counts: list[int],
) -> None:
    mesh = cpu_mesh(len(counts))
    rows = []
    expected = []
    for rank, count in enumerate(counts):
        # Two tokens per request, select both; rank sentinels expose ordering.
        values = [[float(rank * 100 + row)] for row in range(2 * count)]
        rows.append(Tensor(np.array(values, dtype=np.float32).reshape(-1, 1)))
        expected.extend(values)
    mapping = DeviceMapping(
        mesh, (Sharded(0) if len(counts) > 1 else Replicated(),)
    )
    h = Tensor.from_shard_values(rows, mapping)

    def project(selected: Tensor) -> Tensor:
        assert selected.mapping.placements == (Replicated(),)
        return selected.local_shards[0]

    indices = Tensor.from_shard_values(
        [Tensor(np.arange(2 * count, dtype=np.int32)) for count in counts],
        mapping,
    )
    selected = gather_per_shard(h, indices, degree=len(counts))
    if len(counts) == 1:
        expect_values(project(selected), expected)
        return
    # Under data parallelism each replica keeps its own rows, unjoined.
    for rank, (shard, count) in enumerate(
        zip(selected.local_shards, counts, strict=True)
    ):
        expect_values(
            shard,
            np.array(
                [rank * 100 + row for row in range(2 * count)], np.float32
            ).reshape(-1, 1),
        )


@pytest.mark.parametrize("dp", [1, 8])
def test_verify_preserves_host_offsets_contexts_and_cache_ownership(
    dp: int,
) -> None:
    mesh = cpu_mesh(dp)
    counts = [1] * dp
    hidden = batch_shards([[[float(rank)]] for rank in range(dp)], mesh)

    local = Tensor([0, 1], dtype=DType.uint32)

    def trunk(
        tokens: Tensor,
        kv: spec_adapters.PagedCacheValues,
        indexer: spec_adapters.PagedCacheValues,
        query: Tensor,
        context: Tensor,
        boundaries: Tensor | None,
        host: Tensor | None,
        ep: object,
        hisparse: object,
        boundary: object,
    ) -> Glm5_1Trunk:
        # The batch carries no HiSparse tables and no stage boundary, so the
        # verify passes neither.
        assert hisparse is None
        assert boundary is None
        if dp > 1:
            # Exercise the actual split: uint32 host bounds fail constructing
            # the mixed static/runtime slice indices before a decoder runs.
            assert host is not None and boundaries is not None
            embedded = Tensor.from_shard_values(
                [tokens.reshape((dp, 1))] * dp, DeviceMapping.replicated(mesh)
            )
            # The verify hands the offsets replicated over the mesh already.
            split_replicated_batch(
                embedded,
                query,
                host,
                boundaries,
                DeviceMapping(mesh, (Sharded(0),)),
            )
            assert host.dtype == DType.int64
            _check_host_lengths(context, dp)
        else:
            expect_values(context, [3])
        _check_cache_mapping(kv, dp)
        _check_cache_mapping(indexer, dp)
        return Glm5_1Trunk(hidden, local)

    def tail(h: Tensor, rows: Tensor, row_offsets: Tensor) -> TailOutputs:
        # The tail reads the trunk's own offsets and the rows the adapter
        # staged between the two.
        assert h is hidden and row_offsets is local
        assert rows is staged
        # One logits per replica under data parallelism, else the one joined
        # logits.
        return TailOutputs(
            batch.merged_tokens,
            (hidden,),
            replica_logits=(batch.merged_tokens,) * dp if dp > 1 else (),
        )

    language_model = text_model(mesh)
    target = object.__new__(Glm5_1Decoder)
    target.language_model = language_model
    target.ep_config = None
    batch = make_batch(mesh, counts, width=1)
    # The row builder is not this test's subject, and its runtime result
    # dims refuse the eager interpreter; stage the host rows a step passes.
    staged = Tensor(
        build_logit_rows(
            np.cumsum([0] + counts).astype(np.uint32),
            LogitRows.VERIFY,
            count=1,
        )
    )
    with (
        patch.object(language_model, "trunk", side_effect=trunk),
        patch.object(language_model, "tail", side_effect=tail),
        patch.object(
            spec_adapters, "verify_rows", return_value=staged
        ) as staged_rows,
    ):
        spec_adapters.Glm5_1Target(target)._verify(batch)
    # Both layouts build their rows between the trunk and the tail; a
    # data-parallel step without per-row counts cuts them from the trunk's
    # own offsets.
    (call,) = staged_rows.call_args_list
    assert call.kwargs["local_offsets"] is local
    assert call.kwargs["lengths"] is None
    assert call.kwargs["live_ends"] is None


@pytest.mark.parametrize("counts", [[2, 0, 1, 0, 3, 0, 1, 0], [0, 0, 2, 0]])
def test_fixed_width_verify_rows_gather_each_replicas_trailing_rows(
    counts: list[int],
) -> None:
    """The real row builder and tail score each replica's own rows.

    Replicas with no request build an empty frame and score no rows.
    """
    mesh = cpu_mesh(len(counts))
    width = 2
    rows = []
    offsets = []
    for rank, count in enumerate(counts):
        # Three rows per request: a prompt row and a verify window of two.
        values = [[float(rank * 100 + row)] for row in range(3 * count)]
        rows.append(Tensor(np.array(values, dtype=np.float32).reshape(-1, 1)))
        offsets.append(
            Tensor(list(range(0, 3 * count + 1, 3)), dtype=DType.int64)
        )
    mapping = DeviceMapping(mesh, (Sharded(0),))
    h = Tensor.from_shard_values(rows, mapping)
    local = Tensor.from_shard_values(offsets, mapping)

    model = text_model(mesh)
    model.config.logit_row_kind = LogitRows.VERIFY
    model.taps = ()

    def project(rows: Tensor) -> Tensor:
        return rows

    def replica(rows: Tensor) -> list[Tensor]:
        return list(rows.local_shards)

    head = LogitsHead(norm=None, project=project, replica=replica)
    frames = verify_rows(
        Tensor.from_shard_values(
            [Tensor(np.cumsum([0] + [3] * sum(counts)).astype(np.int64))]
            * len(counts),
            DeviceMapping.replicated(mesh),
        ),
        Tensor([width], dtype=DType.int64),
        degree=len(counts),
        mesh=mesh,
        local_offsets=local,
    )
    with patch.object(model, "_head", return_value=head):
        tail = model.tail(h, frames, local)
    for rank, (logits, count) in enumerate(
        zip(tail.replica_logits, counts, strict=True)
    ):
        expect_values(
            logits,
            np.array(
                [
                    rank * 100 + 3 * request + 3 - width + slot
                    for request in range(count)
                    for slot in range(width)
                ],
                np.float32,
            ).reshape(-1, 1),
        )


@pytest.mark.parametrize("dp, tp", [(1, 1), (1, 2), (4, 1), (2, 2)])
def test_target_and_draft_gather_each_rows_verified_prefix(
    dp: int, tp: int
) -> None:
    check_verified_prefix(dp, tp, k=2)


def test_step_keeps_each_replicas_rows() -> None:
    mesh = cpu_mesh(8)
    local = batch_shards([[[float(rank)]] for rank in range(8)], mesh)
    query = Tensor.from_shard_values(
        [Tensor([0, 1], dtype=DType.uint32) for _ in range(8)], local.mapping
    )
    proposer = object.__new__(spec_adapters.Glm5_1MTPProposer)
    proposer.mesh = mesh
    proposer.draft = object.__new__(Glm5_1NextN)
    proposer.draft.config = cpu_config(mesh)
    # What __init__ declares outside decode context parallelism: reuse step
    # 0's selection.
    proposer.reuse = ReuseSpec(dim=1, split_prefix="mtp_topk")
    with (
        patch.object(
            proposer.draft,
            "shared_head_norm",
            side_effect=lambda h: h,
            create=True,
        ),
        patch.object(
            proposer, "_decode", return_value=(local, local, query)
        ) as decode,
        patch.object(
            proposer,
            "_replica_project",
            side_effect=lambda h: list(h.local_shards),
        ),
    ):
        result = proposer.step(
            make_batch(mesh, [1] * 8, width=1),
            DraftStepInput(Tensor([1] * 8), list(local.local_shards), []),
            1,
        )
    # Each device keeps its replica's row, the carry the next step reads,
    # and each replica's logits are its own row's.
    assert result.replica_logits is not None
    for rank, (shard, logits) in enumerate(
        zip(result.hidden, result.replica_logits, strict=True)
    ):
        expect_values(shard, [[float(rank)]])
        expect_values(logits, [[float(rank)]])
    normalized = decode.call_args.args[2]
    assert normalized.mapping.placements == (Sharded(0),)


@pytest.mark.parametrize("counts", [[2], [2, 0, 1, 0, 3, 0, 1, 0]])
@pytest.mark.parametrize("reuse_selection", [False, True])
def test_decode_splits_embeddings_and_preserves_local_carries(
    counts: list[int], reuse_selection: bool
) -> None:
    mesh = cpu_mesh(len(counts))
    boundaries = np.cumsum([0] + counts).tolist()
    tokens = Tensor(list(range(2 * sum(counts))), dtype=DType.int64)
    local_values = []
    for start, end in itertools.pairwise(boundaries):
        local_values.append([[float(v)] for v in range(2 * start, 2 * end)])
    hidden = [
        Tensor(np.array(v, dtype=np.float32).reshape(-1, 1))
        for v in local_values
    ]
    topk = [
        Tensor(np.array(v, dtype=np.int32).reshape(-1, 1)) for v in local_values
    ]
    metadata = SimpleNamespace(buffer_lengths=None)
    attention = SimpleNamespace(
        graph_mode="prefill",
        create_mla_prefill_metadata=Mock(return_value=metadata),
    )

    def decode(
        embedded: Tensor,
        carried: Tensor,
        kv: spec_adapters.PagedCacheValues,
        indexer: spec_adapters.PagedCacheValues,
        query: Tensor,
        freqs: Tensor,
        plan: SimpleNamespace,
        ep: object,
        prev: Tensor | None,
        reuse: bool,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor]:
        for rank, (start, end) in enumerate(itertools.pairwise(boundaries)):
            expect_values(
                embedded.local_shards[rank],
                np.array(local_values[rank], dtype=np.float32).reshape(-1, 1),
            )
            expect_values(
                carried.local_shards[rank], embedded.local_shards[rank]
            )
            expect_values(
                query.local_shards[rank], np.arange(end - start + 1) * 2
            )
            assert carried.mapping.placements == embedded.mapping.placements
            if prev is not None:
                assert prev.mapping.placements == embedded.mapping.placements
                expect_values(
                    prev.local_shards[rank], embedded.local_shards[rank]
                )
        if len(counts) > 1:
            _check_host_lengths(plan.buffer_lengths, len(counts))
        _check_cache_mapping(kv, len(counts))
        _check_cache_mapping(indexer, len(counts))
        return carried, carried

    proposer = object.__new__(spec_adapters.Glm5_1MTPProposer)
    proposer.mesh = mesh
    proposer.language_model = text_model(mesh)
    proposer.draft = object.__new__(Glm5_1NextN)
    proposer.draft.config = cpu_config(mesh)
    proposer.draft.ep_config = None
    with (
        patch.object(
            proposer.language_model,
            "embed_tokens",
            side_effect=lambda t: t.cast(DType.float32).reshape((-1, 1)),
            create=True,
        ),
        patch.object(
            proposer.language_model,
            "rope",
            SimpleNamespace(freqs_cis=Tensor([[1.0]])),
            create=True,
        ),
        patch.object(
            proposer.draft,
            "decoder_layer",
            SimpleNamespace(self_attn=attention),
            create=True,
        ),
        patch.object(proposer.draft, "forward", side_effect=decode),
    ):
        proposer._decode(
            make_batch(mesh, counts),
            tokens,
            hidden,
            topk if reuse_selection else None,
        )


def test_prefill_predicates_the_draft_rows_under_pcp() -> None:
    """A PCP model's draft prefill predicates its rows as the target does.

    The NextN layer gets a predicated step (its rows split, no per-layer
    ``ops.cond``) whose one plan covers the step's PCP rows.
    """
    mesh = cpu_mesh(1)
    tokens = Tensor(list(range(4)), dtype=DType.int64)
    hidden = [Tensor(np.zeros((4, 1), dtype=np.float32))]
    attention = SimpleNamespace(
        graph_mode="decode", dcp_size=2, dcp_interleave=1
    )
    planned: list[Tensor] = []
    steps: list[object] = []

    def with_plan(
        step: spec_adapters.PrefillContextParallelStep,
        offsets: Tensor,
        rows: Tensor,
        *caches: object,
    ) -> spec_adapters.PrefillContextParallelStep:
        planned.append(rows)
        return step

    def decode(
        embedded: Tensor, carried: Tensor, *args: object, **kwargs: object
    ) -> tuple[Tensor, Tensor]:
        steps.append(kwargs["pcp"])
        return carried, carried

    config = cpu_config(mesh)
    config.prefill_context_parallel = True
    proposer = object.__new__(spec_adapters.Glm5_1MTPProposer)
    proposer.mesh = mesh
    proposer.language_model = text_model(mesh)
    proposer.draft = object.__new__(Glm5_1NextN)
    proposer.draft.config = config
    proposer.draft.ep_config = None
    with (
        patch.object(
            proposer.language_model,
            "embed_tokens",
            side_effect=lambda t: t.cast(DType.float32).reshape((-1, 1)),
            create=True,
        ),
        patch.object(
            proposer.language_model,
            "rope",
            SimpleNamespace(freqs_cis=Tensor([[1.0]])),
            create=True,
        ),
        patch.object(
            proposer.draft,
            "decoder_layer",
            SimpleNamespace(self_attn=attention),
            create=True,
        ),
        patch.object(proposer.draft, "forward", side_effect=decode),
        patch.object(
            Glm5_1Config,
            "mla_kv_params",
            SimpleNamespace(page_size=128),
        ),
        patch.object(
            spec_adapters.PrefillContextParallelStep,
            "with_plan",
            autospec=True,
            side_effect=with_plan,
        ),
    ):
        proposer._decode(
            make_batch(mesh, [2]),
            tokens,
            hidden,
            None,
            split_prefix="mtp_prefill",
            prefill_context_parallel=True,
        )
    (step,) = steps
    assert isinstance(step, spec_adapters.PrefillContextParallelStep)
    assert step.cut is not None
    assert step.namespace == "pcp_mtp"
    # The plan covers the PCP rows: the step's trailing ``cut`` rows.
    (rows,) = planned
    assert str(rows.shape[0]) == "pcp_mtp_pcp_rows"


def test_decode_splits_each_replicas_rows_across_its_devices() -> None:
    check_decode_replica_rows(dp=2, tp=2)


def test_a_single_replica_per_row_verify_gathers_by_the_row_lengths() -> None:
    """The tail projects the per-row prefix rows the verify builder stages.

    The row keeps one of three drafts, so its trailing slots repeat its last
    live row; the fixed-stride rows would read rows no draft of the row owns.
    """
    k = 3
    mesh = cpu_mesh(1)
    model = text_model(mesh)
    model.taps = (TapSpec((-1,), rows=LogitRows.ALL),)
    # A verify graph stages the rows the verify builder cut; a LAST graph
    # would derive its own and ignore them.
    model.config.logit_row_kind = LogitRows.VERIFY
    values = np.arange(1 + k, dtype=np.float32).reshape(-1, 1)
    h = Tensor(values)
    prefix_rows = Tensor(np.array([0, 1, 1, 1], dtype=np.int32))

    def project(rows: Tensor) -> Tensor:
        return rows

    with patch.object(
        model, "_head", return_value=LogitsHead(norm=None, project=project)
    ):
        tail = model.tail(h, prefix_rows, Tensor([0, 2], dtype=DType.uint32))
    expect_values(tail.logits, np.array([[0.0], [1.0], [1.0], [1.0]]))
    expect_values(tail.hidden_states[0], values)


def test_data_parallel_tail_refuses_a_last_rows_tap() -> None:
    """A replica hands a tap its whole row set, so only ALL rows are served."""
    mesh = cpu_mesh(2)
    model = text_model(mesh)
    assert model.config.data_parallel_degree == 2
    model.taps = (TapSpec((-1,), rows=LogitRows.LAST),)
    with pytest.raises(ValueError, match="serves no last-rows tap"):
        model.tail(
            Tensor([[0.0]]),
            Tensor([0], dtype=DType.int32),
            Tensor([0, 1], dtype=DType.uint32),
        )
