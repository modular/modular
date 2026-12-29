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
"""The overlap pipeline keeps per-replica draft distributions in their slots.

Under data parallelism a block draft keeps each replica's proposal
distributions in that replica's own persistent buffer. Every step clears the
rows it binds, then carries each request's previous distribution into its new
slot, so a slot reused by a preempted, resumed or new request never reads a
stale distribution.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from max._artifact.value_types import treedef_to_json
from max.driver import Buffer
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn import ModuleList
from max.nn._graph_group import add_debug_output
from max.nn._request_pools import REQUEST_POOL_ROWS, RequestRow
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.lib import OverlapTextGenerationPipeline
from max.pipelines.lib.interfaces.pipeline_model import UnifiedEagleOutputs
from max.pipelines.lib.pipeline_variants.overlap_text_generation import (
    _OOB_IDX,
    _carry_replica_draft_probs,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodePipelineModel,
    _DriverCall,
    _SpecDecodeModule,
    _UnifiedSpecDecodeModelMixin,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeInputTypeSpec,
    build_spec_decode_input_types,
    declared_spec_decode_inputs,
    decode_spec_decode_input_values,
    draft_probs_rows_name,
    spec_decode_input_tree,
    spec_decode_outputs,
    with_request_pool,
    with_sampled_draft,
)

K = 3
VOCAB = 4
MAX_BATCH = 4


def _buffer(values: np.ndarray) -> Buffer:
    return Buffer.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def _pipeline(stale: list[np.ndarray]) -> Any:
    state = SimpleNamespace(
        replica_draft_probs=[_buffer(s) for s in stale],
        replica_draft_probs_zero_rows=[
            _buffer(np.zeros((K, VOCAB))) for _ in stale
        ],
        persistent_draft_probs_full=None,
    )
    return SimpleNamespace(_spec_decode_state=state)


@pytest.mark.parametrize("width", [K, K - 1])
def test_carried_rows_follow_their_requests_and_new_rows_are_zero(
    width: int,
) -> None:
    rng = np.random.default_rng(0)
    stale = [rng.random((MAX_BATCH, K, VOCAB)) + 1 for _ in range(2)]
    pipeline = _pipeline(stale)
    views = OverlapTextGenerationPipeline._prepare_draft_probs_full(
        pipeline, [3, 2], width
    )
    assert isinstance(views, list)
    prev = [rng.random((rows, K, VOCAB), dtype=np.float32) for rows in (3, 2)]
    # Replica 0: prev row 1 left (preempted), rows 2 and 0 swapped slots, and
    # slot 2 holds a request the previous step did not run. Replica 1 keeps
    # its order, so its rows move together.
    prev_to_curr = np.array([1, _OOB_IDX, 0, 3, 4], dtype=np.int64)
    _carry_replica_draft_probs(
        [_buffer(p) for p in prev], views, prev_to_curr, [3, 2], [3, 2]
    )
    r0, r1 = (view.to_numpy() for view in views)
    np.testing.assert_array_equal(r0[0], prev[0][2, :width])
    np.testing.assert_array_equal(r0[1], prev[0][0, :width])
    np.testing.assert_array_equal(r0[2], 0)
    np.testing.assert_array_equal(r1, prev[1][:, :width])


def test_a_row_cannot_change_replicas() -> None:
    views = OverlapTextGenerationPipeline._prepare_draft_probs_full(
        _pipeline([np.zeros((MAX_BATCH, K, VOCAB))] * 2), [1, 1], K
    )
    assert isinstance(views, list)
    prev = [_buffer(np.ones((1, K, VOCAB))), _buffer(np.ones((1, K, VOCAB)))]
    with pytest.raises(AssertionError, match="moved between replicas"):
        _carry_replica_draft_probs(
            prev, views, np.array([1, _OOB_IDX], np.int64), [1, 1], [1, 1]
        )


def test_outputs_name_one_distribution_or_one_per_replica() -> None:
    tokens = [_buffer(np.zeros(1)) for _ in range(3)]
    dists = [_buffer(np.zeros((1, K, VOCAB))) for _ in range(2)]
    argmax = UnifiedEagleOutputs.from_buffers(tokens)
    assert argmax.next_draft_probs_full is None
    assert argmax.next_draft_probs_replicas is None
    device0 = UnifiedEagleOutputs.from_buffers([*tokens, dists[0]])
    assert device0.next_draft_probs_full is dists[0]
    assert device0.next_draft_probs_replicas is None
    replica = UnifiedEagleOutputs.from_buffers([*tokens, *dists])
    assert replica.next_draft_probs_full is None
    assert replica.next_draft_probs_replicas == dists


def test_score_on_buffers_do_not_populate_the_distributions() -> None:
    """A score-on export's fourth output is the scores, ahead of any
    distribution: skipping it keeps the distribution fields empty, where
    the positional read would have stored the scores as one
    distribution."""
    tokens = [_buffer(np.zeros(1)) for _ in range(3)]
    scores = _buffer(np.zeros((1, K)))
    dists = [_buffer(np.zeros((1, K, VOCAB))) for _ in range(2)]
    score_on = UnifiedEagleOutputs.from_buffers(
        [*tokens, scores, *dists], skip=1
    )
    assert score_on.next_draft_probs_full is None
    assert score_on.next_draft_probs_replicas == dists


@pytest.mark.parametrize(
    "owner", [SpecDecodePipelineModel, _UnifiedSpecDecodeModelMixin]
)
def test_confidence_outputs_are_not_draft_distributions(owner: type) -> None:
    """A per-row verify's extra outputs are the scores and the lengths,
    both ahead of any distribution; the distribution probe skips them,
    or it misreads the scores' trailing K as a vocabulary and refuses an
    argmax export at pipeline construction. Both property owners are
    proven — the mixin's copy serves every unified spec-decode package."""
    model: Any = object.__new__(owner)
    outputs = (
        [SimpleNamespace(shape=[1])] * 3
        + [SimpleNamespace(shape=[1, K])]
        + [SimpleNamespace(shape=[1])]
    )
    model.model = cast(Any, SimpleNamespace(output_metadata=outputs))
    model.pipeline_config = cast(
        Any,
        SimpleNamespace(
            speculative=SpeculativeConfig.model_validate(
                {
                    "speculative_method": "dspark",
                    "num_speculative_tokens": K,
                    "per_row_verify": True,
                }
            )
        ),
    )
    assert model.sampled_draft_vocab_size is None
    assert model.num_draft_distributions == 0


def test_spec_decode_outputs_name_scores_and_lengths_under_their_flags() -> (
    None
):
    """The spec output group's fourth member is the drafts' head-free
    scores under a per-row verify, the fifth is each row's verify length;
    without the flags the same fourth member is the draft distributions."""
    with Graph("spec_output_names", input_types=[]) as graph:
        cpu = DeviceRef.CPU()

        def rows(dtype: DType, shape: tuple[int, ...]) -> TensorValue:
            return ops.constant(
                np.zeros(shape, dtype=dtype.to_numpy()), dtype, cpu
            )

        base = [
            rows(DType.int32, (2,)),
            rows(DType.int64, (2,)),
            rows(DType.int64, (2, K)),
        ]
        scores = rows(DType.float32, (2, K))
        probs = rows(DType.float32, (2, K, VOCAB))

        plain = spec_decode_outputs(base)
        assert list(plain["spec"]) == [
            "num_accepted",
            "next_tokens",
            "next_draft_tokens",
        ]
        sampled = spec_decode_outputs([*base, probs])
        assert list(sampled["spec"]) == [
            "num_accepted",
            "next_tokens",
            "next_draft_tokens",
            "next_draft_probs",
        ]
        scored = spec_decode_outputs([*base, scores], scores=True)
        assert list(scored["spec"]) == [
            "num_accepted",
            "next_tokens",
            "next_draft_tokens",
            "next_draft_scores",
        ]
        lengths = rows(DType.int32, (2,))
        per_row = spec_decode_outputs(
            [*base, scores, lengths, probs],
            scores=True,
            verify_lengths=True,
        )
        assert list(per_row["spec"]) == [
            "num_accepted",
            "next_tokens",
            "next_draft_tokens",
            "next_draft_scores",
            "verify_lengths",
            "next_draft_probs",
        ]
        graph.output(*base, scores, lengths, probs)


class _StubDriver:
    """Declares a per-row verify or not, and decodes inputs as they come."""

    def __init__(self, per_row: bool) -> None:
        self.input_spec = SpecDecodeInputTypeSpec(
            devices=[DeviceRef.CPU()],
            distributed=False,
            include_per_row_verify=per_row,
            num_draft_positions=K if per_row else None,
        )

    def decode_inputs(self, values: object, kv_params: object) -> object:
        return values


@dataclass(frozen=True)
class _StubCall(_DriverCall):
    """Returns ``count`` copies of the graph's input as the driver's outputs,
    and adds one more as a debug output."""

    count: int = 3
    debug: bool = False

    def __call__(
        self,
        graph_inputs: Any,
        signal_buffers: Sequence[BufferValue] | None = None,
    ) -> Sequence[TensorValue]:
        if self.debug:
            add_debug_output("trace", graph_inputs[0])
        return [graph_inputs[0]] * self.count


def _module_output_keys(
    per_row: bool, count: int, *, debug: bool = False
) -> dict[str, list[str]]:
    """The names in each group the fused module returns, in order."""
    call = _StubCall(
        driver=cast("Any", _StubDriver(per_row)),
        target_arch="",
        method="",
        target_config=None,
        kv_params=cast("Any", None),
        primary="",
        penalties=(),
        input_types=(),
        boundary_types=(),
        count=count,
        debug=debug,
    )
    module = _SpecDecodeModule(
        ModuleList(), ModuleList(), lambda target, draft: call
    )
    staged = module.trace(TensorType(DType.int64, [2], DeviceRef.CPU()))
    groups: Any = treedef_to_json(staged.out_tree)
    return {
        name: group["keys"]
        for name, group in zip(groups["keys"], groups["children"], strict=True)
    }


@pytest.mark.parametrize(
    "per_row, count, keys",
    [
        (False, 3, []),
        (False, 4, ["next_draft_probs"]),
        (True, 5, ["next_draft_scores", "verify_lengths"]),
        (True, 6, ["next_draft_scores", "verify_lengths", "next_draft_probs"]),
    ],
)
def test_the_fused_module_names_the_per_row_verify_outputs(
    per_row: bool, count: int, keys: list[str]
) -> None:
    """The ModuleV3 fused module names the scores and verify lengths as the
    graph API's fused graph does, so an export never reads them as draft
    distributions."""
    assert _module_output_keys(per_row, count) == {
        "spec": ["num_accepted", "next_tokens", "next_draft_tokens", *keys]
    }


def test_debug_outputs_follow_the_step_outputs() -> None:
    plain = _module_output_keys(False, 4)
    traced = _module_output_keys(False, 4, debug=True)
    assert list(traced.items()) == [*plain.items(), ("debug", ["trace"])]


def test_an_export_keeps_request_state_in_the_engines_pools() -> None:
    """In place of the step's distributions, an export's graph takes the pools
    of each state a request carries and each step row's row in them.

    A state needs a name and the shape of its row, and has a pool on the first
    device of each data-parallel replica, or on all of them.
    """
    devices = [DeviceRef.GPU(i) for i in range(4)]
    spec = with_request_pool(
        with_sampled_draft(
            SpecDecodeInputTypeSpec(
                devices=devices,
                distributed=True,
                data_parallel_degree=2,
                draft_probs_replicas=2,
                request_pools={},
            ),
            K,
            VOCAB,
        ),
        "history",
        RequestRow(DType.int32, (5,), every_device=True),
    )
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=1,
        devices=devices,
        n_kv_heads=8,
        data_parallel_degree=2,
    )
    named = spec_decode_input_tree(
        spec, declared_spec_decode_inputs(spec, kv_params=kv)
    )
    assert "draft_probs_full" not in named["spec"]
    rows = [draft_probs_rows_name(replica) for replica in range(2)]
    assert dict(named["request_pools"]) == {
        "rows": (
            TensorType(DType.uint32, [rows[0]], devices[0]),
            TensorType(DType.uint32, [rows[1]], devices[2]),
        ),
        "draft_probs": tuple(
            BufferType(DType.float32, [REQUEST_POOL_ROWS, K, VOCAB], device)
            for device in (devices[0], devices[2])
        ),
        "history": tuple(
            BufferType(DType.int32, [REQUEST_POOL_ROWS, 5], device)
            for device in devices
        ),
    }
    with Graph(
        "request_pools",
        input_types=build_spec_decode_input_types(spec, kv_params=kv),
    ) as graph:
        decoded = decode_spec_decode_input_values(
            graph.inputs, spec, kv_params=kv
        )
        assert decoded.draft_probs_replicas is None
        state = decoded.request_pools
        assert state is not None
        for name, homes in (("draft_probs", [0, 2]), ("history", [0, 1, 2, 3])):
            pools = state.pools(name)
            assert [pool.buffer.device for pool in pools] == [
                devices[home] for home in homes
            ]
            # Each pool comes with its replica's rows, on its own device.
            assert [pool.rows.type for pool in pools] == [
                TensorType(DType.int64, [rows[home // 2]], devices[home])
                for home in homes
            ]
        graph.output()


def test_an_export_cannot_skip_its_draft() -> None:
    spec = SpecDecodeInputTypeSpec(
        devices=[DeviceRef.GPU(0)],
        distributed=False,
        include_skippable_draft=True,
        request_pools={},
    )
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=1,
        devices=[DeviceRef.GPU(0)],
        n_kv_heads=8,
    )
    with pytest.raises(ValueError, match="verify_width_schedule"):
        declared_spec_decode_inputs(spec, kv_params=kv)
