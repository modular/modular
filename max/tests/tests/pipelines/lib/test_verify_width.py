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
"""How many carried drafts a step verifies, and the host mirror of that trim.

The width is a pure function of the batch, because two different actors shape
buffers from it -- the execute path builds the draft array, and the async
FSM callback fills the constrained-decoding bitmask -- and they have to agree
without communicating.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import click
import numpy as np
import pytest
from click.testing import CliRunner
from max._entrypoints.cli.config import config_to_flag
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.lib import PipelineArgs
from max.pipelines.lib.pipeline_variants.overlap_text_generation import (
    OverlapTextGenerationPipeline,
    _host_mirror_realized_drafts,
)
from max.pipelines.modeling.types.pipeline_variants.text_generation import (
    BatchType,
    CompletedBatchStats,
)
from max.pipelines.speculative.adaptive_width import AdaptiveVerifyWidth
from max.pipelines.speculative.config import (
    SpeculativeConfig,
    VerifyWidthRange,
)
from max.pipelines.speculative.spec_width_policy import (
    SpecWidthPolicy,
    declares_skippable_draft,
)
from max.pipelines.speculative.utils import _SpeculativeDecodingMetrics


@dataclass
class _Tokens:
    generated_length: int


@dataclass
class _Ctx:
    tokens: _Tokens
    # ``_should_verify_drafts`` reads these directly, so a fake without them
    # raises instead of reporting an unconstrained row.
    matcher: object | None = None
    grammar: object | None = None
    json_schema: object | None = None


@dataclass
class _Inputs:
    batches: list[list[_Ctx]] = field(default_factory=list)

    @property
    def flat_batch(self) -> list[_Ctx]:
        return [ctx for batch in self.batches for ctx in batch]

    @property
    def batch_type(self) -> BatchType:
        """Mirrors ``TextGenerationInputs``: one prefill row makes it CE."""
        return (
            BatchType.CE
            if any(c.tokens.generated_length == 0 for c in self.flat_batch)
            else BatchType.TG
        )


def _decode_batches(*sizes: int) -> _Inputs:
    """Replica batches whose every row has already generated a token."""
    return _Inputs([[_Ctx(_Tokens(1)) for _ in range(n)] for n in sizes])


def _mixed_batch(decode_rows: int, prefill_rows: int = 1) -> _Inputs:
    """One replica batch carrying both decode and freshly prefilled rows."""
    return _Inputs(
        [
            [_Ctx(_Tokens(1)) for _ in range(decode_rows)]
            + [_Ctx(_Tokens(0)) for _ in range(prefill_rows)]
        ]
    )


def _pipeline(
    *,
    configured: int,
    lookup: list[int] | None,
    mixed_width: int | None = None,
    allow_mixed: bool = False,
    adaptive: AdaptiveVerifyWidth | None = None,
) -> OverlapTextGenerationPipeline[Any]:
    pipeline = object.__new__(OverlapTextGenerationPipeline)
    pipeline._spec_width_policy = SpecWidthPolicy(
        num_speculative_tokens=configured,
        by_batch_size=lookup,
        mixed=mixed_width if allow_mixed else 0,
    )
    pipeline._adaptive_width = adaptive
    return pipeline


def _width(
    inputs: _Inputs,
    *,
    configured: int,
    lookup: list[int] | None,
    mixed_width: int | None = None,
    allow_mixed: bool = False,
    adaptive: AdaptiveVerifyWidth | None = None,
) -> int:
    pipeline = _pipeline(
        configured=configured,
        lookup=lookup,
        mixed_width=mixed_width,
        allow_mixed=allow_mixed,
        adaptive=adaptive,
    )
    return OverlapTextGenerationPipeline._verify_width(
        pipeline, cast(Any, inputs)
    )


def test_no_schedule_verifies_every_carried_draft() -> None:
    assert _width(_decode_batches(8), configured=3, lookup=None) == 3


def test_schedule_selects_by_batch_size() -> None:
    # batch_size -> width; index 0 unused.
    lookup = [0, 3, 3, 3, 1, 1]
    assert _width(_decode_batches(2), configured=3, lookup=lookup) == 3
    assert _width(_decode_batches(5), configured=3, lookup=lookup) == 1
    # A batch size past the lookup tail saturates rather than indexing off it.
    assert _width(_decode_batches(999), configured=3, lookup=lookup) == 1


def test_a_row_with_no_generated_token_collapses_the_width() -> None:
    """A freshly prefilled row carries no proposals, so nothing is verified."""
    inputs = _Inputs([[_Ctx(_Tokens(1)), _Ctx(_Tokens(0))]])
    assert _width(inputs, configured=3, lookup=None) == 0


def test_empty_batch_does_not_index_off_the_lookup() -> None:
    assert _width(_Inputs([]), configured=3, lookup=[0, 3, 1]) == 3


def test_width_is_the_per_replica_maximum_not_the_total() -> None:
    """Under DP the schedule is indexed by per-replica decode batch size.

    Eight requests spread over four replicas is a per-replica batch of 2, which
    is a small batch on every GPU -- not a large one.
    """
    lookup = [0, 3, 3, 3, 1, 1, 1, 1, 1]
    inputs = _decode_batches(2, 2, 2, 2)
    assert len(inputs.flat_batch) == 8
    assert _width(inputs, configured=3, lookup=lookup) == 3


# ---------------------------------------------------------------------------
# narrowing a mixed prefill+decode step
# ---------------------------------------------------------------------------
#
# A mixed step's width is on the critical path of every prompt in it, and
# unlike a pure decode step it runs eager -- graph replay is TG-only, and one
# prefill row makes the batch CE -- so narrowing it costs no captured graph.


def test_mixed_batch_takes_the_mixed_width() -> None:
    assert (
        _width(
            _mixed_batch(8),
            configured=7,
            lookup=None,
            mixed_width=3,
            allow_mixed=True,
        )
        == 3
    )


def test_mixed_width_leaves_pure_decode_at_full_depth() -> None:
    """The point of the knob: only the prefill-carrying steps narrow."""
    assert (
        _width(
            _decode_batches(9),
            configured=7,
            lookup=None,
            mixed_width=3,
            allow_mixed=True,
        )
        == 7
    )


def test_mixed_width_overrides_the_batch_size_schedule() -> None:
    """The two narrowings answer different questions, so mixed wins on a
    mixed step regardless of what the batch size would have selected."""
    lookup = [0] + [7] * 4 + [5] * 5
    assert (
        _width(
            _mixed_batch(8),
            configured=7,
            lookup=lookup,
            mixed_width=3,
            allow_mixed=True,
        )
        == 3
    )
    assert (
        _width(
            _decode_batches(9),
            configured=7,
            lookup=lookup,
            mixed_width=3,
            allow_mixed=True,
        )
        == 5
    )


def test_unset_mixed_width_leaves_mixed_batches_on_the_schedule() -> None:
    lookup = [0] + [7] * 4 + [5] * 5
    assert (
        _width(_mixed_batch(8), configured=7, lookup=lookup, allow_mixed=True)
        == 5
    )


def test_mixed_width_does_not_resurrect_a_batch_that_cannot_verify() -> None:
    """The width knob sits behind the verify gate, not in front of it."""
    # Mixed verification switched off: the batch verifies nothing at all.
    assert (
        _width(
            _mixed_batch(8),
            configured=7,
            lookup=None,
            mixed_width=3,
            allow_mixed=False,
        )
        == 0
    )
    # Pure prefill carries no proposals no matter what is configured.
    pure_prefill = _Inputs([[_Ctx(_Tokens(0)) for _ in range(4)]])
    assert (
        _width(
            pure_prefill,
            configured=7,
            lookup=None,
            mixed_width=3,
            allow_mixed=True,
        )
        == 0
    )


def test_mixed_width_is_capped_at_the_configured_depth() -> None:
    """``dflash`` resolves its depth from the checkpoint after config
    validation, so the ceiling is applied here rather than by the config."""
    assert _policy(_config(None, mixed_width=9), 3).mixed == 3
    assert _policy(_config(None, mixed_width=1), 3).mixed == 1


def test_reachable_widths_include_the_mixed_width() -> None:
    """The constrained-decoding bitmask allocates one pinned buffer per
    reachable width. A mixed width absent from this set killed the model worker
    with "prime() num_positions 2 has no allocated buffer" on the first mixed
    batch, rather than degrading, so the set has to cover it.
    """
    # No schedule: the only batch-size width is the full depth.
    assert _policy(_config(None, mixed_width=1), 3).reachable_widths() == [
        1,
        3,
    ]
    # With a schedule, the mixed width joins the scheduled widths.
    scheduled = _config([(1, 2, 3), (3, 8, 2)], mixed_width=1)
    assert _policy(scheduled, 3).reachable_widths() == [1, 2, 3]
    # A mixed width that clamps to the full depth adds nothing new.
    assert _policy(_config(None, mixed_width=9), 3).reachable_widths() == [3]
    # Unset leaves the reachable set exactly as it was.
    assert _policy(_config(None), 3).reachable_widths() == [3]


def test_no_mixed_width_configured_is_none() -> None:
    assert _policy(_config(None), 3).mixed is None
    # Set, but on a pipeline that does not speculate at all.
    assert _policy(_config(None, mixed_width=3), 0).mixed is None


def test_mixed_steps_that_do_not_verify_resolve_to_width_zero() -> None:
    """Whether mixed steps verify and how much they verify are one setting
    once resolved, so a configured width cannot leak past the switch."""
    policy = _policy(_config(None, mixed_width=2), 3, mixed_steps_verify=False)
    assert policy.mixed == 0
    assert not policy.verifies_mixed_steps


def test_max_mixed_width_bounds_what_a_mixed_step_verifies() -> None:
    """The scheduler reserves this many tokens per decode row."""
    off = _policy(_config(None), 3, mixed_steps_verify=False)
    assert off.max_mixed_width == 0
    assert _policy(_config(None), 3).max_mixed_width == 3
    assert _policy(_config(None, mixed_width=1), 3).max_mixed_width == 1
    # The schedule picks a width by batch size, which is not known ahead.
    assert _policy(_config([(1, 8, 1)]), 3).max_mixed_width == 3


# ---------------------------------------------------------------------------
# the schedule as it arrives from SpeculativeConfig
# ---------------------------------------------------------------------------


def _config(
    schedule: list[tuple[int, int, int]] | None,
    *,
    method: str = "eagle",
    mixed_width: int | None = None,
    widths: str | None = None,
    min_batch_size: int = 1,
    configured: int | None = 3,
) -> SpeculativeConfig:
    return SpeculativeConfig(
        speculative_method=cast(Any, method),
        num_speculative_tokens=widths if widths is not None else configured,
        num_speculative_tokens_mixed_batch=mixed_width,
        adaptive_speculative_min_batch_size=min_batch_size,
        num_speculative_tokens_per_batch_size=(
            None
            if schedule is None
            else [
                VerifyWidthRange(
                    batch_start=start, batch_end=end, num_tokens=count
                )
                for start, end, count in schedule
            ]
        ),
    )


def _policy(
    config: SpeculativeConfig,
    num_speculative_tokens: int,
    *,
    mixed_steps_verify: bool = True,
    max_batch_size: int = 8,
) -> SpecWidthPolicy:
    return SpecWidthPolicy.from_config(
        config,
        num_speculative_tokens,
        max_batch_size=max_batch_size,
        mixed_steps_verify=mixed_steps_verify,
    )


def test_a_skippable_drafter_skips_where_the_schedule_reaches_zero() -> None:
    policy = SpecWidthPolicy.from_config(
        _config([(1, 2, 3), (3, 8, 0)]),
        3,
        max_batch_size=8,
        mixed_steps_verify=False,
        skippable_draft=True,
    )
    assert policy.skips_draft
    assert policy.draft_width(2) == 3
    assert policy.draft_width(5) == 0


def test_only_a_schedule_that_reaches_zero_declares_the_draft_rows() -> None:
    assert not declares_skippable_draft(None)
    assert not declares_skippable_draft(_config(None))
    assert not declares_skippable_draft(_config([(1, 2, 3), (3, 8, 1)]))
    for method in ("eagle", "mtp", "dflash"):
        assert declares_skippable_draft(
            _config([(1, 2, 3), (3, 8, 0)], method=method)
        )


def test_a_nonzero_mixed_width_keeps_the_drafter_running() -> None:
    """A mixed step reads its own width, not the schedule, so it would find
    nothing to verify after a step the schedule skipped."""
    policy = SpecWidthPolicy.from_config(
        _config([(1, 2, 3), (3, 8, 0)], mixed_width=2),
        3,
        max_batch_size=8,
        mixed_steps_verify=True,
        skippable_draft=True,
    )
    assert not policy.skips_draft
    assert policy.draft_width(5) == 3


def test_a_drafter_that_cannot_skip_always_drafts_in_full() -> None:
    policy = _policy(_config([(1, 2, 3), (3, 8, 0)]), 3)
    assert not policy.skips_draft
    assert policy.draft_width(5) == 3


def test_no_schedule_leaves_the_width_at_the_configured_depth() -> None:
    assert _policy(_config(None), 3).by_batch_size is None
    # A schedule set on a pipeline that does not speculate at all.
    assert _policy(_config([(1, 8, 1)]), 0).by_batch_size is None


def test_schedule_builds_a_dense_lookup() -> None:
    config = _config([(1, 2, 3), (3, 8, 1)])
    assert _policy(config, 3).by_batch_size == [0, 3, 3, 1, 1, 1, 1, 1, 1]


def test_block_drafters_apply_the_schedule_too() -> None:
    """A block drafter's block width is baked into its checkpoint, but the
    target still only verifies a prefix of that block per the schedule --
    the draft itself always produces the full block regardless.
    """
    config = _config([(1, 2, 3), (3, 8, 1)], method="dflash")
    assert config.num_speculative_tokens_per_batch_size is not None
    assert _policy(config, 3).by_batch_size == [0, 3, 3, 1, 1, 1, 1, 1, 1]


def test_capture_table_holds_each_batch_sizes_width() -> None:
    config = _config([(1, 2, 3), (3, 8, 1)])
    assert _policy(config, 3).widths_by_batch_size(4) == [
        [3],
        [3],
        [3],
        [1],
        [1],
    ]
    assert _policy(_config(None), 3).widths_by_batch_size(2) == [[3]] * 3


def test_config_rejects_a_schedule_with_a_gap_at_the_front() -> None:
    with pytest.raises(ValueError, match="must start at batch size 1"):
        _config([(2, 8, 1)])


# ---------------------------------------------------------------------------
# the host mirror of the device realize-scatter
# ---------------------------------------------------------------------------
#
# The mirror has to trim the previous step's proposals to this step's verify
# width exactly as the device graph does. The previous step always drafted the
# configured depth, so once a step verifies fewer than it drafted the two
# arrays stop having the same width -- and mirroring untrimmed raised
# "could not broadcast input array from shape (3,) into shape (1,)".

_MAGIC = -7


def test_mirror_trims_to_a_narrower_verify_width() -> None:
    """Drafted 3, verifying 1: the tail is dropped, not an error."""
    realized = _host_mirror_realized_drafts(
        np.full((2, 1), _MAGIC, dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        np.array([[11, 12, 13], [21, 22, 23]], dtype=np.int64),
    )
    np.testing.assert_array_equal(realized, np.array([[11], [21]]))


def test_mirror_leaves_equal_widths_unchanged() -> None:
    prev_next = np.array([[11, 12, 13], [21, 22, 23]], dtype=np.int64)
    realized = _host_mirror_realized_drafts(
        np.full((2, 3), _MAGIC, dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        prev_next,
    )
    np.testing.assert_array_equal(realized, prev_next)


def test_mirror_of_a_zero_verify_width_is_an_empty_array() -> None:
    """A prefill->decode boundary step verifies nothing."""
    realized = _host_mirror_realized_drafts(
        np.zeros((2, 0), dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        np.array([[11, 12, 13], [21, 22, 23]], dtype=np.int64),
    )
    assert realized.shape == (2, 0)


def _prepare_synthesis(
    *,
    configured: int,
    schedule: list[tuple[int, int, int]] | None = None,
    widths: str | None = None,
    max_batch: int = 4,
) -> OverlapTextGenerationPipeline[Any]:
    """Runs ``prepare_graph_synthesis_buckets`` against a real aligner."""
    config = _config(schedule, widths=widths, configured=configured)
    pipeline = object.__new__(OverlapTextGenerationPipeline)
    pipeline._spec_decode_state = cast(
        Any, type("_S", (), {"num_speculative_tokens": configured})()
    )
    pipeline._pipeline_config = cast(
        Any, type("_P", (), {"speculative": config})()
    )
    pipeline._max_batch_size = max_batch
    pipeline._spec_width_policy = SpecWidthPolicy.from_config(
        config, configured, max_batch, mixed_steps_verify=True
    )
    pipeline._kv_manager = cast(
        Any,
        type(
            "_KV",
            (),
            {
                "params": MHAKVCacheParams(
                    dtype=DType.bfloat16,
                    head_dim=64,
                    num_layers=2,
                    devices=[DeviceRef.GPU()],
                    n_kv_heads=8,
                ),
                "effective_max_seq_length": None,
            },
        )(),
    )
    pipeline._pipeline_model = cast(
        Any, type("_M", (), {"max_seq_len": 2048})()
    )
    OverlapTextGenerationPipeline.prepare_graph_synthesis_buckets(pipeline)
    return pipeline


def test_synthesis_names_every_unservable_width() -> None:
    with pytest.raises(
        ValueError, match=r"a step verifying \[1, 2\] cannot be served"
    ):
        _prepare_synthesis(
            configured=3, schedule=[(1, 1, 3), (2, 2, 2), (3, 4, 1)]
        )


def test_synthesis_refuses_adaptive_widths() -> None:
    with pytest.raises(
        ValueError, match=r"a step verifying \[1, 2\] cannot be served"
    ):
        _prepare_synthesis(configured=3, widths="1-3")


@pytest.mark.parametrize(
    "schedule", [[(1, 4, 3)], None], ids=["unnarrowed", "unscheduled"]
)
def test_synthesis_accepts_an_unnarrowed_schedule(
    schedule: list[tuple[int, int, int]] | None,
) -> None:
    pipeline = _prepare_synthesis(configured=3, schedule=schedule)
    assert pipeline._synthesis_aligner is not None


SCHEDULE = [(1, 8, 7), (9, 16, 3), (17, 32, 1)]


def _candidates(
    widths: str | None = None,
    schedule: list[tuple[int, int, int]] | None = None,
    *,
    configured: int = 7,
    max_batch: int = 32,
) -> list[int]:
    return _policy(
        _config(schedule, widths=widths, configured=configured),
        configured,
        max_batch_size=max_batch,
    ).decode_widths(max_batch)


@pytest.mark.parametrize(
    ("widths", "expected"), [("1,3,5", [1, 3, 5]), ("5,1,3,1", [1, 3, 5])]
)
def test_candidates_are_the_named_widths(
    widths: str, expected: list[int]
) -> None:
    assert _candidates(widths, configured=5) == expected


def test_a_range_expands_to_every_width_it_names() -> None:
    assert _candidates("1-4", configured=4) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("widths", "schedule"),
    [(None, None), ("1,3,7", None), ("1-7", None), (None, SCHEDULE)],
    ids=["unset", "explicit", "range", "schedule"],
)
def test_bitmask_widths_match_the_candidates(
    widths: str | None, schedule: list[tuple[int, int, int]] | None
) -> None:
    """A width the bitmask lacks fails the step with "no allocated buffer"."""
    policy = _policy(
        _config(schedule, widths=widths, configured=7), 7, max_batch_size=32
    )
    assert policy.reachable_widths() == policy.decode_widths(32)


def test_adaptive_widths_do_not_depend_on_the_batch_ceiling() -> None:
    """Graph capture derives widths at a lower batch ceiling than the bitmask."""
    assert _candidates("1,3,7", max_batch=4) == _candidates("1,3,7")


def test_adaptive_table_offers_every_candidate_at_every_batch_size() -> None:
    """The default floor of 1 captures what it did before the floor existed."""
    config = _config(None, widths="1,3,7", configured=7)
    assert _policy(config, 7).widths_by_batch_size(3)[1:] == [[1, 3, 7]] * 3


def test_adaptive_table_keeps_only_the_widest_below_the_floor() -> None:
    config = _config(None, widths="1,3,7", min_batch_size=3, configured=7)
    assert _policy(config, 7).widths_by_batch_size(4) == [
        [7],
        [7],
        [7],
        [1, 3, 7],
        [1, 3, 7],
    ]


def test_the_floor_does_not_shrink_the_bitmask_widths() -> None:
    """A narrow width stays reachable at batch sizes above the floor."""
    config = _config(None, widths="1,3,7", min_batch_size=64, configured=7)
    policy = _policy(config, 7, max_batch_size=32)
    assert policy.reachable_widths() == [1, 3, 7]


def test_a_floor_without_adaptive_widths_is_refused() -> None:
    with pytest.raises(
        ValueError, match="requires a width list in --num-speculative-tokens"
    ):
        _config(None, min_batch_size=4)


def test_adaptive_widths_and_a_schedule_are_exclusive() -> None:
    with pytest.raises(ValueError, match="set only one"):
        _config(SCHEDULE, widths="1,3")


@pytest.mark.parametrize(
    ("widths", "message"),
    [
        ("0", "verifies 0 drafts"),
        ("1,0,3", "verifies 0 drafts"),
        ("-1", "as a verify width"),
        ("1,three", "as a verify width"),
        ("3,", "as a verify width"),
        ("all", "as a verify width"),
        ("5-3", "starts above its end"),
        ("1-65", "names 65 widths"),
        ("1_0", "as a verify width"),
        ("\uff19", "as a verify width"),
        ("\x1c5", "as a verify width"),
        ("2-\x1f3", "as a verify width"),
        (str(2**64), "as a verify width"),
        ([], "must name at least one width"),
        ([0, 3], "use an integer of at least 1"),
        (["3", 5], "use an integer of at least 1"),
        ((True, 5), "use an integer of at least 1"),
        ((3, 2**64), "use an integer of at least 1"),
    ],
)
def test_invalid_verify_widths_are_refused_at_config_read(
    widths: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        SpeculativeConfig.model_validate({"num_speculative_tokens": widths})


@pytest.mark.parametrize(
    ("widths", "k", "ladder"),
    [
        (5, 5, None),
        ([5], 5, None),
        ([5, 3, 3], 5, (3, 5)),
        ((5, 3, 3), 5, (3, 5)),
        ("5,3,3", 5, (3, 5)),
        ("5,3-4,3", 5, (3, 4, 5)),
        ("\x852\xa0-\u202f3,5\u3000", 5, (2, 3, 5)),
        ("5,5", 5, None),
    ],
)
def test_verify_width_preserves_k_and_ladder_on_config_round_trip(
    widths: int | str | list[int] | tuple[int, ...],
    k: int,
    ladder: tuple[int, ...] | None,
) -> None:
    config = SpeculativeConfig.model_validate(
        {"num_speculative_tokens": widths}
    )
    serialized = config.model_dump()
    assert serialized["num_speculative_tokens"] == (
        ",".join(map(str, ladder)) if ladder else k
    )
    assert "verify_widths" not in serialized
    restored = SpeculativeConfig.model_validate_json(config.model_dump_json())
    assert restored.num_speculative_tokens == k
    assert restored.adaptive_verify_widths == ladder
    assert restored == config


def test_internal_width_field_is_not_a_config_key() -> None:
    with pytest.raises(ValueError, match="verify_widths"):
        SpeculativeConfig.model_validate({"verify_widths": "3,5"})


def _adaptive_pipeline(
    widths: str = "1,3,7",
    *,
    configured: int = 7,
    mixed_width: int | None = None,
    min_batch_size: int = 1,
) -> OverlapTextGenerationPipeline[Any]:
    """A pipeline wired from the flag the way ``__init__`` wires one."""
    policy = _policy(
        _config(
            None,
            widths=widths,
            mixed_width=mixed_width,
            min_batch_size=min_batch_size,
            configured=configured,
        ),
        configured,
        max_batch_size=32,
    )
    assert policy.adaptive is not None
    pipeline = object.__new__(OverlapTextGenerationPipeline)
    pipeline._spec_decode_state = cast(
        Any, type("_S", (), {"num_speculative_tokens": configured})()
    )
    pipeline._spec_width_policy = policy
    pipeline._adaptive_width = AdaptiveVerifyWidth(
        policy.adaptive, min_batch_size=policy.adaptive_min_batch_size
    )
    return pipeline


def _width_of(
    pipeline: OverlapTextGenerationPipeline[Any], inputs: _Inputs
) -> int:
    return OverlapTextGenerationPipeline._verify_width(
        pipeline, cast(Any, inputs)
    )


def _metrics(
    rows: int, width: int, fraction: float
) -> _SpeculativeDecodingMetrics:
    """Metrics a step verifying ``width`` drafts over ``rows`` could report."""
    rows = rows if width else 0
    accepted = min(width, round(width * fraction))
    return _SpeculativeDecodingMetrics(
        num_speculative_tokens=width,
        accepted_per_position=[rows] * accepted + [0] * (width - accepted),
        num_verifications=rows,
    )


@dataclass
class _Batch:
    inputs: _Inputs


def _stats(
    seconds: float, early_sync_duration_s: float | None = None
) -> CompletedBatchStats:
    return CompletedBatchStats(
        batch_type=BatchType.TG,
        batch_size=0,
        num_input_tokens=0,
        num_context_tokens=0,
        execution_time_s=seconds,
        early_sync_duration_s=early_sync_duration_s,
    )


def _record(
    pipeline: OverlapTextGenerationPipeline[Any],
    inputs: _Inputs,
    metrics: _SpeculativeDecodingMetrics,
    stats: CompletedBatchStats | None,
) -> None:
    OverlapTextGenerationPipeline._record_spec_decode_metrics(
        pipeline, cast(Any, _Batch(inputs)), metrics, stats
    )


def _steep(width: int) -> float:
    """A step time that each verified draft raises by half."""
    return 1 + 0.5 * width


def _step(
    pipeline: OverlapTextGenerationPipeline[Any],
    inputs: _Inputs,
    fraction: float,
    step_time: Callable[[int], float] = _steep,
) -> int:
    """Resolves one step's width, then trains on that step at that width."""
    width = _width_of(pipeline, inputs)
    _record(
        pipeline,
        inputs,
        _metrics(len(inputs.flat_batch), width, fraction),
        _stats(step_time(width)),
    )
    return width


def test_low_acceptance_narrows_and_high_acceptance_widens() -> None:
    pipeline = _adaptive_pipeline()
    inputs = _decode_batches(4)
    assert _width_of(pipeline, inputs) == 7
    for _ in range(30):
        _step(pipeline, inputs, 0.0)
    assert _width_of(pipeline, inputs) == 1
    for _ in range(200):
        _step(pipeline, inputs, 1.0)
    assert _width_of(pipeline, inputs) == 7


def test_below_the_floor_a_narrow_width_rounds_up_to_a_captured_one() -> None:
    pipeline = _adaptive_pipeline(min_batch_size=10)
    for _ in range(30):
        _step(pipeline, _decode_batches(12), 0.0)
    # 9 and 10 share 12's bucket, but only 10 captured the narrow widths.
    assert _width_of(pipeline, _decode_batches(10)) == 1
    assert _width_of(pipeline, _decode_batches(9)) == 7


@pytest.mark.parametrize(
    ("steps_below_floor", "widens"), [(0, False), (40, True)]
)
def test_rounded_up_steps_below_the_floor_train_acceptance(
    steps_below_floor: int, widens: bool
) -> None:
    """Steps widened by the floor measure the drafts a narrow bucket skips."""
    pipeline = _adaptive_pipeline(min_batch_size=8)
    for _ in range(30):
        _step(pipeline, _decode_batches(16), 1 / 7)
    assert _width_of(pipeline, _decode_batches(16)) == 1
    for _ in range(steps_below_floor):
        assert _step(pipeline, _decode_batches(4), 1.0) == 7
    for _ in range(5):
        _step(pipeline, _decode_batches(16), 1.0)
    assert (_width_of(pipeline, _decode_batches(16)) > 1) is widens


def test_a_step_in_flight_across_a_switch_times_its_own_width() -> None:
    """Were a width-7 step's time filed under width 1, width 1 would look
    slow and the width would switch back."""
    pipeline = _adaptive_pipeline()
    inputs = _decode_batches(4)
    for _ in range(30):
        _step(pipeline, inputs, 0.0)
    assert _width_of(pipeline, inputs) == 1
    _record(pipeline, inputs, _metrics(4, 7, 0.0), _stats(100.0))
    for _ in range(9):
        _step(pipeline, inputs, 0.0)
    assert _width_of(pipeline, inputs) == 1


@pytest.mark.parametrize(
    ("early_sync_duration_s", "widens"), [(None, True), (0.01, False)]
)
def test_an_early_synced_step_is_not_timed(
    early_sync_duration_s: float | None, widens: bool
) -> None:
    pipeline = _adaptive_pipeline()
    inputs = _decode_batches(4)
    for _ in range(30):
        _step(pipeline, inputs, 0.0)
    assert _width_of(pipeline, inputs) == 1
    for _ in range(5):
        width = _width_of(pipeline, inputs)
        _record(
            pipeline,
            inputs,
            _metrics(4, width, 0.0),
            _stats(100.0, early_sync_duration_s),
        )
    assert (_width_of(pipeline, inputs) > 1) is widens


def test_a_mixed_batch_still_takes_the_mixed_width() -> None:
    pipeline = _adaptive_pipeline(mixed_width=2)
    assert _width_of(pipeline, _mixed_batch(4)) == 2


def test_every_width_is_captured_at_its_batch_size() -> None:
    """Graph capture probes only these widths; any other fails replay."""
    rng = random.Random(0)
    for _ in range(300):
        pipeline = _adaptive_pipeline(min_batch_size=rng.randrange(1, 33))
        for _ in range(rng.randrange(1, 60)):
            batch_size = rng.randrange(1, 33)
            width = _step(
                pipeline,
                _decode_batches(batch_size),
                rng.random(),
                lambda width: _steep(width) * rng.uniform(0.9, 1.1),
            )
            assert (
                width
                in pipeline._spec_width_policy.widths_by_batch_size(32)[
                    batch_size
                ]
            )


@pytest.mark.parametrize(
    ("inputs", "metrics"),
    [
        (
            _decode_batches(4),
            _SpeculativeDecodingMetrics(
                num_speculative_tokens=7, num_verifications=0
            ),
        ),
        (_mixed_batch(3), _metrics(rows=4, width=7, fraction=0.0)),
    ],
    ids=["verified-nothing", "mixed-batch"],
)
def test_batches_without_decode_evidence_do_not_train(
    inputs: _Inputs, metrics: _SpeculativeDecodingMetrics
) -> None:
    pipeline = _adaptive_pipeline()
    for _ in range(50):
        _record(pipeline, inputs, metrics, _stats(_steep(7)))
    assert _width_of(pipeline, _decode_batches(4)) == 7


def _speculative_from_cli(argv: list[str]) -> SpeculativeConfig:
    """Drives the generated flags into a ``SpeculativeConfig``."""
    captured: dict[str, Any] = {}

    @click.command()
    @config_to_flag(SpeculativeConfig)
    def cli(**kwargs: Any) -> None:
        captured.update(kwargs)

    result = CliRunner().invoke(cli, argv)
    assert result.exit_code == 0, result.output
    spec = PipelineArgs.from_flat_kwargs(**captured).speculative
    assert spec is not None
    return spec


@pytest.mark.parametrize(
    ("widths", "ladder"),
    [("5", None), ("1,3,5", (1, 3, 5)), ("1-5", (1, 2, 3, 4, 5))],
)
def test_the_generated_flag_reaches_the_speculative_config(
    widths: str, ladder: tuple[int, ...] | None
) -> None:
    spec = _speculative_from_cli(
        ["--speculative-method", "eagle", "--num-speculative-tokens", widths]
    )
    assert spec.num_speculative_tokens == 5
    assert spec.adaptive_verify_widths == ladder


def test_the_flag_is_unset_by_default() -> None:
    spec = _speculative_from_cli(["--speculative-method", "eagle"])
    assert spec.adaptive_verify_widths is None
    assert spec.adaptive_speculative_min_batch_size == 1


def test_the_generated_floor_flag_reaches_the_speculative_config() -> None:
    spec = _speculative_from_cli(
        [
            "--speculative-method",
            "eagle",
            "--num-speculative-tokens",
            "1-5",
            "--adaptive-speculative-min-batch-size",
            "16",
        ]
    )
    assert spec.adaptive_speculative_min_batch_size == 16
