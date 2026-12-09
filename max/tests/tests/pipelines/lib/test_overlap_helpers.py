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
"""Tests the overlap helpers an export ships: which ones, how they are
sized, and that an artifact stores them as hashed ``model`` roles."""

from __future__ import annotations

import dataclasses
import json
import unittest.mock
from pathlib import Path

import numpy as np
import pytest
from max._artifact import overlap_helpers
from max._artifact.model_artifact import ModelArtifact
from max._artifact.overlap_helpers import (
    REALIZE_INPLACE_MEF,
    SPEC_REALIZE_INPLACE_MEF,
    SPEC_REALIZE_MIXED_INPLACE_MEF,
    HelperRole,
    SpecFeed,
    artifact_helper_builds,
    attention_cache_count,
    compile_helpers,
    helper_builds,
    spec_realize_inplace_dp_graph_name,
    spec_realize_mixed_inplace_graph_name,
)
from max._artifact.pipeline_modules import PipelineModules
from max._artifact.serialization import deserialize, serialize
from max._artifact.value_types import ArtifactError
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph
from max.nn.kv_cache import (
    MHAKVCacheParams,
    MLAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.tensor.sharding import BufferLayout

_PLAIN = 4


def _tree(**children: object) -> MultiKVCacheParams:
    tree = unittest.mock.MagicMock(spec=MultiKVCacheParams)
    tree.children = children
    return tree


def test_the_plain_helpers_are_shipped_without_a_spec_feed() -> None:
    names = [helper.name for helper in helper_builds(None)]
    assert len(names) == _PLAIN
    assert "overlap-realize-future-tokens.mef" not in names
    assert REALIZE_INPLACE_MEF in names
    assert all(helper.n_devices == 1 for helper in helper_builds(None))


def test_a_registry_spec_feed_spans_the_export_devices() -> None:
    builds = helper_builds(
        SpecFeed(tp=2, kv_groups=3, dp=2, next_draft_dtype=DType.int32)
    )
    by_name = {helper.name: helper for helper in builds}
    assert by_name[SPEC_REALIZE_INPLACE_MEF].n_devices == 2
    assert by_name[SPEC_REALIZE_MIXED_INPLACE_MEF].n_devices == 2


def test_attention_caches_are_counted_without_recurrent_state() -> None:
    params = _tree(
        target=_tree(
            sliding=unittest.mock.MagicMock(spec=MHAKVCacheParams),
            full=unittest.mock.MagicMock(spec=MHAKVCacheParams),
            mamba=unittest.mock.MagicMock(spec=RecurrentStateParams),
        ),
        draft=unittest.mock.MagicMock(spec=MLAKVCacheParams),
    )
    assert attention_cache_count(params) == 3


_FEED = HelperRole.SPEC_REALIZE_MIXED_INPLACE.value


def test_a_sampled_artifact_ships_the_one_feed_without_drafts() -> None:
    (feed,) = artifact_helper_builds(
        SpecFeed(tp=2, kv_groups=1, dp=2, drafts=False)
    )
    assert feed.name == _FEED
    assert feed.n_devices == 2
    graph = feed.build([DeviceRef.CPU()] * 2)
    assert graph.name == spec_realize_mixed_inplace_graph_name(
        2, 1, drafts=False
    )
    # Tokens and one cache length per device are written in place; then the
    # accepted counts, next tokens, row map, token offsets and bounds.
    assert len(graph.inputs) == 3 + 5
    assert int(graph.inputs[-1].tensor.shape[0]) == 3


def test_a_feed_without_drafts_takes_no_scores() -> None:
    with pytest.raises(ValueError, match="without drafts"):
        SpecFeed(
            tp=1, kv_groups=1, dp=1, drafts=False, draft_scores=True
        ).packed_build()([DeviceRef.CPU()])


@pytest.mark.parametrize("dp", [0, 1, 4])
def test_a_speculative_artifact_ships_its_one_feed_sliced_by_replica(
    dp: int,
) -> None:
    (helper,) = artifact_helper_builds(SpecFeed(tp=4, kv_groups=2, dp=dp))
    assert helper.name == _FEED
    assert helper.n_devices == 4
    graph = helper.build([DeviceRef.CPU()] * 4)
    # Every layout takes the replica bounds last, one more than the
    # replicas: a tensor-parallel export is one replica.
    bounds = graph.inputs[-1].tensor
    assert int(bounds.shape[0]) == max(dp, 1) + 1
    # Tokens, drafts, then each (group, device) cache length.
    caches = [value.buffer for value in graph.inputs[2 : 2 + 2 * 4]]
    assert all(cache.dtype == DType.uint32 for cache in caches)


def test_the_artifact_feed_advances_positions_for_an_mrope_graph() -> None:
    (helper,) = artifact_helper_builds(
        SpecFeed(tp=2, kv_groups=1, dp=2, positions=True)
    )
    graph = helper.build([DeviceRef.CPU()] * 2)
    # The positions follow the two cache lengths.
    positions = graph.inputs[4].buffer
    assert positions.dtype == DType.int64
    assert int(positions.shape[0]) == 3


def _executed(graph: object, *buffers: np.ndarray) -> None:
    session = InferenceSession(devices=[CPU()])
    model = session.load(graph)  # type: ignore[arg-type]
    model.execute(*[Buffer.from_numpy(value) for value in buffers])


def test_the_mixed_feed_lands_each_row_at_its_token_offset() -> None:
    """The mixed feed lands each bonus token at its token offset, widens
    int32 drafts, and advances each verify row's position window, which
    starts k positions later than its token offset for each row ahead. A
    departed row changes nothing."""
    feed = SpecFeed(
        tp=1, kv_groups=1, dp=1, next_draft_dtype=DType.int32, positions=True
    )
    (mixed,) = [
        helper
        for helper in artifact_helper_builds(feed)
        if helper.name == HelperRole.SPEC_REALIZE_MIXED_INPLACE.value
    ]
    graph = mixed.build([DeviceRef.from_device(CPU())])
    # As the engine stages a mixed step: row 0 prefills 5 tokens, rows 1 and
    # 2 verify one token each. The tokens hold no drafts; the positions hold
    # each row's 2 drafts after its tokens, so rows 1 and 2 start at 7 and 10.
    # The third previous row has left; the engine stages it at the skip
    # sentinels, the token count and the current row count.
    tokens = np.zeros(7, dtype=np.int64)
    drafts = np.zeros((3, 2), dtype=np.int64)
    cache = np.full(3, 10, dtype=np.uint32)
    staged = np.arange(13, dtype=np.int64)
    positions = np.tile(staged, (3, 1))
    _executed(
        graph,
        tokens,
        drafts,
        cache,
        positions,
        np.array([1, 0, 0], dtype=np.int64),  # accepted
        np.array([7, 8, 9], dtype=np.int64),  # next tokens
        np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32),  # next drafts
        np.array([1, 2, 3], dtype=np.int64),  # previous row -> current row
        np.array([5, 6, 7], dtype=np.int64),  # token offsets
        np.array([0, 3], dtype=np.int64),  # replica bounds
    )
    np.testing.assert_array_equal(tokens, [0] * 5 + [7, 8])
    np.testing.assert_array_equal(drafts, [[0, 0], [1, 2], [3, 4]])
    np.testing.assert_array_equal(cache, [10, 12, 11])
    expected = staged.copy()
    expected[7:10] += 2
    expected[10:13] += 1
    np.testing.assert_array_equal(positions, np.tile(expected, (3, 1)))


def test_the_feed_without_drafts_lands_tokens_and_bumps_lengths() -> None:
    """A sampled step's feed lands each previous row's token at its token
    offset and bumps the row's cache length (and position) by its staged
    accepted count plus one: -1 keeps the length the host staged."""
    (feed,) = artifact_helper_builds(
        SpecFeed(tp=1, kv_groups=1, dp=1, positions=True, drafts=False)
    )
    graph = feed.build([DeviceRef.from_device(CPU())])
    # Row 0 prefills 3 tokens, rows 1 and 2 decode one each; the third
    # previous row has left, at the skip sentinels.
    tokens = np.zeros(5, dtype=np.int64)
    cache = np.full(3, 10, dtype=np.uint32)
    staged = np.arange(5, dtype=np.int64)
    positions = np.tile(staged, (3, 1))
    _executed(
        graph,
        tokens,
        cache,
        positions,
        np.array([0, -1, 0], dtype=np.int64),  # accepted
        np.array([7, 8, 9], dtype=np.int64),  # next tokens
        np.array([1, 2, 3], dtype=np.int64),  # previous row -> current row
        np.array([3, 4, 5], dtype=np.int64),  # token offsets
        np.array([0, 3], dtype=np.int64),  # replica bounds
    )
    np.testing.assert_array_equal(tokens, [0, 0, 0, 7, 8])
    np.testing.assert_array_equal(cache, [10, 11, 10])
    expected = staged.copy()
    expected[3] += 1
    np.testing.assert_array_equal(positions, np.tile(expected, (3, 1)))


@pytest.mark.parametrize("packed", [False, True], ids=["inplace", "mixed"])
def test_the_scored_feed_scatters_each_rows_scores(packed: bool) -> None:
    """The `_scores` builds land the previous step's draft scores beside its
    drafts: each surviving row's leading k scores at its flat offset in the
    scores destination, a wider previous step trimmed to k, and a departed
    row skipped — the same scatter for the in-place and mixed builds, whose
    only difference is where the bonus token lands."""
    feed = SpecFeed(
        tp=1,
        kv_groups=1,
        dp=1,
        next_draft_dtype=DType.int32,
        draft_scores=True,
    )
    build = feed.packed_build() if packed else feed.build()
    graph = build([DeviceRef.from_device(CPU())])
    # Two previous rows survive into a 3-row batch; the departed third gets the
    # OOB sentinel the scatter skips, and the 3 previous drafts trim to k=2.
    drafts = np.zeros((3, 2), dtype=np.int64)
    scores = np.full(6, 9.0, dtype=np.float32)
    cache = np.full(3, 10, dtype=np.uint32)
    accepted = np.array([1, 2, 0], dtype=np.int64)
    next_tokens = np.array([7, 8, 9], dtype=np.int64)
    next_drafts = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.int32)
    prev_scores = np.array(
        [[0.5, 0.25, 0.125], [1.5, 1.25, 0.375], [2.5, 2.25, 0.625]],
        dtype=np.float32,
    )
    row_map = np.array([1, 2, 3], dtype=np.int64)
    splits = np.array([0, 3], dtype=np.int64)
    if not packed:
        tokens = np.zeros(3, dtype=np.int64)
        _executed(
            graph,
            tokens,
            drafts,
            scores,
            cache,
            accepted,
            next_tokens,
            next_drafts,
            prev_scores,
            row_map,
            splits,
        )
        # The bonus token lands at its row; the departed row's is skipped.
        np.testing.assert_array_equal(tokens, [0, 7, 8])
    else:
        tokens = np.zeros(10, dtype=np.int64)
        # Row 0's bonus token lands at packed token offset 4, row 1's at 7;
        # 10 is the skip sentinel for a 10-token input.
        offsets = np.array([4, 7, 10], dtype=np.int64)
        _executed(
            graph,
            tokens,
            drafts,
            scores,
            cache,
            accepted,
            next_tokens,
            next_drafts,
            prev_scores,
            row_map,
            offsets,
            splits,
        )
        np.testing.assert_array_equal(tokens, [0] * 4 + [7, 0, 0, 8, 0, 0])
    # Drafts and scores take the same path: each surviving row's leading k, at
    # its row in the drafts and its flat offset (row k stride) in the scores.
    np.testing.assert_array_equal(drafts, [[0, 0], [1, 2], [4, 5]])
    # Dyadic values, exact in float32: the scatter copies the previous
    # step's scores bit for bit.
    np.testing.assert_array_equal(scores, [9.0, 9.0, 0.5, 0.25, 1.5, 1.25])
    # The cache lengths bump by each surviving row's accepted count plus
    # one, sliced by the one replica's whole-batch bounds.
    np.testing.assert_array_equal(cache, [10, 12, 13])


def test_a_scored_feed_builds_the_scores_graph() -> None:
    """A per-row verify boot's feed also scatters the previous step's draft
    scores, under the ``_scores`` name the boot's gate demands."""
    devices = [DeviceRef.CPU()] * 8
    plain = SpecFeed(tp=8, kv_groups=6, dp=8, next_draft_dtype=DType.int32)
    scored = dataclasses.replace(plain, draft_scores=True)
    assert scored.build()(devices).name == spec_realize_inplace_dp_graph_name(
        8, 6, DType.int32, draft_scores=True
    )
    assert len(scored.build()(devices).inputs) == (
        len(plain.build()(devices).inputs) + 2
    )


def test_the_tensor_parallel_feed_refuses_draft_scores() -> None:
    """The tensor-parallel feed has no scores destination, so asking it for
    scores fails at construction instead of building a feed without them."""
    with pytest.raises(ValueError, match="draft_scores requires"):
        SpecFeed(tp=8, kv_groups=6, draft_scores=True)


def _stub_compile(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replaces the engine so a helper compiles to a MEF writer, and returns
    the device count of each session it opens."""
    sessions: list[int] = []

    class FakeSession:
        def __init__(self, devices: list[CPU]) -> None:
            sessions.append(len(devices))

        def compile(self, graph: Graph) -> object:
            name = graph.name

            def write(path: str | Path) -> None:
                Path(path).write_text(name)

            return unittest.mock.Mock(export_mef=write)

    monkeypatch.setattr(overlap_helpers, "InferenceSession", FakeSession)
    return sessions


def test_the_compiled_feed_is_a_hashed_model_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = _stub_compile(monkeypatch)
    devices = [CPU()]
    helpers = compile_helpers(
        devices, artifact_helper_builds(SpecFeed(tp=1, kv_groups=2, dp=1))
    )
    assert list(helpers) == [_FEED]
    assert sessions == [1]
    feed = helpers[_FEED]
    # Tokens, drafts and two cache lengths are written in place.
    assert [isinstance(layout, BufferLayout) for layout in feed.in_layouts] == [
        True
    ] * 4 + [False] * 6
    assert feed.out_layouts == []

    dest = serialize(
        ModelArtifact(model=PipelineModules(helpers)), tmp_path / "a"
    )
    files = json.loads((dest / "metadata.json").read_text())["files"]
    assert f"{_FEED}/model.mef" in files
    loaded = deserialize(dest).model
    assert loaded is not None
    assert sorted(loaded.roles) == sorted(helpers)


def test_a_helper_wider_than_the_export_is_refused() -> None:
    with pytest.raises(ArtifactError, match="spans 8 devices"):
        compile_helpers(
            [CPU()], artifact_helper_builds(SpecFeed(tp=8, kv_groups=1))
        )
