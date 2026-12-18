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
"""Tests the captured-output mapping the device-graph warmup uses.

A ModuleV3 decoder compiled directly returns a ``TailOutputs`` tree, whose
leaves are named ``logits``, ``hidden_states`` and ``state``. The mapping
must read that tree and a positional one, not only a registered decoder's
grouped tree. These construct the three trees and map them; no graph is
compiled and no device is used.
"""

from __future__ import annotations

import numpy as np
import pytest
from max import tree
from max.driver import Buffer
from max.nn.legacy.graph_groups import DecoderOutputs, HiddenStates, Logits
from max.nn.outputs import LogitRows
from max.pipelines.lib.graph_capture import (
    _model_outputs_from_paths,
    _release_graph_capture_outputs_to_borrowed,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelOutputs
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.request_state import RequestStateGroup
from max.tensor import Tensor


def _paths(value: object) -> tuple[str, ...]:
    """Returns the leaf paths the captured output tree would carry."""
    return tree.flatten(value)[1].leaf_paths


def _buffer() -> Buffer:
    """Returns a host buffer standing in for a captured output."""
    return Buffer.from_numpy(np.zeros(1, np.float32))


def _tensor() -> Tensor:
    """Returns a tail leaf; the mapping only moves the reference."""
    return object.__new__(Tensor)


def test_a_captured_graph_maps_its_outputs_by_their_leaf_paths() -> None:
    """A grouped, a unified-tail and a positional tree each map to fields."""
    last, logits, hidden, state = (_buffer() for _ in range(4))

    # A registered decoder names its groups; a state-returning graph wraps
    # them in a tuple, so the paths read "0.logits.*" and "1.state.*".
    grouped = (
        DecoderOutputs(
            logits=Logits(next_token_logits=_tensor(), logits=_tensor()),
            hidden_states=HiddenStates({"last_token": (_tensor(),)}),
        ),
        RequestStateGroup(state=(state,)),
    )
    outputs = _model_outputs_from_paths(
        _paths(grouped), [last, logits, hidden, state], LogitRows.LAST
    )
    assert outputs.logits == logits
    assert outputs.next_token_logits == last
    assert outputs.hidden_states == (hidden,)

    # A decoder compiled directly: one logits tensor and its taps.
    tail = TailOutputs(
        logits=_tensor(),
        hidden_states=(_tensor(),),
        state=(_tensor(),),
    )
    outputs = _model_outputs_from_paths(
        _paths(tail), [logits, hidden, state], LogitRows.ALL
    )
    assert outputs.logits == logits
    assert outputs.next_token_logits is None
    assert outputs.hidden_states == (hidden,)

    # A positional tree names no field, so outputs map by position.
    tokens = _buffer()
    outputs = _model_outputs_from_paths(
        _paths((logits, last, tokens, hidden)),
        [logits, last, tokens, hidden],
        LogitRows.LAST,
    )
    assert outputs.logits == logits
    assert outputs.next_token_logits == last
    assert outputs.next_tokens == tokens
    assert outputs.hidden_states == (hidden,)


def test_a_graph_api_decoder_maps_its_logits_then_its_taps() -> None:
    """Without a traced tree, ``tap_count`` splits the buffers as the logits
    and one tensor per declared tap."""
    logits, tap = _buffer(), _buffer()
    outputs = _model_outputs_from_paths(
        (), [logits, tap], LogitRows.LAST, tap_count=1
    )
    assert outputs.logits == logits
    assert outputs.hidden_states == (tap,)
    assert outputs.next_tokens is None


def test_paths_and_buffers_of_different_counts_are_refused() -> None:
    last = _buffer()
    tail = TailOutputs(logits=_tensor(), hidden_states=(_tensor(),))
    with pytest.raises(ValueError, match="traced output leaves"):
        _model_outputs_from_paths(_paths(tail), [last], LogitRows.ALL)


def test_released_capture_outputs_keep_their_storage_and_taps() -> None:
    """Warmup outputs come back as borrowed wrappers: the logits, the next
    token slot and every tap point at the same storage."""
    logits, last = _buffer(), _buffer()
    taps = (_buffer(), _buffer())
    outputs = ModelOutputs(
        logits=logits, next_token_logits=last, hidden_states=taps
    )

    released = _release_graph_capture_outputs_to_borrowed(outputs)

    assert released is not outputs
    assert released.logits._data_ptr() == logits._data_ptr()
    assert released.next_token_logits is not None
    assert released.next_token_logits._data_ptr() == last._data_ptr()
    assert len(released.hidden_states) == len(taps)
    assert [tap._data_ptr() for tap in released.hidden_states] == [
        tap._data_ptr() for tap in taps
    ]
