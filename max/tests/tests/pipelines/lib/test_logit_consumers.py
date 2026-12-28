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
"""The serve consumers reading a step's rows on the host."""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import NonCallableMock

import numpy as np
import pytest
from max.driver import CPU, Buffer
from max.dtype import DType
from max.nn.outputs import LogitRows
from max.pipelines.context import LogProbabilities
from max.pipelines.lib import log_probabilities
from max.pipelines.lib.graph_capture import _model_outputs_from_paths
from max.pipelines.lib.interfaces.batch_processor import (
    process_ragged_kv_outputs,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelOutputs
from max.pipelines.lib.log_probabilities import LogProbabilitiesMixin
from max.pipelines.lib.pipeline_variants import text_generation
from max.pipelines.lib.pipeline_variants.text_generation import (
    TextGenerationPipeline,
)
from max.pipelines.sampling.sampling_logits_processor import (
    last_logit_rows,
    sample_logits_rows,
)


def test_sampler_slices_last_row() -> None:
    """The sampler takes each request's last row at ``(r + 1) * n - 1``."""
    width = 3
    rows = last_logit_rows(LogitRows.VERIFY, 2 * width, 2)
    assert rows is not None
    np.testing.assert_array_equal(rows, [(r + 1) * width - 1 for r in range(2)])

    logits = np.arange(2 * width * 4, dtype=np.float32).reshape(-1, 4)
    source = Buffer.from_numpy(logits)
    sample = sample_logits_rows(source, None, rows)
    np.testing.assert_array_equal(
        sample.to_numpy(), logits[[(r + 1) * width - 1 for r in range(2)]]
    )

    # The processors edit the sample in place, so it must never alias the
    # step's logits, which the echo path reads later. The identity-rows case
    # takes a separate branch of the copy.
    sample.to_numpy()[:] = -1.0
    np.testing.assert_array_equal(source.to_numpy(), logits)

    identity = sample_logits_rows(source, None, np.arange(6, dtype=np.int64))
    identity.to_numpy()[:] = -1.0
    np.testing.assert_array_equal(source.to_numpy(), logits)


def test_last_logit_rows_refuses_rows_outside_the_logits() -> None:
    with pytest.raises(ValueError, match="fall outside"):
        last_logit_rows(LogitRows.ALL, 2, 1, np.array([3], np.int64))


def test_a_last_rows_step_samples_its_logits_in_place() -> None:
    """Under last rows the positional capture map and the graph-API map set
    the next-token slot to the step's logits, so the sampler reads them with
    no copy, as the log-probability reader then does."""
    logits = Buffer.from_numpy(np.zeros((2, 4), np.float32))
    rows = last_logit_rows(LogitRows.LAST, 2, 2)
    mapped = (
        _model_outputs_from_paths((), [logits], LogitRows.LAST),
        process_ragged_kv_outputs(
            [logits], logit_row_kind=LogitRows.LAST, taps=()
        ),
    )
    for outputs in mapped:
        assert outputs.next_token_logits is logits
        assert (
            sample_logits_rows(logits, outputs.next_token_logits, rows)
            is logits
        )

    # Other rows leave the slot unset, and the sampler slices a copy the
    # processors may edit while the echo path reads the step's logits.
    outputs = _model_outputs_from_paths((), [logits], LogitRows.ALL)
    assert outputs.next_token_logits is None
    assert sample_logits_rows(logits, None, rows) is not logits


def test_logprob_reader_gathers_a_frame_padded_steps_last_rows() -> None:
    """A data-parallel step joins the replicas' cut frames, so the reader
    passes the kernel each request's last row, not the whole frame buffer."""
    logits_np = np.arange(4 * 4, dtype=np.float32).reshape(4, 4)
    logits = Buffer.from_numpy(logits_np)
    seen: list[np.ndarray] = []

    class _Spec:
        # A dynamic row count: the kernel takes the step's rows as they are.
        shape = (None, 4)
        dtype = DType.float32

    class _Model:
        input_metadata = (_Spec(),)

        def execute(self, kernel_logits: Buffer, *_: object) -> list[Buffer]:
            seen.append(kernel_logits.to_numpy())
            return [
                Buffer.from_numpy(np.zeros((3, 1), np.float32)),
                Buffer.from_numpy(np.zeros((3, 1), np.uint32)),
            ]

    class _Inputs:
        tokens = Buffer.from_numpy(np.arange(7, dtype=np.int64))
        input_row_offsets = Buffer.from_numpy(np.array([0, 3, 5, 7], np.uint32))

    class _State:
        _logprobs_device = CPU()
        _logprobs_model = _Model()
        logit_row_kind = LogitRows.LAST

    compute: Callable[..., list[LogProbabilities | None]] = (
        LogProbabilitiesMixin.compute_log_probabilities
    )
    output = compute(
        _State(),
        NonCallableMock(),
        _Inputs(),
        # Under last rows every mapper fills both slots with one tensor.
        ModelOutputs(logits=logits, next_token_logits=logits),
        Buffer.from_numpy(np.zeros(3, dtype=np.uint32)),
        batch_top_n=[0, 0, 0],
        batch_echo=[False, False, False],
    )

    assert output == [None, None, None]
    (kernel_rows,) = seen
    np.testing.assert_array_equal(kernel_rows, logits_np[[0, 1, 2]])


def test_logprob_reader_hands_the_kernel_every_row_under_all_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under all rows the kernel reads the step's logits as they are, one row
    per token."""
    seen: dict[str, object] = {}

    def kernel(*_: object, **kwargs: object) -> list[LogProbabilities | None]:
        seen.update(kwargs)
        return [None, None, None]

    monkeypatch.setattr(
        log_probabilities, "compute_log_probabilities_ragged", kernel
    )

    class _Inputs:
        tokens = Buffer.from_numpy(np.arange(7, dtype=np.int64))
        input_row_offsets = Buffer.from_numpy(np.array([0, 3, 5, 7], np.uint32))

    class _State:
        _logprobs_device = CPU()
        _logprobs_model = object()
        logit_row_kind = LogitRows.ALL

    compute: Callable[..., list[LogProbabilities | None]] = (
        LogProbabilitiesMixin.compute_log_probabilities
    )
    logits = Buffer.from_numpy(np.zeros((7, 4), np.float32))
    compute(
        _State(),
        NonCallableMock(),
        _Inputs(),
        ModelOutputs(logits=logits),
        Buffer.from_numpy(np.zeros(3, dtype=np.uint32)),
        batch_top_n=[0, 0, 0],
        batch_echo=[True, True, True],
    )

    assert seen["logits"] is logits
    assert "logit_row_offsets" not in seen


def test_echo_log_probabilities_read_the_processed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under all rows the log-probability reader gets the rows the
    processors edited, as it does under last rows."""
    logits = Buffer.from_numpy(np.zeros((5, 4), np.float32))
    rows = np.array([2, 4], dtype=np.int64)
    sampled: list[Buffer] = []

    def penalize(*, batch_logits: Buffer, **_: object) -> None:
        batch_logits.to_numpy()[:] = -1.0
        sampled.append(batch_logits)

    monkeypatch.setattr(text_generation, "apply_logits_processors", penalize)
    monkeypatch.setattr(
        text_generation,
        "FusedSamplingProcessor",
        lambda **_: NonCallableMock(),
    )
    pipeline = NonCallableMock()
    TextGenerationPipeline._sample(
        pipeline,
        NonCallableMock(enable_log_probs=True),
        [],
        None,
        NonCallableMock(),
        ModelOutputs(logits=logits),
        [],
        rows,
    )

    (sample,) = sampled
    read = pipeline._pipeline_model.compute_log_probabilities.call_args.args[2]
    assert (
        sample_logits_rows(read.logits, read.next_token_logits, rows) is sample
    )
