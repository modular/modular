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
"""Shared fixtures for benchmark unit tests."""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pytest
from max.benchmark import benchmark_serving
from max.benchmark.benchmark_shared.datasets import (
    DATASETS,
    ResolvedDataset,
)
from max.benchmark.benchmark_shared.datasets.types import RequestSamples
from tests.benchmark.benchmark_fakes import make_sampled_request


@pytest.fixture
def offline_dryrun_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock tokenizer + dataset loaders so ``--dry-run`` tests don't need network.

    Opt-in via ``pytestmark = pytest.mark.usefixtures("offline_dryrun_mocks")``
    at module scope. The unified dry-run path always loads the tokenizer
    and builds the dataset before printing its summary; the bazel
    sandbox blocks network, so anything that exercises
    ``main_with_parsed_args`` needs this. Tests that exercise
    ``resolve_dataset`` directly should *not* use this fixture.
    """
    mock_tokenizer = MagicMock(model_max_length=4096)
    monkeypatch.setattr(
        benchmark_serving, "get_tokenizer", lambda *a, **kw: mock_tokenizer
    )
    monkeypatch.setattr(
        benchmark_serving, "resolve_revision", lambda *a, **kw: None
    )

    samples = RequestSamples(
        requests=[
            make_sampled_request(
                "hi", prompt_len=2, output_len=8, ignore_eos=False
            )
        ]
    )
    dataset = ResolvedDataset(
        name="sharegpt",
        spec=dataclasses.replace(
            DATASETS["sharegpt"], sample=lambda inputs: samples
        ),
        data_path=None,
    )
    monkeypatch.setattr(
        benchmark_serving, "resolve_dataset", MagicMock(return_value=dataset)
    )
