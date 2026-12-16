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
"""The shared DFly2 contract cases every model's contract file runs.

A model's contract file builds its pairing once and hands the fixture to
each case here. The cases pin the shared contracts: one capture record
per step, a sampled pairing that stages, and the layout answers the
route reads. A model adds no case of its own unless
it pins a behaviour no shared case covers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Protocol

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType
from max.nn._graph_ops.sampling import AcceptanceSampler

CROSS_DEVICE = re.compile(
    r"mo\.transfer\[[^\n]*, gpu:(\d+)> to <\"gpu\", (\d+)>"
)
"""A transfer whose source and destination are both GPUs.

The rope table's host-to-device copies name a cpu source, so they do not
match; only a device-to-device scatter does.
"""


def assert_no_cross_device(ir: str) -> None:
    """Asserts the staged graph ships no gpu-to-gpu transfer.

    Each one lowers to mgp.buffer.device_to_device between two
    mgp.device_wait calls, which CUDA refuses inside a capture.
    """
    offenders = CROSS_DEVICE.findall(ir)
    assert not offenders, (
        f"{len(offenders)} cross-device transfers in the fused dfly graph:"
        " each one lowers to mgp.buffer.device_to_device between two"
        " mgp.device_wait calls, which CUDA refuses inside a capture"
        " (CUDA_ERROR_STREAM_CAPTURE_MERGE).\n"
        + "\n".join(
            line.strip()
            for line in ir.splitlines()
            if CROSS_DEVICE.search(line)
        )
    )


def peaked_acceptance(
    drafted: np.ndarray,
    *,
    num_drafts: int,
    vocab: int,
    block: int,
    batch: int,
) -> int:
    """Accepts every draft, with the target peaked at each drafted token.

    A peaked target makes the accepted count a function of the drafts
    alone, so a step's record is deterministic.
    """
    target_logits = np.full((batch * block, vocab), -10.0, np.float32)
    for b in range(batch):
        for k in range(num_drafts):
            target_logits[b * block + k][drafted[b, k]] = 10.0
    acceptance = AcceptanceSampler(num_draft_steps=num_drafts)
    with Graph(
        "dfly_contract_accept",
        input_types=[
            TensorType(DType.int64, [batch, num_drafts], DeviceRef.CPU()),
            TensorType(DType.float32, [batch * block, vocab], DeviceRef.CPU()),
        ],
    ) as graph:
        draft_in, logits_in = (v.tensor for v in graph.inputs)
        rejected, _recovered, _bonus = acceptance(
            draft_in, logits_in, rows="batch_size"
        )
        graph.output(rejected)
    compiled = InferenceSession(devices=[CPU()]).load(graph)
    (rejected_np,) = compiled.execute(
        Buffer.from_numpy(drafted.astype(np.int64)),
        Buffer.from_numpy(target_logits),
    )
    assert isinstance(rejected_np, Buffer)
    return int(
        np.minimum(rejected_np.to_numpy().astype(np.int64), num_drafts).max()
    )


class DFlyContractFixture(Protocol):
    """What a model's contract file hands the shared cases.

    The model's own fixture builder names how its pairing runs; the
    cases read only this surface, so a second model adds a builder and
    no case copy.
    """

    num_drafts: int
    """How many drafts one step proposes per request."""

    def capture_record(self) -> Mapping[str, object]:
        """One step's capture record, as the engine records it."""
        ...

    def sampled_pairing_error(self) -> str | None:
        """Why the sampled-draft pairing fails to build, else ``None``."""
        ...

    def layout_error(self, layout: str) -> str | None:
        """Why the layout cannot serve this pairing, else ``None``."""
        ...


def check_capture_record(fixture: DFlyContractFixture) -> None:
    """One record per step: the step's drafts and how many were accepted."""
    record = fixture.capture_record()
    assert record, "a capture step records one record"
    drafts = record["drafts"]
    accepted = record["accepted"]
    assert isinstance(drafts, list)
    assert len(drafts) == fixture.num_drafts, "one draft per drafted slot"
    assert isinstance(accepted, int)
    assert 0 <= accepted <= len(drafts), "accepts a prefix of the drafts"


def check_sampled_pairing_stages(fixture: DFlyContractFixture) -> None:
    """The pairing built for sampled drafts stages."""
    assert fixture.sampled_pairing_error() is None, "the sampled pairing builds"


def check_layout_served(fixture: DFlyContractFixture, layout: str) -> None:
    """The layout the case names is served, or refused by name."""
    assert fixture.layout_error(layout) is None, f"layout {layout} is served"


CONTRACT_CASES = (
    ("capture", check_capture_record),
    ("sampled", check_sampled_pairing_stages),
    ("tp2", lambda fixture: check_layout_served(fixture, "tp2")),
    ("dp2", lambda fixture: check_layout_served(fixture, "dp2")),
    ("ep2", lambda fixture: check_layout_served(fixture, "ep2")),
)
"""The shared cases, by name. A model's contract file runs each."""
