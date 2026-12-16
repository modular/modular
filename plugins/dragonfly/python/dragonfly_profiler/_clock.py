# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Measures the host-to-device clock offset from paired submissions.

The device dump records a ``CMD_BUFFERS_SUBMIT`` span for every submission, on
the device trace clock, and the launch log records each submission's host
time, taken just after the submit returns. Paired in order, every pair bounds
the offset from above, so the smallest one is the closest estimate.

The runtime arms the device under its submission lock and closes the log before
disarming, so a dump can hold submissions the log missed only at its end.
Missed submissions in the middle of the pairing would shift every later pair
onto a later device submit and give an offset below the true one, so a queue
whose counts cannot pair in step is skipped rather than estimated.

One offset is applied to every queue, which assumes all devices in a capture
share one device-clock epoch. Each queue's own estimate is kept, and their
spread is reported so a capture that breaks the assumption shows it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ._model import HOST_LANE_PID, ClockAnchor, QueueTrace

_SUBMIT_EVENT = "CMD_BUFFERS_SUBMIT"


def _queue_key(qid: str) -> str:
    """``q0_1792166821595_0`` -> ``q0``, the key launch logs are filed under.

    Relies on the SDK's default dump name, which the profiler backend gets by
    passing no file-name prefix. A dump named otherwise, such as one from a
    ``qaic_start_profiling()`` call with its own prefix, never pairs and falls
    back to earliest-event alignment.
    """
    return qid.split("_", 1)[0]


@dataclass(frozen=True)
class MeasuredAnchor:
    """A clock anchor measured from paired submissions."""

    anchor: ClockAnchor
    pairs: int
    """Submissions paired across all queues."""
    queue_offset_spread_us: float | None
    """Largest minus smallest per-queue offset, when more than one queue
    paired. Well above host submit latency, it means the queues do not share a
    device clock."""


def measure_anchor(
    queues: Sequence[QueueTrace],
    submit_times_ns: Mapping[str, Sequence[int]],
    base_time_ns: int,
) -> MeasuredAnchor | None:
    """Returns the anchor measured from paired submissions.

    Returns ``None`` when no queue's submit spans and logged submissions can be
    paired, since pairing them out of step would place device spans at the
    wrong time.
    """
    dumps_per_key: dict[str, int] = defaultdict(int)
    device_us: dict[str, list[float]] = defaultdict(list)
    for queue in queues:
        key = _queue_key(queue.qid)
        dumps_per_key[key] += 1
        device_us[key].extend(
            ev.ts
            for ev in queue.events
            if ev.ph == "B"
            and ev.pid == HOST_LANE_PID
            and ev.name == _SUBMIT_EVENT
        )

    pairs = 0
    queue_offsets: list[float] = []
    for key, submits in device_us.items():
        host_ns = submit_times_ns.get(key, [])
        submits.sort()
        # Unlogged submissions trail one dump, but interleave when several
        # dumps share a queue, so only an exact count pairs those.
        unlogged = len(submits) - len(host_ns)
        if not host_ns or unlogged < 0 or (unlogged and dumps_per_key[key] > 1):
            continue
        # libkineto's timestamps are microseconds after baseTimeNanoseconds.
        queue_offsets.append(
            min(
                (ns - base_time_ns) / 1000.0 - us
                for ns, us in zip(host_ns, submits[: len(host_ns)], strict=True)
            )
        )
        pairs += len(host_ns)
    if not queue_offsets:
        return None
    spread = (
        max(queue_offsets) - min(queue_offsets)
        if len(queue_offsets) > 1
        else None
    )
    return MeasuredAnchor(
        ClockAnchor(host_us=min(queue_offsets), device_us=0.0), pairs, spread
    )
