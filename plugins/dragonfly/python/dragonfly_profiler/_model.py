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

"""Data model for the deferred accelerator trace transcoder.

The transcoder converts the Chrome-trace JSON that the accelerator's runtime JIT
profiler dumps at disarm into the Kineto/Chrome-trace schema the MAX profiler
already emits, so the two land in one timeline consumable by Holistic Trace
Analysis (HTA) and Perfetto.

Every field on these types must stay JSON-shaped: a JSON primitive, an
optional of one, a ``dict`` keyed by ``str``, or a ``list`` of another type
declared here -- nothing that needs conversion logic to serialize. That keeps
the intermediate representation close to the on-disk event dicts, which is what
makes the reader and emitter easy to test.
``test_model_types_stay_json_shaped`` enforces the rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The device profiler labels its own host-side lane pid 0 in every per-queue
# file; those lanes carry command-buffer and semaphore spans, not compute.
HOST_LANE_PID = 0


@dataclass(frozen=True)
class ClockAnchor:
    """A single ``(host, device)`` timestamp pair used to place device spans on
    the host timeline.

    The device profiler's timestamps advance 1:1 with host wall-clock but sit
    on a separate epoch (the device clock is reset independently of the host
    ``system_clock``). Because the rate is 1:1, one captured pair is enough
    to align the two domains: ``host_us = device_us + offset_us``.

    Both fields are in microseconds, matching the profiler's native unit.
    """

    host_us: float
    device_us: float

    @property
    def offset_us(self) -> float:
        """The constant added to every device timestamp to reach host time."""
        return self.host_us - self.device_us

    def to_host_us(self, device_us: float) -> float:
        """Map a device-domain timestamp (µs) onto the host timeline (µs)."""
        return device_us + self.offset_us


@dataclass
class RawEvent:
    """One Chrome-trace event as read from a dumped device trace file.

    Mirrors the Chrome Trace Event Format fields the device profiler emits. We
    keep the whole ``args`` mapping and the originating queue id so the emitter
    can make categorization and track-assignment decisions without re-reading
    the file.
    """

    ph: str
    name: str
    pid: int
    tid: int
    ts: float
    """Timestamp in microseconds, in the device clock domain."""
    dur: float | None = None
    cat: str | None = None
    id: str | None = None
    """Correlation id for flow (``s``/``f``) events."""
    args: dict[str, object] = field(default_factory=dict)
    qid: str = ""
    """Queue id this event came from (the source file stem)."""

    @classmethod
    def from_json(cls, obj: dict[str, object], qid: str) -> RawEvent:
        """Build a :class:`RawEvent` from a raw trace-event dict.

        Missing optional fields default per the Chrome format. ``pid``/``tid``
        default to 0 (the profiler's host lane) when absent.
        """
        raw_args = obj.get("args")
        args: dict[str, object] = (
            dict(raw_args) if isinstance(raw_args, dict) else {}
        )
        return cls(
            ph=str(obj.get("ph", "")),
            name=str(obj.get("name", "")),
            pid=_as_int(obj.get("pid"), 0),
            tid=_as_int(obj.get("tid"), 0),
            ts=_as_float(obj.get("ts"), 0.0),
            dur=(
                None
                if obj.get("dur") is None
                else _as_float(obj.get("dur"), 0.0)
            ),
            cat=(None if obj.get("cat") is None else str(obj.get("cat"))),
            id=(None if obj.get("id") is None else str(obj.get("id"))),
            args=args,
            qid=qid,
        )


@dataclass
class QueueTrace:
    """All events read from one per-queue trace file."""

    qid: str
    events: list[RawEvent]


def _as_int(value: object, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, (float, str)):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
    return default


def _as_float(value: object, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    return default
