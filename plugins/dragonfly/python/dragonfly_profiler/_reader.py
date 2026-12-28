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

"""Reader for the deferred accelerator trace dump.

The runtime JIT profiler writes one Chrome-trace JSON file per queue under a run
directory, named after the queue plus a capture timestamp (for example
``q0_1785510045442_0.json``). A single model execution spans multiple queues, so
the reader globs and merges every file, tagging each event with the file stem as
its queue id for later track assignment.
"""

from __future__ import annotations

import json
from pathlib import Path

from ._model import QueueTrace, RawEvent


def _trace_events(doc: object, source: Path) -> list[dict[str, object]]:
    """Extract the ``traceEvents`` array from a parsed trace document.

    The device profiler emits the standard Chrome object format
    (``{"traceEvents": [...], "displayTimeUnit": ...}``). We tolerate a bare
    top-level array too, since some profiler builds emit the JSON-array form.
    """
    if isinstance(doc, dict):
        events = doc.get("traceEvents", [])
        if not isinstance(events, list):
            raise ValueError(
                f"{source}: 'traceEvents' is not a list (got "
                f"{type(events).__name__})"
            )
        return [e for e in events if isinstance(e, dict)]
    if isinstance(doc, list):
        return [e for e in doc if isinstance(e, dict)]
    raise ValueError(
        f"{source}: unexpected top-level JSON type {type(doc).__name__}"
    )


def read_trace_file(path: str | Path) -> QueueTrace:
    """Read a single per-queue trace file into a :class:`QueueTrace`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        doc = json.load(fh)
    qid = path.stem
    events = [RawEvent.from_json(e, qid) for e in _trace_events(doc, path)]
    return QueueTrace(qid=qid, events=events)


def read_run_dir(run_dir: str | Path) -> list[QueueTrace]:
    """Read and merge every per-queue trace file under ``run_dir``.

    Files are read in sorted order so the resulting device-track assignment is
    deterministic across runs (queue ``a`` always precedes queue ``b``).

    Raises:
        FileNotFoundError: If ``run_dir`` does not exist or contains no
            ``.json`` trace files.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"trace run directory does not exist: {run_dir}"
        )
    files = sorted(run_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no .json trace files found under {run_dir}")
    return [read_trace_file(f) for f in files]
