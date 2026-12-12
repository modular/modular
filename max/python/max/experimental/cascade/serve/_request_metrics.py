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
"""Request-level metrics the standard server's API layer records.

The standard server measures these in its API process, around the tokenizer
and pipeline calls: request latency, time to first token, inter-token latency,
token counts, and prefix coverage. Cascade's frontend is that process, so it
records the same ``max_*`` families from the route that has the timing.
"""

from __future__ import annotations

import time
from typing import Literal

from max.serve.telemetry.metrics import METRICS
from starlette.requests import Request
from starlette.types import Scope

_COUNTED_KEY = "cascade_counted_running"

ConversationTurn = Literal["first", "later"] | None


def start_request(request: Request) -> float:
    """Marks a request in flight and returns its monotonic start time.

    Args:
        request: The HTTP request. Its state records that it was counted, so
            :func:`end_request` clears it exactly once.
    """
    METRICS.reqs_running(1)
    setattr(request.state, _COUNTED_KEY, True)
    return time.monotonic()


def end_request(scope: Scope) -> None:
    """Clears the running gauge for a request that :func:`start_request` counted.

    The HTTP middleware calls this once the response has ended, however it
    ended. A request that was not counted, or was already cleared, is left
    alone.

    Args:
        scope: The ASGI scope of the request.
    """
    if scope.get("state", {}).pop(_COUNTED_KEY, False):
        METRICS.reqs_running(-1)


def finish_request(
    *,
    path: str,
    started: float,
    prompt_tokens: int,
    completion_tokens: int,
    turn: ConversationTurn,
    first_token_at: float | None,
    chunk_times: list[float],
) -> None:
    """Records a finished request's latency and tokens.

    The live gauges are the route's to clear, with :func:`end_request`.

    Args:
        path: The HTTP route, as the ``path`` label.
        started: ``time.monotonic()`` when the route began.
        prompt_tokens: Prompt tokens the request consumed.
        completion_tokens: Generated tokens.
        turn: ``"first"`` or ``"later"`` for a chat conversation, ``None`` for
            completions.
        first_token_at: Monotonic time the first content chunk arrived, if any.
        chunk_times: Monotonic arrival times of later content chunks.
    """
    total_ms = (time.monotonic() - started) * 1000.0
    METRICS.request_time(total_ms, path)

    if first_token_at is not None:
        ttft_ms = (first_token_at - started) * 1000.0
        METRICS.ttft(ttft_ms)
        METRICS.ttft_by_prompt_length(ttft_ms, prompt_tokens)
        METRICS.input_time(ttft_ms)
        METRICS.output_time(max(total_ms - ttft_ms, 0.0))
        previous = first_token_at
        for at in chunk_times:
            METRICS.itl((at - previous) * 1000.0)
            previous = at
    else:
        METRICS.input_time(total_ms)
        METRICS.output_time(0.0)

    if completion_tokens > 0:
        METRICS.time_per_output_token(total_ms / completion_tokens)
    METRICS.output_tokens(completion_tokens)
    METRICS.output_tokens_per_request(completion_tokens, turn)
    METRICS.input_tokens(prompt_tokens)
    METRICS.input_tokens_per_request(prompt_tokens, turn)
