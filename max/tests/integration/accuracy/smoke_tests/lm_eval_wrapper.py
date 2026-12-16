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
"""Runs the lm-eval CLI and records per-response stats in results*.json.

lm-eval keeps only the answer text, so this wraps
LocalChatCompletion.parse_generations to count responses that hit the token
cap and to time when each response arrives. It then adds num_truncated,
num_responses, eval_time_p90 and eval_time_p100 to each results*.json under
--output_path. Both times run from the first request until 90% and 100% of
responses have arrived, so they leave out lm-eval's setup and scoring.

It also attaches each response's finish_reason, completion_tokens and
reasoning_content to its line in samples*.jsonl. A reasoning parser moves the
thinking out of the answer, so without it a response that spends the token cap
on thinking shows only as an empty answer.
"""

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any
from unittest.mock import patch

from lm_eval.__main__ import cli_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.models.openai_completions import LocalChatCompletion


class _Response(str):
    """Answer text carrying per-response fields through lm-eval's pipeline."""

    # lm-eval copies answers with type(response)(text), for example for the
    # ChartQA gold answer, so the constructor stays str's and a copy gets
    # the empty default.
    details: Mapping[str, object] = MappingProxyType({})


def time_to_fraction_done(
    start: float, finish_times: Sequence[float], fraction: float
) -> float:
    """Returns the seconds from ``start`` until ``fraction`` of requests finish.

    For 320 requests and a fraction of 0.9, this is the time of the 288th
    completion. Unlike wall time, it ignores the slowest 10% of requests, so
    one response stuck in a loop up to the token cap does not move it.
    """
    if not finish_times:
        raise ValueError("no finish times")
    rank = math.ceil(fraction * len(finish_times))
    return sorted(finish_times)[rank - 1] - start


def main() -> None:
    """Runs lm-eval and writes per-response stats into results*.json."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output_path", required=True)
    output_path = Path(parser.parse_known_args()[0].output_path)

    num_truncated = 0
    num_responses = 0
    finish_times: list[float] = []
    requests_start: float | None = None
    orig_get_batched_requests = LocalChatCompletion.get_batched_requests
    orig_model_call = LocalChatCompletion.model_call
    orig_save_samples = EvaluationTracker.save_results_samples

    # lm-eval sends concurrent requests from one get_batched_requests call,
    # and sends them one at a time through model_call when num_concurrent=1.
    # The first of either starts the request phase, so dataset loading and
    # prompt building are not part of the metric.
    async def get_batched_requests(
        self: LocalChatCompletion, *args: Any, **kwargs: Any
    ) -> object:
        nonlocal requests_start
        if requests_start is None:
            requests_start = time.monotonic()
        return await orig_get_batched_requests(self, *args, **kwargs)

    def model_call(
        self: LocalChatCompletion, *args: Any, **kwargs: Any
    ) -> object:
        nonlocal requests_start
        if requests_start is None:
            requests_start = time.monotonic()
        return orig_model_call(self, *args, **kwargs)

    def parse_generations(
        outputs: dict[str, Any] | list[dict[str, Any]], **kwargs: Any
    ) -> list[str]:
        nonlocal num_truncated, num_responses
        # lm-eval calls this as soon as the response body arrives.
        now = time.monotonic()
        responses: list[str] = []
        for out in outputs if isinstance(outputs, list) else [outputs]:
            usage = out.get("usage") or {}
            for choice in sorted(out["choices"], key=lambda c: c["index"]):
                num_responses += 1
                finish_times.append(now)
                if choice["finish_reason"] == "length":
                    num_truncated += 1
                message = choice.get("message") or {}
                # Mach, vLLM, and SGLang emit reasoning_content; MAX Serve
                # emits reasoning by default (emit_reasoning_content=False).
                reasoning = message.get("reasoning_content")
                if reasoning is None:
                    reasoning = message.get("reasoning")
                response = _Response(message.get("content") or "")
                response.details = {
                    "finish_reason": choice["finish_reason"],
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_content": reasoning,
                }
                responses.append(response)
        return responses

    def save_results_samples(
        self: EvaluationTracker, task_name: str, samples: Any
    ) -> None:
        for sample in samples:
            for req_resps in sample.get("resps", ()):
                if req_resps and isinstance(req_resps[0], _Response):
                    sample.update(req_resps[0].details)
                    break
        orig_save_samples(self, task_name, samples)

    with (
        patch.object(
            LocalChatCompletion,
            "parse_generations",
            staticmethod(parse_generations),
        ),
        patch.object(
            LocalChatCompletion, "get_batched_requests", get_batched_requests
        ),
        patch.object(LocalChatCompletion, "model_call", model_call),
        patch.object(
            EvaluationTracker, "save_results_samples", save_results_samples
        ),
    ):
        cli_evaluate()

    # Fails loudly if lm-eval stops calling parse_generations, which would
    # otherwise report 0 truncated responses.
    assert num_responses > 0, "no responses passed through parse_generations"

    assert requests_start is not None, "no request went through lm-eval"
    eval_time_p90 = round(
        time_to_fraction_done(requests_start, finish_times, 0.9), 2
    )
    eval_time_p100 = round(
        time_to_fraction_done(requests_start, finish_times, 1.0), 2
    )

    for result_file in output_path.glob("**/results*.json"):
        data = json.loads(result_file.read_text(encoding="utf-8"))
        data["num_truncated"] = num_truncated
        data["num_responses"] = num_responses
        data["eval_time_p90"] = eval_time_p90
        data["eval_time_p100"] = eval_time_p100
        result_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
