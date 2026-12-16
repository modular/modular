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
"""Checks smoke evaluation timeouts and serving metrics."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from lm_eval.api.instance import Instance
from lm_eval.loggers import EvaluationTracker
from lm_eval.models.api_models import JsonChatStr, create_image_prompt
from lm_eval.models.openai_completions import LocalChatCompletion
from lm_eval.utils import hash_dict_images
from PIL import Image
from smoke_tests.eval_runner import (
    _spec_decode_acceptance_length_delta,
    call_eval,
    get_num_tokens_generated,
    get_spec_decode_acceptance_totals,
)
from smoke_tests.lm_eval_wrapper import _Response, time_to_fraction_done
from smoke_tests.lm_eval_wrapper import main as wrapper_main


@pytest.mark.parametrize(
    ("model", "disable_timeouts", "expected_timeout"),
    [
        ("moonshotai/Kimi-K3", False, 1800),
        ("org/model", False, 600),
        ("moonshotai/Kimi-K3", True, None),
    ],
)
def test_eval_timeout_keeps_the_request_timeout_separate(
    model: str, disable_timeouts: bool, expected_timeout: int | None
) -> None:
    with (
        patch("smoke_tests.eval_runner.check_call") as run,
        patch(
            "smoke_tests.eval_runner.parse_eval_results", return_value=({}, [])
        ),
    ):
        call_eval(
            "http://localhost/v1/chat/completions",
            model,
            "gsm8k_cot_llama",
            max_concurrent=64,
            num_questions=320,
            disable_timeouts=disable_timeouts,
        )

    assert run.call_args.kwargs["timeout"] == expected_timeout
    args = run.call_args.args[0]
    model_args = next(arg for arg in args if arg.startswith("--model_args="))
    request_timeout = "86400" if disable_timeouts else "600"
    assert f",timeout={request_timeout}" in model_args
    assert "--limit=320" in args


@pytest.mark.parametrize(
    "metric",
    [
        "max_num_output_tokens_total",
        "max_request_output_tokens_total",
    ],
)
def test_generated_tokens(metric: str) -> None:
    response = Mock(text=f'{metric}{{model="a"}} 10\n{metric}{{model="b"}} 5\n')
    with patch("smoke_tests.eval_runner.requests.get", return_value=response):
        assert get_num_tokens_generated("http://engine/metrics") == 15


@pytest.mark.parametrize(
    "metric",
    [
        "max_spec_decode_avg_acceptance_length",
        "max_spec_decode_avg_acceptance_length_tokens",
    ],
)
def test_acceptance_reads_the_engines_histogram_totals(metric: str) -> None:
    response = Mock(text=f"{metric}_sum 12\n{metric}_count 3\n")
    with patch("smoke_tests.eval_runner.requests.get", return_value=response):
        assert get_spec_decode_acceptance_totals("http://engine/metrics") == (
            12,
            3,
        )


def test_acceptance_length_delta_adds_bonus_token() -> None:
    """The histogram observes accepted drafts per verification, so a delta
    mean of 3.0 drafts is 4.0 tokens committed per verify step."""
    assert _spec_decode_acceptance_length_delta(
        (3.0, 1.0), (12.0, 4.0)
    ) == pytest.approx(4.0)


def test_acceptance_length_delta_guards_missing_and_flat_counts() -> None:
    assert _spec_decode_acceptance_length_delta(None, (12.0, 4.0)) is None
    assert _spec_decode_acceptance_length_delta((3.0, 1.0), (3.0, 1.0)) is None


def test_eval_time_p90_is_the_288th_of_320_completions() -> None:
    finish_times = [100.0 + i for i in range(1, 321)]
    assert time_to_fraction_done(100.0, finish_times, 0.9) == 288.0


def test_eval_time_p90_ignores_stragglers() -> None:
    """A tail of looping responses moves wall time but not this metric."""
    finish_times = [float(i) for i in range(1, 91)] + [500.0] * 10
    assert time_to_fraction_done(0.0, finish_times[::-1], 0.9) == 90.0


def test_eval_time_p100_is_the_last_completion() -> None:
    finish_times = [float(i) for i in range(1, 91)] + [500.0] * 10
    assert time_to_fraction_done(0.0, finish_times[::-1], 1.0) == 500.0


def test_response_copies_like_a_string() -> None:
    """lm-eval's ChartQA scoring builds its gold answer as type(response)(gold)."""
    response = _Response("12")
    response.details = {"finish_reason": "stop"}
    gold = type(response)("12")
    assert gold == response
    assert gold.details == {}


def test_time_to_fraction_done_rejects_no_completions() -> None:
    with pytest.raises(ValueError):
        time_to_fraction_done(0.0, [], 0.9)


@pytest.mark.parametrize("num_concurrent", [1, 4])
def test_wrapper_saves_response_details_per_sample(
    tmp_path: Path, num_concurrent: int
) -> None:
    """Checks concurrent/serial, multimodal duplicate prompts, and null content."""
    prompt = JsonChatStr(
        json.dumps([{"role": "user", "content": "What color?", "type": "text"}])
    )
    red_img = Image.new("RGB", (1, 1), (255, 0, 0))
    blue_img = Image.new("RGB", (1, 1), (0, 0, 255))
    red_url = create_image_prompt([red_img], json.loads(prompt.prompt))[0][
        "content"
    ][0]["image_url"]["url"]
    responses_by_red = {
        True: {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "content": None,
                        "reasoning_content": "long think",
                    },
                }
            ],
            "usage": {"completion_tokens": 4096},
        },
        False: {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"content": "blue", "reasoning": "short think"},
                }
            ],
            "usage": {"completion_tokens": 12},
        },
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            is_red = (
                body["messages"][0]["content"][0]["image_url"]["url"] == red_url
            )
            # Sleep on the first image so concurrent responses arrive out of order.
            if is_red:
                time.sleep(0.05)
            encoded = json.dumps(responses_by_red[is_red]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

        def fake_cli_evaluate() -> None:
            lm = LocalChatCompletion(
                model="test-model",
                base_url=base_url,
                num_concurrent=num_concurrent,
                max_retries=1,
            )
            instances = [
                Instance(
                    "generate_until",
                    {"id": i, "image": img},
                    (prompt, {}, {"visual": [img]}),
                    0,
                    ("chartqa", i, 1),
                )
                for i, img in enumerate((red_img, blue_img))
            ]
            for resp, inst in zip(
                lm.generate_until(instances), instances, strict=True
            ):
                inst.resps.append(resp)
            samples: dict[str, Any] = hash_dict_images(
                {
                    "chartqa": [
                        {
                            "doc_id": inst.doc_id,
                            "doc": inst.doc,
                            "target": "",
                            "arguments": [inst.args],
                            "resps": [inst.resps],
                            "filtered_resps": [inst.resps],
                            "filter": flt,
                            "doc_hash": "d",
                            "prompt_hash": "p",
                            "target_hash": "t",
                        }
                        for flt in ("strict", "flexible")
                        for inst in instances
                    ]
                }
            )
            tracker = EvaluationTracker(output_path=str(tmp_path))
            tracker.general_config_tracker.log_experiment_args(
                "local-chat-completions", "model=test-model", None, None, False
            )
            tracker.save_results_aggregated(results={}, samples=samples)
            tracker.save_results_samples("chartqa", samples["chartqa"])

        with (
            patch.object(
                sys, "argv", ["lm_eval_wrapper.py", f"--output_path={tmp_path}"]
            ),
            patch(
                "smoke_tests.lm_eval_wrapper.cli_evaluate", fake_cli_evaluate
            ),
        ):
            wrapper_main()
    finally:
        server.shutdown()
        server.server_close()

    written = [
        json.loads(line)
        for line in next(tmp_path.glob("**/samples*.jsonl"))
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(written) == 4
    expected = {
        0: ([""], "length", 4096, "long think"),
        1: (["blue"], "stop", 12, "short think"),
    }
    for row in written:
        assert (
            row["resps"][0],
            row["finish_reason"],
            row["completion_tokens"],
            row["reasoning_content"],
        ) == expected[row["doc_id"]]

    results = json.loads(
        next(tmp_path.glob("**/results*.json")).read_text(encoding="utf-8")
    )
    assert results["num_responses"] == 2
    assert results["num_truncated"] == 1
