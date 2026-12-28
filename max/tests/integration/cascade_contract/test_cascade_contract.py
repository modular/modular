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
"""Differential contract test: ``max serve --legacy`` vs ``max serve``.

Starts both servers on the same offline tiny checkpoint, sends the same
requests to each, and diffs the responses. Any difference not listed in
:data:`ALLOWED_DIFFS` fails the test, so a new gap in cascade's server surface
shows up here rather than in production.

On CPU it runs with no network on the committed tiny llama fixture. The GPU
target serves a Hugging Face checkpoint from the executor's cache instead,
because the Mach engine loads safetensors only. The few tests that need the
Python engine serve a config that ``max serve`` sends there, such as
``--enable-structured-output`` on a checkpoint with no FormatSpec document.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from python.runfiles import runfiles

MODEL_DIR = "max/tests/integration/architectures/llama3/testdata"
WEIGHT_FILE = f"{MODEL_DIR}/tiny_llama.gguf"
WEIGHT_FILE_BF16 = f"{MODEL_DIR}/tiny_llama_bf16.gguf"
# A Hugging Face repo and revision to serve in place of the GGUF fixture. The
# Mach engine loads safetensors only, so the GPU target serves one.
MODEL = os.environ.get("CASCADE_MODEL")
MODEL_REVISION = os.environ.get("CASCADE_MODEL_REVISION")
# Presubmit runs on CPU. A GPU box can opt into the structured-output case,
# which neither engine supports on CPU, by setting these three.
DEVICES = os.environ.get("CASCADE_DEVICES", "cpu")
QUANTIZATION = os.environ.get("CASCADE_QUANTIZATION", "float32")
STRUCTURED_OUTPUT = os.environ.get("CASCADE_STRUCTURED_OUTPUT") == "1"
# The GPU presubmit target runs only the tests that share the module's two
# servers. Tests that boot their own servers run on CPU and in the full GPU
# target, which is postsubmit (FULL is always true on CPU). Tests the CPU
# target already covers are skipped on GPU (_cpu_only).
FULL = DEVICES == "cpu" or os.environ.get("CASCADE_CONTRACT_FULL") == "1"
_boots_its_own_servers = pytest.mark.skipif(
    not FULL, reason="boots its own servers; the full GPU target runs it"
)
_cpu_only = pytest.mark.skipif(
    DEVICES != "cpu",
    reason="exercises only what the CPU target already runs",
)
# Two servers share one GPU, so each takes a slice rather than the default 95%.
DEVICE_MEMORY_UTILIZATION = os.environ.get("CASCADE_DEVICE_MEMORY_UTILIZATION")


def _runfile(path: str) -> str:
    resolver = runfiles.Create()
    assert resolver is not None, "the test needs Bazel runfiles"
    workspace = os.environ.get("TEST_WORKSPACE", "_main")
    located = resolver.Rlocation(f"{workspace}/{path}")
    assert located is not None, f"missing runfile {path}"
    return located


_ISSUED_PORTS: set[int] = set()


def _free_port() -> int:
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in _ISSUED_PORTS:
            _ISSUED_PORTS.add(port)
            return port


@dataclass
class Server:
    """One running ``max serve`` process and the client pointed at it."""

    process: subprocess.Popen[bytes]
    port: int
    metrics_port: int
    log: str = ""
    _reader: threading.Thread | None = field(default=None, repr=False)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def wait_ready(self, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        client = httpx.Client(timeout=2.0)
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise AssertionError(
                        f"server exited with {self.process.returncode}:\n"
                        f"{self.log}"
                    )
                try:
                    if client.get(self.url("/health")).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
        finally:
            client.close()
        raise AssertionError(f"server not ready in {timeout}s:\n{self.log}")

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)


def _model_args() -> list[str]:
    """The model both servers load."""
    if MODEL is not None:
        assert MODEL_REVISION, "CASCADE_MODEL needs CASCADE_MODEL_REVISION"
        return [
            "--model",
            MODEL,
            "--huggingface-model-revision",
            MODEL_REVISION,
            "--huggingface-weight-revision",
            MODEL_REVISION,
        ]
    return [
        "--model",
        _runfile(MODEL_DIR),
        "--weight-path",
        _runfile(
            WEIGHT_FILE_BF16 if QUANTIZATION == "bfloat16" else WEIGHT_FILE
        ),
    ]


def _serve(
    cascade: bool,
    port: int,
    extra_args: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> Server:
    args = [
        sys.executable,
        "-c",
        "from max._entrypoints.pipelines import main; main()",
        "serve",
        # With no flag, max serve serves on cascade.
        *([] if cascade else ["--legacy"]),
        *_model_args(),
        "--devices",
        DEVICES,
        "--quantization-encoding",
        QUANTIZATION,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-batch-size",
        "1",
        "--max-length",
        "512",
        "--no-enable-chunked-prefill",
        *(
            ["--device-memory-utilization", DEVICE_MEMORY_UTILIZATION]
            if DEVICE_MEMORY_UTILIZATION
            else []
        ),
        *(extra_args or []),
    ]
    metrics_port = _free_port()
    process = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={
            **os.environ,
            "MAX_SERVE_METRICS_ENDPOINT_PORT": str(metrics_port),
            # The harness runs offline: skip the startup telemetry POST
            # (a 2s egress attempt per server) while keeping the local
            # Prometheus surface the metrics test reads.
            "OTEL_SDK_DISABLED": "true",
            **(env or {}),
        },
    )
    server = Server(process=process, port=port, metrics_port=metrics_port)

    def read_output() -> None:
        assert process.stdout is not None
        for line in iter(process.stdout.readline, b""):
            server.log += line.decode("utf-8", errors="replace")

    server._reader = threading.Thread(target=read_output, daemon=True)
    server._reader.start()
    return server


@pytest.fixture(scope="module")
def servers() -> Iterator[tuple[Server, Server]]:
    # Long enough for the SIGTERM test, the last, to drain its request.
    drain = {"MAX_SERVE_GRACEFUL_SHUTDOWN_TIMEOUT_S": "30"}
    # The servers start together, so they share one deadline. Two
    # concurrent startups on a B200 executor take up to 300 s, most of it
    # Mach's export and capture warmup.
    deadline = time.monotonic() + 600.0
    legacy = _serve(False, _free_port(), env=drain)
    cascade = _serve(True, _free_port(), env=drain)
    try:
        legacy.wait_ready(deadline - time.monotonic())
        cascade.wait_ready(deadline - time.monotonic())
        yield legacy, cascade
    finally:
        legacy.stop()
        cascade.stop()


_VOLATILE = {"id", "created", "system_fingerprint", "created_at"}


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        stripped = {
            key: _strip_volatile(item)
            for key, item in value.items()
            if key not in _VOLATILE
        }
        error = stripped.get("error")
        if isinstance(error, dict) and str(error.get("message", "")).startswith(
            "1 validation error"
        ):
            # FastAPI's and pydantic's rendering of the same validation error
            # differ in loc prefix and file paths; clients read the status and
            # the envelope shape.
            error["message"] = "<validation error>"
        return stripped
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _sse_events(text: str) -> list[dict[str, Any]]:
    """Parses a streamed response into its JSON events, in order."""
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            continue
        events.append(_strip_volatile(json.loads(payload)))
    return events


def _stream_digest(text: str, kind: str, status: int = 200) -> dict[str, Any]:
    """Reduces a stream to its client-visible content and terminal metadata.

    Frame boundaries legitimately differ (coalescing, transport), so the
    digest joins the deltas and keeps the last finish reason and usage.
    A non-200 body is not SSE: the digest keeps the raw body so that
    same-status error responses with different bodies still compare
    unequal. In-stream ``error`` events (emitted after HTTP 200 is
    committed) are kept too, so streams that fail mid-generation do not
    compare equal to streams that fail differently.
    """
    if status != 200:
        return {"error_body": text[:300]}
    content = ""
    reasoning = ""
    tool_arguments: dict[int, str] = {}
    finish_reason = None
    usage = None
    errors: list[Any] = []
    for event in _sse_events(text):
        if event.get("error") is not None:
            errors.append(event["error"])
            continue
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices") or []:
            if kind == "chat":
                delta = choice.get("delta") or {}
                content += delta.get("content") or ""
                reasoning += delta.get("reasoning") or ""
                for call in delta.get("tool_calls") or []:
                    index = call.get("index", 0)
                    tool_arguments[index] = tool_arguments.get(index, "") + (
                        (call.get("function") or {}).get("arguments") or ""
                    )
            else:
                content += choice.get("text") or ""
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
    digest: dict[str, Any] = {
        "content": content,
        "finish_reason": finish_reason,
        "usage": usage,
    }
    if errors:
        digest["errors"] = errors
    if reasoning:
        digest["reasoning"] = reasoning
    if tool_arguments:
        digest["tool_arguments"] = tool_arguments
    return digest


ALLOWED_DIFFS: dict[str, str] = {
    # Cascade's image route accepts streamed responses; the legacy one refuses
    # them. Dedicated image tests cover the streaming extension.
    "responses_stream": "cascade extension: streamed images",
    # Cascade's own frontend names the field a malformed-body 400 is about.
    "chat_bad_request": "cascade extension: the 400 names its request field",
    "chat_response_format_refused": (
        "cascade extension: the 400 names its request field"
    ),
}


def _diff(case: str, legacy: Any, cascade: Any) -> list[str]:
    if legacy == cascade:
        return []
    if case in ALLOWED_DIFFS:
        return []
    return [
        f"{case}: legacy={json.dumps(legacy, sort_keys=True, default=str)} "
        f"cascade={json.dumps(cascade, sort_keys=True, default=str)}"
    ]


def _post(
    server: Server, path: str, body: dict[str, Any], headers: dict[str, str]
) -> tuple[int, str]:
    with httpx.Client(timeout=120.0) as client:
        response = client.post(server.url(path), json=body, headers=headers)
        return response.status_code, response.text


def _served_model(server: Server) -> str:
    with httpx.Client(timeout=10.0) as client:
        response = client.get(server.url("/v1/models"))
        response.raise_for_status()
        return response.json()["data"][0]["id"]


def _cases(model: str) -> list[tuple[str, str, dict[str, Any], dict[str, str]]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    cases: list[tuple[str, str, dict[str, Any], dict[str, str]]] = [
        (
            "chat_plain",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "temperature": 0,
            },
            {},
        ),
        (
            "chat_stream",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            {},
        ),
        (
            "chat_tools_history",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": "Weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Paris"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": "18C",
                    },
                ],
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 8,
                "temperature": 0,
            },
            {},
        ),
        (
            "chat_dkv_hints",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "temperature": 0,
                "dkv_cache_hint": {"version": 1, "blocks": []},
            },
            {},
        ),
        (
            "chat_bad_request",
            "/v1/chat/completions",
            {"model": model, "messages": []},
            {},
        ),
        (
            "completions_plain",
            "/v1/completions",
            {
                "model": model,
                "prompt": "hello",
                "max_tokens": 8,
                "temperature": 0,
            },
            {},
        ),
        (
            "completions_stream",
            "/v1/completions",
            {
                "model": model,
                "prompt": "hello",
                "max_tokens": 8,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            {},
        ),
        (
            "completions_token_ids",
            "/v1/completions",
            {
                "model": model,
                "prompt": [15339, 1917],
                "max_tokens": 8,
                "temperature": 0,
            },
            {},
        ),
        (
            "completions_two_prompts",
            "/v1/completions",
            {
                "model": model,
                "prompt": ["hello", "goodbye"],
                "max_tokens": 8,
                "temperature": 0,
            },
            {},
        ),
        (
            "completions_token_id_out_of_vocab",
            "/v1/completions",
            {
                "model": model,
                "prompt": [128000, 128256],
                "max_tokens": 8,
                "temperature": 0,
            },
            {},
        ),
    ]
    cases.insert(
        2,
        (
            "chat_response_format_refused",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "JSON please"}],
                "max_tokens": 8,
                "temperature": 0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {"type": "object"},
                    },
                },
            },
            {},
        ),
    )
    return cases


def test_request_surface(
    servers: tuple[Server, Server],
) -> None:
    legacy, cascade = servers
    diffs: list[str] = []
    legacy_model = _served_model(legacy)
    cascade_model = _served_model(cascade)
    diffs += _diff("models_id", legacy_model, cascade_model)

    for name, path, body, headers in _cases(legacy_model):
        legacy_body = {**body, "model": legacy_model}
        cascade_body = {**body, "model": cascade_model}
        legacy_status, legacy_text = _post(legacy, path, legacy_body, headers)
        cascade_status, cascade_text = _post(
            cascade, path, cascade_body, headers
        )
        diffs += _diff(f"{name}_status", legacy_status, cascade_status)
        if body.get("stream"):
            kind = "chat" if path.endswith("chat/completions") else "completion"
            diffs += _diff(
                name,
                _stream_digest(legacy_text, kind, legacy_status),
                _stream_digest(cascade_text, kind, cascade_status),
            )
        else:
            try:
                legacy_json = _strip_volatile(json.loads(legacy_text))
                cascade_json = _strip_volatile(json.loads(cascade_text))
            except json.JSONDecodeError:
                diffs += _diff(
                    name,
                    (legacy_status, legacy_text[:200]),
                    (cascade_status, cascade_text[:200]),
                )
                continue
            diffs += _diff(name, legacy_json, cascade_json)

    assert not diffs, "contract diffs:\n" + "\n".join(diffs)


@pytest.mark.skipif(
    not STRUCTURED_OUTPUT,
    reason=(
        "Neither engine supports --enable-structured-output on CPU. Run with "
        "CASCADE_DEVICES=gpu CASCADE_STRUCTURED_OUTPUT=1 on a GPU box; the "
        "refusal is covered by chat_response_format_refused."
    ),
)
@_boots_its_own_servers
def test_response_format_parity() -> None:
    """Constrained decoding matches the standard server.

    Runs the servers one after the other: on a single GPU, two model workers
    cannot both fit, so the shared fixture would starve the second one.

    Llama names no FormatSpec, so ``max serve`` picks the Python engine for
    cascade, and the Mach worker never refuses ``response_format``.
    """
    body = {
        "messages": [{"role": "user", "content": "Give me JSON with a key a"}],
        "max_tokens": 64,
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}},
                    "required": ["a"],
                },
            },
        },
    }

    def digest(cascade: bool) -> object:
        server = _serve(
            cascade,
            _free_port(),
            extra_args=["--enable-structured-output"],
        )
        try:
            server.wait_ready()
            status, text = _post(
                server,
                "/v1/chat/completions",
                {**body, "model": _served_model(server)},
                {},
            )
            # A shared failure (both servers refuse structured output the
            # same way) must fail the test, not pass as empty coverage.
            assert status == 200, f"server cascade={cascade}: {text[:300]}"
            return _strip_volatile(json.loads(text))
        finally:
            server.stop()

    diffs = _diff("response_format", digest(False), digest(True))
    assert not diffs, "\n".join(diffs)


@_boots_its_own_servers
def test_tool_call_parity() -> None:
    """Tool calls with the Llama tool parser match the standard server.

    The Llama parser builds no grammar, so the model's call is parsed from
    unconstrained text, and ``max serve`` keeps Mach on a GPU. Without a
    grammar, the standard server serves a required ``tool_choice`` as
    ``auto``. The Mach worker refuses it instead, because it cannot enforce
    it.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    body = {
        "messages": [
            {"role": "user", "content": "Call get_weather for Paris."}
        ],
        "tools": tools,
        "max_tokens": 64,
        "temperature": 0,
    }

    def digests(cascade: bool) -> dict[str, tuple[int, object]]:
        server = _serve(
            cascade, _free_port(), extra_args=["--tool-parser", "llama"]
        )
        try:
            server.wait_ready()
            model = _served_model(server)
            results: dict[str, tuple[int, object]] = {}
            for choice in ("auto", "required"):
                status, text = _post(
                    server,
                    "/v1/chat/completions",
                    {**body, "model": model, "tool_choice": choice},
                    {},
                )
                results[choice] = (status, _strip_volatile(json.loads(text)))
            return results
        finally:
            server.stop()

    legacy, cascade = digests(False), digests(True)
    assert legacy["auto"][0] == 200, legacy["auto"]
    diffs = _diff("tool_call_auto", legacy["auto"], cascade["auto"])
    if DEVICES == "cpu":
        diffs += _diff(
            "tool_call_required", legacy["required"], cascade["required"]
        )
    else:
        status, response = cascade["required"]
        assert status == 400, cascade["required"]
        assert isinstance(response, dict)
        assert response["error"]["param"] == "tool_choice", response
    assert not diffs, "\n".join(diffs)


def test_models_reset_health(servers: tuple[Server, Server]) -> None:
    legacy, cascade = servers
    diffs: list[str] = []

    with httpx.Client(timeout=10.0) as client:
        legacy_models = _strip_volatile(
            client.get(legacy.url("/v1/models")).json()
        )
        cascade_models = _strip_volatile(
            client.get(cascade.url("/v1/models")).json()
        )
        diffs += _diff("models", legacy_models, cascade_models)

        for path in ("/health", "/v1/health"):
            legacy_health = client.get(legacy.url(path)).status_code
            cascade_health = client.get(cascade.url(path)).status_code
            diffs += _diff(f"health{path}", legacy_health, cascade_health)

        legacy_version = client.get(legacy.url("/version"))
        cascade_version = client.get(cascade.url("/version"))
        diffs += _diff(
            "version",
            (legacy_version.status_code, legacy_version.text),
            (cascade_version.status_code, cascade_version.text),
        )

        legacy_reset = client.post(legacy.url("/reset_prefix_cache"))
        cascade_reset = client.post(cascade.url("/reset_prefix_cache"))
        diffs += _diff(
            "reset_prefix_cache",
            (legacy_reset.status_code, legacy_reset.text),
            (cascade_reset.status_code, cascade_reset.text),
        )

    assert not diffs, "contract diffs:\n" + "\n".join(diffs)


_FAMILY = re.compile(r"^# TYPE (\S+)", re.MULTILINE)

# Backlog families a background task samples once a second. A server exposes
# them only after its first sample, so a scrape can find them on either server
# or on neither. They are the same max_* names, not drift.
_SAMPLED_FAMILIES = frozenset(
    {
        "max_num_responses_buffered",
        "max_requests_awaiting_admission",
        "max_responses_buffered",
    }
)


_LEGACY_ONLY_FAMILIES = frozenset(
    {
        "max_di_api_pre_tokenize_milliseconds",
        "max_di_api_submit_milliseconds",
        "max_num_requests_awaiting_admission",
        "max_prefix_coverage_per_request_percent",
        "max_request_cached_input_tokens",
        "max_request_uncached_input_tokens",
    }
)


# TODO(MXSERV-1363): cascade boots the Mach engine without its meter
# provider, so the engine's scheduler and KV cache instruments record to a
# no-op meter. Drop these once cascade installs it and serves the engine's
# registry beside Python's.
_UNMETERED_ON_MACH_PREFIXES = ("max_batch_", "max_cache_")
_UNMETERED_ON_MACH = frozenset(
    {
        "max_model_load_time_milliseconds",
        "max_num_requests_queued",
        "max_response_queue_time_milliseconds",
        "max_scheduler_batch_step_time_milliseconds",
    }
)


def _unmetered_on_mach(name: str) -> bool:
    return DEVICES != "cpu" and (
        name in _UNMETERED_ON_MACH
        or name.startswith(_UNMETERED_ON_MACH_PREFIXES)
    )


def test_metrics_names(servers: tuple[Server, Server]) -> None:
    legacy, cascade = servers
    for server in servers:
        status, text = _post(
            server,
            "/v1/completions",
            {"model": _served_model(server), "prompt": "hi", "max_tokens": 2},
            {},
        )
        assert status == 200, text
    legacy_metrics = f"http://127.0.0.1:{legacy.metrics_port}/metrics"
    with httpx.Client(timeout=10.0) as client:

        def families(url: str, ready: str) -> set[str]:
            names: set[str] = set()
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                try:
                    names = set(_FAMILY.findall(client.get(url).text))
                except httpx.HTTPError:
                    names = set()
                if ready in names:
                    return names
                time.sleep(0.5)
            raise AssertionError(
                f"{url} never exposed {ready}: {sorted(names)}"
            )

        legacy_names = families(legacy_metrics, "max_request_time_milliseconds")
        cascade_names = families(
            f"http://127.0.0.1:{cascade.metrics_port}/metrics",
            "max_request_time_milliseconds",
        )

    extra = sorted(cascade_names - legacy_names)
    missing = sorted(
        name
        for name in legacy_names
        - cascade_names
        - _LEGACY_ONLY_FAMILIES
        - _SAMPLED_FAMILIES
        if not _unmetered_on_mach(name)
    )
    unexpected_extra = [name for name in extra if name not in _SAMPLED_FAMILIES]
    assert not missing and not unexpected_extra, (
        f"metrics names differ: missing={missing} extra={unexpected_extra}"
    )


def test_orchestrator_engine_calls(
    servers: tuple[Server, Server],
) -> None:
    """The orchestrator's engine calls all succeed against cascade.

    The orchestrator probes `/v1/models`, forwards chat and completions,
    resets the prefix cache, and health-checks. `/v1/responses` is mounted only
    for image engines, so a text engine answers 404 on both sides.
    """
    for server in servers:
        model = _served_model(server)
        with httpx.Client(timeout=120.0) as client:
            assert client.get(server.url("/v1/models")).status_code == 200
            assert client.get(server.url("/health")).status_code == 200
            assert client.get(server.url("/v1/health")).status_code == 200
            chat = client.post(
                server.url("/v1/chat/completions"),
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                    "temperature": 0,
                },
            )
            assert chat.status_code == 200, chat.text
            completion = client.post(
                server.url("/v1/completions"),
                json={
                    "model": model,
                    "prompt": "hi",
                    "max_tokens": 2,
                    "temperature": 0,
                },
            )
            assert completion.status_code == 200, completion.text
            reset = client.post(server.url("/reset_prefix_cache"))
            assert reset.status_code in (200, 400), reset.text
            responses = client.post(
                server.url("/v1/responses"), json={"model": model}
            )
            assert responses.status_code == 404


def _raise_open_file_limit(needed: int) -> None:
    """Lets this process, and the servers it starts later, open ``needed`` files.

    macOS starts processes with a soft limit of 256 open files.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= needed:
        return
    if hard != resource.RLIM_INFINITY:
        needed = min(needed, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))


@_boots_its_own_servers
def test_admission_sheds_load() -> None:
    """Both servers reject overload with 429, not with a server error."""
    body = {
        "prompt": "hello",
        "max_tokens": 16,
        "temperature": 0,
    }
    # The request queue holds its ZMQ high-water marks plus whatever fits in
    # the IPC socket's kernel buffer, about 110 requests on CI hosts. Offer
    # several times that at once so the queue fills on any host.
    requests = 512
    # Each request holds a socket in this process and one in the server.
    _raise_open_file_limit(requests + 1024)

    def run(cascade: bool) -> list[int]:
        server = _serve(
            cascade,
            _free_port(),
            extra_args=[
                "--max-queue-size",
                "1",
                "--max-pending-requests",
                "1",
            ],
        )
        try:
            server.wait_ready()
            model = _served_model(server)

            def post(_: int) -> int:
                with httpx.Client(timeout=120.0) as client:
                    return client.post(
                        server.url("/v1/completions"),
                        json={**body, "model": model},
                    ).status_code

            with concurrent.futures.ThreadPoolExecutor(requests) as pool:
                return list(pool.map(post, range(requests)))
        finally:
            server.stop()

    for cascade in (False, True):
        codes = run(cascade)
        assert set(codes) == {200, 429}, (
            f"cascade={cascade}: expected 200s and 429s, got "
            f"{sorted(set(codes))} ({codes.count(200)} accepted, "
            f"{codes.count(429)} shed)"
        )


@_cpu_only
def test_cascade_exits_when_the_model_worker_dies() -> None:
    """A dead worker takes the cascade server down, as the standard one does.

    Production probes the process rather than a body, so a server left up
    without a worker would keep failing readiness silently. The Mach engine
    runs in the server's process, so only the Python engine has a worker
    process to kill.
    """
    server = _serve(
        True,
        _free_port(),
        env={"MAX_SERVE_METRIC_RECORDING_METHOD": "ASYNCIO"},
    )
    try:
        server.wait_ready()
        workers = subprocess.run(
            ["pgrep", "-P", str(server.process.pid), "-f", "spawn_main"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
        assert len(workers) == 1, f"expected one model worker, got {workers}"
        os.kill(int(workers[0]), signal.SIGKILL)
        code = server.process.wait(timeout=30)
        assert code != 0
    finally:
        server.stop()


def _engine_pick(server: Server) -> str:
    """Returns the server's one startup line that names its engine."""
    picks = [line for line in server.log.splitlines() if "Engine: " in line]
    assert len(picks) == 1, server.log
    return picks[0]


def _assert_picked_the_engine(server: Server) -> None:
    """Text generation takes Mach where the Mach worker serves the config (it
    needs a GPU) and the MAX model worker otherwise."""
    pick = _engine_pick(server)
    if DEVICES != "cpu":
        assert "Mach on cascade" in pick, pick
    else:
        assert "Python engine on cascade" in pick, pick


def test_max_serve_picks_the_engine_without_a_flag(
    servers: tuple[Server, Server],
) -> None:
    """With no flag, ``max serve`` serves the default ModuleV3 Llama on
    cascade."""
    _assert_picked_the_engine(servers[1])


@_boots_its_own_servers
def test_the_graph_api_llama_picks_the_engine_too() -> None:
    """The graph-API Llama architecture serves on the Python engine on
    cascade, and answers a request.

    It names no checkpoint weights for its decoder graph, which the Mach
    engine loads by name.
    """
    server = _serve(
        True,
        _free_port(),
        extra_args=["--no-prefer-module-v3"],
    )
    try:
        server.wait_ready()
        pick = _engine_pick(server)
        assert "Python engine on cascade" in pick, pick
        if DEVICES != "cpu":
            assert "names no checkpoint weights" in pick, pick
        status, text = _post(
            server,
            "/v1/chat/completions",
            {
                "model": _served_model(server),
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 4,
                "temperature": 0,
            },
            {},
        )
        assert status == 200, text
        assert json.loads(text)["choices"][0]["message"] is not None
    finally:
        server.stop()


def test_cli_surface() -> None:
    """The cascade knobs are gone or hidden; --legacy picks the server."""
    legacy = subprocess.run(
        [
            sys.executable,
            "-c",
            "from max._entrypoints.pipelines import main; main()",
            "serve",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--cascade" not in legacy
    assert "--legacy" in legacy


# Runs last: it stops the module's servers, which every test above shares.
def test_sigterm_drains_in_flight_requests(
    servers: tuple[Server, Server],
) -> None:
    """Both servers exit on SIGTERM after finishing an in-flight request.

    On GPU this is the one check that Mach, which runs in the server's own
    process, drains on shutdown.
    """

    def drain(server: Server) -> tuple[int, bool]:
        try:
            model = _served_model(server)
            body = {
                "model": model,
                "prompt": "hello",
                "max_tokens": 256,
                "ignore_eos": True,
                "temperature": 0,
                "stream": True,
            }
            first_token = threading.Event()
            finished = threading.Event()

            def request() -> bool:
                finish_reason = None
                try:
                    with httpx.Client(timeout=60.0) as client:
                        with client.stream(
                            "POST", server.url("/v1/completions"), json=body
                        ) as response:
                            if response.status_code != 200:
                                return False
                            for line in response.iter_lines():
                                if not line.startswith("data: {"):
                                    continue
                                first_token.set()
                                for choice in json.loads(line[6:])["choices"]:
                                    finish_reason = (
                                        choice.get("finish_reason")
                                        or finish_reason
                                    )
                except httpx.HTTPError:
                    return False
                finally:
                    first_token.set()
                    finished.set()
                return finish_reason == "length"

            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                pending = pool.submit(request)
                assert first_token.wait(timeout=60), "no token streamed"
                server.process.send_signal(signal.SIGTERM)
                # The signal must land while generation is still active;
                # a stream that finished first would prove nothing about
                # draining.
                assert not finished.is_set(), (
                    "the stream completed before SIGTERM; the test "
                    "exercised no in-flight draining"
                )
                completed = pending.result()
            code = server.process.wait(timeout=60)
            return code, completed
        finally:
            server.stop()

    legacy, cascade = servers
    legacy_code, legacy_completed = drain(legacy)
    cascade_code, cascade_completed = drain(cascade)
    assert legacy_completed, "the standard server dropped the in-flight request"
    assert cascade_completed, "cascade dropped the in-flight request"
    assert (legacy_code == 0) == (cascade_code == 0), (
        f"SIGTERM exit differs: legacy={legacy_code} cascade={cascade_code}"
    )
