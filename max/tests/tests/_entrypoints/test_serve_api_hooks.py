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
"""Tests how ``serve_api`` reports that it is ready and that it was stopped."""

from __future__ import annotations

import asyncio
import os
import signal
import socket

import pytest
from fastapi import FastAPI
from max._entrypoints.cli.serve import serve_api_and_model_worker as serving
from max.serve.config import Settings
from uvicorn import Config


def test_server_reports_ready_once_it_listens() -> None:
    calls: list[str] = []
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = serving.Server(
            Config(app=FastAPI(), lifespan="off", log_level="warning"),
            on_ready=lambda: calls.append("ready"),
            on_stop=lambda signum: calls.append("stop"),
        )

        async def serve_until_ready() -> None:
            task = asyncio.create_task(server.serve(sockets=[sock]))
            while not calls:
                await asyncio.sleep(0.01)
            server.should_exit = True
            await task

        asyncio.run(asyncio.wait_for(serve_until_ready(), timeout=30))

    assert calls == ["ready"]


def test_serve_api_reports_a_stop_signal() -> None:
    """SIGTERM during serving reaches ``on_stop``, then unwinds the server."""
    stops: list[int] = []
    sigterm = signal.getsignal(signal.SIGTERM)
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            with pytest.raises(SystemExit) as exited:
                serving.serve_api(
                    FastAPI(),
                    Settings(),
                    [sock],
                    on_ready=lambda: os.kill(os.getpid(), signal.SIGTERM),
                    on_stop=stops.append,
                )
    finally:
        signal.signal(signal.SIGTERM, sigterm)

    assert stops == [signal.SIGTERM]
    assert exited.value.code == 128 + signal.SIGTERM


def _raise(*args: object) -> None:
    raise RuntimeError("hook failed")


def test_failing_hooks_do_not_stop_or_block_the_server() -> None:
    calls: list[str] = []

    def ready() -> None:
        calls.append("ready")
        _raise()

    # uvicorn re-raises the stop signal once serve() returns; ignore it here.
    sigterm = signal.signal(signal.SIGTERM, lambda signum, frame: None)
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            server = serving.Server(
                Config(app=FastAPI(), lifespan="off", log_level="warning"),
                on_ready=ready,
                on_stop=_raise,
            )

            async def serve_until_ready() -> None:
                task = asyncio.create_task(server.serve(sockets=[sock]))
                while not calls:
                    await asyncio.sleep(0.01)
                assert not task.done()
                server.handle_exit(signal.SIGTERM, None)
                await task

            asyncio.run(asyncio.wait_for(serve_until_ready(), timeout=30))
    finally:
        signal.signal(signal.SIGTERM, sigterm)

    assert calls == ["ready"]
    assert server.should_exit
