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


"""Utilities for serving api server with model worker."""

import logging
import socket
from collections.abc import Callable
from types import FrameType

import uvicorn
import uvloop
from fastapi import FastAPI
from max.pipelines.lib import PipelineArgs
from max.serve.api_server import (
    build_serving_settings,
    fastapi_app,
    fastapi_config,
    serve_in_lifespan,
    validate_port_is_free,
)
from max.serve.config import Settings
from max.serve.telemetry.common import (
    _telemetry_disabled,
    disable_usage_telemetry,
)

logger = logging.getLogger("max._entrypoints")


class Server(uvicorn.Server):
    """A uvicorn server that reports when it is ready and when it is stopped.

    Calls ``on_ready`` once its sockets listen, and ``on_stop`` with the
    signal number when it gets a stop signal. An exception from either is
    logged and ignored, so a reporting bug cannot stop the server or block
    its shutdown.
    """

    def __init__(
        self,
        config: uvicorn.Config,
        on_ready: Callable[[], None],
        on_stop: Callable[[int], None],
    ) -> None:
        super().__init__(config)
        self.on_ready = on_ready
        self.on_stop = on_stop

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self.started:
            try:
                self.on_ready()
            except Exception:
                logger.warning("The server ready hook failed", exc_info=True)

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        try:
            self.on_stop(sig)
        except Exception:
            logger.warning("The server stop hook failed", exc_info=True)
        super().handle_exit(sig, frame)


def serve_api_server_and_model_worker(
    settings: Settings,
    pipeline_args: PipelineArgs,
    *,
    sockets: list[socket.socket] | None = None,
) -> None:
    """Serves the API server and model worker until shutdown.

    When ``settings`` turn telemetry off, this changes the process environment
    so that the MAX engine and child processes stop sending usage telemetry.

    Args:
        settings: Server settings.
        pipeline_args: Pipeline to serve.
        sockets: Listening sockets to serve on instead of binding
            ``settings.host``:``settings.port``. Skips the free-port check.
    """
    if _telemetry_disabled(settings):
        disable_usage_telemetry()
    pipeline_settings = build_serving_settings(pipeline_args)

    # Initialize and serve webserver.
    app = fastapi_app(settings, pipeline_settings)
    serve_api(app, settings, sockets)


def serve_api(
    app: FastAPI,
    settings: Settings,
    sockets: list[socket.socket] | None,
    on_ready: Callable[[], None] = lambda: None,
    on_stop: Callable[[int], None] = lambda signum: None,
) -> None:
    """Runs the API server until shutdown.

    Args:
        app: The application to serve.
        settings: Server settings.
        sockets: Listening sockets to serve on instead of binding
            ``settings.host``:``settings.port``. Skips the free-port check.
        on_ready: Called once the server's sockets are listening.
        on_stop: Called with the signal number when the server gets a stop
            signal.
    """
    config = fastapi_config(app=app, server_settings=settings)
    # If likely to fail, don't waste seconds or minutes loading models
    if sockets is None:
        validate_port_is_free(settings.port)

    server = Server(config, on_ready=on_ready, on_stop=on_stop)
    uvloop.run(
        serve_in_lifespan(
            app.router.lifespan_context(app),
            lambda: server.serve(sockets=sockets),
        )
    )
