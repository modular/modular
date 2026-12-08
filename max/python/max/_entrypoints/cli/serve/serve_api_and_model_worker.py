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

import socket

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
from uvicorn import Server


def serve_api_server_and_model_worker(
    settings: Settings,
    pipeline_args: PipelineArgs,
    *,
    sockets: list[socket.socket] | None = None,
) -> None:
    """Serves the API server and model worker until shutdown.

    Args:
        settings: Server settings.
        pipeline_args: Pipeline to serve.
        sockets: Listening sockets to serve on instead of binding
            ``settings.host``:``settings.port``. Skips the free-port check.
    """
    pipeline_settings = build_serving_settings(pipeline_args)

    # Initialize and serve webserver.
    app = fastapi_app(settings, pipeline_settings)
    serve_api(app, settings, sockets)


def serve_api(
    app: FastAPI,
    settings: Settings,
    sockets: list[socket.socket] | None,
) -> None:
    """Runs the API server until shutdown."""
    config = fastapi_config(app=app, server_settings=settings)
    # If likely to fail, don't waste seconds or minutes loading models
    if sockets is None:
        validate_port_is_free(settings.port)

    server = Server(config)
    uvloop.run(
        serve_in_lifespan(
            app.router.lifespan_context(app),
            lambda: server.serve(sockets=sockets),
        )
    )
