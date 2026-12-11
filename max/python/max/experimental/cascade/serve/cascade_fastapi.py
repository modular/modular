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
"""FastAPI wrapper used by cascade route adapters."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import (
    AsyncIterable,
    Iterable,
)

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from max.experimental.cascade.serve._request_metrics import end_request
from max.serve.config import Settings
from max.serve.schemas.openai import Error, ErrorResponse
from max.serve.telemetry.metrics import METRICS
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_logger = logging.getLogger(__name__)

# Liveness and observability endpoints are not API requests: the standard
# server excludes them from ``max.request_count``.
_UNMEASURED_PATHS = frozenset({"/health", "/v1/health", "/version", "/metrics"})

_OPENAI_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}


async def _http_exception_response(
    request: Request, exc: Exception
) -> Response:
    """Report an HTTP error in the OpenAI ``error`` envelope.

    The standard server answers every route error this way, including a
    rejected request body or an unknown model.
    """
    assert isinstance(exc, HTTPException)
    envelope = ErrorResponse(
        error=Error(
            code=str(exc.status_code),
            message=str(exc.detail),
            param="",
            type=_OPENAI_ERROR_TYPES.get(
                exc.status_code,
                "invalid_request_error"
                if exc.status_code < 500
                else "api_error",
            ),
        )
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=envelope.model_dump(),
        headers=getattr(exc, "headers", None),
    )


def _request_field(exc: RequestValidationError) -> str:
    """Returns the top-level body field the first error is about, or ``""``.

    A body that is not JSON at all fails at a character offset, not a field.
    """
    match exc.errors():
        case [{"loc": ("body", str() as field, *_)}, *_]:
            return field
    return ""


class CascadeFastAPI(FastAPI):
    """FastAPI subclass that centralizes the current web-layer integration.

    This consolidates direct usage of both FastAPI and uvicorn in one place
    so the cascade serving layer can be swapped to another framework later
    without rewriting the pipeline route adapters and server entrypoints.
    """

    def __init__(self, *, count_requests: bool = True) -> None:
        """Builds the app.

        Args:
            count_requests: Whether the middleware records
                ``max.request_count`` and client disconnects. ``False`` when
                the standard server's ``register_request`` records them, as
                on the MAX-engine path, so each request counts once.
        """
        super().__init__()
        self.add_exception_handler(
            RequestValidationError, self._log_validation_error
        )
        self.add_exception_handler(HTTPException, _http_exception_response)
        self.add_middleware(
            _HttpMetricsMiddleware, count_requests=count_requests
        )

    def streaming_response(
        self,
        content: (
            AsyncIterable[str | bytes | memoryview[int]]
            | Iterable[str | bytes | memoryview[int]]
        ),
        *,
        media_type: str | None = None,
    ) -> StreamingResponse:
        """Create a FastAPI-compatible streaming response."""
        return StreamingResponse(content, media_type=media_type)

    async def _log_validation_error(
        self,
        request: Request,
        exc: Exception,
    ) -> Response:
        """Log request bodies that fail FastAPI validation."""
        assert isinstance(exc, RequestValidationError)
        body_bytes = await request.body()
        body_text = body_bytes.decode("utf-8", errors="replace")
        _logger.warning(
            "Request validation failed for %s %s: errors=%s payload=%s",
            request.method,
            request.url.path,
            exc.errors(),
            body_text,
        )
        # The standard server reports a malformed body as the same 400 with an
        # OpenAI ``error`` envelope; FastAPI's default is a 422 ``detail`` list.
        envelope = ErrorResponse(
            error=Error(
                code="400",
                message=str(exc),
                param=_request_field(exc),
                type="invalid_request_error",
            )
        )
        return JSONResponse(status_code=400, content=envelope.model_dump())

    async def serve(
        self, host: str, port: int, settings: Settings | None = None
    ) -> None:
        """Serve this FastAPI app.

        Args:
            host: Interface to bind.
            port: TCP port to bind.
            settings: The server settings. Their graceful-shutdown and
                keep-alive timeouts match ``max serve``'s; without them
                uvicorn waits for in-flight requests forever and closes idle
                connections after five seconds.
        """
        config = uvicorn.Config(
            self,
            host=host,
            port=port,
            log_config=None,
            loop="uvloop",
            lifespan="off",
            access_log=False,
            timeout_graceful_shutdown=(
                settings.graceful_shutdown_timeout_s
                if settings is not None
                else None
            ),
            timeout_keep_alive=(
                settings.http_keepalive_timeout_s if settings is not None else 5
            ),
        )
        server = uvicorn.Server(config)
        await server.serve()


class _HttpMetricsMiddleware:
    """Records ``max.request_count`` and client disconnects for every request.

    These are the request-level ``max_*`` metrics the standard server records
    in its API process.
    """

    def __init__(self, app: ASGIApp, *, count_requests: bool = True) -> None:
        self.app = app
        self.count_requests = count_requests

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or path in _UNMEASURED_PATHS:
            await self.app(scope, receive, send)
            return

        status_code = 0
        body_finished = False
        streamed = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, body_finished, streamed
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                if message.get("more_body", False):
                    streamed = True
                else:
                    body_finished = True
            await send(message)

        cancelled = False
        try:
            await self.app(scope, receive, send_wrapper)
            # Nothing raised, yet the body never terminated: starlette
            # cancels a streaming response on disconnect and returns
            # normally, so exceptions alone miss the common case.
            cancelled = not body_finished
        except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
            # Newer ASGI versions surface a disconnect as ClientDisconnect
            # rather than by cancelling the task.
            cancelled = True
            raise
        finally:
            end_request(scope)
            if self.count_requests:
                METRICS.request_count(
                    status_code or (499 if cancelled else 500), path
                )
                if cancelled:
                    METRICS.client_disconnect_cancellation(
                        "during_response" if streamed else "before_response"
                    )
