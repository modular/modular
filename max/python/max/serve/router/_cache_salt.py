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
"""Reads a request's prefix-cache salt, for every server that serves one."""

from __future__ import annotations

from fastapi import HTTPException, Request

_CACHE_SALT_MAX_LEN = 512


def get_cache_salt(
    request: Request,
    body_cache_salt: str | None,
    use_client_cache_salt: bool,
) -> str | None:
    """Extracts cache_salt from the header or the body.

    Header takes precedence over body parameter.
    Uses the header name 'X-Cache-Salt'. Not authenticated by MAX Serve --
    a trusted gateway must set it from session identity, not raw clients.
    Ignored entirely unless use_client_cache_salt is True.

    Args:
        request: FastAPI Request object
        body_cache_salt: cache_salt from the request body
        use_client_cache_salt: whether to honor cache_salt at all

    Returns:
        cache_salt value from header if present, otherwise from body,
        or None if use_client_cache_salt is False

    Raises:
        HTTPException: if the header value exceeds _CACHE_SALT_MAX_LEN
            (the body field enforces the same cap via its pydantic schema).
    """
    if not use_client_cache_salt:
        return None

    header_cache_salt = request.headers.get("X-Cache-Salt")
    if header_cache_salt:
        if len(header_cache_salt) > _CACHE_SALT_MAX_LEN:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"X-Cache-Salt header exceeds {_CACHE_SALT_MAX_LEN} "
                    "characters."
                ),
            )
        return header_cache_salt

    return body_cache_salt
