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

"""Provides some canonical client data."""

from typing import Any


def simple_openai_request(
    model_name: str = "gpt-3.5-turbo",
    content: str = "Say this is a test!",
    stream: bool = False,
) -> dict[str, Any]:
    """Builds a minimal OpenAI chat-completion request body."""
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.7,
        "stream": stream,
    }
