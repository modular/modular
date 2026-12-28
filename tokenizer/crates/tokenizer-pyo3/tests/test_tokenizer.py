# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""``Tokenizer.encode_chat``: kwargs and content parts reach the template."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from max.serve.fast_tokenizer import Tokenizer

NEMOTRON = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
GEMMA4 = "google/gemma-4-31B-it"
GEMMA4_IMAGE_ID = 258880
CHAT = [{"role": "user", "content": "What is 2 + 2?"}]


def _prompt(kwargs: dict[str, object] | None) -> str:
    tokenizer = Tokenizer(NEMOTRON)
    ids = tokenizer.encode_chat(CHAT, kwargs=kwargs)
    return tokenizer.decode(ids, skip_special_tokens=False)


def test_enable_thinking_false_closes_the_reasoning_block() -> None:
    thinking = _prompt(None)
    assert thinking.endswith("<|im_start|>assistant\n<think>\n")
    assert _prompt({"enable_thinking": True}) == thinking
    assert _prompt({"enable_thinking": False}).endswith(
        "<|im_start|>assistant\n<think></think>"
    )


def test_image_parts_render_in_order() -> None:
    tokenizer = Tokenizer(GEMMA4)
    content = [
        {"type": "text", "text": "a"},
        {"type": "image"},
        {"type": "text", "text": "b"},
        {"type": "image_url", "image_url": {"url": "u"}},
    ]
    ids = tokenizer.encode_chat([{"role": "user", "content": content}])
    prompt = tokenizer.decode(ids, skip_special_tokens=False)
    assert ids.count(GEMMA4_IMAGE_ID) == 2
    assert "a<|image|>b<|image|>" in prompt


@pytest.mark.parametrize(
    "part", [{"type": "audio"}, {"type": "text"}, {"text": "a"}]
)
def test_an_unknown_content_part_is_refused(part: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="part"):
        Tokenizer(GEMMA4).encode_chat([{"role": "user", "content": [part]}])


def test_concurrent_encodes_share_the_pool() -> None:
    tokenizer = Tokenizer(NEMOTRON, pool_size=2)
    expected = Tokenizer(NEMOTRON).encode_chat(CHAT)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: tokenizer.encode_chat(CHAT), range(64))
        )
    assert all(ids == expected for ids in results)


def test_decode_runs_while_the_only_encoder_is_busy() -> None:
    tokenizer = Tokenizer(NEMOTRON, pool_size=1)
    ids = tokenizer.encode_chat(CHAT)
    text = "".join(f"word{i} {i % 997}\n" for i in range(50_000)) * 128
    chat = [{"role": "user", "content": text}]
    finished: list[float] = []

    def work() -> None:
        tokenizer.encode_chat(chat)
        finished.append(time.perf_counter())

    start = time.perf_counter()
    worker = threading.Thread(target=work)
    worker.start()
    # Let the worker take the only encoder and release the GIL.
    time.sleep(0.3)
    tokenizer.decode(ids)
    tokenizer.encode_text("2 + 2")
    decoded = time.perf_counter()
    worker.join()

    (encoded,) = finished
    assert decoded - start < 0.75 * (encoded - start)


def test_a_pool_of_no_encoders_is_refused() -> None:
    with pytest.raises(ValueError, match="pool_size"):
        Tokenizer(NEMOTRON, pool_size=0)
