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
"""``GlmEncoder``: transformers' ids for GLM-5 text, and concurrent callers."""

from __future__ import annotations

import json
import os
import random
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from max.serve.fast_tokenizer import GlmEncoder

GLM5_VOCAB_SIZE = 154_856

Case = Mapping[str, Any]


def _text_goldens() -> list[Case]:
    goldens = json.loads(Path(os.environ["GLM5_GOLDENS"]).read_text())
    return [case for case in goldens if case["kind"] == "text"]


TEXTS = _text_goldens()


@pytest.fixture(scope="module")
def encoder() -> GlmEncoder:
    return GlmEncoder()


def _encode(encoder: GlmEncoder, text: str) -> list[int]:
    ids = encoder.encode(text)
    return list(struct.unpack(f"<{len(ids) // 4}I", ids))


def test_the_goldens_cover_the_added_tokens() -> None:
    assert len(TEXTS) >= 110
    assert any("<|user|>" in case["text"] for case in TEXTS)
    assert any("<think>" in case["text"] for case in TEXTS)


@pytest.mark.parametrize("case", TEXTS, ids=lambda c: c["name"])
def test_a_text_encodes_as_transformers_did(
    encoder: GlmEncoder, case: Case
) -> None:
    assert _encode(encoder, case["text"]) == case["hf_ids"]


def test_a_lone_surrogate_raises_an_exception(encoder: GlmEncoder) -> None:
    # Not a PanicException, which a caller catching Exception would miss.
    with pytest.raises(UnicodeEncodeError):
        encoder.encode("cut \ud83d emoji")


def test_the_vocabulary_is_every_id_s_bytes(encoder: GlmEncoder) -> None:
    vocab = encoder.vocab()
    assert len(vocab) == GLM5_VOCAB_SIZE
    assert vocab[154_841] == b"<think>"
    assert vocab[154_842] == b"</think>"
    assert all(isinstance(row, bytes) and row for row in vocab)
    assert encoder.special_ids() == list(range(154_820, 154_838))


def test_concurrent_callers_get_the_serial_ids() -> None:
    encoder = GlmEncoder()
    texts = [f"{TEXTS[i % len(TEXTS)]['text']} #{i}" for i in range(1_000)]
    serial = [_encode(encoder, text) for text in texts]
    assert len({tuple(ids) for ids in serial}) == len(texts)

    def run(seed: int) -> list[Sequence[int]]:
        order = list(range(len(texts)))
        random.Random(seed).shuffle(order)
        got: list[Sequence[int]] = [()] * len(texts)
        for i in order:
            got[i] = _encode(encoder, texts[i])
        return got

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(run, range(32)))
    for got in results:
        assert got == serial


def test_encode_releases_the_gil(encoder: GlmEncoder) -> None:
    """The longest stall another Python thread sees while one prompt encodes is
    the interpreter's switch interval, not the encode."""
    text = "".join(f"word{i} 中文 {i % 997}\n" for i in range(50_000)) * 40
    encoder.encode(text)
    elapsed: list[float] = []

    def work() -> None:
        begin = time.perf_counter()
        encoder.encode(text)
        elapsed.append(time.perf_counter() - begin)

    # Timed from before the worker starts: a worker holding the GIL through
    # the encode would stall this loop for all of it.
    worker = threading.Thread(target=work)
    longest_gap = 0.0
    last = time.perf_counter()
    worker.start()
    while worker.is_alive():
        now = time.perf_counter()
        longest_gap = max(longest_gap, now - last)
        last = now
    worker.join()

    (encode_seconds,) = elapsed
    assert encode_seconds > 0.05, "the prompt must take long enough to see"
    assert longest_gap < encode_seconds / 2
