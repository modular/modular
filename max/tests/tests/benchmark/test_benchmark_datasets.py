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

"""Unit tests for benchmark_shared.datasets module."""

from __future__ import annotations

import itertools
import json
import logging
import multiprocessing as mp
import os
import re
from pathlib import Path
from typing import TypedDict
from unittest.mock import Mock, mock_open, patch

import msgspec
import numpy as np
import pytest
from datasets import Dataset
from huggingface_hub import errors as hf_hub_errors
from max.benchmark.benchmark_shared.config import ServingBenchmarkConfig
from max.benchmark.benchmark_shared.datasets import (
    DATASETS,
    DatasetSpec,
    HuggingFaceCachedSource,
    PixelGenerationSampledRequest,
    SampledRequest,
    SharedContext,
    agentic_code,
    artificial_analysis,
    chat_judge,
    code_debug,
    instruct_coder,
    nemotron_opencode,
    obfuscated_conversations,
    pixel_image_edit,
    pixel_synthetic,
    resolve_dataset,
)
from max.benchmark.benchmark_shared.datasets import random as random_dataset
from max.benchmark.benchmark_shared.datasets._hf_download import (
    hf_hub_download_with_retry,
)
from max.benchmark.benchmark_shared.datasets._tokenizer_pool import (
    TokenizerPool,
    _init_encoder,
)
from max.benchmark.benchmark_shared.datasets.agentic_tools import (
    ToolConfig,
)
from max.benchmark.benchmark_shared.datasets.all import (
    _resolve_agentic_tool_profiles,
)
from max.benchmark.benchmark_shared.datasets.artificial_analysis import (
    _TASK_TEMPLATES,
)
from max.benchmark.benchmark_shared.datasets.image_augmentation import (
    augment_samples_with_images,
)

# Import the module under test
from max.benchmark.benchmark_shared.datasets.multiturn_distribution_fit import (
    _MAX_JUNCTION_GROWTH,
    _cut_may_grow,
    _text_scaled_to_token_length,
    build_fitted_chat_samples,
    build_scaled_user_message,
    resolve_constant_delay_ms,
)
from max.benchmark.benchmark_shared.datasets.nemotron_opencode import (
    DEFAULT_NEMOTRON_OPENCODE_SUBSET,
    AnthropicTool,
    _anthropic_tool_to_openai,
)
from max.benchmark.benchmark_shared.datasets.random import (
    _PendingRequest,
    _PromptBuilder,
    _RandomVocab,
    _TurnDraw,
)
from max.benchmark.benchmark_shared.datasets.source import (
    HuggingFaceStreamedSource,
    UserFileSource,
)
from max.benchmark.benchmark_shared.datasets.types import (
    ChatSamples,
    OpenAIImage,
    RequestSamples,
)
from max.benchmark.benchmark_shared.seeds import Seeds
from PIL import Image
from tests.benchmark.benchmark_fakes import FakeTokenizer, fake_loader
from transformers import PreTrainedTokenizerFast
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


class _RoundTripTokenizer(FakeTokenizer):
    """Fake tokenizer whose decode(encode(x)) == x.

    `FakeTokenizer.decode` returns filler, which hides which pool a body came
    from.
    """

    def encode(
        self, text: str, add_special_tokens: bool = False, **_: object
    ) -> list[int]:
        return [ord(c) for c in text] or [32]

    def decode(
        self, ids: list[int], skip_special_tokens: bool = False, **_: object
    ) -> str:
        return "".join(chr(i) for i in ids)


def _round_trip_loader(
    name_or_path: str,
    model_max_length: int | None,
    trust_remote_code: bool,
    revision: str | None,
) -> _RoundTripTokenizer:
    return _RoundTripTokenizer(model_max_length=model_max_length or 4096)


class _PlaceholderTokenizer(_RoundTripTokenizer):
    """Round-trip tokenizer whose IDs from 900 up decode to `<unusedN>`.

    Like Gemma's placeholder tokens, each such ID re-encodes to many tokens.
    """

    def decode(
        self, ids: list[int], skip_special_tokens: bool = False, **_: object
    ) -> str:
        return "".join(f"<unused{i}>" if i >= 900 else chr(i) for i in ids)


def _placeholder_loader(
    name_or_path: str,
    model_max_length: int | None,
    trust_remote_code: bool,
    revision: str | None,
) -> _PlaceholderTokenizer:
    return _PlaceholderTokenizer(model_max_length=model_max_length or 4096)


def _raising_loader(
    name_or_path: str,
    model_max_length: int | None,
    trust_remote_code: bool,
    revision: str | None,
) -> FakeTokenizer:
    raise OSError("simulated Hub-offline tokenizer load failure")


def test_init_encoder_exits_quietly_on_loader_failure() -> None:
    """A worker whose tokenizer load fails exits via `SystemExit` with a
    logged warning, instead of letting the raw exception escape the pool
    initializer (which `BaseProcess._bootstrap` would otherwise print as an
    unhandled-exception traceback per crashed worker -- see MXSERV-373)."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    log_queue: mp.Queue[logging.LogRecord] = mp.get_context("spawn").Queue(-1)
    try:
        with pytest.raises(SystemExit):
            _init_encoder(
                "fake-model",
                None,
                False,
                None,
                None,
                _raising_loader,
                log_queue,
                logging.INFO,
            )
        record = log_queue.get(timeout=5)
        assert record.levelno == logging.WARNING
        assert "fake-model" in record.getMessage()
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


@pytest.mark.parametrize("disable_tqdm", [False, True])
def test_tokenizer_pool_progress_keeps_input_order(
    disable_tqdm: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Results stay in input order across many chunks, and the labelled
    progress bar goes to stderr unless `disable_tqdm` is set."""
    tok = FakeTokenizer()
    texts = ["x" * (4 + i % 97) for i in range(1000)]

    with TokenizerPool(
        tok, loader=fake_loader, disable_tqdm=disable_tqdm
    ) as pool:
        lens = pool.encode_lens(texts, desc="test-progress")

    assert lens == [len(text) for text in texts]
    bar_shown = "test-progress" in capsys.readouterr().err
    assert bar_shown is not disable_tqdm


def test_dataset_registry_structure() -> None:
    """Test that the registry has the expected structure."""
    assert len(DATASETS) > 0

    for dataset_name, spec in DATASETS.items():
        assert isinstance(dataset_name, str)
        assert isinstance(spec, DatasetSpec)
        assert callable(spec.sample)
        assert spec.tasks


def test_dataset_registry_contents() -> None:
    """Test that the registry contains expected datasets."""
    expected_datasets = {
        "agentic-code",
        "artificial-analysis",
        "arxiv-summarization",
        "chat-judge",
        "instruct-coder",
        "nemotron-opencode",
        "sharegpt",
        "code_debug",
        "random",
        "synthetic",
        "synthetic-pixel",
        "sonnet",
        "vision-arena",
        "axolotl",
        "batch-job",
        "obfuscated-conversations",
        "local-image",
    }
    assert set(DATASETS.keys()) == expected_datasets


def test_dataset_registry_multiturn_support_mapping() -> None:
    """Test that multiturn support is correctly configured."""
    expected_multiturn = {
        "agentic-code": True,
        "arxiv-summarization": False,
        "code_debug": True,
        "instruct-coder": True,
        "nemotron-opencode": True,
        "random": True,
        "synthetic": True,
        "sharegpt": False,
        "sonnet": False,
        "vision-arena": False,
        "axolotl": False,
        "batch-job": False,
        "synthetic-pixel": False,
        "local-image": False,
    }

    for dataset_name, expected_support in expected_multiturn.items():
        assert DATASETS[dataset_name].multiturn_chat == expected_support


def _cached_source(dataset_name: str) -> HuggingFaceCachedSource:
    """Returns a registered dataset's cached Hugging Face source."""
    source = DATASETS[dataset_name].source
    assert isinstance(source, HuggingFaceCachedSource)
    return source


def _streamed_source(dataset_name: str) -> HuggingFaceStreamedSource:
    """Returns a registered dataset's streamed Hugging Face source."""
    source = DATASETS[dataset_name].source
    assert isinstance(source, HuggingFaceStreamedSource)
    return source


def test_dataset_registry_sources() -> None:
    """Each dataset reads from the source that decides its data path."""
    assert _cached_source("synthetic") is _cached_source("sharegpt")
    assert _cached_source("code_debug").files == ("code_debug.jsonl",)
    assert _streamed_source("nemotron-opencode").reason
    for user_file_dataset in (
        "batch-job",
        "chat-judge",
        "local-image",
        "obfuscated-conversations",
    ):
        assert isinstance(DATASETS[user_file_dataset].source, UserFileSource)
    for generated_dataset in ("random", "synthetic-pixel"):
        assert DATASETS[generated_dataset].source is None


def test_resolve_dataset_with_dataset_name() -> None:
    """A dataset loaded by name alone fetches its source's file."""
    with patch.object(
        HuggingFaceCachedSource,
        "fetch_file",
        return_value="/cache/sharegpt.json",
    ):
        dataset = resolve_dataset("sharegpt")

    assert dataset.name == "sharegpt"
    assert dataset.spec is DATASETS["sharegpt"]
    assert dataset.data_path == "/cache/sharegpt.json"
    assert not dataset.spec.multiturn_chat


@patch("os.path.exists")
def test_resolve_dataset_with_dataset_path(mock_exists: Mock) -> None:
    """A dataset loaded with a path reads that path."""
    mock_exists.return_value = True  # Mock path exists

    dataset = resolve_dataset("synthetic", dataset_path="/path/to/dataset.json")

    assert dataset.name == "synthetic"
    assert dataset.spec is DATASETS["synthetic"]
    assert dataset.data_path == "/path/to/dataset.json"
    assert dataset.spec.multiturn_chat
    mock_exists.assert_called_once_with("/path/to/dataset.json")


@patch("os.path.exists")
def test_resolve_dataset_nonexistent_path(mock_exists: Mock) -> None:
    """Test that providing a nonexistent dataset_path raises error."""
    mock_exists.return_value = False  # Mock path doesn't exist

    with pytest.raises(ValueError) as exc_info:
        resolve_dataset("random", dataset_path="/nonexistent/path.json")

    assert "Dataset path /nonexistent/path.json does not exist" in str(
        exc_info.value
    )
    mock_exists.assert_called_once_with("/nonexistent/path.json")


def test_local_dataset_without_a_path_names_the_flag() -> None:
    """A dataset that reads a local file asks for --dataset-path."""
    with pytest.raises(ValueError, match="local-image reads a local file"):
        resolve_dataset("local-image")


@pytest.mark.parametrize(
    "dataset_name",
    [
        pytest.param("unknown_dataset", id="unknown_dataset"),
        pytest.param("vision-arena-unknown", id="registered_name_prefix"),
    ],
)
def test_resolve_dataset_unknown_dataset(dataset_name: str) -> None:
    """Test that unknown dataset names raise ValueError."""
    with pytest.raises(ValueError) as exc_info:
        resolve_dataset(dataset_name)

    assert f"Unknown dataset: {dataset_name}" in str(exc_info.value)
    assert "Available datasets:" in str(exc_info.value)


def test_loaded_dataset_str_is_its_name(tmp_path: Path) -> None:
    """A resolved dataset prints as its name, not its file's path."""
    local_copy = tmp_path / "dataset.json"
    local_copy.write_text("[]")
    dataset = resolve_dataset("synthetic", dataset_path=str(local_copy))
    assert str(dataset) == "synthetic"


@pytest.mark.parametrize(
    ("dataset_name", "repo_id", "filename", "revision"),
    [
        (
            "code_debug",
            "xinrongzhang2022/InfiniteBench",
            "code_debug.jsonl",
            _cached_source("code_debug").revision,
        ),
        (
            "sharegpt",
            "anon8231489123/ShareGPT_Vicuna_unfiltered",
            "ShareGPT_V3_unfiltered_cleaned_split.json",
            _cached_source("sharegpt").revision,
        ),
    ],
)
def test_huggingface_dataset_load_downloads(
    dataset_name: str, repo_id: str, filename: str, revision: str
) -> None:
    """resolve_dataset fetches a Hugging Face dataset's file from the Hub."""
    with (
        patch("os.path.exists", return_value=True),
        patch(
            "max.benchmark.benchmark_shared.datasets.source"
            ".hf_hub_download_with_retry",
            return_value="/path/to/downloaded/file",
        ) as mock_download,
    ):
        dataset = resolve_dataset(dataset_name)

    assert dataset.data_path == "/path/to/downloaded/file"
    mock_download.assert_called_once_with(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="dataset",
    )


def test_random_resolve_dataset() -> None:
    """Random generates its data, so it resolves to no path."""
    dataset = resolve_dataset("random")
    assert dataset.name == "random"
    assert dataset.spec is DATASETS["random"]
    assert dataset.data_path is None


def test_dataset_path_replaces_a_single_file_source(tmp_path: Path) -> None:
    """A local copy of a single-file source replaces the download."""
    local_copy = tmp_path / "sharegpt.json"
    local_copy.write_text("[]")
    with patch.object(HuggingFaceCachedSource, "fetch_file") as fetch_file:
        dataset = resolve_dataset("sharegpt", dataset_path=str(local_copy))
    assert dataset.data_path == str(local_copy)
    fetch_file.assert_not_called()


def test_single_file_source_downloads_without_a_dataset_path() -> None:
    with patch.object(
        HuggingFaceCachedSource,
        "fetch_file",
        return_value="/cache/sharegpt.json",
    ):
        dataset = resolve_dataset("sharegpt")
    assert dataset.data_path == "/cache/sharegpt.json"


def test_packaged_source_defaults_to_its_bundled_file() -> None:
    dataset = resolve_dataset("sonnet")
    assert dataset.data_path is not None
    assert dataset.data_path.endswith("sonnet_4x.txt")


@pytest.mark.parametrize(
    "dataset_name",
    [
        "arxiv-summarization",
        "artificial-analysis",
        "vision-arena",
        "nemotron-opencode",
        "random",
        "synthetic-pixel",
    ],
)
def test_dataset_path_is_an_error_without_a_single_file_source(
    dataset_name: str, tmp_path: Path
) -> None:
    """A dataset that reads no single file has nothing for the path to replace."""
    local_copy = tmp_path / "data.jsonl"
    local_copy.write_text("")
    with pytest.raises(ValueError, match="does not read --dataset-path"):
        resolve_dataset(dataset_name, dataset_path=str(local_copy))


class _RandomSampleOptions(TypedDict, total=False):
    """Random-dataset options a test sets explicitly."""

    min_input_len: int
    image_size: str
    image_count: int


def _sample_random_requests(
    *,
    model_max_length: int = 4096,
    num_requests: int,
    input_len: str,
    output_len: str,
    sys_prompt_ratio: float,
    max_num_unique_sys_prompt: int = 1,
    min_input_len: int | None = None,
    image_size: str | None = None,
    image_count: int | None = None,
) -> RequestSamples:
    """Samples from the random dataset with a fake tokenizer and its pool."""
    # Options left as None are not passed, so the library defaults stay tested.
    optional_options: _RandomSampleOptions = {}
    if min_input_len is not None:
        optional_options["min_input_len"] = min_input_len
    if image_size is not None:
        optional_options["image_size"] = image_size
    if image_count is not None:
        optional_options["image_count"] = image_count
    tok = FakeTokenizer(model_max_length=model_max_length)
    with TokenizerPool(tok, loader=fake_loader) as pool:
        return random_dataset.sample_requests(
            num_requests=num_requests,
            tokenizer=tok,
            pool=pool,
            input_len=input_len,
            output_len=output_len,
            sys_prompt_ratio=sys_prompt_ratio,
            max_num_unique_sys_prompt=max_num_unique_sys_prompt,
            **optional_options,
            seeds=Seeds(0),
        )


def test_random_sample_requests() -> None:
    """Test sampling random requests."""
    samples = _sample_random_requests(
        model_max_length=50,
        num_requests=2,
        input_len="N(50, 5)",
        output_len="N(20, 2)",
        sys_prompt_ratio=0.1,
    )

    assert len(samples.requests) == 2
    for request in samples.requests:
        assert isinstance(request, SampledRequest)


def test_random_requests_do_not_depend_on_the_request_count() -> None:
    """Request i is the same whether 4 or 12 requests are sampled."""
    tok = FakeTokenizer()

    def sample(num_requests: int) -> list[tuple[int, int | None]]:
        with TokenizerPool(tok, loader=fake_loader) as pool:
            samples = random_dataset.sample_requests(
                num_requests=num_requests,
                tokenizer=tok,
                pool=pool,
                input_len="N(64, 16)",
                output_len="N(16, 4)",
                sys_prompt_ratio=0.25,
                max_num_unique_sys_prompt=3,
                seeds=Seeds(0),
            )
        return [(r.prompt_len, r.output_len) for r in samples.requests]

    first = sample(12)
    assert first[:4] == sample(4)
    assert len(set(first)) > 1


def test_random_sessions_do_not_depend_on_the_session_count() -> None:
    """Session i is the same whether 4 or 12 sessions are sampled."""
    tok = FakeTokenizer()

    def sample(
        num_sessions: int,
    ) -> list[list[tuple[str, int, float | None]]]:
        with TokenizerPool(tok, loader=fake_loader) as pool:
            samples = random_dataset.gen_multiturn_random_requests(
                input_len="N(64, 16)",
                output_len="N(16, 4)",
                num_chat_sessions=num_sessions,
                num_turns="N(3, 1)",
                delay_between_chat_turns="N(500, 100)",
                pool=pool,
                sys_prompt_ratio=0.25,
                max_num_unique_sys_prompt=3,
                seeds=Seeds(0),
            )
        return [
            [
                (m.source, m.num_tokens, m.delay_until_next_message)
                for m in session.messages
            ]
            for session in samples.chat_sessions
        ]

    first = sample(12)
    assert first[:4] == sample(4)
    assert len({len(session) for session in first}) > 1


@pytest.mark.parametrize("sys_prompt_ratio", [0.0, 0.9])
def test_random_sample_requests_caps_prompts_with_one_warning(
    caplog: pytest.LogCaptureFixture, sys_prompt_ratio: float
) -> None:
    """Over-length requests are shortened to fit, reported in one warning."""
    # 0.95 * 100 = 95 usable tokens, so an 80-token prompt with 40 output
    # tokens is shortened to 55, system prompt included.
    num_requests = 3

    module = "max.benchmark.benchmark_shared.datasets.random"
    with caplog.at_level(logging.INFO, logger=module):
        samples = _sample_random_requests(
            model_max_length=100,
            num_requests=num_requests,
            input_len="80",
            output_len="40",
            sys_prompt_ratio=sys_prompt_ratio,
        )

    prompt_lens = [request.prompt_len for request in samples.requests]
    output_lens = [request.output_len for request in samples.requests]
    assert prompt_lens == [55] * num_requests
    assert output_lens == [40] * num_requests
    capping_logs = [
        record
        for record in caplog.records
        if "Shortened the prompts" in record.getMessage()
    ]
    assert len(capping_logs) == 1
    assert capping_logs[0].levelno == logging.WARNING
    expected_count = f"{num_requests} of {num_requests} requests"
    assert expected_count in capping_logs[0].getMessage()


def test_random_vocab_skips_ids_that_re_encode_to_many_tokens() -> None:
    """The scan drops placeholder IDs and keeps every other ID, special too."""
    placeholder_tok = _PlaceholderTokenizer()
    with TokenizerPool(placeholder_tok, loader=_placeholder_loader) as pool:
        placeholder_vocab = random_dataset._random_vocab(pool)
    round_trip_tok = _RoundTripTokenizer()
    with TokenizerPool(round_trip_tok, loader=_round_trip_loader) as pool:
        round_trip_vocab = random_dataset._random_vocab(pool)

    assert placeholder_vocab.size == 1000
    assert placeholder_vocab.ids.tolist() == list(range(900))
    assert round_trip_vocab.ids.tolist() == list(range(1000))


def test_random_vocab_draws_match_plain_draws_until_a_skipped_id() -> None:
    """A draw that hits a skipped ID is redrawn, and the rest stay put."""
    plain = Seeds(0).conversation(0).stream().randint(0, 1000, size=200)
    skipped = set(plain[:10].tolist())
    kept = np.array([i for i in range(1000) if i not in skipped])

    full = _RandomVocab(size=1000, ids=np.arange(1000))
    gapped = _RandomVocab(size=1000, ids=kept)
    full_draws = full.draw(Seeds(0).conversation(0).stream(), 200)
    gapped_draws = gapped.draw(Seeds(0).conversation(0).stream(), 200)

    assert full_draws == plain.tolist()
    assert len(gapped_draws) == 200
    assert not skipped & set(gapped_draws)
    kept_plain = [i for i in plain.tolist() if i not in skipped]
    assert gapped_draws[: len(kept_plain)] == kept_plain


def test_random_vocab_window_walks_past_skipped_ids() -> None:
    """Without gaps a window is the plain run from its offset, wrapped, and
    the skipped offsets of one run start different windows."""
    full = _RandomVocab(size=10, ids=np.arange(10))
    assert full.window(7, 5) == [7, 8, 9, 0, 1]
    gapped = _RandomVocab(size=10, ids=np.array([0, 1, 2, 5, 6, 7]))
    assert gapped.window(1, 3) == [1, 2, 5]
    assert gapped.window(7, 3) == [7, 0, 1]
    assert gapped.window(5, 0) == []
    assert gapped.window(8, 2) == [2, 5]
    assert gapped.window(9, 2) == [5, 6]


def test_random_session_shapes_do_not_depend_on_skipped_ids() -> None:
    """Skipped IDs take no extra draws from a conversation's stream, so
    every turn keeps the lengths and delays it draws without them."""

    def shapes(
        pool: TokenizerPool,
    ) -> list[list[tuple[str, int, float | None]]]:
        samples = random_dataset.gen_multiturn_random_requests(
            input_len="N(64, 16)",
            output_len="N(16, 4)",
            num_chat_sessions=12,
            num_turns="N(4, 1)",
            delay_between_chat_turns="N(500, 100)",
            pool=pool,
            sys_prompt_ratio=0.5,
            max_num_unique_sys_prompt=3,
            seeds=Seeds(0),
        )
        return [
            [
                (m.source, m.num_tokens, m.delay_until_next_message)
                for m in session.messages
            ]
            for session in samples.chat_sessions
        ]

    with TokenizerPool(
        _PlaceholderTokenizer(), loader=_placeholder_loader
    ) as pool:
        with_skipped_ids = shapes(pool)
    with TokenizerPool(
        _RoundTripTokenizer(), loader=_round_trip_loader
    ) as pool:
        without_skipped_ids = shapes(pool)

    assert with_skipped_ids == without_skipped_ids


@pytest.mark.parametrize("sys_prompt_ratio", [0.0, 0.9])
def test_random_requests_skip_ids_that_re_encode_to_many_tokens(
    caplog: pytest.LogCaptureFixture, sys_prompt_ratio: float
) -> None:
    """Prompts keep their exact length and marker when the vocabulary has
    placeholder IDs, and nothing is cut."""
    input_len = 256
    tok = _PlaceholderTokenizer()
    module = "max.benchmark.benchmark_shared.datasets.random"
    with (
        caplog.at_level(logging.INFO, logger=module),
        TokenizerPool(tok, loader=_placeholder_loader) as pool,
    ):
        samples = random_dataset.sample_requests(
            num_requests=40,
            tokenizer=tok,
            pool=pool,
            input_len=str(input_len),
            output_len="8",
            sys_prompt_ratio=sys_prompt_ratio,
            seeds=Seeds(0),
        )

    for i, request in enumerate(samples.requests):
        assert isinstance(request.prompt_formatted, str)
        assert "<unused" not in request.prompt_formatted
        assert f"[{i}] " in request.prompt_formatted
        assert request.prompt_len == input_len
    assert not any("Cut " in r.getMessage() for r in caplog.records)


def test_random_sessions_skip_ids_that_re_encode_to_many_tokens() -> None:
    """Every turn of a session keeps its exact length, and every first
    turn its marker, when the vocabulary has placeholder IDs."""
    input_len = 256
    tok = _PlaceholderTokenizer()
    with TokenizerPool(tok, loader=_placeholder_loader) as pool:
        samples = random_dataset.gen_multiturn_random_requests(
            input_len=str(input_len),
            output_len="8",
            num_chat_sessions=8,
            num_turns="3",
            delay_between_chat_turns=None,
            pool=pool,
            sys_prompt_ratio=0.9,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
        )

    for session_id, session in enumerate(samples.chat_sessions):
        users = session.messages[0::2]
        assert len(users) == 3
        assert f"[{session_id}] " in users[0].content
        for user in users:
            assert "<unused" not in user.content
            assert user.num_tokens == input_len


def test_random_prompts_that_grow_past_the_limit_are_cut(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A prompt that re-encodes past its limit is cut to its ID count, with
    one warning; a prompt that grows to the limit keeps its decoded text."""
    # 200 IDs may grow to 220 tokens. Each placeholder adds 10.
    plain_ids = list(range(65, 65 + 200))
    at_limit_ids = list(range(65, 65 + 198)) + [900, 901]
    over_limit_ids = list(range(65, 65 + 197)) + [900, 901, 902]
    pending = [
        _PendingRequest(prompt_ids=ids, output_len=8, capped=False)
        for ids in (plain_ids, at_limit_ids, over_limit_ids)
    ]
    tok = _PlaceholderTokenizer()

    module = "max.benchmark.benchmark_shared.datasets.random"
    with (
        caplog.at_level(logging.INFO, logger=module),
        TokenizerPool(tok, loader=_placeholder_loader) as pool,
    ):
        samples = random_dataset._finish_requests(pending, pool, 0)

    plain, at_limit, cut = samples.requests
    assert plain.prompt_formatted == tok.decode(plain_ids)
    assert plain.prompt_len == 200
    assert at_limit.prompt_formatted == tok.decode(at_limit_ids)
    assert at_limit.prompt_len == 220
    assert cut.prompt_formatted == tok.decode(over_limit_ids)[:200]
    assert cut.prompt_len == 200
    cut_logs = [
        record
        for record in caplog.records
        if "Cut 1 of 3 prompts" in record.getMessage()
    ]
    assert len(cut_logs) == 1
    assert cut_logs[0].levelno == logging.WARNING


def test_synthetic_prompts_that_grow_past_the_limit_are_cut(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The cut also bounds ShareGPT prompts whose IDs decode to text that
    re-encodes to many more tokens."""
    # Greek letters are IDs from 900 up, which decode to placeholders.
    rows = [
        {
            "id": f"c{i}",
            "conversations": [{"from": "human", "value": "αβγδ" * 16}],
        }
        for i in range(8)
    ]
    sharegpt_path = tmp_path / "sharegpt.json"
    sharegpt_path.write_text(json.dumps(rows))
    tok = _PlaceholderTokenizer()

    module = "max.benchmark.benchmark_shared.datasets.random"
    with (
        caplog.at_level(logging.INFO, logger=module),
        TokenizerPool(tok, loader=_placeholder_loader) as pool,
    ):
        samples = random_dataset.sample_requests(
            num_requests=2,
            tokenizer=tok,
            pool=pool,
            sharegpt_path=str(sharegpt_path),
            input_len="32",
            output_len="8",
            seeds=Seeds(0),
        )

    assert [r.prompt_len for r in samples.requests] == [32, 32]
    cut_logs = [
        record
        for record in caplog.records
        if "Cut 2 of 2 prompts" in record.getMessage()
    ]
    assert len(cut_logs) == 1


def test_random_sample_requests_rejects_output_that_fills_context() -> None:
    """An output length that leaves no room for a prompt fails fast."""
    with pytest.raises(
        ValueError,
        match=(
            r"Output length 92 \(sampled from output_len='92'\)"
            r" leaves no room for a prompt of at least 4"
            r" tokens: 92 \+ 4 exceeds 95 tokens \(0\.95 x model max"
            r" length 100\)\."
        ),
    ):
        _sample_random_requests(
            model_max_length=100,
            num_requests=2,
            input_len="80",
            output_len="92",
            sys_prompt_ratio=0.0,
        )


@pytest.mark.parametrize("sys_prompt_ratio", [-0.1, 1.5])
def test_random_sample_requests_rejects_sys_prompt_ratio_out_of_range(
    sys_prompt_ratio: float,
) -> None:
    """A system-prompt ratio outside [0, 1] fails fast."""
    with pytest.raises(
        ValueError,
        match=(
            rf"sys_prompt_ratio must be in \[0, 1\],"
            rf" got {sys_prompt_ratio}"
        ),
    ):
        _sample_random_requests(
            model_max_length=100,
            num_requests=2,
            input_len="20",
            output_len="10",
            sys_prompt_ratio=sys_prompt_ratio,
        )


def test_random_sample_requests_accepts_output_that_leaves_min_input() -> None:
    """An output length that leaves exactly min_input_len tokens is allowed."""
    # min_input_len is above FakeTokenizer's 4-token encode floor, so an
    # empty prompt cannot pass as a full-length one.
    samples = _sample_random_requests(
        model_max_length=100,
        num_requests=2,
        input_len="80",
        output_len="89",
        min_input_len=6,
        sys_prompt_ratio=0.0,
    )

    assert [request.prompt_len for request in samples.requests] == [6, 6]


def test_random_sample_requests_with_images() -> None:
    """--random-image-count/--random-image-size still work after the
    _generate_random_image extraction into image_augmentation.py."""
    samples = _sample_random_requests(
        model_max_length=200,
        num_requests=3,
        input_len="50",
        output_len="10",
        sys_prompt_ratio=0.0,
        image_size="64,64",
        image_count=2,
    )

    assert len(samples.requests) == 3
    for request in samples.requests:
        assert len(request.encoded_images) == 2
        for image in request.encoded_images:
            assert image["type"] == "image_url"
            assert image["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )


def test_random_sample_requests_counts_image_tokens_when_capping() -> None:
    """Image tokens count toward the context budget when prompts are capped."""
    # 0.95 * 1000 = 950 usable tokens. Two 512x512 images cost 2 * 256 = 512,
    # so a 400-token prompt with 100 output tokens is cut to 338 text tokens.
    samples = _sample_random_requests(
        model_max_length=1000,
        num_requests=2,
        input_len="400",
        output_len="100",
        sys_prompt_ratio=0.0,
        image_size="512,512",
        image_count=2,
    )

    lengths = [
        (request.prompt_len, request.output_len) for request in samples.requests
    ]
    assert lengths == [(338 + 512, 100)] * 2


def test_random_sample_requests_prices_images_by_area() -> None:
    """Each image's token cost scales with its pixel area."""
    # A 256x128 image is 1/8 of the 512x512 reference area: 256 / 8 = 32
    # tokens, so two of them add 64 tokens to each request's prompt length.
    samples = _sample_random_requests(
        model_max_length=1000,
        num_requests=2,
        input_len="50",
        output_len="10",
        sys_prompt_ratio=0.0,
        image_size="256,128",
        image_count=2,
    )

    assert [request.prompt_len for request in samples.requests] == [50 + 64] * 2


def test_random_sample_requests_rejects_images_that_fill_context() -> None:
    """Images that leave no room for a prompt fail fast."""
    with pytest.raises(
        ValueError,
        match=(
            r"Output length 10 \(sampled from output_len='10'\)"
            r" plus 1024 image tokens \(4 x 256\) leaves no room for a"
            r" prompt of at least 4 tokens: 10 \+ 1024 \+ 4 exceeds 950"
            r" tokens \(0\.95 x model max length 1000\)\. Lower the"
            r" output length or the image count, or use a model"
        ),
    ):
        _sample_random_requests(
            model_max_length=1000,
            num_requests=2,
            input_len="50",
            output_len="10",
            sys_prompt_ratio=0.0,
            image_size="512,512",
            image_count=4,
        )


def test_random_sample_requests_rejects_negative_image_count() -> None:
    """A negative image count fails fast instead of shrinking the budget."""
    with pytest.raises(
        ValueError, match=r"image_count must be non-negative, got -1"
    ):
        _sample_random_requests(
            model_max_length=1000,
            num_requests=2,
            input_len="50",
            output_len="10",
            sys_prompt_ratio=0.0,
            image_size="64,64",
            image_count=-1,
        )


def test_shared_contexts_empty_when_no_sys_prompt() -> None:
    """shared_contexts is empty when sys_prompt_ratio is 0."""
    samples = _sample_random_requests(
        num_requests=5,
        input_len="50",
        output_len="10",
        sys_prompt_ratio=0.0,
    )

    assert samples.shared_contexts == []


def test_shared_contexts_one_entry_per_unique_idx() -> None:
    """shared_contexts has exactly one SharedContext per unique sys_prompt_idx."""
    samples = _sample_random_requests(
        num_requests=10,
        input_len="50",
        output_len="10",
        sys_prompt_ratio=0.3,
    )

    assert len(samples.shared_contexts) == 1
    assert isinstance(samples.shared_contexts[0], SharedContext)


def test_shared_contexts_at_most_max_unique() -> None:
    """shared_contexts has at most max_num_unique_sys_prompt entries."""
    max_unique = 3
    samples = _sample_random_requests(
        num_requests=30,
        input_len="50",
        output_len="10",
        sys_prompt_ratio=0.3,
        max_num_unique_sys_prompt=max_unique,
    )

    assert len(samples.shared_contexts) <= max_unique
    for entry in samples.shared_contexts:
        assert isinstance(entry, SharedContext)
        assert entry.num_tokens > 0


@pytest.mark.parametrize(
    ("dataset_name", "dataset_path"),
    [
        pytest.param("sonnet", "/path/to/sonnet.txt", id="sonnet"),
        pytest.param("axolotl", "/path/to/axolotl.json", id="axolotl"),
        pytest.param(
            "obfuscated-conversations",
            "/path/to/obfuscated.jsonl",
            id="obfuscated_conversations",
        ),
    ],
)
def test_resolve_dataset_with_a_local_file_path(
    dataset_name: str, dataset_path: str
) -> None:
    """resolve_dataset reads an explicit path for a local-file dataset."""
    with patch("os.path.exists", return_value=True):
        dataset = resolve_dataset(dataset_name, dataset_path=dataset_path)

    assert dataset.name == dataset_name
    assert dataset.spec is DATASETS[dataset_name]
    assert dataset.data_path == dataset_path


def test_obfuscated_conversations_samples_with_replacement() -> None:
    """The obfuscated-conversations dataset samples the requested count."""
    # Mock tokenizer
    mock_tokenizer = Mock(spec=PreTrainedTokenizerBase)
    mock_tokenizer.vocab_size = 1000
    mock_tokenizer.all_special_ids = {0, 1, 2}
    mock_tokenizer.encode.return_value = [100]
    mock_tokenizer.decode.return_value = "random text"
    mock_tokenizer.return_value.input_ids = [100, 101, 102]

    with (
        patch(
            "builtins.open",
            mock_open(
                read_data='{"timestamp": "2023-01-01", "conversation_id": "conv1", "messages": "test message"}\n{"timestamp": "2023-01-02", "conversation_id": "conv2", "messages": "test message 2"}\n'
            ),
        ),
    ):
        samples = obfuscated_conversations.sample_requests(
            "/path/to/test/dataset.jsonl",
            num_requests=2,
            tokenizer=mock_tokenizer,
            output_lengths=[10, 20],
            seeds=Seeds(42),
        )
    assert len(samples.requests) == 2
    for request in samples.requests:
        assert isinstance(request, SampledRequest)


def test_code_debug_pinned_output_lengths_survive_skipped_prompts(
    tmp_path: Path,
) -> None:
    """A skipped prompt must not consume a pinned output length.

    ``--output-lengths N`` builds a list exactly ``num_requests`` long, so
    each accepted request takes the next entry, not the entry at its
    position in the dataset.
    """
    pinned_output_lengths = [100, 200]
    dataset_file = tmp_path / "code_debug.jsonl"
    rows = [
        {
            "id": row_id,
            "context": "x" * context_chars,
            "input": "",
            "answer": ["foo"],
            "options": ["foo", "bar", "baz", "qux"],
        }
        for row_id, context_chars in enumerate([5000, 1, 1])
    ]
    dataset_file.write_text("".join(json.dumps(row) + "\n" for row in rows))

    samples = code_debug.sample_requests(
        str(dataset_file),
        num_requests=len(pinned_output_lengths),
        tokenizer=FakeTokenizer(model_max_length=2000),
        output_lengths=pinned_output_lengths,
        shuffle=False,
        seeds=Seeds(0),
    )

    assert [
        request.output_len for request in samples.requests
    ] == pinned_output_lengths
    assert all(request.ignore_eos for request in samples.requests)


def test_local_datasets_with_default_files() -> None:
    """Packaged datasets resolve to their bundled file without a path."""
    dataset = resolve_dataset("axolotl")
    assert dataset.name == "axolotl"
    assert dataset.data_path is not None
    assert "axolotl_dummy.json" in dataset.data_path

    dataset = resolve_dataset("sonnet")
    assert dataset.name == "sonnet"
    assert dataset.data_path is not None
    assert "sonnet_4x.txt" in dataset.data_path


def _write_test_image(image_path: Path) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color="red").save(image_path)


def test_image_edit_dataset_sample_requests(tmp_path: Path) -> None:
    image_path = tmp_path / "images" / "sample.png"
    _write_test_image(image_path)
    dataset_path = tmp_path / "image_edit.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "prompt": "Turn this into watercolor",
                "image_path": "images/sample.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    samples = pixel_image_edit.sample_requests(
        str(dataset_path),
        num_requests=1,
        image_width=1024,
        image_steps=28,
        image_guidance_scale=3.5,
        seeds=Seeds(0),
    )
    request = samples.requests[0]
    assert isinstance(request, PixelGenerationSampledRequest)
    assert request.prompt_formatted == "Turn this into watercolor"
    assert request.input_image_paths == [str(image_path.resolve())]
    assert request.image_options is not None
    assert request.image_options.width == 1024
    assert request.image_options.steps == 28
    assert request.image_options.guidance_scale == 3.5


def test_image_edit_dataset_forwards_num_frames(tmp_path: Path) -> None:
    """image-to-video reuses the local-image dataset and threads num_frames."""
    image_path = tmp_path / "images" / "sample.png"
    _write_test_image(image_path)
    dataset_path = tmp_path / "image_edit.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "prompt": "Pan across the scene",
                "image_path": "images/sample.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    samples = pixel_image_edit.sample_requests(
        str(dataset_path),
        num_requests=1,
        image_width=832,
        image_height=480,
        num_frames=81,
        seeds=Seeds(0),
    )
    request = samples.requests[0]
    assert isinstance(request, PixelGenerationSampledRequest)
    assert request.input_image_paths == [str(image_path.resolve())]
    assert request.image_options is not None
    assert request.image_options.num_frames == 81


def test_image_edit_dataset_invalid_jsonl(tmp_path: Path) -> None:
    dataset_path = tmp_path / "bad.jsonl"
    dataset_path.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        pixel_image_edit.sample_requests(
            str(dataset_path), num_requests=1, seeds=Seeds(0)
        )


def test_synthetic_pixel_dataset_sample_requests_for_image_to_image() -> None:
    samples = pixel_synthetic.sample_requests(
        num_requests=2,
        benchmark_task="image-to-image",
        image_width=640,
        image_height=832,
        image_steps=18,
        image_guidance_scale=3.0,
    )

    assert len(samples.requests) == 2
    for request in samples.requests:
        assert isinstance(request, PixelGenerationSampledRequest)
        assert request.prompt_formatted.startswith("Random prompt")
        assert len(request.input_image_paths) == 1
        assert Path(request.input_image_paths[0]).exists()
        assert request.image_options is not None
        assert request.image_options.width == 640
        assert request.image_options.height == 832
        assert request.image_options.steps == 18
        assert request.image_options.guidance_scale == 3.0


def test_synthetic_pixel_dataset_sample_requests_for_image_to_video() -> None:
    samples = pixel_synthetic.sample_requests(
        num_requests=2,
        benchmark_task="image-to-video",
        image_width=832,
        image_height=480,
        num_frames=81,
    )

    assert len(samples.requests) == 2
    for request in samples.requests:
        assert isinstance(request, PixelGenerationSampledRequest)
        assert request.prompt_formatted.startswith("Random prompt")
        # image-to-video still attaches an input image, like image-to-image.
        assert len(request.input_image_paths) == 1
        assert Path(request.input_image_paths[0]).exists()
        assert request.image_options is not None
        assert request.image_options.num_frames == 81


def test_random_multiturn_emits_zero_prefix_turns() -> None:
    """gen_multiturn_random_requests always emits prefix_turns=0; the runner
    owns warmup prefix-turn assignment via _pick_warmup_population."""
    tok = FakeTokenizer()
    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = random_dataset.gen_multiturn_random_requests(
            input_len=32,
            output_len=16,
            num_chat_sessions=20,
            num_turns=3,
            delay_between_chat_turns=500,
            pool=pool,
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
        )

    assert all(s.prefix_turns == 0 for s in samples.chat_sessions)


def test_random_multiturn_truncation_logged_once_as_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sessions stopped early at the context limit are reported in one
    warning with counts, plus one debug line per truncated session."""
    # 0.95 * 200 = 190 usable tokens and each turn takes 32 + 16 = 48, so a
    # session fits 3 turns. Sessions planned at 2 turns fit; sessions planned
    # at 5 keep 3 and drop 2.
    tok = FakeTokenizer(model_max_length=200)
    num_sessions = 20

    module = "max.benchmark.benchmark_shared.datasets.random"
    with caplog.at_level(logging.DEBUG, logger=module):
        with TokenizerPool(tok, loader=fake_loader) as pool:
            samples = random_dataset.gen_multiturn_random_requests(
                input_len=32,
                output_len=16,
                num_chat_sessions=num_sessions,
                num_turns="Cat(2:1,5:1)",
                delay_between_chat_turns=None,
                pool=pool,
                sys_prompt_ratio=0.0,
                max_num_unique_sys_prompt=1,
                seeds=Seeds(0),
            )

    kept_turns = [len(s.messages) // 2 for s in samples.chat_sessions]
    assert set(kept_turns) == {2, 3}
    num_truncated = kept_turns.count(3)
    num_planned_turns = 2 * (num_sessions - num_truncated) + 5 * num_truncated
    truncation_logs = [
        record
        for record in caplog.records
        if "chat sessions early" in record.getMessage()
    ]
    assert len(truncation_logs) == 1
    assert truncation_logs[0].levelno == logging.WARNING
    message = truncation_logs[0].getMessage()
    assert f"Stopped {num_truncated} of {num_sessions} chat sessions" in message
    assert (
        f"dropped {2 * num_truncated} of {num_planned_turns} turns" in message
    )
    assert "truncated sessions kept 3 turns." in message
    per_session_logs = [
        record
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and "of 5 turns; turn 4 would bring the context to 192 tokens"
        in record.getMessage()
    ]
    assert len(per_session_logs) == num_truncated


def test_resolve_constant_delay_ms() -> None:
    rng = Seeds(0).constant_delay().stream()
    assert resolve_constant_delay_ms(None, rng) is None
    assert resolve_constant_delay_ms(12, rng) == 12.0
    assert resolve_constant_delay_ms("0", rng) == 0.0


@pytest.mark.parametrize("max_output_len", [None, 12])
@patch("max.benchmark.benchmark_shared.datasets.instruct_coder._load_pairs")
def test_instruct_coder_multiturn_fit_distributions(
    mock_load_pairs: Mock,
    max_output_len: int | None,
) -> None:
    """``fit_length_distributions`` honors turn count, lengths, and delay."""
    body = "hello world " * 80
    mock_load_pairs.return_value = [(body, "line\n" * 60)] * 400

    tok = FakeTokenizer(model_max_length=50_000)
    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = instruct_coder.gen_multiturn_sessions(
            "/tmp/instruct_coder_mock.json",
            num_sessions=4,
            tokenizer=tok,
            pool=pool,
            shuffle=False,
            fit_length_distributions=True,
            num_turns="DU(3,3)",
            input_len="80",
            output_len="20",
            max_output_len=max_output_len,
            delay_between_turns_dist="100",
            sys_prompt_ratio=0.0,
            seeds=Seeds(0),
        )

    assert len(samples.chat_sessions) == 4
    for session in samples.chat_sessions:
        assert len(session.messages) == 6
        for assistant in session.messages[1::2]:
            assert assistant.source == "assistant"
            assert assistant.num_tokens == (max_output_len or 20)
        # Each reply carries the delay before the turn that follows it; the
        # last reply has no such turn.
        assert [m.delay_until_next_message for m in session.messages[1::2]] == [
            100.0,
            100.0,
            None,
        ]
        for user in session.messages[0::2]:
            assert user.source == "user"
            # FakeTokenizer decodes to one unbroken run, so its truncation cut
            # and its marker join both land inside a word and each take the
            # per-junction allowance.
            assert 80 <= user.num_tokens <= 80 + 2 * _MAX_JUNCTION_GROWTH


@patch("max.benchmark.benchmark_shared.datasets.instruct_coder._load_pairs")
def test_instruct_coder_multiturn_compatible_with_image_augmentation(
    mock_load_pairs: Mock,
) -> None:
    """MXTOOLS-398: instruct-coder's --fit-distributions sessions can have
    the general, dataset-agnostic image augmentation mixed in on top,
    without instruct-coder needing its own image-generation logic."""
    body = "hello world " * 80
    mock_load_pairs.return_value = [(body, "line\n" * 60)] * 400

    tok = FakeTokenizer(model_max_length=50_000)
    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = instruct_coder.gen_multiturn_sessions(
            "/tmp/instruct_coder_mock.json",
            num_sessions=4,
            tokenizer=tok,
            pool=pool,
            shuffle=False,
            fit_length_distributions=True,
            num_turns="DU(3,3)",
            input_len="80",
            output_len="20",
            delay_between_turns_dist="100",
            sys_prompt_ratio=0.0,
            seeds=Seeds(0),
        )

    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=256,
        image_aspect_ratio=1.0,
        turn="first",
        seeds=Seeds(0),
    )

    assert len(samples.chat_sessions) == 4
    for session in samples.chat_sessions:
        user_messages = [m for m in session.messages if m.source == "user"]
        assert len(user_messages[0].images) == 1
        for later in user_messages[1:]:
            assert len(later.images) == 0


def _write_chat_judge_file(path: Path) -> None:
    """Write a single chat-judge session: system turn + 3 user turns."""
    path.write_text(
        json.dumps(
            {
                "session_id": "s0",
                "turns": [
                    {"text": "You are a judge.", "role": "system"},
                    {"text": "Item 0"},
                    {"text": "Item 1"},
                    {"text": "Item 2"},
                ],
            }
        )
        + "\n"
    )


def test_chat_judge_gen_chat_sessions_sets_per_turn_delay(
    tmp_path: Path,
) -> None:
    """The delay is sampled per turn and set on every user message except
    the final one; the system message never carries a delay."""
    dataset_file = tmp_path / "chat_judge.jsonl"
    _write_chat_judge_file(dataset_file)

    samples = chat_judge.gen_chat_sessions(
        str(dataset_file),
        num_sessions=1,
        tokenizer=FakeTokenizer(),
        shuffle=False,
        delay_between_turns_dist="100",
        seeds=Seeds(0),
    )

    (session,) = samples.chat_sessions
    assert session.messages[0].source == "system"
    assert session.messages[0].delay_until_next_message is None

    user_messages = [m for m in session.messages if m.source == "user"]
    assert [m.delay_until_next_message for m in user_messages] == [
        100.0,
        100.0,
        None,
    ]


def test_chat_judge_gen_chat_sessions_no_delay_by_default(
    tmp_path: Path,
) -> None:
    """Without a delay distribution, no message carries an inter-turn delay."""
    dataset_file = tmp_path / "chat_judge.jsonl"
    _write_chat_judge_file(dataset_file)

    samples = chat_judge.gen_chat_sessions(
        str(dataset_file),
        num_sessions=1,
        tokenizer=FakeTokenizer(),
        shuffle=False,
        seeds=Seeds(0),
    )

    (session,) = samples.chat_sessions
    assert all(m.delay_until_next_message is None for m in session.messages)


def test_every_user_body_is_marked_distinct() -> None:
    """Every body carries its own ``[N] `` marker, wrap or no wrap."""
    tok = FakeTokenizer(model_max_length=50_000)
    pool_texts = ["alpha body text", "beta body text", "gamma body text"]
    num_sessions = 5
    turns_per_session = 2  # 10 total turns, pool only has 3 -> wraps

    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=pool_texts,
            num_sessions=num_sessions,
            num_turns=str(turns_per_session),
            input_len="80",
            output_len="20",
            delay_between_turns_dist=None,
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
            log_prefix="test-wrap",
        )

    assert len(samples.chat_sessions) == num_sessions
    user_contents: list[str] = []
    for session in samples.chat_sessions:
        for user in session.messages[0::2]:
            assert user.source == "user"
            user_contents.append(user.content)

    assert len(user_contents) == num_sessions * turns_per_session

    # Numbered from the first body, monotonically, across the whole run.
    for index, content in enumerate(user_contents):
        assert content.startswith(f"[{index}] "), (
            f"expected '[{index}] ' prefix, got: {content!r}"
        )

    # Marker token budget reservation keeps on-the-wire length close to target.
    target_in = 80
    for user in (
        msg
        for session in samples.chat_sessions
        for msg in session.messages[0::2]
    ):
        assert abs(user.num_tokens - target_in) <= 4


def test_a_session_does_not_depend_on_the_session_count() -> None:
    """Session ``i`` is the same however many sessions follow it.

    The warmup pool grows with concurrency, so the session count changes
    across a sweep while the sessions must not.
    """
    tok = FakeTokenizer(model_max_length=50_000)

    def sessions(num_sessions: int) -> list[list[tuple[str, int]]]:
        with TokenizerPool(tok, loader=fake_loader) as pool:
            samples = build_fitted_chat_samples(
                pool=pool,
                user_text_pool=["alpha body text", "beta body text"],
                num_sessions=num_sessions,
                num_turns="DU(1, 6)",
                input_len="LN(4.0, 0.5)",
                output_len="LN(3.0, 0.5)",
                delay_between_turns_dist="U(0, 1000)",
                sys_prompt_ratio=0.0,
                max_num_unique_sys_prompt=1,
                seeds=Seeds(0),
                log_prefix="test-invariant",
            )
        return [
            [(m.content, m.num_tokens) for m in session.messages]
            for session in samples.chat_sessions
        ]

    assert sessions(4) == sessions(12)[:4]


def test_a_truncated_session_still_ends_without_a_delay() -> None:
    """A truncated session's last reply carries no delay.

    Truncation cuts the plan short, so the emitted last reply is not the
    planned last one.
    """
    tok = FakeTokenizer(model_max_length=200)
    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=["alpha body text", "beta body text"],
            num_sessions=2,
            num_turns="3",  # only turn 0 fits the context budget
            input_len="80",
            output_len="20",
            delay_between_turns_dist="30000",
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
            log_prefix="test",
        )
    assert samples.chat_sessions, "expected truncated-but-usable sessions"
    for session in samples.chat_sessions:
        assert session.messages[-1].source == "assistant"
        assert session.messages[-1].delay_until_next_message is None


def test_truncated_sessions_logged_once_in_aggregate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Context overflow is reported as one aggregate line, not one log line
    per truncated session."""
    # model_max_length is small enough that a second turn always overflows the
    # 0.95 * max_context budget, so every session is truncated after turn 0.
    tok = FakeTokenizer(model_max_length=200)
    pool_texts = ["alpha body text", "beta body text", "gamma body text"]
    num_sessions = 5

    module = (
        "max.benchmark.benchmark_shared.datasets.multiturn_distribution_fit"
    )
    with caplog.at_level(logging.INFO, logger=module):
        with TokenizerPool(tok, loader=fake_loader) as pool:
            samples = build_fitted_chat_samples(
                pool=pool,
                user_text_pool=pool_texts,
                num_sessions=num_sessions,
                num_turns="3",  # planned turns > 1, but only turn 0 fits
                input_len="80",
                output_len="20",
                delay_between_turns_dist=None,
                sys_prompt_ratio=0.0,
                max_num_unique_sys_prompt=1,
                seeds=Seeds(0),
                log_prefix="test-truncate",
            )

    # Each session kept exactly its first turn (one user + one assistant).
    assert len(samples.chat_sessions) == num_sessions
    for session in samples.chat_sessions:
        assert len(session.messages) == 2

    truncation_logs = [
        record
        for record in caplog.records
        if "truncated to fit" in record.getMessage()
    ]
    assert len(truncation_logs) == 1, (
        "expected a single aggregate truncation log, got: "
        f"{[record.getMessage() for record in truncation_logs]}"
    )
    assert (
        f"{num_sessions}/{num_sessions} sessions truncated"
        in truncation_logs[0].getMessage()
    )


_BASH_TOOL_ANTHROPIC = AnthropicTool(
    id="bash",
    description="run a shell command",
    inputSchema={
        "jsonSchema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }
    },
)
_TODOREAD_TOOL_ANTHROPIC = AnthropicTool(
    id="todoread",
    description="",
    inputSchema={"jsonSchema": {}},
)


def _mock_nemotron_rows() -> list[dict[str, object]]:
    """Three synthetic rows mimicking the Nemotron-SFT-OpenCode-v1 shape.

    ``tools`` is in Anthropic schema (``{id, description, inputSchema:
    {jsonSchema}}``) to match the real dataset, which records OpenCode CLI
    sessions whose tool definitions follow the Anthropic API.

    Note that ``content`` is deliberately heterogeneous: a plain ``str`` in
    most messages but a list of content blocks in the first assistant turn.
    This mirrors the upstream corpus and is exactly the shape that broke the
    old pyarrow-backed loader (PERF-2714).
    """
    return [
        {
            "messages": [
                {"role": "system", "content": "agent prompt"},
                {"role": "user", "content": "edit file a.py"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok, calling bash"}],
                },
                {"role": "tool", "content": "stdout"},
                {"role": "user", "content": "next step"},
                {"role": "assistant", "content": "done, here is the diff"},
            ],
            "tools": [msgspec.to_builtins(_BASH_TOOL_ANTHROPIC)],
        },
        {
            # Trace with no usable assistant reply — should be skipped by
            # both sample_requests() and gen_multiturn_sessions().
            "messages": [
                {"role": "system", "content": "agent prompt"},
                {"role": "user", "content": "hello"},
                {"role": "tool", "content": "result"},
            ],
            "tools": [],
        },
        {
            "messages": [
                {"role": "user", "content": "write hello world"},
                {"role": "assistant", "content": "print('hello world')"},
            ],
            "tools": [msgspec.to_builtins(_TODOREAD_TOOL_ANTHROPIC)],
        },
    ]


def _mock_nemotron_jsonl_lines() -> list[bytes]:
    """Encode :func:`_mock_nemotron_rows` as raw JSONL byte lines.

    This matches what :func:`nemotron_opencode._stream_jsonl_lines` yields,
    so patching that function drives the real msgspec line decoder.
    """
    return [json.dumps(row).encode("utf-8") for row in _mock_nemotron_rows()]


def _one_token_per_char_tokenizer() -> Mock:
    """Builds a mock tokenizer that maps each character to one token id."""
    tok = Mock(spec=PreTrainedTokenizerBase)
    tok.encode = Mock(
        side_effect=lambda text, add_special_tokens=False: (
            [0] * max(len(text), 1)
        )
    )
    return tok


@patch(
    "max.benchmark.benchmark_shared.datasets.nemotron_opencode"
    "._stream_jsonl_lines"
)
def test_nemotron_opencode_sample_requests(mock_stream: Mock) -> None:
    """``sample_requests`` collapses each row to (history, last_assistant)."""
    mock_stream.return_value = iter(_mock_nemotron_jsonl_lines())
    tok = _one_token_per_char_tokenizer()

    samples = nemotron_opencode.sample_requests(
        _streamed_source("nemotron-opencode"),
        num_requests=5,
        tokenizer=tok,
        shuffle=False,
        min_prompt_len=1,
        min_output_len=1,
        seeds=Seeds(0),
    )

    # Row 1 (multi-turn ending on assistant) and row 3 (single user/assistant)
    # both produce samples; row 2 (no usable assistant reply) is filtered out.
    assert len(samples.requests) == 2
    assert all(isinstance(r, SampledRequest) for r in samples.requests)
    assert all(isinstance(r.prompt_formatted, list) for r in samples.requests)
    # ``SampledRequest.tools`` carries the OpenAI-translated schemas so the
    # chat-completions driver can forward them as ``tools=[...]`` against the
    # MAX OpenAI-compatible server.
    assert [r.tools for r in samples.requests] == [
        [_anthropic_tool_to_openai(_BASH_TOOL_ANTHROPIC)],
        [_anthropic_tool_to_openai(_TODOREAD_TOOL_ANTHROPIC)],
    ]
    # ``ignore_eos=True`` always, matching sharegpt/arxiv (decode the full
    # target length even when ``output_len`` came from the dataset).
    assert all(r.ignore_eos is True for r in samples.requests)
    # The raw JSONL stream of the default subset was consumed exactly once.
    mock_stream.assert_called_once_with(
        _streamed_source("nemotron-opencode"), DEFAULT_NEMOTRON_OPENCODE_SUBSET
    )


@patch(
    "max.benchmark.benchmark_shared.datasets.nemotron_opencode"
    "._stream_jsonl_lines"
)
def test_nemotron_opencode_disable_tool_calls(mock_stream: Mock) -> None:
    """``enable_tool_calls=False`` drops rows containing tool messages."""
    mock_stream.return_value = iter(_mock_nemotron_jsonl_lines())
    tok = _one_token_per_char_tokenizer()

    samples = nemotron_opencode.sample_requests(
        _streamed_source("nemotron-opencode"),
        num_requests=5,
        tokenizer=tok,
        shuffle=False,
        enable_tool_calls=False,
        min_prompt_len=1,
        min_output_len=1,
        seeds=Seeds(0),
    )

    # Only row 3 has zero tool/non-chat messages.
    assert len(samples.requests) == 1
    # With tool calls disabled, ``tools`` is cleared even when the row has
    # schemas attached.
    assert samples.requests[0].tools is None


@patch(
    "max.benchmark.benchmark_shared.datasets.nemotron_opencode"
    "._stream_jsonl_lines"
)
def test_nemotron_opencode_gen_multiturn(mock_stream: Mock) -> None:
    """Multi-turn conversion alternates user/assistant and drops tools."""
    mock_stream.return_value = iter(_mock_nemotron_jsonl_lines())
    tok = _one_token_per_char_tokenizer()

    samples = nemotron_opencode.gen_multiturn_sessions(
        _streamed_source("nemotron-opencode"),
        num_sessions=5,
        tokenizer=tok,
        shuffle=False,
        min_input_len=1,
        min_output_len=1,
        seeds=Seeds(0),
    )

    # Row 1 yields 2 user/assistant turns, row 2 has no assistant pair and
    # is dropped, and row 3 yields 1 turn.
    assert len(samples.chat_sessions) == 2
    for session in samples.chat_sessions:
        # Alternation must hold.
        for i, msg in enumerate(session.messages):
            assert msg.source == ("user" if i % 2 == 0 else "assistant")
        # Assistant content placeholders are empty (filled by the live model
        # at run time, like agentic-code / instruct-coder).
        for assistant in session.messages[1::2]:
            assert assistant.content == ""


@patch(
    "max.benchmark.benchmark_shared.datasets.nemotron_opencode"
    "._stream_jsonl_lines"
)
def test_nemotron_opencode_iter_rows_heterogeneous_content(
    mock_stream: Mock,
) -> None:
    """Regression for PERF-2714: ``content`` may be a string or a list.

    The old ``datasets.load_dataset`` path unified a single Arrow schema
    across rows via pyarrow, which cannot represent ``messages[].content``
    being a ``str`` in one row and a list of content blocks in another. It
    aborted with ``ArrowInvalid: ... changed from string to array`` and then a
    whole-file ``pandas.read_json`` fallback failed with
    ``ValueError: Trailing data``. Decoding each JSONL line independently with
    msgspec must handle both shapes without error.
    """
    lines = [
        json.dumps(
            {"messages": [{"role": "user", "content": "plain string"}]}
        ).encode("utf-8"),
        json.dumps(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "block list"}],
                    }
                ]
            }
        ).encode("utf-8"),
        # A malformed line must be skipped, not abort the whole stream.
        b"{ this is not valid json",
        # An empty line is also tolerated.
        b"",
    ]
    mock_stream.return_value = iter(lines)

    rows = list(
        nemotron_opencode._iter_rows(
            _streamed_source("nemotron-opencode"),
            DEFAULT_NEMOTRON_OPENCODE_SUBSET,
        )
    )

    # The empty line is dropped by ``_stream_jsonl_lines`` in production; here
    # the mock yields it directly, so msgspec's decoder rejects it. Either
    # way, only the two well-formed rows survive.
    assert len(rows) == 2
    assert rows[0].messages is not None
    assert rows[0].messages[0].content == "plain string"
    assert rows[1].messages is not None
    content = rows[1].messages[0].content
    assert isinstance(content, list)
    assert content[0].text == "block list"


def test_nemotron_opencode_stream_path_uses_repo_id() -> None:
    """``_stream_jsonl_lines`` targets the dataset blob under ``datasets/``."""
    source = _streamed_source("nemotron-opencode")
    captured: dict[str, str] = {}

    class _FakeFile:
        def __enter__(self) -> _FakeFile:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def __iter__(self):
            return iter([b'{"messages": []}\n'])

    class _FakeFs:
        def open(self, path: str, mode: str) -> _FakeFile:
            captured["path"] = path
            captured["mode"] = mode
            return _FakeFile()

    with patch(
        "max.benchmark.benchmark_shared.datasets.source.HfFileSystem",
        return_value=_FakeFs(),
    ):
        lines = list(nemotron_opencode._stream_jsonl_lines(source, "general"))

    assert lines == [b'{"messages": []}']
    assert captured["mode"] == "rb"
    assert (
        captured["path"] == f"datasets/{source.repo_id}@{source.revision}"
        "/general/data.jsonl"
    )


def test_nemotron_opencode_rejects_unknown_subset() -> None:
    tok = Mock(spec=PreTrainedTokenizerBase)
    with pytest.raises(ValueError, match="Unknown Nemotron-OpenCode subset"):
        nemotron_opencode.sample_requests(
            _streamed_source("nemotron-opencode"),
            num_requests=1,
            tokenizer=tok,
            subset="does-not-exist",
            seeds=Seeds(0),
        )


def test_anthropic_tool_to_openai_canonical() -> None:
    """Canonical Anthropic shape maps to OpenAI ``{type, function}``."""
    out = _anthropic_tool_to_openai(_BASH_TOOL_ANTHROPIC)
    assert out == {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }


def test_anthropic_tool_to_openai_inputschema_without_jsonschema_wrapper() -> (
    None
):
    """Some rows put the JSON Schema directly under ``inputSchema``."""
    tool = AnthropicTool(
        id="ls",
        description="list files",
        inputSchema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
        },
    )
    out = _anthropic_tool_to_openai(tool)
    assert out["function"]["parameters"] == {
        "type": "object",
        "properties": {"path": {"type": "string"}},
    }


def test_anthropic_tool_to_openai_missing_fields() -> None:
    """Missing ``inputSchema`` / ``description`` collapse to safe defaults."""
    assert _anthropic_tool_to_openai(AnthropicTool(id="noop")) == {
        "type": "function",
        "function": {
            "name": "noop",
            "description": "",
            "parameters": {},
        },
    }


# ===----------------------------------------------------------------------=== #
# Artificial Analysis corpus generator
# ===----------------------------------------------------------------------=== #


def _prompt_text(req: SampledRequest) -> str:
    """Narrow an AA text request's ``prompt_formatted`` to ``str``.

    AA requests always carry a plain string prompt (no chat messages), so this
    asserts the runtime type and satisfies MyPy for the ``str | list`` union.
    """
    assert isinstance(req.prompt_formatted, str)
    return req.prompt_formatted


def _stub_aa_articles(
    monkeypatch: pytest.MonkeyPatch, articles: list[str]
) -> None:
    """Stubs the article split the AA dataset loads to a fixed list."""
    split = Dataset.from_list([{"article": a} for a in articles])
    monkeypatch.setattr(
        HuggingFaceCachedSource, "load_parquet", lambda self: split
    )


def test_aa_in_registry() -> None:
    """The artificial-analysis dataset resolves through the registry."""
    spec = DATASETS["artificial-analysis"]
    assert spec.sample is artificial_analysis.sample
    assert spec.source is DATASETS["arxiv-summarization"].source


def test_aa_requires_input_len(monkeypatch: pytest.MonkeyPatch) -> None:
    """input_len is mandatory."""
    _stub_aa_articles(monkeypatch, ["word " * 100])
    with pytest.raises(ValueError, match="input_len is required"):
        artificial_analysis.sample_requests(
            _cached_source("artificial-analysis"),
            num_requests=1,
            tokenizer=FakeTokenizer(),
            seeds=Seeds(0),
        )


def test_aa_sizes_prompts_to_budget_and_rotates_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prompts stay within the model-tokenizer budget and rotate tasks."""
    # Plenty of long articles so each prompt can be filled to budget. The fake
    # tokenizer counts ~1 token/char, so input_len must exceed the template
    # overhead (a couple hundred chars).
    articles = [f"alpha{i} " * 500 for i in range(20)]
    _stub_aa_articles(monkeypatch, articles)
    input_len = 2000

    samples = artificial_analysis.sample_requests(
        _cached_source("artificial-analysis"),
        num_requests=4,
        tokenizer=FakeTokenizer(),
        output_lengths=[1000, 1500, 2000, 1000],
        input_len=input_len,
        seeds=Seeds(0),
    )

    requests = samples.requests
    assert len(requests) == 4

    # Four requests are one block, which uses each of AA's tasks once.
    assert len(_TASK_TEMPLATES) == 4
    template_heads = {p.split("\n", 1)[0] for p, _ in _TASK_TEMPLATES.values()}
    assert {
        _prompt_text(r).split("\n", 1)[0] for r in requests
    } == template_heads

    for r, expected_out in zip(requests, [1000, 1500, 2000, 1000], strict=True):
        # Whole prompt is sized to the model-tokenizer budget.
        assert 0 < r.prompt_len <= input_len
        # Output budget is honored and EOS is ignored to force min length.
        assert r.output_len == expected_out
        assert r.ignore_eos is True
        assert r.encoded_images == []


def test_aa_without_output_lengths_leaves_eos_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no output budget, requests don't force generation length."""
    articles = [f"beta{i} " * 500 for i in range(8)]
    _stub_aa_articles(monkeypatch, articles)

    samples = artificial_analysis.sample_requests(
        _cached_source("artificial-analysis"),
        num_requests=2,
        tokenizer=FakeTokenizer(),
        input_len=2000,
        seeds=Seeds(0),
    )

    for r in samples.requests:
        assert r.output_len is None
        assert r.ignore_eos is False


def test_aa_sampled_output_len_caps_with_eos_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sampled output_len caps max tokens but leaves EOS enabled."""
    articles = [f"gamma{i} " * 500 for i in range(8)]
    _stub_aa_articles(monkeypatch, articles)

    samples = artificial_analysis.sample_requests(
        _cached_source("artificial-analysis"),
        num_requests=2,
        tokenizer=FakeTokenizer(),
        input_len=2000,
        output_len=50,  # constant distribution -> deterministic cap
        seeds=Seeds(0),
    )

    for r in samples.requests:
        # Output length is set (a runaway cap), but EOS is not ignored.
        assert r.output_len == 50
        assert r.ignore_eos is False


def test_hf_hub_download_retries_on_racy_cache_entry() -> None:
    """A racy `.incomplete` FileNotFoundError triggers one force_download retry."""
    with patch(
        "max.benchmark.benchmark_shared.datasets._hf_download"
        ".huggingface_hub.hf_hub_download",
        side_effect=[
            FileNotFoundError("dangling .incomplete"),
            "/cache/d.json",
        ],
    ) as mock_download:
        assert hf_hub_download_with_retry(repo_id="org/d") == "/cache/d.json"
    assert mock_download.call_args_list[1].kwargs["force_download"] is True


def test_hf_hub_download_does_not_retry_offline_miss() -> None:
    """An offline/uncached miss (LocalEntryNotFoundError) is surfaced at once."""
    with patch(
        "max.benchmark.benchmark_shared.datasets._hf_download"
        ".huggingface_hub.hf_hub_download",
        side_effect=hf_hub_errors.LocalEntryNotFoundError("offline"),
    ) as mock_download:
        with pytest.raises(hf_hub_errors.LocalEntryNotFoundError):
            hf_hub_download_with_retry(repo_id="org/d")
    assert mock_download.call_count == 1


def _has_system_block(content: str) -> bool:
    # build_scaled_user_message joins [system, body] with a blank line, and
    # emits a single part when there is no system block.
    return "\n\n" in content


def test_system_prefix_lands_on_the_first_turn_only() -> None:
    """A session resends its history, so a later system block is a duplicate."""
    tok = FakeTokenizer(model_max_length=50_000)

    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=[f"body-{i} " * 40 for i in range(20)],
            num_sessions=3,
            num_turns="4",
            input_len="400",
            output_len="20",
            delay_between_turns_dist=None,
            sys_prompt_ratio=0.5,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
            log_prefix="test-sys",
        )

    assert samples.chat_sessions
    for session in samples.chat_sessions:
        users = [m for m in session.messages if m.source == "user"]
        assert len(users) == 4
        assert _has_system_block(users[0].content)
        for later in users[1:]:
            assert not _has_system_block(later.content)

    # The prefix must still reach warmup now that only turn 0 carries one.
    assert samples.shared_contexts


class _WordStartTokenizer:
    """Fake tokenizer whose ids carry the leading space of a word.

    A byte-level BPE behaves this way: a word that a repeat glues onto the
    previous one loses its spaced id and falls back to per-character ids, so
    the splice costs more ids than the two copies did apart.
    """

    unk_token_id = None
    all_special_ids: frozenset[int] = frozenset()
    vocab_size = 1000

    _SPACED = {" the": 10, " cat": 11}
    _BARE = {"the": 20, "cat": 21}
    _CHARS = {c: 30 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
    _SPACE = 60

    def __init__(self, model_max_length: int = 50_000) -> None:
        self.model_max_length = model_max_length
        self.encode_calls = 0

    def _reverse(self) -> dict[int, str]:
        table = {tid: piece for piece, tid in self._SPACED.items()}
        table.update({tid: piece for piece, tid in self._BARE.items()})
        table.update({tid: char for char, tid in self._CHARS.items()})
        table[self._SPACE] = " "
        return table

    def decode(
        self, ids: list[int], skip_special_tokens: bool = False, **_: object
    ) -> str:
        table = self._reverse()
        return "".join(table[tid] for tid in ids)

    def encode(
        self, text: str, add_special_tokens: bool = False, **_: object
    ) -> list[int]:
        self.encode_calls += 1
        ids: list[int] = []
        i = 0
        while i < len(text):
            piece, tid = self._match(text, i)
            ids.append(tid)
            i += len(piece)
        return ids

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._SPACE

    def _match(self, text: str, i: int) -> tuple[str, int]:
        # A spaced id only matches at a space, and a bare id only where a word
        # starts, so a glued word lands on the per-character fallback.
        word_start = i == 0 or text[i - 1] == " "
        tables = [self._SPACED]
        if word_start:
            tables.append(self._BARE)
        for table in tables:
            for piece, tid in table.items():
                if text.startswith(piece, i):
                    return piece, tid
        if text[i] == " ":
            return " ", self._SPACE
        return text[i], self._CHARS[text[i]]


def test_repeat_count_adds_the_measured_seam_growth() -> None:
    """A repeat's drift is per seam, and one measured seam gives it exactly.

    A seam that lengthens the re-encode and one that shortens it both come
    out exact, from the base encode and three short probe encodes, with no
    re-encode of the whole body.
    """
    tok = _WordStartTokenizer()

    tok.encode_calls = 0
    glued = "the cat"
    glued_text, glued_tokens = _text_scaled_to_token_length(tok, glued, 8)
    assert tok.encode_calls == 4
    assert len(tok.encode(glued_text)) > 8  # the seam lengthens the re-encode
    assert glued_tokens == len(tok.encode(glued_text))

    tok.encode_calls = 0
    separated = "the cat "
    separated_text, separated_tokens = _text_scaled_to_token_length(
        tok, separated, 9
    )
    assert tok.encode_calls == 4
    assert len(tok.encode(separated_text)) < 9  # the seam merges
    assert separated_tokens == len(tok.encode(separated_text))


def test_repeat_with_no_split_near_the_seam_reencodes() -> None:
    """A copy with no split cannot bound its seam, so the count is exact."""
    tok = _WordStartTokenizer()

    tok.encode_calls = 0
    text, num_tokens = _text_scaled_to_token_length(tok, "cat", 7, min_len=1)
    # The base and the re-encode, with no probe.
    assert tok.encode_calls == 2
    assert num_tokens == len(tok.encode(text))


def test_empty_body_with_no_minimum_scales_to_nothing() -> None:
    """A body with no ids and no minimum length gives an empty turn."""
    msg = build_scaled_user_message(_WordStartTokenizer(), "", 0, 0.0, 0, 0)
    assert msg.content == ""
    assert msg.num_tokens == 0


class _CrossMergeBpe:
    """Fake BPE whose space before a word merges across the word's characters.

    Here ``pqr`` and ``stu`` are one character each, as multibyte UTF-8
    characters are under a byte-level BPE, and the word ``pqrstu`` encodes
    to those two ids. After a space, the space takes ``p`` and ``q``, and
    the leftover ``r`` merges with ``s`` across the two characters, so the
    spaced word costs four ids where a space and the word cost three. A space
    and ``pqr`` alone still merge into one id, so the seam of a repeat looks
    like a merge to any probe that only reads the two ids at the seam. GLM
    5.3 splits a space before Korean and Japanese words the same way.
    """

    unk_token_id = None
    all_special_ids: frozenset[int] = frozenset()

    _MERGES = [
        (" ", "p"),
        (" p", "q"),
        ("p", "q"),
        ("pq", "r"),
        ("r", "s"),
        ("s", "t"),
        ("st", "u"),
        (" pq", "r"),
    ]

    def __init__(self) -> None:
        pieces = [" ", "p", "q", "r", "s", "t", "u"]
        pieces += [left + right for left, right in self._MERGES]
        self._ids = {piece: tid for tid, piece in enumerate(pieces)}
        self._pieces = dict(enumerate(pieces))

    def encode(
        self, text: str, add_special_tokens: bool = False, **_: object
    ) -> list[int]:
        ids: list[int] = []
        for word in re.findall(r"\s*\S+|\s+", text):
            ids += [self._ids[piece] for piece in self._merge(list(word))]
        return ids

    def decode(
        self, ids: list[int], skip_special_tokens: bool = False, **_: object
    ) -> str:
        return "".join(self._pieces[tid] for tid in ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._ids[" "]

    def _merge(self, symbols: list[str]) -> list[str]:
        while True:
            ranked = [
                (self._MERGES.index(pair), i)
                for i, pair in enumerate(itertools.pairwise(symbols))
                if pair in self._MERGES
            ]
            if not ranked:
                return symbols
            _, i = min(ranked)
            symbols[i : i + 2] = [symbols[i] + symbols[i + 1]]


def test_seam_that_regroups_a_whole_word_is_counted() -> None:
    """A seam is measured out to the next split, not just at its two ids.

    The copy ends in a space and opens with a word the space regroups, so
    every seam costs one id more than the copies' counts, while the space
    and the copy's first id alone merge into one.
    """
    tok = _CrossMergeBpe()
    body = "pqrstu "
    ids = tok.encode(body)
    assert len(ids) == 3
    # The premise: the two ids at the seam merge, but the whole word grows.
    assert len(tok.encode(tok.decode(ids[-1:] + ids[:1]))) == 1
    assert len(tok.encode(body * 2)) == 2 * len(ids) + 1

    text, num_tokens = _text_scaled_to_token_length(tok, body, 30, min_len=1)
    assert text == body * 10
    assert num_tokens == len(tok.encode(text)) == 39


def test_truncation_end_allows_for_a_word_cut_in_two() -> None:
    """A cut between words keeps the id count exact; one inside a word is bound.

    The truncated text's last word is the only place its re-encode can differ,
    so only a cut inside a word takes the per-junction allowance.
    """
    tok = _WordStartTokenizer()

    mid_word_text, mid_word_tokens = _text_scaled_to_token_length(
        tok, "the cats", 2, min_len=1
    )
    assert mid_word_text == "the cat"
    real = len(tok.encode(mid_word_text))
    assert mid_word_tokens >= real
    assert mid_word_tokens <= real + _MAX_JUNCTION_GROWTH

    boundary_text, boundary_tokens = _text_scaled_to_token_length(
        tok, "the cat the cat", 2, min_len=1
    )
    assert boundary_text == "the cat"
    assert boundary_tokens == len(tok.encode(boundary_text))


def test_part_join_allowance_bounds_a_glued_marker() -> None:
    """A marker glued onto the body costs ids the parts' own counts miss.

    The marker and the body are counted apart, so the join can re-encode
    longer; the allowance keeps the recorded count at or above the real one.
    """
    tok = _WordStartTokenizer()

    marked = build_scaled_user_message(
        tok,
        "the cat",
        4,
        0.0,
        0,
        1,
        unique_marker="zz",
    )
    real = len(tok.encode(marked.content))
    # The premise: without the allowance the two parts' counts fall short.
    assert real > len(tok.encode("zz")) + len(tok.encode("the cat"))
    assert marked.num_tokens >= real
    assert marked.num_tokens <= real + _MAX_JUNCTION_GROWTH

    unmarked = build_scaled_user_message(tok, "the cat", 4, 0.0, 0, 1)
    assert unmarked.num_tokens == len(tok.encode(unmarked.content))


@pytest.fixture(scope="module")
def byte_level_bpe() -> PreTrainedTokenizerFast:
    """The Llama 3 tokenizer checked into the repo, so these tests run offline."""
    path = os.environ.get("BYTE_LEVEL_BPE_TOKENIZER_JSON")
    if not path:
        pytest.skip("BYTE_LEVEL_BPE_TOKENIZER_JSON is set only under bazel")
    return PreTrainedTokenizerFast(tokenizer_file=path)


@pytest.mark.parametrize("cut", range(1, 8))
def test_cut_through_a_multibyte_character_takes_the_allowance(
    byte_level_bpe: PreTrainedTokenizerFast, cut: int
) -> None:
    """A cut that splits a character's UTF-8 bytes is never counted exact.

    The kept bytes decode to U+FFFD, which no word-character test sees as part
    of a word. Cuts 1 and 5 keep one of four byte ids, so the next id does not
    complete the character either and adds no text after the cut.
    """
    tok = byte_level_bpe
    text = "𠮷𠮷"
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 8  # four byte-level ids per character

    scaled_text, num_tokens = _text_scaled_to_token_length(
        tok, text, cut, min_len=1
    )
    assert num_tokens >= len(tok.encode(scaled_text, add_special_tokens=False))
    assert _cut_may_grow(tok, ids[:cut], ids)
    if cut % 4:
        assert scaled_text.endswith("\N{REPLACEMENT CHARACTER}")
    assert num_tokens == cut + 3  # pins _MAX_JUNCTION_GROWTH


@pytest.mark.parametrize("sys_prompt_ratio", [0.0, 0.5])
def test_marker_join_counts_a_multibyte_word_it_merges_with(
    byte_level_bpe: PreTrainedTokenizerFast, sys_prompt_ratio: float
) -> None:
    """The marker's trailing space merges into a Hangul word and costs ids.

    The marker and the body are counted apart, and the join re-encodes two
    ids longer, so a rule that trusts any join next to whitespace understates
    the turn. The join is measured, so the marker-only turn is exact.
    """
    tok = byte_level_bpe
    marker, body = "[7] ", "스크립트"

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    assert count(marker + body) == count(marker) + count(body) + 2
    target = count(marker) + count(body)
    if sys_prompt_ratio:
        target *= 2

    msg = build_scaled_user_message(
        tok, body, target, sys_prompt_ratio, 0, 1, unique_marker=marker
    )
    assert msg.content.endswith(marker + body)
    real = count(msg.content)
    assert msg.num_tokens >= real
    if not sys_prompt_ratio:
        assert msg.num_tokens == real


def test_random_first_turns_with_equal_draws_share_no_prefix(
    byte_level_bpe: PreTrainedTokenizerFast,
) -> None:
    """Conversations whose draws pick the same offset still open apart.

    Each first turn starts with its conversation's number, so a repeated
    offset can no longer give two conversations the same prompt.
    """
    builder = _PromptBuilder(
        tokenizer=byte_level_bpe,
        sys_prompt_pool=[],
        user_prompt_pool=None,
        max_context_length=1000,
        vocab=_RandomVocab(
            size=byte_level_bpe.vocab_size,
            ids=np.arange(byte_level_bpe.vocab_size),
        ),
    )
    draw = _TurnDraw(
        input_len=16,
        output_len=1,
        delay_ms=None,
        sys_prompt_idx=0,
        token_offset=5,
        follow_up_prompt=None,
    )
    conversations = [1, 2, 11, 12]
    pending = [
        builder.build(
            draw,
            pool_prompt=None,
            sys_prompt_ratio=0.0,
            images=[],
            first_turn_of=i,
        )
        for i in conversations
    ]

    assert all(len(p.prompt_ids) == draw.input_len for p in pending)
    texts = [byte_level_bpe.decode(p.prompt_ids) for p in pending]
    for i, text in zip(conversations, texts, strict=True):
        assert text.startswith(f"[{i}] ")
    # A follow-up turn takes no number, so its text is the draw's alone.
    follow_up = builder.build(
        draw, pool_prompt=None, sys_prompt_ratio=0.0, images=[]
    )
    assert follow_up.prompt_ids[0] == draw.token_offset


def test_a_first_turn_marker_keeps_the_prompt_length(
    byte_level_bpe: PreTrainedTokenizerFast,
) -> None:
    """With no user part to hold it, the marker takes system-prompt tokens."""
    builder = _PromptBuilder(
        tokenizer=byte_level_bpe,
        sys_prompt_pool=[
            byte_level_bpe.encode("abc", add_special_tokens=False)
        ],
        user_prompt_pool=None,
        max_context_length=1000,
        vocab=_RandomVocab(
            size=byte_level_bpe.vocab_size,
            ids=np.arange(byte_level_bpe.vocab_size),
        ),
    )
    draw = _TurnDraw(
        input_len=16,
        output_len=1,
        delay_ms=None,
        sys_prompt_idx=0,
        token_offset=5,
        follow_up_prompt=None,
    )
    marker = byte_level_bpe.encode("[3] ", add_special_tokens=False)

    request = builder.build(
        draw,
        pool_prompt=None,
        sys_prompt_ratio=1.0,
        images=[],
        first_turn_of=3,
    )

    assert len(request.prompt_ids) == draw.input_len
    assert request.prompt_ids[-len(marker) :] == marker


def test_random_samplers_number_every_first_turn_and_no_follow_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both samplers pass each conversation's number to its first turn only."""
    numbers: list[int | None] = []
    build = _PromptBuilder.build

    def record(
        self: _PromptBuilder,
        draw: _TurnDraw,
        *,
        pool_prompt: int | None,
        sys_prompt_ratio: float,
        images: list[OpenAIImage],
        first_turn_of: int | None = None,
    ) -> _PendingRequest:
        numbers.append(first_turn_of)
        return build(
            self,
            draw,
            pool_prompt=pool_prompt,
            sys_prompt_ratio=sys_prompt_ratio,
            images=images,
            first_turn_of=first_turn_of,
        )

    monkeypatch.setattr(_PromptBuilder, "build", record)
    tok = FakeTokenizer()
    with TokenizerPool(tok, loader=fake_loader) as pool:
        random_dataset.sample_requests(
            num_requests=3,
            tokenizer=tok,
            pool=pool,
            input_len="32",
            output_len="8",
            sys_prompt_ratio=0.5,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
        )
        assert numbers == [0, 1, 2]
        numbers.clear()
        random_dataset.gen_multiturn_random_requests(
            input_len=32,
            output_len=8,
            num_chat_sessions=3,
            num_turns=2,
            delay_between_chat_turns=0,
            pool=pool,
            sys_prompt_ratio=0.5,
            max_num_unique_sys_prompt=1,
            seeds=Seeds(0),
        )
    assert numbers == [0, 1, 2, None, None, None]


# ---------------------------------------------------------------------------
# Agent rounds and text pools
# ---------------------------------------------------------------------------


def _tools(input_len: str = "40") -> list[ToolConfig]:
    return [
        ToolConfig.model_validate({"input-len": input_len, "output-len": "10"})
    ]


def _build(
    tok: object,
    loader: object,
    *,
    user_pool: list[str],
    tool_pool: list[str] | None = None,
    num_turns: str = "2",
    rounds: str | None = "3",
    sessions: int = 3,
) -> ChatSamples:
    with TokenizerPool(tok, loader=loader) as pool:  # type: ignore[arg-type]
        return build_fitted_chat_samples(
            pool=pool,
            user_text_pool=user_pool,
            num_sessions=sessions,
            num_turns=num_turns,
            input_len="40",
            output_len="10",
            delay_between_turns_dist=None,
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            min_input_len=4,
            tools=_tools() if rounds is not None else None,
            agentic_rounds_per_turn=rounds,
            tool_text_pool=tool_pool,
            log_prefix="test",
            seeds=Seeds(0),
        )


def test_agent_rounds_draw_from_the_tool_pool() -> None:
    """Rounds take their bodies from the tool pool, human turns from theirs.

    The tool entries are all under ``min_input_len``: a real result can be one
    or two tokens, so the pool filter that guards the human pool must not run
    here. If it did, these would be dropped and the human pool silently reused.
    """
    tok = _RoundTripTokenizer(model_max_length=100_000)
    samples = _build(
        tok,
        _round_trip_loader,
        user_pool=[f"HUMAN-{i} " * 20 for i in range(8)],
        tool_pool=["ok", "0", "ab", "xy"],
    )
    assert samples.chat_sessions
    for session in samples.chat_sessions:
        users = [m for m in session.messages if m.source == "user"]
        assert len(users) == 8, "2 human turns, each followed by 3 rounds"
        assert sum("HUMAN-" in m.content for m in users) == 2
        assert [m.is_agentic for m in users].count(True) == 6
        # Round-trip tokenizer scales by repeating, so the seed text survives.
        rounds = [m.content for m in users if m.is_agentic]
        assert all("HUMAN-" not in body for body in rounds)
        assert all(
            any(seed in body for seed in ("ok", "0", "ab", "xy"))
            for body in rounds
        )


def test_tool_cycle_is_independent_of_the_human_cycle() -> None:
    """A shared cycle would perturb the tool pool as the human pool wraps."""
    tok = _RoundTripTokenizer(model_max_length=100_000)
    samples = _build(
        tok,
        _round_trip_loader,
        user_pool=[f"HUMAN-{i} " * 20 for i in range(2)],  # wraps at once
        tool_pool=[f"TOOL-{i} " * 20 for i in range(500)],  # never wraps
        sessions=6,
    )
    drawn = [
        m.content.split("TOOL-")[1].split()[0]
        for s in samples.chat_sessions
        for m in s.messages
        if m.source == "user" and "TOOL-" in m.content
    ]
    # 6 sessions x 2 turns x 3 rounds against a 500-entry pool, so the tool
    # cycle never wraps and every round takes a fresh entry -- which a cycle
    # shared with the fast-wrapping human pool could not do.
    assert len(drawn) == 36
    assert len(set(drawn)) == len(drawn)


def test_full_flag_path_builds_the_documented_shape() -> None:
    """S U A (U* A* ...) U A (U* A* ...), driven the way the CLI drives it."""
    args = ServingBenchmarkConfig(
        model="m",
        dataset_name="instruct-coder",
        fit_distributions=True,
        num_chat_sessions=2,
        agentic_tool_profiles={
            "tools": [{"input-len": "40", "output-len": "10", "delay": "250"}]
        },
        agentic_rounds_per_turn="3",
    )
    tools = _resolve_agentic_tool_profiles(args)
    assert tools is not None

    tok = _RoundTripTokenizer(model_max_length=100_000)
    with TokenizerPool(tok, loader=_round_trip_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=[f"HUMAN-{i} " * 20 for i in range(8)],
            num_sessions=2,
            num_turns="2",
            input_len="40",
            output_len="10",
            delay_between_turns_dist="30000",
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            min_input_len=4,
            tools=tools,
            agentic_rounds_per_turn=args.agentic_rounds_per_turn,
            tool_text_pool=[f"TOOL-{i} " * 20 for i in range(60)],
            log_prefix="test",
            seeds=Seeds(0),
        )

    for session in samples.chat_sessions:
        kinds = [
            "U*" if m.is_agentic else "U"
            for m in session.messages
            if m.source == "user"
        ]
        assert kinds == ["U", "U*", "U*", "U*", "U", "U*", "U*", "U*"]
        # Only the reply that closes a block waits on the human.
        delays = [
            m.delay_until_next_message
            for m in session.messages
            if m.source == "assistant"
        ]
        # Each reply carries the delay before whatever follows it: tool
        # latency inside a block, human think-time before the next
        # question. The session's last reply has nothing to follow it.
        assert delays == [
            250.0,
            250.0,
            250.0,
            30000.0,
            250.0,
            250.0,
            250.0,
            None,
        ]


def _round_input_lens(samples: ChatSamples) -> list[int]:
    return [
        m.num_tokens
        for s in samples.chat_sessions
        for m in s.messages
        if m.source == "user" and m.is_agentic
    ]


def _weighted_tools() -> list[ToolConfig]:
    """Two tools whose input lengths tell them apart, 3:1 by weight."""
    return [
        ToolConfig.model_validate(
            {"weight": 3, "input-len": "40", "output-len": "10"}
        ),
        ToolConfig.model_validate(
            {"weight": 1, "input-len": "400", "output-len": "10"}
        ),
    ]


def test_block_output_lengths_rotate_onto_the_calls() -> None:
    """The block's decodes are tool calls; its answer to the human is last.

    An assistant message inside the loop is the call to the *next* tool, so it
    takes that tool's ``output-len``. Only the block's final assistant is the
    prose answer, which is what ``--random-output-len`` describes.
    """
    tools = [
        ToolConfig.model_validate(
            {"input-len": "40", "output-len": "11", "delay": "200"}
        )
    ]
    tok = _RoundTripTokenizer(model_max_length=1_000_000)
    with TokenizerPool(tok, loader=_round_trip_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=[f"HUMAN-{i} " * 30 for i in range(12)],
            num_sessions=1,
            num_turns="1",
            input_len="50",
            output_len="333",
            delay_between_turns_dist="4000",
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            min_input_len=4,
            tools=tools,
            agentic_rounds_per_turn="2",
            tool_text_pool=[f"TOOL-{i} " * 25 for i in range(12)],
            log_prefix="test",
            seeds=Seeds(0),
        )
    decodes = [
        m.num_tokens
        for m in samples.chat_sessions[0].messages
        if m.source == "assistant"
    ]
    assert decodes == [11, 11, 333], (
        "each in-loop decode is a tool call sized by its tool; the human's"
        " output-len belongs to the final answer"
    )


def test_a_block_without_rounds_keeps_its_own_output_len() -> None:
    """The rotation is the identity with no rounds, so S U A U A is intact."""
    tok = _RoundTripTokenizer(model_max_length=1_000_000)
    with TokenizerPool(tok, loader=_round_trip_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=[f"HUMAN-{i} " * 30 for i in range(12)],
            num_sessions=1,
            num_turns="3",
            input_len="50",
            output_len="333",
            delay_between_turns_dist="4000",
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            min_input_len=4,
            log_prefix="test",
            seeds=Seeds(0),
        )
    decodes = [
        m.num_tokens
        for m in samples.chat_sessions[0].messages
        if m.source == "assistant"
    ]
    assert decodes == [333, 333, 333]


@pytest.mark.parametrize(
    ("tools", "rounds"),
    [(None, "3"), (_tools(), None)],
    ids=["rounds-without-tools", "tools-without-rounds"],
)
def test_agentic_arguments_are_required_together(
    tools: list[ToolConfig] | None, rounds: str | None
) -> None:
    """Half a pair used to parse and then build a plain multiturn workload."""
    tok = _RoundTripTokenizer(model_max_length=100_000)
    with TokenizerPool(tok, loader=_round_trip_loader) as pool:
        with pytest.raises(ValueError, match="must be given together"):
            build_fitted_chat_samples(
                pool=pool,
                user_text_pool=["BODY " * 20],
                num_sessions=1,
                num_turns="1",
                input_len="40",
                output_len="10",
                delay_between_turns_dist=None,
                sys_prompt_ratio=0.0,
                max_num_unique_sys_prompt=1,
                tools=tools,
                agentic_rounds_per_turn=rounds,
                seeds=Seeds(0),
            )


def test_round_tool_mix_follows_the_weights() -> None:
    tok = _RoundTripTokenizer(model_max_length=1_000_000)
    with TokenizerPool(tok, loader=_round_trip_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=[f"BODY-{i} " * 40 for i in range(50)],
            num_sessions=40,
            num_turns="2",
            input_len="40",
            output_len="10",
            delay_between_turns_dist=None,
            sys_prompt_ratio=0.0,
            max_num_unique_sys_prompt=1,
            min_input_len=4,
            tools=_weighted_tools(),
            agentic_rounds_per_turn="25",
            log_prefix="test",
            seeds=Seeds(0),
        )

    lens = _round_input_lens(samples)
    assert len(lens) == 40 * 2 * 25
    light = sum(1 for n in lens if n < 100)
    # 3:1 over 2000 draws; binomial sd is ~20, so this is generous.
    assert 0.70 < light / len(lens) < 0.80


@pytest.mark.parametrize("max_output_len", [None, 64])
def test_fitted_output_ceiling_precedes_context_budget(
    max_output_len: int | None,
) -> None:
    tok = FakeTokenizer(model_max_length=1000)
    with TokenizerPool(tok, loader=fake_loader) as pool:
        samples = build_fitted_chat_samples(
            pool=pool,
            user_text_pool=["body " * 40],
            num_sessions=1,
            num_turns="3",
            input_len="50",
            output_len="2000",
            delay_between_turns_dist=None,
            sys_prompt_ratio=0,
            max_num_unique_sys_prompt=1,
            max_output_len=max_output_len,
            seeds=Seeds(0),
        )
    if max_output_len is None:
        assert not samples.chat_sessions
    else:
        assert len(samples.chat_sessions) == 1
        outputs = [
            message.num_tokens
            for message in samples.chat_sessions[0].messages
            if message.source == "assistant"
        ]
        assert outputs == [64, 64, 64]


def _agentic_code_dataset(tmp_path: Path, num_turns: int) -> str:
    """Writes a one-session agentic_code file with ``num_turns`` valid turns."""
    turns = [
        {
            "messages": [{"role": "user", "content": f"turn {turn_index}"}],
            "input_tokens": 10,
            "output_tokens": 5,
        }
        for turn_index in range(num_turns)
    ]
    dataset_file = tmp_path / "agentic_code.json"
    dataset_file.write_text(json.dumps({"sessions": [{"turns": turns}]}))
    return str(dataset_file)


def test_agentic_code_pinned_output_lengths_cover_only_sampled_requests(
    tmp_path: Path,
) -> None:
    """Pinned output lengths need one entry per sampled request.

    ``--output-lengths N`` builds a list exactly ``num_requests`` long, which
    is shorter than the dataset's valid turns whenever a run samples a subset.
    """
    pinned_output_lengths = [100, 200]
    data_path = _agentic_code_dataset(
        tmp_path, num_turns=len(pinned_output_lengths) + 1
    )

    samples = agentic_code.sample_requests(
        data_path,
        num_requests=len(pinned_output_lengths),
        output_lengths=pinned_output_lengths,
        shuffle=False,
        seeds=Seeds(0),
    )

    assert [
        request.output_len for request in samples.requests
    ] == pinned_output_lengths
    assert all(request.ignore_eos for request in samples.requests)


def test_agentic_code_rejects_too_few_pinned_output_lengths(
    tmp_path: Path,
) -> None:
    data_path = _agentic_code_dataset(tmp_path, num_turns=3)

    with pytest.raises(ValueError, match="2 requests will be sampled"):
        agentic_code.sample_requests(
            data_path,
            num_requests=2,
            output_lengths=[100],
            shuffle=False,
            seeds=Seeds(0),
        )
