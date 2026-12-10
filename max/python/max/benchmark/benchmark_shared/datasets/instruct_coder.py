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

"""InstructCoder dataset: loading the pairs and sampling requests."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

from max.benchmark.benchmark_shared.seeds import Seeds
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ._tokenizer_pool import TokenizerPool
from .agentic_tools import ToolConfig
from .distribution import DistributionParameter
from .huggingface import HuggingFaceBenchmarkDataset
from .multiturn_distribution_fit import (
    build_fitted_chat_samples,
    resolve_constant_delay_ms,
)
from .sampling import SampleInputs
from .source import INSTRUCT_CODER
from .types import (
    ChatSamples,
    ChatSession,
    RequestSamples,
    SampledRequest,
    Samples,
    SessionMessage,
    estimate_num_tokens,
)

logger = logging.getLogger(__name__)


def fetch_instruct_coder_dataset_path(dataset_path: str | None = None) -> str:
    """Return a local path to the InstructCoder ``train.json`` file.

    Downloads the dataset from HuggingFace Hub (``likaixin/InstructCoder``)
    when ``dataset_path`` is not already provided.

    Args:
        dataset_path: Existing local path to reuse, if any.

    Returns:
        Local filesystem path to the dataset's ``train.json``.
    """
    if dataset_path is not None:
        return dataset_path
    return INSTRUCT_CODER.fetch_file()


def load_instruct_coder_pairs(
    dataset_path: str | None = None,
) -> list[tuple[str, str]]:
    """Load (prompt, completion) pairs from the InstructCoder dataset.

    Fetches the dataset via :func:`fetch_instruct_coder_dataset_path` and
    parses each entry into a prompt (the instruction, plus any input code)
    and a completion (the expected edited code). Reused by
    :class:`InstructCoderBenchmarkDataset` and by other benchmark tools that
    only need the raw text pairs (such as the engine benchmark's
    ``InstructCoderTokenSource``).

    Args:
        dataset_path: Existing local path to reuse, if any. Downloaded from
            HuggingFace Hub otherwise.

    Returns:
        List of (prompt, completion) text pairs.
    """
    resolved_path = fetch_instruct_coder_dataset_path(dataset_path)

    with open(resolved_path, encoding="utf-8") as f:
        dataset = json.load(f)

    pairs: list[tuple[str, str]] = []
    for entry in dataset:
        instruction = entry.get("instruction", "").strip()
        code_input = entry.get("input", "").strip()
        output = entry.get("output", "").strip()
        if not instruction or not output:
            continue
        if code_input:
            prompt = f"{instruction}\n\n{code_input}"
        else:
            prompt = instruction
        pairs.append((prompt, output))
    return pairs


class InstructCoderBenchmarkDataset(HuggingFaceBenchmarkDataset):
    """Benchmark dataset backed by the likaixin/InstructCoder HuggingFace dataset.

    The dataset contains instruction-input-output triplets for 20 distinct
    code-editing scenarios. Each entry has:

    - ``instruction``: a natural-language description of the editing task.
    - ``input``: the source code to be edited.
    - ``output``: the expected edited code.

    The prompt sent to the model concatenates the instruction and input code,
    while the output field determines the expected output length.

    Both single-turn (``sample_requests``) and multi-turn
    (``gen_multiturn_sessions``) benchmarking modes are supported.
    In multi-turn mode, consecutive code-editing tasks are grouped into
    chat sessions that simulate an iterative coding assistant conversation.

    With ``fit_length_distributions=True`` (CLI: ``--fit-distributions`` with
    ``--num-chat-sessions``), turns per session, per-turn input and output token
    targets, and inter-turn delays follow the same distribution parameters as the
    synthetic ``random`` multiturn workload. Prompts are expanded or truncated by
    repeating token sequences derived from each InstructCoder example (and
    optional synthetic system prefixes).
    """

    def _load_pairs(self) -> list[tuple[str, str]]:
        """Load and return (prompt, completion) pairs from the dataset file."""
        assert self.dataset_path is not None, (
            "dataset_path must be set before loading"
        )
        return load_instruct_coder_pairs(self.dataset_path)

    def sample_requests(
        self,
        num_requests: int,
        tokenizer: PreTrainedTokenizerBase,
        output_lengths: Sequence[int] | None = None,
        shuffle: bool = True,
        *,
        seeds: Seeds,
        **kwargs,
    ) -> RequestSamples:
        """Sample single-turn requests from the InstructCoder dataset.

        Args:
            num_requests: Number of requests to sample.
            tokenizer: Tokenizer for computing token lengths.
            output_lengths: Optional per-request output lengths. When
                ``None``, the actual tokenized length of the ``output`` field
                is used.
            shuffle: Whether to shuffle the dataset before sampling.
            seeds: Seeds of the benchmark's random draws.
            **kwargs: Accepted for interface compatibility; unused.
        """
        pairs = self._load_pairs()

        if shuffle:
            if output_lengths is not None:
                raise NotImplementedError(
                    "TODO: Add support for shuffling + pinned output lengths"
                )
            pairs = seeds.row_order().shuffled(pairs)

        filtered_dataset: list[SampledRequest] = []
        for i in range(len(pairs)):
            if len(filtered_dataset) == num_requests:
                break

            prompt, completion = pairs[i]
            prompt_token_ids = tokenizer.encode(prompt)
            completion_token_ids = tokenizer.encode(completion)
            prompt_len = len(prompt_token_ids)
            output_len = (
                len(completion_token_ids)
                if output_lengths is None
                else output_lengths[len(filtered_dataset)]
            )
            assert output_len is not None, "Unexpected null output length"

            # Filter degenerate samples to keep the benchmark workload realistic
            if prompt_len < 4:
                continue
            if output_lengths is None and output_len < 4:
                continue

            filtered_dataset.append(
                SampledRequest(
                    prompt_formatted=prompt,
                    prompt_len=prompt_len,
                    output_len=output_len,
                    encoded_images=[],
                    ignore_eos=(output_len is not None),
                )
            )

        return RequestSamples(requests=filtered_dataset)

    def gen_multiturn_sessions(
        self,
        num_sessions: int,
        tokenizer: PreTrainedTokenizerBase,
        turns_per_session: int = 5,
        delay_between_chat_turns: float | None = None,
        shuffle: bool = True,
        *,
        seeds: Seeds,
        pool: TokenizerPool | None = None,
        fit_length_distributions: bool = False,
        num_turns: DistributionParameter | None = None,
        input_len: DistributionParameter | None = None,
        output_len: DistributionParameter | None = None,
        delay_between_turns_dist: DistributionParameter | None = None,
        sys_prompt_ratio: float = 0.0,
        max_num_unique_sys_prompt: int = 1,
        min_input_len: int = 4,
        tools: Sequence[ToolConfig] | None = None,
        agentic_rounds_per_turn: DistributionParameter | None = None,
        min_output_len: int = 1,
        max_output_len: int | None = None,
    ) -> ChatSamples:
        """Generate multi-turn chat sessions from InstructCoder entries.

        Consecutive code-editing tasks are grouped into chat sessions.
        Each turn sends the instruction (+input) as the user message and
        uses the reference output length for the expected assistant reply,
        unless ``fit_length_distributions`` is enabled (then lengths and delays
        are sampled from distributions).

        Args:
            num_sessions: Number of chat sessions to produce.
            tokenizer: Tokenizer for computing token lengths.
            turns_per_session: User/assistant round-trips per session when
                ``fit_length_distributions`` is False.
            delay_between_chat_turns: Delay in ms after each assistant message
                when ``fit_length_distributions`` is False (constant per turn).
            shuffle: Whether to shuffle entries before grouping.
            seeds: Seeds of the benchmark's random draws.
            pool: Tokenizer pool the fitted session encoding runs under.
                Required when ``fit_length_distributions`` is True.
            fit_length_distributions: If True, use ``num_turns``, ``input_len``,
                ``output_len``, and ``delay_between_turns_dist`` like the random
                multiturn dataset (including ``';'``-separated first vs remaining
                turn specs).
            num_turns: Distribution for turns per session when fitting.
            input_len: Distribution for user-side token targets per turn.
            output_len: Distribution for assistant ``max_tokens`` per turn.
            delay_between_turns_dist: Optional per-turn delay distribution (ms).
            sys_prompt_ratio: When fitting, fraction of each user message's
                token budget used for a synthetic system prefix.
            max_num_unique_sys_prompt: Number of system-prefix variants to cycle.
            min_input_len: Floor for sampled input lengths.
            tools: Tool definitions the fitted sessions' tool calls may use.
            agentic_rounds_per_turn: Agent-loop rounds per turn when fitting.
            min_output_len: Floor for sampled output lengths.
            max_output_len: Optional ceiling that fitted output lengths are
                clamped to.

        Returns:
            ChatSamples containing the generated sessions.
        """
        pairs = self._load_pairs()

        if shuffle:
            pairs = seeds.row_order().shuffled(pairs)

        if fit_length_distributions:
            if (
                pool is None
                or num_turns is None
                or input_len is None
                or output_len is None
            ):
                raise ValueError(
                    "pool, num_turns, input_len and output_len are required for"
                    " InstructCoder fit-distributions multiturn; got"
                    f" pool={pool!r},"
                    f" num_turns={num_turns!r},"
                    f" input_len={input_len!r},"
                    f" output_len={output_len!r}."
                )
            return self._gen_multiturn_sessions_from_distributions(
                num_sessions=num_sessions,
                pool=pool,
                pairs=pairs,
                num_turns=num_turns,
                input_len=input_len,
                output_len=output_len,
                delay_between_turns_dist=delay_between_turns_dist,
                sys_prompt_ratio=sys_prompt_ratio,
                max_num_unique_sys_prompt=max_num_unique_sys_prompt,
                min_input_len=min_input_len,
                min_output_len=min_output_len,
                max_output_len=max_output_len,
                tools=tools,
                agentic_rounds_per_turn=agentic_rounds_per_turn,
                seeds=seeds,
            )

        # Pre-tokenize to get lengths and filter unusable entries.
        tokenized: list[tuple[str, int, int]] = []
        for prompt, completion in pairs:
            prompt_len = estimate_num_tokens(tokenizer, prompt)
            output_len = estimate_num_tokens(tokenizer, completion)
            if prompt_len < 4 or output_len < 4:
                continue
            tokenized.append((prompt, prompt_len, output_len))

        sessions: list[ChatSession] = []
        idx = 0
        for session_id in range(num_sessions):
            if idx >= len(tokenized):
                break

            messages: list[SessionMessage] = []
            for _ in range(turns_per_session):
                if idx >= len(tokenized):
                    break

                prompt, prompt_len, output_len = tokenized[idx]
                idx += 1

                messages.append(
                    SessionMessage(
                        source="user",
                        content=prompt,
                        num_tokens=prompt_len,
                    )
                )
                messages.append(
                    SessionMessage(
                        source="assistant",
                        content="",
                        num_tokens=output_len,
                        delay_until_next_message=delay_between_chat_turns,
                    )
                )

            if len(messages) >= 2:
                sessions.append(ChatSession(session_id, messages))

        if len(sessions) < num_sessions:
            logger.warning(
                "instruct-coder: only %d sessions could be formed from "
                "available data, requested %d.",
                len(sessions),
                num_sessions,
            )

        return ChatSamples(chat_sessions=sessions)

    def _gen_multiturn_sessions_from_distributions(
        self,
        num_sessions: int,
        pool: TokenizerPool,
        pairs: list[tuple[str, str]],
        num_turns: DistributionParameter,
        input_len: DistributionParameter,
        output_len: DistributionParameter,
        delay_between_turns_dist: DistributionParameter | None,
        sys_prompt_ratio: float,
        max_num_unique_sys_prompt: int,
        min_input_len: int,
        min_output_len: int,
        max_output_len: int | None,
        tools: Sequence[ToolConfig] | None,
        agentic_rounds_per_turn: DistributionParameter | None,
        seeds: Seeds,
    ) -> ChatSamples:
        """Build multiturn sessions with sampled lengths (see ``gen_multiturn_sessions``)."""
        return build_fitted_chat_samples(
            pool=pool,
            user_text_pool=[p for p, _ in pairs],
            num_sessions=num_sessions,
            num_turns=num_turns,
            input_len=input_len,
            output_len=output_len,
            delay_between_turns_dist=delay_between_turns_dist,
            sys_prompt_ratio=sys_prompt_ratio,
            max_num_unique_sys_prompt=max_num_unique_sys_prompt,
            min_input_len=min_input_len,
            min_output_len=min_output_len,
            max_output_len=max_output_len,
            tools=tools,
            agentic_rounds_per_turn=agentic_rounds_per_turn,
            log_prefix="instruct-coder",
            seeds=seeds,
        )


def sample(inputs: SampleInputs) -> Samples:
    """Samples InstructCoder requests, or multiturn sessions."""
    dataset = inputs.dataset
    assert isinstance(dataset, InstructCoderBenchmarkDataset)
    config = inputs.config
    if not config.num_chat_sessions:
        return dataset.sample_requests(
            seeds=inputs.seeds,
            num_requests=inputs.num_prompts,
            tokenizer=inputs.text_tokenizer,
            output_lengths=inputs.output_lengths,
            shuffle=inputs.shuffle_unless_pinned,
        )
    if not config.fit_distributions:
        return dataset.gen_multiturn_sessions(
            seeds=inputs.seeds,
            num_sessions=inputs.num_chat_sessions,
            tokenizer=inputs.text_tokenizer,
            shuffle=inputs.shuffle_unless_recorded,
            delay_between_chat_turns=resolve_constant_delay_ms(
                config.delay_between_chat_turns,
                inputs.seeds.constant_delay().stream(),
            ),
        )
    with inputs.tokenizer_pool() as pool:
        return dataset.gen_multiturn_sessions(
            seeds=inputs.seeds,
            num_sessions=inputs.num_chat_sessions,
            tokenizer=inputs.text_tokenizer,
            pool=pool,
            shuffle=inputs.shuffle_unless_recorded,
            fit_length_distributions=True,
            max_output_len=config.max_output_len,
            num_turns=config.random_num_turns,
            input_len=config.random_input_len,
            output_len=config.random_output_len,
            delay_between_turns_dist=config.delay_between_chat_turns,
            sys_prompt_ratio=config.random_sys_prompt_ratio,
            max_num_unique_sys_prompt=config.random_max_num_unique_sys_prompt,
            tools=inputs.tools,
            agentic_rounds_per_turn=config.agentic_rounds_per_turn,
        )
