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

"""Random and synthetic datasets, including the ShareGPT prompt sampler.

Random dataset that draws prompts and lengths from pools.

Conversation ``i`` draws its turn count, lengths, delays, system-prompt
variant, user tokens and images from ``seeds.conversation(i)`` alone, so it
is the same whatever number of conversations a run samples.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from max.benchmark.benchmark_shared.seeds import Seeds, Stream
from numpy.typing import NDArray
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ._tokenizer_pool import TokenizerPool, _encode_ids, worker_tokenizer
from .distribution import BaseDistribution, DistributionParameter
from .image_augmentation import (
    estimate_image_token_len,
    generate_random_image,
)
from .sampling import SampleInputs
from .types import (
    ChatSamples,
    ChatSession,
    OpenAIImage,
    RequestSamples,
    SampledRequest,
    Samples,
    SharedContext,
    build_chat_message,
    encode_image,
)

logger = logging.getLogger(__name__)

# Maximum ratio of model's max context length to use for random sequences.
# Set to 95% to leave buffer room for other overheads, like re-tokenization and special tokens.
MAX_CONTEXT_USAGE_RATIO = 0.95

# Follow-up turns of synthetic sessions pick their text from this many
# ShareGPT prompts. A fixed size keeps a turn's text the same whatever the
# session count is. A follow-up text can repeat across sessions without
# sharing a prefix, because each session's first turn is unique.
_FOLLOW_UP_PROMPT_POOL_SIZE = 1024

# A random-token system prompt is as long as the median of this many draws
# from the input-length distribution, so its length depends on the config
# alone.
_SYS_PROMPT_LEN_DRAWS = 101

# Random-token prompts skip each token ID whose text re-encodes to more than
# this many tokens, such as Gemma's `<unusedN>` placeholders at six or seven
# each. A prompt drawn from such IDs would go out at several times its
# requested length. Partial UTF-8 byte tokens re-encode to two or three and
# stay, so tokenizers without such IDs keep their prompts unchanged.
_MAX_TOKENS_PER_ID = 4

# The vocabulary scan for those IDs runs in spans of this many IDs per task.
_VOCAB_SCAN_SPAN = 4096

# Decoding random token IDs and encoding the text again usually adds a few
# percent, and up to a few tokens on a short prompt. A prompt that grows past
# this bound regardless is cut back to its ID count, so it does not go out at
# several times its requested length.
_ROUND_TRIP_GROWTH = 0.1
_ROUND_TRIP_SLACK_TOKENS = 16


def _describe_context_budget(
    max_context_length: int, model_max_length: int
) -> str:
    """Describes the usable context for log and error messages."""
    return (
        f"{max_context_length} tokens ({MAX_CONTEXT_USAGE_RATIO} x model max"
        f" length {model_max_length})"
    )


@dataclass
class _SysPromptDraft:
    """A request's system-prompt slice prior to decode/encode resolution.

    `ids` is populated during the construction loop; `text` is filled by
    the post-loop batched `pool.decode_texts` call, and `encoded_len` by
    the subsequent batched `pool.encode_lens` call.
    """

    idx: int
    ids: list[int]
    text: str = ""
    encoded_len: int = 0


@dataclass
class _PendingRequest:
    """Per-request scratch built during the construction loop.

    `prompt_ids`, `output_len`, `capped` and `images` are populated in the
    loop. `prompt` is filled by the post-loop batched `pool.decode_texts`
    call, and `prompt_encoded_len` by the subsequent batched
    `pool.encode_lens`.
    """

    prompt_ids: list[int]
    output_len: int
    # Whether the prompt was shortened to fit the context.
    capped: bool
    images: list[OpenAIImage] = field(default_factory=list)
    prompt: str = ""
    prompt_encoded_len: int = 0
    sys_prompt: _SysPromptDraft | None = None


@dataclass(frozen=True)
class _TurnDraw:
    """The values one turn draws from its conversation's stream."""

    input_len: int
    output_len: int
    delay_ms: float | None
    sys_prompt_idx: int
    # Where a random-token prompt starts in the vocabulary; None for
    # synthetic prompts.
    token_offset: int | None
    # The pool prompt a synthetic follow-up turn repeats; None otherwise.
    follow_up_prompt: int | None


@dataclass(frozen=True)
class _RandomVocab:
    """The token IDs random-token prompts use."""

    # The tokenizer's vocabulary size.
    size: int
    # The IDs prompts use, in increasing order.
    ids: NDArray[np.int64]

    def _contains(self, token_ids: NDArray[np.int64]) -> NDArray[np.bool_]:
        positions = np.searchsorted(self.ids, token_ids)
        return self.ids[np.minimum(positions, len(self.ids) - 1)] == token_ids

    def draw(self, rng: Stream, count: int) -> list[int]:
        """Draws ``count`` IDs uniformly from ``ids``.

        Draws come from ``[0, size)`` and redraw an ID outside ``ids``, so
        they match plain draws from the whole vocabulary until one hits a
        skipped ID. The redraws take more values from ``rng``, so only a
        stream nothing else reads from afterwards may use this.
        """
        drawn = np.empty(0, dtype=np.int64)
        while len(drawn) < count:
            batch = rng.randint(0, self.size, size=count - len(drawn))
            drawn = np.concatenate([drawn, batch[self._contains(batch)]])
        return drawn.tolist()

    def window(self, offset: int, length: int) -> list[int]:
        """Returns ``length`` consecutive entries of ``ids``, wrapping around.

        A kept ``offset`` starts the window at itself, so where ``ids`` has
        no gaps it is the run of IDs from ``offset`` up. A skipped one starts
        it at entry ``offset % len(ids)``, so the offsets in one long run of
        skipped IDs still start different windows.
        """
        start = int(np.searchsorted(self.ids, offset))
        if start == len(self.ids) or self.ids[start] != offset:
            start = offset % len(self.ids)
        return self.ids[(start + np.arange(length)) % len(self.ids)].tolist()


def _inflating_ids(span: tuple[int, int]) -> list[int]:
    """Returns the IDs in ``span`` whose text re-encodes to many tokens.

    Runs in a tokenizer-pool worker. Special IDs are left out, because
    prompts replace them instead.
    """
    tokenizer = worker_tokenizer()
    special_ids = set(tokenizer.all_special_ids)
    return [
        token_id
        for token_id in range(*span)
        if token_id not in special_ids
        and len(
            tokenizer.encode(
                tokenizer.decode([token_id], skip_special_tokens=False),
                add_special_tokens=False,
            )
        )
        > _MAX_TOKENS_PER_ID
    ]


def _random_vocab(pool: TokenizerPool) -> _RandomVocab:
    """Scans the pool's vocabulary for the IDs random-token prompts use."""
    vocab_size = pool.tokenizer.vocab_size
    spans = [
        (start, min(start + _VOCAB_SCAN_SPAN, vocab_size))
        for start in range(0, vocab_size, _VOCAB_SCAN_SPAN)
    ]
    inflating = [
        token_id
        for span_ids in pool.map(
            _inflating_ids, spans, desc="random: scanning vocabulary"
        )
        for token_id in span_ids
    ]
    ids = np.setdiff1d(np.arange(vocab_size, dtype=np.int64), inflating)
    if not len(ids):
        raise ValueError(
            f"Every token ID re-encodes to more than {_MAX_TOKENS_PER_ID}"
            " tokens, so the random dataset has none to draw prompts from."
        )
    if inflating:
        logger.info(
            f"Random prompts skip {len(inflating)} of {vocab_size} token IDs"
            f" whose text re-encodes to more than {_MAX_TOKENS_PER_ID} tokens."
        )
    return _RandomVocab(size=vocab_size, ids=ids)


def _draw_turn(
    rng: Stream,
    *,
    input_dist: BaseDistribution,
    output_dist: BaseDistribution,
    delay_dist: BaseDistribution | None,
    min_input_len: int,
    min_output_len: int,
    max_num_unique_sys_prompt: int,
    vocab: _RandomVocab | None,
    follow_up_pool_size: int | None,
) -> _TurnDraw:
    """Draws one turn's values, always in the same order.

    Args:
        rng: The conversation's stream.
        input_dist: The turn's input-length distribution.
        output_dist: The turn's output-length distribution.
        delay_dist: The delay after the turn, if any.
        min_input_len: Floor for the input length.
        min_output_len: Floor for the output length.
        max_num_unique_sys_prompt: How many system prompts to pick from.
        vocab: Draws a token offset below its size for a random-token
            prompt; ``None`` for a synthetic prompt.
        follow_up_pool_size: Draws a follow-up prompt below it for a
            synthetic follow-up turn; ``None`` otherwise.
    """
    input_len = max(round(input_dist.sample_value(rng)), min_input_len)
    output_len = max(round(output_dist.sample_value(rng)), min_output_len)
    delay_ms = (
        max(delay_dist.sample_value(rng), 0) if delay_dist is not None else None
    )
    return _TurnDraw(
        input_len=input_len,
        output_len=output_len,
        delay_ms=delay_ms,
        sys_prompt_idx=int(rng.randint(0, max(max_num_unique_sys_prompt, 1))),
        token_offset=(
            int(rng.randint(0, vocab.size)) if vocab is not None else None
        ),
        follow_up_prompt=(
            int(rng.randint(0, follow_up_pool_size))
            if follow_up_pool_size is not None
            else None
        ),
    )


def _check_output_fits(
    draws: Sequence[_TurnDraw],
    *,
    output_len: DistributionParameter,
    min_input_len: int,
    max_context_length: int,
    context_budget: str,
    image_count: int = 0,
    per_image_token_len: int = 0,
) -> None:
    """Rejects an output length that leaves no room for a prompt."""
    longest_output_len = max((d.output_len for d in draws), default=0)
    image_token_len = image_count * per_image_token_len
    if (
        longest_output_len + image_token_len + min_input_len
        > max_context_length
    ):
        images_clause = ""
        images_term = ""
        remedy = "Lower the output length"
        if image_token_len:
            images_clause = (
                f" plus {image_token_len} image tokens"
                f" ({image_count} x {per_image_token_len})"
            )
            images_term = f" + {image_token_len}"
            remedy += " or the image count,"
        raise ValueError(
            f"Output length {longest_output_len} (sampled from"
            f" output_len={output_len!r}){images_clause} leaves no room"
            f" for a prompt of at least {min_input_len} tokens:"
            f" {longest_output_len}{images_term} + {min_input_len}"
            f" exceeds {context_budget}. {remedy} or use a model with a"
            " longer context."
        )


def _random_sys_prompt_pool(
    seeds: Seeds,
    *,
    input_dist: BaseDistribution,
    min_input_len: int,
    max_num_unique_sys_prompt: int,
    vocab: _RandomVocab,
) -> list[list[int]]:
    """Builds the random-token system prompts, each from its own seed."""
    sys_prompt_pool: list[list[int]] = []
    for variant in range(max_num_unique_sys_prompt):
        rng = seeds.system_prompt(variant).stream()
        base_len = max(
            1,
            int(
                np.median(
                    [
                        max(round(input_dist.sample_value(rng)), min_input_len)
                        for _ in range(_SYS_PROMPT_LEN_DRAWS)
                    ]
                )
            ),
        )
        sys_prompt_pool.append(vocab.draw(rng, base_len))
    return sys_prompt_pool


def _repeat_truncate_prompt_tokens(
    prompt_pool: list[list[int]],
    target_len: int,
    prompt_index: int,
) -> list[int]:
    """Select a prompt from the pool by index and repeat or truncate to target length.

    Args:
        prompt_pool: List of tokenized prompts (list of token IDs).
        target_len: Target number of tokens.
        prompt_index: Index into the pool to select which prompt to use.

    Returns:
        List of token IDs with exactly target_len tokens (or empty if target_len <= 0).
    """
    if target_len <= 0:
        return []

    prompt_token_ids = prompt_pool[prompt_index]
    prompt_len = len(prompt_token_ids)

    if prompt_len >= target_len:
        # Truncate to target length.
        return prompt_token_ids[:target_len]
    else:
        # Repeat tokens to reach target length.
        ratio = (target_len + prompt_len - 1) // prompt_len
        return (prompt_token_ids * ratio)[:target_len]


@dataclass
class _PromptBuilder:
    """Turns a turn's draws into prompt token IDs for one tokenizer."""

    tokenizer: PreTrainedTokenizerBase
    sys_prompt_pool: list[list[int]]
    # The ShareGPT prompts synthetic user parts repeat; None for random
    # tokens.
    user_prompt_pool: list[list[int]] | None
    max_context_length: int
    # Tokens of the images every request carries, which share the context.
    image_token_len: int = 0
    # The IDs random-token user parts walk from each draw's offset; None for
    # synthetic prompts.
    vocab: _RandomVocab | None = None
    _special_ids: set[int] = field(init=False)
    _replacement: int = field(init=False)

    def __post_init__(self) -> None:
        self._special_ids = set(self.tokenizer.all_special_ids)
        # Use common space prefix for replacement, pick the first valid one.
        # - " "      : plain space (some tokenizers use explicit space token)
        # - U+0120   : GPT-2/BPE style prefix (e.g. Llama 3, DeepSeek)
        # - U+2581   : SentencePiece style prefix (e.g. Llama 1/2, Mistral)
        self._replacement = next(
            tid
            for candidate in [" ", chr(0x0120), chr(0x2581)]
            if (tid := self.tokenizer.convert_tokens_to_ids(candidate))
            not in (None, self.tokenizer.unk_token_id)
        )

    def _replace_special(self, ids: list[int]) -> list[int]:
        return [self._replacement if i in self._special_ids else i for i in ids]

    def build(
        self,
        draw: _TurnDraw,
        *,
        pool_prompt: int | None,
        sys_prompt_ratio: float,
        images: list[OpenAIImage],
        first_turn_of: int | None = None,
    ) -> _PendingRequest:
        """Builds a request's prompt from its draws.

        Args:
            draw: The turn's draws.
            pool_prompt: The entry of ``user_prompt_pool`` a synthetic user
                part repeats or truncates. Random tokens start from the
                draw's token offset instead.
            sys_prompt_ratio: Share of the input taken by the system prompt.
            images: The request's encoded images.
            first_turn_of: The conversation this request opens, if any. Its
                number starts the user part, so two conversations part ways
                within a few tokens of the system prompt, whatever their
                draws. The marker's tokens come out of the user part, then
                out of the system prompt, so the prompt keeps its length
                unless the whole input is shorter than the marker.
        """
        input_len = draw.input_len
        capped = (
            input_len + self.image_token_len + draw.output_len
            > self.max_context_length
        )
        if capped:
            input_len = (
                self.max_context_length - self.image_token_len - draw.output_len
            )

        marker_ids = (
            self.tokenizer.encode(
                f"[{first_turn_of}] ", add_special_tokens=False
            )
            if first_turn_of is not None
            else []
        )
        # Calculate per-request system prompt length based on this request's
        # input length multiplied by sys_prompt_ratio.
        sys_prompt_len = min(
            int(np.floor(input_len * sys_prompt_ratio)),
            max(input_len - len(marker_ids), 0),
        )
        body_len = max(input_len - sys_prompt_len - len(marker_ids), 0)

        sys_prompt_ids = _repeat_truncate_prompt_tokens(
            self.sys_prompt_pool, sys_prompt_len, draw.sys_prompt_idx
        )
        if self.user_prompt_pool is not None:
            assert pool_prompt is not None
            body_ids = _repeat_truncate_prompt_tokens(
                self.user_prompt_pool, body_len, pool_prompt
            )
        else:
            assert draw.token_offset is not None
            assert self.vocab is not None
            body_ids = self.vocab.window(draw.token_offset, body_len)
        user_prompt_ids = marker_ids + body_ids

        sys_prompt_draft: _SysPromptDraft | None = None
        if sys_prompt_ratio > 0:
            sys_prompt_draft = _SysPromptDraft(
                idx=draw.sys_prompt_idx,
                ids=self._replace_special(sys_prompt_ids),
            )
        return _PendingRequest(
            prompt_ids=self._replace_special(sys_prompt_ids + user_prompt_ids),
            output_len=draw.output_len,
            capped=capped,
            images=images,
            sys_prompt=sys_prompt_draft,
        )


def _round_trip_limit(num_ids: int) -> int:
    """Returns the most tokens a prompt of ``num_ids`` IDs may re-encode to."""
    return num_ids + max(
        int(num_ids * _ROUND_TRIP_GROWTH), _ROUND_TRIP_SLACK_TOKENS
    )


def _cut_overgrown_prompts(
    pending: Sequence[_PendingRequest], pool: TokenizerPool, label: str
) -> None:
    """Cuts each prompt that re-encodes far past its ID count to that count.

    The cut removes the end of the prompt, where the conversation marker
    sits after a system prompt, so it is a last resort behind the skip of
    inflating IDs.
    """
    overgrown = [
        p
        for p in pending
        if p.prompt_encoded_len > _round_trip_limit(len(p.prompt_ids))
    ]
    if not overgrown:
        return
    texts = pool.truncate_texts(
        [p.prompt for p in overgrown],
        [len(p.prompt_ids) for p in overgrown],
        desc="random: cutting overgrown prompts",
    )
    lens = pool.encode_lens(texts, desc="random: measuring cut prompts")
    for p, text, plen in zip(overgrown, texts, lens, strict=True):
        p.prompt = text
        p.prompt_encoded_len = plen
    logger.warning(
        f"Cut {len(overgrown)} of {len(pending)} {label} back to their"
        " requested length: their token IDs decode to text that re-encodes"
        " to many more tokens."
    )


def _finish_requests(
    pending: Sequence[_PendingRequest],
    pool: TokenizerPool,
    image_token_len: int,
    label: str = "prompts",
) -> RequestSamples:
    """Decodes and measures the pending prompts into sampled requests.

    ``label`` names the prompts in log messages.
    """
    # Batch decode in one shared-pool fan-out, then batch the encode
    # round-trip in another, so the slow tokenizer's decode and encode
    # both run in parallel across all CPU cores. Prompts come first in
    # each batch; sys-prompt slices for requests that have one follow,
    # in pending order.
    id_lists = [p.prompt_ids for p in pending]
    id_lists.extend(
        p.sys_prompt.ids for p in pending if p.sys_prompt is not None
    )
    decoded = pool.decode_texts(id_lists, desc="random: decoding prompts")

    sys_decoded_iter = iter(decoded[len(pending) :])
    for p, prompt_text in zip(pending, decoded[: len(pending)], strict=True):
        p.prompt = prompt_text
        if p.sys_prompt is not None:
            p.sys_prompt.text = next(sys_decoded_iter)

    texts = [p.prompt for p in pending]
    texts.extend(p.sys_prompt.text for p in pending if p.sys_prompt is not None)
    lens = pool.encode_lens(texts, desc="random: measuring prompts")

    sys_lens_iter = iter(lens[len(pending) :])
    for p, plen in zip(pending, lens[: len(pending)], strict=True):
        p.prompt_encoded_len = plen
        if p.sys_prompt is not None:
            p.sys_prompt.encoded_len = next(sys_lens_iter)

    _cut_overgrown_prompts(pending, pool, label)

    # Track longest system prompt per unique idx for prefix-cache warmup.
    # Prompts with the same idx are repetitions of the same base token
    # sequence, so at the token-ID level the shortest is always a prefix of
    # the longest. Warming up with only the longest is therefore sufficient
    # to prime the cache for all shorter variants.
    # Note: this is best-effort — decode/re-tokenize round-trips can cause
    # minor token-boundary mismatches (~90-96% cache hit rate in practice).
    warmup_dict: dict[int, SharedContext] = {}
    input_requests: list[SampledRequest] = []
    for p in pending:
        input_requests.append(
            SampledRequest(
                prompt_formatted=p.prompt,
                prompt_len=p.prompt_encoded_len + image_token_len,
                output_len=p.output_len,
                encoded_images=p.images,
                ignore_eos=True,
            )
        )
        sys = p.sys_prompt
        if sys is None or sys.encoded_len <= 0:
            continue
        prev = warmup_dict.get(sys.idx)
        if prev is None or sys.encoded_len > prev.num_tokens:
            warmup_dict[sys.idx] = SharedContext(
                text=sys.text, num_tokens=sys.encoded_len
            )

    log_request_actual_length_percentiles(input_requests)

    return RequestSamples(
        requests=input_requests,
        shared_contexts=list(warmup_dict.values()),
    )


def _split_turn_distributions(
    spec: DistributionParameter, name: str
) -> tuple[BaseDistribution, BaseDistribution]:
    """Parses a first-turn and remaining-turn distribution from ``spec``."""
    first: DistributionParameter
    remaining: DistributionParameter
    if isinstance(spec, str):
        parts = spec.split(";")
        if len(parts) > 2:
            raise ValueError(
                f"The {name} length takes at most two distributions"
                " separated by ';': one for the first turn and one for the"
                f" turns after it. Got {len(parts)}."
            )
        first = parts[0].strip()
        remaining = parts[1].strip() if len(parts) == 2 else first
    else:
        first = spec
        remaining = spec
    first_dist = BaseDistribution.from_distribution_parameter(first)
    remaining_dist = BaseDistribution.from_distribution_parameter(remaining)
    assert first_dist is not None
    assert remaining_dist is not None
    return first_dist, remaining_dist


def log_request_actual_length_percentiles(
    requests: Sequence[SampledRequest],
) -> None:
    """Log percentile statistics for prompts' actual lengths."""
    prompt_lens = [req.prompt_len for req in requests]
    percentiles = [5.0, 25.0, 50.0, 75.0, 95.0]
    prompt_percentiles = np.percentile(prompt_lens, percentiles)
    logger.info(
        f"Prompt actual length percentiles {percentiles}: {prompt_percentiles.tolist()}"
    )


def gen_multiturn_random_requests(
    input_len: DistributionParameter,
    output_len: DistributionParameter,
    num_chat_sessions: int,
    num_turns: DistributionParameter,
    delay_between_chat_turns: DistributionParameter | None,
    pool: TokenizerPool,
    sys_prompt_ratio: float,
    max_num_unique_sys_prompt: int,
    min_input_len: int = 4,
    min_output_len: int = 1,
    *,
    seeds: Seeds,
    sharegpt_path: str | None = None,
) -> ChatSamples:
    """Generate multiturn random chat requests.

    Args:
        input_len: Distribution parameter for input lengths. Use ';' to
            separate first-turn and remaining-turn distributions, e.g.
            "N(10000,2000);N(1024,200)". Without ';', all turns share the
            same distribution.
        output_len: Distribution parameter for output lengths. Same ';' format
            as input_len.
        num_chat_sessions: Number of chat sessions to generate.
        num_turns: Distribution parameter for number of turns per session.
        delay_between_chat_turns: Optional Distribution parameter for delay
            between turns.
        pool: Tokenizer process pool used for parallel encode/decode work.
        sys_prompt_ratio: Ratio of system prompt to input length.
        max_num_unique_sys_prompt: Max unique system prompts.
        min_input_len: Minimum input token length.
        min_output_len: Minimum output token length.
        seeds: Seeds of the benchmark's random draws.
        sharegpt_path: The ShareGPT file synthetic prompts come from, or
            None for prompts of random token ids.
    """
    tokenizer = pool.tokenizer
    first_input_dist, remaining_input_dist = _split_turn_distributions(
        input_len, "input"
    )
    first_output_dist, remaining_output_dist = _split_turn_distributions(
        output_len, "output"
    )
    delay_dist = BaseDistribution.from_distribution_parameter(
        delay_between_chat_turns
    )
    num_turns_dist = BaseDistribution.from_distribution_parameter(num_turns)
    assert num_turns_dist is not None

    model_max_length = min(tokenizer.model_max_length, np.iinfo(np.int64).max)
    max_context_length = int(model_max_length * MAX_CONTEXT_USAGE_RATIO)
    context_budget = _describe_context_budget(
        max_context_length, model_max_length
    )
    _validate_sys_prompt_args(sys_prompt_ratio, max_num_unique_sys_prompt)

    vocab = _random_vocab(pool) if sharegpt_path is None else None
    # Every turn is drawn, even one the context budget later drops, so
    # the budget does not move any other draw.
    session_draws: list[list[_TurnDraw]] = []
    for session_id in range(num_chat_sessions):
        rng = seeds.conversation(session_id).stream()
        session_num_turns = max(round(num_turns_dist.sample_value(rng)), 1)
        session_draws.append(
            [
                _draw_turn(
                    rng,
                    input_dist=(
                        first_input_dist if t == 0 else remaining_input_dist
                    ),
                    output_dist=(
                        first_output_dist if t == 0 else remaining_output_dist
                    ),
                    delay_dist=delay_dist,
                    min_input_len=min_input_len,
                    min_output_len=min_output_len,
                    max_num_unique_sys_prompt=max_num_unique_sys_prompt,
                    vocab=vocab,
                    follow_up_pool_size=(
                        _FOLLOW_UP_PROMPT_POOL_SIZE
                        if sharegpt_path is not None and t > 0
                        else None
                    ),
                )
                for t in range(session_num_turns)
            ]
        )
    num_turns_per_session = [len(draws) for draws in session_draws]
    _check_output_fits(
        [d for draws in session_draws for d in draws],
        output_len=output_len,
        min_input_len=min_input_len,
        max_context_length=max_context_length,
        context_budget=context_budget,
    )

    sys_prompt_pool, user_prompt_pool = _prompt_pools(
        sharegpt_path,
        pool,
        seeds,
        input_dist=first_input_dist,
        min_input_len=min_input_len,
        sys_prompt_ratio=sys_prompt_ratio,
        max_num_unique_sys_prompt=max_num_unique_sys_prompt,
        num_user_prompts=max(num_chat_sessions, _FOLLOW_UP_PROMPT_POOL_SIZE),
        vocab=vocab,
    )
    builder = _PromptBuilder(
        tokenizer=tokenizer,
        sys_prompt_pool=sys_prompt_pool,
        user_prompt_pool=user_prompt_pool,
        max_context_length=max_context_length,
        vocab=vocab,
    )
    first_pending = [
        builder.build(
            draws[0],
            pool_prompt=session_id,
            sys_prompt_ratio=sys_prompt_ratio,
            images=[],
            first_turn_of=session_id,
        )
        for session_id, draws in enumerate(session_draws)
    ]
    follow_up_pending = [
        builder.build(
            draw,
            pool_prompt=draw.follow_up_prompt,
            sys_prompt_ratio=0.0,
            images=[],
        )
        for draws in session_draws
        for draw in draws[1:]
    ]
    _log_capped_requests([*first_pending, *follow_up_pending], context_budget)
    first_turn_samples = _finish_requests(
        first_pending, pool, 0, label="first-turn prompts"
    )
    first_turns = first_turn_samples.requests
    follow_up_turns = _finish_requests(
        follow_up_pending, pool, 0, label="follow-up prompts"
    ).requests

    follow_up_turn_idx_offset = 0
    kept_turns_per_truncated_session: list[int] = []
    num_dropped_turns = 0

    sessions: list[ChatSession] = []
    for session_id, first_turn in enumerate(first_turns):
        draws = session_draws[session_id]
        assert isinstance(first_turn.prompt_formatted, str)
        messages = [
            build_chat_message(
                "user",
                first_turn.prompt_formatted,
                tokenizer,
                num_tokens=first_turn.prompt_len,
            ),
            build_chat_message(
                "assistant",
                "",
                tokenizer,
                first_turn.output_len,
                delay_until_next_message=draws[0].delay_ms,
            ),
        ]
        current_context_length = sum(msg.num_tokens for msg in messages)
        for i in range(num_turns_per_session[session_id] - 1):
            follow_up_turn = follow_up_turns[follow_up_turn_idx_offset + i]
            assert isinstance(follow_up_turn.prompt_formatted, str)
            user_msg = build_chat_message(
                "user",
                follow_up_turn.prompt_formatted,
                tokenizer,
                num_tokens=follow_up_turn.prompt_len,
            )
            turn_tokens = user_msg.num_tokens + (follow_up_turn.output_len or 0)
            if current_context_length + turn_tokens > max_context_length:
                logger.debug(
                    f"Session {session_id}: kept {i + 1} of"
                    f" {num_turns_per_session[session_id]} turns; turn"
                    f" {i + 2} would bring the context to"
                    f" {current_context_length + turn_tokens} tokens,"
                    f" over {max_context_length}."
                )
                kept_turns_per_truncated_session.append(i + 1)
                num_dropped_turns += num_turns_per_session[session_id] - (i + 1)
                break
            current_context_length += turn_tokens
            messages.append(user_msg)
            messages.append(
                build_chat_message(
                    "assistant",
                    "",
                    tokenizer,
                    follow_up_turn.output_len,
                    delay_until_next_message=draws[i + 1].delay_ms,
                )
            )

        follow_up_turn_idx_offset += num_turns_per_session[session_id] - 1

        sessions.append(ChatSession(session_id, messages))

    if kept_turns_per_truncated_session:
        fewest_kept_turns = min(kept_turns_per_truncated_session)
        most_kept_turns = max(kept_turns_per_truncated_session)
        kept_turns_range = (
            f"{fewest_kept_turns}"
            if fewest_kept_turns == most_kept_turns
            else f"{fewest_kept_turns}-{most_kept_turns}"
        )
        logger.warning(
            f"Stopped {len(kept_turns_per_truncated_session)} of"
            f" {num_chat_sessions} chat sessions early so that each"
            f" fits in {context_budget}: dropped {num_dropped_turns} of"
            f" {sum(num_turns_per_session)} turns; truncated sessions"
            f" kept {kept_turns_range} turns."
        )

    return ChatSamples(
        chat_sessions=sessions,
        shared_contexts=first_turn_samples.shared_contexts,
    )


def _prompt_pools(
    sharegpt_path: str | None,
    pool: TokenizerPool,
    seeds: Seeds,
    *,
    input_dist: BaseDistribution,
    min_input_len: int,
    sys_prompt_ratio: float,
    max_num_unique_sys_prompt: int,
    num_user_prompts: int,
    vocab: _RandomVocab | None,
) -> tuple[list[list[int]], list[list[int]] | None]:
    """Builds the system and user prompt pools that requests draw from.

    Synthetic tokens load both pools from ShareGPT. Random tokens need
    only the system prompts, drawn from ``vocab``, and no user prompt
    pool: user prompts start from each draw's token offset.
    """
    if sharegpt_path is not None:
        return _load_sharegpt_prompts_limited(
            sharegpt_path,
            pool,
            seeds,
            max_num_unique_sys_prompt,
            num_user_prompts,
        )
    if sys_prompt_ratio <= 0:
        return [], None
    assert vocab is not None
    sys_prompt_pool = _random_sys_prompt_pool(
        seeds,
        input_dist=input_dist,
        min_input_len=min_input_len,
        max_num_unique_sys_prompt=max_num_unique_sys_prompt,
        vocab=vocab,
    )
    return sys_prompt_pool, None


def _load_sharegpt_prompts_limited(
    sharegpt_path: str,
    pool: TokenizerPool,
    seeds: Seeds,
    max_num_unique_sys_prompt: int,
    num_requests: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Load and tokenize a limited number of system and user prompts from ShareGPT dataset.

    The prompts are ordered by ``seeds.row_order()`` over the whole
    dataset, so the ``k``-th prompt is the same whatever number of
    prompts a run loads.

    Args:
        sharegpt_path: The ShareGPT file to load prompts from.
        pool: Pool that encodes the prompts in parallel.
        seeds: Seeds of the benchmark's random draws.
        max_num_unique_sys_prompt: Number of unique system prompts to load.
        num_requests: Number of user prompts to load.

    Returns:
        Tuple of (sys_prompt_pool, user_prompt_pool), each a list of
        tokenized prompts (list of token IDs).
    """
    with open(sharegpt_path) as f:
        dataset = json.load(f)

    # Filter out any empty conversations
    dataset = [
        data
        for data in dataset
        if len(data.get("conversations", data.get("conversation", []))) > 0
    ]

    # Only keep the first turn (user prompt) of each conversation.
    # Prepend the conversation ID, or the row for a conversation that
    # has none, to each prompt to ensure uniqueness.
    prompts = [
        data.get("id", f"row-{row}")
        + ": "
        + data.get("conversations", data.get("conversation", []))[0]["value"]
        for row, data in enumerate(dataset)
    ]

    prompts = seeds.row_order().shuffled(prompts)

    # Fan the slow `tokenizer.encode` calls out to the shared spawn
    # pool. We trim to a comfortable headroom over `required_prompts`
    # (entries shorter than 4 tokens get filtered post-encode) so we
    # don't tokenize the full ~25k ShareGPT pool on every benchmark run.
    required_prompts = max_num_unique_sys_prompt + num_requests
    candidate_pool = prompts[: max(required_prompts * 4, 64)]
    encoded = pool.map(
        _encode_ids, candidate_pool, desc="random: tokenizing prompts"
    )
    tokenized_prompts: list[list[int]] = [
        ids for ids in encoded if len(ids) >= 4
    ][:required_prompts]

    if len(tokenized_prompts) < required_prompts:
        raise ValueError(
            f"ShareGPT dataset has only {len(tokenized_prompts)} valid"
            f" prompts (after filtering) but {required_prompts} are required"
            f" (sys={max_num_unique_sys_prompt} + user={num_requests})"
        )

    logger.info(
        f"Loaded {len(tokenized_prompts)} ShareGPT prompts for"
        " synthetic tokens on"
        f" (sys={max_num_unique_sys_prompt} + user={num_requests})"
        " prompts."
    )
    sys_prompt_pool = tokenized_prompts[:max_num_unique_sys_prompt]
    user_prompt_pool = tokenized_prompts[
        max_num_unique_sys_prompt : max_num_unique_sys_prompt + num_requests
    ]
    return (sys_prompt_pool, user_prompt_pool)


def sample_requests(
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
    *,
    seeds: Seeds,
    pool: TokenizerPool | None = None,
    sharegpt_path: str | None = None,
    input_len: DistributionParameter,
    output_len: DistributionParameter,
    sys_prompt_ratio: float = 0.0,
    max_num_unique_sys_prompt: int = 1,
    min_input_len: int = 4,
    min_output_len: int = 1,
    image_size: str = "",
    image_count: int = 0,
) -> RequestSamples:
    """Sample random benchmark requests with configurable length distributions.

    Args:
        num_requests: Number of requests to generate.
        tokenizer: Tokenizer for encoding prompts. Must match
            ``pool.tokenizer``.
        seeds: Seeds of the benchmark's random draws. Request ``i``
            draws from ``seeds.conversation(i)``.
        pool: Tokenizer process pool used to parallelize encode work.
            Required by this dataset.
        sharegpt_path: The ShareGPT file synthetic prompts come from, or
            None for prompts of random token ids.
        input_len: Distribution spec for input lengths, e.g. "1024",
            "N(1024, 200)", "U(500, 1500)", "G(2, 500)".
        output_len: Distribution spec for output lengths.
        sys_prompt_ratio: Ratio of system prompt to input.
        max_num_unique_sys_prompt: Max unique system prompts.
        min_input_len: Minimum input length.
        min_output_len: Minimum output length.
        image_size: Image dimensions as "width,height", or "" for no images.
        image_count: Number of images per request.
    """
    if pool is None:
        raise ValueError("random sample_requests requires `pool`")
    assert pool.tokenizer is tokenizer, (
        "TokenizerPool must be constructed from the same tokenizer "
        "passed to sample_requests"
    )
    model_max_length = min(tokenizer.model_max_length, np.iinfo(np.int64).max)

    _validate_sys_prompt_args(sys_prompt_ratio, max_num_unique_sys_prompt)
    if image_count < 0:
        raise ValueError(f"image_count must be non-negative, got {image_count}")
    if (image_size and not image_count) or (not image_size and image_count):
        raise ValueError(
            "both image_size and image_count are required when generating"
            " an image benchmark"
        )

    input_dist = BaseDistribution.from_distribution_parameter(input_len)
    output_dist = BaseDistribution.from_distribution_parameter(output_len)
    logger.info(
        f"Random samples: input_len={input_len}, output_len={output_len}"
    )

    assert input_dist is not None
    assert output_dist is not None

    image_width, image_height = None, None
    if image_size:
        if len(image_size.split(",")) == 2:
            image_width, image_height = map(int, image_size.split(","))
        else:
            raise ValueError(
                "Expected image size to be 2 ints separated by a comma,"
                f" instead got: {image_size}"
            )
    # Every request carries the same images, so their token cost is fixed.
    per_image_token_len = (
        estimate_image_token_len(image_width, image_height)
        if image_width is not None and image_height is not None
        else 0
    )
    image_token_len = image_count * per_image_token_len

    max_context_length = int(model_max_length * MAX_CONTEXT_USAGE_RATIO)
    context_budget = _describe_context_budget(
        max_context_length, model_max_length
    )
    vocab = _random_vocab(pool) if sharegpt_path is None else None
    draws: list[_TurnDraw] = []
    images_per_request: list[list[OpenAIImage]] = []
    for i in range(num_requests):
        rng = seeds.conversation(i).stream()
        draws.append(
            _draw_turn(
                rng,
                input_dist=input_dist,
                output_dist=output_dist,
                delay_dist=None,
                min_input_len=min_input_len,
                min_output_len=min_output_len,
                max_num_unique_sys_prompt=max_num_unique_sys_prompt,
                vocab=vocab,
                follow_up_pool_size=None,
            )
        )
        # Before the images, so a config that cannot fit fails fast.
        _check_output_fits(
            draws[-1:],
            output_len=output_len,
            min_input_len=min_input_len,
            max_context_length=max_context_length,
            context_budget=context_budget,
            image_count=image_count,
            per_image_token_len=per_image_token_len,
        )
        images: list[OpenAIImage] = []
        for _ in range(image_count):
            assert image_height is not None
            assert image_width is not None
            raw_image = generate_random_image(image_height, image_width, rng)
            images.append(encode_image(raw_image))
        images_per_request.append(images)

    sys_prompt_pool, user_prompt_pool = _prompt_pools(
        sharegpt_path,
        pool,
        seeds,
        input_dist=input_dist,
        min_input_len=min_input_len,
        sys_prompt_ratio=sys_prompt_ratio,
        max_num_unique_sys_prompt=max_num_unique_sys_prompt,
        num_user_prompts=num_requests,
        vocab=vocab,
    )
    builder = _PromptBuilder(
        tokenizer=tokenizer,
        sys_prompt_pool=sys_prompt_pool,
        user_prompt_pool=user_prompt_pool,
        max_context_length=max_context_length,
        image_token_len=image_token_len,
        vocab=vocab,
    )
    pending = [
        builder.build(
            draw,
            pool_prompt=i,
            sys_prompt_ratio=sys_prompt_ratio,
            images=images,
            first_turn_of=i,
        )
        for i, (draw, images) in enumerate(
            zip(draws, images_per_request, strict=True)
        )
    ]
    _log_capped_requests(
        pending, context_budget, with_images=image_token_len > 0
    )
    return _finish_requests(pending, pool, image_token_len)


def _validate_sys_prompt_args(
    sys_prompt_ratio: float, max_num_unique_sys_prompt: int
) -> None:
    if not 0.0 <= sys_prompt_ratio <= 1.0:
        raise ValueError(
            f"sys_prompt_ratio must be in [0, 1], got {sys_prompt_ratio}"
        )
    if sys_prompt_ratio > 0 and max_num_unique_sys_prompt <= 0:
        raise ValueError(
            "max_num_unique_sys_prompt must be greater than 0 when"
            " sys_prompt_ratio is greater than 0 for the random dataset"
        )


def _log_capped_requests(
    pending: Sequence[_PendingRequest],
    context_budget: str,
    with_images: bool = False,
) -> None:
    num_capped_requests = sum(p.capped for p in pending)
    if num_capped_requests:
        fitted_parts = (
            "prompt, images and output fit"
            if with_images
            else "input + output fits"
        )
        logger.warning(
            f"Shortened the prompts of {num_capped_requests} of"
            f" {len(pending)} requests so that {fitted_parts} in"
            f" {context_budget}."
        )


def sample(inputs: SampleInputs) -> Samples:
    """Samples requests or multiturn sessions of random token ids."""
    return _sample(inputs, sharegpt_path=None)


def sample_synthetic(inputs: SampleInputs) -> Samples:
    """Samples requests or multiturn sessions built from ShareGPT prompts."""
    return _sample(inputs, sharegpt_path=inputs.data_file)


def _sample(inputs: SampleInputs, sharegpt_path: str | None) -> Samples:
    config = inputs.config
    # Workers spawn lazily on first use, so a pool the methods never touch is
    # free; leaving the block joins the ones that did start.
    with inputs.tokenizer_pool() as pool:
        if config.num_chat_sessions:
            return gen_multiturn_random_requests(
                seeds=inputs.seeds,
                input_len=config.random_input_len,
                output_len=config.random_output_len,
                num_chat_sessions=inputs.num_chat_sessions,
                num_turns=config.random_num_turns,
                delay_between_chat_turns=config.delay_between_chat_turns,
                pool=pool,
                sys_prompt_ratio=config.random_sys_prompt_ratio,
                max_num_unique_sys_prompt=config.random_max_num_unique_sys_prompt,
                sharegpt_path=sharegpt_path,
            )
        return sample_requests(
            seeds=inputs.seeds,
            num_requests=inputs.num_prompts,
            tokenizer=inputs.text_tokenizer,
            pool=pool,
            input_len=config.random_input_len,
            output_len=config.random_output_len,
            sys_prompt_ratio=config.random_sys_prompt_ratio,
            max_num_unique_sys_prompt=config.random_max_num_unique_sys_prompt,
            image_size=config.random_image_size,
            image_count=config.random_image_count,
            sharegpt_path=sharegpt_path,
        )
