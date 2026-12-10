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

"""Nemotron OpenCode dataset: its row structs and the request sampler."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import msgspec
from max.benchmark.benchmark_shared.seeds import Seeds
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ._tokenizer_pool import TokenizerPool
from .agentic_tools import ToolConfig
from .distribution import DistributionParameter
from .huggingface import HuggingFaceBenchmarkDataset
from .multiturn_distribution_fit import build_fitted_chat_samples
from .sampling import SampleInputs
from .source import NEMOTRON_OPENCODE
from .types import (
    ChatMessage,
    ChatSamples,
    ChatSession,
    RequestSamples,
    SampledRequest,
    Samples,
    SessionMessage,
    TextContentBlock,
    estimate_num_tokens,
)

logger = logging.getLogger(__name__)


NEMOTRON_OPENCODE_REPO_ID = NEMOTRON_OPENCODE.repo_id


# Each subset is a separate ``<subset>/data.jsonl`` LFS blob (3-5 GB). The
# default is the smallest one so first-time runs do not block on downloading
# the entire 30 GB corpus when only a few thousand prompts are needed.
NEMOTRON_OPENCODE_SUBSETS: tuple[str, ...] = (
    "general",
    "bash_only_tool",
    "bash_only_tool_skills",
    "question_tool",
    "agent_skills",
    "agent_skills_question_tool",
)
DEFAULT_NEMOTRON_OPENCODE_SUBSET = "agent_skills_question_tool"

# Roles that are safe to forward as-is when ``enable_tool_calls=False``.
_CHAT_ONLY_ROLES = frozenset({"system", "user", "assistant"})

# Cap on rows we will stream before giving up trying to build a sample. The
# dataset has hundreds of thousands of rows; this is just defensive headroom
# so we do not loop forever if every row is filtered out by user options.
_MAX_STREAM_ROWS_PER_REQUEST = 50

# A seeded sample keeps each streamed row with this probability, so N samples
# read about N / _KEEP_FRACTION rows. Whether row j is kept depends only on the
# seed and j, so the first N samples are the same for any larger N.
_KEEP_FRACTION = 0.25

# The fitted path's user texts. A fixed size keeps the pool, and so every
# session built from it, independent of the session count.
_FIT_POOL_SIZE = 4096


class MessageContentPart(msgspec.Struct):
    """One text part of a message's content."""

    type: str = ""
    text: str = ""


class Message(msgspec.Struct):
    """One message, either plain text or a list of content parts."""

    role: str = ""
    content: str | list[MessageContentPart] | None = None


class AnthropicTool(msgspec.Struct):
    """A tool definition in Anthropic's schema."""

    id: str = ""
    description: str = ""
    # ``inputSchema`` is either ``{"jsonSchema": {...}}`` (Anthropic's wrapper)
    # or the JSON Schema dict directly. The inner contents are an arbitrary
    # JSON Schema document, so the leaf is left as a raw dict.
    inputSchema: dict[str, Any] | None = None


class NemotronOpenCodeRow(msgspec.Struct):
    """One row of the OpenCode dataset."""

    messages: list[Message] | None = None
    tools: list[AnthropicTool] | None = None


def _anthropic_tool_to_openai(tool: AnthropicTool) -> dict[str, Any]:
    """Translate an Anthropic-style tool schema to OpenAI function-tool shape.

    The nemotron-opencode corpus records OpenCode CLI sessions whose ``tools``
    field uses Anthropic's tool schema (``{id, description, inputSchema:
    {jsonSchema: ...}}``). The MAX OpenAI-compatible server validates against
    ``ChatCompletionFunctionToolParam`` which expects ``{type: "function",
    function: {name, description, parameters}}``. Without translation every
    request fails with ~120 Pydantic validation errors per call.
    """
    input_schema = tool.inputSchema
    if isinstance(input_schema, dict) and "jsonSchema" in input_schema:
        parameters = input_schema["jsonSchema"]
    elif isinstance(input_schema, dict):
        # Defensive fallback: some rows may place the JSON Schema directly
        # under ``inputSchema`` without the ``jsonSchema`` wrapper.
        parameters = input_schema
    else:
        parameters = {}
    return {
        "type": "function",
        "function": {
            "name": tool.id,
            "description": tool.description,
            "parameters": parameters,
        },
    }


class NemotronOpenCodeBenchmarkDataset(HuggingFaceBenchmarkDataset):
    """Benchmark dataset backed by ``nvidia/Nemotron-SFT-OpenCode-v1``.

    The corpus contains ~459K synthetic agentic-coding traces generated with
    Qwen3-Coder-480B inside the OpenCode CLI harness. Each row is a single
    multi-turn conversation laid out as:

    - ``messages``: list of ``{"role", "content"}`` entries covering the full
      system/user/assistant/tool exchange.
    - ``tools``: list of Anthropic-style tool schemas (``{id, description,
      inputSchema}``) the model was permitted to call during the trace.
      Translated to OpenAI ``{type, function}`` shape via
      :func:`_anthropic_tool_to_openai` before being forwarded on the wire.
    - ``enabled_tools``, ``agent_prompt``, ``skills_path``, ``uuid``,
      ``question_category``, ``complexity_level``, ``hf_split``: trace
      metadata.

    The data lives in six per-subset ``<subset>/data.jsonl`` LFS blobs
    (3-5 GB each). To avoid downloading 30 GB before the first prompt is
    issued, this dataset streams the blob over HTTP with
    :class:`huggingface_hub.HfFileSystem` and decodes one JSONL line at a time,
    pulling only enough rows to satisfy the requested sample count.

    Coverage gap vs. existing datasets:

    - ``instruct-coder`` is pure single-turn instruction/edit and has no tool
      messages.
    - ``agentic-code`` replays 22 recorded Claude Code sessions; it includes
      tool/assistant messages but ships only a few dozen distinct prompts.

    This dataset is ~3 orders of magnitude larger and exposes a much wider
    spread of agentic-coding prompt shapes. Single-turn requests
    (``sample_requests``) carry the row's tool definitions on
    :attr:`SampledRequest.tools`, which the chat-completions driver forwards
    as the OpenAI ``tools=[...]`` field — pass ``enable_tool_calls=False``
    to suppress this. The same schemas are also kept on
    :attr:`last_loaded_tool_schemas` for inspection.

    Multi-turn sessions still drop tool definitions because
    :class:`SessionMessage` does not yet carry a per-turn tools field.
    """

    #: Subset name (one of :data:`NEMOTRON_OPENCODE_SUBSETS`). Override before
    #: calling :meth:`sample_requests` to pull from a different split.
    subset: str = DEFAULT_NEMOTRON_OPENCODE_SUBSET

    #: Tool schemas captured from the most recent ``sample_requests`` /
    #: ``gen_multiturn_sessions`` call. One entry per emitted request/session.
    #: Empty until the first call. Exposed for follow-up work that wires
    #: ``tools`` through the request payload.
    last_loaded_tool_schemas: list[list[AnthropicTool]]

    def __init__(self) -> None:
        self.last_loaded_tool_schemas = []

    # ------------------------------------------------------------------ utils

    def _iter_rows(self) -> Iterable[NemotronOpenCodeRow]:
        """Stream rows from the configured subset.

        Yields decoded ``NemotronOpenCodeRow`` structs in source order (the HF
        stream does not shuffle). Rows that fail msgspec decoding/validation are
        silently skipped so a single malformed entry does not abort the
        benchmark. Callers are responsible for breaking out of the iterator
        once they have enough samples.

        Each JSONL line is decoded independently with msgspec rather than
        through ``datasets.load_dataset``. The upstream loader infers a single
        Arrow schema across rows via pyarrow, which cannot represent
        ``messages[].content`` — that field is a plain ``str`` in some rows and
        a list of content blocks in others. pyarrow aborts with
        ``ArrowInvalid: Column(/messages/[]/content) changed from string to
        array`` and ``datasets`` then falls back to a whole-file
        ``pandas.read_json`` that chokes on the newline-delimited blob with
        ``ValueError: Trailing data``. Decoding line-by-line sidesteps the
        cross-row schema unification entirely, and ``NemotronOpenCodeRow``
        already models the union type.
        """
        decoder = msgspec.json.Decoder(NemotronOpenCodeRow)
        for line in self._stream_jsonl_lines():
            try:
                yield decoder.decode(line)
            except (msgspec.ValidationError, msgspec.DecodeError):
                continue

    def _sample_rows(
        self, seeds: Seeds, thin: bool
    ) -> Iterable[NemotronOpenCodeRow]:
        """Stream the rows a run samples from, in source order.

        With ``thin``, keeps each row with probability ``_KEEP_FRACTION``.
        Rows are numbered by their position in the decoded stream, before any
        usability filter, so whether a row is kept does not depend on the
        filters a run configures.
        """
        for j, row in enumerate(self._iter_rows()):
            if not thin or (
                seeds.stream_row(j).stream().random() < _KEEP_FRACTION
            ):
                yield row

    def _stream_jsonl_lines(self) -> Iterable[bytes]:
        """Stream raw JSONL byte lines for the configured subset.

        Reads the per-subset ``<subset>/data.jsonl`` blob over HTTP via
        :class:`huggingface_hub.HfFileSystem` without materialising the whole
        multi-GB file, yielding one stripped, non-empty line at a time.
        """
        if self.subset not in NEMOTRON_OPENCODE_SUBSETS:
            raise ValueError(
                f"Unknown Nemotron-OpenCode subset {self.subset!r}; expected "
                f"one of {sorted(NEMOTRON_OPENCODE_SUBSETS)}"
            )
        with NEMOTRON_OPENCODE.open(f"{self.subset}/data.jsonl") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    @staticmethod
    def _message_text(
        content: str | list[MessageContentPart] | None,
    ) -> str:
        """Flatten a message ``content`` field to a plain string."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        return "".join(part.text for part in content)

    @classmethod
    def _to_chat_messages(
        cls,
        messages: Sequence[Message],
    ) -> list[ChatMessage]:
        """Convert raw dataset messages into ``ChatMessage`` objects.

        Tool/assistant messages with non-string content are flattened into a
        single ``TextContentBlock`` so they round-trip through the chat
        completions driver, which expects ``str`` or ``list[TextContentBlock]``.
        """
        chat_messages: list[ChatMessage] = []
        for msg in messages:
            if not msg.role:
                continue
            text = cls._message_text(msg.content)
            chat_messages.append(
                ChatMessage(
                    role=msg.role, content=[TextContentBlock(text=text)]
                )
            )
        return chat_messages

    @staticmethod
    def _split_prompt_and_completion(
        messages: Sequence[Message],
    ) -> tuple[list[Message], str] | None:
        """Split a conversation into (prompt-messages, last-assistant-text).

        Returns ``None`` if the trace does not end on a non-empty assistant
        reply (such as truncated traces or traces that only contain tool calls).
        """
        last_assistant_idx: int | None = None
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if msg.role != "assistant":
                continue
            text = NemotronOpenCodeBenchmarkDataset._message_text(msg.content)
            if text.strip():
                last_assistant_idx = i
                break
        if last_assistant_idx is None or last_assistant_idx == 0:
            return None
        prompt_messages = list(messages[:last_assistant_idx])
        completion = NemotronOpenCodeBenchmarkDataset._message_text(
            messages[last_assistant_idx].content
        )
        return prompt_messages, completion

    # ------------------------------------------------------------ single turn

    def sample_requests(
        self,
        num_requests: int,
        tokenizer: PreTrainedTokenizerBase,
        output_lengths: Sequence[int] | None = None,
        shuffle: bool = True,
        enable_tool_calls: bool = True,
        min_prompt_len: int = 4,
        min_output_len: int = 4,
        *,
        seeds: Seeds,
        **kwargs,
    ) -> RequestSamples:
        """Sample single-turn requests by collapsing each row.

        Each row in the source is treated as one sample: the message history
        up to (but excluding) the final assistant message is sent as the
        prompt, and the final assistant message's tokenised length is used as
        the reference ``output_len``.

        Args:
            num_requests: Number of samples to emit.
            tokenizer: Tokenizer for computing token lengths.
            output_lengths: Optional pinned per-request output lengths. When
                set, ``ignore_eos`` is ``True`` and the dataset's reference
                completion length is ignored.
            shuffle: Whether to sample a seeded subset of the streamed rows
                rather than take every row in source order. The HF stream
                itself is not random.
            enable_tool_calls: When ``False``, rows whose prompt history
                contains a ``tool`` or non-``user/assistant/system`` role are
                skipped. The corpus is heavily tool-flavoured so disabling
                this discards most rows.
            min_prompt_len: Floor on tokenised prompt length.
            min_output_len: Floor on tokenised completion length (ignored when
                ``output_lengths`` is provided).
            seeds: Seeds of the benchmark's random draws.
            **kwargs: Accepted for interface compatibility; unused.
        """
        if num_requests <= 0:
            self.last_loaded_tool_schemas = []
            return RequestSamples(requests=[])

        if shuffle and output_lengths is not None:
            raise NotImplementedError(
                "Shuffling with pinned output_lengths is not supported"
            )
        # Cap defensively so we do not stream the full multi-GB blob when
        # every row is filtered out by user options.
        max_candidates = (
            num_requests + _MAX_STREAM_ROWS_PER_REQUEST * num_requests
        )

        sampled: list[SampledRequest] = []
        sampled_tool_schemas: list[list[AnthropicTool]] = []
        num_candidates = 0
        for row in self._sample_rows(seeds, thin=shuffle):
            if len(sampled) >= num_requests or num_candidates >= max_candidates:
                break
            if not row.messages:
                continue
            if not enable_tool_calls and any(
                m.role not in _CHAT_ONLY_ROLES for m in row.messages
            ):
                continue
            split = self._split_prompt_and_completion(row.messages)
            if split is None:
                continue
            num_candidates += 1
            prompt_messages, completion = split
            tools_raw = row.tools or []
            chat_messages = self._to_chat_messages(prompt_messages)
            if not chat_messages:
                continue
            # Concatenated text token count is an approximation; the exact
            # wire length depends on the chat template, which is model-
            # specific. This is consistent with how other multi-message
            # datasets in this package estimate prompt_len.
            prompt_text = "\n".join(
                m.text for m in _iter_text_blocks(chat_messages)
            )
            prompt_len = estimate_num_tokens(tokenizer, prompt_text)
            if prompt_len < min_prompt_len:
                continue
            out_idx = len(sampled)
            if output_lengths is not None:
                output_len = output_lengths[out_idx]
            else:
                output_len = estimate_num_tokens(tokenizer, completion)
                if output_len < min_output_len:
                    continue
            sampled.append(
                SampledRequest(
                    prompt_formatted=chat_messages,
                    prompt_len=prompt_len,
                    output_len=output_len,
                    encoded_images=[],
                    # ``output_len`` is always set on this path, so pin
                    # ``ignore_eos=True`` to match sharegpt / arxiv: decode the
                    # full target length instead of letting an early EOS skew
                    # throughput vs. instruct-coder baselines.
                    #
                    # Note: This plus the reference-length ``output_len`` stops
                    # generation mid-argument, so tool-call conformance errors
                    # are expected here. Removing both restrictions showed
                    # no tool call errors for Kimi K2.7.
                    ignore_eos=True,
                    tools=(
                        [_anthropic_tool_to_openai(t) for t in tools_raw]
                        if (enable_tool_calls and tools_raw)
                        else None
                    ),
                )
            )
            sampled_tool_schemas.append(tools_raw)

        self.last_loaded_tool_schemas = sampled_tool_schemas

        if len(sampled) < num_requests:
            logger.warning(
                "nemotron-opencode: only %d valid rows yielded after streaming "
                "%d candidates from subset %r; requested %d.",
                len(sampled),
                num_candidates,
                self.subset,
                num_requests,
            )
        return RequestSamples(requests=sampled)

    # --------------------------------------------------------------- multiturn

    def gen_multiturn_sessions(
        self,
        num_sessions: int,
        tokenizer: PreTrainedTokenizerBase,
        max_turns_per_session: int | None = None,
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
        min_output_len: int = 1,
        tools: Sequence[ToolConfig] | None = None,
        agentic_rounds_per_turn: DistributionParameter | None = None,
        enable_tool_calls: bool = True,
    ) -> ChatSamples:
        """Build :class:`ChatSamples` from streamed rows.

        Each row becomes one :class:`ChatSession`: consecutive user/assistant
        pairs from the recorded conversation become measured turns. Tool and
        system messages are dropped (the chat-session abstraction only models
        user/assistant alternation). Set ``enable_tool_calls=False`` to also
        skip any row whose conversation contains a non-user/assistant/system
        message before flattening.

        When ``fit_length_distributions=True``, behaves like the
        ``instruct-coder`` / ``agentic-code`` "fit" path: user texts are
        pooled and synthetic sessions are built to match
        ``num_turns`` / ``input_len`` / ``output_len`` distributions.

        With ``shuffle``, sessions come from a seeded subset of the streamed
        rows; without it, they take rows in source order. The fitted path
        takes its user-turn pool in a seeded order with ``shuffle`` and in
        source order without it.
        """
        if fit_length_distributions:
            if (
                pool is None
                or num_turns is None
                or input_len is None
                or output_len is None
            ):
                raise ValueError(
                    "pool, num_turns, input_len and output_len are required for"
                    " nemotron-opencode fit-distributions multiturn; got"
                    f" pool={pool!r},"
                    f" num_turns={num_turns!r},"
                    f" input_len={input_len!r},"
                    f" output_len={output_len!r}."
                )
            user_texts = self._collect_user_turn_texts(
                enable_tool_calls=enable_tool_calls
            )
            if shuffle:
                user_texts = seeds.row_order().shuffled(user_texts)
            return build_fitted_chat_samples(
                pool=pool,
                user_text_pool=user_texts,
                num_sessions=num_sessions,
                num_turns=num_turns,
                input_len=input_len,
                output_len=output_len,
                delay_between_turns_dist=delay_between_turns_dist,
                sys_prompt_ratio=sys_prompt_ratio,
                max_num_unique_sys_prompt=max_num_unique_sys_prompt,
                min_input_len=min_input_len,
                min_output_len=min_output_len,
                tools=tools,
                agentic_rounds_per_turn=agentic_rounds_per_turn,
                log_prefix="nemotron-opencode",
                seeds=seeds,
            )

        # Cap defensively so we do not stream the full multi-GB blob when
        # every row is filtered out by user options.
        max_candidates = (
            num_sessions + _MAX_STREAM_ROWS_PER_REQUEST * num_sessions
        )

        chat_sessions: list[ChatSession] = []
        session_tool_schemas: list[list[AnthropicTool]] = []
        num_candidates = 0
        for row in self._sample_rows(seeds, thin=shuffle):
            if (
                len(chat_sessions) >= num_sessions
                or num_candidates >= max_candidates
            ):
                break
            if not row.messages:
                continue
            if not enable_tool_calls and any(
                m.role not in _CHAT_ONLY_ROLES for m in row.messages
            ):
                continue
            num_candidates += 1
            session_messages = self._build_session_messages(
                row.messages,
                tokenizer=tokenizer,
                max_turns_per_session=max_turns_per_session,
                min_input_len=min_input_len,
                min_output_len=min_output_len,
            )
            if not session_messages:
                continue
            chat_sessions.append(
                ChatSession(len(chat_sessions), session_messages)
            )
            session_tool_schemas.append(row.tools or [])

        self.last_loaded_tool_schemas = session_tool_schemas

        if len(chat_sessions) < num_sessions:
            logger.warning(
                "nemotron-opencode: only %d valid sessions yielded from "
                "subset %r; requested %d.",
                len(chat_sessions),
                self.subset,
                num_sessions,
            )
        return ChatSamples(chat_sessions=chat_sessions)

    def _build_session_messages(
        self,
        messages: Sequence[Message],
        *,
        tokenizer: PreTrainedTokenizerBase,
        max_turns_per_session: int | None,
        min_input_len: int,
        min_output_len: int,
    ) -> list[SessionMessage]:
        """Project a recorded conversation onto alternating user/assistant turns."""
        session_messages: list[SessionMessage] = []
        pending_user: str | None = None
        turns = 0
        for msg in messages:
            role = msg.role
            text = self._message_text(msg.content)
            if not text.strip():
                continue
            if role == "user":
                # Coalesce consecutive user-side messages (e.g. tool outputs
                # surfaced back to the user) into one turn.
                pending_user = (
                    text if pending_user is None else f"{pending_user}\n{text}"
                )
            elif role == "assistant":
                if pending_user is None:
                    continue
                user_tokens = estimate_num_tokens(tokenizer, pending_user)
                assistant_tokens = estimate_num_tokens(tokenizer, text)
                if (
                    user_tokens < min_input_len
                    or assistant_tokens < min_output_len
                ):
                    pending_user = None
                    continue
                session_messages.append(
                    SessionMessage(
                        source="user",
                        content=pending_user,
                        num_tokens=user_tokens,
                    )
                )
                session_messages.append(
                    SessionMessage(
                        source="assistant",
                        content="",
                        num_tokens=assistant_tokens,
                    )
                )
                pending_user = None
                turns += 1
                if (
                    max_turns_per_session is not None
                    and turns >= max_turns_per_session
                ):
                    break
            # system / tool / other roles are dropped: they belong to the
            # transcript, not the user/assistant alternation that ChatSession
            # models.
        return session_messages

    def _collect_user_turn_texts(
        self,
        *,
        enable_tool_calls: bool,
    ) -> list[str]:
        """Flatten user-side messages across rows into a pool of texts."""
        texts: list[str] = []
        for row in self._iter_rows():
            if len(texts) >= _FIT_POOL_SIZE:
                break
            if not row.messages:
                continue
            if not enable_tool_calls and any(
                m.role not in _CHAT_ONLY_ROLES for m in row.messages
            ):
                continue
            for msg in row.messages:
                if msg.role != "user":
                    continue
                text = self._message_text(msg.content)
                if text.strip():
                    texts.append(text)
        return texts


def _iter_text_blocks(
    chat_messages: Sequence[ChatMessage],
) -> Iterable[TextContentBlock]:
    for msg in chat_messages:
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, TextContentBlock):
                    yield part
        elif isinstance(msg.content, str):
            yield TextContentBlock(text=msg.content)


def sample(inputs: SampleInputs) -> Samples:
    """Samples nemotron-opencode requests, or multiturn sessions."""
    dataset = inputs.dataset
    assert isinstance(dataset, NemotronOpenCodeBenchmarkDataset)
    config = inputs.config
    if not config.num_chat_sessions:
        return dataset.sample_requests(
            seeds=inputs.seeds,
            num_requests=inputs.num_prompts,
            tokenizer=inputs.text_tokenizer,
            output_lengths=inputs.output_lengths,
            shuffle=inputs.shuffle_unless_pinned,
            enable_tool_calls=config.tool_calls,
        )
    if not config.fit_distributions:
        return dataset.gen_multiturn_sessions(
            seeds=inputs.seeds,
            num_sessions=inputs.num_chat_sessions,
            tokenizer=inputs.text_tokenizer,
            shuffle=inputs.shuffle_unless_recorded,
            enable_tool_calls=config.tool_calls,
        )
    with inputs.tokenizer_pool() as pool:
        return dataset.gen_multiturn_sessions(
            seeds=inputs.seeds,
            num_sessions=inputs.num_chat_sessions,
            tokenizer=inputs.text_tokenizer,
            pool=pool,
            shuffle=inputs.shuffle_unless_recorded,
            fit_length_distributions=True,
            num_turns=config.random_num_turns,
            input_len=config.random_input_len,
            output_len=config.random_output_len,
            delay_between_turns_dist=config.delay_between_chat_turns,
            sys_prompt_ratio=config.random_sys_prompt_ratio,
            max_num_unique_sys_prompt=config.random_max_num_unique_sys_prompt,
            tools=inputs.tools,
            agentic_rounds_per_turn=config.agentic_rounds_per_turn,
            enable_tool_calls=config.tool_calls,
        )
