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

"""OpenAI-compatible request/response schemas for MAX Serve.

Response models are the official Pydantic types from the ``openai`` SDK,
with small subclasses to expose MAX-only response extensions (the
``reasoning`` text emitted by reasoning models, and the token ids requested
via ``return_token_ids``). Subclassing rather than
relying on pydantic's ``extra='allow'`` keeps the surface explicit so a
typo in field handling code is a static error rather than a silent extra.

Request models are derived from the SDK's ``TypedDict`` "params" types via
``_model_from_typeddict``, then subclassed to add MAX-only sampling /
routing extensions and to give a few fields stricter pydantic shapes
(messages, tools, response_format, tool_choice). They use ``extra='forbid'``
to match OpenAI's behavior on unknown request fields - misspelled or
unsupported fields surface as 4xx errors instead of being silently dropped.
"""

# ruff: noqa: F401 disable unused-import, we re-export on purpose

from __future__ import annotations

from typing import (
    Any,
    Literal,
    get_type_hints,
)

# isort: off
from openai.types import (
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Model,
)
from openai.types.chat import (
    ChatCompletion as _OpenAIChatCompletion,
    ChatCompletionChunk as _OpenAIChatCompletionChunk,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessage as _OpenAIChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall as ChatCompletionMessageToolCall,
    ChatCompletionTokenLogprob,
)
from openai.types.chat.chat_completion import (
    Choice as _OpenAIChatCompletionChoice,
    ChoiceLogprobs as ChatCompletionLogprobs,
)
from openai.types.chat.chat_completion_chunk import (
    Choice as _OpenAIChatCompletionStreamChoice,
    ChoiceDelta as _OpenAIChoiceDelta,
)
from openai.types.chat.chat_completion_message_function_tool_call import (
    Function as ChatCompletionMessageToolCallFunction,
)
from openai.types.chat.chat_completion_token_logprob import TopLogprob
from openai.types.chat.completion_create_params import (
    CompletionCreateParamsBase as _OpenAIChatCompletionParams,
)
from openai.types.completion import Completion as _OpenAICompletion
from openai.types.completion_choice import (
    CompletionChoice as _OpenAICompletionChoice,
    Logprobs as CompletionLogprobs,
)
from openai.types.completion_create_params import (
    CompletionCreateParamsBase as _OpenAITextCompletionParams,
)
from openai.types.completion_usage import (
    CompletionTokensDetails,
    PromptTokensDetails,
)
from openai.types.audio.speech_create_params import (
    SpeechCreateParams as _OpenAISpeechParams,
)
from openai.types.embedding_create_params import (
    EmbeddingCreateParams as _OpenAIEmbeddingParams,
)
from openai.types.shared_params.response_format_json_object import (
    ResponseFormatJSONObject,
)
from openai.types.shared_params.response_format_text import (
    ResponseFormatText,
)

# isort: on
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    create_model,
    model_serializer,
    model_validator,
)
from typing_extensions import NotRequired, TypedDict

from max.serve.schemas._chat_template import (
    thinking_disabled,
    thinking_requested,
)

# ---------------------------------------------------------------------------
# Response models.
#
# We subclass the OpenAI SDK pydantic types to declare the MAX-specific
# ``reasoning`` field (emitted by reasoning models) and the opt-in token id
# fields. OpenAI's official chat completion shapes don't have ``reasoning``
# today (it lives on the newer Responses API); other inference servers expose
# an analogous ``reasoning_content``. Clients that don't know about these
# fields will either accept them as OpenAI ``extra='allow'`` fields or drop
# them, so we remain a strict superset of the OpenAI wire format.
# ---------------------------------------------------------------------------


class ChatCompletionResponseMessage(_OpenAIChatCompletionMessage):
    """OpenAI assistant message extended with MAX reasoning text.

    Reasoning-capable models emit their chain-of-thought under one of two
    fields, selected by the ``emit_reasoning_content`` runtime flag:
    ``reasoning`` (the OpenAI Responses API naming, the default) or
    ``reasoning_content`` (the alias used by vLLM, SGLang, and the DeepSeek
    API). Exactly one is populated per response; the other stays ``None``.
    """

    reasoning: str | None = None
    reasoning_content: str | None = None


class ChatCompletionStreamResponseDelta(_OpenAIChoiceDelta):
    """OpenAI stream delta extended with MAX reasoning text.

    Mirrors :class:`ChatCompletionResponseMessage`: each delta carries the
    reasoning fragment under ``reasoning`` or ``reasoning_content`` (selected
    by the ``emit_reasoning_content`` runtime flag), never both.
    """

    reasoning: str | None = None
    reasoning_content: str | None = None


class TokenIdsMixin(BaseModel):
    """Per-choice token ids, returned only when ``return_token_ids`` is set.

    ``token_ids`` holds the ids the sampler committed for the choice (a delta
    per chunk when streaming); ``prompt_token_ids`` holds the post-chat-template
    prompt and is sent once. Both are dropped from the serialized output when
    unset so the wire format is unchanged for clients that didn't ask.
    """

    token_ids: list[int] | None = None
    prompt_token_ids: list[int] | None = None

    @model_serializer(mode="wrap")
    def _drop_unset_token_ids(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        for field in ("token_ids", "prompt_token_ids"):
            if data.get(field) is None:
                data.pop(field, None)
        return data


class ChatCompletionResponseChoice(TokenIdsMixin, _OpenAIChatCompletionChoice):
    """Non-streaming chat completion choice using the MAX-extended message."""

    message: ChatCompletionResponseMessage


class ChatCompletionStreamResponseChoice(
    TokenIdsMixin, _OpenAIChatCompletionStreamChoice
):
    """Streaming chat completion choice using the MAX-extended delta."""

    delta: ChatCompletionStreamResponseDelta


class CreateChatCompletionResponse(_OpenAIChatCompletion):
    """Chat completion response using MAX-extended choices."""

    # ``list`` is invariant in pydantic field overrides; mypy needs the ignore
    # but pydantic accepts the narrowed element type at runtime.
    choices: list[ChatCompletionResponseChoice]  # type: ignore[assignment]


class CreateChatCompletionStreamResponse(_OpenAIChatCompletionChunk):
    """Streaming chat completion response using MAX-extended choices."""

    choices: list[ChatCompletionStreamResponseChoice]  # type: ignore[assignment]


class CompletionResponseChoice(TokenIdsMixin, _OpenAICompletionChoice):
    """Text completion choice extended with MAX token ids."""


class CreateCompletionResponse(_OpenAICompletion):
    """Text completion response using MAX-extended choices."""

    # ``list`` is invariant in pydantic field overrides; mypy needs the ignore
    # but pydantic accepts the narrowed element type at runtime.
    choices: list[CompletionResponseChoice]  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Other response shapes.
# ---------------------------------------------------------------------------


class MaxModel(Model):
    """OpenAI model card extended with MAX-specific fields."""

    max_model_len: int | None = None


class ListModelsResponse(BaseModel):
    object: Literal["list"]
    data: list[MaxModel]


class Error(BaseModel):
    code: str
    message: str
    param: str
    type: str


class ErrorResponse(BaseModel):
    error: Error


# ---------------------------------------------------------------------------
# Request schemas.
#
# The OpenAI SDK ships request shapes as ``TypedDict`` "params" types that
# can't be used directly as FastAPI request bodies. We project them into
# pydantic models here so we get one source of truth for OpenAI's request
# fields - new SDK fields automatically flow through when we bump the
# pinned ``openai`` version.
#
# All request models are configured with ``extra='forbid'`` so misspelled
# or unsupported parameters surface as a 4xx validation error, matching
# ``api.openai.com``'s behavior. MAX-only sampling/routing fields are
# layered on via subclasses.
# ---------------------------------------------------------------------------

_FORBID_EXTRA = ConfigDict(
    extra="forbid",
    # OpenAI's TypedDict params reference further TypedDicts (e.g. for
    # message content parts and tool definitions); pydantic accepts them
    # as ``arbitrary_types_allowed``.
    arbitrary_types_allowed=True,
)


# TypedDicts for tool-call objects inside chat messages. These match
# OpenAI's spec: ``function.name`` and ``function.arguments`` are both
# Required[str].
class _ToolCallFunction(TypedDict):
    name: str
    arguments: str


class _ToolCallParam(TypedDict):
    function: _ToolCallFunction
    id: NotRequired[str]
    type: NotRequired[str]


# Multi-modal content part; image_url/video_url are dicts to accept non-string
# vendor hints (e.g. max_long_side_pixel int, video fps float).
class _ContentPart(TypedDict):
    type: str
    text: NotRequired[str]
    image_url: NotRequired[dict[str, Any]]
    video_url: NotRequired[dict[str, Any]]


# MAX chat message schema. Vendor extensions like ``reasoning_content``
# are first-class fields so pydantic type-checks them at request
# validation time.
class ChatCompletionMessageParam(TypedDict):
    # ``root`` is a vendor role; parsed for all models but gated at the route to
    # those that declare it (``extra_chat_roles``), others get a 400.
    role: Literal[
        "developer", "system", "user", "assistant", "tool", "function", "root"
    ]
    content: NotRequired[str | list[_ContentPart] | None]
    name: NotRequired[str]
    tool_call_id: NotRequired[str]
    tool_calls: NotRequired[list[_ToolCallParam]]
    function_call: NotRequired[_ToolCallFunction]
    refusal: NotRequired[str | None]
    audio: NotRequired[dict[str, str] | None]

    # MAX vendor extensions.
    reasoning_content: NotRequired[str | None]


ChatCompletionMessageParam.__pydantic_config__ = ConfigDict(extra="allow")  # type: ignore[attr-defined]


# Response-format ``json_schema`` arm, forked from OpenAI's to widen
# ``schema``: a boolean is a valid JSON Schema (``true`` = any value,
# ``false`` = none) and the route de-sugars it to the equivalent object
# schema. Declaring the boolean here (not just coercing in a validator)
# keeps the generated OpenAPI schema accurate about what is accepted. The
# ``text``/``json_object`` arms are reused from the SDK unchanged.
class JSONSchema(TypedDict, total=False):
    name: str
    description: str
    schema: dict[str, object] | bool
    strict: bool | None


class ResponseFormatJSONSchema(TypedDict, total=False):
    type: Literal["json_schema"]
    json_schema: JSONSchema


ResponseFormat = (
    ResponseFormatText | ResponseFormatJSONObject | ResponseFormatJSONSchema
)


def _model_from_typeddict(name: str, td: type) -> type[BaseModel]:
    """Builds a pydantic ``BaseModel`` mirroring an OpenAI ``TypedDict``.

    All fields default to ``None`` because OpenAI marks only a few fields
    (such as ``model``, ``messages``, ``input``) as ``Required[...]``; we
    re-declare the truly required ones in the subclass below with no
    default.

    Field annotations are widened to ``Optional[T]`` so that clients which
    explicitly serialize unset fields as ``null`` (such as ``"tool_choice":
    null``) are accepted as equivalent to omission. OpenAI expresses this
    via ``NotRequired`` on the TypedDict, but the underlying type aliases
    (``ChatCompletionToolChoiceOptionParam`` and friends) are not
    ``Optional`` themselves.
    """
    fields: dict[str, Any] = {}
    # ``get_type_hints`` (without ``include_extras=True``) already strips
    # Required/NotRequired qualifiers, which is what we want here since the
    # top-level pydantic field is declared with a ``None`` default
    # regardless.
    for field_name, annotation in get_type_hints(td).items():
        fields[field_name] = (annotation | None, None)
    return create_model(name, __config__=_FORBID_EXTRA, **fields)


# The OpenAI SDK literal stops at ``xhigh``; GLM and MiniMax-M3.1 name the rung
# above it ``max``. Matches sglang's ``ReasoningEffortTier``, so a value the
# reference stack rejects is rejected here too.
ReasoningEffortLevel = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "max"
]


class ReasoningConfig(BaseModel):
    """OpenRouter's ``reasoning`` object (OpenAI only has ``reasoning_effort``).

    ``enabled`` and ``effort`` are folded into the chat-template kwargs by
    :attr:`CreateChatCompletionRequest.resolved_chat_template_kwargs`;
    ``max_tokens`` and ``exclude`` are accepted but ignored for now.
    """

    model_config = _FORBID_EXTRA

    enabled: bool | None = None
    effort: ReasoningEffortLevel | None = None
    max_tokens: int | None = None
    exclude: bool | None = None


class _MaxRequestExtensions(BaseModel):
    """MAX-specific request fields shared by chat and text completions.

    These are NOT part of the OpenAI spec; OpenAI clients won't send them
    and OpenAI servers won't accept them. Other open-source inference
    servers (vLLM, sglang, ...) ship similar extensions.
    """

    model_config = _FORBID_EXTRA

    # Sampling parameters beyond the OpenAI spec.
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    thinking_temperature: float | None = None

    # ``False`` on chat completions (MiniMax M3 only) folds reasoning into
    # ``content`` wrapped in ``<think>...</think>``; on completions it skips the
    # reasoning parser, so ``text`` and ``logprobs`` cover every generated
    # token. ``True`` (default) keeps reasoning out of ``content``/``text``.
    reasoning_split: bool = True

    # Generation control.
    min_tokens: int | None = None
    stop_token_ids: list[int] | None = None
    ignore_eos: bool = False
    # Returns the prompt and generated token ids on each response choice.
    return_token_ids: bool = False

    # Routing / cache hints used by disaggregated serving.
    target_endpoint: str | None = None
    dkv_cache_hint: dict[str, Any] | None = None
    # Per-request prefix-cache isolation for multi-tenant deployments.
    cache_salt: str | None = Field(
        default=None,
        max_length=512,
        description=(
            "Per-request salt that isolates this prompt's prefix-cache "
            "entries from other requests. Combined with "
            "kv_cache_hash_seed via XOR. Works under any "
            "kv_cache_hash_algo: a cryptographic guarantee under "
            "sha256 (64-bit key separation on the dKV external tier), "
            "best-effort under ahash64."
        ),
    )

    # OpenRouter reasoning object; folded into the chat-template kwargs.
    reasoning: ReasoningConfig | None = None


# ---- Auto-generated request bases from OpenAI's TypedDict params ----------
#
# These pull in every OpenAI request field automatically; bumping the
# ``openai`` SDK version is enough to pick up new ones. Required fields
# from the underlying TypedDicts (``model``, ``messages``, ``input``) are
# re-declared on the subclasses below so they have no default.

_ChatCompletionParamsBase = _model_from_typeddict(
    "_ChatCompletionParamsBase", _OpenAIChatCompletionParams
)
_TextCompletionParamsBase = _model_from_typeddict(
    "_TextCompletionParamsBase", _OpenAITextCompletionParams
)
_EmbeddingParamsBase = _model_from_typeddict(
    "_EmbeddingParamsBase", _OpenAIEmbeddingParams
)
_SpeechParamsBase = _model_from_typeddict(
    "_SpeechParamsBase", _OpenAISpeechParams
)


class CreateChatCompletionRequest(
    _MaxRequestExtensions,
    _ChatCompletionParamsBase,  # type: ignore[misc,valid-type]
):
    """OpenAI chat completion request, extended with MAX fields.

    Inherits every OpenAI request field from
    ``CompletionCreateParamsBase``; adds MAX-only sampling/routing fields
    via ``_MaxRequestExtensions``.
    """

    # Required fields - re-declare so they have no default. Each message
    # is validated against :class:`ChatCompletionMessageParam`, our
    # explicit cross-section of the OpenAI message shapes plus MAX
    # vendor extensions (``reasoning_content``). Pydantic emits plain
    # dicts so the route reads fields via dict access.
    model: str
    messages: list[ChatCompletionMessageParam] = Field(min_length=1)

    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)

    # Re-typed from the SDK union so the ``json_schema`` arm advertises a
    # boolean ``schema`` (a valid JSON Schema). Pydantic emits a plain dict;
    # the route reads it via dict access.
    response_format: ResponseFormat | None = None

    # Re-typed from the SDK's lazily validated ``Iterable`` of every tool kind:
    # a list fails a malformed tool at request validation, not at first read,
    # and only function tools, the one kind the routes serve, are accepted.
    tools: list[ChatCompletionFunctionToolParam] | None = None

    # ``stream`` lives on the OpenAI streaming/non-streaming subclasses, not
    # on ``CompletionCreateParamsBase`` - declare it explicitly here.
    stream: bool | None = False

    # Re-typed from the SDK literal to accept ``max``.
    reasoning_effort: ReasoningEffortLevel | None = None

    # MAX-only chat-template extension.
    chat_template_kwargs: dict[str, Any] | None = None

    # Pre-tokenized prompt injected by the orchestrator for KV cache-aware
    # routing. When set, the route uses these tokens directly instead of
    # tokenizing ``messages`` (the orchestrator must use the same
    # HuggingFace tokenizer as MAX so the IDs match the model vocabulary).
    # If both are provided, ``prompt_tokens`` takes precedence.
    prompt_tokens: list[int] | None = None

    @model_validator(mode="before")
    @classmethod
    def _translate_thinking_to_standard(cls, data: Any) -> Any:
        # A vendor ``thinking`` control ({"type": enabled|disabled|adaptive})
        # is translated to the standard ``enable_thinking``/``thinking``
        # chat-template booleans. ``adaptive``, or no ``type``, leaves them
        # unset: templates default to adaptive when no reasoning flag is
        # given, so the two render identically. Other members, such as
        # Anthropic's ``budget_tokens``, are ignored, and so is a null
        # ``thinking``, which the strict request model would otherwise refuse
        # as an unknown field. Client-set ``chat_template_kwargs`` win.
        #
        # A request that closes thinking never renders its effort: the tokenizer
        # discards it, and the orchestrator's parser does too, so the schema
        # must not reject a word it would drop.
        if not isinstance(data, dict):
            return data
        thinking = data.get("thinking")
        if thinking is not None:
            if not isinstance(thinking, dict):
                raise ValueError(
                    "`thinking` must be an object with a `type` field"
                )
            mode = thinking.get("type")
            if mode is None:
                mode = "adaptive"
            elif mode not in ("enabled", "disabled", "adaptive"):
                raise ValueError(
                    "`thinking.type` must be one of 'enabled', 'disabled', "
                    f"'adaptive'; got {mode!r}"
                )
            data = dict(data)
            data.pop("thinking")
            if mode != "adaptive":
                enabled = mode == "enabled"
                kwargs = dict(data.get("chat_template_kwargs") or {})
                # MiniMax's native mode outranks a stated effort, so ``enabled``
                # still forces thinking beside one. Written only when the client
                # set no switch itself.
                if not {"thinking", "enable_thinking", "thinking_mode"} & set(
                    kwargs
                ):
                    kwargs["thinking_mode"] = mode
                kwargs.setdefault("enable_thinking", enabled)
                kwargs.setdefault("thinking", enabled)
                data["chat_template_kwargs"] = kwargs
        if "thinking" in data:
            data = dict(data)
            data.pop("thinking")
        if thinking_disabled(data.get("chat_template_kwargs")) and (
            "reasoning_effort" in data
        ):
            data = dict(data)
            data.pop("reasoning_effort")
        return data

    @model_validator(mode="after")
    def _reconcile_max_completion_tokens(self) -> CreateChatCompletionRequest:
        # Accept both token-limit fields; ``max_completion_tokens`` wins.
        if (
            self.max_completion_tokens is not None
            and self.max_tokens is not None
            and self.max_tokens != self.max_completion_tokens
        ):
            self.max_tokens = self.max_completion_tokens
        return self

    @property
    def resolved_chat_template_kwargs(self) -> dict[str, Any] | None:
        """The kwargs to render the chat template with.

        ``chat_template_kwargs`` is the only channel that reaches the Jinja
        template, so OpenAI's top-level ``reasoning_effort`` and OpenRouter's
        ``reasoning`` object are folded into it here (OpenRouter sends both).

        The effort is taken from ``chat_template_kwargs`` first, then the
        top-level field, then the ``reasoning`` object; a kwarg present at
        all — even null or falsy — is never replaced. A falsy effort
        (``None``, ``0``, ``false``) asks for nothing: the kwargs travel as
        sent and the model's own thinking default stands. The ``reasoning``
        object is consulted only when no explicit kwarg or top-level effort
        was sent, and an empty one asks nothing. Whichever effort wins also
        decides whether the model thinks at all, unless the client set the
        toggle itself. Templates disagree on the name of that toggle, so a
        missing ``enable_thinking`` or ``thinking`` is filled in, and a
        spelling the client already set is left as written.

        Returns:
            The chat-template kwargs, or ``None`` when the request carries
            none at all.
        """
        kwargs = dict(self.chat_template_kwargs or {})
        reasoning = self.reasoning
        spoken_for = any(
            key in kwargs
            for key in ("thinking_mode", "enable_thinking", "thinking", "reasoning_effort")
        )
        if reasoning is not None and (
            spoken_for or self.reasoning_effort is not None
        ):
            # The ``reasoning`` object ranks below every explicit kwarg and
            # the top-level effort, matching the orchestrator's parser.
            reasoning = None
        elif reasoning is not None and reasoning.enabled is None and reasoning.effort is None:
            # An empty ``reasoning`` object asks nothing; the default stands.
            reasoning = None

        if "reasoning_effort" in kwargs:
            effort = kwargs["reasoning_effort"]
        else:
            effort = self.reasoning_effort or (
                reasoning.effort if reasoning is not None else None
            )
        if reasoning is None and not effort:
            # A falsy effort (an explicit null kwarg, 0 or false) means the
            # client asked for nothing: keep the kwargs as sent — the explicit
            # kwarg still wins over a top-level effort — and let the model's
            # own thinking default stand.
            return self.chat_template_kwargs

        if reasoning is not None:
            # Within the object, ``enabled: false`` or ``effort: "none"``
            # wins and discards any other effort, matching the orchestrator's
            # parser. ``none`` itself is the off switch, so it is kept and
            # renders as the top-level ``reasoning_effort: "none"`` does.
            off = reasoning.enabled is False or reasoning.effort == "none"
            enable_thinking = not off
            if off and effort != "none":
                effort = None
        else:
            # ``none`` is OpenAI's "don't reason" effort.
            enable_thinking = effort is not None and effort != "none"

        # Client may set either spelling of the thinking toggle, here we fill
        # in the one missing; a spelling already set stays as the client
        # wrote it.
        requested = thinking_requested(kwargs)
        if requested is not None:
            enable_thinking = requested
        kwargs.setdefault("enable_thinking", enable_thinking)
        kwargs.setdefault("thinking", enable_thinking)
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        return kwargs


class CreateCompletionRequest(
    _MaxRequestExtensions,
    _TextCompletionParamsBase,  # type: ignore[misc,valid-type]
):
    """OpenAI legacy text completion request, extended with MAX fields."""

    model: str
    prompt: str | list[str] | list[int] | list[list[int]]
    stream: bool | None = False


class CreateEmbeddingRequest(_EmbeddingParamsBase):  # type: ignore[misc,valid-type]
    """OpenAI embedding request."""

    model: str
    input: str | list[str] | list[int] | list[list[int]]


class CreateSpeechRequest(_SpeechParamsBase):  # type: ignore[misc,valid-type]
    """OpenAI speech request, extended for generative audio models.

    ``input`` is the text the audio renders, which for a model that sings is
    its lyrics, and ``instructions`` -- OpenAI's field for describing how the
    audio should sound -- carries the style prompt such a model conditions on.

    ``voice`` is required by OpenAI and has no meaning for a model with no
    voice catalog, so it is optional here and ignored. The MAX extensions
    below are the generation controls an audio model has and a text-to-speech
    model does not; each one left unset keeps the model's own default.
    """

    model: str
    input: str

    voice: str | None = None

    audio_duration: float | None = Field(
        default=None,
        gt=0.0,
        description="Upper bound on the generated audio, in seconds.",
    )
    steps: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Denoising steps, for models whose audio comes from a diffusion "
            "or flow-matching stage."
        ),
    )
    guidance_scale: float | None = Field(
        default=None,
        gt=0.0,
        description="Classifier-free guidance scale.",
    )
    seed: int | None = Field(
        default=None,
        description="Seed for the sampling and noise draws.",
    )


# ---------------------------------------------------------------------------
# MAX-only request/response types not part of the OpenAI spec.
# ---------------------------------------------------------------------------


class LoadLoraRequest(BaseModel):
    """MAX-only request to dynamically load a LoRA adapter."""

    model_config = _FORBID_EXTRA

    lora_name: str
    lora_path: str


class UnloadLoraRequest(BaseModel):
    """MAX-only request to dynamically unload a LoRA adapter."""

    model_config = _FORBID_EXTRA

    lora_name: str
