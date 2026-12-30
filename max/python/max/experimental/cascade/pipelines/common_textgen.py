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
"""Common text-generation pipeline backed by real MAX workers.

Chains a :class:`MAXTokenizer`, a :class:`ModelWorker`, and a
:class:`ChatParserWorker` so a single :class:`PipelineConfig` drives
tokenization, decoding, and response parsing through the cascade runtime.
Because the config already names the model's tool and reasoning parsers, the
pipeline can produce structured chunks without anything above it knowing what
model is loaded.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import regex
from max.experimental.cascade.core import InvalidRequestError, Runtime
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIImageChunk,
    GenAIRequest,
    Modality,
)
from max.experimental.cascade.interfaces.pipeline import GenAIPipeline
from max.experimental.cascade.pipelines.chat_parser import (
    ChatParserConfig,
    ChatParserWorker,
)
from max.experimental.cascade.workers.format_spec_parser import (
    FormatSpecParser,
    carries_format_spec,
)
from max.experimental.cascade.workers.max_model_worker import make_model_worker
from max.experimental.cascade.workers.max_tokenizer import (
    HFTokenizerOptions,
    make_tokenizer_worker,
    takes_images,
)
from max.experimental.cascade.workers.model_worker import (
    ModelWorker,
    TokenStreamItem,
)
from max.experimental.cascade.workers.tokenizer_worker import (
    Int32Array,
    TokenizerWorker,
)
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.pipeline_runtime_config import DISABLE_PARSER_SENTINEL
from max.pipelines.lib.reasoning import create as create_reasoning_parser
from max.pipelines.lib.reasoning import get_parser_cls as reasoning_parser_cls
from max.pipelines.lib.registry import (
    PIPELINE_REGISTRY,
    _retrieve_chat_template,
)
from max.pipelines.lib.tokenizer import convert_token_to_id
from max.pipelines.modeling.types import ReasoningParser

if TYPE_CHECKING:
    from max.serve.config import Settings


def chat_parser_config(config: PipelineConfig) -> ChatParserConfig:
    """Derive a model's response format from its resolved pipeline config.

    ``runtime.tool_parser`` and ``runtime.reasoning_parser`` are already
    populated during config resolution, falling back to the architecture's
    declared defaults, so everything needed to parse the model's output is on
    the config by the time a pipeline is built.

    MAX Serve splits reasoning in the token domain; the cascade parser worker
    runs after detokenization and needs the same region as text, which it takes
    from the delimiters the named :class:`ReasoningParser` declares, or from
    its patterns for a delimiter that is not one fixed string.

    A parser that declares neither delimiter has no text form, so reasoning
    stays in the assistant's content -- the same output MAX Serve produces for
    a model with reasoning parsing disabled.

    Raises:
        ValueError: If the named reasoning parser declares one delimiter but
            not the other. A span needs both ends, so half a declaration
            cannot be honored either way.
    """
    reasoning_start: str | None = None
    reasoning_end: str | None = None
    drop: str | None = None
    parser_name = config.runtime.reasoning_parser
    if parser_name and (parser_cls := reasoning_parser_cls(parser_name)):
        reasoning_start = parser_cls.REASONING_START
        reasoning_end = parser_cls.REASONING_END
        # Gemma 4 opens its block with ``<|channel>thought\n``, and its
        # parser drops the text after the token as part of the opener.
        if reasoning_start is not None:
            reasoning_start = (
                parser_cls.REASONING_START_PATTERN
                or regex.escape(
                    reasoning_start
                    + getattr(parser_cls, "reasoning_prefix", "")
                )
            )
        if reasoning_end is not None:
            reasoning_end = parser_cls.REASONING_END_PATTERN or regex.escape(
                reasoning_end
            )
        drop = parser_cls.DROP_PATTERN
        if (reasoning_start is None) != (reasoning_end is None):
            raise ValueError(
                f"Reasoning parser {parser_name!r} declares "
                f"REASONING_START={reasoning_start!r} and "
                f"REASONING_END={reasoning_end!r}: declare both delimiters or "
                f"neither. Fix {parser_cls.__name__}, or pass "
                f"--reasoning-parser={DISABLE_PARSER_SENTINEL} to serve "
                "without reasoning parsing."
            )

    return ChatParserConfig(
        reasoning_start=reasoning_start,
        reasoning_end=reasoning_end,
        drop=drop,
        tool_parser=config.runtime.tool_parser,
    )


def _image_bytes(req: GenAIRequest) -> list[bytes]:
    """The bytes of the request's images, in message order.

    That is the order the tokenizer writes their markers in, which the Mach
    model worker pairs them with.

    Raises:
        InvalidRequestError: If an image carries a URL rather than its bytes.
    """
    images: list[bytes] = []
    for message in req.messages:
        for part in message.content:
            if isinstance(part, GenAIImageChunk):
                if part.data is None:
                    raise InvalidRequestError(
                        "This pipeline takes an image's bytes, not its URL."
                    )
                images.append(part.data)
    return images


class CommonTextGenPipeline(GenAIPipeline):
    """Cascade pipeline chaining tokenizer, model worker, and response parser."""

    def __init__(
        self,
        config: PipelineConfig,
        tokenizer_impl: str | type[TokenizerWorker] | None = None,
        model_worker_impl: str | type[ModelWorker] | None = None,
        settings: Settings | None = None,
        mach_artifact: Path | None = None,
    ) -> None:
        """Builds the pipeline for *config*.

        Args:
            config: Fully-specified ``PipelineConfig``. Its ``model_path``
                seeds the tokenizer worker and the whole config drives the
                model worker.
            tokenizer_impl: The ``TokenizerWorker`` subclass to construct,
                as the class or as a ``"module.path:ClassName"`` import path,
                or ``None`` to pick per model (see
                :func:`make_tokenizer_worker`).
            model_worker_impl: The ``ModelWorker`` subclass to construct, as
                the class or as a ``"module.path:ClassName"`` import path, or
                ``None`` to use the MAX Serve model worker.
            settings: The server settings the model worker reads for queue
                caps, heartbeat, and telemetry. ``None`` builds them from the
                environment.
            mach_artifact: The pipeline artifact the Mach model worker boots,
                when *model_worker_impl* is the Mach model worker.
        """
        self.tokenizer = make_tokenizer_worker(
            config.model.model_path,
            tokenizer_impl,
            config.sampling.tool_call_policy,
            mach_artifact,
            HFTokenizerOptions(
                revision=config.model.huggingface_model_revision,
                trust_remote_code=config.model.trust_remote_code,
                chat_template=_retrieve_chat_template(
                    config.model.chat_template
                ),
            ),
        )
        self.model = make_model_worker(
            config, model_worker_impl, settings, mach_artifact
        )
        self._takes_images = takes_images(mach_artifact)
        self._config = config
        self._parser_config = chat_parser_config(config)
        # The model's reasoning parser and the ids of its opening and closing
        # delimiters, built at deploy, since a parser's constructor is async.
        self._reasoning: (
            tuple[ReasoningParser, int | None, int | None] | None
        ) = None
        # The special tokens the detokenizer drops. ``None`` drops them all.
        self._skipped_special_ids: list[int] | None = None
        self.parser = ChatParserWorker(self._parser_config)
        # A chat request to Mach is planned and its output read with the
        # artifact's FormatSpec document, as the orchestrator in front of
        # Mach plans and reads it. Without one, the Python parsers the config
        # names read the detokenized text, and nothing is enforced.
        self.format_parser = (
            FormatSpecParser(
                config.model.model_path,
                mach_artifact,
                config.sampling.tool_call_policy,
                config.sampling.response_format_policy,
            )
            if mach_artifact is not None and carries_format_spec(mach_artifact)
            else None
        )
        self.plans_constraints = self.format_parser is not None

    async def deploy(self, runtime: Runtime) -> None:
        """Deploys the workers and builds the model's reasoning parser.

        The parser decides from the prompt whether a reply starts in
        reasoning, as it does on the standard server, from the model's own
        tokenizer. The FormatSpec document decides that on its own path, but
        a raw completion takes the text parsers on every pipeline.
        """
        await super().deploy(runtime)
        name = self._config.runtime.reasoning_parser
        parser_cls = reasoning_parser_cls(name) if name else None
        start = parser_cls.REASONING_START if parser_cls else None
        end = parser_cls.REASONING_END if parser_cls else None
        if name and start and end:
            tokenizer = PIPELINE_REGISTRY.retrieve_tokenizer(self._config)
            self._reasoning = (
                await create_reasoning_parser(name, tokenizer),
                await convert_token_to_id(tokenizer, start),
                await convert_token_to_id(tokenizer, end),
            )
            # A tokenizer that keeps the special tokens its tool parser reads
            # says which it drops, as Gemma 4's does. The text parser also
            # reads the reasoning delimiters.
            skipped = getattr(tokenizer, "skipped_special_token_ids", None)
            if skipped is not None:
                self._skipped_special_ids = sorted(
                    set(skipped) - set(self._reasoning[1:])
                )

    def supported_input_modalities(self) -> set[Modality]:
        """Accept text prompts, and images for a Mach vision artifact."""
        if self._takes_images:
            return {Modality.TEXT, Modality.IMAGE}
        return {Modality.TEXT}

    def supported_output_modalities(self) -> set[Modality]:
        """Emit assistant text, reasoning, and tool calls."""
        return {Modality.TEXT}

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        """Tokenize, decode, detokenize, and parse a request end to end.

        The orchestrator only *wires stages together*: each worker's output
        handle is passed straight to the next worker, so tokens and text flow
        worker-to-worker (a ``ResultIter`` carries a runtime handle to the
        upstream worker) and the orchestrator never sits in the middle of every
        token doing per-chunk RPCs.
        """
        images = _image_bytes(req)
        if images and not self._takes_images:
            raise InvalidRequestError("This pipeline takes text only.")
        constraints = None
        if self.format_parser is not None and req.prompt is None:
            constraints = req.constraints_json
            if constraints is None:
                raise ValueError(
                    "This pipeline plans a chat request's constraints from "
                    "GenAIRequest.constraints_json, which the request does "
                    "not set."
                )
        if isinstance(req.prompt, list):
            token_array = np.asarray(req.prompt, dtype=np.int32)
        else:
            if req.prompt is not None:
                encode_prompt = getattr(self.tokenizer, "encode_prompt", None)
                if encode_prompt is None:
                    raise ValueError(
                        "This tokenizer does not accept raw completion prompts."
                    )
                tokens = await encode_prompt(req.prompt)
            else:
                encode_with_tools = (
                    getattr(self.tokenizer, "encode_with_tools", None)
                    if req.tools_enabled
                    else None
                )
                if encode_with_tools is not None:
                    tokens = await encode_with_tools(
                        req.messages, req.tools, req.chat_template_kwargs
                    )
                else:
                    tokens = await self.tokenizer.encode(
                        req.messages, req.chat_template_kwargs
                    )
            # Materialize the prompt once: the parser reports its length as the
            # prompt-token usage, and the decode request can carry the array.
            token_array = await tokens
        options = req.text.model_copy(update={"stop": None})
        plan = None
        if self.format_parser is not None and constraints is not None:
            plan = await (
                await self.format_parser.plan(constraints, token_array)
            )
            # The plan's grammar holds the response_format, so the engine
            # takes the one in its place.
            options = options.model_copy(
                update={"response_format": None, "grammar": plan["grammar"]}
            )
        # The model worker ends the response at the request's stop tokens, so
        # its stream goes to the detokenizer or parser as it is: on the Rust
        # runtime, as a handle that never passes through Python.
        gen_tokens: AsyncIterable[TokenStreamItem]
        if images:
            # Only the Mach model worker takes images, as a third argument.
            decode: Callable[..., Awaitable[AsyncIterable[TokenStreamItem]]] = (
                self.model.decode
            )
            gen_tokens = await decode(options, token_array, images)
        else:
            gen_tokens = await self.model.decode(options, token_array)
        if self.format_parser is not None and plan is not None:
            return await self.format_parser.parse_stream(
                gen_tokens, token_array, plan["parser"]
            )
        text = await self.tokenizer.decode_stream(
            gen_tokens, self._skipped_special_ids
        )
        return await self.parser.parse_stream(
            text,
            req.tools,
            req.tool_choice,
            req.text.stop,
            int(token_array.shape[0]),
            self._starts_in_reasoning(req, token_array),
        )

    def _starts_in_reasoning(
        self, req: GenAIRequest, prompt: Int32Array
    ) -> bool:
        """Whether the prompt leaves a reasoning region open for the reply.

        The model's reasoning parser decides, but a parser may also predict
        reasoning the model has yet to open, as Gemma 4 does from its
        ``<|think|>`` hint. The text parser finds an opener the model writes,
        so when the delimiters are single tokens, only one the prompt leaves
        open starts the reply in reasoning. Kimi K3's are several tokens, and
        its parser reads them itself. A raw completion prompt is not a
        rendered template, so it never does.
        """
        if req.prompt is not None or self._reasoning is None:
            return False
        parser, opener, closer = self._reasoning
        ids = prompt.tolist()
        if opener is not None and closer is not None:
            last = next(
                (i for i in reversed(ids) if i in (opener, closer)), None
            )
            if last != opener:
                return False
        # Every request shares the parser, so clear what the last one left.
        parser.reset()
        return parser.will_reason_after_prompt(ids)
