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

"""Benchmark configuration classes with inheritance structure for MAX benchmarks."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from cyclopts import Parameter
from max.config import ConfigFileModel
from openai.types.chat import ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import (
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from .backend_names import Backend
from .datasets import (
    DistributionParameter,
    TurnSelector,
)
from .datasets.image_augmentation import DEFAULT_IMAGE_REUSE_POOL_SIZE
from .goodput import GoodputTargets, goodput_tokens
from .tasks import (
    PIXEL_GENERATION_TASKS,
    VIDEO_GENERATION_TASKS,
    BenchmarkTask,
)
from .utils import int_or_none, parse_comma_separated
from .video_schema import VideoRequestSchema, get_video_request_schema

logger = logging.getLogger(__name__)

# Options renamed in place. The old names keep working, with a warning, so
# existing scripts and workload files keep their meaning.
_RENAMED_OPTIONS: Mapping[str, str] = {
    "warmup_to_steady_state": "warmup_multiturn",
}


def current_option_name(name: str) -> str:
    """Returns the current name of an option, warning if ``name`` is an old one.

    Args:
        name: An option name, in snake_case or kebab-case.

    Returns:
        The option's current name, in the same case as ``name``, or ``name``
        itself when it was never renamed.
    """
    new_name = _RENAMED_OPTIONS.get(name.replace("-", "_"))
    if new_name is None:
        return name
    if "-" in name:
        new_name = new_name.replace("_", "-")
    logger.warning(
        "Option '%s' is deprecated; use '%s' instead.", name, new_name
    )
    return new_name


@contextlib.contextmanager
def deprecated_env_vars_renamed(prefix: str) -> Generator[None]:
    """Exposes renamed options' old environment variables under their new names.

    The copies exist only inside the ``with`` block, so each parse sees the
    current environment and nothing leaks into later parses or child
    processes. A variable already set under the new name wins over the old
    one.

    Args:
        prefix: The prefix the CLI reads environment variables under, such as
            ``MODULAR_``.
    """
    added: list[str] = []
    for old_name, new_name in _RENAMED_OPTIONS.items():
        old_var = f"{prefix}{old_name.upper()}"
        if old_var not in os.environ:
            continue
        new_var = f"{prefix}{new_name.upper()}"
        logger.warning(
            "Environment variable %s is deprecated; use %s instead.",
            old_var,
            new_var,
        )
        if new_var not in os.environ:
            os.environ[new_var] = os.environ[old_var]
            added.append(new_var)
    try:
        yield
    finally:
        for var in added:
            os.environ.pop(var, None)


# Fixed default seed for the workload generator and request sampling. Scheduled
# and repeated benchmark runs pin this so run-to-run deltas reflect the change
# under test rather than workload-draw variance. Pass ``--seed none`` (or
# ``seed: null`` in YAML) to draw a fresh random seed instead.
DEFAULT_BENCHMARK_SEED = 0x5EED  # spells "SEED" (= 24301)

Endpoint = Literal[
    "/v1/completions",
    "/v1/chat/completions",
    "/v2/models/ensemble/generate_stream",
    "/v1/responses",
    "/v1/images/generations",
    "/v1/videos/sync",
    "/v1/videos",
]

CACHE_RESET_ENDPOINT_MAP: Mapping[Backend, str] = {
    "atom": "/reset_prefix_cache",
    "atom-chat": "/reset_prefix_cache",
    "mach": "/reset_prefix_cache",
    "modular": "/reset_prefix_cache",
    "modular-chat": "/reset_prefix_cache",
    "vllm": "/reset_prefix_cache",
    "vllm-chat": "/reset_prefix_cache",
    "sglang": "/flush_cache",
    "sglang-chat": "/flush_cache",
    "tokenspeed": "/flush_cache",
    "tokenspeed-chat": "/flush_cache",
}

# Default endpoint per backend for pixel generation tasks.
# Backends not listed here do not support pixel generation.
# NOTE: Each endpoint value here is coupled to a specific request driver in
# get_request_driver_class() in request.py. Adding a new backend that reuses
# an existing endpoint will route to that endpoint's existing driver.
PIXEL_GEN_DEFAULT_ENDPOINT: Mapping[Backend, Endpoint] = {
    "modular": "/v1/responses",
    "modular-chat": "/v1/responses",
    "mcloud": "/v1/responses",
    "sglang": "/v1/images/generations",
    "sglang-chat": "/v1/images/generations",
    "vllm": "/v1/chat/completions",
    "vllm-chat": "/v1/chat/completions",
}

# Image-only defaults must not make unsupported video requests select an
# image driver. Video backends can still supply a registered schema.
IMAGE_ONLY_GEN_DEFAULT_ENDPOINT: Mapping[Backend, Endpoint] = {
    "mach": "/v1/responses",
    # TRT-LLM edits images through /v1/images/edits, which no driver sends.
    "trtllm": "/v1/images/generations",
    "trtllm-chat": "/v1/images/generations",
}

# Override endpoint per backend for video tasks (text-to-video and
# image-to-video). For vllm-omni use the dedicated /v1/videos/sync endpoint.
VIDEO_GEN_DEFAULT_ENDPOINT: Mapping[Backend, Endpoint] = {
    "mach": "/v1/responses",
    "vllm": "/v1/videos/sync",
    "vllm-chat": "/v1/videos/sync",
    "sglang": "/v1/videos",
    "sglang-chat": "/v1/videos",
    "trtllm": "/v1/videos",
    "trtllm-chat": "/v1/videos",
}

# Valid endpoints for pixel generation tasks (union of all backend defaults).
PIXEL_GENERATION_ENDPOINTS: frozenset[Endpoint] = frozenset(
    set(PIXEL_GEN_DEFAULT_ENDPOINT.values())
    | set(IMAGE_ONLY_GEN_DEFAULT_ENDPOINT.values())
    | set(VIDEO_GEN_DEFAULT_ENDPOINT.values())
)

# Endpoints whose request drivers actually put input images on the wire.
# Mixing images into a workload aimed anywhere else would inflate num_tokens
# and --dry-run image stats for content the server never receives.
IMAGE_MIXING_ENDPOINTS: frozenset[Endpoint] = frozenset(
    {"/v1/chat/completions"}
)


def get_pixel_gen_endpoint(
    backend: Backend,
    task: BenchmarkTask,
    video_request_schema: VideoRequestSchema = "default",
) -> Endpoint:
    """Returns the video schema's endpoint before the backend defaults."""
    if task in VIDEO_GENERATION_TASKS:
        schema = get_video_request_schema(video_request_schema)
        if (
            schema is not None
            and (endpoint := schema.endpoint(backend)) is not None
        ):
            return endpoint
        if backend in VIDEO_GEN_DEFAULT_ENDPOINT:
            return VIDEO_GEN_DEFAULT_ENDPOINT[backend]
    elif task == "text-to-image" and backend in IMAGE_ONLY_GEN_DEFAULT_ENDPOINT:
        return IMAGE_ONLY_GEN_DEFAULT_ENDPOINT[backend]
    if backend in PIXEL_GEN_DEFAULT_ENDPOINT:
        return PIXEL_GEN_DEFAULT_ENDPOINT[backend]
    raise ValueError(
        f"Backend {backend!r} does not have a default"
        " pixel-generation endpoint."
    )


class SamplingConfig(ConfigFileModel):
    """Configuration class for sampling options."""

    temperature: float | None = Field(default=None)
    """Sampling temperature. Default: None (use model / pipeline defaults)."""

    thinking_temperature: float | None = Field(default=None)
    """Sampling temperature override for tokens inside a ``<think>...</think>``
    block. MAX-only OpenAI extension; other backends will ignore or reject
    the field. Default: None (request omits the field)."""

    top_p: float | None = Field(default=None)
    """Nucleus sampling cumulative probability threshold. Default: None (use defaults)."""

    top_k: int | None = Field(default=None)
    """Limits the sampling to the K most probable tokens. Default: None (no sampling)."""


class BaseBenchmarkConfig(ConfigFileModel):
    """Base configuration class containing parameters common to all benchmark types.

    This class contains the core parameters that are shared across all benchmark types:
    - Model and tokenizer configuration
    - Basic dataset configuration
    - Common workload parameters
    - Basic output control
    - Result saving configuration
    - Common control flags
    """

    section_name: str | None = Field(default="benchmark_config", exclude=True)
    """Default section name for benchmark config files.

    Overrides ConfigFileModel's default to automatically extract the
    ``benchmark_config`` section when loading YAML config files."""

    # Model and tokenizer configuration (common to all benchmarks)
    model: str | None = Field(
        default=None,
        description="Name of the model. Required when running benchmark.",
    )

    tokenizer: str | None = Field(
        default=None,
        description="Name or path of the tokenizer, if not using the default tokenizer.",
    )

    tokenizer_local_files_only: bool = Field(
        default=False,
        description=(
            "Load the tokenizer from the local HF cache only. Set this for a"
            " checkpoint the Hub will not serve this caller, where the remote"
            " chat-template probe fails instead of degrading."
        ),
    )

    tokenizer_revision: str | None = Field(
        default=None,
        description=(
            "Commit revision to load the tokenizer at. Set this for a"
            " checkpoint whose revision cannot be looked up on the Hub (a"
            " private repo, or one staged into the cache with no branch ref),"
            " where the default lookup returns nothing and the load falls back"
            " to ``main``."
        ),
    )

    model_max_length: int | None = Field(
        default=None,
        description="Override for tokenizer max length. Needed if server has a lower max length than the tokenizer.",
    )

    trust_remote_code: bool = Field(
        default=False,
        description="Trust remote code from huggingface.",
    )

    # Dataset configuration (common across all benchmark types)
    dataset_name: str = Field(
        default="sharegpt",
        description="Name of the dataset to benchmark on.",
    )

    dataset_path: str | None = Field(
        default=None,
        description="Path to the dataset.",
    )

    # Basic workload parameters
    num_prompts: int | None = Field(
        default=None,
        description="Number of prompts to process.",
    )

    seed: int | None = Field(
        default=DEFAULT_BENCHMARK_SEED,
        description=(
            "Random seed for the workload generator and request sampling. "
            "Defaults to a fixed value so repeated and scheduled runs are "
            "reproducible and run-to-run deltas reflect the change under test "
            "rather than workload-draw variance. Pass ``--seed none`` (or "
            "``seed: null`` in YAML) to draw a fresh random seed instead; the "
            "drawn seed is logged and recorded with the results so the run "
            "stays reproducible after the fact."
        ),
    )

    # Control flags
    disable_tqdm: bool = Field(
        default=False,
        description="Specify to disable tqdm progress bar.",
    )

    print_inputs_and_outputs: bool = Field(
        default=False,
        description="Print all input and outputs to console.",
    )

    verbose: bool = Field(
        default=False,
        description="Enable detailed DEBUG logging.",
    )

    @field_validator("seed", mode="before")
    @classmethod
    def _parse_seed_cli_string(cls, value: object) -> object:
        """Map the CLI/YAML string ``none`` to ``None`` (draw a random seed)."""
        if isinstance(value, str):
            return int_or_none(value)
        return value


# response_format and tools are typed as plain JSON containers because
# cyclopts cannot take a union of TypedDicts as a flag; their validators check
# the OpenAI shapes with these.
_RESPONSE_FORMAT_ADAPTER: TypeAdapter[ResponseFormat] = TypeAdapter(
    ResponseFormat
)
_TOOLS_ADAPTER: TypeAdapter[list[ChatCompletionToolParam]] = TypeAdapter(
    list[ChatCompletionToolParam]
)


def _json_from_argument(value: object, field: str, inline_start: str) -> object:
    """Resolve one argument into parsed JSON, from any of its spellings.

    A string is inline JSON when it starts with ``inline_start``, and
    otherwise a path to a JSON/YAML file.
    Anything else is already parsed, as from a config or workload YAML, and
    passes through for the field's type to check.

    Args:
        value: The raw argument.
        field: The field's name, for error messages.
        inline_start: The character an inline value starts with.

    Returns:
        The parsed value.

    Raises:
        ValueError: If the string is neither inline JSON nor a readable
            file, or the content fails to parse or is empty.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.startswith(inline_start):
        source, origin = text, "inline JSON"
    else:
        path = Path(text)
        try:
            source = path.read_text()
        except OSError as e:
            raise ValueError(
                f"{field} {text!r} is not a readable file path; an inline "
                f"value must start with {inline_start!r}: {e}"
            ) from e
        origin = f"file {str(path)!r}"
    try:
        parsed = yaml.safe_load(source)
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse {field} ({origin}): {e}") from e
    # An empty or null-only file loads as None, which would silently unset
    # the field.
    if parsed is None:
        raise ValueError(f"{field} ({origin}) is empty.")
    return parsed


class BaseServingBenchmarkConfig(BaseBenchmarkConfig):
    """Fields shared by every serving-style benchmark.

    Sits between :class:`BaseBenchmarkConfig` and the concrete
    :class:`ServingBenchmarkConfig` class. Holds fields whose type and default
    align across serving codepaths so downstream configs can opt into shared
    behavior without per-codepath overrides.
    """

    burstiness: float = Field(
        default=1.0,
        description="Burstiness factor (1.0 = Poisson process).",
        json_schema_extra={"group": "Traffic Control"},
    )

    skip_test_prompt: bool = Field(
        default=False,
        description="Skip the test prompt. Useful when doing external profiling.",
        json_schema_extra={"group": "Control Flags"},
    )

    collect_gpu_stats: bool = Field(
        default=True,
        description="Enable GPU stats collection (NVIDIA only).",
        json_schema_extra={"group": "Control Flags"},
    )

    lora_paths: list[str] = Field(
        default_factory=list,
        description="Paths to existing LoRA adapters. Format: 'path' or 'name=path'.",
        json_schema_extra={"group": "LoRA Configuration"},
    )

    lora_uniform_traffic_ratio: float = Field(
        default=0.0,
        description=(
            "Probability of selecting any LoRA uniformly at random (vs base model). "
            "Only used when per_lora_traffic_ratio is not specified. Range: 0.0-1.0."
        ),
        json_schema_extra={"group": "LoRA Configuration"},
    )

    per_lora_traffic_ratio: list[float] = Field(
        default_factory=list,
        description=(
            "Traffic percentages for each LoRA adapter in the benchmark. "
            "Must have same length as lora_paths. Sum must not exceed 1.0. "
            "Remainder goes to base model requests. "
            "If specified, overrides lora_uniform_traffic_ratio."
        ),
        json_schema_extra={"group": "LoRA Configuration"},
    )


class ServingBenchmarkConfig(BaseServingBenchmarkConfig):
    """Configuration class for serving benchmarks (benchmark_serving.py).

    Inherits shared serving fields (burstiness, LoRA traffic, GPU stats,
    skip_test_prompt) from :class:`BaseServingBenchmarkConfig` and adds
    serving-specific parameters:

    - Backend and API configuration
    - Request configuration (concurrency, sweeps)
    - Traffic control (request rate, TTFT)
    - Chat session configuration
    - Serving-specific dataset parameters
    - CPU and server stats collection
    """

    # TODO(MXTOOLS-166): The validate_assignment here is only because workload
    # YAMLs are not themselves parsed with Pydantic, and when we set fields via
    # _apply_workload_to_config, we rely on re-running the validators.
    # Workload YAMLs should probably be parsed with Pydantic too, and then
    # values need not be re-validated, and validate_assignment can be removed.
    model_config = ConfigDict(strict=False, validate_assignment=True)

    @classmethod
    def _current_field_name(cls, key: str) -> str:
        return current_option_name(key)

    @classmethod
    def load_config_file(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Loads the config file, then maps renamed options to their new names.

        Args:
            data: The options given directly, which may name a config file.

        Returns:
            The merged options, keyed by current field names.
        """
        data = super().load_config_file(data)
        return {current_option_name(k): v for k, v in data.items()}

    # Backend and API configuration (serving-specific)
    backend: Backend = Field(
        default="modular",
        description="Backend to use for benchmarking. Choices: atom, atom-chat, mach, mcloud, modular, modular-chat, sglang, sglang-chat, tokenspeed, tokenspeed-chat, trtllm, trtllm-chat, vllm, vllm-chat",
        json_schema_extra={
            "group": "Backend and API Configuration",
            "group_description": "Configuration for backend selection and API endpoints",
        },
    )

    base_url: str | None = Field(
        default=None,
        description="Server or API base url if not using http host and port.",
        json_schema_extra={"group": "Backend and API Configuration"},
    )

    host: str = Field(
        default="localhost",
        description="Server host.",
        json_schema_extra={"group": "Backend and API Configuration"},
    )

    port: int = Field(
        default=8000,
        description="Server port.",
        json_schema_extra={"group": "Backend and API Configuration"},
    )

    endpoint: Endpoint = Field(
        default="/v1/chat/completions",
        description="API endpoint. Choices: /v1/completions, /v1/chat/completions, /v1/responses, /v1/images/generations, /v2/models/ensemble/generate_stream. For pixel generation tasks, auto-selected from backend if not specified.",
        json_schema_extra={"group": "Backend and API Configuration"},
    )

    benchmark_task: BenchmarkTask = Field(
        default="text-generation",
        description="Benchmark task type. Choices: text-generation, text-to-image, image-to-image, text-to-video, image-to-video",
        json_schema_extra={"group": "Backend and API Configuration"},
    )

    num_gpus: int | None = Field(
        default=None,
        # The value divides total throughput, so anything non-positive would
        # surface as a zero or negative per-GPU figure instead of failing at
        # the config boundary.
        gt=0,
        description=(
            "Number of GPUs the target server uses. The sweep harness sets"
            " this from the backend's parallel sizes; set it manually when"
            " benchmarking an external endpoint so per-GPU throughput is"
            " reported."
        ),
        json_schema_extra={"group": "Backend and API Configuration"},
    )

    # Request configuration (serving-specific)
    max_concurrency: Sequence[int | None] = Field(
        default=[None],
        description=(
            "Maximum concurrent requests per sweep step. Parsed from a single "
            "value or comma-separated string (e.g. ``1,none,8``); ``none`` means "
            "unbounded."
        ),
        json_schema_extra={
            "group": "Request Configuration",
            "group_description": "Parameters controlling request concurrency and processing",
        },
    )

    lora: str | None = Field(
        default=None,
        description="Optional LoRA name.",
        json_schema_extra={"group": "Request Configuration"},
    )

    max_concurrent_conversations: int | None = Field(
        default=None,
        description=(
            "Maximum conversation workers active at once for KV-cache stress "
            "benchmarking. When set, runs run_kv_cache_stress_benchmark "
            "instead of run_multiturn_benchmark: each worker drives one chat "
            "session to completion before picking up the next, keeping all "
            "session KV caches resident simultaneously. "
            "--max-concurrency caps in-flight turn requests and must be <= "
            "--max-concurrent-conversations to stress the server's KV-cache: "
            "more open sessions than active turns grows the footprint and "
            "increases the likelihood of offloading or dropping pre-computed "
            "historical KV data."
        ),
        json_schema_extra={"group": "Request Configuration"},
    )

    kv_block_size: int = Field(
        default=128,
        description=(
            "KV cache block (page) size in tokens, used to block-align the "
            "per-turn cache retention metric. Should match the server's "
            "--kv-cache-page-size so retention reflects true block-aligned "
            "cache reuse."
        ),
        json_schema_extra={"group": "Request Configuration"},
    )

    # Workload configuration (serving-specific)
    max_benchmark_duration_s: int | None = Field(
        default=None,
        description="Maximum benchmark duration in seconds.",
        json_schema_extra={
            "group": "Workload Configuration",
            "group_description": "Parameters controlling benchmark duration and workload characteristics",
        },
    )

    num_chat_sessions: int | None = Field(
        default=None,
        description="Number of multiturn chat sessions.",
        json_schema_extra={"group": "Workload Configuration"},
    )

    delay_between_chat_turns: DistributionParameter | None = Field(
        default=None,
        description=(
            "Delay between chat turns in milliseconds. Accepts a float or int for a constant delay, "
            "or a distribution string: 'N(mean,std)' for normal, 'U(lower,upper)' for continuous uniform, "
            "'DU(lower,upper)' for discrete uniform, 'G(shape,scale)' for gamma, or 'LN(mean,std)' for log-normal."
        ),
        json_schema_extra={"group": "Workload Configuration"},
    )

    force_unique_runs: bool = Field(
        default=False,
        description=(
            "Prepend a single run-level UUID prefix to every prompt in this run. "
            "All requests in the same run share the same prefix, preserving "
            "within-run system-prompt prefix caching while preventing KV-cache "
            "reuse across benchmark runs."
        ),
        json_schema_extra={"group": "Workload Configuration"},
    )

    # Output control (serving-specific extensions)
    output_lengths: str | int | None = Field(
        default=None,
        description="Path to YAML file with output lengths or int.",
        json_schema_extra={
            "group": "Output Control",
            "group_description": "Parameters controlling output generation and sampling",
        },
    )

    max_output_len: int | None = Field(
        default=None,
        gt=0,
        description="Maximum output length per request.",
        json_schema_extra={"group": "Output Control"},
    )

    disable_ignore_eos: bool = Field(
        default=False,
        description=(
            "Let requests stop at EOS. By default requests ignore EOS and "
            "generate their full target length, so every backend generates "
            "the same number of tokens. With this flag the target length only "
            "caps generation, which speculative decoding needs: a drafter "
            "cannot predict tokens past a forced EOS. Matches SGLang's "
            "--disable-ignore-eos."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    temperature: float | None = Field(
        default=None,
        description="Temperature for sampling.",
        json_schema_extra={"group": "Output Control"},
    )

    thinking_temperature: float | None = Field(
        default=None,
        description=(
            "Temperature override for tokens inside a ``<think>...</think>`` "
            "block. MAX-only OpenAI extension; other backends will ignore or "
            "reject the field."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    top_p: float | None = Field(
        default=None,
        description="Top-p for sampling.",
        json_schema_extra={"group": "Output Control"},
    )

    top_k: int | None = Field(
        default=None,
        description="Top-k for sampling.",
        json_schema_extra={"group": "Output Control"},
    )

    # accepts_keys=False for the same reason extra_body needs it.
    response_format: Annotated[
        dict[str, Any] | None, Parameter(accepts_keys=False)
    ] = Field(
        default=None,
        description=(
            "JSON response format for structured output. Can be a JSON string, "
            "or a path to a JSON/YAML file ('path/to/schema.json'); in a "
            "--workload-config YAML, a relative path resolves against the "
            "YAML's directory, or the cwd when nothing is there. "
            'Example: \'{"type": "json_schema", "json_schema": {...}}\'. '
            "Applied to the share of traffic --response-format-fraction "
            "selects, except chat-judge workloads, whose driver builds its "
            "own requests. Constrained requests run without ignore_eos, so a "
            "drawn output length caps them rather than pinning them."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    response_format_fraction: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction (0.0-1.0) of requests (single-turn) or of eligible user "
            "turns (multi-turn) that --response-format constrains. Drawn per "
            "request/turn, so at the default --response-format-turn every it "
            "lands directly on the share of requests that set response_format "
            "-- the quantity production reports. 'first' and 'last' narrow "
            "eligibility to one turn per session, so the realized request "
            "share is correspondingly lower. Defaults to 1.0, so "
            "--response-format alone still constrains everything."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    response_format_turn: TurnSelector = Field(
        default="every",
        description=(
            "Which user turns of a multi-turn chat session "
            "--response-format-fraction may constrain: 'every', 'first', or "
            "'last'. Ignored for single-turn requests."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    tools: Annotated[
        list[dict[str, Any]] | None,
        Parameter(accepts_keys=False),
    ] = Field(
        default=None,
        description=(
            "OpenAI chat-completions tool definitions to send, as a JSON list "
            "or a path to a JSON/YAML file ('path/to/tools.json'); in a "
            "--workload-config YAML, a relative path resolves against the "
            "YAML's directory, or the cwd when nothing is there. Applied to "
            "the share "
            "of traffic --tools-fraction selects, except chat-judge "
            "workloads, whose driver builds its own requests, and requests "
            "whose dataset already attached tools. The rendered definitions "
            "are carved out of a chat session's first turn or a single-turn "
            "string prompt, so the drawn input length still describes the "
            "whole prompt. Unrelated to --agentic-tool-profiles, which shapes "
            "agent-loop load and sends no tools."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    tools_fraction: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction (0.0-1.0) of requests (single-turn) or of chat sessions "
            "(multi-turn) that carry --tools. A selected session carries them "
            "on every turn, as a real agent does, so the realized request "
            "share tracks the fraction but is weighted by session length. "
            "Defaults to 1.0, so --tools alone applies to everything."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    tools_count: DistributionParameter | None = Field(
        default=None,
        description=(
            "Distribution of the number of tools each tool-bearing request or "
            "chat session sends, drawn once per session, for example "
            "'Cat(8:0.1, 23:0.5, 40:0.4)'. A session that draws k sends the "
            "first k tools of --tools on every turn, so sessions with equal "
            "counts share one block. Must be a constant, Cat, DU or U "
            "distribution within [1, number of tools]. U draws are rounded, so "
            "its two end values come up half as often; use DU for an even "
            "spread. Requires --tools. Unset sends the whole list."
        ),
        json_schema_extra={"group": "Output Control"},
    )

    # cyclopts wants scalar key=value pairs by default and can't take a single
    # nested-JSON object or file path as one value. accepts_keys=False passes
    # the raw token through for the validator to parse.
    extra_body: Annotated[dict[str, Any], Parameter(accepts_keys=False)] = (
        Field(
            default_factory=dict,
            description=(
                "Extra top-level fields to add to every text-generation request "
                "body, for fields without a dedicated flag (e.g. stop, "
                "chat_template_kwargs). On the CLI, pass an inline JSON object "
                '(e.g. \'{"stop": ["}"], "chat_template_kwargs": '
                '{"reasoning_effort": "low"}}\') or a path to a YAML/JSON file; '
                "it can also be set as a field in a --config-file YAML. Nested "
                "objects and "
                "arrays are kept verbatim. Applied after the dedicated flags "
                "(--temperature, --max-output-len, --response-format, etc.), so a "
                "key that collides with one overrides it (last-writer-wins, and "
                "the collision is logged). Currently applied only to "
                "text-generation requests (the chat/completions, completions, "
                "and TensorRT-LLM generate_stream endpoints); ignored for "
                "image/video generation tasks."
            ),
            json_schema_extra={"group": "Output Control"},
        )
    )

    # Image generation options (serving-specific)
    image_width: int | None = Field(
        default=None,
        description="Output image width in pixels for pixel generation.",
        json_schema_extra={"group": "Output Control"},
    )

    image_height: int | None = Field(
        default=None,
        description="Output image height in pixels for pixel generation.",
        json_schema_extra={"group": "Output Control"},
    )

    image_steps: int | None = Field(
        default=None,
        description="Number of denoising steps for pixel generation.",
        json_schema_extra={"group": "Output Control"},
    )

    image_guidance_scale: float | None = Field(
        default=None,
        description="Guidance scale for pixel generation.",
        json_schema_extra={"group": "Output Control"},
    )

    image_negative_prompt: str | None = Field(
        default=None,
        description="Negative prompt for pixel generation.",
        json_schema_extra={"group": "Output Control"},
    )

    image_seed: int | None = Field(
        default=None,
        description="Deterministic seed for pixel generation.",
        json_schema_extra={"group": "Output Control"},
    )

    num_frames: int | None = Field(
        default=None,
        description="Number of frames to generate. Required for text-to-video.",
        json_schema_extra={"group": "Output Control"},
    )

    video_request_schema: VideoRequestSchema = Field(
        default="default",
        description="Video body schema registered by the benchmark entrypoint.",
        json_schema_extra={"group": "Output Control"},
    )
    video_duration_seconds: int | None = Field(
        default=None,
        description="Clip length in seconds for a registered video schema.",
        json_schema_extra={"group": "Output Control"},
    )
    video_aspect_ratio: str | None = Field(
        default=None,
        description="Output aspect ratio for a registered video schema.",
        json_schema_extra={"group": "Output Control"},
    )
    video_short_edge: int | None = Field(
        default=None,
        description="Short edge in pixels for a registered video schema.",
        json_schema_extra={"group": "Output Control"},
    )
    keyframes: Literal["first-last"] | None = Field(
        default=None,
        description="Conditioning frames for a registered video schema.",
        json_schema_extra={"group": "Output Control"},
    )

    # Traffic control (serving-specific)
    request_rate: Sequence[float] = Field(
        default=[float("inf")],
        description=(
            "Requests per second per sweep step. Parsed from a single value or "
            "comma-separated string (use ``inf`` for unlimited)."
        ),
        json_schema_extra={
            "group": "Traffic Control",
            "group_description": "Parameters controlling request rate and traffic patterns",
        },
    )

    skip_first_n_requests: int | None = Field(
        default=None,
        description="Skip first N requests for measurements. Omit to auto-set to max_concurrency; pass 0 to disable.",
        json_schema_extra={"group": "Traffic Control"},
    )

    skip_last_n_requests: int | None = Field(
        default=None,
        description="Skip last N requests for measurements. Omit to auto-set to max_concurrency; pass 0 to disable.",
        json_schema_extra={"group": "Traffic Control"},
    )

    steady_state_filtering: bool = Field(
        default=True,
        description="Report metrics over every request in an auto-detected steady-state window. With --no-steady-state-filtering, report over every successful request instead (after manual filters such as --skip-first-n-requests and --skip-last-n-requests).",
        json_schema_extra={"group": "Traffic Control"},
    )

    chat_warmup_delay_ms: float = Field(
        default=0.0,
        description="Delay between starting chat sessions.",
        json_schema_extra={"group": "Traffic Control"},
    )

    ignore_first_turn_stats: bool = Field(
        default=False,
        description="Ignore the first turn statistics in multiturn chat sessions.",
        json_schema_extra={"group": "Traffic Control"},
    )

    use_session_id_as_cache_salt: bool = Field(
        default=False,
        description="Send each multi-turn chat session's id as the X-Cache-Salt header on every request in that session, so MAX Serve's per-session KV-cache isolation can be measured. Same salt across a session's turns; distinct salt per session. No-op against servers that ignore the header.",
        json_schema_extra={"group": "Traffic Control"},
    )

    strip_harmony_wire_tags: bool = Field(
        default=False,
        description="Multi-turn workloads only: remove Harmony wire tags such as <|channel|> from each response before it is sent back as history. A Harmony chat template rejects them in message text, so a response that echoes one would otherwise end its session with a 400. Only the replayed text changes, not what is measured.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_multiturn: bool = Field(
        default=True,
        description="Multi-turn workloads only: start each chat session at a randomized later turn, replaying its earlier turns as warmup, so the measured run begins with the turn mix of a long-running server. Disable to start every session at turn 0. Formerly --warmup-to-steady-state, which still works.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_count: int | None = Field(
        default=None,
        ge=1,
        description="Multi-turn workloads only: how many sessions --warmup-multiturn starts mid-conversation. This is a population, not a concurrency limit: a finite --request-rate derives it as ceil(rate x mean session lifetime), and an unpaced run uses --max-concurrent-conversations, else --max-concurrency. Set it to override either.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_oversample_factor: int = Field(
        default=8,
        description="Warmup-candidate pool multiplier (sessions per warmup slot). 0 disables length-biased warmup; 1 = uniform random turn warmup; >=2 = length-biased warmup.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_delay_biased: bool = Field(
        default=False,
        description="Bias warmup session/turn selection by inter-turn think time (sum of delays) instead of turn count. Requires delays to be configured; falls back to turn-based when none are present.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_delay_estimated_ttft_ms: float = Field(
        default=0.0,
        description="Estimated time-to-first-token in milliseconds per turn. When set (with --warmup-delay-biased), warmup weights each turn by its occupancy (estimated generation time + inter-turn delay) instead of delay alone, better matching steady state for high-TPOT / long-output workloads. It also lengthens a rate-paced run's pre-warm population, and since a workload YAML cannot set it, a YAML-driven run derives from think time alone and slightly under-warms. 0 = off.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_delay_estimated_tpot_ms: float = Field(
        default=0.0,
        description="Estimated time-per-output-token in milliseconds, used with --warmup-delay-estimated-ttft-ms to weight warmup by per-turn generation time (ttft + tpot * output_len). Only valid with --warmup-delay-biased. 0 = off.",
        json_schema_extra={"group": "Traffic Control"},
    )

    warmup_concurrency: int = Field(
        default=128,
        ge=1,
        description="Maximum in-flight requests during prefix-cache priming (--warm-shared-prefix), image-pool priming (--image-reuse-fraction), and multi-turn session warmup (--warmup-multiturn).",
        json_schema_extra={"group": "Traffic Control"},
    )

    # Dataset-specific parameters (serving workloads)
    arxiv_summarization_input_len: int = Field(
        default=15000,
        description="Number of input tokens per request, used only for arxiv-summarization dataset.",
        json_schema_extra={
            "group": "Dataset-Specific Parameters",
            "group_description": "Parameters specific to different dataset types and workloads",
        },
    )
    batch_job_image_dir: str | None = Field(
        default=None,
        description="Directory where server can access images for batch-job dataset (file reference mode). If not specified, uses embedded base64 mode.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    obfuscated_conversations_average_output_len: int = Field(
        default=175,
        description="Average output length for obfuscated-conversations dataset when output_lengths is not provided.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    obfuscated_conversations_coefficient_of_variation: float = Field(
        default=0.1,
        description="Coefficient of variation for output length for obfuscated-conversations dataset when output_lengths is not provided.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    obfuscated_conversations_shuffle: bool = Field(
        default=False,
        description="Shuffle the obfuscated-conversations dataset.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    tool_calls: bool = Field(
        default=True,
        description="Include turns with tool calls for datasets that support it. When disabled, only system+user turns are used.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    random_image_count: int = Field(
        default=0,
        description="Number of random images to generate.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    random_image_size: str = Field(
        default="",
        description="Size of random images to generate.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    image_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction (0.0-1.0) of requests (single-turn) or chat sessions "
            "(multi-turn) that get at least one generated image mixed in, on "
            "top of whatever dataset is selected via --dataset-name. Drawn "
            "per session in multi-turn rather than per request, because the "
            "chat driver resends history: with --image-turn every and "
            "--image-count 1 it equals both newly-encoded images per request "
            "and the share of requests carrying one, whereas 'first'/'last' "
            "encode once per session and so cut the encoder rate by roughly "
            "the session's turn count. Only the image turn and later turns "
            "resend it, so 'first' keeps the share of requests carrying one "
            "at the fraction while 'last' cuts it like the encoder rate. "
            "Mutually exclusive with "
            "--random-image-count/--random-image-size."
        ),
        json_schema_extra={"group": "Multimodal"},
    )
    image_count: DistributionParameter = Field(
        default=1,
        description="Distribution for the number of images on a request/turn selected to have images (used with --image-fraction). E.g. 'DU(1,4)'.",
        json_schema_extra={"group": "Multimodal"},
    )
    image_long_side: DistributionParameter = Field(
        default=512,
        description="Distribution for each generated image's longer side, in pixels (used with --image-fraction). E.g. 'U(224,1024)'.",
        json_schema_extra={"group": "Multimodal"},
    )
    image_aspect_ratio: DistributionParameter = Field(
        default=1.0,
        description="Distribution for each generated image's width/height ratio (used with --image-fraction). 1.0 produces square images.",
        json_schema_extra={"group": "Multimodal"},
    )
    image_turn: TurnSelector = Field(
        default="first",
        description=(
            "Which user turn(s) in a multi-turn chat session get images when "
            "selected: 'first', 'last', or 'every'. Ignored for single-turn "
            "requests."
        ),
        json_schema_extra={"group": "Multimodal"},
    )
    image_num_turns: DistributionParameter | None = Field(
        default=None,
        description=(
            "Distribution for the number of user turns in a chat session "
            "selected for images (used with --image-fraction). A longer "
            "session is cut to the drawn length; a shorter one is kept. "
            "Unset leaves image sessions as sampled."
        ),
        json_schema_extra={"group": "Multimodal"},
    )
    image_reuse_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction (0.0-1.0) of the image-bearing requests or sessions "
            "(see --image-fraction) whose images come from a shared pool, so "
            "the same bytes reach the server in several sessions. Before it "
            "measures, the benchmark sends each pooled image once to warm the "
            "server's caches. 0 draws every image fresh."
        ),
        json_schema_extra={"group": "Multimodal"},
    )
    image_reuse_pool_size: int = Field(
        default=DEFAULT_IMAGE_REUSE_POOL_SIZE,
        ge=1,
        description=(
            "Number of distinct images in the pool that "
            "--image-reuse-fraction draws from."
        ),
        json_schema_extra={"group": "Multimodal"},
    )
    random_input_len: DistributionParameter = Field(
        default=1024,
        description="Number of input tokens per request, used by the random and artificial-analysis datasets. Use ';' to separate first-turn and remaining-turn distributions for multiturn.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    random_max_num_unique_sys_prompt: int = Field(
        default=1,
        description="Maximum number of unique system prompts, used only for random sampling.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    random_num_turns: DistributionParameter = Field(
        default=1,
        description="Number of turns per session, used only for random sampling and --num-chat-sessions.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    random_output_len: DistributionParameter = Field(
        default=128,
        description="Number of output tokens per request, used by the random and artificial-analysis datasets. Use ';' to separate first-turn and remaining-turn distributions for multiturn.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    random_sys_prompt_ratio: float = Field(
        default=0.0,
        description="Ratio to determine the system prompt length, used only for random sampling.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    # accepts_keys=False for the same reason extra_body needs it: cyclopts
    # would otherwise want scalar key=value pairs rather than one token.
    agentic_tool_profiles: Annotated[
        dict[str, Any] | None, Parameter(accepts_keys=False)
    ] = Field(
        default=None,
        description=(
            "Load shapes for the agent-loop rounds that follow each human"
            " turn, synthesized rather than replayed. These are not tool"
            " definitions: nothing here is sent as the OpenAI 'tools' field."
            " A path to a YAML file, or an inline YAML/JSON mapping holding"
            " a 'tools' list, e.g."
            ' \'{"tools":[{"input-len":"N(200,80)",'
            '"output-len":"N(190,60)"}]}\'; it can also be nested directly'
            " in a --workload-config YAML. Each round is one request"
            " carrying one tool result. Requires --fit-distributions and"
            " --agentic-rounds-per-turn, on a multiturn dataset that"
            " supports fitting."
        ),
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    agentic_rounds_per_turn: DistributionParameter | None = Field(
        default=None,
        description=(
            "Number of agent-loop rounds following each human turn,"
            " sampled once per turn. Accepts a constant or a distribution"
            " string (same format as --random-input-len). Requires"
            " --agentic-tool-profiles."
        ),
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    fit_distributions: bool = Field(
        default=False,
        description=(
            "With --num-chat-sessions on instruct-coder or agentic-code, reshape "
            "workloads to match random_* and delay_between_chat_turns (same "
            "semantics as random multiturn). Unsupported for code-debug multiturn. "
            "Random/synthetic datasets already follow these distributions."
        ),
        json_schema_extra={"group": "Workload Configuration"},
    )
    sonnet_input_len: int = Field(
        default=550,
        description="Number of input tokens per request, used only for sonnet dataset.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )
    sonnet_prefix_len: int = Field(
        default=200,
        description="Number of prefix tokens per request, used only for sonnet dataset.",
        json_schema_extra={"group": "Dataset-Specific Parameters"},
    )

    # Control flags (serving-specific)
    warm_shared_prefix: bool = Field(
        default=False,
        description=(
            "Send each unique shared prefix once (max_tokens=1) before the"
            " benchmark run to prime prefix-cache KV entries. Supported for"
            " random/synthetic datasets, or instruct-coder/agentic-code with"
            " --fit-distributions; in all cases requires"
            " --random-sys-prompt-ratio > 0."
        ),
        json_schema_extra={
            "group": "Control Flags",
            "group_description": "Boolean flags controlling benchmark behavior",
        },
    )
    collect_cpu_stats: bool = Field(
        default=True,
        description="Enable CPU stats collection for serving benchmarks.",
        json_schema_extra={"group": "Control Flags"},
    )

    server_pids: list[int] = Field(
        default_factory=list,
        description=(
            "Explicit PIDs to monitor for CPU stats, including their children."
            " Bypasses automatic port-based PID detection. Useful when the"
            " server runs inside a container."
            " Example: --server-pids $(docker inspect -f '{{.State.Pid}}'"
            " <container_name>)"
        ),
        json_schema_extra={"group": "Control Flags"},
    )

    collect_server_stats: bool = Field(
        default=True,
        description="Enable server stats collection for serving benchmarks.",
        json_schema_extra={"group": "Control Flags"},
    )

    # `dict[str, str]` (not `Mapping`) so cyclopts 3.24 accepts the
    # `--metrics-urls.<label>=<url>` syntax for nested keys.
    metrics_urls: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Explicit Prometheus metrics endpoint URLs, keyed by label "
            "(e.g. '--metrics-urls.orchestrator=http://host:8001/metrics "
            "--metrics-urls.engine-0=http://host2:8001/metrics'). "
            "When empty, a single endpoint is auto-derived from --host/--port."
        ),
        json_schema_extra={"group": "Control Flags"},
    )

    gpu_metrics_prometheus_url: str = Field(
        default="",
        description=(
            "Base URL of a Prometheus that scrapes the engine nodes' DCGM "
            "exporter with Kubernetes pod mapping (e.g. "
            "'http://kps-prometheus.kube-prometheus-stack.svc:9090'). When "
            "set with --gpu-metrics-selector, --collect-gpu-stats reports "
            "each GPU's aggregates over the measured window from Prometheus, "
            "ahead of --gpu-metrics-host and local NVML."
        ),
        json_schema_extra={"group": "Control Flags"},
    )

    gpu_metrics_selector: str = Field(
        default="",
        description=(
            "PromQL label matchers, without braces, that select the engine's "
            "GPUs in --gpu-metrics-prometheus-url (e.g. "
            '\'namespace="bench",pod=~"engine-.*"\'). Required with '
            "--gpu-metrics-prometheus-url, so idle GPUs elsewhere stay out "
            "of the mean."
        ),
        json_schema_extra={"group": "Control Flags"},
    )

    gpu_metrics_host: str = Field(
        default="",
        description=(
            "DCGM-exporter host, 'host:port', or full URL to scrape GPU "
            "utilization from when the benchmark runs off the accelerator "
            "node and no Prometheus scrapes it (Mammoth uses "
            "--gpu-metrics-prometheus-url instead). When set, "
            "--collect-gpu-stats reads this remote endpoint instead of local "
            "NVML; --gpu-metrics-prometheus-url takes precedence. A bare host "
            "expands to 'http://<host>:9400/metrics'. "
            "Accepts a comma-separated list of endpoints (one exporter pod "
            "per accelerator node) for multi-node engines; every endpoint is "
            "scraped each interval and merged into one snapshot."
        ),
        json_schema_extra={"group": "Control Flags"},
    )

    print_workload_stats: bool = Field(
        default=False,
        description="Print workload distribution statistics (input/output lengths, num turns, delays).",
        json_schema_extra={"group": "Control Flags"},
    )

    dry_run: bool = Field(
        default=False,
        description="Build the dataset and print workload stats + warmup-sampling preview, then exit without contacting the server.",
        json_schema_extra={"group": "Control Flags"},
    )

    workload_stats_json: str | None = Field(
        default=None,
        description="Write the statistics of the requests the workload would send (lengths by turn, long-context shares, tool, image and structured-output shares) as JSON to this path. Combine with --dry-run to get them without a server. With --warmup-multiturn, describes the sampled workload before warmup picks drop candidate sessions, so the run sends fewer requests than reported. After a real run with a single --max-concurrency and --request-rate, the file is rewritten with the engine state the run measured (see --engine-state-json), unless more than 1% of the requests failed.",
        json_schema_extra={"group": "Control Flags"},
    )

    workload_sessions_json: str | None = Field(
        default=None,
        description="With --dry-run on a multi-turn chat workload, write every session the client would start, in launch order, as JSON to this path: per turn the prompt as token spans (tool block, shared system prompt, own history, replies), the new input, the output budget and the delay, plus the warm-up picks and their pre-run request. Needs a single --max-concurrency and --request-rate, because the warm-up pick depends on the load.",
        json_schema_extra={"group": "Control Flags"},
    )

    engine_state_json: str | None = Field(
        default=None,
        description="Write the engine state this run measured (prefix-cache hit rate, mean decode batch size) as JSON to this path, for `kimberlite compare --telemetry`. Needs a single --max-concurrency and --request-rate, because both figures depend on the load. With --num-iters, the first iteration supplies it, since later ones replay the same requests against a warm cache.",
        json_schema_extra={"group": "Control Flags"},
    )

    trace: bool = Field(
        default=False,
        description="Enable nsys tracing. Requires server run under 'nsys launch'. Using '--gpu-profiling detailed' is recommended. Currently only supported on NVIDIA GPUs.",
        json_schema_extra={"group": "Control Flags"},
    )

    trace_file: str | None = Field(
        default=None,
        description="Path to save nsys trace. Default: $MODULAR_PATH/profile.nsys-rep or ./profile.nsys-rep.",
        json_schema_extra={"group": "Control Flags"},
    )

    trace_session: str | None = Field(
        default=None,
        description="Optional session name to trace. If not specified, nsys traces the default session.",
        json_schema_extra={"group": "Control Flags"},
    )

    # Result saving (serving-specific extensions)
    record_output_lengths: str | None = Field(
        default=None,
        description="Path to save output lengths in YAML format.",
        json_schema_extra={"group": "Result Saving"},
    )

    record_request_text: bool = Field(
        default=False,
        description=(
            "Include each request's generated text in the per-request"
            " records. Needed to compare two runs' outputs; off by default"
            " because it grows the result file by the size of the run's own"
            " output."
        ),
        json_schema_extra={"group": "Result Saving"},
    )

    result_filename: str | None = Field(
        default=None,
        description="JSON filename for results. If None, no results are saved. Can include directory path.",
        json_schema_extra={"group": "Result Saving"},
    )

    always_save_result: bool = Field(
        default=False,
        description="Save result files even when benchmark validation fails (e.g. some requests errored). The process still exits with code 1 on failure.",
        json_schema_extra={"group": "Result Saving"},
    )

    metadata: list[str] = Field(
        default_factory=list,
        description="Key-value pairs (e.g, --metadata version=0.3.3 tp=1) for metadata of this run to be saved in the result JSON file for record keeping purposes.",
        json_schema_extra={"group": "Result Saving"},
    )

    server_ready_timeout_s: int = Field(
        default=0,
        description="Maximum seconds to wait for the server to become ready (HTTP-poll). The wait comes before sampling when the server's context limit is not yet known, and after it otherwise.",
    )

    log_dir: str | None = Field(
        default=None,
        description="Path to save logs. Default: <backend>-latency-Y.m.d-H.M.S",
        json_schema_extra={"group": "Result Saving"},
    )

    latency_percentiles: str = Field(
        default="50,90,95,99",
        description="Comma separated list of latency percentiles to include in CSV output. Only P50, P90, P95, and P99 are supported.",
        json_schema_extra={"group": "Result Saving"},
    )

    # consume_multiple lets the flag take vLLM's spelling,
    # ``--goodput ttft:500 tpot:50``, rather than one flag per target.
    goodput: Annotated[list[str] | None, Parameter(consume_multiple=True)] = (
        Field(
            default=None,
            description=(
                "Per-request latency targets for goodput, as space-separated"
                " key:value pairs in milliseconds with keys ttft, tpot and e2el"
                " (e.g. --goodput ttft:500 tpot:50). When set, the result reports"
                " request_goodput, the measured successful requests per second"
                " that met every target, and goodput_attainment, their share of"
                " the measured successful requests. A request without a value"
                " for a target, such as the TPOT of a one-token reply, misses it."
                " Text generation only."
            ),
            json_schema_extra={"group": "Result Saving"},
        )
    )

    # Workload config file
    workload_config: str | None = Field(
        default=None,
        description="YAML file specifying the workload to benchmark.",
        json_schema_extra={"group": "Workload Configuration"},
    )

    # Result upload configuration
    upload_results: bool = Field(
        default=False,
        description="Upload results to BigQuery.",
        json_schema_extra={"group": "Result Upload Configuration"},
    )

    benchmark_sha: str | None = Field(
        default=None,
        description="Commit hash of the docker image used for load generation.",
        json_schema_extra={"group": "Result Upload Configuration"},
    )

    cluster_information_path: str | None = Field(
        default=None,
        description="Path to the cluster information file. Usually a json file with metadata about the cluster setup if you're benchmarking more than a single node.",
        json_schema_extra={"group": "Result Upload Configuration"},
    )

    benchmark_config_name: str | None = Field(
        default=None,
        description="(For serving benchmarks) config name for tracking.",
        json_schema_extra={"group": "Result Upload Configuration"},
    )

    # Sweep configuration
    num_iters: int = Field(
        default=1,
        description="Number of iterations to run per configuration.",
        json_schema_extra={"group": "Sweep Configuration"},
    )

    flush_prefix_cache: bool = Field(
        default=True,
        description="Flush the prefix cache between iterations.",
        json_schema_extra={"group": "Sweep Configuration"},
    )

    num_prompts_multiplier: int | None = Field(
        default=None,
        description=(
            "When set, num_prompts is computed as num_prompts_multiplier * max_concurrency "
            "for each concurrency level. Mutually exclusive with --num-prompts. Each level "
            "still stops at --max-benchmark-duration-s, which defaults to 300s."
        ),
        json_schema_extra={"group": "Sweep Configuration"},
    )

    max_concurrent_lora_ops: int = Field(
        default=1,
        description="Maximum concurrent LoRA loading/unloading operations.",
        json_schema_extra={"group": "LoRA Configuration"},
    )

    @field_validator("max_concurrency", mode="before")
    @classmethod
    def _parse_max_concurrency_cli_strings(cls, value: object) -> object:
        """Expand comma-separated CLI/env strings (and cyclopts ``['sweep']``)."""
        if isinstance(value, int):
            return [value]
        if (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], str)
        ):
            value = value[0]
        if isinstance(value, str):
            return parse_comma_separated(value, int_or_none)
        return value

    @field_validator("request_rate", mode="before")
    @classmethod
    def _parse_request_rate_cli_strings(cls, value: object) -> object:
        """Expand comma-separated CLI/env strings (and cyclopts ``['sweep']``)."""
        if isinstance(value, (int, float)):
            return [value]
        if (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], str)
        ):
            value = value[0]
        if isinstance(value, str):
            return parse_comma_separated(value, float)
        return value

    @field_validator("agentic_tool_profiles", mode="before")
    @classmethod
    def _parse_agentic_tool_profiles(cls, value: object) -> object:
        """Parse the flag from a mapping, inline JSON, or a file path.

        Raises:
            ValueError: If a string is neither inline JSON nor a readable file.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _json_from_argument(value, "agentic_tool_profiles", "{")

    @field_validator("response_format", mode="before")
    @classmethod
    def _parse_response_format(cls, value: object) -> object:
        """Parse ``response_format`` from a mapping, inline JSON, or a file.

        Raises:
            ValueError: If a string is neither inline JSON nor a readable file.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _json_from_argument(value, "response_format", "{")

    @field_validator("tools", mode="before")
    @classmethod
    def _parse_tools(cls, value: object) -> object:
        """Parse ``tools`` from a list, inline JSON, or a file.

        Raises:
            ValueError: If a string is neither inline JSON nor a readable file.
        """
        # cyclopts hands a list-typed flag over as a list of its one token,
        # which it has already JSON-decoded when it could.
        if (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], (str, list))
        ):
            value = value[0]
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _json_from_argument(value, "tools", "[")

    @field_validator("goodput", mode="before")
    @classmethod
    def _parse_goodput(cls, value: object) -> object:
        """Flattens ``goodput`` to ``key:value`` tokens and validates them.

        Raises:
            ValueError: If no target is given, or a target's key or value is
                invalid.
        """
        if value is None:
            return None
        tokens = goodput_tokens(value)
        GoodputTargets.parse(tokens)
        return tokens

    @property
    def goodput_targets(self) -> GoodputTargets | None:
        """The parsed ``goodput`` targets, or ``None`` when unset."""
        if self.goodput is None:
            return None
        return GoodputTargets.parse(self.goodput)

    @field_validator("response_format")
    @classmethod
    def _check_response_format(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Check ``response_format`` against the OpenAI response formats.

        Raises:
            ValueError: If it matches none of them.
        """
        if value is None:
            return None
        # pydantic collects only ValueError and AssertionError from a
        # validator.
        try:
            return dict(_RESPONSE_FORMAT_ADAPTER.validate_python(value))
        except ValidationError as e:
            raise ValueError(f"Invalid response_format: {e}") from e

    @field_validator("tools")
    @classmethod
    def _check_tools(
        cls, value: list[dict[str, Any]] | None
    ) -> list[dict[str, Any]] | None:
        """Check ``tools`` against the OpenAI tool definition.

        Raises:
            ValueError: If the list is empty, which would select requests
                and send them no tools, or holds an invalid definition.
        """
        if value is None:
            return None
        if not value:
            raise ValueError("tools must hold at least one tool definition.")
        try:
            tools = _TOOLS_ADAPTER.validate_python(value)
        except ValidationError as e:
            raise ValueError(f"Invalid tools: {e}") from e
        return [dict(tool) for tool in tools]

    @property
    def openai_response_format(self) -> ResponseFormat | None:
        """``response_format`` as the OpenAI type its validator checked."""
        if self.response_format is None:
            return None
        return _RESPONSE_FORMAT_ADAPTER.validate_python(self.response_format)

    @field_validator("extra_body", mode="before")
    @classmethod
    def _parse_extra_body(cls, value: object) -> object:
        """Parse ``extra_body`` from a mapping, inline JSON, or a file path.

        Raises:
            ValueError: If a string is neither inline JSON nor a readable file.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return {}
        return _json_from_argument(value, "extra_body", "{")

    @model_validator(mode="after")
    def _check_warmup_runtime_estimates(self) -> ServingBenchmarkConfig:
        """Runtime estimates only refine delay-biased warmup."""
        if (
            self.warmup_delay_estimated_ttft_ms > 0.0
            or self.warmup_delay_estimated_tpot_ms > 0.0
        ) and not self.warmup_delay_biased:
            raise ValueError(
                "--warmup-delay-estimated-ttft-ms /"
                " --warmup-delay-estimated-tpot-ms require"
                " --warmup-delay-biased to be set."
            )
        return self

    @model_validator(mode="after")
    def _check_tools_count_needs_tools(self) -> ServingBenchmarkConfig:
        """Rejects --tools-count without --tools, which would ignore it."""
        if self.tools_count is not None and self.tools is None:
            raise ValueError("--tools-count requires --tools.")
        return self

    @model_validator(mode="after")
    def _check_gpu_metrics_selector(self) -> ServingBenchmarkConfig:
        """A Prometheus source needs a selector, or the mean spans the cluster.

        Checked at parse time so a missing selector fails before warmup
        rather than after it.
        """
        if (
            self.gpu_metrics_prometheus_url
            and not self.gpu_metrics_selector.strip()
        ):
            raise ValueError(
                "--gpu-metrics-prometheus-url requires --gpu-metrics-selector."
            )
        return self

    @model_validator(mode="after")
    def _check_image_flags_mutually_exclusive(self) -> ServingBenchmarkConfig:
        """--image-fraction and --random-image-* are separate mechanisms."""
        if self.image_fraction > 0 and (
            self.random_image_count or self.random_image_size
        ):
            raise ValueError(
                "--image-fraction cannot be combined with"
                " --random-image-count/--random-image-size; use one"
                " mechanism or the other."
            )
        if (
            self.image_fraction > 0
            and self.endpoint not in IMAGE_MIXING_ENDPOINTS
        ):
            raise ValueError(
                f"--image-fraction requires an image-capable endpoint"
                f" ({', '.join(sorted(IMAGE_MIXING_ENDPOINTS))}); got"
                f" {self.endpoint!r}, whose driver sends text only."
            )
        if self.image_fraction > 0 and self.benchmark_task in (
            PIXEL_GENERATION_TASKS + VIDEO_GENERATION_TASKS
        ):
            raise ValueError(
                "--image-fraction mixes generated images into text prompts and"
                f" does not apply to the {self.benchmark_task!r} task."
            )
        return self

    @property
    def sampling(self) -> SamplingConfig:
        """OpenAI-style completion sampling from flat ``temperature`` / ``top_p`` / ``top_k`` / ``thinking_temperature``."""
        # TODO: We should just embed SamplingConfig directly.  This may change
        # the CLI interface, so we'd need to find all callers to update them.
        return SamplingConfig(
            temperature=self.temperature,
            thinking_temperature=self.thinking_temperature,
            top_p=self.top_p,
            top_k=self.top_k,
        )
