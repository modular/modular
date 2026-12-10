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

"""Model-agnostic runtime configuration for pipeline execution."""

from __future__ import annotations

import os
from itertools import pairwise
from typing import Literal

from max.config import ConfigModel
from max.pipelines.diffusion.config import (
    DEFAULT_DENOISING_CACHE_CONFIG,
    DenoisingCacheConfig,
)
from max.pipelines.modeling.config_enums import EagerValidatorMode
from pydantic import ConfigDict, Field, PrivateAttr, model_validator
from typing_extensions import Self

#: Default max batch input tokens for chunked prefill and memory estimation.
DEFAULT_MAX_BATCH_INPUT_TOKENS = 8192

# Sentinel value users can pass to ``reasoning_parser`` / ``tool_parser`` to
# explicitly disable the parser, overriding any architecture default. The value
# is matched case-insensitively (e.g. ``"none"``, ``"None"``, ``"NONE"``).
DISABLE_PARSER_SENTINEL = "none"

_ENV_FLAG_TRUE = ("1", "true", "on", "yes")


def _env_flag(name: str) -> bool:
    """Returns whether environment variable ``name`` is set to a true value."""
    return os.environ.get(name, "").strip().lower() in _ENV_FLAG_TRUE


def _check_buckets(name: str, buckets: list[int]) -> None:
    if not buckets:
        raise ValueError(
            f"{name} must list at least one bucket when"
            " enable_shape_bucketing is True"
        )
    # Two equal buckets would compile two graphs with one name.
    if any(a >= b for a, b in pairwise(buckets)):
        raise ValueError(f"{name} must be strictly increasing")
    if buckets[0] <= 0:
        raise ValueError(f"{name} must contain positive values")


class PipelineRuntimeConfig(ConfigModel):
    """Model-agnostic runtime settings for pipeline execution.

    Contains batching, scheduling, and execution configuration that is
    independent of any particular model architecture.
    """

    model_config = ConfigDict(frozen=True)

    max_batch_size: int | None = Field(
        default=None,
        description=(
            "Maximum batch size to execute with the model. When not specified "
            "(``None``), this value is determined dynamically. For server "
            "launches, set this higher based on server capacity."
        ),
    )

    precompiled_mefs: str | None = Field(
        default=None,
        description=(
            "Directory of compiled-graph artifacts written by an earlier run's "
            "``--export-mefs``. Every graph is initialized from its artifact "
            "instead of being compiled, so the compiling and the executing run "
            "can happen on different machines. The runs must build the same "
            "graphs: a graph with no artifact raises, and so does an artifact "
            "built from a different graph, kernel libraries or compile "
            "options, or by a different MAX build."
        ),
    )

    precompiled_mefs_verify_body: bool = Field(
        default=True,
        description=(
            "Whether to check each reused artifact against the graph claiming "
            "it, raising when the two runs built different programs rather "
            "than initializing an artifact of some other computation. Turn it "
            "off for a split whose compiling run builds its graphs under "
            "virtual devices, whose memory plan and weight staging differ from "
            "the executing run's even when the reused program is the right "
            "one."
        ),
    )

    export_mefs: str | None = Field(
        default=None,
        description=(
            "Directory to write a compiled-graph artifact into for every graph "
            "this run compiles, for a later run to reuse via "
            "``--precompiled-mefs``. Compilation itself is unaffected."
        ),
    )

    max_queue_size_tg: int | None = Field(
        default=None,
        description=(
            "Maximum number of requests in decode queue. By default, this is "
            "``max_batch_size``."
        ),
    )

    min_batch_size_tg: int | None = Field(
        default=None,
        description=(
            "Soft floor on the decode batch size. If the TG batch size is "
            "larger, the scheduler continues TG batches; if it falls below, the "
            "scheduler prioritizes CE. This is not a strict minimum. By "
            "default, this is ``max_queue_size_tg``."
        ),
    )

    ep_size: int = Field(
        default=1,
        description=(
            "The expert parallelism size. Needs to be 1 (no expert parallelism) "
            "or the total number of GPUs across nodes."
        ),
    )

    ep_use_allreduce: bool = Field(
        default=False,
        description=(
            "Whether to use allreduce for the cross-device communication in "
            "expert parallelism."
        ),
    )

    ep_backend: str = Field(
        default="nvshmem",
        description=(
            "The expert-parallel token exchange's backend: ``nvshmem``, or "
            "the name of an alternate backend registered in "
            "``max.nn.ep_backend``."
        ),
    )

    ep_node_id: int = Field(
        default=-1,
        description=(
            "This node's 0-based ID when expert parallelism spans nodes. An "
            "export across nodes needs it, since each node's graph holds "
            "only its own experts."
        ),
    )

    ep_fuse_ffn_combine_send: bool | None = Field(
        default=None,
        description=(
            "Whether the MoE FFN performs the expert-parallel combine send "
            "from its own epilogue, which drops the local staging tensor for "
            "its output. Unset defaults ON except for a decode-only worker, "
            "since the span it speeds up grows with tokens per expert."
        ),
    )

    ep_shared_expert_side_stream: Literal["pre", "post"] | None = Field(
        default=None,
        description=(
            "Run the shared expert of a model that dispatches with per-token "
            "NVFP4 global scales on a side stream, so it overlaps the "
            "expert-parallel collectives instead of serializing with the "
            "dispatch. ``pre`` issues it before the dispatch, ``post`` before "
            "the combine. Unset keeps it inline."
        ),
    )

    ep_combine_quant: Literal["none", "fp8"] = Field(
        default="none",
        description=(
            "Send the expert-parallel combine of a prefill-sized step back as "
            "MXFP8 (E4M3 values with an E8M0 scale per 32 elements), about "
            "half the bytes of bfloat16, at some accuracy cost. Small decode "
            "steps stay exact. Only models that run the split combine read it."
        ),
    )

    tp_reduce_scatter_quant: Literal["none", "int4", "fp8"] = Field(
        default="none",
        description=(
            "Quantize each device's contribution to the tensor-parallel "
            "reduce-scatter of a prefill-sized batch, in groups of 32 "
            "elements: symmetric INT4 with a bf16 scale, or MXFP8. It cuts the "
            "bytes the collective moves at the cost of accuracy; small decode "
            "batches stay exact. Only models whose blocks reduce-scatter the "
            "attention output read it."
        ),
    )

    eplb_profile: bool = Field(
        default_factory=lambda: (
            os.getenv("MAX_SERVE_EPLB_PROFILE", "").lower()
            in ("1", "true", "yes")
        ),
        description=(
            "When True, enables expert-parallel load balancing (EPLB) MoE "
            "routing histogram profiling in the pipeline. Mirrors "
            "Settings.eplb_profile for pipeline code that doesn't have "
            "access to Settings."
        ),
    )
    ce_delay_ms: float = Field(
        default=0.0,
        description=(
            "Duration of scheduler sleep prior to starting a prefill batch."
        ),
    )

    enable_prioritize_first_decode: bool = Field(
        default=False,
        description=(
            "When enabled, the scheduler always runs a TG batch immediately "
            "after a CE batch with the same requests. This may reduce "
            "time-to-first-chunk latency."
        ),
    )

    enable_chunked_prefill: bool = Field(
        default=True,
        description=(
            "Enable chunked prefill to split context encoding requests into "
            "multiple chunks based on ``max_batch_input_tokens``."
        ),
    )

    chunked_prefill_min_chunk_size: int = Field(
        default=0,
        ge=0,
        description=(
            "Floor, in tokens, on any chunk created by chunked prefill. "
            "When splitting a request against the CE token budget, the cut "
            "is moved earlier so that neither the chunk nor the remainder "
            "is smaller than this; if no legal cut point exists within the "
            "remaining budget, the request is left unsplit for a later "
            "step. 0 (default) disables the floor: cuts land exactly on "
            "the budget boundary, which can produce very small chunks. "
            "Values above ``max_batch_input_tokens / 2`` forbid most "
            "splits; a sane range is roughly 64-1024."
        ),
    )
    """Minimum tokens in any chunk created by chunked prefill (0 = off)."""

    enable_in_flight_batching: bool = Field(
        default=False,
        description=(
            "When enabled, prioritizes token generation by batching it with "
            "context encoding requests."
        ),
    )

    enable_spec_decode_mixed_batches: bool = Field(
        default=False,
        description=(
            "When enabled with speculative decoding, prefill requests are "
            "batched into decode steps (implies in-flight batching) and the "
            "decode rows keep verifying their draft tokens instead of "
            "advancing draft-less. Architectures that do not declare "
            "``supports_spec_decode_mixed_batches`` fall back to plain "
            "in-flight batching."
        ),
    )

    prefill_coalesce_min_pending: int = Field(
        default=0,
        description=(
            "Under in-flight batching the scheduler holds queued fresh "
            "prefill requests until enough can share one decode step. "
            "Prefills are released once this many are queued, counted across "
            "the whole data-parallel group, since one eager step serves every "
            "replica at once. A held prefill is also released after this many "
            "decode steps so it never waits indefinitely, unless "
            "prefill_coalesce_max_held_steps sets that deadline separately. "
            "Holding keeps more steps pure decode so they can replay the "
            "captured graph. A step holding a prefill request runs eager. "
            "The default of 0 holds nothing back."
        ),
    )

    prefill_coalesce_max_held_steps: int = Field(
        default=0,
        ge=0,
        description=(
            "Ceiling on how many consecutive decode steps a prefill is held "
            "before it is admitted regardless of how few are queued. This "
            "splits the release deadline out of prefill_coalesce_min_pending, "
            "which otherwise serves as both the queue depth that opens the "
            "gate and the step count that expires it. The default of 0 falls "
            "back to prefill_coalesce_min_pending."
        ),
    )

    prefill_schedule_interval: int = Field(
        default=1,
        ge=1,
        description=(
            "Admit prefill work only on every Nth scheduler step. "
            "Data-parallel ranks advance in lockstep, so prefill on any rank "
            "stalls the whole group; confining it to a shared cadence leaves "
            "the steps in between entirely to decode. A step with no decode "
            "work anywhere admits prefill regardless, rather than run an "
            "empty batch. The default of 1 admits prefill every step."
        ),
    )

    eplb_redundant_experts_per_gpu: int = Field(
        default=0,
        description=(
            "Extra expert slots per GPU that EPLB fills with copies of hot "
            "experts, on top of the one slot every expert always has. 0 "
            "(default) adds none, so EPLB only moves experts between GPUs; k "
            "adds k * ep_size slots in total."
        ),
    )

    eplb_count_expert_load: bool = Field(
        default=False,
        description=(
            "When True, every expert-parallel dispatch adds each local expert "
            "slot's routed-token count to a per-GPU running tally, one row "
            "per routing-histogram layer, that the serving engine reads "
            "back. Unlike ``eplb_profile`` it adds no per-token graph work; "
            "it needs a model that passes its layer index to the dispatch."
        ),
    )

    eplb_fold_router: bool = Field(
        default=True,
        description=(
            "When an EPLB placement only moves experts between GPUs (no "
            "redundant experts), reorder each router's expert rows to match "
            "so it emits physical ids and dispatch runs no remap kernel. "
            "Ignored while routing profiling is on, which needs logical ids."
        ),
    )

    eplb_planner: Literal["per_layer", "aggregated"] = Field(
        default="per_layer",
        description=(
            "How EPLB turns a routing snapshot into an expert placement. "
            "per_layer (default) balances each MoE layer on its own "
            "histogram; aggregated balances the sum over layers and uses one "
            "placement for every layer."
        ),
    )

    max_batch_input_tokens: int = Field(
        default=DEFAULT_MAX_BATCH_INPUT_TOKENS,
        description=(
            "The target number of un-encoded tokens to include in each batch. "
            "This value is used for chunked prefill and memory estimation."
        ),
    )

    max_request_input_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "Ceiling, in tokens, on how much of a single request is encoded "
            "in one batch, so short requests still fit alongside a long "
            "prefill instead of queueing behind it. 0 (default) disables the "
            "cap. Requires chunked prefill."
        ),
    )
    """Per-request ceiling on prefill tokens per batch (0 = off)."""

    use_experimental_kernels: str = Field(
        default=os.environ.get("USE_EXPERIMENTAL_KERNELS", "false"),
        description=(
            "Enables using experimental Mojo kernels with ``max serve``. The "
            "kernels could be unstable or incorrect."
        ),
    )

    use_vendor_blas: str = Field(
        default=os.environ.get("MAX_SERVE_USE_VENDOR_BLAS", "false"),
        description=(
            "Enables using vendor BLAS libraries (``cublas``, ``hipblas``, "
            "etc.) with ``max serve``. Currently, this just replaces "
            "``matmul`` calls."
        ),
    )

    use_vendor_ccl: str = Field(
        default=os.environ.get("MAX_SERVE_USE_VENDOR_CCL", "false"),
        description=(
            "Enables using vendor CCL libraries (NCCL/RCCL) for collective "
            "operations such as allreduce in multi-GPU inference."
        ),
    )

    custom_architectures: list[str] = Field(
        default_factory=list,
        description=(
            "Custom architecture implementations to register. Each input is "
            "either a path to a single custom-architecture module directory "
            "or an ``IMPORT_PATH:MODULE_NAME`` colon-form. Each module must "
            "expose a top-level ``ARCHITECTURES`` list of "
            "``SupportedArchitecture`` instances."
        ),
    )

    execute_empty_batches: bool = Field(
        default=False,
        description=(
            "When enabled, the scheduler runs the model's forward pass even "
            "for an empty batch, so expert-parallel and data-parallel replicas "
            "still reach their collective barrier points; output processing is "
            "skipped. The architecture must support empty batches."
        ),
    )

    max_batch_total_tokens: int | None = Field(
        default=None,
        description=(
            "Ensures the sum of page-aligned context lengths in a batch does "
            "not exceed ``max_batch_total_tokens``. Alignment uses the KV "
            "cache page size. If ``None``, the sum is not limited."
        ),
    )

    device_graph_capture: bool | None = Field(
        default=None,
        description=(
            "Enable device graph capture and replay for graph execution. "
            "If unset, automatically enabled for some selected architectures. "
            "Use ``--no-device-graph-capture`` to explicitly "
            "disable."
        ),
    )

    enable_shape_bucketing: bool = Field(
        default=False,
        description=(
            "Compile one graph per bucket size and pad each batch up to the "
            "smallest bucket that holds it, for targets that need static "
            "shapes at compile time. Requires ``prefill_seq_len_buckets`` and "
            "``decode_batch_buckets``. Honored only by architectures that opt "
            "in."
        ),
    )

    prefill_seq_len_buckets: list[int] = Field(
        default_factory=list,
        description=(
            "Prefill token-count buckets for ``enable_shape_bucketing``, "
            "strictly increasing. The largest must cover "
            "``max_batch_input_tokens``. Repeat the flag once per bucket."
        ),
    )

    decode_batch_buckets: list[int] = Field(
        default_factory=list,
        description=(
            "Decode batch-size buckets for ``enable_shape_bucketing``, "
            "strictly increasing. The largest must cover ``max_batch_size``. "
            "Repeat the flag once per bucket."
        ),
    )

    experimental_device_graph_synthesis: bool = Field(
        default=False,
        description=(
            "Compile model graphs with device-graph synthesis: the compiled "
            "model constructs a device graph directly and executes it on "
            "model forward passes. This is an experimental alternative to the "
            "capture/replay workflow. Honored only by "
            "architectures that opt in, and mutually exclusive with "
            "``device_graph_capture``. "
            "Use ``--experimental-device-graph-synthesis`` to enable."
        ),
    )

    force: bool = Field(
        default=False,
        description=(
            "Skip validation of user provided flags against the architecture's "
            "required arguments."
        ),
    )

    enable_overlap_scheduler: bool | None = Field(
        default=None,
        description=(
            "Whether to enable the overlap scheduler. This feature allows the scheduler "
            "to run alongside GPU execution. This helps improve GPU utilization. "
            "This is an experimental feature which may crash and burn. "
            "When unset, the architecture decides, and most turn it on. "
            "Device graph capture turns it on too. "
            "You can disable this by setting ``--no-enable-overlap-scheduler``."
        ),
    )

    disable_overlap: bool = Field(
        default_factory=lambda: _env_flag("MAX_DISABLE_OVERLAP"),
        description=(
            "Keeps the overlap pipeline but synchronizes after every model "
            "execution, so CPU work no longer overlaps GPU work and throughput "
            "drops. Device graph capture runs only in the overlap pipeline, so "
            "this is how to run capture without overlap when debugging. "
            "Defaults from the ``MAX_DISABLE_OVERLAP`` environment variable. "
            "Has no effect when the overlap scheduler is off."
        ),
    )

    disable_vendor_blas_fallback: bool = Field(
        default_factory=lambda: _env_flag("MODULAR_DISABLE_VENDOR_FALLBACK"),
        description=(
            "Compiles kernels without the matmul vendor-BLAS fallback by "
            "passing the ``MODULAR_DISABLE_VENDOR_FALLBACK`` define to the "
            "kernel compile. Always on for device graph capture on HIP. "
            "Defaults from the ``MODULAR_DISABLE_VENDOR_FALLBACK`` environment "
            "variable."
        ),
    )

    dp_ce_balance_timeout_ms: float = Field(
        default=-1.0,
        description=(
            "Max time in milliseconds a context-encoding request's work may "
            "be deferred, from arrival, while awaiting token-balanced "
            "scheduling across data-parallel replicas. -1 disables the "
            "balancer (requests bind to a replica on arrival; current "
            "default behavior); 0 enables post-cache-weighted placement "
            "with late binding but never defers; > 0 additionally defers "
            "unbalanced CE work until ``dp_ce_balance_threshold`` is met, "
            "the deadline expires, or there is nothing else to run."
        ),
    )
    """Deferral deadline for DP-balanced CE scheduling (-1 = disabled)."""

    dp_ce_balance_threshold: float = Field(
        default=0.8,
        description=(
            "Per-step CE active-token occupancy across DP replicas "
            "(mean/max, 0-1) at or above which CE work is scheduled without "
            "further deferral. Only consulted when "
            "``dp_ce_balance_timeout_ms`` > 0."
        ),
    )
    """Occupancy threshold (0-1) that schedules CE work without deferral."""

    dp_ce_balance_enable_dynamic_chunk_size: bool = Field(
        default=False,
        description=(
            "Whether a below-threshold CE step with work on 2+ replicas "
            "runs immediately with each replica's chunk size reduced to "
            "the balance level, deferring only the excess. The balance level "
            "must be at least ``chunked_prefill_min_chunk_size``, or half of "
            "``max_batch_input_tokens`` when that is 0. When False, "
            "such steps are held whole until the threshold is met, a "
            "deadline expires, or there is nothing else to run. Only "
            "consulted when ``dp_ce_balance_timeout_ms`` > 0."
        ),
    )
    """Whether below-threshold CE steps run at a reduced chunk size."""

    allow_unsupported_logprobs: bool = Field(
        default=False,
        description=(
            "When ``True``, OpenAI-compatible requests that ask for "
            "``logprobs`` against a runtime configuration that cannot honor "
            "them will raise a warning, and served as if ``logprobs`` were not "
            "requested. Each response chunk carries ``logprobs: null``. "
            "When ``False`` (default), such requests are rejected with a 400."
        ),
    )

    allow_extra_request_fields: bool = Field(
        default=False,
        description=(
            "When ``True``, unknown top-level fields on OpenAI-compatible "
            "request bodies are dropped with a warning before pydantic "
            " validation, instead of producing a 400."
        ),
    )

    prefer_module_v3: bool = Field(
        default=True,
        description=(
            "Whether to prefer the ModuleV3 architecture over the graph API architecture. "
            "When ``True`` (default), the server uses the ModuleV3 architecture when "
            "available and falls back to the graph API architecture. When ``False``, "
            "the server uses the graph API architecture when available."
        ),
    )

    eager: bool = Field(
        default=False,
        description=(
            "Run the decoder op by op instead of as a compiled graph, so a "
            "debugger stopped inside a module's ``forward()`` sees real "
            "values. Meant for debugging with ``max generate`` and "
            "``AutoModel``, and much slower than the compiled graph. Runs "
            "ModuleV3 architectures. The sampler stays compiled."
        ),
    )

    eager_usage_validator: EagerValidatorMode = Field(
        default=EagerValidatorMode.INIT_ONLY,
        description=(
            "Configure when to use the eager usage validator, which reports "
            "unsafe API usage. ``init-only`` (default) validates model "
            "initialization only; ``enabled`` validates both model "
            "initialization and every request, at the cost of Python overhead "
            "on the serving path; ``disabled`` turns it off."
        ),
    )

    reasoning_parser: str | None = Field(
        default=None,
        description=(
            "Name of the reasoning output parser. The parser extracts "
            "thinking blocks to populate the ``reasoning`` field in chat "
            "completion responses. When unset, the server applies the "
            "architecture's default reasoning parser, if any. Pass "
            '``"none"`` (case-insensitive) to explicitly disable reasoning '
            "parsing even when the architecture declares a default."
        ),
    )

    tool_parser: str | None = Field(
        default=None,
        description=(
            "Name of the tool call parser. The parser extracts tool calls "
            "from model output in chat completion responses. When unset, "
            "the server applies the architecture's default tool parser, "
            'if any. Pass ``"none"`` (case-insensitive) to explicitly '
            "disable tool parsing even when the architecture declares a "
            "default."
        ),
    )

    emit_reasoning_content: bool = Field(
        default=False,
        description=(
            "When ``True``, chat completion responses emit a thinking model's "
            "chain-of-thought under ``reasoning_content`` only (``reasoning`` "
            "is omitted). The ``reasoning_content`` alias is used by vLLM, "
            "SGLang, and the DeepSeek API; some clients require it. When "
            "``False`` (default), responses emit reasoning under ``reasoning`` "
            "only."
        ),
    )

    temperature: float | None = Field(
        default=None,
        description=(
            "Default sampling temperature. Controls randomness of token selection—"
            "higher values (e.g. 1.0) produce more random outputs, lower values "
            "(e.g. 0.2) produce more deterministic outputs. When set, this "
            "server-level default applies to all requests that do not explicitly "
            "provide ``temperature``."
        ),
    )

    top_k: int | None = Field(
        default=None,
        description=(
            "Default top-k sampling limit. When set, this server-level default "
            "applies to all requests that do not explicitly provide ``top_k``."
        ),
    )

    thinking_temperature: float | None = Field(
        default=None,
        description=(
            "Default temperature override for tokens inside ``<think>...</think>`` "
            "blocks. When set, this server-level default applies to all requests "
            "that do not explicitly provide ``thinking_temperature``. Requires "
            "a reasoning parser to be configured; ignored otherwise."
        ),
    )

    vision_cache_utilization: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description=(
            "Fraction of the KV cache pool budget (not total device "
            "memory) reserved for the vision encoder cache, which stores "
            "per-image encoder output to avoid re-encoding across chunks "
            "and requests; the remainder stays with the KV cache. The "
            "budget is carved into fixed-size blocks (a video spans many "
            "blocks, an image a few). 0 disables caching; the default "
            "reserves a small slice of the pool. Only used by VLMs."
        ),
    )

    max_vision_preprocess_cache_bytes: int = Field(
        default=10 * 1024**3,
        description=(
            "Host-memory budget, in bytes, for caching preprocessed image "
            "tensors in the tokenizer. A hit skips the resize, rescale and "
            "patchify for a repeated image -- for example the same image "
            "resent on every turn of a conversation -- which the vision "
            "encoder cache cannot avoid, because it is consulted only after "
            "preprocessing has already run. This is a ceiling on resident "
            "host memory in the API server process, not a reservation: the "
            "cache grows to it under load and evicts least-recently-used "
            "entries to stay within it. Set to ``0`` to disable. Only used "
            "by VLMs."
        ),
    )

    max_video_preprocess_cache_bytes: int = Field(
        default=10 * 1024**3,
        description=(
            "Host-memory budget, in bytes, for caching preprocessed video "
            "tensors in the tokenizer. Unlike images, videos are not decoded "
            "at admission, so a hit skips the whole decode -- sampling, "
            "resize and patchify of every sampled frame. Budgeted "
            "separately from ``max_vision_preprocess_cache_bytes`` because a "
            "video entry is an order of magnitude larger than an image one, "
            "so a shared budget would let a single video evict many images. "
            "Set to ``0`` to disable. Only used by VLMs that accept video."
        ),
    )

    max_media_preprocess_cache_idle_seconds: float = Field(
        default=300.0,
        description=(
            "How long a preprocessed image or video may go unused before it "
            "becomes eligible to be dropped from the tokenizer's cache. This "
            "is a reclaim policy rather than a lifetime: sweeps are periodic, "
            "so an entry can outlive its deadline, and a request that arrives "
            "meanwhile is served from it and resets the clock -- an entry is "
            "keyed on media content, so it never goes stale. Without this, the "
            "byte budget is the only bound, so a burst of distinct media holds "
            "its whole "
            "resident set for the rest of the process's life -- host memory "
            "the model worker's own allocations compete for. An entry is only "
            "worth keeping while the conversation that sent it might send the "
            "next turn, which is seconds to minutes, and re-preprocessing a "
            "wrongly dropped image costs a few milliseconds. Set to ``0`` to "
            "keep entries until the budget evicts them. Only used by VLMs."
        ),
    )

    denoising_cache: DenoisingCacheConfig = Field(
        default=DEFAULT_DENOISING_CACHE_CONFIG,
        description=(
            "Resolved denoising-cache config. Construction fills this from "
            "top-level settings and architecture defaults."
        ),
    )

    _config_file_section_name: str = PrivateAttr(default="runtime")
    """The section name to use when loading this config from a MAXConfig file.
    This is used to differentiate between different config sections in a single
    MAXConfig file."""

    @model_validator(mode="after")
    def _validate_shape_buckets(self) -> Self:
        if not self.enable_shape_bucketing:
            return self
        prefill = self.prefill_seq_len_buckets
        decode = self.decode_batch_buckets
        _check_buckets("prefill_seq_len_buckets", prefill)
        _check_buckets("decode_batch_buckets", decode)
        # A batch no bucket holds fails bucket selection at run time.
        if prefill[-1] < self.max_batch_input_tokens:
            raise ValueError(
                f"largest prefill bucket ({prefill[-1]}) must be >="
                f" max_batch_input_tokens ({self.max_batch_input_tokens})"
            )
        if self.max_batch_size is not None and decode[-1] < self.max_batch_size:
            raise ValueError(
                f"largest decode bucket ({decode[-1]}) must be >="
                f" max_batch_size ({self.max_batch_size})"
            )
        return self

    @property
    def max_num_input_tokens(self) -> int | None:
        """Tokens one forward encodes, or None when a prompt is encoded whole.

        Chunked prefill cuts a CE batch at ``max_batch_input_tokens``, which is
        also what a request has to be allocated for. Without it a prompt is
        admitted in full, so nothing bounds the allocation.
        """
        if not self.enable_chunked_prefill:
            return None
        return self.max_batch_input_tokens
