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

"""Configuration for the text generation scheduler."""

from __future__ import annotations

from dataclasses import dataclass

from max.pipelines.lib import PIPELINE_REGISTRY, MemoryPlan, PipelineConfig
from max.pipelines.speculative.spec_width_policy import SpecWidthPolicy


def check_spec_decode_mixed_batches(pipeline_config: PipelineConfig) -> None:
    """Refuses in-flight batching that speculative decoding can't verify.

    With in-flight batching, this scheduler puts prefill rows into decode
    steps, and the decode rows verify their drafts on those mixed steps. That
    needs a unified speculative graph that commits per row
    (``supports_spec_decode_mixed_batches``). Mach checks its own artifact
    when it boots, so only the Python engine runs this check: the model
    worker runs it before it loads the model, and
    :meth:`TokenGenerationSchedulerConfig.from_pipeline_config` runs it for
    every caller that builds a scheduler.

    Args:
        pipeline_config: The config the Python engine serves.

    Raises:
        ValueError: If in-flight batching and speculative decoding are both
            on and the config's architecture can't verify drafts on mixed
            batches.
    """
    speculative = pipeline_config.speculative
    if (
        not pipeline_config.runtime.enable_in_flight_batching
        or speculative is None
        or speculative.speculative_method is None
    ):
        return
    arch = PIPELINE_REGISTRY.architecture_for_config(pipeline_config)
    if arch is None or arch.supports_spec_decode_mixed_batches:
        return
    raise ValueError(
        "Speculative decoding with --enable-in-flight-batching verifies"
        " drafts on batches that mix prefill and decode requests, which"
        f" architecture '{arch.name}' can't do on the Python engine. Drop"
        " --enable-in-flight-batching or speculative decoding."
    )


@dataclass
class TokenGenerationSchedulerConfig:
    """Scheduler configuration."""

    max_batch_size: int
    """The maximum number of requests that can be in the token generation batch."""

    target_tokens_per_batch_ce: int
    """The target total number of tokens to encode in the context encoding batch."""

    max_seq_len: int | None = None
    """The maximum sequence length of the model."""

    max_batch_total_tokens: int | None = None
    """Ensures the sum of page-aligned context lengths in a batch does not
    exceed max_batch_total_tokens. Alignment uses the KV cache page size."""

    enable_chunked_prefill: bool = True
    """Enables chunked prefill, where the scheduler splits requests into chunks to ensure
    each batch contains exactly `target_tokens_per_batch_ce` tokens."""

    chunked_prefill_min_chunk_size: int = 0
    """Floor, in tokens, on any chunk created by chunked prefill: a split
    never creates a piece (chunk or remainder) smaller than this; contexts
    with no legal cut point within the remaining budget are left unsplit for
    a later step. 0 disables the floor."""

    max_request_input_tokens: int = 0
    """Ceiling, in tokens, on how much of one request is encoded in a single
    batch. Applied by chunking. 0 disables the cap."""

    enable_in_flight_batching: bool = False
    """When enabled, prioritizes token generation by batching it with context encoding requests."""

    prefill_coalesce_min_pending: int = 0
    """Minimum pending fresh prefills, summed across the data-parallel group,
    before in-flight batching mixes them into a decode step. Every mixed step
    forfeits device graph capture for all of its decode rows, on every
    replica. A held prefill is admitted after at most this many decode steps
    unless ``prefill_coalesce_max_held_steps`` overrides that deadline.
    0 admits immediately (the default behavior)."""

    prefill_coalesce_max_held_steps: int = 0
    """Ceiling on consecutive prefill-admitting steps a held prefill waits
    before it is admitted regardless of queue depth. With
    ``prefill_schedule_interval`` > 1 only cadence-open steps count, so the
    worst-case wait is the product of the two. 0 falls back to
    ``prefill_coalesce_min_pending`` (the default behavior)."""

    prefill_schedule_interval: int = 1
    """Admit prefill work only on every Nth scheduler step. Data-parallel
    ranks advance in lockstep, so prefill on any rank stalls the whole
    group; confining it to a shared cadence leaves the steps in between
    entirely to decode. 1 admits every step (the default behavior)."""

    data_parallel_degree: int = 1
    """Data-parallelism parameter. The degree to which the model is replicated
    is dependent on the model type."""

    num_speculative_tokens: int = 0
    """The number of speculative tokens to generate per step.

    If speculative decoding is disabled, this should be 0.
    """

    spec_decode_mixed_verify_width: int = 0
    """Most drafts a decode row verifies on a mixed prefill+decode step,
    which the batch constructor reserves before it admits prompt tokens."""

    dp_ce_balance_timeout_ms: float = -1.0
    """Max time (ms) a CE request's work may be deferred, from arrival,
    while awaiting token-balanced scheduling across DP replicas. -1 disables
    the balancer entirely (requests bind to a replica on arrival; current
    behavior). 0 enables post-cache-weighted placement with late binding but
    never defers work. > 0 additionally defers unbalanced CE work (unbound
    requests and mid-prefill tails) until ``dp_ce_balance_threshold`` is
    met, the deadline expires, or there is nothing else to run."""

    dp_ce_balance_threshold: float = 0.8
    """Per-step CE active-token occupancy across DP replicas (mean/max,
    0-1) at or above which CE work is scheduled without further deferral.
    Only consulted when ``dp_ce_balance_timeout_ms`` > 0."""

    dp_ce_balance_enable_dynamic_chunk_size: bool = False
    """Whether a below-threshold CE step with work on 2+ replicas runs
    immediately with each replica's chunk size reduced to the balance level
    (deferring only the excess). When False, such steps are held whole until
    the threshold is met, a deadline expires, or there is nothing else to
    run."""

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0:
            raise ValueError(
                f"`max_batch_size` must be greater than 0, found {self.max_batch_size}"
            )
        if self.target_tokens_per_batch_ce <= 0:
            raise ValueError(
                f"`target_tokens_per_batch_ce` must be greater than 0, found {self.target_tokens_per_batch_ce}"
            )
        if (
            self.enable_chunked_prefill
            and self.target_tokens_per_batch_ce is None
        ):
            raise ValueError(
                "Need set `target_tokens_per_batch_ce` for the scheduler to enable chunked prefill."
            )
        if self.chunked_prefill_min_chunk_size < 0:
            raise ValueError(
                "`chunked_prefill_min_chunk_size` must be non-negative, found"
                f" {self.chunked_prefill_min_chunk_size}"
            )
        if self.max_request_input_tokens < 0:
            raise ValueError(
                "`max_request_input_tokens` must be non-negative, found"
                f" {self.max_request_input_tokens}"
            )
        if (
            self.max_request_input_tokens > 0
            and self.chunked_prefill_min_chunk_size
            > self.max_request_input_tokens
        ):
            raise ValueError(
                "`chunked_prefill_min_chunk_size` must not exceed "
                "`max_request_input_tokens`, found "
                f"{self.chunked_prefill_min_chunk_size} > "
                f"{self.max_request_input_tokens}"
            )
        if (
            self.max_batch_total_tokens is not None
            and self.max_seq_len is not None
            and self.max_batch_total_tokens < self.max_seq_len
        ):
            raise ValueError(
                f"`max_batch_total_tokens` must be greater than or equal to `max_seq_len`, found {self.max_batch_total_tokens} < {self.max_seq_len}"
            )
        if self.max_batch_size > self.target_tokens_per_batch_ce:
            raise ValueError(
                f"`max_batch_size` must be less than or equal to `target_tokens_per_batch_ce`, found {self.max_batch_size} > {self.target_tokens_per_batch_ce}"
            )
        if not 0.0 <= self.dp_ce_balance_threshold <= 1.0:
            raise ValueError(
                "`dp_ce_balance_threshold` must be in [0, 1], found"
                f" {self.dp_ce_balance_threshold}"
            )
        if self.prefill_coalesce_min_pending < 0:
            raise ValueError(
                "`prefill_coalesce_min_pending` must be non-negative, found"
                f" {self.prefill_coalesce_min_pending}"
            )
        if self.prefill_coalesce_max_held_steps < 0:
            raise ValueError(
                "`prefill_coalesce_max_held_steps` must be non-negative, found"
                f" {self.prefill_coalesce_max_held_steps}"
            )
        if self.prefill_schedule_interval < 1:
            raise ValueError(
                "`prefill_schedule_interval` must be at least 1, found"
                f" {self.prefill_schedule_interval}"
            )

    @classmethod
    def from_pipeline_config(
        cls,
        pipeline_config: PipelineConfig,
        max_batch_size: int,
        memory_plan: MemoryPlan | None,
    ) -> TokenGenerationSchedulerConfig:
        """Builds the scheduler config from the pipeline config and memory plan.

        ``memory_plan`` carries the planned sequence length and batch token
        budget; ``None`` only for pipelines sized without a plan (test echoes).

        Raises:
            ValueError: If :func:`check_spec_decode_mixed_batches` refuses
                ``pipeline_config``.
        """
        check_spec_decode_mixed_batches(pipeline_config)
        assert pipeline_config.model is not None
        speculative = pipeline_config.speculative
        num_speculative_tokens = (
            speculative.num_speculative_tokens or 0
            if speculative is not None
            else 0
        )
        spec_width_policy = SpecWidthPolicy.from_config(
            speculative,
            num_speculative_tokens,
            max_batch_size,
            mixed_steps_verify=(
                pipeline_config.runtime.enable_in_flight_batching
            ),
        )

        return cls(
            max_batch_size=max_batch_size,
            target_tokens_per_batch_ce=pipeline_config.runtime.max_batch_input_tokens,
            max_seq_len=(
                memory_plan.planned_max_length
                if memory_plan is not None
                else None
            ),
            max_batch_total_tokens=(
                memory_plan.planned_max_batch_total_tokens
                if memory_plan is not None
                else None
            ),
            enable_chunked_prefill=pipeline_config.runtime.enable_chunked_prefill,
            chunked_prefill_min_chunk_size=pipeline_config.runtime.chunked_prefill_min_chunk_size,
            max_request_input_tokens=pipeline_config.runtime.max_request_input_tokens,
            enable_in_flight_batching=pipeline_config.runtime.enable_in_flight_batching,
            prefill_coalesce_min_pending=(
                pipeline_config.runtime.prefill_coalesce_min_pending
            ),
            prefill_coalesce_max_held_steps=(
                pipeline_config.runtime.prefill_coalesce_max_held_steps
            ),
            prefill_schedule_interval=(
                pipeline_config.runtime.prefill_schedule_interval
            ),
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            dp_ce_balance_timeout_ms=pipeline_config.runtime.dp_ce_balance_timeout_ms,
            dp_ce_balance_threshold=pipeline_config.runtime.dp_ce_balance_threshold,
            dp_ce_balance_enable_dynamic_chunk_size=pipeline_config.runtime.dp_ce_balance_enable_dynamic_chunk_size,
            num_speculative_tokens=num_speculative_tokens,
            spec_decode_mixed_verify_width=spec_width_policy.max_mixed_width,
        )
