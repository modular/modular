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
"""Configuration types for MAX speculative decoding.

Exposes :class:`SpeculativeConfig`, which controls the speculative decoding
method, the number of draft tokens per step, and how the target verifies
drafts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from max.config import ConfigModel
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from typing_extensions import Self

from .adaptive_width import parse_verify_widths
from .depth_schedule import DepthScheduleEntry, normalize_depth_schedule

__all__ = [
    "MAGIC_DRAFT_TOKEN_ID",
    "SpeculativeConfig",
    "SpeculativeMethod",
    "VerifyWidthRange",
]

MAGIC_DRAFT_TOKEN_ID = 42
"""Sentinel draft-token id for prefill / dummy-draft graph-capture steps.

A row of ``draft_tokens`` whose every position equals this value means "no
real draft prediction to verify": the unified DFlash graphs detect it to zero
out acceptance during prefill, and the overlap pipeline writes it when seeding
draft slots before any real draft exists. Defined here so the graph side
(``architectures``) and the runtime side (``lib``) agree on a single value.
"""

SpeculativeMethod = Literal[
    "eagle", "mtp", "dflash", "dflash2", "dspark", "dfly", "dspine"
]
"""The supported methods for speculative decoding."""

_ONE_TOKEN_PER_STEP: tuple[SpeculativeMethod, ...] = ("eagle", "mtp")
"""Methods that draft one token per step, and so default to a width of 2."""


def _canonical_verify_widths(value: object) -> int | str:
    widths = parse_verify_widths(value)
    return ",".join(map(str, widths)) if isinstance(widths, tuple) else widths


class VerifyWidthRange(BaseModel):
    """One inclusive decode-batch-size range and the drafts to verify in it."""

    batch_start: int = Field(
        description="First decode batch size in the range, inclusive."
    )
    """First decode batch size this range covers, inclusive."""

    batch_end: int = Field(
        description="Last decode batch size in the range, inclusive."
    )
    """Last decode batch size this range covers, inclusive."""

    num_tokens: int = Field(
        description=(
            "How many of the carried drafts the target verifies at these "
            "batch sizes."
        )
    )
    """How many of the carried drafts the target verifies in this range."""


class SpeculativeConfig(ConfigModel):
    """Configures speculative decoding for a pipeline.

    Speculative decoding accelerates token generation by having a small
    draft step propose several candidate tokens that the larger target
    verifies in one forward pass. This class selects the method
    (:attr:`speculative_method`), how many tokens to draft per step
    (:attr:`num_speculative_tokens`), and the knobs that decide how the
    target verifies them (:attr:`synthetic_acceptance_rate`,
    :attr:`use_greedy_acceptance`).

    The CLI surfaces these fields as ``--speculative-method``,
    ``--num-speculative-tokens``,
    ``--num-speculative-tokens-per-batch-size``,
    ``--adaptive-speculative-min-batch-size``,
    ``--num-speculative-tokens-mixed-batch``, and
    ``--synthetic-acceptance-rate``.
    Construct the config directly when configuring a pipeline
    programmatically:

    .. code-block:: python

        from max.pipelines.speculative import SpeculativeConfig

        spec = SpeculativeConfig(
            speculative_method="eagle",
            num_speculative_tokens=3,
        )

    Instances are immutable. Assigning a field after construction raises.
    """

    model_config = ConfigDict(frozen=True, serialize_by_alias=True)

    speculative_method: SpeculativeMethod | None = Field(
        default=None, description="The speculative decoding method to use."
    )
    """The speculative decoding method to use.

    One of ``"eagle"``, ``"mtp"``, ``"dflash"``, ``"dflash2"``,
    ``"dspark"``, ``"dfly"``, or ``"dspine"``. When ``None``, speculative
    decoding is disabled.
    """

    verify_widths: int | str | None = Field(
        default=None,
        alias="num_speculative_tokens",
        validate_default=True,
        description=(
            "One fixed verify width, or comma-separated widths and inclusive "
            "ranges such as 1,3-5 for adaptive verification. The largest "
            "width is the number of draft tokens (K). Unset uses the "
            "method or checkpoint default."
        ),
    )
    """The fixed width or adaptive ladder configured by the user."""

    @field_validator(
        "verify_widths",
        mode="before",
        json_schema_input_type=int | str | list[int] | None,
    )
    @classmethod
    def _resolve_verify_widths(
        cls, value: object, info: ValidationInfo
    ) -> int | str | None:
        if value is None:
            method = info.data.get("speculative_method")
            return 2 if method in _ONE_TOKEN_PER_STEP else None
        return _canonical_verify_widths(value)

    def model_copy(
        self, *, update: Mapping[str, object] | None = None, deep: bool = False
    ) -> Self:
        """Copies the config, resolving width updates under the public key."""
        if update is not None:
            if "verify_widths" in update:
                raise ValueError("Use num_speculative_tokens to update widths")
            if "num_speculative_tokens" in update:
                update = dict(update)
                value = update.pop("num_speculative_tokens")
                update["verify_widths"] = (
                    _canonical_verify_widths(value)
                    if value is not None
                    else None
                )
        return super().model_copy(update=update, deep=deep)

    @property
    def num_speculative_tokens(self) -> int | None:
        """The number of draft tokens, or None to resolve it from the model."""
        widths = self.verify_widths
        return (
            int(widths.rsplit(",", 1)[-1])
            if isinstance(widths, str)
            else widths
        )

    @property
    def adaptive_verify_widths(self) -> tuple[int, ...] | None:
        """The candidate widths when at least two distinct widths are set."""
        widths = self.verify_widths
        return (
            tuple(map(int, widths.split(",")))
            if isinstance(widths, str)
            else None
        )

    num_speculative_tokens_per_batch_size: list[VerifyWidthRange] | None = (
        Field(
            default=None,
            description=(
                "Batch-size schedule for how many drafted tokens to verify, as "
                "inclusive ranges. For example "
                '\'[{"batch_start": 1, "batch_end": 16, "num_tokens": 3}, '
                '{"batch_start": 17, "batch_end": 64, "num_tokens": 1}]\'. '
                "Unset verifies every drafted token."
            ),
        )
    )
    """How many of the drafted tokens the target verifies, by decode batch size.

    A step always drafts :attr:`num_speculative_tokens` proposals; this narrows
    how many of them the target checks.

    Ranges are inclusive on both ends. The first must start at batch size 1 so
    every runtime batch size resolves to a count; gaps and the tail past the
    final range carry the previous count forward, and every count is capped at
    :attr:`num_speculative_tokens` since a step cannot verify more drafts than
    it carries. ``None`` verifies every drafted token, which is the behavior
    when the field is unset.

    Applies to every speculative method. A block drafter (``dflash``, ``dspark``) still
    drafts its whole checkpoint-fixed block, and narrowing changes only how
    much of that block the target verifies. The exception is a count of
    ``0``, where a draft that declares ``supports_zero_draft_rows`` skips the
    draft forward too.
    """

    @property
    def verify_width_schedule(self) -> list[DepthScheduleEntry] | None:
        """The schedule as validated, sorted ``(start, end, count)`` triples.

        ``None`` when no schedule was configured.
        """
        ranges = self.num_speculative_tokens_per_batch_size
        if ranges is None:
            return None
        return [(r.batch_start, r.batch_end, r.num_tokens) for r in ranges]

    @field_validator("num_speculative_tokens_per_batch_size", mode="after")
    @classmethod
    def _validate_verify_width_schedule(
        cls, ranges: list[VerifyWidthRange] | None
    ) -> list[VerifyWidthRange] | None:
        if ranges is None:
            return None
        # Validating here rather than at pipeline build means a malformed
        # schedule fails while the config is being read, next to the value that
        # caused it, instead of minutes into a model load.
        normalized = normalize_depth_schedule(
            [(r.batch_start, r.batch_end, r.num_tokens) for r in ranges]
        )
        return [
            VerifyWidthRange(batch_start=start, batch_end=end, num_tokens=count)
            for start, end, count in normalized
        ]

    adaptive_speculative_min_batch_size: int = Field(
        default=1,
        ge=1,
        description=(
            "Smallest decode batch size that captures every adaptive verify "
            "width. Smaller batches capture only the widest and round a "
            "narrower request up to it. Values above 1 require a width list in "
            "--num-speculative-tokens."
        ),
    )
    """Decode batch size below which only the widest adaptive width is captured.

    Small batches are memory-bound, so narrowing barely changes their step cost
    while each extra width multiplies the captured graphs. Verifying more
    drafts than asked is always correct, since every step drafts them all.
    """

    @model_validator(mode="after")
    def _validate_verify_width_policy(self) -> Self:
        if self.adaptive_verify_widths is None:
            if self.adaptive_speculative_min_batch_size > 1:
                raise ValueError(
                    "--adaptive-speculative-min-batch-size requires a width "
                    "list in --num-speculative-tokens"
                )
        elif self.num_speculative_tokens_per_batch_size is not None:
            raise ValueError(
                "a width list in --num-speculative-tokens and "
                "--num-speculative-tokens-per-batch-size both choose the "
                "verify width; set only one"
            )
        return self

    num_speculative_tokens_mixed_batch: int | None = Field(
        default=None,
        ge=0,
        description=(
            "How many drafted tokens the target verifies on a mixed "
            "prefill+decode batch. Unset uses the count a pure decode batch "
            "of the same size would."
        ),
    )
    """How many of the drafted tokens the target verifies on a mixed batch.

    Narrows for a different reason than
    :attr:`num_speculative_tokens_per_batch_size`: that schedule trades
    acceptance for decode throughput at large batch sizes, while this trades it
    for the latency of the prefill rows sharing the step, which sit on the
    critical path of a prompt's time to first token.

    Capped at :attr:`num_speculative_tokens` where it is read, not here:
    a block draft leaves that width for the architecture to resolve from the
    draft checkpoint, so the ceiling is not yet known at config-validation
    time.

    ``None`` leaves mixed batches on the batch-size schedule, which is the
    behavior when the field is unset. Reachable only alongside
    ``--enable-spec-decode-mixed-batches``; without it a mixed batch verifies
    nothing at all.
    """

    synthetic_acceptance_rate: float | None = Field(
        default=None,
        description=(
            "Synthetic acceptance rate for benchmarking (``0.0`` to ``1.0``). "
            "When set, the rejection sampler bypasses the real "
            "draft/target comparison and accepts each draft position "
            "with a calibrated probability so the mean joint acceptance "
            "across ``num_speculative_tokens`` positions matches this "
            "value. Incompatible with ``per_row_verify``."
        ),
    )
    """A benchmarking-only override that accepts drafts with a calibrated
    probability, ignoring real logits.

    Must be between ``0.0`` and ``1.0``. When set, each draft position is
    accepted with a probability calibrated so that the mean joint
    acceptance across :attr:`num_speculative_tokens` positions matches this
    value, so with either :attr:`synthetic_acceptance_schedule` the mean
    accepted length, bonus token included, is ``1 + rate * K``. Use it to
    model hypothetical speedups without changing the draft model; leave
    unset for real serving. A Mach engine serves an artifact
    exported with it only when ``--synthetic-acceptance-length`` passes the
    mean accepted length it records.
    """

    @field_validator("synthetic_acceptance_rate")
    @classmethod
    def _validate_synthetic_acceptance_rate(
        cls, v: float | None
    ) -> float | None:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(
                "synthetic_acceptance_rate must be between 0.0 and 1.0,"
                f" got {v}"
            )
        return v

    synthetic_acceptance_schedule: Literal["geometric", "minimum_variance"] = (
        Field(
            default="geometric",
            description=(
                "How a synthetic acceptance rate spreads over the draft "
                "positions. ``geometric`` accepts every position with one "
                "calibrated probability. ``minimum_variance`` accepts the "
                "leading positions outright and one more with the remaining "
                "probability, as vLLM's ``synthetic_acceptance_length`` "
                "does. Both reach a mean accepted length of "
                "``1 + rate * num_speculative_tokens``. Needs "
                "``synthetic_acceptance_rate``."
            ),
        )
    )
    """The per-position shape of :attr:`synthetic_acceptance_rate`.

    ``minimum_variance`` matches the accepted-length distribution vLLM,
    SGLang and ATOM simulate for a golden acceptance length, not only its
    mean.
    """

    @model_validator(mode="after")
    def _validate_synthetic_acceptance_schedule(self) -> Self:
        if (
            self.synthetic_acceptance_schedule != "geometric"
            and self.synthetic_acceptance_rate is None
        ):
            raise ValueError(
                "synthetic_acceptance_schedule needs synthetic_acceptance_rate"
            )
        return self

    use_relaxed_acceptance_for_thinking: bool = Field(
        default=False,
        description=(
            "Enables relaxed acceptance for speculative decoding "
            "draft positions inside a ``<think>...</think>`` block. The "
            "target's top-N candidates (filtered by a probability "
            "threshold ``top1_prob - relaxed_delta``) are compared "
            "against the draft token; matching any candidate accepts "
            "the draft. Outside the thinking span, the existing strict "
            "acceptance rule still applies. Requires "
            "``draft_proposal='argmax'``."
        ),
    )

    relaxed_topk: int = Field(
        default=10,
        description=(
            "Top-N candidates from the target distribution to consider "
            "when relaxed acceptance is active. Ignored when "
            "``use_relaxed_acceptance_for_thinking`` is ``False``."
        ),
    )

    relaxed_delta: float = Field(
        default=0.6,
        description=(
            "Probability gap below the top-1 candidate inside which "
            "candidates remain eligible for relaxed acceptance. A draft "
            "token is accepted if it matches any top-N candidate whose "
            "probability is at least ``top1_prob - relaxed_delta``. "
            "Ignored when ``use_relaxed_acceptance_for_thinking`` is "
            "``False``."
        ),
    )

    use_greedy_acceptance: bool = Field(
        default=False,
        description=(
            "Use greedy (argmax) draft acceptance instead of the stochastic "
            "sampler. The greedy path has no mid-graph allocation, so the "
            "fused speculative graph can be CUDA-graph captured. Valid only "
            "for greedy serving (temperature 0, top_k 1); incompatible with "
            "relaxed and synthetic acceptance."
        ),
    )

    draft_proposal: Literal["argmax", "sampled"] = Field(
        default="argmax",
        description=(
            "How the draft model proposes tokens. 'argmax' (default) "
            "proposes deterministically. 'sampled' makes the draft sample "
            "its own proposal and keep the distribution it drew from, so "
            "verification runs true speculative sampling instead of "
            "typical acceptance. Incompatible with "
            "``use_relaxed_acceptance_for_thinking``. An architecture that "
            "cannot sample its draft refuses 'sampled' at startup."
        ),
    )

    draft_head_parallelism: Literal["device0", "replica"] = Field(
        default="device0",
        description=(
            "Where a data-parallel block draft runs its sequential head. "
            "'device0' (default) runs it on device 0 over the whole batch. "
            "'replica' runs it on each replica's own device over that "
            "replica's rows, trading extra device memory for a shorter "
            "draft step. Has no effect without data parallelism or on an "
            "architecture whose draft head is not split."
        ),
    )

    draft_probs_layout: Literal["device0", "replica"] = Field(
        default="device0",
        description=(
            "Where the sampled draft's proposal distributions live between "
            "steps. 'device0' (default) keeps one ``[batch, K, vocab]`` "
            "tensor on device 0. 'replica' keeps each data-parallel "
            "replica's rows on its own device and verifies them there, "
            "which drops the allgather onto device 0 and the verify's "
            "single-device cost. Requires ``draft_proposal='sampled'`` and "
            "``draft_head_parallelism='replica'``; the engine feeding the "
            "graph has to bind one distribution per replica. MAX Serve's "
            "speculative pipeline does not."
        ),
    )

    logits_delivery: Literal["allgather", "replica"] = Field(
        default="allgather",
        description=(
            "How the lm_head's logits reach the devices that read them. "
            "'allgather' (default) gathers the whole batch's logits onto "
            "every device. 'replica' delivers each data-parallel replica "
            "only its own rows, moving one eighth of the bytes at DP8, for "
            "the verify and the draft head both. Each replica's rows are "
            "padded to the widest replica's first, so any split of the batch "
            "works. Requires ``draft_probs_layout='replica'`` and "
            "``draft_head_parallelism='replica'``."
        ),
    )

    bitmask_side_stream: bool = Field(
        default=False,
        description=(
            "Copies the constrained-decoding bitmask to the device on its own "
            "stream, issued before the target forward, so the copy overlaps "
            "the forward instead of following it. The copy still waits for "
            "the host to publish the masks, and the graph's inputs do not "
            "change. Applies to a block draft; verified on CUDA only."
        ),
    )

    logit_penalties: bool = Field(
        default=False,
        description=(
            "Declares presence/frequency penalty inputs on the fused "
            "speculative graph and applies them to the verified logits "
            "before acceptance. It takes effect only in an engine that feeds "
            "those inputs. MAX Serve's speculative pipeline doesn't, and a "
            "block draft refuses them."
        ),
    )

    per_row_verify: bool = Field(
        default=False,
        description=(
            "The fused graph verifies a per-row prefix of the drafts, "
            "chosen on the device from the drafts' confidence scores, "
            "with the step's total verify width kept fixed per "
            "data-parallel replica. The export emits those scores beside "
            "the drafts. It takes effect only in an engine that feeds the "
            "scores and the calibrator coefficients; MAX Serve's "
            "speculative pipeline does not, and refuses its first step. "
            "Incompatible with ``synthetic_acceptance_rate``."
        ),
    )

    draft_score_source: Literal["head", "head_free"] | None = Field(
        default=None,
        description=(
            "Where the fused graph fills the per-position draft scores "
            "from, when the export emits them: 'head' mounts the drafter's "
            "checkpoint confidence head and emits its raw float32 score "
            "per draft position; 'head_free' scores each position with the "
            "log-odds of its top token computed from the drafter's own "
            "biased sampling logits, with no head mounted. Unset scores "
            "head-free, the same as 'head_free'. The export's sidecar "
            "records the source; the route must wire it."
        ),
    )

    @model_validator(mode="after")
    def _validate_draft_proposal(self) -> Self:
        if (
            self.draft_proposal == "sampled"
            and self.use_relaxed_acceptance_for_thinking
        ):
            raise ValueError(
                "draft_proposal='sampled' cannot be combined with"
                " use_relaxed_acceptance_for_thinking: relaxed acceptance"
                " takes the drafted token to be the draft's argmax, which a"
                " sampled proposal does not guarantee"
            )
        if self.draft_probs_layout == "replica" and (
            self.draft_proposal != "sampled"
            or self.draft_head_parallelism != "replica"
        ):
            raise ValueError(
                "draft_probs_layout='replica' needs draft_proposal='sampled'"
                " and draft_head_parallelism='replica': the distributions"
                " are drawn on each replica's device and stay there"
            )
        if self.logits_delivery == "replica" and (
            self.draft_probs_layout != "replica"
            or self.draft_head_parallelism != "replica"
        ):
            raise ValueError(
                "logits_delivery='replica' needs draft_probs_layout='replica'"
                " and draft_head_parallelism='replica': it hands each device"
                " only its own replica's logits, which only those layouts"
                " read"
            )
        return self

    @model_validator(mode="after")
    def _validate_per_row_verify_proposal(self) -> Self:
        self.check_per_row_acceptance()
        return self

    def check_per_row_acceptance(self) -> None:
        """Checks that the per-row verify's config is self-consistent.

        Drivers call this again because ``model_copy`` skips validators.

        Raises:
            ValueError: If per-row verification conflicts with another
                configured option.
        """
        # A block draft's sampled arm keeps its own distributions, and no
        # consumer reads the scores the per-row verify needs there.
        if (
            self.per_row_verify
            and self.draft_proposal != "argmax"
            and self.is_block_draft()
        ):
            raise ValueError(
                "per_row_verify needs draft_proposal='argmax': a block "
                "draft's sampled arm draws its own proposals and keeps "
                "their distributions, and no consumer reads scores there"
            )
        if self.per_row_verify and self.synthetic_acceptance_rate is not None:
            raise ValueError(
                "per_row_verify cannot be combined with"
                " synthetic_acceptance_rate: the synthetic verdict"
                " accepts from a uniform step count, so it can count"
                " drafts a row did not verify"
            )
        # The scores ride the graph's outputs only with per-row verify, so a
        # source without it would mount a head whose output nothing reads.
        if self.draft_score_source is not None and not self.per_row_verify:
            raise ValueError("draft_score_source needs per_row_verify")

    @model_validator(mode="after")
    def _validate_draft_score_source_needs_per_row_verify(self) -> Self:
        self.check_per_row_acceptance()
        return self

    @field_validator("relaxed_topk")
    @classmethod
    def _validate_relaxed_topk(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"relaxed_topk must be >= 1, got {v}")
        return v

    @field_validator("relaxed_delta")
    @classmethod
    def _validate_relaxed_delta(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(
                f"relaxed_delta must be between 0.0 and 1.0, got {v}"
            )
        return v

    _config_file_section_name: str = "speculative_config"

    @property
    def draft_width(self) -> int:
        """The number of tokens drafted per step.

        Set for every config the pipeline builds: the architecture supplies
        it for checkpoints that fix it, and the rest take the default.
        """
        assert self.num_speculative_tokens is not None, (
            "num_speculative_tokens is unset; the config was not built by"
            " PipelineConfig.from_args()."
        )
        return self.num_speculative_tokens

    def is_eagle(self) -> bool:
        """Returns whether the configured method is EAGLE.

        EAGLE drafts share the target's embedding and ``lm_head`` layers
        and read the target's hidden states.
        """
        return self.speculative_method == "eagle"

    def is_mtp(self) -> bool:
        """Returns whether the configured method is multi-token prediction (MTP)."""
        return self.speculative_method == "mtp"

    def is_dflash(self) -> bool:
        """Returns whether the configured method is a DFlash block draft.

        True for both ``"dflash"`` and ``"dflash2"``: v2 keeps v1's fused
        graph shape and block-drafting contract. Each fused graph is built
        for one drafter, though, so the v1 and Eagle arms in ``lib.config``
        exclude v2 and a v2 target gets its own arm. Use :meth:`is_dflash2`
        where they differ, and :meth:`is_block_draft` where only "the draft
        arrives a block at a time" matters.
        """
        return self.speculative_method in ("dflash", "dflash2")

    def is_dflash2(self) -> bool:
        """Returns whether the configured method is DFlash2 specifically."""
        return self.speculative_method == "dflash2"

    def is_dspark(self) -> bool:
        """Returns whether the configured method is a DSpark block draft.

        DSpark drafts a block at a time like DFlash, but its drafts run a
        different step, so it is a method of its own rather than a DFlash
        variant.
        """
        return self.speculative_method == "dspark"

    def is_block_draft(self) -> bool:
        """Returns whether the draft proposes a block of tokens per step.

        True for every method outside the one-token-per-step methods
        (``"eagle"``, ``"mtp"``): ``"dflash"``, ``"dflash2"``,
        ``"dspark"``, ``"dfly"`` and ``"dspine"``. Pipeline-class selection
        and KV cache sizing branch on this; selecting a fused graph
        branches on the method itself.
        """
        return (
            self.speculative_method is not None
            and self.speculative_method not in _ONE_TOKEN_PER_STEP
        )
