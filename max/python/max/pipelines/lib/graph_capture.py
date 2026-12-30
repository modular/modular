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
"""Centralized graph capture runner for overlap serving.

Flow:
- Model worker creates the runner and executes pre-ready warmup.
- Warmup probes a set of cache lengths (``KVCacheParams.graph_capture_probe_
  cache_lengths``); for each ``(batch_size, q, cache_length)`` it resolves the
  dispatch metadata (via ``KVCacheParams.resolve_attn_key``), captures one
  device graph per distinct key, and records the
  ``BatchCharacteristics -> GraphKey`` mapping plus the set of recorded cache
  lengths.
- Attention dispatch metadata is prepared exactly once, by the KV cache
  manager's ``runtime_inputs(batch_characteristics=...)`` -- the same code path
  used at replay -- so capture and replay agree by construction.
- Serving replays by bucketing the runtime cache length up to a recorded length
  and looking up the recorded ``GraphKey`` (a pure CPU lookup; no resolver
  kernel op on the hot path). ``q_max_seq_len`` must be ``1 + w`` for one of the
  captured verify widths ``w``; any other value raises ``RuntimeError``.
"""

from __future__ import annotations

import bisect
import logging
import os
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from functools import cached_property
from itertools import islice
from typing import Any

import numpy as np
from max._core.driver import _release_buffers_to_borrowed
from max.driver import Buffer, batch_inplace_copy
from max.engine import Model
from max.nn.kv_cache import (
    BatchCharacteristics,
    CacheLeafParamInterface,
    KVCacheParamInterface,
    recurrent_leaves,
)
from max.nn.kv_cache.utils import AttnKeyInterface, MultiAttnKey
from max.nn.outputs import LogitRows
from max.profiler import traced
from max.tensor.compilation import CompiledCallable
from tqdm import tqdm

from .interfaces import (
    ModelInputs,
    ModelOutputs,
    UnifiedEagleOutputs,
    next_token_logits_for,
)

logger = logging.getLogger("max.pipelines")


# Captured device graphs are keyed by
GraphEntry = tuple[tuple[Buffer, ...], ModelOutputs]
# Builds warmup model inputs for a ``(batch_size, batch_characteristics)`` pair.
# The characteristics drive the KV manager so dispatch metadata is prepared for
# the probed cache length.
WarmupModelInputs = Callable[
    [int, BatchCharacteristics], AbstractContextManager[ModelInputs]
]


_HOST_INPUT_GUARD_ENV = "MODULAR_DEBUG_CAPTURE_HOST_INPUTS"
"""Enables the captured-host-input guard. ``report`` or ``abort``; unset is off.

``report`` logs each offending input once and keeps replaying, so a single run
enumerates every candidate; ``abort`` raises on the first one. The two modes
mirror ``MOJO_STDLIB_SIMD_UNINIT_CHECK``, which makes the same trade for the
same reason: when a run is expensive, iterating one site at a time is not
affordable.
"""

_HOST_INPUT_GUARD_MODES = ("report", "abort")
_HOST_INPUT_GUARD_OFF = ("", "0", "off", "false", "no")


def _resolve_host_input_guard_mode() -> str | None:
    """Returns the configured guard mode, or ``None`` when the guard is off.

    Raises:
        ValueError: If the variable is set to something other than ``report``,
            ``abort``, or a recognized off value.
    """
    raw = os.environ.get(_HOST_INPUT_GUARD_ENV, "").strip().lower()
    if raw in _HOST_INPUT_GUARD_OFF:
        return None
    if raw not in _HOST_INPUT_GUARD_MODES:
        raise ValueError(
            f"Invalid {_HOST_INPUT_GUARD_ENV}={raw!r}. Use one of "
            f"{list(_HOST_INPUT_GUARD_MODES)}, or unset to disable."
        )
    return raw


def _host_input_diagnostic(
    name: str, index: int, captured: Buffer, live: Buffer
) -> str | None:
    """Reports a host-resident graph input whose value changed since capture.

    Replay runs no host code, so anything an op derived on the host from this
    input at capture time -- an allocation size, a launch extent, a tile
    geometry -- is baked into the recorded graph nodes and will not be
    recomputed. The per-replay refresh copies tensor bytes into the stable
    buffers the recorded nodes read from, which fixes values read through a
    device pointer and cannot fix a derived one. A changed value here means any
    such derived quantity is stale for this replay.

    **What this does not establish.** A changed value is a *candidate*, not a
    defect: an input read only through a device pointer changes every step and
    is refreshed correctly by the copy this check precedes. Confirming a real
    defect means finding host code that consumed the value at capture. Equally,
    silence is not proof of safety -- it means no host input changed, and says
    nothing about a stale quantity derived from something that is not a graph
    input at all. Treat a report as a place to look, not a verdict.

    Args:
        name: The input's name from the model's input metadata.
        index: Its position in the model's input list, for when the name is
            unavailable.
        captured: The buffer the graph was captured with, read before the
            per-replay refresh overwrites it.
        live: The value this replay is about to install.

    Returns:
        A diagnostic naming the input and both values, or ``None`` if the value
        is unchanged.
    """
    if captured.dtype == live.dtype and captured.shape == live.shape:
        captured_np = captured.to_numpy()
        live_np = live.to_numpy()
        if np.array_equal(captured_np, live_np):
            return None
        detail = f"captured={captured_np!r} live={live_np!r}"
    else:
        detail = (
            f"captured={captured.dtype}{list(captured.shape)} "
            f"live={live.dtype}{list(live.shape)}"
        )
    return (
        f"Captured host input {name!r} (index {index}) changed since capture: "
        f"{detail}. Replay runs no host code, so any allocation size, launch "
        "extent or tile geometry an op derived from this value at capture is "
        "frozen at the captured value and is stale for this replay. Either "
        "make the value a capture characteristic so each distinct value gets "
        "its own recorded graph, or pin it to a constant upper bound so "
        "capture and replay agree."
    )


def _release_graph_capture_outputs_to_borrowed(
    outputs: ModelOutputs,
) -> ModelOutputs:
    """Returns graph-capture warmup outputs as borrowed wrappers.

    The returned buffers continue to point at the same storage, but later
    captures or replays may overwrite that memory.
    """
    scalar_fields = [
        name
        for name in (
            "logits",
            "next_token_logits",
            "num_accepted_draft_tokens",
            "next_tokens",
            "next_draft_tokens",
            "next_draft_probs_full",
        )
        if isinstance(getattr(outputs, name, None), Buffer)
    ]
    scalars = [getattr(outputs, name) for name in scalar_fields]
    taps = tuple(outputs.hidden_states)

    replicas = (
        outputs.next_draft_probs_replicas or []
        if isinstance(outputs, UnifiedEagleOutputs)
        else []
    )
    if not scalars and not taps and not replicas:
        return outputs

    released = iter(_release_buffers_to_borrowed([*scalars, *taps, *replicas]))
    borrowed = {name: next(released) for name in scalar_fields}
    hidden_states = tuple(islice(released, len(taps)))
    outputs = replace(
        outputs,
        logits=borrowed.get("logits", outputs.logits),
        next_token_logits=borrowed.get(
            "next_token_logits", outputs.next_token_logits
        ),
        next_tokens=borrowed.get("next_tokens", outputs.next_tokens),
        hidden_states=hidden_states or outputs.hidden_states,
    )
    if isinstance(outputs, UnifiedEagleOutputs):
        outputs = replace(
            outputs,
            num_accepted_draft_tokens=borrowed.get(
                "num_accepted_draft_tokens", outputs.num_accepted_draft_tokens
            ),
            next_draft_tokens=borrowed.get(
                "next_draft_tokens", outputs.next_draft_tokens
            ),
            next_draft_probs_full=borrowed.get(
                "next_draft_probs_full", outputs.next_draft_probs_full
            ),
            next_draft_probs_replicas=list(released)
            or outputs.next_draft_probs_replicas,
        )
    return outputs


def _pack_model_graph_key(key: AttnKeyInterface) -> int:
    """Maps a capture key to a uint64 for the C++ capture layer."""
    return hash(key) & 0xFFFFFFFFFFFFFFFF


def debug_verify_replay_refusal(
    kv_params: CacheLeafParamInterface,
    *,
    holds_request_state: bool = False,
) -> str | None:
    """Returns why launch-trace verification must not run over this model.

    ``debug_verify_replay`` executes the step eagerly on the live buffers
    and then replays the captured graph over the same ones, so state an op
    advances in place -- the pools a recurrent/state-space leaf owns, or a
    registered decoder's request-state store held outside the KV cache
    (refused whether its pools update in place or from graph outputs,
    since the runner cannot tell which) -- moves
    twice per verified replay and every request after the first decodes
    from corrupt state. Attention pages only append idempotently, so an
    attention-only model returns ``None`` and verifies safely.

    The runner sees only the KV-params tree, so a store outside it is the
    pipeline's signal to pass: ``_refuse_debug_verify_over_recurrent_state``
    reads it off the pipeline model.
    """
    states = recurrent_leaves(kv_params)
    if not states and not holds_request_state:
        return None
    sites: list[str] = []
    if states:
        leaf_ids = sorted(
            {region.leaf_id for state in states for region in state.regions}
        )
        sites.append(
            f"in-place recurrent state (leaves: {', '.join(leaf_ids)})"
        )
    if holds_request_state:
        sites.append("in-place request state held outside the KV cache")
    return (
        "debug_verify_replay is unsupported for a model that advances "
        f"{' and '.join(sites)}. "
        "Launch-trace verification executes the step eagerly on the live "
        "state buffers and then replays it, so state a step advances in "
        "place advances twice and corrupts every request decoded after "
        "the first. Attention-only models append idempotently and stay "
        "verifiable. Unset debug_verify_replay to run this model under "
        "device graph capture."
    )


def _captured_output_name(path: str) -> str | None:
    """Returns the ``ModelOutputs`` field a captured leaf path names.

    A graph that also returns state wraps each group in a tuple, which
    prefixes the path with the group's position.
    """
    position, _, rest = path.partition(".")
    if position.isdigit() and rest:
        path = rest
    group, _, leaf = path.partition(".")
    if group == "logits":
        # A unified tail's one tensor sits at the leaf, not in a group.
        return leaf or "logits"
    if group in ("hidden_states", "state"):
        return group
    return None


def _model_outputs_from_paths(
    paths: Sequence[str],
    buffers: Sequence[Buffer],
    logit_row_kind: LogitRows,
    tap_count: int = 0,
) -> ModelOutputs:
    """Maps a captured graph's outputs to their ``ModelOutputs`` fields.

    A compiled decoder names its outputs by the traced tree, so each buffer
    goes to the field its path names; a positional mapping would shift a
    buffer into the wrong field whenever the graph returns more than one
    output. A tree that names none of the fields -- a positional tree, or a
    graph-API decoder's, which has no traced tree -- maps its buffers in
    ``ModelOutputs`` field order: one logits leaf plus the taps. That order
    has no ``logit_offsets`` slot, so the fallback assumes no captured buffer
    is one. A named tree with no
    ``logits`` leaf fails the assert below; no decoder returns one today.
    Either way a graph with one logits tensor gets the next-token field from
    :func:`~max.pipelines.lib.interfaces.next_token_logits_for`.

    Args:
        paths: The traced tree's leaf path of each buffer, one per buffer, or
            none for a graph-API decoder.
        buffers: The graph's output buffers.
        logit_row_kind: The rows the decoder projected.
        tap_count: The declared taps. A graph-API decoder that returns the
            logits and one tensor per tap maps to those fields. A per-device
            tap returns one buffer per device, which this split does not
            cover.

    Raises:
        ValueError: If a buffer's path names a group this mapping lacks, or
            the paths and buffers differ in count.
    """
    if paths and len(paths) != len(buffers):
        raise ValueError(
            f"the graph returned {len(buffers)} buffers for {len(paths)} "
            "traced output leaves"
        )
    names = [_captured_output_name(path) for path in paths]
    if not any(names):
        first, *rest = buffers
        if tap_count and len(rest) == tap_count:
            return ModelOutputs(
                logits=first,
                next_token_logits=next_token_logits_for(
                    first, None, logit_row_kind
                ),
                hidden_states=tuple(rest),
            )
        return ModelOutputs(
            logits=first,
            next_token_logits=next_token_logits_for(
                first, rest[0] if rest else None, logit_row_kind
            ),
            next_tokens=rest[1] if len(rest) > 1 else None,
            hidden_states=tuple(rest[2:]),
        )
    logits: Buffer | None = None
    next_token_logits: Buffer | None = None
    hidden_states: list[Buffer] = []
    for path, name, buffer in zip(paths, names, buffers, strict=True):
        if name == "logits":
            logits = buffer
        elif name == "next_token_logits":
            next_token_logits = buffer
        elif name == "hidden_states":
            hidden_states.append(buffer)
        elif name not in ("logit_offsets", "state"):
            raise ValueError(
                f"captured output {path!r} names no ModelOutputs field"
            )
    assert logits is not None
    return ModelOutputs(
        logits=logits,
        next_token_logits=next_token_logits_for(
            logits, next_token_logits, logit_row_kind
        ),
        hidden_states=tuple(hidden_states),
    )


class ServeGraphCaptureRunner:
    """Central owner for serve-time graph capture state."""

    def __init__(
        self,
        *,
        model: Model | CompiledCallable[..., Any],
        kv_params: KVCacheParamInterface,
        warmup_model_inputs: WarmupModelInputs,
        max_cache_length_upper_bound: int,
        max_batch_size: int,
        num_speculative_tokens: int = 0,
        skip_output_count: int = 0,
        widths_by_batch_size: Sequence[Sequence[int]] | None = None,
        logit_row_kind: LogitRows = LogitRows.LAST,
        tap_count: int = 0,
    ) -> None:
        # A ModuleV3 callable adds its signal buffers to every call of its
        # engine model, so capture, replay and verification add them too.
        self._compiled = model if isinstance(model, CompiledCallable) else None
        self._logit_row_kind = logit_row_kind
        self._tap_count = tap_count
        self._engine_model = (
            model.engine_model if isinstance(model, CompiledCallable) else model
        )
        self._warmup_model_inputs = warmup_model_inputs
        self._num_speculative_tokens = num_speculative_tokens
        # Resolved once: replay is the hot path graph capture exists to keep
        # free of host work, so when the guard is off the only cost it adds is
        # this attribute being falsy.
        self._host_input_guard_mode = _resolve_host_input_guard_mode()
        self._host_inputs_reported: set[str] = set()
        if max_cache_length_upper_bound < 1:
            raise ValueError(
                "Decode graph capture requires a positive decode "
                "max-cache length upper bound."
            )
        self._max_cache_length_upper_bound = max_cache_length_upper_bound
        if max_batch_size < 1:
            raise ValueError(
                "Device graph capture requires a positive decode capture "
                "batch-size upper bound."
            )
        self._max_batch_size = max_batch_size

        # Dispatch resolution + probe lengths live on the KV cache params.
        self._kv_params = kv_params
        self._is_spec_decode = num_speculative_tokens > 0
        # The scores and per-row verify outputs sit ahead of any
        # distribution; from_buffers skips them.
        self._skip_output_count = skip_output_count

        # ``batch_size -> verify widths``. Only a batch size's own row is
        # reachable, so only that row is probed there.
        self._widths_by_batch_size = [
            sorted(set(row))
            for row in widths_by_batch_size or [[num_speculative_tokens]]
        ]
        widths = sorted(
            {
                width
                for batch_size in range(1, self._max_batch_size + 1)
                for width in self._probe_verify_widths(batch_size)
            }
        )
        for width in widths:
            if not 0 <= width <= num_speculative_tokens:
                raise ValueError(
                    f"Verify width {width} is outside [0, "
                    f"{num_speculative_tokens}]: a step cannot verify more "
                    "drafts than it carries."
                )
        self._verify_widths = widths
        # Block drafts (DFlash) run at q=num_draft_tokens_per_step; autoregressive
        # drafts (eagle/mtp) run at q=1.
        self._draft_q_at_capture = kv_params.num_draft_tokens_per_step

        self.graph_entries: dict[AttnKeyInterface, GraphEntry] = {}
        # Maps a probed ``(batch_size, q, cache_length)`` to the captured graph.
        # Many cache lengths can map to one ``GraphKey`` (one captured graph).
        self._records: dict[BatchCharacteristics, AttnKeyInterface] = {}
        # Sorted, distinct cache lengths recorded during capture (the snap set).
        self._recorded_cache_lengths: list[int] = []

    def release_graph(self, key: AttnKeyInterface) -> None:
        """Releases a single captured graph and its working memory.

        Drops the runner's entry for ``key`` (input + output buffer handles)
        and asks the engine to release the underlying device graph. Safe to
        call when ``key`` is not currently captured: the runner-side ``pop``
        becomes a no-op and the engine-side release is itself a no-op for
        unknown keys.
        """
        self.graph_entries.pop(key, None)
        self._engine_model.release_captured_graph(_pack_model_graph_key(key))

    def _engine_inputs(self, buffers: Sequence[Buffer]) -> list[Buffer]:
        """Returns ``buffers`` with the signal buffers in their place."""
        if self._compiled is None:
            return list(buffers)
        return self._compiled.engine_inputs(buffers)

    def _model_outputs_by_name(self, buffers: Sequence[Buffer]) -> ModelOutputs:
        """Maps a captured graph's outputs to their ``ModelOutputs`` fields."""
        paths: list[str] = []
        if self._compiled is not None:
            # A distributed leaf returns one buffer per device of its mesh.
            for path, layout in zip(
                self._compiled.out_tree.leaf_paths,
                self._compiled.out_layouts,
                strict=True,
            ):
                paths.extend([path] * layout.mesh.num_devices)
        return _model_outputs_from_paths(
            paths, buffers, self._logit_row_kind, self._tap_count
        )

    def _probe_verify_widths(self, batch_size: int) -> list[int]:
        """Returns the verify widths to capture for ``batch_size``."""
        table = self._widths_by_batch_size
        return table[min(batch_size, len(table) - 1)]

    def captures_verify_width(self, verify_width: int) -> bool:
        """Whether warmup recorded any graph at this verify width."""
        return verify_width in self._verify_widths

    def _resolve_graph_key(
        self, batch_size: int, cache_length: int, q_max_seq_len: int
    ) -> AttnKeyInterface:
        """Resolves the ``GraphKey`` for a ``(batch_size, q, cache_length)`` shape.

        Resolves the verify-width dispatch metadata tree and, under speculative
        decoding, the draft-width tree via the KV cache params, then folds them
        into one capture key. Each tree is a leaf :class:`AttnKey` or a
        ``MultiAttnKey`` mirroring the cache tree. Calls the
        resolver kernel op, so it is used at warmup only.
        """
        children: dict[str, AttnKeyInterface] = {}
        children["verify"] = self._kv_params.resolve_attn_key(
            batch_size, q_max_seq_len, cache_length
        )
        if self._is_spec_decode and self._draft_q_at_capture > 0:
            # Block drafts (DFlash) run the draft at q=num_draft_tokens_per_step;
            # autoregressive drafts (eagle/mtp) run at q=1. Resolve the draft
            # dispatch key at that width so the captured-graph identity matches
            # the shape actually executed. A cache that stages no draft
            # dispatch reports a width of 0 and has no draft key.
            children["draft"] = self._kv_params.resolve_attn_key(
                batch_size, self._draft_q_at_capture, cache_length
            )
        return MultiAttnKey.from_dict(children)

    @traced
    def warmup_pre_ready(self) -> None:
        """Captures decode buckets before the worker becomes ready."""
        logger.info(
            "Pre-capturing overlap device graphs for decode batch sizes [1..%d] "
            "at verify widths %s with num_steps=1.",
            self._max_batch_size,
            self._verify_widths,
        )
        probe_lengths: set[int] = set()
        for width in self._verify_widths:
            probe_lengths.update(
                self._kv_params.graph_capture_probe_cache_lengths(
                    self._max_cache_length_upper_bound, width + 1
                )
            )
        recorded_lengths: set[int] = set()
        # Capture largest-first so peak allocations
        # happen up front and oversized configs fail fast.
        probes = sorted(
            (
                (width, batch_size)
                for batch_size in range(1, self._max_batch_size + 1)
                for width in self._probe_verify_widths(batch_size)
            ),
            reverse=True,
        )
        for q_max_seq_len, batch_size in tqdm(
            [(width + 1, batch_size) for width, batch_size in probes],
            desc="Capturing device graph shapes",
        ):
            for cache_length in sorted(probe_lengths, reverse=True):
                recorded_lengths.add(cache_length)
                graph_key = self._resolve_graph_key(
                    batch_size, cache_length, q_max_seq_len
                )
                # Record every probed length so replay can bucket to any of
                # them; many lengths share one captured graph.
                self._records[
                    BatchCharacteristics(
                        batch_size=batch_size,
                        max_prompt_length=q_max_seq_len,
                        max_cache_valid_length=cache_length,
                    )
                ] = graph_key
                if graph_key in self.graph_entries:
                    continue

                # Prepare dispatch metadata once, via the same KV-manager path
                # used at replay (``runtime_inputs(batch_characteristics=...)``).
                batch_characteristics = BatchCharacteristics(
                    batch_size=batch_size,
                    max_prompt_length=q_max_seq_len,
                    max_cache_valid_length=cache_length,
                )
                with self._warmup_model_inputs(
                    batch_size, batch_characteristics
                ) as model_inputs:
                    input_buffers = model_inputs.buffers
                    output_buffers = self._engine_model.capture(
                        _pack_model_graph_key(graph_key),
                        *self._engine_inputs(input_buffers),
                    )
                    if not self._is_spec_decode:
                        outputs = self._model_outputs_by_name(output_buffers)
                    else:
                        outputs = UnifiedEagleOutputs.from_buffers(
                            output_buffers,
                            skip=self._skip_output_count,
                        )
                    # Graph-capture warmup keeps many output handles alive. Drop
                    # Python-side ownership so later captures can reuse the same
                    # memory-manager-backed storage.
                    outputs = _release_graph_capture_outputs_to_borrowed(
                        outputs
                    )
                    # The raw capture result still owns the outputs, and with
                    # them this graph's working memory; free it before the
                    # next capture so that capture can reuse the block.
                    del output_buffers
                    self.graph_entries[graph_key] = (input_buffers, outputs)

        self._recorded_cache_lengths = sorted(recorded_lengths)
        logger.info(
            "Captured %d distinct device graphs from %d probe records at "
            "verify widths %s (%d recorded cache lengths).",
            len(self.graph_entries),
            len(self._records),
            self._verify_widths,
            len(self._recorded_cache_lengths),
        )

        logger.info("Awaiting remaining device graph instantiation threads.")
        t0 = time.perf_counter()
        self._engine_model._await_device_graphs()
        logger.info(
            "Device graph instantiation complete in %.3fs.",
            time.perf_counter() - t0,
        )

        logger.info(
            "Overlap device graph pre-capture complete for decode batch sizes "
            "[1..%d] with num_steps=1.",
            self._max_batch_size,
        )

    @cached_property
    def _host_input_names(self) -> list[str]:
        """Returns the engine model's input names, by replay buffer position.

        ``captured_inputs`` holds every engine model input but the signal
        buffers, which ``replay`` adds where the graph takes them, so their
        names are left out here for positions to line up.
        """
        names = [
            spec.name or f"<input {index}>"
            for index, spec in enumerate(self._engine_model.input_metadata)
        ]
        compiled = self._compiled
        if compiled is not None and compiled.signal_buffers:
            count = len(compiled.signal_buffers)
            at = compiled.signal_buffer_index
            if at is None:
                at = len(names) - count
            del names[at : at + count]
        return names

    def _guard_host_input(
        self, index: int, captured: Buffer, live: Buffer
    ) -> None:
        """Applies the configured guard to one host-resident replay input."""
        name = self._host_input_names[index]
        diagnostic = _host_input_diagnostic(name, index, captured, live)
        if diagnostic is None:
            return
        if self._host_input_guard_mode == "abort":
            raise RuntimeError(diagnostic)
        # Report mode: one line per input, so a long run enumerates the
        # candidates instead of repeating one of them every step.
        if name not in self._host_inputs_reported:
            self._host_inputs_reported.add(name)
            logger.warning(diagnostic)

    def _bucket_cache_length(self, cache_length: int) -> int:
        """Rounds a runtime cache length up to the nearest recorded length.

        The recorded lengths are exactly the cache lengths captured during
        warmup, so the snapped value is guaranteed to have a captured graph.
        """
        if not self._recorded_cache_lengths:
            raise RuntimeError(
                "No recorded cache lengths; warmup_pre_ready must run before "
                "replay."
            )
        if cache_length > self._recorded_cache_lengths[-1]:
            raise RuntimeError(
                f"Cache length {cache_length} exceeds the largest captured length {self._recorded_cache_lengths[-1]}"
            )
        idx = bisect.bisect_left(self._recorded_cache_lengths, cache_length)
        return self._recorded_cache_lengths[idx]

    def align(
        self, characteristics: BatchCharacteristics
    ) -> BatchCharacteristics:
        """Aligns real batch characteristics to a captured graph.

        Buckets ``characteristics.max_cache_valid_length`` up to a recorded
        length, yielding aligned characteristics for the
        ``(batch_size, q, aligned_cache_length)`` shape (a pure CPU bucketing --
        no resolver kernel op). The caller passes the returned
        :class:`~max.nn.kv_cache.BatchCharacteristics` to
        ``KVCacheManager.runtime_inputs`` so the dispatch metadata is prepared
        for the aligned length, and to :meth:`replay`, which looks up the
        captured ``GraphKey`` for those characteristics.

        Args:
            characteristics: The batch's real (upper-bound) characteristics.
                For data parallelism this is the per-replica maximum, since
                every replica must replay the identical captured graph.

        Returns:
            The aligned characteristics.

        Raises:
            RuntimeError: If ``q_max_seq_len`` matches no verify width captured
                at this batch size or the cache length exceeds the largest
                captured length.
        """
        verify_width = characteristics.max_prompt_length - 1
        captured = self._probe_verify_widths(characteristics.batch_size)
        if verify_width not in captured:
            raise RuntimeError(
                f"q_max_seq_len={characteristics.max_prompt_length} implies "
                f"verify width {verify_width}, which is not captured at batch "
                f"size {characteristics.batch_size}; captured widths are "
                f"{captured}."
            )
        aligned = replace(
            characteristics,
            max_cache_valid_length=self._bucket_cache_length(
                characteristics.max_cache_valid_length
            ),
        )
        return aligned

    @traced
    def replay(
        self,
        *,
        model_inputs: ModelInputs,
        batch_characteristics: BatchCharacteristics,
        debug_verify_replay: bool = False,
        debug_verify_model_inputs: ModelInputs | None = None,
    ) -> ModelOutputs:
        """Replays the captured graph identified by ``batch_characteristics``.

        ``batch_characteristics`` comes from :meth:`align`. ``model_inputs`` must
        already carry dispatch metadata prepared for the aligned characteristics
        (via ``runtime_inputs(batch_characteristics=...)``); this method only
        copies the inputs into the captured replay buffers and replays.

        Raises:
            ValueError: If ``debug_verify_replay`` is set and this cache holds
                in-place recurrent state, which the eager verification run
                would advance twice per replay.
        """
        input_buffers = model_inputs.buffers
        replay_graph_key = self._records.get(batch_characteristics)
        if replay_graph_key is None:
            raise RuntimeError(
                f"No captured device graph for {batch_characteristics}. "
                f"Available keys are {list(self._records.keys())}."
            )

        if debug_verify_replay:
            refusal = debug_verify_replay_refusal(self._kv_params)
            if refusal is not None:
                raise ValueError(refusal)

        packed_model_graph_key = _pack_model_graph_key(replay_graph_key)
        captured_inputs, outputs = self.graph_entries[replay_graph_key]

        # Refresh captured inputs. Host-resident destinations copy inline; the
        # rest go into one batched call, which the driver splits into one
        # submit per destination device (cuMemcpyBatchAsync on CUDA 12.8+,
        # sequential fallback otherwise).
        dsts: list[Buffer] = []
        srcs: list[Buffer] = []
        for index, (src_value, dst_value) in enumerate(
            zip(input_buffers, captured_inputs, strict=True)
        ):
            # Replay runs no host code, so host and pinned inputs were only
            # read at capture and there is nothing to refresh. Copying into a
            # pinned one would also sync the stream on HIP.
            if dst_value.device.is_host or dst_value.pinned:
                if self._host_input_guard_mode is not None:
                    self._guard_host_input(index, dst_value, src_value)
                continue
            assert src_value.device == dst_value.device, (
                "Graph-capture replay refresh must be a same-device copy "
                "(single-stream ordering is the correctness premise); "
                f"got src {src_value.device} -> dst {dst_value.device}."
            )
            dsts.append(dst_value)
            srcs.append(src_value)

        batch_inplace_copy(dsts, srcs)

        if debug_verify_replay:
            verify_inputs = debug_verify_model_inputs or model_inputs
            self._engine_model.debug_verify_replay(
                packed_model_graph_key,
                *self._engine_inputs(verify_inputs.buffers),
            )

        self._engine_model.replay(
            packed_model_graph_key, *self._engine_inputs(captured_inputs)
        )
        return outputs
