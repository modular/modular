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

"""Fused sampling logits processor used to apply sampling parameters to logits."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from max._core.driver import _batch_copy_rows
from max.driver import (
    Buffer,
    Device,
    DeviceEvent,
    Usage,
)
from max.dtype import DType
from max.engine import Model
from max.nn.outputs import LogitRows
from max.pipelines.context import (
    BatchProcessorInputs,
    TextContext,
    TextGenerationContextType,
)
from max.profiler import Tracer, traced
from typing_extensions import Self

from .sampling_config import SamplingConfig
from .seeds import request_row_seed

if TYPE_CHECKING:
    from max.pipelines.lib.config import PipelineConfig

_logger = logging.getLogger("max.pipelines")


@dataclass(frozen=True)
class FrequencyData:
    """Container for token frequency data in CSR format."""

    data: Buffer
    """data[:, 0]: 1D array of the column indices of the
        non-zero elements in the matrix.
    data[:, 1]: 1D array of the non-zero elements in the
        matrix."""

    offsets: Buffer
    """Row offsets: shape [batch_size + 1] indicating start of each
    sequence's data."""


def greedy_argmax_suffices(
    context_batch: Sequence[TextContext],
    sampling_config: SamplingConfig,
    *,
    constrained_decoding: bool,
) -> bool:
    """Returns whether a plain argmax over the raw logits picks every token.

    A model that samples on device may return its argmax as
    ``ModelOutputs.next_tokens`` only for a batch where this holds; the
    pipeline then skips the sampler graph for that step.

    Args:
        context_batch: The contexts of the step.
        sampling_config: The pipeline's sampling configuration.
        constrained_decoding: Whether the pipeline can apply a structured
            output bitmask (``PipelineConfig.needs_bitmask_constraints``).

    Returns:
        ``True`` if every context samples greedily and nothing in the batch
        reshapes the logits or needs them after sampling (log-probabilities
        and label scoring both read the full logits).
    """
    return top_k_sampling_suffices(
        context_batch,
        sampling_config,
        constrained_decoding=constrained_decoding,
        max_top_k=1,
    )


def top_k_sampling_suffices(
    context_batch: Sequence[TextContext],
    sampling_config: SamplingConfig,
    *,
    constrained_decoding: bool,
    max_top_k: int,
) -> bool:
    """Returns whether each row samples from at most ``max_top_k`` logits.

    Each row's sampling is the sampler's temperature, top-k, top-p and min-p
    over its raw logits, and nothing else. A model that samples on device
    from each row's largest logits, as the sampler would, may return its
    tokens as ``ModelOutputs.next_tokens`` for a batch where this holds; the
    pipeline then skips the sampler graph for that step.
    :func:`greedy_argmax_suffices` is the case of one logit.

    Args:
        context_batch: The contexts of the step.
        sampling_config: The pipeline's sampling configuration.
        constrained_decoding: Whether the pipeline can apply a structured
            output bitmask (``PipelineConfig.needs_bitmask_constraints``).
        max_top_k: The most logits per row the model samples from.

    Returns:
        ``True`` if every context's ``top_k`` is in ``[1, max_top_k]`` and
        nothing in the batch reshapes the logits or needs them after sampling
        (log-probabilities and label scoring both read the full logits).
    """
    if constrained_decoding:
        return False
    for ctx in context_batch:
        params = ctx.sampling_params
        if not 1 <= params.top_k <= max_top_k or params.logits_processors:
            return False
        if sampling_config.enable_penalties and params.needs_penalties:
            return False
        if sampling_config.enable_min_tokens and params.min_new_tokens > 0:
            return False
        if ctx.log_probabilities or ctx.log_probabilities_echo:
            return False
        if ctx.label_token_ids:
            return False
    return True


_PACKED_ROW_ALIGNMENT = 64


def last_logit_rows(
    rows: LogitRows,
    row_count: int,
    request_count: int,
    token_ends: npt.NDArray[np.int64] | None = None,
) -> npt.NDArray[np.int64]:
    """Returns each request's last row in a step's ``logits``.

    The formula is exact under data parallelism too: each replica's cut frame
    keeps one row, or ``count`` rows, per request, in request order.

    Args:
        rows: Which rows the step's decoder projected.
        row_count: The leading dimension of the logits it returned.
        request_count: The requests in the step, in the logits' order.
        token_ends: Each request's end in the step's tokens, which only
            ``ALL`` rows need: they are indexed by token, not by slot.

    Returns:
        The ``int64`` last row of every request.

    Raises:
        ValueError: If ``ALL`` rows come without ``token_ends``, a verify
            step's rows do not fill every request evenly, or a row falls
            outside the ``row_count`` logits rows.
    """
    if request_count == 0:
        return np.empty(0, dtype=np.int64)
    if rows is LogitRows.ALL:
        if token_ends is None:
            raise ValueError("all rows need each request's token end")
        row_indices = token_ends - 1
    else:
        slots = 1
        if rows is LogitRows.VERIFY:
            if row_count % request_count:
                raise ValueError(
                    f"the step returned {row_count} verify rows for"
                    f" {request_count} requests"
                )
            slots = row_count // request_count
        row_indices = (
            np.arange(request_count, dtype=np.int64) * slots + slots - 1
        )
    if row_indices.min() < 0 or row_indices.max() >= row_count:
        raise ValueError(
            "the last-row indices fall outside the step's logits:"
            f" rows={row_indices.tolist()}, logits.shape[0]={row_count}"
        )
    return row_indices


def sampler_rows(
    context_batch: Sequence[TextContext],
    rows: LogitRows,
    row_count: int,
) -> npt.NDArray[np.int64] | None:
    """Returns each request's last row, or ``None`` when ``logits`` is that.

    A ``LAST`` step returns one row per request, so its decode step builds no
    indices, and the sampler reads the logits in place.

    Args:
        context_batch: The contexts of the step, in the logits' request order.
        rows: Which rows the step's decoder projected.
        row_count: The leading dimension of the logits it returned.

    Returns:
        The rows from :func:`last_logit_rows`, or ``None`` for ``LAST``.

    Raises:
        AssertionError: If a ``LAST`` step's logits do not hold one row per
            request.
    """
    batch = len(context_batch)
    if rows is LogitRows.LAST:
        if row_count != batch:
            raise AssertionError(
                "Model returned last-row logits with a leading dimension "
                "that does not match request batch size: "
                f"logits.shape[0]={row_count}, batch_size={batch},"
                " active_lengths="
                f"{[ctx.tokens.active_length for ctx in context_batch]}."
            )
        return None
    token_ends = None
    if rows is LogitRows.ALL:
        token_ends = np.cumsum(
            np.fromiter(
                (context.tokens.active_length for context in context_batch),
                dtype=np.int64,
                count=batch,
            )
        )
    return last_logit_rows(rows, row_count, batch, token_ends)


def sample_logits_rows(
    logits: Buffer,
    next_token_logits: Buffer | None,
    row_indices: npt.NDArray[np.int64] | None,
    logits_read_after: bool = True,
) -> Buffer:
    """Returns the rows the logits processors and the sampler read.

    Under last rows the output mappers set ``next_token_logits`` to
    ``logits`` (:func:`~max.pipelines.lib.interfaces.next_token_logits_for`),
    so a decode step reads them in place and pays no copy. Other rows are
    sliced into a new buffer, because the processors edit these rows in
    place while the echo path reads ``logits`` unchanged. The copy gathers
    on the device, so the whole logits tensor never reaches the host.

    Args:
        logits: The rows the step's decoder projected.
        next_token_logits: The step's next-token rows, if its mapper set
            them.
        row_indices: Each request's last row in ``logits``, or ``None`` to
            read every row.
        logits_read_after: Whether anything reads ``logits`` after the
            processors edit the returned rows. When ``False``, the identity
            selection returns ``logits`` itself.

    Returns:
        ``next_token_logits`` when it holds one row per index, else
        ``logits`` with no indices, else a new buffer of the indexed rows.
    """
    # ``next_token_logits`` is the rows asked for only when its row count is
    # their count.
    if next_token_logits is not None and (
        row_indices is None
        or int(next_token_logits.shape[0]) == len(row_indices)
    ):
        return next_token_logits
    if row_indices is None:
        return logits
    if logits.shape[0] == len(row_indices) and np.array_equal(
        row_indices, np.arange(len(row_indices), dtype=np.int64)
    ):
        if not logits_read_after:
            return logits
        # The processors edit the returned rows in place, and the echo path
        # reads ``logits`` unchanged, so the identity still copies.
        selected = Buffer(
            shape=logits.shape, dtype=logits.dtype, device=logits.device
        )
        selected.inplace_copy_from(logits)
        return selected
    shape = (len(row_indices), *logits.shape[1:])
    selected = Buffer(shape=shape, dtype=logits.dtype, device=logits.device)
    _batch_copy_rows(
        [selected] * len(row_indices),
        [logits] * len(row_indices),
        list(range(len(row_indices))),
        [int(row) for row in row_indices],
    )
    return selected


def _packed_rows_to_device(
    rows: Sequence[tuple[DType, npt.NDArray[Any]]], device: Device
) -> list[Buffer]:
    """Copies equal-length rows to ``device`` in one copy.

    Each copy is its own stream op, so between the model's last kernel and
    the sampler five small copies cost several times what one does.

    Args:
        rows: One ``(dtype, values)`` pair per row, every row the same length.
        device: Target device. The host staging buffer is pinned when it is
            not the host.

    Returns:
        One rank-1 buffer per row, each a view into the single device copy.
    """
    length = len(rows[0][1])
    # The floor keeps an empty batch from allocating a zero-byte buffer.
    row_bytes = max(1, length) * max(dtype.size_in_bytes for dtype, _ in rows)
    stride = (
        (row_bytes + _PACKED_ROW_ALIGNMENT - 1)
        // _PACKED_ROW_ALIGNMENT
        * _PACKED_ROW_ALIGNMENT
    )
    host = Buffer(
        shape=(len(rows) * stride,),
        dtype=DType.uint8,
        device=device,
        usage=Usage.DEFAULT
        if device.is_host
        else Usage.STAGING | Usage.UNTRACKED,
    )
    host_np = host.to_numpy()
    for index, (dtype, values) in enumerate(rows):
        start = index * stride
        end = start + length * dtype.size_in_bytes
        host_np[start:end].view(dtype.to_numpy())[:] = values
    packed = host.to(device)
    return [
        packed[
            index * stride : index * stride + length * dtype.size_in_bytes
        ].view(dtype, (length,))
        for index, (dtype, _) in enumerate(rows)
    ]


class FusedSamplingProcessor:
    """Applies sampling parameters to logits and stores the chosen tokens."""

    new_tokens: Buffer | None = None
    """The new tokens that were sampled."""

    generated_tokens: Buffer
    """The generated tokens that have been sampled so far."""

    @traced
    def __init__(
        self,
        sampler: Model,
        pipeline_config: PipelineConfig,
        context_batch: list[Any],
        device: Device,
        bitmask: npt.NDArray[np.int32] | None = None,
        vocab_size: int | None = None,
        pinned_new_tokens: Buffer | None = None,
    ):
        self.sampler = sampler
        self.batch_size = len(context_batch)
        self.device = device
        self.bitmask = bitmask
        self.vocab_size = vocab_size

        # If a structured decoding bitmask was provided, stage the packed int32
        # bitmask in pinned memory for efficient per-step H2D updates. The
        # sampler graph unpacks and applies it on the GPU (apply_packed_bitmask),
        # so no CPU-side unpack to bool happens here.
        self.tensor_bitmask: Buffer | None = None
        self._pinned_bitmask: Buffer | None = None

        # Event to track D2H token copy completion. All transfers happen on the
        # default stream; we use events for fine-grained synchronization.
        self._d2h_copy_event: DeviceEvent | None = None

        # Pre-allocated pinned buffer for D2H token copy (optional).
        self._pinned_new_tokens = pinned_new_tokens

        if (
            self.bitmask is not None
            and self.vocab_size is not None
            and self.bitmask.shape[1] != self.vocab_size
        ):
            # ``self.bitmask`` is a packed int32 bitmask
            # [batch, ceil(vocab/32)]. Stage it as-is; the sampler graph
            # unpacks and applies it on the GPU.
            if device.is_host:
                # Host device case - no pinned memory needed
                self._pinned_bitmask = Buffer(
                    shape=self.bitmask.shape,
                    dtype=DType.int32,
                    device=device,
                )
            else:
                # GPU - allocate pinned memory for faster H2D transfer
                self._pinned_bitmask = Buffer(
                    shape=self.bitmask.shape,
                    dtype=DType.int32,
                    device=device,
                    usage=Usage.STAGING | Usage.UNTRACKED,
                )
            self._pinned_bitmask.to_numpy()[:] = self.bitmask
            self.tensor_bitmask = self._pinned_bitmask.to(self.device)

        batch_size = len(context_batch)

        # Allocate input and output tensors on pinned memory for faster async
        # h2d and d2h transfer speeds. If model is on host, then fall back to
        # normal pageable memory.

        # generated_tokens is a tensor of shape (batch_size, 0)
        if device.is_host:
            self.generated_tokens = Buffer(
                shape=(batch_size, 0),
                dtype=DType.int64,
                device=device,
            )
        else:
            self.generated_tokens = Buffer(
                shape=(batch_size, 0),
                dtype=DType.int64,
                device=device,
                usage=Usage.STAGING | Usage.UNTRACKED,
            )

        self.sampler_inputs = SamplerInputs.create(context_batch, device)

        self.frequency_data: list[FrequencyData] | None = None
        self.frequency_penalty: Buffer | None = None
        self.presence_penalty: Buffer | None = None
        self.repetition_penalty: Buffer | None = None

        self.penalty_inputs: PenaltyInputs | None = None
        if pipeline_config.sampling.enable_penalties:
            self.penalty_inputs = PenaltyInputs.create(context_batch, device)
        else:
            needs_penalties = any(
                context.sampling_params.needs_penalties
                for context in context_batch
            )
            if needs_penalties:
                _logger.warning(
                    "Penalties are provided in the request, but the model was not configured with enable_penalties=True, ignoring"
                )

        self.min_tokens_masks = _build_min_tokens_masks(
            context_batch,
            1,
            device,
            pipeline_config.sampling.enable_min_tokens,
        )

        self.step_counter = 0

    def __call__(self, inputs: BatchProcessorInputs) -> None:
        """Processes the batch logits and updates generated tokens and seed."""
        logits = inputs.logits

        if logits.device != self.device:
            logits = logits.to(self.device)

        new_tokens, new_generated_tokens, new_seed = _sample_logits(
            self.sampler,
            logits,
            self.generated_tokens,
            self.sampler_inputs,
            bitmask=self.tensor_bitmask,
            min_tokens_mask=self.min_tokens_masks[self.step_counter]
            if self.min_tokens_masks
            else None,
            penalty_inputs=self.penalty_inputs,
        )

        assert isinstance(new_tokens, Buffer)
        assert isinstance(new_generated_tokens, Buffer)
        assert isinstance(new_seed, Buffer)

        self.generated_tokens = new_generated_tokens
        self.seed = new_seed
        self.new_tokens = new_tokens

        self.step_counter += 1

    def update_bitmask(self, packed_bitmask: npt.NDArray[np.int32]) -> None:
        """Update the GPU bitmask with new FSM state for multi-step execution.

        Copies the packed int32 bitmask from the grammar backend into the
        pinned host buffer and transfers it to the GPU, keeping the bitmask
        synchronized with the FSM state after each token is sampled. Unpacking
        is done on the GPU by the sampler graph (apply_packed_bitmask), not here.

        Args:
            packed_bitmask: Packed int32 bitmask from the grammar backend's
                allocate_token_bitmask. Shape is [batch_size, ceil(vocab_size/32)].
        """
        if (
            self.tensor_bitmask is None
            or self._pinned_bitmask is None
            or self.vocab_size is None
        ):
            return

        # Copy the packed int32 bitmask straight into the pinned buffer.
        self._pinned_bitmask.to_numpy()[:] = packed_bitmask

        # Transfer to GPU on the default stream. The H2D copy will complete
        # before subsequent GPU operations (like sampling) that use the bitmask.
        self.tensor_bitmask.inplace_copy_from(self._pinned_bitmask)

    def start_async_token_copy(self) -> None:
        """Start D2H copy of new_tokens to pinned buffer on the default stream.

        The copy happens on the default stream after sampling completes. We record
        an event after the copy so get_new_tokens_numpy() can wait for just the
        copy without waiting for subsequent GPU operations (like the next forward
        pass).
        """
        if self.new_tokens is None or self._pinned_new_tokens is None:
            return

        # Copy tokens to pinned buffer on default stream (after sampling)
        self._pinned_new_tokens.inplace_copy_from(self.new_tokens)

        # Record event after copy so we can wait for it specifically
        self._d2h_copy_event = self.device.default_queue.record_event()

    def get_new_tokens_numpy(self) -> npt.NDArray[np.int32]:
        """Wait for D2H copy and return the new tokens as numpy array.

        If async copy was started via start_async_token_copy(), this waits for
        the copy event. Otherwise, falls back to synchronous copy.

        Returns:
            Numpy array of the new tokens with shape (batch_size,).
        """
        assert self.new_tokens is not None

        if self._d2h_copy_event is not None:
            # Wait for the D2H copy to complete (not the entire stream)
            self._d2h_copy_event.synchronize()
            self._d2h_copy_event = None
            assert self._pinned_new_tokens is not None
            assert self._pinned_new_tokens.pinned
            # Slice numpy result to batch_size (pinned buffer may be larger)
            with Tracer("pinned_new_tokens_to_numpy"):
                return self._pinned_new_tokens.to_numpy()[: self.batch_size]

        # Fallback: synchronous copy (host device or no async copy started)
        return self.new_tokens.to_numpy()


@traced
def _build_token_frequency_csr(
    batch: list[TextGenerationContextType],
    padding_size: int,
    device: Device,
    include_prompt: bool = False,
) -> FrequencyData:
    """Builds a CSR matrix of token frequency in the batch.

    The original matrix is (batch_size, vocab_size), where each element is
    the number of times a token appears in the batch.

    Returns:
        FrequencyData containing the CSR representation with:
        - data: 2D array where each row is [token_id, count]
        - row_offsets: 1D array of the starting index of each sequence's data
    """
    tracer: Tracer = Tracer("build_token_frequency_csr")

    PADDING_TOKEN = -1
    batch_size = len(batch)

    # Pre-allocate row offsets
    frequency_row_offsets = np.zeros(batch_size + 1, dtype=np.uint32)

    # Calculate max size needed for token frequency pairs (upper bound)
    if include_prompt:
        total_tokens = sum(
            len(context.tokens) + padding_size for context in batch
        )
    else:
        total_tokens = sum(
            len(context.tokens.generated) + padding_size for context in batch
        )
    token_frequency_pairs = np.empty((total_tokens, 2), dtype=np.int32)

    tracer.next("build_token_frequency_csr_loop")

    current_offset = 0
    for i, context in enumerate(batch):
        tokens = (
            context.tokens.all if include_prompt else context.tokens.generated
        )
        unique_tokens, counts = np.unique(tokens, return_counts=True)

        num_unique = len(unique_tokens)
        padded_size = num_unique + padding_size

        # Record start offset for this context
        frequency_row_offsets[i] = current_offset

        # Write unique tokens and their counts directly (no np.pad)
        end_unique = current_offset + num_unique
        token_frequency_pairs[current_offset:end_unique, 0] = unique_tokens
        token_frequency_pairs[current_offset:end_unique, 1] = counts

        # Write padding directly
        end_padded = current_offset + padded_size
        token_frequency_pairs[end_unique:end_padded, 0] = PADDING_TOKEN
        token_frequency_pairs[end_unique:end_padded, 1] = 0

        current_offset = end_padded

    # Record final offset
    frequency_row_offsets[batch_size] = current_offset

    # Trim to actual size used
    token_frequency_pairs = token_frequency_pairs[:current_offset]

    return FrequencyData(
        data=Buffer.from_dlpack(token_frequency_pairs).to(device),
        offsets=Buffer.from_dlpack(frequency_row_offsets).to(device),
    )


@traced
def _build_min_tokens_masks(
    batch: list[TextGenerationContextType],
    num_steps: int,
    device: Device,
    enable_min_tokens: bool,
) -> list[Buffer] | None:
    """Build a mask of the min tokens for the batch."""
    if not enable_min_tokens:
        for context in batch:
            if context.min_tokens > 0:
                _logger.warning(
                    "min_tokens is provided in the request, but the model was not configured with enable_min_tokens=True, ignoring"
                )
        return None

    min_tokens_masks: list[npt.NDArray[np.int32]] = []
    min_tokens_masks = batch[0].get_min_token_logit_mask(num_steps)

    for bs in range(1, len(batch)):
        new_min_tokens_masks = batch[bs].get_min_token_logit_mask(num_steps)
        for i in range(num_steps):
            new_min_tokens_masks[i][:, 0] += bs
            min_tokens_masks[i] = np.concatenate(
                (min_tokens_masks[i], new_min_tokens_masks[i])
            )

    min_tokens_masks_max = [
        Buffer.from_dlpack(mask).to(device) for mask in min_tokens_masks
    ]
    return min_tokens_masks_max


@traced
def _sample_logits(
    sampler: Model,
    logits: Buffer,
    prev_tokens: Buffer,
    sampler_inputs: SamplerInputs,
    *,
    bitmask: Buffer | None = None,
    min_tokens_mask: Buffer | None = None,
    penalty_inputs: PenaltyInputs | None = None,
) -> tuple[Buffer, Buffer, Buffer]:
    opt_inputs = [bitmask]

    base_inputs = [
        logits,
        prev_tokens,
        *sampler_inputs.as_list(),
    ]

    # Add frequency data if provided
    if penalty_inputs:
        opt_inputs.extend(penalty_inputs.as_list())

    if min_tokens_mask:
        opt_inputs.append(min_tokens_mask)

    graph_inputs = base_inputs + [
        tensor for tensor in opt_inputs if tensor is not None
    ]

    sampler_output = sampler(*graph_inputs)
    tokens, generated_tokens = sampler_output[:2]
    new_seed = sampler_output[-1]
    assert isinstance(tokens, Buffer)
    assert isinstance(generated_tokens, Buffer)
    assert isinstance(new_seed, Buffer)
    return (tokens, generated_tokens, new_seed)


@dataclass
class PenaltyInputs:
    """Container for penalty inputs."""

    frequency_data: list[FrequencyData]
    frequency_penalty: Buffer
    presence_penalty: Buffer
    repetition_penalty: Buffer

    def as_list(self) -> list[Buffer]:
        """Returns the penalty inputs as a list of buffers."""
        buffers = []
        for fd in self.frequency_data:
            buffers.extend([fd.data, fd.offsets])
        buffers.extend(
            [
                self.frequency_penalty,
                self.presence_penalty,
                self.repetition_penalty,
            ]
        )
        return buffers

    @classmethod
    def create(
        cls,
        batch: list[TextContext],
        device: Device,
        num_steps: int = 1,
    ) -> Self:
        """Create penalty input tensors from context batch.

        Args:
            batch: List of context objects containing sampling parameters.
            device: Device to place the tensors on.
            num_steps: Number of generation steps for frequency CSR padding.

        Returns:
            PenaltyInputs containing the penalty input tensors
        """
        frequency_data = [
            _build_token_frequency_csr(batch, num_steps, device),
            _build_token_frequency_csr(
                batch, num_steps, device, include_prompt=True
            ),
        ]

        frequency_penalty = Buffer.from_numpy(
            np.array(
                [
                    context.sampling_params.frequency_penalty
                    for context in batch
                ],
                dtype=np.float32,
            )
        ).to(device)
        presence_penalty = Buffer.from_numpy(
            np.array(
                [context.sampling_params.presence_penalty for context in batch],
                dtype=np.float32,
            )
        ).to(device)
        repetition_penalty = Buffer.from_numpy(
            np.array(
                [
                    context.sampling_params.repetition_penalty
                    for context in batch
                ],
                dtype=np.float32,
            )
        ).to(device)

        return cls(
            frequency_data=frequency_data,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )


def batch_max_k(top_k: npt.NDArray[np.int64]) -> int:
    """Returns the ``max_k`` scalar the fused sampler takes for ``top_k``.

    The kernel resolves a row's ``top_k`` of ``-1`` (no limit) to ``max_k``,
    so the plain batch maximum would hand that row a batch-mate's explicit
    ``top_k``: next to a greedy request it would decode greedily. Returning
    ``-1`` whenever any row has no limit lets the kernel give those rows its
    own unrestricted bound while explicit rows keep their ``top_k``.

    Args:
        top_k: Per-row ``top_k`` values of the batch.

    Returns:
        ``-1`` if any row has no top-k limit, else the largest ``top_k``.
    """
    if (top_k <= 0).any():
        return -1
    return int(top_k.max())


@dataclass
class SamplerInputs:
    """Container for sampler inputs."""

    top_k: Buffer
    max_k: Buffer
    temperature: Buffer
    top_p: Buffer
    min_top_p: Buffer
    min_p: Buffer
    seed: Buffer

    def as_list(self) -> list[Buffer]:
        """Returns the sampler inputs as a list of buffers."""
        return [
            self.top_k,
            self.max_k,
            self.temperature,
            self.top_p,
            self.min_top_p,
            self.min_p,
            self.seed,
        ]

    @classmethod
    def create(
        cls,
        batch: list[TextContext],
        device: Device,
    ) -> Self:
        """Create sampling parameter tensors from context batch.

        Args:
            batch: List of context objects containing sampling parameters.
            device: Device to place the tensors on.

        Returns:
            SamplerInputs containing the sampling parameter tensors.
        """
        top_k_np = np.array(
            [context.sampling_params.top_k for context in batch],
            dtype=np.int64,
        )
        top_p_np = np.array(
            [context.sampling_params.top_p for context in batch],
            dtype=np.float32,
        )
        top_k, seed, temperature, top_p, min_p = _packed_rows_to_device(
            [
                (DType.int64, top_k_np),
                (
                    DType.uint64,
                    np.array(
                        [request_row_seed(context) for context in batch],
                        dtype=np.uint64,
                    ),
                ),
                (
                    DType.float32,
                    np.array(
                        [
                            context.sampling_params.temperature
                            for context in batch
                        ],
                        dtype=np.float32,
                    ),
                ),
                (DType.float32, top_p_np),
                (
                    DType.float32,
                    np.array(
                        [context.sampling_params.min_p for context in batch],
                        dtype=np.float32,
                    ),
                ),
            ],
            device,
        )

        # max_k and min_top_p are 0-d host tensors: the sampler reads them on
        # the host, so they are never copied to the device.
        max_k = Buffer.from_numpy(
            np.array(batch_max_k(top_k_np), dtype=np.int64)
        )
        min_top_p = Buffer.from_numpy(
            np.array(np.min(top_p_np), dtype=np.float32)
        )

        return cls(
            top_k=top_k,
            max_k=max_k,
            temperature=temperature,
            top_p=top_p,
            min_top_p=min_top_p,
            min_p=min_p,
            seed=seed,
        )
