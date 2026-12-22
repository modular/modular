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

"""Builds computation graphs for log probabilities over batched input sequences."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import numpy.typing as npt
from max.driver import Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn.outputs import LogitRows
from max.pipelines.context import LogProbabilities
from max.pipelines.sampling.sampling_logits_processor import (
    last_logit_rows,
    sample_logits_rows,
)

from .utils import CompilationTimer

if TYPE_CHECKING:
    from .interfaces.pipeline_model import (
        ModelInputs,
        ModelOutputs,
        PipelineModel,
    )

    _MixinBase = PipelineModel[Any]
else:
    _MixinBase = object


_LOGPROBS_HEAP_LEVELS = 3
"""Heap depth the pipeline models build their logprobs graph with."""

_MAX_TOP_LOGPROBS = 2**_LOGPROBS_HEAP_LEVELS - 1
"""Largest top-k the logprobs graph can return.

The kernel's min-heap holds ``2**levels - 1`` candidates and the graph reserves
one further output slot for the sampled token, so the graph built with
``_LOGPROBS_HEAP_LEVELS`` cannot answer a larger ``top_n``. Request routes
validate against this so an out-of-range value is rejected at the boundary
rather than raising inside the model worker, which takes the server down with
it.
"""


def log_probabilities_ragged_graph(
    device: DeviceRef,
    *,
    logits_dtype: DType,
    levels: int,
    static_shape: tuple[int, int] | None = None,
) -> Graph:
    """Create a graph to compute log probabilities over ragged inputs.

    A model obtained by this graph is a required input to
    'compute_log_probabilities_ragged'.

    Args:
        device: The type of device this graph will need to run on.
        logits_dtype: The dtype of the logits the graph reads. The kernel
            computes in float32 and returns float32 log probabilities.
        levels: log2(max_k+1) for the desired maximum top-k you'd like to
            support.  To support the OpenAI API maximum of 5 logprobs, use
            levels=3.  Higher levels can be used to support higher k.
        static_shape: The batch and vocabulary sizes to compile for, on a
            device that compiles only static shapes. The graph then scores
            one logits row per batch item and cannot echo. ``None`` keeps
            both symbolic.
    """
    out_per_token = 2**levels if levels > 0 else 1
    batch, vocab = static_shape or (None, "vocab")

    def batch_dim(name: str) -> int | str:
        return name if batch is None else batch

    token_dtype = DType.uint32
    offset_dtype = DType.uint32
    host_device = DeviceRef.CPU()
    with Graph(
        "ragged_logprobs",
        input_types=[
            TensorType(
                logits_dtype, (batch_dim("bseq_or_b"), vocab), device
            ),  # logits
            TensorType(token_dtype, ("batch_seq",), device),  # tokens
            TensorType(
                token_dtype, (batch_dim("batch"),), device
            ),  # sampled_tokens
            TensorType(offset_dtype, ("batchp1",), device),  # logit_row_offsets
            TensorType(offset_dtype, ("batchp1",), device),  # token_row_offsets
            TensorType(offset_dtype, ("batchp1",), device),  # lp_output_offsets
            TensorType(offset_dtype, ("batchp1",), host_device),  # ^ for host
        ],
    ) as g:
        g.output(
            *ops.custom(
                "compute_log_probabilities_ragged",
                device,
                list(g.inputs),
                [
                    TensorType(  # lp_logits
                        DType.float32,
                        (batch_dim("out_batch_seq"), out_per_token),
                        device,
                    ),
                    TensorType(  # lp_tokens
                        # TODO(GEX-2198): out_batch_seq2 should be the same as
                        # out_batch_seq, but doing so causes a failure in KGEN.
                        token_dtype,
                        (batch_dim("out_batch_seq2"), out_per_token),
                        device,
                    ),
                ],
                {"levels": levels},
            )
        )
        return g


def compute_log_probabilities_ragged(
    device: Device,
    model: Model,
    *,
    input_row_offsets: npt.NDArray[np.integer[Any]],
    logits: Buffer | None,
    next_token_logits: Buffer,
    tokens: npt.NDArray[np.integer[Any]],
    sampled_tokens: npt.NDArray[np.integer[Any]],
    batch_top_n: Sequence[int],
    batch_echo: Sequence[bool],
) -> list[LogProbabilities | None]:
    """Computes the log probabilities for ragged model outputs.

    Args:
        device: Device on which to do the bulk of the log probabilities
            computation.  A small amount of computation still occurs on the
            host regardless of this setting.
        model: A compiled version of a graph from the
            'log_probabilities_ragged_graph' function.
        input_row_offsets: Token offsets into token-indexed buffers, by batch
            index.  Should have 1 more element than there are batches (batch n
            is token indices [input_row_offsets[n], input_row_offsets[n+1])).
        logits: (tokens, vocab_dim) tensor full of tensor logits.  Token
            dimension mapped to batches using input_row_offsets.  May be
            omitted only if all 'batch_echo' values are False.
        next_token_logits: (batch_dim, vocab_dim) tensor of each request's
            last row, gathered on the device from the step's logits.
        tokens: (total_tokens,) flat token array for the batch; indices
            per batch given by input_row_offsets.
        sampled_tokens: (batch_dim,) tensor of sampled token per batch
        batch_top_n: Number of top log probabilities to return per input in
            the batch. For any element where `top_n == 0`, the
            LogProbabilities is skipped.
        batch_echo: Whether to include input tokens in the returned log
            probabilities.

    Returns:
        Computed log probabilities for each item in the batch.
    """
    assert len(input_row_offsets.shape) == 1
    if logits is not None:
        assert len(logits.shape) == 2
    assert len(next_token_logits.shape) == 2
    assert len(tokens.shape) == 1
    assert len(sampled_tokens.shape) == 1
    assert (
        len(batch_top_n)
        == len(batch_echo)
        == input_row_offsets.shape[0] - 1
        == next_token_logits.shape[0]
        == sampled_tokens.shape[0]
    )
    batch_size = len(batch_top_n)
    if logits is not None:
        assert logits.shape[0] == tokens.shape[0]
        assert logits.shape[1] == next_token_logits.shape[1]
    vocab_size = next_token_logits.shape[1]
    logits_dtype = model.input_metadata[0].dtype
    if logits is not None:
        assert logits.device == device
        assert logits.dtype == logits_dtype
    assert next_token_logits.device == device
    assert next_token_logits.dtype == logits_dtype
    logit_row_offsets: npt.NDArray[np.integer[Any]]
    logits_shape = model.input_metadata[0].shape
    assert logits_shape is not None
    static_rows = logits_shape[0]
    if static_rows is not None:
        if any(batch_echo):
            raise ValueError(
                "Echo is not supported with a static log probabilities shape."
                " Send the request without echo."
            )
        if batch_size > static_rows:
            raise ValueError(
                f"The batch of {batch_size} exceeds the static log"
                f" probabilities batch of {static_rows}. Reduce the batch size."
            )
    if logits is None or static_rows is not None:
        assert not any(batch_echo)
        kernel_logits = next_token_logits
        logit_row_offsets = np.arange(batch_size + 1, dtype=np.uint32)
        if static_rows is not None and batch_size < static_rows:
            # The pad rows hold undefined values. They are scored, but no
            # output reads them.
            kernel_logits = Buffer(
                logits_dtype, [static_rows, vocab_size], device
            )
            kernel_logits[:batch_size, :].inplace_copy_from(next_token_logits)
            sampled_tokens = np.pad(
                sampled_tokens, (0, static_rows - batch_size)
            )
    else:
        kernel_logits = logits
        logit_row_offsets = input_row_offsets
    output_counts = np.array(
        [
            input_row_offsets[i + 1] - input_row_offsets[i] if echo else 1
            for i, echo in enumerate(batch_echo)
        ],
        dtype=np.uint32,
    )
    output_row_offsets = np.concatenate(
        [np.zeros(1, dtype=output_counts.dtype), np.cumsum(output_counts)]
    )
    token_row_offsets = input_row_offsets
    model_outputs = model.execute(
        kernel_logits,
        Buffer.from_numpy(tokens.astype(np.uint32)).to(device),
        Buffer.from_numpy(sampled_tokens.astype(np.uint32)).to(device),
        Buffer.from_numpy(logit_row_offsets.astype(np.uint32)).to(device),
        Buffer.from_numpy(token_row_offsets.astype(np.uint32)).to(device),
        Buffer.from_numpy(output_row_offsets.astype(np.uint32)).to(device),
        Buffer.from_numpy(output_row_offsets.astype(np.uint32)),  # for host
    )
    assert isinstance(model_outputs[0], Buffer)
    assert isinstance(model_outputs[1], Buffer)
    lp_logits = model_outputs[0].to_numpy()
    lp_tokens = model_outputs[1].to_numpy()

    def compute_top(output_index: int, top_n: int) -> dict[int, float]:
        if top_n < 0:
            raise ValueError(f"top_n must be non-negative, was {top_n}.")
        if top_n > lp_logits.shape[1] - 1:
            raise ValueError(
                f"top_n={top_n} exceeds the {lp_logits.shape[1] - 1} this "
                "graph supports -- raise _LOGPROBS_HEAP_LEVELS and rerun"
            )
        top_assoc = [
            (int(token), float(logit))
            for token, logit in zip(
                lp_tokens[output_index, :-1],
                lp_logits[output_index, :-1],
                strict=True,
            )
            if token < vocab_size
        ]
        top_assoc.sort(key=lambda item: item[1], reverse=True)
        del top_assoc[top_n:]
        top = dict(top_assoc)
        # Special case: If sampled token not in top-n, include it anyway.
        top[int(lp_tokens[output_index, -1])] = float(
            lp_logits[output_index, -1]
        )
        return top

    outputs: list[LogProbabilities | None] = []
    for batch_index in range(input_row_offsets.shape[0] - 1):
        if batch_top_n[batch_index] == 0:
            outputs.append(None)
            continue
        start = output_row_offsets[batch_index]
        end = output_row_offsets[batch_index + 1]
        outputs.append(
            LogProbabilities(
                token_log_probabilities=list(
                    map(float, lp_logits[start:end, -1])
                ),
                top_log_probabilities=[
                    compute_top(i, batch_top_n[batch_index])
                    for i in range(start, end)
                ],
                sampled_token_ids=list(map(int, lp_tokens[start:end, -1])),
            )
        )
    return outputs


class _RaggedModelInputs(Protocol):
    """Model inputs with tokens and input_row_offsets buffers."""

    tokens: Buffer
    input_row_offsets: Buffer | Sequence[Buffer]


class LogProbabilitiesMixin(_MixinBase):
    """Mixin providing log probability computation for pipeline models.

    Requires the host class to be a ``PipelineModel`` whose ``ModelInputs``
    subclass has a ``tokens`` ``Buffer`` and an ``input_row_offsets`` field
    holding one ``Buffer`` or a per-device sequence of equal ones.
    """

    _logprobs_device: Device
    _logprobs_model: Model | None

    def __init__(
        self,
        pipeline_config: Any,
        session: InferenceSession,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(pipeline_config, session, *args, **kwargs)
        static_shape = self.logprobs_static_shape()
        if static_shape is not None and pipeline_config.model.enable_echo:
            raise ValueError(
                "enable_echo is not supported with a static log probabilities"
                " shape. Serve this model without enable_echo."
            )
        self._logprobs_device = self.devices[0]
        self._logprobs_model = None

    def load_log_probabilities(self, session: InferenceSession) -> None:
        """Compiles the log-probability graph.

        The graph reads the decoder's logits, so it compiles once the decoder
        has: a pipeline that computes log probabilities calls this beside its
        samplers, and :meth:`compute_log_probabilities` calls it when nothing
        did.

        Args:
            session: The session the graph loads under.
        """
        with CompilationTimer("log probabilities") as timer:
            graph = log_probabilities_ragged_graph(
                DeviceRef.from_device(self._logprobs_device),
                logits_dtype=self.logits_dtype,
                levels=_LOGPROBS_HEAP_LEVELS,
                static_shape=self.logprobs_static_shape(),
            )
            timer.mark_build_complete()
            self._logprobs_model = session.load(graph)

    def logprobs_static_shape(self) -> tuple[int, int] | None:
        """Returns the static batch and vocabulary sizes for log probabilities.

        A model whose device compiles only static shapes overrides this. Its
        steps may then hold up to that many rows and cannot echo. ``None``
        keeps both sizes symbolic.
        """
        return None

    def compute_log_probabilities(
        self,
        session: InferenceSession,
        model_inputs: ModelInputs,
        model_outputs: ModelOutputs,
        next_tokens: Buffer,
        batch_top_n: list[int],
        batch_echo: list[bool],
    ) -> list[LogProbabilities | None]:
        """Computes log probabilities for the generated tokens.

        Args:
            session: The session the log-probability graph loaded under.
            model_inputs: The step's inputs, holding the ragged offsets.
            model_outputs: Outputs of the step the tokens were sampled in.
            next_tokens: The sampled tokens, shape ``[batch]``.
            batch_top_n: How many top log probabilities each request wants.
            batch_echo: Whether each request echoes its input tokens.
        """
        if self._logprobs_model is None:
            self.load_log_probabilities(session)
        assert self._logprobs_model is not None

        sampled_tokens = next_tokens.to_numpy()
        ragged_inputs = cast(_RaggedModelInputs, model_inputs)
        tokens = ragged_inputs.tokens.to_numpy()
        row_offsets = ragged_inputs.input_row_offsets
        if not isinstance(row_offsets, Buffer):
            row_offsets = row_offsets[0]
        input_row_offsets = row_offsets.to_numpy()

        has_full_logits = self.logit_row_kind is LogitRows.ALL

        if any(batch_echo) and not has_full_logits:
            raise ValueError(
                "Log probabilities with echo=true requires enable_echo=true "
                "in the pipeline configuration to return logits for all tokens."
            )

        # The sampler derives its rows the same way, from the same offsets.
        last_row_indices = last_logit_rows(
            self.logit_row_kind,
            int(model_outputs.logits.shape[0]),
            int(input_row_offsets.shape[0]) - 1,
            input_row_offsets[1:].astype(np.int64),
        )
        next_token_logits = sample_logits_rows(
            model_outputs.logits,
            model_outputs.next_token_logits,
            last_row_indices,
        )

        logits = model_outputs.logits if has_full_logits else None
        return compute_log_probabilities_ragged(
            self._logprobs_device,
            self._logprobs_model,
            input_row_offsets=input_row_offsets,
            logits=logits,
            next_token_logits=next_token_logits,
            tokens=tokens,
            sampled_tokens=sampled_tokens,
            batch_top_n=batch_top_n,
            batch_echo=batch_echo,
        )
