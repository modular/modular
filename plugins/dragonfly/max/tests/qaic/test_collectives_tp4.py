# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Gemma4 TP=4 collectives: the `mo.distributed.*` overlays at four ranks.

`test_ops.py` covers the same overlays at TWO ranks and only for
`ops.allgather`'s default `axis=0`. Gemma4 serves at TP=4 and its `lm_head`
gathers along the LAST axis (`TiledColumnParallelLinear`), so neither the rank
count nor the gather axis it actually runs is exercised there. This module pins
both, at the real gemma-4-31B hidden and vocab widths.

Its own target (not a case in `test_ops`) because a rule-level `env` wins over
`--test_env`, so `QAIC_DEVICE_COUNT` cannot be raised from 2 on that target, and
because claiming four devices is not free on a shared box.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_TP = 4

# gemma-4-31B-it (see `_gemma4_common._REAL_*`): the widths these collectives
# actually carry per layer and at the logits head.
_HIDDEN = 5376
_VOCAB = 262144
# One decode step's worth of tokens. Small enough to keep the vocab-width
# allgather buffer sane, large enough to span more than one core.
_TOKENS = 8

# qccl ignores the signal buffers (it has its own JIT semaphores), so any small
# uint8 buffer satisfies the ops' per-device signal operand.
_SIG_BYTES = 1024

# The norms of a sandwich-norm boundary take epsilons
# large enough to move the result,
# so a kernel that swaps them or applies one to both fails.
_EPS1 = 1.0
_EPS2 = 0.125


def _require_tp4() -> list[Accelerator]:
    if accelerator_count() < _TP:
        pytest.skip(f"requires >={_TP} QAIC devices")
    return [Accelerator(i) for i in range(_TP)]


def _signal_types(dev_refs: list[DeviceRef]) -> list[BufferType]:
    return [
        BufferType(dtype=DType.uint8, shape=(_SIG_BYTES,), device=d)
        for d in dev_refs
    ]


def _signal_buffers(devs: list[Accelerator]) -> list[Buffer]:
    return [Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(d) for d in devs]


def test_qaic_tp4_allreduce_sum_hidden() -> None:
    """`mo.distributed.allreduce.sum` at 4 ranks over `[tokens, hidden]`.

    The row-parallel reduction that closes both the attention out-projection and
    the MLP down-projection in every Gemma4 decoder layer. Rank r contributes
    (r + 1), so the sum is 10 everywhere — exact in fp16, so the result is
    checked for bit equality rather than a tolerance.
    """
    devs = _require_tp4()
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    shape = (_TOKENS, _HIDDEN)

    inputs_np = [np.full(shape, i + 1, dtype=np.float16) for i in range(_TP)]
    expected = np.full(shape, _TP * (_TP + 1) // 2, dtype=np.float16)

    input_types = [
        TensorType(dtype=DType.float16, shape=shape, device=dev_refs[i])
        for i in range(_TP)
    ]

    with Graph(
        "qaic_tp4_allreduce",
        input_types=[*input_types, *_signal_types(dev_refs)],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(_TP)]
        signal_buffers = [graph.inputs[_TP + i].buffer for i in range(_TP)]
        graph.output(*ops.allreduce.sum(tensor_inputs, signal_buffers))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(_TP)]
    sig_bufs = _signal_buffers(devs)
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == _TP
    for result in results:
        np.testing.assert_array_equal(result.to_numpy(), expected)


def test_qaic_tp4_allgather_axis0() -> None:
    """`mo.distributed.allgather` at 4 ranks, `axis=0`.

    The TP=2 case in `test_ops` at four ranks: rank r contributes (r + 1) and
    every device must end up holding the four shards stacked in rank order, so
    bit equality also proves the ranks land in the right order.
    """
    devs = _require_tp4()
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    shape = (_TOKENS, _HIDDEN)

    inputs_np = [np.full(shape, i + 1, dtype=np.float16) for i in range(_TP)]
    expected = np.concatenate(inputs_np, axis=0)

    input_types = [
        TensorType(dtype=DType.float16, shape=shape, device=dev_refs[i])
        for i in range(_TP)
    ]

    with Graph(
        "qaic_tp4_allgather_axis0",
        input_types=[*input_types, *_signal_types(dev_refs)],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(_TP)]
        signal_buffers = [graph.inputs[_TP + i].buffer for i in range(_TP)]
        graph.output(*ops.allgather(tensor_inputs, signal_buffers))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(_TP)]
    sig_bufs = _signal_buffers(devs)
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == _TP
    for result in results:
        np.testing.assert_array_equal(result.to_numpy(), expected)


def test_qaic_tp4_allgather_vocab_axis_minus_1() -> None:
    """`mo.distributed.allgather` at 4 ranks, `axis=-1` — the `lm_head` gather.

    `TiledColumnParallelLinear` shards the vocab across devices and closes with
    `ops.allgather(..., axis=-1)`, so each rank holds `[tokens, vocab/4]` logits
    and every rank must end up with the full `[tokens, vocab]` row. A last-axis
    gather is a different lowering from the `axis=0` case above (the shards
    interleave within each row rather than concatenating whole rows), which is
    why a distinct per-rank value pattern is used: element (t, v) must come from
    rank `v // (vocab/4)`.
    """
    devs = _require_tp4()
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    shard = _VOCAB // _TP
    shape = (_TOKENS, shard)

    inputs_np = [np.full(shape, i + 1, dtype=np.float16) for i in range(_TP)]
    expected = np.concatenate(inputs_np, axis=-1)

    input_types = [
        TensorType(dtype=DType.float16, shape=shape, device=dev_refs[i])
        for i in range(_TP)
    ]

    with Graph(
        "qaic_tp4_allgather_vocab",
        input_types=[*input_types, *_signal_types(dev_refs)],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(_TP)]
        signal_buffers = [graph.inputs[_TP + i].buffer for i in range(_TP)]
        graph.output(*ops.allgather(tensor_inputs, signal_buffers, axis=-1))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(_TP)]
    sig_bufs = _signal_buffers(devs)
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == _TP
    for result in results:
        np.testing.assert_array_equal(result.to_numpy(), expected)


def test_qaic_tp4_broadcast_empty_then_rows() -> None:
    """`mo.distributed.broadcast` at 4 ranks with zero rows, then with rows.

    Gemma4 broadcasts its image embeddings, `[num_image_tokens, hidden]`, from
    the first device on every batch, and a text prompt leaves them with zero
    rows. The row count is symbolic, as it is in the model, so one compiled
    graph takes both batches. Values stay in [0, 100) so the fp16 round-trip is
    exact and the copies can be checked for bit equality.
    """
    devs = _require_tp4()
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    input_type = TensorType(
        dtype=DType.float16,
        shape=("num_image_tokens", _HIDDEN),
        device=dev_refs[0],
    )

    with Graph(
        "qaic_tp4_broadcast",
        input_types=[input_type, *_signal_types(dev_refs)],
    ) as graph:
        signal_buffers = [graph.inputs[1 + i].buffer for i in range(_TP)]
        graph.output(
            *ops.distributed_broadcast(graph.inputs[0].tensor, signal_buffers)
        )

    session = InferenceSession(devices=devs)
    model = session.load(graph)
    sig_bufs = _signal_buffers(devs)

    for rows in (0, _TOKENS):
        shape = (rows, _HIDDEN)
        src_np = (np.arange(rows * _HIDDEN) % 100).reshape(shape)
        src_np = src_np.astype(np.float16)
        in_buf = Buffer.from_numpy(src_np).to(devs[0])
        for d in devs:
            d.synchronize()

        results = model.execute(in_buf, *sig_bufs)

        assert len(results) == _TP
        for result in results:
            assert isinstance(result, Buffer)
            np.testing.assert_array_equal(result.to_numpy(), src_np)


def _rms_norm_ref(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 / rms * gamma.astype(np.float32)).astype(np.float16)


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize(
    ("tokens", "static_rows"),
    [
        # A step with no tokens on this rank, with the row count in the graph
        # and known only at execute time.
        (0, True),
        (0, False),
        (_TOKENS, True),
        (2 * _TOKENS, True),
    ],
)
def test_qaic_tp4_sandwich_norm(
    scaled: bool, tokens: int, static_rows: bool, tmp_path: Path
) -> None:
    """The allreduce and the two norms after it, fused into one composite.

    With qshmem, `_TOKENS` rows fit the 1-stage collective, which runs in the
    norm kernel, and twice as many take a separate allreduce launch.
    """
    devs = _require_tp4()
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    shape = (tokens, _HIDDEN)
    rng = np.random.default_rng(seed=7)
    inputs_np = [
        (0.5 * rng.standard_normal(shape)).astype(np.float16)
        for _ in range(_TP)
    ]
    residual_np = rng.standard_normal(shape).astype(np.float16)
    gamma1_np = rng.uniform(0.5, 1.5, _HIDDEN).astype(np.float16)
    gamma2_np = rng.uniform(0.5, 1.5, _HIDDEN).astype(np.float16)
    scale_np = np.array([0.5], dtype=np.float16)

    def per_device(dims: Sequence[int | str]) -> list[TensorType]:
        return [TensorType(DType.float16, dims, device=d) for d in dev_refs]

    graph_shape = [tokens if static_rows else "tokens", _HIDDEN]
    with Graph(
        "qaic_tp4_sandwich_norm",
        input_types=[
            *per_device(graph_shape),
            *_signal_types(dev_refs),
            *per_device(graph_shape),
            *per_device((_HIDDEN,)),
            *per_device((_HIDDEN,)),
            *(per_device((1,)) if scaled else []),
        ],
    ) as graph:
        args = [
            [graph.inputs[k * _TP + i] for i in range(_TP)]
            for k in range(6 if scaled else 5)
        ]
        summed = ops.allreduce.sum(
            [x.tensor for x in args[0]], [s.buffer for s in args[1]]
        )
        outputs = []
        for i in range(_TP):
            normed = ops.rms_norm(
                summed[i], args[3][i].tensor, _EPS1, multiply_before_cast=True
            )
            h = args[2][i].tensor + normed
            if scaled:
                h = h * args[5][i].tensor
            out = ops.rms_norm(
                h, args[4][i].tensor, _EPS2, multiply_before_cast=True
            )
            outputs += [out, h]
        graph.output(*outputs)

    ir_output_dir = InferenceSession.debug.ir_output_dir
    InferenceSession.debug.ir_output_dir = str(tmp_path)
    try:
        model = InferenceSession(devices=devs).load(graph)
    finally:
        InferenceSession.debug.ir_output_dir = ir_output_dir
    emitted = "\n".join(p.read_text() for p in tmp_path.rglob("*.mojo"))
    composite = (
        "DistributedAllReduceRMSNormFusedScaledResidualAdd"
        if scaled
        else "DistributedAllReduceRMSNormFusedResidualAdd"
    )
    assert composite in emitted

    def to_devs(x: np.ndarray) -> list[Buffer]:
        return [Buffer.from_numpy(x).to(d) for d in devs]

    bufs = [
        *[Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(_TP)],
        *_signal_buffers(devs),
        *to_devs(residual_np),
        *to_devs(gamma1_np),
        *to_devs(gamma2_np),
        *(to_devs(scale_np) if scaled else []),
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*bufs)

    summed_np = np.sum(
        [x.astype(np.float32) for x in inputs_np], axis=0
    ).astype(np.float16)
    normed_np = _rms_norm_ref(summed_np, gamma1_np, _EPS1)
    h_np = (
        residual_np.astype(np.float32) + normed_np.astype(np.float32)
    ).astype(np.float16)
    if scaled:
        h_np = (h_np.astype(np.float32) * np.float32(scale_np[0])).astype(
            np.float16
        )
    out_np = _rms_norm_ref(h_np, gamma2_np, _EPS2)

    assert len(results) == 2 * _TP
    for i in range(_TP):
        np.testing.assert_allclose(
            results[2 * i].to_numpy(), out_np, rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            results[2 * i + 1].to_numpy(), h_np, rtol=2e-2, atol=2e-2
        )
