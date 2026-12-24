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
"""Chained-K qshmem allreduce in a compiled graph: the wedge bisect.

The full gemma4 model wedges on its first TP=4 decode step (120 qshmem
allreduce dispatches per forward: 60 layers x 2, post-attention and post-MLP inside the graph's command buffers), while
every host-paced context passes: the standalone benchmark sustains thousands
of collectives, and the single-layer test — one allreduce dispatch per
host-synchronized ``execute()`` — is green. The variable separating them is
how many collectives are in flight inside one compiled forward, with no host
barrier between them.

This test isolates exactly that variable with zero model code: a graph that
chains ``k`` allreduces (each output scaled by ``1/num_devices`` and fed to
the next, so values stay at 1.0 and every link is data-dependent — nothing
can fold or reorder), compiled and executed via ``InferenceSession`` like
the model. The payload is gemma4's real decode allreduce payload (5376 fp16
per device, under the qshmem dispatch threshold), so every link routes
through ``qshmem_allreduce_1stage``.

``k`` ladders up 1 -> 120. Findings as of writing (each verdict from a run on
4 real devices; every host-side ordering theory was implemented and tested):

- ``k=1`` passes; ``k=2`` wedges (producer-side SEND of the second
  collective's first transfer times out; consumer RECV strands).
- Serializing whole calls (``_ArCallLock``) does not fix it: not overlap.
- Fencing pending async kernels (``ctx.synchronize()`` pre-launch, like the
  QCCL path) does not fix it: not queue-jumping.
- The ``pure`` variant (no compute op between collectives) also wedges.
- Fresh in/out buffers and interior-offset buffers per call both pass at
  kernel level: not buffers.
- ``test_qshmem_two_executes`` (K=1 graph, two host-synced executes, with
  in-graph input-replication ops) wedges on the second execute.
- ``test_qshmem_minimal_graph_two_executes`` (collective-only graph,
  per-device inputs, no in-graph kernels) PASSES two executes.

Net: the second qshmem collective wedges iff compiled graph kernels executed
on the devices since the previous collective — driver-level DMAs in between
are fine. The failure is a device/driver-level interaction between graph
kernel execution and live qshmem transaction state (doorbells/VCs), not a
host-ordering bug. Expected to fail at k=2 until that interaction is fixed;
``manual``, so it never gates CI.

A wedge poisons the devices for the remaining cases in this process, so run
ascending and trust only the FIRST failure; later cases may cascade-fail.
"""

import os
import time

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn.legacy.comm import Signals

_NUM_DEVICES = 4
_HIDDEN = 5376
"""gemma4's decode-step allreduce payload: 5376 fp16 elements per device,
under ``QSHMEM_ALLREDUCE_MAX_BYTES`` so dispatch picks the qshmem kernel."""


def _build_chain_graph(
    k: int, devices: list[DeviceRef], scale: bool, matmul: bool = False
) -> Graph:
    hidden_type = TensorType(
        DType.float16, shape=[1, _HIDDEN], device=devices[0]
    )
    signals = Signals(devices=devices)
    input_types: list[TensorType | BufferType] = [
        hidden_type,
        *signals.input_types(),
    ]

    with Graph(
        f"qshmem_chained_allreduce_k{k}",
        input_types=input_types,
    ) as graph:
        hidden, *variadic = graph.inputs
        signal_buffers = [v.buffer for v in variadic[: len(devices)]]

        xs = [hidden.tensor.to(dev) for dev in devices]
        for _ in range(k):
            xs = ops.allreduce.sum(xs, signal_buffers)
            # Scaled variant: a compute kernel between collectives (models a
            # layer's kernels) and values pinned at 1.0 for any k. Pure
            # variant: collectives back-to-back, values grow as
            # num_devices^k (exact powers of two in fp16, so k must stay
            # small enough not to overflow).
            if scale:
                xs = [x * (1.0 / _NUM_DEVICES) for x in xs]
            if matmul:
                # A real matmul between collectives, which the elementwise
                # scale above is not: it runs the HMX/VTCM matmul kernels a
                # model layer runs. The weight is the identity, so values are
                # unchanged and the comparison stays bit-exact -- the point is
                # the kernel's resource use, not its arithmetic.
                eye = np.eye(_HIDDEN, dtype=np.float16)
                xs = [
                    ops.matmul(
                        x,
                        ops.constant(eye, dtype=DType.float16, device=x.device),
                    )
                    for x in xs
                ]
        graph.output(xs[0])

    return graph


def _pattern(iteration: int = 0) -> np.ndarray:
    """Per-element, per-iteration input pattern.

    `np.ones` cannot detect this class of fault: every element and every call
    produce the same value, so a stale result from the previous collective, or
    one landed at the wrong offset, still compares equal. Varying the value
    with both the element index and the iteration makes either visible. Values
    stay in 1..9 so even the k=4 pure chain (256x) is exact in fp16.
    """
    j = np.arange(_HIDDEN, dtype=np.float16)
    # The iteration offset is taken modulo a small period on purpose: it must
    # vary between CONSECUTIVE iterations for a stale result to be detectable,
    # but it must not grow, or at high iteration counts the fp16 sums stop
    # being exact and the oracle reports its own rounding as corruption. With
    # values in 1..12 the k=4 pure chain (256x) still lands under 2048.
    return (
        (1.0 + (j % 8) + (iteration % 5)).astype(np.float16).reshape(1, _HIDDEN)
    )


def test_qshmem_minimal_graph_two_executes() -> None:
    """Two executes of a graph that is ONLY the collective.

    Per-device inputs (no ``.to()`` replication kernels), output is rank 0's
    allreduce result unmodified — the graph has no compute kernels at all.
    If this still wedges on the second execute, the trigger is the session
    execute machinery around the collective (network activation/VC cycling),
    not any adjacent kernel.
    """
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC device(s)", pytrace=False)

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]

    signals = Signals(devices=devices)
    input_types: list[TensorType | BufferType] = [
        *(
            TensorType(DType.float16, shape=[1, _HIDDEN], device=dev)
            for dev in devices
        ),
        *signals.input_types(),
    ]
    with Graph(
        "qshmem_minimal_allreduce",
        input_types=input_types,
    ) as graph:
        inputs = list(graph.inputs)
        xs = [v.tensor for v in inputs[:_NUM_DEVICES]]
        signal_buffers = [
            v.buffer for v in inputs[_NUM_DEVICES : 2 * _NUM_DEVICES]
        ]
        xs = ops.allreduce.sum(xs, signal_buffers)
        graph.output(xs[0])

    session = InferenceSession(devices=accels)
    runtime = session.init(session.compile(graph))
    signal_buffers = Signals(devices=devices).buffers()

    for i in range(2):
        x = _pattern(i)
        per_dev = [
            Buffer.from_numpy(x).to(accels[d]) for d in range(_NUM_DEVICES)
        ]
        for a in accels:
            a.synchronize()
        results = runtime.execute(*per_dev, *signal_buffers)
        out = results[0].to_numpy()
        mismatches = int(np.count_nonzero(out != (x * _NUM_DEVICES)))
        print(f"[minimal-graph iter={i}] mismatches={mismatches}")
        assert mismatches == 0


def test_qshmem_two_executes() -> None:
    """Two collectives via two host-synced executes of a K=1 graph.

    Discriminator for the chained K=2 wedge: if this passes while K=2 in one
    graph fails, the breakage is specific to two collectives inside a single
    ``execute`` (interleaved network-segment machinery); if this also
    wedges, any second collective through a session context fails.
    """
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC device(s)", pytrace=False)

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]

    graph = _build_chain_graph(1, devices, scale=False)
    session = InferenceSession(devices=accels)
    runtime = session.init(session.compile(graph))
    signal_buffers = Signals(devices=devices).buffers()

    for i in range(2):
        x = _pattern(i)
        hidden = Buffer.from_numpy(x).to(accels[0])
        for a in accels:
            a.synchronize()
        results = runtime.execute(hidden, *signal_buffers)
        out = results[0].to_numpy()
        mismatches = int(np.count_nonzero(out != (x * _NUM_DEVICES)))
        print(f"[two-executes iter={i}] mismatches={mismatches}")
        assert mismatches == 0


def test_qshmem_matmul_no_d2d_input() -> None:
    """The k=1 matmul case, but fed per-device instead of broadcast in-graph.

    `_build_chain_graph` starts with `hidden.tensor.to(dev)`, a device-to-device
    broadcast, so the first collective's input arrives by D2D copy. Only k=1
    fails in the matmul case, and k=1 is the only depth whose collective
    consumes that copy rather than a previous collective's output -- so this
    feeds each rank from the host and changes nothing else.
    """
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC device(s)", pytrace=False)

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]

    signals = Signals(devices=devices)
    input_types: list[TensorType | BufferType] = [
        *[
            TensorType(DType.float16, shape=[1, _HIDDEN], device=d)
            for d in devices
        ],
        *signals.input_types(),
    ]
    with Graph(
        "qshmem_matmul_no_d2d",
        input_types=input_types,
    ) as graph:
        allin = graph.inputs[:_NUM_DEVICES]
        signal_buffers = [
            v.buffer for v in graph.inputs[_NUM_DEVICES : 2 * _NUM_DEVICES]
        ]
        xs = ops.allreduce.sum([v.tensor for v in allin], signal_buffers)
        xs = [x * (1.0 / _NUM_DEVICES) for x in xs]
        eye = np.eye(_HIDDEN, dtype=np.float16)
        xs = [
            ops.matmul(
                x, ops.constant(eye, dtype=DType.float16, device=x.device)
            )
            for x in xs
        ]
        graph.output(xs[0])

    session = InferenceSession(devices=accels)
    runtime = session.init(session.compile(graph))
    signal_buffers = Signals(devices=devices).buffers()

    total = 0
    fails = 0
    iters = int(os.environ.get("QSHMEM_REPRO_ITERS", "12"))
    for i in range(iters):
        x = _pattern(i)
        per_dev = [
            Buffer.from_numpy(x).to(accels[d]) for d in range(_NUM_DEVICES)
        ]
        for a in accels:
            a.synchronize()
        results = runtime.execute(*per_dev, *signal_buffers)
        out = results[0].to_numpy()
        mismatches = int(np.count_nonzero(out != x))
        note = ""
        if mismatches:
            note = f" first={out.flat[0]} expected={x.flat[0]}"
        print(f"[no-d2d iter={i}] mismatches={mismatches}{note}")
        total += mismatches
        if mismatches:
            fails += 1
    print(f"RATE {fails}/{iters} executes corrupt")
    assert total == 0


@pytest.mark.parametrize(
    "compute",
    ["matmul", "elementwise", "none"],
    ids=["matmul", "elementwise", "none"],
)
@pytest.mark.parametrize("k", [1, 4, 16, 60])
def test_qshmem_chained_allreduce_matmul(k: int, compute: str) -> None:
    """Collectives with a real matmul between them.

    The `scaled` variant's compute is an elementwise multiply, which uses none
    of the resources a layer's kernels use. This variant puts an identity
    matmul on each link instead: HMX and VTCM get exercised, while the
    identity keeps the expected value exactly equal to the input so the check
    stays bit-exact.
    """
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC device(s)", pytrace=False)

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]

    # "none" strips the graph to input -> allreduce -> output, so the only
    # thing between executes is the collective itself.
    graph = _build_chain_graph(
        k,
        devices,
        scale=(compute != "none"),
        matmul=(compute == "matmul"),
    )
    session = InferenceSession(devices=accels)
    runtime = session.init(session.compile(graph))
    signal_buffers = Signals(devices=devices).buffers()

    total = 0
    fails = 0
    iters = int(os.environ.get("QSHMEM_REPRO_ITERS", "12"))
    # Warm up so compilation and first-touch mapping stay out of the timing.
    warmup = 5 if iters > 20 else 0
    durations: list[float] = []
    for i in range(iters + warmup):
        x = _pattern(i)
        hidden = Buffer.from_numpy(x).to(accels[0])
        for a in accels:
            a.synchronize()
        _t0 = time.perf_counter()
        results = runtime.execute(hidden, *signal_buffers)
        out = results[0].to_numpy()
        _dt = time.perf_counter() - _t0
        if i >= warmup:
            durations.append(_dt)
        # With no scaling in the graph, one allreduce multiplies by the rank
        # count, so the expected value scales with the chain depth.
        expected = x if compute != "none" else x * np.float16(_NUM_DEVICES**k)
        mismatches = int(np.count_nonzero(out != expected))
        note = ""
        if mismatches:
            # Classify the failure: a stale buffer means the collective's write
            # never landed before the consumer read it; zeros mean it landed
            # empty; anything else means it landed wrong.
            prev = _pattern(i - 1) if i > 0 else None
            if prev is not None and compute == "none":
                prev = prev * np.float16(_NUM_DEVICES**k)
            if prev is not None and not np.count_nonzero(out != prev):
                note = " STALE(prev iteration's value)"
            elif not np.count_nonzero(out):
                note = " ZERO"
            else:
                uniq = np.unique(out)
                note = (
                    f" OTHER distinct={uniq.size}"
                    f" first={out.flat[0]} expected={expected.flat[0]}"
                    f" min={out.min()} max={out.max()}"
                )
                # Is it a scaled/unscaled variant of the right answer?
                nz = expected.flat[0]
                if nz != 0:
                    note += f" ratio={float(out.flat[0]) / float(nz):.4f}"
        if mismatches:
            fails += 1
            print(f"[{compute} k={k} iter={i}] mismatches={mismatches}{note}")
        total += mismatches
        if mismatches:
            fails += 1
    print(f"RATE {fails}/{iters} executes corrupt")
    if durations:
        durations.sort()
        med = durations[len(durations) // 2] * 1e3
        print(f"TIME k={k} median_execute_ms={med:.3f} n={len(durations)}")
    assert total == 0


@pytest.mark.parametrize("scale", [False, True], ids=["pure", "scaled"])
@pytest.mark.parametrize("k", [1, 2, 4, 8, 16, 32, 62, 120])
def test_qshmem_chained_allreduce(k: int, scale: bool) -> None:
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC device(s)", pytrace=False)
    if not scale and k > 7:
        pytest.skip("pure chain overflows fp16 past 4^7")

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]

    graph = _build_chain_graph(k, devices, scale)
    session = InferenceSession(devices=accels)
    runtime = session.init(session.compile(graph))

    x = _pattern()
    hidden = Buffer.from_numpy(x).to(accels[0])
    signal_buffers = Signals(devices=devices).buffers()

    for a in accels:
        a.synchronize()
    results = runtime.execute(hidden, *signal_buffers)

    assert len(results) >= 1
    assert isinstance(results[0], Buffer)
    out = results[0].to_numpy()
    expected = x if scale else (x * np.float16(_NUM_DEVICES**k))
    mismatches = int(np.count_nonzero(out != expected))
    variant = "scaled" if scale else "pure"
    print(
        f"[chained k={k} {variant}] mismatches={mismatches}"
        f" sample={out[0, :4]} expected={expected[0, :4]}"
    )
    assert mismatches == 0
