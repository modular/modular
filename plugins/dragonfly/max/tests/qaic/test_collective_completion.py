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
"""Host reads must wait for a collective that no later dispatch consumes.

A collective runs on the device context's separate collective stream, and its
exit semaphore is consumed only by the NEXT main-stream submission. A host read
therefore has to wait on that edge as well, or a graph whose terminal operation
is an Allreduce can be read before the collective has landed.

The probe builds the same computation three ways and compares:

- A: no collective -- per-device values, summed on the host for ground truth.
- B: terminal Allreduce, read twice with a device sync in between.
- C: terminal Allreduce plus ONE ordinary downstream dispatch.

B's two reads differing while C is correct isolates completion ordering from
arithmetic: the collective computes the right answer either way, so a wrong
first read can only be a read that raced it. Ground truth comes from A, which
runs on-device, so a fp16-vs-fp32 reference argument cannot explain a mismatch.

Separate target from ``test_ops`` because the graph compilations dominate: four
parametrizations at three graphs each is minutes, not seconds.
"""

import time

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)

_TOKENS = 6
_K = 128
_SIG_BYTES = 1024


def _chain(
    x: TensorValue,
    dev: DeviceRef,
    base_seed: int,
    num_chained: int,
    n_dim: int,
    chain_mode: str,
) -> TensorValue:
    """``num_chained`` matmuls, either independent-and-summed or chained."""
    cur = x.to(dev)
    total: TensorValue | None = None
    for j in range(num_chained):
        rng = np.random.default_rng(base_seed + j)
        w_np = (rng.standard_normal((_K, n_dim)) * 0.1).astype(np.float16)
        w = ops.constant(w_np, dtype=DType.float16, device=DeviceRef.CPU()).to(
            dev
        )
        out = (cur if chain_mode == "sequential" else x.to(dev)) @ w
        if chain_mode == "sequential":
            cur = out
            total = out
        else:
            total = out if total is None else total + out
    assert total is not None
    return total


def _run(num_chained: int, n_dim: int, chain_mode: str) -> dict[str, float]:
    num_devices = 2
    accels = [Accelerator(i) for i in range(num_devices)]
    devices = [DeviceRef.from_device(a) for a in accels]
    dev0 = devices[0]
    seeds = [100, 110]

    rng_x = np.random.default_rng(seed=17)
    x_np = rng_x.standard_normal((_TOKENS, _K)).astype(np.float16)
    x_type = TensorType(dtype=DType.float16, shape=(_TOKENS, _K), device=dev0)
    sig_types = [
        BufferType(dtype=DType.uint8, shape=(_SIG_BYTES,), device=devices[i])
        for i in range(num_devices)
    ]

    def _chain_on(x: TensorValue, i: int) -> TensorValue:
        return _chain(x, devices[i], seeds[i], num_chained, n_dim, chain_mode)

    with Graph(
        f"collcomp_a_{chain_mode}_{num_chained}",
        input_types=[x_type],
    ) as graph_a:
        xa = graph_a.inputs[0].tensor
        graph_a.output(*[_chain_on(xa, i).to(dev0) for i in range(num_devices)])

    def _build_ar(name: str, downstream: bool) -> Graph:
        with Graph(
            name,
            input_types=[x_type, *sig_types],
        ) as g:
            xb = g[0].tensor
            sig_bufs = [g[1 + i].buffer for i in range(num_devices)]
            reduced = ops.allreduce.sum(
                [_chain_on(xb, i) for i in range(num_devices)], sig_bufs
            )
            if downstream:
                ones = ops.constant(
                    np.ones((_TOKENS, n_dim), dtype=np.float16),
                    dtype=DType.float16,
                    device=DeviceRef.CPU(),
                ).to(dev0)
                g.output(reduced[0] + ones)
            else:
                g.output(reduced[0])
        return g

    graph_b = _build_ar(f"collcomp_b_term_{chain_mode}_{num_chained}", False)
    graph_c = _build_ar(f"collcomp_c_down_{chain_mode}_{num_chained}", True)

    def _sig_bufs() -> list[Buffer]:
        return [
            Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(accels[i])
            for i in range(num_devices)
        ]

    def _sync() -> None:
        for a in accels:
            a.synchronize()

    session = InferenceSession(devices=accels)

    model_a = session.load(graph_a)
    _sync()
    res_a = model_a.execute(Buffer.from_numpy(x_np).to(accels[0]))
    truth = res_a[0].to_numpy().astype(np.float32) + res_a[1].to_numpy().astype(
        np.float32
    )

    model_b = session.load(graph_b)
    _sync()
    res_b = model_b.execute(Buffer.from_numpy(x_np).to(accels[0]), *_sig_bufs())
    b_read1 = res_b[0].to_numpy().astype(np.float32)
    _sync()
    time.sleep(0.25)
    _sync()
    b_read2 = res_b[0].to_numpy().astype(np.float32)

    model_c = session.load(graph_c)
    _sync()
    res_c = model_c.execute(Buffer.from_numpy(x_np).to(accels[0]), *_sig_bufs())
    c_out = res_c[0].to_numpy().astype(np.float32) - 1.0

    return {
        "truth_absmax": float(np.abs(truth).max()),
        "B_read1_err": float(np.abs(b_read1 - truth).max()),
        "B_read2_err": float(np.abs(b_read2 - truth).max()),
        "B_read1_vs_read2": float(np.abs(b_read1 - b_read2).max()),
        "C_err": float(np.abs(c_out - truth).max()),
    }


@pytest.mark.parametrize(
    ("num_chained", "chain_mode"),
    [(1, "parallel"), (3, "parallel"), (3, "sequential"), (6, "sequential")],
)
def test_qaic_terminal_allreduce_completion(
    num_chained: int, chain_mode: str
) -> None:
    """A terminal Allreduce must be complete before the host reads its output."""
    if accelerator_count() < 2:
        pytest.skip("requires >=2 QAIC devices")

    n_dim = _K if chain_mode == "sequential" else 32
    r = _run(num_chained, n_dim, chain_mode)
    print(
        f"COLLCOMP mode={chain_mode} dispatches={num_chained} "
        f"truth_absmax={r['truth_absmax']:.6g} "
        f"B_terminal_read1_err={r['B_read1_err']:.6g} "
        f"B_terminal_read2_err={r['B_read2_err']:.6g} "
        f"B_read1_vs_read2={r['B_read1_vs_read2']:.6g} "
        f"C_downstream_err={r['C_err']:.6g}"
    )

    tol = 0.05 * max(r["truth_absmax"], 1.0)
    assert r["C_err"] < tol, f"downstream-op variant wrong: {r}"
    assert r["B_read2_err"] < tol, f"re-read of terminal Allreduce wrong: {r}"
    # The regression this locks down: the FIRST read of a terminal collective.
    assert r["B_read1_err"] < tol, (
        f"terminal Allreduce read before it landed: {r}"
    )
