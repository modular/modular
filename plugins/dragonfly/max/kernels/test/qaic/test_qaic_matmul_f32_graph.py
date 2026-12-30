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
"""fp32 `mo.matmul` on one SoC, built as the stock `glm5_next` builds it.

The stock model keeps three projections in fp32, each `x @ W^T` with `W` in its
stored `[N, K]` layout: the mHC mix (`K = 4 * 4096`, `N = 24`), the router gate
(`K = 4096`, `N = 288`) and the indexer's head weights (`K = 4096`, `N = 32`).
All three are replicated under tensor parallelism, so these are also the
per-device shapes at TP4. The graph writes `x @ W.T` with a transpose, as the
model does, so the test also checks that the transpose folds into the matmul.
Each case is compared with a float64 numpy golden. The sizes that depend on
VTCM are AI100's.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops

_HIDDEN = 4096
_HC_MULT = 4

# fp32 sums of K products in a different order than numpy's: the error grows
# with sqrt(K) times the largest product, far under 1e-5 of the output's peak.
_REL_TOL = 1e-5


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    accelerator = Accelerator(0)
    return InferenceSession(devices=[accelerator]), accelerator


def _load(graph: Graph, ir_dir: Path | None) -> Model:
    """Loads `graph`; with `ir_dir`, in a session that writes the Mojo it
    emits there."""
    session, accelerator = _session()
    if ir_dir is None:
        return session.load(graph)
    saved = InferenceSession.debug.ir_output_dir
    InferenceSession.debug.ir_output_dir = str(ir_dir)
    try:
        return InferenceSession(devices=[accelerator]).load(graph)
    finally:
        InferenceSession.debug.ir_output_dir = saved


def _run(
    name: str,
    x: np.ndarray,
    w: np.ndarray,
    scale: np.ndarray | None = None,
    transposed: bool = True,
    sigmoid: bool = False,
    ir_dir: Path | None = None,
) -> np.ndarray:
    """Returns `x @ w.T` on the device, times `scale[:, None]` when given, and
    through a sigmoid with `sigmoid`.

    With `transposed` False, `w` is `[K, N]` and the graph computes `x @ w`.
    """
    _, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    m, k = x.shape
    input_types = [
        TensorType(DType.float32, [m, k], dev),
        TensorType(DType.float32, list(w.shape), dev),
    ]
    if scale is not None:
        input_types.append(TensorType(DType.float32, [m, 1], dev))
    with Graph(name, input_types=input_types) as graph:
        b = graph.inputs[1].tensor
        out = graph.inputs[0].tensor @ (b.T if transposed else b)
        if scale is not None:
            # The mHC mix scales the product by each row's rms, an epilogue
            # that fuses into the matmul's store.
            out = out * graph.inputs[2].tensor
        if sigmoid:
            # The router's scores, whose sigmoid fuses the same way.
            out = ops.sigmoid(out)
        graph.output(out)

    model = _load(graph, ir_dir)
    args = [Buffer.from_numpy(x).to(accelerator)]
    args.append(Buffer.from_numpy(w).to(accelerator))
    if scale is not None:
        args.append(Buffer.from_numpy(scale).to(accelerator))
    return model.execute(*args)[0].to(CPU()).to_numpy()


def _check(got: np.ndarray, expected: np.ndarray) -> None:
    tol = _REL_TOL * float(np.abs(expected).max())
    err = float(np.abs(got.astype(np.float64) - expected).max())
    assert err <= tol, f"max abs error {err:.3g} > {tol:.3g}"


def _check_fused(ir_dir: Path) -> None:
    """Checks that the epilogue runs in the matmul's store, not in a launch of
    its own.

    The strings are the graph compiler's emitted Mojo:
    `mogg_launch_declarative[` starts each declarative kernel launch, and
    `_MoggOutputStoreFusionTensor` wraps an output whose store runs a fused
    epilogue.
    """
    emitted = "\n".join(p.read_text() for p in ir_dir.rglob("*.mojo"))
    assert "MatmulOp.execute_device" in emitted
    assert emitted.count("mogg_launch_declarative[") == 1
    assert "_MoggOutputStoreFusionTensor" in emitted


@pytest.mark.parametrize(
    "site,m,k,n",
    [
        # Decode, a speculative verify step and a prefill chunk at each site.
        ("mhc", 1, _HC_MULT * _HIDDEN, (2 + _HC_MULT) * _HC_MULT),
        ("mhc", 4, _HC_MULT * _HIDDEN, (2 + _HC_MULT) * _HC_MULT),
        ("mhc", 300, _HC_MULT * _HIDDEN, (2 + _HC_MULT) * _HC_MULT),
        ("router", 1, _HIDDEN, 288),
        ("router", 4, _HIDDEN, 288),
        ("router", 300, _HIDDEN, 288),
        ("indexer", 1, _HIDDEN, 32),
        ("indexer", 4, _HIDDEN, 32),
        ("indexer", 300, _HIDDEN, 32),
        # No model shape: each core's 130 rows of 64 KiB exceed VTCM, so the
        # kernel stages them in chunks.
        ("chunked", 4, _HC_MULT * _HIDDEN, 16 * 130),
    ],
)
def test_matmul_f32(site: str, m: int, k: int, n: int) -> None:
    rng = np.random.default_rng(m * 7919 + n)
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32)
    got = _run(f"matmul_f32_{site}_M{m}", x, w)
    _check(got, x.astype(np.float64) @ w.astype(np.float64).T)


@pytest.mark.compile_on_gpu("the test reads the Mojo that the compile emits")
def test_matmul_f32_fused_scale(tmp_path: Path) -> None:
    m, k, n = 4, _HC_MULT * _HIDDEN, (2 + _HC_MULT) * _HC_MULT
    rng = np.random.default_rng(17)
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, (m, 1)).astype(np.float32)
    got = _run("matmul_f32_mhc_scaled", x, w, scale, ir_dir=tmp_path)
    expected = (x.astype(np.float64) @ w.astype(np.float64).T) * scale
    _check(got, expected)
    _check_fused(tmp_path)


@pytest.mark.compile_on_gpu("the test reads the Mojo that the compile emits")
def test_matmul_f32_fused_sigmoid(tmp_path: Path) -> None:
    m, k, n = 4, _HIDDEN, 288
    rng = np.random.default_rng(23)
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32)
    got = _run("matmul_f32_router_scores", x, w, sigmoid=True, ir_dir=tmp_path)
    logits = x.astype(np.float64) @ w.astype(np.float64).T
    _check(got, 1.0 / (1.0 + np.exp(-logits)))
    _check_fused(tmp_path)


@pytest.mark.compile_on_gpu("the compile fails, so there is no MEF to replay")
def test_matmul_f32_untransposed() -> None:
    x = np.zeros((1, _HIDDEN), dtype=np.float32)
    w = np.zeros((_HIDDEN, 32), dtype=np.float32)
    # A compile-time constraint surfaces as a generic compile failure raised
    # from the compiler's own error, which holds the constraint's message.
    with pytest.raises(RuntimeError, match="Failed to compile the model") as e:
        _run("matmul_f32_untransposed", x, w, transposed=False)
    assert "mo.matmul: fp32 needs transpose_b" in str(e.value.__cause__)


def test_matmul_f32_rejects_k_past_vtcm() -> None:
    # On AI100's 8 MiB of VTCM, a 4 MiB row each of `a` and `b` leaves no room
    # for the slack the kernel keeps.
    k = 1 << 20
    x = np.zeros((1, k), dtype=np.float32)
    w = np.zeros((8, k), dtype=np.float32)
    with pytest.raises(Exception, match="fit VTCM"):
        _run("matmul_f32_k_past_vtcm", x, w)


def test_matmul_f32_rejects_ragged_k() -> None:
    x = np.zeros((1, 100), dtype=np.float32)
    w = np.zeros((8, 100), dtype=np.float32)
    with pytest.raises(Exception, match="multiple of 32"):
        _run("matmul_f32_ragged_k", x, w)
