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
"""Checks the refine path's batched dot against the staged batched matmul.

The last-write refinement scores one batched product at fp32 after the
first product returned to the staged matmul. The staged path dispatches
the remaining product to a naive 16x16-thread kernel that leaves most
threads idle. The batched-dot op computes the same product in one
launch, taking B in its natural ``[batch, n, k]`` layout so the
transposed operand is read in place. On GPU the op's output must match
the staged matmul bit for bit, since both walk K in the same serial
order.
"""

import numpy as np
import torch
from max import functional as F
from max.driver import CPU, Accelerator
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.architectures.dspine_modulev3.selection import (
    _batched_matmul,
    batched_dot,
)
from max.tensor import Tensor

BATCH = 12
M1, N1, K1 = 1, 16, 5120
M2, N2, K2 = 16, 16, 512
# Above the kernel's 1024-thread block, so the strided loop must cover
# the tail outputs a one-thread-per-output launch would drop.
M3, N3, K3 = 64, 32, 8


class _Routed(Module[..., Tensor]):
    """Feeds the op B in its natural layout, as the served path does."""

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return _batched_matmul(a, b)


class _Staged(Module[..., Tensor]):
    """The staged matmul over the same natural-layout B."""

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return a @ b.transpose(-1, -2)


def _run(
    module: Module[..., Tensor],
    a: np.ndarray,
    b: np.ndarray,
    m: int,
    k: int,
    n: int,
    device: DeviceRef,
) -> np.ndarray:
    run = module.compile(
        TensorType(DType.float32, ["batch", m, k], device),
        TensorType(DType.float32, ["batch", n, k], device),
    )
    out = run(
        Tensor.from_dlpack(torch.from_numpy(a)).to(device.to_device()),
        Tensor.from_dlpack(torch.from_numpy(b)).to(device.to_device()),
    )
    return np.from_dlpack(out.to(CPU()))


def test_batched_dot_matches_staged_matmul_on_gpu() -> None:
    """The op's product matches the staged matmul bit for bit on GPU.

    Both arms run on the same device over the same inputs: the routed
    arm takes the batched-dot op over the natural-layout B, the staged
    arm the batched matmul that dispatches to the naive kernel at these
    shapes.
    """
    device = DeviceRef.from_device(Accelerator())
    for m, n, k in ((M1, N1, K1), (M2, N2, K2)):
        rng = np.random.default_rng(5 if m == 1 else 6)
        a = rng.standard_normal((BATCH, m, k)).astype(np.float32)
        b = rng.standard_normal((BATCH, n, k)).astype(np.float32)
        routed = _run(_Routed(), a, b, m, k, n, device)
        staged = _run(_Staged(), a, b, m, k, n, device)
        np.testing.assert_array_equal(routed, staged)


def test_batched_dot_covers_every_output_element() -> None:
    """A product wider than one block keeps every output element.

    With ``m * n`` above the 1024-thread block cap, a one-thread-per-
    output launch would leave the tail outputs unwritten. The routed
    result must match the staged matmul everywhere.
    """
    device = DeviceRef.from_device(Accelerator())
    rng = np.random.default_rng(8)
    a = rng.standard_normal((BATCH, M3, K3)).astype(np.float32)
    b = rng.standard_normal((BATCH, N3, K3)).astype(np.float32)
    routed = _run(_Routed(), a, b, M3, K3, N3, device)
    staged = _run(_Staged(), a, b, M3, K3, N3, device)
    np.testing.assert_array_equal(routed, staged)


def test_batched_dot_falls_back_to_staged_matmul_on_cpu() -> None:
    """The CPU arm routes to the staged matmul, not the GPU-only op.

    The routed graph must carry no batched-dot custom op; the staged
    matmul and the routed one must agree bit for bit.
    """
    device = DeviceRef.CPU()
    routed_graph, _ = _Routed().stage(
        TensorType(DType.float32, ["batch", M2, K2], device),
        TensorType(DType.float32, ["batch", N2, K2], device),
    )
    assert "batched_dot_fp32" not in str(routed_graph)
    for m, n, k in ((M1, N1, K1), (M2, N2, K2)):
        rng = np.random.default_rng(5 if m == 1 else 6)
        a = rng.standard_normal((BATCH, m, k)).astype(np.float32)
        b = rng.standard_normal((BATCH, n, k)).astype(np.float32)
        routed = _run(_Routed(), a, b, m, k, n, device)
        staged = _run(_Staged(), a, b, m, k, n, device)
        np.testing.assert_array_equal(routed, staged)


def test_batched_dot_rejects_a_rank_mismatch() -> None:
    """A shape the op does not take fails loudly, not silently."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((BATCH, M2, K2)).astype(np.float32)
    b = rng.standard_normal((BATCH, N2, K2)).astype(np.float32)
    a_t = Tensor.from_dlpack(torch.from_numpy(a))
    b_t = Tensor.from_dlpack(torch.from_numpy(b))
    try:
        with_f = F.functional(batched_dot)
        with_f(a_t.reshape([BATCH, K2]), b_t)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("a rank-2 input must not be accepted")


def test_batched_dot_writes_zeros_when_k_is_zero() -> None:
    """A zero-trip K loop writes the zeros the staged matmul promises.

    The output has ``m * n`` elements per batch even at ``k == 0``, so
    the op must write zeros there, not leave buffer bits. The caller's
    reshape refuses a 0 dim beside ``-1``, so this calls the op
    directly at the shapes the kernel takes.
    """
    device = DeviceRef.from_device(Accelerator())
    m, n, k = 1, 3, 0
    rng = np.random.default_rng(11)
    a = rng.standard_normal((BATCH, m, k)).astype(np.float32)
    b = rng.standard_normal((BATCH, n, k)).astype(np.float32)
    with_f = F.functional(batched_dot)
    routed = np.from_dlpack(
        with_f(
            Tensor.from_dlpack(torch.from_numpy(a)).to(device.to_device()),
            Tensor.from_dlpack(torch.from_numpy(b)).to(device.to_device()),
        ).to(CPU())
    )
    np.testing.assert_array_equal(routed, np.zeros((BATCH, m, n)))


def test_batched_dot_rejects_a_batch_mismatch() -> None:
    """A ``b`` whose batch differs from ``a`` fails at op entry.

    The kernel offsets ``b`` by ``batch * n * k``, so a one-batch ``b``
    would read past its buffer instead of broadcasting.
    """
    device = DeviceRef.from_device(Accelerator())
    rng = np.random.default_rng(12)
    a = rng.standard_normal((BATCH, M2, K2)).astype(np.float32)
    b = rng.standard_normal((1, N2, K2)).astype(np.float32)
    try:
        routed_run = _Routed().compile(
            TensorType(DType.float32, [BATCH, M2, K2], device),
            TensorType(DType.float32, [1, N2, K2], device),
        )
        routed_run(
            Tensor.from_dlpack(torch.from_numpy(a)).to(device.to_device()),
            Tensor.from_dlpack(torch.from_numpy(b)).to(device.to_device()),
        )
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("a batch-1 b must not be accepted")
