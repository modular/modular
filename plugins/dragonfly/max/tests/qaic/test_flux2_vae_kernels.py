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
"""Dragonfly kernels at the FLUX.2 VAE decoder's shapes, against numpy.

Each case runs one op the way the decoder's graph builds it, at the shapes
of the 384x384 to 1024x1024 images, on one Dragonfly device: the 1x1 shortcut
conv as a fused matmul, the group norms, and the 3x3 convolutions.
"""

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from max.graph.type import FilterLayout


@pytest.mark.parametrize(
    "M,K,N",
    [
        (36864, 512, 256),  # a 192x192 map, the 384x384 image
        (61504, 512, 256),  # a 248x248 map, the 496x496 image
        (246016, 256, 128),  # a 496x496 map, the 496x496 image
    ],
)
def test_qaic_vae_shortcut_matmul(M: int, K: int, N: int) -> None:
    """Checks the FLUX.2 VAE 1x1 ``conv_shortcut`` as the graph compiler
    fuses it: an NK-layout matmul with a bias and residual-add epilogue."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=7)
    a_np = rng.standard_normal((M, K)).astype(np.float16)
    w_np = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float16)
    bias_np = rng.standard_normal((N,)).astype(np.float16)
    res_np = rng.standard_normal((M, N)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_vae_shortcut_matmul",
        input_types=[
            TensorType(DType.float16, (M, K), dev_ref),
            TensorType(DType.float16, (N, K), dev_ref),
            TensorType(DType.float16, (N,), dev_ref),
            TensorType(DType.float16, (M, N), dev_ref),
        ],
    ) as graph:
        a, w, bias, res = (v.tensor for v in graph.inputs)
        graph.output(a @ ops.transpose(w, 0, 1) + bias + res)

    model = InferenceSession(devices=[dev]).load(graph)
    bufs = [
        Buffer.from_numpy(x).to(d)
        for x, d in zip(
            (a_np, w_np, bias_np, res_np), model.input_devices, strict=True
        )
    ]
    (result,) = model.execute(*bufs)

    expected = (
        a_np.astype(np.float32) @ w_np.astype(np.float32).T
        + bias_np.astype(np.float32)
        + res_np.astype(np.float32)
    )
    np.testing.assert_allclose(
        result.to_numpy().astype(np.float32), expected, rtol=2e-2, atol=5e-2
    )


@pytest.mark.parametrize(
    "c,h",
    [
        (128, 384),  # row 1,179,648 B
        (512, 248),  # row 1,968,128 B
        (128, 496),  # row 1,968,128 B
        (128, 512),  # row 2,097,152 B
        (256, 384),  # row 2,359,296 B
        (256, 496),  # row 3,936,256 B
        (256, 512),  # row 4,194,304 B
        (256, 1024),  # row 16,777,216 B
    ],
)
def test_qaic_vae_group_norm(c: int, h: int) -> None:
    """Checks the FLUX.2 VAE decoder group norms at the 384, 496, 512 and
    1024 images, smallest (batch, group) row first, on every element."""
    dev = Accelerator(0)
    groups = 32
    epsilon = 1e-6
    rng = np.random.default_rng(seed=17)
    x_np = rng.standard_normal((1, c, h, h)).astype(np.float16)
    gamma_np = (1.0 + 0.1 * rng.standard_normal(c)).astype(np.float16)
    beta_np = (0.1 * rng.standard_normal(c)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_vae_group_norm",
        input_types=[
            TensorType(DType.float16, (1, c, h, h), dev_ref),
            TensorType(DType.float16, (c,), dev_ref),
            TensorType(DType.float16, (c,), dev_ref),
        ],
    ) as graph:
        x, gamma, beta = (v.tensor for v in graph.inputs)
        graph.output(
            ops.group_norm(x, gamma, beta, num_groups=groups, epsilon=epsilon)
        )

    model = InferenceSession(devices=[dev]).load(graph)
    bufs = [
        Buffer.from_numpy(a).to(d)
        for a, d in zip(
            (x_np, gamma_np, beta_np), model.input_devices, strict=True
        )
    ]
    (result,) = model.execute(*bufs)

    xg = x_np.astype(np.float32).reshape(1, groups, -1)
    normalized = (xg - xg.mean(-1, keepdims=True)) / np.sqrt(
        xg.var(-1, keepdims=True) + epsilon
    )
    expected = normalized.reshape(1, c, h, h) * gamma_np.astype(
        np.float32
    ).reshape(1, c, 1, 1) + beta_np.astype(np.float32).reshape(1, c, 1, 1)
    np.testing.assert_allclose(
        result.to_numpy().astype(np.float32), expected, rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize(
    "c_in,c_out,h",
    [
        (512, 512, 192),  # the 384x384 image's up block 1 upsampler
        (512, 512, 248),
        (512, 256, 248),
        (256, 256, 496),
        (256, 128, 496),
        (128, 128, 496),
        (128, 3, 496),
    ],
)
def test_qaic_vae_conv3x3(c_in: int, c_out: int, h: int) -> None:
    """Checks the FLUX.2 VAE decoder 3x3 convolutions as
    ``Conv2d(permute=True)`` builds them, at the 384x384 and 496x496
    images, on 2000 random output pixels."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=11)
    x_np = rng.standard_normal((1, c_in, h, h)).astype(np.float16)
    w_np = (
        rng.standard_normal((c_out, c_in, 3, 3)) / np.sqrt(9 * c_in)
    ).astype(np.float16)
    bias_np = rng.standard_normal((c_out,)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_vae_conv3x3",
        input_types=[
            TensorType(DType.float16, (1, c_in, h, h), dev_ref),
            TensorType(DType.float16, (c_out, c_in, 3, 3), dev_ref),
            TensorType(DType.float16, (c_out,), dev_ref),
        ],
    ) as graph:
        x, w, bias = (v.tensor for v in graph.inputs)
        out = ops.conv2d(
            ops.permute(x, [0, 2, 3, 1]),
            w,
            (1, 1),
            (1, 1),
            (1, 1, 1, 1),
            1,
            bias,
            filter_layout=FilterLayout.FCRS,
        )
        graph.output(ops.permute(out, [0, 3, 1, 2]))

    model = InferenceSession(devices=[dev]).load(graph)
    bufs = [
        Buffer.from_numpy(a).to(d)
        for a, d in zip((x_np, w_np, bias_np), model.input_devices, strict=True)
    ]
    (result,) = model.execute(*bufs)
    got = result.to_numpy().astype(np.float32)

    xp = np.pad(x_np.astype(np.float32)[0], ((0, 0), (1, 1), (1, 1)))
    w32 = w_np.astype(np.float32)
    ys = rng.integers(0, h, 2000)
    xs = rng.integers(0, h, 2000)
    for y, xx in zip(ys, xs, strict=True):
        patch = xp[:, y : y + 3, xx : xx + 3]
        expected = np.einsum("oikl,ikl->o", w32, patch) + bias_np.astype(
            np.float32
        )
        np.testing.assert_allclose(
            got[0, :, y, xx], expected, rtol=2e-2, atol=5e-2
        )
