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
"""Dragonfly graph coverage for `sampler.fused_token_sampling_with_dist`.

The kernel tests call the kernel directly. This test runs the registered op,
so it covers what they cannot: the workspace, and which operand reaches which
kernel argument. Each row sets one filter, so a row fails if two operands
trade places.
"""

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType
from max.nn._graph_ops import topk_fused_sampling_with_dist

_ROWS = 4
_VOCAB = 1031
_ATOL = 1e-3


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits.astype(np.float64) / temperature
    probs = np.exp(scaled - scaled.max())
    return probs / probs.sum()


def test_fused_token_sampling_with_dist_op() -> None:
    """Samples one row each with top-k 1, top-k 5, no filter and top-p."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    types = [
        TensorType(DType.float32, (_ROWS, _VOCAB), device=dev_ref),
        TensorType(DType.int64, (_ROWS,), device=dev_ref),
        TensorType(DType.float32, (_ROWS,), device=dev_ref),
        TensorType(DType.float32, (_ROWS,), device=dev_ref),
        TensorType(DType.uint64, (_ROWS,), device=dev_ref),
    ]
    with Graph("qaic_fused_token_sampling_with_dist", input_types=types) as g:
        logits_in, top_k_in, temperature_in, top_p_in, seed_in = (
            v.tensor for v in g.inputs
        )
        g.output(
            *topk_fused_sampling_with_dist(
                logits_in,
                top_k=top_k_in,
                temperature=temperature_in,
                top_p=top_p_in,
                seed=seed_in,
            )
        )
    model = InferenceSession(devices=[dev]).load(g)

    rng = np.random.default_rng(977)
    logits = (rng.standard_normal((_ROWS, _VOCAB)) * 2).astype(np.float32)
    top_k = np.array([1, 5, -1, -1], dtype=np.int64)
    temperature = np.array([1.0, 0.5, 2.0, 1.0], dtype=np.float32)
    top_p = np.array([1.0, 1.0, 1.0, 0.5], dtype=np.float32)
    seed = np.array([11, 22, 33, 44], dtype=np.uint64)

    arrays = (logits, top_k, temperature, top_p, seed)
    tokens_buffer, dist_buffer = model.execute(
        *(
            Buffer.from_numpy(array).to(device)
            for array, device in zip(arrays, model.input_devices, strict=True)
        )
    )
    assert isinstance(tokens_buffer, Buffer)
    assert isinstance(dist_buffer, Buffer)
    tokens = tokens_buffer.to_numpy()
    dist = dist_buffer.to_numpy()

    assert tokens.shape == (_ROWS,)
    assert dist.shape == (_ROWS, _VOCAB)
    np.testing.assert_allclose(dist.sum(axis=1), 1.0, atol=_ATOL)
    for row in range(_ROWS):
        assert 0 <= tokens[row] < _VOCAB
        assert dist[row, tokens[row]] > 0

    assert tokens[0] == logits[0].argmax()
    assert dist[0, tokens[0]] == 1.0

    top5 = np.argsort(logits[1])[-5:]
    expected = np.zeros(_VOCAB)
    expected[top5] = _softmax(logits[1, top5], 0.5)
    np.testing.assert_allclose(dist[1], expected, atol=_ATOL)

    np.testing.assert_allclose(dist[2], _softmax(logits[2], 2.0), atol=_ATOL)

    # Top-p keeps the most likely tokens that hold at most `top_p` of the
    # mass, so the kept set is a prefix of the tokens in probability order.
    probs = _softmax(logits[3], 1.0)
    kept = np.flatnonzero(dist[3])
    assert 0 < len(kept) < _VOCAB
    assert set(kept) == set(np.argsort(probs)[-len(kept) :])
    assert probs[kept].sum() <= 0.5 + _ATOL
    expected = np.zeros(_VOCAB)
    expected[kept] = probs[kept] / probs[kept].sum()
    np.testing.assert_allclose(dist[3], expected, atol=_ATOL)
