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
"""Graph-level gate for the QAIC `attention.qsa.store_index_key.paged` overlay."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn.kv_cache import PACKED_PAGE_STRIDE

_HEAD_DIM = 64
_PAGE_SIZE = 8
_NUM_LAYERS = 2
_LAYER_IDX = 1
_POISON = -77.0


def _qsa_store_inputs(
    cache_lengths: list[int], step_lens: list[int], seed: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Returns graph operands plus the raw keys they are expected to write."""
    rng = np.random.default_rng(seed)
    batch = len(cache_lengths)
    total_tokens = sum(step_lens)
    x_k = rng.uniform(-1, 1, (total_tokens, 1, _HEAD_DIM)).astype(np.float16)
    row_offsets = np.concatenate([[0], np.cumsum(step_lens)]).astype(np.uint32)

    pages_per_seq = [
        -(-(cache_lengths[b] + step_lens[b]) // _PAGE_SIZE)
        for b in range(batch)
    ]
    max_pages = max(pages_per_seq)
    total_pages = sum(pages_per_seq)
    lut = np.zeros((batch, max_pages), dtype=np.uint32)
    next_page = total_pages
    for b in range(batch):
        for p in range(pages_per_seq[b]):
            next_page -= 1
            lut[b, p] = next_page

    pool = np.full(
        (total_pages, 2, _NUM_LAYERS, _PAGE_SIZE, 1, _HEAD_DIM),
        _POISON,
        dtype=np.float16,
    )
    arrays = [
        x_k,
        pool,
        np.array([PACKED_PAGE_STRIDE], dtype=np.int64),
        np.array(cache_lengths, dtype=np.uint32),
        lut,
        row_offsets,
        np.array([max(step_lens)], dtype=np.uint32),
        np.array([max(cache_lengths) + max(step_lens)], dtype=np.uint32),
    ]
    return arrays, x_k


def _graph(dev_ref: DeviceRef) -> Graph:
    cpu = DeviceRef.CPU()
    input_types = [
        # `x_heads`/`x_head_dim` and `kv_planes` stay independently symbolic
        # (not tied to a literal or to each other's names) so a shape-reject
        # test can feed a mismatched array and reach this op's own runtime check...
        TensorType(
            DType.float16,
            ["total_tokens", "x_heads", "x_head_dim"],
            device=dev_ref,
        ),
        BufferType(
            DType.float16,
            ["total_pages", "kv_planes", _NUM_LAYERS, _PAGE_SIZE, 1, _HEAD_DIM],
            device=dev_ref,
        ),
        TensorType(DType.int64, [1], device=cpu),
        # Independently-named symbolic batch dims -- not shared with each other
        # or with `input_row_offsets` -- so a mismatch test exercises this op's
        # own cross-operand checks rather than a generic same-name symbolic-...
        TensorType(DType.uint32, ["cache_batch"], device=dev_ref),
        TensorType(DType.uint32, ["lut_batch", "max_pages"], device=dev_ref),
        TensorType(DType.uint32, ["batch_p1"], device=dev_ref),
        TensorType(DType.uint32, [1], device=cpu),
        TensorType(DType.uint32, [1], device=cpu),
    ]
    with Graph(
        "qaic_qsa_store_index_key",
        input_types=input_types,
    ) as graph:
        x_k, blocks, stride, clen, lut, roff, max_prompt, max_cache = (
            graph.inputs
        )
        ops.inplace_custom(
            "attention.qsa.store_index_key.paged",
            device=dev_ref,
            values=[
                x_k.tensor,
                blocks.buffer,
                stride.tensor,
                clen.tensor,
                lut.tensor,
                roff.tensor,
                max_prompt.tensor,
                max_cache.tensor,
                ops.constant(_LAYER_IDX, dtype=DType.uint32, device=cpu),
            ],
            parameters={"head_dim": _HEAD_DIM},
        )
        # `inplace_custom` has no graph output of its own; the buffer
        # mutation is what the test reads back. A graph still needs an
        # output op, so echo a cheap scalar.
        graph.output(ops.constant(0, dtype=DType.int32, device=cpu))
    return graph


@functools.cache
def _model() -> Model:
    dev = Accelerator(0)
    session = InferenceSession(devices=[dev])
    return session.load(_graph(DeviceRef.from_device(dev)))


def _execute(arrays: list[np.ndarray]) -> np.ndarray:
    """Runs the graph and returns the mutated pool, read back from device."""
    model = _model()
    bufs = [
        Buffer.from_numpy(arr).to(model.input_devices[i])
        for i, arr in enumerate(arrays)
    ]
    model.execute(*bufs)
    return bufs[1].to_numpy()


def _assert_matches_reference(
    pool: np.ndarray,
    x_k: np.ndarray,
    cache_lengths: list[int],
    step_lens: list[int],
    lut: np.ndarray,
) -> None:
    """Checks every pool row against the write-or-leave-poisoned contract."""
    for b in range(len(cache_lengths)):
        pages_b = -(-(cache_lengths[b] + step_lens[b]) // _PAGE_SIZE)
        for logical_page in range(pages_b):
            physical_page = int(lut[b, logical_page])
            for offset in range(_PAGE_SIZE):
                abs_pos = logical_page * _PAGE_SIZE + offset
                plane1 = pool[physical_page, 1, _LAYER_IDX, offset, 0]
                assert np.all(plane1 == _POISON), (
                    f"plane 1 written at b={b} pos={abs_pos}"
                )
                got0 = pool[physical_page, 0, _LAYER_IDX, offset, 0]
                written = (
                    cache_lengths[b]
                    <= abs_pos
                    < (cache_lengths[b] + step_lens[b])
                )
                if written:
                    local_row = abs_pos - cache_lengths[b]
                    token = sum(step_lens[:b]) + local_row
                    np.testing.assert_array_equal(
                        got0, x_k[token, 0], f"mismatch at b={b} pos={abs_pos}"
                    )
                else:
                    assert np.all(got0 == _POISON), (
                        f"untouched row overwritten at b={b} pos={abs_pos}"
                    )


def test_qaic_qsa_store_index_key_paged() -> None:
    """The overlay writes this step's raw keys into the right cache rows."""
    cache_lengths = [5, 3]
    step_lens = [6, 4]
    arrays, x_k = _qsa_store_inputs(cache_lengths, step_lens, seed=11)
    lut = arrays[4]
    pool = _execute(arrays)
    _assert_matches_reference(pool, x_k, cache_lengths, step_lens, lut)


def test_qaic_qsa_store_index_key_paged_is_sensitive_to_its_own_check() -> None:
    """A perturbed key must move its own written row and no other."""
    cache_lengths = [5, 3]
    step_lens = [6, 4]
    arrays, _x_k = _qsa_store_inputs(cache_lengths, step_lens, seed=11)
    baseline = _execute([a.copy() for a in arrays])

    perturbed = [a.copy() for a in arrays]
    perturbed_token = 2
    perturbed[0][perturbed_token] += 1.0
    perturbed_pool = _execute(perturbed)

    diff = np.argwhere(baseline != perturbed_pool)
    assert diff.size > 0, "perturbing a raw key moved nothing"
    moved_pages = {int(p[0]) for p in diff}
    moved_planes = {int(p[1]) for p in diff}
    assert moved_planes == {0}, "the perturbation touched plane 1"
    lut = arrays[4]
    local_row = perturbed_token - 0  # token 2 belongs to sequence 0
    abs_pos = cache_lengths[0] + local_row
    expected_page = int(lut[0, abs_pos // _PAGE_SIZE])
    assert moved_pages == {expected_page}, (
        f"expected only page {expected_page} to move, got {moved_pages}"
    )


@pytest.mark.parametrize(
    ("operand", "shape", "message"),
    [
        pytest.param(0, (10, 1, 63), "x_k must be", id="x_k_head_dim"),
        pytest.param(0, (10, 2, 64), "x_k must be", id="x_k_extra_head"),
        pytest.param(3, (1,), "cache_lengths batch", id="cache_lengths_short"),
        pytest.param(4, (1, 2), "lookup table batch", id="lut_short"),
        pytest.param(
            1,
            (6, 1, 2, _PAGE_SIZE, 1, _HEAD_DIM),
            "exactly two K/V planes",
            id="kv_one_plane",
        ),
    ],
)
def test_qaic_qsa_store_index_key_paged_rejects_bad_shapes(
    operand: int, shape: tuple[int, ...], message: str
) -> None:
    """Checks that inconsistent operand shapes raise before dispatch."""
    arrays, _ = _qsa_store_inputs([5, 3], [6, 4], seed=11)
    arrays[operand] = np.zeros(shape, dtype=arrays[operand].dtype)
    with pytest.raises(Exception, match=message):
        _execute(arrays)
