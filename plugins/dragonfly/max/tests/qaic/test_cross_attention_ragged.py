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
"""Dragonfly graph coverage for `attention.cross.ragged.paged`.

The graphs build the op through `cross_attention_ragged`, as the Gemma 4
assistant does, so the graph compiler picks the kernel by its stock name. The
reference is the stock GPU kernel's result, which the same graph built for the
CPU computes. The CPU kernel places a lone query after the cached keys, where
the GPU kernel places it at the last key, so for a draft step the reference
gets inputs that place it there too. Only the Dragonfly registration rejects an
output dtype other than float16, so that case also shows which kernel ran.
"""

import math
from collections.abc import Callable

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops import cross_attention_ragged
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import (
    MHAKVCacheParams,
    PagedCacheValues,
    packed_page_stride,
)

PAGE_SIZE = 128
NUM_LAYERS = 2
# Attends over the second layer, so a wrong layer offset shows.
LAYER = 1
N_HEADS = 8
# The assistant's sliding layers at TP=4: 4 KV heads of 256 and a
# 1024-token window. Its global layers: 1 KV head of 512, causal.
SLIDING = (4, 256, 1024)
GLOBAL = (1, 512, -1)
# A window narrow enough that one key in or out of it moves the output. The
# stock CPU kernel, the reference, doesn't compile its mask at 16 tokens.
NARROW = (4, 256, 128)
GEOMETRIES = {"sliding": SLIDING, "global": GLOBAL, "narrow": NARROW}
# One fp16 rounding over values in [-0.5, 0.5).
ATOL = 4e-3


def _build(
    device: Device,
    name: str,
    geometry: tuple[int, int, int],
    *,
    mask: MHAMaskVariant | None = None,
    output_dtype: DType | None = None,
    q_transform: Callable[[TensorValue], TensorValue] | None = None,
    q_heads: int = N_HEADS,
) -> Model:
    """Compiles one cross-attention graph with symbolic batch and lengths.

    `q_transform` maps the query input to the operand the op gets, for the
    cases that hand it a view or no rows.
    """
    n_kv_heads, head_dim, window = geometry
    if mask is None:
        mask = (
            MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
            if window > 0
            else MHAMaskVariant.CAUSAL_MASK
        )
    dev = DeviceRef.from_device(device)
    cpu = DeviceRef.CPU()
    kv_params = MHAKVCacheParams(
        dtype=DType.float16,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        num_layers=NUM_LAYERS,
        devices=[dev],
        page_size=PAGE_SIZE,
    )
    types = [
        TensorType(DType.float16, ["q_rows", q_heads, head_dim], device=dev),
        TensorType(DType.uint32, ["q_batch_plus_1"], device=dev),
        TensorType(DType.uint32, ["kv_batch_plus_1"], device=dev),
        BufferType(
            DType.float16,
            ["blocks", 2, NUM_LAYERS, PAGE_SIZE, n_kv_heads, head_dim],
            device=dev,
        ),
        TensorType(DType.uint32, ["kv_batch"], device=dev),
        TensorType(DType.uint32, ["kv_batch", "pages"], device=dev),
        TensorType(DType.uint32, [1], device=cpu),
        TensorType(DType.uint32, [1], device=cpu),
        TensorType(DType.uint32, [1], device=cpu),
    ]
    with Graph(name, input_types=types) as graph:
        (
            q,
            q_offsets,
            kv_offsets,
            kv_blocks,
            cache_lengths,
            lookup_table,
            max_prompt_length,
            max_cache_length,
            q_max_seq_len,
        ) = graph.inputs
        assert isinstance(kv_blocks, BufferValue)
        q = q.tensor
        if q_transform is not None:
            q = q_transform(q)
        kv_collection = PagedCacheValues(
            kv_blocks=kv_blocks,
            page_stride=packed_page_stride(kv_blocks),
            cache_lengths=cache_lengths.tensor,
            lookup_table=lookup_table.tensor,
            max_prompt_length=max_prompt_length.tensor,
            max_cache_length=max_cache_length.tensor,
        )
        graph.output(
            cross_attention_ragged(
                kv_params,
                input=q,
                input_row_offsets=q_offsets.tensor,
                kv_collection=kv_collection,
                layer_idx=ops.constant(LAYER, DType.uint32, device=cpu),
                mask_variant=mask,
                kv_input_row_offsets=kv_offsets.tensor,
                q_max_seq_len=q_max_seq_len.tensor,
                scale=1.0 / math.sqrt(head_dim),
                local_window_size=window,
                output_dtype=output_dtype,
            )
        )
    return InferenceSession(devices=[device]).load(graph)


def _inputs(
    geometry: tuple[int, int, int],
    q_lens: list[int],
    kv_lens: list[int],
    cache_lens: list[int],
    seed: int,
    q_heads: int = N_HEADS,
) -> list[np.ndarray]:
    """Returns the graph's inputs, with each sequence's pages in reverse
    block order so a wrong lookup reads other keys."""
    n_kv_heads, head_dim, _ = geometry
    rng = np.random.default_rng(seed)
    pages = max(
        [1]
        + [
            math.ceil((c + k) / PAGE_SIZE)
            for c, k in zip(cache_lens, kv_lens, strict=True)
        ]
    )
    blocks = len(kv_lens) * pages
    q = rng.uniform(-0.5, 0.5, (sum(q_lens), q_heads, head_dim))
    kv_blocks = rng.uniform(
        -0.5,
        0.5,
        (blocks, 2, NUM_LAYERS, PAGE_SIZE, n_kv_heads, head_dim),
    )
    lookup = np.arange(blocks - 1, -1, -1, dtype=np.uint32)
    return [
        q.astype(np.float16),
        np.concatenate([[0], np.cumsum(q_lens)]).astype(np.uint32),
        np.concatenate([[0], np.cumsum(kv_lens)]).astype(np.uint32),
        kv_blocks.astype(np.float16),
        np.array(cache_lens, dtype=np.uint32),
        lookup.reshape(len(kv_lens), pages),
        np.array([max(q_lens, default=0)], dtype=np.uint32),
        np.array([max(cache_lens)], dtype=np.uint32),
        np.array([max(q_lens, default=1)], dtype=np.uint32),
    ]


def _reference_inputs(inputs: list[np.ndarray]) -> list[np.ndarray]:
    """Returns inputs on which the stock CPU kernel computes the stock GPU
    kernel's result for `inputs`.

    With one query per sequence and a non-empty cache, the GPU kernel places
    each query at its sequence's last key. Moving every key but the last into
    the cache moves the CPU kernel's query there, over the same keys.
    """
    if inputs[8][0] != 1 or inputs[7][0] == 0:
        return inputs
    kv_lens = np.diff(inputs[2])
    assert (kv_lens > 0).all()
    cache_lengths = (inputs[4] + kv_lens - 1).astype(np.uint32)
    reference = list(inputs)
    reference[2] = np.arange(len(kv_lens) + 1, dtype=np.uint32)
    reference[4] = cache_lengths
    reference[7] = np.array([cache_lengths.max()], dtype=np.uint32)
    return reference


def _execute(model: Model, inputs: list[np.ndarray]) -> np.ndarray:
    (result,) = model.execute(
        *(
            Buffer.from_numpy(array).to(device)
            for array, device in zip(inputs, model.input_devices, strict=True)
        )
    )
    assert isinstance(result, Buffer)
    return result.to_numpy()


@pytest.fixture(scope="module")
def accelerator() -> Accelerator:
    return Accelerator(0)


@pytest.fixture(scope="module")
def models(accelerator: Accelerator) -> dict[str, Model]:
    """Compiles every graph up front, so a recording run sees them all."""
    cpu = CPU()
    return {
        "sliding": _build(accelerator, "qaic_cross_attn_sliding", SLIDING),
        "global": _build(accelerator, "qaic_cross_attn_global", GLOBAL),
        "sliding_cpu": _build(cpu, "cpu_cross_attn_sliding", SLIDING),
        "global_cpu": _build(cpu, "cpu_cross_attn_global", GLOBAL),
        "narrow": _build(accelerator, "qaic_cross_attn_narrow", NARROW),
        "narrow_cpu": _build(cpu, "cpu_cross_attn_narrow", NARROW),
        "no_rows": _build(
            accelerator,
            "qaic_cross_attn_no_rows",
            GLOBAL,
            q_transform=lambda q: q[:0],
        ),
        "head_view": _build(
            accelerator,
            "qaic_cross_attn_head_view",
            GLOBAL,
            q_transform=lambda q: q[:, 2 : 2 + N_HEADS, :],
            q_heads=N_HEADS + 4,
        ),
        "bf16_output": _build(
            accelerator,
            "qaic_cross_attn_bf16_output",
            GLOBAL,
            output_dtype=DType.bfloat16,
        ),
        "null_mask": _build(
            accelerator,
            "qaic_cross_attn_null_mask",
            GLOBAL,
            mask=MHAMaskVariant.NULL_MASK,
        ),
    }


@pytest.mark.parametrize(
    "geometry_name, q_lens, kv_lens, cache_lens",
    [
        # Prefill: the query window is the KV window.
        ("sliding", [4, 1, 7], [4, 1, 7], [2100, 0, 1030]),
        ("global", [4, 7], [4, 7], [300, 0]),
        # Draft steps: one query per sequence over the merged window.
        ("sliding", [1, 1, 1], [4, 2, 8], [2100, 37, 1500]),
        ("global", [1, 1], [4, 3], [2, 700]),
        # A draft step over an empty cache, where each query sees one key.
        ("global", [1, 1], [4, 3], [0, 0]),
        # The window's edge inside the cache.
        ("narrow", [20, 5], [20, 5], [200, 0]),
        ("narrow", [1, 1], [8, 3], [300, 3]),
        # An empty sequence between two others.
        ("sliding", [3, 0, 2], [3, 0, 2], [50, 9, 1030]),
    ],
)
def test_cross_attention_matches_stock_kernel(
    models: dict[str, Model],
    geometry_name: str,
    q_lens: list[int],
    kv_lens: list[int],
    cache_lens: list[int],
) -> None:
    """Matches the stock GPU kernel's result on the same inputs."""
    geometry = GEOMETRIES[geometry_name]
    inputs = _inputs(geometry, q_lens, kv_lens, cache_lens, seed=sum(q_lens))
    expected = _execute(
        models[f"{geometry_name}_cpu"], _reference_inputs(inputs)
    )
    actual = _execute(models[geometry_name], inputs)
    assert actual.dtype == np.float16
    assert not np.isnan(actual).any()
    np.testing.assert_allclose(
        actual.astype(np.float32),
        expected.astype(np.float32),
        rtol=0,
        atol=ATOL,
    )


def test_cross_attention_skipped_draft_step(models: dict[str, Model]) -> None:
    """Returns no rows for a step with no queries, as a skipped draft step
    hands the op, while the cache still describes the whole batch."""
    inputs = _inputs(GLOBAL, [1], [4, 6], [10, 20], seed=5)
    inputs[1] = np.array([0], dtype=np.uint32)
    actual = _execute(models["no_rows"], inputs)
    assert actual.shape == (0, N_HEADS, GLOBAL[1])


def test_cross_attention_head_view(models: dict[str, Model]) -> None:
    """Attends with heads sliced out of a wider query tensor.

    The bodies read the queries through a bare pointer and the op rejects a
    strided view, so this passes only while the graph compiler hands the op a
    packed copy of the slice.
    """
    q_lens, kv_lens, cache_lens = [2, 3], [2, 3], [40, 0]
    wide = _inputs(
        GLOBAL, q_lens, kv_lens, cache_lens, seed=17, q_heads=N_HEADS + 4
    )
    packed = list(wide)
    packed[0] = np.ascontiguousarray(wide[0][:, 2 : 2 + N_HEADS, :])
    expected = _execute(models["global_cpu"], packed)
    actual = _execute(models["head_view"], wide)
    np.testing.assert_allclose(
        actual.astype(np.float32),
        expected.astype(np.float32),
        rtol=0,
        atol=ATOL,
    )


def test_cross_attention_rejects_bf16_output(
    models: dict[str, Model],
) -> None:
    """Rejects a bfloat16 output, which the stock kernel would produce: only
    the Dragonfly registration raises this."""
    inputs = _inputs(GLOBAL, [1], [2], [5], seed=7)
    with pytest.raises(Exception, match="must be float16"):
        _execute(models["bf16_output"], inputs)


def test_cross_attention_rejects_null_mask(models: dict[str, Model]) -> None:
    """Rejects a mask the Dragonfly bodies can't apply, rather than computing a
    causal one."""
    inputs = _inputs(GLOBAL, [1], [2], [5], seed=9)
    with pytest.raises(Exception, match="causal and sliding_window_causal"):
        _execute(models["null_mask"], inputs)
