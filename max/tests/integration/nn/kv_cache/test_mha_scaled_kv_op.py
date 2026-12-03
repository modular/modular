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
"""The ops that the MHA RoPE store and attention emit over a scaled cache.

The graphs are only built, never run. A cache with int8 values and per-block
scales takes the ``.scaled`` ops, with the queries in the activation dtype.
The built-in kernels register no ``.scaled`` op, so the build stops when the
graph verifies the op, and the error names it. The operand checks stop the
build at the op instead.
"""

from __future__ import annotations

import re

import pytest
from max import tree
from max.dtype import DType
from max.graph import (
    BufferValue,
    DeviceRef,
    Graph,
    KernelRegistrationError,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops import flash_attention_ragged, rope_split_store_ragged
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import (
    KVCacheQuantizationConfig,
    MHAKVCacheParams,
    PagedCacheValues,
)

NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 256


def _params(scaled: bool) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.int8 if scaled else DType.float16,
        n_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        num_layers=1,
        devices=[DeviceRef.GPU()],
        page_size=128,
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float16, quantization_granularity=128
        )
        if scaled
        else None,
    )


def _build(
    scaled: bool,
    *,
    rope: bool = True,
    qk_norm: bool = True,
    sink: bool = False,
    caches: list[PagedCacheValues] | None = None,
) -> Graph:
    """Builds a RoPE store and an attention over one cache, in fp16."""
    params = _params(scaled)
    gpu, cpu = DeviceRef.GPU(), DeviceRef.CPU()
    cache_inputs = tree.leaves(params.get_symbolic_inputs())
    q_dim = NUM_HEADS * HEAD_DIM
    kv_dim = NUM_KV_HEADS * HEAD_DIM
    input_types = [
        *cache_inputs,
        TensorType(DType.float16, ["total", q_dim + 2 * kv_dim], gpu),
        TensorType(DType.uint32, ["offsets"], gpu),
        TensorType(DType.float32, ["max_len", HEAD_DIM], gpu),
        TensorType(DType.float16, [HEAD_DIM], gpu),
        TensorType(DType.float16, [HEAD_DIM], gpu),
        TensorType(DType.float16, [NUM_HEADS], gpu),
        TensorType(DType.uint32, [], cpu),
    ]
    with Graph("mha_scaled_kv_op", input_types=input_types) as graph:
        n = len(cache_inputs)
        cache: PagedCacheValues = params.unflatten_kv_inputs(
            iter(graph.inputs[:n])
        )[0]
        if caches is not None:
            caches.append(cache)
        qkv, offsets, freqs, q_gamma, k_gamma, sinks, layer_idx = (
            value.tensor for value in graph.inputs[n:]
        )
        q: TensorValue = qkv[:, :q_dim]
        if rope:
            q = rope_split_store_ragged(
                params,
                qkv,
                offsets,
                freqs,
                cache,
                layer_idx,
                n_heads=NUM_HEADS,
                interleaved=False,
                q_norm_weight=q_gamma if qk_norm else None,
                k_norm_weight=k_gamma if qk_norm else None,
                rms_norm_eps=1e-6 if qk_norm else None,
            )
        out = flash_attention_ragged(
            params,
            q.reshape([-1, NUM_HEADS, HEAD_DIM]),
            offsets,
            cache,
            layer_idx,
            MHAMaskVariant.CAUSAL_MASK,
            scale=HEAD_DIM**-0.5,
            sink_weights=sinks if sink else None,
        )
        graph.output(out)
    return graph


def test_a_scaled_cache_stores_through_the_scaled_op() -> None:
    with pytest.raises(
        KernelRegistrationError,
        match=re.escape(
            "'kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled'"
        ),
    ):
        _build(scaled=True)


def test_a_scaled_cache_attends_through_the_scaled_op() -> None:
    # The fp16 queries reach the op although the cache stores int8.
    with pytest.raises(
        KernelRegistrationError,
        match=re.escape("'attention.mha.ragged.paged.scaled'"),
    ):
        _build(scaled=True, rope=False)


class _Emitted(Exception):
    def __init__(self, name: str, values: list[object], out_type: object):
        self.name, self.values, self.out_type = name, values, out_type


def _stop_at_emit(
    name: str, *, values: list[object], out_types: list[object], **_: object
) -> object:
    raise _Emitted(name, list(values), out_types[0])


def _scales(cache: PagedCacheValues) -> list[BufferValue | TensorValue | None]:
    return [
        cache.kv_scales,
        cache.scales_page_stride,
        cache.scales_lookup_table,
    ]


def test_the_scaled_store_reads_the_scales_and_keeps_q_fp16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ops, "inplace_custom", _stop_at_emit)
    caches: list[PagedCacheValues] = []
    with pytest.raises(_Emitted) as emitted:
        _build(scaled=True, caches=caches)
    # The scales trail the cache operands, just before the layer index.
    assert all(
        a is b
        for a, b in zip(
            emitted.value.values[-4:-1], _scales(caches[0]), strict=True
        )
    )
    assert isinstance(emitted.value.out_type, TensorType)
    assert emitted.value.out_type.dtype == DType.float16


def test_the_scaled_attention_reads_the_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ops, "inplace_custom", _stop_at_emit)
    caches: list[PagedCacheValues] = []
    with pytest.raises(_Emitted) as emitted:
        _build(scaled=True, rope=False, caches=caches)
    # The scales follow the queries, row offsets, and six cache operands.
    assert all(
        a is b
        for a, b in zip(
            emitted.value.values[8:11], _scales(caches[0]), strict=True
        )
    )
    assert isinstance(emitted.value.out_type, TensorType)
    assert emitted.value.out_type.dtype == DType.float16


def test_an_unscaled_cache_keeps_the_built_in_ops() -> None:
    _build(scaled=False)


def test_a_scaled_cache_needs_the_qk_norm_store() -> None:
    with pytest.raises(ValueError, match="fused qk-norm"):
        _build(scaled=True, qk_norm=False)


def test_a_scaled_cache_takes_no_sink_weights() -> None:
    with pytest.raises(ValueError, match="no sink_weights"):
        _build(scaled=True, rope=False, sink=True)
