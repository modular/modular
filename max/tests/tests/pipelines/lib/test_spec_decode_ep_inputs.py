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
"""Where a spec-decode signature declares expert parallelism's inputs."""

from __future__ import annotations

from collections import OrderedDict

import pytest
from max import tree
from max.dtype import DType
from max.graph import (
    BufferType,
    DeviceRef,
    DimLike,
    Graph,
    StaticDim,
    SymbolicDim,
    TensorType,
)
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.speculative.ragged_token_merger import RaggedTokenMerger
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeGraphSignature,
    SpecDecodeInputTypeSpec,
    build_spec_decode_input_types,
    declared_spec_decode_inputs,
    decode_spec_decode_input_values,
    spec_decode_input_tree,
)
from max.pipelines.speculative.unified_graph_ops import (
    broadcast_per_device,
    gather_accepted_hidden_states,
    merge_tokens_and_host_offsets,
    shift_corrected_tokens,
)

CPU = DeviceRef.CPU()
EP = (
    BufferType(DType.int64, [3], device=CPU),
    TensorType(DType.int32, [5], device=CPU),
)


def _kv_params() -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=[CPU],
        n_kv_heads=8,
    )


def test_ep_inputs_follow_the_tail_of_a_signature_that_isnt_distributed() -> (
    None
):
    # A target with tensor-parallel attention and expert-parallel experts.
    spec = SpecDecodeInputTypeSpec(devices=[CPU], distributed=False)
    kv = _kv_params()
    types = build_spec_decode_input_types(spec, kv_params=kv, ep_input_types=EP)
    without = build_spec_decode_input_types(spec, kv_params=kv)
    assert types == (*without, *EP)
    with Graph("ep_inputs", input_types=types) as graph:
        named = decode_spec_decode_input_values(
            graph.inputs, spec, kv_params=kv, ep_input_types=EP
        )
        decoded = []
        for value in named.ep_inputs:
            t = value.type
            assert isinstance(t, (BufferType, TensorType))
            decoded.append((t.dtype, [int(d) for d in t.shape]))
        graph.output()
    assert decoded == [(DType.int64, [3]), (DType.int32, [5])]


def test_distributed_fused_spec_signature_declares_hisparse_once() -> None:
    devices = [DeviceRef.GPU(i) for i in range(8)]
    spec = SpecDecodeInputTypeSpec(devices=devices, distributed=True)
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=devices,
        n_kv_heads=8,
    )
    sparse = (
        *(TensorType(DType.int32, ["batch", 12], device=d) for d in devices),
        *(TensorType(DType.uint32, ["batch", 113], device=d) for d in devices),
        TensorType(DType.uint8, ["mirror_bytes"], device=CPU),
    )
    base = build_spec_decode_input_types(spec, kv_params=kv, ep_input_types=EP)
    types = build_spec_decode_input_types(
        spec, kv_params=kv, ep_input_types=EP, hisparse_input_types=sparse
    )
    assert len(types) == len(base) + 17
    ep_end = next(
        i + len(EP)
        for i in range(len(base) - len(EP) + 1)
        if base[i : i + len(EP)] == EP
    )
    assert types[ep_end : ep_end + 17] == sparse
    with Graph("hisparse_fused_spec_signature", input_types=types) as graph:
        named = decode_spec_decode_input_values(
            graph.inputs,
            spec,
            kv_params=kv,
            ep_input_types=EP,
            hisparse_input_types=sparse,
        )
        assert len(named.hisparse) == 17
        graph.output()


class _HiSparseSignature(SpecDecodeGraphSignature):
    def __init__(
        self,
        spec: SpecDecodeInputTypeSpec,
        sparse: tuple[TensorType, ...],
    ) -> None:
        self._spec = spec
        self._sparse = sparse

    @property
    def input_spec(self) -> SpecDecodeInputTypeSpec:
        return self._spec

    def ep_input_types(self) -> tuple[BufferType | TensorType, ...]:
        return EP

    def hisparse_input_types(self) -> tuple[TensorType, ...]:
        return self._sparse


def test_fused_spec_signature_names_its_hisparse_inputs() -> None:
    # An artifact's engine binds a fused spec graph's inputs by group, so a
    # HiSparse export must name its tables and host mirror.
    devices = [DeviceRef.GPU(i) for i in range(2)]
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=devices,
        n_kv_heads=8,
    )
    sparse = (
        *(TensorType(DType.int32, ["batch", 12], device=d) for d in devices),
        *(TensorType(DType.uint32, ["batch", 113], device=d) for d in devices),
        TensorType(DType.uint8, ["hisparse_mirror_bytes"], device=CPU),
    )
    signature = _HiSparseSignature(
        SpecDecodeInputTypeSpec(devices=devices, distributed=True), sparse
    )
    named = signature.input_tree(kv, ep=EP)
    assert named is not None
    assert tuple(tree.leaves(named["hisparse"])) == sparse
    assert tuple(tree.leaves(named)) == signature.input_types(kv)


@pytest.mark.parametrize("group", ["tokens", "kv", "spec", "return_n_logits"])
def test_trailing_groups_cannot_replace_canonical_inputs(group: str) -> None:
    spec = SpecDecodeInputTypeSpec(devices=[CPU], distributed=False)
    trailing_type = TensorType(DType.int32, [1], device=CPU)
    declared = declared_spec_decode_inputs(
        spec, kv_params=_kv_params(), trailing_input_types=[trailing_type]
    )
    with pytest.raises(ValueError, match="overwrite canonical groups"):
        spec_decode_input_tree(spec, declared, trailing={group: trailing_type})


def test_named_trailing_inputs_preserve_same_shaped_value_order() -> None:
    spec = SpecDecodeInputTypeSpec(devices=[CPU], distributed=False)
    value_type = TensorType(DType.int32, [1], device=CPU)
    trailing_types = [value_type, value_type]
    kv = _kv_params()
    types = build_spec_decode_input_types(
        spec, kv_params=kv, trailing_input_types=trailing_types
    )
    with Graph("ordered_trailing", input_types=types) as graph:
        declared = decode_spec_decode_input_values(
            graph.inputs,
            spec,
            kv_params=kv,
            trailing_input_types=trailing_types,
        )
        first, second = declared.trailing
        groups = OrderedDict(
            model_context=OrderedDict(z_first=value_type, a_second=value_type)
        )
        named = spec_decode_input_tree(spec, declared, trailing=groups)
        context = named["model_context"]
        assert isinstance(context, OrderedDict)
        assert tuple(context) == ("z_first", "a_second")
        assert context["z_first"] is first
        assert context["a_second"] is second
        graph.output()


def test_a_host_token_domain_declares_tokens_and_sampling_on_the_host() -> None:
    gpu = DeviceRef.GPU(0)
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=[gpu],
        n_kv_heads=8,
    )
    for host, want in ((False, gpu), (True, CPU)):
        spec = SpecDecodeInputTypeSpec(
            devices=[gpu], distributed=False, host_token_domain=host
        )
        declared = declared_spec_decode_inputs(spec, kv_params=kv)
        for field in (declared.tokens, declared.draft_tokens, declared.seed):
            assert field.device == want, (host, field)
        assert declared.input_row_offsets.device == gpu


def test_host_tokens_merge_to_device_offsets_that_broadcast() -> None:
    gpus = [DeviceRef.GPU(i) for i in range(2)]
    spec = SpecDecodeInputTypeSpec(
        devices=gpus, distributed=True, host_token_domain=True
    )
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=gpus,
        n_kv_heads=8,
    )
    types = build_spec_decode_input_types(spec, kv_params=kv)
    with Graph("host_token_merge", input_types=types) as graph:
        named = decode_spec_decode_input_values(
            graph.inputs, spec, kv_params=kv
        )
        assert named.tokens.device == CPU
        _, merged_offsets, _ = merge_tokens_and_host_offsets(
            RaggedTokenMerger(gpus[0]),
            named.tokens,
            named.input_row_offsets,
            named.draft_tokens,
            named.host_input_row_offsets,
        )
        assert merged_offsets.device == gpus[0]
        per_dev = broadcast_per_device(
            merged_offsets, named.signal_buffers, len(gpus)
        )
        assert [v.device for v in per_dev] == gpus
        graph.output()


@pytest.mark.parametrize(
    "dims, want",
    [
        ((5, 3, 2, 3), StaticDim(11)),
        (
            ("total_seq_len", "input_row_offsets_len", "batch_size", "steps"),
            SymbolicDim("merged_seq_len"),
        ),
    ],
)
def test_only_a_symbolic_merge_names_its_length(
    dims: tuple[DimLike, DimLike, DimLike, DimLike], want: DimLike
) -> None:
    tokens, offsets, rows, steps = dims
    types = [
        TensorType(DType.int64, [tokens], device=CPU),
        TensorType(DType.uint32, [offsets], device=CPU),
        TensorType(DType.int64, [rows, steps], device=CPU),
        TensorType(DType.int64, [rows, 1], device=CPU),
    ]
    merger = RaggedTokenMerger(CPU)
    with Graph("pinned_merge", input_types=types) as graph:
        toks, offs, drafts, bonus = (v.tensor for v in graph.inputs)
        merged, _, _ = merge_tokens_and_host_offsets(
            merger, toks, offs, drafts, None
        )
        shifted = shift_corrected_tokens(merger, toks, offs, drafts, bonus)
        assert merged.shape[0] == want
        assert shifted.shape[0] == want
        graph.output()


def test_the_accepted_gather_takes_live_ends_with_host_counts() -> None:
    gpu, cpu = DeviceRef.GPU(0), DeviceRef.CPU()
    types = [
        TensorType(DType.float32, [2, 4], device=gpu),
        TensorType(DType.uint32, [3], device=gpu),
        TensorType(DType.uint32, [3], device=gpu),
        TensorType(DType.int32, [2], device=cpu),
    ]
    with Graph("accepted_gather_host_counts", input_types=types) as graph:
        hidden, offsets, live_ends, counts = (v.tensor for v in graph.inputs)
        gathered = gather_accepted_hidden_states(
            [hidden],
            merged_offsets=offsets,
            merged_offsets_per_dev=[offsets],
            num_accepted=counts,
            num_draft_tokens=StaticDim(3),
            batch_size=StaticDim(2),
            data_parallel_degree=1,
            data_parallel_splits=None,
            signal_buffers=[],
            device=gpu,
            split_prefix="t",
            merged_live_ends=live_ends,
        )
        assert gathered[0].device == gpu
        assert [int(d) for d in gathered[0].shape] == [2, 4]
        graph.output(gathered[0])
