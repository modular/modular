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
"""Surface tests for the decoder's fused MoE cond.

The decoder layer stages ``kimi_k3.fused_decode_moe`` and the production chain
as the two branches of one cond. A branch that is missing, an op operand out of
order, or an output whose shape, dtype or placement differs between branches is
silent until a decode step runs on 8 GPUs. This target stages two decoder
layers on virtual gfx950 devices and reads the IR; it never compiles or
executes anything.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from max import functional as F
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Module
from max.nn.legacy.quant_config import QuantConfig
from max.pipelines.architectures.kimi_k3_modulev3.layers.decoder_layer import (
    KimiK3DecoderLayer,
    tensor_parallel_decoder_layer,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.fused_decode_moe import (
    FUSED_MOE_STACK,
    fused_moe_heap_table,
    fused_moe_heaps,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.kda_attention import (
    KimiK3KDAAttention,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.moe_latent import (
    KimiK3LatentMoE,
)
from max.tensor import Tensor, default_device
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    NamedMapping,
    Partial,
    TensorLayout,
)

_NUM_DEVICES = 8
# Kimi K3.1's MoE shape, the one the kernels are compiled for.
_SUPPORTED: dict[str, Any] = dict(
    hidden_size=7168,
    latent_size=3584,
    moe_intermediate_size=3072,
    shared_intermediate_size=6144,
    num_experts=896,
    num_experts_per_token=16,
    beta=4.0,
    linear_beta=25.0,
    rms_norm_eps=1e-5,
    routed_scaling_factor=1.0,
    num_expert_group=1,
    topk_group=1,
    moe_renormalize=True,
    dtype=DType.bfloat16,
    quant_config=QuantConfig.mxfp4(mlp_quantized_layers=[0]),
    amd_w4a8=True,
    amd_mega_ffn=True,
)
_ROWS = 8
_HIDDEN = 7168
_NUM_LAYERS = 2
_NUM_WEIGHTS = 11
# heap, table, o_proj partial, 8 candidates, prefix, weights, rank, count, delta
_NUM_OPERANDS = 2 + 1 + FUSED_MOE_STACK + 1 + _NUM_WEIGHTS + 3


class _MoEStack(Module[[Tensor, Tensor, Tensor | None], tuple[Tensor, Tensor]]):
    """Chains ``_NUM_LAYERS`` decoder layers through the fused MoE block."""

    def __init__(self, mesh: DeviceMesh) -> None:
        super().__init__()
        self.mesh = mesh
        self.layers = [
            tensor_parallel_decoder_layer(
                KimiK3DecoderLayer(
                    layer_idx=i,
                    attn_res_block_size=4,
                    is_kda=False,
                    is_dense=False,
                    hidden_size=_HIDDEN,
                    # The fused MoE block never reads the attention.
                    attention=KimiK3KDAAttention(
                        hidden_size=_HIDDEN,
                        num_heads=8,
                        head_dim=128,
                        conv_kernel_size=4,
                        gate_lower_bound=-5.0,
                    ),
                    ffn=KimiK3LatentMoE(**_SUPPORTED),
                    rms_norm_eps=1e-5,
                ),
                mesh,
            )
            for i in range(_NUM_LAYERS)
        ]

    def forward(
        self,
        attn_partial: Tensor,
        stack0: Tensor,
        prefix: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        heaps = fused_moe_heap_table(
            fused_moe_heaps(
                [DeviceRef.from_device(d) for d in self.mesh.devices]
            ),
            self.mesh,
        )
        ffn_out = attn_partial
        for layer in self.layers:
            ffn_out, prefix = layer._fused_moe_or_chain(
                prefix, attn_partial, [stack0], heaps
            )
        assert prefix is not None
        return ffn_out, prefix


@contextmanager
def _virtual_gfx950() -> Iterator[None]:
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(_NUM_DEVICES)
    try:
        yield
    finally:
        set_virtual_device_count(0)


def _stage(with_prefix: bool) -> str:
    """The IR of two chained fused MoE blocks, with or without a prefix."""
    with _virtual_gfx950():
        mesh = DeviceMesh(
            devices=tuple(Accelerator(i) for i in range(_NUM_DEVICES)),
            mesh_shape=(_NUM_DEVICES,),
            axis_names=("tp",),
        )
        with F.lazy(), default_device(mesh):
            model = _MoEStack(mesh)
            replicated = NamedMapping(mesh, (None, None))
            layouts = [
                TensorLayout(
                    DType.bfloat16,
                    [_ROWS, _HIDDEN],
                    DeviceMapping(mesh, (Partial(),)),
                ),
                TensorLayout(DType.bfloat16, [_ROWS, _HIDDEN], replicated),
            ]
            if with_prefix:
                layouts.append(
                    TensorLayout(DType.bfloat16, [_ROWS, _HIDDEN], replicated)
                )
            return str(model.trace(*layouts))


@pytest.fixture(
    scope="module", params=[True, False], ids=["prefix", "no_prefix"]
)
def staged(request: pytest.FixtureRequest) -> tuple[bool, str]:
    """``(with_prefix, ir)`` of the staged two-layer stack."""
    return request.param, _stage(request.param)


def _bodies(ir: str) -> dict[str, str]:
    """Maps each ``mo.graph`` name in ``ir`` to its text."""
    starts = [
        (m.group(1), m.start()) for m in re.finditer(r"mo\.graph @(\w+)", ir)
    ]
    ends = [pos for _, pos in starts[1:]] + [len(ir)]
    return {
        name: ir[start:end]
        for (name, start), end in zip(starts, ends, strict=True)
    }


def _calls(ir: str, body: str) -> list[list[str]]:
    """The operand names of each ``mo.call`` of ``body``."""
    return [
        m.group(1).split(", ")
        for m in re.finditer(rf"mo\.call @{body}\(([^)]*)\)", ir)
    ]


def _branches(body: str) -> tuple[str, str]:
    """The ``(fused, chain)`` regions of the body's one ``mo.if``."""
    assert body.count("mo.if(") == 1
    start = body.index("mo.if(")
    split = body.index("} else {", start)
    return body[start:split], body[split:]


def _fused_ops(branch: str) -> list[tuple[list[str], list[str], list[str]]]:
    """``(operands, operand types, result types)`` of each fused MoE op."""
    ops = []
    for m in re.finditer(
        r'"kimi_k3\.fused_decode_moe", device = #M\.device_ref<"gpu", \d+>\]'
        r"\(([^)]*)\) : \(([^)]*)\) -> \(([^)]*)\)",
        branch,
    ):
        types = [
            re.findall(r"!mo\.\w+(?:<[^>]*>)?", group)
            for group in m.groups()[1:]
        ]
        ops.append((m.group(1).split(", "), types[0], types[1]))
    return ops


def _yield_operands(region: str) -> list[str]:
    match = re.search(r"mo\.yield ([^:\n]*)", region)
    assert match is not None
    return match.group(1).split(", ")


def _fused_body_names(ir: str) -> list[str]:
    return [name for name in _bodies(ir) if name.startswith("fused_moe_block")]


def test_both_cond_branches_are_staged(staged: tuple[bool, str]) -> None:
    """Every fused MoE body holds the op in one branch and the chain in the other."""
    _, ir = staged
    bodies = _bodies(ir)
    for name in _fused_body_names(ir):
        fused, chain = _branches(bodies[name])
        assert fused.count("kimi_k3.fused_decode_moe") == _NUM_DEVICES
        assert "moe.finalize" not in fused
        assert "mo.distributed.allreduce.sum" not in fused
        assert chain.count("moe.finalize") == _NUM_DEVICES
        assert "mo.distributed.allreduce.sum" in chain
        assert "kimi_k3.fused_decode_moe" not in chain


def test_fused_op_operands_follow_the_kernel_signature(
    staged: tuple[bool, str],
) -> None:
    """One op per rank; operand count, order, types and results as the kernel reads."""
    with_prefix, ir = staged
    bodies = _bodies(ir)
    first = _fused_body_names(ir)[0]
    ops = _fused_ops(_branches(bodies[first])[0])
    assert len(ops) == _NUM_DEVICES
    activation = f"!mo.tensor<[{_ROWS}, {_HIDDEN}], bf16, gpu:{{}}>"
    for rank, (operands, types, results) in enumerate(ops):
        assert len(operands) == _NUM_OPERANDS + 1  # the trailing chain
        assert len(types) == _NUM_OPERANDS + 1  # the trailing chain
        assert types[-1] == "!mo.chain"
        gpu = f"gpu:{rank}"
        assert types[0].startswith("!mo.buffer<") and gpu in types[0]
        assert types[1] == f"!mo.tensor<[16], ui32, {gpu}>"
        # o_proj partial, 8 candidates, prefix.
        act = activation.format(rank)
        assert types[2 : 2 + 1 + FUSED_MOE_STACK + 1] == [act] * 10
        weights = types[2 + 1 + FUSED_MOE_STACK + 1 : -4]
        assert len(weights) == _NUM_WEIGHTS
        # proj, norm, out_norm, entry, bias, gate_up(+scale), down(+scale),
        # gamma, exit.
        dims = [re.search(r"<\[([^\]]*)\]", t) for t in weights]
        shapes = [m.group(1) if m else "" for m in dims]
        assert shapes[:3] == ["7168"] * 3
        assert shapes[3] == "2096, 7168"
        assert shapes[4] == "896"
        assert shapes[5].startswith("896, 768") and shapes[6].startswith(
            "896, 768"
        )
        assert shapes[7].startswith("896, 3584") and shapes[8].startswith(
            "896, 3584"
        )
        assert shapes[9] == "3584"
        assert shapes[10] == "896, 9728"
        assert "f32" in weights[4] and "bf16" in weights[9]
        # rank, stack depth and delta flag: host scalars.
        assert types[-4:-1] == ["!mo.tensor<[], ui32>"] * 3
        assert results == [act, act, "!mo.chain"]
        # Candidates past the stack depth repeat o_proj; an absent prefix
        # does too.
        oproj = operands[2]
        assert operands[3] != oproj
        assert operands[4 : 2 + 1 + FUSED_MOE_STACK] == [oproj] * 7
        assert (operands[11] == oproj) == (not with_prefix)


def test_branches_yield_one_placement(staged: tuple[bool, str]) -> None:
    """Both branches yield the same values, replicated bf16 on every device."""
    _, ir = staged
    bodies = _bodies(ir)
    for name in _fused_body_names(ir):
        body = bodies[name]
        fused, chain = _branches(body)
        header = body[body.index("mo.if(") :].split("{", 1)[0]
        results = re.findall(r"!mo\.\w+(?:<[^>]*>)?", header.split("->", 1)[1])
        expected = [
            f"!mo.tensor<[{_ROWS}, {_HIDDEN}], bf16, gpu:{d}>"
            for _ in range(2)
            for d in range(_NUM_DEVICES)
        ]
        assert results[: 2 * _NUM_DEVICES] == expected
        yields = [_yield_operands(region) for region in (fused, chain)]
        assert len(yields[0]) == len(yields[1]) == len(results)


def test_layers_share_the_body_per_prefix_form(
    staged: tuple[bool, str],
) -> None:
    """Both layers call one body per prefix form, each with its own weights."""
    with_prefix, ir = staged
    names = _fused_body_names(ir)
    if with_prefix:
        assert names == ["fused_moe_block"]
        calls = _calls(ir, "fused_moe_block")
        assert len(calls) == _NUM_LAYERS
        first, second = calls
        assert len(first) == len(second)
        # What the layers share: o_proj partial, stack, heaps, table and
        # signal buffers, one operand per device each. Every layer weight is
        # a different operand.
        shared = [a for a, b in zip(first, second, strict=True) if a == b]
        assert len(shared) <= 5 * _NUM_DEVICES, shared
    else:
        # Layer 0 has no prefix and layer 1 has one: two forms, two bodies.
        assert names == ["fused_moe_block", "fused_moe_block_1"]
        assert [len(_calls(ir, n)) for n in names] == [1, 1]
