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
"""Surface tests for the fused MoE's routing decisions.

``fused_moe_supported`` decides per layer whether
``kimi_k3.fused_decode_moe`` may run, and
``fused_moe_rows_predicate`` decides per step whether the graph's cond takes it.
A wrong answer from either is silent: a layer outside the kernels' compiled
shape computes wrong values, and a wrong row set loses the fast path or
sends the op a row count it rejects at execution. The op's numerics belong to
the Mojo kernel tests and the 8-GPU pytest; this target builds layers and a
predicate graph on virtual gfx950 devices and never compiles or executes
anything.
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
from max.graph import DeviceRef, Graph, TensorType, TensorValue
from max.nn.legacy.quant_config import QuantConfig
from max.pipelines.architectures.kimi_k3_modulev3.layers.fused_decode_moe import (
    FUSED_MOE_ROWS,
    fused_moe_rows_predicate,
    fused_moe_supported,
    fused_moe_wanted,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.moe_latent import (
    KimiK3LatentMoE,
    tensor_parallel_latent_moe,
)
from max.tensor import Tensor, default_device
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import DeviceMesh

_EPS = 1e-5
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
    rms_norm_eps=_EPS,
    routed_scaling_factor=1.0,
    num_expert_group=1,
    topk_group=1,
    moe_renormalize=True,
    dtype=DType.bfloat16,
    quant_config=QuantConfig.mxfp4(mlp_quantized_layers=[0]),
    amd_w4a8=True,
    amd_mega_ffn=True,
)


@contextmanager
def _virtual_gfx950(n_devices: int) -> Iterator[None]:
    """gfx950 virtual devices: layer construction with no GPU attached."""
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(n_devices)
    try:
        yield
    finally:
        set_virtual_device_count(0)


def _supported(
    *,
    mesh_shape: tuple[int, ...] = (8,),
    axis_names: tuple[str, ...] = ("tp",),
    layer_eps: float = _EPS,
    activation_dtype: DType = DType.bfloat16,
    **overrides: Any,
) -> bool:
    """``fused_moe_supported`` for a K3.1 MoE with ``overrides`` applied."""
    n_devices = 1
    for n in mesh_shape:
        n_devices *= n
    with _virtual_gfx950(n_devices):
        mesh = DeviceMesh(
            devices=tuple(Accelerator(i) for i in range(n_devices)),
            mesh_shape=mesh_shape,
            axis_names=axis_names,
        )
        with F.lazy(), default_device(mesh):
            layer = KimiK3LatentMoE(**{**_SUPPORTED, **overrides})
            if "tp" in axis_names:
                layer = tensor_parallel_latent_moe(layer, mesh)
            # The constructor rejects non-bf16 activations on this path, so
            # a model config that reached the gate with another dtype is
            # modelled by the attribute the gate reads.
            layer.dtype = activation_dtype
            return fused_moe_supported(layer, layer_eps)


def _heaps_wanted(
    *,
    mesh_shape: tuple[int, ...] = (8,),
    axis_names: tuple[str, ...] = ("tp",),
    n_supported: int = 1,
    n_unsupported: int = 0,
) -> bool:
    """``fused_moe_wanted`` for a model with the given mix of MoE layers."""
    n_devices = 1
    for n in mesh_shape:
        n_devices *= n
    with _virtual_gfx950(n_devices):
        mesh = DeviceMesh(
            devices=tuple(Accelerator(i) for i in range(n_devices)),
            mesh_shape=mesh_shape,
            axis_names=axis_names,
        )
        with F.lazy(), default_device(mesh):
            ffns = [
                tensor_parallel_latent_moe(KimiK3LatentMoE(**_SUPPORTED), mesh)
                for _ in range(n_supported)
            ] + [
                tensor_parallel_latent_moe(
                    KimiK3LatentMoE(**{**_SUPPORTED, "num_experts": 512}), mesh
                )
                for _ in range(n_unsupported)
            ]
            return fused_moe_wanted(ffns, mesh, _EPS)


@pytest.mark.parametrize(
    ("name", "kwargs", "wanted"),
    [
        ("supported layer", dict(), True),
        ("mixed layers", dict(n_unsupported=2), True),
        (
            "only unsupported layers",
            dict(n_supported=0, n_unsupported=2),
            False,
        ),
        ("no MoE layer", dict(n_supported=0), False),
        (
            "tp axis of 4",
            dict(mesh_shape=(2, 4), axis_names=("ep", "tp")),
            False,
        ),
    ],
)
def test_heaps_minted_only_when_a_layer_uses_them(
    name: str, kwargs: dict[str, Any], wanted: bool
) -> None:
    """The model mints its 8 heaps only for a mesh and layers that use them."""
    assert _heaps_wanted(**kwargs) == wanted, name


def test_supported_config_is_accepted() -> None:
    assert _supported()


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("four devices", dict(mesh_shape=(4,))),
        (
            "8 devices, tp axis of 4",
            dict(mesh_shape=(2, 4), axis_names=("ep", "tp")),
        ),
        (
            "8 devices, no tp axis",
            dict(mesh_shape=(8,), axis_names=("ep",)),
        ),
        ("block eps", dict(rms_norm_eps=1e-6)),
        ("layer eps", dict(layer_eps=1e-6)),
        ("float16 activations", dict(activation_dtype=DType.float16)),
        ("expert count", dict(num_experts=512)),
        ("experts per token", dict(num_experts_per_token=8)),
        ("latent width", dict(latent_size=2560)),
        ("routed width", dict(moe_intermediate_size=2048)),
        ("shared width", dict(shared_intermediate_size=4096)),
        ("hidden width", dict(hidden_size=4096)),
        ("no mega ffn", dict(amd_mega_ffn=False)),
        ("beta", dict(beta=2.0)),
    ],
)
def test_unsupported_variant_is_rejected(
    name: str, kwargs: dict[str, Any]
) -> None:
    assert not _supported(**kwargs), f"fused_moe_supported accepted {name}"


def test_fused_moe_rows_are_servable_counts() -> None:
    """The op serves at most 32 rows and the set has no repeats."""
    assert len(set(FUSED_MOE_ROWS)) == len(FUSED_MOE_ROWS)
    assert all(0 < r <= 32 for r in FUSED_MOE_ROWS)


def test_rows_predicate_tests_each_fused_moe_row() -> None:
    """The predicate compares the row count against exactly ``FUSED_MOE_ROWS``."""
    with Graph(
        "fused_moe_rows_predicate",
        input_types=[TensorType(DType.int64, [], device=DeviceRef.CPU())],
    ) as graph:
        with ensure_context():
            pred = fused_moe_rows_predicate(
                Tensor.from_graph_value(graph.inputs[0])
            )
            assert pred.dtype == DType.bool
            graph.output(TensorValue(pred))
    ir = str(graph)
    compared = sorted(int(c) for c in re.findall(r"dense_array<(\d+)>", ir))
    assert compared == sorted(FUSED_MOE_ROWS), ir
    assert len(re.findall(r"rmo\.equal", ir)) == len(FUSED_MOE_ROWS)
    assert len(re.findall(r"rmo\.or", ir)) == len(FUSED_MOE_ROWS) - 1
