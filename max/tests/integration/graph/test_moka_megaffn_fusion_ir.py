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
"""The graph compiler fuses the NVFP4 MoE FFN chain into the Moka recipe op.

With ``MODULAR_MOKA_FUSE_MEGAFFN=1`` the MO ``PatternFusion`` pass rewrites
``grouped_matmul_swiglu_nvfp4`` into ``grouped_matmul_block_scaled`` to one
``mo.custom`` of ``moka.mega_ffn_nvfp4`` with the recipe its dispatch names,
and the compile elaborates that op: Moka generates the kernel from the recipe
and checks it is the hand component. Facts no recipe covers, and graphs
that do not load the op package, keep the production
``mo.composite.mega_ffn_nvfp4``. Compiling is all this needs, so it runs on a
virtual SM100 device.
"""

from __future__ import annotations

from max.driver import (
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)

set_virtual_device_api("cuda")
set_virtual_device_target_arch("sm_100a")
set_virtual_device_count(1)

import os
import re
import time
from pathlib import Path

import pytest
from _mega_ffn_graphs import SF_MN_GROUP_SIZE, build_graph
from max.driver import Accelerator
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

OPS_PATH = Path(os.environ["MOKA_RECIPE_OPS_PATH"])
E, M, D, K1, N2 = 16, 256, 512, 512, 256
SF_DIM_0 = M // SF_MN_GROUP_SIZE + E
MOKA_OP = re.compile(
    r'= mo\.custom \[symbol = "moka\.mega_ffn_nvfp4".*'
    r'recipe = "megaffn_nvfp4_decode"'
)


def _post_mo_ir(graph: Graph, ir_dir: Path) -> str:
    session = InferenceSession(devices=[Accelerator()])
    session.debug.ir_output_dir = str(ir_dir)
    start = time.perf_counter()
    session.load(graph)
    print(f"compile: {time.perf_counter() - start:.1f} s")
    paths = sorted(ir_dir.glob("*.mo-pre-map.mlir"))
    assert paths, f"no post-MO IR dump in {ir_dir}"
    return "\n".join(p.read_text() for p in paths)


def _assert_moka_fused(post_mo: str) -> None:
    assert len(MOKA_OP.findall(post_mo)) == 1, "the Moka recipe op is missing"
    assert "= mo.composite.grouped_matmul_swiglu_nvfp4(" not in post_mo
    assert "= mo.composite.grouped_matmul_block_scaled(" not in post_mo
    assert "= mo.composite.mega_ffn_nvfp4(" not in post_mo
    assert "mo.buffer.create" in post_mo


def test_moka_megaffn_fuses(tmp_path: Path) -> None:
    graph = build_graph(
        E,
        M,
        D,
        K1,
        N2,
        SF_DIM_0,
        DeviceRef.GPU(),
        DeviceRef.CPU(),
        custom_extensions=[OPS_PATH],
    )
    _assert_moka_fused(_post_mo_ir(graph, tmp_path))


def test_moka_megaffn_fuses_dynamic_rows(tmp_path: Path) -> None:
    graph = build_graph(
        E,
        "rows",
        D,
        K1,
        N2,
        "scale_rows",
        DeviceRef.GPU(),
        DeviceRef.CPU(),
        max_total_m=E * 256,
        prefill_dynamic_claim=True,
        custom_extensions=[OPS_PATH],
    )
    post_mo = _post_mo_ir(graph, tmp_path)
    _assert_moka_fused(post_mo)
    assert "prefill_dynamic_claim = true" in post_mo


def test_row_scales_keep_production_megaffn(tmp_path: Path) -> None:
    graph = build_graph(
        E,
        M,
        D,
        K1,
        N2,
        SF_DIM_0,
        DeviceRef.GPU(),
        DeviceRef.CPU(),
        row_scales=True,
        custom_extensions=[OPS_PATH],
    )
    post_mo = _post_mo_ir(graph, tmp_path)
    assert '= mo.custom [symbol = "moka.mega_ffn_nvfp4"' not in post_mo
    assert "= mo.composite.mega_ffn_nvfp4(" in post_mo


def test_without_the_package_keeps_production_megaffn(tmp_path: Path) -> None:
    graph = build_graph(
        E, M, D, K1, N2, SF_DIM_0, DeviceRef.GPU(), DeviceRef.CPU()
    )
    post_mo = _post_mo_ir(graph, tmp_path)
    assert '= mo.custom [symbol = "moka.mega_ffn_nvfp4"' not in post_mo
    assert "= mo.composite.mega_ffn_nvfp4(" in post_mo


def test_unknown_recipe_fails_the_compile() -> None:
    gpu, cpu = DeviceRef.GPU(), DeviceRef.CPU()
    k1g, dg = K1 // 16, D // 16
    input_types = [
        TensorType(DType.uint8, (M, K1 // 2), gpu),
        TensorType(DType.uint8, (E, 2 * D, K1 // 2), gpu),
        TensorType(DType.float8_e4m3fn, (SF_DIM_0, k1g // 4, 32, 4, 4), gpu),
        TensorType(
            DType.float8_e4m3fn, (E, 2 * D // 128, k1g // 4, 32, 4, 4), gpu
        ),
        TensorType(DType.uint8, (E, N2, D // 2), gpu),
        TensorType(DType.float8_e4m3fn, (E, N2 // 128, dg // 4, 32, 4, 4), gpu),
        TensorType(DType.uint32, (E + 1,), gpu),
        TensorType(DType.int32, (E,), gpu),
        TensorType(DType.uint32, (E,), gpu),
        TensorType(DType.float32, (E,), gpu),
        TensorType(DType.float32, (E,), gpu),
        TensorType(DType.float32, (E,), gpu),
        TensorType(DType.uint32, (2,), cpu),
    ]
    with Graph(
        "moka_megaffn_unknown_recipe",
        input_types=input_types,
        custom_extensions=[OPS_PATH],
    ) as graph:
        values = [v.tensor for v in graph.inputs]
        usage = values.pop()
        counters = ops.buffer_create(
            BufferType(DType.uint32, [(M // 8 + E + 1) * 32], gpu),
            init_value=0,
        )
        out = ops.inplace_custom(
            "moka.mega_ffn_nvfp4",
            device=gpu,
            values=[*values, usage[0], usage[1], counters],
            out_types=[TensorType(DType.bfloat16, (M, N2), gpu)],
            parameters={
                "recipe": "megaffn_nvfp4_no_such_recipe",
                "activation": "silu",
                "swiglu_alpha": 0.0,
                "swiglu_limit": 0.0,
                "prefill_dynamic_claim": False,
            },
        )
        graph.output(out[0].tensor)
    session = InferenceSession(devices=[Accelerator()])
    with pytest.raises(RuntimeError, match="Failed to compile") as failure:
        session.load(graph)
    assert "moka.mega_ffn_nvfp4: no recipe of this name" in str(
        failure.value.__cause__
    )
