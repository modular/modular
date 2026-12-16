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
"""The graph compiler's Moka MegaFFN runs and matches the unfused chain.

One NVFP4 MoE FFN graph (``grouped_matmul_swiglu_nvfp4`` into
``grouped_matmul_block_scaled``) is compiled three ways: with
``MODULAR_MOKA_FUSE_MEGAFFN=1``, which fuses it into ``moka.mega_ffn_nvfp4``
(the kernel generated from the recipe the dispatch names); without it, which
fuses it into the production ``mo.composite.mega_ffn_nvfp4``; and with the
intermediate kept, which blocks both fusions. The Moka op runs the recipe's
kernel up to its rows per expert and the production dispatch above them, each
on its own half of the persistent arrival counters. The row counts alternate
between the two, and put a recipe launch between two production decode
launches, whose tile claim carries state from one launch to the next. Every
output must equal the unfused chain's bit for bit, and the CUDA launches show
which kernel ran: the recipe's kernel only in the Moka model and only up to
the recipe's rows per expert, and production's above them. The fused IR itself
is checked by ``test_moka_megaffn_fusion_ir``, since a replayed precompiled
model writes no IR.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from _mega_ffn_graphs import build_graph, build_np_inputs
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef
from torch.profiler import ProfilerActivity, profile
from torch.utils.dlpack import from_dlpack

OPS_PATH = Path(os.environ["MOKA_RECIPE_OPS_PATH"])
GATE = "MODULAR_MOKA_FUSE_MEGAFFN"
E, D, K1, N2 = 16, 512, 512, 256
RECIPE_ROWS = 8
RECIPE_KERNEL = "moka_recipe_megaffn_"
PRODUCTION_KERNEL = "mega_ffn_mega_ffn_kernel"


def _load(session: InferenceSession, *, moka: bool, unfused: bool) -> Model:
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
        keep_intermediate=unfused,
        custom_extensions=[OPS_PATH],
    )
    if moka:
        os.environ[GATE] = "1"
    try:
        start = time.perf_counter()
        model = session.load(graph)
        print(
            f"compile moka={moka} unfused={unfused}:"
            f" {time.perf_counter() - start:.1f} s"
        )
    finally:
        os.environ.pop(GATE, None)
    return model


def _inputs(rows_per_expert: int, device: Accelerator) -> list[Buffer]:
    arrays, _ = build_np_inputs(
        E,
        E * rows_per_expert,
        D,
        K1,
        N2,
        np.random.default_rng(rows_per_expert),
    )
    arrays["a_scale_offsets"] = np.arange(E, dtype=np.uint32) * (
        (rows_per_expert + 127) // 128
    )
    arrays["usage_stats"][0] = E * rows_per_expert
    for name in ("a_scales", "b_scales13_pre", "down_b_scales_pre"):
        arrays[name].fill(0x20)

    def _gpu(arr: np.ndarray, dtype: DType) -> Buffer:
        buf = Buffer.from_dlpack(torch.from_numpy(arr.copy()))
        if dtype != DType.uint8 and arr.dtype == np.uint8:
            buf = buf.view(dtype)
        return buf.to(device)

    return [
        _gpu(arrays["hidden"], DType.uint8),
        _gpu(arrays["w13"], DType.uint8),
        _gpu(arrays["a_scales"], DType.float8_e4m3fn),
        _gpu(arrays["b_scales13_pre"], DType.float8_e4m3fn),
        _gpu(arrays["down_w"], DType.uint8),
        _gpu(arrays["down_b_scales_pre"], DType.float8_e4m3fn),
        _gpu(arrays["expert_start"], DType.uint32),
        _gpu(arrays["a_scale_offsets"], DType.uint32),
        _gpu(arrays["expert_ids"], DType.int32),
        _gpu(arrays["es13"], DType.float32),
        _gpu(arrays["es_down"], DType.float32),
        Buffer.from_dlpack(torch.from_numpy(arrays["usage_stats"].copy())),
        _gpu(arrays["raw_input_scales"], DType.float32),
    ]


def _run(
    model: Model, inputs: list[Buffer], device: Accelerator
) -> tuple[Buffer, torch.Tensor, Counter[str]]:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        result = model.execute(*inputs)[0]
        assert isinstance(result, Buffer)
        out = from_dlpack(result).cpu()
        device.synchronize()
    names = Counter(
        e.name
        for e in prof.events()
        if e.device_type.name == "CUDA" and "Memcpy" not in e.name
    )
    return result, out, names


def _ran(launches: Counter[str], prefix: str) -> bool:
    return any(name.startswith(prefix) for name in launches)


def test_moka_megaffn_matches_unfused_chain() -> None:
    device = Accelerator()
    session = InferenceSession(devices=[device])
    moka = _load(session, moka=True, unfused=False)
    production = _load(session, moka=False, unfused=False)
    unfused = _load(session, moka=False, unfused=True)

    for rows_per_expert in (1, 16, 4, 24, 80, 8, 256, 2):
        inputs = _inputs(rows_per_expert, device)
        # The first two outputs stay on the device until the Moka model has
        # run, so a launch that writes nothing cannot find the right answer
        # in a reused buffer.
        held, expected, unfused_launches = _run(unfused, inputs, device)
        assert torch.isfinite(expected).all()
        held_prod, prod_out, prod_launches = _run(production, inputs, device)
        _, moka_out, moka_launches = _run(moka, inputs, device)
        del held, held_prod
        for name, launches in (
            ("unfused", unfused_launches),
            ("production", prod_launches),
            ("moka", moka_launches),
        ):
            print(
                f"rows/expert {rows_per_expert} {name}:"
                f" {sorted(n[:80] for n in launches)}"
            )
        assert moka_out.shape == (E * rows_per_expert, N2)
        assert torch.equal(prod_out, expected), rows_per_expert
        assert torch.equal(moka_out, expected), rows_per_expert
        recipe_rows = rows_per_expert <= RECIPE_ROWS
        assert not _ran(unfused_launches, RECIPE_KERNEL)
        assert not _ran(unfused_launches, PRODUCTION_KERNEL)
        assert not _ran(prod_launches, RECIPE_KERNEL)
        assert _ran(prod_launches, PRODUCTION_KERNEL)
        assert _ran(moka_launches, RECIPE_KERNEL) == recipe_rows
        assert _ran(moka_launches, PRODUCTION_KERNEL) != recipe_rows
