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
"""The default-on one-launch FP8 decode path equals the old path, byte for byte.

Why this runs on a GPU in presubmit: the kernel test pins the kernel and the
CPU surface tests pin how ``_matmul_fp8_block`` stages the ops, but both pass
while the ops are missing from the kernel library or lower to something other
than the Mojo kernel, which only a real gfx950 device shows. Scheduled CI
does not run this path, and a wrong default-on result would reach every
blockwise FP8 projection. The test asserts the fused path is taken, so it
cannot pass by comparing the old path with itself.
"""

from __future__ import annotations

import pytest
import torch
from max.driver import CPU, Accelerator, accelerator_architecture_name
from max.dtype import DType
from max.nn.common_layers import quant_ops
from max.nn.common_layers.quant_tensor import FP8BlockTensor
from max.tensor import Tensor

_N = 2048
_K = 4096
_BLOCK = 128


def _weight(device: Accelerator) -> FP8BlockTensor:
    gen = torch.Generator().manual_seed(7)
    w = (torch.rand(_N, _K, generator=gen) * 2 - 1).to(torch.bfloat16)
    scales = 0.5 + torch.rand(_N // _BLOCK, _K // _BLOCK, generator=gen)
    return FP8BlockTensor(
        weight=Tensor(w.cuda(), device=device).cast(DType.float8_e4m3fn),
        weight_scale_inv=Tensor(scales.cuda(), device=device),
        block_size=(_BLOCK, _BLOCK),
    )


@pytest.mark.parametrize("rows", [1, 24, 128])
def test_decode_ops_match_the_switch_off_path(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    assert accelerator_architecture_name().startswith("gfx950"), (
        "the decode ops are gfx950 only; this target is pinned to //:mi355_gpu"
    )
    device = Accelerator()
    weight = _weight(device)
    gen = torch.Generator().manual_seed(rows)
    x = Tensor(
        (torch.rand(rows, _K, generator=gen) * 4 - 2).to(torch.bfloat16).cuda(),
        device=device,
    )

    def run(switch: str) -> torch.Tensor:
        monkeypatch.setenv("MODULAR_FP8_DECODE_GEMM", switch)
        assert quant_ops._fp8_decode_servable(
            quant_ops._FP8_BF16_ACT_OP, weight, False, x.shape[1]
        ) is (switch == "1"), (
            "the fused path must be taken exactly when the switch is on"
        )
        out = quant_ops._matmul_fp8_block(x, weight)
        return torch.from_dlpack(out.to(CPU())).view(torch.int16)

    assert torch.equal(run("1"), run("0"))
