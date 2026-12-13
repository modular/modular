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
"""Weight adaptation utilities for the FLUX2 transformer.

Covers the NVFP4 paths the executor uses: the stacked-QKV split and the
NVFP4 state-dict conversion. The int8 W8A8 RTN paths are not here,
because the executor does not implement Apple Metal int8 requantization.
"""

from __future__ import annotations

from max.graph.shape import Shape
from max.graph.weights import WeightData

# Mapping from stacked QKV key infixes to the split (Q, K, V) infixes.
_STACKED_QKV_INFIXES = {
    ".attn.qkv_proj.": (".attn.to_q.", ".attn.to_k.", ".attn.to_v."),
    ".attn.add_qkv_proj.": (
        ".attn.add_q_proj.",
        ".attn.add_k_proj.",
        ".attn.add_v_proj.",
    ),
}


def _split_stacked_qkv(
    state_dict: dict[str, WeightData],
) -> dict[str, WeightData]:
    """Split fused QKV weights into separate Q, K, V entries."""
    out: dict[str, WeightData] = {}
    for key, value in state_dict.items():
        matched = False
        for stacked, (q, k, v) in _STACKED_QKV_INFIXES.items():
            if stacked not in key:
                continue
            matched = True
            if key.endswith((".weight", ".weight_scale")):
                buf = value.to_buffer()
                chunk = buf.shape[0] // 3
                for infix, i in zip([q, k, v], range(3), strict=False):
                    split_name = key.replace(stacked, infix)
                    split_buf = buf[i * chunk : (i + 1) * chunk, :]
                    out[split_name] = WeightData(
                        split_buf,
                        split_name,
                        value.dtype,
                        Shape(split_buf.shape),
                    )
            elif key.endswith((".weight_scale_2", ".input_scale")):
                # Per-tensor scales are shared across Q/K/V.
                for infix in (q, k, v):
                    out[key.replace(stacked, infix)] = value
            break
        if not matched:
            out[key] = value
    return out
