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
"""Regenerates minimax_m3_vision_golden.json from MAX.

The fixture pins engine-safetensors to MAX rather than to the Rust port under
test:

- ``cast``: ``float32_to_bfloat16_as_uint16``
  (max/python/max/driver/bfloat16.py), the narrowing
  ``narrow_f32_to_bf16`` reproduces.
- ``names``: the names MAX's ``minimax_m3`` weight rules
  (max_private/minimax_m3/weight_adapters.py) give the vision graph, over the
  canonical checkpoint spellings and names the graph does not load.

Run it with an interpreter that imports MAX and ``minimax_m3`` (any
``//max_private:max_private.venv``):

    "$MAXPY" max/mach/crates/engine-safetensors/tests/testdata/generate_minimax_m3_vision_golden.py \
        > max/mach/crates/engine-safetensors/tests/testdata/minimax_m3_vision_golden.json
"""

import json
import sys

# Imported before minimax_m3: the package's import of the pipeline registry
# is circular when minimax_m3 loads first.
import max.pipelines  # noqa: F401
import numpy as np
from max.driver import float32_to_bfloat16_as_uint16
from max.graph.weights import WeightData
from max.pipelines.lib import WeightTransform
from minimax_m3.weight_adapters import (
    MINIMAX_M3_RULES,
    VISION_PREFIX,
    weights_under,
)

# (name, f32 bit pattern). Every rounding and special-value branch of the
# reference, with both signs where the sign matters.
CAST_CASES: list[tuple[str, int]] = [
    ("one", 0x3F800000),
    ("tie_even_kept", 0x3F808000),
    ("tie_odd_rounds_up", 0x3F818000),
    ("neg_tie_even_kept", 0xBF808000),
    ("neg_tie_odd_rounds_up", 0xBF818000),
    ("below_tie_rounds_down", 0x3F807FFF),
    ("above_tie_rounds_up", 0x3F808001),
    ("tie_carries_into_exponent", 0x3FFF8000),
    ("pos_zero", 0x00000000),
    ("neg_zero", 0x80000000),
    ("pos_inf", 0x7F800000),
    ("neg_inf", 0xFF800000),
    ("quiet_nan", 0x7FC00000),
    ("quiet_nan_low_payload", 0x7FC00001),
    ("quiet_nan_all_ones", 0x7FFFFFFF),
    ("signalling_nan_min", 0x7F800001),
    ("signalling_nan_high_payload", 0x7FA00000),
    ("signalling_nan_low_payload", 0x7F80FFFF),
    ("signalling_nan_tie_payload", 0x7F808000),
    ("neg_quiet_nan", 0xFFC00000),
    ("neg_quiet_nan_all_ones", 0xFFFFFFFF),
    ("neg_signalling_nan_min", 0xFF800001),
    ("neg_signalling_nan_max", 0xFFBFFFFF),
    ("min_subnormal", 0x00000001),
    ("subnormal_tie_even", 0x00008000),
    ("subnormal_tie_odd", 0x00018000),
    ("max_subnormal_rounds_to_min_normal", 0x007FFFFF),
    ("neg_min_subnormal", 0x80000001),
    ("neg_max_subnormal", 0x807FFFFF),
    ("min_normal", 0x00800000),
    ("max_bf16_finite", 0x7F7F0000),
    ("below_max_rounds_down", 0x7F7F7FFF),
    ("max_finite_tie_rounds_to_inf", 0x7F7F8000),
    ("max_f32_finite_rounds_to_inf", 0x7F7FFFFF),
    ("neg_max_finite_tie_rounds_to_neg_inf", 0xFF7F8000),
    ("neg_max_f32_finite_rounds_to_neg_inf", 0xFF7FFFFF),
    ("pi", 0x40490FDB),
    ("neg_tenth", 0xBDCCCCCD),
]

RANDOM_SEED = 20261009
RANDOM_COUNT = 1024

# Checkpoint spellings: the published canonical tree and names MAX drops.
NAME_CASES: list[str] = [
    "vision_tower.vision_model.embeddings.patch_embedding.weight",
    "vision_tower.vision_model.encoder.layers.31.mlp.fc2.bias",
    "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight",
    "vision_tower.vision_model.pre_layrnorm.weight",
    "multi_modal_projector.linear_1.weight",
    "patch_merge_mlp.linear_2.bias",
    "vision_tower.something_else.weight",
    "language_model.model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.mlp.gate.weight",
    "lm_head.weight",
    "mtp.layers.0.weight",
]


def narrow(bits: list[int]) -> list[int]:
    """Returns MAX's bf16 bit pattern for each f32 bit pattern."""
    as_f32 = np.array(bits, dtype=np.uint32).view(np.float32)
    return [int(b) for b in float32_to_bfloat16_as_uint16(as_f32)]


def max_vision_name(checkpoint: str) -> str | None:
    """Returns the vision graph's name for a checkpoint tensor, or None."""
    data = WeightData.from_numpy(np.zeros((1,), np.float32), checkpoint)
    adapted = WeightTransform(MINIMAX_M3_RULES).apply_data({checkpoint: data})
    return next(iter(weights_under(adapted, VISION_PREFIX)), None)


def main() -> None:
    """Prints the golden JSON to stdout."""
    named_bf16 = narrow([bits for _, bits in CAST_CASES])
    rng = np.random.default_rng(RANDOM_SEED)
    random_f32 = [
        int(b)
        for b in rng.integers(0, 2**32, size=RANDOM_COUNT, dtype=np.uint64)
    ]
    golden = {
        "comment": (
            "f32 -> bf16 bit patterns from MAX's "
            "float32_to_bfloat16_as_uint16, and the names MAX's minimax_m3 "
            "weight rules give the vision graph (null = not a vision "
            "weight). Regenerate with generate_minimax_m3_vision_golden.py, "
            "never by hand."
        ),
        "cast": {
            "named": [
                {"name": name, "f32": f"0x{bits:08X}", "bf16": f"0x{out:04X}"}
                for (name, bits), out in zip(
                    CAST_CASES, named_bf16, strict=True
                )
            ],
            "random_seed": RANDOM_SEED,
            "random_f32": random_f32,
            "random_bf16": narrow(random_f32),
        },
        "names": {name: max_vision_name(name) for name in NAME_CASES},
    }
    json.dump(golden, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
