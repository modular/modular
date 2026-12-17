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
"""Regenerates mrope_goldens.json from the MAX reference implementation.

The fixture pins `engine_core::mrope::compute_mrope_positions` against
`get_rope_index` (max/python/max/pipelines/architectures/qwen3vl_moe/
data_processing.py) — the ground truth Qwen3.5's tokenizer uses. Run from the
repo root with a numpy-bearing interpreter:

    python3 max/mach/crates/engine-core/testdata/gen_mrope_goldens.py \
        > max/mach/crates/engine-core/testdata/mrope_goldens.json

Every case builds a prompt the way Qwen's chat template does —
`<|vision_start|>` before each placeholder run — because the reference counts
images by scanning for that marker. The Rust side receives only the runs and
merged grids, which is all mach's media ingest carries.
"""

import importlib.util
import json
import pathlib
import random
import sys

import numpy as np

REPO_ROOT = next(
    p
    for p in pathlib.Path(__file__).resolve().parents
    if (p / "MODULE.bazel").is_file()
)
REF = (
    REPO_ROOT
    / "max/python/max/pipelines/architectures/qwen3vl_moe/data_processing.py"
)
spec = importlib.util.spec_from_file_location("dp", REF)
dp = importlib.util.module_from_spec(spec)
sys.modules["dp"] = dp
spec.loader.exec_module(dp)

# RadixArk/Qwen3.8-27B-NVFP4 config.json values.
IMAGE_TOKEN = 248056
VIDEO_TOKEN = 248057
VISION_START = 248053
VISION_END = 248054
MERGE = 2


def build_case(
    name: str, pieces: list[tuple[str, int | tuple[int, int]]]
) -> dict:
    """One golden case from (kind, payload) pieces.

    `("text", n)` appends n filler tokens; `("image", (raw_h, raw_w))` appends
    `<|vision_start|>`, the placeholder run, and `<|vision_end|>`.
    """
    rng = random.Random(0xC0FFEE)
    tokens = []
    thw = []
    spans = []
    for kind, payload in pieces:
        if kind == "text":
            tokens.extend(rng.randint(1, 200) for _ in range(payload))
            continue
        raw_h, raw_w = payload
        merged_h, merged_w = raw_h // MERGE, raw_w // MERGE
        tokens.append(VISION_START)
        spans.append(
            {
                "run_start": len(tokens),
                "run_len": merged_h * merged_w,
                "merged_h": merged_h,
                "merged_w": merged_w,
            }
        )
        tokens.extend([IMAGE_TOKEN] * (merged_h * merged_w))
        tokens.append(VISION_END)
        thw.append((1, raw_h, raw_w))

    ref_pos, ref_delta = dp.get_rope_index(
        spatial_merge_size=MERGE,
        image_token_id=IMAGE_TOKEN,
        video_token_id=VIDEO_TOKEN,
        vision_start_token_id=VISION_START,
        input_ids=np.array(tokens, dtype=np.int64).reshape(1, -1),
        image_grid_thw=np.array(thw, dtype=np.int64) if thw else None,
        video_grid_thw=None,
        attention_mask=np.ones((1, len(tokens)), dtype=np.int64),
    )
    if thw:
        positions = ref_pos.squeeze(1)
        delta = int(ref_delta.item())
    else:
        # No-grid fallback: flat positions, delta 0 (attention mask all-ones).
        positions = ref_pos[:, 0, :]
        delta = int(ref_delta.reshape(-1)[0])
    return {
        "name": name,
        "prompt_len": len(tokens),
        "spans": spans,
        "positions": positions.tolist(),
        "rope_delta": delta,
    }


def main() -> None:
    cases = [
        build_case("text_only", [("text", 9)]),
        build_case(
            "single_square", [("text", 4), ("image", (8, 8)), ("text", 3)]
        ),
        build_case(
            "single_non_square", [("text", 2), ("image", (2, 6)), ("text", 2)]
        ),
        build_case(
            "tall_non_square", [("text", 1), ("image", (10, 4)), ("text", 5)]
        ),
        # `<|vision_start|>` is token 0: the run starts at index 1.
        build_case("image_at_start", [("image", (4, 4)), ("text", 6)]),
        build_case(
            "multiple_images",
            [
                ("text", 3),
                ("image", (4, 6)),
                ("text", 2),
                ("image", (8, 4)),
                ("text", 4),
            ],
        ),
        build_case(
            "back_to_back_no_text",
            [("image", (4, 4)), ("image", (6, 6)), ("text", 2)],
        ),
        build_case("no_tail_text", [("text", 2), ("image", (6, 6))]),
    ]
    # Randomized spread, deterministic seed: grids and text gaps vary.
    rng = random.Random(7)
    for i in range(4):
        pieces = []
        for _ in range(rng.randint(1, 3)):
            pieces.append(("text", rng.randint(0, 5)))
            gh = rng.randrange(2, 12, 2)
            gw = rng.randrange(2, 12, 2)
            pieces.append(("image", (gh, gw)))
        pieces.append(("text", rng.randint(0, 5)))
        cases.append(build_case(f"randomized_{i}", pieces))

    json.dump({"cases": cases}, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
