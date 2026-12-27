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
"""Regenerates the golden table in qwen3_5_max_parity.rs from MAX's own
smart_resize, so the goldens are pinned to the authoritative implementation
(max/python/max/pipelines/architectures/qwen3vl_moe/data_processing.py)
rather than to the Rust port under test.

Run from anywhere inside the repo:

    .venv/bin/python max/mach/crates/multimodal/tests/generate_qwen3_5_goldens.py

and paste the output over the CASES table.
"""

import importlib.util
import pathlib

REPO_ROOT = next(
    p
    for p in pathlib.Path(__file__).resolve().parents
    if (p / "MODULE.bazel").is_file()
)
QWEN3VL_DATA_PROCESSING = (
    REPO_ROOT
    / "max/python/max/pipelines/architectures/qwen3vl_moe/data_processing.py"
)

# qwen3_5 tower parameters: qwen3vl_image_preprocessing's defaults, which match
# the checkpoint's preprocessor_config.json (patch 16, merge 2,
# size.shortest_edge 65536, size.longest_edge 16777216).
PATCH = 16
MERGE = 2
MIN_PIXELS = 65536
MAX_PIXELS = 16777216

# (width, height) inputs. 768x768 is .work/scripts/golden_gate.png's size.
CASES = [
    (768, 768),
    (1280, 720),
    (1920, 1080),
    (640, 480),
    (3024, 4032),
    (100, 100),
    (512, 512),
    (4096, 4096),
    (5000, 3000),
    (33, 17),
    (8000, 2000),
    (6000, 100),
    (1424, 1424),
    (10000, 10000),
    (1, 1),
    (200, 39999),
]


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "qwen3vl_data_processing", QWEN3VL_DATA_PROCESSING
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for width, height in CASES:
        h_bar, w_bar = module.smart_resize(
            height,
            width,
            factor=PATCH * MERGE,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
        grid_h, grid_w = h_bar // PATCH, w_bar // PATCH
        tokens = grid_h * grid_w // (MERGE * MERGE)
        print(f"    ({width}, {height}, {grid_w}, {grid_h}, {tokens}),")


if __name__ == "__main__":
    main()
