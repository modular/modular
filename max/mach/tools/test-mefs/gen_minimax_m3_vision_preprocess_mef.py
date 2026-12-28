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
"""Exports MiniMax-M3's ``vision_preprocess`` or ``vision_preprocess_video``
graph as a CPU MEF, built by the model's own spec method as ``max export``
builds the role, for the vision config Mach's preprocessing goldens use.

Usage: ``gen_minimax_m3_vision_preprocess_mef.py <out.mef> <graph>``. Its
own script, because MiniMax-M3 builds only on Linux.
"""

import sys
from types import SimpleNamespace
from typing import Any

from max.driver import CPU
from max.engine import InferenceSession
from max.pipelines.lib.graph_specs import GraphRole, compile_and_init_graphs
from minimax_m3.registered import MiniMaxM3Vision
from minimax_m3.vision_config import MiniMaxM3VisionConfig


def main() -> None:
    out, name = sys.argv[1:]
    # The spec methods read only the deployment's vision config: here the
    # default one.
    pipeline_config: Any = None
    deployment: Any = SimpleNamespace(vision=MiniMaxM3VisionConfig())
    if name == "minimax_m3_vision_preprocess":
        role = GraphRole.VISION_PREPROCESS
        spec = MiniMaxM3Vision.vision_preprocess_spec(
            pipeline_config, deployment
        )
    else:
        assert name == "minimax_m3_vision_preprocess_video", name
        role = GraphRole.VISION_PREPROCESS_VIDEO
        spec = MiniMaxM3Vision.vision_preprocess_video_spec(
            pipeline_config, deployment
        )
    assert spec is not None
    compiled = compile_and_init_graphs(
        InferenceSession(devices=[CPU()]), {role: spec}
    )
    compiled[role].export_mef(out)


if __name__ == "__main__":
    main()
