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
"""CPU export tests for the tiny audio-video diffusion bundle."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from diffusion_bundle import TINY_AV_DIMS, export_tiny_av_bundle
from diffusion_manifest import (
    BUNDLE_MANIFEST_NAME,
    H3_STAGE_ORDER,
    KIND_KEYFRAME_EPS,
    KIND_KEYFRAME_IMAGE,
    KIND_TOKEN_IDS,
    SCHEMA_V2,
    _stage_phase,
    sha256_file,
    validate_bundle_dir,
)
from max.driver import CPU
from max.engine import InferenceSession


class TinyAvBundleExportTest(unittest.TestCase):
    """CPU export of the tiny audio-video bundle (needs the MAX wheel)."""

    tmp: TemporaryDirectory[str]
    bundle: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = TemporaryDirectory()
        cls.bundle = Path(cls.tmp.name) / "bundle"
        export_tiny_av_bundle(
            cls.bundle,
            InferenceSession(devices=[CPU()]),
            device_api="cpu",
            device_ordinal=0,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def manifest(self) -> dict[str, object]:
        doc = json.loads((self.bundle / BUNDLE_MANIFEST_NAME).read_text())
        assert isinstance(doc, dict)
        return doc

    def test_export_passes_validation(self) -> None:
        self.assertEqual(validate_bundle_dir(self.bundle), [])

    def test_topology_kinds_and_sources(self) -> None:
        doc = self.manifest()
        self.assertEqual(doc["schema_version"], SCHEMA_V2)
        stages = doc["stages"]
        assert isinstance(stages, list)
        self.assertEqual([s["name"] for s in stages], list(H3_STAGE_ORDER))
        for stage in stages:
            self.assertIn("mef", stage, stage["name"])
        names = [s["name"] for s in stages]
        predict = stages[names.index("denoise_predict")]
        self.assertEqual(
            [i["source"] for i in predict["inputs"] if "source" in i],
            [
                {"stage": "denoise_compute", "output": "output0"},
                {"stage": "denoise_compute", "output": "output1"},
            ],
        )
        self.assertEqual(
            [i["kind"] for i in stages[1]["inputs"]],
            [
                KIND_TOKEN_IDS,
                "attention_mask",
                "mrope_position_ids",
                "image_embeds",
                "image_token_index",
                *["deepstack_embeds"] * TINY_AV_DIMS.deepstack_layers,
            ],
        )
        geometry = doc["geometry"]
        assert isinstance(geometry, dict)
        self.assertEqual(
            geometry["audio_video"]["video"]["latent_shape"],
            [TINY_AV_DIMS.video_channels, -1, 4, 4],
        )

    def test_keyframe_encoder_stage(self) -> None:
        # The stage's only request-time inputs are the canvas and its
        # posterior noise; the stitch tables stay baked into the graph, and
        # nothing sources its output.
        stages = self.manifest()["stages"]
        assert isinstance(stages, list)
        stage = next(
            s for s in stages if s["name"] == "h3_keyframe_vae_encoder"
        )
        self.assertEqual(
            [i["kind"] for i in stage["inputs"]],
            [KIND_KEYFRAME_IMAGE, KIND_KEYFRAME_EPS],
        )
        self.assertEqual(
            [i["shape"] for i in stage["inputs"]],
            [
                [TINY_AV_DIMS.height, TINY_AV_DIMS.width, 3],
                [
                    TINY_AV_DIMS.video_channels,
                    TINY_AV_DIMS.height // 16,
                    TINY_AV_DIMS.width // 16,
                ],
            ],
        )
        self.assertEqual(stage["outputs"], ["output0"])
        self.assertEqual(_stage_phase(stage, SCHEMA_V2), "prefill")
        for other in stages:
            for i in other["inputs"]:
                self.assertNotEqual(
                    i.get("source", {}).get("stage"),
                    "h3_keyframe_vae_encoder",
                    other["name"],
                )

    def test_hashes_are_real_hashes_of_the_artifacts(self) -> None:
        stages = self.manifest()["stages"]
        assert isinstance(stages, list)
        for stage in stages:
            self.assertEqual(
                stage["mef_sha256"],
                sha256_file(self.bundle / stage["mef"]),
                stage["name"],
            )


if __name__ == "__main__":
    unittest.main()
