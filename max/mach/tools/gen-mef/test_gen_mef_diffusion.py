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
"""CPU tests for the diffusion bundle tooling.

Covers the manifest schema and its validator (including that the validator
can fail: a corrupted MEF must be reported), the export-time refusal checks,
the cross-language latents generator and sigma-schedule references (the same
golden bits are pinned in
``engine-core``'s ``diffusion_schedule`` tests), and a full ``--tiny`` export —
compile, MEF export, weights, consts, fixture golden image — on the CPU
device, so every PR exercises the bundle format end to end without a GPU.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from diffusion_bundle import (
    FIXTURE_MANIFEST_NAME,
    TINY_AV_DIMS,
    TINY_MAX_PROMPT_TOKENS,
    _tiny_av_modules,
    attention_bias,
    check_dimensions,
    check_forced_encoding,
    check_scheduler_matches_engine,
    check_tiny_conflicts,
    export_tiny_bundle,
    flow_match_sigma_schedule,
    graph_signature,
    pad_tokens,
    save_safetensors_raw,
    seeded_normal_latents,
    stage_weights,
    write_av_stage_weights,
)
from diffusion_capture import StageCapture
from diffusion_manifest import (
    BUNDLE_MANIFEST_NAME,
    H3_DIMS,
    H3_HOST_PLAN,
    H3_STAGE_ORDER,
    KIND_ATTENTION_MASK,
    KIND_CONST,
    KIND_DT,
    KIND_GUIDANCE,
    KIND_LATENTS,
    KIND_PREV_OUTPUT,
    KIND_TEXT_EMBEDS,
    KIND_TIMESTEP,
    KIND_TOKEN_IDS,
    PLACEMENT_MESH,
    Devices,
    build_av_manifest,
    sha256_file,
    validate_bundle_dir,
)
from max.driver import CPU
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import Graph


def _bits(values: np.ndarray) -> list[int]:
    return [int(b) for b in values.astype(np.float32).view(np.uint32)]


class SeededLatentsTest(unittest.TestCase):
    def test_matches_the_cross_language_golden_vectors(self) -> None:
        # The same bits are pinned in engine-core's diffusion_schedule tests;
        # a change that shows up here but not there (or vice versa) has
        # broken the cross-language generator contract.
        vals = seeded_normal_latents(42, 4)
        bits = [struct.unpack("<I", struct.pack("<f", v))[0] for v in vals]
        self.assertEqual(bits, [0xBF64E5EE, 0xBEEEDDA6, 0x3FCBD856, 0xBFEE950F])

    def test_is_seed_deterministic_and_seed_sensitive(self) -> None:
        a = seeded_normal_latents(7, 64)
        np.testing.assert_array_equal(a, seeded_normal_latents(7, 64))
        self.assertFalse(np.array_equal(a, seeded_normal_latents(8, 64)))


class SigmaScheduleTest(unittest.TestCase):
    """Pins the tool's schedule to the same golden bits engine-rt pins its
    Rust port to, so the fixture twin and the engine denoise at identical
    sigmas."""

    def test_klein_512_empirical_schedule_matches_the_engine_goldens(
        self,
    ) -> None:
        sigmas = flow_match_sigma_schedule(1024, 4, use_empirical_mu=True)
        self.assertEqual(
            _bits(sigmas), [0x3F800000, 0x3F754515, 0x3F624CA2, 0x3F37ADDB, 0]
        )

    def test_tiny_linear_schedule_matches_the_engine_goldens(self) -> None:
        sigmas = flow_match_sigma_schedule(4, 4, use_empirical_mu=False)
        self.assertEqual(
            _bits(sigmas), [0x3F800000, 0x3F5365D0, 0x3F1CC530, 0x3EB09E94, 0]
        )


class AttentionBiasTest(unittest.TestCase):
    def test_causal_with_pad_columns_masked(self) -> None:
        bias = attention_bias(2, 4)
        self.assertEqual(bias.shape, (1, 1, 4, 4))
        for i in range(4):
            for j in range(4):
                expected = 0.0 if (j <= i and j < 2) else -10000.0
                self.assertEqual(bias[0, 0, i, j], np.float32(expected), (i, j))

    def test_rejects_overlong_prompts(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds padded length"):
            attention_bias(5, 4)


class PadTokensTest(unittest.TestCase):
    def test_left_aligned_with_pad_fill(self) -> None:
        out = pad_tokens([5, 6, 7], 6, 99)
        np.testing.assert_array_equal(out, np.array([5, 6, 7, 99, 99, 99]))

    def test_rejects_overlong_prompts(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds padded length"):
            pad_tokens(list(range(7)), 6, 0)


class DimensionCheckTest(unittest.TestCase):
    def test_positive_multiples_pass(self) -> None:
        check_dimensions(512, 1024, 16)

    def test_non_positive_dimensions_are_rejected(self) -> None:
        # 0 % 32 == 0 and -64 % 32 == 0 in Python, so a bare divisibility
        # gate blesses degenerate sizes; positivity must be checked first.
        for width, height in ((0, 512), (512, 0), (-64, 512), (512, -64)):
            with self.assertRaisesRegex(SystemExit, "positive"):
                check_dimensions(width, height, 16)

    def test_non_multiples_are_rejected(self) -> None:
        with self.assertRaisesRegex(SystemExit, "multiples of 32"):
            check_dimensions(500, 512, 16)


class ForcedEncodingTest(unittest.TestCase):
    def test_honored_and_native_combinations_pass(self) -> None:
        for requested, measured in (
            ("native", "bf16"),
            ("native", "int8_w8a8"),
            ("bf16", "bf16"),
            ("int8", "int8_w8a8"),
        ):
            check_forced_encoding(requested, measured)

    def test_ignored_forced_toggle_is_rejected(self) -> None:
        # CUDA ignores the Apple-silicon int8 toggle; a forced --encoding
        # must never ship a bundle at a different encoding than requested.
        for requested, measured in (("int8", "bf16"), ("bf16", "int8_w8a8")):
            with self.assertRaises(SystemExit) as ctx:
                check_forced_encoding(requested, measured)
            self.assertIn(requested, str(ctx.exception))
            self.assertIn(measured, str(ctx.exception))


class TinyConflictsTest(unittest.TestCase):
    def test_non_default_flags_are_named_in_the_rejection(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            check_tiny_conflicts(
                {"--reference": True, "--width": 256, "--height": 512},
                {"--reference": False, "--width": 512, "--height": 512},
            )
        message = str(ctx.exception)
        self.assertIn("--reference", message)
        self.assertIn("--width", message)
        self.assertNotIn("--height", message)

    def test_default_values_pass(self) -> None:
        # An explicit default-valued pass is indistinguishable from an
        # omission in argparse, so it (deliberately) does not conflict.
        check_tiny_conflicts(
            {"--reference": False, "--width": 512},
            {"--reference": False, "--width": 512},
        )


class SchedulerEngineParityTest(unittest.TestCase):
    """The engine hardcodes its shift parameters; the export must refuse a
    checkpoint that disagrees. The values here are pinned literals so a
    drift of the mirrored constants fails this test, not just the export."""

    def test_matching_config_passes(self) -> None:
        check_scheduler_matches_engine(
            {
                "use_dynamic_shifting": True,
                "base_image_seq_len": 256,
                "max_image_seq_len": 4096,
                "base_shift": 0.5,
                "max_shift": 1.15,
                "use_empirical_mu": True,
                "shift_terminal": None,
            }
        )

    def test_absent_shift_constants_pass(self) -> None:
        # The exporting scheduler's defaults equal the engine constants,
        # so an absent key cannot disagree.
        check_scheduler_matches_engine({"use_dynamic_shifting": True})

    def test_disabled_dynamic_shifting_is_rejected(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            check_scheduler_matches_engine({"use_dynamic_shifting": False})
        self.assertIn("use_dynamic_shifting", str(ctx.exception))

    def test_absent_dynamic_shifting_is_rejected(self) -> None:
        # Absent means the exporting scheduler runs unshifted (its
        # __init__ default is False) while the engine always shifts.
        with self.assertRaises(SystemExit):
            check_scheduler_matches_engine({"base_shift": 0.5})

    def test_mismatch_names_the_knob_and_both_values(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            check_scheduler_matches_engine(
                {"use_dynamic_shifting": True, "base_shift": 0.7}
            )
        message = str(ctx.exception)
        self.assertIn("base_shift", message)
        self.assertIn("0.7", message)
        self.assertIn("0.5", message)


class SafetensorsWriterTest(unittest.TestCase):
    def test_round_trips_header_and_bytes(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.safetensors"
            payload = np.arange(6, dtype=np.float32)
            save_safetensors_raw(
                path, {"w": (payload.tobytes(), [2, 3], DType.float32)}
            )
            raw = path.read_bytes()
            (header_len,) = struct.unpack("<Q", raw[:8])
            header = json.loads(raw[8 : 8 + header_len])
            self.assertEqual(header["w"]["dtype"], "F32")
            self.assertEqual(header["w"]["shape"], [2, 3])
            start, end = header["w"]["data_offsets"]
            self.assertEqual(
                raw[8 + header_len + start : 8 + header_len + end],
                payload.tobytes(),
            )

    def test_writes_a_valid_empty_registry(self) -> None:
        # Weight-free stages still carry a registry file (the manifest's
        # weights field is required); it must parse as zero tensors.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.safetensors"
            save_safetensors_raw(path, {})
            raw = path.read_bytes()
            (header_len,) = struct.unpack("<Q", raw[:8])
            self.assertEqual(json.loads(raw[8 : 8 + header_len]), {})


class StageWeightsTest(unittest.TestCase):
    def test_stage_weights_keeps_the_registry(self) -> None:
        # The FLUX exporter measures the recorded encoding from the denoise
        # registry after every stage is written, so stage_weights must not
        # release it; only the H3 writer frees registries.

        class _Session:
            def compile_reusing_mefs(self) -> None: ...

            def init_all(self) -> None: ...

        with TemporaryDirectory() as tmp:
            capture = StageCapture(
                _Session, Graph, Path(tmp), {"denoise_compute": "denoise"}
            )
            with capture:
                capture.registries["denoise_compute"] = {
                    "w": np.zeros(2, dtype=np.float32)
                }
                stage_weights(Path(tmp), capture, "denoise_compute")
            self.assertIn("denoise_compute", capture.registries)


class TinyBundleExportTest(unittest.TestCase):
    """One CPU export shared across assertions (graph compiles dominate)."""

    tmp: TemporaryDirectory[str]
    bundle: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = TemporaryDirectory()
        cls.bundle = Path(cls.tmp.name) / "bundle"
        device = CPU()
        session = InferenceSession(devices=[device])
        export_tiny_bundle(
            cls.bundle,
            session,
            device,
            device_api="cpu",
            device_ordinal=0,
            seed=42,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def manifest(self) -> dict[str, object]:
        doc = json.loads((self.bundle / BUNDLE_MANIFEST_NAME).read_text())
        assert isinstance(doc, dict)
        return doc

    def test_export_passes_the_boot_time_validation(self) -> None:
        self.assertEqual(validate_bundle_dir(self.bundle), [])

    def test_stage_topology_mirrors_the_production_bundle(self) -> None:
        doc = self.manifest()
        stages = doc["stages"]
        assert isinstance(stages, list)
        names = [s["name"] for s in stages]
        self.assertEqual(
            names,
            [
                "text_encoder",
                "denoise_compute",
                "denoise_predict",
                "vae_decode",
            ],
        )
        kinds = {s["name"]: [i["kind"] for i in s["inputs"]] for s in stages}
        self.assertEqual(
            kinds["text_encoder"], [KIND_TOKEN_IDS, KIND_ATTENTION_MASK]
        )
        self.assertEqual(
            kinds["denoise_compute"],
            [
                KIND_LATENTS,
                KIND_CONST,
                KIND_TEXT_EMBEDS,
                KIND_TIMESTEP,
                KIND_GUIDANCE,
                KIND_CONST,
                KIND_CONST,
                KIND_CONST,
            ],
        )
        self.assertEqual(
            kinds["denoise_predict"], [KIND_LATENTS, KIND_PREV_OUTPUT, KIND_DT]
        )
        self.assertEqual(
            kinds["vae_decode"], [KIND_LATENTS, KIND_CONST, KIND_CONST]
        )
        # The VAE's shape carriers are host-resident graph inputs.
        vae = next(s for s in stages if s["name"] == "vae_decode")
        self.assertEqual(
            [i["host"] for i in vae["inputs"]], [False, True, True]
        )
        # Every stage carries a weights registry (the engine requires the
        # field); only the text encoder's is non-empty, so the byte gate
        # exercises both the real binding and the empty-registry path.
        for stage in stages:
            weights = self.bundle / stage["weights"]
            self.assertTrue(weights.is_file(), stage["name"])
        te = next(s for s in stages if s["name"] == "text_encoder")
        dp = next(s for s in stages if s["name"] == "denoise_predict")
        self.assertGreater(
            (self.bundle / te["weights"]).stat().st_size,
            (self.bundle / dp["weights"]).stat().st_size,
        )

    def test_const_inputs_resolve_by_naming_convention(self) -> None:
        doc = self.manifest()
        stages = doc["stages"]
        assert isinstance(stages, list)
        const_names = [
            i["name"]
            for s in stages
            for i in s["inputs"]
            if i["kind"] == KIND_CONST
        ]
        self.assertEqual(len(const_names), 6)
        for name in const_names:
            self.assertTrue(
                (self.bundle / "const" / f"{name}.bin").is_file(), name
            )

    def test_mef_hash_binding_catches_a_swapped_mef(self) -> None:
        # The validator must be able to FAIL: corrupt one MEF and the sha
        # binding has to report it (the engine refuses such a bundle).
        corrupted = Path(self.tmp.name) / "corrupted"
        shutil.copytree(self.bundle, corrupted)
        with (corrupted / "text_encoder.mef").open("ab") as f:
            f.write(b"\0")
        problems = validate_bundle_dir(corrupted)
        self.assertTrue(
            any("mef_sha256" in p for p in problems),
            f"corrupted MEF not reported: {problems}",
        )

    def _clone_bundle(self, name: str) -> tuple[Path, dict[str, object]]:
        """A copy of the exported bundle plus its parsed manifest, for
        corruption tests — the validator must catch what the engine would."""
        clone = Path(self.tmp.name) / name
        shutil.copytree(self.bundle, clone)
        doc = json.loads((clone / BUNDLE_MANIFEST_NAME).read_text())
        assert isinstance(doc, dict)
        return clone, doc

    def _write_manifest(self, clone: Path, doc: dict[str, object]) -> None:
        (clone / BUNDLE_MANIFEST_NAME).write_text(json.dumps(doc))

    def _clone_with_schedule(self, name: str, **overrides: object) -> Path:
        clone, doc = self._clone_bundle(name)
        schedule = doc["schedule"]
        assert isinstance(schedule, dict)
        schedule.update(overrides)
        self._write_manifest(clone, doc)
        return clone

    def test_missing_final_stage_is_reported(self) -> None:
        # The engine's stage interpreter asserts an image-producing final
        # stage at boot; the validator must catch its absence at export.
        clone, doc = self._clone_bundle("no_final")
        stages = doc["stages"]
        assert isinstance(stages, list)
        doc["stages"] = [s for s in stages if s["name"] != "vae_decode"]
        self._write_manifest(clone, doc)
        problems = validate_bundle_dir(clone)
        self.assertTrue(
            any("at least one final (decode) stage" in p for p in problems),
            problems,
        )

    def test_out_of_range_shift_terminal_is_reported(self) -> None:
        # Engine parity: DiffusionParams::validate refuses a terminal
        # outside (0, 1) — the rescale would produce NaN/inf sigmas.
        clone = self._clone_with_schedule("terminal_range", shift_terminal=1.5)
        problems = validate_bundle_dir(clone)
        self.assertTrue(
            any("strictly inside (0, 1)" in p for p in problems), problems
        )

    def test_shift_terminal_with_one_step_bound_is_reported(self) -> None:
        # The tiny schedule's min_steps is 1; a non-null terminal makes
        # that a divide-by-zero geometry the engine refuses at boot.
        clone = self._clone_with_schedule("terminal_steps", shift_terminal=0.5)
        problems = validate_bundle_dir(clone)
        self.assertTrue(any("min_steps >= 2" in p for p in problems), problems)
        self.assertFalse(
            any("strictly inside" in p for p in problems), problems
        )

    def test_in_range_shift_terminal_with_two_steps_passes(self) -> None:
        clone = self._clone_with_schedule(
            "terminal_ok", shift_terminal=0.5, min_steps=2
        )
        self.assertEqual(validate_bundle_dir(clone), [])

    def test_fixture_golden_image_is_reproducible(self) -> None:
        # A second export through a fresh session must produce the same
        # golden image bytes — the property the engine byte gate stands on.
        again = Path(self.tmp.name) / "again"
        device = CPU()
        session = InferenceSession(devices=[device])
        export_tiny_bundle(
            again, session, device, device_api="cpu", device_ordinal=0, seed=42
        )
        first = (self.bundle / "fixture" / "golden_image.bin").read_bytes()
        second = (again / "fixture" / "golden_image.bin").read_bytes()
        self.assertEqual(len(first), 4 * 4 * 3)
        self.assertEqual(first, second)

    def test_fixture_manifest_names_its_artifacts(self) -> None:
        fixture = json.loads((self.bundle / FIXTURE_MANIFEST_NAME).read_text())
        self.assertEqual(fixture["seed"], 42)
        self.assertEqual(fixture["num_steps"], 4)
        self.assertLess(len(fixture["token_ids"]), TINY_MAX_PROMPT_TOKENS)
        for key in ("golden_image", "latents_init"):
            self.assertTrue((self.bundle / fixture[key]).is_file(), key)
        latents = np.fromfile(
            self.bundle / fixture["latents_init"], dtype=np.float32
        )
        np.testing.assert_array_equal(
            latents, seeded_normal_latents(42, latents.size)
        )

    def test_stage_hashes_are_real_hashes_of_the_artifacts(self) -> None:
        doc = self.manifest()
        stages = doc["stages"]
        assert isinstance(stages, list)
        for stage in stages:
            self.assertEqual(
                stage["mef_sha256"],
                sha256_file(self.bundle / stage["mef"]),
                stage["name"],
            )


class TinyAvDecodeStubTest(unittest.TestCase):
    """The decode stubs emit the shapes the executor reads; traced only."""

    def outputs(self, stage: str) -> list[tuple[str, tuple[int | str, ...]]]:
        module, input_types, _ = _tiny_av_modules(TINY_AV_DIMS, CPU())[stage]
        sig = graph_signature(module.trace(*input_types).graph)
        return [(o.dtype, o.shape) for o in sig.outputs]

    def test_video_decode_emits_frames_at_the_decoded_size(self) -> None:
        # One window: 17 frames, then the 5-frame tail and closing frames,
        # sized like the prev_tail input.
        size = ("prev_tail_3", "prev_tail_4")
        self.assertEqual(
            self.outputs("vae_decode"),
            [
                ("float32", (1, 3, 17, *size)),
                ("float32", (1, 3, TINY_AV_DIMS.vae_tail_frames, *size)),
                ("float32", (1, 3, TINY_AV_DIMS.vae_tail_frames, *size)),
            ],
        )

    def test_audio_decode_emits_planar_pcm(self) -> None:
        [(dtype, shape)] = self.outputs("audio_vae_decode")
        self.assertEqual(dtype, "float32")
        self.assertEqual(shape[0], TINY_AV_DIMS.audio_channels)
        # latents * samples_per_latent, symbolic in the latent count.
        self.assertEqual(len(shape), 2)
        self.assertIsInstance(shape[1], str)
        self.assertIn("latents_2", str(shape[1]))
        self.assertIn(str(TINY_AV_DIMS.samples_per_latent), str(shape[1]))


# The writer's output for a mesh stage whose graph replicates one weight on
# both ranks, checked in where engine-rt's loader test reads it.
_REPLICATED_EXTERNALS_DIR = Path(
    os.environ.get(
        "REPLICATED_EXTERNALS_DIR",
        "max/mach/crates/engine-rt/tests/testdata/replicated_externals",
    )
)
_REPLICATED_EXTERNALS_FILES = (
    BUNDLE_MANIFEST_NAME,
    *(f"{stage}.weights.safetensors" for stage in H3_STAGE_ORDER),
)


class _NoSession:
    """The capture's session class; the fixture compiles nothing."""

    def compile_reusing_mefs(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("the fixture compiles nothing")

    def init_all(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("the fixture initializes nothing")


def export_replicated_externals(out_dir: Path) -> None:
    """Runs the AV writer on a capture of every H3 stage where the mesh
    ``denoise_compute`` registry holds a replicated weight per rank
    (``w._shard.0``/``w._shard.1``) and one unreplicated weight; the other
    stages are weight-free."""
    out_dir.mkdir(parents=True, exist_ok=True)
    replicated = np.arange(4, dtype=np.float32)
    with StageCapture(
        _NoSession,
        Graph,
        out_dir,
        {stage: stage for stage in H3_STAGE_ORDER},
    ) as capture:
        for stage in H3_STAGE_ORDER:
            mef = out_dir / f"{stage}.mef"
            mef.write_bytes(f"{stage} fixture MEF".encode())
            capture.mefs[stage] = mef
        capture.registries["denoise_compute"] = {
            "w._shard.0": replicated,
            "w._shard.1": replicated.copy(),
            "b": np.ones(2, dtype=np.float32),
        }
        hashes, external_weights = write_av_stage_weights(out_dir, capture)
    build_av_manifest(
        "replicated-externals-fixture",
        H3_DIMS,
        hashes,
        Devices(api="cuda", ordinals=[0, 1]),
        H3_HOST_PLAN,
        placements={"denoise_compute": PLACEMENT_MESH},
        external_weights=external_weights,
    ).write(out_dir)


class ReplicatedExternalsContractTest(unittest.TestCase):
    """The writer keeps the per-rank names a mesh graph looks up while it
    stores the replicated weight once; engine-rt loads the same files
    (``a_writer_emitted_mesh_stage_binds_every_per_rank_name``)."""

    def test_writer_records_per_rank_names_and_stores_one_copy(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_replicated_externals(out)
            doc = json.loads((out / BUNDLE_MANIFEST_NAME).read_text())
            stage = next(
                s for s in doc["stages"] if s["name"] == "denoise_compute"
            )
            self.assertEqual(
                stage["external_weights"], ["w._shard.0", "w._shard.1", "b"]
            )
            weights = (out / stage["weights"]).read_bytes()
            (header_len,) = struct.unpack("<Q", weights[:8])
            header = json.loads(weights[8 : 8 + header_len])
            self.assertEqual(sorted(header), ["b", "w"])

    def test_checked_in_fixture_is_the_writers_output(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_replicated_externals(out)
            for name in _REPLICATED_EXTERNALS_FILES:
                self.assertEqual(
                    (out / name).read_bytes(),
                    (_REPLICATED_EXTERNALS_DIR / name).read_bytes(),
                    f"{name} drifted from the writer; regenerate it by "
                    f"running export_replicated_externals into "
                    f"{_REPLICATED_EXTERNALS_DIR}",
                )


if __name__ == "__main__":
    unittest.main()
