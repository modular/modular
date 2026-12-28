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
"""Stdlib tests for ``diffusion_capture``.

The fake session reproduces the call chains of ``max.engine.InferenceSession``
that the capture relies on: ``load`` -> ``load_all`` ->
``compile_reusing_mefs`` -> ``compile`` and ``init_all`` (graph API), and the
ModuleV3 ``CompiledCallable`` sequence ``compile_reusing_mefs`` -> ``init`` ->
``init_all``. The fake module reproduces ``max.nn.Module.compile``: it stages
a graph under the given name and hands it to ``CompiledCallable``'s sequence.
Runs without the MAX wheel.
"""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from diffusion_capture import StageCapture
from diffusion_manifest import GraphSignature, TensorSignature


class _FakeGraph:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeArtifact:
    def __init__(self, name: str) -> None:
        self.name = name

    def export_mef(self, path: str) -> None:
        Path(path).write_bytes(f"mef:{self.name}".encode())


class _FakeSession:
    def load(
        self,
        model: object,
        *,
        weights_registry: Mapping[str, object] | None = None,
    ) -> object:
        (model_out,) = self.load_all(
            model, weights_registry=weights_registry
        ).values()
        return model_out

    def load_all(
        self,
        model: object,
        *,
        weights_registry: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        compiled = self.compile_reusing_mefs(model)
        return self.init_all(compiled, weights_registry=weights_registry)

    def compile_reusing_mefs(self, model: object) -> _FakeArtifact:
        return self.compile(model)

    def compile(self, model: object) -> _FakeArtifact:
        name = model.name if isinstance(model, _FakeGraph) else str(model)
        return _FakeArtifact(name)

    def init(
        self,
        compiled: _FakeArtifact,
        *,
        weights_registry: Mapping[str, object] | None = None,
    ) -> object:
        (model_out,) = self.init_all(
            compiled, weights_registry=weights_registry
        ).values()
        return model_out

    def init_all(
        self,
        compiled: _FakeArtifact,
        *,
        weights_registry: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        return {compiled.name: ("model", compiled.name)}


def _module_v3_compile(
    session: _FakeSession, graph: _FakeGraph, weights: Mapping[str, object]
) -> object:
    """Mirrors the engine calls ``CompiledCallable.__init__`` makes."""
    artifact = session.compile_reusing_mefs(graph)
    return session.init(artifact, weights_registry=dict(weights))


_ORIGINALS = {
    name: _FakeSession.__dict__[name]
    for name in ("compile_reusing_mefs", "init_all")
}
_STAGES = {"te_graph": "text_encoder", "vae_graph": "vae_decode"}


class StageCaptureTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.out = Path(self._tmp.name)
        self.capture = StageCapture(_FakeSession, _FakeGraph, self.out, _STAGES)

    def tearDown(self) -> None:
        self.capture.restore()
        self._tmp.cleanup()

    def test_stage_path_collision_is_refused(self) -> None:
        self.capture.graph_to_stage = {"te_graph": "same", "vae_graph": "same"}
        _FakeSession().load(_FakeGraph("te_graph"))
        with self.assertRaisesRegex(RuntimeError, "compiled twice"):
            _FakeSession().load(_FakeGraph("vae_graph"))

    def test_exception_restores_patches(self) -> None:
        self.capture.restore()
        with self.assertRaisesRegex(RuntimeError, "component failed"):
            with StageCapture(_FakeSession, _FakeGraph, self.out, _STAGES):
                raise RuntimeError("component failed")
        for name, original in _ORIGINALS.items():
            self.assertIs(_FakeSession.__dict__[name], original)

    def test_graph_api_load_is_captured(self) -> None:
        model = _FakeSession().load(
            _FakeGraph("te_graph"), weights_registry={"w": 1}
        )
        self.assertEqual(model, ("model", "te_graph"))
        mef = self.capture.mefs["te_graph"]
        self.assertEqual(mef, self.out / "text_encoder.mef")
        self.assertEqual(mef.read_bytes(), b"mef:te_graph")
        self.assertEqual(self.capture.registries, {"te_graph": {"w": 1}})

    def test_module_v3_compile_is_captured(self) -> None:
        model = _module_v3_compile(
            _FakeSession(), _FakeGraph("vae_graph"), {"v": 2}
        )
        self.assertEqual(model, ("model", "vae_graph"))
        self.assertEqual(
            self.capture.mefs["vae_graph"], self.out / "vae_decode.mef"
        )
        self.assertEqual(self.capture.registries, {"vae_graph": {"v": 2}})

    def test_both_paths_in_one_export(self) -> None:
        _FakeSession().load(_FakeGraph("te_graph"), weights_registry={"w": 1})
        # A ModuleV3 component without session= uses another session.
        _module_v3_compile(_FakeSession(), _FakeGraph("vae_graph"), {"v": 2})
        self.assertEqual(sorted(self.capture.mefs), sorted(_STAGES))
        self.assertEqual(sorted(self.capture.registries), sorted(_STAGES))

    def test_unmapped_weight_free_graph(self) -> None:
        _FakeSession().load(_FakeGraph("euler_step"))
        _FakeSession().load(_FakeGraph("euler_step"))
        self.assertEqual(self.capture.mefs, {})
        self.assertFalse((self.out / "euler_step.mef").exists())
        self.assertEqual(self.capture.registries, {})

    def test_path_model_is_not_exported(self) -> None:
        _FakeSession().load("prebuilt.mef")
        self.assertEqual(self.capture.mefs, {})

    def test_registry_of_uncaptured_artifact_is_ignored(self) -> None:
        _FakeSession().init_all(_FakeArtifact("x"), weights_registry={"w": 1})
        self.assertEqual(self.capture.registries, {})

    def test_duplicate_graph_name_refused(self) -> None:
        _FakeSession().load(_FakeGraph("te_graph"))
        with self.assertRaisesRegex(RuntimeError, "compiled twice"):
            _FakeSession().load(_FakeGraph("te_graph"))

    def test_restore_uninstalls(self) -> None:
        self.capture.restore()
        for name in ("compile_reusing_mefs", "init_all"):
            self.assertIs(
                _FakeSession.__dict__[name], _ORIGINALS[name], msg=name
            )
        _FakeSession().load(_FakeGraph("te_graph"))
        self.assertEqual(self.capture.mefs, {})


def _describe(graph: object) -> GraphSignature:
    assert isinstance(graph, _FakeGraph)
    return GraphSignature(
        inputs=(TensorSignature(graph.name, (1,), False),), outputs=()
    )


class SignatureCaptureTest(unittest.TestCase):
    def test_signature_recorded_per_exported_graph(self) -> None:
        with TemporaryDirectory() as tmp:
            capture = StageCapture(
                _FakeSession, _FakeGraph, Path(tmp), _STAGES, _describe
            )
            try:
                session = _FakeSession()
                session.load(_FakeGraph("te_graph"))
                _module_v3_compile(session, _FakeGraph("vae_graph"), {})
                session.load("path-model")
            finally:
                capture.restore()
        self.assertEqual(sorted(capture.signatures), ["te_graph", "vae_graph"])
        self.assertEqual(
            capture.signatures["vae_graph"].inputs[0].dtype, "vae_graph"
        )

    def test_no_describer_records_nothing(self) -> None:
        with TemporaryDirectory() as tmp:
            capture = StageCapture(_FakeSession, _FakeGraph, Path(tmp), _STAGES)
            try:
                _FakeSession().load(_FakeGraph("te_graph"))
            finally:
                capture.restore()
        self.assertEqual(capture.signatures, {})
        self.assertIn("te_graph", capture.mefs)


if __name__ == "__main__":
    unittest.main()
