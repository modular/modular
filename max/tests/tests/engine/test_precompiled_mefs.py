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

"""Tests reusing precompiled MEFs across sessions, including the guard.

The point of matching artifacts by path rather than by compile key is that a
divergence is loud, so the mismatch cases matter more here than the happy path:
they are what stops a caller from quietly reverting to compiling.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from max.driver import CPU
from max.dtype import DType
from max.engine import (
    ArtifactBodyMismatch,
    InferenceSession,
    MefStore,
    MissingArtifactError,
)
from max.graph import DeviceRef, Graph, TensorType
from max.nn import Module, module_dataclass
from max.tensor import Tensor, support


def _graph(name: str = "add_one", *, width: int = 4) -> Graph:
    dtype = TensorType(DType.float32, [width], device=DeviceRef.CPU())
    with Graph(name, input_types=[dtype]) as graph:
        graph.output(graph.inputs[0].tensor + 1.0)
    return graph


def _execute(model: Any, width: int = 4) -> np.ndarray:
    outputs = model.execute(np.zeros(width, dtype=np.float32))
    return outputs[0].to_numpy()


def test_exports_then_reuses_without_recompiling(tmp_path: Path) -> None:
    exported = InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(
        _graph()
    )
    np.testing.assert_allclose(_execute(exported), np.ones(4))

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [entry["name"] for entry in manifest["graphs"]] == ["add_one"]
    assert (tmp_path / manifest["graphs"][0]["key"]).is_file()

    reused = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path).load(
        _graph()
    )
    np.testing.assert_allclose(_execute(reused), np.ones(4))


def test_reusing_a_differently_shaped_graph_raises(tmp_path: Path) -> None:
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(
        _graph(width=4)
    )

    # A shape divergence is what a pipeline sizing itself from device memory
    # produces, and it must not be papered over with a stale artifact.
    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    with pytest.raises(RuntimeError, match="no precompiled artifact"):
        session.load(_graph(width=8))


def test_reusing_a_renamed_graph_raises(tmp_path: Path) -> None:
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(
        _graph("add_one")
    )

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    with pytest.raises(RuntimeError, match="no precompiled artifact"):
        session.load(_graph("something_else"))


def test_compiling_a_graph_twice_reuses_one_artifact(tmp_path: Path) -> None:
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(_graph())
    assert len(list(tmp_path.glob("*.mef"))) == 1

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    for _ in range(2):
        np.testing.assert_allclose(_execute(session.load(_graph())), np.ones(4))


def test_a_graph_with_no_artifact_raises(tmp_path: Path) -> None:
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(_graph())

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    session.load(_graph())
    with pytest.raises(MissingArtifactError, match="no precompiled artifact"):
        session.load(_graph("a_graph_that_was_never_exported"))


def test_artifacts_are_matched_regardless_of_order(tmp_path: Path) -> None:
    # The consuming run rarely compiles in the producing run's order -- it may
    # run a subset, or reach the same graphs by another path.
    exporting = InferenceSession(devices=[CPU()], export_mefs=tmp_path)
    exporting.load(_graph("first"))
    exporting.load(_graph("second", width=8))

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    np.testing.assert_allclose(
        _execute(session.load(_graph("second", width=8)), width=8),
        np.ones(8),
    )
    np.testing.assert_allclose(
        _execute(session.load(_graph("first"))), np.ones(4)
    )


def test_same_name_different_shapes_get_their_own_artifacts(
    tmp_path: Path,
) -> None:
    # What `Module.compile` produces: it names every graph after the module
    # class, so one model compiled at several shapes shares one name.
    exporting = InferenceSession(devices=[CPU()], export_mefs=tmp_path)
    exporting.load(_graph("shared", width=4))
    exporting.load(_graph("shared", width=8))
    assert len(list(tmp_path.glob("*.mef"))) == 2

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    np.testing.assert_allclose(
        _execute(session.load(_graph("shared", width=8)), width=8),
        np.ones(8),
    )


def test_reusing_a_directory_with_no_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no manifest\.json"):
        InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)


def test_exporting_and_reusing_at_once_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at most one of"):
        InferenceSession(
            devices=[CPU()],
            precompiled_mefs=tmp_path,
            export_mefs=tmp_path,
        )


def test_is_inert_by_default() -> None:
    model = InferenceSession(devices=[CPU()]).load(_graph())
    np.testing.assert_allclose(_execute(model), np.ones(4))


def _linear() -> Module[[Tensor], Tensor]:
    """A one-op ModuleV3 model, pinned to CPU as the rest of this file is."""

    @module_dataclass
    class Linear(Module[[Tensor], Tensor]):
        weight: Tensor

        def forward(self, x: Tensor) -> Tensor:
            return x @ self.weight.T

    module = Linear(
        weight=Tensor.zeros([4, 4], dtype=DType.float32, device=CPU())
    )
    module.to(CPU())
    return module


def _module_input(rows: int = 4) -> Tensor:
    return Tensor.zeros([rows, 4], dtype=DType.float32, device=CPU())


def _module_input_type(rows: int = 4) -> TensorType:
    return TensorType(DType.float32, [rows, 4], device=DeviceRef.CPU())


def test_module_exports_then_reuses_without_recompiling(
    tmp_path: Path,
) -> None:
    # Module.compile keeps the artifact and the plumbing it derived rather than
    # handing the graph to `load`, so it needs its own coverage: without the
    # store wired into that path the export below writes nothing.
    with support.set_export_mefs(tmp_path):
        exported = _linear().compile(_module_input_type())
        expected = exported(_module_input()).to_numpy()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["graphs"]) == 1
    assert (tmp_path / manifest["graphs"][0]["key"]).is_file()

    with support.set_precompiled_mefs(tmp_path):
        reused = _linear().compile(_module_input_type())
        np.testing.assert_allclose(reused(_module_input()).to_numpy(), expected)


def test_module_reusing_a_differently_shaped_graph_raises(
    tmp_path: Path,
) -> None:
    with support.set_export_mefs(tmp_path):
        _linear().compile(_module_input_type())

    with support.set_precompiled_mefs(tmp_path):
        with pytest.raises(RuntimeError, match="no precompiled artifact"):
            _linear().compile(_module_input_type(rows=8))


def test_setting_mef_dirs_is_undone_on_scope_exit(tmp_path: Path) -> None:
    with support.set_export_mefs(tmp_path):
        _linear().compile(_module_input_type())
    recorded = json.loads((tmp_path / "manifest.json").read_text())["graphs"]

    # Back outside the scope the session records nothing, so the manifest is
    # unchanged by a further compile.
    _linear().compile(_module_input_type())
    after = json.loads((tmp_path / "manifest.json").read_text())["graphs"]
    assert after == recorded


def test_module_compiles_in_the_given_session(tmp_path: Path) -> None:
    # A pipeline configures its own session's MEF directories, not the
    # process-wide ones, so the store must come from the session passed in.
    exporting = InferenceSession(devices=[CPU()], export_mefs=tmp_path)
    exported = _linear().compile(
        _module_input_type(), session=exporting, name="linear"
    )
    expected = exported(_module_input()).to_numpy()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [entry["name"] for entry in manifest["graphs"]] == ["linear"]

    reusing = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    reused = _linear().compile(
        _module_input_type(), session=reusing, name="linear"
    )
    np.testing.assert_allclose(reused(_module_input()).to_numpy(), expected)


def test_module_trace_takes_a_name() -> None:
    assert _linear().trace(_module_input_type(), name="linear").graph.name == (
        "linear"
    )


def _graph_adding(name: str, addend: float, *, width: int = 4) -> Graph:
    """A graph whose name and signature say nothing about what it computes."""
    dtype = TensorType(DType.float32, [width], device=DeviceRef.CPU())
    with Graph(name, input_types=[dtype]) as graph:
        graph.output(graph.inputs[0].tensor + addend)
    return graph


def test_exporting_one_graph_twice_is_allowed(tmp_path: Path) -> None:
    # The other side of the collision guard: re-exporting a graph rewrites
    # bytes that describe the same computation, which is what a caller reaching
    # the same graph twice does and must keep being allowed to do.
    session = InferenceSession(devices=[CPU()], export_mefs=tmp_path)
    session.load(_graph_adding("repeated", 1.0))
    session.load(_graph_adding("repeated", 1.0))

    assert len(list(tmp_path.glob("*.mef"))) == 1


def test_exporting_two_graphs_under_one_name_raises(tmp_path: Path) -> None:
    # Nothing makes a graph's name unique, so a name and signature can describe
    # two different computations. Matching them by that pair would hand the
    # consumer whichever artifact was written last -- silently the wrong one, on
    # a path whose whole purpose is to avoid recompiling. Refuse instead, and
    # let the caller tell them apart by naming them differently.
    session = InferenceSession(devices=[CPU()], export_mefs=tmp_path)
    session.load(_graph_adding("collide", 1.0))

    with pytest.raises(RuntimeError, match="already exported"):
        session.load(_graph_adding("collide", 2.0))


def test_reuses_artifacts_split_across_directories(tmp_path: Path) -> None:
    # What a fragmented producer leaves behind: one directory per build action,
    # each with its own manifest. Nothing merges them.
    first, second = tmp_path / "a", tmp_path / "b"
    InferenceSession(devices=[CPU()], export_mefs=first).load(_graph("first"))
    InferenceSession(devices=[CPU()], export_mefs=second).load(
        _graph("second", width=8)
    )

    session = InferenceSession(
        devices=[CPU()], precompiled_mefs=[first, second]
    )
    np.testing.assert_allclose(
        _execute(session.load(_graph("second", width=8)), width=8), np.ones(8)
    )
    np.testing.assert_allclose(
        _execute(session.load(_graph("first"))), np.ones(4)
    )


def test_naming_no_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one directory"):
        InferenceSession(devices=[CPU()], precompiled_mefs=[])


def test_reusing_colliding_artifacts_from_two_directories_raises(
    tmp_path: Path,
) -> None:
    # The same-name collision the exporting session refuses, but split across
    # the per-action directories a fragmented producer leaves behind: neither
    # export sees the other, so the clash only becomes visible when the
    # manifests are unioned. Picking one silently would hand a graph the other
    # graph's code.
    first, second = tmp_path / "a", tmp_path / "b"
    InferenceSession(devices=[CPU()], export_mefs=first).load(
        _graph_adding("collide", 1.0)
    )
    InferenceSession(devices=[CPU()], export_mefs=second).load(
        _graph_adding("collide", 2.0)
    )

    with pytest.raises(RuntimeError, match="disagree on their"):
        InferenceSession(devices=[CPU()], precompiled_mefs=[first, second])


def test_one_graph_exported_to_two_directories_is_allowed(
    tmp_path: Path,
) -> None:
    # Two build actions that both reach the same graph agree about it, so the
    # union has nothing to disambiguate and the duplicate is just a duplicate.
    first, second = tmp_path / "a", tmp_path / "b"
    for directory in (first, second):
        InferenceSession(devices=[CPU()], export_mefs=directory).load(
            _graph_adding("shared", 1.0)
        )

    session = InferenceSession(
        devices=[CPU()], precompiled_mefs=[first, second]
    )
    np.testing.assert_allclose(
        _execute(session.load(_graph_adding("shared", 1.0))), np.ones(4)
    )


def test_a_manifest_from_before_the_identity_was_recorded_raises(
    tmp_path: Path, _no_default_store: None
) -> None:
    # Artifacts outlive the run that wrote them: a manifest from before the
    # compiler recorded what an artifact holds cannot be checked, so a
    # verifying store reports rather than trusting it.
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(_graph())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "graphs": [
                    {
                        key: value
                        for key, value in entry.items()
                        if key != "digest"
                    }
                    for entry in json.loads(manifest.read_text())["graphs"]
                ]
            }
        )
    )

    with pytest.raises(RuntimeError, match="predates recorded digests"):
        InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path).load(
            _graph()
        )

    # A caller that accepts what the record does not say can still reuse it.
    InferenceSession.default_mef_store = MefStore.for_import(
        tmp_path, verify_body=False
    )
    np.testing.assert_allclose(
        _execute(InferenceSession(devices=[CPU()]).load(_graph())), np.ones(4)
    )


def _numbered_key() -> Callable[[Graph], str]:
    """Returns a key naming each graph by the order it was claimed in.

    Stands in for a caller that knows which unit of work is compiling: it can
    tell apart two graphs that a name and a signature cannot, so it names their
    artifacts apart.
    """
    claimed = itertools.count()

    def key(graph: Graph) -> str:
        return f"{graph.name}-{next(claimed)}.mef"

    return key


@pytest.fixture
def _no_default_store() -> Iterator[None]:
    """Leaves the process without an installed store, whatever a test set."""
    previous = InferenceSession.default_mef_store
    InferenceSession.default_mef_store = None
    try:
        yield
    finally:
        InferenceSession.default_mef_store = previous


def test_default_store_is_used_by_sessions_without_their_own(
    tmp_path: Path, _no_default_store: None
) -> None:
    # The case the process-wide store exists for: the code being recorded
    # builds its own sessions, so there is nowhere to pass a store in.
    InferenceSession.default_mef_store = MefStore.for_export(tmp_path)
    InferenceSession(devices=[CPU()]).load(_graph())
    assert len(list(tmp_path.glob("*.mef"))) == 1

    InferenceSession.default_mef_store = MefStore.for_import(tmp_path)
    np.testing.assert_allclose(
        _execute(InferenceSession(devices=[CPU()]).load(_graph())), np.ones(4)
    )


def test_explicit_store_wins_over_default(
    tmp_path: Path, _no_default_store: None
) -> None:
    explicit, installed = tmp_path / "explicit", tmp_path / "installed"
    InferenceSession.default_mef_store = MefStore.for_export(installed)
    InferenceSession(devices=[CPU()], export_mefs=explicit).load(_graph())

    assert len(list(explicit.glob("*.mef"))) == 1
    assert not list(installed.glob("*.mef"))


def test_a_custom_key_names_the_artifacts(
    tmp_path: Path, _no_default_store: None
) -> None:
    # The case the default key cannot serve: a caller looping over variants of
    # one generically named graph, where nothing differs but what they compute.
    # Installing the store is how a custom key reaches a session, since the
    # session's own argument is a directory.
    InferenceSession.default_mef_store = MefStore.for_export(
        tmp_path, key=_numbered_key()
    )
    exporting = InferenceSession(devices=[CPU()])
    exporting.load(_graph_adding("g", 1.0))
    exporting.load(_graph_adding("g", 2.0))
    assert sorted(path.name for path in tmp_path.glob("*.mef")) == [
        "g-0.mef",
        "g-1.mef",
    ]

    InferenceSession.default_mef_store = MefStore.for_import(
        tmp_path, key=_numbered_key()
    )
    reusing = InferenceSession(devices=[CPU()])
    np.testing.assert_allclose(
        _execute(reusing.load(_graph_adding("g", 1.0))), np.ones(4)
    )
    np.testing.assert_allclose(
        _execute(reusing.load(_graph_adding("g", 2.0))), np.full(4, 2.0)
    )


def test_verify_body_reports_a_diverging_graph(
    tmp_path: Path, _no_default_store: None
) -> None:
    InferenceSession.default_mef_store = MefStore.for_export(
        tmp_path, key=_numbered_key()
    )
    InferenceSession(devices=[CPU()]).load(_graph_adding("g", 1.0))

    InferenceSession.default_mef_store = MefStore.for_import(
        tmp_path, key=_numbered_key(), verify_body=True
    )
    with pytest.raises(ArtifactBodyMismatch, match="different program"):
        InferenceSession(devices=[CPU()]).load(_graph_adding("g", 2.0))


def test_the_body_is_verified_through_the_public_constructor(
    tmp_path: Path,
) -> None:
    # The repro this guard exists for: export, edit the graph so its name and
    # signature still match, reuse. The artifact answers for the old program
    # unless it is checked, so it is checked by default.
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(
        _graph_adding("g", 1.0)
    )

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    with pytest.raises(ArtifactBodyMismatch, match="different program"):
        session.load(_graph_adding("g", 2.0))


def test_a_caller_may_choose_not_to_verify(
    tmp_path: Path, _no_default_store: None
) -> None:
    # The escape hatch for a caller that knowingly builds different graphs than
    # it recorded -- a harness compiling under virtual devices, say. The cost
    # is the old behaviour: the artifact answers, and it is its own answer.
    InferenceSession.default_mef_store = MefStore.for_export(
        tmp_path, key=_numbered_key()
    )
    InferenceSession(devices=[CPU()]).load(_graph_adding("g", 1.0))

    InferenceSession.default_mef_store = MefStore.for_import(
        tmp_path, key=_numbered_key(), verify_body=False
    )
    reused = InferenceSession(devices=[CPU()]).load(_graph_adding("g", 2.0))
    np.testing.assert_allclose(_execute(reused), np.ones(4))


def test_the_public_constructor_can_skip_the_check(tmp_path: Path) -> None:
    # The pipeline's `--no-precompiled-mefs-verify-body` reaches this. It is
    # for a split whose two sides knowingly build different graphs.
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(
        _graph_adding("g", 1.0)
    )

    session = InferenceSession(
        devices=[CPU()], precompiled_mefs=tmp_path, verify_body=False
    )
    reused = session.load(_graph_adding("g", 2.0))
    np.testing.assert_allclose(_execute(reused), np.ones(4))


def test_editing_a_kernel_library_changes_the_digest(tmp_path: Path) -> None:
    # A custom op's source is not part of the graph text, and the artifact
    # embeds the kernels compiled from it. Recording only the library's path
    # would let an edit run the old kernels; the store digests its contents.
    #
    # A digest, not a load: the bytes below are not a package a compile could
    # read, so this asks the digest the question the load would ask it.
    library = tmp_path / "ops.mojoc"
    library.write_bytes(b"the first kernels")
    session = InferenceSession(devices=[CPU()], custom_extensions=[library])
    graph = _graph()
    before = session._mef_digest(graph, [library], False)

    library.write_bytes(b"the edited kernels")
    after = session._mef_digest(graph, [library], False)

    assert before != after


@pytest.mark.parametrize(
    ("tile_based_fusion", "k_major_matmul_weights"),
    [(True, True), (False, False)],
)
def test_reusing_an_artifact_built_with_other_options_raises(
    tmp_path: Path, tile_based_fusion: bool, k_major_matmul_weights: bool
) -> None:
    # A compile option changes the kernels or the weight layouts, and an
    # artifact cannot be recompiled under it: the program it holds is the one
    # it was built with.
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(_graph())

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    with pytest.raises(ArtifactBodyMismatch, match="different program"):
        session.load(
            _graph(),
            tile_based_fusion=tile_based_fusion,
            k_major_matmul_weights=k_major_matmul_weights,
        )


def test_an_artifact_recorded_under_another_digest_raises(
    tmp_path: Path,
) -> None:
    # What a different MAX build, a different device or a different option
    # looks like from here: the name and signature match, the digest does not.
    InferenceSession(devices=[CPU()], export_mefs=tmp_path).load(_graph())
    manifest = tmp_path / "manifest.json"
    recorded = json.loads(manifest.read_text())
    recorded["graphs"][0]["digest"] = "not-this-program"
    manifest.write_text(json.dumps(recorded))

    session = InferenceSession(devices=[CPU()], precompiled_mefs=tmp_path)
    with pytest.raises(ArtifactBodyMismatch, match="different program"):
        session.load(_graph())


def test_a_key_that_declines_compiles_in_process(
    tmp_path: Path, _no_default_store: None
) -> None:
    # How a caller says the installed store has nothing to say about this
    # graph. Looking it up anyway would only manufacture a miss.
    def decline(graph: Graph) -> str | None:
        return None

    InferenceSession.default_mef_store = MefStore.for_import(
        _exported(tmp_path), key=decline
    )
    np.testing.assert_allclose(
        _execute(InferenceSession(devices=[CPU()]).load(_graph("unseen"))),
        np.ones(4),
    )


def test_default_store_is_consulted_at_compile_time(
    tmp_path: Path, _no_default_store: None
) -> None:
    # A session built before the store is installed still reaches it: the
    # harness that installs one cannot always get ahead of the code it records.
    session = InferenceSession(devices=[CPU()])
    InferenceSession.default_mef_store = MefStore.for_export(tmp_path)
    session.load(_graph())

    assert len(list(tmp_path.glob("*.mef"))) == 1


def _exported(directory: Path) -> Path:
    """Returns ``directory``, holding one recorded artifact of ``_graph()``."""
    InferenceSession(devices=[CPU()], export_mefs=directory).load(_graph())
    return directory


def _export_named(directory: Path, name: str) -> None:
    """Exports ``_graph()`` into ``directory`` as an artifact called ``name``."""
    store = MefStore.for_export(directory)
    compiled = InferenceSession(devices=[CPU()]).compile(_graph())
    compiled.export_mef(store.claim_export_artifact(name))
    store.write_manifest()


def test_a_named_artifact_is_found_by_its_name(tmp_path: Path) -> None:
    # What a module compiled as one artifact needs: no graph claims it, so the
    # caller's name is how the reader finds it again.
    _export_named(tmp_path, "sweep_cpu.mef")

    path = MefStore.for_import(tmp_path).artifact("sweep_cpu.mef")
    model = InferenceSession(devices=[CPU()]).load(path)
    np.testing.assert_allclose(_execute(model), np.ones(4))


def test_a_named_artifact_nobody_recorded_raises(tmp_path: Path) -> None:
    _export_named(tmp_path, "sweep_cpu.mef")

    with pytest.raises(MissingArtifactError, match=r"'sweep_gpu_0\.mef'"):
        MefStore.for_import(tmp_path).artifact("sweep_gpu_0.mef")


def test_named_artifacts_are_found_across_directories(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    _export_named(first, "first.mef")
    _export_named(second, "second.mef")

    store = MefStore.for_import([first, second])
    assert store.artifact("first.mef") == first / "first.mef"
    assert store.artifact("second.mef") == second / "second.mef"


def test_one_name_in_two_directories_raises(tmp_path: Path) -> None:
    # Unlike a graph's artifact, nothing records what a named one holds, so a
    # name both directories claim cannot be resolved by comparing them.
    first, second = tmp_path / "a", tmp_path / "b"
    _export_named(first, "sweep_cpu.mef")
    _export_named(second, "sweep_cpu.mef")

    with pytest.raises(RuntimeError, match="both recorded as"):
        MefStore.for_import([first, second])


def test_a_name_cannot_also_be_a_graphs_artifact(tmp_path: Path) -> None:
    store = MefStore.for_export(tmp_path)
    taken = store.claim_export(_graph(), digest="0" * 43).name

    with pytest.raises(ValueError, match="already a graph's artifact"):
        store.claim_export_artifact(taken)


def _recording_compiles(
    monkeypatch: pytest.MonkeyPatch,
    before_compiling: Callable[[], None] = lambda: None,
) -> list[object]:
    """Records what each :meth:`InferenceSession.compile` compiles from."""
    compiled_from: list[object] = []
    compile = InferenceSession.compile

    def recording(session: InferenceSession, model: Any, **kwargs: Any) -> Any:
        compiled_from.append(model)
        if isinstance(model, Graph):
            before_compiling()
        return compile(session, model, **kwargs)

    monkeypatch.setattr(InferenceSession, "compile", recording)
    return compiled_from


def test_a_caching_store_compiles_each_program_once(
    tmp_path: Path, _no_default_store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiled_from = _recording_compiles(monkeypatch)
    InferenceSession.default_mef_store = MefStore.for_cache(tmp_path)
    first = InferenceSession(devices=[CPU()]).compile_reusing_mefs(_graph())
    again = InferenceSession(devices=[CPU()]).compile_reusing_mefs(_graph())
    assert again is first
    (artifact,) = tmp_path.glob("*.mef")

    # Another process's store over the same directory, as a helper's is.
    InferenceSession.default_mef_store = MefStore.for_cache(tmp_path)
    session = InferenceSession(devices=[CPU()])
    reused = session.load(_graph())
    other = session.load(_graph_adding("g", 2.0))

    assert [isinstance(model, Graph) for model in compiled_from] == [
        True,
        False,
        True,
    ]
    assert compiled_from[1] == artifact
    assert len(list(tmp_path.glob("*.mef"))) == 2
    np.testing.assert_allclose(_execute(reused), np.ones(4))
    np.testing.assert_allclose(_execute(other), np.full(4, 2.0))


_LOADING = """
import sys

import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.engine import InferenceSession, MefStore
from max.graph import DeviceRef, Graph, TensorType

InferenceSession.default_mef_store = MefStore.for_cache(sys.argv[1])
dtype = TensorType(DType.float32, [4], device=DeviceRef.CPU())
with Graph("add_one", input_types=[dtype]) as graph:
    graph.output(graph.inputs[0].tensor + 1.0)
print("loading", flush=True)
model = InferenceSession(devices=[CPU()]).load(graph)
(result,) = model.execute(np.zeros(4, dtype=np.float32))
sys.exit(0 if np.array_equal(result.to_numpy(), np.ones(4)) else 1)
"""


def test_a_process_loading_a_program_being_compiled_waits_for_it(
    tmp_path: Path, _no_default_store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
    }
    waiter = subprocess.Popen(
        [sys.executable, "-c", _LOADING, str(tmp_path)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )

    def wait_for_the_waiter() -> None:
        # The waiter reaches the lock this process holds, and stays there.
        assert waiter.stdout is not None
        assert waiter.stdout.readline().strip() == "loading"
        time.sleep(2)
        assert waiter.poll() is None

    _recording_compiles(monkeypatch, wait_for_the_waiter)
    InferenceSession.default_mef_store = MefStore.for_cache(tmp_path)
    InferenceSession(devices=[CPU()]).load(_graph())
    (artifact,) = tmp_path.glob("*.mef")
    written = artifact.stat().st_ino

    assert waiter.wait(timeout=120) == 0
    # A waiter that compiled would have renamed its own artifact into place.
    assert artifact.stat().st_ino == written
    assert len(list(tmp_path.glob("*.mef"))) == 1


def test_only_a_caching_store_compiles_cached_artifacts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only a caching store"):
        MefStore.for_export(tmp_path).compile_cached(
            "a program", load=_never, compile=_never
        )


def _never(*args: object) -> Any:
    raise AssertionError("not reached")
