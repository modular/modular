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
"""Tests for building a CompiledCallable from a compiled graph and for its
artifact serialization."""

from __future__ import annotations

import dataclasses
from collections import OrderedDict, namedtuple
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from max import tree
from max._artifact.value_types import (
    ArtifactError,
    ArtifactFile,
    ArtifactType,
    treedef_from_json,
    treedef_to_json,
)
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType
from max.nn.legacy.graph_groups import GraphGroup
from max.tensor import Tensor
from max.tensor.compilation import (
    CompiledCallable,
    LayoutTree,
    SignalBuffers,
    Signature,
    _with_signal_inputs,
    compile,
    stage,
)
from max.tensor.sharding import (
    BufferLayout,
    DeviceMapping,
    DeviceMesh,
    Partial,
    Sharded,
    TensorLayout,
)
from max.tensor.sharding.types import as_layout

X = TensorType(DType.float32, ["batch", 4], device=DeviceRef.CPU())


class _Pair(GraphGroup[str, int]):
    """A kinded group of ints, standing in for a graph's named outputs."""

    kind = "_test_pair"


def _scale(x: Tensor) -> Tensor:
    return x * 2


def _graph(name: str, factor: float) -> Graph:
    with Graph(name, input_types=[X]) as g:
        (x,) = g.inputs
        g.output(x.tensor * factor)
    return g


@pytest.fixture(scope="module")
def session() -> InferenceSession:
    return InferenceSession(devices=[CPU()])


def _wrap(
    session: InferenceSession, graph: Graph
) -> CompiledCallable[..., Any]:
    output_types = graph.output_types
    compiled = session.compile(graph)
    in_layouts = [as_layout(X)]
    out_layouts = [as_layout(t) for t in output_types]
    _, in_tree = tree.flatten((tuple(in_layouts), {}), leaf=TensorLayout)
    _, out_tree = tree.flatten(tuple(out_layouts), leaf=TensorLayout)
    signature = Signature(
        LayoutTree(tuple(in_layouts), in_tree),
        LayoutTree(tuple(out_layouts), out_tree),
    )
    return CompiledCallable(signature, compiled, session.init(compiled))


def _serialize(
    compiled: CompiledCallable[..., Any], root: Path
) -> Mapping[str, ArtifactType]:
    """Writes the files a serialized callable references, as the artifact
    writer does, and returns the value the reader hands back."""
    value = dict(compiled.__serialize__())
    mef = value["mef"]
    assert isinstance(mef, ArtifactFile)
    dest = root / mef.name
    mef.write_to(dest)
    value["mef"] = ArtifactFile(mef.name, dest)
    return value


def _ones() -> Tensor:
    return Tensor(storage=Buffer.from_numpy(np.ones((2, 4), np.float32)))


def test_a_wrapped_graph_runs_like_a_staged_graph(
    session: InferenceSession,
) -> None:
    run = _wrap(session, _graph("scale", 3.0))
    (out,) = run(_ones())
    np.testing.assert_allclose(out.to_numpy(), np.full((2, 4), 3.0))
    (raw,) = run.execute_raw(Buffer.from_numpy(np.ones((2, 4), np.float32)))
    np.testing.assert_allclose(raw.to_numpy(), np.full((2, 4), 3.0))


def test_round_trip(tmp_path: Path, session: InferenceSession) -> None:
    run = _wrap(session, _graph("scale", 3.0))
    value = _serialize(run, tmp_path)
    assert set(value) == {
        "mef",
        "in_layouts",
        "in_tree",
        "out_layouts",
        "out_tree",
    }
    loaded: CompiledCallable[..., Any] = CompiledCallable.__deserialize__(value)
    assert loaded.in_layouts == run.in_layouts
    assert loaded.in_tree == run.in_tree
    assert loaded.out_layouts == run.out_layouts
    assert loaded.out_tree == run.out_tree
    assert set(loaded.__serialize__()) == set(value)
    with pytest.raises(RuntimeError, match="not initialized"):
        loaded(_ones())
    loaded.export_mef(tmp_path / "copy.mef")
    assert (tmp_path / "copy.mef").read_bytes() == (
        tmp_path / "model.mef"
    ).read_bytes()


def test_staged_graph_round_trip(tmp_path: Path) -> None:
    run = compile(_scale)(TensorLayout(DType.float32, [3], CPU()))
    loaded: CompiledCallable[..., Any] = CompiledCallable.__deserialize__(
        _serialize(run, tmp_path)
    )
    assert loaded.in_layouts == run.in_layouts
    assert loaded.out_tree == run.out_tree


_MESH = DeviceMesh((CPU(), CPU()), (2,), ("tp",))


@pytest.mark.parametrize(
    "layout",
    [
        as_layout(BufferType(DType.int32, ["n"], DeviceRef.CPU())),
        TensorLayout(
            DType.bfloat16, ["seq", 8], DeviceMapping.replicated(_MESH)
        ),
        TensorLayout(
            DType.float32, [4, "hidden"], DeviceMapping(_MESH, (Sharded(0),))
        ),
        BufferLayout(DType.float32, [4], DeviceMapping(_MESH, (Partial(),))),
    ],
)
def test_layouts_round_trip(
    tmp_path: Path, session: InferenceSession, layout: TensorLayout
) -> None:
    compiled = session.compile(_graph("scale", 3.0))
    _, in_tree = tree.flatten(((layout,), {}), leaf=TensorLayout)
    _, out_tree = tree.flatten((layout,), leaf=TensorLayout)
    run: CompiledCallable[..., Any] = CompiledCallable(
        Signature(
            LayoutTree((layout,), in_tree), LayoutTree((layout,), out_tree)
        ),
        compiled,
        None,
    )
    loaded: CompiledCallable[..., Any] = CompiledCallable.__deserialize__(
        _serialize(run, tmp_path)
    )
    assert loaded.in_layouts == [layout]
    assert type(loaded.in_layouts[0]) is type(layout)
    assert loaded.out_layouts == [layout]


def test_a_sharded_layout_records_its_mesh(
    tmp_path: Path, session: InferenceSession
) -> None:
    layout = TensorLayout(
        DType.float32, [4, "hidden"], DeviceMapping(_MESH, (Sharded(0),))
    )
    compiled = session.compile(_graph("scale", 3.0))
    _, in_tree = tree.flatten(((layout,), {}), leaf=TensorLayout)
    run: CompiledCallable[..., Any] = CompiledCallable(
        Signature(
            LayoutTree((layout,), in_tree), LayoutTree((), tree.flatten(())[1])
        ),
        compiled,
        None,
    )
    layouts = _serialize(run, tmp_path)["in_layouts"]
    assert isinstance(layouts, list)
    (encoded,) = layouts
    assert isinstance(encoded, Mapping)
    assert encoded["mesh"] == {
        "devices": [{"type": "cpu", "id": 0}, {"type": "cpu", "id": 0}],
        "shape": [2],
        "axis_names": ["tp"],
    }
    assert encoded["placements"] == [{"type": "sharded", "axis": 0}]


@pytest.mark.parametrize(
    "value",
    [
        ((1, [2, {"a": 3}]), {"gain": 0.5, "flag": True, "none": None}),
        [],
        {"x": "static"},
        OrderedDict(b=1, a=[2, 3]),
        [_Pair(logits=1, offsets=2)],
    ],
)
def test_treedef_json_round_trip(value: Any) -> None:
    _, treedef = tree.flatten(value, leaf=int)
    assert treedef_from_json(treedef_to_json(treedef)) == treedef


def test_signature_json_round_trip() -> None:
    staged = stage(_scale)(TensorLayout(DType.float32, ["batch", 4], CPU()))
    signature = staged.signature
    assert signature.signals is None
    assert Signature.__deserialize__(signature.__serialize__()) == signature
    with_signals = dataclasses.replace(
        signature, signals=SignalBuffers((DeviceRef.GPU(1),), 2)
    )
    restored = Signature.__deserialize__(with_signals.__serialize__())
    assert restored == with_signals


def test_signal_buffers_off_gpu_do_not_serialize() -> None:
    with pytest.raises(ValueError, match="only GPU signal buffers"):
        SignalBuffers((DeviceRef.CPU(),), 0).__serialize__()


def _signature_of(
    layouts: list[TensorLayout],
    in_value: Any,
    out_value: Any,
    signals: SignalBuffers | None = None,
) -> Signature:
    _, in_tree = tree.flatten(in_value, leaf=TensorLayout)
    _, out_tree = tree.flatten(out_value, leaf=TensorLayout)
    return Signature(
        LayoutTree(tuple(layouts), in_tree),
        LayoutTree(tuple(layouts), out_tree),
        signals,
    )


def test_a_callable_from_a_staged_signature_runs_like_the_staged_graph(
    session: InferenceSession,
) -> None:
    staged = stage(_scale)(TensorLayout(DType.float32, [2, 4], CPU()))
    artifact = session.compile(staged.graph)
    run: CompiledCallable[..., Any] = CompiledCallable(
        staged.signature, artifact, session.init(artifact)
    )
    assert run.signature == staged.signature
    np.testing.assert_allclose(run(_ones()).to_numpy(), np.full((2, 4), 2.0))


@tree.dataclass
class _Unkinded:
    x: int


def test_treedef_json_rejects_what_json_cannot_hold() -> None:
    point = namedtuple("point", ["x"])
    for value in [point(1), _Unkinded(1), {1: 1}, (object(),)]:
        _, treedef = tree.flatten(value, leaf=int)
        with pytest.raises(ArtifactError):
            treedef_to_json(treedef)


def test_malformed_section_is_rejected(tmp_path: Path) -> None:
    mef = ArtifactFile("model.mef", tmp_path / "model.mef")
    with pytest.raises(ArtifactError, match="mef is malformed"):
        CompiledCallable.__deserialize__({"mef": "model.mef"})
    with pytest.raises(ArtifactError, match="in_layouts is malformed"):
        CompiledCallable.__deserialize__({"mef": mef, "in_layouts": {}})


def test_malformed_layout_names_its_index(tmp_path: Path) -> None:
    good: dict[str, ArtifactType] = {
        "buffer": False,
        "dtype": "float32",
        "shape": [4],
        "mesh": {
            "devices": [{"type": "cpu", "id": 0}],
            "shape": [1],
            "axis_names": ["_"],
        },
        "placements": [{"type": "replicated"}],
    }
    bad: dict[str, ArtifactType] = {
        **good,
        "placements": [{"type": "scattered"}],
    }
    with pytest.raises(
        ArtifactError,
        match=r"in_layouts\[1\] is malformed: unknown placement 'scattered'",
    ):
        CompiledCallable.__deserialize__(
            {
                "mef": ArtifactFile("model.mef", tmp_path / "model.mef"),
                "in_layouts": [good, bad],
            }
        )
    missing: dict[str, ArtifactType] = {
        key: v for key, v in good.items() if key != "mesh"
    }
    with pytest.raises(
        ArtifactError, match=r"in_layouts\[0\] is malformed: missing field"
    ):
        CompiledCallable.__deserialize__(
            {
                "mef": ArtifactFile("model.mef", tmp_path / "model.mef"),
                "in_layouts": [missing],
            }
        )


def test_malformed_tree_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(
        ArtifactError,
        match="in_tree is malformed: unknown tree structure kind 'nope'",
    ):
        CompiledCallable.__deserialize__(
            {
                "mef": ArtifactFile("model.mef", tmp_path / "model.mef"),
                "in_layouts": [],
                "in_tree": {"kind": "nope"},
            }
        )


@pytest.mark.parametrize(
    "signals",
    [
        {"gpu_ids": [0], "index": True},
        {"gpu_ids": [True], "index": 0},
        {"gpu_ids": ["gpu"], "index": 0},
        {"gpu_ids": 0, "index": 0},
        {"gpu_ids": [0]},
        {"gpu_ids": [0], "index": 0, "kind": "tp"},
    ],
)
def test_malformed_signal_buffers_raise_artifact_error(
    signals: dict[str, Any],
) -> None:
    layout = TensorLayout(DType.float32, [4], CPU())
    value = _signature_of([layout], ((layout,), {}), (layout,)).__serialize__()
    with pytest.raises(ArtifactError):
        Signature.__deserialize__({**value, "signals": signals})


class _Signals(GraphGroup[str, tuple[TensorLayout, ...]]):
    """Stands in for the serving engine's allreduce signal group."""

    kind = "_test_signals"


class _Inputs(GraphGroup[str, Any]):
    """Stands in for a decoder's named input tree."""

    kind = "_test_inputs"


def _cpu(name: str) -> TensorLayout:
    return TensorLayout(DType.int64, [name], DeviceRef.CPU())


_SIGNALS = _Signals(
    signal=(
        BufferLayout(DType.uint8, [64], DeviceRef.CPU()),
        BufferLayout(DType.uint8, [64], DeviceRef.CPU()),
    )
)


def _call(*args: Any) -> tuple[list[TensorLayout], tree.TreeDef]:
    return tree.flatten((args, {}), leaf=TensorLayout)


def _signature_with_signals(
    args: tuple[Any, ...], at: int | None
) -> tuple[list[TensorLayout], Any]:
    layouts, treedef = _with_signal_inputs(*_call(*args), _SIGNALS, at)
    rebuilt, _ = tree.unflatten(treedef, layouts)
    return layouts, rebuilt


@pytest.mark.parametrize(
    ("at", "keys"),
    [
        (None, ["tokens", "offsets", "kv", "signals"]),
        (2, ["tokens", "offsets", "signals", "kv"]),
        (0, ["signals", "tokens", "offsets", "kv"]),
    ],
)
def test_signals_join_a_named_root_where_the_graph_takes_them(
    at: int | None, keys: list[str]
) -> None:
    root = _Inputs(tokens=_cpu("a"), offsets=_cpu("b"), kv=_cpu("c"))
    layouts, (rebuilt,) = _signature_with_signals((root,), at)
    assert type(rebuilt) is _Inputs
    assert list(rebuilt) == keys
    assert rebuilt["signals"] == _SIGNALS
    index = len(tree.leaves(root, leaf=TensorLayout)) if at is None else at
    assert layouts[index : index + 2] == list(_SIGNALS["signal"])
    assert len(layouts) == 5


def test_signals_keep_a_plain_dict_roots_key_order() -> None:
    _, (rebuilt,) = _signature_with_signals(
        ({"b": _cpu("b"), "a": _cpu("a")},), 1
    )
    assert list(rebuilt) == ["a", "signals", "b"]


def test_signals_are_a_positional_argument_of_a_positional_call() -> None:
    layouts, args = _signature_with_signals((_cpu("a"), _cpu("b")), 1)
    assert args[1] == _SIGNALS
    assert layouts[1:3] == list(_SIGNALS["signal"])


def test_signals_that_split_an_argument_are_refused() -> None:
    with pytest.raises(ArtifactError, match="split an argument"):
        _signature_with_signals(((_cpu("a"), _cpu("b")),), 1)


def test_signals_group_survives_serialization() -> None:
    layouts, treedef = _with_signal_inputs(
        *_call(_Inputs(tokens=_cpu("a"))), _SIGNALS, None
    )
    assert treedef_from_json(treedef_to_json(treedef)) == treedef
    assert len(layouts) == 3


def test_a_graph_without_signal_buffers_keeps_its_signature(
    session: InferenceSession,
) -> None:
    run = _wrap(session, _graph("scale", 3.0))
    assert run.graph_signature() == (run.in_layouts, run.in_tree)
