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

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Graph, Module, TensorType, ops

_TYPE = TensorType(DType.float32, ["batch", 2], device=DeviceRef.CPU())


def _build_module() -> Module:
    module = Module()
    with Graph("add", input_types=(_TYPE, _TYPE), module=module) as add:
        add.output(ops.add(add.inputs[0], add.inputs[1]))
    with Graph("neg", input_types=(_TYPE,), module=module) as neg:
        neg.output(ops.negate(neg.inputs[0]))
    return module


def test_module_bytecode_round_trip() -> None:
    module = _build_module()
    data = module.bytecode

    for loaded in (
        Module.from_bytecode(data),
        Module.from_bytecode(memoryview(data)),
    ):
        assert loaded.top_level_graph_names() == ["add", "neg"]
        assert loaded.bytecode == data


def test_loaded_graph_is_complete() -> None:
    original = _build_module()
    loaded = Module.from_bytecode(original.bytecode)

    graph = loaded.graph("add")
    assert graph.name == "add"
    assert [v.type for v in graph.inputs] == [_TYPE, _TYPE]
    assert graph.output_types == [_TYPE]
    assert (
        graph.kernel_libraries_paths
        == original.graph("add").kernel_libraries_paths
    )
    assert graph.module.top_level_graph_names() == ["add", "neg"]


def test_graph_missing_name() -> None:
    with pytest.raises(ValueError, match="no graph 'nope'"):
        _build_module().graph("nope")


def test_from_bytecode_rejects_text() -> None:
    with pytest.raises(ValueError, match="not MLIR bytecode"):
        Module.from_bytecode(b"module {}")
