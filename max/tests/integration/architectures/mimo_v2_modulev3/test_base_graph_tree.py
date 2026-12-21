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
"""The base (spec-off) graph's input tree, slot for slot.

The ModuleV3 base graph does not keep the graph-API build's tree: it takes
the ModuleV3 ragged ABI — one shared row-offsets input, no signal buffer in
the template — and a multi-device trace appends one signal buffer per device
past every other input, where the graph-API base declares per-device row
offsets with its signal buffers between them and the KV tree. This test
pins that tree, so a change to it is deliberate (DISTINF-791).

The graph is staged on virtual B200s over the tiny fixture and never
compiled, so the test needs no GPU.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import tiny_fixture
from max import functional as F
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import BufferType, DeviceRef, StaticDim, TensorType
from max.graph.weights import SafetensorWeights
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.mimo_v2_modulev3.mimo_v2 import MiMoV2Decoder
from max.pipelines.architectures.mimo_v2_modulev3.model_config import (
    MiMoV2Config,
)
from max.pipelines.architectures.mimo_v2_modulev3.weight_adapters import (
    convert_safetensor_state_dict,
)
from max.pipelines.lib.module_registration import (
    _DecoderGraph,
    decoder_input_types,
)
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh
from mimo_v3_runner import kv_params
from transformers.configuration_utils import PretrainedConfig

SIGNAL_BYTES = 294_387_728
"""One signal buffer's bytes, as ``Signals.allocate`` sizes it."""


@pytest.fixture(scope="module", params=[1, 2])
def staged(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> tuple[tuple[TensorType | BufferType, ...], int]:
    """Stages the base graph's input types on ``request.param`` virtual GPUs.

    The module builds under the contexts the serving path's ``graph_specs``
    gives it and stages through ``Module.stage`` with the symbolic inputs
    ``_get_compile_input_types`` derives — the same trace an export runs.
    """
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    n_devices = request.param
    set_virtual_device_count(n_devices)

    path = tmp_path_factory.mktemp(f"mimo_v3_tree_{n_devices}")
    tiny_fixture.write(path, tiny_fixture.tensors())
    hf = PretrainedConfig(**json.loads((path / "config.json").read_text()))
    # The mesh holds the virtual accelerators; the config and the symbolic
    # inputs hold their device refs, as the serving path splits them.
    devices = [Accelerator(i) for i in range(n_devices)]
    refs = [DeviceRef.GPU(i) for i in range(n_devices)]
    config = MiMoV2Config.from_huggingface_config(
        hf,
        devices=refs,
        kv_params=kv_params(hf, refs, 128),
        max_seq_len=256,
    )

    weights = SafetensorWeights(sorted(path.glob("*.safetensors")))
    adapted = convert_safetensor_state_dict(dict(weights.items()))

    mesh = DeviceMesh(tuple(devices), (n_devices,), ("tp",))
    with F.lazy(), default_device(mesh), default_dtype(config.dtype):
        model = MiMoV2Decoder(config)
        inputs = decoder_input_types(
            config.kv_params,
            refs[0],
            logit_rows=True,
            input_layout=MiMoV2Decoder.input_layout,
        )
    # A fresh lazy context for the stage, as the CPU harness does: sharing
    # the build's would leave the module's pending weight-prep tensors in
    # the context, which a lazy context refuses to realize.
    with F.lazy(), default_device(mesh), default_dtype(config.dtype):
        staged, _registry = _DecoderGraph(model).stage(
            inputs,
            weights=adapted,
            name=MiMoV2Decoder.graph_name,
        )
    return (
        tuple(
            value.type
            for value in staged.graph.inputs
            if isinstance(value.type, (TensorType, BufferType))
        ),
        n_devices,
    )


def _kv_block(
    types: tuple[TensorType | BufferType, ...],
    slot: int,
    layers: int,
    heads: int,
) -> None:
    """Builds one KV group's ``kv_blocks`` input at ``slot``, tiny-fixture sized.

    A block is the writable cache pool
    ``[pages, arity, layers, page_size, heads, head_dim]``; the tiny
    fixture runs 2 sliding and 2 full layers over 8 and 4 KV heads. Each
    head packs its 192-wide key and 128-wide value into one 320-wide plane,
    the geometry the export's KV groups record.
    """
    block = types[slot]
    assert isinstance(block, BufferType), f"slot {slot} is not a cache pool"
    assert block.dtype == DType.bfloat16, f"slot {slot}: {block.dtype}"
    dims = [
        int(dim) if isinstance(dim, StaticDim) else None for dim in block.shape
    ]
    assert dims == [None, 1, layers, 128, heads, 320], (
        f"slot {slot}: {block.shape}"
    )


def test_the_tree_is_the_modulev3_abi(
    staged: tuple[tuple[TensorType | BufferType, ...], int],
) -> None:
    """Pins the tokens, the shared row-offsets input and the head's rows in
    the count slot, then the two KV groups, each record ending with its split
    record, 19 inputs at one device. No per-device row offsets and no signal
    buffers: the graph-API base tree's extras are absent."""
    types, n_devices = staged
    tokens, logit_rows, row_offsets = types[:3]
    assert isinstance(tokens, TensorType)
    assert tokens.dtype == DType.int64
    assert isinstance(logit_rows, TensorType)
    # The host uploads the head's row indices to the first device.
    assert logit_rows.dtype == DType.int32
    assert isinstance(row_offsets, TensorType)
    assert row_offsets.dtype == DType.uint32
    assert tokens.device == DeviceRef.GPU(0)
    assert logit_rows.device == DeviceRef.GPU(0)
    assert row_offsets.device == DeviceRef.GPU(0), "one shared input"

    if n_devices == 1:
        assert len(types) == 19
        _kv_block(types, 3, layers=2, heads=8)
        _kv_block(types, 11, layers=2, heads=4)
        # A single-device trace appends no signal buffers: no input is a
        # uint8 buffer the size of one.
        assert not [
            i
            for i, t in enumerate(types)
            if isinstance(t, BufferType)
            and t.dtype == DType.uint8
            and [dim for dim in t.shape] == [StaticDim(SIGNAL_BYTES)]
        ]


def test_a_multi_device_trace_appends_the_signals_past_the_kv_tree(
    staged: tuple[tuple[TensorType | BufferType, ...], int],
) -> None:
    """Checks that at two devices the KV groups widen device-major — 16 slots each, the
    second group opening at 19 — and the trace appends its signal buffers
    past the KV tree, one per device."""
    types, n_devices = staged
    if n_devices != 2:
        pytest.skip("the trailing signal run is a multi-device property")
    assert len(types) == 37
    # Group 0's two device records, then group 1's at 19.
    _kv_block(types, 3, layers=2, heads=4)
    _kv_block(types, 11, layers=2, heads=4)
    _kv_block(types, 19, layers=2, heads=2)
    _kv_block(types, 27, layers=2, heads=2)
    signals = types[35:]
    assert len(signals) == 2
    for device, signal in enumerate(signals):
        assert isinstance(signal, BufferType), f"slot {31 + device}"
        assert signal.dtype == DType.uint8
        assert [dim for dim in signal.shape] == [StaticDim(SIGNAL_BYTES)]
        assert signal.device == DeviceRef.GPU(device)


def test_a_mid_layer_tap_alone_keeps_the_ordinary_decoder(
    tmp_path: Path,
) -> None:
    """A tap without a speculative target stays on the ordinary decoder.

    The DFlash setup comes from the speculative config's layer ids, so a
    non-final tap alone neither selects it nor asks for those ids.
    """
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(1)
    tiny_fixture.write(tmp_path, tiny_fixture.tensors())
    hf = PretrainedConfig(**json.loads((tmp_path / "config.json").read_text()))
    refs = [DeviceRef.GPU(0)]
    config = MiMoV2Config.from_huggingface_config(
        hf,
        devices=refs,
        kv_params=kv_params(hf, refs, 128),
        max_seq_len=256,
    )
    config = dataclasses.replace(
        config, taps=(TapSpec((0,), rows=LogitRows.ALL),)
    )
    assert config.target_layer_ids is None

    mesh = DeviceMesh((Accelerator(0),), (1,), ("tp",))
    with F.lazy(), default_device(mesh), default_dtype(config.dtype):
        model = MiMoV2Decoder(config)
    assert not hasattr(model, "target_layer_ids")
