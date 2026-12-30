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
"""Target adapters accept their real tap contract and refuse other taps."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import NonCallableMock

import pytest
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.deepseekV41 import spec_adapters as v41
from max.pipelines.architectures.deepseekV41.deepseekV41 import DeepseekV41
from max.pipelines.architectures.llama3_modulev3 import spec_adapters as llama
from max.pipelines.architectures.llama3_modulev3.llama3 import (
    Llama3Decoder,
    Llama3TextModel,
)
from max.pipelines.architectures.mimo_v2_modulev3 import spec_adapters as mimo
from max.pipelines.architectures.mimo_v2_modulev3.mimo_v2 import MiMoV2Decoder
from max.pipelines.architectures.nemotron_h_modulev3 import (
    spec_adapters as nemotron,
)
from max.pipelines.architectures.nemotron_h_modulev3.nemotron_h import (
    NemotronH,
)
from max.pipelines.speculative.spec_target import require_tap

_Builder = Callable[[TapSpec], object]

_SELECTED = TapSpec((1, 3), rows=LogitRows.ALL, per_device=True)
_NORMALIZED = TapSpec(
    (-1,), final_norm=True, rows=LogitRows.ALL, per_device=True
)


def _mimo(tap: TapSpec) -> object:
    target = NonCallableMock(spec=MiMoV2Decoder)
    target.target_layer_ids = [1, 3]
    target.dp_attention = False
    return mimo.verify(
        target,
        SimpleNamespace(vocab_size=32),
        tap,
        SimpleNamespace(sampleable_vocab_size=16),
    )


def _dspark(tap: TapSpec) -> object:
    target = NonCallableMock(spec=DeepseekV41)
    target.dp = 1
    target.kv_params = None
    target.config = SimpleNamespace(dspark_target_layer_ids=[1, 3])
    return v41.verify(target, None, tap, None)


def _nemotron(
    tap: TapSpec,
    *,
    taps: tuple[TapSpec, ...] | None = None,
    declared: tuple[int, ...] = _SELECTED.layers,
) -> object:
    target = NonCallableMock(spec=NemotronH)
    target.taps = (tap,) if taps is None else taps
    target.backbone = SimpleNamespace(
        norm_f=SimpleNamespace(weight=SimpleNamespace(mesh=None)),
        layers=[],
        layer_kinds=[],
    )
    return nemotron.verify(
        target, None, tap, SimpleNamespace(target_layer_ids=declared)
    )


def _llama(tap: TapSpec, *, taps: tuple[TapSpec, ...] | None = None) -> object:
    target = NonCallableMock(spec=Llama3Decoder)
    model = object.__new__(Llama3TextModel)
    model.taps = (tap,) if taps is None else taps
    target.language_model = model
    return llama.verify(target, None, tap, None)


_ADAPTERS = [
    pytest.param(_mimo, id="mimo"),
    pytest.param(_dspark, id="dspark"),
    pytest.param(_nemotron, id="nemotron"),
]


@pytest.mark.parametrize("build", _ADAPTERS)
def test_selected_layer_adapters_accept_their_contract(
    build: _Builder,
) -> None:
    assert build(_SELECTED) is not None


@pytest.mark.parametrize(
    "tap",
    [
        TapSpec((3, 1), rows=LogitRows.ALL, per_device=True),
        TapSpec((1, 3), rows=LogitRows.LAST, per_device=True),
        TapSpec((1,), final_norm=True, rows=LogitRows.ALL, per_device=True),
        TapSpec((1, 3), rows=LogitRows.ALL, per_device=False),
    ],
    ids=["layers_order", "rows", "norm", "placement"],
)
@pytest.mark.parametrize("build", _ADAPTERS)
def test_selected_layer_adapters_refuse_other_taps(
    build: _Builder, tap: TapSpec
) -> None:
    with pytest.raises(ValueError):
        build(tap)


def test_llama3_verifies_selected_and_normalized_taps() -> None:
    assert _llama(_SELECTED) is not None
    assert _llama(_NORMALIZED) is not None


@pytest.mark.parametrize(
    "tap",
    [
        TapSpec((1, 3), rows=LogitRows.LAST, per_device=True),
        TapSpec((1,), final_norm=True, rows=LogitRows.ALL, per_device=True),
        TapSpec((1, 3), rows=LogitRows.ALL, per_device=False),
        TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=False),
        TapSpec((1, -1), rows=LogitRows.ALL, per_device=True),
    ],
)
def test_llama3_refuses_other_taps(tap: TapSpec) -> None:
    with pytest.raises(ValueError):
        _llama(tap)


@pytest.mark.parametrize(
    "taps",
    [
        (),
        (TapSpec((1,), rows=LogitRows.ALL, per_device=True),),
        (TapSpec((3, 1), rows=LogitRows.ALL, per_device=True),),
        (_NORMALIZED,),
        (_SELECTED, _SELECTED),
    ],
    ids=["absent", "layers", "reversed", "norm", "count"],
)
def test_llama3_refuses_mismatched_built_taps(
    taps: tuple[TapSpec, ...],
) -> None:
    with pytest.raises(ValueError):
        _llama(_SELECTED, taps=taps)


def test_llama3_refuses_a_reversed_built_tap_even_when_requested() -> None:
    reversed_tap = TapSpec((3, 1), rows=LogitRows.ALL, per_device=True)
    with pytest.raises(ValueError):
        _llama(reversed_tap, taps=(reversed_tap,))


@pytest.mark.parametrize(
    "taps",
    [(), (_NORMALIZED,), (_SELECTED, _SELECTED)],
    ids=["absent", "norm", "count"],
)
def test_nemotron_refuses_absent_or_mismatched_built_taps(
    taps: tuple[TapSpec, ...],
) -> None:
    with pytest.raises(ValueError):
        _nemotron(_SELECTED, taps=taps)


def test_nemotron_accepts_declared_layer_order() -> None:
    tap = TapSpec((3, 1), rows=LogitRows.ALL, per_device=True)
    assert isinstance(
        _nemotron(tap, declared=(3, 1)), nemotron.NemotronHBlockTarget
    )


@pytest.mark.parametrize(
    ["declared", "built", "requested"],
    [
        (
            (1, 3),
            TapSpec((3, 1), rows=LogitRows.ALL, per_device=True),
            TapSpec((3, 1), rows=LogitRows.ALL, per_device=True),
        ),
        (
            (3, 1),
            TapSpec((3, 1), rows=LogitRows.ALL, per_device=True),
            TapSpec((1, 3), rows=LogitRows.ALL, per_device=True),
        ),
        (
            (-1,),
            TapSpec((-1,), rows=LogitRows.ALL, per_device=True),
            TapSpec((-1,), rows=LogitRows.ALL, per_device=True),
        ),
        (
            (3,),
            TapSpec((3,), final_norm=True, rows=LogitRows.ALL, per_device=True),
            TapSpec(
                (3,), final_norm=False, rows=LogitRows.ALL, per_device=True
            ),
        ),
    ],
    ids=["declared_order", "requested_order", "final_sentinel", "built_norm"],
)
def test_nemotron_refuses_other_declarations(
    declared: tuple[int, ...], built: TapSpec, requested: TapSpec
) -> None:
    with pytest.raises(ValueError):
        _nemotron(requested, taps=(built,), declared=declared)


@pytest.mark.parametrize(
    "tap",
    [
        TapSpec((1,), final_norm=True, rows=LogitRows.ALL, per_device=True),
        TapSpec((-1,), final_norm=True, rows=LogitRows.LAST, per_device=True),
        TapSpec((-1,), final_norm=False, rows=LogitRows.ALL, per_device=True),
        TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=False),
    ],
    ids=["layers_order", "rows", "norm", "placement"],
)
def test_require_tap_refuses_any_mismatched_field(tap: TapSpec) -> None:
    with pytest.raises(ValueError, match="refused"):
        require_tap(
            tap,
            layers=(-1,),
            final_norm=True,
            per_device=True,
            message="refused",
        )


def test_require_tap_accepts_the_matching_declaration() -> None:
    require_tap(
        _NORMALIZED,
        layers=(-1,),
        final_norm=True,
        per_device=True,
        message="refused",
    )
