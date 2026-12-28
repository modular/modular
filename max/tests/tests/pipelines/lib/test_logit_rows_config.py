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
"""Pins that a data-parallel config's ``finalize`` stamps the deployment's rows.

The decoders of these configs read ``logit_row_kind`` off the config their
tail sees, so a config that kept the default would cut LAST rows from a
VERIFY deployment. Each config is a bare instance: ``finalize`` reads only
the fields set here, and the stamp is what the test checks.
"""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar
from unittest.mock import NonCallableMock

import pytest
from max.dtype import DType
from max.nn.legacy.outputs import ReturnLogits
from max.nn.outputs import LogitRows
from max.pipelines.architectures.deepseekV3_2_modulev3.model_config import (
    DeepseekV3_2Config,
)
from max.pipelines.architectures.deepseekV3_modulev3.model_config import (
    DeepseekV3Config,
)
from max.pipelines.architectures.glm5_1_modulev3.model_config import (
    Glm5_1Config,
)
from max.pipelines.architectures.glm5_next.model_config import Glm5NextConfig
from max.pipelines.architectures.kimik2_5_modulev3.model_config import (
    KimiK2_5Config,
    KimiK2_5TextConfig,
)
from max.pipelines.architectures.mamba.model import MambaModel
from max.pipelines.architectures.mamba.model_config import MambaConfig
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.interfaces.pipeline_model import (
    PipelineModelWithKVCache,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

_ConfigT = TypeVar("_ConfigT", bound="DataclassInstance")
_DataParallelConfig = (
    DeepseekV3Config | DeepseekV3_2Config | Glm5_1Config | Glm5NextConfig
)

_VERIFY = ModelOutputConfig(logit_row_kind=LogitRows.VERIFY)


def _bare(cls: type[_ConfigT], monkeypatch: pytest.MonkeyPatch) -> _ConfigT:
    """A config whose every field is unset but the ones ``finalize`` reads."""
    # ``replace`` re-runs the constructor's checks, which read fields a bare
    # config does not carry.
    monkeypatch.setattr(cls, "__post_init__", lambda self: None, raising=False)
    if hasattr(cls, "resolve_quant_scheme"):
        monkeypatch.setattr(cls, "resolve_quant_scheme", lambda *_: None)
    config = object.__new__(cls)
    config.__dict__.update(
        {f.name: None for f in fields(cls)},
        dtype=DType.bfloat16,
        topk_method="greedy",
    )
    return config


@pytest.mark.parametrize(
    "cls",
    [DeepseekV3Config, DeepseekV3_2Config, Glm5_1Config, Glm5NextConfig],
    ids=["deepseek_v3", "deepseek_v3_2", "glm5_1", "glm5_next"],
)
def test_finalize_stamps_the_deployments_rows(
    cls: type[_DataParallelConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config that kept the LAST default would cut a VERIFY deployment short."""
    config = _bare(cls, monkeypatch).finalize(SimpleNamespace(), {}, _VERIFY)
    assert config.logit_row_kind is LogitRows.VERIFY


def test_kimi_finalize_stamps_the_text_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Kimi decoder reads its rows off ``llm_config``, not the outer config."""
    config = _bare(KimiK2_5Config, monkeypatch)
    config.llm_config = _bare(KimiK2_5TextConfig, monkeypatch)
    finalized = config.finalize(SimpleNamespace(), {}, _VERIFY)
    assert finalized.llm_config.logit_row_kind is LogitRows.VERIFY


class _Stop(Exception):
    pass


def _stop(*_: object, **__: object) -> None:
    raise _Stop


@pytest.mark.parametrize(
    ("rows", "mode"),
    [
        (LogitRows.LAST, ReturnLogits.LAST_TOKEN),
        (LogitRows.VERIFY, ReturnLogits.VARIABLE),
        (LogitRows.ALL, ReturnLogits.ALL),
    ],
)
def test_mamba_model_takes_the_legacy_mode_of_the_rows(
    rows: LogitRows, mode: ReturnLogits, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mamba reads the rows as a legacy mode, so a wrong map serves wrong rows."""
    # The mode is set before the parent init, which stops the build here.
    monkeypatch.setattr(PipelineModelWithKVCache, "__init__", _stop)
    model = object.__new__(MambaModel)
    with pytest.raises(_Stop):
        MambaModel.__init__(
            model,
            *(NonCallableMock() for _ in range(5)),
            memory_plan=NonCallableMock(),
            logit_row_kind=rows,
        )
    assert model.return_logits is mode


def test_mamba_refuses_the_all_rows_echo() -> None:
    """Echo is what asks for ``ALL`` rows, which Mamba doesn't implement."""
    with pytest.raises(ValueError, match="enable echo"):
        MambaConfig.initialize_from_config(
            NonCallableMock(),
            NonCallableMock(),
            NonCallableMock(enable_echo=True),
            max_seq_len=8,
        )
