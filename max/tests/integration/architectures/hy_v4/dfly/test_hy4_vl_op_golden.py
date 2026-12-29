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
"""The Hy4 VL fused dfly graph's ``mo.`` name sequence, pinned as a golden.

Hy4 VL builds its DFly2 drafter, fusion and serial head from the shared
module in ``max.pipelines.speculative.dfly``, which other DFly2 targets
also change. A shared change that alters the fused dfly spec graph fails
here, so the author either fixes it or regenerates the golden in the
same change and says why. The check is the order of ``mo.`` names in the
staged text (ops and type names), not operands, shapes or attributes.
The golden's header says how to regenerate it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from hy4_dfly_fixtures import (
    HIDDEN,
    NUM_DRAFTS,
    TARGET_ARCH,
    VOCAB,
    dfly_hf_config,
    tiny_config,
)
from max import functional as F
from max.driver import (
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.hy_v4.decoder import HYV4VLDecoder
from max.pipelines.architectures.hy_v4.dfly import HYV4DFlyDrafter, draft_config
from max.pipelines.lib import PipelineConfig
from max.pipelines.lib.module_registration import device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_module,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.tensor import default_device, default_dtype

_TESTDATA = Path(__file__).parent / "testdata"


@contextmanager
def _virtual_gpu() -> Iterator[None]:
    """One virtual B200, so the trace needs no GPU."""
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(1)
    try:
        yield
    finally:
        set_virtual_device_count(0)


def _op_sequence(staged: object) -> list[str]:
    return re.findall(r"mo\.[a-z_.]+", str(staged))


def _first_diff(got: list[str], expected: list[str]) -> str:
    for i, (g, e) in enumerate(zip(got, expected, strict=False)):
        if g != e:
            return f"first differing index {i}: got {g!r}, golden {e!r}"
    if len(got) != len(expected):
        return f"lengths differ: got {len(got)}, golden {len(expected)}"
    return "sequences match"


def _expected(golden: str) -> list[str]:
    return [
        line
        for line in (_TESTDATA / golden).read_text().splitlines()
        if line and not line.startswith("#")
    ]


def _fused_graph() -> object:
    """Builds the fused Hy4 VL + dfly graph through the module the
    ModuleV3 pairing compiles, staged rather than compiled."""
    devices = [DeviceRef.GPU(0)]
    target_config = tiny_config(devices)
    draft_cfg = draft_config(target_config, NUM_DRAFTS, dfly_hf_config())
    mesh = device_mesh([d.to_device() for d in devices], 1)
    with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
        target = HYV4VLDecoder(target_config)
        draft = HYV4DFlyDrafter(draft_cfg)
    pipeline_config = SimpleNamespace(
        models=SimpleNamespace(main_architecture_name=TARGET_ARCH),
        draft_model=None,
        speculative=SpeculativeConfig(
            speculative_method="dfly",
            num_speculative_tokens=NUM_DRAFTS,
        ),
        needs_bitmask_constraints=False,
        artifact_export=False,
        runtime=SimpleNamespace(reasoning_parser=None, prefer_module_v3=True),
        model=SimpleNamespace(
            data_parallel_degree=1,
            pipeline_stage=None,
            huggingface_config=SimpleNamespace(
                get_text_config=lambda: SimpleNamespace(
                    vocab_size=VOCAB, hidden_size=HIDDEN
                )
            ),
        ),
    )
    module = spec_decode_module(
        cast("PipelineConfig", pipeline_config),
        MultiKVCacheParams.from_params({"target": target_config.kv_params}),
        devices,
        target=target,
        target_config=target_config,
        draft=draft,
        draft_config=draft_cfg,
        tap=TapSpec(
            (-1,), final_norm=True, rows=LogitRows.ALL, per_device=True
        ),
    )
    call = module.driver_call()
    with default_dtype(DType.bfloat16), F.lazy():
        staged, _registry = module.stage(
            *call.input_types,
            name="HYV4VLdfly",
            signal_buffer_index=call.driver.input_spec.signal_buffer_index,
        )
    return staged


def test_the_fused_dfly_op_sequence_matches_the_golden() -> None:
    """The fused graph emits the golden's ``mo.`` names in its order."""
    with _virtual_gpu():
        got = _op_sequence(_fused_graph())
    expected = _expected("hy4_vl_dfly_fused_op_sequence.txt")
    assert got == expected, _first_diff(got, expected)
