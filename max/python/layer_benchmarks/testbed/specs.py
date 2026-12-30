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

"""Named layer specs: the graphs the harness tests compile.

A spec pairs a harness class with one set of static params, which is exactly
what determines a graph. Both sides of the compile-on-CPU/run-on-GPU split
import from here so the artifact and the test can't drift: the producer
(``precompile_layer``) compiles ``SPECS[name]`` to ``<name>.mef`` on a CPU
build action, and the GPU test looks that MEF up by the same name (see
``docs/internal/CompileOnCpuRunOnGpu.md``).

Nothing here may create a device or read ``accelerator_count()`` at import
time -- the producer sets the virtual-device knobs after importing this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Generic

from testbed.harness import (
    ContextT,
    DynamicParamsT,
    LayerTestHarness,
    StaticParamsT,
)
from testbed.harnesses.attention_with_rope import (
    AttentionWithRopeHarness,
    AttentionWithRopeStaticParams,
)
from testbed.harnesses.qwen3_attention import (
    Qwen3AttentionHarness,
    Qwen3AttentionStaticParams,
)
from testbed.harnesses.rms_norm import RMSNormHarness, RMSNormStaticParams
from testbed.harnesses.wan_vae_attention import (
    WanVaeAttentionHarness,
    WanVaeAttentionStaticParams,
)


@dataclass(frozen=True)
class LayerSpec(Generic[StaticParamsT, DynamicParamsT, ContextT]):
    """One compilable graph: a harness class plus the static params to build it.

    ``name`` is the identity of the compiled artifact -- the ``--spec`` the
    producer receives and the ``<name>.mef`` the test resolves.
    """

    name: str
    harness_type: type[
        LayerTestHarness[StaticParamsT, DynamicParamsT, ContextT]
    ]
    static_params: StaticParamsT


# Llama-3-8B-like config.
ATTENTION_WITH_ROPE_BF16 = LayerSpec(
    "attention_with_rope_bf16",
    AttentionWithRopeHarness,
    AttentionWithRopeStaticParams(
        hidden_size=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        max_seq_len=65536,
        rope_theta=500000.0,
        dtype="bf16",
    ),
)

# Same config as ATTENTION_WITH_ROPE_BF16 with the rope+store fusion off, so
# the graph carries separate rope and kv-cache-store ops.
ATTENTION_UNFUSED_ROPE = LayerSpec(
    "attention_unfused_rope",
    AttentionWithRopeHarness,
    AttentionWithRopeStaticParams(
        hidden_size=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        max_seq_len=65536,
        rope_theta=500000.0,
        dtype="bf16",
        _fuse_rope_and_store=False,
    ),
)

ATTENTION_WITH_ROPE_FP8 = LayerSpec(
    "attention_with_rope_fp8",
    AttentionWithRopeHarness,
    AttentionWithRopeStaticParams(
        hidden_size=16384,
        n_heads=16,
        n_kv_heads=1,
        head_dim=128,
        max_seq_len=131072,
        rope_theta=500000.0,
        dtype="fp8",
    ),
)

ATTENTION_WITH_ROPE_FP4 = LayerSpec(
    "attention_with_rope_fp4",
    AttentionWithRopeHarness,
    AttentionWithRopeStaticParams(
        hidden_size=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        max_seq_len=131072,
        rope_theta=500000.0,
        dtype="fp4",
    ),
)

# Qwen3-8B-like config.
QWEN3_ATTENTION = LayerSpec(
    "qwen3_attention",
    Qwen3AttentionHarness,
    Qwen3AttentionStaticParams(
        hidden_size=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        max_seq_len=4096,
        rope_theta=1000000.0,
        qk_norm_eps=1e-6,
    ),
)

RMS_NORM = LayerSpec(
    "rms_norm", RMSNormHarness, RMSNormStaticParams(dim=4096, eps=1e-6)
)

# Smoke config; production tiers come from env vars.
WAN_VAE_ATTENTION = LayerSpec(
    "wan_vae_attention",
    WanVaeAttentionHarness,
    WanVaeAttentionStaticParams(dim=96),
)

SPECS: Mapping[str, LayerSpec[Any, Any, Any]] = {
    spec.name: spec
    for spec in (
        ATTENTION_WITH_ROPE_BF16,
        ATTENTION_UNFUSED_ROPE,
        ATTENTION_WITH_ROPE_FP8,
        ATTENTION_WITH_ROPE_FP4,
        QWEN3_ATTENTION,
        RMS_NORM,
        WAN_VAE_ATTENTION,
    )
}
