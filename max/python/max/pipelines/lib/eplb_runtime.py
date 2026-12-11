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
"""The EPLB state a pipeline model owns, behind one object.

A model builds it once and sizes the EP config before EP init::

    eplb = EplbRuntime(pipeline_config.runtime, metadata)
    eplb.install_counting(ep_config)

An EPLB MEF export reads ``eplb.metadata`` for the engine's sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass

from max.nn.ep_config import EPConfig

from .pipeline_runtime_config import PipelineRuntimeConfig

__all__ = ["EplbStatsMetadata"]


@dataclass(frozen=True)
class EplbStatsMetadata:
    """The shape of a model's expert-load statistics: one row per layer."""

    num_layers: int
    """Total transformer layers. Equals the expert-load tally's row count."""

    num_moe_layers: int
    """Count of true MoE (routing) layers. Dense layers are all-zero rows."""

    moe_layer_indices: tuple[int, ...]
    """Row indices that correspond to MoE layers (row i == layer i)."""

    num_logical_experts: int
    """Number of logical experts per layer."""

    num_experts_per_token: int
    """Top-k experts selected per token."""

    def __post_init__(self) -> None:
        assert self.num_layers > 0, (
            f"num_layers must be > 0, got {self.num_layers!r}"
        )
        assert 0 < self.num_moe_layers <= self.num_layers, (
            f"num_moe_layers must be in (0, {self.num_layers}], got "
            f"{self.num_moe_layers!r}"
        )
        assert len(self.moe_layer_indices) == self.num_moe_layers, (
            f"moe_layer_indices length {len(self.moe_layer_indices)} != "
            f"num_moe_layers {self.num_moe_layers}"
        )
        assert all(0 <= i < self.num_layers for i in self.moe_layer_indices), (
            f"moe_layer_indices out of range [0, {self.num_layers}): "
            f"{self.moe_layer_indices!r}"
        )
        assert self.num_logical_experts > 0, (
            f"num_logical_experts must be > 0, got {self.num_logical_experts!r}"
        )
        assert self.num_experts_per_token > 0, (
            f"num_experts_per_token must be > 0, got "
            f"{self.num_experts_per_token!r}"
        )
        assert self.num_experts_per_token <= self.num_logical_experts, (
            "num_experts_per_token must be <= num_logical_experts, got "
            f"{self.num_experts_per_token!r} and {self.num_logical_experts!r}"
        )


class EplbRuntime:
    """Owns one model's EPLB expert-load counting."""

    def __init__(
        self, runtime: PipelineRuntimeConfig, metadata: EplbStatsMetadata
    ) -> None:
        """Initializes the runtime.

        Args:
            runtime: The pipeline runtime config carrying the EPLB options.
            metadata: The expert-load statistics shape of the model.
        """
        self._runtime = runtime
        self.metadata = metadata

    def install_counting(self, ep_config: EPConfig) -> None:
        """Turns on the dispatch's expert-load tally, if configured.

        Updates ``ep_config`` in place, so call this before the model and the
        EP communication buffers are built.
        """
        if self._runtime.eplb_count_expert_load:
            # One tally row per layer, dense layers left at zero.
            ep_config.eplb_count_expert_load = True
            ep_config.num_moe_layers = self.metadata.num_layers
