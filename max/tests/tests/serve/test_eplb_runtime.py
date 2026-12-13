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
"""Unit tests for the EPLB statistics metadata."""

from __future__ import annotations

import pytest
from max.pipelines.lib.eplb_runtime import EplbStatsMetadata


class TestEplbStatsMetadata:
    def test_construct_valid(self) -> None:
        md = EplbStatsMetadata(
            num_layers=60,
            num_moe_layers=60,
            moe_layer_indices=tuple(range(60)),
            num_logical_experts=384,
            num_experts_per_token=8,
        )
        assert md.num_moe_layers == 60
        assert md.num_logical_experts == 384
        assert md.num_experts_per_token == 8

    @pytest.mark.parametrize(
        ("layers", "experts", "topk"),
        [
            (0, 384, 8),
            (-1, 384, 8),
            (60, 0, 8),
            (60, -1, 8),
            (60, 384, 0),
            (60, 384, -1),
            (60, 8, 9),  # topk > experts
        ],
    )
    def test_invalid_shape_rejected(
        self, layers: int, experts: int, topk: int
    ) -> None:
        with pytest.raises(AssertionError):
            EplbStatsMetadata(
                num_layers=layers,
                num_moe_layers=layers,
                moe_layer_indices=tuple(range(max(layers, 0))),
                num_logical_experts=experts,
                num_experts_per_token=topk,
            )

    def test_frozen(self) -> None:
        md = EplbStatsMetadata(
            num_layers=1,
            num_moe_layers=1,
            moe_layer_indices=(0,),
            num_logical_experts=2,
            num_experts_per_token=1,
        )
        with pytest.raises(Exception):
            md.num_moe_layers = 2  # type: ignore[misc]
