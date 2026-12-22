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
"""Pins the ModuleV3 V3.2 config's replica-layout guard.

The guard raised when a (dp, tp) mesh runs without expert parallelism, or
with an allreduce EP exchange, is called directly here with mock config and
runtime objects, without a graph compile.
"""

from __future__ import annotations

from unittest.mock import NonCallableMock

import pytest
from max.pipelines.architectures.deepseekV3_2_modulev3.model_config import (
    DeepseekV3_2Config,
    check_replica_layout,
)
from max.pipelines.lib.registration_runtime import ModuleRuntime

NUM_DEVICES = 8


def make_config() -> NonCallableMock:
    config = NonCallableMock(spec=DeepseekV3_2Config)
    config.decode_context_parallel_degree = 1
    config.decode_context_parallel_interleave = 1
    return config


def make_runtime(
    *,
    data_parallel_degree: int,
    ep: NonCallableMock | None,
) -> ModuleRuntime:
    runtime = NonCallableMock()
    runtime.data_parallel_degree = data_parallel_degree
    runtime.ep = ep
    mesh = NonCallableMock()
    mesh.devices = [NonCallableMock() for _ in range(NUM_DEVICES)]
    runtime.mesh = mesh
    return runtime


def test_all_tensor_parallel_attention_is_accepted() -> None:
    # dp = 1: every device joins one attention replica.
    check_replica_layout(
        make_config(), make_runtime(data_parallel_degree=1, ep=None)
    )


@pytest.mark.parametrize("data_parallel_degree", [1, 8])
def test_all_tp_or_all_dp_attention_with_ep_is_accepted(
    data_parallel_degree: int,
) -> None:
    ep = NonCallableMock(use_allreduce=False)
    check_replica_layout(
        make_config(),
        make_runtime(data_parallel_degree=data_parallel_degree, ep=ep),
    )


@pytest.mark.parametrize("data_parallel_degree", [2, 4])
def test_partial_data_parallelism_without_ep_is_rejected(
    data_parallel_degree: int,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match=(
            r"data_parallel_degree=\d+ over 8 devices runs tensor-parallel "
            r"replicas on a \(dp, tp\) mesh, which needs expert parallelism"
        ),
    ):
        check_replica_layout(
            make_config(),
            make_runtime(data_parallel_degree=data_parallel_degree, ep=None),
        )


@pytest.mark.parametrize("data_parallel_degree", [2, 4])
def test_partial_data_parallelism_with_allreduce_ep_is_rejected(
    data_parallel_degree: int,
) -> None:
    ep = NonCallableMock(use_allreduce=True)
    with pytest.raises(
        NotImplementedError,
        match=r"peer-to-peer expert parallelism: allreduce EP",
    ):
        check_replica_layout(
            make_config(),
            make_runtime(data_parallel_degree=data_parallel_degree, ep=ep),
        )
