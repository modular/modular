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

import numpy as np
import pytest
from max.dtype import DType
from max.nn.ep.init import _resolve_node_id
from max.nn.ep_config import EPConfig


def _config(
    *, node_id: int = -1, n_nodes: int = 1, backend: str = "nvshmem"
) -> EPConfig:
    return EPConfig(
        dispatch_dtype=DType.bfloat16,
        combine_dtype=DType.bfloat16,
        hidden_size=6144,
        top_k=8,
        n_experts=256,
        max_tokens_per_rank=1024,
        n_gpus_per_node=8,
        n_nodes=n_nodes,
        node_id=node_id,
        backend=backend,
    )


def test_unset_node_id_adopts_the_shmem_one() -> None:
    assert _resolve_node_id(_config(), np.zeros(8, np.int32)) == 0
    assert _resolve_node_id(_config(), np.ones(8, np.int32)) == 1


def test_matching_node_id_passes() -> None:
    assert _resolve_node_id(_config(node_id=1), np.ones(8, np.int32)) == 1


def test_mismatched_node_id_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # A multi-node configuration refuses to build without MPI in the world.
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    config = _config(node_id=1, n_nodes=2)
    with pytest.raises(ValueError, match="EP node ID 1 was configured"):
        _resolve_node_id(config, np.zeros(8, np.int32))


def test_alternate_backend_names_itself_without_mpi() -> None:
    # An alternate backend spans nodes without MPI, so its mismatch names it.
    config = _config(node_id=1, n_nodes=2, backend="my_ep")
    with pytest.raises(ValueError, match="'my_ep' backend placed") as caught:
        _resolve_node_id(config, np.zeros(8, np.int32))
    assert "MPI" not in str(caught.value)


def test_mixed_node_ids_raise() -> None:
    node_ids = np.zeros(8, np.int32)
    node_ids[-1] = 1
    with pytest.raises(ValueError, match="same node must have the same"):
        _resolve_node_id(_config(), node_ids)
