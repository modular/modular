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
"""Pins the cluster occupancy that SM100 attention and top-k derive from
`_gpc_sm_counts`.

The values are computed at compile time, so no GPU is needed. The B200
counts are the values `cuOccupancyMaxActiveClusters` reports for one CTA per
SM.
"""

from std.os import abort
from std.testing import TestSuite, assert_equal, assert_false

from max.gpu.host.info import (
    B200,
    B300,
    GPUInfo,
    H100,
    Rubin,
    _gpc_layout_sm_total,
    _max_resident_clusters,
)
from nn.attention.gpu.nvidia.sm100.dispatch import _cluster_splitk_candidates
from nn.attention.gpu.nvidia.topk_cluster import _ctopk_max_rows
from nn.attention.gpu.nvidia.topk_cluster_det import (
    topk_cluster_det_cluster_size,
)


def test_layouts_cover_every_sm() raises:
    assert_equal(
        comptime (_gpc_layout_sm_total(B200.gpu_info())),
        B200.gpu_info().sm_count,
    )
    assert_equal(
        comptime (_gpc_layout_sm_total(B300.gpu_info())),
        B300.gpu_info().sm_count,
    )


def _check_resident_clusters[gpu: GPUInfo, expected: List[Int]]() raises:
    comptime sizes: List[Int] = [2, 3, 4, 5, 6, 8, 10, 16]
    comptime for i in range(len(sizes)):
        guard case .some(resident) = materialize[
            _max_resident_clusters[gpu](sizes[i])
        ]() else:
            abort("the B200 and B300 GPC layouts are listed")
        assert_equal(
            resident,
            comptime (expected[i]),
            String("cluster size ", comptime (sizes[i])),
        )


def test_b200_resident_clusters() raises:
    _check_resident_clusters[B200.gpu_info(), [74, 45, 33, 26, 22, 15, 11, 7]]()


def test_b300_resident_clusters() raises:
    _check_resident_clusters[B300.gpu_info(), [80, 48, 40, 32, 24, 16, 16, 8]]()


def test_unknown_layout() raises:
    assert_false(comptime (Bool(_max_resident_clusters[Rubin.gpu_info()](2))))
    assert_false(comptime (Bool(_max_resident_clusters[H100.gpu_info()](2))))


def test_cluster_splitk_candidates() raises:
    assert_equal(
        materialize[_cluster_splitk_candidates[B200.gpu_info()]()](), [2]
    )
    assert_equal(
        materialize[_cluster_splitk_candidates[B300.gpu_info()]()](), [2, 4, 10]
    )
    # With no layout, attention takes the workspace split-K.
    assert_equal(
        comptime (len(_cluster_splitk_candidates[Rubin.gpu_info()]())), 0
    )


def test_topk_without_layout() raises:
    assert_equal(topk_cluster_det_cluster_size[Rubin.gpu_info()](1), 1)
    assert_equal(_ctopk_max_rows[Rubin.gpu_info()](), 74 * 212 // 148)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
