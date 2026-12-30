# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

# RUN: not %mojo %s 2>&1 | FileCheck %s
# A group of one rank is not a collective group, at compile time.

from extensibility import Input, Output, Tensor, TensorTuple
from layout.coord import Coord, CoordLike, DynamicCoord
from max.gpu.host import DeviceContextArray
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.allgather import DistributedAllGatherConcat


@fieldwise_init
struct _Fake[elem_dtype: DType](Input, Output, Tensor):
    """A rank-1 tensor argument, as far as the group check reads it."""

    comptime dtype: DType = Self.elem_dtype
    comptime rank: Int = 1
    comptime _shape_types = TypeList.Splat[Trait=CoordLike, 1, Scalar[.int]]()
    comptime __shape_types = Self._shape_types.values

    var dims: DynamicCoord[.int, 1]

    def shape(self) -> Coord[*Self._shape_types]:
        return self.dims


def main() raises:
    # CHECK: group_size must be at least 2, divide the device count
    var t = _Fake[DType.float16](DynamicCoord[.int, 1](32))
    DistributedAllGatherConcat.execute[_trace_name="", axis=0, group_size=1](
        TensorTuple(t, t, t, t),
        TensorTuple(t, t, t, t),
        TensorTuple(),
        DeviceContextArray[4, default_qaic_accelerator()](),
    )
