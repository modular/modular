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
"""Conv2D problem geometry and implicit-GEMM dimensions."""


@fieldwise_init
struct Conv2DProblemShape(RegisterPassable):
    """Describes an NHWC Conv2D with an FCRS filter.

    Grouped convolution is represented as independent GEMMs, one per group.
    The FCRS filter's C dimension is therefore the input-channel count for one
    group, while its F dimension is the total output-channel count.
    """

    var batch: Int
    var input_height: Int
    var input_width: Int
    var input_channels: Int
    var filter_height: Int
    var filter_width: Int
    var filter_channels: Int
    var output_height: Int
    var output_width: Int
    var output_channels: Int
    var num_groups: Int

    @inline(.always)
    def gemm_m(self) -> Int:
        """Returns the number of output positions processed per group."""
        return self.batch * self.output_height * self.output_width

    @inline(.always)
    def gemm_k(self) -> Int:
        """Returns the reduction size for one group."""
        return self.filter_height * self.filter_width * self.filter_channels

    @inline(.always)
    def gemm_n(self) -> Int:
        """Returns the output-channel count for one group."""
        return self.output_channels // self.num_groups
