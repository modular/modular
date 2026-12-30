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
"""Implicit-GEMM coordinate mapping for NHWC Conv2D."""

from .conv_problem import Conv2DProblemShape


@fieldwise_init
struct Conv2DIndexMapper(RegisterPassable):
    """Maps per-group GEMM coordinates to NHWC and FCRS coordinates."""

    var problem: Conv2DProblemShape
    var stride_height: Int
    var stride_width: Int
    var dilation_height: Int
    var dilation_width: Int
    var padding_top: Int
    var padding_left: Int

    @inline(.always)
    def _decode_m(self, m: Int) -> Tuple[Int, Int, Int]:
        var batch, output_spatial = divmod(
            m, self.problem.output_height * self.problem.output_width
        )
        var output_height, output_width = divmod(
            output_spatial, self.problem.output_width
        )
        return (batch, output_height, output_width)

    @inline(.always)
    def _decode_k(self, k: Int) -> Tuple[Int, Int, Int]:
        var filter_height, filter_width_channels = divmod(
            k, self.problem.filter_width * self.problem.filter_channels
        )
        var filter_width, channel_in_group = divmod(
            filter_width_channels, self.problem.filter_channels
        )
        return (filter_height, filter_width, channel_in_group)

    @inline(.always)
    def input_coordinate(
        self, group: Int, m: Int, k: Int
    ) -> Tuple[Int, Int, Int, Int]:
        """Returns the NHWC coordinate supplying one implicit-GEMM A value."""
        var batch, output_height, output_width = self._decode_m(m)
        var filter_height, filter_width, channel_in_group = self._decode_k(k)
        var input_height = (
            output_height * self.stride_height
            - self.padding_top
            + filter_height * self.dilation_height
        )
        var input_width = (
            output_width * self.stride_width
            - self.padding_left
            + filter_width * self.dilation_width
        )
        var input_channel = (
            group * self.problem.filter_channels + channel_in_group
        )
        return (batch, input_height, input_width, input_channel)

    @inline(.always)
    def is_input_in_bounds(self, group: Int, m: Int, k: Int) -> Bool:
        """Returns whether an implicit-GEMM A coordinate names real input."""
        if not (
            0 <= group < self.problem.num_groups
            and 0 <= m < self.problem.gemm_m()
            and 0 <= k < self.problem.gemm_k()
        ):
            return False

        var batch, input_height, input_width, input_channel = (
            self.input_coordinate(group, m, k)
        )
        return (
            0 <= batch < self.problem.batch
            and 0 <= input_height < self.problem.input_height
            and 0 <= input_width < self.problem.input_width
            and 0 <= input_channel < self.problem.input_channels
        )

    @inline(.always)
    def output_coordinate(
        self, group: Int, m: Int, n: Int
    ) -> Tuple[Int, Int, Int, Int]:
        """Returns the NHWC coordinate receiving one implicit-GEMM C value."""
        var batch, output_height, output_width = self._decode_m(m)
        var output_channel = group * self.problem.gemm_n() + n
        return (batch, output_height, output_width, output_channel)
