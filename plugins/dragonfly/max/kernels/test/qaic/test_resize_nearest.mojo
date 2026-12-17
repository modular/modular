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
# Device tests of `resize_nearest_rows`, the device body of Dragonfly's
# `mo.resize.nearest`, at small shapes that reach each of its loops, and host
# tests of the shapes the op refuses. The FLUX.2 VAE's own shapes are in
# `test_resize_nearest_vae.mojo`.
from std.testing import TestSuite, assert_raises

from builtin_kernels.qaic.resize import resize_nearest_check_shapes
from resize_test_utils import check_resize


def test_vae_upsample() raises:
    """The FLUX.2 VAE's upsample: NCHW, 2x on H and W, rows of whole vectors."""
    check_resize[.float16]((1, 8, 32, 128), (1, 1, 2, 2), UInt32(0x4E570001))


def test_short_rows() raises:
    """Rows shorter than a vector, which only the element loop copies."""
    check_resize[.float16]((4, 3, 7), (2, 2, 2), UInt32(0x4E570003))


def test_channels_last() raises:
    """NHWC, where the last dimension keeps its size and rows copy whole."""
    check_resize[.float16]((1, 6, 5, 200), (1, 2, 2, 1), UInt32(0x4E570004))


def test_scale_three() raises:
    """An odd scale on every dimension, so no output vector holds whole
    repeats of its first and last elements."""
    check_resize[.float16]((3, 7, 77), (3, 3, 3), UInt32(0x4E570005))


def test_scale_four() raises:
    """The largest scale of the last dimension that moves whole vectors."""
    check_resize[.float16]((2, 5, 150), (1, 2, 4), UInt32(0x4E570007))


def test_scale_five() raises:
    """A scale of the last dimension past the vector loops, which only the
    element loop copies."""
    check_resize[.float16]((2, 3, 70), (1, 1, 5), UInt32(0x4E570008))


def test_one_row() raises:
    """A rank-1 fp32 input: one row, so one core, and a wider element."""
    check_resize[.float32]((333,), (2,), UInt32(0x4E570006))


def test_rejects_output_past_device_int() raises:
    """An output of valid dimensions whose row count does not fit the
    device's 32-bit `Int`, where the row loop would write nothing."""
    with assert_raises(contains="the output must hold at most"):
        resize_nearest_check_shapes((3, 32768, 32768, 1), (1, 1, 1, 1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
