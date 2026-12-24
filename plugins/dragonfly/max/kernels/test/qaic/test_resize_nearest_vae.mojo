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
# Device tests of Dragonfly's `mo.resize.nearest` at the three upsamples of the
# FLUX.2 VAE decoder for a 1024x1024 image, at their full sizes.
from std.testing import TestSuite

from resize_test_utils import check_resize


def test_vae_up_block_0() raises:
    check_resize[.float16]((1, 512, 128, 128), (1, 1, 2, 2), UInt32(0x4E570009))


def test_vae_up_block_1() raises:
    check_resize[.float16]((1, 512, 256, 256), (1, 1, 2, 2), UInt32(0x4E57000A))


def test_vae_up_block_2() raises:
    check_resize[.float16]((1, 256, 512, 512), (1, 1, 2, 2), UInt32(0x4E57000B))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
