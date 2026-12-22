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

# RUN: not %mojo -D KC=48 %s 2>&1 | FileCheck %s --check-prefix=KC
# RUN: not %mojo -D NC=512 %s 2>&1 | FileCheck %s --check-prefix=NC
#
# matmul.packed rejects a tile size the matmul can't read at compile time.

from std.sys.defines import get_defined_int

from builtin_kernels.qaic.matmul.registrations import check_packed_tile


def main():
    # KC: matmul.packed: kc must be a multiple of 32, at most 2048
    # NC: matmul.packed: nc must be a multiple of 32, at most 256
    check_packed_tile[
        get_defined_int["KC", 1024](), get_defined_int["NC", 256]()
    ]()
