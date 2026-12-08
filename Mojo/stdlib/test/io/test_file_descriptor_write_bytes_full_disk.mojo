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
# `/dev/full` only exists on Linux.
# REQUIRES: system-linux
# RUN: %mojo-build %s -o %t
# RUN: not %t 2>&1 | FileCheck %s


from std.io import (
    RawFileDescriptor,
)
from std.pathlib import Path


def main() raises:
    # CHECK-LABEL: test_file_descriptor_write_bytes_full_disk
    print("== test_file_descriptor_write_bytes_full_disk")

    var short_string = String("a")
    var dev_full = open(Path("/dev/full"), "w")
    var writer = RawFileDescriptor(dev_full)

    # CHECK: write: No space left on device
    writer.write_bytes(short_string.as_bytes())
    dev_full^.close()  # keep dev_full open until after the write
