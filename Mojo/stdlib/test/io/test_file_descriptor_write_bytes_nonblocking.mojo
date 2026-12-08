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
# RUN: %mojo-build %s -o %t
# RUN: not %t 2>&1 | FileCheck %s


from std.ffi import c_int
from std.io import RawFileDescriptor
from std.net._sys.unix import F_GETFL, F_SETFL, O_NONBLOCK
from std.sys._libc import fcntl, pipe


def main() raises:
    # CHECK-LABEL: test_file_descriptor_write_bytes_nonblocking
    print("== test_file_descriptor_write_bytes_nonblocking")

    var fds = [c_int(-1), c_int(-1)]
    if pipe(fds.unsafe_ptr()) != 0:
        raise Error("pipe failed")
    var write_fd = fds[1]
    # Nothing reads the pipe, so once its buffer is full, a non-blocking
    # `write` fails with `EAGAIN` instead of waiting.
    _ = fcntl(write_fd, F_SETFL, fcntl(write_fd, F_GETFL) | O_NONBLOCK)
    var writer = RawFileDescriptor(write_fd)
    # More than a pipe buffer holds: the first `write` is short, and the next
    # one fails.
    var data = "x" * 200_000

    # CHECK: write: Resource temporarily unavailable
    writer.write_bytes(data.as_bytes())
