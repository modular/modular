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

from std.os.path import join
from std.tempfile import TemporaryDirectory


# start-union-reraise
from std.io import IOError
from std.simd import TryCastSIMDError


union LoadError(Copyable, Writable):
    case io(IOError)
    case cast(TryCastSIMDError)


def load_setting(path: String, value: Int) raises LoadError -> UInt8:
    try:
        var file = open(path, "r")
        file^.close()
        return Int64(value).try_cast[.uint8]()
    except IOError as e:
        raise .io(e^)
    except TryCastSIMDError as e:
        raise .cast(e)
        # end-union-reraise


def report(path: String, value: Int):
    # start-union-reraise-handler
    try:
        print("Setting:", load_setting(path, value))
    except as e:
        match e:
            case .io(err):
                print("I/O error:", err)
            case .cast(err):
                print("Bad value:", err)
    # end-union-reraise-handler


def main() raises:
    with TemporaryDirectory() as tmp:
        var path = join(tmp, "settings.txt")
        with open(path, "w") as f:
            f.write("")
        # CHECK: Setting: 42
        report(path, 42)
        # CHECK: Bad value: out of range integral type conversion attempted
        report(path, 300)
        # CHECK: I/O error: open {{.*}}missing.txt: No such file or directory
        report(join(tmp, "missing.txt"), 42)
