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

from std.ffi import _Global
from std.sys._io import stdout


def _is_stdout_tty() -> Bool:
    return stdout.isatty()


comptime _USE_COLOR = _Global["IS_STDOUT_TTY", _is_stdout_tty]


def _use_color() -> Bool:
    try:
        return _USE_COLOR.get_or_create_ptr()[]
    except:
        return False


__enum Color(ImplicitlyCopyable, Writable):
    """ANSI colors for terminal output."""

    case none
    case red
    case green
    case yellow
    case blue
    case magenta
    case cyan
    case bold_white
    case end

    def _escape_code(self) -> StaticString:
        match self:
            case .none:
                return ""
            case .red:
                return "\033[91m"
            case .green:
                return "\033[92m"
            case .yellow:
                return "\033[93m"
            case .blue:
                return "\033[94m"
            case .magenta:
                return "\033[95m"
            case .cyan:
                return "\033[96m"
            case .bold_white:
                return "\033[1;97m"
            case .end:
                return "\033[0m"

    def write_to(self, mut writer: Some[Writer]):
        if _use_color():
            writer.write(self._escape_code())


@fieldwise_init
struct Text[W: Writable, origin: ImmOrigin, //, color: Color](Writable):
    """Colors the given writable with the given `Color`."""

    var writable: Pointer[Self.W, Self.origin]

    def __init__(out self, ref[Self.origin] w: Self.W):
        self.writable = Pointer(to=w)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.color)
        self.writable[].write_to(writer)
        writer.write(Color.end)
