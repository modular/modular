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

from std.ffi import CStringSpan, c_long, external_call
from std.testing._ffi import CField, CStruct

from .pwd import Passwd, _string_or_empty

comptime uid_t = UInt32
comptime gid_t = UInt32
comptime time_t = c_long


@__annotation(CStruct(rename="passwd"))
struct _CPasswd(ImplicitlyCopyable, RegisterPassable):
    @__annotation(CField(c_type="char *"))
    var pw_name: Optional[CStringSpan[ImmUnsafeUntrackedOrigin]]

    @__annotation(CField(c_type="char *"))
    var pw_passwd: Optional[CStringSpan[ImmUnsafeUntrackedOrigin]]
    var pw_uid: uid_t
    var pw_gid: gid_t
    var pw_change: time_t  # Always 0

    @__annotation(CField(c_type="char *"))
    var pw_class: Optional[
        CStringSpan[ImmUnsafeUntrackedOrigin]
    ]  # Always empty

    @__annotation(CField(c_type="char *"))
    var pw_gecos: Optional[CStringSpan[ImmUnsafeUntrackedOrigin]]

    @__annotation(CField(c_type="char *"))
    var pw_dir: Optional[CStringSpan[ImmUnsafeUntrackedOrigin]]

    @__annotation(CField(c_type="char *"))
    var pw_shell: Optional[CStringSpan[ImmUnsafeUntrackedOrigin]]
    var pw_expire: time_t  # Always 0


def _build_pw_struct(passwd_ptr: ImmPointer[_CPasswd, _]) -> Passwd:
    var c_pwuid = passwd_ptr[]
    var passwd = Passwd(
        pw_name=_string_or_empty(c_pwuid.pw_name),
        pw_passwd=_string_or_empty(c_pwuid.pw_passwd),
        pw_uid=Int(c_pwuid.pw_uid),
        pw_gid=Int(c_pwuid.pw_gid),
        pw_gecos=_string_or_empty(c_pwuid.pw_gecos),
        pw_dir=_string_or_empty(c_pwuid.pw_dir),
        pw_shell=_string_or_empty(c_pwuid.pw_shell),
    )
    return passwd^


def _getpw_macos(uid: UInt32) raises -> Passwd:
    var passwd_ptr = external_call[
        "getpwuid", Optional[Pointer[_CPasswd, UnsafeUntrackedOrigin[mut=True]]]
    ](uid)
    try:
        return _build_pw_struct(passwd_ptr[])
    except:
        raise Error("user ID not found in the password database: ", uid)


def _getpw_macos(var name: String) raises -> Passwd:
    var passwd_ptr = external_call[
        "getpwnam", Optional[Pointer[_CPasswd, UnsafeUntrackedOrigin[mut=True]]]
    ](name.as_c_string_span())
    try:
        return _build_pw_struct(passwd_ptr[])
    except:
        raise Error("user name not found in the password database: ", name)
