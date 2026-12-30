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
"""Deprecated: The former name of the [`std.path`](/docs/std/path/) package.

Import `Path`, `cwd`, and `dir_separator` from `std.path` instead.
"""

from std.path import Path as _Path, cwd as _cwd, dir_separator as _dir_separator


@deprecated("`std.pathlib` is renamed, import `Path` from `std.path` instead")
comptime Path = _Path
"""Deprecated: Use `Path` from `std.path` instead."""


@deprecated("`std.pathlib` is renamed, import `cwd` from `std.path` instead")
comptime cwd = _cwd
"""Deprecated: Use `cwd` from `std.path` instead."""


@deprecated(
    "`std.pathlib` is renamed, import `dir_separator` from `std.path` instead"
)
comptime dir_separator = _dir_separator
"""Deprecated: Use `dir_separator` from `std.path` instead."""
