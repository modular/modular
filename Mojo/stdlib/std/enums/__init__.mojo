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
"""Converts `enum` values to and from the names of their cases.

Every `enum` and `union` declaration carries the names of its cases. Use these
functions to parse a case name or to write one, instead of keeping a separate
table of names that a new case would make stale. The package is `std.enums`
because `enum` is a keyword and can't name a package.
"""

from .enums import enum_to_string, string_to_enum
