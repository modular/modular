#!/bin/bash
##===----------------------------------------------------------------------===##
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
##===----------------------------------------------------------------------===##

# Unversioned exports can satisfy ROCm COMGR's versioned references to
# incompatible LLVM or Clang definitions when Mojo runs a program in-process.
set -euo pipefail

readonly readelf="$1"
shift

for library in "$@"; do
  "$readelf" --dyn-symbols --demangle "$library" |
    awk -v lib="$library" '
      $5 ~ /^(GLOBAL|WEAK)$/ && $6 ~ /^(DEFAULT|PROTECTED)$/ &&
      $7 != "UND" && /(llvm|clang)::/ {
        found = 1
        if ($NF !~ /@/ && ++unversioned <= 5)
          print lib ": unversioned export: " $0
      }
      END {
        if (!found)
          print lib ": no LLVM or Clang exports found"
        if (unversioned)
          print lib ": " unversioned " unversioned exports"
        exit (!found || unversioned > 0)
      }'
done
