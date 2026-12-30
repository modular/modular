#!/bin/bash
##===----------------------------------------------------------------------===##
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
##===----------------------------------------------------------------------===##
#
# max._core statically embeds this same xgrammar. If the shim exported
# xgrammar's symbols, the loader would merge the two copies — vtables and
# template COMDATs included — and this library would run against another
# module's grammar state. Nothing about that fails loudly: masks come back
# plausible and wrong.
#
# What keeps them apart is not local. xgrammar's own symbols are hidden by the
# repo-wide -fvisibility=hidden the modular C++ toolchain applies to every
# compile, and the fsxg_* entries survive it only because shim.h marks them
# FSXG_API. Neither lever lives in this package, and an edit to either builds
# and passes everywhere else, so the export table is checked here.

set -euo pipefail

readonly nm="$1"
readonly shim="$2"

exported=$("$nm" --dynamic --defined-only --just-symbol-name "$shim")

leaked=$(printf '%s\n' "$exported" | grep xgrammar || true)
if [[ -n "$leaked" ]]; then
  echo "error: the shim exports xgrammar symbols, so the loader can merge them" \
       "with the copy inside max._core and run this library against that" \
       "module's grammar state. Something stopped hiding xgrammar's symbols:" >&2
  printf '%s\n' "$leaked" >&2
  exit 1
fi

entries=$(printf '%s\n' "$exported" | grep -c '^fsxg_' || true)
if [[ "$entries" -eq 0 ]]; then
  echo "error: the shim exports no fsxg_* entry, so nothing can call it." \
       "FSXG_API in shim.h is what keeps these visible under hidden" \
       "visibility." >&2
  exit 1
fi
