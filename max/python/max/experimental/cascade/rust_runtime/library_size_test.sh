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
# Fails when a shared library given as an argument is LIMIT_MB or larger.
#
# The tokenizer tables are data that serving maps from a file, never part of a
# library. A library that grows past the limit has most likely linked tables
# again, which puts the wheel over PyPI's size limit.

set -euo pipefail

limit=$((${LIMIT_MB:?} * 1024 * 1024))
checked=0
status=0
for path in "$@"; do
    case "$path" in
    *.so | *.dylib) ;;
    *) continue ;;
    esac
    size=$(wc -c <"$path")
    size=$((size))
    checked=$((checked + 1))
    if ((size >= limit)); then
        echo "FAIL: $path is $size bytes, over the ${LIMIT_MB} MB limit" >&2
        status=1
    else
        echo "ok: $path is $size bytes"
    fi
done
if ((checked == 0)); then
    echo "FAIL: no shared library among the arguments: $*" >&2
    exit 1
fi
exit "$status"
