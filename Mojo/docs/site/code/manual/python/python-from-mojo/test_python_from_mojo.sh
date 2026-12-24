#!/usr/bin/env bash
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
# Calling Python from Mojo page: manual test suite. See README.md.
#
# Tests the claims that need files on disk or a fresh process: the page's
# examples run as written, importing a local Python module, and
# `Python.add_to_path()`. Extracts the examples from the page itself, so the
# code it runs matches the page.
#
# Requires `mojo` on PATH, and NumPy and Matplotlib in the Python that Mojo
# uses. Run on macOS and on Linux.

set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PAGE="$SCRIPT_DIR/../../../../manual/python/python-from-mojo.mdx"
command -v mojo > /dev/null || { echo "mojo not on PATH"; exit 2; }
OS=$(uname -s)

WORKDIR=$(mktemp -d /tmp/mojo-python-from-mojo-test.XXXXXX)
trap 'rm -rf "$WORKDIR"' EXIT
cd "$WORKDIR" || exit 2
export MODULAR_CACHE_DIR="$WORKDIR/cache"

pass=0
fail=0

report() {  # report <number> <claim> <status>: 0 passes, anything else fails
    if [[ $3 == 0 ]]; then
        echo "PASS $1 $2"
        pass=$((pass + 1))
    else
        echo "FAIL $1 $2"
        fail=$((fail + 1))
    fi
}

extract_titled() {  # extract_titled <lang> <title> <out-file>
    mkdir -p "$(dirname "$3")"
    awk -v t="\`\`\`$1 title=\"$2\"" '
        $0 == t { on = 1; next }
        on && /^```/ { exit }
        on { print }' "$PAGE" > "$3"
    [[ -s "$3" ]] || { echo "could not extract $2"; exit 2; }
}

extract_after() {  # extract_after <heading> <out-file>: first mojo block
    awk -v h="$1" '
        $0 == h { seen = 1; next }
        seen && !on && $0 == "```mojo" { on = 1; next }
        on && /^```/ { exit }
        on { print }' "$PAGE" > "$2"
    [[ -s "$2" ]] || { echo "could not extract the block after $1"; exit 2; }
}

expect() {  # expect <number> <claim> <expected-output> <command...>
    local n=$1 claim=$2 want=$3
    shift 3
    local got
    got=$("$@" 2> err.txt)
    [[ $? == 0 && "$got" == *"$want"* ]]
    report "$n" "$claim" $?
}

extract_titled mojo sine.mojo sine.mojo
extract_titled python ratios.py ratios.py
extract_titled mojo display.mojo display.mojo
extract_after "## Run Python source" spelling.mojo
extract_after "## Work with Python objects" objects.mojo
extract_after "## Share memory with NumPy" numpy_view.mojo
extract_after "## Handle Python errors" errors.mojo

# --- Run Matplotlib from Mojo ---

expect 1 "sine.mojo runs and prints its message" "Saved sine.png" \
    mojo run sine.mojo
[[ -s sine.png ]] && file sine.png | grep -q "PNG image"
report 2 "sine.mojo writes sine.png without a display" $?

# --- Import a local Python module ---

expect 3 "display.mojo imports ratios.py from its own directory" "16/9" \
    mojo run display.mojo
mkdir -p elsewhere
(cd elsewhere && mojo run ../display.mojo) > out.txt 2>&1
grep -q "16/9" out.txt
report 4 "the import works from another working directory" $?

mkdir -p tools/python
cp ratios.py tools/python/ratios.py
cat > add_path.mojo <<'EOF'
from std.python import Python

def main() raises:
    Python.add_to_path("tools/python")
    var ratios = Python.import_module("ratios")
    print(ratios.aspect_ratio(1280, 720))
EOF
mkdir -p tools_only
cp add_path.mojo tools_only/
mv tools tools_only/
expect 5 "Python.add_to_path() accepts a relative path" "16/9" \
    bash -c "cd tools_only && mojo run add_path.mojo"
sed "s|\"tools/python\"|\"$WORKDIR/tools_only/tools/python\"|" \
    add_path.mojo > tools_only/add_abs.mojo
expect 6 "Python.add_to_path() accepts an absolute path" "16/9" \
    bash -c "cd elsewhere && mojo run ../tools_only/add_abs.mojo"
! (cd elsewhere && mojo run ../tools_only/add_path.mojo) > out.txt 2>&1 &&
    grep -q "No module named 'ratios'" out.txt
report 7 "a relative path starts from the working directory" $?

mojo build display.mojo -o display > /dev/null 2>&1
expect 8 "a program built beside ratios.py imports it" "16/9" \
    bash -c "cd elsewhere && ../display"

mkdir -p bin
mojo build display.mojo -o bin/display > /dev/null 2>&1
! bin/display > out.txt 2>&1 &&
    grep -q "No module named 'ratios'" out.txt
report 9 "a built program searches its own directory, not the source's" $?
cp ratios.py bin/
expect 10 "a built program imports a module beside the executable" "16/9" \
    bash -c "cd elsewhere && ../bin/display"

# --- The rest of the page's examples, run as written ---

expect 11 "the difflib example prints optimize" "optimize" \
    mojo run spelling.mojo
expect 12 "the collections example prints its comment" \
    "[256, 1024, 4096] {'axis': 0, 'dtype': 'float32'} (2, 3)" \
    mojo run objects.mojo
expect 13 "the NumPy example doubles the array in place" \
    "[ 2  4  6  8 10 12 14 16 18 20]" mojo run numpy_view.mojo
expect 14 "the error example prints the JSON message" \
    "bad config: Expecting property name enclosed in double quotes" \
    mojo run errors.mojo

expect 15 "tests.mojo passes" "0 failed" mojo run "$SCRIPT_DIR/tests.mojo"

echo
echo "$OS: $pass passed, $fail failed"
[[ $fail == 0 ]]
