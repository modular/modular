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
# Testing reference page: manual test suite. See README.md.
#
# Tests the process behavior that testing-reference.mdx describes:
# discovery, the linear-type compile error, run() arguments, the report,
# output streams, exit status, colors, compile errors, and the page's code
# blocks. Extracts the code blocks from the page itself.
#
# Requires `mojo` on PATH. Run on macOS and on Linux.

set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PAGE="$SCRIPT_DIR/../../../tools/testing-reference.mdx"
command -v mojo > /dev/null || { echo "mojo not on PATH"; exit 2; }
OS=$(uname -s)

WORKDIR=$(mktemp -d /tmp/mojo-testing-reference-test.XXXXXX)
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

check() {  # check <number> <claim> <command...>: passes when the command does
    local n=$1 claim=$2
    shift 2
    "$@" > /dev/null 2>&1
    report "$n" "$claim" $?
}

extract_after() {  # extract_after <heading> <out-file>: first mojo block
    awk -v h="$1" '
        $0 == h { seen = 1; next }
        seen && !on && $0 == "```mojo" { on = 1; next }
        on && /^```/ { exit }
        on { print }' "$PAGE" > "$2"
    [[ -s "$2" ]] || { echo "could not extract the block after $1"; exit 2; }
}

extract_after "### Suite arguments" cli_args_main.mojo
extract_after "### Use the report in code" report_main.mojo
extract_after "### Report the caller's line from a helper" helper.mojo

# A test file with one passing and one failing test, and a main() to add.
suite_file() {  # suite_file <out-file> <main-file>
    {
        echo "from std.testing import assert_equal, TestSuite"
        echo ""
        echo ""
        echo "def test_listener_binds() raises:"
        echo "    pass"
        echo ""
        echo ""
        echo "def test_listener_port() raises:"
        echo "    assert_equal(8080, 8081)"
        echo ""
        echo ""
        grep -v "^from std.testing import TestSuite$" "$2"
    } > "$1"
}

# --- Test discovery -------------------------------------------------------

mkdir -p lib/checks
cat > lib/checks/shared.mojo << 'EOF'
def test_from_another_module() raises:
    raise Error("imported test ran")
EOF
cat > discover.mojo << 'EOF'
from checks.shared import test_from_another_module
from std.testing import TestSuite


def test_local() raises:
    pass


def build_fixture(size: Int) -> Int:
    return size


def main() raises:
    _ = build_fixture(1)
    TestSuite.discover_tests[__functions_in_module()]().run()
EOF
mojo run -I lib discover.mojo > out.txt 2>&1; rc=$?
[[ $rc == 0 ]] && grep -q "Running 1 tests" out.txt
report 1 "discovery ignores imported functions and non-test_ functions" $?

cat > abandoned.mojo << 'EOF'
from std.testing import TestSuite


def test_local() raises:
    pass


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
EOF
mojo run abandoned.mojo > out.txt 2>&1; rc=$?
[[ $rc != 0 ]] && grep -q "TestSuite must be destroyed via" out.txt
report 2 "a suite not ended by run() or abandon() doesn't compile" $?

# --- run() arguments ------------------------------------------------------

printf 'def main() raises:\n    TestSuite.discover_tests[__functions_in_module()]().run(quiet=True)\n' > quiet_main.mojo
suite_file quiet.mojo quiet_main.mojo
mojo run quiet.mojo --skip test_listener_port > out.txt 2>&1; rc=$?
if [[ $rc == 0 && ! -s out.txt ]]; then r=0; else r=1; fi
report 3 "quiet=True prints nothing when no test fails" "$r"
mojo run quiet.mojo > out.txt 2> err.txt
[[ $? == 1 ]] && grep -q "fail .* test_listener_port" err.txt && grep -q "pass .* test_listener_binds" err.txt
report 4 "quiet=True still raises with the full report on failure" $?

printf 'def main() raises:\n    TestSuite.discover_tests[__functions_in_module()]().run(skip_all=True)\n' > skipall_main.mojo
suite_file skipall.mojo skipall_main.mojo
mojo run skipall.mojo > out.txt 2>&1; rc=$?
[[ $rc == 0 ]] && grep -q "0 passed , 0 failed , 2 skipped" out.txt
report 5 "skip_all=True reports every test as skip" $?

# --- Suite arguments and the report in code -------------------------------

printf 'from std.testing import TestSuite\n\n\ndef test_listener_binds() raises:\n    pass\n\n\n' > cli_args.mojo
grep -v "^from std.testing import TestSuite$" cli_args_main.mojo >> cli_args.mojo
mojo run cli_args.mojo --verbose input.txt > out.txt 2>&1; rc=$?
[[ $rc == 0 ]] && grep -q "pass .* test_listener_binds" out.txt
report 6 "the cli_args block lets the program take its own arguments" $?

{
    grep "^from " report_main.mojo
    echo "from std.testing import assert_equal"
    echo ""
    echo ""
    echo "def test_listener_binds() raises:"
    echo "    pass"
    echo ""
    echo ""
    echo "def test_listener_port() raises:"
    echo "    assert_equal(8080, 8081)"
    echo ""
    echo ""
    grep -v "^from " report_main.mojo
} > report_code.mojo
mojo run report_code.mojo > out.txt 2> err.txt; rc=$?
[[ $rc == 0 ]] && grep -q "1 passed, 1 failed" out.txt
report 7 "the generate_report() block reports a failure without raising" $?

# --- Command-line flags ---------------------------------------------------

printf 'def main() raises:\n    TestSuite.discover_tests[__functions_in_module()]().run()\n' > plain_main.mojo
suite_file plain.mojo plain_main.mojo
n=8
for args in "--only" "--skip" "--skip-all test_listener_binds" "--verbose" \
    "--only test_missing" "--only test_listener_binds --skip test_listener_port"; do
    # shellcheck disable=SC2086
    mojo run plain.mojo $args > out.txt 2> err.txt
    status=$?
    [[ $status == 1 ]] && ! grep -q "Running" out.txt err.txt
    report "$n" "invalid flags fail with status 1 and no report ($args)" $?
    n=$((n + 1))
done

# --- The report -----------------------------------------------------------

mojo run plain.mojo > out.txt 2> err.txt
head_line=$(grep -m1 "Running" err.txt)
if [[ $head_line == *"Running 2 tests for "*"/plain.mojo"* ]]; then r=0; else r=1; fi
report 14 "the report starts with the test count and file path" "$r"
grep -Eq "^    (pass|fail) \[ [0-9]+\.[0-9]{3} \] test_" err.txt
report 15 "each test line has result, time with three decimals, name" $?
grep -A1 "fail .* test_listener_port" err.txt | grep -q "AssertionError"
report 16 "a failed test's message follows its line" $?
grep -q "^--------" err.txt &&
    grep -Eq "Summary \[ [0-9]+\.[0-9]{3} \] 2 tests run: 1 passed , 1 failed , 0 skipped" err.txt
report 17 "the summary line gives total time and counts" $?
tail -3 err.txt | grep -q "plain.mojo.*failed!"
report 18 "a last line says the suite failed" $?
grep -q "stack-trace-on-error" err.txt
report 19 "failure output includes the stack-trace hint" $?

cat > on_tty.py << 'EOF'
# Runs a command with stdout on a pseudo-terminal and prints what it wrote.
# Reads before closing the follower: macOS drops unread output on close.
import os
import pty
import select
import subprocess
import sys

leader, follower = pty.openpty()
subprocess.run(sys.argv[1:], stdout=follower, stderr=subprocess.DEVNULL)
data = b""
while select.select([leader], [], [], 0.5)[0]:
    chunk = os.read(leader, 4096)
    if not chunk:
        break
    data += chunk
os.close(follower)
sys.stdout.buffer.write(data)
EOF
python3 on_tty.py mojo run plain.mojo --skip test_listener_port > tty.txt
grep -q "test_listener_binds" tty.txt && grep -q $'\033\[' tty.txt
report 20 "the report uses colors when stdout is a terminal" $?
mojo run plain.mojo --skip test_listener_port > out.txt 2>&1
! grep -q $'\033\[' out.txt
report 21 "the report has no colors when piped" $?

cat > abort.mojo << 'EOF'
from std.os import abort
from std.testing import TestSuite


def test_before() raises:
    pass


def test_aborts() raises:
    abort("lost connection")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
EOF
mojo run abort.mojo > out.txt 2> err.txt; rc=$?
[[ $rc != 0 ]] && grep -q "ABORT: .*lost connection" out.txt && grep -q "crashed" err.txt &&
    ! grep -q "Running" out.txt err.txt
report 22 "an abort prints its message on stdout, a crash on stderr, no report" $?

# --- Assertion functions --------------------------------------------------

check 23 "tests.mojo passes" mojo run "$SCRIPT_DIR/tests.mojo"

cat > python_asserts.mojo << 'EOF'
from std.python import Python, PythonObject
from std.testing import assert_equal_pyobj, assert_is, assert_is_not


def main() raises:
    var builtins = Python.import_module("builtins")
    var first = builtins.object()
    var second = builtins.object()
    assert_is(first, first)
    assert_is_not(first, second)
    assert_equal_pyobj(PythonObject(3), PythonObject(3))
EOF
check 23b "assert_is(), assert_is_not(), and assert_equal_pyobj() work" \
    mojo run python_asserts.mojo

cat > almost_int.mojo << 'EOF'
from std.testing import assert_almost_equal


def main() raises:
    assert_almost_equal(Int32(100), Int32(100))
EOF
mojo run almost_int.mojo > out.txt 2>&1; rc=$?
[[ $rc != 0 ]] && grep -q "only supports floating-point types" out.txt
report 24 "assert_almost_equal() doesn't compile for integer types" $?

{
    cat helper.mojo
    echo ""
    echo ""
    echo "def main() raises:"
    echo "    assert_port(\"80\", 81)"
} > helper_check.mojo
call_line=$(grep -n 'assert_port("80", 81)' helper_check.mojo | cut -d: -f1)
mojo run helper_check.mojo > out.txt 2>&1
grep -q "helper_check.mojo:$call_line:" out.txt
report 25 "an inline helper reports its caller's line" $?
sed '/^@inline(.always)$/d' helper_check.mojo > helper_noinline.mojo
inner_line=$(grep -n "location=call_location()" helper_noinline.mojo | cut -d: -f1)
mojo run helper_noinline.mojo > out.txt 2>&1
grep -q "helper_noinline.mojo:$inner_line:" out.txt
report 26 "without @inline(.always), the location is inside the helper" $?

cat > span_location.mojo << 'EOF'
from std.reflection import call_location
from std.testing import assert_equal


def main() raises:
    var ports: List[Int] = [80, 443]
    var expected: List[Int] = [80, 443]
    assert_equal(Span(ports), Span(expected), location=call_location())
EOF
mojo run span_location.mojo > out.txt 2>&1; rc=$?
[[ $rc != 0 ]]
report 27 "the Span overload of assert_equal() takes no location" $?

echo
echo "$OS: $pass passed, $fail failed"
[[ $fail == 0 ]]
