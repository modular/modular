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
# Testing page: manual test suite. See README.md.
#
# Tests the process behavior that testing.mdx describes: discovery, the
# report, output streams, exit status, flags, aborts, the shell loop, and
# colors. Extracts the page's example files and fragments from the page
# itself, so the code it runs matches the page.
#
# Requires `mojo` on PATH. Run on macOS and on Linux.

set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PAGE="$SCRIPT_DIR/../../../tools/testing.mdx"
command -v mojo > /dev/null || { echo "mojo not on PATH"; exit 2; }
OS=$(uname -s)

WORKDIR=$(mktemp -d /tmp/mojo-testing-test.XXXXXX)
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

extract_titled() {  # extract_titled <title> <out-file>
    mkdir -p "$(dirname "$2")"
    awk -v t="\`\`\`mojo title=\"$1\"" '
        $0 == t { on = 1; next }
        on && /^```/ { exit }
        on { print }' "$PAGE" > "$2"
    [[ -s "$2" ]] || { echo "could not extract $1"; exit 2; }
}

extract_after() {  # extract_after <heading> <lang> <out-file>: first block
    awk -v h="$1" -v f="\`\`\`$2" '
        $0 == h { seen = 1; next }
        seen && !on && $0 == f { on = 1; next }
        on && /^```/ { exit }
        on { print }' "$PAGE" > "$3"
    [[ -s "$3" ]] || { echo "could not extract $2 block after $1"; exit 2; }
}

extract_titled src/netutil/port.mojo src/netutil/port.mojo
extract_titled test/test_port.mojo test/test_port.mojo
extract_titled test/test_session.mojo test/test_session.mojo
extract_titled test/test_queue.mojo test/test_queue.mojo
extract_titled test/test_port_random.mojo test/test_port_random.mojo
extract_after "## Check values" mojo assert_true_fragment.mojo
extract_after "## Choose which tests run" mojo skip_main.mojo
extract_after "## Run every test file" bash run_all.sh

run() {  # run <file> [args...]: run a test file with src on the import path
    local file=$1
    shift
    mojo run -I src "$file" "$@"
}

# --- Write a test file / Run the tests -----------------------------------

run test/test_port.mojo > out.txt 2> err.txt
status=$?
report 1 "test_port.mojo passes and exits 0" "$status"
grep -q "Running 3 tests" out.txt && grep -q "3 passed" out.txt
report 2 "passing report goes to stdout" $?
! grep -q "Running" err.txt
report 3 "passing report isn't on stderr" $?
grep -Eq "pass \[ [0-9]+\.[0-9]{3} \] test_parses_decimal_port" out.txt
report 4 "report line: result, time in ms, name" $?
awk '/pass/ { print $NF }' out.txt | tr '\n' ' ' |
    grep -q "test_parses_decimal_port test_rejects_port_zero test_rejects_non_digits"
report 5 "tests run in file order" $?

sed 's/assert_equal(parse_port("8080"), 8080)/assert_equal(parse_port("8080"), 8081, "HTTP alt port")/' \
    test/test_port.mojo > test/test_port_fail.mojo
run test/test_port_fail.mojo > out.txt 2> err.txt
status=$?
if [[ $status == 1 ]]; then r=0; else r=1; fi
report 6 "a failed test makes the program exit 1" "$r"
[[ ! -s out.txt ]] && grep -q "Unhandled exception" err.txt && grep -q "1 failed" err.txt
report 7 "failing report goes to stderr after the unhandled-error message" $?
grep -Eq "test_port_fail.mojo:[0-9]+:[0-9]+: AssertionError" err.txt &&
    grep -q "left: 8080" err.txt && grep -q "right: 8081" err.txt &&
    grep -q "reason: HTTP alt port" err.txt
report 8 "failure shows location, both values, and the message" $?
grep -q "pass .* test_rejects_non_digits" err.txt
report 9 "a failed test doesn't stop later tests" $?
grep -q "stack-trace-on-error" err.txt
report 10 "failure output includes the stack-trace hint" $?

sigtest() {  # sigtest <signature>: run a file whose test has this signature
    cat > sig.mojo << EOF
from std.testing import TestSuite


def test_ok() raises:
    pass


$1
    pass


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
EOF
    mojo run sig.mojo > out.txt 2> err.txt
}
sigtest "def test_no_raises():"
[[ $? == 1 ]] && grep -q "'test_no_raises' has nonconforming signature" err.txt &&
    ! grep -q "Running" err.txt out.txt
report 11 "a test without raises stops the suite before any test runs" $?
sigtest "def test_with_arg(count: Int) raises:"
grep -q "nonconforming signature" err.txt
report 12 "a test that takes an argument is nonconforming" $?
cat > sig.mojo << 'EOF'
from std.testing import TestSuite


def test_ok() raises:
    pass


def test_returns() raises -> Int:
    return 1


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
EOF
mojo run sig.mojo > out.txt 2> err.txt
grep -q "nonconforming signature" err.txt
report 13 "a test that returns a value is nonconforming" $?
cat > method.mojo << 'EOF'
from std.testing import TestSuite


struct Checks:
    @staticmethod
    def test_inside_struct() raises:
        raise Error("struct method ran")


def test_ok() raises:
    pass


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
EOF
mojo run method.mojo > out.txt 2> err.txt
grep -q "Running 1 tests" out.txt
report 14 "discovery skips functions defined inside a struct" $?

# --- Check values ---------------------------------------------------------

cat > nowrite.mojo << 'EOF'
from std.testing import assert_equal


@fieldwise_init
struct Endpoint(Equatable):
    var port: Int


def main() raises:
    assert_equal(Endpoint(80), Endpoint(80))
EOF
mojo run nowrite.mojo > out.txt 2>&1; rc=$?
[[ $rc != 0 ]] && grep -q "Equatable & Writable" out.txt
report 15 "assert_equal on an Equatable-only type doesn't compile" $?
{
    echo "from netutil.port import parse_port"
    echo "from std.testing import assert_true"
    echo ""
    echo ""
    echo "def main() raises:"
    sed 's/^/    /' assert_true_fragment.mojo
} > fragment_check.mojo
check 16 "the assert_true fragment compiles and passes" run fragment_check.mojo

# --- Test errors ----------------------------------------------------------

cat > typed_nowrite.mojo << 'EOF'
from std.testing import assert_raises


@fieldwise_init
struct Timeout:
    var seconds: Int


def connect() raises Timeout:
    raise Timeout(30)


def main() raises:
    with assert_raises():
        connect()
EOF
mojo run typed_nowrite.mojo > out.txt 2>&1; rc=$?
[[ $rc != 0 ]] && grep -q "cannot implicitly convert" out.txt
report 17 "assert_raises() doesn't compile with a non-Writable typed error" $?
cat > typed_try.mojo << 'EOF'
from std.testing import assert_equal


@fieldwise_init
struct Timeout:
    var seconds: Int


def connect() raises Timeout:
    raise Timeout(30)


def main() raises:
    try:
        connect()
    except e:
        assert_equal(e.seconds, 30)
        return
    raise Error("connect() didn't raise")
EOF
check 17b "try/except catches a non-Writable typed error" mojo run typed_try.mojo

cat > abort_mid.mojo << 'EOF'
from std.os import abort
from std.testing import TestSuite


def test_before() raises:
    pass


def test_aborts() raises:
    abort("lost connection")


def test_after() raises:
    pass


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
EOF
mojo run abort_mid.mojo > out.txt 2> err.txt
status=$?
[[ $status != 0 ]] && ! grep -q "test_before" out.txt err.txt
report 18 "an abort ends the run with no report and a nonzero status" $?

# --- Choose which tests run -----------------------------------------------

run test/test_port.mojo --only test_rejects_port_zero > out.txt 2>&1
grep -q "pass .* test_rejects_port_zero" out.txt &&
    grep -q "skip .* test_parses_decimal_port" out.txt &&
    grep -q "skip .* test_rejects_non_digits" out.txt
report 19 "--only runs the named test and reports the rest as skip" $?
run test/test_port.mojo --skip test_rejects_port_zero test_rejects_non_digits > out.txt 2>&1
grep -q "1 passed , 0 failed , 2 skipped" out.txt
report 20 "--skip takes several space-separated names" $?
run test/test_port.mojo --skip-all > out.txt 2>&1
grep -q "0 passed , 0 failed , 3 skipped" out.txt
report 21 "--skip-all runs nothing and lists every test" $?
for args in "--verbose" "--only test_missing" "--only test_rejects_port_zero --skip test_parses_decimal_port"; do
    # shellcheck disable=SC2086
    run test/test_port.mojo $args > out.txt 2> err.txt
    rc=$?
    if [[ $rc == 1 ]] && ! grep -q "Running" out.txt err.txt; then
        report 22 "bad arguments fail before a test runs ($args)" 0
    else
        report 22 "bad arguments fail before a test runs ($args)" 1
    fi
done

{
    sed '/^def main() raises:/,$d' test/test_port.mojo
    cat skip_main.mojo
} > test/test_port_skip.mojo
run test/test_port_skip.mojo > out.txt 2>&1
grep -q "skip .* test_rejects_non_digits" out.txt
report 23 "the skip() fragment skips the test" $?
run test/test_port_skip.mojo --only test_rejects_non_digits > out.txt 2>&1
grep -q "skip .* test_rejects_non_digits" out.txt && grep -q "0 passed" out.txt
report 24 "a skip in code wins over --only" $?

# --- Run every test file --------------------------------------------------

mkdir -p loop/test
cp -R src loop/
cp test/test_port.mojo test/test_session.mojo loop/test/
(cd loop && bash ../run_all.sh > /dev/null 2>&1)
report 25 "the shell loop exits 0 when every file passes" $?
cp test/test_port_fail.mojo loop/test/
(cd loop && bash ../run_all.sh > /dev/null 2>&1); rc=$?
if [[ $rc == 1 ]]; then r=0; else r=1; fi
report 26 "the shell loop exits 1 when a file fails" "$r"

run test/test_port.mojo > out.txt 2>&1
! grep -q $'\033\[' out.txt
report 27 "piped output has no color codes" $?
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
python3 on_tty.py mojo run -I src test/test_port.mojo > tty.txt
grep -q "test_parses_decimal_port" tty.txt && grep -q $'\033\[' tty.txt
report 28 "output to a terminal has color codes" $?

# --- Test doubles and lifecycle -------------------------------------------

check 29 "test_session.mojo passes" run test/test_session.mojo
cat > pymock.mojo << 'EOF'
from std.python import Python
from std.testing import assert_equal


def main() raises:
    var mock = Python.import_module("unittest.mock")
    var fetch = mock.MagicMock(return_value=200)
    assert_equal(Int(py=fetch("https://example.com/health")), 200)
    fetch.assert_called_once_with("https://example.com/health")
EOF
check 30 "unittest.mock works on Python objects from Mojo" mojo run pymock.mojo
check 31 "test_queue.mojo passes" run test/test_queue.mojo

# --- Use random inputs ----------------------------------------------------

check 32 "test_port_random.mojo passes" run test/test_port_random.mojo
cat > shared_rng.mojo << 'EOF'
from std.random import random_si64, seed
from std.testing import TestSuite


def test_first() raises:
    print("first", random_si64(0, 1_000_000))


def test_second() raises:
    print("second", random_si64(0, 1_000_000))


def test_seeded() raises:
    seed(7)
    print("seeded", random_si64(0, 1_000_000))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run(quiet=True)
EOF
mojo run shared_rng.mojo > full1.txt 2>&1
mojo run shared_rng.mojo > full2.txt 2>&1
cmp -s full1.txt full2.txt && [[ -s full1.txt ]]
report 33 "without seed(), every run draws the same values" $?
mojo run shared_rng.mojo --only test_second > alone.txt 2>&1
if [[ "$(grep second full1.txt)" != "$(grep second alone.txt)" ]]; then r=0; else r=1; fi
report 34 "--only changes the values an unseeded test draws" "$r"
mojo run shared_rng.mojo --only test_seeded > alone.txt 2>&1
[[ "$(grep seeded full1.txt)" == "$(grep seeded alone.txt)" ]]
report 35 "a test that calls seed() draws the same values alone" $?

# --- If you know another test framework -----------------------------------

mkdir -p priv/src/netutil
cat > priv/src/netutil/digits.mojo << 'EOF'
def _digit_value(byte: UInt8) -> Int:
    return Int(byte) - ord("0")
EOF
cat > priv/test_private.mojo << 'EOF'
from netutil.digits import _digit_value
from std.testing import assert_equal


def main() raises:
    assert_equal(_digit_value(UInt8(ord("7"))), 7)
EOF
check 36 "a test file can import an underscore-named helper" \
    mojo run -I priv/src priv/test_private.mojo
mojo test > out.txt 2>&1; rc=$?
[[ $rc != 0 ]]
report 37 "there's no mojo test command" $?

check 38 "tests.mojo passes" mojo run "$SCRIPT_DIR/tests.mojo"

echo
echo "$OS: $pass passed, $fail failed"
[[ $fail == 0 ]]
