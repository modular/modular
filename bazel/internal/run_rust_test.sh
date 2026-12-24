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
# Runs a libtest binary and writes $XML_OUTPUT_FILE. Without it, Bazel runs a
# second action on the test's executor to wrap test.log in a test.xml that
# names no test.
#
# Usage: run_rust_test.sh [--per-process] <test binary> [libtest args...]
#
# By default the binary runs once, as rust_test runs it, and test.xml has one
# <testcase> for the target. A failure's text is libtest's report from its
# first `failures:` line, or the whole log when the binary dies before it
# writes one.
#
# --per-process runs each test in its own process, as cargo-nextest does. Some
# tests set process environment variables and rely on no other test sharing
# their process. RUST_TEST_PER_PROCESS_PREFIX and
# RUST_TEST_PER_PROCESS_EXCLUDE_PREFIX narrow libtest's filtered listing
# by literal name prefix before Bazel sharding.
# RUST_TEST_PER_PROCESS_REQUIRE_TESTS=1 fails an empty listing. test.xml has a
# <testcase> per test, with the test's log as a failure's text.

set -euo pipefail

per_process=0
if [[ "$1" == --per-process ]]; then
    per_process=1
    shift
fi
bin="$1"
shift

# Escapes text for XML. It drops bytes that aren't UTF-8 and the control
# characters XML 1.0 forbids: either one makes the whole file unreadable.
xml_escape() {
    # iconv exits 1 when it drops a byte.
    { iconv -f UTF-8 -t UTF-8 -c 2>/dev/null || (($? == 1)); } |
        LC_ALL=C sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/"/\&quot;/g' |
        LC_ALL=C tr -d '\000-\010\013\014\016-\037'
}

# Writes a <testcase> named $1 for a test that exited with code $2. A failure's
# text is stdin.
testcase_xml() {
    printf '<testcase name="%s">' "$(printf '%s' "$1" | xml_escape)"
    if (($2 != 0)); then
        printf '<failure message="exited with code %d">' "$2"
        xml_escape
        printf '</failure>'
    fi
    printf '</testcase>\n'
}

# Writes test.xml around the <testcase> elements on stdin, for $1 tests of which
# $2 failed.
write_test_xml() {
    {
        printf '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites>\n'
        printf '<testsuite name="%s" tests="%d" failures="%d">\n' \
            "$(printf '%s' "${TEST_TARGET:-$bin}" | xml_escape)" "$1" "$2"
        cat
        printf '</testsuite>\n</testsuites>\n'
    } >"${XML_OUTPUT_FILE:-/dev/null}"
}

run_once() {
    local log rc failure
    log="$(mktemp "${TEST_TMPDIR:-/tmp}/rust_test.XXXXXX")"
    # tee keeps test.log current, so a test that times out still shows its
    # output.
    set +e
    "$bin" "$@" 2>&1 | tee "$log"
    rc="${PIPESTATUS[0]}"
    set -e

    failure="$log"
    if LC_ALL=C grep -qx 'failures:' "$log"; then
        failure="$log.failures"
        LC_ALL=C sed -n '/^failures:$/,$p' "$log" >"$failure"
    fi
    testcase_xml "${TEST_TARGET:-$bin}" "$rc" <"$failure" |
        write_test_xml 1 "$((rc != 0))"
    exit "$rc"
}

# Runs one test in its own process and writes its <testcase> to a fragment of
# test.xml. A failure is recorded by name and its log goes to test.log.
# shellcheck disable=SC2329  # xargs runs it.
run_one() {
    local name="$1"
    shift
    local base rc=0
    base="$logs/$(printf '%s' "$name" | tr '/: ' '___')"
    "$bin" "$name" "$@" >"$base.log" 2>&1 || rc=$?
    if ((rc != 0)); then
        printf '%s\n' "$name" >>"$logs/failed"
        cat "$base.log"
    fi
    testcase_xml "$name" "$rc" <"$base.log" >"$base.xml"
}

run_per_process() {
    # A binary that can't list its tests would otherwise pass with none run.
    local listing rc=0
    listing="$("$bin" --list --format terse "$@" 2>&1)" || rc=$?
    if ((rc != 0)); then
        printf '%s\n' "$listing"
        printf '%s\n' "$listing" | testcase_xml "${TEST_TARGET:-$bin}" "$rc" |
            write_test_xml 1 1
        exit "$rc"
    fi

    # libtest ORs positional filters. A module passed as another argument
    # would widen a developer's --test_arg instead of restricting it.
    local tests=() line prefix="${RUST_TEST_PER_PROCESS_PREFIX:-}"
    local exclude="${RUST_TEST_PER_PROCESS_EXCLUDE_PREFIX:-}"
    while IFS= read -r line; do
        line="${line%: test}"
        if [[ "$line" == "$prefix"* && ( -z "$exclude" || "$line" != "$exclude"* ) ]]; then
            tests+=("$line")
        fi
    done < <(printf '%s\n' "$listing" | grep ': test$')

    # Otherwise a filter left stale by a renamed module passes silently.
    if [[ "${RUST_TEST_PER_PROCESS_REQUIRE_TESTS:-0}" == 1 && ${#tests[@]} -eq 0 ]]; then
        echo "no test matches: ${prefix:+$prefix }$*"
        exit 1
    fi

    local total_shards="${TEST_TOTAL_SHARDS:-1}"
    local shard_index="${TEST_SHARD_INDEX:-0}"
    if [[ -n "${TEST_SHARD_STATUS_FILE:-}" ]]; then
        touch "$TEST_SHARD_STATUS_FILE"
    fi

    logs="$(mktemp -d "${TEST_TMPDIR:-/tmp}/per-process.XXXXXX")"
    local selected="$logs/selected"
    : >"$selected"
    local i
    for i in "${!tests[@]}"; do
        if ((i % total_shards == shard_index)); then
            printf '%s\0' "${tests[$i]}" >>"$selected"
        fi
    done

    # Replaying positional filters alongside --exact "$name" would run
    # every fully qualified name in every process, even across shards.
    local run_args=(--exact)
    while (($#)); do
        case "$1" in
            --) break ;;
            --exact) ;;
            --skip|--color|--format|--logfile|--test-threads|--shuffle-seed|-Z)
                run_args+=("$1" "$2")
                shift
                ;;
            -*) run_args+=("$1") ;;
        esac
        shift
    done

    local jobs
    jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
    export bin logs
    export -f xml_escape testcase_xml run_one
    # shellcheck disable=SC2016
    xargs -0 -P "$jobs" -I{} bash -c 'set -euo pipefail; run_one "$@"' _ {} "${run_args[@]}" <"$selected"

    local count failed=0 fragment
    count="$(tr -cd '\0' <"$selected" | wc -c | tr -d ' ')"
    if [[ -s "$logs/failed" ]]; then
        failed="$(wc -l <"$logs/failed" | tr -d ' ')"
    fi
    for fragment in "$logs"/*.xml; do
        if [[ -e "$fragment" ]]; then
            cat "$fragment"
        fi
    done | write_test_xml "$count" "$failed"

    if ((failed > 0)); then
        echo "$failed of $count tests failed:"
        sort "$logs/failed"
        exit 1
    fi
    echo "$count tests passed, each in its own process."
    exit 0
}

if ((per_process)); then
    run_per_process "$@"
else
    run_once "$@"
fi
