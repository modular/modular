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
# tests.mojo
# Tests for testing-reference.mdx claims that hold inside one process: the
# TestSuite API, flag parsing through cli_args, and each assertion's pass
# condition and failure message.
#
# Not tested here (process behavior; see test_testing_reference.sh):
#   - Discovery, the linear-type compile error, printed reports, output
#     streams, exit status, colors, and the page's code blocks.
#   - assert_is(), assert_is_not(), and assert_equal_pyobj(), which need
#     Python objects.
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_raises,
    assert_true,
    TestSuite,
)
from std.testing.suite import TestSuiteReport
from std.utils.numerics import nan


def error_text(var error: Error) -> String:
    return String(error)


# ===-------------------------------------------------------------------=== #
# The TestSuite type
# ===-------------------------------------------------------------------=== #


def target_passes() raises:
    pass


def target_fails() raises:
    raise Error("target failed")


def target_unregistered() raises:
    pass


def report_for(
    var args: List[StaticString], skip_target_passes: Bool = False
) raises -> TestSuiteReport:
    var suite = TestSuite(cli_args=args^)
    suite.test[target_passes]()
    suite.test[target_fails]()
    if skip_target_passes:
        suite.skip[target_passes]()
    var report: TestSuiteReport
    try:
        report = suite.generate_report()
    except e:
        suite^.abandon()
        raise e^
    suite^.abandon()
    return report^


def test_generate_report_counts_without_raising() raises:
    var report = report_for(List[StaticString]())
    assert_equal(report.passed, 1)
    assert_equal(report.failures, 1)
    assert_equal(report.skipped, 0)
    assert_equal(len(report.reports), 2)


def test_tests_run_in_registration_order() raises:
    var report = report_for(List[StaticString]())
    assert_equal(report.reports[0].name, "target_passes")
    assert_equal(report.reports[1].name, "target_fails")


def test_skip_reports_skip() raises:
    var report = report_for(List[StaticString](), skip_target_passes=True)
    assert_equal(report.skipped, 1)
    assert_equal(report.passed, 0)


def test_skip_wins_over_only() raises:
    var report = report_for(
        ["prog", "--only", "target_passes"], skip_target_passes=True
    )
    assert_equal(report.skipped, 2)


def test_skipping_an_unregistered_test_raises() raises:
    var suite = TestSuite(cli_args=List[StaticString]())
    suite.test[target_passes]()
    suite.skip[target_unregistered]()
    try:
        _ = suite.generate_report()
    except e:
        suite^.abandon()
        assert_true("not registered" in String(e))
        return
    suite^.abandon()
    raise Error("skipping an unregistered test didn't raise")


def test_skip_all_argument() raises:
    var suite = TestSuite(cli_args=List[StaticString]())
    suite.test[target_passes]()
    var report: TestSuiteReport
    try:
        report = suite.generate_report(skip_all=True)
    except e:
        suite^.abandon()
        raise e^
    suite^.abandon()
    assert_equal(report.skipped, 1)


def test_empty_cli_args_reads_no_flags() raises:
    var report = report_for(List[StaticString]())
    assert_equal(report.skipped, 0)


def test_first_cli_arg_is_the_program_name() raises:
    var report = report_for(["--only"])
    assert_equal(report.skipped, 0)


# ===-------------------------------------------------------------------=== #
# Command-line flags
# ===-------------------------------------------------------------------=== #


def test_only_and_skip() raises:
    assert_equal(report_for(["prog", "--only", "target_passes"]).skipped, 1)
    assert_equal(
        report_for(["prog", "--skip", "target_passes", "target_fails"]).skipped,
        2,
    )
    assert_equal(report_for(["prog", "--skip-all"]).skipped, 2)


def test_flag_errors() raises:
    with assert_raises(contains="invalid argument"):
        _ = report_for(["prog", "--verbose"])
    with assert_raises(contains="expected test name"):
        _ = report_for(["prog", "--only"])
    with assert_raises(contains="does not take any arguments"):
        _ = report_for(["prog", "--skip-all", "target_passes"])
    with assert_raises(contains="not found in suite: target_missing"):
        _ = report_for(["prog", "--only", "target_missing"])
    with assert_raises(contains="not found in suite: --skip"):
        _ = report_for(
            ["prog", "--only", "target_passes", "--skip", "target_fails"]
        )


# ===-------------------------------------------------------------------=== #
# Assertion functions
# ===-------------------------------------------------------------------=== #


def test_assert_true_and_false_defaults() raises:
    try:
        assert_true(False)
    except e:
        assert_true("condition was unexpectedly False" in String(e))
    else:
        raise Error("assert_true didn't raise")
    try:
        assert_false(True)
    except e:
        assert_true("condition was unexpectedly True" in String(e))
    else:
        raise Error("assert_false didn't raise")


def test_messages_start_with_location() raises:
    try:
        assert_true(False, "listener bound")
    except e:
        var text = String(e)
        assert_true(text.startswith("At "))
        assert_true("tests.mojo:" in text)
        assert_true("AssertionError: listener bound" in text)
        return
    raise Error("assert_true didn't raise")


def test_comparison_message() raises:
    try:
        assert_equal(8080, 8081, "HTTP alt port")
    except e:
        var text = String(e)
        assert_true("`left == right` comparison failed:" in text)
        assert_true("left: 8080" in text)
        assert_true("right: 8081" in text)
        assert_true("reason: HTTP alt port" in text)
    else:
        raise Error("assert_equal didn't raise")
    try:
        assert_not_equal(443, 443)
    except e:
        assert_true("`left != right` comparison failed:" in String(e))
    else:
        raise Error("assert_not_equal didn't raise")


def test_optional_overload() raises:
    var bound: Optional[Int] = 8080
    assert_equal(bound, 8080)
    var missing: Optional[Int] = None
    try:
        assert_equal(missing, 8080)
    except e:
        assert_true("left: None" in String(e))
        return
    raise Error("an empty Optional passed")


def test_span_and_string_overloads() raises:
    var ports: List[Int] = [80, 443]
    var expected: List[Int] = [80, 443]
    assert_equal(Span(ports), Span(expected))
    var host = "localhost:8080"
    assert_equal(host[byte=0:9], "localhost")
    var configured = "alpha beta"
    var discovered = String("alpha beta")
    assert_equal(List(configured.split(" ")), List(discovered.split(" ")))


def test_almost_equal_formula() raises:
    assert_almost_equal(1000.0, 1009.0, rtol=0.01)
    with assert_raises(contains="is not close to"):
        assert_almost_equal(1000.0, 1011.0, rtol=0.01)
    assert_almost_equal(0.0, 1e-9)


def test_almost_equal_nan() raises:
    var missing = nan[DType.float64]()
    with assert_raises():
        assert_almost_equal(missing, missing)
    assert_almost_equal(missing, missing, equal_nan=True)


def test_almost_equal_message() raises:
    try:
        assert_almost_equal(1.0, 2.0, msg="latency")
    except e:
        var text = String(e)
        assert_true("1.0 is not close to 2.0" in text)
        assert_true("with a diff of 1.0" in text)
        assert_true("(latency)" in text)
        return
    raise Error("assert_almost_equal didn't raise")


def test_assert_raises_messages() raises:
    try:
        with assert_raises():
            pass
    except e:
        var text = String(e)
        assert_true("Didn't raise at" in text)
        assert_true("tests.mojo:" in text)
        return
    raise Error("assert_raises passed without an error")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
