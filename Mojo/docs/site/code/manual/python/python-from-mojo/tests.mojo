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
# Tests for the python-from-mojo.mdx claims that hold inside one process.
#
# Compiler verified: 2026-12-11, Mojo 1.3.0.dev2026121017 (07012fe3) with
# Python 3.12 and NumPy 2.5.
# Last updated: 2026-12-11
#
# Page claims, and where each is verified
#
#   1. `copy_to_numpy_array()` copies Mojo data into a new, contiguous
#      `float64` array. -> test_copy_to_numpy_array_copies
#   2. The compiler doesn't check Python code: a misspelled attribute
#      compiles and fails at runtime. -> test_misspelled_attribute_fails_at_runtime
#   3. Importing a module twice returns the same module object.
#      -> test_import_returns_the_cached_module
#   4. Built-in functions live in `builtins`. -> test_builtins_module
#   5. `Python.evaluate()` returns an expression's value by default, and a
#      module with `file=True`. -> test_evaluate_expression,
#      test_evaluate_file_returns_a_module (the page's difflib example)
#   6. `Bool`, integer, floating-point, and string values convert implicitly.
#      -> test_implicit_conversions
#   7. List, dictionary, and set literals and `Python.tuple()` build Python
#      collections. -> test_collection_literals (the page's example output)
#   8. A default `PythonObject` and `Python.none()` are `None`.
#      -> test_default_object_is_none
#   9. Copying a `PythonObject` shares the Python object.
#      -> test_copy_shares_the_object
#  10. `builtins.list()` makes a separate, shallow copy whose elements are
#      shared. -> test_shallow_copy_shares_elements
#  11. On a `PythonObject`, `copy()` is Mojo's method, and it returns another
#      reference to the same list. -> test_mojo_copy_method_is_not_python_copy
#  12. `from_numpy_array()` shares memory: writes through the span appear in
#      the array. -> test_from_numpy_array_shares_memory (the page's example)
#  13. `from_numpy_array()` requires a 1-D, C-contiguous array whose dtype
#      matches. -> test_from_numpy_array_rejects_*
#  14. A Python exception arrives as an `Error` with the exception's message
#      but not its type. -> test_python_error_keeps_message,
#      test_key_error_message_is_the_key
#
# Claims that need files on disk or a second process (the page's titled
# examples, local imports, and `Python.add_to_path()`) are in
# `test_python_from_mojo.sh`.
#
# Not tested:
#   - That `mojo build` doesn't bundle Python. Nothing a test can observe.
#   - The overhead comparison. Timings vary by machine.
#   - That resizing an array invalidates the span. The result is undefined.
from std.math import pi, sin
from std.python import Python, PythonObject
from std.python.numpy import copy_to_numpy_array, from_numpy_array
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)

# --- Run Matplotlib from Mojo ---


def test_copy_to_numpy_array_copies() raises:
    comptime count = 200
    var samples = List[Float64](capacity=count)
    for i in range(count):
        samples.append(sin(4 * pi * Float64(i) / Float64(count - 1)))
    var y = copy_to_numpy_array(samples)
    assert_equal(String(py=y.dtype), "float64")
    assert_true(Bool(py=y.flags["C_CONTIGUOUS"]))
    assert_equal(Int(py=y.size), count)
    samples[1] = 100.0
    assert_true(Float64(py=y[1]) < 1.0)


# --- What belongs to Mojo and Python ---


def test_misspelled_attribute_fails_at_runtime() raises:
    var json = Python.import_module("json")
    with assert_raises(contains="has no attribute 'lodas'"):
        _ = json.lodas("{}")


# --- Import Python modules ---


def test_import_returns_the_cached_module() raises:
    var first = Python.import_module("json")
    var second = Python.import_module("json")
    assert_true(first is second)


def test_builtins_module() raises:
    var builtins = Python.import_module("builtins")
    assert_equal(Int(py=builtins.len([256, 1024, 4096])), 3)


# --- Run Python source ---


def test_evaluate_expression() raises:
    assert_equal(Int(py=Python.evaluate("1920 // 1080 + 1")), 2)


def test_evaluate_file_returns_a_module() raises:
    comptime py_spell = (
        "import difflib\n"
        "\n"
        "def suggest(word, choices):\n"
        "    matches = difflib.get_close_matches(word, choices, n=1)\n"
        "    return matches[0] if matches else None\n"
    )
    var spelling = Python.evaluate(py_spell, file=True, name="spelling")
    var builtins = Python.import_module("builtins")
    assert_equal(String(py=builtins.type(spelling).__name__), "module")
    assert_equal(
        String(
            py=spelling.suggest(
                "optimize", ["optimal", "optimize", "optimization", "optimum"]
            )
        ),
        "optimize",
    )


# --- Work with Python objects ---


def test_implicit_conversions() raises:
    var builtins = Python.import_module("builtins")
    var flag: PythonObject = True
    var count: PythonObject = 4096
    var ratio: PythonObject = 1.5
    var name: PythonObject = "float32"
    assert_equal(String(py=builtins.type(flag).__name__), "bool")
    assert_equal(String(py=builtins.type(count).__name__), "int")
    assert_equal(String(py=builtins.type(ratio).__name__), "float")
    assert_equal(String(py=builtins.type(name).__name__), "str")


def test_collection_literals() raises:
    var builtins = Python.import_module("builtins")
    var sizes: PythonObject = [256, 1024, 4096]
    var options: PythonObject = {"axis": 0, "dtype": "float32"}
    var shape = Python.tuple(2, 3)
    var dtypes: PythonObject = {"float32", "int64"}
    assert_equal(String(sizes), "[256, 1024, 4096]")
    assert_equal(String(options), "{'axis': 0, 'dtype': 'float32'}")
    assert_equal(String(shape), "(2, 3)")
    assert_equal(String(py=builtins.type(dtypes).__name__), "set")


def test_default_object_is_none() raises:
    assert_true(PythonObject() is Python.none())
    assert_equal(String(PythonObject()), "None")


def test_copy_shares_the_object() raises:
    var sizes: PythonObject = [256, 1024]
    var alias_of_sizes = sizes
    _ = alias_of_sizes.append(4096)
    assert_true(alias_of_sizes is sizes)
    assert_equal(String(sizes), "[256, 1024, 4096]")


def test_shallow_copy_shares_elements() raises:
    var builtins = Python.import_module("builtins")
    var batches: PythonObject = [[256], [1024]]
    var separate = builtins.list(batches)
    _ = separate.append([4096])
    _ = separate[0].append(512)
    assert_false(separate is batches)
    assert_equal(String(batches), "[[256, 512], [1024]]")
    assert_equal(String(separate), "[[256, 512], [1024], [4096]]")


def test_mojo_copy_method_is_not_python_copy() raises:
    var sizes: PythonObject = [256, 1024]
    assert_true(sizes.copy() is sizes)


# --- Share memory with NumPy ---


def double(start: Int64) -> Int64:
    return start * 2


def test_from_numpy_array_shares_memory() raises:
    var np = Python.import_module("numpy")
    var values = np.arange(1, 11, dtype="int64")
    var view = from_numpy_array[.int64](values)
    for ref value in view:
        value = double(value)
    assert_equal(String(values), "[ 2  4  6  8 10 12 14 16 18 20]")


def test_from_numpy_array_rejects_two_dimensions() raises:
    var np = Python.import_module("numpy")
    var grid = np.zeros(Python.tuple(2, 2), dtype="int64")
    with assert_raises(contains="expected a 1-D array"):
        _ = from_numpy_array[.int64](grid)


def test_from_numpy_array_rejects_non_contiguous() raises:
    var np = Python.import_module("numpy")
    var strided = np.arange(10, dtype="int64")[::2]
    with assert_raises(contains="must be C-contiguous"):
        _ = from_numpy_array[.int64](strided)


def test_from_numpy_array_rejects_dtype_mismatch() raises:
    var np = Python.import_module("numpy")
    var values = np.arange(3, dtype="int32")
    with assert_raises(contains="dtype mismatch"):
        _ = from_numpy_array[.int64](values)


# --- Handle Python errors ---


def test_python_error_keeps_message() raises:
    var json = Python.import_module("json")
    try:
        _ = json.loads("{retries: 3}")
    except e:
        assert_true(
            String(e).startswith(
                "Expecting property name enclosed in double quotes"
            )
        )
        return
    raise Error("json.loads accepted bad JSON")


def test_key_error_message_is_the_key() raises:
    var config: PythonObject = {"timeout": 30}
    try:
        _ = config["retries"]
    except e:
        assert_equal(String(e), "'retries'")
        return
    raise Error("a missing key didn't raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
