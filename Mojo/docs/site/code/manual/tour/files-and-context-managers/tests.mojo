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
# Tests for files-and-context-managers.mdx code examples and prose claims.
#
# The page's programs write small example files in the working directory.
# These tests write the same files under a `TemporaryDirectory`, so they touch
# nothing outside it. Printed output becomes recorded strings.
#
# Page claims, and where each is verified:
#   1. `/` joins segments; the path prints `notes/todo.txt`, `name()` is
#      `todo.txt`, `suffix()` is `.txt`, and a new `Path` doesn't exist.
#      -> test_build_path
#   2. Chaining `/` goes deeper (`notes_dir / "archive" / "todo.txt"`).
#      -> test_chained_join
#   3. `write_text()` creates a file or replaces its contents; `read_text()`
#      returns the whole file as a `String`, which ends with a newline.
#      -> test_write_and_read_text, test_write_text_replaces
#   4. Writing a file creates missing parent directories.
#      -> test_write_creates_parent_directories
#   5. `read_text()` raises when a file can't be read.
#      -> test_read_missing_file_raises
#   6. `open()` returns a `FileHandle`; `"a"` appends without replacing, and
#      `write()` accepts a template string, as shown in the example; the file
#      holds the new line after the block ends.
#      -> test_open_returns_file_handle, test_append_with_open
#   7. `read()` returns one `String`; `splitlines()` drops each line ending;
#      the scores parse as integers.
#      -> test_process_lines
#   8. `Int()` parses score text and raises on `"unknown"`.
#      -> test_parse_score, test_parse_score_raises
#   9. `remove()` deletes a file and `rmdir()` an empty directory; both raise
#      when the path doesn't exist.
#      -> test_remove_notes, test_remove_missing_raises
#  10. `TemporaryDirectory` creates a directory whose name starts with
#      `prefix`, and the directory is gone after the block.
#      -> test_temporary_directory
#  11. When work inside the block raises, `TemporaryDirectory` removes the
#      directory, discards the error, and execution continues after it.
#      -> test_temporary_directory_discards_error
#  12. Test yourself: `name()` is the whole last segment, `suffix()` starts at
#      its last dot.
#      -> test_inspect_compound_path
#  13. Test yourself: the fixed form declares `text` before the block and
#      assigns it inside.
#      -> test_fix_out_of_scope_value
#  14. Test yourself: `split("\n")` returns 3 elements, `splitlines()` 2.
#      -> test_split_versus_splitlines
#  15. Test yourself: `"w"` in a loop keeps only `blue`; `"a"` keeps all
#      three colors.
#      -> test_file_mode_bug
#  16. Test yourself: the unguarded block reaches `Finished`, and the fixed
#      form reports the parse error.
#      -> test_discarded_error, test_discarded_error_fixed
#
# Not tested (compile errors; a passing build can't contain them. Each is
# hand-verified with `mojo build`):
#   - reading `text` after the `with` block that declares it, in the section
#     text and the "Fix the out-of-scope value" exercise (unknown declaration
#     'text')
#   - reading `var directory_name: String` before assigning it (use of
#     uninitialized value)
#
# Not tested (no runtime check, or guidance only):
#   - `FileHandle` defines `__enter__()` but not `__exit__()`, and
#     `TemporaryDirectory` defines both (source-verified in std/io/file.mojo
#     and std/tempfile/tempfile.mojo)
#   - `TemporaryDirectory` propagating a cleanup failure (no portable way to
#     make cleanup fail)
from std.os import listdir, remove, rmdir
from std.pathlib import Path
from std.reflection import reflect
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


comptime SCORES = "Ada 95\nGrace 92\n"

# --- Build and inspect paths ---


def test_build_path() raises:
    var notes_dir = Path("notes")
    var path = notes_dir / "todo.txt"
    assert_equal(String(path), "notes/todo.txt")
    assert_equal(path.name(), "todo.txt")
    assert_equal(path.suffix(), ".txt")
    assert_false(path.exists())


def test_chained_join() raises:
    var notes_dir = Path("notes")
    assert_equal(
        String(notes_dir / "archive" / "todo.txt"), "notes/archive/todo.txt"
    )


# --- Read and write a file ---


def test_write_and_read_text() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "notes" / "todo.txt"
        path.write_text("Read the Mojo manual\nWrite some code\n")
        assert_true(path.exists())
        var text = path.read_text()
        assert_true(same_type[type_of(text), String]())
        assert_equal(text, "Read the Mojo manual\nWrite some code\n")
        assert_true(text.endswith("\n"))


def test_write_text_replaces() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "notes.txt"
        path.write_text("first\n")
        path.write_text("second\n")
        assert_equal(path.read_text(), "second\n")


def test_write_creates_parent_directories() raises:
    with TemporaryDirectory() as directory:
        var notes_dir = Path(directory) / "notes"
        assert_false(notes_dir.exists())
        (notes_dir / "todo.txt").write_text("Remember this\n")
        assert_true(notes_dir.exists())


def test_read_missing_file_raises() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "notes.txt"
        with assert_raises():
            _ = path.read_text()


# --- Open a file with `with` ---


def test_open_returns_file_handle() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "scores.txt"
        path.write_text(SCORES)
        with open(path, "r") as file:
            assert_true(same_type[type_of(file), FileHandle]())


def test_append_with_open() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "scores.txt"
        path.write_text(SCORES)
        var name = "Linus"
        var score = 88
        with open(path, "a") as file:
            file.write(t"{name} {score}\n")

        assert_equal(path.read_text(), "Ada 95\nGrace 92\nLinus 88\n")


# --- Process a file line by line ---


def test_process_lines() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "scores.txt"
        path.write_text(SCORES)
        var report = List[String]()
        with open(path, "r") as file:
            var text = file.read()
            var lines = text.splitlines()
            assert_equal(len(lines), 2)
            for line in lines:
                assert_false(line.endswith("\n"))
                var fields = line.split(" ")
                report.append(String(t"{fields[0]} scored {Int(fields[1])}"))
        assert_equal(report[0], "Ada scored 95")
        assert_equal(report[1], "Grace scored 92")


def test_parse_score() raises:
    assert_equal(Int("95"), 95)


def test_parse_score_raises() raises:
    with assert_raises():
        _ = Int("unknown")


# --- Delete files and directories ---


def test_remove_notes() raises:
    with TemporaryDirectory() as directory:
        var notes_dir = Path(directory) / "notes"
        var path = notes_dir / "todo.txt"
        path.write_text("Remember this\n")
        if path.exists():
            remove(path)
            rmdir(notes_dir)
        assert_false(path.exists())
        assert_false(notes_dir.exists())


def test_remove_missing_raises() raises:
    with TemporaryDirectory() as directory:
        var notes_dir = Path(directory) / "notes"
        with assert_raises():
            remove(notes_dir / "todo.txt")
        with assert_raises():
            rmdir(notes_dir)


# --- Work in a temporary directory ---


def test_temporary_directory() raises:
    var directory_name: String
    with TemporaryDirectory(prefix="scratch-") as directory:
        directory_name = directory
        assert_true(Path(directory).name().startswith("scratch-"))
        var path = Path(directory) / "notes.txt"
        path.write_text("temporary text\n")
        var entries = listdir(directory)
        assert_equal(len(entries), 1)
        assert_equal(entries[0], "notes.txt")
    assert_false(Path(directory_name).exists())


def test_temporary_directory_discards_error() raises:
    var directory_name: String
    var reached_after_block: Bool
    with TemporaryDirectory(prefix="scratch-") as directory:
        directory_name = directory
        (Path(directory) / "notes.txt").write_text("temporary text\n")
        raise Error("work failed")
    reached_after_block = True
    assert_true(reached_after_block)
    assert_false(Path(directory_name).exists())


# --- Inspect a compound path ---


def test_inspect_compound_path() raises:
    var backup = Path("notes") / "archive" / "todo.txt.bak"
    assert_equal(backup.name(), "todo.txt.bak")
    assert_equal(backup.suffix(), ".bak")


# --- Fix the out-of-scope value ---


def test_fix_out_of_scope_value() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "notes.txt"
        path.write_text("Read the Mojo manual\n")
        var text: String
        with open(path, "r") as file:
            text = file.read()
        assert_equal(text, "Read the Mojo manual\n")


# --- Compare `split()` with `splitlines()` ---


def test_split_versus_splitlines() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "scores.txt"
        path.write_text(SCORES)
        var text = path.read_text()
        var lines = text.split("\n")
        assert_equal(len(lines), 3)
        assert_equal(lines[2], "")
        assert_equal(len(text.splitlines()), 2)


# --- Find the file-mode bug ---


def test_file_mode_bug() raises:
    with TemporaryDirectory() as directory:
        var path = Path(directory) / "colors.txt"
        var colors = ["red", "green", "blue"]
        for color in colors:
            with open(path, "w") as file:
                file.write(t"{color}\n")
        assert_equal(path.read_text(), "blue\n")

        path.write_text("")
        for color in colors:
            with open(path, "a") as file:
                file.write(t"{color}\n")
        assert_equal(path.read_text(), "red\ngreen\nblue\n")


# --- Find the discarded error ---


def test_discarded_error() raises:
    var report = List[String]()
    var directory_name: String
    with TemporaryDirectory() as directory:
        directory_name = directory
        var path = Path(directory) / "score.txt"
        path.write_text("unknown")
        report.append(String(Int(path.read_text())))
    report.append("Finished")
    assert_equal(len(report), 1)
    assert_equal(report[0], "Finished")
    assert_false(Path(directory_name).exists())


def read_score(mut report: List[String]) raises:
    with TemporaryDirectory() as directory:
        try:
            var path = Path(directory) / "score.txt"
            path.write_text("unknown")
            report.append(String(Int(path.read_text())))
        except e:
            report.append(String(t"Could not read the score: {e}"))


def test_discarded_error_fixed() raises:
    var report = List[String]()
    read_score(report)
    assert_true(report[0].startswith("Could not read the score: "))


def main() raises:
    test_build_path()
    test_chained_join()
    test_write_and_read_text()
    test_write_text_replaces()
    test_write_creates_parent_directories()
    test_read_missing_file_raises()
    test_open_returns_file_handle()
    test_append_with_open()
    test_process_lines()
    test_parse_score()
    test_parse_score_raises()
    test_remove_notes()
    test_remove_missing_raises()
    test_temporary_directory()
    test_temporary_directory_discards_error()
    test_inspect_compound_path()
    test_fix_out_of_scope_value()
    test_split_versus_splitlines()
    test_file_mode_bug()
    test_discarded_error()
    test_discarded_error_fixed()
