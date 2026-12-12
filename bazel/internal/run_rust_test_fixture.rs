//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Tests that fail on purpose, for test_run_rust_test.py: a failing test's
//! output must not stop run_rust_test.sh from writing a test.xml that parses.

use std::io::Write;

#[test]
fn passes() {}

#[test]
fn fails_with_markup() {
    println!("a < b && \"c\" > d \x01\x1b[31m");
    panic!("failed on purpose");
}

/// Writes past libtest's output capture, as native code does, and dies before
/// libtest reports the failure.
#[test]
fn aborts_after_invalid_utf8() {
    let mut stdout = std::io::stdout();
    stdout.write_all(b"raw \xff bytes\n").unwrap();
    stdout.flush().unwrap();
    std::process::abort();
}
