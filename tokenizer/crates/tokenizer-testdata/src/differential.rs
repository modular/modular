//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Shared bookkeeping for the tokenizer differential tests: collect every disagreement
//! rather than stopping at the first, and assert the sweep also ran full size.

use std::fmt::Debug;

pub trait DebugCase {
    fn describe(&self) -> String;
}

impl DebugCase for &str {
    fn describe(&self) -> String {
        let codepoints: Vec<String> = self
            .chars()
            .map(|c| format!("U+{:04X}", c as u32))
            .collect();
        format!("{self:?} ({})", codepoints.join(" "))
    }
}

impl<T: Debug> DebugCase for &[T] {
    fn describe(&self) -> String {
        format!("{self:?}")
    }
}

/// Spelled out per failure. The rest are counted, so a systematic divergence cannot
/// print thousands of lines.
const MAX_SHOWN: usize = 40;

pub struct Divergences {
    expected_label: &'static str,
    actual_label: &'static str,
    subject: String,
    checks: usize,
    count: usize,
    shown: Vec<String>,
}

impl Divergences {
    /// The labels name the two sides in failure output: reference first, ours second.
    pub fn new(expected_label: &'static str, actual_label: &'static str) -> Self {
        Self {
            expected_label,
            actual_label,
            subject: String::new(),
            checks: 0,
            count: 0,
            shown: Vec::new(),
        }
    }

    pub fn for_subject(mut self, subject: &str) -> Self {
        self.subject = format!("[{subject}] ");
        self
    }

    /// `case` is formatted only on a failure, so a caller sweeping millions of cases pays
    /// nothing on the happy path. A `&str` also prints its codepoints, since a raw
    /// combining mark is otherwise unreadable.
    pub fn compare<C: DebugCase, T: PartialEq + Debug>(
        &mut self,
        context: &str,
        case: C,
        expected: &T,
        actual: &T,
    ) {
        self.checks += 1;
        if expected == actual {
            return;
        }
        self.count += 1;
        if self.shown.len() < MAX_SHOWN {
            self.shown.push(format!(
                "{context}: {}\n    {:<7}: {expected:?}\n    {:<7}: {actual:?}",
                case.describe(),
                self.expected_label,
                self.actual_label,
            ));
        }
    }

    /// Also fails when fewer than `want_checks` inputs were compared: a generator that
    /// silently stops producing cases must not report a clean run.
    #[track_caller]
    pub fn assert_none(&self, what: &str, want_checks: usize) {
        assert!(
            self.count == 0,
            "{}{what}: {} divergence(s) over {} inputs; first {}:\n  {}",
            self.subject,
            self.count,
            self.checks,
            self.shown.len(),
            self.shown.join("\n  "),
        );
        assert_eq!(
            self.checks, want_checks,
            "{}{what} compared {} inputs, not the {want_checks} it claims",
            self.subject, self.checks,
        );
        eprintln!(
            "{}{what}: {} inputs, 0 divergences",
            self.subject, self.checks
        );
    }
}
