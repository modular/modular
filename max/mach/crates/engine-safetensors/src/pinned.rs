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
//! Page spans of a mapping that the CUDA driver holds registered.
//!
//! Registration pins whole pages, so a tensor's span rounds outward to page
//! boundaries, and page release must leave those pages alone: dropping them
//! would unmap what the device is still reading.

use std::{ops::Range, sync::Mutex};

/// The OS page size.
#[must_use]
pub fn host_page_size() -> usize {
    let size = nix::unistd::sysconf(nix::unistd::SysconfVar::PAGE_SIZE)
        .ok()
        .flatten();
    usize::try_from(size.expect("page size is known")).expect("page size is positive")
}

/// `[offset, offset + len)` rounded outward to `page`, a power of two. `None`
/// for an empty range or one that overflows.
#[must_use]
pub fn page_span(offset: usize, len: usize, page: usize) -> Option<Range<usize>> {
    debug_assert!(page.is_power_of_two());
    if len == 0 {
        return None;
    }
    let end = offset.checked_add(len)?.checked_next_multiple_of(page)?;
    Some(offset & !(page - 1)..end)
}

/// Ranges of one mapping excluded from page release.
#[derive(Default)]
pub(crate) struct PinnedSpans(Mutex<Vec<Range<usize>>>);

impl PinnedSpans {
    pub(crate) fn add(&self, span: Range<usize>) {
        self.0.lock().expect("pinned spans lock").push(span);
    }

    /// `[0, total)` minus every pinned span, as sorted disjoint ranges.
    pub(crate) fn complement(&self, total: usize) -> Vec<Range<usize>> {
        let mut pinned = self.0.lock().expect("pinned spans lock").clone();
        pinned.sort_by_key(|r| r.start);
        let mut out = Vec::new();
        let mut cursor = 0;
        for span in pinned {
            if span.start > cursor {
                out.push(cursor..span.start.min(total));
            }
            cursor = cursor.max(span.end);
        }
        if cursor < total {
            out.push(cursor..total);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 4096;

    #[test]
    fn span_rounds_outward() {
        assert_eq!(page_span(100, 1, PAGE), Some(0..PAGE));
        assert_eq!(page_span(PAGE, PAGE, PAGE), Some(PAGE..2 * PAGE));
        assert_eq!(page_span(PAGE - 1, 2, PAGE), Some(0..2 * PAGE));
        assert_eq!(
            page_span(3 * PAGE + 5, PAGE, PAGE),
            Some(3 * PAGE..5 * PAGE)
        );
    }

    #[test]
    fn span_rejects_empty_and_overflow() {
        assert_eq!(page_span(PAGE, 0, PAGE), None);
        assert_eq!(page_span(usize::MAX - 1, 8, PAGE), None);
        assert_eq!(page_span(usize::MAX - 1, 1, PAGE), None);
    }

    #[test]
    fn complement_skips_pinned_spans() {
        let spans = PinnedSpans::default();
        assert_eq!(spans.complement(10 * PAGE), vec![0..10 * PAGE]);
        spans.add(6 * PAGE..8 * PAGE);
        spans.add(2 * PAGE..3 * PAGE);
        // Overlapping neighbours merge into one hole.
        spans.add(3 * PAGE..4 * PAGE);
        assert_eq!(
            spans.complement(10 * PAGE),
            vec![0..2 * PAGE, 4 * PAGE..6 * PAGE, 8 * PAGE..10 * PAGE]
        );
        spans.add(8 * PAGE..12 * PAGE);
        assert_eq!(
            spans.complement(10 * PAGE),
            vec![0..2 * PAGE, 4 * PAGE..6 * PAGE]
        );
    }
}
