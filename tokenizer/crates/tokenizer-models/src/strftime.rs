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
//! Minimal Python-`strftime` formatter for UTC timestamps.
//!
//! HF chat templates call `strftime_now('%d %b %Y')` (Llama-style "Today Date"
//! lines). This is a dependency-free implementation of the format codes those
//! templates use, kept separate from the render/encode pipeline since it's
//! plain datetime formatting unrelated to tokenization.

use std::cell::Cell;

#[rustfmt::skip]
const MONTHS_FULL: [&str; 12] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
];
const MONTHS_ABBR: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
#[rustfmt::skip]
const DAYS_FULL: [&str; 7] = [
    "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
];
const DAYS_ABBR: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

thread_local! {
    static PINNED: Cell<Option<i64>> = const { Cell::new(None) };
    #[cfg(test)]
    static SKEW: Cell<i64> = const { Cell::new(0) };
}

/// Current UTC time formatted with Python strftime codes (see [`format_unix_utc`]).
pub(crate) fn strftime_now(fmt: &str) -> String {
    format_unix_utc(PINNED.get().unwrap_or_else(now), fmt)
}

fn now() -> i64 {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[cfg(test)]
    let secs = secs + SKEW.get();
    secs
}

/// Runs `f` with every [`strftime_now`] on this thread reading one instant.
///
/// For work that compares separate renders of a template and must not see a
/// date change between them.
pub(crate) fn with_clock_pinned<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(Option<i64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PINNED.set(self.0);
        }
    }
    let _restore = Restore(PINNED.replace(Some(PINNED.get().unwrap_or_else(now))));
    f()
}

/// Moves this thread's live clock `secs` forward, as if that much time passed.
#[cfg(test)]
pub(crate) fn advance_clock(secs: i64) {
    SKEW.set(SKEW.get() + secs);
}

/// (year, month, day) for a count of days since the Unix epoch, via Howard
/// Hinnant's `civil_from_days` (exact for the proleptic Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Format a Unix timestamp (seconds, UTC) with the Python strftime codes that
/// HF chat templates use. Unrecognized `%X` codes are passed through verbatim
/// so a template never errors on one we don't implement.
fn format_unix_utc(secs: i64, fmt: &str) -> String {
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (hh, mn, ss) = (
        (tod / 3600) as u32,
        ((tod % 3600) / 60) as u32,
        (tod % 60) as u32,
    );
    let (year, month, day) = civil_from_days(days);
    // 1970-01-01 was a Thursday; map days→weekday with 0=Sunday.
    let wday = (days.rem_euclid(7) + 4).rem_euclid(7) as usize;
    let mi = (month - 1) as usize;
    let h12 = match hh % 12 {
        0 => 12,
        h => h,
    };

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:2}")),
            Some('H') => out.push_str(&format!("{hh:02}")),
            Some('I') => out.push_str(&format!("{h12:02}")),
            Some('M') => out.push_str(&format!("{mn:02}")),
            Some('S') => out.push_str(&format!("{ss:02}")),
            Some('p') => out.push_str(if hh < 12 { "AM" } else { "PM" }),
            Some('B') => out.push_str(MONTHS_FULL[mi]),
            Some('b' | 'h') => out.push_str(MONTHS_ABBR[mi]),
            Some('A') => out.push_str(DAYS_FULL[wday]),
            Some('a') => out.push_str(DAYS_ABBR[wday]),
            Some('%') => out.push('%'),
            // Unknown specifier: emit verbatim rather than error.
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_unix_utc_epoch() {
        // 1970-01-01 00:00:00 UTC was a Thursday.
        assert_eq!(
            format_unix_utc(0, "%Y-%m-%d %H:%M:%S %A %a"),
            "1970-01-01 00:00:00 Thursday Thu"
        );
    }

    #[test]
    fn test_format_unix_utc_llama_date_form() {
        // 1721952000 = 2024-07-26 00:00:00 UTC (a Friday) — the Llama-3.1
        // "Today Date: %d %b %Y" form.
        assert_eq!(format_unix_utc(1_721_952_000, "%d %b %Y"), "26 Jul 2024");
        assert_eq!(
            format_unix_utc(1_721_952_000, "%A, %B %e, %Y"),
            "Friday, July 26, 2024"
        );
    }

    #[test]
    fn test_format_unix_utc_time_and_unknown_codes() {
        // 12-hour clock + AM/PM at 13:05:09, and an unknown %Q passes through.
        let secs = 1_721_952_000 + 13 * 3600 + 5 * 60 + 9;
        assert_eq!(format_unix_utc(secs, "%I:%M:%S %p"), "01:05:09 PM");
        assert_eq!(format_unix_utc(secs, "100%% %Q done"), "100% %Q done");
    }

    #[test]
    fn test_strftime_now_renders_nonempty() {
        // Smoke: current UTC year is plausible and the call never panics.
        let y = strftime_now("%Y");
        assert!(y.len() == 4 && y.starts_with("20"), "got {y:?}");
    }
}
