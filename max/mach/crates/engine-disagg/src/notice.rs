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
//! The notices a reader sends the exporter that holds its lease:
//! `<prefix> <kind> <lease> <value>`, in ASCII.
//!
//! A read carries `read <lease> <device>`, delivered once its data moved; a
//! reader that gives up sends `drop <lease> 0`; a DI reader still planning
//! extends its lease with `renew <lease> <ms>`. The prefix names the protocol,
//! so the users of one shared fabric never act on each other's messages.

/// The prefix of prefill/decode KV hand-off notices.
pub const DI_PREFIX: &str = "mach-di/1";

/// The prefix of notices about an encoder's embedding-row leases.
pub const EPD_PREFIX: &str = "mach-epd/1";

/// The notice `kind` about `lease`, under `prefix`.
#[must_use]
pub fn message(prefix: &str, kind: &str, lease: u64, value: impl std::fmt::Display) -> Vec<u8> {
    format!("{prefix} {kind} {lease} {value}").into_bytes()
}

/// One parsed notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Notice<'a> {
    pub kind: &'a str,
    pub lease: u64,
    pub value: u64,
}

/// `message` as a notice under `prefix`, or `None` for anything else: another
/// protocol's message, or one this grammar cannot read.
#[must_use]
pub fn parse<'a>(prefix: &str, message: &'a [u8]) -> Option<Notice<'a>> {
    let text = std::str::from_utf8(message).ok()?;
    let mut fields = text.split(' ');
    if fields.next() != Some(prefix) {
        return None;
    }
    let (kind, lease, value) = (fields.next()?, fields.next()?, fields.next()?);
    Some(Notice {
        kind,
        lease: lease.parse().ok()?,
        value: value.parse().ok()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_parses_back_under_its_own_prefix_only() {
        let bytes = message(EPD_PREFIX, "read", 42, 0);
        assert_eq!(bytes, b"mach-epd/1 read 42 0");
        assert_eq!(
            parse(EPD_PREFIX, &bytes),
            Some(Notice {
                kind: "read",
                lease: 42,
                value: 0
            })
        );
        assert_eq!(parse(DI_PREFIX, &bytes), None);
    }

    #[test]
    fn malformed_notices_are_ignored() {
        for bytes in [
            &b"mach-epd/1 read 42"[..],
            b"mach-epd/1 read x 0",
            b"mach-epd/1 read 42 -1",
            b"\xff\xfe",
            b"",
        ] {
            assert_eq!(parse(EPD_PREFIX, bytes), None);
        }
    }
}
