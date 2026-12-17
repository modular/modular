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
//! `encoder-fetch` — resolve a referenced media item to its raw encoded bytes.
//!
//! The transport edge of the multimodal encoder: given a media URL (from
//! `encoder-request`'s `MediaSource`), it produces the bytes that
//! `multimodal::content_key` / `Profile::image_routing_tokens` hash and size.
//! A `data:` URL decodes inline with no I/O; an `http(s)` URL goes through a
//! [`Fetcher`] behind a default-deny SSRF guard ([`is_blocked_ip`]); any other
//! scheme is refused so the caller routes that item media-blind.
//!
//! Ported from mammoth's Go `internal/orchestrator/media` acquisition (which its
//! own PR marked for replacement by "a rust http extractor"). This slice is the
//! pure, offline, security-critical half — `data:` decode and the SSRF
//! classifier — with exhaustive tests. The SSRF-guarded [`Fetcher`]
//! implementation (a custom-resolver HTTP client, `HttpFetcher`) lives behind
//! the `http` cargo feature so the pure core stays dependency-light; the trait
//! is the seam.

#![warn(missing_docs)]

mod data_url;
#[cfg(feature = "http")]
mod http;
mod ssrf;

pub use data_url::{decode_base64, decode_data_url};
#[cfg(feature = "http")]
pub use http::{Bounds, HttpFetcher, HttpFetcherBuilder};
pub use ssrf::is_blocked_ip;

/// Default ceiling on decoded/fetched media size (20 MiB). A deliberate cap on
/// the work an untrusted request can cause, not a tuned value.
pub const DEFAULT_MAX_IMAGE_BYTES: u64 = 20 << 20;

/// Default timeout for an `http(s)` fetch, bounding both connect and the overall
/// request. Mirrors mammoth's Go `DefaultFetchTimeout`.
pub const DEFAULT_FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Why a media item could not be acquired. Each variant is a reason the caller
/// routes that item media-blind rather than hashing wrong bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// The input was expected to be a `data:` URL but was not.
    NotDataUrl,
    /// A `data:` URL had no comma separating metadata from payload.
    MalformedDataUrl,
    /// A base64 payload failed to decode.
    Base64,
    /// A percent-encoded payload had a malformed `%XX` escape.
    PercentDecode,
    /// The decoded or fetched size exceeded the cap.
    ExceedsCap,
    /// The URL scheme is neither `data:` nor `http(s)`.
    UnsupportedScheme,
    /// An `http(s)` URL that does not parse, such as one with a malformed
    /// host.
    InvalidUrl(String),
    /// An `http(s)` URL was given but no [`Fetcher`] was provided.
    NoFetcher,
    /// Any other fetch failure (network error, a non-2xx status without
    /// `HttpFetcherBuilder::require_ok`, …).
    Fetch(String),
    /// The destination resolved only to addresses the SSRF guard refuses.
    /// Displays as a plain `fetch failed: …` that names neither the host nor
    /// the guard.
    Blocked(String),
    /// The host did not resolve or could not be reached. Displays as
    /// [`FetchError::Blocked`] does, so the text does not tell a refused
    /// destination from one that is down; the reason stays in `Debug`.
    Unreachable(String),
    /// The connection or the read timed out. Displays as `fetch failed: …`,
    /// like [`FetchError::Fetch`].
    TimedOut(String),
    /// The origin answered a status other than 200, under a fetcher built
    /// with `HttpFetcherBuilder::require_ok`.
    Status(u16),
    /// The origin answered with an empty body, under a fetcher built with
    /// `HttpFetcherBuilder::reject_empty`.
    Empty,
    /// The caller's `admit` refused part of the body; see
    /// [`Fetcher::fetch_metered`].
    Refused,
    /// The fetcher itself failed, not the URL or its host: its worker thread
    /// could not start, or ended without an answer. Displays as
    /// [`FetchError::Fetch`] does.
    Local(String),
}

impl core::fmt::Display for FetchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FetchError::NotDataUrl => f.write_str("not a data url"),
            FetchError::MalformedDataUrl => f.write_str("malformed data url: missing comma"),
            FetchError::Base64 => f.write_str("data url base64 decode failed"),
            FetchError::PercentDecode => f.write_str("data url percent decode failed"),
            FetchError::ExceedsCap => f.write_str("media exceeds the size cap"),
            FetchError::UnsupportedScheme => f.write_str("unsupported media url scheme"),
            FetchError::InvalidUrl(_) => f.write_str("invalid media url"),
            FetchError::NoFetcher => f.write_str("no fetcher for http(s) url"),
            FetchError::Fetch(msg) | FetchError::TimedOut(msg) | FetchError::Local(msg) => {
                write!(f, "fetch failed: {msg}")
            }
            // Names neither the guard nor the address the host resolved to;
            // the reason stays in the `Debug` form.
            FetchError::Blocked(_) | FetchError::Unreachable(_) => {
                f.write_str("fetch failed: could not connect to the media host")
            }
            FetchError::Status(code) => write!(f, "media fetch returned status {code}"),
            FetchError::Empty => f.write_str("media fetch returned zero bytes"),
            FetchError::Refused => f.write_str("the caller stopped the fetch"),
        }
    }
}

impl std::error::Error for FetchError {}

/// Retrieves the bytes behind an `http(s)` media URL. It is a trait so the
/// pipeline injects the SSRF-safe default in production and a stub in tests. The
/// implementation must apply [`is_blocked_ip`] to the address actually dialed
/// (after DNS resolution, on every redirect) — see [`ssrf`].
pub trait Fetcher {
    /// Fetches `url`, returning its body or a [`FetchError`].
    ///
    /// # Errors
    ///
    /// Returns [`FetchError::ExceedsCap`] for an over-cap body,
    /// [`FetchError::Blocked`] for an SSRF-refused destination,
    /// [`FetchError::Unreachable`] for a host that does not resolve or
    /// connect, [`FetchError::TimedOut`], [`FetchError::Status`] or
    /// [`FetchError::Empty`] under the matching `HttpFetcherBuilder` option,
    /// and [`FetchError::Fetch`] for anything else.
    fn fetch(&self, url: &str) -> Result<Vec<u8>, FetchError>;

    /// [`fetch`](Self::fetch), offering each piece of the body to `admit` as it
    /// arrives. A piece `admit` refuses ends the fetch with
    /// [`FetchError::Refused`] before it is kept, which lets a caller bound what
    /// several concurrent fetches hold between them, stop one, or read the
    /// bytes it decides on — the head of a streamed image, say, whose container
    /// is settled by its first few bytes.
    ///
    /// The provided implementation fetches the whole body and offers it as
    /// one piece; an implementation that streams should offer each read.
    ///
    /// # Errors
    ///
    /// As [`fetch`](Self::fetch), plus [`FetchError::Refused`].
    fn fetch_metered(
        &self,
        url: &str,
        admit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Vec<u8>, FetchError> {
        let body = self.fetch(url)?;
        if admit(&body) {
            Ok(body)
        } else {
            Err(FetchError::Refused)
        }
    }
}

/// Resolves a media URL to its raw bytes: a `data:` URL decodes inline with no
/// I/O, an `http(s)` URL goes through `fetcher`, and any other scheme is
/// refused. `max_bytes` (nonzero) caps the decoded `data:` size; the fetcher
/// enforces its own cap for `http(s)`. Mirrors Go `Acquire`.
///
/// # Errors
///
/// Returns [`FetchError`] for an unsupported scheme, a missing fetcher on an
/// `http(s)` URL, or any decode/fetch failure.
pub fn resolve(
    url: &str,
    fetcher: Option<&dyn Fetcher>,
    max_bytes: u64,
) -> Result<Vec<u8>, FetchError> {
    if is_scheme(url, "data:") {
        decode_data_url(url, max_bytes)
    } else if is_scheme(url, "http://") || is_scheme(url, "https://") {
        match fetcher {
            Some(f) => f.fetch(url),
            None => Err(FetchError::NoFetcher),
        }
    } else {
        Err(FetchError::UnsupportedScheme)
    }
}

/// Case-insensitive URL-scheme prefix test (URL schemes are case-insensitive).
fn is_scheme(url: &str, prefix: &str) -> bool {
    url.len() >= prefix.len() && url[..prefix.len()].eq_ignore_ascii_case(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubFetcher;
    impl Fetcher for StubFetcher {
        fn fetch(&self, _url: &str) -> Result<Vec<u8>, FetchError> {
            Ok(b"fetched".to_vec())
        }
    }

    #[test]
    fn resolve_decodes_data_url_without_a_fetcher() {
        let u = format!(
            "data:image/png;base64,{}",
            base64::Engine::encode(&base64::engine::general_purpose::STANDARD, b"pixels")
        );
        assert_eq!(resolve(&u, None, 0).unwrap(), b"pixels");
    }

    #[test]
    fn resolve_routes_http_through_the_fetcher() {
        let out = resolve("https://example.com/cat.png", Some(&StubFetcher), 0).unwrap();
        assert_eq!(out, b"fetched");
    }

    #[test]
    fn resolve_http_without_a_fetcher_errors() {
        assert_eq!(
            resolve("http://example.com/x", None, 0),
            Err(FetchError::NoFetcher)
        );
    }

    #[test]
    fn resolve_rejects_unsupported_schemes() {
        assert_eq!(
            resolve("ftp://example.com/x", Some(&StubFetcher), 0),
            Err(FetchError::UnsupportedScheme)
        );
        assert_eq!(
            resolve("file:///etc/passwd", Some(&StubFetcher), 0),
            Err(FetchError::UnsupportedScheme)
        );
    }
}
