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
//! Standalone token-counting subprocess.
//!
//! Reads length-prefixed UTF-8 chunks from stdin and writes their BPE token
//! count back to stdout. Designed to be driven by another process (benchmark
//! harnesses, load generators, sidecars) that wants accurate token counts
//! without linking a tokenizer directly.
//!
//! Wire protocol (little-endian, repeated until stdin EOF):
//!
//! ```text
//!   stdin  -> [u32 byte_len][byte_len bytes of UTF-8 text]
//!   stdout <- [u32 token_count]
//! ```
//!
//! The active model is selected via the `MO_TOKENIZER_MODEL` environment
//! variable. Model IDs follow the workspace convention (kebab-case, same as
//! the live tokenizer parity harness and the `tokenizer-models` model IDs):
//! `kimi-k2`, `kimi-k25`, `deepseek-base`, `deepseek-v32`. Snake_case and a few
//! legacy aliases are accepted too; see
//! [`TOKENIZERS`] for the full table. Pass `--list` to print the supported
//! names, or `--help` for usage.
//!
//! Note that `kimi-k2` and `kimi-k25` are exposed as distinct IDs to match the
//! rest of the workspace.
//!
//! Exit codes:
//! - `0`  stdin closed cleanly
//! - `2`  unknown model, invalid arguments, or invalid UTF-8 input
//! - `1`  unexpected I/O error

use std::{
    io::{self, Read, Write},
    process::ExitCode,
};

use tokenizer_core::{Tokenizer, deepseek_32, deepseek_base, kimi_k2, kimi_k3, kimi_k25};

// ---------------------------------------------------------------------------
// Model registry
// ---------------------------------------------------------------------------

/// Constructor for a `'static` tokenizer instance.
type TokenizerFn = fn() -> &'static Tokenizer;

/// Registry entry: a set of aliases (first is canonical) and the constructor
/// they all resolve to.
type ModelEntry = (&'static [&'static str], TokenizerFn);

/// Registry of supported tokenizers.
///
/// The first alias of each entry is the canonical ID (kebab-case, matching
/// the workspace convention); later aliases are accepted for convenience.
/// Matching is case-insensitive.
const TOKENIZERS: &[ModelEntry] = &[
    (&["kimi-k2", "kimi_k2"], kimi_k2),
    (
        &["kimi-k25", "kimi_k25", "kimi-k2.5", "kimi_k2.5"],
        kimi_k25,
    ),
    // K3 shares K2's vocab but re-spells eighteen ids, so it needs its own entry:
    // decoding a K3 stream through kimi_k25 renders `<|im_user|>` for `<|open|>`.
    (&["kimi-k3", "kimi_k3"], kimi_k3),
    (
        &["deepseek-base", "deepseek_base", "deepseek"],
        deepseek_base,
    ),
    (
        &["deepseek-v32", "deepseek_v32", "deepseek-32", "deepseek_32"],
        deepseek_32,
    ),
];

const DEFAULT_MODEL: &str = "kimi-k25";
const ENV_VAR: &str = "MO_TOKENIZER_MODEL";

/// Hard cap on per-frame payload size. Guards against a bogus length prefix
/// (uninitialized memory, framing bug, hostile sender) triggering a multi-GiB
/// allocation before any payload bytes are read. 1 GiB is comfortably above
/// any plausible legitimate input (real LLM contexts are KiB–MiB scale).
const MAX_FRAME_BYTES: u32 = 1 << 30;

fn select_tokenizer(name: &str) -> Option<&'static Tokenizer> {
    TOKENIZERS
        .iter()
        .find(|(aliases, _)| aliases.iter().any(|a| a.eq_ignore_ascii_case(name)))
        .map(|(_, ctor)| ctor())
}

// ---------------------------------------------------------------------------
// CLI help
// ---------------------------------------------------------------------------

fn print_help() {
    let exe = std::env::args()
        .next()
        .unwrap_or_else(|| "mo_tokenizer".into());
    println!(
        "Usage: {exe} [--list | --help]\n\n\
         Reads length-prefixed UTF-8 chunks from stdin and writes u32 token\n\
         counts to stdout. The model is selected via the {ENV_VAR}\n\
         environment variable (default: {DEFAULT_MODEL}).\n"
    );
    print_list();
}

fn print_list() {
    println!("Supported models (first name is canonical):");
    for (aliases, _) in TOKENIZERS {
        println!("  {}", aliases.join(", "));
    }
}

// ---------------------------------------------------------------------------
// Request loop
// ---------------------------------------------------------------------------

/// Reads the 4-byte length prefix of a frame, distinguishing a clean EOF at a
/// frame boundary (`Ok(None)`) from a truncated header (mapped to
/// `InvalidData` so the process exits with code 2 per the documented protocol).
fn read_length_prefix<R: Read>(reader: &mut R) -> io::Result<Option<u32>> {
    let mut buf = [0u8; 4];
    match reader.read(&mut buf[..1])? {
        0 => return Ok(None),
        1 => {}
        _ => unreachable!("read into a 1-byte slice returned >1"),
    }
    reader.read_exact(&mut buf[1..]).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            io::Error::new(io::ErrorKind::InvalidData, "truncated length prefix")
        } else {
            e
        }
    })?;
    Ok(Some(u32::from_le_bytes(buf)))
}

fn serve<R: Read, W: Write>(tok: &Tokenizer, mut reader: R, mut writer: W) -> io::Result<()> {
    let mut text_buf = Vec::new();
    loop {
        let Some(len) = read_length_prefix(&mut reader)? else {
            return Ok(());
        };
        if len > MAX_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame size {len} exceeds max {MAX_FRAME_BYTES}"),
            ));
        }
        let len = len as usize;
        text_buf.clear();
        let read = (&mut reader).take(len as u64).read_to_end(&mut text_buf)?;
        if read != len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated input: EOF while reading frame payload",
            ));
        }
        let text = std::str::from_utf8(&text_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let count = u32::try_from(tok.count(text)).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "token count exceeds u32::MAX")
        })?;
        writer.write_all(&count.to_le_bytes())?;
        writer.flush()?;
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {}
        [flag] if flag == "--help" || flag == "-h" => {
            print_help();
            return ExitCode::SUCCESS;
        }
        [flag] if flag == "--list" => {
            print_list();
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("error: unexpected arguments: {}", args.join(" "));
            print_help();
            return ExitCode::from(2);
        }
    }

    let name = std::env::var(ENV_VAR).unwrap_or_else(|_| DEFAULT_MODEL.into());
    let Some(tok) = select_tokenizer(&name) else {
        eprintln!("error: unknown {ENV_VAR}: {name:?}");
        print_list();
        return ExitCode::from(2);
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    match serve(tok, stdin.lock(), stdout.lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_resolves_from_all_aliases() {
        for (aliases, _) in TOKENIZERS {
            for alias in *aliases {
                assert!(
                    select_tokenizer(alias).is_some(),
                    "alias {alias:?} failed to resolve"
                );
            }
        }
    }

    #[test]
    fn aliases_are_case_insensitive() {
        assert!(select_tokenizer("KIMI-K2").is_some());
        assert!(select_tokenizer("Deepseek-V32").is_some());
        assert!(select_tokenizer("DEEPSEEK_BASE").is_some());
    }

    #[test]
    fn canonical_names_match_workspace_convention() {
        // Canonical (first) alias for each model must be kebab-case, matching
        // the IDs used by the live tokenizer parity harness and `tokenizer-models`
        // MODEL_* constants.
        let canonicals: Vec<&str> = TOKENIZERS.iter().map(|(a, _)| a[0]).collect();
        assert_eq!(
            canonicals,
            [
                "kimi-k2",
                "kimi-k25",
                "kimi-k3",
                "deepseek-base",
                "deepseek-v32"
            ]
        );
    }

    #[test]
    fn default_model_is_known() {
        assert!(select_tokenizer(DEFAULT_MODEL).is_some());
    }

    #[test]
    fn unknown_model_returns_none() {
        assert!(select_tokenizer("not-a-real-model").is_none());
        assert!(select_tokenizer("").is_none());
    }

    #[test]
    fn kimi_k25_aliases_resolve_to_k25_tokenizer() {
        let k2 = select_tokenizer("kimi-k2").unwrap();
        let k25 = select_tokenizer("kimi-k25").unwrap();
        assert!(std::ptr::eq(k2, kimi_k2()));
        assert!(std::ptr::eq(k25, kimi_k25()));
        assert!(std::ptr::eq(
            select_tokenizer("kimi-k2.5").unwrap(),
            kimi_k25()
        ));
    }

    #[test]
    fn length_prefix_clean_eof_returns_none() {
        let mut input: &[u8] = &[];
        assert!(read_length_prefix(&mut input).unwrap().is_none());
    }

    #[test]
    fn length_prefix_full_header_decodes() {
        let mut input: &[u8] = &7u32.to_le_bytes();
        assert_eq!(read_length_prefix(&mut input).unwrap(), Some(7));
    }

    #[test]
    fn length_prefix_truncated_header_is_invalid_data() {
        for partial in [&[0x01u8][..], &[0x01, 0x02][..], &[0x01, 0x02, 0x03][..]] {
            let mut input = partial;
            let err = read_length_prefix(&mut input).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn oversize_frame_is_invalid_data() {
        // A length prefix above MAX_FRAME_BYTES must be rejected *before* the
        // payload is read, so no allocation of that size is attempted.
        let tok = select_tokenizer(DEFAULT_MODEL).unwrap();
        let input = (MAX_FRAME_BYTES + 1).to_le_bytes();
        let mut writer = Vec::new();
        let err = serve(tok, &input[..], &mut writer).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            writer.is_empty(),
            "no response should be written for a rejected frame"
        );
    }

    #[test]
    fn truncated_payload_is_invalid_data() {
        // Header claims 10 bytes of payload, only 3 are available. Must be
        // reported as a protocol violation (exit 2), not a generic I/O error.
        let tok = select_tokenizer(DEFAULT_MODEL).unwrap();
        let mut input = Vec::new();
        input.extend_from_slice(&10u32.to_le_bytes());
        input.extend_from_slice(b"abc");
        let mut writer = Vec::new();
        let err = serve(tok, &input[..], &mut writer).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn valid_frame_roundtrip() {
        let tok = select_tokenizer(DEFAULT_MODEL).unwrap();
        let text = b"hello world";
        let mut input = Vec::new();
        input.extend_from_slice(&(text.len() as u32).to_le_bytes());
        input.extend_from_slice(text);
        let mut writer = Vec::new();
        serve(tok, &input[..], &mut writer).unwrap();
        assert_eq!(writer.len(), 4, "should emit exactly one u32 count");
    }
}
