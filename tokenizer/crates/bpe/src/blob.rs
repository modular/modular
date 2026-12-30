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
//! One compiled artifact per family, borrowed in place at load.
//!
//! A 32-byte header (magic, version, section count, total length, digest),
//! then 24-byte [`SectionEntry`] rows, then each section padded to a 64-byte
//! start. Integers are little-endian and sections are borrowed as
//! native-endian slices, so the assertion below refuses a big-endian host.
//! Sections are found by kind, so a reader skips what it does not know. All
//! are borrowed except the three daachorse automata, whose private state type
//! forces `deserialize_unchecked` to rebuild them element by element.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::{
    applicative::{ApplicativeBpe, PiecePath},
    artifact::{Model, Source},
    byte_pair_encoding::BytePairEncoding,
    engine::Engine,
    hash::fold,
};

const _: () = assert!(
    cfg!(target_endian = "little"),
    "a blob section is borrowed as a native-endian slice, so the format's \
     little-endian integers are only readable in place on a little-endian host"
);

/// Identifies the container, and changes when the layout does.
pub const MAGIC: [u8; 8] = *b"MODBPE\0\0";

/// Bumped whenever a section's meaning or layout changes. Blob and loader are
/// compiled together, so a mismatch means a stale build directory.
pub const VERSION: u32 = 1;

/// Section start padding: one cache line, and enough for every row type here.
pub const ALIGN: usize = 64;

/// Fixed head of every blob. `digest` covers everything after it.
#[repr(C)]
#[derive(Clone, Copy, Debug, FromBytes, IntoBytes, Immutable, KnownLayout)]
pub struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub section_count: u32,
    pub total_len: u64,
    pub digest: u64,
}

/// Where one section sits.
#[repr(C)]
#[derive(Clone, Copy, Debug, FromBytes, IntoBytes, Immutable, KnownLayout)]
pub struct SectionEntry {
    /// A [`Section`] discriminant. Unknown kinds are skipped, not refused.
    pub kind: u32,
    _reserved: u32,
    /// Byte offset from the start of the blob; a multiple of [`ALIGN`].
    pub offset: u64,
    /// Length in bytes, padding excluded.
    pub len: u64,
}

/// What a section holds. Kinds are stable numbers, so adding one is additive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum Section {
    Descriptor = 1,
    TokenBytes = 2,
    /// Row boundaries, one longer than the id count.
    TokenStarts = 3,
    IndexSlots = 4,
    /// One byte per pair-table slot.
    PairTags = 5,
    /// Key then value per pair-table slot.
    PairEntries = 6,
    SplitTable = 7,
    NextPrefix = 8,
    /// Serialized by `daachorse`, as are the two below.
    AutomatonLongest = 9,
    AutomatonOverlapping = 10,
    AutomatonOverlappingRev = 11,
    /// Id per byte value, 256 `u32`s.
    ByteSymbols = 12,
    /// `<0xHH>` id per byte value, 256 `u32`s.
    ByteFallback = 13,
    AsciiSymbols = 14,
    AddedTokenRows = 15,
    AddedTokenBytes = 16,
    NormalizerName = 17,
    PretokenizerPattern = 18,
}

impl Section {
    fn from_kind(kind: u32) -> Option<Self> {
        use Section::*;
        Some(match kind {
            1 => Descriptor,
            2 => TokenBytes,
            3 => TokenStarts,
            4 => IndexSlots,
            5 => PairTags,
            6 => PairEntries,
            7 => SplitTable,
            8 => NextPrefix,
            9 => AutomatonLongest,
            10 => AutomatonOverlapping,
            11 => AutomatonOverlappingRev,
            12 => ByteSymbols,
            13 => ByteFallback,
            14 => AsciiSymbols,
            15 => AddedTokenRows,
            16 => AddedTokenBytes,
            17 => NormalizerName,
            18 => PretokenizerPattern,
            _ => return None,
        })
    }
}

/// Which engine the compiled tables are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum EngineKind {
    /// [`BytePairEncoding`].
    Backtracking = 1,
    /// [`ApplicativeBpe`].
    Applicative = 2,
}

/// What loading needs beside the tables, plus the identities a caller checks a
/// blob by. The normalizer and segmenter a family runs live in its own module.
#[repr(C)]
#[derive(Clone, Copy, Debug, FromBytes, IntoBytes, Immutable, KnownLayout)]
pub struct Descriptor {
    pub engine: u32,
    /// A [`PiecePath`] discriminant: 1 bytes, 2 characters, 0 not applicable.
    pub piece_path: u32,
    /// Bit 0: the applicative engine's `byte_fallback` is on. Bit 1: its
    /// `ignore_merges` is.
    pub flags: u32,
    /// Ids the vocabulary spans, holes included.
    pub token_count: u32,
    pub index_len: u32,
    pub pair_len: u32,
    pub added_count: u32,
    _reserved: u32,
    /// [`crate::TokenTable::digest`], so the loader need not re-fold the rows.
    pub vocab_digest: u64,
    /// Sees merge order too, so it cannot be re-derived from the rows alone.
    pub vocab_fingerprint: u64,
    /// [`digest`] of the artifact bytes, so a blob traces back to its
    /// checkpoint.
    pub source_digest: u64,
}

pub const FLAG_BYTE_FALLBACK: u32 = 1;
pub const FLAG_IGNORE_MERGES: u32 = 2;

/// What a merge-result id was merged from, or the id itself when nothing
/// merged into it. Named and `#[repr(C)]` because Rust does not promise a
/// tuple's field order, so `(u32, u32)` could not be borrowed from a file.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct SplitPair {
    pub left: u32,
    pub right: u32,
}

impl SplitPair {
    /// The pair `(id, id)`, which marks an id nothing merges into.
    #[must_use]
    #[inline]
    pub const fn atomic(id: u32) -> Self {
        Self {
            left: id,
            right: id,
        }
    }
}

/// One added token, cutting [`Section::AddedTokenBytes`] at `start..start+len`.
#[repr(C)]
#[derive(Clone, Copy, Debug, FromBytes, IntoBytes, Immutable, KnownLayout)]
pub struct AddedTokenRow {
    pub start: u32,
    pub len: u32,
    pub id: u32,
    /// Non-zero when the checkpoint marks it `special`.
    pub special: u32,
}

/// Why a blob cannot be read.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlobError {
    Truncated,
    BadMagic,
    Version {
        found: u32,
        expected: u32,
    },
    /// A start is not [`ALIGN`]-aligned, so borrowing a `&[u32]` out of it
    /// would be undefined behaviour. `None` means the blob itself.
    Misaligned {
        section: Option<u32>,
    },
    MissingSection(Section),
    /// Not a whole number of the rows the section must hold.
    BadLength {
        section: Section,
        len: u64,
    },
    /// A hash table's capacity is not a power of two, so its mask is not one.
    NotPowerOfTwo(Section),
    Corrupt,
    UnknownEngine(u32),
}

impl std::fmt::Display for BlobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(f, "blob is shorter than the layout it declares"),
            Self::BadMagic => write!(f, "not a compiled tokenizer blob"),
            Self::Version { found, expected } => {
                write!(f, "blob is version {found}, this loader speaks {expected}")
            }
            Self::Misaligned { section: None } => {
                write!(f, "blob does not start on a {ALIGN}-byte boundary")
            }
            Self::Misaligned {
                section: Some(kind),
            } => write!(
                f,
                "section {kind} does not start on a {ALIGN}-byte boundary"
            ),
            Self::MissingSection(s) => write!(f, "blob has no {s:?} section"),
            Self::BadLength { section, len } => {
                write!(f, "section {section:?} has an unusable length of {len}")
            }
            Self::NotPowerOfTwo(s) => write!(f, "section {s:?} is not a power-of-two capacity"),
            Self::Corrupt => write!(f, "blob digest does not match its contents"),
            Self::UnknownEngine(e) => write!(f, "blob names unknown engine {e}"),
        }
    }
}

impl std::error::Error for BlobError {}

/// Folded multiplication over 8-byte words: catches a truncated or half-written
/// file. Not a cryptographic digest.
#[must_use]
pub fn digest(bytes: &[u8]) -> u64 {
    let (words, tail) = bytes.as_chunks::<8>();
    let mut acc = fold(bytes.len() as u64, 0x9E37_79B9_7F4A_7C15);
    for word in words {
        acc = fold(acc, u64::from_le_bytes(*word));
    }
    let mut last = 0u64;
    for (i, &b) in tail.iter().enumerate() {
        last |= u64::from(b) << (i * 8);
    }
    fold(acc, last)
}

/// A parsed blob: the bytes, and where each section sits in them. Every
/// accessor hands back a slice of the same allocation, so a `Blob<'static>`
/// yields `'static` tables.
#[derive(Clone, Copy, Debug)]
pub struct Blob<'a> {
    bytes: &'a [u8],
    table: &'a [SectionEntry],
}

impl<'a> Blob<'a> {
    /// Check the header, the section table, and every section's bounds and
    /// alignment. The payload digest is not; see [`Blob::verify`].
    ///
    /// # Errors
    ///
    /// [`BlobError`] when `bytes` is not a blob this loader reads.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, BlobError> {
        if !(bytes.as_ptr() as usize).is_multiple_of(ALIGN) {
            return Err(BlobError::Misaligned { section: None });
        }
        let (header, _) = Header::ref_from_prefix(bytes).map_err(|_| BlobError::Truncated)?;
        if header.magic != MAGIC {
            return Err(BlobError::BadMagic);
        }
        if header.version != VERSION {
            return Err(BlobError::Version {
                found: header.version,
                expected: VERSION,
            });
        }
        if header.total_len as usize != bytes.len() {
            return Err(BlobError::Truncated);
        }

        let table_start = size_of::<Header>();
        let table_len = (header.section_count as usize)
            .checked_mul(size_of::<SectionEntry>())
            .ok_or(BlobError::Truncated)?;
        let table_bytes = bytes
            .get(table_start..table_start + table_len)
            .ok_or(BlobError::Truncated)?;
        let table =
            <[SectionEntry]>::ref_from_bytes(table_bytes).map_err(|_| BlobError::Truncated)?;

        for entry in table {
            if !(entry.offset as usize).is_multiple_of(ALIGN) {
                return Err(BlobError::Misaligned {
                    section: Some(entry.kind),
                });
            }
            let end = entry
                .offset
                .checked_add(entry.len)
                .ok_or(BlobError::Truncated)?;
            if end as usize > bytes.len() {
                return Err(BlobError::Truncated);
            }
        }

        Ok(Self { bytes, table })
    }

    /// Re-fold the payload and compare it to [`Header::digest`].
    ///
    /// Not part of [`parse`](Self::parse): folding tens of megabytes at every
    /// process start is the wrong trade when something already vouched for
    /// the bytes, such as an artifact's sha256 check. A caller loading a file
    /// nothing checked runs it. Errors with [`BlobError::Corrupt`] on a
    /// mismatch.
    pub fn verify(&self) -> Result<(), BlobError> {
        let (header, payload) =
            Header::ref_from_prefix(self.bytes).map_err(|_| BlobError::Truncated)?;
        (digest(payload) == header.digest)
            .then_some(())
            .ok_or(BlobError::Corrupt)
    }

    /// Whether `TOKENIZER_VERIFY_BLOB` asks every load to check its digest.
    #[must_use]
    pub fn verification_requested() -> bool {
        std::env::var_os("TOKENIZER_VERIFY_BLOB").is_some_and(|v| v != "0")
    }

    #[must_use]
    pub fn header(&self) -> &'a Header {
        let (header, _) = Header::ref_from_prefix(self.bytes).expect("parse checked the header");
        header
    }

    /// Raw bytes of a section, or `None` when the blob has none.
    #[must_use]
    pub fn bytes_of(&self, kind: Section) -> Option<&'a [u8]> {
        let entry = self
            .table
            .iter()
            .find(|e| Section::from_kind(e.kind) == Some(kind))?;
        self.bytes
            .get(entry.offset as usize..(entry.offset + entry.len) as usize)
    }

    /// Raw bytes of a section, or [`BlobError::MissingSection`].
    pub fn required(&self, kind: Section) -> Result<&'a [u8], BlobError> {
        self.bytes_of(kind).ok_or(BlobError::MissingSection(kind))
    }

    /// A section cast to the rows it holds, borrowed in place. Errors when it
    /// is absent or is not a whole number of `T`.
    pub fn slice<T>(&self, kind: Section) -> Result<&'a [T], BlobError>
    where
        T: FromBytes + Immutable + KnownLayout,
    {
        let bytes = self.required(kind)?;
        <[T]>::ref_from_bytes(bytes).map_err(|_| BlobError::BadLength {
            section: kind,
            len: bytes.len() as u64,
        })
    }

    /// A section holding exactly one `T`. Errors as [`slice`](Self::slice).
    pub fn pod<T>(&self, kind: Section) -> Result<&'a T, BlobError>
    where
        T: FromBytes + Immutable + KnownLayout,
    {
        let bytes = self.required(kind)?;
        T::ref_from_bytes(bytes).map_err(|_| BlobError::BadLength {
            section: kind,
            len: bytes.len() as u64,
        })
    }

    /// UTF-8 text of a section, or `None` when absent or not UTF-8.
    #[must_use]
    pub fn text(&self, kind: Section) -> Option<&'a str> {
        std::str::from_utf8(self.bytes_of(kind)?).ok()
    }

    /// The blob's [`Descriptor`]. Errors as [`pod`](Self::pod).
    pub fn descriptor(&self) -> Result<&'a Descriptor, BlobError> {
        self.pod(Section::Descriptor)
    }

    /// Added tokens in ascending id order: content, id, special. Errors when a
    /// row cuts bytes the section lacks, or cuts off a character boundary.
    pub fn added_tokens(&self) -> Result<Vec<(&'a str, u32, bool)>, BlobError> {
        let Some(row_bytes) = self.bytes_of(Section::AddedTokenRows) else {
            return Ok(Vec::new());
        };
        let rows =
            <[AddedTokenRow]>::ref_from_bytes(row_bytes).map_err(|_| BlobError::BadLength {
                section: Section::AddedTokenRows,
                len: row_bytes.len() as u64,
            })?;
        let bytes = self.bytes_of(Section::AddedTokenBytes).unwrap_or(&[]);
        rows.iter()
            .map(|row| {
                let start = row.start as usize;
                let end = start + row.len as usize;
                bytes
                    .get(start..end)
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .map(|content| (content, row.id, row.special != 0))
                    .ok_or(BlobError::BadLength {
                        section: Section::AddedTokenBytes,
                        len: bytes.len() as u64,
                    })
            })
            .collect()
    }
}

/// A blob file mapped read-only. A page-aligned mapping meets
/// [`Blob::parse`]'s [`ALIGN`] check.
///
/// It unmaps on drop until [`leak`](Self::leak) keeps it: the engines borrow
/// their tables for `'static` (see [`Store`]), so only the mapping a family
/// installs is kept, one per family per process.
pub struct MappedBlob(memmap2::Mmap);

impl MappedBlob {
    /// Map the blob file at `path`.
    ///
    /// # Errors
    ///
    /// When the file cannot be opened or mapped.
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the mapping is read-only, and a blob file is written once,
        // renamed into place, and never rewritten: an artifact's files and the
        // compile cache's entries are both immutable once published.
        Ok(Self(unsafe { memmap2::Mmap::map(&file)? }))
    }

    /// The mapped bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }

    /// Keep the mapping for the rest of the process.
    #[must_use]
    pub fn leak(self) -> &'static [u8] {
        &Box::leak(Box::new(self.0))[..]
    }
}

/// Wrap an embedded file so its bytes are [`ALIGN`]-aligned.
///
/// `include_bytes!` promises nothing about alignment and a `&[u32]` cannot
/// start at an odd address, so the array goes in a `#[repr(C, align(64))]`
/// newtype, which lands it on a cache-line boundary at link time.
#[macro_export]
macro_rules! include_blob {
    ($path:expr) => {{
        #[repr(C, align(64))]
        struct Aligned<T: ?Sized>(T);
        static ALIGNED: &Aligned<[u8]> = &Aligned(*include_bytes!($path));
        &ALIGNED.0
    }};
}

/// Collects sections in order and lays them out on [`ALIGN`] boundaries. The
/// header, digest included, is written last, over what the sections came to.
#[derive(Debug, Default)]
pub struct Builder {
    sections: Vec<(Section, Vec<u8>)>,
}

impl Builder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_bytes(&mut self, kind: Section, bytes: impl Into<Vec<u8>>) {
        self.sections.push((kind, bytes.into()));
    }

    /// Add a section holding `values` in their in-memory layout.
    pub fn push_slice<T>(&mut self, kind: Section, values: &[T])
    where
        T: IntoBytes + Immutable,
    {
        self.sections.push((kind, values.as_bytes().to_vec()));
    }

    pub fn push_pod<T>(&mut self, kind: Section, value: &T)
    where
        T: IntoBytes + Immutable,
    {
        self.sections.push((kind, value.as_bytes().to_vec()));
    }

    /// Lay the sections out and write the header over them.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        let head = size_of::<Header>() + self.sections.len() * size_of::<SectionEntry>();
        let mut out = vec![0u8; head];
        let mut table = Vec::with_capacity(self.sections.len());
        for (kind, bytes) in &self.sections {
            pad_to_align(&mut out);
            table.push(SectionEntry {
                kind: *kind as u32,
                _reserved: 0,
                offset: out.len() as u64,
                len: bytes.len() as u64,
            });
            out.extend_from_slice(bytes);
        }
        pad_to_align(&mut out);

        let table_at = size_of::<Header>();
        out[table_at..head].copy_from_slice(table.as_bytes());
        let header = Header {
            magic: MAGIC,
            version: VERSION,
            section_count: table.len() as u32,
            total_len: out.len() as u64,
            digest: digest(&out[size_of::<Header>()..]),
        };
        out[..table_at].copy_from_slice(header.as_bytes());
        out
    }
}

fn pad_to_align(out: &mut Vec<u8>) {
    let over = out.len() % ALIGN;
    if over != 0 {
        out.resize(out.len() + (ALIGN - over), 0);
    }
}

/// Errors a compile can fail with.
#[derive(Debug)]
#[non_exhaustive]
pub enum CompileError {
    Build(crate::applicative::BuildError),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Build(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CompileError {}

/// Build the engine a [`Source`] describes and write its tables out as a blob.
///
/// The engine comes from the same in-memory constructors a test uses, so the
/// compiled tables are those constructors' output rather than a second
/// implementation kept in step with them. Errors with [`CompileError`] when
/// the merge list does not resolve against the vocabulary.
pub fn compile(source: &Source) -> Result<Vec<u8>, CompileError> {
    let mut b = Builder::new();

    let descriptor = match &source.model {
        Model::Tiktoken { rows } => {
            let bpe = BytePairEncoding::from_dictionary(rows.iter().cloned());
            bpe.write_sections(&mut b);
            Descriptor {
                engine: EngineKind::Backtracking as u32,
                piece_path: 0,
                flags: 0,
                token_count: bpe.num_tokens() as u32,
                index_len: bpe.index_len() as u32,
                pair_len: bpe.pair_len() as u32,
                added_count: source.added.len() as u32,
                _reserved: 0,
                vocab_digest: bpe.tokens().digest(),
                vocab_fingerprint: bpe.vocab_fingerprint(),
                source_digest: source.digest,
            }
        }
        Model::HfBpe {
            vocab,
            merges,
            byte_fallback,
            piece_path,
            ignore_merges,
        } => {
            let bpe = ApplicativeBpe::new(vocab.iter().cloned(), merges.clone(), *byte_fallback)
                .map_err(CompileError::Build)?
                .with_piece_path(*piece_path)
                .with_ignore_merges(*ignore_merges);
            bpe.write_sections(&mut b);
            Descriptor {
                engine: EngineKind::Applicative as u32,
                piece_path: match piece_path {
                    PiecePath::Bytes => 1,
                    PiecePath::Chars => 2,
                },
                flags: if *byte_fallback {
                    FLAG_BYTE_FALLBACK
                } else {
                    0
                } | if *ignore_merges {
                    FLAG_IGNORE_MERGES
                } else {
                    0
                },
                token_count: bpe.num_tokens() as u32,
                index_len: bpe.index_len() as u32,
                pair_len: bpe.num_merges() as u32,
                added_count: source.added.len() as u32,
                _reserved: 0,
                vocab_digest: bpe.tokens().digest(),
                vocab_fingerprint: bpe.vocab_fingerprint(),
                source_digest: source.digest,
            }
        }
    };
    b.push_pod(Section::Descriptor, &descriptor);

    if !source.added.is_empty() {
        let mut bytes = Vec::new();
        let mut rows = Vec::with_capacity(source.added.len());
        for token in &source.added {
            rows.push(AddedTokenRow {
                start: bytes.len() as u32,
                len: token.content.len() as u32,
                id: token.id,
                special: u32::from(token.special),
            });
            bytes.extend_from_slice(token.content.as_bytes());
        }
        b.push_slice(Section::AddedTokenRows, &rows);
        b.push_bytes(Section::AddedTokenBytes, bytes);
    }
    if let Some(name) = &source.normalizer {
        b.push_bytes(Section::NormalizerName, name.as_bytes());
    }
    if let Some(pattern) = &source.pretokenizer {
        b.push_bytes(Section::PretokenizerPattern, pattern.as_bytes());
    }

    Ok(b.finish())
}

/// Storage for a table an engine indexes.
///
/// Both constructors of every structure here -- building the table, and
/// borrowing it out of a blob -- produce this, so the hot path reads one shape
/// with no discriminant. The built case leaks its `Vec`, which is what the
/// lifetime already was: engines live in process-lifetime statics, and only
/// the build script and the tests build one. A `Cow` read per access measured
/// 8-12% on Gemma's segment encode and 5% on Kimi's uncached path, since the
/// discriminant lands inside the per-character and per-pair loops.
pub struct Store<T: 'static>(&'static [T]);

impl<T: 'static> Store<T> {
    /// Point at storage that already outlives the process.
    #[must_use]
    pub const fn from_static(slice: &'static [T]) -> Self {
        Self(slice)
    }

    /// Give up `values` to the process, in exchange for a `'static` view.
    #[must_use]
    pub fn leak(values: Vec<T>) -> Self {
        Self(Vec::leak(values))
    }
}

impl<T> std::ops::Deref for Store<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.0
    }
}

impl<T> Clone for Store<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Store<T> {}

impl<T: std::fmt::Debug> std::fmt::Debug for Store<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut b = Builder::new();
        b.push_slice(Section::TokenStarts, &[0u32, 1, 3, 6]);
        b.push_bytes(Section::TokenBytes, b"abcdef".as_slice());
        b.push_bytes(Section::NormalizerName, b"NFC".as_slice());
        b.finish()
    }

    #[test]
    fn a_rank_table_compiles_to_the_same_blob_every_time() {
        let mut rows: Vec<Vec<u8>> = (0..=u8::MAX).map(|b| vec![b]).collect();
        rows.extend((b'a'..=b'z').flat_map(|a| (b'a'..=b'e').map(move |b| vec![a, b])));
        let source = crate::artifact::Source {
            model: crate::artifact::Model::Tiktoken { rows },
            added: Vec::new(),
            normalizer: None,
            pretokenizer: None,
            digest: 0,
        };
        let first = compile(&source).expect("compiles");
        for _ in 0..8 {
            assert_eq!(compile(&source).expect("compiles"), first);
        }
    }

    #[test]
    fn sections_land_on_alignment_boundaries() {
        let bytes = sample();
        let blob = aligned(&bytes);
        for entry in blob.table {
            assert_eq!(entry.offset as usize % ALIGN, 0, "section {}", entry.kind);
        }
        assert_eq!(
            bytes.len() % ALIGN,
            0,
            "the blob itself is a whole number \
            of lines, so a following blob would start aligned too"
        );
    }

    #[test]
    fn a_section_reads_back_as_the_rows_it_was_written_from() {
        let bytes = sample();
        let blob = aligned(&bytes);
        assert_eq!(
            blob.slice::<u32>(Section::TokenStarts).unwrap(),
            [0, 1, 3, 6]
        );
        assert_eq!(blob.bytes_of(Section::TokenBytes).unwrap(), b"abcdef");
        assert_eq!(blob.text(Section::NormalizerName), Some("NFC"));
        assert_eq!(blob.bytes_of(Section::PairTags), None);
        assert_eq!(
            blob.required(Section::PairTags),
            Err(BlobError::MissingSection(Section::PairTags))
        );
    }

    #[test]
    fn the_digest_sees_a_flipped_byte() {
        let mut bytes = sample();
        assert!(aligned(&bytes).verify().is_ok());
        let last = bytes.len() - ALIGN;
        bytes[last] ^= 1;
        assert_eq!(aligned(&bytes).verify(), Err(BlobError::Corrupt));
    }

    #[test]
    fn a_foreign_header_is_refused() {
        let mut bytes = sample();
        bytes[0] = b'X';
        assert_eq!(
            Blob::parse(align_up(&bytes)).map(|_| ()),
            Err(BlobError::BadMagic)
        );

        let mut bytes = sample();
        bytes[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert_eq!(
            Blob::parse(align_up(&bytes)).map(|_| ()),
            Err(BlobError::Version {
                found: VERSION + 1,
                expected: VERSION,
            })
        );
    }

    #[test]
    fn a_truncated_blob_is_refused() {
        let bytes = sample();
        let short = align_up(&bytes[..bytes.len() - ALIGN]);
        assert_eq!(Blob::parse(short).map(|_| ()), Err(BlobError::Truncated));
    }

    /// A `Vec<u8>` is byte-aligned, so a test does by hand what
    /// [`include_blob!`] does at link time: over-allocate, start at the first
    /// 64-byte boundary, and leak, since `from_blob` wants `'static` storage.
    fn align_up(bytes: &[u8]) -> &'static [u8] {
        let raw: &'static mut [u8] = Box::leak(vec![0u8; bytes.len() + ALIGN].into_boxed_slice());
        let skip = (ALIGN - raw.as_ptr() as usize % ALIGN) % ALIGN;
        raw[skip..skip + bytes.len()].copy_from_slice(bytes);
        &raw[skip..skip + bytes.len()]
    }

    pub(crate) fn aligned_static(bytes: &[u8]) -> Blob<'static> {
        Blob::parse(align_up(bytes)).expect("blob parses")
    }

    fn aligned(bytes: &[u8]) -> Blob<'static> {
        aligned_static(bytes)
    }
}
