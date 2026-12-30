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
//! Where text is cut into pieces before any engine sees it: the checkpoint's regex
//! ([`regex`]), a scanning [`Scheme`](scheme::Scheme), or word starts ([`word_split`]).

pub mod ascii;
pub mod bitmap;
pub mod regex;
pub mod scheme;
pub mod word_split;

use regex_automata::meta::{BuildError, Regex};

use crate::word_split::WordSplit;

#[derive(Clone)]
pub struct Pretokenizer {
    segmenter: Segmenter,
    /// Whether `encode_text_only` may split long texts for parallel encoding.
    pub(crate) parallel_safe: bool,
}

#[derive(Clone, Debug)]
enum Segmenter {
    /// The checkpoint's own regex, optionally shadowed by a scanning scheme.
    Pattern(PatternSplit),
    /// Word starts read out of a metaspace vocabulary; see [`word_split`].
    Words(WordSplit),
}

enum Splits<'a> {
    Pattern(regex::Splits<'a>),
    Words(word_split::Splits<'a>),
}

impl<'a> Iterator for Splits<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Pattern(splits) => splits.next(),
            Self::Words(splits) => splits.next(),
        }
    }
}

#[derive(Clone, Debug)]
struct PatternSplit {
    pat: Regex,
    /// Per pattern, whether its last character is a look-ahead.
    lookahead: Vec<bool>,
    /// The pattern index standing in for a grouped scheme's digit arms, and
    /// the group size its runs cut into.
    digit_groups: Option<(usize, usize)>,
    /// The catch-all for arms that miss characters; HF keeps a run as one piece.
    gap_pattern: Option<usize>,
    scheme: Option<crate::scheme::Scheme>,
    /// Matches isolated before `pat` runs on the gaps, as HF's `Sequence`. Isolating
    /// a CJK run makes a preceding space end-of-gap: `\s+\s` keeps `  你` as `  ` + `你`.
    isolate: Option<Regex>,
}

impl Pretokenizer {
    /// One-way on purpose: a scanner is correct only paired with its own scheme.
    pub fn disable_ascii_fast_path(&mut self) {
        if let Segmenter::Pattern(p) = &mut self.segmenter {
            p.scheme = None;
        }
    }

    pub(crate) fn words(split: WordSplit) -> Self {
        Self {
            segmenter: Segmenter::Words(split),
            // Word starts are safe splits by construction.
            parallel_safe: true,
        }
    }

    pub fn set_parallel_safe(&mut self, enabled: bool) {
        self.parallel_safe = enabled;
    }

    /// The regex arm, the reference the benches and differentials check against.
    fn pattern(&self) -> Option<&PatternSplit> {
        match &self.segmenter {
            Segmenter::Pattern(p) => Some(p),
            Segmenter::Words(_) => None,
        }
    }

    /// Calls `f` with each piece, whichever way this family cuts text.
    pub fn for_each_piece<'a, F>(&'a self, text: &'a str, f: F)
    where
        F: FnMut(&'a str),
    {
        match &self.segmenter {
            Segmenter::Pattern(p) if p.scheme.is_some() => self.for_each_scheme_piece(text, f),
            Segmenter::Pattern(_) => self.for_each_regex_piece(text, f),
            Segmenter::Words(w) => w.for_each_piece(text, f),
        }
    }

    /// The reference regex pieces for a pattern segmenter, or vocabulary-derived
    /// word pieces for a word segmenter.
    pub fn split<'a>(&'a self, text: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        match &self.segmenter {
            Segmenter::Pattern(pattern) => Splits::Pattern(regex::Splits::new(pattern, text)),
            Segmenter::Words(words) => Splits::Words(word_split::Splits::new(words, text)),
        }
    }

    /// The byte offsets to cut `text` at for `want` chunks, or `None` when this
    /// segmenter cannot promise a cut leaves the ids unchanged.
    pub(crate) fn chunk_boundaries(&self, text: &str, want: usize) -> Option<Vec<usize>> {
        let bytes = text.as_bytes();
        let chunk = text.len() / want;
        let mut out = Vec::with_capacity(want + 1);
        out.push(0);
        for i in 1..want {
            let target = i * chunk;
            let split = match &self.segmenter {
                Segmenter::Pattern(p) => bitmap::find_safe_split_point(bytes, target, p.scheme?),
                Segmenter::Words(w) => w.safe_split_point(bytes, target),
            };
            if let Some(split) = split
                && split < text.len()
                && Some(split) != out.last().copied()
            {
                out.push(split);
            }
        }
        out.push(text.len());
        Some(out)
    }

    pub(crate) fn scheme(&self) -> Option<crate::scheme::Scheme> {
        self.pattern().and_then(|p| p.scheme)
    }
}

impl Pretokenizer {
    #[allow(clippy::result_large_err)]
    pub(crate) fn from_scheme(
        pattern: &str,
        scheme: crate::scheme::Scheme,
    ) -> Result<Self, BuildError> {
        let mut patterns = regex::lookahead_patterns(pattern, scheme.digits);
        // The grouped-digit rewrite lands after the fixed look-ahead trio.
        let digit_groups = if let crate::scheme::Digits::Grouped { group } = scheme.digits {
            Some((patterns.len() - 1, group))
        } else {
            None
        };
        // The checkpoint's arms leave characters unclaimed; ours appends a catch-all.
        let gap_pattern = (!scheme.arms_are_total).then(|| {
            patterns.push((regex::GAP_PATTERN.to_string(), false));
            patterns.len() - 1
        });
        let refs: Vec<&str> = patterns.iter().map(|(p, _)| p.as_str()).collect();
        let pat = Regex::new_many(&refs)?;
        let isolate = scheme.isolate_regex().map(|p| Regex::new(&p)).transpose()?;
        Ok(Self {
            segmenter: Segmenter::Pattern(PatternSplit {
                pat,
                lookahead: patterns.iter().map(|(_, look)| *look).collect(),
                digit_groups,
                gap_pattern,
                scheme: Some(scheme),
                isolate,
            }),
            parallel_safe: true,
        })
    }
}
