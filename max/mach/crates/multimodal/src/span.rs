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
//! The image token span: the token sequence one image contributes to the
//! stream, in two variants that share one builder.
//!
//! For an image the engine's prompt holds, in order, an optional begin-of-image
//! marker, `token_count` placeholder tokens, and an optional end-of-image
//! marker (gemma4 and MiniMax-M3 use markers; `qwen3_5`'s span does not, its
//! template renders them). [`placeholder_span`]
//! is exactly that — the clean run the engine embeds for inference, the tokens a
//! caller substitutes in place of the image.
//!
//! [`routing_span`] is the same run with one change for prefix-cache routing:
//! the image's `content_key` is folded into the first placeholder slot,
//! mirroring MAX's `TokenHashOverride` at `image.start_idx` (one slot per image,
//! applied only while hashing). An orchestrator reproduces it to make its block
//! hashes match the engine's.
//!
//! This module assembles the span from already-resolved token ids. Where those
//! ids come from (a code constant for M3, the checkpoint tokenizer for gemma4)
//! is the caller's concern, so this stays pure and model-generic.

use serde::{Deserialize, Deserializer};

use crate::layout::TileGrid;

/// The per-model image token roles needed to build a routing span. The
/// placeholder is repeated `token_count` times; the markers wrap the block for
/// models that use them and are `None` otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpanSpec {
    /// The image placeholder token id, repeated for each merged vision token.
    pub image_token_id: i32,
    /// Begin-of-image marker token id, or `None` if the model has none.
    pub begin_marker: Option<i32>,
    /// End-of-image marker token id, or `None` if the model has none.
    pub end_marker: Option<i32>,
}

impl SpanSpec {
    /// This span with `markers` supplying whichever markers the span itself
    /// does not carry — the span a caller needs when it injected the
    /// placeholder as ordinary text and the chat template rendered nothing
    /// around it.
    ///
    /// A span that already carries a marker keeps its own: a family recording
    /// both would be describing one pair twice, and the span's is the pair the
    /// engine agreed to. No registry entry does, so the fill is total in
    /// practice; the precedence is here so the combination has one defined
    /// answer rather than a caller-dependent one.
    #[must_use]
    pub fn with_template_markers(self, markers: Option<TemplateMarkers>) -> Self {
        let Some(markers) = markers else {
            return self;
        };
        SpanSpec {
            begin_marker: self.begin_marker.or(Some(markers.begin)),
            end_marker: self.end_marker.or(Some(markers.end)),
            ..self
        }
    }
}

/// The token *strings* of a model whose span ids are checkpoint-driven
/// ([`SpanTokens::FromTokenizer`]). The loaded tokenizer resolves each string to
/// its id; holding the strings here (not the ids) is what lets the registry stay
/// model-generic while adapting to whatever ids the served checkpoint assigns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanMarkers {
    /// The image placeholder token string (e.g. gemma4 `"<|image|>"`).
    pub image: &'static str,
    /// Begin-of-image marker string, or `None` if the model has none.
    pub begin: Option<&'static str>,
    /// End-of-image marker string, or `None` if the model has none.
    pub end: Option<&'static str>,
}

/// Leaks the strings to match the compiled-in registry's `'static` ones: a
/// process parses each artifact config once.
impl<'de> Deserialize<'de> for SpanMarkers {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Owned {
            image: String,
            #[serde(default)]
            begin: Option<String>,
            #[serde(default)]
            end: Option<String>,
        }
        let leak = |s: String| -> &'static str { s.leak() };
        let owned = Owned::deserialize(d)?;
        Ok(Self {
            image: leak(owned.image),
            begin: owned.begin.map(leak),
            end: owned.end.map(leak),
        })
    }
}

/// The markers a model's chat template renders around the image placeholder
/// in its image-content-part branch.
///
/// [`SpanSpec`] answers "what replaces the placeholder the template rendered",
/// so for a family whose template already emits markers the spec carries none
/// — the caller substitutes only the run between them. That is the right
/// answer for a caller handing the template an image part, and the wrong one
/// for a caller that injected the placeholder as ordinary **text**: the
/// template passes text through verbatim, emits no markers, and the caller
/// must supply them itself.
///
/// Recording them here is what lets both callers ask the registry rather than
/// one of them hardcoding ids. `None` on a family whose template renders the
/// bare placeholder, where [`SpanSpec`] is already complete for everyone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateMarkers {
    /// The begin-of-image marker id the chat template emits.
    pub begin: i32,
    /// The end-of-image marker id the chat template emits.
    pub end: i32,
}

/// How a model's span token ids are sourced. Some families pin them as
/// constants in the engine (MiniMax-M3's placeholder is `200025`); others read
/// them from the checkpoint config at load time (gemma4's image/boi/eoi ids),
/// so the orchestrator must resolve those from its loaded tokenizer rather than
/// hardcode a value that could diverge from the checkpoint the engine serves.
/// The registry records which, so span construction stays model-generic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SpanTokens {
    /// Token ids are stable constants for this model family.
    Static(SpanSpec),
    /// Token ids vary by checkpoint; resolve the marker strings to ids via the
    /// loaded tokenizer (see [`Profile::resolve_image_span`](crate::Profile)).
    FromTokenizer(SpanMarkers),
}

/// Builds the clean image token span the engine embeds for inference — the
/// tokens a caller substitutes in place of one image: the optional begin marker,
/// then `token_count` placeholder tokens, then the optional end marker. No
/// `content_key` fold (that is [`routing_span`]'s concern).
///
/// When `token_count` is 0 the span is just the markers, if any.
#[must_use]
pub fn placeholder_span(spec: &SpanSpec, token_count: u32) -> Vec<i32> {
    let markers = usize::from(spec.begin_marker.is_some()) + usize::from(spec.end_marker.is_some());
    let mut span = Vec::with_capacity(token_count as usize + markers);
    if let Some(begin) = spec.begin_marker {
        span.push(begin);
    }
    for _ in 0..token_count {
        span.push(spec.image_token_id);
    }
    if let Some(end) = spec.end_marker {
        span.push(end);
    }
    span
}

/// Builds one image's span: [`placeholder_span`], or for an image split into
/// `tiles` the begin marker, each tile's marker and placeholders in row-major
/// order, the thumbnail's marker and placeholders, and the end marker.
///
/// `token_count` is the image's placeholders; a tiled span takes its counts
/// from `tiles` instead.
#[must_use]
pub fn image_span(spec: &SpanSpec, token_count: u32, tiles: Option<&TileGrid>) -> Vec<i32> {
    let Some(tiles) = tiles else {
        return placeholder_span(spec, token_count);
    };
    let markers = tiles.rows * tiles.cols + 3;
    let mut span = Vec::with_capacity((tiles.token_count() + markers) as usize);
    span.extend(spec.begin_marker);
    for row in 0..tiles.rows {
        for col in 0..tiles.cols {
            span.push(tiles.tile_marker(row, col));
            span.extend(std::iter::repeat_n(
                spec.image_token_id,
                tiles.tile_tokens as usize,
            ));
        }
    }
    span.push(tiles.thumbnail_marker);
    span.extend(std::iter::repeat_n(
        spec.image_token_id,
        tiles.thumbnail_tokens as usize,
    ));
    span.extend(spec.end_marker);
    span
}

/// Where the first placeholder of [`image_span`] sits: after the begin
/// marker, if any, and after the first tile's marker in a tiled span.
#[must_use]
pub fn first_placeholder(spec: &SpanSpec, tiles: Option<&TileGrid>) -> usize {
    usize::from(spec.begin_marker.is_some()) + usize::from(tiles.is_some())
}

/// Builds the routing token span for one image: [`placeholder_span`] with the
/// image's `content_key` folded into the first placeholder slot (after the begin
/// marker, if any).
///
/// `content_key` is narrowed to its low 32 bits (`as i32`), the only part that
/// reaches the block hash once each token is serialized as `int32` little-endian
/// (matching MAX and the Go `block_hasher`). When `token_count` is 0 there is no
/// placeholder to fold into, so the span is just the markers, if any.
#[must_use]
pub fn routing_span(spec: &SpanSpec, token_count: u32, content_key: i64) -> Vec<i32> {
    let mut span = placeholder_span(spec, token_count);
    if token_count > 0 {
        // The first placeholder sits right after the begin marker, if present.
        let first = usize::from(spec.begin_marker.is_some());
        span[first] = content_key as i32;
    }
    span
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A marker-free span, as `qwen3_5`'s is.
    const BARE: SpanSpec = SpanSpec {
        image_token_id: 248056,
        begin_marker: None,
        end_marker: None,
    };
    const GEMMA4: SpanSpec = SpanSpec {
        image_token_id: 258880,
        begin_marker: Some(255999),
        end_marker: Some(258882),
    };

    #[test]
    fn bare_span_folds_first_slot() {
        let span = routing_span(&BARE, 4, 0x0BAD_F00D);
        assert_eq!(span, vec![0x0BAD_F00D, 248056, 248056, 248056]);
    }

    #[test]
    fn gemma4_markers_fold_first_placeholder_after_begin() {
        let span = routing_span(&GEMMA4, 3, 42);
        // begin, then fold at the first placeholder (not the marker), then
        // placeholders, then end.
        assert_eq!(span, vec![255999, 42, 258880, 258880, 258882]);
    }

    #[test]
    fn single_placeholder_is_the_fold() {
        assert_eq!(routing_span(&BARE, 1, 7), vec![7]);
        assert_eq!(routing_span(&GEMMA4, 1, 7), vec![255999, 7, 258882]);
    }

    #[test]
    fn zero_token_count_yields_markers_only_and_no_fold() {
        assert_eq!(routing_span(&BARE, 0, 99), Vec::<i32>::new());
        assert_eq!(routing_span(&GEMMA4, 0, 99), vec![255999, 258882]);
    }

    #[test]
    fn content_key_is_narrowed_to_low_32_bits() {
        // High bits must not survive: the slot carries only `content_key as i32`.
        let ck: i64 = 0x1234_5678_9ABC_DEF0u64 as i64;
        let span = routing_span(&BARE, 1, ck);
        assert_eq!(span[0], 0x9ABC_DEF0u32 as i32);
        // A key differing only above bit 32 folds to the same slot value.
        let ck2: i64 = 0xFFFF_FFFF_9ABC_DEF0u64 as i64;
        assert_eq!(routing_span(&BARE, 1, ck2)[0], span[0]);
    }

    #[test]
    fn length_is_token_count_plus_markers() {
        assert_eq!(routing_span(&BARE, 16, 1).len(), 16);
        assert_eq!(routing_span(&GEMMA4, 16, 1).len(), 18);
    }

    #[test]
    fn placeholder_span_is_the_clean_run_with_no_fold() {
        // gemma4: begin, N image tokens, end — every placeholder is the image
        // token (no content key anywhere).
        assert_eq!(
            placeholder_span(&GEMMA4, 3),
            vec![255999, 258880, 258880, 258880, 258882]
        );
        // A bare span: no markers, just N image tokens.
        assert_eq!(
            placeholder_span(&BARE, 4),
            vec![248056, 248056, 248056, 248056]
        );
    }

    #[test]
    fn placeholder_span_zero_count_is_markers_only() {
        assert_eq!(placeholder_span(&GEMMA4, 0), vec![255999, 258882]);
        assert_eq!(placeholder_span(&BARE, 0), Vec::<i32>::new());
    }

    const LFM2_VL: SpanSpec = SpanSpec {
        image_token_id: 124907,
        begin_marker: Some(125009),
        end_marker: Some(125010),
    };

    fn lfm2_vl_tiles(rows: u32, cols: u32, thumbnail: u32) -> TileGrid {
        TileGrid {
            rows,
            cols,
            tile_tokens: 2,
            thumbnail_tokens: thumbnail,
            tile_marker_base: 124908,
            tile_marker_stride: 10,
            thumbnail_marker: 125008,
        }
    }

    #[test]
    fn image_span_without_tiles_is_the_placeholder_span() {
        assert_eq!(image_span(&LFM2_VL, 3, None), placeholder_span(&LFM2_VL, 3));
        assert_eq!(first_placeholder(&LFM2_VL, None), 1);
    }

    #[test]
    fn tiled_span_marks_each_tile_and_the_thumbnail() {
        let tiles = lfm2_vl_tiles(2, 2, 3);
        let p = 124907;
        assert_eq!(
            image_span(&LFM2_VL, tiles.token_count(), Some(&tiles)),
            vec![
                125009, 124908, p, p, 124909, p, p, 124918, p, p, 124919, p, p, 125008, p, p, p,
                125010,
            ]
        );
        assert_eq!(first_placeholder(&LFM2_VL, Some(&tiles)), 2);
        assert_eq!(tiles.token_count(), 11);
    }

    #[test]
    fn routing_span_is_placeholder_span_with_one_slot_overwritten() {
        // The two differ only at the folded slot (first placeholder after any
        // begin marker); everywhere else they are identical.
        for &(spec, first) in &[(GEMMA4, 1usize), (BARE, 0usize)] {
            let clean = placeholder_span(&spec, 5);
            let routed = routing_span(&spec, 5, 0xABCD);
            assert_eq!(clean.len(), routed.len());
            for i in 0..clean.len() {
                if i == first {
                    assert_eq!(routed[i], 0xABCD);
                } else {
                    assert_eq!(routed[i], clean[i]);
                }
            }
        }
    }
}
