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
//! The end-to-end routing-token computation for one image, as a [`Profile`]
//! method.
//!
//! Composes the crate's pieces in the order the engine does: read the raw header
//! dimensions, apply the model's resize to get `token_count`, hash the raw bytes
//! into `content_key`, and assemble the token span with the key folded into the
//! first placeholder. The result is the token sequence the orchestrator splices
//! at the image's placeholder position so its prefix block hashes match the
//! engine's.

use crate::{
    content_key::content_key,
    decode::{DecodeError, image_dimensions},
    layout::LayoutError,
    profile::Profile,
    span::{SpanSpec, SpanTokens, first_placeholder, image_span},
};

/// Why routing tokens could not be produced for an image. Each variant is a
/// reason the caller routes that image media-blind rather than mis-hashing. An
/// unknown model is not here: it is a [`profile`](crate::profile) `None`
/// resolved at startup, before any routing is attempted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutingError {
    /// The image header could not be read.
    Decode(DecodeError),
    /// The model's resize rejected the image (the engine would reject it too).
    Layout(LayoutError),
    /// The model's span token ids are checkpoint-driven and must be resolved
    /// from the tokenizer; this registry-only path cannot build the span.
    TokensFromTokenizer,
}

impl core::fmt::Display for RoutingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RoutingError::Decode(e) => write!(f, "decode: {e}"),
            RoutingError::Layout(e) => write!(f, "layout: {e}"),
            RoutingError::TokensFromTokenizer => {
                f.write_str("span tokens are checkpoint-driven; resolve from the tokenizer")
            }
        }
    }
}

impl std::error::Error for RoutingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RoutingError::Decode(e) => Some(e),
            RoutingError::Layout(e) => Some(e),
            RoutingError::TokensFromTokenizer => None,
        }
    }
}

impl Profile {
    /// Builds the routing token span for one image from its raw encoded bytes.
    ///
    /// `tier` is the size class folded into `content_key`; `max_long_side_pixel`
    /// is the per-image `MiniMax` sizing hint (`None` when the request gave
    /// none). The returned span is the begin marker (if any), `token_count`
    /// placeholders with `content_key` folded into the first, and the end marker
    /// (if any). For a tiled image (LFM2-VL split into tiles) a marker comes
    /// before each tile and before the thumbnail, and the key folds into the
    /// first tile's first placeholder; `span::image_span` builds that layout.
    ///
    /// Only a model whose image span tokens are [`SpanTokens::Static`] resolves
    /// here; a [`SpanTokens::FromTokenizer`] model returns
    /// [`RoutingError::TokensFromTokenizer`] so the caller supplies
    /// tokenizer-resolved ids on a future path.
    pub fn image_routing_tokens(
        &self,
        bytes: &[u8],
        tier: u64,
        max_long_side_pixel: Option<i64>,
    ) -> Result<Vec<i32>, RoutingError> {
        let spec = match self.image_span() {
            SpanTokens::FromTokenizer(_) => return Err(RoutingError::TokensFromTokenizer),
            SpanTokens::Static(spec) => spec,
        };
        let (width, height) = image_dimensions(bytes).map_err(RoutingError::Decode)?;
        let layout = self
            .image_layout(width, height, max_long_side_pixel)
            .map_err(RoutingError::Layout)?;
        let key = content_key(bytes, tier);
        let tiles = self
            .vision()
            .tile_grid(width, height)
            .map_err(RoutingError::Layout)?;
        let mut span = image_span(&spec, layout.token_count, tiles.as_ref());
        if layout.token_count > 0 {
            span[first_placeholder(&spec, tiles.as_ref())] = key as i32;
        }
        Ok(span)
    }

    /// Builds the clean image token span for one image from its raw encoded
    /// bytes — the run a caller substitutes in place of the image at inference —
    /// using a caller-supplied [`SpanSpec`] (resolve a
    /// [`SpanTokens::FromTokenizer`] model's ids with
    /// [`resolve_image_span`](Profile::resolve_image_span) first).
    ///
    /// The engine embeds this exact sequence for the image; it folds no
    /// `content_key`. The run is the begin marker (if any), `token_count`
    /// placeholders, and the end marker (if any); a tiled image also carries a
    /// marker before each tile and before the thumbnail, as `span::image_span`
    /// lays out. `max_long_side_pixel` is the per-image `MiniMax` sizing hint
    /// (`None` when the request gave none).
    pub fn image_placeholder_tokens_with_spec(
        &self,
        bytes: &[u8],
        max_long_side_pixel: Option<i64>,
        spec: SpanSpec,
    ) -> Result<Vec<i32>, RoutingError> {
        let (width, height) = image_dimensions(bytes).map_err(RoutingError::Decode)?;
        let layout = self
            .image_layout(width, height, max_long_side_pixel)
            .map_err(RoutingError::Layout)?;
        let tiles = self
            .vision()
            .tile_grid(width, height)
            .map_err(RoutingError::Layout)?;
        Ok(image_span(&spec, layout.token_count, tiles.as_ref()))
    }

    /// Resolves this model's image [`SpanSpec`] — the concrete placeholder and
    /// optional begin/end marker ids.
    ///
    /// A [`SpanTokens::Static`] model returns its baked-in spec; a
    /// [`SpanTokens::FromTokenizer`] model maps its marker *strings* to ids via
    /// `lookup` (the loaded tokenizer's special-token map), so the ids track
    /// whatever the served checkpoint assigns. Resolve once at startup.
    ///
    /// # Callers
    ///
    /// This answers a caller that hands the chat template an **image content
    /// part**: the template renders whatever markers the family wants around
    /// the placeholder, and this span replaces only the placeholder between
    /// them. A caller that injects the placeholder as ordinary **text** takes
    /// the template's text branch, gets no markers, and wants
    /// [`resolve_injected_image_span`](Profile::resolve_injected_image_span)
    /// instead — for `qwen3_5` the two differ, and picking this one there
    /// produces a prompt shape nothing downstream can catch.
    ///
    /// # Errors
    ///
    /// Returns [`RoutingError::TokensFromTokenizer`] if a required marker string
    /// does not resolve (the tokenizer lacks it), so the caller routes that image
    /// media-blind rather than hashing a wrong span.
    pub fn resolve_image_span(
        &self,
        lookup: impl Fn(&str) -> Option<i32>,
    ) -> Result<SpanSpec, RoutingError> {
        match self.image_span() {
            SpanTokens::Static(spec) => Ok(spec),
            SpanTokens::FromTokenizer(markers) => {
                let id = |s: &str| lookup(s).ok_or(RoutingError::TokensFromTokenizer);
                let begin_marker = match markers.begin {
                    Some(s) => Some(id(s)?),
                    None => None,
                };
                let end_marker = match markers.end {
                    Some(s) => Some(id(s)?),
                    None => None,
                };
                Ok(SpanSpec {
                    image_token_id: id(markers.image)?,
                    begin_marker,
                    end_marker,
                })
            }
        }
    }

    /// This model's image [`SpanSpec`] for a caller that put the placeholder
    /// into the prompt as ordinary **text** rather than as an image content
    /// part.
    ///
    /// [`resolve_image_span`](Profile::resolve_image_span) answers for the
    /// caller the registry was written around: one that hands the chat
    /// template an image part, so the template renders whatever markers the
    /// family wants and the span replaces only the placeholder between them.
    /// A caller that injects the placeholder as text takes the template's
    /// *text* branch, which emits the text verbatim and nothing else — so for
    /// a family whose template would have supplied markers, that span is short
    /// by exactly those markers, and the prompt reaching the model is a shape
    /// it was not trained on. Nothing downstream catches it: the engine scans
    /// for runs of the placeholder id and never looks at the markers.
    ///
    /// Identical to `resolve_image_span` for every family whose template
    /// renders the bare placeholder, which is all of them but `qwen3_5`.
    ///
    /// # Errors
    ///
    /// As [`resolve_image_span`](Profile::resolve_image_span).
    pub fn resolve_injected_image_span(
        &self,
        lookup: impl Fn(&str) -> Option<i32>,
    ) -> Result<SpanSpec, RoutingError> {
        Ok(self
            .resolve_image_span(lookup)?
            .with_template_markers(self.vision().template_markers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode::png, profile::profile, span::routing_span};

    #[test]
    fn m3_composes_dims_layout_key_and_span() {
        let bytes = png(560, 560);
        let m3 = profile("minimax-m3").unwrap();
        let got = m3.image_routing_tokens(&bytes, 2016, None).unwrap();

        // It must equal composing the pieces by hand.
        let layout = m3.image_layout(560, 560, None).unwrap();
        let key = content_key(&bytes, 2016);
        let spec = crate::SpanSpec {
            image_token_id: 200025,
            begin_marker: Some(200029),
            end_marker: Some(200030),
        };
        assert_eq!(got, routing_span(&spec, layout.token_count, key));

        // And the shape: begin marker, token_count slots of which the first
        // folds the key and the rest are 200025, end marker.
        let n = layout.token_count as usize;
        assert_eq!(got.len(), n + 2);
        assert_eq!((got[0], got[n + 1]), (200029, 200030));
        assert_eq!(got[1], key as i32);
        assert!(got[2..=n].iter().all(|&t| t == 200025));
    }

    #[test]
    fn tier_changes_only_the_folded_slot() {
        let bytes = png(560, 560);
        let m3 = profile("minimax-m3").unwrap();
        let a = m3.image_routing_tokens(&bytes, 1, None).unwrap();
        let b = m3.image_routing_tokens(&bytes, 2, None).unwrap();
        // content_key folds tier in at the first placeholder, after the
        // begin marker; every other token is identical.
        assert_ne!(a[1], b[1]);
        assert_eq!((a[0], &a[2..]), (b[0], &b[2..]));
    }

    #[test]
    fn gemma4_defers_to_tokenizer() {
        let bytes = png(448, 448);
        assert_eq!(
            profile("gemma4")
                .unwrap()
                .image_routing_tokens(&bytes, 0, None),
            Err(RoutingError::TokensFromTokenizer)
        );
    }

    #[test]
    fn undecodable_bytes_error() {
        assert_eq!(
            profile("minimax-m3")
                .unwrap()
                .image_routing_tokens(b"not an image", 0, None),
            Err(RoutingError::Decode(DecodeError::Unreadable))
        );
    }

    /// MAX hashes a DeepSeek-V4.1 image at `start_idx`, the span's start
    /// position, which carries the image token like every other position.
    /// So the key folds into the first slot of a marker-free run.
    #[test]
    fn deepseek_v41_folds_the_key_at_the_span_start() {
        let bytes = png(1000, 700);
        let ds = profile("deepseek-v41").unwrap();
        let got = ds.image_routing_tokens(&bytes, 0, None).unwrap();
        assert_eq!(got.len(), 427);
        assert_eq!(got[0], content_key(&bytes, 0) as i32);
        assert!(got[1..].iter().all(|&t| t == 129264));
        assert_eq!(
            ds.image_placeholder_tokens_with_spec(
                &bytes,
                None,
                ds.resolve_image_span(|_| None).unwrap()
            ),
            Ok(vec![129264; 427])
        );
    }

    #[test]
    fn layout_rejection_propagates() {
        // 4000x4000 with a 4000px long-side hint exceeds m3's total-pixel cap,
        // which the engine rejects; routing must surface it, not fold a bad span.
        let err = profile("minimax-m3")
            .unwrap()
            .image_routing_tokens(&png(4000, 4000), 0, Some(4000))
            .unwrap_err();
        assert_eq!(err, RoutingError::Layout(LayoutError::ExceedsTotalPixels));
    }

    #[test]
    fn display_and_source_match_the_wrapped_error() {
        use std::error::Error;

        // A wrapping variant delegates its message to the inner error and exposes
        // it through source(); a leaf variant has its own message and no source.
        let wrapped = RoutingError::Decode(DecodeError::Unreadable);
        assert_eq!(wrapped.to_string(), "decode: unreadable image header");
        assert!(wrapped.source().is_some());

        let leaf = RoutingError::TokensFromTokenizer;
        assert_eq!(
            leaf.to_string(),
            "span tokens are checkpoint-driven; resolve from the tokenizer"
        );
        assert!(leaf.source().is_none());
    }

    /// Qwen's injected span carries the markers its chat template would have
    /// rendered; gemma4's is unchanged because its template renders none.
    ///
    /// The reference template (`chat_template.jinja` on
    /// `RadixArk/Qwen3.8-27B-NVFP4`) emits
    /// `<|vision_start|><|image_pad|><|vision_end|>` on its image branch and
    /// `item.text` verbatim on its text branch, so a text-injected placeholder
    /// arrives with no markers around it.
    #[test]
    fn an_injected_span_carries_the_markers_the_template_would_have_rendered() {
        let qwen = profile("qwen3_5").expect("registered");
        assert_eq!(
            qwen.resolve_image_span(|_| None).unwrap(),
            SpanSpec {
                image_token_id: 248056,
                begin_marker: None,
                end_marker: None,
            },
            "MAX substitutes only the pad run; its template supplied the rest"
        );
        assert_eq!(
            qwen.resolve_injected_image_span(|_| None).unwrap(),
            SpanSpec {
                image_token_id: 248056,
                begin_marker: Some(248053),
                end_marker: Some(248054),
            },
            "a text-injected placeholder gets no markers from the template"
        );
    }

    /// A family whose template renders the bare placeholder answers both
    /// callers identically, which is every family but `qwen3_5`.
    #[test]
    fn a_family_whose_template_renders_no_markers_answers_both_callers_alike() {
        let lookup = |s: &str| match s {
            "<|image|>" => Some(7),
            "<|image>" => Some(8),
            "<image|>" => Some(9),
            _ => None,
        };
        for name in ["gemma4", "minimax-m3"] {
            let p = profile(name).expect("registered");
            assert!(p.vision().template_markers.is_none(), "{name}");
            assert_eq!(
                p.resolve_injected_image_span(lookup).ok(),
                p.resolve_image_span(lookup).ok(),
                "{name}"
            );
        }
    }

    #[test]
    fn resolve_image_span_maps_markers_to_ids() {
        let g = profile("gemma4").unwrap();
        // A tokenizer lookup resolves gemma4's marker strings to their ids.
        let lookup = |s: &str| match s {
            "<|image|>" => Some(258880),
            "<|image>" => Some(255999),
            "<image|>" => Some(258882),
            _ => None,
        };
        assert_eq!(
            g.resolve_image_span(lookup).unwrap(),
            crate::SpanSpec {
                image_token_id: 258880,
                begin_marker: Some(255999),
                end_marker: Some(258882),
            }
        );
        // A missing marker routes media-blind rather than hashing a wrong span.
        assert_eq!(
            g.resolve_image_span(|_| None),
            Err(RoutingError::TokensFromTokenizer)
        );
    }

    #[test]
    fn static_model_ignores_the_lookup() {
        // minimax-m3 is Static: resolve returns its baked-in spec, lookup unused.
        let spec = profile("minimax-m3")
            .unwrap()
            .resolve_image_span(|_| None)
            .unwrap();
        assert_eq!(spec.image_token_id, 200025);
        assert_eq!(spec.begin_marker, Some(200029));
        assert_eq!(spec.end_marker, Some(200030));
    }

    #[test]
    fn placeholder_span_for_gemma4_is_the_clean_run_no_fold() {
        let g = profile("gemma4").unwrap();
        let spec = crate::SpanSpec {
            image_token_id: 258880,
            begin_marker: Some(255999),
            end_marker: Some(258882),
        };
        let bytes = png(896, 896);
        let clean = g
            .image_placeholder_tokens_with_spec(&bytes, None, spec)
            .unwrap();
        // begin, N image tokens, end — no content key anywhere.
        let n = g.image_layout(896, 896, None).unwrap().token_count as usize;
        assert_eq!(clean.len(), n + 2);
        assert_eq!(clean.first(), Some(&255999));
        assert_eq!(clean.last(), Some(&258882));
        assert!(clean[1..=n].iter().all(|&t| t == 258880));
    }
}
