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
//! `kv_config_hash` v5: the layout-plus-identity fingerprint of the per-leaf
//! dKV store (design 4.3; identity terms since v5).
//!
//! The handshake sends it and a reconnect may reattach only a store whose
//! recorded hash matches; a store with another hash is purged
//! (CLIN-1474), so shares written by an older engine, whose blocks were whole
//! per-class pages, are dropped rather than misread as leaf pages. It folds
//! everything that decides what a block's bytes mean: the leaf list (kind,
//! window, page bytes `d_l`, `ratio_l`, row bytes, dtype, layers,
//! replication), the page size, the TP degree, the page-hash scheme — and,
//! since v5, what computed the blocks: the model id, the target checkpoint
//! identity, the drafter identity and the vision encoder identity. Layout
//! alone let a restart on a revised drafter, target checkpoint or vision
//! encoder reattach a share of stale KV. A decode context parallel layout
//! also folds its split (group size and position interleave, see
//! [`DcpHashInput`]); a layout without one folds nothing new. It
//! leaves out the huge-page count `M`, which follows memory and differs
//! between engines that can share a store.

use std::fmt::Write;

use sha2::{Digest, Sha256};

use crate::DkvLeafKind;

/// The canonical form's version.
pub const KV_CONFIG_HASH_VERSION: u32 = 5;

/// What computed the blocks a store holds, beside how they are laid out:
/// each term is an opaque, pre-digested string the wiring layer computes at
/// boot (the digests are hex, the markers plain text, so the two never
/// collide).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityHashInput {
    /// The registry id of the served model, e.g. `XiaomiMiMo/MiMo-V2.6-Flash-RL`,
    /// or the manifest's architecture for a pipeline stage, which has no
    /// registry id.
    pub model: String,
    /// Digest of the resident executable's weight-registry contract — its
    /// registry, its recorded checkpoint shard digests and the MEF's own
    /// binding hash — as the load verified it (DISTINF-815): any re-export
    /// whose MEF bytes moved rekeys, and so does a fine-tune whose re-export
    /// records new shard digests. The digest verification runs only on the
    /// boot whose dKV tier attaches — this term's only consumer — so a
    /// non-dKV boot keys the recorded (unverified) digests that no fold
    /// reads. A sidecar recording no shards folds the
    /// `unrecorded-shards` line in their place;
    /// [`IdentityHashInput::UNRECORDED_TARGET`] marks an export with no
    /// contract sidecar.
    pub target_checkpoint: String,
    /// Digest of the spec MEF sidecar's drafter record — the drafter
    /// identity — or [`IdentityHashInput::NO_DRAFTER`] when this boot has
    /// no drafter whose export records one.
    pub drafter: String,
    /// Digest of the vision MEF's weight-registry contract plus the MEF's
    /// own binding hash — the vision encoder identity, whose embeddings
    /// feed a media prefix cache's image-token pages — or
    /// [`IdentityHashInput::NO_VISION`] on a text boot, or
    /// [`IdentityHashInput::UNRECORDED_VISION`] when the vision export
    /// ships no contract sidecar.
    pub vision_checkpoint: String,
}

impl IdentityHashInput {
    /// The drafter term for a boot whose sidecar records no drafter: plain
    /// text, so it can never collide with a hex digest.
    pub const NO_DRAFTER: &'static str = "no-drafter";

    /// The target term for an export that ships no weight-registry contract
    /// sidecar (one predating `gen_mef --weight-registry`).
    pub const UNRECORDED_TARGET: &'static str = "unrecorded-contract";

    /// The vision term for a text boot (`vision_mef_path` empty): no
    /// encoder feeds the image-token pages, so no vision share is keyed.
    pub const NO_VISION: &'static str = "no-vision";

    /// The vision term for a vision export that ships no weight-registry
    /// contract sidecar — the same marker string as
    /// [`Self::UNRECORDED_TARGET`], since both mean "no recorded contract".
    pub const UNRECORDED_VISION: &'static str = Self::UNRECORDED_TARGET;
}

/// How a decode context parallel group splits a logical page's tokens over
/// the ranks whose device pages a store block holds: `size` ranks, each
/// holding `interleave` consecutive positions in turn.
///
/// A store keyed for one split must never serve another, even where the
/// byte geometry agrees: DCP4 and DCP2 put different tokens in a rank's
/// 128-row device page. Only a split (`size > 1`) is folded, so every
/// non-DCP layout keeps the canonical form, and the stores, it had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DcpHashInput {
    /// Ranks of the DCP group, the shards a store block spans.
    pub size: usize,
    /// Consecutive positions per rank turn. Pass
    /// `engine_core::DCP_POSITION_INTERLEAVE`, never a literal: a configurable
    /// interleave (MAX-1126) must reach the fold through it.
    pub interleave: usize,
}

/// One leaf's contribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafHashInput {
    /// Pool leaf id (also the wire `GroupId` minus one).
    pub leaf: u16,
    pub kind: DkvLeafKind,
    /// Window tokens for a window leaf, 0 otherwise.
    pub window_tokens: u32,
    /// Bytes of one little page, `d_l`.
    pub page_bytes: u64,
    /// Little pages per huge page.
    pub ratio: u32,
    /// Bytes of one row (one layer of a page).
    pub row_bytes: u64,
    /// Rows one little page spans (layers).
    pub rows_per_page: u32,
    /// Element type tag (`bfloat16`, `float8_e4m3fn`, ...).
    pub dtype: String,
    pub replicated_across_tp: bool,
}

/// Everything the v5 hash folds.
///
/// Only byte geometry is folded on the layout side, deliberately: v3's
/// `head_dim`, `n_kv_heads_per_device` and `num_layers` are gone. Two layouts
/// with equal page, row and dtype geometry but a different head split would
/// hash the same and share tier entries; that takes a misconfigured model,
/// since the registry fixes the head split per model and TP degree. The
/// identity side folds what computed the blocks; `None` — a caller that has
/// no identity to fold — leaves a distinguished `identity=none` term, never a
/// vacuous one, so it never aliases an identified engine's share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvConfigHashInput {
    /// Tokens per KV page.
    pub page_size: u32,
    pub tp_degree: usize,
    /// The global layer range a pipeline stage owns: two stages share one
    /// geometry, and keying them alike would let one stage's store serve the
    /// other's layers.
    pub pipeline_layers: Option<(usize, usize)>,
    /// Cacheable leaves only (`Scratch` leaves are never stored).
    pub leaves: Vec<LeafHashInput>,
    /// What computed the blocks; see [`IdentityHashInput`].
    pub identity: Option<IdentityHashInput>,
    /// The decode context parallel split, `None` without one; see
    /// [`DcpHashInput`].
    pub dcp: Option<DcpHashInput>,
}

impl KvConfigHashInput {
    /// The same input with the decode context parallel split `dcp` folded.
    #[must_use]
    pub fn with_dcp(mut self, dcp: Option<DcpHashInput>) -> Self {
        self.dcp = dcp;
        self
    }
}

fn kind_tag(kind: DkvLeafKind) -> &'static str {
    match kind {
        DkvLeafKind::Full => "full",
        DkvLeafKind::Window => "window",
        DkvLeafKind::Recurrent => "recurrent",
    }
}

/// The canonical text that is hashed (exposed for tests).
#[must_use]
pub fn canonical_form(input: &KvConfigHashInput) -> String {
    let mut out = String::new();
    let mut push = |key: &str, value: &dyn std::fmt::Display| {
        if !out.is_empty() {
            out.push('\n');
        }
        write!(out, "{key}={value}").expect("writing to String cannot fail");
    };
    push("v", &KV_CONFIG_HASH_VERSION);
    // The page hash decides what a store's keys mean.
    push("hasher", &block_hash::AHASH_ID);
    match &input.identity {
        Some(identity) => {
            push("model", &identity.model);
            push("target_checkpoint", &identity.target_checkpoint);
            push("drafter", &identity.drafter);
            push("vision_checkpoint", &identity.vision_checkpoint);
        }
        None => push("identity", &"none"),
    }
    push("page_size", &input.page_size);
    push("tensor_parallel_degree", &input.tp_degree.max(1));
    push("leaf_count", &input.leaves.len());
    for l in &input.leaves {
        let p = format!("l{}.", l.leaf);
        push(&format!("{p}kind"), &kind_tag(l.kind));
        push(&format!("{p}window_tokens"), &l.window_tokens);
        push(&format!("{p}page_bytes"), &l.page_bytes);
        push(&format!("{p}ratio"), &l.ratio);
        push(&format!("{p}row_bytes"), &l.row_bytes);
        push(&format!("{p}rows_per_page"), &l.rows_per_page);
        push(&format!("{p}dtype"), &l.dtype);
        push(&format!("{p}replicated"), &u8::from(l.replicated_across_tp));
    }
    if let Some((start, end)) = input.pipeline_layers {
        push("pipeline_layers", &format!("{start}..{end}"));
    }
    if let Some(dcp) = input.dcp.filter(|d| d.size > 1) {
        push("dcp_size", &dcp.size);
        push("dcp_interleave", &dcp.interleave);
    }
    out
}

/// The `kv_config_hash`: the first 8 bytes of the SHA-256 of
/// [`canonical_form`].
#[must_use]
pub fn kv_config_hash(input: &KvConfigHashInput) -> u64 {
    let digest = Sha256::digest(canonical_form(input).as_bytes());
    u64::from_be_bytes(
        digest[..8]
            .try_into()
            .expect("SHA-256 digest always has at least 8 bytes"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(leaf: u16, kind: DkvLeafKind, d: u64, ratio: u32) -> LeafHashInput {
        LeafHashInput {
            leaf,
            kind,
            window_tokens: if matches!(kind, DkvLeafKind::Window) {
                1024
            } else {
                0
            },
            page_bytes: d,
            ratio,
            row_bytes: d / 4,
            rows_per_page: 4,
            dtype: "bfloat16".to_owned(),
            replicated_across_tp: false,
        }
    }

    fn identity() -> IdentityHashInput {
        IdentityHashInput {
            model: "XiaomiMiMo/MiMo-V2.6-Flash-RL".to_owned(),
            target_checkpoint: "deadbeef".to_owned(),
            drafter: "feedface".to_owned(),
            vision_checkpoint: "d15ea5e".to_owned(),
        }
    }

    fn input() -> KvConfigHashInput {
        KvConfigHashInput {
            page_size: 128,
            tp_degree: 2,
            pipeline_layers: None,
            leaves: vec![
                leaf(0, DkvLeafKind::Window, 1 << 20, 1),
                leaf(1, DkvLeafKind::Full, 1 << 21, 10),
            ],
            identity: Some(identity()),
            dcp: None,
        }
    }

    #[test]
    fn it_is_deterministic_and_versioned() {
        assert_eq!(kv_config_hash(&input()), kv_config_hash(&input()));
        assert!(canonical_form(&input()).starts_with("v=5\n"));
        // A v4 canonical form cannot collide with it: same fields, other
        // version — a v4 share is purged on the v5 handshake, never reattached.
        assert_ne!(kv_config_hash(&input()), {
            let c = canonical_form(&input()).replacen("v=5", "v=4", 1);
            let d = Sha256::digest(c.as_bytes());
            u64::from_be_bytes(d[..8].try_into().unwrap())
        });
    }

    #[test]
    fn it_changes_when_any_identity_term_changes() {
        let base = kv_config_hash(&input());
        let mut seen = std::collections::HashSet::from([base]);
        let mut changed = |f: &dyn Fn(&mut KvConfigHashInput)| {
            let mut i = input();
            f(&mut i);
            assert!(
                seen.insert(kv_config_hash(&i)),
                "a change left the hash unmoved"
            );
        };
        // A revised drafter, a re-exported target, a revised vision
        // encoder export, another model: each must rekey the share.
        changed(&|i| i.identity.as_mut().unwrap().drafter = "0badf00d".to_owned());
        changed(&|i| {
            i.identity.as_mut().unwrap().target_checkpoint = "c0ffee".to_owned();
        });
        changed(&|i| {
            i.identity.as_mut().unwrap().vision_checkpoint = "5ca1ab1e".to_owned();
        });
        changed(&|i| {
            i.identity.as_mut().unwrap().model = "google/gemma-4-31B".to_owned();
        });
        // A boot with no identity to fold never aliases an identified
        // engine's share, and two such boots hash alike.
        changed(&|i| i.identity = None);
        let mut none = input();
        none.identity = None;
        assert_eq!(kv_config_hash(&none), kv_config_hash(&none));
        // The markers a boot without a drafter record, weight contract or
        // vision path folds sit where a digest would, so they rekey against
        // the real thing too.
        changed(&|i| {
            i.identity.as_mut().unwrap().drafter = IdentityHashInput::NO_DRAFTER.to_owned();
        });
        changed(&|i| {
            i.identity.as_mut().unwrap().target_checkpoint =
                IdentityHashInput::UNRECORDED_TARGET.to_owned();
        });
        changed(&|i| {
            i.identity.as_mut().unwrap().vision_checkpoint =
                IdentityHashInput::NO_VISION.to_owned();
        });
        changed(&|i| {
            i.identity.as_mut().unwrap().vision_checkpoint =
                IdentityHashInput::UNRECORDED_VISION.to_owned();
        });
    }

    #[test]
    fn it_changes_when_any_leaf_geometry_changes() {
        let base = kv_config_hash(&input());
        let mut seen = std::collections::HashSet::from([base]);
        let mut changed = |f: &dyn Fn(&mut KvConfigHashInput)| {
            let mut i = input();
            f(&mut i);
            assert!(
                seen.insert(kv_config_hash(&i)),
                "a change left the hash unmoved"
            );
        };
        changed(&|i| i.leaves[0].page_bytes += 256);
        changed(&|i| i.leaves[1].ratio += 1);
        changed(&|i| i.leaves[1].row_bytes += 16);
        changed(&|i| i.leaves[1].rows_per_page += 1);
        changed(&|i| i.leaves[0].window_tokens = 2048);
        changed(&|i| i.leaves[1].dtype = "float8_e4m3fn".to_owned());
        changed(&|i| i.leaves[1].replicated_across_tp = true);
        changed(&|i| i.leaves[0].kind = DkvLeafKind::Full);
        changed(&|i| i.leaves.swap(0, 1));
        changed(&|i| {
            i.leaves.push(leaf(2, DkvLeafKind::Recurrent, 1 << 16, 256));
        });
        changed(&|i| i.page_size = 256);
        changed(&|i| i.tp_degree = 4);
        changed(&|i| i.pipeline_layers = Some((0, 8)));
        let split = |size, interleave| Some(DcpHashInput { size, interleave });
        changed(&|i| i.dcp = split(8, 1));
        changed(&|i| i.dcp = split(4, 1));
        changed(&|i| i.dcp = split(2, 1));
        changed(&|i| i.dcp = split(4, 2));
    }

    /// A DCP group of one is no split: it folds nothing, so a layout without
    /// DCP keeps the canonical form (and the warm stores) it had.
    #[test]
    fn no_split_folds_nothing() {
        let plain = input();
        let one = input().with_dcp(Some(DcpHashInput {
            size: 1,
            interleave: 1,
        }));
        assert_eq!(canonical_form(&plain), canonical_form(&one));
        assert!(!canonical_form(&plain).contains("dcp"));
        let four = input().with_dcp(Some(DcpHashInput {
            size: 4,
            interleave: 1,
        }));
        assert!(
            canonical_form(&four).ends_with("\ndcp_size=4\ndcp_interleave=1"),
            "{}",
            canonical_form(&four)
        );
    }

    #[test]
    fn it_ignores_the_pool_size() {
        // M (huge pages) is not an input at all: two engines with different
        // memory but one geometry share a store.
        let a = input();
        let b = input();
        assert_eq!(kv_config_hash(&a), kv_config_hash(&b));
    }
}
