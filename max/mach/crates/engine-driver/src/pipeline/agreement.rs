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
//! Plan agreement between pipeline stages.
//!
//! Stages hold different layers, so each plans the pool on its own bytes and
//! gets its own huge page `H_s`, ratios and `M_s`. A page id means the same
//! thing on every stage only if the **ratios and `M`** agree: the proposal a
//! stage writes to `capacity-{s}.json` is `(leaves, ratios, H_s, M_s)`, and the
//! coordinator writes the agreement to `agreed-plan.json`:
//!
//! - Every stage's leaves are a prefix of the agreed leaf list, so a leaf's id
//!   is its index on every stage that holds it. A leaf only later stages hold
//!   (a `DSpark` draft's, on the last) comes after the shared ones; a stage that
//!   lacks a shared leaf refuses to start, naming it.
//! - Each leaf gets one ratio. A stage keeps its own ratios when they already
//!   agree; otherwise it takes the smallest multiple `k_s * H_s` of its huge
//!   page that gives every one of its leaves the agreed ratio (`H_s` is the
//!   LCM of the stage's leaf pages, so this multiple exists exactly when the
//!   stage's ratios are proportional to the agreed ones). Ratios that are not
//!   proportional refuse to start, naming the leaf.
//! - `M` is the minimum over the stages of the huge pages of `k_s * H_s` their
//!   pools hold.
//!
//! The coordinator needs no device, so it builds its pool engine from the
//! agreed logical plan with `Plan::from_agreed`; each stage builds its arena
//! at its agreed huge page and `M`
//! ([`UnifiedKvCache::from_layout_agreed`](engine_kv::UnifiedKvCache::from_layout_agreed)).

use std::num::NonZeroU32;

use engine_kv::pool::{
    LeafId, LeafKind, Plan,
    geometry::{Agreed, PlanLeaf},
    spec::{Caching, CoupleId, InForwardCheckpoint, LeafClass, LeafRole, ScratchInit},
};
use serde::{Deserialize, Serialize};

/// What a stage's leaf holds besides paged KV: a recurrent model's live
/// state rows (coupled, one page per request plus its checkpoints) or a
/// speculating stage's per-request scratch (a verify ring).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ProposalRows {
    /// A paged leaf: full attention, or a window when `window_tokens` is set.
    #[default]
    Paged,
    /// A recurrent leaf, coupled with the others of `couple`.
    Recurrent { couple: Option<u16> },
    /// A scratch leaf, zeroed at admission when `zeroed`.
    Scratch { zeroed: bool },
}

/// One KV leaf of a stage: the leaf's name in the stage's pool, its window,
/// and how many little pages one huge page holds of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposalLeaf {
    pub name: String,
    /// The sliding window in tokens of a window leaf, `None` for full attention.
    pub window_tokens: Option<u32>,
    pub ratio: u32,
    /// Whether a prefix hit rebuilds the window leaf by replay unless it
    /// lands on a kept window (a `DSpark` draft's leaf).
    pub replayed_window: bool,
    #[serde(default)]
    pub private_pages: bool,
    /// What the leaf holds when it is not paged KV (GLM-5.3-Flash's KDA
    /// state and tail ring; a speculating stage's verify ring).
    #[serde(default)]
    pub rows: ProposalRows,
}

/// What a stage proposes: its leaves with their ratios, its huge page `H_s`
/// in bytes, and the huge pages `M_s` of its pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageProposal {
    pub leaves: Vec<ProposalLeaf>,
    pub huge_bytes: u64,
    pub huge_pages: u32,
}

/// What the coordinator writes back: every leaf any stage holds at its agreed
/// ratio, the agreed `M`, and each stage's huge page in bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgreedPlan {
    pub leaves: Vec<ProposalLeaf>,
    pub huge_pages: u32,
    pub stage_huge_bytes: Vec<u64>,
}

/// What every stage shares besides the leaves: the pool's logical shape, from
/// the artifact (page size, compiled row capacity and maximum context) and
/// the serving flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolShape {
    pub page_size: u32,
    pub max_seq_len: u32,
    /// The compiled row capacity: the seated cap (the PP analogue of
    /// `--max-batch-size`).
    pub max_batch_size: u32,
    pub prefix_caching: bool,
}

impl StageProposal {
    /// The proposal of a stage's own plan.
    ///
    /// # Errors
    /// A leaf a pipeline stage cannot hold: an image-embedding leaf, which
    /// the stage agreement never declares.
    pub fn from_plan(plan: &Plan) -> Result<Self, String> {
        let leaves = plan
            .leaves
            .iter()
            .map(|l| {
                let (window_tokens, rows) = match l.class.kind() {
                    LeafKind::Full => (None, ProposalRows::Paged),
                    LeafKind::Window { tokens } => (Some(tokens), ProposalRows::Paged),
                    LeafKind::Recurrent => (
                        None,
                        ProposalRows::Recurrent {
                            couple: l.class.couple().map(|c| c.0),
                        },
                    ),
                    LeafKind::Scratch => (
                        None,
                        ProposalRows::Scratch {
                            zeroed: l.scratch_init == ScratchInit::Zero,
                        },
                    ),
                    LeafKind::Embedding => {
                        return Err(format!(
                            "pipeline stages hold no image-embedding leaf ({})",
                            l.name
                        ));
                    }
                };
                Ok(ProposalLeaf {
                    name: l.name.to_owned(),
                    window_tokens,
                    ratio: l.ratio,
                    replayed_window: l.class.replayed_window(),
                    private_pages: l.class.private_pages(),
                    rows,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            leaves,
            huge_bytes: plan.layout.as_ref().map_or(0, |layout| layout.huge_bytes),
            huge_pages: plan.huge_pages,
        })
    }
}

impl AgreedPlan {
    /// The coordinator's logical plan under `shape`.
    ///
    /// # Errors
    /// An invalid plan (a zero ratio, or a boot check failing at this `M`).
    pub fn to_plan(&self, shape: &PoolShape) -> Result<Plan, String> {
        let leaves = self
            .leaves
            .iter()
            .enumerate()
            .map(|(i, l)| {
                // The coordinator's pool runs no graph: a row leaf binds to
                // no input there, while the stages bind their own.
                let group_index = u32::try_from(i).map_err(|e| e.to_string())?;
                let caching = if l.private_pages {
                    Caching::Private
                } else if l.replayed_window {
                    Caching::Replayed
                } else {
                    Caching::Shared
                };
                let (class, scratch_init) = match l.rows {
                    // A pipeline stage's leaves never hold a host mirror.
                    ProposalRows::Paged => (
                        match l.window_tokens {
                            Some(tokens) => LeafClass::Window {
                                tokens: NonZeroU32::new(tokens).ok_or_else(|| {
                                    format!("leaf {:?}: window of zero tokens", l.name)
                                })?,
                                group_index,
                                caching,
                            },
                            None => LeafClass::Full {
                                group_index,
                                caching,
                                sparse_offload: false,
                            },
                        },
                        ScratchInit::None,
                    ),
                    ProposalRows::Recurrent { couple } => (
                        LeafClass::Recurrent {
                            rows: None,
                            couple: couple.map(CoupleId),
                            // A pipeline stage stamps no in-forward rung.
                            checkpoint: InForwardCheckpoint::None,
                        },
                        ScratchInit::None,
                    ),
                    ProposalRows::Scratch { zeroed } => (
                        LeafClass::Scratch {
                            rows: None,
                            carries_state: false,
                        },
                        if zeroed {
                            ScratchInit::Zero
                        } else {
                            ScratchInit::None
                        },
                    ),
                };
                Ok(PlanLeaf {
                    id: LeafId(u16::try_from(i).map_err(|e| e.to_string())?),
                    name: engine_kv::artifact::intern_name(&l.name),
                    class,
                    role: LeafRole::Target,
                    scratch_init,
                    ratio: l.ratio,
                    replicated_across_tp: false,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Plan::from_agreed(Agreed {
            page_size: shape.page_size,
            leaves,
            huge_pages: self.huge_pages,
            max_seq_len: shape.max_seq_len,
            max_batch_size: shape.max_batch_size,
            prefix_caching: shape.prefix_caching,
            dp_degree: 1,
            rung_period_pages: 1,
        })
        .map_err(|e| e.to_string())
    }
}

/// The agreement of every stage's proposal (see the module docs) and the
/// coordinator's plan built from it.
///
/// # Errors
/// A stage whose leaves are not a prefix of the others', ratios that are not
/// proportional (naming the leaf), or a plan that fails the boot checks at the
/// agreed `M`.
pub fn agree_stages(
    proposals: &[StageProposal],
    shape: &PoolShape,
) -> Result<(AgreedPlan, Plan), String> {
    let refuse = |e: String| format!("pipeline stages cannot share one KV pool: {e}");
    let mut leaves: Vec<ProposalLeaf> = Vec::new();
    for (stage, proposal) in proposals.iter().enumerate() {
        for (i, leaf) in proposal.leaves.iter().enumerate() {
            match leaves.get(i) {
                Some(agreed)
                    if agreed.name != leaf.name
                        || agreed.window_tokens != leaf.window_tokens
                        || agreed.replayed_window != leaf.replayed_window
                        || agreed.private_pages != leaf.private_pages
                        || agreed.rows != leaf.rows =>
                {
                    return Err(refuse(format!(
                        "stage {stage} holds {} where another holds {}",
                        leaf.name, agreed.name
                    )));
                }
                Some(_) => {}
                None => leaves.push(leaf.clone()),
            }
        }
    }
    // A leaf a stage lacks must be one only later stages add: every stage
    // holds every leaf the first one does.
    let shared = proposals.first().map_or(0, |p| p.leaves.len());
    if let Some((stage, proposal)) = proposals
        .iter()
        .enumerate()
        .find(|(_, p)| p.leaves.len() < shared)
    {
        return Err(refuse(format!(
            "stage {stage} lacks leaf {}",
            leaves[proposal.leaves.len()].name
        )));
    }
    // ratio[l] = k[s] * own ratio of l on s, for every stage s holding l.
    let mut ratios: Vec<Option<u64>> = vec![None; leaves.len()];
    let mut multiples: Vec<u64> = Vec::with_capacity(proposals.len());
    for (stage, proposal) in proposals.iter().enumerate() {
        let own: Vec<u64> = proposal.leaves.iter().map(|l| u64::from(l.ratio)).collect();
        if own.contains(&0) {
            return Err(refuse(format!("stage {stage} proposes a zero ratio")));
        }
        let multiple = match own
            .iter()
            .zip(&ratios)
            .find_map(|(&o, r)| r.map(|r| (r, o)))
        {
            None => 1,
            Some((agreed, own_ratio)) => {
                // agreed / own_ratio in lowest terms; scale what is agreed so
                // far by the denominator, so this stage's multiple is whole.
                let g = gcd(agreed, own_ratio);
                let (num, den) = (agreed / g, own_ratio / g);
                for r in ratios.iter_mut().flatten() {
                    *r *= den;
                }
                for k in &mut multiples {
                    *k *= den;
                }
                num
            }
        };
        for (i, &o) in own.iter().enumerate() {
            let ratio = multiple * o;
            match ratios[i] {
                Some(agreed) if agreed != ratio => {
                    return Err(refuse(format!(
                        "leaf {} has ratios that no huge page multiple reconciles",
                        leaves[i].name
                    )));
                }
                _ => ratios[i] = Some(ratio),
            }
        }
        multiples.push(multiple);
    }
    let g = multiples.iter().copied().fold(0, gcd).max(1);
    let mut stage_huge_bytes = Vec::with_capacity(proposals.len());
    let mut huge_pages = u32::MAX;
    for (proposal, k) in proposals.iter().zip(&multiples) {
        let k = k / g;
        stage_huge_bytes.push(
            proposal
                .huge_bytes
                .checked_mul(k)
                .ok_or_else(|| refuse("huge page size overflow".into()))?,
        );
        // The pool holds M_s huge pages; at k times the size it holds M_s / k.
        let pages = u64::from(proposal.huge_pages) / k;
        huge_pages = huge_pages.min(u32::try_from(pages).unwrap_or(u32::MAX));
    }
    for (leaf, ratio) in leaves.iter_mut().zip(ratios) {
        let ratio = ratio.expect("every leaf belongs to some stage") / g;
        leaf.ratio = u32::try_from(ratio)
            .map_err(|_| refuse(format!("leaf {} ratio {ratio} overflows", leaf.name)))?;
    }
    let agreed = AgreedPlan {
        leaves,
        huge_pages,
        stage_huge_bytes,
    };
    let plan = agreed.to_plan(shape).map_err(refuse)?;
    Ok((agreed, plan))
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Checks the agreement against a stage's own proposal and returns the huge
/// page the stage builds its arena at: its leaves first in the agreed list,
/// each at its own ratio times the stage's multiple, and an `M` its pool holds
/// at that huge page.
///
/// # Errors
/// What differs.
pub fn check_agreed(own: &StageProposal, agreed: &AgreedPlan, stage: usize) -> Result<u64, String> {
    let huge_bytes = agreed
        .stage_huge_bytes
        .get(stage)
        .copied()
        .ok_or("the agreement has no huge page for this stage")?;
    if own.huge_bytes == 0 || huge_bytes % own.huge_bytes != 0 {
        return Err("the agreed huge page is not a multiple of this stage's own".into());
    }
    let multiple = huge_bytes / own.huge_bytes;
    let same = agreed.leaves.len() >= own.leaves.len()
        && own.leaves.iter().zip(&agreed.leaves).all(|(o, a)| {
            o.name == a.name
                && o.window_tokens == a.window_tokens
                && o.replayed_window == a.replayed_window
                && o.private_pages == a.private_pages
                && o.rows == a.rows
                && u64::from(o.ratio) * multiple == u64::from(a.ratio)
        });
    if !same {
        return Err("the agreed KV leaves differ from this stage's own".into());
    }
    let holds = u64::from(own.huge_pages) / multiple;
    if agreed.huge_pages == 0 || u64::from(agreed.huge_pages) > holds {
        return Err(format!(
            "the agreed M = {} exceeds this stage's {holds} huge pages",
            agreed.huge_pages
        ));
    }
    Ok(huge_bytes)
}
