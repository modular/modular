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
//! Geometry planner (design 3.4): `H = lcm(d_l)` exactly, or, with a padding
//! fraction, the smallest-pad huge page that tiles every leaf (MAX's Jenga search).
//!
//! [`plan`] turns a [`KvSpec`] and a pool byte budget into a [`Plan`]: the huge
//! page size `H`, every leaf's ratio `H / stride_l` and the usable huge page
//! count `M`. Every leaf views the arena from byte 0 and pins one huge page for
//! life ([`Plan::pinned_huge`]), whose first little page is its null page
//! ([`Plan::null_id`]). The plan carries a logical part (kinds, ratios, `M`)
//! that is all a pipeline coordinator agrees on, and a byte layout that only a
//! device-side [`plan`] fills in.
//!
//! The padded search is the port of `rust_kv/kv-core`'s `plan_jenga_geometry`
//! (which itself ports MAX's `jenga_block_pool.py`): only a leaf with a
//! `stride_alignment` pads, the search takes the huge page with the fewest
//! padding bytes and then the smaller one -- so the exact geometry wins
//! whenever it fits under the ceiling -- and the budget only rules out pages
//! it cannot hold two of, so pools with different budgets agree on every page
//! stride.

use std::collections::BTreeSet;

use smallvec::SmallVec;
use thiserror::Error;

use super::{
    accounting,
    spec::{
        KvSpec, LeafBinding, LeafClass, LeafId, LeafKind, LeafRole, LeafSpec, LittleId,
        ScratchInit, SpecError, window_pages,
    },
};

/// The boot log warns when one pinned huge page per leaf takes more than this share of the pool (MAX's stranding warning): a coarse
/// `H` coarsens how memory moves between leaves. The only hard limit is the
/// boot check (one maximum-length request fits).
pub const STRANDING_WARN_FRACTION: f64 = 0.05;
/// The padding cap a model whose leaves declare their own `stride_alignment`
/// (V4.1's index and state records) plans at when the operator set none:
/// such a model cannot serve its exact LCM, so its search is the geometry it
/// serves at, not an opt-in (kv-core's `SearchBounds` default).
pub const DECLARED_PADDING_FRACTION: f64 = 0.1;
/// Kernel copies need 16-byte base and stride alignment.
pub const MIN_ALIGN: u64 = 16;
/// Recurrent checkpoint rungs cost at most `ALPHA` times the KV they make
/// reusable (design 5.2).
pub const RUNG_ALPHA: u64 = 1;

/// Bounds of the padded-geometry search (MAX's `SearchBounds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchBounds {
    /// The most of a page a leaf with a `stride_alignment` may spend on pad;
    /// a geometry needing more is not considered. 0 plans the exact LCM.
    pub max_padding_fraction: f64,
    /// The largest huge page the search considers; past it stranding beats any
    /// padding it saves.
    pub max_huge_bytes: u64,
    /// The most little pages of one leaf a candidate huge page holds.
    pub max_tiling_ratio: u64,
    /// Test knob (`MACH_KV_JENGA_FORCE_PAD`): skip the search and stride the
    /// opted-in leaves in this bitmask (bit `i` is leaf `i`) at twice their
    /// data, so their pages interleave with pad. A graph that ignores
    /// `page_stride` is self-consistent at pitch `d` whatever the leaf count,
    /// so only a mover that honors the stride (a tier or dKV round trip) tells
    /// it from a correct one. 0 searches as usual.
    pub force_pad: u64,
}

impl Default for SearchBounds {
    fn default() -> Self {
        Self {
            max_padding_fraction: 0.0,
            max_huge_bytes: 128 << 20,
            max_tiling_ratio: 256,
            force_pad: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GeometryError {
    #[error(transparent)]
    Spec(#[from] SpecError),
    #[error("leaf {leaf:?}: data_bytes {data} is not a whole number of {row}-byte rows")]
    RowMisaligned {
        leaf: &'static str,
        data: u64,
        row: u64,
    },
    #[error(
        "leaf {leaf:?}: data_bytes {data} is not a multiple of align_bytes {align} (or align < 16)"
    )]
    Unaligned {
        leaf: &'static str,
        data: u64,
        align: u64,
    },
    #[error(
        "the exact huge page (the LCM of the leaf pages) would be {huge_bytes} bytes, past what \
         64 bits address; leaf {culprit:?} contributes the largest prime power ({prime_power}), \
         and no padded geometry fits under the search bounds (see --kv-jenga-max-padding-fraction)"
    )]
    HugeTooLarge {
        huge_bytes: u128,
        culprit: &'static str,
        prime_power: u64,
    },
    #[error(
        "forced padding (force_pad {mask:#x}) pads no leaf: the mask hits no opted-in leaf, or the \
         huge page overflows 64 bits"
    )]
    ForcedPadNoop { mask: u64 },
    #[error("pool of {pool_bytes} bytes cannot hold one {huge_bytes}-byte huge page")]
    PoolTooSmall { pool_bytes: u64, huge_bytes: u64 },
    #[error(
        "a {huge_bytes}-byte huge page is not a whole number of leaf {leaf:?}'s {data}-byte pages"
    )]
    HugeNotMultiple {
        huge_bytes: u64,
        leaf: &'static str,
        data: u64,
    },
    #[error(
        "leaf {leaf:?}: the {huge_bytes}-byte huge page holds no multiple of \
         align that fits at least one {row_bytes}-byte embedding row"
    )]
    EmbeddingPageTooSmall {
        leaf: &'static str,
        huge_bytes: u64,
        row_bytes: u64,
    },
    #[error("{}", padded_no_geometry_msg(*exact_bytes))]
    PaddedNoGeometry { exact_bytes: Option<u64> },
    #[error(
        "boot check failed: one maximum-length request needs {needed} huge pages (each leaf pins one), the pool has {huge_pages}; {detail}"
    )]
    MaxRequestDoesNotFit {
        needed: u64,
        huge_pages: u32,
        detail: String,
    },
    #[error("leaf {leaf:?}: block ids M * ratio = {blocks} do not fit u32")]
    BlockIdOverflow { leaf: &'static str, blocks: u64 },
    #[error("leaf {leaf:?}: recurrent row ids {rows} do not fit u32")]
    RowIdOverflow { leaf: &'static str, rows: u64 },
    #[error("agreed plan has a zero ratio for leaf {0:?}")]
    ZeroRatio(String),
    #[error("the agreed M = {agreed} exceeds the {own} huge pages this stage planned")]
    AgreedAboveOwn { agreed: u32, own: u32 },
}

/// The pool's view of one leaf: everything but bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanLeaf {
    pub id: LeafId,
    pub name: &'static str,
    pub class: LeafClass,
    pub role: LeafRole,
    pub scratch_init: ScratchInit,
    /// Little pages per huge page: `H / stride_l`, the leaf's padded stride
    /// when the planner padded it.
    pub ratio: u32,
    pub replicated_across_tp: bool,
}

impl PlanLeaf {
    /// A row a disaggregated handoff sends: every recurrent row, and a
    /// scratch leaf's when it carries state.
    #[must_use]
    pub fn handoff_row(&self) -> bool {
        self.class.carries_state()
    }
}

/// One leaf's bytes. `stride == data_bytes` for a packed leaf
/// (`page_stride = -1`); a padded leaf's pages sit `stride` bytes apart and
/// `H = ratio * stride`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafBytes {
    pub stride: u64,
    /// Bytes of one page that hold data (`<= stride`).
    pub data_bytes: u64,
    pub row_bytes: u64,
    pub align_bytes: u64,
}

/// The device byte layout, only known where `data_bytes` is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub huge_bytes: u64,
    pub leaves: Vec<LeafBytes>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub page_size: u32,
    pub leaves: Vec<PlanLeaf>,
    /// Huge pages `M`, one pinned per leaf among them.
    pub huge_pages: u32,
    pub max_seq_len: u32,
    pub max_batch_size: u32,
    pub prefix_caching: bool,
    pub dp_degree: u32,
    /// Ladder rung period `R` in pages, derived from bytes (design 5.2).
    pub rung_period_pages: u32,
    /// The lookup-table width a graph's layouts pin, which every step's
    /// table takes exactly. `None` derives it from the context bound.
    pub lut_width: Option<u32>,
    /// `None` on a plan built with [`Plan::from_agreed`].
    pub layout: Option<Layout>,
}

/// What a pipeline coordinator holds after plan agreement: logical content
/// only, since it has no `data_bytes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Agreed {
    pub page_size: u32,
    pub leaves: Vec<PlanLeaf>,
    pub huge_pages: u32,
    pub max_seq_len: u32,
    pub max_batch_size: u32,
    pub prefix_caching: bool,
    pub dp_degree: u32,
    pub rung_period_pages: u32,
}

impl Plan {
    /// Build a plan from agreed ratios and `M`, running the boot checks that
    /// need no bytes (A and B).
    pub fn from_agreed(a: Agreed) -> Result<Plan, GeometryError> {
        if let Some(l) = a.leaves.iter().find(|l| l.ratio == 0) {
            return Err(GeometryError::ZeroRatio(l.name.to_owned()));
        }
        let plan = Plan {
            page_size: a.page_size,
            leaves: a.leaves,
            huge_pages: a.huge_pages,
            max_seq_len: a.max_seq_len,
            max_batch_size: a.max_batch_size,
            prefix_caching: a.prefix_caching,
            dp_degree: a.dp_degree,
            rung_period_pages: a.rung_period_pages,
            lut_width: None,
            layout: None,
        };
        boot_checks(&plan, "agreed plan")?;
        Ok(plan)
    }

    /// The plan with its byte layout dropped, for comparing against
    /// [`Plan::from_agreed`].
    #[must_use]
    pub fn logical(&self) -> Plan {
        Plan {
            layout: None,
            ..self.clone()
        }
    }

    #[must_use]
    pub fn leaf(&self, id: LeafId) -> &PlanLeaf {
        &self.leaves[id.index()]
    }

    /// Block ids of `leaf` run `0..block_count`, `M * ratio` in all.
    #[must_use]
    pub fn block_count(&self, id: LeafId) -> u64 {
        u64::from(self.huge_pages) * u64::from(self.leaf(id).ratio)
    }

    /// The huge page `leaf` pins for life, from the low end of the arena: the
    /// sparse-offload leaf takes huge page 0 (`HiSparse` kernels read page 0
    /// as empty), every other leaf the next ones in leaf order.
    #[must_use]
    pub fn pinned_huge(&self, id: LeafId) -> u32 {
        let i = id.index();
        let before = match self.leaves.iter().position(|l| l.class.sparse_offload()) {
            Some(s) if s == i => 0,
            Some(s) => i + usize::from(i < s),
            None => i,
        };
        u32::try_from(before).expect("leaf count fits u32")
    }

    /// The null page of `leaf`: the first little page of its pinned huge
    /// page, what every padding entry of the leaf's tables points at.
    #[must_use]
    pub fn null_id(&self, id: LeafId) -> LittleId {
        LittleId(self.pinned_huge(id) * self.leaf(id).ratio)
    }

    /// Arena bytes: `M * H`.
    #[must_use]
    pub fn pool_bytes(&self) -> Option<u64> {
        let l = self.layout.as_ref()?;
        Some(u64::from(self.huge_pages) * l.huge_bytes)
    }

    /// Arena offset of a block of `leaf`. Every leaf views the arena from
    /// byte 0, so the offset is `block * d_l`.
    #[must_use]
    pub fn block_offset(&self, id: LeafId, block: u32) -> Option<u64> {
        let l = self.layout.as_ref()?;
        Some(u64::from(block) * l.leaves[id.index()].stride)
    }

    /// `name=data` per leaf, `name=data->stride (+x.x%)` for a padded one: the
    /// boot plan line's per-leaf bytes.
    #[must_use]
    pub fn stride_summary(&self) -> Vec<String> {
        let Some(layout) = &self.layout else {
            return Vec::new();
        };
        self.leaves
            .iter()
            .zip(&layout.leaves)
            .map(|(l, b)| stride_label(l.name, b.data_bytes, b.stride))
            .collect()
    }

    /// Huge pages by index and leaf ids in spec order.
    pub fn leaf_ids(&self) -> impl Iterator<Item = LeafId> + use<> {
        let n = u16::try_from(self.leaves.len()).unwrap_or(u16::MAX);
        (0..n).map(LeafId)
    }
}

fn gcd(a: u128, b: u128) -> u128 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub(crate) fn lcm(a: u128, b: u128) -> u128 {
    a / gcd(a, b) * b
}

/// Prime factorization by trial division (leaf pages are at most a few GiB).
fn factorize(mut n: u64) -> SmallVec<[(u64, u32); 8]> {
    let mut out = SmallVec::new();
    let mut p = 2u64;
    while p * p <= n {
        if n.is_multiple_of(p) {
            let mut e = 0;
            while n.is_multiple_of(p) {
                n /= p;
                e += 1;
            }
            out.push((p, e));
        }
        p += if p == 2 { 1 } else { 2 };
    }
    if n > 1 {
        out.push((n, 1));
    }
    out
}

/// The [`GeometryError::PaddedNoGeometry`] message.
fn padded_no_geometry_msg(exact_bytes: Option<u64>) -> String {
    let exact = match exact_bytes {
        Some(bytes) => format!("{bytes} bytes"),
        None => "more than 2^64 bytes".to_string(),
    };
    format!(
        "no huge page tiles every leaf page within the padding cap, and exact \
         tiling ({exact}) does not fit the pool; the model needs leaves that \
         declare a stride_alignment small enough to pad, or a larger device pool"
    )
}

/// The leaf that pushed the LCM up the most: largest prime power it owns
/// alone at the maximum exponent. An embedding leaf never pushes the huge
/// page up, so it is never the culprit.
#[must_use]
pub fn lcm_culprit(spec: &KvSpec) -> (&'static str, u64) {
    let mut best: (&'static str, u64) = ("", 0);
    let sized: SmallVec<[&LeafSpec; 8]> = spec
        .leaves
        .iter()
        .filter(|l| l.class.kind() != LeafKind::Embedding)
        .collect();
    for leaf in &sized {
        for (p, e) in factorize(leaf.data_bytes) {
            let max_e = sized
                .iter()
                .map(|o| {
                    factorize(o.data_bytes)
                        .iter()
                        .find(|(q, _)| *q == p)
                        .map_or(0, |(_, f)| *f)
                })
                .max()
                .unwrap_or(0);
            if e == max_e {
                let pp = p.saturating_pow(e);
                if pp > best.1 {
                    best = (leaf.name, pp);
                }
            }
        }
    }
    best
}

/// Derived ladder rung period `R = max(1, ceil(rec_bytes / (alpha * full_bytes)))`
/// over the target leaves (design 5.2).
#[must_use]
pub fn rung_period(rec_bytes: u64, full_bytes: u64) -> u32 {
    if rec_bytes == 0 || full_bytes == 0 {
        return 1;
    }
    let r = rec_bytes.div_ceil(RUNG_ALPHA * full_bytes).max(1);
    u32::try_from(r).unwrap_or(u32::MAX)
}

/// The window anchor stride `S`, in windows of the widest window leaf, while
/// saves to a tier can be staged: `S = 8 * max W`, main's
/// `--dkv-offload-stride-windows` default. Window pages dominate a hybrid
/// model's store bytes (one Gemma-4-31B window page is ten full pages), and at
/// the interim `S = 2W` half of every window chain was written, which filled
/// the store at about a third of the tokens main holds and turned a serial
/// re-ask into an LRU scan that hit nothing.
pub const WINDOW_ANCHOR_STRIDE_WINDOWS: u32 = 8;

/// The window anchor stride, in pages, of a pool that can save to a tier (dKV
/// or the host/disk tier): `8 * max W` over the cacheable window leaves, 0
/// with none. One stride serves every window leaf, so their anchors meet at
/// one joint hit depth. See `kv-cache.md`, sliding window.
#[must_use]
pub fn tier_window_anchor_stride(plan: &Plan) -> u32 {
    let max_w = plan
        .leaves
        .iter()
        .filter(|l| l.class.cacheable())
        .filter_map(|l| match l.class.kind() {
            LeafKind::Window { tokens } => Some(window_pages(tokens, plan.page_size)),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    WINDOW_ANCHOR_STRIDE_WINDOWS.saturating_mul(max_w)
}

/// Without a tier, the anchor windows of one stride cost at most
/// `1 / WINDOW_ANCHOR_LOCAL_SHARE` of the full-attention KV of that stride.
/// Tuned, not derived: the rung rule (`RUNG_ALPHA = 1`) gives about the `8W`
/// spacing, at which MiMo-V2.6-Flash's anchors outweigh its whole
/// full-attention history. Chosen on an LRU replay of agentic coding traces
/// at concurrency 48 with MiMo-V2.6-Flash's page bytes, scored by hit tokens
/// over prompt tokens: shares 4, 8 and 16 land within 2 points of each
/// other, 8 is best or tied at the 40k-60k full pages a c48 pool holds, and
/// shares 2 and 32 lose up to 4.5 and 3.3 points.
pub const WINDOW_ANCHOR_LOCAL_SHARE: u128 = 8;

/// The widest stride a tier-less pool uses, in tokens: a request diverging
/// from cached history at an arbitrary depth loses at most this much of its
/// hit once the `Demoted` windows there are gone. It binds for every Gemma 4
/// model, whose anchors therefore cost more than the share.
pub const WINDOW_ANCHOR_LOCAL_MAX_TOKENS: u32 = 16_384;

/// The window anchor stride, in pages, of a pool that cannot save to a tier,
/// derived from bytes like [`rung_period`]. There an anchor window buys only a local hit at an arbitrary depth, and it
/// is paid for in the arena that holds the history it indexes, so its spacing
/// is priced against the full leaves' bytes (see
/// [`WINDOW_ANCHOR_LOCAL_SHARE`]), capped at
/// [`WINDOW_ANCHOR_LOCAL_MAX_TOKENS`] and never denser than the tier's stride
/// ([`tier_window_anchor_stride`]). One stride serves every window leaf, so
/// leaves with different windows anchor at the same depths and can serve one
/// joint hit.
#[must_use]
pub fn local_window_anchor_stride(plan: &Plan) -> u32 {
    let page = plan.page_size;
    let cached = || plan.leaves.iter().filter(|l| l.class.cacheable());
    let windows: SmallVec<[(u32, u32); 4]> = cached()
        .filter_map(|l| match l.class.kind() {
            LeafKind::Window { tokens } => Some((window_pages(tokens, page), l.ratio)),
            _ => None,
        })
        .collect();
    let floor = tier_window_anchor_stride(plan);
    // `d_l = H / ratio_l`, and every ratio divides `H`, so bytes compare in
    // units of `H / lcm(ratios)`.
    let unit = plan
        .leaves
        .iter()
        .fold(1u128, |acc, l| lcm(acc, u128::from(l.ratio)));
    let full: u128 = cached()
        .filter(|l| l.class.kind() == LeafKind::Full)
        .map(|l| unit / u128::from(l.ratio))
        .sum();
    if full == 0 || floor == 0 {
        return floor;
    }
    let window: u128 = windows
        .iter()
        .map(|(w, r)| u128::from(*w) * (unit / u128::from(*r)))
        .sum();
    let priced = (WINDOW_ANCHOR_LOCAL_SHARE * window).div_ceil(full);
    let cap = u128::from(WINDOW_ANCHOR_LOCAL_MAX_TOKENS.div_ceil(page));
    u32::try_from(priced.min(cap))
        .expect("the cap fits u32")
        .max(floor)
}

/// An embedding leaf's stride in a huge page of `huge` bytes: the largest
/// divisor of the huge page that is `align_bytes`-aligned and holds whole
/// rows without passing the leaf's page cap (`data_bytes`, the row cap times
/// a row). Searched by ratio from the cap's own upward, since a smaller ratio
/// is a larger stride; `None` when even one row does not fit aligned.
fn embedding_stride(huge: u64, leaf: &LeafSpec) -> Option<u64> {
    let mut ratio = huge.div_ceil(leaf.data_bytes);
    while huge / ratio >= leaf.row_bytes {
        if huge.is_multiple_of(ratio) {
            let stride = huge / ratio;
            if stride.is_multiple_of(leaf.align_bytes) {
                return Some(stride);
            }
        }
        ratio += 1;
    }
    None
}

fn smallest_tiling_stride(huge: u64, data: u64, alignment: Option<u64>) -> Option<u64> {
    if huge.is_multiple_of(data) {
        return Some(data);
    }
    let alignment = alignment?;
    (1..=huge / data).rev().find_map(|ratio| {
        let stride = huge / ratio;
        (huge.is_multiple_of(ratio) && stride.is_multiple_of(alignment)).then_some(stride)
    })
}

/// `name=data` for a packed leaf, `name=data->stride (+x.x%)` for a padded one:
/// a leaf's bytes in the boot plan line and the planner's debug line.
#[allow(clippy::cast_precision_loss)] // a percentage of a page, far below 2^52 bytes
fn stride_label(name: &str, data: u64, stride: u64) -> String {
    if stride == data {
        return format!("{name}={data}");
    }
    let pad = (stride - data) as f64 / data as f64 * 100.0;
    format!("{name}={data}->{stride} (+{pad:.1}%)")
}

/// Each leaf's stride in a huge page of `huge` bytes, or `None` when some leaf
/// cannot tile it within `max_fraction` padding.
#[allow(clippy::cast_precision_loss, clippy::neg_cmp_op_on_partial_ord)] // page bytes are far below 2^52
fn fit_huge(spec: &KvSpec, huge: u64, max_fraction: f64) -> Option<Vec<u64>> {
    spec.leaves
        .iter()
        .map(|l| {
            let s = smallest_tiling_stride(huge, l.data_bytes, l.stride_alignment)?;
            // Not `<=`: a NaN bound rejects nothing, as in MAX.
            (!(s as f64 / l.data_bytes as f64 - 1.0 > max_fraction)).then_some(s)
        })
        .collect()
}

/// MAX's search: over the candidate huge pages (for each leaf and small ratio,
/// the grid point at or above `ratio * page`, plus the exact LCM), the one with
/// the fewest pad bytes, then the smaller. Budget only enters as the floor of
/// two huge pages, so pools of different sizes
/// agree on every stride.
fn search_padded(
    spec: &KvSpec,
    pool_bytes: u64,
    exact: Option<u64>,
    bounds: &SearchBounds,
) -> Option<(u64, Vec<u64>)> {
    let grid = spec.leaves.iter().try_fold(1u128, |g, l| {
        let g = lcm(g, u128::from(l.stride_alignment.unwrap_or(l.data_bytes)));
        (g <= u128::from(u64::MAX)).then_some(g)
    })?;
    let floor = spec.leaves.iter().map(|l| l.data_bytes).max()?;
    let mut candidates: BTreeSet<u64> = exact
        .filter(|e| *e <= bounds.max_huge_bytes)
        .into_iter()
        .collect();
    for l in &spec.leaves {
        for r in 1..=bounds.max_tiling_ratio {
            let h = (u128::from(r) * u128::from(l.data_bytes)).div_ceil(grid) * grid;
            if let Ok(h) = u64::try_from(h)
                && (floor..=bounds.max_huge_bytes).contains(&h)
            {
                candidates.insert(h);
            }
        }
    }
    let data_total: u64 = spec.leaves.iter().map(|l| l.data_bytes).sum();
    candidates
        .into_iter()
        .filter(|h| pool_bytes / h >= 2)
        .filter_map(|h| {
            let strides = fit_huge(spec, h, bounds.max_padding_fraction)?;
            Some((strides.iter().sum::<u64>() - data_total, h, strides))
        })
        .min_by_key(|(pad, h, _)| (*pad, *h))
        .map(|(_, h, strides)| (h, strides))
}

/// The leaf bitmask of a `MACH_KV_JENGA_FORCE_PAD` value ([`SearchBounds::force_pad`]):
/// decimal or `0x` hex (`0x5555` pads every other leaf); empty and `0` are off.
#[must_use]
pub fn parse_force_pad(value: &str) -> Option<u64> {
    let v = value.trim();
    match v.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None if v.is_empty() => Some(0),
        None => v.parse().ok(),
    }
}

/// [`SearchBounds::force_pad`]: each opted-in leaf in `mask` strides at `2d`,
/// the rest stay packed, and `H` is the LCM of the strides.
fn forced_pad(spec: &KvSpec, mask: u64) -> Option<(u64, Vec<u64>)> {
    let strides: Vec<u64> = spec
        .leaves
        .iter()
        .enumerate()
        .map(|(i, l)| match l.stride_alignment {
            Some(a) if mask >> i & 1 == 1 => (2 * l.data_bytes).next_multiple_of(a),
            _ => l.data_bytes,
        })
        .collect();
    let huge = strides.iter().try_fold(1u128, |h, s| {
        let h = lcm(h, u128::from(*s));
        (h <= u128::from(u64::MAX)).then_some(h)
    })?;
    Some((u64::try_from(huge).ok()?, strides))
}

/// Plan the geometry for `spec` in a pool of `pool_bytes` (`(1 + M) * H`,
/// design 3.12). No leaf is padded: `H` is the exact LCM.
///
/// # Errors
/// A leaf or pool the planning constraints refuse.
pub fn plan(spec: &KvSpec, pool_bytes: u64) -> Result<Plan, GeometryError> {
    plan_with_huge(spec, pool_bytes, None)
}

/// [`plan`] with the huge page `H` set to `huge_bytes` rather than the leaves'
/// LCM, which must divide it. A pipeline stage takes the multiple of its own
/// LCM that gives every leaf the ratio all stages agreed on, when a leaf only
/// some stages hold (a `DSpark` draft's, on the last) would otherwise give them
/// different ratios.
///
/// # Errors
/// As [`plan`], or a `huge_bytes` some leaf page does not divide.
pub fn plan_with_huge(
    spec: &KvSpec,
    pool_bytes: u64,
    huge_bytes: Option<u64>,
) -> Result<Plan, GeometryError> {
    plan_with_bounds(spec, pool_bytes, huge_bytes, &SearchBounds::default())
}

/// [`plan_with_huge`] under `bounds`: with a positive padding fraction, a leaf
/// declaring a `stride_alignment` may be padded to tile a smaller `H`. A stage
/// given `huge_bytes` re-runs the same deterministic search, so given the same
/// budget it gets the same strides (`stride = H / agreed ratio`, since the
/// agreed ratio is its own times the agreement's multiple).
///
/// # Errors
/// As [`plan_with_huge`].
pub fn plan_with_bounds(
    spec: &KvSpec,
    pool_bytes: u64,
    huge_bytes: Option<u64>,
    bounds: &SearchBounds,
) -> Result<Plan, GeometryError> {
    let (plan, detail) = plan_unchecked(spec, pool_bytes, huge_bytes, bounds)?;
    boot_checks(&plan, &detail)?;
    Ok(plan)
}

/// [`plan_with_bounds`] with `max_seq_len` cut to what one request can hold
/// in the pool ([`Plan::fit_max_seq_len`]) where the boot check would refuse
/// it.
///
/// # Errors
/// As [`plan_with_bounds`], when the pool holds not even one page per leaf.
pub fn plan_fitting_max_seq_len(
    spec: &KvSpec,
    pool_bytes: u64,
    huge_bytes: Option<u64>,
    bounds: &SearchBounds,
) -> Result<Plan, GeometryError> {
    let (plan, detail) = plan_unchecked(spec, pool_bytes, huge_bytes, bounds)?;
    let plan = plan.fit_max_seq_len();
    boot_checks(&plan, &detail)?;
    Ok(plan)
}

/// The plan [`plan_with_bounds`] boot-checks, and the geometry line its
/// refusal names.
#[allow(clippy::too_many_lines)] // one linear pass over the constraints of design 3.4
fn plan_unchecked(
    spec: &KvSpec,
    pool_bytes: u64,
    huge_bytes: Option<u64>,
    bounds: &SearchBounds,
) -> Result<(Plan, String), GeometryError> {
    spec.validate()?;
    for leaf in &spec.leaves {
        if leaf.data_bytes % leaf.row_bytes != 0 {
            return Err(GeometryError::RowMisaligned {
                leaf: leaf.name,
                data: leaf.data_bytes,
                row: leaf.row_bytes,
            });
        }
        if leaf.align_bytes < MIN_ALIGN || leaf.data_bytes % leaf.align_bytes != 0 {
            return Err(GeometryError::Unaligned {
                leaf: leaf.name,
                data: leaf.data_bytes,
                align: leaf.align_bytes,
            });
        }
    }
    if spec.leaves.is_empty() {
        // KV-less model: every claim succeeds and holds nothing.
        let plan = Plan {
            page_size: spec.page_size,
            leaves: Vec::new(),
            huge_pages: 0,
            max_seq_len: spec.max_seq_len,
            max_batch_size: spec.max_batch_size,
            prefix_caching: spec.prefix_caching,
            dp_degree: spec.dp_degree,
            rung_period_pages: 1,
            lut_width: None,
            layout: Some(Layout {
                huge_bytes: 0,
                leaves: Vec::new(),
            }),
        };
        return Ok((plan, String::new()));
    }

    // An embedding leaf takes its page from the huge page the other leaves
    // set, so it never pushes that page up: plan the rest, then size it down.
    let sized = KvSpec {
        leaves: spec
            .leaves
            .iter()
            .filter(|l| l.class.kind() != LeafKind::Embedding)
            .cloned()
            .collect(),
        ..spec.clone()
    };

    let exact: u128 = sized
        .leaves
        .iter()
        .fold(1, |h, l| lcm(h, u128::from(l.data_bytes)));
    let exact = u64::try_from(exact).ok();
    // A leaf the model itself declared pad-able (V4.1's index and state
    // records) carries a `stride_alignment` that is not a whole number of
    // its rows: its kernels address `(block, row-in-block)` through the
    // runtime `page_stride` input, so its pad need not stay row-aligned. A
    // derived alignment (the leaf's rows, its scales sidecar's, 16) always
    // is. A declared model cannot serve its exact LCM (V4.1's raw record
    // pitches put it past any pool), so its search is the geometry it
    // serves at, not an opt-in: it runs at [`DECLARED_PADDING_FRACTION`]
    // when the operator set no cap, and every other model keeps the ask.
    let declared = sized
        .leaves
        .iter()
        .any(|l| l.stride_alignment.is_some_and(|a| a % l.row_bytes != 0));
    let bounds = if declared && bounds.max_padding_fraction <= 0.0 {
        SearchBounds {
            max_padding_fraction: DECLARED_PADDING_FRACTION,
            ..*bounds
        }
    } else {
        *bounds
    };
    let searched = if bounds.force_pad != 0 {
        let forced = forced_pad(&sized, bounds.force_pad)
            .filter(|(_, s)| sized.leaves.iter().zip(s).any(|(l, s)| *s != l.data_bytes));
        let noop = GeometryError::ForcedPadNoop {
            mask: bounds.force_pad,
        };
        Some(forced.ok_or(noop)?)
    } else {
        (bounds.max_padding_fraction > 0.0
            && sized.leaves.iter().any(|l| l.stride_alignment.is_some()))
        .then(|| search_padded(&sized, pool_bytes, exact, &bounds))
        .flatten()
    };
    let (own_huge, sized_strides) = match (searched, exact) {
        (Some(found), _) => found,
        (None, Some(e)) => (e, sized.leaves.iter().map(|l| l.data_bytes).collect()),
        (None, None) => {
            let (culprit, prime_power) = lcm_culprit(&sized);
            return Err(GeometryError::HugeTooLarge {
                huge_bytes: sized
                    .leaves
                    .iter()
                    .fold(1u128, |h, l| lcm(h, u128::from(l.data_bytes))),
                culprit,
                prime_power,
            });
        }
    };
    let huge = match huge_bytes {
        None => own_huge,
        Some(requested) => {
            if let Some((l, s)) = sized
                .leaves
                .iter()
                .zip(&sized_strides)
                .find(|(_, s)| requested % **s != 0)
            {
                return Err(GeometryError::HugeNotMultiple {
                    huge_bytes: requested,
                    leaf: l.name,
                    data: *s,
                });
            }
            requested
        }
    };

    if pool_bytes < huge {
        return Err(GeometryError::PoolTooSmall {
            pool_bytes,
            huge_bytes: huge,
        });
    }
    let m = pool_bytes / huge;

    // Back into spec order: an embedding leaf's stride is the largest
    // divisor of the huge page that stays aligned and inside its row cap.
    let mut sized_strides = sized_strides.into_iter();
    let mut strides: Vec<u64> = Vec::with_capacity(spec.leaves.len());
    for l in &spec.leaves {
        if l.class.kind() == LeafKind::Embedding {
            let s = embedding_stride(huge, l).ok_or(GeometryError::EmbeddingPageTooSmall {
                leaf: l.name,
                huge_bytes: huge,
                row_bytes: l.row_bytes,
            })?;
            strides.push(s);
        } else {
            strides.push(
                sized_strides
                    .next()
                    .expect("a stride for every non-embedding leaf"),
            );
        }
    }

    let mut leaves = Vec::with_capacity(spec.leaves.len());
    let mut bytes = Vec::with_capacity(spec.leaves.len());
    for (i, (l, &stride)) in spec.leaves.iter().zip(&strides).enumerate() {
        let ratio = huge / stride;
        let blocks = m * ratio;
        if blocks >= 1 << 32 {
            return Err(GeometryError::BlockIdOverflow {
                leaf: l.name,
                blocks,
            });
        }
        if let LeafBinding::RecurrentRows { layers, .. } = l.class.binding() {
            let rows = blocks * u64::from(layers);
            if rows > u64::from(u32::MAX) {
                return Err(GeometryError::RowIdOverflow { leaf: l.name, rows });
            }
        }
        leaves.push(PlanLeaf {
            id: LeafId(u16::try_from(i).expect("validated leaf count")),
            name: l.name,
            class: l.class,
            role: l.role,
            scratch_init: l.scratch_init,
            ratio: u32::try_from(ratio).expect("ratio <= 2^30"),
            replicated_across_tp: l.replicated_across_tp,
        });
        bytes.push(LeafBytes {
            stride,
            // An embedding page holds whole rows of the stride it got, not
            // the cap the spec asked for.
            data_bytes: if l.class.kind() == LeafKind::Embedding {
                (stride / l.row_bytes) * l.row_bytes
            } else {
                l.data_bytes
            },
            row_bytes: l.row_bytes,
            align_bytes: l.align_bytes,
        });
    }

    let target = |l: &&LeafSpec| l.role == LeafRole::Target;
    let rec_bytes: u64 = spec
        .leaves
        .iter()
        .filter(target)
        .filter(|l| l.class.kind() == LeafKind::Recurrent)
        .map(|l| l.data_bytes)
        .sum();
    let full_bytes: u64 = spec
        .leaves
        .iter()
        .filter(target)
        .filter(|l| l.class.kind() == LeafKind::Full)
        .map(|l| l.data_bytes)
        .sum();

    let detail = format!(
        "H={huge} M={m} B={pool_bytes} leaves=[{}]",
        bytes
            .iter()
            .zip(&spec.leaves)
            .map(|(b, l)| stride_label(l.name, b.data_bytes, b.stride))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let plan = Plan {
        page_size: spec.page_size,
        leaves,
        huge_pages: u32::try_from(m).unwrap_or(u32::MAX),
        max_seq_len: spec.max_seq_len,
        max_batch_size: spec.max_batch_size,
        prefix_caching: spec.prefix_caching,
        dp_degree: spec.dp_degree,
        rung_period_pages: rung_period(rec_bytes, full_bytes),
        lut_width: None,
        layout: Some(Layout {
            huge_bytes: huge,
            leaves: bytes,
        }),
    };
    Ok((plan, detail))
}

/// Whether one pinned huge page per leaf strands more than
/// [`STRANDING_WARN_FRACTION`] of the budget `budget_bytes` (MAX's boot
/// warning: `n_leaves * H > 5% * B`).
#[must_use]
#[allow(clippy::cast_precision_loss)] // byte counts are far below 2^52
pub fn stranding_exceeds(n_leaves: usize, huge_bytes: u64, budget_bytes: u64) -> bool {
    n_leaves as f64 * huge_bytes as f64 > STRANDING_WARN_FRACTION * budget_bytes as f64
}

/// The boot check: one maximum-length request fits an empty pool, so every
/// leaf has its pinned huge page and the pool at least one per leaf.
pub(crate) fn boot_checks(plan: &Plan, detail: &str) -> Result<(), GeometryError> {
    if plan.leaves.is_empty() {
        return Ok(());
    }
    let tail = "the model needs a larger device pool or --kv-jenga-max-padding-fraction";
    let need_b = accounting::huge_pages_needed(plan, &accounting::max_request_demand(plan));
    if need_b > u64::from(plan.huge_pages) {
        return Err(GeometryError::MaxRequestDoesNotFit {
            needed: need_b,
            huge_pages: plan.huge_pages,
            detail: format!("{detail}; {tail}"),
        });
    }
    Ok(())
}

impl Plan {
    /// The width every step's lookup table takes: the one a graph pins, else
    /// a maximum-length request's pages, padded.
    #[must_use]
    pub fn effective_lut_width(&self) -> u32 {
        self.lut_width.unwrap_or_else(|| {
            let pages = self.max_seq_len.div_ceil(self.page_size);
            pages.div_ceil(8) * 8 + 16
        })
    }

    /// The plan with `max_seq_len` cut, when one maximum-length request does
    /// not fit its `M`, to the longest whole-page length whose boot floor
    /// fits. The lookup-table width stays the uncut length's, so tables and
    /// the graphs captured against them keep their shape. Unchanged when the
    /// request fits, or when not even one page does: the boot check then
    /// passes or refuses it.
    #[must_use]
    pub fn fit_max_seq_len(&self) -> Plan {
        let mut probe = self.clone();
        let mut fits = |len: u32| {
            probe.max_seq_len = len;
            let floor =
                accounting::huge_pages_needed(&probe, &accounting::max_request_demand(&probe));
            floor <= u64::from(self.huge_pages)
        };
        if self.leaves.is_empty() || fits(self.max_seq_len) {
            return self.clone();
        }
        // The floor never falls as the length grows: search the whole pages
        // below the uncut length.
        let (mut lo, mut hi) = (0, self.max_seq_len.div_ceil(self.page_size) - 1);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if fits(mid * self.page_size) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if lo == 0 {
            return self.clone();
        }
        Plan {
            max_seq_len: lo * self.page_size,
            lut_width: Some(self.effective_lut_width()),
            ..self.clone()
        }
    }

    /// Truncate to `M` huge pages (a stage builds its device layout from its
    /// own plan truncated to the agreed `M`).
    #[must_use]
    pub fn truncated(&self, huge_pages: u32) -> Plan {
        Plan {
            huge_pages: huge_pages.min(self.huge_pages),
            ..self.clone()
        }
    }

    /// The plan at exactly the agreed `M` (design 3.15): a stage keeps its own
    /// bytes and `H` but allocates only `M` huge pages, and the boot checks
    /// run again at that `M`, which can be below this stage's own.
    ///
    /// # Errors
    /// `M` above what this plan holds, or a boot check that fails at `M`.
    pub fn with_agreed_huge_pages(&self, huge_pages: u32) -> Result<Plan, GeometryError> {
        if huge_pages > self.huge_pages {
            return Err(GeometryError::AgreedAboveOwn {
                agreed: huge_pages,
                own: self.huge_pages,
            });
        }
        let plan = self.truncated(huge_pages);
        boot_checks(&plan, "agreed plan")?;
        Ok(plan)
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
mod tests {
    use super::{
        super::{
            spec::{Caching, CoupleId},
            testing::class_of,
        },
        *,
    };

    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;

    fn leaf(name: &'static str, kind: LeafKind, d: u64, r: u64) -> LeafSpec {
        LeafSpec {
            name,
            class: class_of(kind, 0, 4),
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            data_bytes: d,
            row_bytes: r,
            align_bytes: 16,
            stride_alignment: None,
            replicated_across_tp: false,
        }
    }

    /// Couples `leaves`, which must be recurrent, as `CoupleId(0)`.
    fn couple(leaves: &mut [LeafSpec]) {
        for l in leaves {
            let LeafClass::Recurrent { couple, .. } = &mut l.class else {
                panic!("{} is not recurrent", l.name);
            };
            *couple = Some(CoupleId(0));
        }
    }

    fn spec(leaves: Vec<LeafSpec>) -> KvSpec {
        KvSpec {
            page_size: 16,
            leaves: leaves.into_iter().collect(),
            max_seq_len: 64,
            max_batch_size: 8,
            prefix_caching: true,
            dp_degree: 1,
        }
    }

    /// An embedding leaf of `row`-byte rows capped at `rows` per page: its
    /// `data_bytes` is the cap, the largest page it may get.
    fn embedding(name: &'static str, row: u64, rows: u64) -> LeafSpec {
        leaf(name, LeafKind::Embedding, row * rows, row)
    }

    /// A pool with `m` huge pages for `spec`'s leaves.
    fn pool_for(spec: &KvSpec, m: u64) -> u64 {
        let h = plan(spec, 1 << 34).unwrap().layout.unwrap();
        m * h.huge_bytes
    }

    fn ratios(p: &Plan) -> Vec<u32> {
        p.leaves.iter().map(|l| l.ratio).collect()
    }

    /// Golden `H` and ratios of the design's worked examples (3.4, 6).
    #[test]
    fn golden_huge_pages_and_ratios() {
        struct Case(&'static str, Vec<(LeafKind, u64, u64)>, u64, Vec<u32>);
        let full = LeafKind::Full;
        let rec = LeafKind::Recurrent;
        let win = LeafKind::Window { tokens: 1024 };
        let cases = [
            Case("llama", vec![(full, 16 * MIB, 4096)], 16 * MIB, vec![1]),
            Case(
                "gemma31b",
                vec![(win, 100 * MIB, 4096), (full, 10 * MIB, 4096)],
                100 * MIB,
                vec![1, 10],
            ),
            Case(
                "gemma12b",
                vec![(win, 40 * MIB, 4096), (full, 2 * MIB, 4096)],
                40 * MIB,
                vec![1, 20],
            ),
            Case(
                "qwen3.8-27b",
                vec![
                    (full, 8 * MIB, 4096),
                    (rec, 2_949_120, 4096),
                    (rec, 72 * MIB, 4096),
                ],
                360 * MIB,
                vec![45, 128, 5],
            ),
            Case(
                "m3-tp2",
                vec![
                    (full, 393_216, 768),
                    (full, 7_471_104, 768),
                    (full, 1_867_776, 768),
                ],
                7_471_104,
                vec![19, 1, 4],
            ),
            Case(
                "k3-tp8",
                vec![
                    (full, 3_538_944, 768),
                    (rec, 1_907_712, 768),
                    (rec, 54_263_808, 768),
                ],
                488_374_272,
                vec![138, 256, 9],
            ),
        ];
        for Case(name, ls, h, r) in cases {
            let names = ["a", "b", "c"];
            let s = spec(
                ls.iter()
                    .enumerate()
                    .map(|(i, (k, d, rr))| leaf(names[i], *k, *d, *rr))
                    .collect(),
            );
            let p = plan(&s, pool_for(&s, 20)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let layout = p.layout.as_ref().unwrap();
            assert_eq!(layout.huge_bytes, h, "{name}");
            assert_eq!(ratios(&p), r, "{name}");
            for (l, b) in p.leaves.iter().zip(&layout.leaves) {
                assert_eq!(
                    b.stride * u64::from(l.ratio),
                    h,
                    "{name} stride * ratio == H"
                );
            }
        }
    }

    #[test]
    fn each_leaf_pins_its_own_huge_page_and_every_view_starts_at_zero() {
        let s = spec(vec![
            leaf("a", LeafKind::Full, 393_216, 768),
            leaf("b", LeafKind::Full, 7_471_104, 3072),
            leaf("c", LeafKind::Full, 1_867_776, 1536),
        ]);
        let p = plan(&s, pool_for(&s, 12)).unwrap();
        let l = p.layout.as_ref().unwrap();
        assert_eq!(p.huge_pages, 12);
        assert_eq!(p.pool_bytes(), Some(12 * l.huge_bytes));
        for (i, (pl, b)) in p.leaves.iter().zip(&l.leaves).enumerate() {
            let id = LeafId(i as u16);
            // Leaf `i` pins huge page `i`; its null page is that page's first.
            assert_eq!(p.pinned_huge(id), i as u32);
            assert_eq!(p.null_id(id).0, i as u32 * pl.ratio);
            let null = p.block_offset(id, p.null_id(id).0);
            assert_eq!(null, Some(i as u64 * l.huge_bytes));
            assert_eq!(p.block_offset(id, pl.ratio), Some(l.huge_bytes));
            assert_eq!(p.block_count(id) * b.stride, p.pool_bytes().unwrap());
            assert_eq!(l.huge_bytes % b.row_bytes, 0);
            assert_eq!(l.huge_bytes % 16, 0);
        }
    }

    /// The sparse-offload leaf pins huge page 0, so its null id stays 0, which
    /// the `HiSparse` kernels read as empty; the others follow in leaf order.
    #[test]
    fn the_sparse_offload_leaf_pins_huge_page_zero() {
        let mut sparse = leaf("sparse", LeafKind::Full, 393_216, 768);
        sparse.class = LeafClass::Full {
            group_index: 0,
            caching: Caching::Shared,
            sparse_offload: true,
        };
        let s = spec(vec![
            leaf("a", LeafKind::Full, 393_216, 768),
            sparse,
            leaf("b", LeafKind::Full, 1_867_776, 1536),
        ]);
        let p = plan(&s, pool_for(&s, 12)).unwrap();
        let pinned: Vec<u32> = p.leaf_ids().map(|id| p.pinned_huge(id)).collect();
        assert_eq!(pinned, [1, 0, 2]);
        assert_eq!(p.null_id(LeafId(1)), LittleId(0));
        assert_eq!(p.null_id(LeafId(0)).0, p.leaves[0].ratio);
    }

    #[test]
    fn a_pool_without_room_for_one_huge_page_is_refused() {
        let s = spec(vec![leaf("a", LeafKind::Full, 4 * MIB, 4096)]);
        let h = plan(&s, 1 << 30).unwrap().layout.unwrap().huge_bytes;
        for bytes in [0, h - 1] {
            assert!(matches!(
                plan(&s, bytes),
                Err(GeometryError::PoolTooSmall { huge_bytes, .. }) if huge_bytes == h
            ));
        }
    }

    #[test]
    fn misaligned_leaf_is_refused_naming_the_leaf() {
        let mut s = spec(vec![leaf("ok", LeafKind::Full, 16 * MIB, 4096)]);
        s.leaves[0].align_bytes = 64;
        s.leaves[0].data_bytes = 16 * MIB + 32;
        s.leaves[0].row_bytes = 32;
        match plan(&s, 1 << 40) {
            Err(GeometryError::Unaligned { leaf: "ok", .. }) => {}
            other => panic!("{other:?}"),
        }
        let s = spec(vec![leaf("rows", LeafKind::Full, 16 * MIB + 8, 16)]);
        assert!(matches!(
            plan(&s, 1 << 40),
            Err(GeometryError::RowMisaligned { leaf: "rows", .. })
        ));
        let mut s = spec(vec![leaf("a8", LeafKind::Full, 16 * MIB, 8)]);
        s.leaves[0].align_bytes = 8;
        assert!(matches!(
            plan(&s, 1 << 40),
            Err(GeometryError::Unaligned { .. })
        ));
    }

    /// There is no huge-page cap: an `H` far above 1 GiB plans once the pool
    /// holds the boot floor, and the culprit is still named in the error path.
    #[test]
    fn a_huge_page_over_one_gib_plans_and_names_its_culprit() {
        // 112 MiB and 88 MiB pages (7 and 11 times 2^23 bytes, rows of 2^23
        // bytes): the LCM is 77 * 2^24 bytes, about 1.2 GiB.
        let s = spec(vec![
            leaf("a", LeafKind::Full, 7 << 24, 1 << 23),
            leaf("b", LeafKind::Full, 11 << 23, 1 << 23),
        ]);
        let p = plan(&s, 1 << 40).expect("no cap");
        let h = p.layout.as_ref().unwrap().huge_bytes;
        assert_eq!(h, 77 << 24);
        assert!(h > 1 << 30, "{h}");
        // 2^24 divides a only (b holds 2^23), so a owns the largest prime power.
        assert_eq!(lcm_culprit(&s), ("a", 1 << 24));
    }

    #[test]
    fn the_floor_is_one_huge_page_per_leaf() {
        let mut s = spec(vec![
            leaf("a", LeafKind::Full, 4 * MIB, 4096),
            leaf("b", LeafKind::Window { tokens: 64 }, 4 * MIB, 4096),
            leaf("c", LeafKind::Full, 2 * MIB, 4096),
        ]);
        s.max_seq_len = 16; // one page per leaf, beside its null page
        let pass = plan(&s, pool_for(&s, 5)).unwrap();
        assert_eq!(pass.huge_pages, 5);
        match plan(&s, pool_for(&s, 4)) {
            Err(GeometryError::MaxRequestDoesNotFit {
                needed: 5,
                huge_pages: 4,
                detail,
            }) => {
                assert!(
                    detail.contains("--kv-jenga-max-padding-fraction"),
                    "{detail}"
                );
                assert!(detail.contains("a=4194304,"), "{detail}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn boot_check_b_one_max_request_must_fit() {
        let mut s = spec(vec![
            leaf("kv", LeafKind::Full, 4 * MIB, 4096),
            leaf("rec", LeafKind::Recurrent, 4 * MIB, 4096),
        ]);
        // Ratio 1: 20 kv pages and 2 rec pages (live + successor), plus each
        // leaf's null page.
        s.max_seq_len = 16 * 20; // 20 pages -> 21 huge pages of kv + 3 rec = 24
        let ok = pool_for(&s, 24);
        assert!(plan(&s, ok).is_ok());
        match plan(&s, pool_for(&s, 23)) {
            Err(GeometryError::MaxRequestDoesNotFit {
                needed: 24,
                huge_pages: 23,
                ..
            }) => {}
            other => panic!("{other:?}"),
        }
        // Without prefix caching there is no successor page.
        s.prefix_caching = false;
        assert!(plan(&s, pool_for(&s, 23)).is_ok());
        // Scratch pages count too.
        s.leaves
            .push(leaf("ring", LeafKind::Scratch, 4 * MIB, 4096));
        assert!(matches!(
            plan(&s, pool_for(&s, 23)),
            Err(GeometryError::MaxRequestDoesNotFit { .. })
        ));
    }

    /// A pool that holds no maximum-length request cuts `max_seq_len` to the
    /// longest whole-page length whose floor fits, at the uncut lookup-table
    /// width, where the strict planner refuses it.
    #[test]
    fn a_too_long_max_seq_len_is_cut_to_the_longest_that_fits() {
        // Full ratio 4; a window page takes a whole huge page.
        let mut s = spec(vec![
            leaf("full", LeafKind::Full, MIB, 4096),
            leaf("win", LeafKind::Window { tokens: 64 }, 4 * MIB, 4096),
        ]);
        s.max_seq_len = 16 * 100; // 26 huge pages of full, 7 of win
        let fitting =
            |m| plan_fitting_max_seq_len(&s, pool_for(&s, m), None, &SearchBounds::default());
        let uncut = plan(&s, pool_for(&s, 33)).expect("fits");
        assert_eq!(fitting(33).expect("fits"), uncut);
        assert!(matches!(
            plan(&s, pool_for(&s, 20)),
            Err(GeometryError::MaxRequestDoesNotFit {
                needed: 33,
                huge_pages: 20,
                ..
            })
        ));
        // 7 huge pages for the window, 13 for 51 full pages beside the null.
        let cut = fitting(20).expect("cut");
        assert_eq!(cut.max_seq_len, 16 * 51);
        assert_eq!(cut.effective_lut_width(), uncut.effective_lut_width());
        assert_eq!(cut.fit_max_seq_len(), cut);
        // One page per leaf takes 3 huge pages.
        assert!(fitting(3).is_ok());
        assert!(matches!(
            fitting(2),
            Err(GeometryError::MaxRequestDoesNotFit { .. })
        ));
    }

    #[test]
    fn scratch_leaves_with_live_page_bytes_leave_h_unchanged() {
        let base = spec(vec![
            leaf("kv", LeafKind::Full, 8 * MIB, 4096),
            leaf("conv", LeafKind::Recurrent, 2_949_120, 4096),
            leaf("state", LeafKind::Recurrent, 72 * MIB, 4096),
        ]);
        let mut with = base.clone();
        with.leaves
            .push(leaf("state.shadow", LeafKind::Scratch, 72 * MIB, 4096));
        with.leaves
            .push(leaf("conv.shadow", LeafKind::Scratch, 2_949_120, 4096));
        let a = plan(&base, pool_for(&base, 30)).unwrap();
        let b = plan(&with, pool_for(&with, 30)).unwrap();
        assert_eq!(
            a.layout.as_ref().unwrap().huge_bytes,
            b.layout.as_ref().unwrap().huge_bytes
        );
    }

    /// The vision embedding leaf beside the registry's leaves: it never
    /// pushes the huge page up, but takes the largest stride that divides
    /// the page the other leaves set, whole rows of it inside its cap.
    #[test]
    fn an_embedding_leaf_takes_its_stride_from_the_huge_page() {
        let mut qwen = vec![
            leaf("g0.full", LeafKind::Full, 16_777_216, 4096),
            leaf("rec.conv", LeafKind::Recurrent, 2_949_120, 4096),
            leaf("rec.state", LeafKind::Recurrent, 75_497_472, 4096),
        ];
        couple(&mut qwen[1..]);
        let cases = [
            (
                "qwen3.8-27b",
                qwen,
                embedding("img", 10_240, 128),
                754_974_720u64,
                1_310_720u64,
                1_310_720u64,
                576u32,
            ),
            (
                "gemma-4-31b",
                vec![
                    leaf(
                        "g0.window",
                        LeafKind::Window { tokens: 1024 },
                        104_857_600,
                        4096,
                    ),
                    leaf("g1.full", LeafKind::Full, 10_485_760, 4096),
                ],
                embedding("img", 10_752, 128),
                104_857_600,
                1_310_720,
                1_300_992, // 121 rows of 10,752
                80,
            ),
            (
                "muse-glimmer-30b",
                vec![
                    leaf(
                        "g0.window",
                        LeafKind::Window { tokens: 1024 },
                        5_111_808,
                        4096,
                    ),
                    leaf("g1.full", LeafKind::Full, 1_703_936, 4096),
                ],
                embedding("img", 13_312, 128),
                5_111_808,
                1_703_936,
                1_703_936,
                3,
            ),
        ];
        for (name, mut leaves, emb, huge, stride, data, ratio) in cases {
            leaves.push(emb);
            let s = spec(leaves);
            let p = plan(&s, pool_for(&s, 30)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let l = p.layout.as_ref().unwrap();
            assert_eq!(l.huge_bytes, huge, "{name}: H");
            let (pl, b) = p.leaves.last().zip(l.leaves.last()).expect("the leaf");
            assert_eq!(b.stride, stride, "{name}: stride");
            assert_eq!(b.data_bytes, data, "{name}: data");
            assert_eq!(pl.ratio, ratio, "{name}: ratio");
            assert_eq!(b.stride * u64::from(pl.ratio), huge, "{name}");
            assert_eq!(b.data_bytes % b.row_bytes, 0, "{name}: whole rows");
        }
    }

    /// The embedding leaf is invisible to the rest of the plan: the huge page
    /// and every other leaf's stride and ratio are what they are without it.
    #[test]
    fn an_embedding_leaf_leaves_the_other_leaves_plan_unchanged() {
        let mut leaves = vec![
            leaf("g0.full", LeafKind::Full, 16_777_216, 4096),
            leaf("rec.conv", LeafKind::Recurrent, 2_949_120, 4096),
            leaf("rec.state", LeafKind::Recurrent, 75_497_472, 4096),
        ];
        couple(&mut leaves[1..]);
        let base = spec(leaves.clone());
        let mut with = base.clone();
        with.leaves.push(embedding("img", 10_240, 128));
        let budget = 1 << 42;
        let a = plan(&base, budget).unwrap();
        let b = plan(&with, budget).unwrap();
        assert_eq!(
            a.layout.as_ref().unwrap().huge_bytes,
            b.layout.as_ref().unwrap().huge_bytes
        );
        assert_eq!(&b.leaves[..a.leaves.len()], &a.leaves[..]);
        assert_eq!(
            &b.layout.as_ref().unwrap().leaves[..a.leaves.len()],
            &a.layout.as_ref().unwrap().leaves[..]
        );
    }

    /// A row the huge page cannot hold leaves the leaf no stride at all.
    #[test]
    fn an_embedding_row_wider_than_the_huge_page_is_refused() {
        let mut s = spec(vec![
            leaf("kv", LeafKind::Full, 16 * MIB, 4096),
            embedding("img", 32 * MIB, 128),
        ]);
        s.max_seq_len = 16;
        match plan(&s, 1 << 40) {
            Err(GeometryError::EmbeddingPageTooSmall {
                leaf: "img",
                huge_bytes,
                row_bytes,
            }) if huge_bytes == 16 * MIB && row_bytes == 32 * MIB => {}
            other => panic!("{other:?}"),
        }
        s.leaves[1].row_bytes = 16 * MIB + 16;
        s.leaves[1].data_bytes = (16 * MIB + 16) * 128;
        assert!(matches!(
            plan(&s, 1 << 40),
            Err(GeometryError::EmbeddingPageTooSmall { .. })
        ));
    }

    /// How many rows a kernel addresses is the kernel's limit, so the pool
    /// plans a leaf of 16-byte rows whose view spans more than `2^31` of them.
    #[test]
    fn a_narrow_row_leaf_plans_past_2_31_rows() {
        let s = spec(vec![leaf("wide", LeafKind::Full, 1 << 30, 16)]);
        let p = plan(&s, (1 << 30) * 70 + (2 << 20) * 600).expect("plans");
        assert!(u64::from(p.huge_pages) * ((1 << 30) / 16) >= 1 << 31);
    }

    #[test]
    fn recurrent_row_id_overflow_is_refused() {
        // u32 block ids: 1-byte-ish ratio is impossible, so exercise the row-id check on
        // a recurrent leaf with many layers and tiny pages.
        let mut r = leaf("rec", LeafKind::Recurrent, 4096, 16);
        r.class = class_of(LeafKind::Recurrent, 0, 1 << 20);
        let s = spec(vec![r]);
        match plan(&s, 4096 * (1 << 13) + (2 << 20)) {
            Err(GeometryError::RowIdOverflow { leaf: "rec", .. }) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn rung_period_is_derived_from_bytes() {
        // Qwen3.8-27B: 75.5 MB of state + conv against an 8 MiB KV page -> R = 10.
        assert_eq!(rung_period(72 * MIB + 2_949_120, 8 * MIB), 10);
        assert_eq!(rung_period(0, 8 * MIB), 1);
        assert_eq!(rung_period(1, 8 * MIB), 1);
        assert_eq!(rung_period(8 * MIB, 8 * MIB), 1);
        assert_eq!(rung_period(8 * MIB + 1, 8 * MIB), 2);
    }

    #[test]
    fn kvless_spec_plans_to_nothing() {
        let s = spec(vec![]);
        let p = plan(&s, 0).unwrap();
        assert!(p.leaves.is_empty());
        assert_eq!(p.huge_pages, 0);
    }

    #[test]
    fn an_agreed_plan_is_the_logical_plan_of_its_ratios_and_m() {
        let s = spec(vec![
            leaf("sliding", LeafKind::Window { tokens: 64 }, 4 * MIB, 4096),
            leaf("global", LeafKind::Full, 2 * MIB, 4096),
        ]);
        let a = plan(&s, pool_for(&s, 30)).unwrap();
        let b = plan(&s, pool_for(&s, 20)).unwrap();
        let direct = Plan::from_agreed(Agreed {
            page_size: b.page_size,
            leaves: b.leaves.clone(),
            huge_pages: 20,
            max_seq_len: b.max_seq_len,
            max_batch_size: b.max_batch_size,
            prefix_caching: b.prefix_caching,
            dp_degree: b.dp_degree,
            rung_period_pages: b.rung_period_pages,
        })
        .unwrap();
        assert!(direct.layout.is_none());
        assert_eq!(direct, b.logical());
        assert_eq!(a.truncated(20).logical(), direct);
    }

    #[test]
    fn a_stage_allocates_exactly_the_agreed_m_and_rechecks_the_boot_floor() {
        let s = spec(vec![
            leaf("sliding", LeafKind::Window { tokens: 64 }, 4 * MIB, 4096),
            leaf("global", LeafKind::Full, 2 * MIB, 4096),
        ]);
        let a = plan(&s, pool_for(&s, 30)).unwrap();
        let t = a.with_agreed_huge_pages(20).unwrap();
        assert_eq!(t.huge_pages, 20);
        assert_eq!(t.layout, a.layout, "the stage keeps its own bytes and H");
        assert_eq!(t.pool_bytes(), pool_for(&s, 20).into());
        assert!(matches!(
            a.with_agreed_huge_pages(31),
            Err(GeometryError::AgreedAboveOwn {
                agreed: 31,
                own: 30
            })
        ));
        assert!(matches!(
            a.with_agreed_huge_pages(1),
            Err(GeometryError::MaxRequestDoesNotFit { .. })
        ));
    }

    #[test]
    fn pool_too_small_is_refused() {
        let s = spec(vec![leaf("a", LeafKind::Full, 4 * MIB, 4096)]);
        assert!(matches!(
            plan(&s, 1 << 20),
            Err(GeometryError::PoolTooSmall { .. })
        ));
    }

    // ---- padded geometry (MAX's planner tests) ----

    const MAX_PAD: SearchBounds = SearchBounds {
        max_padding_fraction: 0.1,
        max_huge_bytes: 128 * MIB,
        max_tiling_ratio: 256,
        force_pad: 0,
    };

    fn aligned(mut l: LeafSpec, alignment: u64) -> LeafSpec {
        l.stride_alignment = Some(alignment);
        l
    }

    /// A packed 5 MiB leaf beside a 7,360,512-byte one that may pad: their LCM
    /// is 9.4 GB, but padding the second by 2.4% tiles a 115 MiB huge page.
    fn coprime_pair() -> KvSpec {
        spec(vec![
            leaf("packed", LeafKind::Full, 5 * MIB, 4096),
            aligned(leaf("padded", LeafKind::Full, 7_360_512, 4096), 4096),
        ])
    }

    fn strides(p: &Plan) -> Vec<u64> {
        p.layout
            .as_ref()
            .unwrap()
            .leaves
            .iter()
            .map(|b| b.stride)
            .collect()
    }

    #[test]
    fn a_padded_leaf_tiles_a_small_huge_page_and_only_it_pads() {
        let s = coprime_pair();
        let p = plan_with_bounds(&s, 1 << 36, None, &MAX_PAD).unwrap();
        let l = p.layout.as_ref().unwrap();
        assert_eq!(l.huge_bytes, 120_586_240);
        assert_eq!(strides(&p), [5 * MIB, 7_536_640]);
        assert_eq!(ratios(&p), [23, 16]);
        for (pl, b) in p.leaves.iter().zip(&l.leaves) {
            assert_eq!(b.stride * u64::from(pl.ratio), l.huge_bytes);
            assert!(b.stride >= b.data_bytes);
        }
        assert_eq!(l.leaves[0].data_bytes, l.leaves[0].stride, "packed leaf");
        // Flag off: the exact LCM, bit for bit.
        let exact = plan(&s, 1 << 36).unwrap();
        assert_eq!(exact.layout.as_ref().unwrap().huge_bytes, 9_421_455_360);
        assert!(
            exact
                .layout
                .unwrap()
                .leaves
                .iter()
                .all(|b| b.stride == b.data_bytes)
        );
    }

    #[test]
    fn the_geometry_is_independent_of_the_budget() {
        let s = coprime_pair();
        let at = |b: u64| {
            let p = plan_with_bounds(&s, b, None, &MAX_PAD).unwrap();
            (p.layout.as_ref().unwrap().huge_bytes, strides(&p))
        };
        let want = at(1 << 30);
        for shift in [31, 33, 36, 40] {
            assert_eq!(at(1 << shift), want, "B = 2^{shift}");
        }
    }

    #[test]
    fn without_an_opted_in_leaf_the_plan_is_the_exact_lcm() {
        let s = spec(vec![
            leaf("a", LeafKind::Full, 5 * MIB, 4096),
            leaf("b", LeafKind::Full, 7_360_512, 4096),
        ]);
        let p = plan_with_bounds(&s, 1 << 36, None, &MAX_PAD).unwrap();
        assert_eq!(p, plan(&s, 1 << 36).unwrap());
    }

    #[test]
    fn the_padding_cap_is_strict_and_a_miss_falls_back_to_the_exact_lcm() {
        let s = coprime_pair();
        let tight = SearchBounds {
            max_padding_fraction: 0.01,
            ..MAX_PAD
        };
        let p = plan_with_bounds(&s, 1 << 36, None, &tight).unwrap();
        assert_eq!(p.layout.unwrap().huge_bytes, 9_421_455_360);
        // Exactly the pad of the winning geometry passes (`>`, not `>=`).
        let pad = 7_536_640f64 / 7_360_512f64 - 1.0;
        let at_cap = SearchBounds {
            max_padding_fraction: pad,
            ..MAX_PAD
        };
        let p = plan_with_bounds(&s, 1 << 36, None, &at_cap).unwrap();
        assert_eq!(p.layout.unwrap().huge_bytes, 120_586_240);
    }

    #[test]
    fn equal_padding_goes_to_the_smaller_huge_page() {
        // One leaf tiles every multiple of its page with no pad: the page wins.
        let s = spec(vec![aligned(
            leaf("a", LeafKind::Full, 8 * MIB, 4096),
            4096,
        )]);
        let p = plan_with_bounds(&s, 1 << 36, None, &MAX_PAD).unwrap();
        assert_eq!(p.layout.unwrap().huge_bytes, 8 * MIB);
    }

    #[test]
    fn a_candidate_must_leave_room_for_two_huge_pages() {
        let s = coprime_pair();
        // Two 120,586,240-byte pages do not fit in 200 MB: the floor drops that
        // candidate and the next-least-padded tiling (6.8% on the second leaf)
        // wins; the exact LCM would be 9.4 GB.
        let p = plan_with_bounds(&s, 200_000_000, None, &MAX_PAD).unwrap();
        assert_eq!(p.layout.as_ref().unwrap().huge_bytes, 15_728_640);
        assert_eq!(strides(&p), [5 * MIB, 7_864_320]);
        // Below two of anything that tiles, the pool is too small.
        let e = plan_with_bounds(&s, 20_000_000, None, &MAX_PAD).unwrap_err();
        assert!(matches!(e, GeometryError::PoolTooSmall { .. }), "{e:?}");
    }

    #[test]
    fn an_agreed_huge_page_keeps_the_stage_strides() {
        let s = coprime_pair();
        let own = plan_with_bounds(&s, 1 << 36, None, &MAX_PAD).unwrap();
        let h = own.layout.as_ref().unwrap().huge_bytes;
        let doubled = plan_with_bounds(&s, 1 << 36, Some(2 * h), &MAX_PAD).unwrap();
        assert_eq!(strides(&doubled), strides(&own));
        assert_eq!(ratios(&doubled), [46, 32]);
        // A huge page a stride does not divide is refused.
        assert!(matches!(
            plan_with_bounds(&s, 1 << 36, Some(h + 4096), &MAX_PAD),
            Err(GeometryError::HugeNotMultiple { .. })
        ));
    }

    #[test]
    fn forcing_strides_every_masked_opted_in_leaf_at_twice_its_data() {
        let s = spec(vec![
            aligned(leaf("a", LeafKind::Full, 16 * MIB, 4096), 4096),
            aligned(
                leaf("b", LeafKind::Window { tokens: 64 }, 4 * MIB, 4096),
                4096,
            ),
            leaf("rec", LeafKind::Recurrent, 2 * MIB, 4096),
        ]);
        let forced = SearchBounds {
            force_pad: 0b101,
            ..SearchBounds::default()
        };
        let p = plan_with_bounds(&s, 1 << 36, None, &forced).unwrap();
        assert_eq!(strides(&p), [32 * MIB, 4 * MIB, 2 * MIB]);
        let l = p.layout.as_ref().unwrap();
        for (pl, b) in p.leaves.iter().zip(&l.leaves) {
            assert_eq!(b.stride * u64::from(pl.ratio), l.huge_bytes);
        }
        // A one-leaf model strides too: its pages interleave with pad.
        let one = spec(vec![aligned(
            leaf("a", LeafKind::Full, 16 * MIB, 4096),
            4096,
        )]);
        let p = plan_with_bounds(&one, 1 << 36, None, &forced).unwrap();
        assert_eq!(p.layout.unwrap().huge_bytes, 32 * MIB);
    }

    #[test]
    fn force_pad_values_are_bitmasks_and_empty_or_zero_is_off() {
        assert_eq!(parse_force_pad(""), Some(0));
        assert_eq!(parse_force_pad("0"), Some(0));
        assert_eq!(parse_force_pad("5"), Some(5));
        assert_eq!(parse_force_pad("0x5555"), Some(0x5555));
        assert_eq!(parse_force_pad("1,2"), None);
    }

    #[test]
    fn the_boot_summary_names_each_leaf_data_stride_and_pad() {
        let p = plan_with_bounds(&coprime_pair(), 1 << 36, None, &MAX_PAD).unwrap();
        assert_eq!(
            p.stride_summary(),
            ["packed=5242880", "padded=7360512->7536640 (+2.4%)"]
        );
    }

    #[test]
    fn stranding_warns_above_five_percent_of_the_pool() {
        // 3 leaves * H against B: 22% for H = 1 GiB in a 13.55 GiB pool.
        let b = 14_550_000_000u64;
        assert!(stranding_exceeds(3, 1 << 30, b));
        assert!(!stranding_exceeds(3, 1 << 20, b));
        // Strictly greater: exactly 5% does not warn.
        assert!(!stranding_exceeds(1, 100, 2000));
        assert!(stranding_exceeds(1, 100, 1999));
    }

    /// DeepSeek-V4.1-Flash's six leaves at their RAW record pitches, as the
    /// declared contract records them (#105708's raw rows + the pad-able
    /// index and state leaves): the window leaf's 528-byte MXFP8 records
    /// (43 layers), the ratio-2 and ratio-1 compressed NVFP4 records, the
    /// 8-row compressor-state scratch ring the recorded graph declares (3
    /// r2 layers of 2*512 f32 rows), and the 68-byte MXFP4 index keys. The
    /// index and state leaves declare `stride_alignment = 16`, so the pool
    /// pads them; everything else stays packed.
    ///
    /// Pins the same geometry MAX's `test_jenga_arch_geometry` pins for the
    /// model (huge page 52,310,016 bytes; 521 huge pages per one B200's
    /// 25.39 GiB share of the 101.57 GiB DEP4 budget; the three padded
    /// strides), byte for
    /// byte with the V2 pipeline's plan.
    fn v41_raw_spec() -> KvSpec {
        let swa = leaf("swa", LeafKind::Window { tokens: 128 }, 128 * 528 * 43, 528);
        let c2a = leaf("c2a", LeafKind::Full, 64 * 288 * 3, 288);
        // The ring is one scratch block a request: 3 r2 layers of 8 ring
        // rows, each a 2*512 f32 KV+score row. Its graph record is paged
        // -- the op reads its block from lookup-table column zero and
        // addresses the padded stride -- so it binds Paged + Blocked like
        // every other stride-aware leaf.
        let mut state = leaf("c2a_state", LeafKind::Scratch, 8 * 2 * 512 * 4 * 3, 4_096);
        state.class = LeafClass::PagedScratch { group_index: 2 };
        state.stride_alignment = Some(16);
        let mut idx_c2a = leaf("idx_c2a", LeafKind::Full, 64 * 68 * 3, 68);
        idx_c2a.class = class_of(LeafKind::Full, 1, 1);
        idx_c2a.stride_alignment = Some(16);
        let c1a = leaf("c1a", LeafKind::Full, 128 * 288, 288);
        let mut idx_c1a = leaf("idx_c1a", LeafKind::Full, 128 * 68, 68);
        idx_c1a.class = class_of(LeafKind::Full, 2, 1);
        idx_c1a.stride_alignment = Some(16);
        let mut s = spec(vec![swa, c2a, state, idx_c2a, c1a, idx_c1a]);
        s.page_size = 128;
        s.max_seq_len = 1 << 20;
        s.max_batch_size = 4_096;
        s
    }

    /// One B200's share of the 101.57 GiB DEP4 KV budget.
    const V41_BUDGET: u64 = 27_264_989_265;

    #[test]
    fn v41_raw_leaves_pin_the_padded_geometry() {
        let s = v41_raw_spec();
        let p = plan(&s, V41_BUDGET).expect("the declared raw leaves plan");
        let l = p.layout.as_ref().unwrap();
        assert_eq!(l.huge_bytes, 52_310_016);
        // MAX's pinned `num_huge_blocks` is the 521.
        assert_eq!(p.huge_pages, 521);
        assert_eq!(p.pool_bytes(), Some(521 * 52_310_016));
        assert_eq!(
            l.leaves.iter().map(|b| b.stride).collect::<Vec<_>>(),
            vec![
                128 * 528 * 43, // swa: packed, the raw pitch
                64 * 288 * 3,   // c2a: packed, raw == padded for NVFP4
                99_072,         // the state ring, padded from 98_304
                13_824,         // idx_c2a, padded from 13_056
                128 * 288,      // c1a: packed
                9_216,          // idx_c1a, padded from 8_704
            ]
        );
        assert_eq!(
            p.leaves.iter().map(|l| l.ratio).collect::<Vec<_>>(),
            vec![18, 946, 528, 3_784, 1_419, 5_676]
        );
        for (i, b) in l.leaves.iter().enumerate() {
            let id = LeafId(i as u16);
            // Huge page 1 starts after the leaf's `ratio` little pages,
            // padded stride included.
            assert_eq!(p.block_offset(id, 0), Some(0));
            assert_eq!(p.block_offset(id, p.leaves[i].ratio), Some(l.huge_bytes));
            assert_eq!(l.huge_bytes % b.stride, 0);
            assert_eq!(l.huge_bytes % 16, 0);
        }
    }

    /// An agreed huge page fits the same strides every stage searched: the
    /// search is a function of the leaf table alone, so the stage's
    /// `plan_with_huge` lands on the padded geometry the coordinator agreed.
    #[test]
    fn v41_raw_leaves_agree_on_the_padded_strides() {
        let s = v41_raw_spec();
        let agreed =
            plan_with_huge(&s, V41_BUDGET, Some(52_310_016)).expect("the agreed huge page fits");
        let direct = plan(&s, V41_BUDGET).expect("the search agrees");
        assert_eq!(agreed.layout, direct.layout);
        assert_eq!(agreed.huge_pages, direct.huge_pages);
    }

    /// The declaration is load-bearing: at the raw pitches WITHOUT any
    /// `stride_alignment` -- the old-contract window-8 state leaf storing
    /// every row, every leaf packed -- the exact LCM is 113,826,594,816
    /// bytes (the 528 pitch's 11, the 68 pitch's 17, the fat state leaf's
    /// 2^19), and the pool refuses. This is the planner check that fired the
    /// declaration port (results/jenga.md §geo, phase (a)).
    #[test]
    fn v41_raw_leaves_without_the_declaration_refuse_the_pool() {
        let mut s = v41_raw_spec();
        for l in &mut s.leaves {
            l.stride_alignment = None;
        }
        let state = &mut s.leaves[2];
        // The old contract's window-8 K/V state leaf: one slot per token.
        state.class = class_of(LeafKind::Window { tokens: 8 }, 1, 1);
        state.data_bytes = 128 * 2 * 512 * 4 * 3;
        match plan(&s, V41_BUDGET) {
            Err(GeometryError::PoolTooSmall { huge_bytes, .. }) => {
                assert_eq!(huge_bytes, 113_826_594_816);
            }
            other => panic!("{other:?}"),
        }
    }

    /// The exact geometry still wins for pad-able leaves whenever it fits
    /// the ceiling and the budget: cost zero beats any padding (kv-core's
    /// ordering).
    #[test]
    fn an_aligned_leaf_stays_packed_when_the_lcm_fits() {
        let mut a = leaf("a", LeafKind::Full, 64 * KIB, 4096);
        a.stride_alignment = Some(16);
        let mut b = leaf("b", LeafKind::Full, 32 * KIB, 4096);
        b.stride_alignment = Some(16);
        b.class = class_of(LeafKind::Full, 1, 1);
        let s = spec(vec![a, b]);
        let p = plan(&s, 1 << 34).unwrap();
        let l = p.layout.as_ref().unwrap();
        assert_eq!(l.huge_bytes, 64 * KIB);
        assert_eq!(
            l.leaves.iter().map(|b| b.stride).collect::<Vec<_>>(),
            vec![64 * KIB, 32 * KIB]
        );
    }
}
