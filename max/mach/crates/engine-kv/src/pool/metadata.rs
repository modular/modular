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
//! Per-step device inputs: lookup tables, row-id tables and padding
//!.
//!
//! Every paged leaf gets a LUT of one shared width, padded with the leaf's null
//! page ([`super::Plan::null_id`]), which also stands in for an empty slot
//! (`LittleId::NULL`). Recurrent and scratch leaves get a `[layers, batch]`
//! row-id table with `row(id, layer) = id * layers + layer`, built from each
//! request's own page ids (the scratch page id for scratch leaves), never from
//! the batch position. Padded rows (graph-capture replay) are inert: the null
//! page in every row table and LUT row.

use super::{
    Engine,
    request::RequestKv,
    spec::{LeafBinding, LeafClass, LeafId, LeafKind, LittleId, ReqId, RowTable},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafLut {
    pub leaf: LeafId,
    /// `[batch * width]`, row-major.
    pub rows: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafRows {
    pub leaf: LeafId,
    pub layers: u32,
    /// `[layers * batch]`, layer-major.
    pub rows: Vec<u32>,
}

/// The sparse-offload host and hot tables of one step, row-major, one row per
/// batch row in the same order as the lookup table rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseLuts {
    /// Per row, per logical page of the sparse leaf: its host page id, or -1
    /// where it has no host copy. `host_width` columns.
    pub host: Vec<i32>,
    /// Per row, per hot slot: the hot page id, 0 where nothing applies (no hot
    /// region leased, or no page released yet).
    pub hot: Vec<u32>,
    /// Columns of [`Self::host`] per row: the lookup tables' width.
    pub host_width: usize,
    /// Columns of [`Self::hot`] per row: `hot_pages + 1`, the state page last.
    pub hot_width: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepMetadata {
    /// One absolute value per row, shared by every leaf.
    pub cache_lengths: Vec<u32>,
    /// One width for every leaf: `ceil8(max_pages_per_seq) + 16`.
    pub lut_width: u32,
    pub luts: Vec<LeafLut>,
    pub rows: Vec<LeafRows>,
    /// The host mirror tables, on a plan with a sparse leaf.
    pub sparse: Option<SparseLuts>,
    /// Per row, [`Plan::checkpoint_slots`] offsets into the row's query,
    /// ascending, after which the forward writes its recurrent state into
    /// the matching [`Self::checkpoint_rows`]; -1 for an unused slot. Empty
    /// when no leaf takes checkpoints.
    ///
    /// [`Plan::checkpoint_slots`]: super::geometry::Plan::checkpoint_slots
    pub checkpoint_tokens: Vec<i32>,
    /// Per leaf that takes checkpoints, `[layers * batch * slots]` row ids,
    /// layer-major; an unused slot holds the null page's rows.
    pub checkpoint_rows: Vec<LeafRows>,
    /// Real rows; the rest of the batch is padding.
    pub real_rows: usize,
}

/// The row-id of layer `layer` of little page `id`.
#[must_use]
pub fn row_id(id: LittleId, layers: u32, layer: u32) -> u32 {
    id.0 * layers + layer
}

/// The id a device table holds for `id`: `null`, the leaf's null page, for an
/// empty slot.
fn or_null(id: LittleId, null: u32) -> u32 {
    if id.is_null() { null } else { id.0 }
}

/// The lookup tables of an earlier step, to write the next step's over
/// ([`Engine::step_metadata_reusing`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LutReuse {
    /// Tables to write over, matched by leaf.
    pub luts: Vec<LeafLut>,
    /// Per table: how many leading columns of each row may differ from the
    /// leaf's null page. Every column past that is the null page.
    pub extents: Vec<(LeafId, Vec<u32>)>,
}

/// Sizes `rows`, a table `extents` describes, to `n` rows of `width`: rows
/// past `n` are dropped and new rows are `null`. A table `extents` does not
/// describe is cleared first.
pub fn size_lut(rows: &mut Vec<u32>, extents: &mut Vec<u32>, n: usize, width: usize, null: u32) {
    if rows.len() != extents.len() * width {
        rows.clear();
        extents.clear();
    }
    rows.resize(n * width, null);
    extents.resize(n, 0);
}

/// Writes `ids` over the head of LUT row `row` and resets the rest of what the
/// row held to `null`: on entry `*extent` bounds the row's non-null columns,
/// on return it is `ids.len()`. Costs the row's pages, not its width.
pub fn write_lut_row(
    row: &mut [u32],
    extent: &mut u32,
    ids: impl ExactSizeIterator<Item = u32>,
    null: u32,
) {
    let len = ids.len();
    for (dst, id) in row[..len].iter_mut().zip(ids) {
        *dst = id;
    }
    let old = *extent as usize;
    if old > len {
        row[len..old].fill(null);
    }
    *extent = u32::try_from(len).expect("a LUT row fits u32 columns");
}

/// Which columns of a paged leaf's LUT row hold a request's pages.
#[derive(Debug, Clone, Copy)]
enum LutCols {
    /// Every page at its own column.
    Pages,
    /// The scratch block at column zero (the V4.1 compressor-state ring).
    Scratch,
}

impl Engine {
    /// The LUT width every leaf shares.
    #[must_use]
    pub fn lut_width(&self) -> u32 {
        self.plan.effective_lut_width()
    }

    /// Metadata for `batch` (request, cache length), padded to `pad_to` rows,
    /// for the forward `forward` its rows were stamped with. Requests the
    /// pool does not hold are treated as padding; a still-loading one is
    /// not, so the caller must not batch it.
    #[must_use]
    pub fn step_metadata(
        &self,
        forward: u64,
        batch: &[(ReqId, u32)],
        pad_to: usize,
    ) -> StepMetadata {
        self.metadata_with(forward, batch, pad_to, |leaf, cols, reqs, width| {
            let null = self.plan.null_id(leaf).0;
            let mut lut = vec![null; reqs.len() * width];
            for (b, r) in reqs.iter().enumerate() {
                let Some(r) = r else { continue };
                match cols {
                    LutCols::Pages => {
                        for (p, id) in r.slots[leaf.index()].pages.iter().take(width).enumerate() {
                            lut[b * width + p] = or_null(*id, null);
                        }
                    }
                    LutCols::Scratch => {
                        lut[b * width] = or_null(self.row_page(r, leaf), null);
                    }
                }
            }
            lut
        })
    }

    /// [`Self::step_metadata`], each lookup table written over the one
    /// `reuse` holds for its leaf: a row rewrites only the columns its pages
    /// and the row it overwrites span, so the tables cost the rows' pages
    /// rather than `rows * lut_width`. Returns metadata equal to
    /// `step_metadata`'s and leaves `reuse.extents` describing its tables.
    #[must_use]
    pub fn step_metadata_reusing(
        &self,
        forward: u64,
        batch: &[(ReqId, u32)],
        pad_to: usize,
        reuse: &mut LutReuse,
    ) -> StepMetadata {
        let mut luts = std::mem::take(&mut reuse.luts);
        let mut extents = std::mem::take(&mut reuse.extents);
        self.metadata_with(forward, batch, pad_to, |leaf, cols, reqs, width| {
            let mut rows = luts
                .iter()
                .position(|l| l.leaf == leaf)
                .map(|i| luts.swap_remove(i).rows)
                .unwrap_or_default();
            let mut ext = extents
                .iter()
                .position(|(l, _)| *l == leaf)
                .map(|i| extents.swap_remove(i).1)
                .unwrap_or_default();
            let null = self.plan.null_id(leaf).0;
            size_lut(&mut rows, &mut ext, reqs.len(), width, null);
            for ((row, extent), r) in rows.chunks_exact_mut(width).zip(&mut ext).zip(reqs) {
                let pages = r.map_or(&[][..], |r| {
                    let pages = &r.slots[leaf.index()].pages;
                    let cols = match cols {
                        LutCols::Pages => width,
                        LutCols::Scratch => 1,
                    };
                    &pages[..pages.len().min(cols)]
                });
                let ids = pages.iter().map(|id| or_null(*id, null));
                write_lut_row(row, extent, ids, null);
            }
            reuse.extents.push((leaf, ext));
            rows
        })
    }

    /// The metadata of `batch` with each paged leaf's LUT from
    /// `lut(leaf, cols, reqs, width)`, `reqs` holding every row's request
    /// (`None` for padding).
    fn metadata_with(
        &self,
        forward: u64,
        batch: &[(ReqId, u32)],
        pad_to: usize,
        mut lut: impl FnMut(LeafId, LutCols, &[Option<&RequestKv>], usize) -> Vec<u32>,
    ) -> StepMetadata {
        let n = pad_to.max(batch.len());
        let width = self.lut_width() as usize;
        let reqs: Vec<Option<&RequestKv>> = (0..n)
            .map(|i| batch.get(i).and_then(|(id, _)| self.reqs.get(id)))
            .collect();
        let mut cache_lengths = vec![0u32; n];
        for (i, (_, len)) in batch.iter().enumerate() {
            if reqs[i].is_some() {
                cache_lengths[i] = *len;
            }
        }
        let mut luts = Vec::new();
        let mut rows = Vec::new();
        for l in &self.plan.leaves {
            match l.class {
                LeafClass::Full { .. } | LeafClass::Window { .. } => {
                    luts.push(LeafLut {
                        leaf: l.id,
                        rows: lut(l.id, LutCols::Pages, &reqs, width),
                    });
                }
                LeafClass::Recurrent {
                    rows: Some(RowTable { layers, .. }),
                    ..
                }
                | LeafClass::Scratch {
                    rows: Some(RowTable { layers, .. }),
                    ..
                } => {
                    let null = self.plan.null_id(l.id).0;
                    let mut table = vec![0u32; layers as usize * n];
                    for (b, r) in reqs.iter().enumerate() {
                        // A padded row reads the null page's rows.
                        let id = r.map_or(LittleId::NULL, |r| self.row_page(r, l.id));
                        let id = LittleId(or_null(id, null));
                        for layer in 0..layers {
                            table[layer as usize * n + b] = row_id(id, layers, layer);
                        }
                    }
                    rows.push(LeafRows {
                        leaf: l.id,
                        layers,
                        rows: table,
                    });
                }
                // A paged scratch leaf (the V4.1 compressor-state ring): one
                // block a request, addressed by its own kernels through LUT
                // column zero (pool/spec.rs's binding rule). Staged as a LUT
                // like every paged leaf, so a unified batch's grouping finds
                // it; padded or unadmitted rows keep the null page.
                LeafClass::PagedScratch { .. } => {
                    luts.push(LeafLut {
                        leaf: l.id,
                        rows: lut(l.id, LutCols::Scratch, &reqs, width),
                    });
                }
                _ => {}
            }
        }
        let sparse = self.sparse_luts(&reqs, width);
        let (checkpoint_tokens, checkpoint_rows) =
            self.checkpoint_tables(&reqs, &cache_lengths, Some(forward));
        StepMetadata {
            cache_lengths,
            lut_width: u32::try_from(width).expect("width"),
            luts,
            rows,
            sparse,
            checkpoint_tokens,
            checkpoint_rows,
            real_rows: reqs.iter().filter(|r| r.is_some()).count(),
        }
    }

    /// The in-forward checkpoint tables of a step's rows, `reqs` holding each
    /// row's request (`None` for padding) and `starts` its cache length: the
    /// rungs `stamp` scheduled inside `forward`. A row `stamp` skipped (a
    /// request not active) has none, even while an earlier forward's rungs
    /// are still pending.
    fn checkpoint_tables(
        &self,
        reqs: &[Option<&RequestKv>],
        starts: &[u32],
        forward: Option<u64>,
    ) -> (Vec<i32>, Vec<LeafRows>) {
        let slots = self.plan.checkpoint_slots() as usize;
        let leaves: Vec<(LeafId, u32, usize)> = (self.rec_groups.iter().flatten())
            .enumerate()
            .filter(|(_, leaf)| self.leaf_writes_checkpoints(**leaf))
            .map(|(at, leaf)| {
                let LeafClass::Recurrent {
                    rows: Some(RowTable { layers, .. }),
                    ..
                } = self.plan.leaf(*leaf).class
                else {
                    unreachable!("a checkpointing leaf is a row-addressed recurrent leaf")
                };
                (*leaf, layers, at)
            })
            .collect();
        if leaves.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let n = reqs.len();
        let mut tokens = vec![-1i32; n * slots];
        let mut tables: Vec<LeafRows> = (leaves.iter())
            .map(|&(leaf, layers, _)| {
                let null = self.plan.null_id(leaf);
                // By layer, not by chunk: an idle replica's step has no rows,
                // and its tables stay empty.
                let width = n * slots;
                let mut rows = vec![0u32; layers as usize * width];
                for layer in 0..layers {
                    let at = layer as usize * width;
                    rows[at..at + width].fill(row_id(null, layers, layer));
                }
                LeafRows { leaf, layers, rows }
            })
            .collect();
        for (b, r) in reqs.iter().enumerate() {
            let (Some(r), Some(forward)) = (*r, forward) else {
                continue;
            };
            let rungs = self.inside_rungs(r, forward);
            debug_assert!(rungs.len() <= slots, "more rungs than checkpoint slots");
            for (s, (depth, pages)) in rungs.iter().enumerate() {
                let offset = depth
                    .checked_sub(starts[b])
                    .filter(|t| *t > 0)
                    .expect("an in-forward rung lies past the row's start");
                tokens[b * slots + s] = i32::try_from(offset).expect("an offset fits i32");
                for (table, &(_, layers, at)) in tables.iter_mut().zip(&leaves) {
                    let Some(id) = pages[at] else { continue };
                    for layer in 0..layers {
                        table.rows[(layer as usize * n + b) * slots + s] =
                            row_id(id, layers, layer);
                    }
                }
            }
        }
        (tokens, tables)
    }

    /// Metadata for rows that hold no pages: each row has its cache length,
    /// and every lookup-table entry and row id is the null page, so the
    /// forward reads and writes only null pages. A stand-in cache's warmups
    /// run on it, so any shape fits a pool of the pinned huge pages.
    #[must_use]
    pub fn null_metadata(&self, cache_lengths: &[u32], pad_to: usize) -> StepMetadata {
        let n = pad_to.max(cache_lengths.len());
        let width = self.lut_width() as usize;
        let mut lengths = cache_lengths.to_vec();
        lengths.resize(n, 0);
        let checkpoint = self.checkpoint_tables(&vec![None; n], &lengths, None);
        let mut luts = Vec::new();
        let mut rows = Vec::new();
        for l in &self.plan.leaves {
            match l.class.binding() {
                LeafBinding::Paged { .. } => luts.push(LeafLut {
                    leaf: l.id,
                    rows: vec![self.plan.null_id(l.id).0; n * width],
                }),
                LeafBinding::RecurrentRows { layers, .. } => {
                    let mut table = vec![0u32; layers as usize * n];
                    for layer in 0..layers {
                        table[layer as usize * n..(layer as usize + 1) * n].fill(row_id(
                            self.plan.null_id(l.id),
                            layers,
                            layer,
                        ));
                    }
                    rows.push(LeafRows {
                        leaf: l.id,
                        layers,
                        rows: table,
                    });
                }
                LeafBinding::Unbound => {}
            }
        }
        StepMetadata {
            cache_lengths: lengths,
            lut_width: u32::try_from(width).expect("width"),
            luts,
            rows,
            // No row holds a request, so every host column is -1 and no hot
            // slot is leased; `None` for a plan without a sparse leaf.
            sparse: self.sparse_luts(&vec![None; n], width),
            checkpoint_tokens: checkpoint.0,
            checkpoint_rows: checkpoint.1,
            real_rows: cache_lengths.len(),
        }
    }

    /// The sparse leaf's host table per row, `-1` filled, and an all-zero hot
    /// table; `None` for a plan without a sparse leaf.
    #[allow(clippy::similar_names)] // The plan names the two tables host and hot.
    fn sparse_luts(&self, reqs: &[Option<&RequestKv>], width: usize) -> Option<SparseLuts> {
        self.sparse_leaf()?;
        let hot_width = usize::try_from(self.hot_pages).unwrap_or(usize::MAX) + 1;
        let mut host = vec![-1i32; reqs.len() * width];
        let mut hot = vec![0u32; reqs.len() * hot_width];
        for (b, r) in reqs.iter().enumerate() {
            let Some(state) = r.and_then(|r| r.sparse.as_ref()) else {
                continue;
            };
            let cols = state.host.len().min(width);
            host[b * width..b * width + cols].copy_from_slice(&state.host[..cols]);
            // A request that has not released a page stays all-zero, so the
            // resolve kernel skips it even after it leases a hot region.
            if state.released_through > 0 {
                let slots = state.hot.len().min(hot_width);
                for (slot, id) in state.hot[..slots].iter().enumerate() {
                    hot[b * hot_width + slot] = id.0;
                }
            }
        }
        Some(SparseLuts {
            host,
            hot,
            host_width: width,
            hot_width,
        })
    }

    /// The page a request's row table points at for a recurrent or scratch
    /// leaf: the live page, or the scratch page.
    fn row_page(&self, r: &RequestKv, leaf: LeafId) -> LittleId {
        if self.plan.leaf(leaf).class.kind() == LeafKind::Scratch {
            r.slots[leaf.index()]
                .pages
                .first()
                .copied()
                .unwrap_or(LittleId::NULL)
        } else {
            let (g, pos) = self.rec_slot(leaf);
            r.rec[g].live.get(pos).copied().unwrap_or(LittleId::NULL)
        }
    }
}
