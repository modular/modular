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
//! The pool's image index: an image's content key to the entry holding its
//! encoder rows in the `Embedding` leaf.
//!
//! The rows are shared across requests, so the entry, not a request slot,
//! owns the pages once they are written: every cached page links back
//! through [`LittleMeta::image`](super::slab::LittleMeta::image), so its last
//! release keeps it cached and the entry can drop a whole image at once.

use std::collections::HashMap;

use smallvec::SmallVec;

use super::{
    Demand, Engine,
    spec::{LeafId, LeafKind, LittleId, ReqId},
};

/// An entry of the pool's [`ImageIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageIdx(pub u32);

/// One image's rows in the Embedding leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageEntry {
    pub key: i64,
    pub leaf: LeafId,
    pub pages: SmallVec<[LittleId; 4]>,
    /// The image's embedding rows.
    pub rows: u32,
    /// The executor has written the rows; until then the pages are held
    /// by the requests that allocated or claimed them and have no link.
    pub ready: bool,
    /// Requests holding the entry.
    pub holders: u32,
}

/// The images a request holds, as [`Engine::image_claim`] and
/// [`Engine::image_alloc`] hand them out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageHold {
    pub idx: ImageIdx,
    pub pages: SmallVec<[LittleId; 4]>,
    pub ready: bool,
}

/// Content key to entry, sized once so the hot path never rehashes.
#[derive(Debug, Clone, Default)]
pub struct ImageIndex {
    by_key: HashMap<i64, ImageIdx>,
    entries: Vec<Option<ImageEntry>>,
    free: Vec<u32>,
}

impl ImageIndex {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An index sized for `entries` up front (the Embedding leaf's little
    /// pages), so claiming never rehashes or regrows on the hot path.
    #[must_use]
    pub fn with_capacity(entries: usize) -> Self {
        Self {
            by_key: HashMap::with_capacity(entries),
            entries: Vec::with_capacity(entries),
            free: Vec::with_capacity(entries),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    #[must_use]
    pub fn get(&self, key: i64) -> Option<ImageIdx> {
        self.by_key.get(&key).copied()
    }

    #[must_use]
    pub fn entry(&self, idx: ImageIdx) -> &ImageEntry {
        self.entries[idx.0 as usize]
            .as_ref()
            .expect("live image entry")
    }

    pub fn entry_mut(&mut self, idx: ImageIdx) -> &mut ImageEntry {
        self.entries[idx.0 as usize]
            .as_mut()
            .expect("live image entry")
    }

    /// Index `entry` under its key, reusing a freed slot.
    ///
    /// # Panics
    /// If the key is already indexed.
    pub fn insert(&mut self, entry: ImageEntry) -> ImageIdx {
        let key = entry.key;
        assert!(
            !self.by_key.contains_key(&key),
            "image key {key} already indexed"
        );
        let idx = if let Some(slot) = self.free.pop() {
            self.entries[slot as usize] = Some(entry);
            ImageIdx(slot)
        } else {
            self.entries.push(Some(entry));
            ImageIdx(u32::try_from(self.entries.len() - 1).expect("entry count fits u32"))
        };
        self.by_key.insert(key, idx);
        idx
    }

    /// Take the entry out, freeing its slot and its key.
    ///
    /// # Panics
    /// If `idx` is not a live entry.
    pub fn remove(&mut self, idx: ImageIdx) -> ImageEntry {
        let entry = self.entries[idx.0 as usize]
            .take()
            .expect("live image entry");
        assert_eq!(self.by_key.remove(&entry.key), Some(idx));
        self.free.push(idx.0);
        entry
    }

    pub fn iter(&self) -> impl Iterator<Item = (ImageIdx, &ImageEntry)> {
        self.entries.iter().enumerate().filter_map(|(i, e)| {
            e.as_ref()
                .map(|e| (ImageIdx(u32::try_from(i).expect("entry count fits u32")), e))
        })
    }
}

impl Engine {
    /// The plan's Embedding leaf, the only one image pages come from.
    pub(super) fn embedding_leaf(&self) -> Option<LeafId> {
        self.plan
            .leaves
            .iter()
            .find(|l| l.class.kind() == LeafKind::Embedding)
            .map(|l| l.id)
    }

    /// The request's hold on the image: one reference on each of its pages
    /// and one holder on the entry more. A request that already holds the
    /// key gets its hold back unchanged, so a chunked prefill can ask once
    /// per chunk. `None` when the key is not indexed with exactly these rows.
    ///
    /// # Panics
    /// If the engine does not hold the request.
    pub fn image_claim(&mut self, req: ReqId, key: i64, rows: u32) -> Option<ImageHold> {
        assert!(
            self.reqs.contains_key(&req),
            "image claim by request {req:?} the engine does not hold"
        );
        let idx = self
            .images
            .get(key)
            .filter(|&idx| self.images.entry(idx).rows == rows)?;
        let (leaf, pages) = {
            let r = self.reqs.get(&req).expect("checked above");
            if let Some((_, _, pages)) = r.images.iter().find(|(i, _, _)| *i == idx) {
                return Some(ImageHold {
                    idx,
                    pages: pages.clone(),
                    ready: self.images.entry(idx).ready,
                });
            }
            let entry = self.images.entry(idx);
            (entry.leaf, entry.pages.clone())
        };
        for id in &pages {
            self.claim_page(leaf, *id);
        }
        self.images.entry_mut(idx).holders += 1;
        self.reqs
            .get_mut(&req)
            .expect("checked above")
            .images
            .push((idx, leaf, pages.clone()));
        Some(ImageHold {
            idx,
            pages,
            ready: self.images.entry(idx).ready,
        })
    }

    /// Allocate the image's own pages: `pages` pages of the Embedding leaf
    /// for `rows` rows no executor has written yet, held by the request
    /// alone until [`Engine::image_ready`]. Call it after the step's last
    /// growth, since it spends shared units the step's grant may have
    /// counted. `None` without an Embedding leaf, when the pages do not fit
    /// (the pages it managed to take are released), or when the key is
    /// already indexed. A claim of the same rows would have found that key,
    /// so the entry holds other rows and the image takes the host path.
    ///
    /// # Panics
    /// If the engine does not hold the request.
    pub fn image_alloc(
        &mut self,
        req: ReqId,
        key: i64,
        rows: u32,
        pages: u32,
    ) -> Option<ImageHold> {
        assert!(
            self.reqs.contains_key(&req),
            "image alloc by request {req:?} the engine does not hold"
        );
        if self.images.get(key).is_some() {
            return None;
        }
        let leaf = self.embedding_leaf()?;
        let mut demand = Demand::zeros(self.plan.leaves.len());
        demand.add(leaf, pages);
        let mut grant = self.plan_demand(&demand, &[])?;
        let mut taken = SmallVec::<[LittleId; 4]>::new();
        for _ in 0..pages {
            if let Ok(id) = self.alloc_granted(leaf, &mut grant) {
                // The executor writes every row it later reads, so the
                // page needs no zero of its own.
                let _ = self.pool.take_stale(leaf, id);
                taken.push(id);
            } else {
                for id in taken {
                    self.release_page(leaf, id);
                }
                return None;
            }
        }
        let idx = self.images.insert(ImageEntry {
            key,
            leaf,
            pages: taken.clone(),
            rows,
            ready: false,
            holders: 1,
        });
        self.reqs
            .get_mut(&req)
            .expect("checked above")
            .images
            .push((idx, leaf, taken.clone()));
        Some(ImageHold {
            idx,
            pages: taken,
            ready: false,
        })
    }

    /// The executor has written the image's rows: link its pages, so their
    /// last release caches them. A missing key, or one already ready, is a
    /// no-op.
    pub fn image_ready(&mut self, key: i64) {
        let Some(idx) = self.images.get(key) else {
            return;
        };
        if self.images.entry(idx).ready {
            return;
        }
        let (leaf, pages) = {
            let entry = self.images.entry_mut(idx);
            entry.ready = true;
            (entry.leaf, entry.pages.clone())
        };
        for id in pages {
            self.pool.meta_mut(leaf, id).image = Some(idx);
        }
    }

    /// Drop the request's hold on the image: one holder and one reference on
    /// each of its pages fewer. A pending entry left with no holders leaves
    /// the index, and its pages, with no link, free; a ready entry's pages
    /// cache through theirs. A request that does not hold the key, or an
    /// unindexed key, is a no-op.
    ///
    /// # Panics
    /// If the engine does not hold the request.
    pub fn image_release(&mut self, req: ReqId, key: i64) {
        assert!(
            self.reqs.contains_key(&req),
            "image release by request {req:?} the engine does not hold"
        );
        let Some(idx) = self.images.get(key) else {
            return;
        };
        let pos = self
            .reqs
            .get(&req)
            .expect("checked above")
            .images
            .iter()
            .position(|(i, _, _)| *i == idx);
        let Some(pos) = pos else {
            return;
        };
        let (_, leaf, pages) = self
            .reqs
            .get_mut(&req)
            .expect("checked above")
            .images
            .remove(pos);
        let unindexed = {
            let entry = self.images.entry_mut(idx);
            entry.holders -= 1;
            !entry.ready && entry.holders == 0
        };
        if unindexed {
            self.images.remove(idx);
        }
        for id in pages {
            self.release_page(leaf, id);
        }
    }

    /// Release, through [`Engine::image_release`], every image the request
    /// holds whose key is not in `keep`: a chunked prefill drops the images
    /// its remaining tokens no longer name, the way the host cache's
    /// `retain_request_keys` does.
    ///
    /// # Panics
    /// If the engine does not hold the request.
    pub fn image_retain(&mut self, req: ReqId, keep: &[i64]) {
        assert!(
            self.reqs.contains_key(&req),
            "image retain by request {req:?} the engine does not hold"
        );
        let held: SmallVec<[i64; 4]> = self
            .reqs
            .get(&req)
            .expect("checked above")
            .images
            .iter()
            .map(|(idx, _, _)| self.images.entry(*idx).key)
            .collect();
        for key in held {
            if !keep.contains(&key) {
                self.image_release(req, key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: i64) -> ImageEntry {
        ImageEntry {
            key,
            leaf: LeafId(0),
            pages: SmallVec::from_slice(&[LittleId(1), LittleId(2)]),
            rows: 8,
            ready: true,
            holders: 1,
        }
    }

    #[test]
    fn insert_then_get() {
        let mut index = ImageIndex::with_capacity(4);
        let idx = index.insert(entry(7));
        assert_eq!(index.get(7), Some(idx));
        assert_eq!(index.entry(idx).key, 7);
        assert_eq!(index.len(), 1);
        assert_eq!(
            index.iter().collect::<Vec<_>>(),
            vec![(idx, index.entry(idx))]
        );
    }

    #[test]
    fn remove_frees_the_key() {
        let mut index = ImageIndex::new();
        let idx = index.insert(entry(7));
        assert_eq!(index.remove(idx).key, 7);
        assert_eq!(index.get(7), None);
        assert!(index.is_empty());
    }

    #[test]
    fn a_removed_slot_is_reused() {
        let mut index = ImageIndex::new();
        let first = index.insert(entry(7));
        index.remove(first);
        assert_eq!(index.insert(entry(9)), first);
        assert_eq!(index.get(9), Some(first));
        assert_eq!(index.entry(first).key, 9);
    }

    #[test]
    #[should_panic(expected = "already indexed")]
    fn a_duplicate_key_panics() {
        let mut index = ImageIndex::new();
        index.insert(entry(7));
        index.insert(entry(7));
    }
}
