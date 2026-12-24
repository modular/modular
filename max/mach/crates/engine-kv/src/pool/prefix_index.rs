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
//! Flat prefix-hash index. Chained hashes identify context; each entry also
//! links to the entry of the previous page when it was published and to its
//! own children, so a lost prefix can demote what descends from it. Entries
//! survive only while they hold resident pages; an orphaned child is linked
//! again when its parent is published again, through the child's own lookup.

use std::{
    cell::RefCell,
    collections::{HashMap, hash_map::RandomState},
    hash::{BuildHasher, Hasher},
};

use page_hash::PageKey;
use smallvec::SmallVec;

use super::spec::{LeafId, LittleId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeIdx(pub u32);

#[derive(Debug, Clone)]
pub struct Node {
    pub key: PageKey,
    pub depth: u32,
    local: SmallVec<[(LeafId, LittleId); 4]>,
    /// The previous page's entry and its slot generation when this one was
    /// published: a reused slot is not the parent.
    parent: Option<(NodeIdx, u32)>,
    first_child: Option<NodeIdx>,
    /// Siblings under the same parent.
    prev: Option<NodeIdx>,
    next: Option<NodeIdx>,
    /// Links in the LRU of leaf blocks while this entry has no children.
    lru: Option<(Option<NodeIdx>, Option<NodeIdx>)>,
    /// A lost prefix's demotion reached this entry. A later loss above skips
    /// it while its pages are all still `Dead`, so evicting a long chain page
    /// by page demotes each entry once. A page attached here, or a new child,
    /// clears it here and up the ancestors.
    pub swept: bool,
    /// The placement key of the request that published this entry, which
    /// every save of its pages carries, an eviction save included. The first
    /// publisher's, since dKV keeps the first writer's copy of a block.
    pub placement_key: u64,
    /// Tokens of an exact-end tail entry (see `tail.rs`); 0 for a full page.
    pub tail: u16,
    /// A tail's content hash (its key is its parent's tail slot, so one probe
    /// finds it); 0 for a full page.
    pub tail_check: u64,
}
impl Node {
    /// The node's resident pages, by leaf.
    #[must_use]
    pub fn local(&self) -> &[(LeafId, LittleId)] {
        &self.local
    }
    #[must_use]
    pub fn local_page(&self, leaf: LeafId) -> Option<LittleId> {
        self.local
            .iter()
            .find(|(l, _)| *l == leaf)
            .map(|(_, id)| *id)
    }
}
#[derive(Debug, Default)]
pub struct PrefixIndex {
    nodes: Vec<Option<Node>>,
    free: Vec<u32>,
    by_key: HashMap<PageKey, NodeIdx, KeyHashState>,
    /// Per slot, bumped each time its entry is removed.
    gens: Vec<u32>,
    /// Intrusive LRU of leaf blocks (entries without children), oldest first.
    lru_head: Option<NodeIdx>,
    lru_tail: Option<NodeIdx>,
    /// Entry accesses, for the scaling tests.
    #[cfg(test)]
    ops: std::cell::Cell<usize>,
    /// Whether local presence changes are recorded
    /// ([`PrefixIndex::watch_residency`]): on while a consumer caches hits
    /// over this index, off otherwise, so an index nothing watches records
    /// nothing.
    residency_watched: bool,
    /// The local presence changes since the consumer last took them, one per
    /// attach or detach of a chain page.
    residency_log: Vec<ResidencyChange>,
}

/// A prefix entry whose local presence changed, for a consumer that caches
/// per-request hits: the entry's 0-based page index in a prompt's `keys[]`
/// and its chained page key, so the consumer marks dirty the hits whose walks
/// read `keys[page_index] == key`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyChange {
    pub page_index: u32,
    pub key: PageKey,
}

impl Clone for PrefixIndex {
    fn clone(&self) -> Self {
        let mut free = self.free.clone();
        free.reserve(self.nodes.len() - free.len());
        Self {
            nodes: self.nodes.clone(),
            free,
            by_key: self.by_key.clone(),
            gens: self.gens.clone(),
            lru_head: self.lru_head,
            lru_tail: self.lru_tail,
            residency_watched: self.residency_watched,
            residency_log: self.residency_log.clone(),
            #[cfg(test)]
            ops: self.ops.clone(),
        }
    }
}

/// The prefix index's hasher. A `PageKey` is already a well-mixed chained
/// hash, and a queued request's path walk looks up every one of its pages
/// every tick, so `SipHash`'s cost per lookup dominated that walk. This is a
/// seeded folded multiply (foldhash's mixing step) over the key's words: one
/// multiply per word, with a per-index random seed so the table layout is not
/// predictable from the keys.
#[derive(Debug, Clone)]
pub struct KeyHashState {
    seed: u64,
}

impl Default for KeyHashState {
    fn default() -> Self {
        Self {
            seed: RandomState::new().hash_one(0x6a09_e667_f3bc_c908_u64) | 1,
        }
    }
}

impl BuildHasher for KeyHashState {
    type Hasher = KeyHasher;

    fn build_hasher(&self) -> KeyHasher {
        KeyHasher { h: self.seed }
    }
}

/// See [`KeyHashState`].
#[derive(Debug, Clone)]
pub struct KeyHasher {
    h: u64,
}

impl KeyHasher {
    const MUL: u64 = 0x9e37_79b9_7f4a_7c15;

    #[allow(clippy::cast_possible_truncation)]
    fn mix(&mut self, word: u64) {
        let p = u128::from(self.h ^ word) * u128::from(Self::MUL);
        self.h = (p as u64) ^ ((p >> 64) as u64);
    }
}

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.mix(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, x: u64) {
        self.mix(x);
    }

    #[allow(clippy::cast_possible_truncation)]
    fn write_u128(&mut self, x: u128) {
        self.mix(x as u64);
        self.mix((x >> 64) as u64);
    }

    fn finish(&self) -> u64 {
        self.h
    }
}

impl PrefixIndex {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An index sized for `entries` up front (the pool's little pages), so
    /// publishing never rehashes or regrows on the hot path.
    #[must_use]
    pub fn with_capacity(entries: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(entries),
            free: Vec::with_capacity(entries),
            by_key: HashMap::with_capacity_and_hasher(entries, KeyHashState::default()),
            gens: Vec::with_capacity(entries),
            ..Self::default()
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
    pub fn lookup(&self, key: PageKey) -> Option<NodeIdx> {
        self.count_op();
        self.by_key.get(&key).copied()
    }
    #[must_use]
    pub fn node(&self, idx: NodeIdx) -> &Node {
        self.count_op();
        self.nodes[idx.0 as usize].as_ref().expect("live entry")
    }
    fn node_mut(&mut self, idx: NodeIdx) -> &mut Node {
        self.count_op();
        self.nodes[idx.0 as usize].as_mut().expect("live entry")
    }
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    fn count_op(&self) {
        #[cfg(test)]
        self.ops.set(self.ops.get() + 1);
    }
    /// Entry lookups and accesses so far.
    #[cfg(test)]
    #[must_use]
    pub fn ops(&self) -> usize {
        self.ops.get()
    }
    pub fn iter(&self) -> impl Iterator<Item = (NodeIdx, &Node)> {
        self.nodes.iter().enumerate().filter_map(|(i, n)| {
            n.as_ref()
                .map(|n| (NodeIdx(u32::try_from(i).expect("entry count")), n))
        })
    }
    #[cfg(test)]
    pub fn get_or_insert(&mut self, key: PageKey, depth: u32) -> NodeIdx {
        self.get_or_insert_under(key, depth, None, 0)
    }

    /// Find the entry for `key`, or insert one under `parent` that records
    /// `placement_key`. An entry that already exists keeps its own key.
    pub fn get_or_insert_under(
        &mut self,
        key: PageKey,
        depth: u32,
        parent: Option<NodeIdx>,
        placement_key: u64,
    ) -> NodeIdx {
        if let Some(idx) = self.lookup(key) {
            debug_assert_eq!(self.node(idx).depth, depth);
            // A child orphaned when its parent's entry went is linked under
            // the parent published again.
            if let Some(p) = parent
                && self.parent(idx).is_none()
            {
                self.link_child(p, idx);
            }
            return idx;
        }
        let node = Node {
            key,
            depth,
            local: SmallVec::new(),
            parent: None,
            first_child: None,
            prev: None,
            next: None,
            lru: None,
            swept: false,
            placement_key,
            tail: 0,
            tail_check: 0,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot as usize] = Some(node);
            NodeIdx(slot)
        } else {
            self.nodes.push(Some(node));
            self.gens.push(0);
            self.free
                .reserve(self.nodes.len().saturating_sub(self.free.len()));
            NodeIdx(u32::try_from(self.nodes.len() - 1).expect("entry count"))
        };
        self.by_key.insert(key, idx);
        if let Some(p) = parent {
            self.link_child(p, idx);
        }
        idx
    }

    /// Insert a new exact-end tail entry of `len` tokens under `parent`, keyed
    /// for placement by `placement_key`, the request publishing it.
    pub fn insert_tail(
        &mut self,
        key: PageKey,
        depth: u32,
        parent: NodeIdx,
        len: u16,
        check: u64,
        placement_key: u64,
    ) -> NodeIdx {
        debug_assert!(self.lookup(key).is_none());
        let idx = self.get_or_insert_under(key, depth, Some(parent), placement_key);
        let node = self.node_mut(idx);
        (node.tail, node.tail_check) = (len, check);
        idx
    }

    /// Link `idx`, which has no live parent, as the first child of `p`,
    /// taking it out of the chain of orphans it may be in.
    fn link_child(&mut self, p: NodeIdx, idx: NodeIdx) {
        self.unsweep(p);
        let (prev, next) = (self.node(idx).prev, self.node(idx).next);
        if let Some(n) = prev {
            self.node_mut(n).next = next;
        }
        if let Some(n) = next {
            self.node_mut(n).prev = prev;
        }
        let next = self.node(p).first_child;
        let generation = self.gens[p.0 as usize];
        let node = self.node_mut(idx);
        node.parent = Some((p, generation));
        (node.prev, node.next) = (None, next);
        if let Some(n) = next {
            self.node_mut(n).prev = Some(idx);
        }
        self.node_mut(p).first_child = Some(idx);
        self.lru_remove(p);
    }

    /// The slot generation of `idx`, to recognize it later.
    #[must_use]
    pub fn generation(&self, idx: NodeIdx) -> u32 {
        self.gens[idx.0 as usize]
    }

    /// Whether `idx` still names the entry it named at `generation`.
    #[must_use]
    pub fn is_live(&self, idx: NodeIdx, generation: u32) -> bool {
        self.gens.get(idx.0 as usize) == Some(&generation) && self.nodes[idx.0 as usize].is_some()
    }

    /// Whether `idx` has no live child entry.
    #[must_use]
    pub fn is_leaf(&self, idx: NodeIdx) -> bool {
        self.node(idx).first_child.is_none()
    }

    /// Whether `idx` is linked in the leaf-block LRU.
    #[must_use]
    pub fn in_lru(&self, idx: NodeIdx) -> bool {
        self.node(idx).lru.is_some()
    }

    /// The leaf-block LRU, oldest first.
    #[cfg(test)]
    #[must_use]
    pub fn lru_order(&self) -> Vec<NodeIdx> {
        std::iter::successors(self.lru_head, |n| self.node(*n).lru.and_then(|l| l.1)).collect()
    }

    /// The least recently released leaf block.
    #[must_use]
    pub fn lru_first(&self) -> Option<NodeIdx> {
        self.lru_head
    }

    /// Move leaf block `idx` to the tail of the LRU.
    pub fn lru_push_back(&mut self, idx: NodeIdx) {
        self.lru_remove(idx);
        let tail = self.lru_tail;
        self.node_mut(idx).lru = Some((tail, None));
        match tail {
            Some(t) => self.node_mut(t).lru.as_mut().expect("linked").1 = Some(idx),
            None => self.lru_head = Some(idx),
        }
        self.lru_tail = Some(idx);
    }

    /// Move leaf block `idx` to the head of the LRU.
    pub fn lru_push_front(&mut self, idx: NodeIdx) {
        self.lru_remove(idx);
        let head = self.lru_head;
        self.node_mut(idx).lru = Some((None, head));
        match head {
            Some(h) => self.node_mut(h).lru.as_mut().expect("linked").0 = Some(idx),
            None => self.lru_tail = Some(idx),
        }
        self.lru_head = Some(idx);
    }

    /// Unlink `idx` from the LRU if it is there.
    pub fn lru_remove(&mut self, idx: NodeIdx) {
        let Some((prev, next)) = self.node_mut(idx).lru.take() else {
            return;
        };
        match prev {
            Some(p) => self.node_mut(p).lru.as_mut().expect("linked").1 = next,
            None => self.lru_head = next,
        }
        match next {
            Some(n) => self.node_mut(n).lru.as_mut().expect("linked").0 = prev,
            None => self.lru_tail = prev,
        }
    }

    /// The live entry `idx` was published under, if any.
    #[must_use]
    pub fn parent(&self, idx: NodeIdx) -> Option<NodeIdx> {
        self.node(idx)
            .parent
            .filter(|(p, generation)| self.is_live(*p, *generation))
            .map(|(p, _)| p)
    }

    /// Mark `idx` [`Node::swept`]; false if a demotion already reached it.
    pub fn sweep(&mut self, idx: NodeIdx) -> bool {
        !std::mem::replace(&mut self.node_mut(idx).swept, true)
    }

    /// Clear [`Node::swept`] at `idx` and up its ancestors, to the first
    /// entry not marked: one still queued for demotion covers what is below.
    pub fn unsweep(&mut self, idx: NodeIdx) {
        let mut cur = Some(idx);
        while let Some(i) = cur.filter(|i| self.node(*i).swept) {
            self.node_mut(i).swept = false;
            cur = self.parent(i);
        }
    }

    /// The first entry published under `idx`.
    #[must_use]
    pub fn first_child(&self, idx: NodeIdx) -> Option<NodeIdx> {
        self.node(idx).first_child
    }

    /// The next entry published under the same parent as `idx`; orphans
    /// stay chained after their parent goes.
    #[must_use]
    pub fn next_sibling(&self, idx: NodeIdx) -> Option<NodeIdx> {
        self.node(idx).next
    }

    /// The entries published under `idx`.
    pub fn children(&self, idx: NodeIdx) -> impl Iterator<Item = NodeIdx> + '_ {
        std::iter::successors(self.node(idx).first_child, |c| self.node(*c).next)
    }
    /// The children that are full pages, not exact-end tails: what a branch
    /// point is made of. A parent has at most one tail (its tail slot), so
    /// this skips at most one entry and `take(2)` stays O(1).
    pub fn page_children(&self, idx: NodeIdx) -> impl Iterator<Item = NodeIdx> + '_ {
        self.children(idx).filter(|c| self.node(*c).tail == 0)
    }
    pub fn attach(&mut self, idx: NodeIdx, leaf: LeafId, id: LittleId) {
        self.unsweep(idx);
        debug_assert!(self.node(idx).local_page(leaf).is_none());
        self.node_mut(idx).local.push((leaf, id));
        self.log_residency(idx);
    }
    /// Point `idx`'s page of `leaf` at `id` instead, in place: a moved page.
    pub fn replace_local(&mut self, idx: NodeIdx, leaf: LeafId, id: LittleId) {
        let node = self.node_mut(idx);
        let slot = node
            .local
            .iter_mut()
            .find(|(l, _)| *l == leaf)
            .expect("the entry holds a page of the leaf");
        slot.1 = id;
    }
    pub fn detach(&mut self, idx: NodeIdx, leaf: LeafId) -> Option<LittleId> {
        let node = self.node_mut(idx);
        let pos = node.local.iter().position(|(l, _)| *l == leaf)?;
        let (_, id) = node.local.swap_remove(pos);
        self.log_residency(idx);
        self.prune(idx);
        Some(id)
    }

    /// Record that `idx`'s local presence changed, while a consumer watches.
    fn log_residency(&mut self, idx: NodeIdx) {
        if !self.residency_watched {
            return;
        }
        let node = self.node(idx);
        // No consumer walks a tail's slot key, so a tail's presence change
        // moves nothing.
        if node.tail != 0 {
            return;
        }
        debug_assert!(node.depth >= 1, "a chain page's depth is 1-based");
        let change = ResidencyChange {
            page_index: node.depth - 1,
            key: node.key,
        };
        self.residency_log.push(change);
    }

    /// Record local presence changes from now on (`on`), or stop and forget
    /// the ones recorded.
    pub fn watch_residency(&mut self, on: bool) {
        self.residency_watched = on;
        if !on {
            self.residency_log.clear();
        }
    }

    /// Move the local presence changes recorded since the last take to the
    /// end of `out`.
    pub fn take_residency_changes(&mut self, out: &mut Vec<ResidencyChange>) {
        out.append(&mut self.residency_log);
    }

    /// Remove `idx` once it holds no page: O(1). Its children keep a stale
    /// parent link, and their sibling chain, until the parent is published
    /// again ([`PrefixIndex::get_or_insert_under`]). A parent left childless
    /// goes to the head of the leaf-block LRU, so a branch is cut depth-first.
    pub fn prune(&mut self, idx: NodeIdx) {
        let node = self.node(idx);
        if !node.local.is_empty() {
            return;
        }
        let (key, parent, prev, next) = (node.key, node.parent, node.prev, node.next);
        if let Some(n) = next {
            self.node_mut(n).prev = prev;
        }
        let mut leafed = None;
        match prev {
            Some(p) => self.node_mut(p).next = next,
            None => {
                if let Some((p, generation)) = parent
                    && self.is_live(p, generation)
                {
                    self.node_mut(p).first_child = next;
                    leafed = next.is_none().then_some(p);
                }
            }
        }
        self.lru_remove(idx);
        self.nodes[idx.0 as usize] = None;
        self.gens[idx.0 as usize] += 1;
        self.by_key.remove(&key);
        self.free.push(idx.0);
        if let Some(p) = leafed
            && !self.node(p).local.is_empty()
        {
            self.lru_push_front(p);
        }
    }
    /// Preserve page positions, including holes needed by SWA and recurrent hits.
    #[must_use]
    pub fn path(&self, keys: &[PageKey]) -> Vec<Option<NodeIdx>> {
        keys.iter().map(|key| self.lookup(*key)).collect()
    }
    /// [`Self::path`] looked up as it is read.
    #[must_use]
    pub fn lazy_path<'a>(&'a self, keys: &'a [PageKey]) -> LazyPath<'a> {
        LazyPath {
            index: self,
            keys,
            nodes: RefCell::new(Vec::new()),
        }
    }
    /// [`Self::path`] read a page at a time: each read looks up that page's
    /// own key, so reading a few deep pages costs those lookups alone.
    #[must_use]
    pub fn keyed_path<'a>(&'a self, keys: &'a [PageKey]) -> KeyedPath<'a> {
        KeyedPath { index: self, keys }
    }
}

/// A [`PrefixIndex::keyed_path`].
pub struct KeyedPath<'a> {
    index: &'a PrefixIndex,
    keys: &'a [PageKey],
}

impl ChainPath for KeyedPath<'_> {
    fn node(&self, p: u32) -> Option<NodeIdx> {
        self.keys
            .get(p as usize)
            .and_then(|key| self.index.lookup(*key))
    }
}

/// The entries of a run of chained page keys, by page.
pub trait ChainPath {
    /// The entry of page `p`; `None` past the run or for an unpublished key.
    fn node(&self, p: u32) -> Option<NodeIdx>;
}

impl ChainPath for [Option<NodeIdx>] {
    fn node(&self, p: u32) -> Option<NodeIdx> {
        self.get(p as usize).copied().flatten()
    }
}

impl ChainPath for Vec<Option<NodeIdx>> {
    fn node(&self, p: u32) -> Option<NodeIdx> {
        self.as_slice().node(p)
    }
}

/// A [`PrefixIndex::path`] that looks up each key only when a page at or past
/// it is read. When a full-attention leaf bounds the hit, the hit reads pages
/// in order and stops at the first one that leaf rejects, so a queued prompt
/// priced every tick pays for its hit depth, not for its length. A rule set
/// of only window and recurrent leaves still reads every page below the cap.
pub struct LazyPath<'a> {
    index: &'a PrefixIndex,
    keys: &'a [PageKey],
    nodes: RefCell<Vec<Option<NodeIdx>>>,
}

impl LazyPath<'_> {
    /// Keys looked up so far: the pages a walk read, for a consumer that
    /// caches the answer until a page it read changes.
    #[must_use]
    pub fn resolved(&self) -> usize {
        self.nodes.borrow().len()
    }
}

impl ChainPath for LazyPath<'_> {
    fn node(&self, p: u32) -> Option<NodeIdx> {
        let p = p as usize;
        if p >= self.keys.len() {
            return None;
        }
        let mut nodes = self.nodes.borrow_mut();
        while nodes.len() <= p {
            let key = self.keys[nodes.len()];
            nodes.push(self.index.lookup(key));
        }
        nodes[p]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_lazy_path_reads_as_the_path_and_resolves_only_what_was_read() {
        let mut c = PrefixIndex::new();
        let keys: Vec<PageKey> = (1..=6).map(PageKey::from).collect();
        for (i, key) in keys.iter().enumerate().filter(|(i, _)| *i != 3) {
            let n = c.get_or_insert(*key, u32::try_from(i + 1).expect("depth"));
            c.attach(n, LeafId(0), LittleId(u32::try_from(i).expect("id")));
        }
        let eager = c.path(&keys);
        let lazy = c.lazy_path(&keys);
        assert_eq!(lazy.node(2), eager.node(2));
        assert_eq!(lazy.resolved(), 3, "pages 0 to 2");
        for p in 0..8 {
            assert_eq!(lazy.node(p), eager.node(p), "page {p}");
        }
        assert_eq!(lazy.resolved(), keys.len(), "never past the run");
    }

    #[test]
    fn sparse_entries_survive_independently_and_reuse_slots() {
        let mut c = PrefixIndex::new();
        let a = c.get_or_insert(PageKey::from(1), 1);
        let b = c.get_or_insert(PageKey::from(2), 1024);
        c.attach(a, LeafId(0), LittleId(1));
        c.attach(b, LeafId(1), LittleId(1));
        c.detach(a, LeafId(0));
        assert_eq!(c.len(), 1);
        assert_eq!(
            c.path(&[PageKey::from(1), PageKey::from(2)]),
            vec![None, Some(b)]
        );
        let reused = c.get_or_insert(PageKey::from(3), 3);
        assert_eq!(a, reused);
        c.attach(reused, LeafId(0), LittleId(2));
        assert_eq!(c.lookup(PageKey::from(3)), Some(reused));
    }

    #[test]
    fn a_swept_entry_stays_swept_until_a_page_lands_at_or_below_it() {
        let mut c = PrefixIndex::new();
        let k = PageKey::from;
        let root = c.get_or_insert(k(1), 1);
        let mid = c.get_or_insert_under(k(2), 2, Some(root), 0);
        let deep = c.get_or_insert_under(k(3), 3, Some(mid), 0);
        for (n, id) in [(root, 1), (mid, 2), (deep, 3)] {
            c.attach(n, LeafId(0), LittleId(id));
        }
        assert!(c.sweep(mid) && c.sweep(deep));
        assert!(!c.sweep(mid), "a second demotion skips it");
        // A child published under the swept chain clears the marks above it.
        let tail = c.get_or_insert_under(k(4), 4, Some(deep), 0);
        assert!(!c.node(deep).swept && !c.node(mid).swept);
        assert!(c.sweep(mid) && c.sweep(deep) && c.sweep(tail));
        // So does a page attached at a swept entry, but not below it.
        c.attach(mid, LeafId(1), LittleId(5));
        assert!(!c.node(mid).swept && c.node(deep).swept);
    }

    /// An entry that loses its last page goes even with children; they are
    /// linked again under the parent once it is published again.
    #[test]
    fn an_orphan_is_relinked_under_its_republished_parent() {
        let mut c = PrefixIndex::new();
        let k = PageKey::from;
        let root = c.get_or_insert(k(1), 1);
        let mid = c.get_or_insert_under(k(2), 2, Some(root), 0);
        let deep = c.get_or_insert_under(k(3), 3, Some(mid), 0);
        for (n, id) in [(root, 1), (mid, 2), (deep, 3)] {
            c.attach(n, LeafId(0), LittleId(id));
        }
        c.detach(mid, LeafId(0));
        assert_eq!(c.lookup(k(2)), None);
        assert_eq!(c.parent(deep), None);
        let again = c.get_or_insert_under(k(2), 2, Some(root), 0);
        c.attach(again, LeafId(0), LittleId(4));
        assert_eq!(c.get_or_insert_under(k(3), 3, Some(again), 0), deep);
        assert_eq!(c.children(again).collect::<Vec<_>>(), vec![deep]);
        assert_eq!(c.parent(deep), Some(again));
        assert!(!c.is_leaf(again));
        // Its last child gone, the parent is the next leaf block.
        c.detach(deep, LeafId(0));
        assert!(c.is_leaf(again));
        assert_eq!(c.lru_order(), vec![again]);
    }

    fn drained(c: &mut PrefixIndex) -> Vec<ResidencyChange> {
        let mut out = Vec::new();
        c.take_residency_changes(&mut out);
        out
    }

    fn change(page_index: u32, key: u64) -> ResidencyChange {
        ResidencyChange {
            page_index,
            key: PageKey::from(key),
        }
    }

    #[test]
    fn attach_and_detach_log_the_entry_page_index_and_key() {
        let mut c = PrefixIndex::new();
        c.watch_residency(true);
        let k = PageKey::from;
        let root = c.get_or_insert(k(1), 1);
        let mid = c.get_or_insert_under(k(2), 2, Some(root), 0);
        c.attach(root, LeafId(0), LittleId(1));
        c.attach(mid, LeafId(0), LittleId(2));
        assert_eq!(drained(&mut c), vec![change(0, 1), change(1, 2)]);
        c.detach(mid, LeafId(0));
        assert_eq!(drained(&mut c), vec![change(1, 2)]);
        assert_eq!(drained(&mut c), vec![], "a take empties the log");
    }

    /// Each leaf's attach is its own change: the consumer skips a hit it
    /// already marked dirty.
    #[test]
    fn every_leaf_attach_logs_a_change() {
        let mut c = PrefixIndex::new();
        c.watch_residency(true);
        let n = c.get_or_insert(PageKey::from(1), 1);
        c.attach(n, LeafId(0), LittleId(1));
        c.attach(n, LeafId(1), LittleId(2));
        assert_eq!(drained(&mut c), vec![change(0, 1), change(0, 1)]);
    }

    /// An index nothing watches records nothing, and stopping the watch
    /// forgets what it recorded.
    #[test]
    fn an_unwatched_index_logs_nothing() {
        let mut c = PrefixIndex::new();
        let n = c.get_or_insert(PageKey::from(1), 1);
        c.attach(n, LeafId(0), LittleId(1));
        assert_eq!(drained(&mut c), vec![]);
        c.watch_residency(true);
        c.attach(n, LeafId(1), LittleId(2));
        c.watch_residency(false);
        assert_eq!(drained(&mut c), vec![]);
    }

    /// A tail whose parent was pruned keeps a dead link, and nothing
    /// relinks it: the republished parent is not its parent, so the parent
    /// stays a plain leaf block in the LRU and a tail's presence change
    /// logs nothing.
    #[test]
    fn a_republished_parent_stays_a_leaf_block_with_an_orphan_tail() {
        let mut c = PrefixIndex::new();
        c.watch_residency(true);
        let parent = c.get_or_insert(PageKey::from(1), 1);
        c.attach(parent, LeafId(0), LittleId(1));
        let tail = c.insert_tail(PageKey::from(2), 2, parent, 4, 7, 0);
        c.attach(tail, LeafId(0), LittleId(2));
        c.detach(parent, LeafId(0));
        assert_eq!(c.parent(tail), None, "the tail's link names a dead slot");
        drained(&mut c);
        let again = c.get_or_insert(PageKey::from(1), 1);
        c.attach(again, LeafId(0), LittleId(3));
        c.lru_push_back(again);
        drained(&mut c);
        assert_eq!(c.parent(tail), None);
        assert!(c.is_leaf(again));
        assert_eq!(c.lru_order(), vec![again]);
        // A tail's presence change neither logs nor disturbs the parent.
        c.attach(tail, LeafId(1), LittleId(4));
        assert_eq!(drained(&mut c), vec![]);
        assert_eq!(c.lru_order(), vec![again]);
    }

    #[test]
    fn a_write_that_keeps_presence_logs_nothing() {
        let mut c = PrefixIndex::new();
        c.watch_residency(true);
        let n = c.get_or_insert(PageKey::from(1), 1);
        c.attach(n, LeafId(0), LittleId(1));
        assert_eq!(drained(&mut c), vec![change(0, 1)]);
        // A moved page keeps the entry's presence, so it logs nothing.
        c.replace_local(n, LeafId(0), LittleId(2));
        assert_eq!(drained(&mut c), vec![]);
    }
}
