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
//! The active huge pages of each leaf by active count, so compaction finds the
//! emptiest without a scan of every huge page.
//!
//! Each huge page typed to a leaf with at least one active page sits in its
//! leaf's bucket for that count: an intrusive list over the huge pages, a head
//! per count, and a bit per non-empty count. [`super::slab::Pool`] files a
//! huge page again whenever its counters change (`reclassify`), in O(1).
//! Memory: two `u32`
//! links and the filed key per huge page, and a head and a bit per count per
//! leaf.

use super::spec::LeafId;

const NIL: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub(super) struct ActiveIndex {
    /// Per leaf, the first huge page of each active count's bucket (index =
    /// active count, `0..=ratio`; bucket 0 stays empty).
    heads: Vec<Vec<u32>>,
    /// Per leaf, a bit per active count whose bucket is non-empty.
    bits: Vec<Vec<u64>>,
    next: Vec<u32>,
    prev: Vec<u32>,
    /// The `(leaf, active)` bucket each huge page is filed under.
    at: Vec<Option<(LeafId, u32)>>,
}

impl ActiveIndex {
    pub(super) fn new(ratios: &[u32], huge_pages: usize) -> Self {
        ActiveIndex {
            heads: ratios.iter().map(|r| vec![NIL; *r as usize + 1]).collect(),
            bits: ratios
                .iter()
                .map(|r| vec![0; (*r as usize + 1).div_ceil(64)])
                .collect(),
            next: vec![NIL; huge_pages],
            prev: vec![NIL; huge_pages],
            at: vec![None; huge_pages],
        }
    }

    /// File huge page `h` under `key` (`None` while it holds nothing or is
    /// untyped). O(1).
    pub(super) fn file(&mut self, h: u32, key: Option<(LeafId, u32)>) {
        if self.at[h as usize] == key {
            return;
        }
        if let Some(old) = self.at[h as usize] {
            self.unlink(h, old);
        }
        if let Some(new) = key {
            self.link(h, new);
        }
        self.at[h as usize] = key;
    }

    fn link(&mut self, h: u32, (leaf, active): (LeafId, u32)) {
        let (li, c) = (leaf.index(), active as usize);
        let first = self.heads[li][c];
        self.next[h as usize] = first;
        self.prev[h as usize] = NIL;
        if first != NIL {
            self.prev[first as usize] = h;
        }
        self.heads[li][c] = h;
        self.bits[li][c / 64] |= 1 << (c % 64);
    }

    fn unlink(&mut self, h: u32, (leaf, active): (LeafId, u32)) {
        let (li, c) = (leaf.index(), active as usize);
        let (p, n) = (self.prev[h as usize], self.next[h as usize]);
        if p == NIL {
            self.heads[li][c] = n;
        } else {
            self.next[p as usize] = n;
        }
        if n != NIL {
            self.prev[n as usize] = p;
        }
        if self.heads[li][c] == NIL {
            self.bits[li][c / 64] &= !(1 << (c % 64));
        }
        self.next[h as usize] = NIL;
        self.prev[h as usize] = NIL;
    }

    /// The smallest active count `>= from` with a filed huge page of `leaf`.
    /// O(ratio / 64) words at worst.
    pub(super) fn first_count(&self, leaf: LeafId, from: u32) -> Option<u32> {
        let bits = &self.bits[leaf.index()];
        let mut word = from as usize / 64;
        let mut mask = u64::MAX.checked_shl(from % 64).unwrap_or(0);
        while word < bits.len() {
            let set = bits[word] & mask;
            if set != 0 {
                return Some(
                    u32::try_from(word * 64).expect("count fits u32") + set.trailing_zeros(),
                );
            }
            word += 1;
            mask = u64::MAX;
        }
        None
    }

    /// The first huge page of `leaf` filed under `active`.
    pub(super) fn head(&self, leaf: LeafId, active: u32) -> Option<u32> {
        let h = self.heads[leaf.index()][active as usize];
        (h != NIL).then_some(h)
    }

    /// The huge page after `h` in its bucket.
    pub(super) fn after(&self, h: u32) -> Option<u32> {
        let n = self.next[h as usize];
        (n != NIL).then_some(n)
    }

    /// The bucket `h` is filed under.
    pub(super) fn filed(&self, h: u32) -> Option<(LeafId, u32)> {
        self.at[h as usize]
    }

    /// Every bucket's list agrees with the filed keys and the bits, and holds
    /// each huge page at most once: the invariant check. O(huge pages + counts).
    pub(super) fn consistent(&self) -> Result<(), String> {
        let mut seen = vec![false; self.at.len()];
        for (li, heads) in self.heads.iter().enumerate() {
            for (c, head) in heads.iter().enumerate() {
                let bit = self.bits[li][c / 64] & (1 << (c % 64)) != 0;
                if bit != (*head != NIL) {
                    return Err(format!("leaf {li} count {c}: bit {bit}, head {head}"));
                }
                let (mut h, mut prev) = (*head, NIL);
                while h != NIL {
                    if seen[h as usize] {
                        return Err(format!("huge page {h} listed twice"));
                    }
                    seen[h as usize] = true;
                    let want = self.at[h as usize].map(|(l, n)| (l.index(), n as usize));
                    if want != Some((li, c)) || self.prev[h as usize] != prev {
                        return Err(format!(
                            "huge page {h} in leaf {li} count {c} but filed {:?}",
                            self.at[h as usize]
                        ));
                    }
                    prev = h;
                    h = self.next[h as usize];
                }
            }
        }
        for (h, at) in self.at.iter().enumerate() {
            if at.is_some() != seen[h] {
                return Err(format!("huge page {h} filed {at:?} but listed {}", seen[h]));
            }
        }
        Ok(())
    }
}
