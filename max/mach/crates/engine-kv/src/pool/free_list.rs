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
//! Dense intrusive lists, following MAX Serve's block free-list operations.
//!
//! Links live in a preallocated sidecar indexed by block ID. Separate sidecars
//! let a block participate in the global and active lists simultaneously.

pub trait ListId: Copy {
    fn index(self) -> usize;
}

impl ListId for u32 {
    fn index(self) -> usize {
        self as usize
    }
}

/// The link of an entry at either end of its list.
const NIL: u32 = u32::MAX;

/// Links are `u32` rather than `Option<usize>`: an entry is then 16 bytes
/// instead of 40, and every list operation touches entries at random ids.
#[derive(Debug, Clone)]
struct Entry<T> {
    value: T,
    prev: u32,
    next: u32,
}

fn link(id: Option<usize>) -> u32 {
    id.map_or(NIL, |id| u32::try_from(id).expect("list capacity fits u32"))
}

fn unlink_id(id: u32) -> Option<usize> {
    (id != NIL).then_some(id as usize)
}

#[derive(Debug, Clone)]
pub struct FreeList<T> {
    entries: Vec<Option<Entry<T>>>,
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
    #[cfg(test)]
    operations: std::cell::Cell<usize>,
}

impl<T: ListId> FreeList<T> {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        assert!(capacity < NIL as usize, "list capacity fits u32");
        Self {
            entries: vec![None; capacity],
            head: None,
            tail: None,
            len: 0,
            #[cfg(test)]
            operations: std::cell::Cell::new(0),
        }
    }

    // The production build erases the test-only counter but keeps call sites identical.
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    fn record_operation(&self) {
        #[cfg(test)]
        self.operations.set(self.operations.get() + 1);
    }
    #[cfg(test)]
    #[must_use]
    pub fn operations(&self) -> usize {
        self.operations.get()
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[must_use]
    pub fn contains(&self, value: &T) -> bool {
        self.record_operation();
        self.entries[value.index()].is_some()
    }
    #[must_use]
    pub fn get(&self, value: &T) -> Option<&T> {
        self.record_operation();
        self.entries[value.index()]
            .as_ref()
            .map(|entry| &entry.value)
    }
    #[must_use]
    pub fn first(&self) -> Option<&T> {
        self.record_operation();
        self.head
            .map(|id| &self.entries[id].as_ref().unwrap().value)
    }
    pub fn insert(&mut self, value: T) {
        self.splice(value, self.tail, None);
    }
    pub fn push_front(&mut self, value: T) {
        self.splice(value, None, self.head);
    }
    fn splice(&mut self, value: T, prev: Option<usize>, next: Option<usize>) {
        self.record_operation();
        let id = value.index();
        assert!(self.entries[id].is_none(), "block already linked");
        let linked = link(Some(id));
        if let Some(prev) = prev {
            self.entries[prev].as_mut().unwrap().next = linked;
        } else {
            self.head = Some(id);
        }
        if let Some(next) = next {
            self.entries[next].as_mut().unwrap().prev = linked;
        } else {
            self.tail = Some(id);
        }
        self.entries[id] = Some(Entry {
            value,
            prev: link(prev),
            next: link(next),
        });
        self.len += 1;
    }
    pub fn remove(&mut self, value: &T) {
        self.record_operation();
        let id = value.index();
        let Some(Entry { prev, next, .. }) = self.entries[id].take() else {
            return;
        };
        if let Some(p) = unlink_id(prev) {
            self.entries[p].as_mut().unwrap().next = next;
        } else {
            self.head = unlink_id(next);
        }
        if let Some(n) = unlink_id(next) {
            self.entries[n].as_mut().unwrap().prev = prev;
        } else {
            self.tail = unlink_id(prev);
        }
        self.len -= 1;
    }
    pub fn pop_first(&mut self) -> Option<T> {
        let value = *self.first()?;
        self.remove(&value);
        Some(value)
    }
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        let mut next = self.head;
        std::iter::from_fn(move || {
            let entry = self.entries[next?].as_ref().unwrap();
            self.record_operation();
            next = unlink_id(entry.next);
            Some(&entry.value)
        })
    }
    /// Change payload metadata without changing LRU order.
    pub fn update(&mut self, value: T) {
        self.record_operation();
        self.entries[value.index()]
            .as_mut()
            .expect("linked block")
            .value = value;
    }
}

impl<'a, T: ListId> IntoIterator for &'a FreeList<T> {
    type Item = &'a T;
    type IntoIter = Box<dyn Iterator<Item = &'a T> + 'a>;
    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn operation_counter_includes_every_traversed_entry() {
        for capacity in [8u32, 8192] {
            let mut list = FreeList::new(capacity as usize);
            let before_empty = list.operations();
            assert_eq!(list.iter().count(), 0);
            assert_eq!(list.operations(), before_empty);
            for id in 0..capacity {
                list.insert(id);
            }
            let before_traversal = list.operations();
            assert_eq!(list.iter().count(), capacity as usize);
            assert_eq!(list.operations() - before_traversal, capacity as usize);
        }
    }

    #[test]
    fn unlink_and_head_insertion_preserve_lru() {
        let mut q = FreeList::new(8);
        for id in 0..5 {
            q.insert(id);
        }
        q.remove(&2);
        q.remove(&0);
        q.push_front(2);
        q.insert(0);
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), [2, 1, 3, 4, 0]);
        assert_eq!(q.pop_first(), Some(2));
        assert!(!q.contains(&2));
        for id in [1, 3, 4, 0] {
            assert_eq!(q.pop_first(), Some(id));
        }
        assert!(q.is_empty());
        q.push_front(7);
        assert_eq!(q.pop_first(), Some(7));
    }
}
