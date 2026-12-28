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
//! The decode dispatch of a KV cache, as the attention kernels resolve it.
//!
//! A captured graph freezes the launch its decode attention kernels pick from
//! host scalars, so the engine keys its captures on that launch. The kernels
//! own the rule: an [`AttnDispatchResolver`] asks them, and this crate holds
//! no copy of it. The crate has no device dependency, so the resolver that
//! calls the kernels lives with the runtime bridge and is handed in.

use std::{fmt, sync::Arc};

use engine_core::pipeline_artifact::CacheDispatch;
use smallvec::SmallVec;

/// The value of a descriptor field its attention family does not set. Zero is
/// a valid window and a valid stride, so it cannot mean "unset".
pub const UNSET: i64 = -1;

/// What one cache's decode dispatch reads: the kernels' `MAttnDispatchDesc`,
/// filled from the artifact's record as it is. Nothing here reads `kind`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AttnDispatchDesc {
    pub kind: String,
    pub num_q_heads: i64,
    pub num_kv_heads: i64,
    pub head_dim: i64,
    pub page_size: i64,
    pub window_size: i64,
    pub sparse_indices_stride: i64,
    pub kv_dtype: i32,
    pub kv_form: i32,
    pub flags: u32,
}

impl From<&CacheDispatch> for AttnDispatchDesc {
    fn from(record: &CacheDispatch) -> Self {
        let narrow = |field: Option<i32>| field.unwrap_or(-1);
        Self {
            kind: record.kind.clone(),
            num_q_heads: record.num_q_heads.unwrap_or(UNSET),
            num_kv_heads: record.num_kv_heads.unwrap_or(UNSET),
            head_dim: record.head_dim.unwrap_or(UNSET),
            page_size: record.page_size.unwrap_or(UNSET),
            window_size: record.window_size.unwrap_or(UNSET),
            sparse_indices_stride: record.sparse_indices_stride.unwrap_or(UNSET),
            kv_dtype: narrow(record.kv_dtype),
            kv_form: narrow(record.kv_form),
            flags: record.flags,
        }
    }
}

/// What one decode dispatch resolves to.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AttnDispatch {
    /// The capture identity: the split, then the launch variant, each
    /// optional. The engine holds [`KEY_SCALARS`] of them.
    pub key: SmallVec<[i64; 8]>,
    /// The scalars of the dispatch record; empty when no kernel reads one.
    pub metadata: SmallVec<[i64; 8]>,
}

/// The key scalars a capture key holds for one group: the split and the
/// launch variant.
pub const KEY_SCALARS: usize = 2;

/// Resolves a cache's decode dispatch at one step shape.
pub trait AttnDispatchResolver: fmt::Debug + Send + Sync {
    /// The dispatch of `batch_size` requests of `q_max_seq_len` query rows
    /// whose attention reads at most `max_cache_valid_length` tokens.
    ///
    /// # Errors
    /// The kernels' message for an unknown kind, an invalid shape, a field
    /// the kind's policy needs that is unset, or a shape they do not support.
    fn resolve(
        &self,
        desc: &AttnDispatchDesc,
        batch_size: usize,
        q_max_seq_len: usize,
        max_cache_valid_length: usize,
    ) -> Result<AttnDispatch, String>;
}

/// The kernels' dispatch for a cache's attention groups: each group's
/// descriptor, as its cache's artifact record gives it, and the resolver that
/// asks the kernels. An artifact boot refuses a group without a descriptor and
/// sets the resolver. The scheduler simulator sets none, and its caller sizes
/// the dispatch with the engine's own rule.
#[derive(Clone, Debug, Default)]
pub struct KernelDispatch {
    resolver: Option<Arc<dyn AttnDispatchResolver>>,
    /// One per attention group, in group order.
    descs: Vec<Option<AttnDispatchDesc>>,
    /// The groups the kernels stage no dispatch record for, known once a
    /// resolver is set.
    recordless: Vec<bool>,
}

impl PartialEq for KernelDispatch {
    fn eq(&self, other: &Self) -> bool {
        let same_resolver = match (&self.resolver, &other.resolver) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        same_resolver && self.descs == other.descs
    }
}

impl Eq for KernelDispatch {}

impl KernelDispatch {
    /// The dispatch of groups described by `descs`, with no resolver yet.
    #[must_use]
    pub fn new(descs: Vec<Option<AttnDispatchDesc>>) -> Self {
        Self {
            resolver: None,
            recordless: vec![false; descs.len()],
            descs,
        }
    }

    /// The first group without a descriptor, which the kernels cannot
    /// resolve.
    #[must_use]
    pub fn undescribed_group(&self) -> Option<usize> {
        self.descs.iter().position(Option::is_none)
    }

    /// Whether the kernels resolve the groups that have a descriptor.
    #[must_use]
    pub fn has_resolver(&self) -> bool {
        self.resolver.is_some()
    }

    /// Asks `resolver` from now on, once every described group resolves at
    /// the smallest shape.
    ///
    /// # Errors
    /// The kernels' message for the first group they refuse, so a record
    /// they cannot serve fails the boot rather than a step. Also a kind
    /// whose key is longer than a capture key holds: keeping part of it
    /// would replay one launch's graph for another.
    pub fn set_resolver(&mut self, resolver: Arc<dyn AttnDispatchResolver>) -> Result<(), String> {
        let mut recordless = Vec::with_capacity(self.descs.len());
        for desc in &self.descs {
            let Some(desc) = desc else {
                recordless.push(false);
                continue;
            };
            let dispatch = resolver.resolve(desc, 1, 1, 1)?;
            let scalars = dispatch.key.len();
            if scalars > KEY_SCALARS {
                return Err(format!(
                    "attention dispatch kind '{}' resolves a key of {scalars} scalars, and a \
                     capture key holds {KEY_SCALARS}",
                    desc.kind
                ));
            }
            recordless.push(dispatch.metadata.is_empty());
        }
        self.recordless = recordless;
        self.resolver = Some(resolver);
        Ok(())
    }

    /// Whether the kernels read no dispatch record of group `group`: its
    /// record then stages a constant and keys nothing. `false` until a
    /// resolver is set.
    #[must_use]
    pub fn stages_no_record(&self, group: usize) -> bool {
        self.recordless.get(group).copied().unwrap_or(false)
    }

    /// Group `group`'s dispatch at a step shape, or `None` when the group has
    /// no descriptor, there is no resolver, or the shape is empty.
    ///
    /// # Panics
    /// If the kernels refuse a shape of a group they resolved at boot.
    #[must_use]
    pub fn resolve(
        &self,
        group: usize,
        batch_size: usize,
        q_max_seq_len: usize,
        max_cache_valid_length: usize,
    ) -> Option<AttnDispatch> {
        let resolver = self.resolver.as_ref()?;
        let desc = self.descs.get(group)?.as_ref()?;
        if batch_size == 0 || q_max_seq_len == 0 {
            return None;
        }
        let dispatch = resolver
            .resolve(desc, batch_size, q_max_seq_len, max_cache_valid_length)
            .unwrap_or_else(|e| {
                panic!(
                    "attention dispatch of group {group} ({}) at batch {batch_size}, query \
                     {q_max_seq_len}, cache {max_cache_valid_length}: {e}",
                    desc.kind
                )
            });
        Some(dispatch)
    }
}

/// A resolver for tests: every shape resolves to `partitions` of the cache
/// length's 1,000s, at least 1, so a key moves with the cache length without
/// a device. The kind `"recordless"` resolves to a key and no record.
#[cfg(any(test, feature = "test-util"))]
#[derive(Debug)]
pub struct ThousandsResolver;

#[cfg(any(test, feature = "test-util"))]
impl AttnDispatchResolver for ThousandsResolver {
    fn resolve(
        &self,
        desc: &AttnDispatchDesc,
        batch_size: usize,
        q_max_seq_len: usize,
        max_cache_valid_length: usize,
    ) -> Result<AttnDispatch, String> {
        if desc.kind == "refused" {
            return Err("the kernels refuse this kind".to_owned());
        }
        if desc.kind == "long_key" {
            return Ok(AttnDispatch {
                key: [1, 2, 3].into_iter().collect(),
                metadata: SmallVec::new(),
            });
        }
        let wide = |n: usize| i64::try_from(n).expect("a test shape");
        if desc.kind == "recordless" {
            // A kind whose kernels read no record: keyed on whether the
            // cache and the query rows fit 2,048 columns.
            let fits = max_cache_valid_length + q_max_seq_len <= 2048;
            return Ok(AttnDispatch {
                key: std::iter::once(i64::from(fits)).collect(),
                metadata: smallvec::SmallVec::new(),
            });
        }
        // Like an MLA split, the count takes the query rows past the first
        // with the cache.
        let partitions = wide((max_cache_valid_length + q_max_seq_len - 1) / 1000).max(1);
        Ok(AttnDispatch {
            key: [partitions, 7].into_iter().collect(),
            metadata: [wide(batch_size), wide(q_max_seq_len), partitions]
                .into_iter()
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn described(kind: &str) -> AttnDispatchDesc {
        AttnDispatchDesc::from(&CacheDispatch {
            kind: kind.into(),
            ..CacheDispatch::default()
        })
    }

    /// A group resolves through the kernels only with both its descriptor
    /// and a resolver; a record the kernels refuse fails when the resolver
    /// is set, not on a step.
    #[test]
    fn a_group_resolves_with_its_descriptor_and_a_resolver() {
        let mut dispatch = KernelDispatch::new(vec![Some(described("mla")), None]);
        assert_eq!(dispatch.undescribed_group(), Some(1));
        assert_eq!(dispatch.resolve(0, 2, 1, 5000), None);

        dispatch
            .set_resolver(Arc::new(ThousandsResolver))
            .expect("the kind resolves");
        let resolved = dispatch.resolve(0, 2, 1, 5000).expect("group 0 resolves");
        assert_eq!(resolved.key.as_slice(), [5, 7]);
        assert_eq!(dispatch.resolve(1, 2, 1, 5000), None);
        assert_eq!(dispatch.resolve(0, 0, 1, 5000), None);

        let mut refused = KernelDispatch::new(vec![Some(described("refused"))]);
        let err = refused
            .set_resolver(Arc::new(ThousandsResolver))
            .expect_err("the kind is refused");
        assert!(err.contains("refuse"), "{err}");
        assert!(!refused.has_resolver());

        let err = KernelDispatch::new(vec![Some(described("long_key"))])
            .set_resolver(Arc::new(ThousandsResolver))
            .expect_err("a key the engine would cut short");
        assert!(err.contains("3 scalars"), "{err}");
    }

    /// A field the record leaves out reaches the kernels as unset, never as
    /// zero.
    #[test]
    fn an_absent_record_field_is_unset() {
        let record = CacheDispatch {
            kind: "mla".into(),
            num_q_heads: Some(64),
            kv_dtype: Some(1),
            flags: 2,
            ..CacheDispatch::default()
        };
        let desc = AttnDispatchDesc::from(&record);
        assert_eq!(desc.kind, "mla");
        assert_eq!(desc.num_q_heads, 64);
        assert_eq!(desc.kv_dtype, 1);
        assert_eq!(desc.flags, 2);
        assert_eq!(desc.num_kv_heads, UNSET);
        assert_eq!(desc.window_size, UNSET);
        assert_eq!(desc.sparse_indices_stride, UNSET);
        assert_eq!(desc.kv_form, -1);
    }
}
