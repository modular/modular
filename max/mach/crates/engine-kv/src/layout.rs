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
//! Canonical KV layout descriptor.
//!
//! Describes every KV cache group's page geometry precisely enough for
//! a connector to emit `(addr, len, device)` transfer descriptors once
//! it resolves base addresses through the runtime. This is the layout
//! contract the dKV connector registers its device buffers against at
//! bring-up; building it is cheap and keeps the geometry knowledge out
//! of connector implementations.

use engine_core::Dtype;

/// Geometry of one KV cache group's per-device `kv_blocks` tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KVGroupLayout {
    /// Index into the attention groups the artifact derives (and the group axis
    /// of the manager's tensor accessors).
    pub group_index: usize,
    /// Cache planes per page: 2 for K+V, 1 for K-only.
    pub arity: usize,
    pub num_layers: usize,
    /// Tokens per page.
    pub page_size: usize,
    /// Storage slots per page: `page_size / tokens_per_slot`. A compressed
    /// group's `kv_blocks` in-page axis is this, not `page_size`.
    pub slots_per_page: usize,
    /// KV heads held on each device (head axis is TP-sharded).
    pub kv_heads_per_device: usize,
    pub head_dim: usize,
    pub dtype: Dtype,
    /// Logical page count (excludes the null page).
    pub pages: usize,
    /// The always-unused page backing the LUT padding sentinel
    /// (`== pages`; the tensor allocates `pages + 1` rows).
    pub null_page_id: usize,
    /// Bytes of one page on one device.
    pub bytes_per_page_per_device: usize,
    /// Reserved for quantized KV: geometry of the parallel per-page
    /// scale sidecar, `None` until an FP8/FP4 group exists.
    pub scales: Option<KVScaleLayout>,
}

/// Geometry of a quantized group's per-page scale sidecar (reserved;
/// populated when FP8 KV lands).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KVScaleLayout {
    pub dtype: Dtype,
    pub bytes_per_page_per_device: usize,
}

/// Layout of the whole KV cache: one entry per group, one tensor per
/// group per device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KVLayout {
    pub groups: Vec<KVGroupLayout>,
    pub n_devices: usize,
}

/// A KV group's page on an engine that holds some of its layers, such as a
/// pipeline stage, against its page on an engine that holds all of them, such
/// as a complete decoder. Both pages are `arity` planes of layers of
/// `layer_bytes` each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSlice {
    pub arity: usize,
    pub layer_bytes: usize,
    /// Layers of the complete page.
    pub complete_layers: usize,
    /// Layer slots of a plane of the slice's page: at least `layers.len()`,
    /// with any spare ones past the layers.
    pub slots: usize,
    /// The complete page's layer for each of the slice's layers.
    pub layers: Vec<usize>,
}

/// Bytes at `slice` in a slice's page that are at `complete` in the complete
/// page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceSpan {
    pub slice: usize,
    pub complete: usize,
    pub len: usize,
}

impl LayerSlice {
    /// The bytes of the slice's page.
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.arity * self.slots * self.layer_bytes
    }

    /// Every byte of the slice's page and where the complete page holds it,
    /// plane by plane, one span per run of layers consecutive in both pages.
    /// A stage holds a contiguous layer range, so each plane is usually one
    /// span.
    #[must_use]
    pub fn spans(&self) -> Vec<SliceSpan> {
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (slice, &complete) in self.layers.iter().enumerate() {
            match runs.last_mut() {
                Some((_, start, count)) if *start + *count == complete => *count += 1,
                _ => runs.push((slice, complete, 1)),
            }
        }
        (0..self.arity)
            .flat_map(|plane| {
                runs.iter().map(move |&(slice, complete, count)| SliceSpan {
                    slice: (plane * self.slots + slice) * self.layer_bytes,
                    complete: (plane * self.complete_layers + complete) * self.layer_bytes,
                    len: count * self.layer_bytes,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_contiguous_slice_is_one_span_per_plane() {
        let slice = LayerSlice {
            arity: 2,
            layer_bytes: 10,
            complete_layers: 8,
            slots: 3,
            layers: vec![3, 4, 5],
        };
        assert_eq!(slice.page_bytes(), 60);
        assert_eq!(
            slice.spans(),
            [
                SliceSpan {
                    slice: 0,
                    complete: 30,
                    len: 30
                },
                SliceSpan {
                    slice: 30,
                    complete: 110,
                    len: 30
                },
            ]
        );
    }

    #[test]
    fn a_gap_in_the_complete_layers_splits_the_span() {
        let slice = LayerSlice {
            arity: 1,
            layer_bytes: 4,
            complete_layers: 6,
            slots: 3,
            layers: vec![0, 1, 4],
        };
        assert_eq!(
            slice.spans(),
            [
                SliceSpan {
                    slice: 0,
                    complete: 0,
                    len: 8
                },
                SliceSpan {
                    slice: 8,
                    complete: 16,
                    len: 4
                },
            ]
        );
    }
}
