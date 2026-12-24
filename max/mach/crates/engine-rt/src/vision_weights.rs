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
//! The weights a vision MEF binds: every checkpoint tensor under the
//! naming's renames, borrowed from the loader's mmap, for MAX to resolve the
//! names the graph declares.

use engine_core::safetensors::WeightLoader;

/// The vision MEF's weights as MAX receives them.
pub struct VisionWeightBinding {
    /// Weight names, in step with [`Self::ptrs`].
    pub names: Vec<String>,
    /// Host pointers into the loader's mmap.
    pub ptrs: Vec<*const u8>,
}

/// Every tensor of `loader`, by name and host pointer.
///
/// The returned pointers borrow `loader`'s mmap: keep the loader alive as long
/// as they are in use.
#[must_use]
pub fn bind_vision_weights(loader: &WeightLoader) -> VisionWeightBinding {
    let (names, ptrs) = loader
        .iter()
        .map(|(name, bytes)| (name.to_owned(), bytes.as_ptr()))
        .unzip();
    VisionWeightBinding { names, ptrs }
}

#[cfg(test)]
mod tests {
    use engine_core::safetensors::SyntheticWeight;

    use super::*;

    #[test]
    fn every_tensor_binds_by_name_to_its_mmap_bytes() {
        let weight = |name: &str| SyntheticWeight {
            name: name.to_owned(),
            dtype: "BF16".to_owned(),
            shape: vec![2, 3],
        };
        let loader = WeightLoader::synthetic(&[weight("a"), weight("b")], 0).unwrap();
        let binding = bind_vision_weights(&loader);
        let want: Vec<_> = loader
            .iter()
            .map(|(name, bytes)| (name.to_owned(), bytes.as_ptr()))
            .collect();
        assert_eq!(want.len(), 2);
        let bound: Vec<_> = binding.names.into_iter().zip(binding.ptrs).collect();
        assert_eq!(bound, want);
    }
}
