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
//! Boot over the unified KV cache: the one declaration the arena owes a
//! fabric.

fn process_env(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

/// Whether the arena is known to be one CUDA allocation, which is what a
/// fabric may rely on to register it whole (`UCX_CUDA_COPY_REG_WHOLE_ALLOC`
/// aside).
///
/// The arena is one `alloc_gpu_tensor_zeroed_on` per device, but by default
/// the runtime serves that from its VMM arena, a sub-range spanning several
/// mappings that UCX cannot register under its default. Nothing the runtime
/// reports says which it did, so the declaration is the operator's remedy and
/// nothing more: `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0` makes every buffer
/// its own allocation. Without it the arena is undeclared and the fabric's boot
/// check refuses unless `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` is set.
#[must_use]
pub fn arena_single_allocation() -> bool {
    single_allocation_from(&process_env)
}

/// Whether a prefill/decode transport needs a NIXL fabric of its own rather
/// than the shared one (`shared_fabric_built`: dKV built it first and
/// registered the arena as one region, whether or not its bring-up then
/// succeeded). Over the VMM arena (not one CUDA allocation) a GPU-to-GPU read
/// needs one region per allocation instead, and one fabric cannot hold both.
#[must_use]
pub fn disagg_needs_own_fabric(shared_fabric_built: bool, single_allocation: bool) -> bool {
    shared_fabric_built && !single_allocation
}

fn single_allocation_from(env: &dyn Fn(&str) -> Option<String>) -> bool {
    env(engine_kv::fabric::ENV_VMM).is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "off" | "n" | "no" | "0" | "false"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disagg_takes_its_own_fabric_only_beside_dkv_over_the_vmm_arena() {
        assert!(disagg_needs_own_fabric(true, false));
        assert!(!disagg_needs_own_fabric(true, true), "VMM off: share it");
        assert!(
            !disagg_needs_own_fabric(false, false),
            "no fabric yet: build it"
        );
        assert!(!disagg_needs_own_fabric(false, true));
    }

    #[test]
    fn the_arena_is_declared_one_allocation_only_when_the_vmm_manager_is_off() {
        let env = |v: &'static str| {
            move |k: &str| (k == engine_kv::fabric::ENV_VMM).then(|| v.to_owned())
        };
        assert!(single_allocation_from(&env("0")));
        assert!(single_allocation_from(&env("off")));
        assert!(!single_allocation_from(&env("1")));
        assert!(!single_allocation_from(&|_| None), "undeclared by default");
    }
}
