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
//! Boot over the unified KV cache (design 3.12, 4.3, 9.1 step 8): the refusals
//! a unified boot makes before any device memory is touched, and the one
//! declaration the arena owes a fabric.

use engine_core::{Config, ModelParams};

/// Whether this boot must be refused for a reason the unified cache has
/// beyond what `startup_validate` checks. Pure: `engine-cli` runs it to exit
/// cleanly and `Engine::initialize` runs it again for embedders.
///
/// # Errors
/// The first refusal, described for the operator.
pub fn unified_kv_refusal(config: &Config, model: &ModelParams) -> Result<(), String> {
    unified_kv_refusal_with_env(config, model, &process_env)
}

/// [`unified_kv_refusal`] with the environment read through `env` (tests).
///
/// # Errors
/// As [`unified_kv_refusal`].
pub fn unified_kv_refusal_with_env(
    config: &Config,
    model: &ModelParams,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    disagg_refusal_with_env(config, model, env)
}

fn process_env(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

/// Prefill/decode disaggregation over the unified cache reads GPU to GPU out of
/// the arena, which registers one NIXL region per CUDA allocation
/// (`NixlTransport`).
///
/// # Errors
/// A hybrid whose state pool is not a complete prefix checkpoint.
pub fn disagg_refusal(config: &Config, model: &ModelParams) -> Result<(), String> {
    disagg_refusal_with_env(config, model, &process_env)
}

/// [`disagg_refusal`] with an explicit environment, which no check reads
/// any more: the transport registers the VMM arena one allocation at a time.
///
/// # Errors
/// As [`disagg_refusal`]: a hybrid whose state pool is not a complete prefix
/// checkpoint.
pub fn disagg_refusal_with_env(
    config: &Config,
    model: &ModelParams,
    _env: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    if config.disagg.role.is_none() {
        return Ok(());
    }
    if model.has_recurrent_state()
        && !engine_core::model_registry::supports_state_prefix_match(&model.name)
    {
        return Err(format!(
            "--disagg-role cannot serve '{}': its state pool is not a complete prefix checkpoint \
             (registry state_prefix_match is false)",
            model.name
        ));
    }
    Ok(())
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
#[allow(clippy::disallowed_methods, reason = "registry fixtures")]
mod tests {
    use engine_core::disagg::DisaggRole;

    use super::*;

    /// The environment of a P/D deployment: the arena is one allocation.
    fn vmm_off(key: &str) -> Option<String> {
        (key == engine_kv::fabric::ENV_VMM).then(|| "0".to_owned())
    }

    /// A P/D role serves the VMM arena under any environment, with or without
    /// dKV on the same engine (the transport then takes a fabric of its own).
    #[test]
    fn a_disagg_role_serves_the_vmm_arena() {
        let model = engine_core::test_models::windowed_full_hybrid();
        let ucx_off =
            |key: &str| (key == engine_kv::fabric::ENV_UCX_WHOLE_ALLOC).then(|| "off".to_owned());
        let vmm_on = |key: &str| (key == engine_kv::fabric::ENV_VMM).then(|| "1".to_owned());
        for role in [DisaggRole::Export, DisaggRole::Import, DisaggRole::Both] {
            let mut config = Config::default();
            config.disagg.role = Some(role);
            for dkv in [None, Some("dkv:1234".to_owned())] {
                config.dkv_endpoint = dkv;
                for env in [
                    &(|_: &str| None) as &dyn Fn(&str) -> Option<String>,
                    &ucx_off,
                    &vmm_on,
                    &vmm_off,
                ] {
                    assert_eq!(unified_kv_refusal_with_env(&config, &model, env), Ok(()));
                }
            }
        }
    }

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
