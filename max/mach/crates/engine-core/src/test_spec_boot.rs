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
//! The spec-boot shape registry-wide tests boot, and the guard that the
//! shape carries each entry's drafter group. Gated like `test_logs`, not
//! inside `test_util`:
//! engine-core's own tests reach it through `cfg(test)` and engine-cli
//! through the dev-dependency's feature, while `test_util` stays
//! feature-only because its fake bridge is built on the
//! production-isolated `CAPIHandle::test_sentinel`.

use crate::{ModelParams, SpecAlgorithm, model_registry};

/// The model a `--spec` boot of `id` under `algorithm` validates: the
/// registry params plus the fused graph's drafter KV group, the same append
/// a real boot makes before `apply_kv_cache_format`. Registry-wide tests boot
/// this shape for a spec run so their verdicts track a real boot's; raw
/// registry params fail every spec gate that counts the drafter's group.
#[must_use]
pub fn spec_booted_model(id: &str, base: &ModelParams, algorithm: SpecAlgorithm) -> ModelParams {
    let mut booted = base.clone();
    booted
        .kv_cache_configs
        .extend(model_registry::spec_draft_kv_groups(id, algorithm));
    booted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, SpecCompatibilityOptions};

    /// The drafter-carrying (id, algorithm) pairs the guard must observe.
    /// Three reach the assertions today: the MiniMax-M3.1-preview ep8-dp8
    /// dspark plus preview-tp dspark and dflash. A population below
    /// this floor means a family lost its drafter groups or its declared spec
    /// support; lower it only as a deliberate consequence of a registry
    /// change, never to quiet a failure.
    const MIN_DRAFTER_CARRYING_PAIRS: usize = 3;

    /// Guard against spec boots regressing to raw-params blindness.
    /// Eligibility is decided from the registry itself — a non-empty
    /// [`model_registry::spec_draft_kv_groups`] and
    /// [`model_registry::model_supports_spec_algorithm`] — never from
    /// `spec_booted_model`'s output, so a helper that stops appending cannot
    /// shrink the guarded population to nothing. A pair whose drafter pins K to its trained block
    /// cannot boot under the generic one-device default-K config the loop
    /// asserts with, so it is booted at its own contract's shape and
    /// asserted admitted there. Then the pair
    /// itself is asserted:
    /// [`spec_booted_model`] must append exactly the registry's drafter groups;
    /// the spec gate must admit the appended shape and refuse raw params; and
    /// the EP allowlist is asserted admit-only — it must admit the appended
    /// shape for ep-servable entries, but its MiniMax-M3.1 `DSpark` term is
    /// backend-keyed rather than count-keyed, so raw registry params also pass
    /// `validate_ep_compatibility` there and refusing raw is not asserted.
    /// Finally the checked population must clear
    /// [`MIN_DRAFTER_CARRYING_PAIRS`], so the loop cannot pass vacuously.
    #[test]
    fn spec_boots_carry_their_drafter_group() {
        let mut checked = 0;
        for id in model_registry::registered_ids() {
            let raw = model_registry::params_for_id(id).expect("a registered id builds");
            for algorithm in [
                SpecAlgorithm::Mtp,
                SpecAlgorithm::Dflash2,
                SpecAlgorithm::Dflash,
                SpecAlgorithm::Dspark,
            ] {
                let drafts = model_registry::spec_draft_kv_groups(id, algorithm);
                if drafts.is_empty()
                    || !model_registry::model_supports_spec_algorithm(id, algorithm)
                {
                    // No drafter group under this algorithm, or the gate
                    // refuses the algorithm outright: nothing to observe.
                    continue;
                }
                if let Some(drafter) = model_registry::spec_drafter(id, algorithm)
                    .filter(|drafter| drafter.pins_k_to_block)
                {
                    // A drafter that pins K boots at its own contract
                    // (trained K, declared degrees, granted admission),
                    // not under the default config below.
                    let booted = spec_booted_model(id, &raw, algorithm);
                    assert_eq!(
                        booted.kv_cache_configs.len(),
                        raw.kv_cache_configs.len() + drafts.len(),
                        "{id} {algorithm:?}: spec_booted_model must append the \
                         registry's {} drafter group(s)",
                        drafts.len(),
                    );
                    let mut config = Config {
                        device_ordinals: (0..8).collect(),
                        ..Config::default()
                    };
                    config.spec.enabled = true;
                    config.spec.algorithm = algorithm;
                    config.spec.k = drafter.block_size;
                    config.spec.spec_model_path = "/dev/null".into();
                    config.spec.spec_mef_path = "/dev/null".into();
                    config
                        .validate_spec_compatibility(&booted, SpecCompatibilityOptions::default())
                        .unwrap_or_else(|err| panic!("{id} {algorithm:?} must admit: {err}"));
                    assert!(
                        config
                            .validate_spec_compatibility(&raw, SpecCompatibilityOptions::default())
                            .is_err(),
                        "{id} {algorithm:?}: raw registry params must fail the spec gate"
                    );
                    continue;
                }
                let booted = spec_booted_model(id, &raw, algorithm);
                assert_eq!(
                    booted.kv_cache_configs.len(),
                    raw.kv_cache_configs.len() + drafts.len(),
                    "{id} {algorithm:?}: spec_booted_model must append the \
                     registry's {} drafter group(s)",
                    drafts.len(),
                );
                let mut config = Config::default();
                config.spec.enabled = true;
                config.spec.algorithm = algorithm;
                config.spec.spec_model_path = "/dev/null".into();
                config.spec.spec_mef_path = "/dev/null".into();
                assert!(
                    config
                        .validate_spec_compatibility(&booted, SpecCompatibilityOptions::default())
                        .is_ok(),
                    "{id} {algorithm:?}: the spec gate must admit the drafter-appended boot"
                );
                assert!(
                    config
                        .validate_spec_compatibility(&raw, SpecCompatibilityOptions::default())
                        .is_err(),
                    "{id} {algorithm:?}: raw registry params must fail the spec gate"
                );
                if model_registry::is_ep_servable(id) {
                    let ep = Config {
                        ep_enabled: true,
                        ep_init_mef_path: "/dev/null".into(),
                        device_ordinals: (0..8).collect(),
                        ..config.clone()
                    };
                    assert!(
                        ep.validate_ep_compatibility(&booted).is_ok(),
                        "{id} {algorithm:?}: the EP allowlist must admit the drafter-appended boot"
                    );
                }
                checked += 1;
            }
        }
        assert!(
            checked >= MIN_DRAFTER_CARRYING_PAIRS,
            "only {checked} drafter-carrying (id, algorithm) pairs reached the \
             assertions; the floor of {MIN_DRAFTER_CARRYING_PAIRS} covers the \
             MiniMax-M3.1 dspark and dflash pairs",
        );
    }
}
