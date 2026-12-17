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

use super::*;
use crate::test_logs::captured_logs;

#[test]
fn ep_idle_step_requires_ep() {
    let idle = Config {
        ep_idle_step: true,
        ..Config::default()
    };
    assert_eq!(
        idle.validate()
            .expect_err("idle stepping is an EP-only mode"),
        "--ep-idle-step requires --ep"
    );
    let ep = Config {
        ep_enabled: true,
        ep_idle_step: true,
        ..Config::default()
    };
    assert_eq!(ep.validate(), Ok(()));
}

/// A zero token budget, which no recorded `max_batch_input_tokens`
/// refuses.
const NO_ROUTED_EXPERT_BUDGET: RoutedExpertRowBudget = RoutedExpertRowBudget {
    enable_chunked_prefill: false,
    max_batch_input_tokens: 0,
    spec_enabled: false,
    num_speculative_tokens: 0,
    per_row_verify: false,
};

/// `hash_of` is what the manifest claims to describe: point it at other
/// content to build a stale manifest.
///
/// `tag` names both the directory and the content, so a test that writes
/// different bytes under one tag must use its own tag: verified manifests
/// are cached per artifact for the process ([`read_input_spec`]), and a
/// second write at the same path with the same size and modification time
/// would be served the first one's.
pub(super) fn mef_with_sidecar(tag: &str, mef_bytes: &[u8], hash_of: &[u8], body: &str) -> String {
    use sha2::{Digest, Sha256};
    let dir = std::env::temp_dir().join(format!("mach-mef-{tag}"));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, mef_bytes).expect("write mef");
    std::fs::write(
        mef.with_extension("input-spec.json"),
        format!(
            r#"{{"mef_sha256": "{:x}", {body}}}"#,
            Sha256::digest(hash_of)
        ),
    )
    .expect("write sidecar");
    mef.to_str().expect("utf8 temp path").to_owned()
}

/// An EP-init beside its forward: the sidecar binds the forward's bytes.
fn ep_init_bound_to(tag: &str, forward: &str) -> String {
    let actual = crate::mef_hash::mef_sha256(forward).expect("hash forward");
    mef_with_sidecar(
        tag,
        tag.as_bytes(),
        tag.as_bytes(),
        &format!(r#""forward_mef_sha256": "{actual}""#),
    )
}

#[test]
fn ep_initializer_binding_requires_the_selected_forward_bytes() {
    let forward = mef_with_sidecar("ep-binding-forward", b"FORWARD", b"FORWARD", "\"x\": 0");
    let bound = ep_init_bound_to("ep-binding-matching", &forward);
    assert_eq!(check_ep_init_binding(&bound, &forward), Ok(()));

    std::fs::write(&forward, b"OTHER-FORWARD").unwrap();
    let error = check_ep_init_binding(&bound, &forward).unwrap_err();
    assert!(error.contains("different forward"), "{error}");

    let legacy = mef_with_sidecar("ep-binding-legacy", b"EP", b"EP", r#""runtime_shapes": {}"#);
    assert_eq!(check_ep_init_binding(&legacy, "absent.mef"), Ok(()));
    let no_sidecar = std::env::temp_dir().join("mach-ep-binding-no-sidecar.mef");
    std::fs::write(&no_sidecar, b"EP").unwrap();
    assert_eq!(
        check_ep_init_binding(no_sidecar.to_str().unwrap(), "absent.mef"),
        Ok(())
    );

    for (tag, value) in [("wrong-type", "42"), ("short", "\"ab\"")] {
        let invalid = mef_with_sidecar(
            &format!("ep-binding-{tag}"),
            b"EP",
            b"EP",
            &format!("\"forward_mef_sha256\": {value}"),
        );
        let error = check_ep_init_binding(&invalid, &forward).unwrap_err();
        assert!(error.contains("forward_mef_sha256"), "{error}");
    }

    std::fs::write(&bound, b"STALE-EP-INIT").unwrap();
    let error = check_ep_init_binding(&bound, &forward).unwrap_err();
    assert!(error.contains("different MEF"), "{error}");
}

/// A spec boot runs every forward on the fused graph, so its EP-init must
/// be the spec export's; the base export's sizes the dispatch buffers for
/// the base graph alone.
#[test]
fn a_spec_boot_binds_the_ep_initializer_to_the_spec_forward() {
    let base = mef_with_sidecar("ep-glm-base", b"BASE", b"BASE", "\"x\": 0");
    let spec = mef_with_sidecar("ep-glm-spec", b"SPEC", b"SPEC", "\"x\": 0");
    let base_ep_init = ep_init_bound_to("ep-glm-base-ep-init", &base);
    let spec_ep_init = ep_init_bound_to("ep-glm-spec-ep-init", &spec);
    let legacy = mef_with_sidecar("ep-glm-legacy", b"OLD", b"OLD", r#""runtime_shapes": {}"#);

    let base_serve = Config {
        model_path: base.clone(),
        ep_enabled: true,
        device_ordinals: (0..8).collect(),
        ..Default::default()
    };
    let forward = base_serve.ep_init_forward_mef_path();
    assert_eq!(forward, base);
    assert_eq!(check_ep_init_binding(&base_ep_init, forward), Ok(()));
    assert!(check_ep_init_binding(&spec_ep_init, forward).is_err());

    let mtp = Config {
        model_path: String::new(),
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Mtp,
            spec_mef_path: spec.clone(),
            ..Default::default()
        },
        ..base_serve.clone()
    };
    let forward = mtp.ep_init_forward_mef_path();
    assert_eq!(forward, spec);
    assert_eq!(check_ep_init_binding(&spec_ep_init, forward), Ok(()));
    let error = check_ep_init_binding(&base_ep_init, forward).unwrap_err();
    assert!(error.contains("different forward"), "{error}");
    assert_eq!(check_ep_init_binding(&legacy, forward), Ok(()));
}

/// A decoder's artifact checks (`.dp.json` and checkpoint-config sidecars)
/// read the MEF that serves the forward. On a spec boot that is the spec
/// MEF, while `model_path` is empty.
#[test]
fn the_forward_mef_is_the_spec_mef_on_a_spec_boot() {
    let plain = Config {
        model_path: "/mefs/base.mef".to_owned(),
        ..Default::default()
    };
    assert_eq!(plain.forward_mef_path(), "/mefs/base.mef");

    let spec = Config {
        model_path: String::new(),
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Mtp,
            spec_mef_path: "/mefs/spec.mef".to_owned(),
            ..Default::default()
        },
        ..plain
    };
    assert_eq!(spec.forward_mef_path(), "/mefs/spec.mef");
}

/// A target whose `DSpark` drafter drafts a block of 7 into its own cache.
fn block_drafter_model() -> ModelParams {
    crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").expect("registered")
}

/// A Qwen-vocabulary model: 901 of its head's 152,576 rows are padding
/// past the sampleable vocabulary, `<think>` is 151,667 and `</think>`
/// 151,668.
fn padded_vocab_model() -> ModelParams {
    ModelParams {
        name: "padded-vocab".into(),
        vocab_size: 152_576,
        sampleable_vocab_size: Some(151_675),
        eos_token_ids: SmallVec::from_slice(&[151_645, 151_643, 151_672]),
        ..ModelParams::default()
    }
}

fn spec(algorithm: SpecAlgorithm, k: usize) -> Config {
    Config {
        spec: SpecDecodeConfig {
            enabled: true,
            k,
            algorithm,
            ..Default::default()
        },
        ..Config::default()
    }
}

fn no_draft_cache_model() -> ModelParams {
    ModelParams {
        mtp_drafter: crate::model_registry::MtpDrafter::Generic,
        ..crate::test_models::windowed_full_hybrid()
    }
}

/// An export whose leaves end with the split record widens each KV record
/// by its last slot, and every slot past a record moves.
#[test]
fn the_split_record_ends_each_kv_record() {
    let model = no_draft_cache_model();
    let plain = &model.input_slots;
    let split = plain.with_kv_mixed_step_split();
    assert_eq!(plain.kv_cache_group_start.as_slice(), &[3, 10]);
    assert_eq!(split.kv_cache_group_start.as_slice(), &[3, 11]);
    assert_eq!(plain.mixed_step_split(0, 0), None);
    assert_eq!(split.mixed_step_split(0, 0), Some(10));
    assert_eq!(split.mixed_step_split(1, 0), Some(18));
    for g in 0..2 {
        assert_eq!(
            split.dispatch_metadata(g, 0),
            plain.dispatch_metadata(g, 0) + g
        );
        assert_eq!(
            split.max_cache_length(g, 0),
            plain.max_cache_length(g, 0) + g
        );
    }
    assert_eq!(split.total_slots(1), plain.total_slots(1).map(|n| n + 2));
    let tp2 = split.device_major(2).expect("compact template");
    assert_eq!(
        tp2.mixed_step_split(0, 1),
        Some(tp2.kv_cache_group_start[0] + 2 * 8 - 1)
    );
    assert!(tp2.validate_device_major(2).is_ok());
}

/// `gen_mef` declares the record on every export, also one with no KV group.
#[test]
fn a_map_without_kv_groups_has_no_split_record() {
    let split = InputSlotMap::default().with_kv_mixed_step_split();
    assert_eq!(split.mixed_step_split(0, 0), None);
}

/// A drafter with its own draft cache and no trained block reaches its
/// draft loop's `K - 1`; a drafter with a trained block reaches its block;
/// one without a draft cache reaches nothing.
fn draft_reach(config: &Config, model: &ModelParams) -> usize {
    config.speculation(model).draft_reach()
}

fn tail(config: &Config, model: &ModelParams) -> usize {
    config.speculation(model).tail()
}

#[test]
fn draft_reach_follows_the_drafting_shape_of_a_drafter() {
    let block = block_drafter_model();
    assert_eq!(spec(SpecAlgorithm::Dspark, 7).k_draft_reach(&block), 0);
    assert_eq!(draft_reach(&spec(SpecAlgorithm::Dspark, 7), &block), 7);

    let none = no_draft_cache_model();
    assert_eq!(draft_reach(&spec(SpecAlgorithm::Mtp, 7), &none), 0);

    assert_eq!(draft_reach(&Config::default(), &block), 0);
}

/// The speculative tail adds the drafter's reach past the two verify spans.
#[test]
fn speculative_tail_adds_the_drafters_reach() {
    assert_eq!(
        tail(&spec(SpecAlgorithm::Dspark, 7), &block_drafter_model()),
        16 + 7
    );
    assert_eq!(
        tail(&spec(SpecAlgorithm::Mtp, 7), &no_draft_cache_model()),
        16
    );
    assert_eq!(tail(&Config::default(), &block_drafter_model()), 0);
}

#[test]
fn strict_load_refuses_a_spec_mef_without_bitmask_acceptance() {
    let spec = |tag: &str, bitmask: bool| {
        let body = format!(r#""acceptance_mode": "greedy", "bitmask_acceptance": {bitmask}"#);
        let mef = mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), &body);
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.spec_mef_path = mef;
        config
    };
    let unmasked = spec("strict-spec-unmasked", false);
    let err = unmasked
        .validate_spec_acceptance_bitmask(&padded_vocab_model(), true)
        .unwrap_err();
    assert!(err.contains("bitmask_acceptance"), "{err}");
    assert_eq!(
        unmasked.validate_spec_acceptance_bitmask(&padded_vocab_model(), false),
        Ok(()),
        "not strict"
    );
    let masked = spec("strict-spec-masked", true);
    assert_eq!(
        masked.validate_spec_acceptance_bitmask(&padded_vocab_model(), true),
        Ok(())
    );
}

#[test]
fn strict_load_refuses_a_sampler_that_cannot_bound_padding_rows() {
    let refusal = padding_bound_refusal(&padded_vocab_model(), true, false).expect("refused");
    assert!(refusal.contains("901 lm_head padding rows"), "{refusal}");
    assert_eq!(
        padding_bound_refusal(&padded_vocab_model(), true, true),
        None,
        "bitmask MEF"
    );
    assert_eq!(
        padding_bound_refusal(&padded_vocab_model(), false, false),
        None,
        "not strict"
    );
    let mut unpadded = padded_vocab_model();
    unpadded.sampleable_vocab_size = None;
    assert_eq!(padding_bound_refusal(&unpadded, true, false), None);
}

fn bare_mef(tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mach-mef-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, b"MEF").expect("write mef");
    mef.to_str().expect("utf8 temp path").to_owned()
}

fn step_budget(max_batch_input_tokens: usize) -> RoutedExpertRowBudget {
    RoutedExpertRowBudget {
        enable_chunked_prefill: true,
        max_batch_input_tokens,
        spec_enabled: false,
        num_speculative_tokens: 0,
        per_row_verify: false,
    }
}

fn check_steps(
    mef: &str,
    model: &ModelParams,
    budget: &RoutedExpertRowBudget,
) -> Result<(), String> {
    check_mef_runtime_shapes_for_model(mef, 32, 32_768, model, 2, None, None, budget)
}

/// An MSA graph is built for one per-step token count, and its prefill
/// plan overruns device memory past it. Every way a step can exceed it is
/// refused: a larger budget, a zero (unlimited) budget, and spec draft
/// rows.
#[test]
fn an_msa_step_is_held_to_the_compiled_token_count() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    let bare = bare_mef("m3-steps-bare");
    let err = check_steps(&bare, &m3, &step_budget(8192)).expect_err("no sidecar");
    assert!(err.contains("does not record"), "{err}");
    let unrecorded = mef_with_sidecar(
        "m3-steps-unrecorded",
        b"MEF-STEPS-UNREC",
        b"MEF-STEPS-UNREC",
        r#""runtime_shapes": {"kv_cache_dtype": "bfloat16"}"#,
    );
    let err = check_steps(&unrecorded, &m3, &step_budget(8192)).expect_err("no budget");
    assert!(err.contains("max_batch_input_tokens"), "{err}");
    let bare = mef_with_sidecar(
        "m3-steps-8192",
        b"MEF-STEPS-8192",
        b"MEF-STEPS-8192",
        r#""runtime_shapes": {"max_batch_input_tokens": 8192}"#,
    );
    assert_eq!(check_steps(&bare, &m3, &step_budget(8192)), Ok(()));
    // A concrete budget over the compiled count is the generic shape
    // mismatch; unlimited (0) lets the shape check pass and the MSA
    // prefill charge (a full step's worth) report the overflow.
    let err = check_steps(&bare, &m3, &step_budget(8193)).expect_err("over the compiled count");
    assert!(err.contains("MEF built for 8192"), "{err}");
    for (why, budget) in [
        ("unlimited", step_budget(0)),
        (
            "unchunked",
            RoutedExpertRowBudget {
                enable_chunked_prefill: false,
                ..step_budget(8192)
            },
        ),
        (
            "spec: 8192 + 32 rows x 2 drafts",
            RoutedExpertRowBudget {
                spec_enabled: true,
                num_speculative_tokens: 2,
                ..step_budget(8192)
            },
        ),
    ] {
        // These stay at or under the compiled count; only the charged
        // computation (which step_token_mismatch owns) can exceed it.
        let err = check_steps(&bare, &m3, &budget).expect_err(why);
        assert!(err.contains("compiled for at most 8192"), "{why}: {err}");
    }

    let recorded = mef_with_sidecar(
        "m3-steps-recorded",
        b"MEF-STEPS",
        b"MEF-STEPS",
        r#""runtime_shapes": {"max_batch_input_tokens": 4096}"#,
    );
    assert_eq!(check_steps(&recorded, &m3, &step_budget(4096)), Ok(()));
    assert!(check_steps(&recorded, &m3, &step_budget(8192)).is_err());
}

/// A per-row verify's logits slot rides every spec row, so it counts against the step budget.
#[test]
fn a_per_row_logits_slot_is_charged_to_the_step_budget() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    let recorded = mef_with_sidecar(
        "m3-per-row-steps",
        b"MEF-STEPS",
        b"MEF-STEPS",
        r#""runtime_shapes": {"max_batch_input_tokens": 16176}"#,
    );
    // The drafts alone fit the record; the per-row slot overflows it.
    let plain = RoutedExpertRowBudget {
        spec_enabled: true,
        num_speculative_tokens: 7,
        ..step_budget(15936)
    };
    assert_eq!(check_steps(&recorded, &m3, &plain), Ok(()));
    let per_row = RoutedExpertRowBudget {
        per_row_verify: true,
        ..plain
    };
    let err = check_steps(&recorded, &m3, &per_row).expect_err("the slot overflows");
    assert!(err.contains("compiled for at most 16176"), "{err}");
    assert!(err.contains("to at most 15920"), "{err}");
}

/// The budget hint asks the refusing charge itself, so it names only a
/// budget that boots, and none when no nonzero budget fits.
#[test]
fn the_budget_hint_names_only_a_budget_the_gate_accepts() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    let recorded = mef_with_sidecar(
        "m3-budget-hint",
        b"MEF-STEPS",
        b"MEF-STEPS",
        r#""runtime_shapes": {"max_batch_input_tokens": 8192}"#,
    );
    let spec = RoutedExpertRowBudget {
        spec_enabled: true,
        num_speculative_tokens: 2,
        ..step_budget(8192)
    };
    let err = check_steps(&recorded, &m3, &spec).expect_err("the draft rows overflow");
    assert!(err.contains("to at most 8128,"), "{err}");
    let hinted = RoutedExpertRowBudget {
        max_batch_input_tokens: 8128,
        ..spec
    };
    assert_eq!(check_steps(&recorded, &m3, &hinted), Ok(()));
    let past = RoutedExpertRowBudget {
        max_batch_input_tokens: 8129,
        ..spec
    };
    assert!(check_steps(&recorded, &m3, &past).is_err());
    // An unlimited budget overflows and names no smaller budget.
    let err = check_steps(&recorded, &m3, &step_budget(0)).expect_err("unlimited");
    assert!(!err.contains("to at most"), "{err}");
    assert!(err.contains("Keep chunked prefill on"), "{err}");
}

/// A boot that leaves --max-batch-input-tokens at the CLI's default
/// stays inside the recorded budget on both per-row layouts: the
/// default chunk is small next to the per-row charge.
#[test]
fn an_omitted_token_budget_boots_on_both_per_row_layouts() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    // The record sits just above the CLI default's per-row charge.
    let recorded = mef_with_sidecar(
        "m3-omitted-budget",
        b"MEF-STEPS",
        b"MEF-STEPS",
        r#""runtime_shapes": {"max_batch_input_tokens": 8464}"#,
    );
    let per_row = RoutedExpertRowBudget {
        spec_enabled: true,
        num_speculative_tokens: 7,
        per_row_verify: true,
        ..step_budget(8192)
    };
    assert_eq!(check_steps(&recorded, &m3, &per_row), Ok(()));
    let block = RoutedExpertRowBudget {
        spec_enabled: true,
        num_speculative_tokens: 7,
        ..step_budget(8192)
    };
    assert_eq!(check_steps(&recorded, &m3, &block), Ok(()));
}

/// Every step kind at the max chunk and 64 rows, on both layouts:
/// the charge is the budget plus the rows the step's logits slots
/// add, and a recorded count between the two layouts' charges
/// accepts the narrow-binding one and refuses the whole-batch one.
#[test]
fn every_step_kind_on_both_layouts_stays_inside_the_recorded_budget() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    // The record fits the block layout's charge exactly; the per-row
    // slot overflows it.
    let recorded = mef_with_sidecar(
        "m3-step-kinds",
        b"MEF-STEPS",
        b"MEF-STEPS",
        r#""runtime_shapes": {"max_batch_input_tokens": 16384}"#,
    );
    let plain = RoutedExpertRowBudget {
        spec_enabled: true,
        num_speculative_tokens: 7,
        ..step_budget(15936)
    };
    // The block layout binds each kind's width at staging, not at the
    // charge: the charge is layout-level, one number for every kind.
    let charged = routed_expert_rows_charged(&plain, 32_768, 64);
    assert_eq!(
        charged, 16384,
        "the block layout's step charge is the budget plus its rows"
    );
    assert_eq!(check_steps(&recorded, &m3, &plain), Ok(()));
    let per_row = RoutedExpertRowBudget {
        per_row_verify: true,
        ..plain
    };
    // The whole-batch per-row layout binds K drafts and K + 1 slots on
    // every kind, so the layout-level charge overflows the record.
    let charged = routed_expert_rows_charged(&per_row, 32_768, 64);
    assert_eq!(charged, 16448, "the per-row layout's step charges the slot");
}

/// An M3 export records its KV dtype; serving it at another is refused
/// before the pool is sized for the wrong bytes.
#[test]
fn an_m3_kv_cache_dtype_must_match_the_export() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    let fp8 = mef_with_sidecar(
        "m3-kv-dtype",
        b"MEF-M3-KV",
        b"MEF-M3-KV",
        r#""runtime_shapes": {"kv_cache_dtype": "float8_e4m3fn", "max_batch_input_tokens": 4096}"#,
    );
    let check = |dtype| {
        check_mef_runtime_shapes_for_model(
            &fp8,
            32,
            32_768,
            &m3,
            2,
            dtype,
            None,
            &step_budget(4096),
        )
    };
    assert_eq!(check(Some("float8_e4m3fn")), Ok(()));
    let err = check(None).expect_err("bf16 against an FP8 export");
    assert!(err.contains("--kv-cache-dtype is bfloat16"), "{err}");
}

#[test]
fn matching_shapes_pass_the_check() {
    let mef = mef_with_sidecar(
        "shapes-agreeing",
        b"MEF-SHAPES",
        b"MEF-SHAPES",
        r#""runtime_shapes": {"max_batch_size": 4, "max_length": 2048,
                "kv_cache_page_size": 128, "kv_cache_dtype": null}"#,
    );
    assert_eq!(
        check_mef_runtime_shapes(&mef, 4, 2048, 128, None, None, &NO_ROUTED_EXPERT_BUDGET),
        Ok(())
    );
    // An unset flag and an explicit bfloat16 name the same storage.
    assert_eq!(
        check_mef_runtime_shapes(
            &mef,
            4,
            2048,
            128,
            Some("bfloat16"),
            Some("bfloat16"),
            &NO_ROUTED_EXPERT_BUDGET
        ),
        Ok(())
    );
}

/// The graph compiles its per-step token budget, and `gen_mef` records it
/// in the sidecar: a runtime budget above it can emit a step wider than
/// the graph was built for, at-or-below merely runs narrower, and a
/// sidecar predating the key is not trusted as a cap.
#[test]
fn a_runtime_token_budget_above_the_compiled_one_is_refused() {
    let mef = mef_with_sidecar(
        "shapes-input-tokens",
        b"MEF-TOKENS",
        b"MEF-TOKENS",
        r#""runtime_shapes": {"max_batch_size": 4, "max_length": 2048,
                "kv_cache_page_size": 128, "max_batch_input_tokens": 8192,
                "kv_cache_dtype": null}"#,
    );
    let over = RoutedExpertRowBudget {
        enable_chunked_prefill: true,
        max_batch_input_tokens: 16384,
        spec_enabled: false,
        num_speculative_tokens: 0,
        per_row_verify: false,
    };
    let err = check_mef_runtime_shapes(&mef, 4, 2048, 128, None, None, &over)
        .expect_err("a 16384-token budget cannot fit a graph compiled for 8192");
    assert!(
        err.contains("--max-batch-input-tokens is 16384, MEF built for 8192"),
        "{err}"
    );

    // At and below the compiled budget the scheduler holds the runtime
    // value, so the step stays at most as wide as the graph was built for.
    let at = RoutedExpertRowBudget {
        max_batch_input_tokens: 8192,
        ..over
    };
    assert_eq!(
        check_mef_runtime_shapes(&mef, 4, 2048, 128, None, None, &at),
        Ok(())
    );
    let under = RoutedExpertRowBudget {
        max_batch_input_tokens: 2048,
        ..over
    };
    assert_eq!(
        check_mef_runtime_shapes(&mef, 4, 2048, 128, None, None, &under),
        Ok(())
    );

    // A sidecar without the key predates the recorded budget; the graph
    // is treated as built for MAX's default, which any budget at or
    // under it respects, so the check stays silent for those old MEFs.
    let legacy = mef_with_sidecar(
        "shapes-input-tokens-legacy",
        b"MEF-TOKENS-LEGACY",
        b"MEF-TOKENS-LEGACY",
        r#""runtime_shapes": {"max_batch_size": 4, "max_length": 2048,
                "kv_cache_page_size": 128, "kv_cache_dtype": null}"#,
    );
    assert_eq!(
        check_mef_runtime_shapes(&legacy, 4, 2048, 128, None, None, &over),
        Ok(())
    );
}

/// `--spec` off (the default) means draft rows never merge into a step
/// regardless of what `--num-speculative-tokens` is set to -- clap keeps
/// its own default even when spec is disabled.
#[test]
fn spec_rows_are_not_charged_when_spec_is_disabled() {
    let budget = RoutedExpertRowBudget {
        enable_chunked_prefill: true,
        max_batch_input_tokens: 8192,
        spec_enabled: false,
        num_speculative_tokens: 2,
        per_row_verify: false,
    };
    assert_eq!(routed_expert_rows_charged(&budget, 2048, 4), 8192);
}

/// `select_decode_requests` always admits up to `max_batch_size` decode
/// rows in the same step, independent of the chunked-prefill budget --
/// a small `--max-batch-input-tokens` only caps the prefill portion.
#[test]
fn chunked_prefill_budget_does_not_cap_decode_batch_size() {
    let budget = RoutedExpertRowBudget {
        enable_chunked_prefill: true,
        max_batch_input_tokens: 8,
        spec_enabled: false,
        num_speculative_tokens: 0,
        per_row_verify: false,
    };
    assert_eq!(routed_expert_rows_charged(&budget, 2048, 32), 32);
}

/// A sidecar predating `--state-pool-dtype` carries no key, so there is
/// nothing to disagree with: such a MEF was necessarily built at the
/// default and must keep running unchecked rather than being refused.
#[test]
fn a_sidecar_without_a_pool_dtype_is_not_a_mismatch() {
    let mef = mef_with_sidecar(
        "shapes-no-pool-dtype",
        b"MEF-NO-POOL",
        b"MEF-NO-POOL",
        r#""runtime_shapes": {"max_batch_size": 4, "max_length": 2048,
                "kv_cache_page_size": 128, "kv_cache_dtype": null}"#,
    );
    assert_eq!(
        check_mef_runtime_shapes(
            &mef,
            4,
            2048,
            128,
            None,
            Some("float32"),
            &NO_ROUTED_EXPERT_BUDGET
        ),
        Ok(())
    );
}

/// The pool buffers are engine-allocated and wired in as graph inputs, so
/// running f32 against a bf16-compiled graph drives f32 bytes into bf16
/// inputs. Without this row the CLI's "must match the MEF" promise was
/// unbacked: the sidecar recorded only the KV dtype.
#[test]
fn a_disagreeing_pool_dtype_is_refused() {
    let mef = mef_with_sidecar(
        "shapes-pool-dtype",
        b"MEF-POOL",
        b"MEF-POOL",
        r#""runtime_shapes": {"max_batch_size": 4, "max_length": 2048,
                "kv_cache_page_size": 128, "kv_cache_dtype": null,
                "state_pool_dtype": "bfloat16"}"#,
    );
    assert_eq!(
        check_mef_runtime_shapes(
            &mef,
            4,
            2048,
            128,
            None,
            Some("bfloat16"),
            &NO_ROUTED_EXPERT_BUDGET
        ),
        Ok(())
    );
    assert_eq!(
        check_mef_runtime_shapes(&mef, 4, 2048, 128, None, None, &NO_ROUTED_EXPERT_BUDGET),
        Ok(())
    );
    let err = check_mef_runtime_shapes(
        &mef,
        4,
        2048,
        128,
        None,
        Some("float32"),
        &NO_ROUTED_EXPERT_BUDGET,
    )
    .expect_err("f32 against a bf16 pool must be refused");
    assert!(
        err.contains("--state-pool-dtype is float32, MEF built for bfloat16"),
        "{err}"
    );
}

fn resident_config(mef_path: &str) -> Config {
    Config {
        model_path: mef_path.to_owned(),
        ..Config::default()
    }
}

/// A verified sidecar passes, and a MEF exported without `--input-spec`
/// at all goes unchecked.
#[test]
fn a_verified_or_missing_sidecar_passes() {
    let mef = mef_with_sidecar(
        "resident-verified",
        b"MEF-VERIFIED",
        b"MEF-VERIFIED",
        r#""acceptance_mode": "greedy""#,
    );
    assert_eq!(resident_config(&mef).validate_resident_mef(), Ok(()));

    let bare = std::env::temp_dir().join("mach-mef-no-sidecar.mef");
    let bare = bare.to_str().expect("utf8 temp path");
    assert_eq!(resident_config(bare).validate_resident_mef(), Ok(()));
}

/// A test-only export is refused at boot, as the base MEF or the spec MEF,
/// whatever else its sidecar records.
#[test]
fn a_test_mutation_sidecar_is_refused() {
    let mutant = mef_with_sidecar(
        "test-mutation",
        b"MEF-MUTANT",
        b"MEF-MUTANT",
        r#""test_mutation": "accept_one_extra""#,
    );
    let err = resident_config(&mutant)
        .validate_resident_mef()
        .expect_err("a test-only base MEF");
    assert!(err.contains("test-only export"), "{err}");

    let base = mef_with_sidecar(
        "test-mutation-base",
        b"MEF-PLAIN",
        b"MEF-PLAIN",
        r#""acceptance_mode": "greedy""#,
    );
    let mut spec = resident_config(&base);
    assert_eq!(spec.validate_resident_mef(), Ok(()));
    spec.spec = SpecDecodeConfig {
        enabled: true,
        spec_mef_path: mutant,
        ..SpecDecodeConfig::default()
    };
    let err = spec
        .validate_resident_mef()
        .expect_err("a test-only spec MEF");
    assert!(err.contains("test-only export"), "{err}");
}

/// An artifact's digest is cached for the process, and the key is what makes
/// that safe: the path, length and modification time plus the inode and
/// change time a rewrite cannot preserve. A hit skips hashing the artifact;
/// anything that moves it re-hashes. Every manifest reader asks for the same
/// digest, and on a spec MEF hashing it means streaming hundreds of
/// gigabytes.
#[test]
fn a_hashed_artifact_is_cached_until_it_moves() {
    let bytes = b"MEF-CACHED";
    let mef = mef_with_sidecar(
        "sidecar-cache",
        bytes,
        bytes,
        r#""engine_owned_weights": false"#,
    );
    let path = std::path::Path::new(&mef);
    assert!(read_input_spec(&mef).expect("verified").is_some());

    // A digest whose key is younger than the racy margin is neither trusted
    // on a hit nor cached on the way out, so the first read leaves the cache
    // empty. Wait past the margin: the next read hashes once, caches the now
    // settled key, and the read after it is answered from the cache instead
    // of streaming the artifact again.
    std::thread::sleep(crate::mef_hash::RACY_MARGIN + std::time::Duration::from_millis(200));
    let passes = crate::mef_hash::hash_passes();
    assert!(read_input_spec(&mef).expect("verified again").is_some());
    assert_eq!(
        crate::mef_hash::hash_passes(),
        passes + 1,
        "a fresh artifact's digest was not cached, so this read hashes it"
    );
    assert!(read_input_spec(&mef).expect("verified once more").is_some());
    assert_eq!(
        crate::mef_hash::hash_passes(),
        passes + 1,
        "a settled artifact is not hashed twice"
    );

    // Rewriting the artifact in place keeps its length, and the mtime can
    // be put back, but the write moves the change time — which userspace
    // cannot set — so the next reader re-hashes and refuses a sidecar that
    // described the old bytes.
    let stamp = std::fs::metadata(path).expect("metadata").modified();
    std::fs::write(path, b"MEF-OTHER!").expect("same-length bytes");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open");
    file.set_modified(stamp.expect("mtime"))
        .expect("restore mtime");
    let err = read_input_spec(&mef).expect_err("a rewritten artifact");
    assert!(err.contains("describes a different MEF"), "{err}");

    // A re-export moves the artifact too, and the sidecar written for it
    // verifies again.
    let reexported = mef_with_sidecar(
        "sidecar-cache-reexported",
        b"MEF-REEXPORTED",
        b"MEF-REEXPORTED",
        r#""engine_owned_weights": false"#,
    );
    assert!(
        read_input_spec(&reexported)
            .expect("a fresh sidecar verifies")
            .is_some()
    );
}

/// A temp `<mef>.input-spec.json` for `read_module_api` — the tolerant
/// reader, so no sha256 binding, just a body beside a dummy MEF.
fn mef_with_plain_sidecar(tag: &str, body: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mach-mef-api-{tag}"));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, b"MEF").expect("write mef");
    std::fs::write(mef.with_extension("input-spec.json"), body).expect("write sidecar");
    mef.to_str().expect("utf8 temp path").to_owned()
}

/// The reader's silence contract: a missing sidecar, or one predating
/// the key, is v2 — exactly the MEFs that predate `ModuleV3`. What is
/// refused is a value that is neither, so an export typo fails at boot
/// instead of silently serving a v2 layout against a v3 graph.
#[test]
fn read_module_api_defaults_to_v2_and_refuses_unknown_values() {
    let missing = {
        let dir = std::env::temp_dir().join("mach-mef-api-missing");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mef = dir.join("model.mef");
        std::fs::write(&mef, b"MEF").expect("write mef");
        mef.to_str().expect("utf8 temp path").to_owned()
    };
    assert_eq!(read_module_api(&missing), Ok(ModuleApi::V2));
    assert_eq!(
        read_module_api(&mef_with_plain_sidecar("empty", "{}")),
        Ok(ModuleApi::V2)
    );
    assert_eq!(
        read_module_api(&mef_with_plain_sidecar("v2", r#"{"module_api": "v2"}"#)),
        Ok(ModuleApi::V2)
    );
    assert_eq!(
        read_module_api(&mef_with_plain_sidecar("v3", r#"{"module_api": "v3"}"#)),
        Ok(ModuleApi::V3)
    );
    let err = read_module_api(&mef_with_plain_sidecar("v4", r#"{"module_api": "v4"}"#))
        .expect_err("an unknown module_api string must be refused");
    assert!(err.contains("v4"), "{err}");
    assert!(err.contains("input-spec.json"), "{err}");
    let err = read_module_api(&mef_with_plain_sidecar("numeric", r#"{"module_api": 3}"#))
        .expect_err("a non-string module_api must be refused");
    assert!(err.contains('3'), "{err}");
}

#[test]
fn every_disagreeing_shape_is_named_at_once() {
    let mef = mef_with_sidecar(
        "shapes-mismatch",
        b"MEF-MISMATCH",
        b"MEF-MISMATCH",
        r#""runtime_shapes": {"max_batch_size": 4, "max_length": 2048,
                "kv_cache_page_size": 128, "kv_cache_dtype": "float8_e4m3fn"}"#,
    );
    let err = check_mef_runtime_shapes(&mef, 32, 4096, 256, None, None, &NO_ROUTED_EXPERT_BUDGET)
        .expect_err("every field disagrees");
    for named in [
        "--max-batch-size is 32, MEF built for 4",
        "--max-length is 4096, MEF built for 2048",
        "KV page size (model registry for --model-id) is 256, MEF built for 128",
        "--kv-cache-dtype is bfloat16, MEF built for float8_e4m3fn",
    ] {
        assert!(err.contains(named), "{named:?} missing from {err}");
    }
}

#[test]
fn a_sidecar_bound_to_another_mef_is_rejected() {
    let mef = mef_with_sidecar(
        "shapes-stale",
        b"MEF-NEW",
        b"MEF-NEW",
        r#""runtime_shapes": {"max_batch_size": 4}"#,
    );
    std::fs::write(&mef, b"MEF-REEXPORTED").expect("re-export in place");
    let err = check_mef_runtime_shapes(&mef, 4, 2048, 128, None, None, &NO_ROUTED_EXPERT_BUDGET)
        .expect_err("the hash no longer matches");
    assert!(err.contains("describes a different MEF"), "{err}");
}

#[test]
fn an_absent_sidecar_leaves_nothing_to_check() {
    let dir = std::env::temp_dir().join("mach-mef-absent");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, b"MEF-BARE").expect("write mef");
    let _ = std::fs::remove_file(mef.with_extension("input-spec.json"));
    assert_eq!(
        check_mef_runtime_shapes(
            mef.to_str().expect("utf8"),
            1,
            1,
            1,
            Some("float8_e4m3fn"),
            None,
            &NO_ROUTED_EXPERT_BUDGET,
        ),
        Ok(()),
        "an absent sidecar is silence, not disagreement",
    );
}

/// The existence probe the executor's pre-decode-view bind keys on: a
/// missing sidecar is an old export, a present one is not.
#[test]
fn input_spec_exists_reports_only_a_present_sidecar() {
    let dir = std::env::temp_dir().join(format!("mach-mef-exists-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, b"MEF").expect("write mef");
    let _ = std::fs::remove_file(mef.with_extension("input-spec.json"));
    let path = mef.to_str().expect("utf8 temp path").to_owned();
    assert!(!input_spec_exists(&path));
    std::fs::write(mef.with_extension("input-spec.json"), "not json").expect("write sidecar");
    assert!(input_spec_exists(&path));
    assert!(read_input_spec_manifest(&path).is_none());
}

/// A fully declaring dflash2 export at the matching flags is the happy
/// path; every field below tears one thing loose from it.
fn dflash2_sidecar(tag: &str) -> String {
    mef_with_sidecar(
        tag,
        b"MEF-DFLASH2",
        b"MEF-DFLASH2",
        r#""speculative_method": "dflash2", "acceptance_mode": "stochastic",
               "per_row_sampling_acceptance": true,
               "runtime_shapes": {"num_speculative_tokens": 7,
                "spec_block_size": 8, "draft_kv_cache_dtype": "bfloat16"}"#,
    )
}

#[test]
fn ring_len_follows_the_verify_window_up_to_the_longest_compiled_length() {
    let ring = RingPoolConfig {
        num_key_heads: 16,
        kernels: RingKernels::GatedDelta,
        ring_len: 4,
        record_stride: 640,
    };
    for (window, want) in [
        (2, 2),
        (3, 4),
        (4, 4),
        (5, 8),
        (8, 8),
        (9, 16),
        (16, 16),
        (17, 4),
    ] {
        assert_eq!(ring.fitted_to_window(window).ring_len, want, "{window}");
    }
}

#[test]
fn a_gated_delta_ring_fits_a_nine_token_window_to_sixteen() {
    let ring = RingPoolConfig {
        num_key_heads: 16,
        kernels: RingKernels::GatedDelta,
        ring_len: 4,
        record_stride: 640,
    };
    assert_eq!(
        ring.fit_to_window(9),
        Ok(RingPoolConfig {
            ring_len: 16,
            ..ring
        })
    );
}

#[test]
fn a_kda_ring_refuses_a_nine_token_window() {
    let ring = RingPoolConfig {
        num_key_heads: 64,
        kernels: RingKernels::Kda,
        ring_len: 4,
        record_stride: 384,
    };
    let err = ring.fit_to_window(9).expect_err("KDA stops at 8");
    assert!(err.contains("1 + k > ring_len"), "{err}");
}

#[test]
fn spec_sidecar_matching_declarations_pass() {
    let mef = dflash2_sidecar("spec-agreeing");
    assert_eq!(
        check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, Some("bfloat16"), None),
        Ok(false)
    );
    // An engine with no draft group configured checks nothing against
    // the declared draft dtype.
    assert_eq!(
        check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, None, None),
        Ok(false)
    );
}

/// The fused `DSpark` drafter computes the head-free source alone:
/// the sidecar's `draft_score_source` is admitted under a per-row
/// verify and refused without one.
#[test]
fn draft_score_source_pairs_with_the_m31_drafter() {
    use crate::model_registry::DraftScoreSource;
    const M31: &str = "modular/MiniMax-M3.1-preview-tp";
    let sidecar = |tag: &str, per_row: bool, shapes: &str| {
        mef_with_sidecar(
            tag,
            b"MEF-SRC-PAIR",
            b"MEF-SRC-PAIR",
            &format!(
                r#""acceptance_mode": "stochastic", "per_row_verify": {per_row},
                       "runtime_shapes": {{{shapes}}}"#
            ),
        )
    };
    let resolve = |mef: &str| SpecMefCapabilities::resolve(mef);

    let mef = sidecar(
        "src-m31-head-free",
        true,
        r#""draft_score_source": "head_free""#,
    );
    assert_eq!(
        spec_confidence_outputs(M31, SpecAlgorithm::Dspark, &resolve(&mef)),
        Ok(ConfidenceOutputs {
            verify_lengths: true,
            source: Some(DraftScoreSource::HeadFree),
        })
    );
    let mef = sidecar(
        "src-m31-head-free-alone",
        false,
        r#""draft_score_source": "head_free""#,
    );
    let error = spec_confidence_outputs(M31, SpecAlgorithm::Dspark, &resolve(&mef))
        .expect_err("a source without per_row_verify never reaches the outputs");
    assert!(error.contains("without per_row_verify"), "{error}");
}

/// A block draft that samples its own proposals carries no confidence
/// outputs in its ABI, so a sidecar declaring both is refused.
#[test]
fn per_row_verify_refuses_a_sampling_block_draft() {
    const M31: &str = "modular/MiniMax-M3.1-preview-tp";
    let sidecar = |tag: &str, body: &str| {
        mef_with_sidecar(
            tag,
            b"MEF-PRV-BLOCK",
            b"MEF-PRV-BLOCK",
            &format!(r#""acceptance_mode": "stochastic", {body}"#),
        )
    };
    let resolve = |mef: &str| SpecMefCapabilities::resolve(mef);

    // Sampled proposals beside a per-row verify: refused, naming both.
    let mef = sidecar(
        "prv-block-sampled",
        r#""per_row_sampling_acceptance": true, "per_row_verify": true,
               "runtime_shapes": {"draft_proposal": "sampled"}"#,
    );
    let error = spec_confidence_outputs(M31, SpecAlgorithm::Dspark, &resolve(&mef))
        .expect_err("a sampling block draft carries no confidence outputs");
    assert!(
        error.contains("per_row_verify") && error.contains("samples its own proposals"),
        "{error}"
    );

    // The plain per-row export boots: argmax drafts beside the
    // stochastic, per-row-sampled acceptance gen_mef writes by default.
    let mef = sidecar(
        "prv-block-argmax",
        r#""per_row_sampling_acceptance": true, "per_row_verify": true,
               "runtime_shapes": {"draft_proposal": "argmax"}"#,
    );
    assert_eq!(
        spec_confidence_outputs(M31, SpecAlgorithm::Dspark, &resolve(&mef)),
        Ok(ConfidenceOutputs {
            verify_lengths: true,
            source: Some(crate::model_registry::DraftScoreSource::HeadFree),
        })
    );

    // A malformed proposal key is a refusal, never a guess.
    let mef = sidecar(
        "prv-block-malformed",
        r#""per_row_verify": true,
               "runtime_shapes": {"draft_proposal": "top"}"#,
    );
    let error = spec_confidence_outputs(M31, SpecAlgorithm::Dspark, &resolve(&mef))
        .expect_err("a malformed draft_proposal refuses the boot");
    assert!(
        error.contains(r#"draft_proposal is recorded as "top""#),
        "{error}"
    );
}

/// The scheduler's switch reads the resolved sidecar: on for a per-row
/// MEF, off for a plain one and for spec off.
#[test]
fn per_row_verify_in_effect_reads_the_resolved_sidecar() {
    let sidecar = |tag: &str, body: &str| {
        mef_with_sidecar(
            tag,
            b"MEF-PRV-PRED",
            b"MEF-PRV-PRED",
            &format!(r#""acceptance_mode": "stochastic", {body}"#),
        )
    };
    let config_over = |mef: &str| {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.algorithm = SpecAlgorithm::Dspark;
        config.spec.spec_mef_path = mef.to_owned();
        config
    };

    let mef = sidecar("prv-pred-on", r#""per_row_verify": true"#);
    assert!(config_over(&mef).per_row_verify_in_effect());

    let mef = sidecar("prv-pred-plain", r#""runtime_shapes": {}"#);
    assert!(!config_over(&mef).per_row_verify_in_effect());

    let mef = sidecar("prv-pred-off", r#""runtime_shapes": {}"#);
    let mut config = config_over(&mef);
    config.spec.enabled = false;
    assert!(!config.per_row_verify_in_effect());
}

/// The rollback mode is the side of the spec ABI the arity cannot name:
/// an absent key is the snapshot default every pre-ring export was taken
/// at, `ring` is reported to the caller (which sizes and binds for it),
/// and anything else is refused rather than guessed.
#[test]
#[allow(clippy::too_many_lines)]
fn spec_sidecar_reports_the_ring_rollback_mode() {
    let sidecar = |tag: &str, mode: &str| {
        mef_with_sidecar(
            tag,
            b"MEF-RING",
            b"MEF-RING",
            &format!(
                r#""speculative_method": "mtp", "acceptance_mode": "greedy",
                       "runtime_shapes": {{"num_speculative_tokens": 3,
                        "recurrent_state_rollback": "{mode}"}}"#
            ),
        )
    };
    assert_eq!(
        check_spec_mef_sidecar(
            &sidecar("spec-ring", "ring"),
            SpecAlgorithm::Mtp,
            3,
            None,
            None,
        ),
        Ok(true),
    );
    assert_eq!(
        check_spec_mef_sidecar(
            &sidecar("spec-snapshot-mode", "snapshot"),
            SpecAlgorithm::Mtp,
            3,
            None,
            None,
        ),
        Ok(false),
    );
    let err = check_spec_mef_sidecar(
        &sidecar("spec-rollback-garbage", "copy"),
        SpecAlgorithm::Mtp,
        3,
        None,
        None,
    )
    .expect_err("an unknown rollback mode must not boot");
    assert!(err.contains("not 'snapshot', 'ring'"), "{err}");

    // The DFlash2 graph rolls back through the same ring as MTP, so its
    // ring export is reported to the caller like MTP's. Any other
    // algorithm has no ring form and is refused before any input is bound.
    let dflash2_ring = mef_with_sidecar(
        "spec-ring-dflash2",
        b"MEF-DFLASH2-RING",
        b"MEF-DFLASH2-RING",
        r#""speculative_method": "dflash2", "acceptance_mode": "greedy",
               "runtime_shapes": {"num_speculative_tokens": 7,
                "spec_block_size": 8, "draft_kv_cache_dtype": "bfloat16",
                "recurrent_state_rollback": "ring"}"#,
    );
    assert_eq!(
        check_spec_mef_sidecar(
            &dflash2_ring,
            SpecAlgorithm::Dflash2,
            7,
            Some("bfloat16"),
            Some(8),
        ),
        Ok(true),
    );
    let ring_shapes = serde_json::json!(
        {"runtime_shapes": {"recurrent_state_rollback": "ring"}});
    let err = rollback_mode_of(&ring_shapes, SpecAlgorithm::Dflash, "x.json")
        .expect_err("only the Qwen graphs have a ring export");
    assert!(err.contains("snapshot state tail"), "{err}");

    // An entry that is not a mode name binds no rollback this engine
    // has, so it is refused under every algorithm rather than read as
    // the snapshot default.
    let mapping = serde_json::json!(
        {"runtime_shapes": {"recurrent_state_rollback":
          {"mode": "ring", "ring_length": 8, "record_stride": 384}}});
    for algorithm in [SpecAlgorithm::Dspark, SpecAlgorithm::Mtp] {
        let err = rollback_mode_of(&mapping, algorithm, "x.json")
            .expect_err("a mapping entry is no mode name");
        assert!(err.contains("not a mode name"), "{err}");
    }

    // Replay is a DSpark graph's, and only a pooled block drafter's model
    // may bind it: M3.1's attention-only drafter has no state tail to
    // replay into.
    let replay = serde_json::json!(
        {"runtime_shapes": {"recurrent_state_rollback": "replay"}});
    assert_eq!(
        rollback_mode_of(&replay, SpecAlgorithm::Dspark, "x.json"),
        Ok(StateRollback::Replay),
    );
    assert!(rollback_mode_of(&replay, SpecAlgorithm::Dflash, "x.json").is_err());
    let m31 = "modular/MiniMax-M3.1-preview-tp";
    let err = check_replay_rollback(m31, SpecAlgorithm::Dspark, StateRollback::Replay, "m")
        .expect_err("a stateless drafter binds no replay tail");
    assert!(err.contains("no replay state tail"), "{err}");
    assert_eq!(
        check_replay_rollback(m31, SpecAlgorithm::Dspark, StateRollback::Snapshot, "m"),
        Ok(()),
    );
}

/// K has no upper bound anywhere in the engine and the draft-token graph
/// inputs are dynamic-shaped, so the sidecar is the ONLY place a
/// K/MEF mismatch can be caught.
#[test]
fn spec_sidecar_k_mismatch_is_refused() {
    let mef = dflash2_sidecar("spec-k-mismatch");
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 3, Some("bfloat16"), None)
        .expect_err("K = 3 against a K = 7 export");
    assert!(err.contains("--num-speculative-tokens is 3"), "{err}");
    assert!(err.contains("K = 7"), "{err}");
}

/// The block is a structural property of the drafter — the convolution
/// zeroes its `t-1` tap at block-local position 0 — so an export whose
/// block disagrees with `K + 1` is refused, not warned about.
#[test]
fn spec_sidecar_block_size_mismatch_is_refused() {
    // K agrees, so the block check is the only thing firing: an export
    // whose own two fields disagree (K = 7 but block 16) is exactly the
    // inconsistency recording both is meant to catch.
    let mef = mef_with_sidecar(
        "spec-block-mismatch",
        b"MEF-BLOCK",
        b"MEF-BLOCK",
        r#""speculative_method": "dflash2", "acceptance_mode": "greedy",
               "runtime_shapes": {"num_speculative_tokens": 7,
                "spec_block_size": 16, "draft_kv_cache_dtype": "bfloat16"}"#,
    );
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, None, None)
        .expect_err("a block-8 flag against a block-16 export");
    assert!(err.contains("block size 16"), "{err}");
}

/// The drafter's own export fills the draft cache, so an unrecorded
/// dtype is not "nothing to check" — it is the one statement that could
/// have caught a drafter writing a width the cache was not sized for.
/// Block drafting therefore fails closed on it, as it does on the block.
#[test]
fn spec_sidecar_absent_draft_kv_dtype_fails_closed_for_dflash2() {
    // Every other field the check reads is present, so the absent draft
    // dtype is the only thing left to refuse on.
    let mef = mef_with_sidecar(
        "spec-no-draft-dtype",
        b"MEF-NO-DRAFT-DTYPE",
        b"MEF-NO-DRAFT-DTYPE",
        r#""speculative_method": "dflash2", "acceptance_mode": "greedy",
               "runtime_shapes": {"num_speculative_tokens": 7,
                "spec_block_size": 8}"#,
    );
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, Some("bfloat16"), None)
        .expect_err("dflash2 requires a declared draft KV dtype");
    assert!(err.contains("draft_kv_cache_dtype"), "{err}");
    // The runtime side being absent must not buy the export an exemption:
    // it is the sidecar's silence that is refused, not the disagreement.
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, None, None)
        .expect_err("an unconfigured draft group does not excuse silence");
    assert!(err.contains("draft_kv_cache_dtype"), "{err}");
}

/// MTP's deployed exports predate the field, so the same silence stays
/// a log line there.
#[test]
fn spec_sidecar_absent_draft_kv_dtype_is_tolerated_for_mtp() {
    let mef = mef_with_sidecar(
        "spec-mtp-no-draft-dtype",
        b"MEF-MTP-NO-DRAFT-DTYPE",
        b"MEF-MTP-NO-DRAFT-DTYPE",
        r#""speculative_method": "mtp", "acceptance_mode": "greedy",
               "runtime_shapes": {"num_speculative_tokens": 7}"#,
    );
    assert_eq!(
        check_spec_mef_sidecar(&mef, SpecAlgorithm::Mtp, 7, Some("bfloat16"), None),
        Ok(false)
    );
}

/// The registry, the CLI selection, and the sidecar are three statements
/// of one fact; the sidecar disagreeing with the selection is a startup
/// error in both directions.
#[test]
fn spec_sidecar_method_mismatch_is_refused() {
    let mef = dflash2_sidecar("spec-method-mismatch");
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Mtp, 7, None, None)
        .expect_err("an MTP selection against a dflash2 export");
    assert!(err.contains("dflash2"), "{err}");

    let mtp = mef_with_sidecar(
        "spec-method-mtp",
        b"MEF-MTP",
        b"MEF-MTP",
        r#""speculative_method": "mtp",
               "runtime_shapes": {"num_speculative_tokens": 3}"#,
    );
    let err = check_spec_mef_sidecar(&mtp, SpecAlgorithm::Dflash2, 3, None, None)
        .expect_err("a dflash2 selection against an MTP export");
    assert!(err.contains("\"mtp\""), "{err}");
}

/// A sidecar that records no `speculative_method` belongs to a base
/// export, or a spec export older than the field, so `--spec` refuses it
/// whatever the algorithm, as it does a MEF with no sidecar at all; one
/// that records it refuses a plain boot.
#[test]
fn the_sidecar_s_speculative_method_tells_spec_from_base() {
    let quiet = mef_with_sidecar(
        "spec-quiet",
        b"MEF-QUIET",
        b"MEF-QUIET",
        r#""acceptance_mode": "greedy",
               "runtime_shapes": {"max_batch_size": 8, "max_length": 4096,
                "kv_cache_page_size": 256, "kv_cache_dtype": "float8_e4m3fn"}"#,
    );
    for (algorithm, k) in [(SpecAlgorithm::Mtp, 3), (SpecAlgorithm::Dflash2, 7)] {
        let err = check_spec_mef_sidecar(&quiet, algorithm, k, None, None)
            .expect_err("a sidecar without a method names no spec export");
        assert!(err.contains("speculative_method"), "{err}");
    }
    let spec = mef_with_sidecar(
        "spec-declared",
        b"MEF-SPEC",
        b"MEF-SPEC",
        r#""speculative_method": "mtp""#,
    );
    let model = crate::test_models::windowed_full_hybrid();
    let err = check_mef_runtime_shapes_for_model(
        &spec,
        16,
        4096,
        &model,
        1,
        None,
        None,
        &NO_ROUTED_EXPERT_BUDGET,
    )
    .expect_err("a plain boot never serves a fused spec MEF");
    assert!(err.contains("--spec"), "{err}");

    let dir = std::env::temp_dir().join("mach-mef-spec-absent");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, b"MEF-SPEC-BARE").expect("write mef");
    let _ = std::fs::remove_file(mef.with_extension("input-spec.json"));
    let path = mef.to_str().expect("utf8");
    for (algorithm, k) in [(SpecAlgorithm::Mtp, 3), (SpecAlgorithm::Dflash2, 7)] {
        let err = check_spec_mef_sidecar(path, algorithm, k, None, None)
            .expect_err("no sidecar names no spec export");
        assert!(err.contains("is missing"), "{err}");
    }
}

/// A spec boot serves from the spec MEF alone, so the spec MEF's recorded
/// shapes are the ones held to the runtime flags: a page size, batch or
/// per-step budget the graph was not compiled for is refused by name.
#[test]
fn spec_mef_runtime_shapes_are_checked_against_the_spec_mef() {
    let model = crate::test_models::windowed_full_hybrid();
    let spec = |tag: &str, page: usize| {
        mef_with_sidecar(
            tag,
            tag.as_bytes(),
            tag.as_bytes(),
            &format!(
                r#""speculative_method": "mtp",
                       "runtime_shapes": {{"max_batch_size": 32, "max_length": 32768,
                        "kv_cache_page_size": {page}, "max_batch_input_tokens": 8192}}"#
            ),
        )
    };
    let check = |mef: &str, batch: usize, chunk: usize| {
        check_spec_mef_runtime_shapes_for_model(
            mef,
            batch,
            32_768,
            &model,
            1,
            None,
            None,
            &step_budget(chunk),
        )
    };
    let matching = spec("spec-shapes-p128", model.page_size);
    assert_eq!(check(&matching, 32, 8_192), Ok(()));
    let batch = check(&matching, 16, 8_192).expect_err("batch-32 export at batch 16");
    assert!(batch.contains("--max-batch-size is 16"), "{batch}");
    let chunk = check(&matching, 32, 16_384).expect_err("chunk above the compiled budget");
    assert!(
        chunk.contains("--max-batch-input-tokens is 16384"),
        "{chunk}"
    );

    let wrong_page = spec("spec-shapes-p256", 2 * model.page_size);
    let page = check(&wrong_page, 32, 8_192).expect_err("a page-256 export for a page-128 model");
    assert!(page.contains("KV page size"), "{page}");
}

/// The draft cache's dtype comes from the drafter's export; a config that
/// disagrees (e.g. a pin the export does not match) must be refused, and
/// a stale manifest must not be trusted for any of it.
#[test]
fn spec_sidecar_draft_dtype_mismatch_and_stale_manifest_are_refused() {
    let mef = dflash2_sidecar("spec-draft-dtype");
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, Some("float8_e4m3fn"), None)
        .expect_err("an fp8 draft group against a bf16 export");
    assert!(err.contains("bfloat16"), "{err}");

    let stale = dflash2_sidecar("spec-stale");
    std::fs::write(&stale, b"MEF-REEXPORTED").expect("re-export in place");
    let err = check_spec_mef_sidecar(&stale, SpecAlgorithm::Mtp, 3, None, None)
        .expect_err("the hash no longer matches");
    assert!(err.contains("describes a different MEF"), "{err}");
}

/// `DFlash` decouples K from the drafter's trained block, so the export
/// must record exactly the registry's block whatever K is, and K + 1 must
/// fit in it.
#[test]
fn spec_sidecar_dflash_checks_k_and_the_trained_block_exactly() {
    let export = |tag: &str, k: usize, block: usize| {
        let body = format!(
            r#""speculative_method": "dflash", "acceptance_mode": "greedy",
                   "runtime_shapes": {{"num_speculative_tokens": {k},
                    "spec_block_size": {block}, "draft_kv_cache_dtype": "bfloat16"}}"#
        );
        mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), &body)
    };
    for k in [3, 7] {
        let mef = export(&format!("dflash-k{k}"), k, 8);
        assert_eq!(
            check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash, k, Some("bfloat16"), Some(8)),
            Ok(false),
            "K = {k} verifies inside the 8-wide block",
        );
    }

    let mef = export("dflash-k-mismatch", 7, 8);
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash, 3, None, Some(8))
        .expect_err("a K = 3 flag against a K = 7 export");
    assert!(err.contains("K = 7"), "{err}");

    // K + 1 = 8 would pass the coupled rule; the trained block is 8.
    let mef = export("dflash-block-mismatch", 7, 7);
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash, 7, None, Some(8))
        .expect_err("an export at block 7 against a drafter trained at 8");
    assert!(err.contains("block size 7"), "{err}");

    let mef = export("dflash-k-too-wide", 8, 8);
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash, 8, None, Some(8))
        .expect_err("K + 1 = 9 does not fit an 8-wide block");
    assert!(err.contains("at most 7"), "{err}");

    let mef = mef_with_sidecar(
        "dflash-no-block",
        b"MEF-DFLASH-NO-BLOCK",
        b"MEF-DFLASH-NO-BLOCK",
        r#""speculative_method": "dflash", "acceptance_mode": "greedy",
               "runtime_shapes": {"num_speculative_tokens": 7,
                "draft_kv_cache_dtype": "bfloat16"}"#,
    );
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash, 7, None, Some(8))
        .expect_err("a block drafter must record its block");
    assert!(err.contains("spec_block_size"), "{err}");
}

/// MiniMax-M3.1's `DSpark` drafter samples from its anchor slot: K = 7
/// fills its 7-wide block and verifies eight rows, which the coupled
/// `K + 1 <= block` rule refuses. The anchor rule takes K up to the block
/// and still pins the recorded block.
#[test]
fn spec_sidecar_anchor_block_admits_k_equal_to_the_block() {
    const M31: &str = "modular/MiniMax-M3.1-preview-tp";
    let export = |tag: &str, k: usize, block: usize| {
        let body = format!(
            r#""speculative_method": "dflash", "acceptance_mode": "greedy",
                   "runtime_shapes": {{"num_speculative_tokens": {k},
                    "spec_block_size": {block}, "draft_kv_cache_dtype": "bfloat16"}}"#
        );
        mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), &body)
    };
    let mef = export("m31-dspark-k7", 7, 7);
    assert_eq!(
        check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 7, Some("bfloat16")),
        Ok(false),
    );
    let coupled = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash, 7, None, Some(7))
        .expect_err("the coupled rule caps K at block - 1");
    assert!(coupled.contains("at most 6"), "{coupled}");

    let mef = export("m31-dspark-k8", 8, 7);
    let err = check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 8, None)
        .expect_err("K past the anchor block");
    assert!(err.contains("at most 7"), "{err}");

    // A K + 1 export (the gen_mef default before it read the built
    // widths) records block 8, which this drafter never drafts.
    let mef = export("m31-dspark-block8", 7, 8);
    let err = check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 7, None)
        .expect_err("block 8 against the 7-wide drafter");
    assert!(err.contains("block size 8"), "{err}");
}

/// M3.1's `DSpark` graph is registered under two names — `dspark`, MAX's
/// and production's, and `dflash`, its first exports' — so every
/// CLI-selection × sidecar-spelling pair boots, and every other method
/// string still refuses with the cross-family message. The strictness
/// lives in the drafter's `methods` set, not a model special case: the
/// EP8/DP8 entry (pinned to `dspark` alone) refuses the cross-spelling
/// through the same code path.
#[test]
fn spec_sidecar_serves_m31_under_both_registered_method_names() {
    const M31: &str = "modular/MiniMax-M3.1-preview-tp";
    const DSPARK_ONLY: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let export = |tag: &str, method: &str| {
        let body = format!(
            r#""speculative_method": "{method}", "acceptance_mode": "greedy",
                   "runtime_shapes": {{"num_speculative_tokens": 7,
                    "spec_block_size": 7, "draft_kv_cache_dtype": "bfloat16"}}"#
        );
        mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), &body)
    };
    // The four in-family pairs all boot: either name selects the graph,
    // and either name may be what the export recorded.
    for algorithm in [SpecAlgorithm::Dspark, SpecAlgorithm::Dflash] {
        for method in ["dspark", "dflash"] {
            let mef = export("m31-both-names", method);
            assert_eq!(
                check_spec_mef_sidecar_for_model(M31, &mef, algorithm, 7, Some("bfloat16")),
                Ok(false),
                "{algorithm} over a {method} export",
            );
        }
    }
    // Out-of-family methods keep the existing refusal, both directions:
    // a `dspark` CLI selection cannot serve an `mtp` or `dflash2`
    // export, and an `mtp` selection cannot serve the DSpark graph.
    for (algorithm, method) in [
        (SpecAlgorithm::Dspark, "mtp"),
        (SpecAlgorithm::Dflash, "mtp"),
        (SpecAlgorithm::Dspark, "dflash2"),
        (SpecAlgorithm::Dflash, "dflash2"),
        (SpecAlgorithm::Mtp, "dspark"),
    ] {
        let mef = export("m31-cross-family", method);
        let err = check_spec_mef_sidecar_for_model(M31, &mef, algorithm, 7, None)
            .expect_err("a different graph family");
        assert!(
            err.contains("share nothing but arity, so refusing"),
            "{algorithm} vs {method}: {err}"
        );
    }
    // The EP8/DP8 drafter (`dspark` only) refuses a `dflash` sidecar
    // through the same generic path M3.1 takes.
    let dflash_export = export("dspark-only-cross-name", "dflash");
    let err = check_spec_mef_sidecar_for_model(
        DSPARK_ONLY,
        &dflash_export,
        SpecAlgorithm::Dspark,
        7,
        None,
    )
    .expect_err("the registry never granted the drafter under dflash");
    assert!(
        err.contains("share nothing but arity, so refusing"),
        "{err}"
    );
}

#[test]
fn minimax_dspark_admission_uses_artifact_geometry_across_tensor_parallel_counts() {
    for n_devices in [1, 2, 4, 8] {
        for algorithm in [SpecAlgorithm::Dspark, SpecAlgorithm::Dflash] {
            let mut config = Config {
                device_ordinals: (0..n_devices).collect(),
                ..Config::default()
            };
            config.spec.enabled = true;
            config.spec.algorithm = algorithm;
            config.spec.spec_model_path = "draft".into();
            config.spec.spec_mef_path = "spec.mef".into();
            let mut model =
                crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").unwrap();
            model
                .kv_cache_configs
                .extend(crate::model_registry::spec_draft_kv_groups(
                    &model.name,
                    algorithm,
                ));
            assert_eq!(
                config.validate_for_model(&model),
                Ok(()),
                "TP{n_devices} {algorithm}"
            );
            assert_eq!(
                config.validate_spec_compatibility(&model, SpecCompatibilityOptions::default(),),
                Ok(()),
                "TP{n_devices} {algorithm}"
            );
        }
    }
}

/// Matching smaller-block exports are admitted without assuming that
/// changing the block width preserves the proposal distribution.
#[test]
fn spec_sidecar_supports_block_truncation_admits_k_below_the_trained_block() {
    const M31: &str = "modular/MiniMax-M3.1-preview-tp";
    let export = |tag: &str, k: usize, block: usize| {
        let body = format!(
            r#""speculative_method": "dflash", "acceptance_mode": "greedy",
               "runtime_shapes": {{"num_speculative_tokens": {k},
                "spec_block_size": {block}, "draft_kv_cache_dtype": "bfloat16"}}"#
        );
        mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), &body)
    };

    // Every positive width up to the trained block has its own export.
    for k in 1..=7 {
        let mef = export(&format!("m31-dspark-k{k}"), k, k);
        assert_eq!(
            check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, k, None),
            Ok(false),
            "K = {k} is a truncated truncation of the 7-wide block",
        );
    }
    for k in 1..=7 {
        let tag = format!("m31-ep-dspark-k{k}");
        let body = format!(
            r#""speculative_method": "dspark", "acceptance_mode": "greedy",
                "runtime_shapes": {{"num_speculative_tokens": {k}, "spec_block_size": {k},
                "draft_kv_cache_dtype": "bfloat16"}}"#
        );
        let mef = mef_with_sidecar(&tag, tag.as_bytes(), tag.as_bytes(), &body);
        assert_eq!(
            check_spec_mef_sidecar_for_model(
                "modular/MiniMax-M3.1-preview-ep8-dp8",
                &mef,
                SpecAlgorithm::Dspark,
                k,
                None,
            ),
            Ok(false)
        );
    }
    assert!(check_k_fits_block(0, Some(7), BlockRule::Anchor).is_err());

    // A full-width export serves only the full width: the spec step
    // refuses any K wider than the export it drives, so K = 4 against
    // the block-7 export is not a truncation — the export was not built
    // at a truncated block of 4.
    let mef = export("m31-dspark-k4-block7", 4, 7);
    let err = check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 4, None)
        .expect_err("K = 4 against the full-width K = 7 export");
    assert!(err.contains("block size 7"), "{err}");

    // And a block at any other width than K or the trained one refuses:
    // the draft tensors are shaped for exactly K.
    let mef = export("m31-dspark-k4-block5", 4, 5);
    let err = check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 4, None)
        .expect_err("a block-5 export is not a K = 4 truncation");
    assert!(err.contains("block size 5"), "{err}");

    // The reverse cell: K = 7 against a truncated block-4 export. The
    // spec step refuses any K wider than the export it drives, so the
    // narrow export cannot serve the full width.
    let mef = export("m31-dspark-k7-block4", 7, 4);
    let err = check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 7, None)
        .expect_err("K = 7 against the truncated block-4 export");
    assert!(err.contains("block size 4"), "{err}");

    // K past the trained block still refuses, capability or not.
    let mef = export("m31-dspark-k8-block8", 8, 8);
    let err = check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 8, None)
        .expect_err("K = 8 past the 7-wide trained block");
    assert!(err.contains("at most 7"), "{err}");

    assert!(crate::model_registry::spec_draft_supports_block_truncation(
        M31,
        SpecAlgorithm::Dflash
    ));
}

/// Sampled rows ride a `DFlash` spec batch only when acceptance keys each
/// row off its own seed, so the export must record its acceptance mode,
/// and a stochastic one must claim per-row sampling (`DFlash2`'s graph drew
/// every row from row 0's seed).
#[test]
fn spec_sidecar_stochastic_acceptance_must_be_per_row() {
    let export = |tag: &str, acceptance: &str| {
        let body = format!(
            r#""speculative_method": "dflash", {acceptance}
                   "runtime_shapes": {{"num_speculative_tokens": 7,
                    "spec_block_size": 8, "draft_kv_cache_dtype": "bfloat16"}}"#
        );
        mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), &body)
    };
    let check = |mef: &str| check_spec_mef_sidecar(mef, SpecAlgorithm::Dflash, 7, None, Some(8));
    for (tag, acceptance) in [
        ("dflash-greedy", r#""acceptance_mode": "greedy","#),
        (
            "dflash-stochastic-per-row",
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true,"#,
        ),
    ] {
        assert_eq!(check(&export(tag, acceptance)), Ok(false), "{tag}");
    }
    let refusals = [
        (
            "dflash-stochastic-row0",
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": false,"#,
            "without per_row_sampling_acceptance",
        ),
        (
            "dflash-stochastic-silent",
            r#""acceptance_mode": "stochastic","#,
            "without per_row_sampling_acceptance",
        ),
        (
            "dflash-unknown-mode",
            r#""acceptance_mode": "relaxed","#,
            "unknown acceptance_mode",
        ),
        ("dflash-no-mode", "", "declares no acceptance_mode"),
    ];
    for (tag, acceptance, needle) in refusals {
        let err = check(&export(tag, acceptance)).expect_err(tag);
        assert!(err.contains(needle), "{tag}: {err}");
    }
    // Every spec algorithm takes the check: a spec boot has no other graph
    // to serve a sampled row on.
    let mef = mef_with_sidecar(
        "dflash2-stochastic-row0",
        b"MEF-DFLASH2-ROW0",
        b"MEF-DFLASH2-ROW0",
        r#""speculative_method": "dflash2", "acceptance_mode": "stochastic",
               "runtime_shapes": {"num_speculative_tokens": 7,
                "spec_block_size": 8, "draft_kv_cache_dtype": "bfloat16"}"#,
    );
    let err = check_spec_mef_sidecar(&mef, SpecAlgorithm::Dflash2, 7, None, None)
        .expect_err("a row-0 stochastic DFlash2 export");
    assert!(err.contains("without per_row_sampling_acceptance"), "{err}");
}

/// The M3.1 `DSpark` and `DFlash2` drafters record their files like the
/// block drafter's, but unlike Block's their record guards dKV's
/// stale-drafter-KV hazard alone, so it is required only once the dKV
/// tier attaches: a record-less export of theirs warns and boots on a
/// boot the tier skips — no endpoint, or one it skips a precondition
/// on — refuses on one it attaches to, and a recorded file that
/// changed since export refuses either way.
#[test]
#[allow(clippy::too_many_lines)] // one strictness matrix, shared setup
fn m3_dspark_and_dflash2_drafter_records_rehash_and_dkv_gates_the_record() {
    let dir = std::env::temp_dir().join(format!("mach-drafter-m3-dflash2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("drafter dir");
    std::fs::write(dir.join("config.json"), b"{\"block_size\": 7}").expect("drafter config");
    let sha = crate::mef_hash::mef_sha256(&dir.join("config.json").to_string_lossy())
        .expect("hash drafter config");
    let record = format!(
        r#""drafter": {{"files": {{"config.json": "{sha}"}}, "target_layer_ids": [3, 17, 31, 45, 59]}}"#
    );
    // Prefix caching rides along with the endpoint, so a configured
    // endpoint is one the tier attaches over.
    let config_for = |algorithm, mef_path: String, dkv: Option<&str>| Config {
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm,
            spec_model_path: dir.to_string_lossy().into_owned(),
            spec_mef_path: mef_path,
            ..SpecDecodeConfig::default()
        },
        dkv_endpoint: dkv.map(str::to_owned),
        enable_prefix_caching: dkv.is_some(),
        ..Config::default()
    };
    // Both of M3.1's DSpark names reach the same strictness, as does the
    // EP8/DP8 entry.
    for (algorithm, name, tag) in [
        (
            SpecAlgorithm::Dspark,
            "modular/MiniMax-M3.1-preview-tp",
            "tp-dspark",
        ),
        (
            SpecAlgorithm::Dflash,
            "modular/MiniMax-M3.1-preview-tp",
            "tp-dflash",
        ),
        (
            SpecAlgorithm::Dspark,
            "modular/MiniMax-M3.1-preview-ep8-dp8",
            "ep8",
        ),
    ] {
        let model = crate::model_registry::params_for_id(name).expect("registered");
        let mef = mef_with_sidecar(&format!("drafter-strict-{tag}"), b"SPEC", b"SPEC", &record);
        let config = config_for(algorithm, mef, None);
        assert_eq!(
            config.validate_spec_drafter_files(&model),
            Ok(()),
            "{name}: the recorded drafter passes"
        );

        // A record-less export boots with no dKV endpoint — the record
        // guards the tier's restart alone — with one warning that names
        // the re-export that gains the term.
        let recordless = mef_with_sidecar(
            &format!("drafter-strict-none-{tag}"),
            b"SPEC",
            b"SPEC",
            r#""x": 0"#,
        );
        let config = config_for(algorithm, recordless.clone(), None);
        let logs = captured_logs(tracing::Level::WARN, || {
            assert_eq!(
                config.validate_spec_drafter_files(&model),
                Ok(()),
                "{name}: a record-less export boots with no dKV endpoint"
            );
        });
        assert!(logs.contains("no drafter record"), "{name}: {logs}");
        assert!(logs.contains("re-export"), "{name}: {logs}");

        // The same export refuses once the tier it would rekey
        // attaches: a restart restoring stale drafter KV is the
        // record's one hazard.
        let config = config_for(algorithm, recordless, Some("ipc:///tmp/dkv.sock"));
        let err = config
            .validate_spec_drafter_files(&model)
            .expect_err("a record-less export with an attaching dKV tier refuses");
        assert!(err.contains("no drafter record"), "{name}: {err}");

        // The gate follows the tier's attach predicate, not the endpoint
        // flag alone: an endpoint whose tier does not attach (prefix
        // caching off here) can never restore stale drafter KV either,
        // so it warns and serves like an endpoint-less boot.
        let recordless = mef_with_sidecar(
            &format!("drafter-strict-uncached-{tag}"),
            b"SPEC",
            b"SPEC",
            r#""x": 0"#,
        );
        let mut config = config_for(algorithm, recordless, Some("ipc:///tmp/dkv.sock"));
        config.enable_prefix_caching = false;
        let logs = captured_logs(tracing::Level::WARN, || {
            assert_eq!(
                config.validate_spec_drafter_files(&model),
                Ok(()),
                "{name}: a record-less export whose tier does not attach warns and boots"
            );
        });
        assert!(logs.contains("does not attach"), "{name}: {logs}");
        assert!(logs.contains("no drafter record"), "{name}: {logs}");

        std::fs::write(dir.join("config.json"), b"revised").expect("edit the drafter");
        let mef = mef_with_sidecar(
            &format!("drafter-strict-revised-{tag}"),
            b"SPEC",
            b"SPEC",
            &record,
        );
        let config = config_for(algorithm, mef, None);
        let err = config
            .validate_spec_drafter_files(&model)
            .expect_err("a revised drafter refuses, dKV or not");
        assert!(err.contains("config.json: sha256"), "{name}: {err}");
        std::fs::write(dir.join("config.json"), b"{\"block_size\": 7}").expect("restore");

        let unread = |_: &str| -> Result<Option<serde_json::Value>, String> {
            panic!("no sidecar should be read")
        };
        let mut off = config;
        off.spec.enabled = false;
        assert_eq!(off.validate_spec_drafter_files_with(&model, unread), Ok(()));
    }
}

/// The tier's attach predicate: the endpoint plus each precondition its
/// connector needs, shared with the driver's bring-up so the
/// record-required gate and the skip it warns on cannot drift.
#[test]
fn the_dkv_tier_attaches_over_endpoint_and_prefix_caching() {
    let config = |endpoint: Option<&str>, prefix, overlap| Config {
        dkv_endpoint: endpoint.map(str::to_owned),
        enable_prefix_caching: prefix,
        overlap_enabled: overlap,
        ..Config::default()
    };
    assert_eq!(
        config(Some("ipc:///tmp/dkv.sock"), true, false).attached_dkv_endpoint(),
        Ok("ipc:///tmp/dkv.sock")
    );
    assert_eq!(
        config(Some("ipc:///dkv"), true, true).attached_dkv_endpoint(),
        Ok("ipc:///dkv"),
        "overlap attaches too"
    );
    assert_eq!(
        config(None, true, false).attached_dkv_endpoint(),
        Err(DkvTierSkip::NoEndpoint)
    );
    assert_eq!(
        config(Some("ipc:///dkv"), false, false).attached_dkv_endpoint(),
        Err(DkvTierSkip::PrefixCachingOff)
    );
    // Only a tier that was asked for warns; the boot log names the flag.
    assert_eq!(DkvTierSkip::NoEndpoint.boot_log_line(), None);
    let line = DkvTierSkip::PrefixCachingOff
        .boot_log_line()
        .expect("a requested tier warns");
    assert!(line.contains("prefix caching is disabled"), "{line}");
}

/// The one capability snapshot resolves the sidecar's `drafter` record
/// into the digest the dKV store hash folds, from the same single
/// manifest read that resolves the acceptance fields.
#[test]
fn spec_capabilities_resolve_the_drafter_digest() {
    // The sidecar body past `mef_sha256`, as `mef_with_sidecar` splices
    // it in: the `drafter` object without the manifest's outer braces.
    let record = |config_sha: &str| {
        let full = serde_json::json!({
            "drafter": {
                "files": {"config.json": config_sha},
                "target_layer_ids": [0, 11, 23, 35, 47],
            }
        })
        .to_string();
        full[1..full.len() - 1].to_owned()
    };
    let resolved = |tag: &str, body: String| {
        SpecMefCapabilities::resolve(&mef_with_sidecar(tag, b"SPEC", b"SPEC", &body))
    };
    let a = resolved("drafter-digest-a", record("aa"));
    let same_record = resolved("drafter-digest-b", record("aa"));
    assert_eq!(a.drafter_digest, same_record.drafter_digest);
    assert_eq!(
        a.drafter_digest,
        Some(
            crate::drafter_provenance::DrafterProvenance::from_sidecar(&serde_json::json!({
                "drafter": {
                    "files": {"config.json": "aa"},
                    "target_layer_ids": [0, 11, 23, 35, 47],
                }
            }))
            .unwrap()
            .identity_digest()
        )
    );
    // A revised drafter's record rekeys; an export without a record
    // leaves the term absent, never vacuous.
    assert_ne!(
        resolved("drafter-digest-c", record("bb")).drafter_digest,
        a.drafter_digest
    );
    assert_eq!(
        resolved("drafter-digest-none", r#""x": 0"#.to_owned()).drafter_digest,
        None
    );
}

#[test]
fn synthetic_acceptance_length_resolves_from_the_sidecar() {
    let resolved = |tag: &str, body: &str| {
        SpecMefCapabilities::resolve(&mef_with_sidecar(tag, b"SPEC", b"SPEC", body))
            .synthetic_acceptance_length
    };
    assert_eq!(
        resolved(
            "synthetic-set",
            r#""acceptance_mode": "stochastic", "synthetic_acceptance_length": 3.51"#
        ),
        Ok(Some(3.51))
    );
    assert_eq!(
        resolved("synthetic-unset", r#""acceptance_mode": "stochastic""#),
        Ok(None)
    );
    assert_eq!(
        resolved(
            "synthetic-null",
            r#""acceptance_mode": "stochastic", "synthetic_acceptance_length": null"#
        ),
        Ok(None)
    );
    let malformed = resolved(
        "synthetic-malformed",
        r#""acceptance_mode": "stochastic", "synthetic_acceptance_length": "3.51""#,
    );
    assert!(
        malformed
            .as_ref()
            .is_err_and(|reason| reason.contains("not a number")),
        "{malformed:?}"
    );
}

fn synthetic_config(length: Option<f32>) -> Config {
    Config {
        spec: SpecDecodeConfig {
            enabled: true,
            k: 5,
            ..SpecDecodeConfig::default()
        },
        synthetic_acceptance_length: length,
        ..Config::default()
    }
}

fn recording(recorded: Result<Option<f64>, String>) -> SpecMefCapabilities {
    SpecMefCapabilities {
        synthetic_acceptance_length: recorded,
        ..SpecMefCapabilities::unresolved("/mefs/spec.mef")
    }
}

#[test]
fn synthetic_acceptance_flag_must_match_the_sidecar() {
    let check = |length: Option<f32>, recorded: Option<f64>| {
        synthetic_config(length).validate_synthetic_acceptance(&recording(Ok(recorded)))
    };
    assert_eq!(check(None, None), Ok(()));
    assert_eq!(check(Some(3.51), Some(3.51)), Ok(()));
    for (length, recorded) in [
        (Some(3.51), None),
        (None, Some(3.51)),
        (Some(3.0), Some(3.51)),
    ] {
        assert_eq!(
            check(length, recorded),
            Err(SpecCompatibilityError::SyntheticAcceptanceMismatch {
                requested: length,
                recorded,
                k: 5,
                record: SyntheticAcceptanceRecord::SpecMefSidecar,
            }),
        );
    }
    // An unacknowledged synthetic MEF names the flag that serves it.
    let unacknowledged = check(None, Some(3.51)).unwrap_err().to_string();
    assert!(
        unacknowledged.contains("--synthetic-acceptance-length 3.51"),
        "{unacknowledged}"
    );
    let unparsed = synthetic_config(Some(3.51))
        .validate_synthetic_acceptance(&recording(Err("bad record".to_owned())));
    assert_eq!(
        unparsed,
        Err(SpecCompatibilityError::SyntheticAcceptanceUnparsed(
            "bad record".to_owned()
        ))
    );
}

#[test]
fn synthetic_acceptance_length_must_lie_in_one_to_k_plus_one() {
    for length in [1.0_f32, 6.0] {
        let caps = recording(Ok(Some(f64::from(length))));
        assert_eq!(
            synthetic_config(Some(length)).validate_synthetic_acceptance(&caps),
            Ok(())
        );
    }
    for length in [0.5_f32, 6.5, f32::NAN] {
        let caps = recording(Ok(Some(f64::from(length))));
        let refused = synthetic_config(Some(length)).validate_synthetic_acceptance(&caps);
        assert!(
            matches!(
                refused,
                Err(SpecCompatibilityError::SyntheticAcceptanceLengthOutOfRange { k: 5, .. })
            ),
            "{length}: {refused:?}"
        );
    }
}

#[test]
fn synthetic_acceptance_refuses_a_verify_width_below_k() {
    let caps = recording(Ok(Some(3.51)));
    let narrowed = Err(SpecCompatibilityError::SyntheticAcceptanceNarrowVerify {
        record: SyntheticAcceptanceRecord::SpecMefSidecar,
    });
    let mut scheduled = synthetic_config(Some(3.51));
    scheduled.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":8,"num_tokens":5},
                {"batch_start":9,"batch_end":64,"num_tokens":3}]"#
            .parse()
            .expect("a valid schedule"),
    );
    assert_eq!(scheduled.validate_synthetic_acceptance(&caps), narrowed);
    let mut adaptive = synthetic_config(Some(3.51));
    adaptive.spec.adaptive_widths = Some(vec![3, 5]);
    assert_eq!(adaptive.validate_synthetic_acceptance(&caps), narrowed);
    let mut full_schedule = synthetic_config(Some(3.51));
    full_schedule.num_speculative_tokens_per_batch_size = Some(
        r#"[{"batch_start":1,"batch_end":64,"num_tokens":5}]"#
            .parse()
            .expect("a valid schedule"),
    );
    assert_eq!(full_schedule.validate_synthetic_acceptance(&caps), Ok(()));
}

#[test]
fn synthetic_acceptance_without_spec_is_refused() {
    let config = Config {
        synthetic_acceptance_length: Some(3.51),
        ..Config::default()
    };
    assert_eq!(
        config.validate_spec_compatibility(
            &ModelParams::default(),
            SpecCompatibilityOptions::default()
        ),
        Err(SpecCompatibilityError::SyntheticAcceptanceWithoutSpec)
    );
    assert_eq!(
        Config::default().validate_spec_compatibility(
            &ModelParams::default(),
            SpecCompatibilityOptions::default()
        ),
        Ok(())
    );
}

#[test]
fn spec_algorithm_names_round_trip() {
    for algorithm in [
        SpecAlgorithm::Mtp,
        SpecAlgorithm::Dflash2,
        SpecAlgorithm::Dflash,
        SpecAlgorithm::Dspark,
        SpecAlgorithm::Dspine,
    ] {
        assert_eq!(SpecAlgorithm::parse(algorithm.as_str()), Some(algorithm));
    }
    assert_eq!(SpecAlgorithm::Dflash.as_str(), "dflash");
    assert_eq!(SpecAlgorithm::Dspark.as_str(), "dspark");
    assert_eq!(SpecAlgorithm::Dspine.as_str(), "dspine");
}

/// Each of these makes the validators reject capture outright, so the
/// default has to recognise them or `--ep` stops booting without
/// `--no-device-graph-capture`.
#[test]
fn graph_capture_names_what_blocks_it() {
    assert_eq!(
        Config::default().graph_capture_blocker(&ModelParams::default()),
        None
    );

    let ep = Config {
        ep_enabled: true,
        ..Default::default()
    };
    assert_eq!(
        ep.graph_capture_blocker(&ModelParams::default()),
        Some("expert parallelism")
    );
}

/// A registry boot refuses `--hisparse-host-gb`: no registry entry
/// offloads a KV group.
#[test]
fn registry_boot_refuses_the_hisparse_flag() {
    let plain = crate::test_models::glm_5_3_nvfp4();
    let config = || Config {
        device_ordinals: (0..8).collect(),
        ..Config::default()
    };
    assert_eq!(config().validate_for_model(&plain), Ok(()));
    let err = Config {
        hisparse_host_bytes: Some(1 << 30),
        ..config()
    }
    .validate_for_model(&plain)
    .unwrap_err();
    assert!(err.contains("--hisparse-host-gb is set"), "{err}");
    assert!(err.contains("max export --hisparse-offload"), "{err}");
}

/// A registry MEF may not record `HiSparse` sizes: no entry declares the
/// tables such a graph takes.
#[test]
fn hisparse_sidecar_keys_are_refused() {
    let plain = crate::test_models::glm_5_3_nvfp4();
    assert_eq!(check_hisparse_shapes(None, &plain), Ok(()));
    assert_eq!(
        check_hisparse_shapes(Some(&serde_json::json!({"max_length": 4096})), &plain),
        Ok(())
    );
    let shapes = serde_json::json!({
        "hisparse_hot_pages": 4,
        "hisparse_num_groups": 21,
    });
    let err = check_hisparse_shapes(Some(&shapes), &plain).unwrap_err();
    assert!(
        err.contains("records hisparse_hot_pages, hisparse_num_groups"),
        "{err}"
    );
}

/// `mtp` on an entry that declares no MTP drafter is refused at config with
/// its own reason, not at load.
#[test]
fn a_drafterless_mtp_entry_is_refused_at_config() {
    use crate::model_registry::MtpDrafter;

    let config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Mtp,
            spec_mef_path: "spec.mef".into(),
            spec_model_path: "draft".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut refused = 0;
    for id in crate::model_registry::registered_ids() {
        let model = crate::model_registry::params_for_id(id).expect("registered");
        if model.mtp_drafter != MtpDrafter::None
            || !crate::model_registry::model_supports_spec_algorithm(id, SpecAlgorithm::Mtp)
        {
            continue;
        }
        let refusal = config.validate_spec_compatibility_with(
            &model,
            SpecCompatibilityOptions::default(),
            false,
        );
        assert_eq!(
            refusal,
            Err(SpecCompatibilityError::MtpDrafterMissing {
                model_name: id.into()
            }),
            "{id}"
        );
        let message = refusal.unwrap_err().to_string();
        assert!(message.contains(id) && message.ends_with("declares no MTP drafter"));
        refused += 1;
    }
    assert!(refused > 0, "no registered entry lists mtp without a head");
}

/// Params built outside the registry declare no MTP drafter, so `mtp` is
/// refused at config instead of picking an adapter by default.
#[test]
fn hand_built_params_without_a_drafter_refuse_mtp() {
    let config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Mtp,
            spec_mef_path: "spec.mef".into(),
            spec_model_path: "draft".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    for name in ["fixture/hand-built", "modular/MiniMax-M3.1-preview-tp"] {
        let model = ModelParams {
            name: name.into(),
            ..ModelParams::default()
        };
        assert!(!config.loads_gemma_mtp(&model), "{name}");
        assert_eq!(
            config.validate_spec_compatibility_with(
                &model,
                SpecCompatibilityOptions::default(),
                false,
            ),
            Err(SpecCompatibilityError::MtpDrafterMissing {
                model_name: name.into()
            }),
            "{name}"
        );
    }
}

/// A capture asked for by name keeps the validators' hard error and only
/// a defaulted one steps aside — the operator has to choose, and dropping
/// their flag silently would hide that.
#[test]
fn a_named_capture_survives_the_expert_parallelism_blocker() {
    let blocked = || Config {
        ep_enabled: true,
        enable_graph_capture: true,
        ..Default::default()
    };

    let mut defaulted = blocked();
    assert_eq!(
        defaulted.relax_default_graph_capture(&ModelParams::default(), false),
        Some("expert parallelism")
    );
    assert!(!defaulted.enable_graph_capture);

    let mut by_name = blocked();
    assert_eq!(
        by_name.relax_default_graph_capture(&ModelParams::default(), true),
        None
    );
    assert!(
        by_name.enable_graph_capture,
        "a named capture must reach validate_ep_compatibility, not be dropped",
    );

    let mut runnable = Config {
        enable_graph_capture: true,
        ..Default::default()
    };
    assert_eq!(
        runnable.relax_default_graph_capture(&ModelParams::default(), false),
        None
    );
    assert!(runnable.enable_graph_capture);
}

/// An eager-only spec path blocks capture only while spec is on.
#[test]
fn a_disabled_spec_does_not_block_graph_capture() {
    let config = Config {
        spec: SpecDecodeConfig {
            enabled: false,
            algorithm: SpecAlgorithm::Dflash2,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(config.graph_capture_blocker(&ModelParams::default()), None);
}

/// Spec alone loads no overlap helper; its own paths belong elsewhere.
#[test]
fn only_overlap_requires_anything_here() {
    assert!(Config::default().validate_artifact_paths().is_ok());

    let spec_only = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(spec_only.validate_artifact_paths().is_ok());
}

#[test]
fn every_missing_artifact_is_named_at_once() {
    // Spec-overlap needs its decode-feedback trio and none of the
    // plain-decode helpers.
    let config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: "/draft".to_owned(),
            spec_mef_path: "/spec.mef".to_owned(),
            ..Default::default()
        },
        overlap_enabled: true,
        ..Default::default()
    };
    let err = config
        .validate_artifact_paths()
        .expect_err("overlap is on without its MEFs");
    assert_eq!(
        err.missing,
        vec![
            "--overlap-update-cache-lengths-mef",
            "--overlap-realize-drafts-mef",
            "--overlap-realize-spec-tokens-mef",
        ],
        "one run must not need three attempts to fix",
    );
}

/// The load sites trim before testing, so whitespace is as missing as "".
#[test]
fn a_whitespace_only_path_is_missing() {
    let config = Config {
        overlap_enabled: true,
        overlap_realize_inplace_mef_path: "  ".to_owned(),
        ..Default::default()
    };
    assert_eq!(
        config
            .validate_artifact_paths()
            .expect_err("whitespace is not a path")
            .missing,
        vec!["--overlap-realize-inplace-mef"],
    );
}

/// Plain overlap never touches the decode-feedback trio.
#[test]
fn overlap_without_spec_needs_only_its_own_mefs() {
    let config = Config {
        overlap_enabled: true,
        overlap_realize_inplace_mef_path: "/realize-inplace".to_owned(),
        ..Default::default()
    };
    assert!(config.validate_artifact_paths().is_ok());
}

/// One resolution carries every capability the per-path helpers used to
/// re-derive, snapshotted from the same file bytes.
#[test]
fn capability_record_resolves_mode_per_row_and_hash_together() {
    use sha2::{Digest, Sha256};
    let mef = mef_with_sidecar(
        "caps-perrow",
        b"MEF-CAPS-1",
        b"MEF-CAPS-1",
        r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
    );
    let caps = SpecMefCapabilities::resolve(&mef);
    assert!(caps.stochastic());
    assert!(caps.per_row_sampling);
    assert!(caps.manifest_error.is_none());
    assert_eq!(
        caps.mef_sha256.as_deref(),
        Some(format!("{:x}", Sha256::digest(b"MEF-CAPS-1")).as_str())
    );

    let greedy = mef_with_sidecar(
        "caps-greedy",
        b"MEF-CAPS-2",
        b"MEF-CAPS-2",
        r#""acceptance_mode": "greedy""#,
    );
    let caps = SpecMefCapabilities::resolve(&greedy);
    assert_eq!(caps.acceptance_mode, Some(SpecAcceptanceMode::Greedy));
    assert!(!caps.stochastic());
    assert!(!caps.per_row_sampling);
}

#[test]
fn capability_record_reads_the_mixed_step_split_records() {
    let mode = r#""acceptance_mode": "greedy""#;
    let record = |tag: &str, body: &str| {
        let mef = mef_with_sidecar(tag, tag.as_bytes(), tag.as_bytes(), body);
        SpecMefCapabilities::resolve(&mef).mixed_step_split
    };
    assert!(record(
        "caps-split",
        &format!(r#"{mode}, "kv_mixed_step_split": true"#)
    ));
    // Only the top-level key declares the leaf records.
    assert!(!record(
        "caps-split-trailing",
        &format!(r#"{mode}, "runtime_shapes": {{"mixed_step_split": true}}"#)
    ));
    assert!(!record("caps-no-split", mode));
}

/// `bitmask_acceptance` is orthogonal to the acceptance mode: a GREEDY
/// MEF declares it, and the record must carry it through unchanged.
#[test]
fn capability_record_carries_bitmask_acceptance_on_a_greedy_mef() {
    let masked = mef_with_sidecar(
        "caps-bitmask-greedy",
        b"MEF-BM-1",
        b"MEF-BM-1",
        r#""acceptance_mode": "greedy", "bitmask_acceptance": true"#,
    );
    let caps = SpecMefCapabilities::resolve(&masked);
    assert!(caps.bitmask_acceptance);
    assert!(!caps.samples_rows(), "a greedy export samples no rows");

    let plain = mef_with_sidecar(
        "caps-bitmask-off",
        b"MEF-BM-2",
        b"MEF-BM-2",
        r#""acceptance_mode": "greedy", "bitmask_acceptance": false"#,
    );
    assert!(!SpecMefCapabilities::resolve(&plain).bitmask_acceptance);
}

/// A padded plan needs the marker: no sidecar, or one without it, refuses.
#[test]
fn padding_requires_the_page_stride_marker() {
    let ok = mef_with_sidecar(
        "ps-ok",
        b"MEF-PS-1",
        b"MEF-PS-1",
        r#""page_stride_honored": true"#,
    );
    assert!(require_page_stride_honored(&ok).is_ok());
    let old = mef_with_sidecar(
        "ps-old",
        b"MEF-PS-2",
        b"MEF-PS-2",
        r#""acceptance_mode": "greedy""#,
    );
    let err = require_page_stride_honored(&old).unwrap_err();
    assert!(err.contains(&old) && err.contains("re-export"), "{err}");
    assert!(require_page_stride_honored("/nonexistent/m.mef").is_err());
}

/// Mixed verify on a state-pool model needs the marker; without mixed
/// verify, or without a pool, the old MEF still boots.
#[test]
fn mixed_verify_on_a_state_pool_requires_the_long_row_marker() {
    let ok = mef_with_sidecar(
        "lr-ok",
        b"MEF-LR-1",
        b"MEF-LR-1",
        r#""verify_commits_long_rows": true"#,
    );
    let old = mef_with_sidecar(
        "lr-old",
        b"MEF-LR-2",
        b"MEF-LR-2",
        r#""acceptance_mode": "stochastic""#,
    );
    let pooled = ModelParams {
        spec_mixed_verify: &[SpecAlgorithm::Mtp],
        state_pool: Some(k3_state_pool()),
        ..ModelParams::default()
    };
    let mtp = SpecAlgorithm::Mtp;
    assert!(check_mixed_verify_spec_mef(&pooled, mtp, true, &ok).is_ok());
    let err = check_mixed_verify_spec_mef(&pooled, mtp, true, &old).unwrap_err();
    assert!(err.contains(&old) && err.contains("re-export"), "{err}");
    assert!(check_mixed_verify_spec_mef(&pooled, mtp, false, &old).is_ok());
    assert!(check_mixed_verify_spec_mef(&pooled, SpecAlgorithm::Dflash2, true, &old).is_ok());
    let no_pool = ModelParams {
        state_pool: None,
        ..pooled
    };
    assert!(check_mixed_verify_spec_mef(&no_pool, mtp, true, &old).is_ok());
}

/// Missing, undeclared and stale manifests all read `false`.
#[test]
fn bitmask_acceptance_fails_closed() {
    let missing = std::env::temp_dir().join("mach-caps-bitmask-absent/model.mef");
    assert!(!SpecMefCapabilities::resolve(missing.to_str().unwrap()).bitmask_acceptance);

    let undeclared = mef_with_sidecar(
        "caps-bitmask-undeclared",
        b"MEF-BM-3",
        b"MEF-BM-3",
        r#""acceptance_mode": "greedy""#,
    );
    assert!(!SpecMefCapabilities::resolve(&undeclared).bitmask_acceptance);

    let stale = mef_with_sidecar(
        "caps-bitmask-stale",
        b"MEF-BM-NEW",
        b"MEF-BM-OLD",
        r#""acceptance_mode": "greedy", "bitmask_acceptance": true"#,
    );
    assert!(!SpecMefCapabilities::resolve(&stale).bitmask_acceptance);
}

/// A missing or unbound manifest resolves fail-closed, with the reason
/// kept for the refusal warnings; the MEF hash is still recorded so the
/// load-time binding check works without a manifest.
#[test]
fn capability_record_is_fail_closed_on_unusable_manifests() {
    let missing = std::env::temp_dir().join("mach-caps-absent/model.mef");
    let caps = SpecMefCapabilities::resolve(missing.to_str().unwrap());
    assert!(caps.mef_sha256.is_none());
    assert!(caps.acceptance_mode.is_none());
    assert!(!caps.per_row_sampling);

    let stale = mef_with_sidecar(
        "caps-stale",
        b"MEF-CAPS-NEW",
        b"MEF-CAPS-OLD",
        r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
    );
    let caps = SpecMefCapabilities::resolve(&stale);
    assert!(caps.mef_sha256.is_some(), "the MEF itself was readable");
    assert!(caps.acceptance_mode.is_none());
    assert!(!caps.per_row_sampling);
    assert!(
        caps.manifest_error
            .as_deref()
            .unwrap()
            .contains("describes a different MEF")
    );
}

/// A fail-closed per-row bit must say so once: a boot on a pre-per-row
/// MEF otherwise refuses sampled requests without a word, and the verdict
/// is asked for several times per boot.
#[test]
fn the_resolved_verdict_is_reported_once_per_record() {
    let mef = mef_with_sidecar(
        "caps-logged",
        b"MEF-LOG",
        b"MEF-LOG",
        r#""acceptance_mode": "stochastic""#,
    );
    let logs = captured_logs(tracing::Level::TRACE, || {
        let caps = SpecMefCapabilities::resolve(&mef);
        for _ in 0..3 {
            assert!(!caps.samples_rows());
        }
    });
    assert!(logs.contains("per_row_sampling_acceptance"), "{logs}");
    assert!(logs.contains("gen_mef --input-spec"), "{logs}");
    assert_eq!(logs.lines().count(), 1, "{logs}");

    let greedy = mef_with_sidecar(
        "caps-logged-greedy",
        b"MEF-LOG-G",
        b"MEF-LOG-G",
        r#""acceptance_mode": "greedy""#,
    );
    let logs = captured_logs(tracing::Level::TRACE, || {
        let caps = SpecMefCapabilities::resolve(&greedy);
        for _ in 0..3 {
            assert!(!caps.samples_rows());
        }
    });
    assert_eq!(logs.lines().count(), 1, "{logs}");
    assert!(logs.contains("WARN"), "{logs}");

    // A greedy record's one line has to name the capability the grammar
    // gate reads.
    let masked = mef_with_sidecar(
        "caps-logged-bitmask",
        b"MEF-LOG-B",
        b"MEF-LOG-B",
        r#""acceptance_mode": "greedy", "bitmask_acceptance": true"#,
    );
    let logs = captured_logs(tracing::Level::TRACE, || {
        let _ = SpecMefCapabilities::resolve(&masked);
    });
    assert_eq!(logs.lines().count(), 1, "{logs}");
    assert!(logs.contains("bitmask_acceptance=true"), "{logs}");
}

/// Every unusable manifest resolves to no mode rather than defaulting to
/// stochastic; this is what keeps a pre-manifest MEF from accepting
/// non-greedy rows.
#[test]
fn capability_record_refuses_every_unusable_manifest() {
    let dir = std::env::temp_dir().join("mach-caps-unusable");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    std::fs::write(&mef, b"MEF").expect("write mef");
    let sidecar = mef.with_extension("input-spec.json");
    let path = mef.to_str().expect("utf8 temp path");

    for body in [
        r#"{"model": "x", "num_inputs": 34}"#,  // no mode, no hash
        r#"{"acceptance_mode": "stochastic"}"#, // mode but unbound
        "not json",                             // unparseable
    ] {
        std::fs::write(&sidecar, body).expect("write sidecar");
        let caps = SpecMefCapabilities::resolve(path);
        assert!(caps.acceptance_mode.is_none(), "accepted {body}");
        assert!(!caps.samples_rows(), "accepted {body}");
    }

    // Correctly bound but an unknown mode is still a refusal.
    let unknown = mef_with_sidecar(
        "caps-unknown",
        b"MEF-C",
        b"MEF-C",
        r#""acceptance_mode": "relaxed""#,
    );
    let caps = SpecMefCapabilities::resolve(&unknown);
    assert!(caps.acceptance_mode.is_none());
    assert!(
        caps.manifest_error
            .as_deref()
            .expect("a reason is kept")
            .contains("unknown acceptance_mode")
    );
}

/// The window the record closes: capabilities resolved from one export
/// must not be trusted for whatever bytes sit at the path at `load_mef`
/// time. Replacing the MEF between resolution and load fails the binding.
#[test]
fn replacing_the_mef_after_resolution_fails_the_load_binding() {
    let mef = mef_with_sidecar(
        "caps-replaced",
        b"MEF-CAPS-V1",
        b"MEF-CAPS-V1",
        r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
    );
    let caps = SpecMefCapabilities::resolve(&mef);
    assert!(caps.per_row_sampling);
    assert!(caps.verify_binding().is_ok(), "unchanged bytes verify");

    // A rollout swapping in an older shared-RNG export at the same path.
    std::fs::write(&mef, b"MEF-CAPS-V0-OLD").expect("replace mef");
    let err = caps.verify_binding().expect_err("replaced bytes must fail");
    assert!(err.contains("changed since its capabilities were resolved"));
}

/// Staging pins the inode: an atomic rename over the published path after
/// staging cannot change what the staged link refers to, so the bytes the
/// verification hashed are the bytes a load through the link maps.
#[test]
fn staged_link_survives_atomic_replacement_of_the_published_path() {
    let mef = mef_with_sidecar(
        "staged-swap",
        b"MEF-STAGE-V1",
        b"MEF-STAGE-V1",
        r#""acceptance_mode": "stochastic""#,
    );
    let caps = SpecMefCapabilities::resolve(&mef);
    let staged = StagedMef::stage(&mef).expect("same-directory hardlink");

    // The publisher pattern: write beside, rename over.
    let replacement = format!("{mef}.new");
    std::fs::write(&replacement, b"MEF-STAGE-V2").expect("write replacement");
    std::fs::rename(&replacement, &mef).expect("atomic replace");

    assert!(
        caps.verify_binding_at(staged.path()).is_ok(),
        "the staged link must still refer to the verified bytes"
    );
    let err = caps
        .verify_binding()
        .expect_err("the published path now holds other bytes");
    assert!(err.contains("changed since its capabilities were resolved"));

    let staged_path = staged.path().to_owned();
    drop(staged);
    assert!(
        !std::path::Path::new(&staged_path).exists(),
        "the staged link is unlinked on drop"
    );
}

/// An unstageable MEF (absent file here; exotic filesystems in the field)
/// degrades to the unstaged path instead of failing startup.
#[test]
fn staging_a_missing_mef_returns_none() {
    assert!(StagedMef::stage("/nonexistent-mach-test-dir/model.mef").is_none());
}

/// Replicas sharing one MEF volume have independent pid namespaces, so a
/// pid-keyed name collides and each boot's `Drop` unlinks the other's link.
#[test]
fn staged_links_are_unique_per_stage_call() {
    let mef = mef_with_sidecar(
        "staged-unique",
        b"MEF-UNIQUE",
        b"MEF-UNIQUE",
        r#""acceptance_mode": "stochastic""#,
    );
    let first = StagedMef::stage(&mef).expect("first stage");
    let second = StagedMef::stage(&mef).expect("second stage");
    assert_ne!(first.path(), second.path());

    let first_path = first.path().to_owned();
    drop(second);
    assert!(
        std::path::Path::new(&first_path).exists(),
        "one boot's staged link must outlive another's"
    );
}

/// `hard_link` does not dereference its source, so staging a symlinked
/// published path must resolve it or the link pins nothing.
#[test]
fn staging_pins_the_symlink_target_not_the_symlink() {
    let target = mef_with_sidecar(
        "staged-symlink",
        b"MEF-LINK-V1",
        b"MEF-LINK-V1",
        r#""acceptance_mode": "stochastic""#,
    );
    let caps = SpecMefCapabilities::resolve(&target);
    let link = std::path::Path::new(&target).with_file_name("published.mef");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&target, &link).expect("symlink the published path");

    let staged = StagedMef::stage(link.to_str().expect("utf8 temp path"))
        .expect("staging resolves the symlink");

    let replacement = format!("{target}.new");
    std::fs::write(&replacement, b"MEF-LINK-V2").expect("write replacement");
    std::fs::rename(&replacement, &target).expect("atomic replace");

    assert!(
        caps.verify_binding_at(staged.path()).is_ok(),
        "the staged link must still refer to the verified bytes"
    );
}

/// The config accessor resolves once and hands clones the same snapshot;
/// only mutating the path after resolution re-resolves (uncached).
#[test]
fn config_capability_accessor_caches_per_instance() {
    let mef = mef_with_sidecar(
        "caps-cached",
        b"MEF-CAPS-C",
        b"MEF-CAPS-C",
        r#""acceptance_mode": "stochastic""#,
    );
    let mut config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            spec_mef_path: mef,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let first = config.spec_mef_capabilities();
    assert!(first.stochastic());
    assert!(std::sync::Arc::ptr_eq(
        &first,
        &config.spec_mef_capabilities()
    ));
    let clone = config.clone();
    assert!(std::sync::Arc::ptr_eq(
        &first,
        &clone.spec_mef_capabilities()
    ));

    // Re-pointing the path requires resetting the cache alongside it;
    // the fresh cache resolves the new file.
    config.spec.spec_mef_path = mef_with_sidecar(
        "caps-cached-2",
        b"MEF-CAPS-D",
        b"MEF-CAPS-D",
        r#""acceptance_mode": "greedy""#,
    );
    config.spec_mef_caps = SpecMefCapabilitiesCache::default();
    assert!(!config.spec_mef_capabilities().stochastic());
}

/// A greedy spec boot must resolve for real: `bitmask_acceptance` gates
/// the grammar rows its fused graph takes.
#[test]
fn a_greedy_spec_boot_resolves_its_capabilities() {
    let mef = mef_with_sidecar(
        "caps-greedy-boot",
        b"MEF-CAPS-G",
        b"MEF-CAPS-G",
        r#""acceptance_mode": "greedy", "bitmask_acceptance": true"#,
    );
    let config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            spec_mef_path: mef.clone(),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let caps = config.spec_mef_capabilities();
    assert!(caps.bitmask_acceptance, "a spec boot reads the manifest");
    assert!(!caps.samples_rows(), "a greedy export samples no rows");
    assert!(caps.mef_sha256.is_some(), "the load-time binding is armed");

    // Control: spec off never touches the file.
    let off = Config {
        spec: SpecDecodeConfig {
            spec_mef_path: mef,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    assert!(!off.spec_mef_capabilities().bitmask_acceptance);
}

/// A path mutated after resolution without resetting the cache is a
/// contract violation, not a silent re-resolve: two consumers of one
/// config must never read records for different files.
#[test]
#[should_panic(expected = "mutated after its capability record was resolved")]
fn mutating_the_path_after_resolution_panics() {
    let mef = mef_with_sidecar(
        "caps-mutated",
        b"MEF-CAPS-M",
        b"MEF-CAPS-M",
        r#""acceptance_mode": "stochastic""#,
    );
    let mut config = Config {
        spec: SpecDecodeConfig {
            spec_mef_path: mef,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let _ = config.spec_mef_capabilities();
    config.spec.spec_mef_path = "/mefs/other.mef".to_owned();
    let _ = config.spec_mef_capabilities();
}

/// With spec off no consumer acts on the record's trusted bits, so
/// resolution must not read or hash the MEF: even a valid stochastic
/// per-row manifest resolves to the fail-closed record with no hash taken.
#[test]
fn accessor_skips_hashing_entirely_with_spec_off() {
    let mef = mef_with_sidecar(
        "caps-ungated",
        b"MEF-CAPS-U",
        b"MEF-CAPS-U",
        r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
    );
    let config = Config {
        spec: SpecDecodeConfig {
            spec_mef_path: mef,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let caps = config.spec_mef_capabilities();
    assert!(caps.mef_sha256.is_none(), "no hash may be taken");
    assert!(caps.acceptance_mode.is_none());
    assert!(!caps.per_row_sampling);
    assert!(
        caps.manifest_error
            .as_deref()
            .unwrap()
            .contains("speculative decoding is off")
    );
    // The hashless record binds trivially at load: it grants nothing, so
    // a spec-off boot stays hash-free end to end.
    assert!(caps.verify_binding().is_ok());
}

/// A MEF absent at resolve time but present by load (a PVC-mount race)
/// must boot with fail-closed capabilities instead of exiting: the record
/// has no hash, so there is nothing the loaded bytes could contradict.
#[test]
fn mef_appearing_after_resolution_boots_fail_closed() {
    let dir = std::env::temp_dir().join("mach-caps-late-mount");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    let _ = std::fs::remove_file(&mef);
    let path = mef.to_str().expect("utf8 temp path");

    let caps = SpecMefCapabilities::resolve(path);
    assert!(caps.mef_sha256.is_none());
    assert!(!caps.per_row_sampling);

    std::fs::write(&mef, b"MEF-LATE").expect("write mef");
    assert!(
        caps.verify_binding().is_ok(),
        "late-appearing artifact must not fail the boot"
    );
}

/// A hashless record leaves a spec boot unarmed — no sampled rows and no
/// grammar bitmask acceptance — so the unverified load has to say so.
#[test]
fn a_hashless_record_warns() {
    let dir = std::env::temp_dir().join("mach-caps-hashless-warn");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("model.mef");
    let _ = std::fs::remove_file(&mef);
    let path = mef.to_str().expect("utf8 temp path");

    let caps = SpecMefCapabilities::resolve(path);
    assert!(caps.mef_sha256.is_none());

    let logs = captured_logs(tracing::Level::TRACE, || {
        assert!(caps.verify_binding().is_ok());
    });
    assert!(logs.contains("WARN"), "{logs}");
    assert!(logs.contains("no grammar bitmask acceptance"), "{logs}");
}

/// Same trust model as the other spec-manifest gates: only a bound
/// manifest declaring per-row sampling lets the spec graph serve sampled
/// rows; missing, undeclared, or stale manifests fail closed.
#[test]
fn per_row_sampling_reads_declared_capability_and_fails_closed() {
    let declared = mef_with_sidecar(
        "perrow-true",
        b"MEF-P",
        b"MEF-P",
        r#""per_row_sampling_acceptance": true"#,
    );
    assert!(SpecMefCapabilities::resolve(&declared).per_row_sampling);

    let denied = mef_with_sidecar(
        "perrow-false",
        b"MEF-Q",
        b"MEF-Q",
        r#""per_row_sampling_acceptance": false"#,
    );
    assert!(!SpecMefCapabilities::resolve(&denied).per_row_sampling);

    let undeclared = mef_with_sidecar(
        "perrow-undeclared",
        b"MEF-R",
        b"MEF-R",
        r#""acceptance_mode": "stochastic""#,
    );
    assert!(!SpecMefCapabilities::resolve(&undeclared).per_row_sampling);

    let stale = mef_with_sidecar(
        "perrow-stale",
        b"NEW-MEF-P",
        b"OLD-MEF-P",
        r#""per_row_sampling_acceptance": true"#,
    );
    assert!(!SpecMefCapabilities::resolve(&stale).per_row_sampling);

    let missing = std::env::temp_dir().join("mach-perrow-absent/model.mef");
    assert!(!SpecMefCapabilities::resolve(missing.to_str().unwrap()).per_row_sampling);
}

/// The export alone decides: a stochastic export samples rows only when
/// its acceptance keys every row off that row's own parameters.
#[test]
fn samples_rows_needs_a_per_row_stochastic_export() {
    let per_row = mef_with_sidecar(
        "resolve-per-row",
        b"MEF-SNAP",
        b"MEF-SNAP",
        r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
    );
    assert!(SpecMefCapabilities::resolve(&per_row).samples_rows());
    let shared = mef_with_sidecar(
        "resolve-shared",
        b"MEF-SNAP-S",
        b"MEF-SNAP-S",
        r#""acceptance_mode": "stochastic""#,
    );
    assert!(!SpecMefCapabilities::resolve(&shared).samples_rows());
}

#[test]
fn spec_decode_config_default_is_disabled() {
    assert!(!Config::default().spec.enabled);
}

#[test]
fn validate_rejects_zero_max_seq_len() {
    assert!(Config::default().validate().is_ok());
    let cfg = Config {
        max_seq_len: 0,
        ..Config::default()
    };
    assert!(cfg.validate().is_err());
}

#[test]
fn validate_refuses_a_padding_fraction_outside_zero_to_one() {
    let with = |kv_jenga_max_padding_fraction| Config {
        kv_jenga_max_padding_fraction,
        ..Config::default()
    };
    for ok in [0.0, 0.1, 0.99] {
        assert_eq!(with(ok).validate(), Ok(()), "{ok}");
    }
    for bad in [-0.1, 1.0, 5.0, f64::NAN] {
        let err = with(bad).validate().expect_err("refused");
        assert!(
            err.contains("--kv-jenga-max-padding-fraction"),
            "{bad}: {err}"
        );
    }
}

#[test]
fn validate_allows_vision_with_multi_device_and_overlap() {
    let vision = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        max_image_embedding_rows: 4096,
        ..Config::default()
    };
    assert!(vision.validate().is_ok(), "single-device vision is valid");

    // The vision boot gate is a model capability (a verified TP ABI),
    // not a device count, so the config-only validate cannot decide it;
    // `validate_for_model` holds the gate (see
    // `vision_at_multi_device_requires_a_tp_servable_model`).
    let multi_device = Config {
        device_ordinals: vec![0, 1],
        ..vision.clone()
    };
    assert!(
        multi_device.validate().is_ok(),
        "multi-device vision is gated per model, not per config",
    );

    // Vision + overlap boots: vision is prefill-only, and which chain an
    // image prefill takes is decided per batch at launch, not rejected at
    // boot.
    let overlap = Config {
        overlap_enabled: true,
        ..vision
    };
    assert!(overlap.validate().is_ok(), "vision + overlap must boot");
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "registered model admission declarations differ from the registry")]
fn vision_admission_rejects_stale_registered_declarations() {
    let model = ModelParams {
        name: "modular/MiniMax-M3.1-preview-ep8-dp8".into(),
        ..ModelParams::default()
    };
    let cfg = Config {
        vision_mef_path: "vision.mef".into(),
        ..Config::default()
    };
    let _ = cfg.validate_vision_device_admission(&model, 8);
}

#[test]
fn vision_admission_uses_resolved_declarations() {
    for id in crate::model_registry::registered_ids() {
        let mut model = crate::model_registry::params_for_id(id).unwrap();
        let original = model.clone();
        model.name = "renamed/custom".into();
        for ep in [false, true] {
            for enabled in [false, true] {
                for algorithm in [
                    SpecAlgorithm::Mtp,
                    SpecAlgorithm::Dflash2,
                    SpecAlgorithm::Dflash,
                    SpecAlgorithm::Dspark,
                ] {
                    let mut cfg = Config {
                        vision_mef_path: "vision.mef".into(),
                        ep_enabled: ep,
                        ..Config::default()
                    };
                    cfg.spec.enabled = enabled;
                    cfg.spec.algorithm = algorithm;
                    assert_eq!(
                        cfg.validate_vision_device_admission(&model, 8).is_ok(),
                        cfg.validate_vision_device_admission(&original, 8).is_ok(),
                        "{id}"
                    );
                }
            }
        }
    }
    let custom = ModelParams::default();
    assert_eq!(custom.vision_device_policy, VisionDevicePolicy::default());
    assert!(!custom.tp_servable && !custom.ep_servable);
    let dp8 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8").unwrap();
    let cfg = Config {
        ep_enabled: true,
        vision_mef_path: "vision.mef".into(),
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Dspark,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    assert!(cfg.validate_vision_device_admission(&dp8, 8).is_ok());
}

/// The image slots of a vision decoder. A vision MEF needs them, or boot
/// refuses the model.
fn image_slots() -> InputSlotMap {
    InputSlotMap {
        image_embeddings: 3,
        image_token_indices: 4,
        ..InputSlotMap::default()
    }
}

/// An artifact can give the vision config of a model the registry does
/// not know, so the gate reads the decoder's image inputs and not
/// `ModelParams::vision`.
#[test]
fn vision_without_spec_requires_a_decoder_image_input() {
    let cfg = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        max_image_embedding_rows: 4096,
        ..Config::default()
    };
    let text_decoder = ModelParams {
        name: "custom/artifact".to_string(),
        ..ModelParams::default()
    };
    assert_eq!(text_decoder.vision, None);
    let err = cfg.validate_for_model(&text_decoder).unwrap_err();
    assert!(err.contains("declares no image input"), "{err}");

    let image_decoder = ModelParams {
        input_slots: image_slots(),
        ..text_decoder
    };
    assert_eq!(cfg.validate_for_model(&image_decoder), Ok(()));
}

/// The vision inject fan-out replicates the encoder output to every
/// rank; the per-model question is the language graph's device-major TP
/// ABI, so the boot gate keys on `tp_servable`, not on the device count.
#[test]
fn vision_at_multi_device_requires_a_tp_servable_model() {
    let cfg = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        max_image_embedding_rows: 4096,
        device_ordinals: vec![0, 1],
        ..Config::default()
    };

    let servable = ModelParams {
        name: "test/tp-servable".to_string(),
        tp_servable: true,
        input_slots: image_slots(),
        ..ModelParams::default()
    };
    assert_eq!(cfg.validate_for_model(&servable), Ok(()));

    let unverified = ModelParams {
        name: "test/unverified".to_string(),
        input_slots: image_slots(),
        ..ModelParams::default()
    };
    assert!(!crate::model_registry::is_tp_servable(&unverified.name));
    let err = cfg.validate_for_model(&unverified).unwrap_err();
    assert!(err.contains("test/unverified"), "{err}");
    assert!(err.contains("vision"), "{err}");

    // Single device never consults the capability.
    let single = Config {
        device_ordinals: vec![0],
        ..cfg.clone()
    };
    assert_eq!(single.validate_for_model(&unverified), Ok(()));
}

/// An M-RoPE vision family (Qwen3.5) must not boot vision without the
/// position input: serving images anyway would lay out every post-image
/// token at the wrong rope position. The KV cache dtype is not part of it.
#[test]
fn qwen_vision_requires_the_mrope_position_input() {
    use smallvec::smallvec;
    let cfg = Config {
        vision_mef_path: "/mefs/qwen-vision.mef".to_owned(),
        max_image_embedding_rows: 4096,
        ..Config::default()
    };
    let qwen = |kv_dtype: Dtype| ModelParams {
        name: "custom/qwen".to_string(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 16,
            num_kv_heads: 4,
            head_dim: 256,
            dtype: kv_dtype,
            ..Default::default()
        }],
        input_slots: InputSlotMap {
            extra_inputs: smallvec![ExtraInputSpec {
                name: "decoder_position_ids",
                kind: ExtraInputKind::DecoderPositionIds,
            }],
            ..image_slots()
        },
        vision_family: VisionFamily::Qwen3_5,
        ..ModelParams::default()
    };

    let bf16 = qwen(Dtype::Bfloat16);
    assert!(bf16.decoder_position_ids_active());
    assert_eq!(cfg.validate_for_model(&bf16), Ok(()));

    // An FP8 export that declares the position input serves vision like
    // any other.
    let fp8 = qwen(Dtype::Float8E4M3fn);
    assert!(fp8.decoder_position_ids_active());
    assert_eq!(cfg.validate_for_model(&fp8), Ok(()));

    // Without the position extra (a drifted slot map, or a MEF built
    // before M-RoPE was wired) the gate fires, at either dtype.
    for dtype in [Dtype::Bfloat16, Dtype::Float8E4M3fn] {
        let mut no_extra = qwen(dtype);
        no_extra.input_slots.extra_inputs.clear();
        assert!(!no_extra.decoder_position_ids_active());
        let err = cfg.validate_for_model(&no_extra).unwrap_err();
        assert!(err.contains("M-RoPE"), "{err}");
    }

    // No vision MEF, no gate, whatever the slot map says.
    let text_only = Config {
        vision_mef_path: String::new(),
        ..cfg
    };
    assert_eq!(text_only.validate_for_model(&fp8), Ok(()));

    // Gemma is not an M-RoPE family; FP8 KV plus vision stays a valid
    // combination there.
    let gemma = ModelParams {
        name: "custom/gemma".to_string(),
        vision_family: VisionFamily::Gemma4,
        input_slots: image_slots(),
        ..ModelParams::default()
    };
    let vision_cfg = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        max_image_embedding_rows: 4096,
        ..Config::default()
    };
    assert_eq!(vision_cfg.validate_for_model(&gemma), Ok(()));
}

/// The predicate reads the slot map and nothing else, so a mixed-dtype
/// multi-group model reports the position input active either way.
#[test]
fn decoder_position_ids_ignore_every_kv_group_dtype() {
    use smallvec::smallvec;
    let model = |second_dtype: Dtype| ModelParams {
        kv_cache_configs: smallvec![
            KVCacheConfig {
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 1,
                dtype: Dtype::Bfloat16,
                ..Default::default()
            },
            KVCacheConfig {
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 1,
                dtype: second_dtype,
                ..Default::default()
            },
        ],
        input_slots: InputSlotMap {
            extra_inputs: smallvec![ExtraInputSpec {
                name: "decoder_position_ids",
                kind: ExtraInputKind::DecoderPositionIds,
            }],
            ..InputSlotMap::default()
        },
        ..ModelParams::default()
    };
    assert!(model(Dtype::Bfloat16).decoder_position_ids_active());
    assert!(model(Dtype::Float8E4M3fn).decoder_position_ids_active());

    // The slot map, however, is decisive.
    let mut no_slot = model(Dtype::Bfloat16);
    no_slot.input_slots.extra_inputs.clear();
    assert!(!no_slot.decoder_position_ids_active());
}

#[test]
fn validate_rejects_vision_without_embedding_row_capacity() {
    // Every scheduler-side vision admission gate is conditioned on
    // max_image_embedding_rows > 0; with a vision MEF and a zero capacity
    // the gates are skipped and the executor's row-capacity assert aborts
    // the process on the first media-bearing request. The CLI always
    // derives a nonzero value, so this protects direct engine-driver
    // embedders.
    let cfg = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        ..Config::default()
    };
    let err = cfg.validate().unwrap_err();
    assert!(err.contains("max_image_embedding_rows"), "{err}");
}

#[test]
fn validate_allows_vision_with_prefix_caching() {
    // Vision + prefix caching boots: media requests share via media-aware
    // page hashes; text traffic keeps full reuse.
    let cfg = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        max_image_embedding_rows: 4096,
        enable_prefix_caching: true,
        ..Config::default()
    };
    assert!(cfg.validate().is_ok(), "vision + prefix caching must boot");
}

#[test]
fn the_unmeasured_encoder_reserve_is_only_the_flag() {
    let mut cfg = Config {
        vision_encoder_reserve_bytes: Some(1 << 30),
        ..Config::default()
    };
    assert_eq!(
        cfg.unmeasured_vision_reserve_bytes(),
        0,
        "a text engine reserves nothing"
    );
    cfg.vision_mef_path = "/mefs/vision.mef".to_owned();
    assert_eq!(cfg.unmeasured_vision_reserve_bytes(), 1 << 30);
    cfg.vision_encoder_reserve_bytes = None;
    assert_eq!(
        cfg.unmeasured_vision_reserve_bytes(),
        0,
        "no family holds a reserve by default"
    );
}

#[test]
fn kv_cache_config_default_is_standard_kv_bf16_split_k() {
    // The Default group is a paired K+V bf16 split-K group — the shape
    // and record byte-identity anchor for existing models.
    let kv = KVCacheConfig::default();
    assert_eq!(kv.arity, 2);
    assert_eq!(kv.dtype, Dtype::Bfloat16);
    assert_eq!(kv.dispatch_metadata, DispatchMetadataSchema::split_k());
}

#[test]
fn dispatch_metadata_schema_default_matches_split_k() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen};
    let schema = DispatchMetadataSchema::default();
    assert_eq!(schema, DispatchMetadataSchema::split_k());
    assert_eq!(
        schema.fields.as_slice(),
        &[BatchSize, QMaxSeqLen, NumPartitions, MaxCacheValidLen]
    );
    assert_eq!(schema.len(), 4);
    assert!(!schema.is_empty());
}

#[test]
fn dispatch_metadata_schema_alternate_record() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen};
    let schema = DispatchMetadataSchema {
        fields: SmallVec::from_slice(&[BatchSize, MaxCacheValidLen]),
        ..Default::default()
    };
    assert_ne!(schema, DispatchMetadataSchema::split_k());
    assert_eq!(schema.len(), 2);
    assert_eq!(schema.fields.as_slice(), &[BatchSize, MaxCacheValidLen]);
}

// Device residency alone must not claim MLA's eighth slot.
#[test]
fn a_self_partitioning_device_record_uses_a_seven_slot_group() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen};
    let schema = DispatchMetadataSchema::device_batch_cache_length();
    assert_eq!(schema.fields.as_slice(), &[BatchSize, MaxCacheValidLen]);
    assert_eq!(schema.residency, MetadataResidency::Device);
    assert_eq!(schema.kv_group_width(), InputSlotMap::MHA_KV_GROUP_WIDTH);
    assert!(schema.is_capture_compatible());
    assert_eq!(
        DispatchMetadataSchema::mla().kv_group_width(),
        InputSlotMap::MLA_KV_GROUP_WIDTH
    );

    let sparse = KVCacheConfig {
        num_layers: 57,
        num_kv_heads: 4,
        head_dim: 128,
        dispatch_metadata: schema.clone(),
        ..Default::default()
    };
    assert_eq!(sparse.validate(), Ok(()));
    let indexer = KVCacheConfig {
        num_kv_heads: 1,
        arity: 1,
        dtype_pinned: true,
        ..sparse.clone()
    };
    assert_eq!(indexer.validate(), Ok(()));

    // Reordered or extended fields violate the kernel's layout.
    for fields in [
        &[MaxCacheValidLen, BatchSize][..],
        &[
            BatchSize,
            DispatchMetadataField::QMaxSeqLen,
            MaxCacheValidLen,
        ][..],
    ] {
        assert_eq!(
            KVCacheConfig {
                dispatch_metadata: DispatchMetadataSchema {
                    fields: SmallVec::from_slice(fields),
                    residency: MetadataResidency::Device,
                    ..Default::default()
                },
                ..sparse.clone()
            }
            .validate(),
            Err(KVCacheConfigError::UnknownDeviceSchema),
            "{fields:?}",
        );
    }

    // Q heads select MLA's split-K heuristic, which needs a fan-out field.
    assert_eq!(
        KVCacheConfig {
            attn: KvAttn::mla(64),
            ..sparse
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingNumPartitions),
    );
}

#[test]
fn the_indexer_scratch_shape_follows_maxs_formula() {
    let model = ModelParams {
        page_size: 128,
        input_slots: InputSlotMap {
            indexer_score_scratch: 0,
            tokens: 1,
            row_offsets: 2,
            return_n_logits: 3,
            ..InputSlotMap::default()
        },
        served_model_id: None,
        indexer_scratch_geometry: Some(IndexerScratchGeometry {
            index_heads: 4,
            block_size: 128,
        }),
        ..ModelParams::default()
    };
    // `4 // tp` and `ceil((len + 1) / 128)`, as MAX writes them.
    let maxs = |tp: i64, bs: i64, len: i64| -> [i64; 3] {
        let heads = if tp <= 4 { 4 / tp } else { 1 };
        [heads, bs, (len + 128) / 128]
    };
    for (tp, bs, len) in [
        (1, 64, 8192),
        (2, 64, 8192),
        (4, 64, 8192),
        (8, 64, 8192),
        (16, 64, 8192),
        (2, 32, 32_768),
        (4, 1, 127),
    ] {
        let n = |v: i64| usize::try_from(v).expect("positive");
        assert_eq!(
            model.indexer_score_scratch_shape(n(bs), n(len), n(tp)),
            Some(maxs(tp, bs, len)),
            "tp{tp} bs{bs} len{len}"
        );
    }
    let without = ModelParams {
        input_slots: InputSlotMap::default(),
        ..model
    };
    assert_eq!(without.indexer_score_scratch_shape(64, 8192, 1), None);
}

#[test]
fn indexer_inputs_the_engine_cannot_size_are_refused() {
    let model = ModelParams {
        name: "test/indexer".to_owned(),
        input_slots: InputSlotMap {
            indexer_score_scratch: 0,
            tokens: 1,
            row_offsets: 2,
            return_n_logits: 3,
            extra_inputs: smallvec::smallvec![ExtraInputSpec {
                name: "total_context_length",
                kind: ExtraInputKind::TotalContextLength,
            }],
            ..InputSlotMap::default()
        },
        served_model_id: None,
        indexer_scratch_geometry: Some(IndexerScratchGeometry {
            index_heads: 4,
            block_size: 128,
        }),
        ..ModelParams::default()
    };
    let sized = |max_batch_size: usize, max_seq_len: usize| Config {
        max_batch_size,
        max_seq_len,
        ..Config::default()
    };
    assert_eq!(
        sized(65_536, 65_535).validate_indexer_inputs(&model),
        Ok(())
    );
    let err = sized(65_536, 65_536)
        .validate_indexer_inputs(&model)
        .expect_err("2^32 overflows uint32");
    assert!(err.contains("uint32"), "{err}");
    for (index_heads, block_size) in [(0, 128), (4, 0)] {
        let invalid = ModelParams {
            served_model_id: None,
            indexer_scratch_geometry: Some(IndexerScratchGeometry {
                index_heads,
                block_size,
            }),
            ..model.clone()
        };
        let err = sized(32, 8192)
            .validate_indexer_inputs(&invalid)
            .expect_err("zero geometry must fail before scratch sizing");
        assert!(err.contains("must both be positive"), "{err}");
    }
    // 6 index heads cannot give 4 devices equal shares.
    let uneven = ModelParams {
        served_model_id: None,
        indexer_scratch_geometry: Some(IndexerScratchGeometry {
            index_heads: 6,
            block_size: 128,
        }),
        ..model.clone()
    };
    let on = |n: usize| Config {
        device_ordinals: (0..n).collect(),
        ..sized(32, 8192)
    };
    assert_eq!(on(2).validate_indexer_inputs(&uneven), Ok(()));
    let err = on(4)
        .validate_indexer_inputs(&uneven)
        .expect_err("6 heads on 4 devices");
    assert!(err.contains("6 index heads"), "{err}");
    assert_eq!(on(8).validate_indexer_inputs(&model), Ok(()));
    let err = on(6)
        .validate_indexer_inputs(&model)
        .expect_err("4 heads cannot partition or replicate across 6 devices");
    assert!(err.contains("4 index heads"), "{err}");
    let err = sized(32, 8192)
        .validate_indexer_inputs(&ModelParams {
            served_model_id: None,
            indexer_scratch_geometry: None,
            ..model
        })
        .expect_err("no geometry");
    assert!(err.contains("no indexer scratch geometry"), "{err}");
}

#[test]
fn capture_accepts_split_k_and_self_partitioning_device_records() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen};
    // The default split-K schema is capture-compatible.
    assert!(DispatchMetadataSchema::split_k().is_capture_compatible());
    assert!(DispatchMetadataSchema::mla().is_capture_compatible());
    // A 3-value MLA record (the first three fields) stays compatible:
    // capture keys read the NumPartitions index and replays are
    // decode-only, where the decode view's fields are 0.
    assert!(
        DispatchMetadataSchema {
            fields: SmallVec::from_slice(&[BatchSize, QMaxSeqLen, NumPartitions]),
            ..DispatchMetadataSchema::mla()
        }
        .is_capture_compatible()
    );
    assert!(
        !DispatchMetadataSchema {
            residency: MetadataResidency::Host,
            ..DispatchMetadataSchema::mla()
        }
        .is_capture_compatible()
    );
    // A host cache-length record cannot update captured launch geometry.
    assert!(
        !DispatchMetadataSchema {
            fields: SmallVec::from_slice(&[BatchSize, MaxCacheValidLen]),
            ..Default::default()
        }
        .is_capture_compatible()
    );
    // Speculative capture still requires the canonical split-K order.
    assert!(
        !DispatchMetadataSchema {
            fields: SmallVec::from_slice(&[BatchSize, NumPartitions, QMaxSeqLen, MaxCacheValidLen]),
            ..Default::default()
        }
        .is_capture_compatible()
    );
    // Self-sized MLA uses a constant count rather than enumerating splits.
    assert!(
        DispatchMetadataSchema {
            partition_policy: PartitionPolicy::SelfSized,
            ..DispatchMetadataSchema::mla()
        }
        .is_capture_compatible()
    );
}

#[test]
fn a_declared_record_width_binds_the_schema() {
    use DispatchMetadataField::{BatchSize, NumPartitions, QMaxSeqLen};
    let mla = DispatchMetadataSchema::mla();
    assert_eq!(mla.decode_view_start(), Some(3));
    // The engine's own width and the pre-decode-view export's bind.
    assert_eq!(mla.with_declared_len(6).as_ref(), Some(&mla));
    let three = mla.with_declared_len(3).expect("a 3-wide export binds");
    assert_eq!(
        three.fields,
        SmallVec::<[DispatchMetadataField; 4]>::from_slice(
            &[BatchSize, QMaxSeqLen, NumPartitions,]
        )
    );
    assert_eq!(three.host_num_partitions_len(), 1);
    assert_eq!(mla.host_num_partitions_len(), 2);
    // Any other width cannot be served.
    assert!(mla.with_declared_len(4).is_none());
    assert!(mla.with_declared_len(2).is_none());
    assert!(mla.with_declared_len(0).is_none());
}

#[test]
fn a_schema_without_a_decode_view_binds_only_its_own_width() {
    let split_k = DispatchMetadataSchema::split_k();
    assert_eq!(split_k.decode_view_start(), None);
    assert_eq!(split_k.host_num_partitions_len(), 1);
    assert_eq!(split_k.with_declared_len(4).as_ref(), Some(&split_k));
    assert!(split_k.with_declared_len(3).is_none());
    assert!(split_k.with_declared_len(5).is_none());
}

#[test]
fn legacy_mla_capture_requires_model_qualification() {
    let mut model = ModelParams {
        kv_cache_configs: smallvec::smallvec![KVCacheConfig {
            dispatch_metadata: DispatchMetadataSchema::mla(),
            ..Default::default()
        }],
        ..Default::default()
    };
    assert!(model.decode_capture_blocker().is_some());
    model.mla_decode_capture_supported = true;
    assert!(model.decode_capture_blocker().is_none());
    model.mla_decode_capture_supported = false;
    model.kv_cache_configs[0].dispatch_metadata.partition_policy = PartitionPolicy::SelfSized;
    assert!(model.decode_capture_blocker().is_none());
}

#[test]
fn an_mla_latent_with_pinned_dtype_and_q_heads_is_valid() {
    let latent = KVCacheConfig {
        num_kv_heads: 1,
        head_dim: 512,
        arity: 1,
        dtype_pinned: true,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        attn: KvAttn::mla(64),
        ..Default::default()
    };
    assert_eq!(latent.validate(), Ok(()));
    assert_eq!(
        KVCacheConfig {
            attn: KvAttn::MHA,
            ..latent
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingQHeads),
    );
}

// An unread record keeps its layout and slots, so the MEF ABI is
// unchanged, while capture stops depending on it.
#[test]
fn an_unread_record_keeps_its_slots_and_captures() {
    let mla = DispatchMetadataSchema::mla();
    let unread = mla.clone().into_unread();
    assert!(unread.is_capture_compatible());
    assert_eq!(unread.fields, mla.fields);
    assert_eq!(unread.residency, mla.residency);
    assert_eq!(unread.kv_group_width(), InputSlotMap::MLA_KV_GROUP_WIDTH);
    assert!(unread.claims_num_partitions_slot());
    assert_ne!(unread, mla);

    let split_k = DispatchMetadataSchema::split_k().into_unread();
    assert_eq!(split_k.kv_group_width(), InputSlotMap::MHA_KV_GROUP_WIDTH);
    assert!(split_k.is_capture_compatible());

    let latent = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 1,
        head_dim: 512,
        arity: 1,
        dispatch_metadata: unread.clone(),
        attn: KvAttn::mla(64),
        ..Default::default()
    };
    assert_eq!(latent.validate(), Ok(()));
    let model = |dispatch_metadata| ModelParams {
        kv_cache_configs: smallvec::smallvec![KVCacheConfig {
            dispatch_metadata,
            ..latent.clone()
        }],
        ..ModelParams::default()
    };
    // Plain MLA capture waits on `mla_decode_capture_supported`; an
    // unread record is not that schema, so it captures regardless.
    assert_eq!(
        model(mla).decode_capture_blocker(),
        Some("the unqualified MLA decode capture path")
    );
    assert_eq!(model(unread).decode_capture_blocker(), None);
}

#[test]
fn bytes_per_page_scales_with_arity_and_dtype() {
    // Default: arity 2, bf16 (2 bytes). page_size 4, 3 layers, 5 heads, 8 dim.
    let kv = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 5,
        head_dim: 8,
        ..Default::default()
    };
    assert_eq!(kv.bytes_per_page(4), 2 * 3 * 4 * 5 * 8 * 2);
    // K-only fp32: arity 1, 4 bytes → half the planes, double the element.
    let kv_f32 = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 5,
        head_dim: 8,
        arity: 1,
        dtype: Dtype::Float32,
        ..Default::default()
    };
    // arity 1 → planes drop out; element size 4 (fp32).
    assert_eq!(kv_f32.bytes_per_page(4), 3 * 4 * 5 * 8 * 4);
}

#[test]
fn kv_cache_config_validate_accepts_default_and_rejects_bad_fields() {
    let good = KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 1,
        ..Default::default()
    };
    assert_eq!(good.validate(), Ok(()));

    assert_eq!(
        KVCacheConfig {
            arity: 0,
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::ZeroArity)
    );
    assert_eq!(
        KVCacheConfig {
            num_kv_heads: 0,
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::ZeroKvHeads)
    );
    assert_eq!(
        KVCacheConfig {
            dtype: Dtype::Unknown,
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::UnknownDtype)
    );
    assert_eq!(
        KVCacheConfig {
            dispatch_metadata: DispatchMetadataSchema {
                fields: SmallVec::new(),
                ..Default::default()
            },
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::EmptyDispatchSchema)
    );
    // A one-token window is the same defect one step along: the query
    // token attends to itself and to nothing else.
    assert_eq!(
        KVCacheConfig {
            storage: KvStorage::window(1),
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::DegenerateSlidingWindow)
    );
    // Two is the shallowest window that reads anything back.
    assert_eq!(
        KVCacheConfig {
            storage: KvStorage::window(2),
            ..good
        }
        .validate(),
        Ok(())
    );
}

/// An MSA index group is replicated across TP because every device holds
/// its one key head whole, so a group marked `msa_index` with more heads
/// is refused rather than stored as one device's shard and broadcast over
/// the others.
#[test]
fn an_msa_index_group_is_one_key_head() {
    let index = KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 1,
        head_dim: 128,
        arity: 1,
        attn: KvAttn::MsaIndex,
        ..Default::default()
    };
    assert_eq!(index.validate(), Ok(()));
    assert_eq!(
        KVCacheConfig {
            num_kv_heads: 4,
            ..index
        }
        .validate(),
        Err(KVCacheConfigError::MsaIndexNotOneKeyHead)
    );
}

/// A host mirror follows one logical page per token, so a compressed
/// group can never hand it pages. A window or ring cannot carry the flag.
#[test]
fn sparse_offload_needs_one_slot_per_token() {
    let good = KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 1,
        storage: KvStorage::Full {
            caching: PageCaching::Shared,
            sparse_offload: true,
            dcp: Dcp::Off,
        },
        ..Default::default()
    };
    assert_eq!(good.validate(), Ok(()));
    let compressed = KVCacheConfig {
        tokens_per_slot: NonZeroUsize::new(4).expect("nonzero"),
        ..good
    };
    assert_eq!(
        compressed.validate(),
        Err(KVCacheConfigError::SparseOffloadCompressed)
    );
}

/// Residency, `NumPartitions` and `num_q_heads` are one decision spread
/// across three fields. Any two without the third yields a group that runs
/// and is wrong — the flash heuristic on a latent cache, or an eighth slot
/// nothing ever fills — so `validate` must reject each pairing.
#[test]
fn an_incomplete_mla_group_is_rejected_rather_than_run_wrong() {
    let mla = KVCacheConfig {
        num_kv_heads: 1,
        head_dim: 576,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        attn: KvAttn::mla(96),
        ..Default::default()
    };
    assert_eq!(mla.validate(), Ok(()), "the complete tuple");

    // Device-resident, but the heuristic switch is absent: the group would
    // silently take the flash curve off `num_kv_heads`, which is 1.
    assert_eq!(
        KVCacheConfig {
            attn: KvAttn::MHA,
            ..mla.clone()
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingQHeads),
    );

    // Device-resident with Q heads but without `NumPartitions`: nothing
    // computes the fan-out the MLA curve was declared for.
    let no_np = DispatchMetadataSchema {
        fields: SmallVec::from_slice(&[
            DispatchMetadataField::BatchSize,
            DispatchMetadataField::QMaxSeqLen,
        ]),
        residency: MetadataResidency::Device,
        ..Default::default()
    };
    assert_eq!(
        KVCacheConfig {
            dispatch_metadata: no_np,
            ..mla.clone()
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingNumPartitions),
    );

    // Q heads on a host schema: the caller expected the MLA curve and the
    // group reserves no eighth slot, so they would not get it.
    assert_eq!(
        KVCacheConfig {
            dispatch_metadata: DispatchMetadataSchema::split_k(),
            ..mla.clone()
        }
        .validate(),
        Err(KVCacheConfigError::QHeadsOnMhaSchema),
    );
}

/// `Ladder512` sizes the host record's `NumPartitions`; a schema without
/// that field, or on the device, would leave the count it computes
/// unread.
#[test]
fn ladder512_needs_a_host_record_with_num_partitions() {
    let ladder = |schema: DispatchMetadataSchema| KVCacheConfig {
        num_layers: 9,
        num_kv_heads: 4,
        head_dim: 320,
        arity: 1,
        dispatch_metadata: DispatchMetadataSchema {
            partition_policy: PartitionPolicy::Ladder512,
            ..schema
        },
        ..KVCacheConfig::default()
    };
    assert_eq!(ladder(DispatchMetadataSchema::split_k()).validate(), Ok(()));
    for schema in [
        DispatchMetadataSchema::device_batch_cache_length(),
        DispatchMetadataSchema {
            fields: SmallVec::from_slice(&[
                DispatchMetadataField::BatchSize,
                DispatchMetadataField::MaxCacheValidLen,
            ]),
            ..DispatchMetadataSchema::split_k()
        },
    ] {
        assert_eq!(
            ladder(schema.clone()).validate(),
            Err(KVCacheConfigError::Ladder512WithoutHostNumPartitions),
            "{schema:?}",
        );
    }
}

/// A model with no declared padding samples its whole logit width; a
/// declared bound caps it. The default keeps every existing model intact.
#[test]
fn sampleable_vocab_defaults_to_the_full_logit_width() {
    let unpadded = ModelParams::default();
    assert_eq!(unpadded.sampleable_vocab(), unpadded.vocab_size);

    let padded = ModelParams {
        vocab_size: 248_320,
        sampleable_vocab_size: Some(248_077),
        ..ModelParams::default()
    };
    assert_eq!(padded.sampleable_vocab(), 248_077);
}

/// The flag asserts three proven conditions (spec graph carries the
/// pools, the executor wipes newly claimed slots before the spec forward,
/// a partial acceptance restores the accepted length). GLM-5.3-Flash's
/// pipeline stage has proven all three through its fused MTP ring; this
/// test is the tripwire on adding another entry without the graph and
/// executor changes.
#[test]
fn spec_state_rollback_is_claimed_only_where_proven() {
    assert!(
        crate::model_registry::supports_spec_state_rollback(
            crate::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY
        ),
        "GLM-5.3-Flash's pipeline stage has proven the rollback contract",
    );
}

/// A page size aHash does not hash whole is refused, because the page key
/// stops identifying the page: `block_size % 4` tokens never reach the
/// hasher, so two different pages collide on one key and a prefix hit
/// serves the wrong KV. Sizes up to 4 take the small-input path and hash
/// whole, so they are accepted; the refusal is only for the sizes that
/// actually drop a token.
#[test]
fn prefix_caching_refuses_a_page_size_ahash_does_not_hash_whole() {
    let cfg = |enable_prefix_caching| Config {
        enable_prefix_caching,
        ..Config::default()
    };
    let model = |page_size| ModelParams {
        page_size,
        ..ModelParams::default()
    };

    for page_size in [1usize, 2, 3, 4, 8, 16, 128, 256, 1024] {
        assert_eq!(
            cfg(true).validate_for_model(&model(page_size)),
            Ok(()),
            "page size {page_size} hashes whole and must be accepted",
        );
    }

    for page_size in [5usize, 6, 7, 9, 10, 11, 13, 127] {
        let refused = cfg(true).validate_for_model(&model(page_size));
        assert!(
            refused.is_err(),
            "page size {page_size} drops {} token(s) per page and must be refused",
            page_size % 4,
        );
        let message = refused.expect_err("checked above");
        assert!(
            message.contains("aHash hashes whole"),
            "refusal should name the cause, got: {message}",
        );
        // The message is what an operator reads, so assert how it renders
        // and not just what it mentions: a wrapped literal that loses its
        // line continuations still contains every word while printing the
        // source indentation as runs of spaces.
        assert!(
            !message.contains("  "),
            "refusal should read as one wrapped sentence, got: {message:?}",
        );
    }

    // The gate is prefix caching. Without it no page key is ever computed,
    // so the page size is not this check's business.
    assert_eq!(cfg(false).validate_for_model(&model(5)), Ok(()));
}

/// `q_heads_per_device` asserts, but only once a request arrives -- so an
/// unshardable count must be refused at startup instead of aborting the
/// process under traffic.
#[test]
fn query_heads_that_do_not_shard_are_refused_at_startup() {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_kv_heads: 1,
        head_dim: 576,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        attn: KvAttn::mla(96),
        ..Default::default()
    });
    let model = ModelParams {
        name: "test/mla".to_string(),
        kv_cache_configs,
        ..ModelParams::default()
    };

    // 96 shards evenly across 1, 2, 4 and 8.
    for n in [1usize, 2, 4, 8] {
        let cfg = Config {
            device_ordinals: (0..n).collect(),
            ..Config::default()
        };
        assert_eq!(cfg.validate_for_model(&model), Ok(()), "n_devices={n}");
    }

    let cfg = Config {
        device_ordinals: vec![0, 1, 2, 3, 4, 5, 6],
        ..Config::default()
    };
    assert!(
        cfg.validate_for_model(&model)
            .expect_err("7 does not divide 96")
            .contains("do not divide across 7 devices"),
    );
}

/// The registry asserts the pool invariants for its own entries; an
/// embedder builds `ModelParams` by hand and reaches the executor without
/// passing through it.
#[test]
fn a_hand_built_state_pool_must_declare_geometry_and_slots_together() {
    let cfg = Config {
        max_seq_len: 2048,
        ..Config::default()
    };
    let whole = ModelParams {
        name: "test/pooled".to_string(),
        state_pool: Some(k3_state_pool()),
        input_slots: k3_slot_map(),
        ..ModelParams::default()
    };
    assert_eq!(cfg.validate_for_model(&whole), Ok(()));

    // Geometry with no slots: the buffers are allocated and never wired.
    let no_slots = ModelParams {
        input_slots: InputSlotMap {
            state_pool: None,
            ..k3_slot_map()
        },
        ..whole.clone()
    };
    assert!(
        cfg.validate_for_model(&no_slots)
            .expect_err("must be rejected")
            .contains("no state-pool input slots"),
    );

    // Slots with no geometry: nothing allocates what they name, and the
    // first update panics on empty row indices.
    let no_geometry = ModelParams {
        state_pool: None,
        ..whole.clone()
    };
    assert!(
        cfg.validate_for_model(&no_geometry)
            .expect_err("must be rejected")
            .contains("declares no geometry"),
    );

    // Layer counts that disagree run off the end of the input map.
    let mismatched = ModelParams {
        input_slots: InputSlotMap {
            state_pool: Some(StatePoolSlots::packed_from(11, 68)),
            ..k3_slot_map()
        },
        ..whole.clone()
    };
    assert!(
        cfg.validate_for_model(&mismatched)
            .expect_err("must be rejected")
            .contains("reserves slots for 68"),
    );

    // A width that does not shard evenly cannot be allocated to match the
    // graph's per-device buffers.
    let tp = Config {
        device_ordinals: vec![0, 1, 2, 3, 4, 5, 6, 7],
        ..cfg.clone()
    };
    let odd = ModelParams {
        state_pool: Some(StatePoolConfig {
            num_heads: 12,
            ..k3_state_pool()
        }),
        ..whole
    };
    assert!(
        tp.validate_for_model(&odd)
            .expect_err("must be rejected")
            .contains("does not divide across 8 devices"),
    );
}

#[test]
fn a_state_slot_costs_the_same_at_one_token_and_at_max_context() {
    // The point of the separate kind: unlike KV, a slot is a flat tax, so
    // it must come off the budget before ClassGeometry divides it.
    let pool = k3_state_pool();
    let conv = 3 * 96 * 128 * 3;
    let state = 96 * 128 * 128;
    assert_eq!(pool.bytes_per_slot(), 69 * (conv + state) * 2);
    assert_eq!(pool.bytes_per_slot(), 232_316_928, "221.6 MiB per slot");
    assert_eq!(pool.pool_bytes(64), 64 * pool.bytes_per_slot());
}

#[test]
fn state_pool_shapes_match_the_graph_buffer_types() {
    // `KimiK3.input_types`: conv `[max_slots, conv_dim, K-1]`, recurrent
    // `[max_slots, num_heads, head_dim, head_dim]`.
    let pool = k3_state_pool();
    assert_eq!(pool.conv_shape(64), [64, 36_864, 3]);
    assert_eq!(pool.state_shape(64), [64, 96, 128, 128]);
    assert_eq!(pool.num_inputs(), 1 + 2 * 69);
}

/// The ring shares the live pools' slot space — one row per layer per
/// slot, `[slots * num_layers, heads, ring_len, stride]` — and its bytes
/// come off the budget separately from the checkpoint-priced
/// `bytes_per_slot`, so a checkpoint slot must never buy ring rows.
/// The ring is 16 key heads of 4 records at stride 640.
#[test]
fn ring_geometry_is_sized_apart_from_the_checkpoint_pools() {
    let pool = StatePoolConfig {
        ring: Some(RingPoolConfig {
            num_key_heads: 16,
            kernels: RingKernels::Kda,
            ring_len: 4,
            record_stride: 640,
        }),
        ..k3_state_pool()
    };
    assert_eq!(pool.ring_shape(2), Some([2 * 69, 16, 4, 640]));
    assert_eq!(pool.ring_bytes_per_slot(), 69 * 16 * 4 * 640 * 4);
    // `bytes_per_slot` stays conv + recurrent: the ring is spec scratch,
    // and `pool_bytes(checkpoint_slots)` prices checkpoints.
    let bare = k3_state_pool();
    assert_eq!(pool.bytes_per_slot(), bare.bytes_per_slot());
    assert_eq!(bare.ring_shape(2), None);
    assert_eq!(bare.ring_bytes_per_slot(), 0);
    assert_eq!(bare.ring_pool_bytes(128), 0);

    let bad = RingPoolConfig {
        num_key_heads: 0,
        kernels: RingKernels::Kda,
        ring_len: 4,
        record_stride: 640,
    };
    assert_eq!(bad.validate(), Err(StatePoolConfigError::ZeroRingHeads));
    let tp2 = pool.ring.expect("declared").per_device(2);
    assert_eq!(
        tp2.num_key_heads, 8,
        "the ring shards like the pools' heads"
    );
}

#[test]
fn the_state_pool_override_moves_the_whole_pool() {
    let mut model = ModelParams {
        state_pool: Some(k3_state_pool()),
        ..ModelParams::default()
    };
    model
        .apply_state_pool_dtype_override(Dtype::Float32)
        .expect("override");
    assert_eq!(model.state_pool.expect("pool").dtype, Dtype::Float32);

    assert!(
        ModelParams::default()
            .apply_state_pool_dtype_override(Dtype::Float32)
            .is_err(),
        "a model without a state pool has nothing to override"
    );
}

#[test]
fn state_pool_config_validate_accepts_k3_and_rejects_bad_fields() {
    let good = k3_state_pool();
    assert_eq!(good.validate(), Ok(()));

    for (bad, want) in [
        (
            StatePoolConfig {
                num_layers: 0,
                ..good.clone()
            },
            StatePoolConfigError::ZeroLayers,
        ),
        (
            StatePoolConfig {
                conv_dim: 0,
                ..good.clone()
            },
            StatePoolConfigError::ZeroConvDim,
        ),
        (
            StatePoolConfig {
                conv_span: 0,
                ..good.clone()
            },
            StatePoolConfigError::ZeroConvSpan,
        ),
        (
            StatePoolConfig {
                num_heads: 0,
                ..good.clone()
            },
            StatePoolConfigError::ZeroHeads,
        ),
        (
            StatePoolConfig {
                head_dim: 0,
                ..good.clone()
            },
            StatePoolConfigError::ZeroHeadDim,
        ),
        (
            StatePoolConfig {
                dtype: Dtype::Unknown,
                ..good.clone()
            },
            StatePoolConfigError::UnknownDtype,
        ),
    ] {
        assert_eq!(bad.validate(), Err(want));
    }
}

#[test]
fn the_k3_slot_map_validates_and_bounds_at_150_slots() {
    let map = k3_slot_map();
    assert_eq!(map.validate(), Ok(()));
    assert_eq!(map.validate_device_major(1), Ok(()));

    let pool = map.state_pool.expect("declared");
    assert_eq!(
        (pool.slot_idx, pool.conv_start, pool.state_start),
        (11, 12, 81)
    );
    assert_eq!(pool.width(), 139);
    // 3 fields + signal + 7 KV + 1 slot_idx + 138 pools.
    assert_eq!(map.total_slots(1), Some(150));
}

#[test]
fn a_state_pool_overlapping_the_kv_group_is_rejected() {
    let map = InputSlotMap {
        // The KV group holds 4..11; starting the pool at 9 collides.
        state_pool: Some(StatePoolSlots::packed_from(9, 69)),
        ..k3_slot_map()
    };
    assert_eq!(
        map.validate(),
        Err(InputSlotValidationError::StatePoolOverlap {
            conflicts_with: "a KV cache group"
        })
    );
}

#[test]
fn pooled_row_ids_are_layer_major_per_layer() {
    let slots = StatePoolSlots::pooled_from_devices(11, 3, 1);
    let mut out = vec![7, 7, 7];
    slots.write_row_ids(&[2, 0, 1], &mut out);
    // Layer-major on the outside, sequence-minor inside: slot 2 covers
    // rows 6..9, slot 0 rows 0..3, slot 1 rows 3..6. A sequence-major
    // transposition would give [6, 7, 8, 0, 1, 2, 3, 4, 5].
    assert_eq!(out, vec![6, 0, 3, 7, 1, 4, 8, 2, 5]);

    // An empty batch clears rather than keeping the previous step's rows.
    slots.write_row_ids(&[], &mut out);
    assert!(out.is_empty());
}

#[test]
fn a_tail_ring_with_a_zero_width_or_unknown_dtype_is_invalid() {
    let ring = TailRingConfig {
        num_layers: 11,
        kpool: 4,
        head_dim: 128,
        dtype: Dtype::Bfloat16,
    };
    assert_eq!(ring.validate(), Ok(()));
    assert_eq!(ring.bytes_per_slot(), 11 * 2 * 4 * 128 * 2);
    for bad in [
        TailRingConfig {
            num_layers: 0,
            ..ring
        },
        TailRingConfig { kpool: 0, ..ring },
        TailRingConfig {
            head_dim: 0,
            ..ring
        },
    ] {
        assert_eq!(bad.validate(), Err(StatePoolConfigError::ZeroTailGeometry));
    }
    assert_eq!(
        TailRingConfig {
            dtype: Dtype::Unknown,
            ..ring
        }
        .validate(),
        Err(StatePoolConfigError::UnknownDtype)
    );
}

#[test]
fn a_conv_only_pool_has_no_recurrence_and_takes_two_slots_per_device() {
    let pool = StatePoolConfig::conv_only(18, 2048, 6, Dtype::Bfloat16);
    assert_eq!(pool.validate(), Ok(()));
    assert!(!pool.has_recurrence());
    assert_eq!(pool.bytes_per_slot(), 18 * 2048 * 6 * 2);
    assert_eq!(pool.per_device(2).conv_dim, 1024);
    for companion in [
        StatePoolConfig {
            tail: Some(TailRingConfig {
                num_layers: 1,
                kpool: 4,
                head_dim: 8,
                dtype: Dtype::Bfloat16,
            }),
            ..pool.clone()
        },
        StatePoolConfig {
            ring: Some(RingPoolConfig {
                num_key_heads: 1,
                kernels: RingKernels::GatedDelta,
                ring_len: 2,
                record_stride: 8,
            }),
            ..pool.clone()
        },
    ] {
        assert_eq!(
            companion.validate(),
            Err(StatePoolConfigError::ConvOnlyCompanion)
        );
    }
    // Half a recurrent geometry is still refused, not read as conv-only.
    assert_eq!(
        StatePoolConfig {
            num_heads: 4,
            ..pool.clone()
        }
        .validate(),
        Err(StatePoolConfigError::ZeroHeadDim)
    );
    assert_eq!(
        StatePoolConfig {
            head_dim: 4,
            state_dim: 4,
            ..pool
        }
        .validate(),
        Err(StatePoolConfigError::ZeroHeads)
    );

    let one = StatePoolSlots::pooled_conv_from_devices(11, 18, 1);
    assert!(one.is_pooled() && one.is_packed() && !one.has_state());
    assert_eq!(
        (one.conv_pool_on(0), one.conv_rows_on(0), one.width()),
        (11, 12, 2)
    );
    let two = one.at_devices(2).rebased(20);
    assert!(two.is_packed() && !two.has_state());
    assert_eq!((two.start(), two.end()), (20, 24));
    assert_eq!((two.conv_pool_on(1), two.conv_rows_on(1)), (22, 23));
    // A four-slot pooled run is not the conv-only one.
    assert_ne!(StatePoolSlots::pooled_from_devices(11, 18, 1), one);
}

#[test]
#[should_panic(expected = "leaf 1 of a 1-leaf pooled run")]
fn a_conv_only_run_has_no_recurrent_pool_slot() {
    let _ = StatePoolSlots::pooled_conv_from_devices(11, 18, 1).state_pool_on(0);
}

/// Literal slots, so a swapped leaf or device order fails here even though
/// the wiring and slot-map tests derive theirs from `pool_on`.
#[test]
fn declared_leaves_lie_leaf_major_within_each_device() {
    let run = StatePoolSlots::pooled_leaves_from_devices(17, 8, 2);
    assert_eq!((run.pool_on(0, 0), run.rows_on(0, 0)), (17, 18));
    assert_eq!((run.pool_on(0, 1), run.rows_on(0, 1)), (19, 20));
    assert_eq!((run.pool_on(0, 7), run.rows_on(0, 7)), (31, 32));
    assert_eq!((run.pool_on(1, 0), run.rows_on(1, 0)), (33, 34));
    assert_eq!((run.pool_on(1, 7), run.rows_on(1, 7)), (47, 48));
}

#[test]
fn declared_leaves_refuse_spec_even_with_a_rollback_grant() {
    let model = crate::test_models::short_conv_hybrid();
    let mut config = Config::default();
    assert_eq!(
        config.validate_state_pool_features(&model, true, false),
        Ok(())
    );
    config.spec.enabled = true;
    let err = config
        .validate_state_pool_features(&model, true, false)
        .unwrap_err();
    assert!(err.contains("recurrent leaves"), "{err}");
}

#[test]
fn declared_leaves_need_a_declared_leaves_slot_run() {
    let mut model = crate::test_models::short_conv_hybrid();
    assert_eq!(Config::validate_recurrent_leaves(&model, 2, true), Ok(()));
    model.recurrent_leaves.truncate(2);
    let err = Config::validate_recurrent_leaves(&model, 1, true).unwrap_err();
    assert!(err.contains("PooledLeaves { leaves: 2 }"), "{err}");
    model.input_slots.state_pool = Some(StatePoolSlots::pooled_from_devices(17, 7, 1));
    let err = Config::validate_recurrent_leaves(&model, 1, true).unwrap_err();
    assert!(err.contains("not Pooled"), "{err}");
}

#[test]
fn a_repeated_leaf_id_is_refused_with_the_model_name() {
    let mut model = crate::test_models::short_conv_hybrid();
    model.recurrent_leaves[5].id = "conv/local/k";
    assert_eq!(
        Config::validate_recurrent_leaves(&model, 1, true),
        Err("model 'test/short-conv-hybrid' declares recurrent leaf conv/local/k twice".into())
    );
}

#[test]
fn a_split_axis_past_the_row_is_refused_not_indexed() {
    let mut leaf = crate::test_models::short_conv_hybrid()
        .recurrent_leaves
        .swap_remove(0);
    leaf.tp_split_axis = Some(2);
    assert_eq!(
        leaf.check_split(2).unwrap_err(),
        "leaf conv/global/k splits row axis 2, past its 2-axis row"
    );
    assert_eq!(leaf.validate(), Err(StatePoolConfigError::LeafSplitAxis));
}

#[test]
fn a_pooled_tail_run_keeps_its_tail_through_rebase_and_device_expansion() {
    let one = StatePoolSlots::pooled_with_tail_from_devices(23, 34, 11, 1);
    assert!(one.is_packed() && one.has_tail());
    assert_eq!(one.num_tail_layers(), 11);
    assert_eq!(one.width(), 6);
    assert_eq!(
        (
            one.conv_rows_on(0),
            one.state_pool_on(0),
            one.tail_pool_on(0),
            one.tail_rows_on(0)
        ),
        (24, 25, 27, 28)
    );

    let two = one.at_devices(2).rebased(42);
    assert!(two.is_packed() && two.has_tail());
    assert_eq!(two.num_tail_layers(), 11);
    assert_eq!((two.width(), two.start(), two.end()), (12, 42, 54));
    assert_eq!((two.conv_pool_on(1), two.tail_rows_on(1)), (48, 53));

    // A hand-built tail run with no tail layers is malformed, not packed.
    let empty = StatePoolSlots {
        layout: StatePoolLayout::PooledTail { tail_layers: 0 },
        ..one
    };
    assert!(!empty.is_packed());
    // Without a tail, the pooled stride stays four.
    assert_eq!(
        StatePoolSlots::pooled_from_devices(23, 34, 2).conv_pool_on(1),
        27
    );
}

#[test]
fn a_non_contiguous_or_empty_state_pool_is_rejected() {
    // The executor wires the run positionally from one base, so only the
    // packed form has a defined ABI.
    let scattered = InputSlotMap {
        state_pool: Some(StatePoolSlots {
            slot_idx: 10,
            conv_start: 11,
            state_start: 200,
            num_layers: 69,
            n_devices: 1,
            layout: StatePoolLayout::PerLayer,
        }),
        ..k3_slot_map()
    };
    assert_eq!(
        scattered.validate(),
        Err(InputSlotValidationError::MalformedStatePool)
    );

    let empty = InputSlotMap {
        state_pool: Some(StatePoolSlots::packed_from(11, 0)),
        ..k3_slot_map()
    };
    assert_eq!(
        empty.validate(),
        Err(InputSlotValidationError::MalformedStatePool)
    );
}

/// #108901's guard: with every group uncached no leaf bounds the hit depth,
/// so a repeated prompt past one page would skip prefill and read KV no
/// request wrote. One cached group bounds it again.
#[test]
fn a_model_that_caches_no_kv_page_refuses_prefix_caching() {
    let mut model = ModelParams {
        name: "test/uncached".to_string(),
        ..no_draft_cache_model()
    };
    assert_eq!(model.kv_cache_configs.len(), 2);
    for kv in &mut model.kv_cache_configs {
        kv.storage = kv.storage.with_caching(PageCaching::Uncached);
    }
    assert!(model.caches_no_kv_page());
    assert!(Config::prefix_caching_blocked_by(&model));
    let cfg = |enable_prefix_caching| Config {
        enable_prefix_caching,
        ..Config::default()
    };
    assert_eq!(cfg(false).validate_for_model(&model), Ok(()));
    let err = cfg(true)
        .validate_for_model(&model)
        .expect_err("an all-uncached model must refuse prefix caching");
    assert!(
        err.contains("none of its KV groups is prefix-cached"),
        "{err}"
    );

    model.kv_cache_configs[1].storage = model.kv_cache_configs[1]
        .storage
        .with_caching(PageCaching::Shared);
    assert!(!Config::prefix_caching_blocked_by(&model));
    assert_eq!(cfg(true).validate_for_model(&model), Ok(()));
}

/// A ring group publishes no page, but it counts as a cached group here: an
/// uncached group beside a ring still leaves the model's prefix caching on.
#[test]
fn a_ring_group_counts_as_caching_a_kv_page() {
    let mut model = ModelParams {
        name: "test/ring".to_string(),
        ..no_draft_cache_model()
    };
    model.kv_cache_configs[0].storage = model.kv_cache_configs[0]
        .storage
        .with_caching(PageCaching::Uncached);
    model.kv_cache_configs[1].storage = KvStorage::ring(8);
    assert!(!model.caches_no_kv_page());

    model.kv_cache_configs.truncate(1);
    assert!(model.caches_no_kv_page());
}

#[test]
fn a_state_pool_run_expands_device_major() {
    // A KDA model splits its heads across devices, so every pool splits
    // with them: the run widens by `n_devices` in all three of its
    // blocks, and each block stays device-major.
    let map = k3_slot_map();
    assert_eq!(
        map.device_major(1).expect("single-device identity"),
        map,
        "the single-device path must return the template unchanged",
    );

    let expanded = map.device_major(2).expect("the pooled template expands");
    let pool = expanded.state_pool.expect("declared");
    assert_eq!(pool.n_devices, 2);
    assert_eq!(pool.num_layers, 69);
    assert_eq!(pool.width(), 2 * (1 + 2 * 69));
    // slot_idx per device, then conv device-major, then state.
    assert_eq!(pool.slot_idx_on(1), pool.slot_idx_on(0) + 1);
    assert_eq!(pool.conv(0, 0), pool.slot_idx_on(0) + 2);
    assert_eq!(pool.conv(1, 0), pool.conv(0, 0) + 69);
    assert_eq!(pool.state(0, 0), pool.conv(1, 68) + 1);
    assert_eq!(pool.end(), pool.state(1, 68) + 1);
    assert_eq!(expanded.validate_device_major(2), Ok(()));
    // The run must sit past every KV group's own device-major expansion.
    for &start in &expanded.kv_cache_group_start {
        assert!(start + 2 * InputSlotMap::MHA_KV_GROUP_WIDTH <= pool.start());
    }
}

#[test]
fn a_pipeline_stage_value_follows_every_other_input() {
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered")
        .input_slots;
    let mut stage = m3.clone();
    stage.extra_inputs.push(ExtraInputSpec {
        name: "pipeline_stage_value",
        kind: ExtraInputKind::PipelineStageValue,
    });
    assert_eq!(stage.validate(), Ok(()));
    assert_eq!(stage.total_slots(1), m3.total_slots(1).map(|n| n + 1));
    let (index, _) = stage
        .extra_input_of_kind(ExtraInputKind::PipelineStageValue)
        .expect("declared");
    assert_eq!(Some(stage.extra_input_slot(index, 1)), m3.total_slots(1));
    assert_eq!(stage.tokens, m3.tokens);
    assert_eq!(stage.kv_cache_group_start, m3.kv_cache_group_start);
}

/// Verified device counts restrict otherwise valid model shards.
#[test]
fn unverified_device_counts_are_refused() {
    let ep8 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
        .expect("registered");
    let on = |n: usize| Config {
        device_ordinals: (0..n).collect(),
        enable_prefix_caching: false,
        ..Config::default()
    };
    for n in [1, 2, 4] {
        let err = on(n)
            .validate_for_model(&ep8)
            .expect_err("the entry serves at eight devices only");
        assert!(err.contains("verified to serve at [8]"), "{n}: {err}");
    }
    assert_eq!(on(8).validate_for_model(&ep8), Ok(()));
}

#[test]
fn effective_device_ordinals_defaults_to_single_gpu_ordinal() {
    // Empty list → exactly one device at `gpu_ordinal` (single-GPU default).
    let cfg = Config {
        gpu_ordinal: 3,
        ..Default::default()
    };
    assert_eq!(cfg.effective_device_ordinals(), vec![3]);
}

#[test]
fn effective_device_ordinals_uses_explicit_list_when_set() {
    let cfg = Config {
        gpu_ordinal: 0,
        device_ordinals: vec![0, 1, 2, 3],
        ..Default::default()
    };
    assert_eq!(cfg.effective_device_ordinals(), vec![0, 1, 2, 3]);
}

#[test]
fn multi_device_is_flagged_unsupported_until_expansion_lands() {
    assert_eq!(Config::default().multi_device_unsupported(), None);
    let one = Config {
        device_ordinals: vec![3],
        ..Default::default()
    };
    assert_eq!(one.multi_device_unsupported(), None);
    let multi = Config {
        device_ordinals: vec![0, 1],
        ..Default::default()
    };
    assert_eq!(multi.multi_device_unsupported(), Some(2));
}

#[test]
fn spec_decode_config_default_values() {
    assert_eq!(
        SpecDecodeConfig::default(),
        SpecDecodeConfig {
            enabled: false,
            k: 2,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: String::new(),
            spec_mef_path: String::new(),
            ring_rollback: false,
            adaptive_widths: None,
        }
    );
}

#[test]
fn config_default_spec_decode() {
    let spec = SpecDecodeConfig::default();
    assert!(!spec.enabled);
    assert_eq!(spec.k, 2);
    assert_eq!(spec.spec_model_path, "");
    assert_eq!(spec.spec_mef_path, "");
}

#[test]
fn config_default_clone_eq() {
    let a = Config::default();
    assert_eq!(a.clone(), a);
}

/// A spec config + a 2-KV-group model: the minimal setup that passes
/// every other spec-compatibility check, so the temperature check is the
/// only thing under test.
fn greedy_spec_config_and_model() -> (Config, ModelParams) {
    let mut config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            k: 3,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: "model".into(),
            spec_mef_path: "mef".into(),
            ring_rollback: false,
            adaptive_widths: None,
        },
        ..Default::default()
    };
    config.sampler.temperature = 0.0;
    let kv = KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 1,
        ..Default::default()
    };
    let model = ModelParams {
        kv_cache_configs: SmallVec::from_vec(vec![kv.clone(), kv]),
        mtp_drafter: crate::model_registry::MtpDrafter::Generic,
        ..Default::default()
    };
    (config, model)
}

#[test]
fn spec_greedy_sampling_is_accepted() {
    let (config, model) = greedy_spec_config_and_model();
    assert!(
        config
            .validate_spec_compatibility(&model, SpecCompatibilityOptions::default())
            .is_ok()
    );
}

/// A spec-disabled boot must not resolve the capability record at all:
/// resolution reads and hashes the MEF.
#[test]
fn spec_disabled_validation_resolves_no_capabilities() {
    let (mut config, model) = greedy_spec_config_and_model();
    config.spec.enabled = false;
    assert!(
        config
            .validate_spec_compatibility(&model, SpecCompatibilityOptions::default())
            .is_ok()
    );
    assert!(
        config.spec_mef_caps.0.get().is_none(),
        "spec-disabled validation must not touch the spec MEF"
    );

    let (enabled, model) = greedy_spec_config_and_model();
    assert!(
        enabled
            .validate_spec_compatibility(&model, SpecCompatibilityOptions::default())
            .is_ok()
    );
    assert!(
        enabled.spec_mef_caps.0.get().is_some(),
        "a spec boot resolves the record it validates against"
    );
}

/// Boot checks the mixed width, and the flag lifts the in-flight refusal, only where mixed
/// verify is in effect: spec, the flag and an entry that declares it. The flag itself is
/// refused on an entry that declares no mixed verify, so it can never silently no-op.
#[test]
fn mixed_width_is_checked_only_where_mixed_verify_is_in_effect() {
    let (mut config, mut model) = greedy_spec_config_and_model();
    model.name = "google/gemma-4-31B-it".to_string();
    model.spec_mixed_verify = &[SpecAlgorithm::Mtp];
    let validate = |config: &Config, model: &ModelParams| {
        config.validate_spec_compatibility(model, SpecCompatibilityOptions::default())
    };
    config.num_speculative_tokens_mixed_batch = Some(5);
    assert_eq!(validate(&config, &model), Ok(()), "flag off");

    config.enable_spec_decode_mixed_batches = true;
    assert_eq!(
        validate(&config, &model),
        Err(SpecCompatibilityError::MixedWidthOutOfRange { mixed: 5, k: 3 })
    );
    config.num_speculative_tokens_mixed_batch = Some(1);
    assert_eq!(
        validate(&config, &model),
        Err(SpecCompatibilityError::MixedWidthUnsupported {
            mixed: 1,
            k: 3,
            model_name: "google/gemma-4-31B-it".to_string(),
        })
    );
    config.num_speculative_tokens_mixed_batch = Some(3);
    assert_eq!(validate(&config, &model), Ok(()), "mixed=3");
    if !spec_allow_in_flight_from_env() {
        let in_flight = SpecCompatibilityOptions {
            enable_in_flight_batching: true,
            ..SpecCompatibilityOptions::default()
        };
        assert_eq!(
            config.validate_spec_compatibility(&model, in_flight),
            Ok(())
        );
        model.name = "google/gemma-4-31B-it".to_string();
        model.spec_mixed_verify = &[];
        assert_eq!(
            config.validate_spec_compatibility(&model, in_flight),
            Err(SpecCompatibilityError::InFlightBatchingEnabled)
        );
    }
    model.name = "google/gemma-4-31B-it".to_string();
    model.spec_mixed_verify = &[];
    config.num_speculative_tokens_mixed_batch = Some(5);
    // The flag is refused on an entry without the capability, before the
    // width is ever read.
    assert_eq!(
        validate(&config, &model),
        Err(SpecCompatibilityError::MixedVerifyUnsupported {
            model_name: "google/gemma-4-31B-it".to_string(),
        }),
        "no capability"
    );
    // With the flag off, the width an entry without the capability never
    // reads stays unchecked.
    config.enable_spec_decode_mixed_batches = false;
    assert_eq!(validate(&config, &model), Ok(()), "no capability, flag off");
}

#[test]
fn spec_is_accepted_at_any_tensor_parallel_degree() {
    let (mut config, mut model) = greedy_spec_config_and_model();
    model.name = "google/gemma-4-31B-it".to_string();
    for n_devices in [2, 3, 4, 8] {
        config.device_ordinals = (0..n_devices).collect();
        assert!(
            config
                .validate_spec_compatibility(&model, SpecCompatibilityOptions::default())
                .is_ok(),
            "TP{n_devices}"
        );
    }
}

#[test]
#[allow(clippy::float_cmp)] // Exact match on the literal we just set.
fn spec_non_greedy_sampling_is_rejected() {
    let (mut config, model) = greedy_spec_config_and_model();
    config.sampler.temperature = 0.7;
    assert!(matches!(
        config.validate_spec_compatibility(&model, SpecCompatibilityOptions::default()),
        Err(SpecCompatibilityError::NonGreedySamplingUnsupported { temperature })
            if temperature == 0.7
    ));
    // On a graph that serves sampled rows the default is admitted: a
    // defaulted request samples per row like one that asked.
    assert_eq!(
        config.validate_spec_compatibility_with(
            &model,
            SpecCompatibilityOptions::default(),
            /*sampled_rows=*/ true,
        ),
        Ok(())
    );
}

#[test]
fn spec_min_p_default_is_rejected() {
    let (mut config, model) = greedy_spec_config_and_model();
    config.sampler.min_p = 0.1;
    assert_eq!(
        config.validate_spec_compatibility(&model, SpecCompatibilityOptions::default()),
        Err(SpecCompatibilityError::MinPUnsupported { min_p: 0.1 })
    );
}

#[test]
fn spec_plus_capture_real_model_is_accepted() {
    let (mut config, model) = greedy_spec_config_and_model();
    config.enable_graph_capture = true;
    assert!(
        config
            .validate_spec_compatibility(&model, SpecCompatibilityOptions::default())
            .is_ok()
    );
}

/// Neither stochastic export blocks a defaulted capture.
#[test]
fn stochastic_mefs_never_relax_default_capture() {
    let (mut config, model) = greedy_spec_config_and_model();
    config.enable_graph_capture = true;
    config.spec.spec_mef_path = mef_with_sidecar(
        "blocker-perrow",
        b"MEF-BLK-P",
        b"MEF-BLK-P",
        r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
    );
    assert_eq!(config.graph_capture_blocker(&model), None);

    // Re-pointing the path requires resetting the resolved-once cache.
    config.spec_mef_caps = SpecMefCapabilitiesCache::default();
    config.spec.spec_mef_path = mef_with_sidecar(
        "blocker-oldstoch",
        b"MEF-BLK-O",
        b"MEF-BLK-O",
        r#""acceptance_mode": "stochastic""#,
    );
    assert_eq!(
        config.relax_default_graph_capture(&model, /*requested_by_name=*/ false),
        None,
    );
    assert!(config.enable_graph_capture);
    assert!(
        config.spec_mef_caps.0.get().is_none(),
        "relaxation must not consult the spec MEF record: a non-greedy \
             blocker there would trade capture away behind an info! log",
    );
    assert!(
        config
            .validate_spec_compatibility_with(
                &model,
                SpecCompatibilityOptions::default(),
                /*sampled_rows=*/ false,
            )
            .is_ok()
    );
}

#[test]
fn sampled_rows_without_capture_are_accepted() {
    let (config, model) = greedy_spec_config_and_model();
    assert!(
        config
            .validate_spec_compatibility_with(
                &model,
                SpecCompatibilityOptions::default(),
                /*sampled_rows=*/ true,
            )
            .is_ok()
    );
}

#[test]
fn dflash_overlap_admission_checks_declared_and_loaded_capability() {
    let name = "modular/MiniMax-M3.1-preview-tp";
    let mut model = crate::model_registry::params_for_id(name).expect("registered");
    model.kv_cache_configs.push(
        crate::model_registry::spec_draft_kv_group(name, SpecAlgorithm::Dflash).expect("drafter"),
    );
    let config = Config {
        overlap_enabled: true,
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Dflash,
            k: 7,
            spec_model_path: "/fake/draft".into(),
            spec_mef_path: "/fake/spec".into(),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    assert_eq!(
        config.validate_spec_compatibility_with(
            &model,
            SpecCompatibilityOptions {
                spec_overlap_support: SpecOverlapSupport::DeviceFeed,
                ..SpecCompatibilityOptions::default()
            },
            false,
        ),
        Ok(()),
    );
    assert_eq!(
        config
            .validate_spec_compatibility_with(&model, SpecCompatibilityOptions::default(), false,),
        Err(SpecCompatibilityError::DflashOverlapUnsupported),
    );
    assert_eq!(config.validate_spec_overlap_capability(true), Ok(()));
    assert_eq!(
        config.validate_spec_overlap_capability(false),
        Err(SpecCompatibilityError::DflashOverlapHelpersMissing),
    );
}

#[test]
fn dspark_overlap_admission_follows_the_declared_capability() {
    let name = "modular/MiniMax-M3.1-preview-tp";
    let mut model = crate::model_registry::params_for_id(name).expect("registered");
    model.kv_cache_configs.push(
        crate::model_registry::spec_draft_kv_group(name, SpecAlgorithm::Dspark).expect("drafter"),
    );
    let config = Config {
        overlap_enabled: true,
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Dspark,
            k: 7,
            spec_model_path: "/fake/draft".into(),
            spec_mef_path: "/fake/spec".into(),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    assert_eq!(
        config.validate_spec_compatibility_with(
            &model,
            SpecCompatibilityOptions {
                spec_overlap_support: SpecOverlapSupport::DeviceFeed,
                ..SpecCompatibilityOptions::default()
            },
            false,
        ),
        Ok(()),
    );
    assert_eq!(
        config
            .validate_spec_compatibility_with(&model, SpecCompatibilityOptions::default(), false,),
        Err(SpecCompatibilityError::DsparkOverlapUnsupported),
    );
}

/// A block adapter without device-feedback helpers refuses overlap
/// after init instead of running every spec step synchronously.
#[test]
fn block_dflash2_overlap_without_its_helpers_is_refused_after_init() {
    let config = Config {
        overlap_enabled: true,
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Dflash2,
            k: 7,
            spec_model_path: "/fake/draft".into(),
            spec_mef_path: "/fake/spec".into(),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    assert_eq!(config.validate_spec_overlap_capability(true), Ok(()));
    assert_eq!(
        config.validate_spec_overlap_capability(false),
        Err(SpecCompatibilityError::DflashOverlapHelpersMissing),
    );
}

/// MiniMax-M3.1's `DSpark` adapter captures now (keyed on its dispatch
/// records, replays gated on the lagged KV reach), so the capture
/// combination itself is never refused or stepped aside: the registry's
/// algorithm admission is what answers for the pair, not a capture gate.
#[test]
fn minimax_m3_dspark_no_longer_blocks_graph_capture() {
    let mut model = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    // Spec appends the drafter's own KV group, and validation counts it.
    model.kv_cache_configs.push(
        crate::model_registry::spec_draft_kv_group(
            "modular/MiniMax-M3.1-preview-tp",
            SpecAlgorithm::Dflash,
        )
        .expect("declared"),
    );
    let mut config = Config {
        enable_graph_capture: true,
        spec: SpecDecodeConfig {
            enabled: true,
            k: 7,
            algorithm: SpecAlgorithm::Dflash,
            spec_model_path: "/ckpt/dspark".into(),
            spec_mef_path: "/mefs/spec.mef".into(),
            ring_rollback: false,
            adaptive_widths: None,
        },
        ..Config::default()
    };
    // The registry admits `dflash` for M3.1, so validation passes the
    // algorithm gate outright — and never with a capture refusal: the
    // capture gate is gone.
    assert_eq!(
        config.validate_spec_compatibility_with(
            &model,
            SpecCompatibilityOptions::default(),
            /*sampled_rows=*/ false,
        ),
        Ok(()),
        "the admitted DSpark pair validates with capture on",
    );
    // Without the appended group the model half is incomplete: the
    // mismatch is reported as a KV-group count error, never as a capture
    // refusal — the capture gate is gone.
    model.kv_cache_configs.pop();
    assert_eq!(
        config.validate_spec_compatibility_with(
            &model,
            SpecCompatibilityOptions::default(),
            /*sampled_rows=*/ false,
        ),
        Err(SpecCompatibilityError::UnsupportedKvGroupCount {
            model_name: "modular/MiniMax-M3.1-preview-tp".into(),
            expected: 3,
            got: 2,
        }),
        "an unappended draft group is a count error, not a capture refusal",
    );
    assert_eq!(
        config.relax_default_graph_capture(&model, /*requested_by_name=*/ false),
        None,
        "a default capture has nothing to step aside from",
    );
    assert!(config.enable_graph_capture);
    assert_eq!(
        config.graph_capture_blocker(&model),
        None,
        "the DSpark pair is not a capture blocker",
    );
    // Another model's DFlash keeps capturing, and so does M3.1 without spec.
    let other = ModelParams {
        name: "test/other".into(),
        ..ModelParams::default()
    };
    assert_eq!(config.graph_capture_blocker(&other), None);
    config.spec.enabled = false;
    assert_eq!(config.graph_capture_blocker(&model), None);
}

#[test]
fn spec_with_chunked_prefill_is_accepted() {
    // The fused graph runs every chunk as a context step.
    let (config, model) = greedy_spec_config_and_model();
    let options = SpecCompatibilityOptions {
        enable_chunked_prefill: true,
        ..SpecCompatibilityOptions::default()
    };
    assert!(config.validate_spec_compatibility(&model, options).is_ok());
}

/// The NVFP4 TP entry serves valid shards without `--ep`, and is
/// refused under it: it declares no EP tail.
#[test]
fn the_m3_tp_entry_serves_without_ep_only() {
    let ep = Config {
        ep_enabled: true,
        ep_init_mef_path: "ep-init.mef".into(),
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    assert!(ep.validate_ep_compatibility(&m3).is_err());
    let tp = Config {
        ep_enabled: false,
        ..ep
    };
    assert_eq!(tp.validate_ep_compatibility(&m3), Ok(()));
    for n_devices in [1, 2, 4, 8] {
        let config = Config {
            device_ordinals: (0..n_devices).collect(),
            ..tp.clone()
        };
        assert_eq!(config.validate_for_model(&m3), Ok(()), "TP{n_devices}");
        assert_eq!(config.validate_indexer_inputs(&m3), Ok(()), "TP{n_devices}");
    }
    let invalid = Config {
        device_ordinals: (0..6).collect(),
        ..tp
    };
    assert!(invalid.validate_indexer_inputs(&m3).is_err());
}

#[test]
fn an_msa_model_refuses_any_page_size_but_128() {
    let config = Config {
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let m3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    assert_eq!(config.validate_for_model(&m3), Ok(()));
    let err = config
        .validate_for_model(&ModelParams {
            page_size: 256,
            ..m3
        })
        .expect_err("page 256 splits an MSA block across two pages");
    assert!(err.contains("128-token blocks"), "{err}");
}

#[test]
fn indexer_page_validation_uses_the_declared_block_size() {
    let config = Config::default();
    let model = ModelParams {
        name: "synthetic-indexer".into(),
        page_size: 64,
        input_slots: InputSlotMap {
            indexer_score_scratch: 0,
            tokens: 1,
            row_offsets: 2,
            return_n_logits: 3,
            kv_cache_group_start: smallvec::smallvec![4],
            ..InputSlotMap::default()
        },
        served_model_id: None,
        indexer_scratch_geometry: Some(IndexerScratchGeometry {
            index_heads: 1,
            block_size: 64,
        }),
        ..ModelParams::default()
    };
    assert_eq!(config.validate_for_model(&model), Ok(()));
    let err = config
        .validate_for_model(&ModelParams {
            page_size: 128,
            ..model
        })
        .expect_err("one indexer block must occupy one KV page");
    assert!(err.contains("64-token blocks"), "{err}");
}

/// DP8 runs one TP1 attention replica per device: every KV head on each
/// device.
#[test]
fn m31_dspark_ep8_dp8_passes_both_parallelism_gates() {
    use crate::disagg::DisaggRole;
    let id = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let (spec_model, config) = m31_dspark_ep8_passes_both_parallelism_gates(id, 8);
    // TP1 replicas exchange a TP1 stage's pages.
    for role in [DisaggRole::Import, DisaggRole::Export, DisaggRole::Both] {
        let mut disagg = config.clone();
        disagg.disagg.role = Some(role);
        assert_eq!(
            disagg.validate_ep_compatibility(&spec_model),
            Ok(()),
            "{role:?}"
        );
    }
    let model = crate::model_registry::params_for_id(id).unwrap();
    assert_eq!(model.attention_tp_degree(8), 1);
    let mut dp2 = model.clone();
    dp2.data_parallel = 2;
    assert_eq!(dp2.attention_tp_degree(8), 4);
    // Each device holds its replica's four target KV heads; the indexer's
    // one head is replicated at both degrees.
    let heads = |m: &ModelParams| {
        m.kv_cache_configs
            .iter()
            .map(|kv| kv.kv_heads_per_device(m.attention_tp_degree(8)))
            .collect::<Vec<_>>()
    };
    assert_eq!(heads(&model), [4, 1]);
    assert_eq!(heads(&dp2), [1, 1]);
}

/// Eight one-device replicas need exactly eight devices: a multiple
/// of the replica count does not boot either.
#[test]
fn an_ep8_dp8_entry_refuses_a_sixteen_device_boot() {
    let id = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let model = crate::model_registry::params_for_id(id).unwrap();
    let config = Config {
        device_ordinals: (0..16).collect(),
        max_batch_size: 2 * 8,
        ep_enabled: true,
        ep_init_mef_path: "ep-init.mef".into(),
        ..Config::default()
    };
    let Err(EpCompatibilityError::DataParallelUnsupported { reason }) =
        config.validate_ep_compatibility(&model)
    else {
        panic!("a sixteen-device boot of the DP8 entry must be refused");
    };
    assert!(reason.contains("exactly eight"), "{reason}");
}

fn m31_dspark_ep8_passes_both_parallelism_gates(id: &str, dp: usize) -> (ModelParams, Config) {
    let mut model = crate::model_registry::params_for_id(id).unwrap();
    model
        .kv_cache_configs
        .push(crate::model_registry::spec_draft_kv_group(id, SpecAlgorithm::Dspark).unwrap());
    let config = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 2 * dp,
        ep_enabled: true,
        ep_init_mef_path: "ep-init.mef".into(),
        enable_graph_capture: false,
        enable_prefix_caching: false,
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Dspark,
            k: 7,
            spec_model_path: "dspark".into(),
            spec_mef_path: "spec.mef".into(),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let mut vision = config.clone();
    vision.vision_mef_path = "vision.mef".into();
    vision.max_image_embedding_rows = 4096;
    assert_eq!(vision.validate_for_model(&model), Ok(()));
    assert!(vision.spec_capabilities(&model).vision_rows);
    assert_eq!(vision.executable_load(), ExecutableLoad::SpecOnly);
    assert_eq!(model.data_parallel_degree(), dp);
    assert_eq!(config.validate_ep_compatibility(&model), Ok(()));
    assert_eq!(
        config.validate_spec_compatibility(&model, SpecCompatibilityOptions::default()),
        Ok(())
    );
    let mut wrong = config.clone();
    wrong.device_ordinals.pop();
    assert!(wrong.validate_ep_compatibility(&model).is_err());
    // Prefix caching, capture and overlap compose with the fused spec
    // graph, which replays its own captures.
    let mut served = config.clone();
    served.enable_prefix_caching = true;
    served.enable_graph_capture = true;
    served.ep_graph_capture_supported = true;
    served.overlap_enabled = true;
    assert_eq!(served.validate_ep_compatibility(&model), Ok(()));
    let device_feed = SpecCompatibilityOptions {
        spec_overlap_support: SpecOverlapSupport::DeviceFeed,
        ..SpecCompatibilityOptions::default()
    };
    assert_eq!(
        served.validate_spec_compatibility(&model, device_feed),
        Ok(())
    );
    assert_eq!(served.relax_default_graph_capture(&model, false), None);
    assert!(served.enable_graph_capture);
    // The base MEF's plain decode capture stays unqualified.
    let mut plain = config.clone();
    plain.spec.enabled = false;
    plain.enable_graph_capture = true;
    plain.ep_graph_capture_supported = true;
    assert_eq!(
        plain.validate_ep_compatibility(&model),
        Err(EpCompatibilityError::GraphCaptureUnsupported)
    );
    (model, config)
}

#[test]
fn device_major_is_identity_at_single_device() {
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 3,
        kv_cache_group_start: smallvec::smallvec![4],
        ..InputSlotMap::default()
    };
    // True identity: the template is returned unchanged (not rebuilt).
    assert_eq!(map.device_major(1).unwrap(), map);
    assert_eq!(map.device_major(0).unwrap(), map);
}

#[test]
fn device_major_expands_compact_template() {
    // N=2 re-bases every field in logical-slot order by its width (single 1,
    // per-device 2, KV group 14).
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 3,
        kv_cache_group_start: smallvec::smallvec![4],
        ..InputSlotMap::default()
    };
    let dm = map.device_major(2).unwrap();
    assert_eq!(dm.tokens, 0);
    assert_eq!(dm.row_offsets, 1);
    assert_eq!(dm.return_n_logits, 2);
    assert_eq!(dm.signal_buffer, 3); // [3, 5)
    assert_eq!(dm.kv_cache_group_start.as_slice(), &[5]); // [5, 19)
    assert_eq!(dm.total_slots(2), Some(19));
    assert_eq!(dm.validate_device_major(2), Ok(()));
    // The compact template overlaps once expanded — the transform is what
    // makes TP>1 valid.
    assert!(map.validate_device_major(2).is_err());
}

#[test]
fn total_slots_reserves_n_slots_per_per_device_field() {
    // An isolated per-device field must reserve N slots, not 1.
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 20,
        kv_cache_group_start: smallvec::smallvec![3], // 3..10 at N=1
        ..InputSlotMap::default()
    };
    assert_eq!(map.total_slots(1), Some(21)); // signal_buffer {20}
    assert_eq!(map.total_slots(2), Some(22)); // signal_buffer {20, 21}
}

#[test]
fn validate_device_major_detects_expanded_range_overlap() {
    // Two per-device fields one slot apart: fine at N=1, overlap at N=2.
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        image_embeddings: 3,
        signal_buffer: 4,
        kv_cache_group_start: smallvec::smallvec![6],
        ..InputSlotMap::default()
    };
    assert_eq!(map.validate_device_major(1), Ok(()));
    assert!(matches!(
        map.validate_device_major(2),
        Err(InputSlotValidationError::PerDeviceRangeOverlap { n_devices: 2, .. })
    ));
}

#[test]
fn device_major_expands_a_model_declared_per_device_field() {
    // Cardinality is model-declared, not a global table. A model whose TP
    // graph replicates row_offsets per device declares it, so
    // device_major gives row_offsets N slots and shifts later fields —
    // unlike the default text layout where row_offsets is shared.
    let base = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: smallvec::smallvec![3],
        ..InputSlotMap::default()
    };
    // Default (row_offsets shared): row_offsets stays one slot.
    let dm_default = base.device_major(2).unwrap();
    assert_eq!(dm_default.row_offsets, 1);
    assert_eq!(dm_default.return_n_logits, 2);
    assert_eq!(dm_default.kv_cache_group_start.as_slice(), &[3]);

    // row_offsets per device: it takes [1, 3), shifting return_n_logits and
    // the KV group.
    let gemma_like = InputSlotMap {
        field_cardinality: FieldCardinality {
            row_offsets: Cardinality::PerDevice,
            ..FieldCardinality::default()
        },
        ..base
    };
    let dm = gemma_like.device_major(2).unwrap();
    assert_eq!(dm.row_offsets, 1); // [1, 3)
    assert_eq!(dm.return_n_logits, 3);
    assert_eq!(dm.kv_cache_group_start.as_slice(), &[4]); // [4, 16)
    assert_eq!(dm.validate_device_major(2), Ok(()));
}

#[test]
fn device_major_honors_single_cardinality_for_a_default_per_device_field() {
    // The other direction: a model whose comm signal buffer is shared (not
    // per-device) declares it, and device_major keeps it one slot — proving
    // the split is fully model-declared, not the old fixed global set.
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 3,
        kv_cache_group_start: smallvec::smallvec![4],
        field_cardinality: FieldCardinality {
            signal_buffer: Cardinality::Single,
            ..FieldCardinality::default()
        },
        ..InputSlotMap::default()
    };
    let dm = map.device_major(2).unwrap();
    assert_eq!(dm.signal_buffer, 3); // one slot [3, 4)
    assert_eq!(dm.kv_cache_group_start.as_slice(), &[4]); // [4, 16)
}

#[test]
fn validate_rejects_signal_buffer_declared_single() {
    // device_major (above) can produce this layout, but PersistentInputMap
    // still wires signal_buffer as n_devices copies regardless of what's
    // declared — validate() must reject the declaration before it reaches
    // wiring, not just size a layout wiring won't honor.
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 3,
        kv_cache_group_start: smallvec::smallvec![4],
        field_cardinality: FieldCardinality {
            signal_buffer: Cardinality::Single,
            ..FieldCardinality::default()
        },
        ..InputSlotMap::default()
    };
    assert_eq!(
        map.validate(),
        Err(InputSlotValidationError::UnsupportedCardinality {
            field: "signal_buffer",
            declared: Cardinality::Single,
        })
    );
}

#[test]
fn validate_rejects_tokens_declared_per_device() {
    // PersistentInputMap wires `tokens` exactly once regardless of
    // cardinality; a PerDevice declaration would size N slots that never
    // get wired past slot 0.
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: smallvec::smallvec![3],
        field_cardinality: FieldCardinality {
            tokens: Cardinality::PerDevice,
            ..FieldCardinality::default()
        },
        ..InputSlotMap::default()
    };
    assert_eq!(
        map.validate(),
        Err(InputSlotValidationError::UnsupportedCardinality {
            field: "tokens",
            declared: Cardinality::PerDevice,
        })
    );
}

/// The Gemma-4 registry template (the compact V2 form every vision
/// entry declares), for the `ModuleV3` layout tests below.
fn gemma4_slot_map() -> InputSlotMap {
    InputSlotMap {
        tokens: 0,
        return_n_logits: 1,
        row_offsets: 2,
        image_embeddings: 3,
        image_token_indices: 4,
        signal_buffer: 5,
        kv_cache_group_start: smallvec::smallvec![6, 13],
        ..InputSlotMap::default()
    }
}

/// `module_v3` on the Gemma-4 template at N=1/2/4, pinning the exact
/// layout a real `ModuleV3` export declares: the signal buffer drops from
/// the declared run (everything after it shifts down one), the image
/// inputs become single, and under TP the per-device signal buffers
/// reappear past the declared tail. Also proves `validate()` accepts
/// the Single image cardinalities — the relaxation `module_v3` needs.
#[test]
fn module_v3_lays_out_the_gemma4_template() {
    let base = gemma4_slot_map();

    // TP1: signal dropped entirely (the V3 graph declares no signal
    // input at one device); both KV groups shift down one.
    let tp1 = base.module_v3(1).unwrap();
    assert_eq!(tp1.signal_buffer, InputSlotMap::UNUSED);
    assert_eq!(tp1.kv_cache_group_start.as_slice(), &[5, 12]);
    assert_eq!(tp1.image_embeddings, 3);
    assert_eq!(tp1.image_token_indices, 4);
    assert_eq!(tp1.total_slots(1), Some(19));
    assert_eq!(
        tp1.validate(),
        Ok(()),
        "the relaxed image cardinality is wired"
    );
    assert_eq!(tp1.validate_device_major(1), Ok(()));

    // TP2: row_offsets and both image inputs shared, KV per device
    // (7 slots x 2 devices per group), signal tail [33, 35).
    let tp2 = base.module_v3(2).unwrap();
    assert_eq!(tp2.row_offsets, 2);
    assert_eq!(tp2.image_embeddings, 3);
    assert_eq!(tp2.image_token_indices, 4);
    assert_eq!(tp2.kv_cache_group_start.as_slice(), &[5, 19]);
    assert_eq!(tp2.signal_buffer, 33);
    assert_eq!(tp2.total_slots(2), Some(35));
    assert_eq!(tp2.field_cardinality.image_embeddings, Cardinality::Single);
    assert_eq!(tp2.validate(), Ok(()));
    assert_eq!(tp2.validate_device_major(2), Ok(()));

    // TP4: same rule, signal tail [61, 65).
    let tp4 = base.module_v3(4).unwrap();
    assert_eq!(tp4.kv_cache_group_start.as_slice(), &[5, 33]);
    assert_eq!(tp4.signal_buffer, 61);
    assert_eq!(tp4.total_slots(4), Some(65));
    assert_eq!(tp4.validate_device_major(4), Ok(()));

    let tp8 = base.module_v3(8).unwrap();
    assert_eq!(tp8.kv_cache_group_start.as_slice(), &[5, 61]);
    assert_eq!(tp8.signal_buffer, 117);
    assert_eq!(tp8.total_slots(8), Some(125));
    assert_eq!(tp8.validate_device_major(8), Ok(()));
}

#[test]
fn module_v3_keeps_extra_inputs_before_signals() {
    let base = InputSlotMap {
        extra_inputs: smallvec::smallvec![
            ExtraInputSpec {
                name: "decoder_position_ids",
                kind: ExtraInputKind::DecoderPositionIds,
            },
            ExtraInputSpec {
                name: "total_context_length",
                kind: ExtraInputKind::TotalContextLength,
            },
        ],
        ..gemma4_slot_map()
    };
    for n in [1usize, 2, 8] {
        let map = base.module_v3(n).unwrap();
        let kv_end = 5 + 14 * n;
        assert_eq!(map.extra_input_slot(0, n), kv_end);
        assert_eq!(map.extra_input_slot(1, n), kv_end + 1);
        let declared_end = kv_end + 1 + n;
        if n == 1 {
            assert_eq!(map.signal_buffer, InputSlotMap::UNUSED);
            assert_eq!(map.total_slots(n), Some(declared_end));
        } else {
            assert_eq!(map.signal_buffer, declared_end);
            assert_eq!(map.total_slots(n), Some(declared_end + n));
            let mut corrupted = map.clone();
            corrupted.signal_buffer = kv_end;
            assert!(matches!(
                corrupted.validate_device_major(n),
                Err(InputSlotValidationError::PerDeviceRangeOverlap { .. })
            ));
        }
        assert_eq!(map.validate_device_major(n), Ok(()));
    }
}

/// Unlike `device_major` (the identity at N == 1, so a gap never
/// surfaces there), `module_v3` requires the compact template at every
/// device count: `ModuleV3` serving is new, and there is no verified ABI
/// for a custom V3 map.
#[test]
fn module_v3_refuses_a_non_compact_template_even_at_one_device() {
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: smallvec::smallvec![4], // slot 3 is a hole
        ..InputSlotMap::default()
    };
    for n in [1usize, 2, 4] {
        assert!(
            matches!(
                map.module_v3(n),
                Err(InputSlotValidationError::NonCompactTemplate)
            ),
            "module_v3 must refuse a non-compact template at n={n}"
        );
    }
}

/// `module_v3` must pack a scaled group's full span, scales and split
/// record included, or the pool after it lands on the record.
#[test]
fn module_v3_packs_a_scaled_group_with_its_scales_and_record() {
    let plain = InputSlotMap {
        tokens: 0,
        return_n_logits: 1,
        row_offsets: 2,
        kv_cache_group_start: smallvec::smallvec![3, 11],
        kv_group_width: InputSlotMap::MLA_KV_GROUP_WIDTH,
        kv_group_scales: smallvec::smallvec![None, Some(2)],
        state_pool: Some(StatePoolSlots::pooled_from_devices(22, 1, 1)),
        ..InputSlotMap::default()
    };
    let map = plain.with_kv_mixed_step_split().module_v3(1).unwrap();
    assert_eq!(map.mixed_step_split(0, 0), Some(11));
    assert_eq!(map.mixed_step_split(1, 0), Some(23));
    // The pool re-bases past the groups, so a span that skips the
    // scales lands the pool on the scaled group's record.
    assert_eq!(map.state_pool.expect("kept").start(), 24);
    assert_eq!(map.validate_device_major(1), Ok(()));
}

/// Qwen3-MoE-like EP template: text base fields + comm signal buffer +
/// one KV group, then the EP tail (counters + pointer tensors).
fn ep_slot_map() -> InputSlotMap {
    InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 3,
        kv_cache_group_start: smallvec::smallvec![4],
        extra_inputs: smallvec::smallvec![
            ExtraInputSpec {
                name: "ep_atomic_counters",
                kind: ExtraInputKind::EpAtomicCounters,
            },
            ExtraInputSpec {
                name: "ep_pointer_tensors",
                kind: ExtraInputKind::EpPointerTensors,
            },
        ],
        ..InputSlotMap::default()
    }
}

#[test]
fn extra_input_kind_widths() {
    use ExtraInputKind::{
        BatchContextLengths, DataParallelSplits, EpAtomicCounters, EpPointerTensors, HostRowOffsets,
    };
    // Counters: EP_NUM_GROUPS per device. Pointers: 3 buffer types x
    // EP_NUM_GROUPS, independent of device count (each tensor is
    // [n_devices] wide, not n_devices slots). Scalars: one slot.
    assert_eq!(EpAtomicCounters.width(1), 2);
    assert_eq!(EpAtomicCounters.width(2), 4);
    assert_eq!(EpAtomicCounters.width(8), 16);
    assert_eq!(EpPointerTensors.width(1), 6);
    assert_eq!(EpPointerTensors.width(8), 6);
    assert_eq!(HostRowOffsets.width(8), 1);
    assert_eq!(DataParallelSplits.width(8), 1);
    assert_eq!(BatchContextLengths.width(8), 1);
}

#[test]
fn ep_extra_tail_layout_single_device() {
    // N=1: base map ends at 11 (tokens..signal 0-3, KV group [4,11)),
    // counters take [11,13), pointers [13,19).
    let map = ep_slot_map();
    assert_eq!(map.validate(), Ok(()));
    assert_eq!(map.extra_input_slot(0, 1), 11);
    assert_eq!(map.extra_input_slot(1, 1), 13);
    assert_eq!(map.total_slots(1), Some(19));
}

#[test]
fn ep_extra_tail_layout_ep2_device_major() {
    // N=2 device-major: tokens 0, row_offsets 1, return_n_logits 2,
    // signal [3,5), KV group [5,19), counters [19,23), pointers [23,29).
    let dm = ep_slot_map().device_major(2).unwrap();
    assert_eq!(dm.signal_buffer, 3);
    assert_eq!(dm.kv_cache_group_start.as_slice(), &[5]);
    assert_eq!(dm.extra_inputs.len(), 2);
    assert_eq!(dm.extra_input_slot(0, 2), 19);
    assert_eq!(dm.extra_input_slot(1, 2), 23);
    assert_eq!(dm.total_slots(2), Some(29));
    assert_eq!(dm.validate_device_major(2), Ok(()));
}

#[test]
fn extra_input_lookup_by_kind() {
    let map = ep_slot_map();
    let (idx, spec) = map
        .extra_input_of_kind(ExtraInputKind::EpPointerTensors)
        .unwrap();
    assert_eq!(idx, 1);
    assert_eq!(spec.name, "ep_pointer_tensors");
    assert!(
        map.extra_input_of_kind(ExtraInputKind::HostRowOffsets)
            .is_none()
    );
}

#[test]
fn duplicate_extra_input_kind_is_rejected() {
    let mut map = ep_slot_map();
    map.extra_inputs.push(ExtraInputSpec {
        name: "ep_atomic_counters_again",
        kind: ExtraInputKind::EpAtomicCounters,
    });
    assert_eq!(
        map.validate(),
        Err(InputSlotValidationError::DuplicateExtraInputKind {
            kind: ExtraInputKind::EpAtomicCounters,
        })
    );
}

#[test]
fn empty_extra_tail_keeps_pre_ep_layout() {
    // A dense model (no extras) keeps the exact pre-EP slot count — the
    // byte-identity anchor for every existing registry entry.
    let map = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: smallvec::smallvec![3],
        ..InputSlotMap::default()
    };
    assert_eq!(map.total_slots(1), Some(10));
    assert_eq!(map.total_slots(2), Some(17));
}

#[test]
fn device_major_rejects_non_compact_template_under_tp() {
    // A valid hand-built map with a gap is preserved at N=1 (identity) but
    // rejected for TP — there is no verified ABI for a custom-shaped map.
    let gapped = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 20, // gap: KV group ends at 9, then a hole to 20
        kv_cache_group_start: smallvec::smallvec![3],
        ..InputSlotMap::default()
    };
    assert_eq!(gapped.device_major(1).unwrap(), gapped); // identity, gap kept
    assert_eq!(
        gapped.device_major(2),
        Err(InputSlotValidationError::NonCompactTemplate)
    );
}

#[test]
fn sampler_overrides_default_resolves_to_engine_defaults() {
    // No overrides -> the resolved config is byte-identical to the engine
    // default, so a caller that supplies nothing is unaffected.
    let defaults = SamplerConfig::default();
    let resolved = SamplerOverrides::default().resolve(&defaults).unwrap();
    assert_eq!(resolved, defaults);
}

#[test]
fn sampler_overrides_partial_override_preserves_unset_defaults() {
    // Only temperature + top_p supplied; top_k and seed keep the engine
    // defaults. Confirms omitted fields fall back rather than zeroing.
    let defaults = SamplerConfig {
        repetition_penalty: 1.0,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.05,
        seed: 7,
        thinking_temperature: None,
    };
    let overrides = SamplerOverrides {
        temperature: Some(0.5),
        top_p: Some(0.8),
        ..SamplerOverrides::default()
    };
    let resolved = overrides.resolve(&defaults).unwrap();
    assert_eq!(
        resolved,
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.5,
            top_k: 40,
            top_p: 0.8,
            min_p: 0.05,
            seed: 7,
            thinking_temperature: None,
        }
    );
}

#[test]
fn sampler_overrides_full_override_replaces_every_field() {
    let overrides = SamplerOverrides {
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        temperature: Some(0.7),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: Some(0.1),
        seed: Some(1234),
        thinking_temperature: None,
    };
    let resolved = overrides.resolve(&SamplerConfig::default()).unwrap();
    assert_eq!(
        resolved,
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.1,
            seed: 1234,
            thinking_temperature: None,
        }
    );
}

#[test]
fn sampler_config_validate_accepts_greedy_and_nucleus_bounds() {
    // temperature == 0 (greedy) and top_p == 1.0 (upper bound) are valid.
    assert!(SamplerConfig::default().validate().is_ok());
    assert!(
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.5,
            top_k: 1,
            top_p: 1.0,
            min_p: 1.0,
            seed: 0,
            thinking_temperature: None,
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn sampler_config_validate_rejects_bad_temperature() {
    assert_eq!(
        SamplerConfig {
            temperature: -0.1,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTemperature { temperature: -0.1 })
    );
    assert!(matches!(
        SamplerConfig {
            temperature: f32::NAN,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTemperature { .. })
    ));
    assert!(matches!(
        SamplerConfig {
            temperature: f32::INFINITY,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTemperature { .. })
    ));
}

#[test]
fn sampler_config_validate_rejects_nonpositive_top_k() {
    assert_eq!(
        SamplerConfig {
            top_k: 0,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopK { top_k: 0 })
    );
    assert_eq!(
        SamplerConfig {
            top_k: -5,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopK { top_k: -5 })
    );
}

#[test]
fn sampler_config_validate_rejects_top_p_outside_unit_interval() {
    // 0.0 is excluded (open lower bound); > 1.0 is excluded; non-finite too.
    assert_eq!(
        SamplerConfig {
            top_p: 0.0,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopP { top_p: 0.0 })
    );
    assert_eq!(
        SamplerConfig {
            top_p: 1.5,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopP { top_p: 1.5 })
    );
    assert!(matches!(
        SamplerConfig {
            top_p: f32::NAN,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopP { .. })
    ));
}

#[test]
fn sampler_config_validate_rejects_min_p_outside_unit_interval() {
    for min_p in [-0.1, 1.5, f32::NAN, f32::INFINITY] {
        let err = SamplerConfig {
            min_p,
            ..SamplerConfig::default()
        }
        .validate()
        .expect_err("outside [0, 1]");
        assert!(
            matches!(err, SamplerConfigError::InvalidMinP { .. }),
            "{err:?}"
        );
    }
    assert_eq!(
        SamplerOverrides {
            min_p: Some(2.0),
            ..SamplerOverrides::default()
        }
        .resolve(&SamplerConfig::default())
        .map_err(|e| e.to_string()),
        Err("min_p must be finite and in [0, 1], got 2".into())
    );
}

#[test]
fn sampler_config_validate_rejects_a_bad_thinking_temperature() {
    for thinking_temperature in [-0.1, f32::NAN, f32::INFINITY] {
        let err = SamplerConfig {
            thinking_temperature: Some(thinking_temperature),
            ..SamplerConfig::default()
        }
        .validate()
        .expect_err("not finite and >= 0");
        assert!(
            matches!(err, SamplerConfigError::InvalidThinkingTemperature { .. }),
            "{err:?}"
        );
    }
    assert_eq!(
        SamplerOverrides {
            thinking_temperature: Some(-1.0),
            ..SamplerOverrides::default()
        }
        .resolve(&SamplerConfig::default())
        .map_err(|e| e.to_string()),
        Err("thinking_temperature must be finite and >= 0, got -1".into())
    );
}

#[test]
fn a_request_thinking_temperature_overrides_the_engine_default() {
    let defaults = SamplerConfig {
        thinking_temperature: Some(0.6),
        ..SamplerConfig::default()
    };
    let resolve = |thinking_temperature| {
        SamplerOverrides {
            thinking_temperature,
            ..SamplerOverrides::default()
        }
        .resolve(&defaults)
        .unwrap()
        .thinking_temperature
    };
    assert_eq!(resolve(None), Some(0.6));
    assert_eq!(resolve(Some(0.0)), Some(0.0));
    assert_eq!(resolve(Some(1.2)), Some(1.2));
}

#[test]
fn sampler_overrides_resolve_surfaces_validation_error() {
    // A bad override resolves and then fails validation, surfacing the typed
    // error rather than silently clamping.
    let overrides = SamplerOverrides {
        top_p: Some(2.0),
        ..SamplerOverrides::default()
    };
    assert_eq!(
        overrides.resolve(&SamplerConfig::default()),
        Err(SamplerConfigError::InvalidTopP { top_p: 2.0 })
    );
}

#[test]
fn a_pooled_model_refuses_spec_without_state_rollback() {
    let pooled = ModelParams {
        name: "test/pooled".to_string(),
        state_pool: Some(k3_state_pool()),
        input_slots: k3_slot_map(),
        ..ModelParams::default()
    };
    let base = Config {
        max_seq_len: 2048,
        ..Config::default()
    };
    assert_eq!(base.validate_for_model(&pooled), Ok(()));

    let mut spec = base.clone();
    spec.spec.enabled = true;
    assert!(
        spec.validate_for_model(&pooled)
            .expect_err("spec must be refused")
            .contains("speculative decoding is not supported"),
    );

    // Capture needs nothing from the pool beyond the generic slot staging.
    let capture = Config {
        enable_graph_capture: true,
        ..base.clone()
    };
    assert_eq!(capture.validate_for_model(&pooled), Ok(()));

    // Rollback is the capability that admits spec, with the pool still
    // declared.
    assert_eq!(spec.validate_for_model_with(&pooled, true, false), Ok(()));

    // Overlap needs no capability: the async launch paths issue the pool's
    // slot work ahead of the forward, as the synchronous one does.
    let overlap = Config {
        overlap_enabled: true,
        ..base.clone()
    };
    assert_eq!(overlap.validate_for_model(&pooled), Ok(()));

    // Neither gate touches an attention-only model.
    let plain = ModelParams {
        name: "test/plain".to_string(),
        ..ModelParams::default()
    };
    assert_eq!(spec.validate_for_model(&plain), Ok(()));
    assert_eq!(capture.validate_for_model(&plain), Ok(()));
    assert_eq!(overlap.validate_for_model(&plain), Ok(()));
}

/// A pooled entry that lists mixed verify serves prefix caching and the
/// mixed flag together: a prompt row in a verify batch is stamped
/// non-speculatively and its drafts come off in the stamp, so its chunk
/// end is a real depth the pool checkpoints. The boot-time sidecar
/// marker (`check_mixed_verify_spec_mef`) guards the graph, not this
/// validator.
#[test]
fn a_pooled_model_serves_mixed_verify_with_prefix_caching() {
    let pooled = ModelParams {
        name: "test/pooled".to_string(),
        state_pool: Some(k3_state_pool()),
        input_slots: k3_slot_map(),
        spec_mixed_verify: &[SpecAlgorithm::Dspark],
        ..ModelParams::default()
    };
    let base = Config {
        max_seq_len: 2048,
        spec: SpecDecodeConfig {
            enabled: true,
            algorithm: SpecAlgorithm::Dspark,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    // The boot the V1 prefix-caching contract licenses: caching on, no
    // mixed flag.
    let cached = Config {
        enable_prefix_caching: true,
        ..base.clone()
    };
    assert_eq!(cached.validate_for_model_with(&pooled, true, true), Ok(()));
    // The flag alone is fine.
    let mixed = Config {
        enable_spec_decode_mixed_batches: true,
        ..base.clone()
    };
    assert_eq!(mixed.validate_for_model_with(&pooled, true, true), Ok(()));
    // The pair passes too: the stamp ends a prompt row's state at its
    // chunk, so every chunk that rode a verify step still publishes its
    // rung.
    let both = Config {
        enable_prefix_caching: true,
        enable_spec_decode_mixed_batches: true,
        ..base.clone()
    };
    assert_eq!(both.validate_for_model_with(&pooled, true, true), Ok(()));
    // An attention-only model that declares mixed verify keeps the pair:
    // its pages are content-addressed and no rung is involved.
    let plain = ModelParams {
        name: "test/plain".into(),
        spec_mixed_verify: &[SpecAlgorithm::Dspark],
        ..ModelParams::default()
    };
    assert_eq!(both.validate_for_model_with(&plain, true, true), Ok(()));
}

/// A sidecar that declares the KV split record, as `gen_mef` writes it.
fn kv_split_record_sidecar() -> serde_json::Value {
    serde_json::json!({"kv_mixed_step_split": true})
}

/// A graph-API MEF keeps the expanded registry layout, with or without a
/// sidecar widening the template.
#[test]
fn a_graph_api_mef_consumes_the_expanded_template() {
    let model = crate::model_registry::params_for_id(
        crate::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
    )
    .expect("registered");
    assert_eq!(
        model.consumed_input_slots(None, ModuleApi::V2, 2),
        model.expanded_input_slots(2)
    );
    // The widened TP2 export adds inputs and keeps one signal buffer per
    // device after every other input.
    let expanded = model.expanded_input_slots(2).expect("expanded map");
    let consumed = model
        .consumed_input_slots(Some(&kv_split_record_sidecar()), ModuleApi::V2, 2)
        .expect("consumed map");
    let total = consumed.total_slots(2).expect("total");
    assert!(total > expanded.total_slots(2).expect("total"));
    assert_eq!(consumed.signal_buffer + 2, total);
}

/// A `ModuleV3` MEF of an entry that is not on the signal list consumes the
/// `module_v3` layout, widened first when its sidecar declares the record.
#[test]
fn a_module_v3_mef_consumes_the_module_v3_layout() {
    let model = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("registered");
    assert!(
        !crate::model_registry::signal_buffers_after_inputs(&model.name),
        "the entry keeps its own signal template"
    );
    assert_eq!(
        model.consumed_input_slots(None, ModuleApi::V3, 2),
        model.input_slots.module_v3(2)
    );
    assert_eq!(
        model.consumed_input_slots(Some(&kv_split_record_sidecar()), ModuleApi::V3, 2),
        model.input_slots.with_kv_mixed_step_split().module_v3(2)
    );
}

/// A `ModuleV3` MEF of an entry on the signal list consumes the expanded
/// layout, whose trailing signal run the `module_v3` layout would drop.
#[test]
fn a_signal_list_entry_consumes_the_expanded_layout_under_v3() {
    let model = crate::model_registry::params_for_id(
        crate::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
    )
    .expect("registered");
    assert!(crate::model_registry::signal_buffers_after_inputs(
        &model.name
    ));
    assert_eq!(
        model.consumed_input_slots(None, ModuleApi::V3, 2),
        model.expanded_input_slots(2)
    );
}

/// One device keeps the widened template unchanged under the graph API.
#[test]
fn one_device_consumes_the_widened_template_unchanged() {
    let model = crate::model_registry::params_for_id(
        crate::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
    )
    .expect("registered");
    assert_eq!(
        model.consumed_input_slots(Some(&kv_split_record_sidecar()), ModuleApi::V2, 1),
        Ok(model.input_slots.with_kv_mixed_step_split())
    );
}

/// One device still re-packs the widened template under the `ModuleV3`
/// layout: the signal slot drops and the image inputs are shared.
#[test]
fn one_device_module_v3_repacks_the_widened_template() {
    let v3 = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-6L")
        .expect("registered");
    assert!(v3.vision.is_some(), "the entry serves vision");
    assert!(
        !crate::model_registry::signal_buffers_after_inputs(&v3.name),
        "the entry keeps its own signal template"
    );
    assert_eq!(
        v3.consumed_input_slots(Some(&kv_split_record_sidecar()), ModuleApi::V3, 1),
        v3.input_slots.with_kv_mixed_step_split().module_v3(1)
    );
}

/// Kimi K3's 69 KDA layers: `kda_num_heads` 96, `kda_head_dim` 128,
/// `short_conv_kernel_size` 4, in BF16.
fn k3_state_pool() -> StatePoolConfig {
    StatePoolConfig {
        num_layers: 69,
        conv_dim: 3 * 96 * 128,
        conv_span: 3,
        num_heads: 96,
        head_dim: 128,
        state_dim: 128,
        dtype: Dtype::Bfloat16,
        ring: None,
        tail: None,
    }
}

/// The K3 graph's single-device input order (`KimiK3.input_types`):
/// `[tokens, row_offsets, return_n_logits, signal_buffer]`, one KV group,
/// then `[slot_idx, conv x 69, state x 69]`.
fn k3_slot_map() -> InputSlotMap {
    InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 3,
        kv_cache_group_start: smallvec::smallvec![4],
        state_pool: Some(StatePoolSlots::packed_from(11, 69)),
        ..InputSlotMap::default()
    }
}
