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

use clap::{CommandFactory, Parser};
use engine_core::{
    Config, ModelParams, SpecDecodeConfig, model_registry, test_logs::captured_logs,
};
use engine_sched::{DefaultSchedulingConfig, PrefillStrategy};

use super::{
    Cli, HealthHandle, MAX_IMAGE_EMBEDDING_ROWS_CAP, ModelArtifact, apply_disagg_settings,
    apply_dkv_settings, begin_drain, block_diffusion_conflicting_flags, bundle_conflicting_flags,
    confirm_device_apis, confirm_device_flags, detect_model_artifact, dkv_settings_from_cli,
    host_tier_from_cli, named_device_ordinals, resolve_chunked_prefill_for_model,
    resolve_max_image_embedding_rows, resolve_served_model_name, resolve_spec,
    validate_runtime_guards, validate_runtime_guards_with_env,
};

/// Serializes tests that mutate process env vars, so no sibling asserts
/// the refusal a leaked variable lifts.
static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn env_lock() -> tokio::sync::MutexGuard<'static, ()> {
    ENV_LOCK.blocking_lock()
}

/// Unset and explicit prefill budgets resolve without spec-specific tuning.
#[test]
fn max_batch_input_tokens_parses_unset_and_explicit_into_the_config() {
    assert_eq!(parse(&[]).max_batch_input_tokens, None);
    assert_eq!(
        parse(&["--max-batch-input-tokens", "4096"]).max_batch_input_tokens,
        Some(4_096),
    );
    // The alias reaches the same field.
    assert_eq!(
        parse(&["--prefill-token-budget", "4096"]).max_batch_input_tokens,
        Some(4_096),
    );
    for (flags, width) in [
        (vec!["--no-sampler"], 8_192usize),
        (
            vec!["--no-sampler", "--max-batch-input-tokens", "4096"],
            4_096,
        ),
        (
            vec!["--no-sampler", "--prefill-token-budget", "4096"],
            4_096,
        ),
    ] {
        let config = super::config_from_mef_flags(&parse(&flags)).expect("MEF flags");
        assert_eq!(config.ring_prefill_width, width, "{flags:?}");
    }
}

/// A boot from MEF flags names no reasoning tokens, so a nonzero thinking
/// temperature default could never apply.
#[test]
fn a_mef_flag_boot_refuses_a_thinking_temperature_default() {
    let error = super::config_from_mef_flags(&parse(&["--thinking-temperature", "0.6"]))
        .expect_err("no reasoning tokens");
    assert!(
        error.contains("--thinking-temperature 0.6 needs a model that names its reasoning tokens"),
        "{error}"
    );
    super::config_from_mef_flags(&parse(&["--thinking-temperature", "0", "--no-sampler"]))
        .expect("a zero default changes nothing");
}

/// Eager-only layouts must remain usable when graph capture defaults on.
#[test]
fn defaulted_capture_steps_aside_for_eager_only_layouts() {
    let relaxed = |id: &str, devices: &str, flags: &[&str]| {
        let model = model_registry::params_for_id(id).expect("registered");
        let mut argv = vec![
            "engine-cli",
            "--model-id",
            id,
            "--model-mef-path",
            "/dev/null",
            "--no-sampler",
            "--devices",
            devices,
        ];
        argv.extend_from_slice(flags);
        let cli = Cli::try_parse_from(argv).expect("flags parse");
        let flags_config = super::config_from_mef_flags(&cli).expect("MEF flags");
        super::config_from_cli(&cli, flags_config, true, true, false)
            .relax_default_graph_capture(&model, false)
    };
    // M3.1's DSpark adapter captures nothing of its own at this layout,
    // so a defaulted capture steps aside there.
    assert_eq!(
        relaxed(
            "modular/MiniMax-M3.1-preview-tp",
            "0,1",
            &["--spec", "--spec-algorithm", "dspark"]
        ),
        Some("the eager-only DSpark spec path")
    );
}

/// [`Config::eplb`] as `extra` flags set it, before any startup gate.
fn eplb_startup(extra: &[&str]) -> Result<Option<engine_core::eplb::EplbConfig>, String> {
    let mut argv = vec!["engine-cli", "--model", "unused"];
    argv.extend_from_slice(extra);
    super::eplb_from_cli(&Cli::try_parse_from(argv).expect("flags parse"))
}

#[test]
fn eplb_is_off_without_the_flag() {
    assert_eq!(eplb_startup(&[]), Ok(None));
}

#[test]
fn eplb_alone_takes_the_defaults() {
    assert_eq!(
        eplb_startup(&["--eplb"]),
        Ok(Some(engine_core::eplb::EplbConfig::default()))
    );
}

#[test]
fn eplb_config_reads_inline_json() {
    let config = eplb_startup(&[
        "--eplb",
        "--eplb-config",
        r#"{"runtime": {"window_steps": 10, "interval_steps": 20, "stat_interval_steps": 5}}"#,
    ])
    .unwrap()
    .unwrap();
    assert_eq!(
        (
            config.runtime.window_steps,
            config.runtime.interval_steps,
            config.runtime.stat_interval_steps
        ),
        (10, 20, 5)
    );
}

#[test]
fn eplb_config_reads_a_file() {
    with_temp_dir(|dir| {
        let path = dir.join("eplb.json");
        std::fs::write(&path, r#"{"runtime": {"report": "both"}}"#).unwrap();
        let config = eplb_startup(&["--eplb", "--eplb-config", path.to_str().unwrap()])
            .unwrap()
            .unwrap();
        assert_eq!(config.runtime.report, engine_core::eplb::Report::Both);
    });
}

#[test]
fn eplb_config_requires_eplb() {
    assert_eq!(
        eplb_startup(&["--eplb-config", "{}"]),
        Err("--eplb-config requires --eplb".to_owned())
    );
}

#[test]
fn eplb_config_names_the_broken_rule() {
    let err = eplb_startup(&[
        "--eplb",
        "--eplb-config",
        r#"{"runtime": {"apply": {"transport": "nccl"}}}"#,
    ])
    .unwrap_err();
    assert!(
        err.starts_with("--eplb-config:") && err.contains("runtime.apply.transport"),
        "{err}"
    );
}

/// The tally is a property of the export, not of `--eplb`: a counting
/// MEF declares it whether or not the engine reads it back, which the
/// first M3 run on hardware showed when `--eplb` was resolved too late
/// and the graph's tally inputs went unfed.
#[test]
fn a_counting_export_declares_its_tally_with_or_without_eplb() {
    use engine_core::{ExtraInputKind, eplb::ExpertLoadShape};

    let id = model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY;
    let dir = std::env::temp_dir().join(format!("eplb-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mef = dir.join("m3.mef");
    std::fs::write(&mef, b"mef bytes").unwrap();
    let sidecar = mef.with_extension("eplb-spec.json");
    let write_sidecar = || {
        let body = serde_json::json!({
            "format": "mach-eplb-spec", "version": 1,
            "mef_sha256": engine_core::mef_hash::mef_sha256(mef.to_str().unwrap()).unwrap(),
            "export": {"redundant_experts_per_gpu": 0},
            "ep_size": 8, "redundant_experts_per_gpu": 0, "slots_per_gpu": 16,
            "max_replicas": 1, "counters": true, "num_layers": 60,
            "moe_layer_indices": (3..60).collect::<Vec<u32>>(),
            "num_logical_experts": 128, "num_experts_per_token": 4,
        });
        std::fs::write(&sidecar, body.to_string()).unwrap();
    };
    let bind = |eplb: bool| {
        let mut argv = vec![
            "engine-cli",
            "--model-id",
            id,
            "--model-mef-path",
            mef.to_str().unwrap(),
            "--weights-path",
            "/dev/null",
            "--no-sampler",
            "--devices",
            "0,1,2,3,4,5,6,7",
            "--ep",
        ];
        if eplb {
            argv.push("--eplb");
        }
        let cli = Cli::try_parse_from(argv).expect("flags parse");
        let mut config = super::config_from_mef_flags(&cli).unwrap();
        let mut model = model_registry::params_for_id(id).expect("registered");
        super::bind_expert_load(&cli, &mut config, &mut model).map(|()| {
            let tallies = model
                .input_slots
                .extra_inputs
                .iter()
                .filter(|e| e.kind == ExtraInputKind::EplbExpertLoad)
                .count();
            (config.eplb_expert_load, tallies)
        })
    };

    let counting = Some(ExpertLoadShape {
        rows: 60,
        slots_per_gpu: 16,
    });
    write_sidecar();
    assert_eq!(bind(true), Ok((counting, 1)));
    assert_eq!(
        bind(false),
        Ok((counting, 1)),
        "the graph takes it without --eplb"
    );

    std::fs::remove_file(&sidecar).unwrap();
    assert_eq!(bind(false), Ok((None, 0)), "no sidecar, no tally");

    std::fs::write(&sidecar, "{").unwrap();
    let err = bind(false).unwrap_err();
    assert!(
        err.contains("cannot tell whether the graph counts"),
        "{err}"
    );
    // With --eplb the gate reports the unreadable sidecar by name.
    assert_eq!(bind(true), Ok((None, 0)));
}

#[test]
fn help_lists_the_eplb_flags() {
    let help = <Cli as clap::CommandFactory>::command()
        .render_long_help()
        .to_string();
    for flag in ["--eplb", "--eplb-config <JSON|PATH>"] {
        assert!(help.lines().any(|l| l.trim() == flag), "{flag}: {help}");
    }
}

/// Overlap is on unless `--no-overlap` turns it off, the registry opts
/// the model out, or the GPU is not NVIDIA's; `--overlap` asks for it by
/// name, opted out or not, as MAX's explicit flag does.
#[test]
fn overlap_is_on_by_default_unless_the_model_opts_out() {
    let plain = "test/model";
    let m31 = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let resolve = |id: &str, extra: &[&str]| {
        let mut args = vec![
            "engine-cli",
            "--model-id",
            id,
            "--model-mef-path",
            "/dev/null",
            "--weights-path",
            "/dev/null",
        ];
        args.extend(extra);
        let cli = super::overlap_default(Cli::try_parse_from(args).expect("flags parse"), |_| None);
        (cli.overlap, cli.overlap_defaulted)
    };
    assert_eq!(resolve(plain, &[]), (true, true));
    assert_eq!(resolve(plain, &["--no-overlap"]), (false, false));
    assert_eq!(resolve(plain, &["--overlap"]), (true, false));
    let dspark = ["--spec", "--spec-algorithm", "dspark"];
    assert_eq!(resolve(m31, &dspark), (false, false), "opted out");
    assert_eq!(
        resolve(m31, &[&dspark[..], &["--overlap"]].concat()),
        (true, false)
    );
    assert_eq!(resolve(m31, &[]), (true, true), "measured with DSpark only");
    assert_eq!(
        resolve(plain, &["--dkv-endpoint", "dkv:1"]),
        (true, true),
        "dKV attaches under overlap"
    );
    let on = |api: &str, extra: &[&str]| {
        let mut args = vec![
            "engine-cli",
            "--model-id",
            plain,
            "--model-mef-path",
            "/dev/null",
            "--weights-path",
            "/dev/null",
        ];
        args.extend(extra);
        let cli = Cli::try_parse_from(args).expect("flags parse");
        let cli = super::overlap_default(cli, |_| Some(api.to_owned()));
        (cli.overlap, cli.overlap_defaulted)
    };
    assert_eq!(on("cuda", &[]), (true, true));
    assert_eq!(on("hip", &[]), (false, false), "not run on AMD yet");
    assert_eq!(on("hip", &["--overlap"]), (true, false));
    assert!(Cli::try_parse_from(["engine-cli", "--overlap", "--no-overlap"]).is_err());
    let bundle = super::with_overlap_default(
        Cli::try_parse_from(["engine-cli", "--model", "/bundles/x"]).expect("flags parse"),
    );
    assert!(
        bundle_conflicting_flags(&bundle).is_empty(),
        "a default is not a flag a diffusion bundle refuses"
    );
}

/// A defaulted overlap never costs a boot its graph capture: an EP entry
/// that captures decode only without overlap keeps capture and boots
/// synchronously.
/// Sampled with a sampler MEF and with the helpers named, so the default
/// reaches the gates rather than stepping aside first.
#[test]
fn a_defaulted_overlap_never_costs_graph_capture() {
    let startup = |id: &str, extra: &[&str]| {
        let model = model_registry::params_for_id(id).expect("registered");
        let mut args = vec![
            "engine-cli",
            "--model-id",
            id,
            "--model-mef-path",
            "/dev/null",
            "--weights-path",
            "/dev/null",
            "--sampler-mef-path",
            "/dev/null",
            "--overlap-realize-inplace-mef",
            "i.mef",
        ];
        args.extend(extra);
        let cli = super::with_overlap_default(Cli::try_parse_from(args).expect("flags parse"));
        super::config_from_mef_flags(&cli)
            .and_then(|config| super::resolve_startup(&cli, config, &model, false, |_| {}))
            .map(|startup| {
                (
                    startup.config.enable_graph_capture,
                    startup.config.overlap_enabled,
                )
            })
    };
    let ep = ["--devices", "0,1,2,3", "--ep", "--ep-init-mef", "/dev/null"];
    assert_eq!(
        startup(model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY, &ep),
        Ok((true, false))
    );
}

/// Encoder handles are on unless turned off, and only an explicit
/// `--encoder-handles` asks for them, which is what the inert-flag warning
/// keys on.
#[test]
fn encoder_handles_default_on_and_the_flag_is_explicit() {
    let parse = |extra: &[&str]| {
        let mut args = MIN_REQUIRED_ARGS.to_vec();
        args.extend(extra);
        Cli::parse_from(args).encoder_handles
    };
    assert_eq!(parse(&[]), None);
    assert_eq!(parse(&["--encoder-handles"]), Some(true));
    assert_eq!(parse(&["--encoder-handles=true"]), Some(true));
    assert_eq!(parse(&["--encoder-handles=false"]), Some(false));
}

/// Both shutdown signals reach tokio and not the handler MAX's runtime init
/// leaves behind. Goes through `shutdown_signals`, the function
/// `serve_until_shutdown` registers with. The stand-in handler only counts,
/// so a regression fails the assertion instead of killing the test binary
/// as MAX's handler would. The only test here that touches SIGTERM or
/// SIGINT: tokio's registration is process-wide and must come after the
/// stand-in is installed.
#[tokio::test]
async fn shutdown_signals_reach_tokio_not_the_runtimes_handler() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FOREIGN_CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn foreign_handler(_: libc::c_int) {
        FOREIGN_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    for sig in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: the handler only touches an atomic, which is
        // async-signal-safe.
        unsafe {
            libc::signal(
                sig,
                foreign_handler as extern "C" fn(libc::c_int) as libc::sighandler_t,
            );
        }
    }
    let (mut sigterm, mut sigint) = super::shutdown_signals().expect("register shutdown signals");

    for sig in [
        nix::sys::signal::Signal::SIGTERM,
        nix::sys::signal::Signal::SIGINT,
    ] {
        nix::sys::signal::raise(sig).unwrap();
        super::pipeline_main::assert_signal_shutdown_cleans_up_tail(&mut sigterm, &mut sigint)
            .await;
    }
    assert_eq!(
        FOREIGN_CALLS.load(Ordering::SeqCst),
        0,
        "tokio chained to the previously installed handler"
    );
}

/// `begin_drain` must both shed readiness and signal the server to stop
/// accepting. Their order is not asserted because it is not observable: no
/// await point separates the second from the first's return.
#[tokio::test]
async fn begin_drain_sheds_readiness_and_signals_the_server() {
    use engine_core::FakeEngine;
    use engine_server::health::{
        ENGINE_WATCH_PERIOD, INFERENCE_SERVICE, LIVENESS_SERVICE, OVERALL_SERVICE, ServingStatus,
    };

    let health = HealthHandle::new().await;
    health
        .set_ready(
            std::sync::Arc::new(FakeEngine::new(vec![])),
            ENGINE_WATCH_PERIOD,
        )
        .await;
    let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);

    begin_drain(&health, &drain_tx).await;

    assert_eq!(
        health.status(OVERALL_SERVICE).await,
        Some(ServingStatus::NotServing)
    );
    assert_eq!(
        health.status(INFERENCE_SERVICE).await,
        Some(ServingStatus::NotServing)
    );
    assert_eq!(
        health.status(LIVENESS_SERVICE).await,
        Some(ServingStatus::Serving),
        "drain must not lower liveness"
    );
    assert!(*drain_rx.borrow(), "server must be told to stop accepting");
}

/// A boot that serves no pipeline artifact, a token MEF or a diffusion
/// bundle, refuses `flag` by name at startup.
async fn assert_refused_off_the_artifact_boot(flag: &str) {
    let bundle = std::env::temp_dir().join(format!(
        "engine-cli-artifact-only{flag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&bundle).expect("bundle dir");
    std::fs::write(bundle.join("bundle.json"), "{}").expect("bundle manifest");
    for model in ["/dev/null".to_owned(), bundle.display().to_string()] {
        let booted = super::boot_engine([
            "--model-id",
            "test/model",
            "--model-mef-path",
            model.as_str(),
            "--weights-path",
            "/dev/null",
            flag,
            "1",
        ])
        .await;
        let Err(why) = booted else {
            panic!("{model}: the boot was not refused");
        };
        assert!(
            why.contains(&format!("{flag} applies to artifact serving only")),
            "{model}: {why}"
        );
    }
    let _ = std::fs::remove_dir_all(&bundle);
}

/// MXSERV-1159: a token boot whose --model does not exist is refused by
/// name, not by the sampler check that runs before the file is opened.
#[tokio::test]
async fn a_missing_model_is_refused_before_the_sampler_check() {
    let Err(why) = super::boot_engine([
        "--model-id",
        "test/model",
        "--model-mef-path",
        "/no/such/dir/gemma.m",
        "--weights-path",
        "/dev/null",
    ])
    .await
    else {
        panic!("the boot was not refused");
    };
    assert!(
        why.starts_with("engine-cli: --model /no/such/dir/gemma.m: "),
        "{why}"
    );
}

#[tokio::test]
async fn the_fallback_eager_peak_flag_is_refused_off_the_artifact_boot() {
    assert_refused_off_the_artifact_boot("--fallback-eager-peak-bytes").await;
}

// TODO(HWB-1202): remove once the runtime's free-memory reading
// reflects its allocations.
#[tokio::test]
async fn the_device_resident_flag_is_refused_off_the_artifact_boot() {
    assert_refused_off_the_artifact_boot("--device-resident-bytes").await;
}

/// Minimal arg list satisfying every `#[arg(long)]` without a
/// default. Tests append the flags they care about; everything else
/// stays at its declared default.
const MIN_REQUIRED_ARGS: &[&str] = &[
    "engine-cli",
    "--model-id",
    "test/model",
    "--model-mef-path",
    "/dev/null",
    "--weights-path",
    "/dev/null",
];

fn parse(extra: &[&str]) -> Cli {
    try_parse(extra).expect("CLI parse failed")
}

fn try_parse(extra: &[&str]) -> Result<Cli, clap::Error> {
    let mut argv: Vec<&str> = MIN_REQUIRED_ARGS.to_vec();
    argv.extend_from_slice(extra);
    Cli::try_parse_from(argv)
}

#[test]
fn encoder_only_mode_reaches_the_scheduler_config_and_needs_pulls() {
    let config = |flags: &[&str]| {
        super::config_from_cli(&parse(flags), Config::default(), true, true, false)
    };
    assert!(!config(&[]).encoder_pulls_required);
    let required = ["--encoder-pull-mode", "required"];
    assert!(config(&required).encoder_pulls_required);
    assert!(try_parse(&["--encoder-pull-mode", "never"]).is_err());

    let refusal = |flags: &[&str], mef: &str| super::encoder_pull_mode_refusal(&parse(flags), mef);
    assert_eq!(refusal(&[], ""), None);
    assert_eq!(refusal(&required, "/v.mef"), None);
    assert!(
        refusal(&required, "")
            .unwrap()
            .contains("--vision-mef-path")
    );
    for off in [
        "--encoder-pull-timeout-ms=0",
        "--encoder-pull-concurrency=0",
    ] {
        let flags = [required[0], required[1], off];
        assert!(refusal(&flags, "/v.mef").is_some(), "{off}");
    }
}

/// The DP prefill hold's flags reach the config, the hold off and the
/// balance threshold `0.75` by default, and the removed ones still parse so the boot can
/// fail naming their replacements.
#[test]
fn dp_prefill_hold_flags_reach_the_config() {
    let config = super::config_from_cli(&parse(&[]), Config::default(), true, true, false);
    assert_eq!(config.dp_prefill_max_hold_us, 0);
    assert_eq!(config.dp_prefill_balance_threshold, 0.75);
    let config = super::config_from_cli(
        &parse(&[
            "--dp-prefill-max-hold-us",
            "1500000",
            "--dp-prefill-balance-threshold",
            "0.3",
        ]),
        Config::default(),
        true,
        true,
        false,
    );
    assert_eq!(config.dp_prefill_max_hold_us, 1_500_000);
    assert_eq!(config.dp_prefill_balance_threshold, 0.3);
    assert_eq!(config.validate(), Ok(()));
}

/// On the registry boot, as on the artifact boot, a data-parallel step
/// mixes by default where it can, with the hold off.
/// `--no-enable-in-flight-batching` turns the mixing off, and an
/// explicit ceiling turns the hold on.
#[test]
fn dp_registry_boot_mixes_by_default() {
    let model =
        model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8").expect("registered");
    assert_eq!(model.data_parallel_degree(), 8);
    let resolve = |args: &[&str]| {
        let cli = parse(args);
        let mut config = Config::default();
        let mut sched = super::DefaultSchedulingConfig::default();
        super::resolve_dp_prefill_defaults(&cli, &mut config, &mut sched, &model);
        (
            sched.enable_in_flight_batching,
            config.dp_prefill_max_hold_us,
        )
    };
    assert_eq!(resolve(&[]), (true, 0));
    assert_eq!(resolve(&["--no-enable-in-flight-batching"]), (false, 0));
    assert_eq!(
        resolve(&["--dp-prefill-max-hold-us", "20000"]),
        (true, 20_000)
    );
}

#[test]
fn unset_max_new_tokens_leaves_the_remaining_context() {
    let config = super::config_from_cli(&parse(&[]), Config::default(), true, true, false);
    assert_eq!(config.default_max_new_tokens, usize::MAX);
    let config = super::config_from_cli(
        &parse(&["--max-new-tokens", "256"]),
        Config::default(),
        true,
        true,
        false,
    );
    assert_eq!(config.default_max_new_tokens, 256);
}

#[test]
fn max_queue_size_defaults_to_unbounded() {
    let config = super::config_from_cli(&parse(&[]), Config::default(), true, true, false);
    assert_eq!(config.max_queue_size, 0);
    let cli = parse(&["--max-queue-size", "8"]);
    assert_eq!(cli.max_queue_size, 8);
    let config = super::config_from_cli(&cli, Config::default(), true, true, false);
    assert_eq!(config.max_queue_size, 8);
}

#[test]
fn request_seed_is_optional() {
    assert_eq!(parse(&[]).seed, None);
    assert_eq!(parse(&["--seed", "42"]).seed, Some(42));
    assert_eq!(parse(&["--seed", "0"]).seed, Some(0));
    for seed in ["0", "42", "18446744073709551615"] {
        let cli = parse(&["--seed", seed, "--no-sampler"]);
        let config = super::config_from_mef_flags(&cli).expect("MEF flags");
        let config = super::config_from_cli(&cli, config, true, true, false);
        assert_eq!(config.sampler.seed, seed.parse::<u64>().unwrap());
    }
}

/// The flag implies in-flight batching only where mixed verify is in effect, and warns
/// wherever no batch mixes under it; the hidden legacy off switch still wins.
#[test]
fn spec_decode_mixed_batches_flag_mixes_only_with_mixed_verify_and_warns_otherwise() {
    let flag = "--enable-spec-decode-mixed-batches";
    for (model, flags, in_flight, warns) in [
        (tp_params(), &["--spec", flag][..], true, false),
        (tp_params(), &["--spec"][..], false, false),
        (tp_params(), &[flag][..], false, true),
        (
            tp_params(),
            &["--spec", flag, "--no-enable-in-flight-batching"][..],
            false,
            true,
        ),
    ] {
        let mut argv = flags.to_vec();
        argv.push("--no-sampler");
        let cli = parse(&argv);
        let flags_config = super::config_from_mef_flags(&cli).expect("MEF flags");
        let config = super::config_from_cli(&cli, flags_config, false, false, false);
        let logs = captured_logs(tracing::Level::WARN, || {
            let (sched, _) =
                super::build_sched_config(&cli, &config, &model).expect("sched config");
            assert_eq!(
                sched.enable_in_flight_batching, in_flight,
                "{} {flags:?}",
                model.name
            );
            // Mixed verify leaves the prefill strategy to its flag.
            assert_eq!(
                sched.prefill_strategy,
                PrefillStrategy::Fcfs,
                "{} {flags:?}",
                model.name
            );
        });
        assert_eq!(
            logs.contains(&format!("{flag} has no effect")),
            warns,
            "{} {flags:?}",
            model.name
        );
    }
}

#[test]
fn a_head_share_of_zero_is_refused() {
    for share in ["0", "-0.1", "1.5"] {
        assert!(
            try_parse(&[
                "--scheduling-strategy",
                "sjf",
                "--sjf-prefill-head-share",
                share
            ])
            .is_err(),
            "{share}"
        );
    }
    assert!(try_parse(&["--sjf-prefill-head-share", "1"]).is_ok());
}

#[test]
fn scheduling_strategy_flags_reach_the_policy() {
    for (flags, strategy, head_share) in [
        (&[][..], PrefillStrategy::Fcfs, 0.25),
        (
            &["--scheduling-strategy", "first-come-first-serve"][..],
            PrefillStrategy::Fcfs,
            0.25,
        ),
        (
            &["--scheduling-strategy", "sjf"][..],
            PrefillStrategy::Sjf,
            0.25,
        ),
        (
            &["--scheduling-strategy", "shortest-job-first"][..],
            PrefillStrategy::Sjf,
            0.25,
        ),
        (
            &[
                "--scheduling-strategy",
                "sjf",
                "--sjf-prefill-head-share",
                "0.5",
            ][..],
            PrefillStrategy::Sjf,
            0.5,
        ),
    ] {
        let mut argv = flags.to_vec();
        argv.push("--no-sampler");
        let cli = parse(&argv);
        let flags_config = super::config_from_mef_flags(&cli).expect("MEF flags");
        let config = super::config_from_cli(&cli, flags_config, false, false, false);
        let (sched, _) =
            super::build_sched_config(&cli, &config, &tp_params()).expect("sched config");
        assert_eq!(sched.prefill_strategy, strategy, "{flags:?}");
        assert!(
            (sched.prefill_head_share - head_share).abs() < 1e-9,
            "{flags:?}"
        );
    }
}

/// The digest's in-flight flag and the scheduler follow the same rule: only an
/// algorithm the entry lists for mixed verify implies in-flight batching, and
/// the warning for another one says the entry must list it.
#[test]
fn run_info_in_flight_batching_follows_the_selected_algorithm() {
    let model = tp_params();
    for (algorithm, in_flight) in [("mtp", true), ("dflash", false)] {
        let cli = parse(&[
            "--spec",
            "--enable-spec-decode-mixed-batches",
            "--spec-algorithm",
            algorithm,
            "--no-sampler",
        ]);
        let flags_config = super::config_from_mef_flags(&cli).expect("MEF flags");
        let config = super::config_from_cli(&cli, flags_config, false, false, false);
        let info = super::digest_run_info(&cli, &config, &model, false, false, false);
        assert_eq!(info.flags.in_flight_batching, in_flight, "{algorithm}");
        let logs = captured_logs(tracing::Level::WARN, || {
            let (sched, _) =
                super::build_sched_config(&cli, &config, &model).expect("sched config");
            assert_eq!(sched.enable_in_flight_batching, in_flight, "{algorithm}");
        });
        assert_eq!(
            logs.contains("registry entry lists the selected --spec-algorithm"),
            !in_flight,
            "{algorithm}"
        );
    }
}

/// A spec MEF beside its hash-bound sidecar, with `extra` spliced past
/// `mef_sha256`. The recorded `max_batch_size` deliberately disagrees
/// with the CLI default, so a boot that passes the mixed-verify check
/// still refuses at the runtime-shapes check, after it.
fn spec_mef_with_sidecar(tag: &str, extra: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mach-boot-{tag}"));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mef = dir.join("spec.mef");
    std::fs::write(&mef, b"MEF-BOOT-1").expect("write mef");
    let hash =
        engine_core::mef_hash::mef_sha256(mef.to_str().expect("utf8 path")).expect("hash mef");
    std::fs::write(
        dir.join("spec.input-spec.json"),
        format!(r#"{{"mef_sha256": "{hash}", {extra}}}"#),
    )
    .expect("write sidecar");
    mef.to_str().expect("utf8 path").to_owned()
}

/// Every registry entry that lists mixed verify serves it with prefix
/// caching on: the config the CLI builds from default flags plus `--spec`
/// and `--enable-spec-decode-mixed-batches` passes validation for each
/// algorithm the entry lists, booted at every form the entry is verified
/// at (one device, or each verified count under `--ep`). The registry is
/// iterated itself, so the next pooled entry that claims mixed verify is
/// covered the day it lands.
#[test]
fn every_mixed_verify_entry_validates_with_prefix_caching() {
    use engine_core::test_spec_boot::spec_booted_model;

    use super::registry_contract::boot_argv_tail;
    // A strict-load entry needs a spec MEF that declares the bitmask;
    // the gate is not under test here.
    let spec_mef = spec_mef_with_sidecar("mv-prefix-caching", r#""bitmask_acceptance": true"#);
    let mut checked = 0;
    for id in model_registry::registered_ids() {
        let model = model_registry::params_for_id(id).expect("a registered id builds");
        for algorithm in model.spec_mixed_verify {
            let name = algorithm.as_str();
            // The boot appends the drafter's KV group and grows the
            // target layers before validating; `spec_booted_model` is
            // that same step.
            let booted = spec_booted_model(id, &model, *algorithm);
            let ep = model_registry::is_ep_servable(id);
            // An EP entry boots at each verified count: the ep gate
            // refuses every other count, so these are the only forms
            // the CLI can boot.
            let forms: &[usize] = if ep {
                model_registry::verified_device_counts(id)
            } else {
                &[1]
            };
            for n_devices in forms {
                let mut argv = MIN_REQUIRED_ARGS
                    .to_vec()
                    .into_iter()
                    .chain([
                        "--spec",
                        "--spec-algorithm",
                        name,
                        "--enable-spec-decode-mixed-batches",
                        "--spec-model-path",
                        &spec_mef,
                        "--no-sampler",
                    ])
                    .map(str::to_owned)
                    .collect::<Vec<_>>();
                // A drafter that pins K to its trained block refuses
                // the default K, so boot at the block width.
                if let Some(drafter) = model_registry::spec_drafter(id, *algorithm)
                    .filter(|drafter| drafter.pins_k_to_block)
                {
                    argv.push("--num-speculative-tokens".to_owned());
                    argv.push(drafter.block_size.to_string());
                }
                // The fused spec MEF is the boot's --model-mef-path.
                argv[4] = spec_mef.clone();
                boot_argv_tail(&mut argv, *n_devices, ep);
                let cli = Cli::try_parse_from(argv).expect("flags parse");
                let config = super::config_from_mef_flags(&cli).expect("MEF flags");
                let startup = super::resolve_startup(&cli, config, &booted, false, |_| {})
                    .unwrap_or_else(|err| {
                        panic!("{id} {name} at {n_devices} devices must validate: {err}")
                    });
                assert!(
                    startup.config.enable_prefix_caching,
                    "{id} {name} at {n_devices} devices: prefix caching must stay on \
                         beside mixed verify"
                );
                startup
                    .config
                    .validate_for_model(&booted)
                    .unwrap_or_else(|err| {
                        panic!("{id} {name} at {n_devices} devices must validate: {err}")
                    });
                checked += 1;
            }
        }
    }
    // A population of zero means the loop stopped observing the registry.
    assert!(checked > 0, "no registry entry lists mixed verify");
}

#[test]
fn mixed_verify_flags_reach_the_config_before_the_boot_checks() {
    let cli = parse(&[
        "--spec",
        "--enable-spec-decode-mixed-batches",
        "--num-speculative-tokens-mixed-batch",
        "9",
    ]);
    // The boot checks read the policy off the MEF-flags config, before
    // `config_from_cli` re-resolves it.
    let flags_config = super::config_from_mef_flags(&cli).expect("MEF flags");
    assert!(flags_config.enable_spec_decode_mixed_batches);
    let config = super::config_from_cli(&cli, flags_config, false, false, false);
    assert_eq!(config.num_speculative_tokens_mixed_batch, Some(9));
}

/// A windowed model whose TP ABI is verified, whose decoder takes image
/// rows, and which verifies MTP drafts in mixed batches.
fn tp_params() -> engine_core::ModelParams {
    engine_core::ModelParams {
        tp_servable: true,
        mtp_drafter: model_registry::MtpDrafter::Generic,
        spec_mixed_verify: &[engine_core::SpecAlgorithm::Mtp],
        input_slots: engine_core::InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            image_embeddings: 3,
            image_token_indices: 4,
            signal_buffer: 5,
            kv_cache_group_start: smallvec::smallvec![6, 13],
            ..engine_core::InputSlotMap::default()
        },
        ..engine_core::test_models::windowed_full_hybrid()
    }
}

/// A registered model whose TP ABI is verified, for the passing direction of
/// the multi-device gates, which read the registry by name.
fn registered_tp_params() -> engine_core::ModelParams {
    model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").expect("M3.1 params")
}

// ---- clap field plumbing: thin parsing coverage ----

/// `--devices` supersedes `--device`, so the pair would run on ordinals
/// the user did not ask for.
#[test]
fn cli_rejects_device_alongside_devices() {
    let err =
        try_parse(&["--device", "1", "--devices", "0,1"]).expect_err("the pair must not parse");
    assert!(
        err.to_string().contains("cannot be used with"),
        "expected a clap conflict, got: {err}",
    );
}

/// The per-type KV knobs the unified pool replaced (design 7.1) are gone,
/// not ignored: a script that still passes one fails at parse time rather
/// than silently serving a configuration it did not ask for.
#[test]
fn the_flags_the_unified_pool_replaced_are_rejected() {
    for (flag, value) in [
        ("--max-num-sequences", Some("8")),
        ("--kv-cache-memory-bytes", Some("1")),
        ("--kv-cache-budget-cap-bytes", Some("1")),
        ("--kv-safety-reserve-bytes", Some("1")),
        ("--kv-priced-seq-len", Some("1")),
        ("--enable-request-kv-admission", None),
        ("--kv-cache-watermark", Some("0.9")),
        ("--kvcache-ce-watermark", Some("0.9")),
        ("--enable-kv-cache-watermark", None),
        ("--enable-kv-backpressure-reject", None),
        ("--kv-backpressure-fraction", Some("0.9")),
        ("--kv-backpressure-recycle-threshold", Some("1")),
        ("--kv-backpressure-recompute-thresholds", Some("1,2")),
        ("--enable-kv-decode-reserve", None),
        ("--kv-decode-reserve-ratio", Some("1.0")),
        ("--kv-decode-reserve-min-ratio", Some("1.0")),
        ("--kv-decode-reserve-max-ratio", Some("1.0")),
        ("--kv-decode-reserve-max-tokens", Some("1")),
        ("--enable-kv-decode-reserve-load-gate", None),
        ("--state-checkpoint-slots", Some("1")),
        ("--state-checkpoint-rung-stride", Some("1")),
        ("--state-checkpoint-max-rungs", Some("1")),
        ("--dkv-over-window-restore", None),
        ("--dkv-offload-stride-windows", Some("8")),
        ("--kv-windowed-first-split", None),
        ("--swa-local-rank-stride-windows", Some("4")),
        ("--disagg-export-page-cap", Some("0.5")),
        ("--disagg-offload-imports", Some("true")),
    ] {
        let mut argv = vec![flag];
        argv.extend(value);
        assert!(
            try_parse(&argv).is_err(),
            "{flag} must no longer parse: the unified pool sizes and admits by itself"
        );
    }
    // The one knob stays.
    assert!(try_parse(&["--device-memory-utilization", "0.8"]).is_ok());
}

/// The one knob must be positive: it is the only thing that sizes the pool.
#[test]
fn a_zero_utilization_is_refused_before_the_engine_boots() {
    let config = Config {
        device_memory_utilization: 0.0,
        ..Config::default()
    };
    let err = validate_runtime_guards(
        &config,
        &ModelParams::default(),
        &DefaultSchedulingConfig::default(),
    )
    .unwrap_err();
    assert!(err.contains("--device-memory-utilization"), "{err}");
}

/// The conflicts must fire on what was typed, not on defaults.
#[test]
fn cli_conflicts_ignore_defaulted_values() {
    assert!(parse(&["--no-sampler"]).no_sampler);
    assert_eq!(parse(&["--devices", "0,1"]).devices, vec![0, 1]);
}

/// `--model` alone parses: the artifact kind is detected at boot, not by
/// a mode flag, so `--model-id` / `--weights-path` cannot be
/// clap-required (a bundle carries both in its manifest).
#[test]
fn cli_model_alone_parses() {
    let cli = Cli::try_parse_from(["engine-cli", "--model", "/bundles/x"])
        .expect("--model alone must parse; kind detection happens at boot");
    assert_eq!(cli.model_mef_path, "/bundles/x");
    assert!(cli.model_id.is_none());
    assert!(cli.weights_path.is_none());
}

/// `--model` is always required: a spec boot names its fused spec MEF
/// with it.
#[test]
fn cli_model_is_required() {
    for argv in [&["engine-cli"][..], &["engine-cli", "--spec"]] {
        let err = Cli::try_parse_from(argv).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
    }
    let cli = Cli::try_parse_from(["engine-cli", "--spec", "--model", "spec.mef"])
        .expect("a spec boot names its fused MEF");
    assert_eq!(cli.spec_mef_path(), "spec.mef");
}

/// Creates a unique temp dir, runs `f` on it, and cleans up.
fn with_temp_dir(f: impl FnOnce(&std::path::Path)) {
    let dir = std::env::temp_dir().join(format!(
        "engine-cli-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    f(&dir);
    std::fs::remove_dir_all(&dir).expect("remove temp dir");
}

/// A directory holding `bundle.json` is a diffusion bundle; the same
/// directory addressed through its `bundle.json` resolves identically.
#[test]
fn detect_dir_with_manifest_is_a_bundle() {
    with_temp_dir(|dir| {
        std::fs::write(dir.join("bundle.json"), "{}").expect("write manifest");
        let ModelArtifact::DiffusionBundle(found) =
            detect_model_artifact(dir).expect("bundle dir must detect")
        else {
            panic!("directory with bundle.json must detect as a bundle");
        };
        assert_eq!(found, dir);

        let ModelArtifact::DiffusionBundle(found) =
            detect_model_artifact(&dir.join("bundle.json")).expect("bundle.json path must detect")
        else {
            panic!("a bundle.json path must detect as a bundle");
        };
        assert_eq!(found, dir);
    });
}

/// A directory without `bundle.json` fails loud naming what is missing,
/// rather than falling through to the MEF loader.
#[test]
fn detect_dir_without_manifest_fails_loud() {
    with_temp_dir(|dir| {
        let err = detect_model_artifact(dir).expect_err("bare directory must be refused");
        assert!(
            err.contains("bundle.json"),
            "must name the missing file: {err}"
        );
        assert!(
            err.contains("gen_mef_diffusion"),
            "must name the exporter: {err}"
        );
    });
}

/// A `.m` directory is a pipeline artifact, whether or not it also holds a
/// `bundle.json`; its manifest is validated at load.
#[test]
fn detect_m_dir_is_a_pipeline_artifact() {
    with_temp_dir(|dir| {
        let artifact = dir.join("gemma.m");
        std::fs::create_dir_all(&artifact).expect("create artifact dir");
        let ModelArtifact::Pipeline(found) =
            detect_model_artifact(&artifact).expect("artifact dir must detect")
        else {
            panic!(".m directory must detect as a pipeline artifact");
        };
        assert_eq!(found, artifact);
    });
}

/// A file path (the compiled MEF) boots token serving exactly as today.
#[test]
fn detect_mef_path_is_token_serving() {
    with_temp_dir(|dir| {
        let mef = dir.join("gemma.mef");
        std::fs::write(&mef, b"").expect("write mef");
        assert!(matches!(
            detect_model_artifact(&mef),
            Ok(ModelArtifact::TokenMef)
        ));
    });
}

/// A path that does not exist is refused by name, rather than reaching the
/// MEF boot and failing on an unrelated flag check.
#[test]
fn detect_missing_path_names_it() {
    for missing in ["/no/such/dir/gemma.mef", "/no/such/dir/gemma.m"] {
        let err = detect_model_artifact(std::path::Path::new(missing))
            .expect_err("a missing path must be refused");
        assert!(err.starts_with(&format!("--model {missing}: ")), "{err}");
        assert!(err.contains("No such file or directory"), "{err}");
    }
}

/// A missing path named `bundle.json` still detects as a bundle: the
/// existence check covers only the MEF fall-through, and
/// `DiffusionParams::load` names the missing manifest itself.
#[test]
fn detect_missing_manifest_is_still_a_bundle() {
    let ModelArtifact::DiffusionBundle(dir) =
        detect_model_artifact(std::path::Path::new("/no/such/dir/bundle.json"))
            .expect("a bundle.json path must detect")
    else {
        panic!("a missing bundle.json path must detect as a bundle");
    };
    assert_eq!(dir, std::path::Path::new("/no/such/dir"));
}

/// A bare `bundle.json` in the working directory resolves to `.`.
#[test]
fn detect_bare_manifest_resolves_to_cwd() {
    let ModelArtifact::DiffusionBundle(dir) =
        detect_model_artifact(std::path::Path::new("bundle.json"))
            .expect("bare bundle.json must detect")
    else {
        panic!("bare bundle.json must detect as a bundle");
    };
    assert_eq!(dir, std::path::Path::new("."));
}

/// Token-serving flags alongside a bundle are rejected by name (the
/// `--state-pool-dtype` precedent: fail loud, never silently ignore);
/// one probe per family proves the value-based detection.
#[test]
fn bundle_conflicting_flags_names_each_family() {
    let base = ["engine-cli", "--model", "/bundles/x"];
    let probe = |extra: &[&str]| {
        let mut argv = base.to_vec();
        argv.extend_from_slice(extra);
        let cli = Cli::try_parse_from(argv).expect("probe args must parse");
        bundle_conflicting_flags(&cli)
    };
    assert!(
        probe(&[]).is_empty(),
        "a clean bundle boot has no conflicts"
    );
    assert_eq!(probe(&["--model-id", "m"]), vec!["--model-id"]);
    assert_eq!(probe(&["--weights-path", "/w"]), vec!["--weights-path"]);
    assert_eq!(
        probe(&["--model-version", "org/m"]),
        vec!["--model-version"]
    );
    assert_eq!(
        probe(&["--sampler-mef-path", "/s"]),
        vec!["--sampler-mef-path"]
    );
    assert_eq!(probe(&["--no-sampler"]), vec!["--no-sampler"]);
    assert_eq!(probe(&["--spec"]), vec!["--spec"]);
    assert_eq!(
        probe(&["--vision-mef-path", "/v"]),
        vec!["--vision-mef-path"]
    );
    assert_eq!(probe(&["--overlap"]), vec!["--overlap"]);
    assert_eq!(
        probe(&["--device-graph-capture"]),
        vec!["--device-graph-capture"]
    );
    assert_eq!(
        probe(&["--enable-prefix-caching"]),
        vec!["--enable-prefix-caching"]
    );
    // Multiple offenders are all reported, not just the first.
    assert_eq!(
        probe(&["--weights-path", "/w", "--spec"]),
        vec!["--weights-path", "--spec"]
    );
}

/// Token-serving flags alongside a block-diffusion denoiser are rejected
/// by name: the denoiser replaces the sampler, writes uncommitted KV, and
/// runs its whole denoise loop inside one engine iteration.
#[test]
fn block_diffusion_conflicting_flags_names_each_family() {
    let base = ["engine-cli", "--model-mef-path", "/m.mef"];
    let probe = |extra: &[&str]| {
        let mut argv = base.to_vec();
        argv.extend_from_slice(extra);
        let cli = Cli::try_parse_from(argv).expect("probe args must parse");
        block_diffusion_conflicting_flags(&cli)
    };
    assert!(
        probe(&[]).is_empty(),
        "a clean block-diffusion boot has no conflicts"
    );
    assert_eq!(probe(&["--spec"]), vec!["--spec"]);
    assert_eq!(
        probe(&["--sampler-mef-path", "/s"]),
        vec!["--sampler-mef-path"]
    );
    assert_eq!(probe(&["--no-sampler"]), vec!["--no-sampler"]);
    assert_eq!(probe(&["--overlap"]), vec!["--overlap"]);
    let defaulted = super::with_overlap_default(Cli::try_parse_from(base).expect("parses"));
    assert!(defaulted.overlap, "overlap is on by default");
    assert!(
        block_diffusion_conflicting_flags(&defaulted).is_empty(),
        "the defaulted overlap is no conflict: the boot turns it off"
    );
    assert_eq!(
        probe(&["--device-graph-capture"]),
        vec!["--device-graph-capture"]
    );
    assert_eq!(
        probe(&["--enable-prefix-caching"]),
        vec!["--enable-prefix-caching"]
    );
    assert_eq!(
        probe(&["--vision-mef-path", "/v"]),
        vec!["--vision-mef-path"]
    );
    // Multiple offenders are all reported, not just the first.
    assert_eq!(probe(&["--spec", "--overlap"]), vec!["--spec", "--overlap"]);
}

/// Transport and device flags stay meaningful for a bundle boot and are
/// never flagged as conflicts.
#[test]
fn bundle_boot_accepts_transport_and_device_flags() {
    let cli = Cli::try_parse_from([
        "engine-cli",
        "--model",
        "/bundles/x",
        "--address",
        "127.0.0.1:1",
        "--device",
        "1",
        "--served-model-name",
        "alias",
    ])
    .expect("compatible flags must parse");
    assert_eq!(cli.device, 1);
    assert_eq!(cli.served_model_name.as_deref(), Some("alias"));
    assert!(bundle_conflicting_flags(&cli).is_empty());
}

/// `--device` carries a default of 0, so the diffusion boot asks the arg
/// matches whether the user named it: an unnamed flag must boot from the
/// bundle's own ordinals, a named one must confirm them.
#[test]
fn named_device_ordinals_ignores_defaulted_flags() {
    let named = |extra: &[&str]| {
        let mut argv: Vec<&str> = MIN_REQUIRED_ARGS.to_vec();
        argv.extend_from_slice(extra);
        let matches = Cli::command()
            .try_get_matches_from(argv.clone())
            .expect("argv parses");
        let cli = Cli::try_parse_from(argv).expect("argv parses");
        named_device_ordinals(&cli, &matches)
    };
    assert_eq!(named(&[]), Vec::<usize>::new());
    // Named explicitly, the default ordinal counts as a claim.
    assert_eq!(named(&["--device", "0"]), vec![0]);
    assert_eq!(named(&["--device", "3"]), vec![3]);
    assert_eq!(named(&["--devices", "1,2"]), vec![1, 2]);
}

/// A device a config file names claims its ordinal like one on the
/// command line.
#[test]
fn named_device_ordinals_counts_a_config_file() {
    let mut file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
    std::io::Write::write_all(&mut file, b"device: 3\n").unwrap();
    let mut argv: Vec<String> = MIN_REQUIRED_ARGS.iter().map(ToString::to_string).collect();
    argv.extend([
        "--config-file".to_string(),
        file.path().display().to_string(),
    ]);
    let argv = crate::config_file::expand_config(&Cli::command(), argv)
        .expect("expands")
        .argv;
    let matches = Cli::command()
        .try_get_matches_from(argv.clone())
        .expect("argv parses");
    let cli = Cli::try_parse_from(argv).expect("argv parses");
    assert_eq!(named_device_ordinals(&cli, &matches), vec![3]);
}

/// A diffusion bundle serves on the ordinals its MEFs were compiled for:
/// the flags may confirm that list and nothing else.
#[test]
fn diffusion_device_flags_must_match_the_bundle() {
    // Unnamed flags: the bundle's own list.
    assert_eq!(confirm_device_flags(&[1, 2], &[]), Ok(()));
    // Confirming flags pass, single- and multi-device alike.
    assert_eq!(confirm_device_flags(&[1, 2], &[1, 2]), Ok(()));
    assert_eq!(confirm_device_flags(&[1], &[1]), Ok(()));

    // A reordered mesh, a subset, and the wrong single ordinal all fail
    // with the export list named.
    let err = confirm_device_flags(&[1, 2], &[2, 1]).expect_err("order matters");
    assert!(err.contains("[2, 1]"), "{err}");
    assert!(err.contains("[1, 2]"), "{err}");
    let err = confirm_device_flags(&[1, 2], &[1]).expect_err("subset");
    assert!(err.contains("exported on [1, 2]"), "{err}");
    let err = confirm_device_flags(&[0], &[1]).expect_err("single ordinal");
    assert!(err.contains("exported on [0]"), "{err}");
    // `--device` names one ordinal, so it can never confirm a mesh bundle.
    assert!(confirm_device_flags(&[1, 2], &[1]).is_err());
}

#[test]
fn diffusion_device_apis_must_match_every_export_ordinal() {
    use engine_core::diffusion::BundleDeviceApi;
    let mut queried = Vec::new();
    confirm_device_apis(BundleDeviceApi::Hip, &[0, 3], |ordinal| {
        queried.push(ordinal);
        Some("hip".to_owned())
    })
    .expect("HIP devices");
    assert_eq!(queried, [0, 3]);
    for (exported, actual) in [
        (BundleDeviceApi::Cuda, "hip"),
        (BundleDeviceApi::Hip, "cuda"),
    ] {
        let error = confirm_device_apis(exported, &[0], |_| Some(actual.to_owned()))
            .expect_err("API mismatch");
        assert!(error.contains(actual), "{error}");
        assert!(error.contains(exported.as_str()), "{error}");
    }
    let error = confirm_device_apis(BundleDeviceApi::Hip, &[0, 3], |ordinal| {
        Some(if ordinal == 0 { "hip" } else { "cuda" }.to_owned())
    })
    .expect_err("mixed APIs");
    assert!(error.contains("device 3"), "{error}");
    assert!(confirm_device_apis(BundleDeviceApi::Hip, &[0], |_| None).is_err());
}

/// Capture and prefix caching are on unless refused, so a bare invocation
/// gets neither eager decode nor a cold prefix cache.
#[test]
fn capture_and_prefix_caching_are_on_unless_refused() {
    let cli = parse(&[]);
    assert!(!cli.no_device_graph_capture && !cli.no_enable_prefix_caching);

    let off = parse(&["--no-device-graph-capture", "--no-enable-prefix-caching"]);
    assert!(off.no_device_graph_capture && off.no_enable_prefix_caching);
}

/// Cross-replica prefix copies are off unless the flag turns them on, and
/// the flag reaches the engine config.
#[test]
fn cross_replica_prefix_copy_defaults_off_and_the_flag_reaches_the_config() {
    let config =
        |args: &[&str]| super::config_from_cli(&parse(args), Config::default(), true, true, false);
    assert!(!config(&[]).enable_dp_cross_replica_prefix_copy);
    assert!(
        config(&["--enable-dp-cross-replica-prefix-copy=true"]).enable_dp_cross_replica_prefix_copy
    );
    assert!(config(&["--enable-dp-cross-replica-prefix-copy"]).enable_dp_cross_replica_prefix_copy);
    assert!(
        !config(&["--no-enable-dp-cross-replica-prefix-copy"]).enable_dp_cross_replica_prefix_copy
    );
    assert!(
        !config(&["--enable-dp-cross-replica-prefix-copy=false"])
            .enable_dp_cross_replica_prefix_copy
    );
    assert!(
        !config(&["--enable-dp-cross-replica-prefix-copy", "false"])
            .enable_dp_cross_replica_prefix_copy
    );
    // Of the pair, the last one passed wins.
    assert!(
        config(&[
            "--no-enable-dp-cross-replica-prefix-copy",
            "--enable-dp-cross-replica-prefix-copy"
        ])
        .enable_dp_cross_replica_prefix_copy
    );
    assert!(
        !config(&[
            "--enable-dp-cross-replica-prefix-copy",
            "--no-enable-dp-cross-replica-prefix-copy"
        ])
        .enable_dp_cross_replica_prefix_copy
    );
}

/// The dKV slice of the served config, from argv. Both flags carry a
/// sentinel default that means "unset" rather than the value it spells, so
/// a bare launch must leave the tier off and the built-in bound in place.
#[test]
fn dkv_endpoint_and_timeout_reach_the_engine_config() {
    let mut config = Config::default();
    apply_dkv_settings(
        &parse(&[
            "--dkv-endpoint",
            "ipc:///tmp/dkv.sock",
            "--dkv-load-timeout-ms",
            "250",
            "--dkv-load-breaker-cooldown-ms",
            "1000",
            "--dkv-load-breaker-failure-threshold",
            "5",
            "--dkv-plan-ttl-ms",
            "45000",
            "--dkv-overlap-peer-lookups",
            "--dkv-offload-peer-loads=false",
        ]),
        &mut config,
    );
    assert_eq!(config.dkv_endpoint.as_deref(), Some("ipc:///tmp/dkv.sock"));
    assert_eq!(
        config.dkv_load_bounds,
        engine_core::DkvLoadBounds {
            timeout_ms: Some(250),
            breaker_cooldown_ms: Some(1_000),
            breaker_failure_threshold: Some(5),
        }
    );
    assert_eq!(config.dkv_plan_ttl_ms, Some(45_000));
    assert!(config.dkv_overlap_peer_lookups);
    assert!(!config.dkv_offload_peer_loads);

    let mut bare = Config::default();
    apply_dkv_settings(&parse(&[]), &mut bare);
    assert_eq!(bare.dkv_endpoint, None, "an empty endpoint leaves it off");
    assert_eq!(
        bare.dkv_load_bounds,
        engine_core::DkvLoadBounds::default(),
        "0 and unset keep engine-dkv's built-in bounds"
    );
    assert_eq!(
        bare.dkv_plan_ttl_ms, None,
        "0 keeps the connector's built-in plan TTL"
    );
    assert!(
        !bare.dkv_overlap_peer_lookups,
        "peer lookups wait for the co-located answer unless asked"
    );
    assert!(
        bare.dkv_offload_peer_loads,
        "peer-filled pages are written back unless turned off"
    );
}

/// A 0 threshold reads as "breaker off" but opens it on the first degraded
/// round, as 1 does.
#[test]
fn a_zero_breaker_threshold_is_refused() {
    assert!(try_parse(&["--dkv-load-breaker-failure-threshold", "0"]).is_err());
    assert!(try_parse(&["--dkv-load-breaker-failure-threshold", "1"]).is_ok());
}

/// Deployment values files write booleans as `1`, `yes` and `on`, and the
/// environment variable is how the striping flag is set there. It carries
/// `parse_switch`, which is what makes those spellings parse: the bare
/// `bool` parser accepts only `true` and `false`, so a `1` in a values file
/// failed the boot instead of enabling the flag. A template that renders
/// the unset switch as empty must leave it off rather than fail the boot.
///
/// Each spelling parses in a child of this binary, with the variable set
/// there. Setting it in this process instead would race every other test
/// that parses `Cli`, which would then read the flag as set — the same
/// reason the pipeline's supervisor tests re-execute themselves.
#[test]
fn dkv_boolean_env_values_parse_like_a_values_file_writes_them() {
    let var = "MACH_DKV_SEQUENCE_MAJOR_STRIPING";
    for (value, expect) in [
        ("1", true),
        ("yes", true),
        ("on", true),
        ("0", false),
        ("no", false),
        ("false", false),
        ("", false),
        ("TRUE", true),
    ] {
        let child = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "--exact",
                "tests::dkv_boolean_env_value_probe",
                "--ignored",
                "--test-threads",
                "1",
            ])
            .env("MACH_DKV_BOOLISH_PROBE", format!("{var}={expect}"))
            .env(var, value)
            .output()
            .expect("re-exec the test binary");
        // A wrong name would run no test at all and still exit 0, so
        // the count is checked rather than the status alone.
        assert!(
            String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{var}={value} did not reach the probe ({}): stdout:\n{}\nstderr:\n{}",
            child.status,
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(
            child.status.success(),
            "{var}={value} should parse as {expect}"
        );
    }
}

/// The child half of
/// [`dkv_boolean_env_values_parse_like_a_values_file_writes_them`],
/// re-executed with one `MACH_DKV_*` variable set: parses a minimal launch
/// and fails unless that variable reached its flag.
#[test]
#[ignore = "re-executed by the parent with the variable under test set"]
fn dkv_boolean_env_value_probe() {
    let Some(probe) = std::env::var("MACH_DKV_BOOLISH_PROBE").ok() else {
        return;
    };
    let (var, expected) = probe.split_once('=').expect("variable=expectation");
    let expected = expected == "true";
    let cli = parse(&[]);
    assert_eq!(var, "MACH_DKV_SEQUENCE_MAJOR_STRIPING");
    assert_eq!(
        cli.dkv_sequence_major_striping, expected,
        "{var} should read {expected}"
    );
}

/// Sequence-major striping is opt-in, by flag or by its environment
/// variable, and a bare launch keeps the rotating stripe.
#[test]
fn dkv_sequence_major_striping_is_off_unless_asked() {
    let configured = |args: &[&str]| {
        let mut config = Config::default();
        apply_dkv_settings(&parse(args), &mut config);
        config.dkv_sequence_major_striping
    };
    assert!(!configured(&[]));
    assert!(configured(&["--dkv-sequence-major-striping"]));

    let command = <Cli as clap::CommandFactory>::command();
    let arg = command
        .get_arguments()
        .find(|arg| arg.get_id() == "dkv_sequence_major_striping")
        .expect("the flag is declared");
    assert_eq!(
        arg.get_env().and_then(|env| env.to_str()),
        Some("MACH_DKV_SEQUENCE_MAJOR_STRIPING")
    );
}

/// dKV holds rungs only when asked, by flag or by its environment
/// variable, on both boots.
#[test]
fn dkv_recurrent_state_is_off_unless_asked() {
    let configured = |args: &[&str]| {
        let mut config = Config::default();
        apply_dkv_settings(&parse(args), &mut config);
        config.dkv_recurrent_state
    };
    assert!(!configured(&[]));
    assert!(configured(&["--dkv-recurrent-state"]));
    let served = |args: &[&str]| {
        dkv_settings_from_cli(&parse(args))
            .expect("an endpoint")
            .recurrent_state
    };
    assert!(!served(&["--dkv-endpoint", "ipc:///tmp/dkv.sock"]));
    assert!(served(&[
        "--dkv-endpoint",
        "ipc:///tmp/dkv.sock",
        "--dkv-recurrent-state"
    ]));

    let command = <Cli as clap::CommandFactory>::command();
    let arg = command
        .get_arguments()
        .find(|arg| arg.get_id() == "dkv_recurrent_state")
        .expect("the flag is declared");
    assert_eq!(
        arg.get_env().and_then(|env| env.to_str()),
        Some("MACH_DKV_RECURRENT_STATE")
    );
}

/// The host/disk tier from argv: a bare launch leaves the tier off, and
/// the GiB counts round to whole bytes.
#[test]
fn host_tier_flags_build_the_tier() {
    let tier = host_tier_from_cli(&parse(&[
        "--host-offload-max-gb",
        "2.5",
        "--disk-offload-dir",
        "/mnt/tier",
        "--disk-offload-max-gb",
        "16",
        "--disk-offload-direct-io",
        "--host-staging-mlock",
        "--num-h2d-onload-lanes",
        "2",
        "--num-disk-workers",
        "8",
    ]))
    .expect("a whole tier");
    assert_eq!(
        tier,
        Some(engine_core::HostTierConfig {
            host_bytes: 2 * 1024 * 1024 * 1024 + 512 * 1024 * 1024,
            disk_dir: Some("/mnt/tier".to_owned()),
            disk_max_bytes: Some(16 * 1024 * 1024 * 1024),
            disk_direct_io: true,
            staging_mlock: true,
            staging_alloc: engine_core::HostStagingAlloc::Registered,
            onload_lanes: Some(2),
            disk_workers: Some(8),
        })
    );
    let driver = host_tier_from_cli(&parse(&[
        "--host-offload-max-gb",
        "1",
        "--host-staging-alloc",
        "driver",
    ]))
    .expect("driver staging")
    .expect("a tier");
    assert_eq!(driver.staging_alloc, engine_core::HostStagingAlloc::Driver);
    assert_eq!(host_tier_from_cli(&parse(&[])), Ok(None));

    // 0 is a bad host budget (the flag's absence turns the tier off), but
    // a valid disk cap: it turns the disk level off.
    for bad in [
        "--host-offload-max-gb=0",
        "--host-offload-max-gb=-1",
        "--disk-offload-max-gb=nan",
        "--disk-offload-max-gb=-1",
    ] {
        let error = try_parse(&[bad]).expect_err("a bad budget");
        assert!(error.to_string().contains("positive"), "{bad}: {error}");
    }
    for bad in [
        "--num-h2d-onload-lanes=0",
        "--num-disk-workers=0",
        "--host-staging-alloc=pinned",
    ] {
        assert!(try_parse(&[bad]).is_err(), "{bad}");
    }
}

#[test]
fn unknown_model_returns_none() {
    assert!(model_registry::params_for_id("unknown/model-xyz").is_none());
}

// ---- served-model-name ----

#[test]
fn served_model_name_defaults_to_model_id() {
    let cli = parse(&[]);
    assert!(cli.served_model_name.is_none());
    assert_eq!(
        resolve_served_model_name(
            cli.served_model_name.as_deref(),
            cli.model_id.as_deref().unwrap()
        ),
        "test/model",
    );
}

#[test]
fn served_model_name_overrides_reported_id() {
    let cli = parse(&["--served-model-name", "google/gemma-4-31B"]);
    assert_eq!(cli.served_model_name.as_deref(), Some("google/gemma-4-31B"));
    assert_eq!(
        resolve_served_model_name(
            cli.served_model_name.as_deref(),
            cli.model_id.as_deref().unwrap()
        ),
        "google/gemma-4-31B",
    );
}

/// An entry naming one build of a checkpoint is served under the
/// checkpoint's id unless --served-model-name says otherwise.
#[test]
fn served_model_name_defaults_to_the_entries_served_id() {
    let params = model_registry::params_for_id(model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY)
        .expect("registered");
    let model_name = params.served_model_id.expect("a build entry");
    assert_eq!(
        resolve_served_model_name(None, model_name),
        "nvidia/GLM-5.3-Flash-NVFP4"
    );
    assert_eq!(
        resolve_served_model_name(Some("google/gemma-4-31B"), model_name),
        "google/gemma-4-31B",
    );
}

/// An empty --served-model-name is treated as unset, falling back to the
/// real --model-id so the reported identity is never blank.
#[test]
fn served_model_name_empty_falls_back_to_model_id() {
    let cli = parse(&["--served-model-name", ""]);
    assert_eq!(cli.served_model_name.as_deref(), Some(""));
    assert_eq!(
        resolve_served_model_name(
            cli.served_model_name.as_deref(),
            cli.model_id.as_deref().unwrap()
        ),
        "test/model",
    );
}

/// A served name that is not a registry key is reported as given, and is
/// never itself resolved as a registry key.
#[test]
fn served_model_name_may_be_non_registry_key() {
    let cli = parse(&["--served-model-name", "public/obfuscated-name"]);
    assert_eq!(
        resolve_served_model_name(
            cli.served_model_name.as_deref(),
            cli.model_id.as_deref().unwrap()
        ),
        "public/obfuscated-name",
    );
    assert!(model_registry::params_for_id(&cli.served_model_name.clone().unwrap()).is_none());
}

/// The version is opt-in and never borrowed from another name: an
/// unset flag leaves it unset, whatever `--served-model-name` says.
#[test]
fn model_version_is_unset_by_default() {
    assert!(parse(&[]).model_version.is_none());
    assert!(
        parse(&["--served-model-name", "public/name"])
            .model_version
            .is_none()
    );
    assert_eq!(
        parse(&["--model-version", "Org/Model-1209-NVFP4-private"]).model_version,
        Some(tonic::metadata::MetadataValue::from_static(
            "Org/Model-1209-NVFP4-private"
        ))
    );
}

/// A value a header cannot carry unchanged fails the parse, before the
/// engine boots.
#[test]
fn model_version_refuses_what_a_header_alters() {
    for bad in ["", " org/m", "org/m ", "org/m\n", "org/mé"] {
        assert!(
            try_parse(&["--model-version", bad]).is_err(),
            "{bad:?} must be refused"
        );
    }
}

// ---- vision flags ----

#[test]
fn vision_flags_default_off() {
    let cli = parse(&[]);
    assert_eq!(cli.vision_mef_path, "");
    assert_eq!(super::vision_cache_bytes(&cli), 768 * 1024 * 1024);
    assert!(!cli.enable_device_vision_cache);
}

#[test]
fn the_device_vision_cache_flag_reaches_the_config() {
    let config = |flags: &[&str]| {
        super::config_from_cli(&parse(flags), Config::default(), false, false, false)
    };
    assert!(!config(&[]).device_vision_cache);
    assert!(config(&["--enable-device-vision-cache"]).device_vision_cache);
}

#[test]
fn an_encoder_only_engine_reserves_no_tower_memory_unless_told_to() {
    let config = |flags: &[&str]| {
        super::config_from_cli(&parse(flags), Config::default(), false, false, false)
    };
    let preferred = config(&[]);
    assert_eq!(preferred.vision_encoder_reserve_bytes, None);
    assert_eq!(preferred.max_vision_cache_bytes, 768 * 1024 * 1024);
    let required = config(&["--encoder-pull-mode", "required"]);
    assert_eq!(required.vision_encoder_reserve_bytes, Some(0));
    assert_eq!(required.max_vision_cache_bytes, 0);
    let explicit = config(&[
        "--encoder-pull-mode",
        "required",
        "--vision-encoder-reserve-bytes",
        "1024",
        "--max-vision-cache-bytes",
        "2048",
    ]);
    assert_eq!(explicit.vision_encoder_reserve_bytes, Some(1024));
    assert_eq!(explicit.max_vision_cache_bytes, 2048);
}

#[test]
fn vision_mef_path_parses_with_alias() {
    let cli = parse(&["--vision-mef-path", "/mefs/vision.mef"]);
    assert_eq!(cli.vision_mef_path, "/mefs/vision.mef");
    let cli = parse(&["--vision", "/mefs/vision.mef"]);
    assert_eq!(cli.vision_mef_path, "/mefs/vision.mef");
}

#[test]
fn vision_encoder_reserve_defaults_to_the_family_figure() {
    assert_eq!(parse(&[]).vision_encoder_reserve_bytes, None);
    assert_eq!(
        parse(&["--vision-encoder-reserve-bytes", "0"]).vision_encoder_reserve_bytes,
        Some(0),
    );
    let cli = parse(&["--vision-encoder-reserve-bytes", "8589934592"]);
    assert_eq!(
        super::config_from_cli(&cli, Config::default(), false, false, false)
            .vision_encoder_reserve_bytes,
        Some(8 << 30),
    );
}

#[test]
fn max_image_embedding_rows_flag_defaults_to_unset() {
    assert_eq!(parse(&[]).max_image_embedding_rows, None);
    assert_eq!(
        parse(&["--max-image-embedding-rows", "20000"]).max_image_embedding_rows,
        Some(20_000),
    );
}

#[test]
fn inject_rows_derive_from_the_prefill_budget_not_max_length() {
    // Long-context shape (--max-length 262144,
    // --max-batch-input-tokens 4096): max_length is not an input, so the
    // derived capacity is the 16384-row floor (~168 MiB/device at
    // gemma4-31B geometry), not 262144 rows (2.63 GiB/device).
    assert_eq!(
        resolve_max_image_embedding_rows(None, 4096, true, None),
        Ok(16_384)
    );
    // The 2048 CLI default sits under the floor too.
    assert_eq!(
        resolve_max_image_embedding_rows(None, 2048, true, None),
        Ok(16_384)
    );
    // A long-context-appropriate prefill budget pushes the bound past the
    // floor; the derivation must follow it, or a media-dense chunk the
    // budget admits would hard-fail.
    assert_eq!(
        resolve_max_image_embedding_rows(None, 32_768, true, None),
        Ok(32_768)
    );
}

/// MiniMax-M3's largest item is 16,384 rows, a 3584-tier image (its
/// profile's `max_item_rows`, pinned in `multimodal` and by the M3
/// pipeline test in `engine-server`), so without chunked prefill its
/// inject buffer is 36,864 rows at the 4096-token budget: about 453 MB
/// per device at 6144-wide rows.
#[test]
fn minimax_m3_inject_rows_cover_two_of_its_largest_items() {
    let rows = resolve_max_image_embedding_rows(None, 4096, false, Some(16_384)).unwrap();
    assert_eq!(rows, 36_864);
    assert_eq!(rows * (6144 * 2 + 4), 453_132_288);
}

#[test]
fn inject_rows_explicit_value_is_bounded_from_below() {
    let bound = 2048;
    assert_eq!(
        resolve_max_image_embedding_rows(Some(bound), 2048, true, None),
        Ok(bound),
        "the bound itself is safe: the worst admissible chunk lands exactly there",
    );
    // Any value above the bound is a legitimate throughput choice.
    assert_eq!(
        resolve_max_image_embedding_rows(Some(262_144), 2048, true, None),
        Ok(262_144)
    );
    let err = resolve_max_image_embedding_rows(Some(bound - 1), 2048, true, None).unwrap_err();
    assert!(err.contains(&bound.to_string()), "{err}");
}

#[test]
fn inject_rows_are_capped_before_byte_arithmetic_can_overflow() {
    // The cap itself is a legal explicit value.
    assert_eq!(
        resolve_max_image_embedding_rows(Some(MAX_IMAGE_EMBEDDING_ROWS_CAP), 2048, true, None),
        Ok(MAX_IMAGE_EMBEDDING_ROWS_CAP)
    );
    // An absurd explicit value is a boot error naming the flag, not a
    // later overflow in bf16 byte sizing or the i64 shape cast.
    let err = resolve_max_image_embedding_rows(Some(usize::MAX), 2048, true, None).unwrap_err();
    assert!(err.contains("--max-image-embedding-rows"), "{err}");
    // A derived lower bound above the cap is rejected the same way.
    let err = resolve_max_image_embedding_rows(None, MAX_IMAGE_EMBEDDING_ROWS_CAP + 1, true, None)
        .unwrap_err();
    assert!(err.contains("--max-batch-input-tokens"), "{err}");
    // Even inputs whose lower bound overflows usize resolve to an error,
    // not a panic.
    let err = resolve_max_image_embedding_rows(None, usize::MAX, true, None).unwrap_err();
    assert!(err.contains("hard cap"), "{err}");
}

#[test]
fn unchunked_qwen_keeps_capacity_for_previously_accepted_media() {
    let cli = parse(&[]);
    assert!(!cli.enable_chunked_prefill);
    let tokens = cli
        .max_batch_input_tokens
        .unwrap_or(super::UNSET_MAX_BATCH_INPUT_TOKENS);
    // Qwen's per-clip ceiling is 24,576 rows. The former default admitted
    // clips and multi-image requests larger than the 16,384-row floor.
    let capacity = resolve_max_image_embedding_rows(None, tokens, false, Some(24_576)).unwrap();
    assert_eq!(capacity, tokens + 2 * 24_576);
    assert!(capacity >= 24_576);
    assert!(resolve_max_image_embedding_rows(Some(16_384), tokens, false, Some(24_576)).is_err());
    assert_eq!(
        resolve_max_image_embedding_rows(None, tokens, true, Some(24_576)),
        Ok(tokens.max(super::MAX_IMAGE_EMBEDDING_ROWS_FLOOR))
    );
}

#[test]
fn unlimited_prefill_keeps_legacy_capacity_even_with_chunking_enabled() {
    assert_eq!(
        resolve_max_image_embedding_rows(None, 0, true, Some(24_576)),
        Ok(49_152),
    );
    assert!(resolve_max_image_embedding_rows(None, 0, true, None).is_err());
    assert!(resolve_max_image_embedding_rows(None, 2048, false, None).is_err());
    assert!(resolve_max_image_embedding_rows(None, 2048, false, Some(usize::MAX)).is_err());
}

#[test]
fn runtime_guards_gate_vision_multi_device_by_tp_servable() {
    let sched = DefaultSchedulingConfig::default();
    let vision = Config {
        vision_mef_path: "/mefs/vision.mef".to_owned(),
        // Config::validate requires a nonzero row capacity with a vision
        // MEF; the CLI always derives one.
        max_image_embedding_rows: 4096,
        ..Config::default()
    };
    assert!(validate_runtime_guards(&vision, &tp_params(), &sched).is_ok());
    // Overlap + vision boots: image prefills ride the async prefill
    // chain, and a mixed step with an image takes the synchronous
    // fallback. Overlap still requires its helper MEFs
    // (validate_artifact_paths).
    let overlap = Config {
        overlap_enabled: true,
        overlap_realize_inplace_mef_path: "/mefs/realize-inplace.mef".to_owned(),
        ..vision.clone()
    };
    assert!(validate_runtime_guards(&overlap, &tp_params(), &sched).is_ok());
    // Vision + prefix caching boots too: media-bearing requests bypass
    // the prefix cache per request, text traffic keeps reuse.
    let prefix = Config {
        enable_prefix_caching: true,
        ..vision.clone()
    };
    assert!(validate_runtime_guards(&prefix, &tp_params(), &sched).is_ok());
    // Vision at TP2 is a model capability, not a device-count rule: a
    // tp_servable model passes the guards (the inject fan-out is
    // TP2-validated).
    let multi = Config {
        device_ordinals: vec![0, 1],
        ..vision
    };
    assert!(
        validate_runtime_guards(&multi, &registered_tp_params(), &sched).is_ok(),
        "vision + TP2 on a tp_servable model must pass the CLI guards",
    );
}

// ---- spec flags ----

#[test]
fn spec_flags_default_disabled() {
    let cli = parse(&[]);
    assert!(!cli.spec);
    assert_eq!(cli.num_speculative_tokens.k(), 2);
    assert_eq!(cli.num_speculative_tokens.adaptive(), None);
    assert_eq!(cli.spec_model_path, "");
    assert_eq!(cli.spec_mef_path(), "");
}

#[test]
fn spec_flag_with_k_override() {
    let cli = parse(&["--spec", "--num-speculative-tokens", "4"]);
    assert!(cli.spec);
    assert_eq!(cli.num_speculative_tokens.k(), 4);
}

#[test]
fn a_width_list_turns_adaptive_width_on() {
    let cli = parse(&["--spec", "--num-speculative-tokens", "2-4"]);
    assert_eq!(cli.num_speculative_tokens.k(), 4);
    assert_eq!(cli.num_speculative_tokens.adaptive(), Some(&[2, 3, 4][..]));
    let cli = parse(&["--adaptive-speculative-min-batch-size", "8"]);
    assert_eq!(cli.adaptive_speculative_min_batch_size, Some(8));
    let list: engine_core::verify_width::VerifyWidthList = "2-4".parse().unwrap();
    let cfg = resolve_spec(true, &list, "mtp", "", "/mefs/spec.mef", false);
    assert_eq!(
        (cfg.k, cfg.adaptive_widths.as_deref()),
        (4, Some(&[2, 3, 4][..]))
    );
}

/// The cost length defaults to 8192 and the flag reaches the config.
#[test]
fn the_cost_context_length_flag_defaults_to_8192() {
    let cli = parse(&["--no-sampler"]);
    assert_eq!(cli.adaptive_speculative_cost_context_length, None);
    let config = super::config_from_mef_flags(&cli).expect("MEF flags");
    assert_eq!(config.adaptive_cost_context_length(), 8192);
    let cli = parse(&[
        "--no-sampler",
        "--adaptive-speculative-cost-context-length",
        "4096",
    ]);
    let config = super::config_from_mef_flags(&cli).expect("MEF flags");
    assert_eq!(config.adaptive_cost_context_length(), 4096);
}

#[test]
fn a_width_list_without_spec_keeps_adaptive_width_off() {
    let list: engine_core::verify_width::VerifyWidthList = "2-4".parse().unwrap();
    let cfg = resolve_spec(false, &list, "mtp", "", "/mefs/spec.mef", false);
    assert_eq!((cfg.k, cfg.adaptive_widths), (4, None));
}

#[test]
fn resolve_spec_threads_the_paths() {
    let widths: engine_core::verify_width::VerifyWidthList = "2".parse().unwrap();
    let cfg = resolve_spec(
        true,
        &widths,
        "mtp",
        "/models/assistant",
        "/mefs/spec.mef",
        false,
    );
    assert!(cfg.enabled);
    assert_eq!(cfg.spec_model_path, "/models/assistant");
    assert_eq!(cfg.spec_mef_path, "/mefs/spec.mef");
}

#[test]
fn resolve_spec_disabled_keeps_the_paths() {
    let widths: engine_core::verify_width::VerifyWidthList = "2".parse().unwrap();
    let cfg = resolve_spec(
        false,
        &widths,
        "mtp",
        "/models/assistant",
        "/mefs/spec.mef",
        false,
    );
    assert!(!cfg.enabled);
    // Paths are preserved in the struct but the engine ignores them when
    // disabled.
    assert_eq!(cfg.spec_model_path, "/models/assistant");
    assert_eq!(cfg.spec_mef_path, "/mefs/spec.mef");
}

/// The algorithm defaults to MTP so existing recipes resolve unchanged,
/// and an explicit selection reaches the config verbatim.
#[test]
fn resolve_spec_threads_the_algorithm() {
    let cli = parse(&["--spec"]);
    assert_eq!(cli.spec_algorithm, "mtp");

    let widths = |raw: &str| -> engine_core::verify_width::VerifyWidthList { raw.parse().unwrap() };
    let cfg = resolve_spec(
        true,
        &widths("7"),
        "dflash2",
        "",
        "/mefs/dflash2.mef",
        false,
    );
    assert_eq!(cfg.algorithm, engine_core::SpecAlgorithm::Dflash2);
    let cli = parse(&["--spec", "--spec-algorithm", "dflash"]);
    let cfg = resolve_spec(
        true,
        &widths("7"),
        &cli.spec_algorithm,
        "",
        "/mefs/dflash.mef",
        false,
    );
    assert_eq!(cfg.algorithm, engine_core::SpecAlgorithm::Dflash);
    let cfg = resolve_spec(true, &widths("8"), "dspark", "", "/mefs/dspark.mef", false);
    assert_eq!(cfg.algorithm, engine_core::SpecAlgorithm::Dspark);
    let cfg = resolve_spec(true, &widths("2"), "mtp", "", "/mefs/spec.mef", false);
    assert_eq!(cfg.algorithm, engine_core::SpecAlgorithm::Mtp);
    let cli = parse(&["--spec", "--spec-algorithm", "dspine"]);
    let cfg = resolve_spec(
        true,
        &widths("15"),
        &cli.spec_algorithm,
        "/models/dspine",
        "/mefs/dspine.mef",
        false,
    );
    assert_eq!(cfg.algorithm, engine_core::SpecAlgorithm::Dspine);
}

#[test]
#[should_panic(expected = "must name a spec method the engine serves, got 'eagle'")]
fn resolve_spec_refuses_an_unknown_algorithm() {
    let widths: engine_core::verify_width::VerifyWidthList = "2".parse().unwrap();
    let _ = resolve_spec(true, &widths, "eagle", "", "/mefs/spec.mef", false);
}

#[test]
fn an_msa_model_requires_chunked_prefill() {
    let m3 = model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").expect("M3.1 params");
    assert_eq!(
        resolve_chunked_prefill_for_model(&m3, false, false, false),
        Ok(true)
    );
    assert!(resolve_chunked_prefill_for_model(&m3, false, true, false).is_err());
}

#[test]
fn windowed_model_auto_enables_chunked_prefill() {
    assert_eq!(
        resolve_chunked_prefill_for_model(&tp_params(), false, false, false),
        Ok(true)
    );
    assert!(resolve_chunked_prefill_for_model(&tp_params(), false, true, false).is_err());
}

#[test]
fn runtime_guards_reject_windowed_prefill_budget_outside_ring() {
    let config = Config {
        ring_prefill_width: 2048,
        ..Config::default()
    };
    let over = DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 4096,
        ..DefaultSchedulingConfig::default()
    };
    assert!(
        validate_runtime_guards(&config, &tp_params(), &over)
            .unwrap_err()
            .contains("overrun the windowed ring")
    );
    let zero = DefaultSchedulingConfig {
        prefill_token_budget: 0,
        ..over
    };
    assert!(validate_runtime_guards(&config, &tp_params(), &zero).is_err());
    let no_chunk = DefaultSchedulingConfig {
        enable_chunked_prefill: false,
        prefill_token_budget: 2048,
        ..over
    };
    assert!(validate_runtime_guards(&config, &tp_params(), &no_chunk).is_err());
    let ok = DefaultSchedulingConfig {
        prefill_token_budget: 2048,
        ..over
    };
    assert!(validate_runtime_guards(&config, &tp_params(), &ok).is_ok());
}

#[test]
fn runtime_guards_reject_spec_unsupported_scheduler_modes() {
    let _env = env_lock();
    let config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            spec_model_path: "/models/assistant".to_owned(),
            spec_mef_path: "/mefs/spec.mef".to_owned(),
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };

    let mut sched = DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    };
    assert!(
        validate_runtime_guards(&config, &tp_params(), &sched)
            .unwrap_err()
            .contains("in-flight batching")
    );

    // The fused graph runs every chunk as a context step.
    sched.enable_in_flight_batching = false;
    sched.enable_chunked_prefill = true;
    assert!(
        validate_runtime_guards(&config, &tp_params(), &sched).is_ok(),
        "chunked prefill must no longer be rejected with spec"
    );
}

#[test]
fn runtime_guards_reject_max_spec_missing_artifacts_and_wrong_model() {
    let sched = DefaultSchedulingConfig::default();
    let mut config = Config {
        spec: SpecDecodeConfig {
            enabled: true,
            k: 0,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    assert!(
        validate_runtime_guards(&config, &tp_params(), &sched)
            .unwrap_err()
            .contains("--num-speculative-tokens")
    );

    config.spec.k = 2;
    assert!(
        validate_runtime_guards(&config, &tp_params(), &sched)
            .unwrap_err()
            .contains("spec_model_path")
    );

    config.spec.spec_model_path = "/models/assistant".to_owned();
    assert!(
        validate_runtime_guards(&config, &tp_params(), &sched)
            .unwrap_err()
            .contains("spec_mef_path")
    );

    // Re-pointing the path requires resetting the resolved-once cache.
    config.spec_mef_caps = engine_core::config::SpecMefCapabilitiesCache::default();
    config.spec.spec_mef_path = "/mefs/spec.mef".to_owned();
    // MiniMax-M3.1's fused DSpark graph declares the drafter's KV group on
    // top of the base graph's two; params missing the append must be
    // refused before the executor wires a short slot map.
    config.spec.algorithm = engine_core::SpecAlgorithm::Dflash;
    config.spec.k = 7;
    let m31_params = model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").unwrap();
    assert!(
        validate_runtime_guards(&config, &m31_params, &sched)
            .unwrap_err()
            .contains("expects 3 KV groups")
    );
}

#[test]
fn disaggregation_is_off_unless_a_role_is_named() {
    let mut config = Config::default();
    apply_disagg_settings(&parse(&[]), &mut config);
    assert_eq!(config.disagg.role, None);
    assert_eq!(config.disagg, engine_core::disagg::DisaggConfig::default());
}

#[test]
fn import_shed_is_off_by_default_and_enabled_by_flag() {
    let mut config = Config::default();
    apply_disagg_settings(&parse(&[]), &mut config);
    assert!(!config.disagg.import_shed);
    apply_disagg_settings(&parse(&["--disagg-import-shed"]), &mut config);
    assert!(config.disagg.import_shed);
}

#[test]
fn reserve_fast_refusal_is_on_by_default_and_off_by_flag() {
    assert!(parse(&[]).disagg_reserve_fast_refusal);
    assert!(parse(&["--disagg-reserve-fast-refusal"]).disagg_reserve_fast_refusal);
    assert!(!parse(&["--disagg-reserve-fast-refusal=false"]).disagg_reserve_fast_refusal);
}

#[test]
fn import_reuse_is_off_by_default_and_enabled_by_flag() {
    let mut config = Config::default();
    apply_disagg_settings(&parse(&[]), &mut config);
    assert!(!config.disagg.import_reuse);
    apply_disagg_settings(&parse(&["--disagg-import-reuse"]), &mut config);
    assert!(config.disagg.import_reuse);
}

#[test]
fn a_role_flag_selects_the_role_and_its_knobs() {
    use engine_core::disagg::DisaggRole;
    let cli = parse(&[
        "--disagg-role",
        "import",
        "--disagg-lease-ms",
        "9000",
        "--disagg-admission-wait-ms",
        "1500",
    ]);
    let mut config = Config::default();
    apply_disagg_settings(&cli, &mut config);
    assert_eq!(config.disagg.role, Some(DisaggRole::Import));
    assert_eq!(
        config.disagg.default_lease,
        std::time::Duration::from_secs(9)
    );
    assert_eq!(
        config.disagg.admission_wait,
        std::time::Duration::from_millis(1500)
    );
    assert!(try_parse(&["--disagg-role", "prefill"]).is_err());
}

/// An export engine never decodes, so it captures no decode graph unless
/// asked to by name.
#[test]
fn an_export_engine_drops_default_graph_capture() {
    let mut config = Config {
        enable_graph_capture: true,
        ..Config::default()
    };
    apply_disagg_settings(&parse(&["--disagg-role", "export"]), &mut config);
    assert!(!config.enable_graph_capture);

    let mut config = Config {
        enable_graph_capture: true,
        ..Config::default()
    };
    apply_disagg_settings(
        &parse(&["--disagg-role", "export", "--device-graph-capture"]),
        &mut config,
    );
    assert!(config.enable_graph_capture, "an explicit flag wins");
}

#[test]
#[cfg(not(feature = "dkv"))]
fn a_role_without_the_nixl_transport_is_refused_at_startup() {
    let mut config = Config::default();
    config.disagg.role = Some(engine_core::disagg::DisaggRole::Import);
    let err = validate_runtime_guards(
        &config,
        &ModelParams::default(),
        &DefaultSchedulingConfig::default(),
    )
    .unwrap_err();
    assert!(err.contains("without the `dkv` feature"), "{err}");
}

#[test]
#[cfg(feature = "dkv")]
fn a_role_without_prefix_caching_is_refused_at_startup() {
    let mut config = Config {
        enable_prefix_caching: false,
        ..Config::default()
    };
    config.disagg.role = Some(engine_core::disagg::DisaggRole::Export);
    let err = validate_runtime_guards(
        &config,
        &ModelParams::default(),
        &DefaultSchedulingConfig::default(),
    )
    .unwrap_err();
    assert!(err.contains("--disagg-role needs prefix caching"), "{err}");
}

/// A P/D role reads the KV arena GPU to GPU one CUDA allocation at a time,
/// so it boots over the VMM arena, with or without dKV on the same engine.
#[test]
#[cfg(feature = "dkv")]
fn a_role_over_the_vmm_arena_boots() {
    let sched = DefaultSchedulingConfig::default();
    let ucx_off = |key: &str| (key == "UCX_CUDA_COPY_REG_WHOLE_ALLOC").then(|| "off".to_owned());
    let mut config = Config {
        enable_prefix_caching: true,
        ..Config::default()
    };
    config.disagg.role = Some(engine_core::disagg::DisaggRole::Import);
    assert!(validate_runtime_guards_with_env(&config, &tp_params(), &sched, &|_| None).is_ok());
    config.dkv_endpoint = Some("dkv:1234".to_owned());
    assert!(validate_runtime_guards_with_env(&config, &tp_params(), &sched, &ucx_off).is_ok());
}

/// `--synthetic-acceptance-length` reaches the config, and a boot that
/// sets it without `--spec` is refused at startup.
#[test]
fn synthetic_acceptance_without_spec_is_refused_at_startup() {
    let flags = ["--no-sampler", "--synthetic-acceptance-length", "3.51"];
    let config = super::config_from_mef_flags(&parse(&flags)).expect("MEF flags");
    assert_eq!(config.synthetic_acceptance_length, Some(3.51));
    let error = validate_runtime_guards_with_env(
        &config,
        &tp_params(),
        &DefaultSchedulingConfig::default(),
        &|_| None,
    )
    .expect_err("no spec, no drafts to accept");
    assert!(
        error.contains("--synthetic-acceptance-length needs --spec"),
        "{error}"
    );
    assert_eq!(
        super::config_from_mef_flags(&parse(&flags[..1]))
            .expect("MEF flags")
            .synthetic_acceptance_length,
        None
    );
}

/// The host tier's rules at startup: it keys on the prefix hash chain, and
/// it shares a cache with no other tier.
#[test]
fn a_host_tier_needs_prefix_caching_and_excludes_a_dkv_endpoint() {
    let sched = DefaultSchedulingConfig::default();
    let on = Config {
        enable_prefix_caching: true,
        host_tier: host_tier_from_cli(&parse(&[
            "--host-offload-max-gb",
            "1",
            "--disk-offload-dir",
            "/mnt/tier",
            "--disk-offload-direct-io",
            "--num-disk-workers",
            "8",
        ]))
        .expect("a whole tier"),
        ..Config::default()
    };
    assert!(validate_runtime_guards_with_env(&on, &tp_params(), &sched, &|_| None).is_ok());

    let mut no_prefix = on.clone();
    no_prefix.enable_prefix_caching = false;
    let error = validate_runtime_guards(&no_prefix, &ModelParams::default(), &sched).unwrap_err();
    assert!(
        error.contains("--host-offload-max-gb needs prefix caching"),
        "{error}"
    );

    let mut both_tiers = on.clone();
    both_tiers.dkv_endpoint = Some("ipc:///dkv".to_owned());
    let error = validate_runtime_guards(&both_tiers, &tp_params(), &sched).unwrap_err();
    assert!(
        error.contains("mutually exclusive") || error.contains("without the `dkv` feature"),
        "{error}"
    );
}

/// Every tier flag tunes a tier `--host-offload-max-gb` asks for, so one
/// without it is refused by name rather than ignored.
#[test]
fn a_tier_flag_without_a_host_budget_is_refused() {
    for flags in [
        &["--disk-offload-dir", "/mnt/tier"][..],
        &["--disk-offload-max-gb", "16"],
        &["--disk-offload-direct-io"],
        &["--host-staging-mlock"],
        &["--host-staging-alloc", "registered"],
        &["--host-staging-alloc", "driver"],
        &["--num-h2d-onload-lanes", "2"],
        &["--num-disk-workers", "8"],
    ] {
        let error = host_tier_from_cli(&parse(flags)).unwrap_err();
        assert!(
            error.starts_with(flags[0]) && error.contains("set --host-offload-max-gb"),
            "{flags:?}: {error}"
        );
    }
}

/// Driver staging excludes mlock, a disk level turned off takes no disk
/// tuning, and direct I/O, which only the in-process disk level does,
/// excludes dKV.
#[test]
fn contradicting_tier_flags_are_refused() {
    for (flags, refusal) in [
        (
            &["--host-staging-alloc", "driver", "--host-staging-mlock"][..],
            "--host-staging-mlock applies to",
        ),
        (
            &["--disk-offload-max-gb", "0", "--num-disk-workers", "8"],
            "--num-disk-workers",
        ),
        (
            &["--disk-offload-max-gb", "0", "--disk-offload-direct-io"],
            "--disk-offload-direct-io needs a disk level",
        ),
    ] {
        let argv: Vec<&str> = ["--host-offload-max-gb", "1"]
            .into_iter()
            .chain(flags.iter().copied())
            .collect();
        let error = host_tier_from_cli(&parse(&argv)).unwrap_err();
        assert!(error.contains(refusal), "{flags:?}: {error}");
    }
    for host_tier in [&["--host-offload-max-gb", "1"][..], &[]] {
        let argv: Vec<&str> = ["--disk-offload-direct-io", "--dkv-endpoint", "ipc:///dkv"]
            .into_iter()
            .chain(host_tier.iter().copied())
            .collect();
        let error = host_tier_from_cli(&parse(&argv)).unwrap_err();
        assert!(
            error.contains("--disk-offload-direct-io and --dkv-endpoint"),
            "{host_tier:?}: {error}"
        );
    }
    let host_only = host_tier_from_cli(&parse(&[
        "--host-offload-max-gb",
        "1",
        "--disk-offload-max-gb",
        "0",
        "--num-h2d-onload-lanes",
        "2",
    ]))
    .expect("lanes alone tune a host-only tier")
    .expect("a tier");
    assert_eq!(host_only.disk_max_bytes, Some(0), "0 turns the disk off");
}
