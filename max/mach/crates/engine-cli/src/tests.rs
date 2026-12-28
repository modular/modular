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

use super::{
    Cli, HealthHandle, MAX_IMAGE_EMBEDDING_ROWS_CAP, ModelArtifact, begin_drain,
    block_diffusion_conflicting_flags, bundle_conflicting_flags, confirm_device_apis,
    confirm_device_flags, detect_model_artifact, dkv_settings_from_cli, host_tier_from_cli,
    named_device_ordinals, resolve_max_image_embedding_rows, resolve_served_model_name,
};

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

/// A diffusion bundle boot refuses `flag` by name at startup.
async fn assert_refused_off_the_artifact_boot(flag: &str) {
    let bundle = std::env::temp_dir().join(format!(
        "engine-cli-artifact-only{flag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&bundle).expect("bundle dir");
    std::fs::write(bundle.join("bundle.json"), "{}").expect("bundle manifest");
    let model = bundle.display().to_string();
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
    let _ = std::fs::remove_dir_all(&bundle);
}

/// MXSERV-1159: a boot whose --model does not exist is refused by name.
#[tokio::test]
async fn a_missing_model_is_refused_by_name() {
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

/// `--model` alone parses: the artifact kind is detected at boot, not by a mode
/// flag, so `--model-id` / `--weights-path` cannot be clap-required (a bundle
/// carries both in its manifest).
#[test]
fn cli_model_alone_parses() {
    let cli = Cli::try_parse_from(["engine-cli", "--model", "/bundles/x"])
        .expect("--model alone must parse; kind detection happens at boot");
    assert_eq!(cli.model_mef_path, "/bundles/x");
    assert!(cli.model_id.is_none());
    assert!(cli.weights_path.is_none());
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

/// A directory without `bundle.json` fails loud naming what is missing.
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

/// A path that does not exist is refused by name.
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

/// Token-serving flags alongside a bundle are rejected by name, never
/// silently ignored; one probe per family proves the value-based detection.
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
        probe(&["--spec-model-path", "/d"]),
        vec!["--spec-model-path"]
    );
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
        probe(&["--weights-path", "/w", "--spec-model-path", "/d"]),
        vec!["--weights-path", "--spec-model-path"]
    );
}

/// Token-serving flags alongside a block-diffusion denoiser are rejected
/// by name: the denoiser replaces the sampler, writes uncommitted KV, and
/// runs its whole denoise loop inside one engine iteration.
#[test]
fn block_diffusion_conflicting_flags_names_each_family() {
    let base = ["engine-cli", "--model", "/m.m"];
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
    assert_eq!(
        probe(&["--spec-model-path", "/d"]),
        vec!["--spec-model-path"]
    );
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
        probe(&["--spec-model-path", "/d", "--device-graph-capture"]),
        vec!["--spec-model-path", "--device-graph-capture"]
    );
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

/// A 0 threshold reads as "breaker off" but opens it on the first degraded
/// round, as 1 does.
#[test]
fn a_zero_breaker_threshold_is_refused() {
    assert!(try_parse(&["--dkv-load-breaker-failure-threshold", "0"]).is_err());
    assert!(try_parse(&["--dkv-load-breaker-failure-threshold", "1"]).is_ok());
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
            disk_encryption: false,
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
fn unlimited_prefill_keeps_legacy_capacity_even_with_chunking_enabled() {
    assert_eq!(
        resolve_max_image_embedding_rows(None, 0, true, Some(24_576)),
        Ok(49_152),
    );
    assert!(resolve_max_image_embedding_rows(None, 0, true, None).is_err());
    assert!(resolve_max_image_embedding_rows(None, 2048, false, None).is_err());
    assert!(resolve_max_image_embedding_rows(None, 2048, false, Some(usize::MAX)).is_err());
}

// ---- spec flags ----

#[test]
fn reserve_fast_refusal_is_on_by_default_and_off_by_flag() {
    assert!(parse(&[]).disagg_reserve_fast_refusal);
    assert!(parse(&["--disagg-reserve-fast-refusal"]).disagg_reserve_fast_refusal);
    assert!(!parse(&["--disagg-reserve-fast-refusal=false"]).disagg_reserve_fast_refusal);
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

/// A decoder reads its stages' shares only when asked, by flag or by its
/// environment variable.
#[test]
fn dkv_stage_shares_is_off_unless_asked() {
    let served = |args: &[&str]| {
        dkv_settings_from_cli(&parse(args))
            .expect("an endpoint")
            .stage_shares
    };
    assert!(!served(&["--dkv-endpoint", "tcp://dkv:5555"]));
    assert!(served(&[
        "--dkv-endpoint",
        "tcp://dkv:5555",
        "--dkv-stage-shares"
    ]));

    let command = Cli::command();
    let arg = command
        .get_arguments()
        .find(|arg| arg.get_id() == "dkv_stage_shares")
        .expect("the flag");
    assert_eq!(
        arg.get_env().and_then(|env| env.to_str()),
        Some("MACH_DKV_STAGE_SHARES")
    );
}
