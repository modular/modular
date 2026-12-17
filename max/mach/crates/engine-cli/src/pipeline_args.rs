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
//! Launching the pipeline supervisor from the regular `engine-cli` command
//! line.
//!
//! The mammoth operator can only start `engine-cli` with its own flag set: it
//! prepends `--model-id`, `--address`, `--shutdown-timeout` and sizing flags,
//! and refuses to render without model, weights and sampler arguments. Two
//! things select the pipeline supervisor, and this module translates the
//! regular flags into the `pipeline` subcommand's:
//!
//! - `--pipeline-manifest`, for stages a `gen_mef_pp` bundle lists.
//! - `--model` naming a pipeline artifact whose decoder is cut into stages
//!   (`max export --pipeline-parallel-partition`), which the operator's
//!   artifact build writes. The regular boot serves only a whole decoder.

use std::path::Path;

use engine_core::pipeline_artifact::PipelineArtifact;

/// Regular flags that carry a value and have a pipeline counterpart.
const MAPPED_VALUE_FLAGS: &[(&str, &str)] = &[
    ("--pipeline-manifest", "--manifest"),
    // Read by the pipeline server, so its keys are that server's flag names.
    ("--config-file", "--config-file"),
    ("--devices", "--devices"),
    ("--pp-nodes", "--pp-nodes"),
    ("--pp-node-rank", "--pp-node-rank"),
    ("--pp-rendezvous", "--pp-rendezvous"),
    ("--pp-advertise-address", "--pp-advertise-address"),
    ("--address", "--address"),
    ("--window", "--window"),
    ("--admission-queue", "--admission-queue"),
    ("--pp-active-seats", "--pp-active-seats"),
    ("--pp-max-load-delay-ms", "--pp-max-load-delay-ms"),
    (
        "--pp-request-overhead-tokens",
        "--pp-request-overhead-tokens",
    ),
    ("--pp-nominal-drain-tps", "--pp-nominal-drain-tps"),
    ("--dkv-endpoint", "--dkv-endpoint"),
    ("--dkv-decoder-share", "--dkv-decoder-share"),
    ("--dkv-load-timeout-ms", "--dkv-load-timeout-ms"),
    (
        "--dkv-load-breaker-cooldown-ms",
        "--dkv-load-breaker-cooldown-ms",
    ),
    (
        "--dkv-load-breaker-failure-threshold",
        "--dkv-load-breaker-failure-threshold",
    ),
    // Accepted only to be refused: the pipeline drives its own tier through
    // the stages, so the refusal at validation names the conflict instead of
    // translation calling the flag unknown.
    ("--host-offload-max-gb", "--host-offload-max-gb"),
    ("--disk-offload-dir", "--disk-offload-dir"),
    ("--disk-offload-max-gb", "--disk-offload-max-gb"),
    ("--num-h2d-onload-lanes", "--num-h2d-onload-lanes"),
    ("--num-disk-workers", "--num-disk-workers"),
    ("--host-staging-alloc", "--host-staging-alloc"),
    ("--device-memory-utilization", "--device-memory-utilization"),
    // Accepted only to be refused at validation: artifact serving only.
    ("--fallback-eager-peak-bytes", "--fallback-eager-peak-bytes"),
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    ("--device-resident-bytes", "--device-resident-bytes"),
    (
        "--kv-jenga-max-padding-fraction",
        "--kv-jenga-max-padding-fraction",
    ),
    ("--microbatch-rows", "--microbatch-rows"),
    ("--token-budget", "--token-budget"),
    ("--served-model-name", "--served-model-name"),
    ("--model-version", "--model-version"),
    ("--startup-timeout-secs", "--startup-timeout-secs"),
    ("--work-timeout-secs", "--work-timeout-secs"),
    ("--shutdown-timeout", "--shutdown-timeout-secs"),
    ("--stage-weights", "--stage-weights"),
    ("--vision-mef-path", "--vision-mef-path"),
    ("--vision", "--vision-mef-path"),
    ("--encoder-pull-timeout-ms", "--encoder-pull-timeout-ms"),
    ("--encoder-pull-concurrency", "--encoder-pull-concurrency"),
    ("--encoder-pull-stripes", "--encoder-pull-stripes"),
    (
        "--encoder-pull-rdma-landing-bytes",
        "--encoder-pull-rdma-landing-bytes",
    ),
    (
        "--encoder-pull-gpu-landing-bytes",
        "--encoder-pull-gpu-landing-bytes",
    ),
    ("--encoder-pull-mode", "--encoder-pull-mode"),
    (
        "--vision-encoder-reserve-bytes",
        "--vision-encoder-reserve-bytes",
    ),
    ("--metrics-address", "--metrics-address"),
];

/// Flags whose value is optional and given only inline (`--flag` or
/// `--flag=value`), passed through as written.
const MAPPED_OPTIONAL_VALUE_FLAGS: &[&str] = &["--encoder-handles"];

const MAPPED_BOOL_FLAGS: &[&str] = &[
    "--print-config",
    "--disagg-export",
    "--prefill-only",
    "--enable-prefix-caching",
    "--dkv-retry-shed-presence",
    // Accepted only to be refused, like the host tier's value flags above.
    "--disk-offload-direct-io",
    "--host-staging-mlock",
];

/// Regular flags with a value that the pipeline has no use for: the artifacts
/// come from the manifest or the pipeline artifact, and sizing is compiled
/// into them. A staged artifact's launch maps the model, weights and model id
/// first ([`ARTIFACT_VALUE_FLAGS`]), so only a manifest launch drops those.
const IGNORED_VALUE_FLAGS: &[&str] = &[
    "--model-id",
    "--max-length",
    "--max-seq-len",
    "--max-batch-size",
    "--max-batch-input-tokens",
    "--prefill-token-budget",
    "--model-mef-path",
    "--model",
    "--weights-path",
    "--weights",
    "--sampler-mef-path",
    "--sampler",
];

const IGNORED_BOOL_FLAGS: &[&str] = &[
    "--enable-chunked-prefill",
    "--no-enable-prefix-caching",
    "--no-sampler",
];

/// Regular flags with a value that a staged artifact's launch maps, with both
/// spellings of the model and weights flags.
const ARTIFACT_VALUE_FLAGS: &[(&str, &str)] = &[
    ("--model-mef-path", "--model"),
    ("--model", "--model"),
    ("--weights-path", "--weights-path"),
    ("--weights", "--weights-path"),
    ("--spec-model-path", "--spec-model-path"),
];

/// Regular boolean flags a staged artifact's launch passes through. Each
/// stage captures its decode by default, as the regular boot does.
const ARTIFACT_BOOL_FLAGS: &[&str] = &["--no-device-graph-capture"];

/// Regular boolean flags a staged artifact's launch drops: the default they
/// ask for is already the pipeline's.
const ARTIFACT_IGNORED_BOOL_FLAGS: &[&str] = &["--device-graph-capture"];

const MANIFEST_FLAG: &str = "--pipeline-manifest";

/// The flags that name the served model, in either spelling.
const MODEL_FLAGS: &[&str] = &["--model-mef-path", "--model"];

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PipelineLaunch {
    /// Arguments for the `pipeline` subcommand's parser, without a program name.
    pub args: Vec<String>,
    /// Flags accepted for operator compatibility and dropped, once each.
    pub ignored: Vec<&'static str>,
}

/// What selected the pipeline supervisor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Launch {
    /// `--pipeline-manifest`: the stages a bundle's manifest lists.
    Manifest,
    /// `--model` naming a pipeline artifact cut into stages.
    StagedArtifact,
}

/// Translates regular `engine-cli` arguments (without the program name) when
/// they select the pipeline supervisor.
///
/// Returns `Ok(None)` when neither `--pipeline-manifest` nor a staged pipeline
/// artifact in `--model` selects it, leaving the regular engine to parse
/// them. Otherwise every argument must be mapped or ignored here: an unknown
/// one is an error, so a typo is not swallowed.
pub(super) fn translate(args: &[String]) -> Result<Option<PipelineLaunch>, String> {
    translate_with(args, PipelineArtifact::declares_stages)
}

/// [`translate`], reading whether a `--model` path is a staged pipeline
/// artifact through `declares_stages`.
fn translate_with(
    args: &[String],
    declares_stages: impl Fn(&Path) -> bool,
) -> Result<Option<PipelineLaunch>, String> {
    let launch = if args.iter().any(|a| flag_name(a) == MANIFEST_FLAG) {
        Launch::Manifest
    } else if model_path(args).is_some_and(|path| declares_stages(Path::new(path))) {
        Launch::StagedArtifact
    } else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(args.len());
    let mut ignored = Vec::new();
    // The regular engine serves under `--model-id` when no served name is
    // given; the pipeline requires the served name.
    let mut model_id = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let (name, inline) = split_flag(arg);
        if launch == Launch::StagedArtifact {
            if let Some(&(_, target)) = ARTIFACT_VALUE_FLAGS.iter().find(|(from, _)| *from == name)
            {
                let value = take_value(name, inline, &mut rest)?;
                // The regular engine reads an empty spec model path as none.
                if !value.is_empty() {
                    out.push(format!("{target}={value}"));
                }
                continue;
            }
            if name == "--model-id" {
                model_id = Some(take_value(name, inline, &mut rest)?);
                continue;
            }
            if let Some(&flag) = ARTIFACT_BOOL_FLAGS.iter().find(|f| **f == name) {
                reject_value(name, inline)?;
                out.push(flag.to_string());
                continue;
            }
            if let Some(&flag) = ARTIFACT_IGNORED_BOOL_FLAGS.iter().find(|f| **f == name) {
                reject_value(name, inline)?;
                note_ignored(&mut ignored, flag);
                continue;
            }
        }
        if let Some(&(_, target)) = MAPPED_VALUE_FLAGS.iter().find(|(from, _)| *from == name) {
            let value = take_value(name, inline, &mut rest)?;
            // The regular engine reads an empty vision MEF path as no encoder.
            if !(target == "--vision-mef-path" && value.is_empty()) {
                out.push(format!("{target}={value}"));
            }
        } else if MAPPED_OPTIONAL_VALUE_FLAGS.contains(&name) {
            out.push(arg.clone());
        } else if let Some(&flag) = MAPPED_BOOL_FLAGS.iter().find(|f| **f == name) {
            reject_value(name, inline)?;
            out.push(flag.to_string());
        } else if let Some(&flag) = IGNORED_VALUE_FLAGS.iter().find(|f| **f == name) {
            take_value(name, inline, &mut rest)?;
            note_ignored(&mut ignored, flag);
        } else if let Some(&flag) = IGNORED_BOOL_FLAGS.iter().find(|f| **f == name) {
            reject_value(name, inline)?;
            note_ignored(&mut ignored, flag);
        } else if name == "--help" || name == "-h" {
            out.push(name.to_string());
        } else {
            let selected_by = match launch {
                Launch::Manifest => MANIFEST_FLAG,
                Launch::StagedArtifact => "--model naming a staged pipeline artifact",
            };
            return Err(format!(
                "engine-cli: unknown argument `{arg}` with {selected_by}: the pipeline \
                 server accepts only the flags documented in docs/pipeline-parallelism.md"
            ));
        }
    }
    if let Some(model_id) = model_id
        && !out.iter().any(|a| flag_name(a) == "--served-model-name")
    {
        out.push(format!("--served-model-name={model_id}"));
    }
    Ok(Some(PipelineLaunch { args: out, ignored }))
}

/// The last value of `--model` or `--model-mef-path`, as clap reads a flag
/// given twice.
fn model_path(args: &[String]) -> Option<&str> {
    let mut found = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let (name, inline) = split_flag(arg);
        if MODEL_FLAGS.contains(&name) {
            found = inline.or_else(|| rest.next().map(String::as_str));
        }
    }
    found
}

fn flag_name(arg: &str) -> &str {
    split_flag(arg).0
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((name, value)) if name.starts_with("--") => (name, Some(value)),
        _ => (arg, None),
    }
}

fn take_value<'a>(
    name: &str,
    inline: Option<&'a str>,
    rest: &mut impl Iterator<Item = &'a String>,
) -> Result<&'a str, String> {
    match inline {
        Some(value) => Ok(value),
        None => match rest.next() {
            Some(value) if !value.starts_with("--") => Ok(value),
            _ => Err(format!("engine-cli: {name} requires a value")),
        },
    }
}

fn reject_value(name: &str, inline: Option<&str>) -> Result<(), String> {
    match inline {
        Some(_) => Err(format!("engine-cli: {name} does not take a value")),
        None => Ok(()),
    }
}

fn note_ignored(ignored: &mut Vec<&'static str>, flag: &'static str) {
    if !ignored.contains(&flag) {
        ignored.push(flag);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_string()).collect()
    }

    fn launch(args: &[&str]) -> PipelineLaunch {
        translate(&argv(args)).unwrap().expect("pipeline selected")
    }

    #[test]
    fn regular_engine_arguments_are_left_alone() {
        let args = argv(&["--model-id", "m", "--model-mef-path", "/m.mef"]);
        assert_eq!(translate(&args), Ok(None));
        assert_eq!(translate(&[]), Ok(None));
        // The decode-side flag is a different flag, not an abbreviation.
        let args = argv(&["--disagg-pipeline-manifest", "/p.json"]);
        assert_eq!(translate(&args), Ok(None));
    }

    #[test]
    fn mapped_flags_accept_both_spellings() {
        let spaced = launch(&[
            "--pipeline-manifest",
            "/pp/pipeline.json",
            "--devices",
            "0,1",
            "--address",
            "0.0.0.0:50051",
            "--window",
            "2",
            "--admission-queue",
            "16",
            "--pp-active-seats",
            "32",
            "--pp-max-load-delay-ms",
            "20000",
            "--pp-request-overhead-tokens",
            "1500",
            "--pp-nominal-drain-tps",
            "300000",
            "--device-memory-utilization",
            "0.85",
            "--dkv-endpoint",
            "ipc:///tmp/dkv.sock",
            "--microbatch-rows",
            "8",
            "--served-model-name",
            "nvidia/Gemma-4-31B-IT-NVFP4",
            "--model-version",
            "nvidia/Gemma-4-31B-IT-NVFP4-build",
            "--startup-timeout-secs",
            "900",
            "--work-timeout-secs",
            "30",
            "--shutdown-timeout",
            "160",
            "--disagg-export",
        ]);
        let joined = launch(&[
            "--pipeline-manifest=/pp/pipeline.json",
            "--devices=0,1",
            "--address=0.0.0.0:50051",
            "--window=2",
            "--admission-queue=16",
            "--pp-active-seats=32",
            "--pp-max-load-delay-ms=20000",
            "--pp-request-overhead-tokens=1500",
            "--pp-nominal-drain-tps=300000",
            "--device-memory-utilization=0.85",
            "--dkv-endpoint=ipc:///tmp/dkv.sock",
            "--microbatch-rows=8",
            "--served-model-name=nvidia/Gemma-4-31B-IT-NVFP4",
            "--model-version=nvidia/Gemma-4-31B-IT-NVFP4-build",
            "--startup-timeout-secs=900",
            "--work-timeout-secs=30",
            "--shutdown-timeout=160",
            "--disagg-export",
        ]);
        assert_eq!(spaced, joined);
        assert_eq!(
            spaced.args,
            argv(&[
                "--manifest=/pp/pipeline.json",
                "--devices=0,1",
                "--address=0.0.0.0:50051",
                "--window=2",
                "--admission-queue=16",
                "--pp-active-seats=32",
                "--pp-max-load-delay-ms=20000",
                "--pp-request-overhead-tokens=1500",
                "--pp-nominal-drain-tps=300000",
                "--device-memory-utilization=0.85",
                "--dkv-endpoint=ipc:///tmp/dkv.sock",
                "--microbatch-rows=8",
                "--served-model-name=nvidia/Gemma-4-31B-IT-NVFP4",
                "--model-version=nvidia/Gemma-4-31B-IT-NVFP4-build",
                "--startup-timeout-secs=900",
                "--work-timeout-secs=30",
                "--shutdown-timeout-secs=160",
                "--disagg-export",
            ])
        );
        assert!(spaced.ignored.is_empty());
    }

    #[test]
    fn multi_node_flags_pass_through() {
        let launch = launch(&[
            "--pipeline-manifest=/pp16/pipeline.json",
            "--devices=0,1,2,3,4,5,6,7",
            "--pp-nodes",
            "2",
            "--pp-node-rank=1",
            "--pp-rendezvous",
            "m31-pp16-0.m31-pp16:29500",
            "--pp-advertise-address=10.1.2.3",
            "--prefill-only",
        ]);
        assert_eq!(
            launch.args,
            argv(&[
                "--manifest=/pp16/pipeline.json",
                "--devices=0,1,2,3,4,5,6,7",
                "--pp-nodes=2",
                "--pp-node-rank=1",
                "--pp-rendezvous=m31-pp16-0.m31-pp16:29500",
                "--pp-advertise-address=10.1.2.3",
                "--prefill-only",
            ])
        );
        assert!(launch.ignored.is_empty());
    }

    #[test]
    fn the_config_file_reaches_the_pipeline_server() {
        for args in [
            &["--pipeline-manifest=/p.json", "--config-file", "/pp.yaml"][..],
            &["--config-file=/pp.yaml", "--pipeline-manifest", "/p.json"],
        ] {
            let launch = launch(args);
            assert!(
                launch.args.contains(&"--config-file=/pp.yaml".to_string()),
                "{args:?}"
            );
        }
    }

    #[test]
    fn print_config_reaches_the_pipeline_server() {
        let launch = launch(&["--pipeline-manifest=/p.json", "--print-config"]);
        assert!(launch.args.contains(&"--print-config".to_string()));
        let matches = <crate::pipeline_main::Args as clap::CommandFactory>::command()
            .try_get_matches_from(
                std::iter::once("engine-cli pipeline".to_string()).chain(launch.args),
            )
            .unwrap();
        assert!(matches.get_flag("print_config"));
    }

    #[test]
    fn prefill_leg_flags_pass_through() {
        let launch = launch(&[
            "--pipeline-manifest=/pp/pipeline.json",
            "--prefill-only",
            "--enable-prefix-caching",
        ]);
        assert_eq!(
            launch.args,
            argv(&[
                "--manifest=/pp/pipeline.json",
                "--prefill-only",
                "--enable-prefix-caching"
            ])
        );
        assert!(
            translate(&argv(&[
                "--pipeline-manifest=/p",
                "--enable-prefix-caching=true"
            ]))
            .is_err()
        );
    }

    #[test]
    fn operator_flags_are_ignored_without_leaking_their_values() {
        // The operator prepends its flags; the values file appends the rest.
        let launch = launch(&[
            "--model-id",
            "nvidia/Gemma-4-31B-IT-NVFP4",
            "--address",
            "0.0.0.0:50051",
            "--shutdown-timeout",
            "160",
            "--max-length",
            "8192",
            "--max-batch-size",
            "4",
            "--max-batch-input-tokens",
            "2048",
            "--enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--pipeline-manifest=/pp/pipeline.json",
            "--model-mef-path=/unused.mef",
            "--weights",
            "/unused.safetensors",
            "--no-sampler",
            "--metrics-address=",
            "--devices=0,1",
        ]);
        assert_eq!(
            launch.args,
            argv(&[
                "--address=0.0.0.0:50051",
                "--shutdown-timeout-secs=160",
                "--manifest=/pp/pipeline.json",
                "--metrics-address=",
                "--devices=0,1",
            ])
        );
        assert_eq!(
            launch.ignored,
            [
                "--model-id",
                "--max-length",
                "--max-batch-size",
                "--max-batch-input-tokens",
                "--enable-chunked-prefill",
                "--no-enable-prefix-caching",
                "--model-mef-path",
                "--weights",
                "--no-sampler",
            ]
        );
    }

    #[test]
    fn every_ignored_flag_is_accepted_in_both_spellings() {
        for flag in IGNORED_VALUE_FLAGS {
            let spaced = launch(&["--pipeline-manifest=/p.json", flag, "x"]);
            let joined = launch(&[&format!("{flag}=x"), "--pipeline-manifest", "/p.json"]);
            assert_eq!(spaced.args, ["--manifest=/p.json"], "{flag}");
            assert_eq!(joined.args, ["--manifest=/p.json"], "{flag}");
            assert_eq!(spaced.ignored, [*flag]);
            assert_eq!(joined.ignored, [*flag]);
        }
        for flag in IGNORED_BOOL_FLAGS {
            let launch = launch(&["--pipeline-manifest=/p.json", flag]);
            assert_eq!(launch.args, ["--manifest=/p.json"], "{flag}");
            assert_eq!(launch.ignored, [*flag]);
        }
    }

    #[test]
    fn repeated_ignored_flag_is_reported_once() {
        let launch = launch(&[
            "--pipeline-manifest=/p.json",
            "--max-length",
            "1",
            "--max-length=2",
        ]);
        assert_eq!(launch.ignored, ["--max-length"]);
    }

    #[test]
    fn value_of_ignored_flag_is_not_a_positional() {
        // A value that looks like a path or a bare word must be consumed.
        let launch = launch(&[
            "--pipeline-manifest=/p.json",
            "--sampler",
            "/s.mef",
            "--admission-queue=2",
        ]);
        assert_eq!(launch.args, ["--manifest=/p.json", "--admission-queue=2"]);
    }

    #[test]
    fn the_vision_mef_takes_either_name_and_an_empty_path_means_none() {
        for flag in ["--vision-mef-path", "--vision"] {
            let spaced = launch(&["--pipeline-manifest=/p.json", flag, "/v.mef"]);
            assert_eq!(
                spaced.args,
                ["--manifest=/p.json", "--vision-mef-path=/v.mef"],
                "{flag}"
            );
            let empty = launch(&["--pipeline-manifest=/p.json", &format!("{flag}=")]);
            assert_eq!(empty.args, ["--manifest=/p.json"], "{flag}");
        }
    }

    #[test]
    fn encoder_pull_flags_pass_through() {
        let flags = [
            "--encoder-pull-timeout-ms=5000",
            "--encoder-pull-concurrency=4",
            "--encoder-pull-stripes=2",
            "--encoder-pull-rdma-landing-bytes=0",
            "--encoder-pull-gpu-landing-bytes=0",
            "--encoder-pull-mode=required",
            "--vision-encoder-reserve-bytes=0",
            "--encoder-handles=false",
            "--encoder-handles",
        ];
        let launch = launch(
            &std::iter::once("--pipeline-manifest=/p.json")
                .chain(flags)
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            launch.args,
            std::iter::once("--manifest=/p.json")
                .chain(flags)
                .collect::<Vec<_>>()
        );
        assert!(launch.ignored.is_empty());
    }

    #[test]
    fn host_tier_flags_translate_rather_than_read_as_unknown() {
        // The pipeline refuses the tier at validation; translation passing the
        // flags through is what makes that refusal reachable instead of an
        // "unknown argument" that reads like a typo.
        let launch = launch(&[
            "--pipeline-manifest=/pp/pipeline.json",
            "--host-offload-max-gb=2",
            "--disk-offload-dir=/mnt/tier",
            "--disk-offload-max-gb=16",
            "--disk-offload-direct-io",
        ]);
        assert_eq!(
            launch.args,
            argv(&[
                "--manifest=/pp/pipeline.json",
                "--host-offload-max-gb=2",
                "--disk-offload-dir=/mnt/tier",
                "--disk-offload-max-gb=16",
                "--disk-offload-direct-io",
            ])
        );
        assert!(launch.ignored.is_empty());
    }

    #[test]
    fn unknown_flags_and_positionals_are_errors() {
        for bad in [
            "--max-new-tokens=4",
            "--max-lengths",
            "--spec",
            "--thinking-temperature=0.6",
            "--disagg-pipeline-manifest=/p.json",
            "--worker=/w.json",
            "stray",
            "--",
        ] {
            let error = translate(&argv(&["--pipeline-manifest=/p.json", bad])).unwrap_err();
            assert!(error.contains(bad), "{error}");
        }
    }

    #[test]
    fn missing_or_unexpected_values_are_errors() {
        for args in [
            &["--pipeline-manifest"][..],
            &["--pipeline-manifest", "--admission-queue=2"],
            &["--pipeline-manifest=/p.json", "--model-id"],
            &[
                "--pipeline-manifest=/p.json",
                "--model-id",
                "--admission-queue=2",
            ],
            &["--pipeline-manifest=/p.json", "--no-sampler=true"],
            &["--pipeline-manifest=/p.json", "--disagg-export=true"],
        ] {
            assert!(translate(&argv(args)).is_err(), "{args:?}");
        }
    }

    /// Reads `/pp.m` as the one staged pipeline artifact.
    fn staged(path: &Path) -> bool {
        path == Path::new("/pp.m")
    }

    fn staged_launch(args: &[&str]) -> PipelineLaunch {
        translate_with(&argv(args), staged)
            .unwrap()
            .expect("pipeline selected")
    }

    #[test]
    fn a_whole_decoder_or_a_mef_keeps_the_regular_boot() {
        for model in ["/whole.m", "/m.mef"] {
            let args = argv(&["--model-id", "m", "--model", model, "--weights", "/w"]);
            assert_eq!(translate_with(&args, staged), Ok(None), "{model}");
        }
        assert_eq!(
            translate_with(&argv(&["--model-id", "m"]), staged),
            Ok(None)
        );
    }

    #[test]
    fn a_staged_artifact_launches_the_pipeline_from_operator_flags() {
        // What the operator renders for a model application whose artifact
        // build wrote a staged pipeline artifact: its own flags first, then
        // the values file's.
        let launch = staged_launch(&[
            "--model-id",
            "zai-org/GLM-5.3-Flash",
            "--address",
            "0.0.0.0:50051",
            "--shutdown-timeout",
            "160",
            "--max-length",
            "131072",
            "--max-batch-size",
            "64",
            "--enable-chunked-prefill",
            "--model-mef-path",
            "/pp.m",
            "--weights-path",
            "/cache/weights/snapshot",
            "--no-sampler",
            "--devices=0,1,2,3,4,5,6,7",
            "--disagg-export",
            "--device-graph-capture",
        ]);
        assert_eq!(
            launch.args,
            argv(&[
                "--address=0.0.0.0:50051",
                "--shutdown-timeout-secs=160",
                "--model=/pp.m",
                "--weights-path=/cache/weights/snapshot",
                "--devices=0,1,2,3,4,5,6,7",
                "--disagg-export",
                "--served-model-name=zai-org/GLM-5.3-Flash",
            ])
        );
        assert_eq!(
            launch.ignored,
            [
                "--max-length",
                "--max-batch-size",
                "--enable-chunked-prefill",
                "--no-sampler",
                "--device-graph-capture",
            ]
        );
    }

    /// The supervisor's parser takes what an operator launch translates to:
    /// `--model` there requires the weights and the served name.
    #[test]
    fn the_supervisor_parses_a_staged_artifact_launch() {
        use clap::Parser;

        let launch = staged_launch(&[
            "--model-id=zai-org/GLM-5.3-Flash",
            "--model-mef-path=/pp.m",
            "--weights-path=/w",
            "--devices=0,1",
            "--disagg-export",
        ]);
        let argv = std::iter::once("engine-cli pipeline".to_string()).chain(launch.args);
        if let Err(error) = super::super::pipeline_main::Args::try_parse_from(argv) {
            panic!("{error}");
        }
        let without_id = staged_launch(&["--model=/pp.m", "--weights=/w"]);
        let argv = std::iter::once("engine-cli pipeline".to_string()).chain(without_id.args);
        assert!(super::super::pipeline_main::Args::try_parse_from(argv).is_err());
    }

    #[test]
    fn a_staged_artifact_takes_every_model_and_weights_spelling() {
        for (model, weights) in [
            (["--model", "/pp.m"], ["--weights", "/w"]),
            (["--model-mef-path", "/pp.m"], ["--weights-path", "/w"]),
        ] {
            let spaced = staged_launch(&[model[0], model[1], weights[0], weights[1]]);
            let joined = staged_launch(&[
                &format!("{}={}", model[0], model[1]),
                &format!("{}={}", weights[0], weights[1]),
            ]);
            for launch in [spaced, joined] {
                assert_eq!(launch.args, ["--model=/pp.m", "--weights-path=/w"]);
                assert!(launch.ignored.is_empty());
            }
        }
    }

    #[test]
    fn a_served_name_wins_over_the_model_id() {
        let launch = staged_launch(&[
            "--model-id=m",
            "--model=/pp.m",
            "--served-model-name=glm-flash",
        ]);
        assert_eq!(
            launch.args,
            ["--model=/pp.m", "--served-model-name=glm-flash"]
        );
    }

    #[test]
    fn a_staged_artifact_passes_its_draft_and_capture_flags() {
        let launch = staged_launch(&[
            "--model=/pp.m",
            "--spec-model-path=/draft",
            "--no-device-graph-capture",
        ]);
        assert_eq!(
            launch.args,
            [
                "--model=/pp.m",
                "--spec-model-path=/draft",
                "--no-device-graph-capture"
            ]
        );
        // The regular engine's default spec model path means none.
        let launch = staged_launch(&["--model=/pp.m", "--spec-model-path="]);
        assert_eq!(launch.args, ["--model=/pp.m"]);
    }

    #[test]
    fn a_manifest_launch_still_drops_the_model_and_weights() {
        // `--pipeline-manifest` selects the manifest even beside a staged
        // artifact, as it did before a staged artifact selected anything.
        let launch = translate_with(
            &argv(&[
                "--pipeline-manifest=/p.json",
                "--model=/pp.m",
                "--weights=/w",
            ]),
            staged,
        )
        .unwrap()
        .expect("pipeline selected");
        assert_eq!(launch.args, ["--manifest=/p.json"]);
        assert_eq!(launch.ignored, ["--model", "--weights"]);
        for flag in ["--spec-model-path=/draft", "--no-device-graph-capture"] {
            let error = translate(&argv(&["--pipeline-manifest=/p.json", flag])).unwrap_err();
            assert!(error.contains(flag), "{error}");
        }
    }

    #[test]
    fn an_unknown_flag_names_the_staged_artifact_launch() {
        let error =
            translate_with(&argv(&["--model=/pp.m", "--max-new-tokens=4"]), staged).unwrap_err();
        assert!(error.contains("--max-new-tokens=4"), "{error}");
        assert!(error.contains("staged pipeline artifact"), "{error}");
    }
}
