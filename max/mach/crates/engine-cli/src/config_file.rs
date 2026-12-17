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
//! `--config-file <file.yaml>`: flags read from a YAML file.
//!
//! The file is a flat mapping from a flag's long name (without `--`) to its
//! value. A setting takes the first source that sets it, in this order: the
//! command line, the flag's environment variable, the file, then the default.
//!
//! The file expands into command-line tokens rather than a second settings
//! model. Each value that survives the precedence rule shows up to clap as a
//! command-line value, so every parse site and every `value_source` check sees
//! one argv, and a value from the file counts as set by the user.

use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    path::PathBuf,
};

use clap::{Arg, ArgAction, ArgMatches, Command, parser::ValueSource};
use serde_yaml_ng::Value;

/// The argument id both `engine-cli` and `engine-cli pipeline` declare.
const CONFIG_ID: &str = "config_file";

/// An argv with its config file expanded, and what the file set.
#[derive(Debug)]
pub(crate) struct Expanded {
    pub(crate) argv: Vec<OsString>,
    pub(crate) file: Option<FileSource>,
}

/// The config file an argv named, and the settings it decided.
#[derive(Debug, Clone)]
pub(crate) struct FileSource {
    pub(crate) path: PathBuf,
    /// Argument id to the YAML key that set it. Only the ids whose value the
    /// file supplied: a key that the command line or an environment variable
    /// beats, or one that renders to no token, is absent.
    pub(crate) keys: HashMap<String, String>,
}

/// Expands `--config-file <file>` in `argv` (program name included) into the
/// file's flags, for `cmd` to parse.
///
/// Returns `argv` unchanged when it names no config file, or when it does not
/// parse (`--help`, a typo), so the caller's own parse reports it.
///
/// # Errors
///
/// A file that cannot be read or parsed, a key `cmd` does not declare, or a
/// value that cannot become a flag.
pub(crate) fn expand_config<I, T>(cmd: &Command, argv: I) -> Result<Expanded, String>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let argv: Vec<OsString> = argv.into_iter().map(Into::into).collect();
    let unchanged = |argv| Ok(Expanded { argv, file: None });
    let Ok(matches) = cmd.clone().ignore_errors(true).try_get_matches_from(&argv) else {
        return unchanged(argv);
    };
    let Some(path) = matches.try_get_one::<PathBuf>(CONFIG_ID).ok().flatten() else {
        return unchanged(argv);
    };
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("engine-cli: --config-file {}: {e}", path.display()))?;
    let (flags, keys) = config_flags(cmd, &matches, &text)
        .map_err(|e| format!("engine-cli: --config-file {}: {e}", path.display()))?;
    let mut expanded = Vec::with_capacity(argv.len() + flags.len());
    let mut rest = argv.into_iter();
    expanded.extend(rest.next());
    expanded.extend(flags.into_iter().map(OsString::from));
    expanded.extend(rest);
    Ok(Expanded {
        argv: expanded,
        file: Some(FileSource {
            path: path.clone(),
            keys,
        }),
    })
}

/// The tokens the YAML `text` contributes, given `matches` from a parse of the
/// command line alone, and the argument ids they set with the key for each.
fn config_flags(
    cmd: &Command,
    matches: &ArgMatches,
    text: &str,
) -> Result<(Vec<String>, HashMap<String, String>), String> {
    let entries = match serde_yaml_ng::from_str::<Value>(text).map_err(|e| e.to_string())? {
        Value::Mapping(entries) => entries,
        Value::Null => return Ok((Vec::new(), HashMap::new())),
        _ => return Err("the top level must be a mapping from flag name to value".into()),
    };
    let by_name = args_by_long_name(cmd);
    let conflicts = symmetric_conflicts(cmd);
    let mut seen: HashMap<&str, String> = HashMap::new();
    let mut flags = Vec::new();
    let mut keys = HashMap::new();
    for (key, value) in entries {
        let Value::String(key) = key else {
            return Err(format!("key {key:?} is not a flag name"));
        };
        let arg = lookup(&by_name, &key)?;
        let id = arg.get_id().as_str();
        if let Some(first) = seen.insert(id, key.clone()) {
            return Err(format!("`{first}` and `{key}` set the same flag"));
        }
        if set_above_config(cmd, matches, &conflicts, arg) {
            continue;
        }
        let before = flags.len();
        render(cmd, arg, &key, value, &mut flags)?;
        if flags.len() > before {
            keys.insert(id.to_string(), key);
        }
    }
    Ok((flags, keys))
}

/// Every argument of `cmd` by its long name and each of its aliases.
pub(crate) fn args_by_long_name(cmd: &Command) -> HashMap<&str, &Arg> {
    let mut by_name = HashMap::new();
    for arg in cmd.get_arguments() {
        let Some(long) = arg.get_long() else { continue };
        by_name.insert(long, arg);
        for alias in arg.get_all_aliases().unwrap_or_default() {
            by_name.insert(alias, arg);
        }
    }
    by_name
}

fn lookup<'a>(by_name: &HashMap<&str, &'a Arg>, key: &str) -> Result<&'a Arg, String> {
    if by_name
        .get(key)
        .is_some_and(|arg| arg.get_id() == CONFIG_ID)
    {
        return Err("`config-file` cannot be set from a config file".into());
    }
    if let Some(arg) = by_name.get(key) {
        return Ok(arg);
    }
    if key == "pipeline-manifest" {
        return Err(
            "`pipeline-manifest` selects the pipeline server, so it must be given \
                    on the command line; the pipeline server's file sets `manifest`"
                .into(),
        );
    }
    if key.starts_with("--") || key.contains('_') {
        return Err(format!(
            "unknown key `{key}`: keys are long flag names without `--`, in kebab-case"
        ));
    }
    Err(format!("unknown key `{key}`"))
}

/// For each argument id, the ids it conflicts with in either direction:
/// clap records a conflict only on the argument that declares it.
fn symmetric_conflicts(cmd: &Command) -> HashMap<&str, HashSet<&str>> {
    let mut conflicts: HashMap<&str, HashSet<&str>> = HashMap::new();
    for arg in cmd.get_arguments() {
        for other in cmd.get_arg_conflicts_with(arg) {
            let (a, b) = (arg.get_id().as_str(), other.get_id().as_str());
            conflicts.entry(a).or_default().insert(b);
            conflicts.entry(b).or_default().insert(a);
        }
    }
    conflicts
}

/// Whether the command line or an environment variable already decides the
/// setting `arg` belongs to: `arg` itself, its `--no-` twin, or an argument
/// that conflicts with it.
fn set_above_config(
    cmd: &Command,
    matches: &ArgMatches,
    conflicts: &HashMap<&str, HashSet<&str>>,
    arg: &Arg,
) -> bool {
    let id = arg.get_id().as_str();
    let twin = id
        .strip_prefix("no_")
        .map_or_else(|| format!("no_{id}"), str::to_string);
    let known = |id: &str| cmd.get_arguments().any(|a| a.get_id() == id);
    let explicit = |id: &str| {
        known(id)
            && matches!(
                matches.value_source(id),
                Some(ValueSource::CommandLine | ValueSource::EnvVariable)
            )
    };
    explicit(id)
        || explicit(&twin)
        || conflicts
            .get(id)
            .is_some_and(|others| others.iter().any(|other| explicit(other)))
}

fn render(
    cmd: &Command,
    arg: &Arg,
    key: &str,
    value: Value,
    flags: &mut Vec<String>,
) -> Result<(), String> {
    let long = arg.get_long().expect("looked up by long name");
    if matches!(arg.get_action(), ArgAction::SetTrue) {
        return match value {
            Value::Null => Ok(()),
            Value::Bool(true) => {
                flags.push(format!("--{long}"));
                Ok(())
            }
            Value::Bool(false) if !on_by_default(arg) => Ok(()),
            Value::Bool(false) => {
                let twin = format!("no-{long}");
                Err(
                    if cmd.get_arguments().any(|a| a.get_long() == Some(&twin)) {
                        format!(
                            "`{key}: false` cannot turn off a flag that is on by default; set `{twin}: true`"
                        )
                    } else {
                        format!("`{key}: false` cannot turn off a flag that is on by default")
                    },
                )
            }
            _ => Err(format!("`{key}` is a switch and takes true or false")),
        };
    }
    match value {
        Value::Null => {}
        Value::Sequence(items) => {
            let items = items
                .into_iter()
                .map(|item| scalar(key, item))
                .collect::<Result<Vec<_>, _>>()?;
            let delimiter = if long == "num-speculative-tokens" {
                Some(',')
            } else {
                arg.get_value_delimiter()
            };
            if let Some(delimiter) = delimiter {
                flags.push(format!("--{long}={}", items.join(&delimiter.to_string())));
            } else if matches!(arg.get_action(), ArgAction::Append) {
                flags.extend(items.into_iter().map(|item| format!("--{long}={item}")));
            } else {
                return Err(format!("`{key}` takes one value, not a list"));
            }
        }
        Value::Mapping(_) => {
            let json = serde_json::to_string(&value).map_err(|e| format!("`{key}`: {e}"))?;
            flags.push(format!("--{long}={json}"));
        }
        value => flags.push(format!("--{long}={}", scalar(key, value)?)),
    }
    Ok(())
}

fn on_by_default(arg: &Arg) -> bool {
    arg.get_default_values() == ["true"]
}

fn scalar(key: &str, value: Value) -> Result<String, String> {
    match value {
        Value::String(s) => Ok(s),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Number(n) => Ok(n.to_string()),
        _ => Err(format!("`{key}` takes a string, number or bool here")),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;

    use clap::{CommandFactory, Parser, value_parser};

    use super::*;

    /// A command shaped like `engine-cli`'s, small enough to read in a test.
    pub(crate) fn command() -> Command {
        Command::new("engine-cli")
            .arg(
                Arg::new("config_file")
                    .long("config-file")
                    .value_parser(value_parser!(PathBuf)),
            )
            .arg(
                Arg::new("model_mef_path")
                    .long("model-mef-path")
                    .visible_alias("model"),
            )
            .arg(
                Arg::new("max_batch_size")
                    .long("max-batch-size")
                    .default_value("32"),
            )
            .arg(Arg::new("device").long("device").default_value("0"))
            .arg(
                Arg::new("devices")
                    .long("devices")
                    .value_delimiter(',')
                    .conflicts_with("device"),
            )
            .arg(
                Arg::new("enable_prefix_caching")
                    .long("enable-prefix-caching")
                    .action(ArgAction::SetTrue),
            )
            .arg(
                Arg::new("no_enable_prefix_caching")
                    .long("no-enable-prefix-caching")
                    .action(ArgAction::SetTrue),
            )
            .arg(
                Arg::new("prefix_aware_prefill")
                    .long("prefix-aware-prefill")
                    .action(ArgAction::SetTrue)
                    .default_value("true"),
            )
            .arg(
                Arg::new("no_prefix_aware_prefill")
                    .long("no-prefix-aware-prefill")
                    .action(ArgAction::SetTrue),
            )
            .arg(Arg::new("eplb_config").long("eplb-config"))
            .arg(Arg::new("metrics_address").long("metrics-address"))
            // `PATH` is always set, so the environment tier is testable
            // without mutating the process environment.
            .arg(Arg::new("search_path").long("search-path").env("PATH"))
    }

    pub(crate) fn argv(args: &[&str]) -> Vec<OsString> {
        std::iter::once("engine-cli")
            .chain(args.iter().copied())
            .map(OsString::from)
            .collect()
    }

    /// Expands `args` against a config file holding `yaml`.
    fn expand(cmd: &Command, yaml: &str, args: &[&str]) -> Result<Vec<String>, String> {
        let file = config_file(yaml);
        let path = file.path().to_str().unwrap().to_string();
        let mut full = vec!["--config-file", &path];
        full.extend_from_slice(args);
        let expanded = expand_config(cmd, argv(&full))?;
        Ok(expanded
            .argv
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect())
    }

    /// The tokens the file adds, between the program name and `--config-file`.
    fn added(cmd: &Command, yaml: &str, args: &[&str]) -> Vec<String> {
        let expanded = expand(cmd, yaml, args).unwrap();
        let end = expanded.iter().position(|a| a == "--config-file").unwrap();
        expanded[1..end].to_vec()
    }

    /// A config file holding `yaml`, deleted when the handle drops.
    pub(crate) fn config_file(yaml: &str) -> tempfile::NamedTempFile {
        let mut file = tempfile::Builder::new()
            .prefix("engine-cli-config-")
            .suffix(".yaml")
            .tempfile()
            .unwrap();
        file.write_all(yaml.as_bytes()).unwrap();
        file
    }

    #[test]
    fn without_config_argv_is_unchanged() {
        let args = argv(&["--max-batch-size", "8"]);
        let expanded = expand_config(&command(), args.clone()).unwrap();
        assert_eq!(expanded.argv, args);
        assert!(expanded.file.is_none());
        let help = argv(&["--help"]);
        assert_eq!(expand_config(&command(), help.clone()).unwrap().argv, help);
    }

    #[test]
    fn file_values_become_flags_ahead_of_the_command_line() {
        let expanded = expand(&command(), "max-batch-size: 8\nmodel: /m.mef\n", &[]).unwrap();
        assert_eq!(expanded[0], "engine-cli");
        assert_eq!(
            expanded[1..3],
            ["--max-batch-size=8", "--model-mef-path=/m.mef"]
        );
        assert_eq!(expanded[3], "--config-file");
    }

    #[test]
    fn command_line_beats_file() {
        let cmd = command();
        let expanded = expand(&cmd, "max-batch-size: 8\n", &["--max-batch-size", "4"]).unwrap();
        let matches = cmd.try_get_matches_from(expanded).unwrap();
        assert_eq!(matches.get_one::<String>("max_batch_size").unwrap(), "4");
    }

    #[test]
    fn file_beats_default_and_counts_as_set() {
        let cmd = command();
        let expanded = expand(&cmd, "max-batch-size: 8\n", &[]).unwrap();
        let matches = cmd.try_get_matches_from(expanded).unwrap();
        assert_eq!(matches.get_one::<String>("max_batch_size").unwrap(), "8");
        assert_eq!(
            matches.value_source("max_batch_size"),
            Some(ValueSource::CommandLine)
        );
    }

    #[test]
    fn environment_beats_file_and_command_line_beats_environment() {
        let cmd = command();
        assert!(added(&cmd, "search-path: /from/yaml\n", &[]).is_empty());
        let expanded = expand(&cmd, "search-path: /from/yaml\n", &[]).unwrap();
        let matches = cmd.clone().try_get_matches_from(expanded).unwrap();
        assert_eq!(
            matches.value_source("search_path"),
            Some(ValueSource::EnvVariable)
        );
        let expanded = expand(&cmd, "search-path: /from/yaml\n", &["--search-path=/cli"]).unwrap();
        let matches = cmd.try_get_matches_from(expanded).unwrap();
        assert_eq!(matches.get_one::<String>("search_path").unwrap(), "/cli");
    }

    #[test]
    fn a_no_twin_on_the_command_line_beats_the_file() {
        let cmd = command();
        assert!(
            added(
                &cmd,
                "enable-prefix-caching: true\n",
                &["--no-enable-prefix-caching"]
            )
            .is_empty()
        );
        assert!(
            added(
                &cmd,
                "no-enable-prefix-caching: true\n",
                &["--enable-prefix-caching"]
            )
            .is_empty()
        );
    }

    #[test]
    fn a_conflicting_flag_on_the_command_line_beats_the_file() {
        let cmd = command();
        // `devices` declares the conflict; `device` is found through it too.
        let expanded = expand(&cmd, "device: 2\n", &["--devices", "0,1"]).unwrap();
        let matches = cmd.clone().try_get_matches_from(expanded).unwrap();
        let devices: Vec<&String> = matches.get_many("devices").unwrap().collect();
        assert_eq!(devices, ["0", "1"]);
        assert!(added(&cmd, "devices: [0, 1]\n", &["--device", "2"]).is_empty());
    }

    #[test]
    fn values_render_by_shape() {
        let cmd = command();
        assert_eq!(
            added(&cmd, "devices: [0, 1, 2]\n", &[]),
            ["--devices=0,1,2"]
        );
        assert_eq!(
            added(&cmd, "eplb-config: {interval: 10, enabled: true}\n", &[]),
            [r#"--eplb-config={"interval":10,"enabled":true}"#]
        );
        assert_eq!(
            added(&cmd, "metrics-address: \"\"\n", &[]),
            ["--metrics-address="]
        );
        assert!(added(&cmd, "max-batch-size: null\n", &[]).is_empty());
        assert!(added(&cmd, "", &[]).is_empty());
    }

    #[test]
    fn switches_take_bools() {
        let cmd = command();
        assert_eq!(
            added(&cmd, "enable-prefix-caching: true\n", &[]),
            ["--enable-prefix-caching"]
        );
        assert!(added(&cmd, "enable-prefix-caching: false\n", &[]).is_empty());
        let error = expand(&cmd, "prefix-aware-prefill: false\n", &[]).unwrap_err();
        assert!(error.contains("no-prefix-aware-prefill: true"), "{error}");
        let error = expand(&cmd, "enable-prefix-caching: yes please\n", &[]).unwrap_err();
        assert!(error.contains("true or false"), "{error}");
    }

    #[test]
    fn bad_files_are_errors() {
        let cmd = command();
        for (yaml, needle) in [
            ("max-batch-sise: 8\n", "unknown key `max-batch-sise`"),
            ("max_batch_size: 8\n", "kebab-case"),
            ("config-file: other.yaml\n", "`config-file` cannot be set"),
            ("pipeline-manifest: /p.json\n", "on the command line"),
            (
                "model: /a.mef\nmodel-mef-path: /b.mef\n",
                "set the same flag",
            ),
            ("- max-batch-size\n", "top level must be a mapping"),
            ("max-batch-size: [1, 2]\n", "not a list"),
            ("max-batch-size: {a: 1}\n", ""),
        ] {
            match expand(&cmd, yaml, &[]) {
                Err(error) => {
                    assert!(error.contains(needle), "{yaml:?}: {error}");
                    assert!(error.starts_with("engine-cli: --config-file "), "{error}");
                }
                // A mapping renders as JSON; the flag's own parser judges it.
                Ok(_) => assert!(needle.is_empty(), "{yaml:?} expanded"),
            }
        }
        let error =
            expand_config(&cmd, argv(&["--config-file", "/no/such/file.yaml"])).unwrap_err();
        assert!(error.contains("/no/such/file.yaml"), "{error}");
    }

    #[test]
    fn every_engine_cli_flag_is_a_key() {
        let cmd = crate::Cli::command();
        let by_name = args_by_long_name(&cmd);
        assert!(by_name.contains_key("config-file"));
        assert!(by_name.contains_key("model"));
        assert!(by_name.contains_key("max-seq-len"));
        // Conflicts the real command declares are found in both directions.
        let conflicts = symmetric_conflicts(&cmd);
        assert!(conflicts["device"].contains("devices"));
        assert!(conflicts["sampler_mef_path"].contains("no_sampler"));
    }

    #[test]
    fn engine_cli_parses_an_expanded_file() {
        let cmd = crate::Cli::command();
        let yaml = "model-id: org/model\nmodel: /m.mef\nweights: /w.safetensors\n\
                    no-sampler: true\nmax-batch-size: 8\ndevices: [0, 1]\n\
                    kv-cache-dtype: float8_e4m3fn\n";
        let expanded = expand(&cmd, yaml, &["--max-batch-size", "4"]).unwrap();
        let matches = cmd.try_get_matches_from(expanded).unwrap();
        assert_eq!(*matches.get_one::<usize>("max_batch_size").unwrap(), 4);
        let devices: Vec<usize> = matches.get_many("devices").unwrap().copied().collect();
        assert_eq!(devices, [0, 1]);
        assert!(matches.get_flag("no_sampler"));
        assert_eq!(
            matches.value_source("model_id"),
            Some(ValueSource::CommandLine)
        );
    }

    #[test]
    fn engine_cli_parses_verify_widths_from_a_yaml_sequence() {
        let cmd = crate::Cli::command();
        let yaml = "model: /m.mef\nnum-speculative-tokens: [5, 3, 3]\n";
        let expanded = expand(&cmd, yaml, &[]).unwrap();
        let matches = cmd.clone().try_get_matches_from(expanded).unwrap();
        let widths = matches
            .get_one::<engine_core::verify_width::VerifyWidthList>("num_speculative_tokens")
            .unwrap();
        assert_eq!(widths.k(), 5);
        assert_eq!(widths.adaptive(), Some(&[3, 5][..]));

        let expanded = expand(&cmd, "num-speculative-tokens: [3, 0]\n", &[]).unwrap();
        let err = cmd.try_get_matches_from(expanded).unwrap_err();
        assert!(err.to_string().contains("verifies 0 drafts"));
    }

    #[test]
    fn the_pipeline_server_reads_its_own_keys() {
        let cmd = crate::pipeline_main::Args::command();
        let expanded = expand(&cmd, "manifest: /pp/pipeline.json\nwindow: 2\n", &[]).unwrap();
        let matches = cmd.try_get_matches_from(expanded).unwrap();
        assert_eq!(*matches.get_one::<u32>("window").unwrap(), 2);
    }

    /// The kadabra release recipe parses with this branch's flags, together
    /// with the path flags its header passes on the command line, and sets
    /// only flags the artifact boot honors.
    #[test]
    fn the_kadabra_recipe_parses() {
        let private =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../max_private");
        // The recipe is closed source, so the open-source tree does not have it.
        // A Bazel build that ships it sets MACH_PRIVATE_RECIPES.
        if option_env!("MACH_PRIVATE_RECIPES").is_none() && !private.exists() {
            eprintln!("skipping: max_private is not in this tree");
            return;
        }
        let recipe = config_file(
            &std::fs::read_to_string(
                private.join("minimax_m3/recipes/kadabra-release.engine_cli.yaml"),
            )
            .unwrap(),
        );
        let path = recipe.path().to_str().unwrap();
        let expanded = expand_config(
            &crate::Cli::command(),
            argv(&[
                "--config-file",
                path,
                "--weights-path=/c",
                "--spec-model-path=/c/dspark",
                "--model=/a/decoder.m",
            ]),
        )
        .unwrap()
        .argv;
        let matches = crate::Cli::command()
            .try_get_matches_from(&expanded)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            *matches.get_one::<u64>("dp_prefill_max_hold_us").unwrap(),
            1_500_000
        );
        assert_eq!(
            crate::artifact::refused_flags(&matches),
            Vec::<String>::new()
        );
        crate::Cli::try_parse_from(expanded).unwrap_or_else(|e| panic!("{e}"));
    }
}
