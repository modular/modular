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
//! Where each setting came from: the command line, an environment variable,
//! the `--config-file` YAML, or the default.
//!
//! clap's `value_source` tells the command line, the environment and the
//! default apart. A config-file value reaches clap as a command-line token, so
//! [`FileSource`] supplies the ids the file set.

use std::{
    collections::HashSet, ffi::OsString, fmt, fmt::Write as _, path::PathBuf, process::ExitCode,
};

use clap::{Arg, ArgMatches, Command, error::ErrorKind, parser::ValueSource};

use crate::config_file::{Expanded, FileSource, args_by_long_name};

/// Where one setting's value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ConfigOrigin {
    CommandLine,
    /// The environment variable's name.
    Env(String),
    File {
        path: PathBuf,
        key: String,
    },
    Default,
}

impl fmt::Display for ConfigOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CommandLine => write!(f, "set on the command line"),
            Self::Env(name) => write!(f, "set via env var `{name}`"),
            Self::File { path, key } => write!(f, "set in {} (key `{key}`)", path.display()),
            Self::Default => write!(f, "the default"),
        }
    }
}

/// The origins of the settings one argv gives one command.
pub(crate) struct ConfigOrigins {
    cmd: Command,
    argv: Vec<OsString>,
    file: Option<FileSource>,
}

impl ConfigOrigins {
    /// `expanded` is `argv` after [`crate::config_file::expand_config`] for
    /// `cmd`.
    pub(crate) fn new(cmd: Command, expanded: &Expanded) -> Self {
        Self {
            cmd,
            argv: expanded.argv.clone(),
            file: expanded.file.clone(),
        }
    }

    /// Where the setting `id` came from, or `None` when nothing set it.
    ///
    /// `matches` is the parse of the expanded argv. Without it, as after a
    /// parse error, the origin is read from the file, the argv and the
    /// environment in precedence order.
    pub(crate) fn of(&self, matches: Option<&ArgMatches>, id: &str) -> Option<ConfigOrigin> {
        let arg = self.cmd.get_arguments().find(|arg| arg.get_id() == id)?;
        let from_file = self.file.as_ref().and_then(|file| {
            file.keys.get(id).map(|key| ConfigOrigin::File {
                path: file.path.clone(),
                key: key.clone(),
            })
        });
        let env = || {
            arg.get_env()
                .map(|name| ConfigOrigin::Env(name.to_string_lossy().into_owned()))
        };
        if let Some(matches) = matches {
            return match matches.value_source(id)? {
                ValueSource::CommandLine => Some(from_file.unwrap_or(ConfigOrigin::CommandLine)),
                ValueSource::EnvVariable => env(),
                ValueSource::DefaultValue => Some(ConfigOrigin::Default),
                _ => None,
            };
        }
        if from_file.is_some() {
            return from_file;
        }
        if self.on_command_line(arg) {
            return Some(ConfigOrigin::CommandLine);
        }
        if arg
            .get_env()
            .is_some_and(|name| std::env::var_os(name).is_some())
        {
            return env();
        }
        (!arg.get_default_values().is_empty()).then_some(ConfigOrigin::Default)
    }

    /// `message` with one line appended for each flag it names as `--name`,
    /// saying where that flag was set. Flags nothing set add no line.
    pub(crate) fn annotate(&self, matches: Option<&ArgMatches>, message: &str) -> String {
        let by_name = args_by_long_name(&self.cmd);
        let mut seen = HashSet::new();
        let mut lines = String::new();
        for name in flag_names(message) {
            let Some(arg) = by_name.get(name) else {
                continue;
            };
            let id = arg.get_id().as_str();
            if !seen.insert(id) {
                continue;
            }
            if let Some(origin) = self.of(matches, id) {
                let _ = write!(lines, "\n  {}: {origin}", display_name(arg));
            }
        }
        if lines.is_empty() {
            return message.to_string();
        }
        let body = message.trim_end();
        let newline = if message.ends_with('\n') { "\n" } else { "" };
        format!("{body}{lines}{newline}")
    }

    /// Prints `error` as clap would, with the flags it names annotated, and
    /// returns clap's exit code. A help or version request prints and exits
    /// as usual.
    pub(crate) fn report_clap_error(
        &self,
        error: &clap::Error,
        matches: Option<&ArgMatches>,
    ) -> ExitCode {
        if matches!(
            error.kind(),
            ErrorKind::DisplayHelp
                | ErrorKind::DisplayVersion
                | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        ) {
            error.exit();
        }
        eprint!("{}", self.annotate(matches, &error.render().to_string()));
        ExitCode::from(u8::try_from(error.exit_code()).unwrap_or(2))
    }

    /// Every setting with its value and origin, one per line, in the order
    /// the command declares them.
    pub(crate) fn table(&self, matches: &ArgMatches) -> String {
        let rows: Vec<(String, String)> = self
            .cmd
            .get_arguments()
            .filter(|arg| !matches!(arg.get_id().as_str(), "help" | "version"))
            .map(|arg| {
                let id = arg.get_id().as_str();
                let value = matches.try_get_raw(id).ok().flatten().map(|values| {
                    values
                        .map(|v| v.to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join(",")
                });
                let row = match (value, self.of(Some(matches), id)) {
                    (Some(value), Some(origin)) => format!("= {value}  ({origin})"),
                    _ => "(not set)".to_string(),
                };
                (display_name(arg), row)
            })
            .collect();
        let width = rows.iter().map(|(name, _)| name.len()).max().unwrap_or(0);
        let mut out = format!("{} settings:\n", self.cmd.get_name());
        for (name, row) in rows {
            let _ = writeln!(out, "  {name:<width$} {row}");
        }
        out
    }

    /// Whether `argv` spells `arg` by its long name or an alias.
    fn on_command_line(&self, arg: &Arg) -> bool {
        let names: Vec<&str> = arg
            .get_long()
            .into_iter()
            .chain(arg.get_all_aliases().unwrap_or_default())
            .collect();
        self.argv.iter().skip(1).any(|token| {
            let token = token.to_string_lossy();
            let Some(flag) = token.strip_prefix("--") else {
                return false;
            };
            let flag = flag.split_once('=').map_or(flag, |(name, _)| name);
            names.contains(&flag)
        })
    }
}

fn display_name(arg: &Arg) -> String {
    arg.get_long()
        .map_or_else(|| arg.get_id().to_string(), |long| format!("--{long}"))
}

/// The `name` of each `--name` in `message`, in order.
fn flag_names(message: &str) -> impl Iterator<Item = &str> {
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '-';
    message.match_indices("--").filter_map(move |(at, _)| {
        if message[..at].ends_with(is_name) {
            return None;
        }
        let rest = &message[at + 2..];
        let end = rest.find(|c: char| !is_name(c)).unwrap_or(rest.len());
        let name = rest[..end].trim_end_matches('-');
        (!name.is_empty() && !name.starts_with('-')).then_some(name)
    })
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, value_parser};

    use super::*;
    use crate::config_file::{
        expand_config,
        tests::{argv, command, config_file},
    };

    /// The origins and, when it parses, the matches for `args` given a config
    /// file holding `yaml` (no file when `yaml` is `None`).
    fn parse(
        cmd: &Command,
        yaml: Option<&str>,
        args: &[&str],
    ) -> (
        ConfigOrigins,
        Result<ArgMatches, clap::Error>,
        Option<String>,
    ) {
        let file = yaml.map(config_file);
        let path = file
            .as_ref()
            .map(|file| file.path().to_str().unwrap().to_string());
        let mut full: Vec<&str> = path
            .as_deref()
            .map(|path| vec!["--config-file", path])
            .unwrap_or_default();
        full.extend_from_slice(args);
        let expanded = expand_config(cmd, argv(&full)).unwrap();
        let origins = ConfigOrigins::new(cmd.clone(), &expanded);
        let matches = cmd.clone().try_get_matches_from(&expanded.argv);
        (origins, matches, path)
    }

    #[test]
    fn each_tier_is_told_apart() {
        let cmd = command();
        let (origins, matches, path) = parse(
            &cmd,
            Some("model: /m.mef\nsearch-path: /yaml\n"),
            &["--max-batch-size", "8"],
        );
        let matches = matches.unwrap();
        let path = PathBuf::from(path.unwrap());
        for m in [Some(&matches), None] {
            assert_eq!(
                origins.of(m, "max_batch_size"),
                Some(ConfigOrigin::CommandLine)
            );
            assert_eq!(
                origins.of(m, "model_mef_path"),
                Some(ConfigOrigin::File {
                    path: path.clone(),
                    key: "model".into()
                })
            );
            // `PATH` is always set, so it beats the file.
            assert_eq!(
                origins.of(m, "search_path"),
                Some(ConfigOrigin::Env("PATH".into()))
            );
            assert_eq!(origins.of(m, "device"), Some(ConfigOrigin::Default));
            assert_eq!(origins.of(m, "metrics_address"), None);
        }
    }

    #[test]
    fn a_file_value_the_command_line_beats_is_not_the_files() {
        let cmd = command();
        let (origins, matches, _) =
            parse(&cmd, Some("max-batch-size: 8\n"), &["--max-batch-size=4"]);
        assert_eq!(
            origins.of(Some(&matches.unwrap()), "max_batch_size"),
            Some(ConfigOrigin::CommandLine)
        );
        assert_eq!(
            origins.of(None, "max_batch_size"),
            Some(ConfigOrigin::CommandLine)
        );
    }

    #[test]
    fn an_invalid_value_from_the_file_names_the_file() {
        let cmd = crate::Cli::command();
        let (origins, matches, path) = parse(&cmd, Some("max-queue-size: abc\n"), &[]);
        let error = matches.unwrap_err().render().to_string();
        let annotated = origins.annotate(None, &error);
        assert!(annotated.starts_with(error.trim_end()), "{annotated}");
        assert!(
            annotated.contains(&format!(
                "--max-queue-size: set in {} (key `max-queue-size`)",
                path.unwrap()
            )),
            "{annotated}"
        );
    }

    #[test]
    fn an_invalid_value_from_the_environment_names_the_variable() {
        let cmd = command().arg(
            Arg::new("search_depth")
                .long("search-depth")
                .env("PATH")
                .value_parser(value_parser!(u32)),
        );
        let (origins, matches, _) = parse(&cmd, None, &[]);
        let annotated = origins.annotate(None, &matches.unwrap_err().render().to_string());
        assert!(
            annotated.contains("--search-depth: set via env var `PATH`"),
            "{annotated}"
        );
    }

    #[test]
    fn annotate_adds_one_line_per_set_flag() {
        let cmd = command();
        let (origins, matches, _) = parse(&cmd, None, &["--max-batch-size=8"]);
        let matches = matches.unwrap();
        let unset = "engine-cli: --metrics-address is required";
        assert_eq!(origins.annotate(Some(&matches), unset), unset);
        assert_eq!(
            origins.annotate(
                Some(&matches),
                "engine-cli: --max-batch-size 8 is too big for --device; see --help, --foo\n"
            ),
            "engine-cli: --max-batch-size 8 is too big for --device; see --help, --foo\n  \
             --max-batch-size: set on the command line\n  --device: the default\n"
        );
        assert_eq!(
            origins.annotate(Some(&matches), "--max-batch-size and --max-batch-size"),
            "--max-batch-size and --max-batch-size\n  --max-batch-size: set on the command line"
        );
    }

    #[test]
    fn flag_names_are_whole_long_names() {
        let names: Vec<&str> = flag_names("--a-b, '--c <C>' x--d --- -- --e-").collect();
        assert_eq!(names, ["a-b", "c", "e"]);
    }

    #[test]
    fn the_table_lists_every_setting_once() {
        let cmd = command();
        let (origins, matches, path) = parse(
            &cmd,
            Some("max-batch-size: 8\ndevices: [0, 1]\n"),
            &["--enable-prefix-caching"],
        );
        let table = origins.table(&matches.unwrap());
        let path = path.unwrap();
        let rows: Vec<String> = table
            .lines()
            .map(|row| row.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        for row in [
            format!("--max-batch-size = 8 (set in {path} (key `max-batch-size`))"),
            format!("--devices = 0,1 (set in {path} (key `devices`))"),
            "--enable-prefix-caching = true (set on the command line)".to_string(),
            "--prefix-aware-prefill = true (the default)".to_string(),
            "--metrics-address (not set)".to_string(),
        ] {
            assert!(rows.contains(&row), "{row}: {table}");
        }
        assert!(
            rows.iter().any(|row| row.starts_with("--search-path = ")
                && row.ends_with("(set via env var `PATH`)")),
            "{table}"
        );
        assert_eq!(table.lines().count(), 1 + cmd.get_arguments().count());
    }
}
