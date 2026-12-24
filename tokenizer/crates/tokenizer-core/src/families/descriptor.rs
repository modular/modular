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
//! Families that ship outside this crate: a [`FamilySpec`] read from a JSON
//! descriptor and registered at run time.
//!
//! A built-in family is a const in [`FAMILIES`](super::FAMILIES). A family
//! whose vocabulary, templates or name must not ship with the library is a
//! descriptor instead: an export artifact carries it, or the package serving
//! the model registers it at startup, or [`FAMILIES_DIR_ENV`] names a directory
//! of them. Once registered it detects, loads and renders as a built-in one,
//! since every reader of a family reads only its spec.
//!
//! What a descriptor can say is what a spec can say, with two limits: the
//! segmenter names a [`Scheme`] this crate ships, and the chat template's
//! code-backed transforms are the ones [`super::chat`] names. Specials
//! overrides are not supported: a descriptor family reads its added tokens
//! from its checkpoint.

use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock, RwLock},
};

use bpe::applicative::PiecePath;
use serde_json::{Map, Value};

use super::{
    chat::{
        BuiltinPatch, ChatFlavor, ChatSpec, Environment, Filter, FlavorRule, KwargsTransform,
        TemplatePatch, ToolTransform, ToolsArg,
    },
    checkpoints::{Candidate, DefaultEffect, KwargDefault},
    spec::{
        Artifact, Decoder, EngineSpec, FamilySpec, Lazy, Match, Preserve, SegmenterSpec,
        SpecialsSource, SpecialsSpec, TemplateSpec,
    },
};
use crate::{
    Normalizer,
    reasoning::{EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// The environment variable naming a directory of family descriptors, each
/// `*.json` file registered the first time a family is looked up.
pub const FAMILIES_DIR_ENV: &str = "FAST_TOKENIZER_FAMILIES_DIR";

/// One registered family, and the descriptor it was read from with every
/// template inlined, so an export can carry it whole.
struct Registered {
    spec: &'static FamilySpec,
    descriptor: &'static str,
}

fn registry() -> &'static RwLock<Vec<Registered>> {
    static REGISTRY: OnceLock<RwLock<Vec<Registered>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

/// Serializes registration, so two threads registering one descriptor agree
/// on which leaked spec is the family.
fn registering() -> &'static Mutex<()> {
    static LOCK: Mutex<()> = Mutex::new(());
    &LOCK
}

/// Registers the descriptors in [`FAMILIES_DIR_ENV`]'s directory, once. A
/// descriptor that does not read is reported and skipped: one bad file must not
/// take every other family down with it.
fn load_env_dir() {
    static LOADED: OnceLock<()> = OnceLock::new();
    LOADED.get_or_init(|| {
        let Some(dir) = std::env::var_os(FAMILIES_DIR_ENV).filter(|d| !d.is_empty()) else {
            return;
        };
        let Ok(entries) = std::fs::read_dir(&dir) else {
            eprintln!(
                "fast tokenizer: {FAMILIES_DIR_ENV}={} is not a readable directory",
                Path::new(&dir).display()
            );
            return;
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        paths.sort();
        for path in paths {
            if let Err(error) = register_file(&path) {
                eprintln!("fast tokenizer: {}: {error}", path.display());
            }
        }
    });
}

/// Every registered family, in registration order.
#[must_use]
pub fn registered() -> Vec<&'static FamilySpec> {
    load_env_dir();
    registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|r| r.spec)
        .collect()
}

/// The registered family named `name`.
#[must_use]
pub fn registered_named(name: &str) -> Option<&'static FamilySpec> {
    registered().into_iter().find(|spec| spec.name == name)
}

/// Whether `spec` was registered from a descriptor rather than built in.
#[must_use]
pub fn is_registered(spec: &FamilySpec) -> bool {
    registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|r| std::ptr::eq(r.spec, spec))
}

/// The self-contained descriptor `spec` was registered from, every template
/// inlined, or `None` for a built-in family.
#[must_use]
pub fn descriptor_of(spec: &FamilySpec) -> Option<&'static str> {
    registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|r| std::ptr::eq(r.spec, spec))
        .map(|r| r.descriptor)
}

/// Reads the descriptor at `path`, resolving its template files beside it,
/// and registers it.
///
/// # Errors
///
/// As [`register_json`], or a file that cannot be read.
pub fn register_file(path: &Path) -> Result<&'static FamilySpec, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    register_json(&text, path.parent())
}

/// Registers the family `json` describes, reading any template given as a
/// `file` from `base`. Registering a descriptor already registered returns
/// the family it registered; another descriptor under a registered or
/// built-in name is refused, since a loaded family cannot change.
///
/// # Errors
///
/// A descriptor that does not parse, says something a spec cannot, names a
/// template file it cannot read, or reuses a family name.
pub fn register_json(json: &str, base: Option<&Path>) -> Result<&'static FamilySpec, String> {
    let mut value: Value =
        serde_json::from_str(json).map_err(|e| format!("not a family descriptor: {e}"))?;
    inline_template_files(&mut value, base)?;
    let canonical = value.to_string();
    let _guard = registering()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    {
        let registry = registry()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let name = value.get("name").and_then(Value::as_str).unwrap_or("");
        if let Some(existing) = registry.iter().find(|r| r.spec.name == name) {
            return if existing.descriptor == canonical {
                Ok(existing.spec)
            } else {
                Err(format!(
                    "a different {name} family is registered already; a loaded family cannot \
                     change"
                ))
            };
        }
        if super::FAMILIES.iter().any(|spec| spec.name == name) {
            return Err(format!("{name} is a built-in family"));
        }
    }
    let spec: &'static FamilySpec = Box::leak(Box::new(spec_from(&value)?));
    registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(Registered {
            spec,
            descriptor: leak(canonical),
        });
    Ok(spec)
}

/// Replaces each template's `file` with its `source`, read from `base`.
fn inline_template_files(value: &mut Value, base: Option<&Path>) -> Result<(), String> {
    let Some(templates) = value.get_mut("templates").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for template in templates {
        let Some(object) = template.as_object_mut() else {
            continue;
        };
        let Some(file) = object.remove("file") else {
            continue;
        };
        let file = file.as_str().ok_or("a template's file is not a string")?;
        let base = base.ok_or_else(|| {
            format!("template file {file} is relative to nothing: inline its source")
        })?;
        let path = base.join(file);
        let source =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        object.insert("source".into(), Value::String(source));
    }
    Ok(())
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn leak_slice<T>(items: Vec<T>) -> &'static [T] {
    Box::leak(items.into_boxed_slice())
}

/// A field of a descriptor object, with the path it is reached by for errors.
struct Obj<'a> {
    map: &'a Map<String, Value>,
    path: String,
}

impl<'a> Obj<'a> {
    fn of(value: &'a Value, path: impl Into<String>) -> Result<Self, String> {
        let path = path.into();
        let map = value
            .as_object()
            .ok_or_else(|| format!("{path} is not an object"))?;
        Ok(Self { map, path })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key).filter(|v| !v.is_null())
    }

    fn at(&self, key: &str) -> String {
        if self.path.is_empty() {
            key.to_owned()
        } else {
            format!("{}.{key}", self.path)
        }
    }

    fn str(&self, key: &str) -> Result<&'static str, String> {
        self.opt_str(key)?
            .ok_or_else(|| format!("{} is missing", self.at(key)))
    }

    fn opt_str(&self, key: &str) -> Result<Option<&'static str>, String> {
        self.get(key)
            .map(|v| {
                v.as_str()
                    .map(|s| leak(s.to_owned()))
                    .ok_or_else(|| format!("{} is not a string", self.at(key)))
            })
            .transpose()
    }

    fn bool(&self, key: &str, default: bool) -> Result<bool, String> {
        self.get(key).map_or(Ok(default), |v| {
            v.as_bool()
                .ok_or_else(|| format!("{} is not a boolean", self.at(key)))
        })
    }

    fn u32(&self, key: &str) -> Result<u32, String> {
        self.get(key)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("{} is not a 32-bit count", self.at(key)))
    }

    fn strs(&self, key: &str) -> Result<&'static [&'static str], String> {
        let Some(value) = self.get(key) else {
            return Ok(&[]);
        };
        let items = value
            .as_array()
            .ok_or_else(|| format!("{} is not a list", self.at(key)))?;
        items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(|s| leak(s.to_owned()))
                    .ok_or_else(|| format!("{} holds a non-string", self.at(key)))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(leak_slice)
    }

    fn list<T>(
        &self,
        key: &str,
        each: impl Fn(Obj<'a>) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let Some(value) = self.get(key) else {
            return Ok(Vec::new());
        };
        let items = value
            .as_array()
            .ok_or_else(|| format!("{} is not a list", self.at(key)))?;
        items
            .iter()
            .enumerate()
            .map(|(i, item)| each(Obj::of(item, format!("{}[{i}]", self.at(key)))?))
            .collect()
    }

    fn obj(&self, key: &str) -> Result<Option<Obj<'a>>, String> {
        self.get(key).map(|v| Obj::of(v, self.at(key))).transpose()
    }

    fn word(&self, key: &str, default: Option<&str>) -> Result<String, String> {
        match self.get(key) {
            None => default
                .map(str::to_owned)
                .ok_or_else(|| format!("{} is missing", self.at(key))),
            Some(v) => v
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("{} is not a string", self.at(key))),
        }
    }

    fn unknown(&self, key: &str, word: &str) -> String {
        format!(
            "{} is {word:?}, which this library does not know",
            self.at(key)
        )
    }
}

fn spec_from(value: &Value) -> Result<FamilySpec, String> {
    let root = Obj::of(value, "")?;
    let name = root.str("name")?;
    let matches = root.list("matches", |m| {
        Ok(Match {
            name: m.opt_str("name")?.unwrap_or(name),
            all: m.strs("all")?,
            any: m.strs("any")?,
            none: m.strs("none")?,
            repo_prefix: m.strs("repo_prefix")?,
            repo_any: m.strs("repo_any")?,
            repo_none: m.strs("repo_none")?,
        })
    })?;
    let tables = root.obj("tables")?.ok_or("tables is missing")?;
    let templates = root.list("templates", |t| {
        let source = t.str("source")?;
        Ok(TemplateSpec {
            label: t.str("label")?,
            sha256: leak(super::spec::sha256_hex(source.as_bytes())),
            source: Some(source),
            reasoning: t
                .obj("reasoning")?
                .map(|r| reasoning_from(&r))
                .transpose()?,
        })
    })?;
    let segmenter = root.obj("segmenter")?.ok_or("segmenter is missing")?;
    let specials = root.obj("specials")?;
    let preserved = root.obj("preserved")?;
    let spec = FamilySpec {
        name,
        matches: leak_slice(matches),
        artifact: Artifact {
            name: tables.str("name")?,
            recipe: recipe_from(&tables)?,
        },
        normalizer: match root.word("normalizer", Some("none"))?.as_str() {
            "none" => Normalizer::None,
            "nfc" => Normalizer::Nfc,
            "metaspace" => Normalizer::Metaspace,
            other => return Err(root.unknown("normalizer", other)),
        },
        segmenter: match segmenter.word("scheme", None)?.as_str() {
            "words" => SegmenterSpec::Words,
            scheme => SegmenterSpec::Scheme {
                scheme: scheme_named(scheme).ok_or_else(|| segmenter.unknown("scheme", scheme))?,
                pattern: segmenter.str("pattern")?,
            },
        },
        engine: match root.word("engine", Some("backtracking"))?.as_str() {
            "backtracking" => EngineSpec::Backtracking,
            "applicative_bytes" => EngineSpec::Applicative(PiecePath::Bytes),
            "applicative_chars" => EngineSpec::Applicative(PiecePath::Chars),
            other => return Err(root.unknown("engine", other)),
        },
        decoder: match root.word("decoder", Some("raw"))?.as_str() {
            "raw" => Decoder::RAW,
            "sentencepiece" => Decoder::SENTENCEPIECE,
            other => return Err(root.unknown("decoder", other)),
        },
        specials: SpecialsSpec {
            source: match specials
                .as_ref()
                .map_or(Ok("all".to_owned()), |s| s.word("source", Some("all")))?
                .as_str()
            {
                "all" => SpecialsSource::All,
                "marked_special" => SpecialsSource::MarkedSpecial,
                other => return Err(root.unknown("specials.source", other)),
            },
            overrides: &[],
        },
        preserved: match preserved {
            None => Preserve::NOTHING,
            Some(p) => Preserve {
                non_special: p.bool("non_special", false)?,
                containing: p.strs("containing")?,
                named: p.strs("named")?,
                ids: {
                    let ids = p
                        .get("ids")
                        .and_then(Value::as_array)
                        .map(|ids| {
                            ids.iter()
                                .map(|id| {
                                    id.as_u64()
                                        .and_then(|n| u32::try_from(n).ok())
                                        .ok_or("preserved.ids holds a non-id")
                                })
                                .collect::<Result<Vec<u32>, _>>()
                        })
                        .transpose()?
                        .unwrap_or_default();
                    leak_slice(ids)
                },
            },
        },
        templates: leak_slice(templates),
        reasoning: root
            .obj("reasoning")?
            .map(|r| reasoning_from(&r))
            .transpose()?
            .unwrap_or(ReasoningSpec::NONE),
        extra_roles: root.strs("extra_roles")?,
        prompt_bos: root.opt_str("prompt_bos")?,
        publishes_vocabulary: root.bool("publishes_vocabulary", false)?,
        chat: root
            .obj("chat")?
            .map(|c| chat_from(&c, name))
            .transpose()?
            .map(|chat| &*Box::leak(Box::new(chat))),
        lazy: Lazy::new(),
    };
    if let Some(chat) = spec.chat {
        for flavor in chat.flavors {
            if !spec.templates.iter().any(|t| t.label == flavor.label) {
                return Err(format!(
                    "chat flavor {:?} names no template of {name}",
                    flavor.label
                ));
            }
        }
    }
    Ok(spec)
}

fn scheme_named(name: &str) -> Option<Scheme> {
    Some(match name {
        "o200k" => Scheme::O200K,
        "tekken" => Scheme::TEKKEN,
        "lightning" => Scheme::LIGHTNING,
        "kimi" => Scheme::KIMI,
        "qwen35" => Scheme::QWEN35,
        "llama3" => Scheme::LLAMA3,
        "qwen2" => Scheme::QWEN2,
        "deepseek_v3" => Scheme::DEEPSEEK_V3,
        _ => return None,
    })
}

fn recipe_from(tables: &Obj<'_>) -> Result<Recipe, String> {
    let vocab = match tables.word("vocab", None)?.as_str() {
        "ranks" => VocabRecipe::Ranks,
        "converted_ranks" => VocabRecipe::ConvertedRanks,
        "rank_file" => VocabRecipe::RankFile(tables.str("rank_file")?),
        "tokenizer_json_bytes" => VocabRecipe::TokenizerJson(PiecePath::Bytes),
        "tokenizer_json_chars" => VocabRecipe::TokenizerJson(PiecePath::Chars),
        other => return Err(tables.unknown("vocab", other)),
    };
    let added = match tables.word("added", Some("tokenizer_json"))?.as_str() {
        "tokenizer_json" => AddedRecipe::TokenizerJson,
        "tokenizer_json_special" => AddedRecipe::TokenizerJsonSpecial,
        "tokenizer_config" => AddedRecipe::TokenizerConfig,
        "tokenizer_config_with_reserved" => AddedRecipe::TokenizerConfigWithReserved {
            count: tables.u32("reserved")?,
        },
        other => return Err(tables.unknown("added", other)),
    };
    Ok(Recipe { vocab, added })
}

fn reasoning_from(r: &Obj<'_>) -> Result<ReasoningSpec, String> {
    let toggle = match r.obj("toggle")? {
        None => Toggle::None,
        Some(t) => match t.word("kind", None)?.as_str() {
            "none" => Toggle::None,
            "flag" => Toggle::Flag {
                key: t.str("key")?,
                default: t.bool("default", false)?,
            },
            "truthy" => Toggle::Truthy {
                key: t.str("key")?,
                default: t.bool("default", false)?,
            },
            "either" => Toggle::Either {
                key: t.str("key")?,
                default: t.bool("default", false)?,
                ignored: t.strs("ignored")?,
            },
            "mode" => Toggle::Mode {
                key: t.str("key")?,
                on: t.str("on")?,
                off: t.str("off")?,
                default: t.str("default")?,
            },
            "suffix" => Toggle::Suffix {
                key: t.str("key")?,
                on: t.str("on")?,
                off: t.str("off")?,
                default: t.str("default")?,
                suffix_on: t.str("suffix_on")?,
                suffix_off: t.str("suffix_off")?,
            },
            other => return Err(t.unknown("kind", other)),
        },
    };
    let effort = match r.obj("effort")? {
        None => EffortContract::None,
        Some(e) => match e.word("kind", None)?.as_str() {
            "none" => EffortContract::None,
            "verbatim" => EffortContract::Verbatim,
            "words" => EffortContract::Words(e.strs("words")?),
            "scale" => {
                let map = e
                    .obj("map")?
                    .ok_or_else(|| format!("{} is missing", e.at("map")))?;
                EffortContract::Scale(EffortScale {
                    key: e.str("key")?,
                    ladder: e.strs("ladder")?,
                    default: e.str("default")?,
                    rejects_unknown: e.bool("rejects_unknown", false)?,
                    refuses_none: e.bool("refuses_none", false)?,
                    map: EffortMap {
                        minimal: map.str("minimal")?,
                        low: map.str("low")?,
                        medium: map.str("medium")?,
                        high: map.str("high")?,
                        xhigh: map.str("xhigh")?,
                    },
                })
            }
            other => return Err(e.unknown("kind", other)),
        },
    };
    Ok(ReasoningSpec {
        toggle,
        accepts: r.strs("accepts")?,
        effort,
    })
}

fn kwarg_defaults_from(o: &Obj<'_>) -> Result<&'static [KwargDefault], String> {
    o.list("kwarg_defaults", |d| {
        Ok(KwargDefault {
            key: d.str("key")?,
            value: d.bool("value", false)?,
            effect: match d.word("effect", None)?.as_str() {
                "keeps_earlier_reasoning" => DefaultEffect::KeepsEarlierReasoning,
                other => return Err(d.unknown("effect", other)),
            },
        })
    })
    .map(leak_slice)
}

fn chat_from(c: &Obj<'_>, family: &'static str) -> Result<ChatSpec, String> {
    let flavors = c.list("flavors", |f| {
        let rule = f.obj("when")?;
        Ok(ChatFlavor {
            label: f.str("label")?,
            rule: match rule {
                None => FlavorRule::ANY,
                Some(r) => FlavorRule {
                    repo_tokens: r.strs("repo_tokens")?,
                    contains: r.strs("contains")?,
                    repo_prefix: r.strs("repo_prefix")?,
                },
            },
            filters: f
                .strs("filters")?
                .iter()
                .map(|filter| match *filter {
                    "python_string" => Ok(Filter::PythonString),
                    other => Err(f.unknown("filters", other)),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(leak_slice)?,
            kwarg_defaults: kwarg_defaults_from(&f)?,
        })
    })?;
    if flavors.is_empty() {
        return Err(format!("{} lists no flavors", c.at("flavors")));
    }
    let patches = c.list("patches", |p| {
        Ok(match p.word("kind", None)?.as_str() {
            "insert_before" => TemplatePatch::InsertBefore {
                anchor: p.str("anchor")?,
                text: p.str("text")?,
                requires: p.strs("requires")?,
                unless: p.strs("unless")?,
            },
            "replace_all" => TemplatePatch::ReplaceAll {
                find: p.str("find")?,
                with: p.str("with")?,
                required: p.bool("required", false)?,
            },
            "reopen_turn_after_tool_text" => {
                TemplatePatch::Builtin(BuiltinPatch::ReopenTurnAfterToolText)
            }
            "linear_tool_results" => TemplatePatch::Builtin(BuiltinPatch::LinearToolResults),
            "unwrap_generation_blocks" => {
                TemplatePatch::Builtin(BuiltinPatch::UnwrapGenerationBlocks)
            }
            other => return Err(p.unknown("kind", other)),
        })
    })?;
    let role_aliases = match c.obj("role_aliases")? {
        None => Vec::new(),
        Some(aliases) => aliases
            .map
            .iter()
            .map(|(from, to)| {
                to.as_str()
                    .map(|to| (leak(from.clone()), leak(to.to_owned())))
                    .ok_or_else(|| format!("{} holds a non-string", aliases.at(from)))
            })
            .collect::<Result<_, _>>()?,
    };
    let context = match c.obj("context")? {
        None => Vec::new(),
        Some(context) => context
            .map
            .iter()
            .map(|(key, value)| {
                value
                    .as_str()
                    .map(|v| (leak(key.clone()), leak(v.to_owned())))
                    .ok_or_else(|| format!("{} holds a non-string", context.at(key)))
            })
            .collect::<Result<_, _>>()?,
    };
    let candidates = c.list("checkpoint_candidates", |cand| {
        Ok(Candidate {
            label: cand.str("label")?,
            reasoning: cand
                .obj("reasoning")?
                .map(|r| reasoning_from(&r))
                .transpose()?
                .unwrap_or(ReasoningSpec::NONE),
            defaults: kwarg_defaults_from(&cand)?,
        })
    })?;
    Ok(ChatSpec {
        encoder: c.opt_str("encoder")?.unwrap_or(family),
        flavors: leak_slice(flavors),
        environment: match c.word("environment", Some("reference"))?.as_str() {
            "reference" => Environment::Reference,
            "reference_with_python_strip" => Environment::ReferenceWithPythonStrip,
            other => return Err(c.unknown("environment", other)),
        },
        patches: leak_slice(patches),
        role_aliases: leak_slice(role_aliases),
        orders_tool_results: c.bool("orders_tool_results", false)?,
        tools: match c.word("tools", Some("none_when_empty"))?.as_str() {
            "as_given" => ToolsArg::AsGiven,
            "none_when_empty" => ToolsArg::NoneWhenEmpty,
            "empty_list" => ToolsArg::EmptyList,
            other => return Err(c.unknown("tools", other)),
        },
        tool_transform: match c.opt_str("tool_transform")? {
            None => None,
            Some("vllm_function_definition") => Some(ToolTransform::VllmFunctionDefinition),
            Some(other) => return Err(c.unknown("tool_transform", other)),
        },
        kwargs_transform: match c.opt_str("kwargs_transform")? {
            None => None,
            Some("hy4_effort") => Some(KwargsTransform::Hy4Effort),
            Some(other) => return Err(c.unknown("kwargs_transform", other)),
        },
        context: leak_slice(context),
        renders_parts: c.bool("renders_parts", false)?,
        hoisted_roles: c.strs("hoisted_roles")?,
        decomposes: c.bool("decomposes", false)?,
        caches_segments: c.bool("caches_segments", true)?,
        defers_on_divergence: c.bool("defers_on_divergence", false)?,
        takes_checkpoint_template: c.bool("takes_checkpoint_template", true)?,
        checkpoint_candidates: leak_slice(candidates),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(name: &str) -> String {
        serde_json::json!({
            "name": name,
            "matches": [{"all": [name]}],
            "tables": {"name": name, "vocab": "ranks", "added": "tokenizer_json"},
            "normalizer": "nfc",
            "segmenter": {"scheme": "o200k", "pattern": "\\s+|\\S+"},
            "preserved": {"non_special": true},
            "templates": [
                {"label": "a", "source": "{{ messages[0]['content'] }}"},
                {"label": "b", "source": "B", "reasoning": {
                    "toggle": {"kind": "suffix", "key": "thinking_mode", "on": "enabled",
                               "off": "disabled", "default": "adaptive",
                               "suffix_on": "<think>", "suffix_off": "</think>"},
                    "accepts": ["thinking"],
                    "effort": {"kind": "words", "words": ["low", "high"]}
                }}
            ],
            "reasoning": {"toggle": {"kind": "mode", "key": "thinking_mode", "on": "enabled",
                                     "off": "disabled", "default": "adaptive"}},
            "extra_roles": ["root"],
            "prompt_bos": "<s>",
            "publishes_vocabulary": true,
            "chat": {
                "flavors": [
                    {"label": "b", "when": {"repo_tokens": ["b"]}},
                    {"label": "a"}
                ],
                "patches": [{"kind": "insert_before", "anchor": "x", "text": "y",
                             "requires": ["m"], "unless": ["n"]}],
                "tools": "empty_list",
                "hoisted_roles": ["system", "root"],
                "decomposes": true,
                "defers_on_divergence": true,
                "checkpoint_candidates": [{"label": name}]
            }
        })
        .to_string()
    }

    #[test]
    fn a_descriptor_registers_once_and_detects() {
        let json = descriptor("descriptor-test-a");
        let spec = register_json(&json, None).expect("registers");
        assert_eq!(spec.name, "descriptor-test-a");
        assert_eq!(spec.normalizer, Normalizer::Nfc);
        assert_eq!(spec.extra_roles, ["root"]);
        assert_eq!(spec.prompt_bos, Some("<s>"));
        assert!(spec.publishes_vocabulary);
        let chat = spec.chat.expect("a chat spec");
        assert_eq!(chat.encoder, "descriptor-test-a");
        assert_eq!(chat.flavor("org/model-b").label, "b");
        assert_eq!(chat.flavor("org/model").label, "a");
        assert_eq!(chat.tools, ToolsArg::EmptyList);
        assert!(matches!(
            spec.reasoning_for("b").toggle,
            Toggle::Suffix {
                suffix_on: "<think>",
                ..
            }
        ));
        assert!(std::ptr::eq(
            register_json(&json, None).expect("the same descriptor again"),
            spec
        ));
        assert!(is_registered(spec));
        assert!(descriptor_of(spec).is_some());
        let detected = FamilySpec::detect("org/descriptor-test-a-mxfp8").expect("detects");
        assert!(std::ptr::eq(detected.0, spec));
    }

    #[test]
    fn a_changed_descriptor_or_a_built_in_name_is_refused() {
        let json = descriptor("descriptor-test-b");
        register_json(&json, None).expect("registers");
        let changed = json.replace("\"nfc\"", "\"none\"");
        assert!(register_json(&changed, None).is_err());
        let builtin = descriptor("llama3");
        assert!(
            register_json(&builtin, None)
                .expect_err("a built-in name")
                .contains("built-in")
        );
    }

    #[test]
    fn a_descriptor_saying_what_a_spec_cannot_is_refused() {
        let json = descriptor("descriptor-test-c").replace("o200k", "unheard-of");
        let error = register_json(&json, None).expect_err("an unknown scheme");
        assert!(error.contains("segmenter.scheme"), "{error}");
        let mut value: Value =
            serde_json::from_str(&descriptor("descriptor-test-d")).expect("json");
        value["chat"]["flavors"][0]["label"] = "c".into();
        let error = register_json(&value.to_string(), None).expect_err("an unknown template");
        assert!(error.contains("names no template"), "{error}");
    }

    #[test]
    fn template_files_are_read_beside_the_descriptor() {
        let dir = std::env::temp_dir().join(format!("descriptor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        std::fs::write(dir.join("a.jinja"), "from a file").expect("writes");
        let mut value: Value =
            serde_json::from_str(&descriptor("descriptor-test-e")).expect("json");
        value["templates"][0] = serde_json::json!({"label": "a", "file": "a.jinja"});
        let path = dir.join("family.json");
        std::fs::write(&path, value.to_string()).expect("writes");
        let spec = register_file(&path).expect("registers");
        let template = spec.template_spec("a");
        assert_eq!(template.source, Some("from a file"));
        assert!(template.matches("from a file"));
        let inlined: Value =
            serde_json::from_str(descriptor_of(spec).expect("a descriptor")).expect("json");
        assert_eq!(inlined["templates"][0]["source"], "from a file");
    }
}
