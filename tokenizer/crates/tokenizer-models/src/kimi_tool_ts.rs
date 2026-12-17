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
//! JSON Schema rendered as the TypeScript-style tool declaration the Kimi
//! checkpoints put in their `tool_declare` message.
//!
//! `tokenization_kimi.py` does not render tools from its Jinja template: it
//! deep-sorts them, runs `tool_declaration_ts.encode_tools_to_typescript_style`
//! and hands the result to the template as `tools_ts_str`. This ports that
//! module for K2.5, K2.6 and K2.7; only K2.5's checkpoint is cached here, so the
//! other two are unverified against their own templates.
//!
//! The reference *raises* on a schema it cannot express and `apply_chat_template`
//! falls back to the template's raw JSON branch. [`Unrenderable`] is that raise,
//! so the caller takes the same branch instead of inventing a rendering.

use std::borrow::Cow;

use serde_json::{Map, Value};

use crate::{
    kimi_common::deep_sort_dict,
    python::{python_repr, python_str, python_truthy},
    universal::json_dumps,
};

const INDENT: &str = "  ";

/// A schema the reference refuses to render, which sends the caller to the
/// template's JSON branch.
struct Unrenderable;

type Rendered<T> = Result<T, Unrenderable>;

/// The `tool_declare` body for a non-empty `tools`: the TypeScript declaration,
/// or the tools as compact JSON, which is the branch the template takes whenever
/// `tools_ts_str` is falsy (an empty render, or a schema the renderer refused).
pub(crate) fn tool_declaration_body(tools: &[Value]) -> String {
    // Sorted once as `apply_chat_template` does, so nothing below re-sorts.
    let tools = Value::Array(tools.iter().map(deep_sort_dict).collect());
    let rendered = tools_to_typescript(tools.as_array().expect("just built an array"));
    match rendered {
        Ok(ts) if !ts.is_empty() => ts,
        _ => json_dumps(&tools, ",", ":"),
    }
}

/// The TypeScript declaration, empty where the reference produces none at all
/// (no tools, or none of them a function).
fn tools_to_typescript(tools: &[Value]) -> Rendered<String> {
    let mut functions = Vec::new();
    for tool in tools {
        let tool = tool.as_object().ok_or(Unrenderable)?;
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        match tool.get("function") {
            Some(Value::Object(f)) if !f.is_empty() => functions.push(function_to_typescript(f)?),
            // A falsy `function` is skipped whatever it is; a truthy one that is
            // not a mapping is walked into and dies.
            Some(f) if python_truthy(f) => return Err(Unrenderable),
            _ => {}
        }
    }
    if functions.is_empty() {
        return Ok(String::new());
    }
    Ok(format!(
        "# Tools\n\n## functions\nnamespace functions {{\n{}\n}}\n",
        functions.join("\n")
    ))
}

fn function_to_typescript(function: &Map<String, Value>) -> Rendered<String> {
    let mut registry = Registry::default();
    let root = match function.get("parameters") {
        Some(Value::Object(p)) => ObjectTy::parse(p, &mut registry)?,
        // `function.get("parameters") or {}`: every falsy spelling is an empty
        // schema, and a truthy non-mapping is walked into and dies.
        Some(p) if python_truthy(p) => return Err(Unrenderable),
        _ => ObjectTy::default(),
    };

    // Root interface and signature are both decided before the definitions
    // render, so a `$ref: "#"` reachable only from a definition names nothing.
    let self_referential = registry.has_self_ref;
    let mut parts = Vec::new();
    if self_referential {
        let fields = join_fields(&root.render_declared_fields(INDENT)?);
        parts.push(format!("interface parameters {{{fields}}}"));
    }
    // A definition parsed here may register further definitions, which the
    // reference does not go back for: it iterates a copy taken now.
    let definitions = registry.definitions.clone();
    for (name, schema) in definitions {
        let body = Ty::parse(schema, &mut registry)?.render("")?;
        // A non-mapping definition has no `.get` to read a description off,
        // which is where the reference gives up on it.
        let schema = schema.as_object().ok_or(Unrenderable)?;
        let description = match comment_block(schema.get("description"), "")? {
            Some(block) => format!("{block}\n"),
            None => String::new(),
        };
        parts.push(format!("{description}interface {name} {body}"));
    }

    let signature = if self_referential {
        format!("type {} = (_: parameters) => any;", function_name(function))
    } else {
        format!(
            "type {} = (_: {}) => any;",
            function_name(function),
            root.render("")?
        )
    };
    if let Some(description) = comment_block(function.get("description"), "")? {
        parts.push(description);
    }
    parts.push(signature);
    Ok(parts.join("\n"))
}

/// `function.get("name", "function")`, interpolated: a non-string name still
/// names the type, spelled as `str` would spell it.
fn function_name(function: &Map<String, Value>) -> Cow<'_, str> {
    match function.get("name") {
        Some(name) => python_str(name),
        None => Cow::Borrowed("function"),
    }
}

#[derive(Default)]
struct Registry<'a> {
    definitions: Vec<(&'a str, &'a Value)>,
    has_self_ref: bool,
}

impl<'a> Registry<'a> {
    fn register(&mut self, defs: &'a Map<String, Value>) {
        for (name, schema) in defs {
            let name = name.as_str();
            match self.definitions.iter_mut().find(|(n, _)| *n == name) {
                Some(slot) => slot.1 = schema,
                None => self.definitions.push((name, schema)),
            }
        }
    }

    fn resolve(&mut self, reference: &'a str) -> Rendered<&'a str> {
        if reference == "#" {
            self.has_self_ref = true;
            return Ok("parameters");
        }
        // The prefix is what the reference tests, but the name it looks up is
        // the last path segment, so a deeper pointer keys on its tail.
        let name = reference.strip_prefix("#/$defs/").ok_or(Unrenderable)?;
        let name = name.rsplit('/').next().unwrap_or(name);
        if !self.definitions.iter().any(|(n, _)| *n == name) {
            return Err(Unrenderable);
        }
        Ok(name)
    }
}

/// A description as comment lines, or `None` where the reference's
/// `if description:` leaves it out. A truthy non-string raises, as `.split` would.
fn comment_block(description: Option<&Value>, indent: &str) -> Rendered<Option<String>> {
    let Some(description) = description.filter(|d| python_truthy(d)) else {
        return Ok(None);
    };
    Ok(Some(
        description
            .as_str()
            .ok_or(Unrenderable)?
            .split('\n')
            .map(|line| {
                if line.is_empty() {
                    String::new()
                } else {
                    format!("{indent}// {line}")
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    ))
}

/// A parsed type and the schema it came from: the reference's `_BaseType` reads
/// a description off every type whatever its kind, and only the constraints
/// alongside depend on that kind. A bool schema has no map to read.
struct Ty<'a> {
    schema: Option<&'a Map<String, Value>>,
    kind: TyKind<'a>,
}

enum TyKind<'a> {
    Scalar(&'a str),
    Object(ObjectTy<'a>),
    Array(Box<Ty<'a>>),
    Enum(&'a [Value]),
    AnyOf(Vec<Ty<'a>>),
    Union(Vec<&'static str>),
    Ref(&'a str),
}

impl<'a> Ty<'a> {
    fn parse(schema: &'a Value, registry: &mut Registry<'a>) -> Rendered<Self> {
        let schema = match schema {
            Value::Bool(true) => return Ok(Self::any()),
            // The reference warns and substitutes `null` for a `false` schema.
            Value::Bool(false) => return Ok(Self::bare(TyKind::Scalar("null"))),
            Value::Object(map) => map,
            _ => return Err(Unrenderable),
        };
        Ok(Self {
            kind: TyKind::parse(schema, registry)?,
            schema: Some(schema),
        })
    }

    fn any() -> Self {
        Self::bare(TyKind::Scalar("any"))
    }

    fn bare(kind: TyKind<'a>) -> Self {
        Self { schema: None, kind }
    }

    /// The comment lines above a field. Lazily fallible: the reference splits the
    /// description only here, so a non-string one never raises on an unrendered type.
    fn render_doc(&self, indent: &str) -> Rendered<String> {
        let mut out = String::new();
        let Some(schema) = self.schema else {
            return Ok(out);
        };
        if let Some(block) = comment_block(schema.get("description"), indent)? {
            out.push_str(&block);
            out.push('\n');
        }
        // Each `constraint_keys` list is already in the reference's sort order.
        let constraints: Vec<String> = self
            .kind
            .constraint_keys()
            .iter()
            .filter_map(|k| Some(format!("{k}: {}", python_str(schema.get(*k)?))))
            .collect();
        if !constraints.is_empty() {
            out.push_str(&format!("{indent}// {}\n", constraints.join(", ")));
        }
        Ok(out)
    }

    fn render(&self, indent: &str) -> Rendered<String> {
        Ok(match &self.kind {
            TyKind::Scalar("integer") => "number".to_string(),
            TyKind::Scalar(name) => (*name).to_string(),
            TyKind::Object(o) => o.render(indent)?,
            TyKind::Array(item) => {
                let nested = nest(indent);
                let item_doc = item.render_doc(&nested)?;
                if item_doc.is_empty() {
                    // Not `nested`: the reference re-uses the array's own indent
                    // when the item needs no comment above it.
                    format!("Array<{}>", item.render(indent)?)
                } else {
                    format!(
                        "Array<\n{item_doc}{nested}{}\n{indent}>",
                        item.render(&nested)?
                    )
                }
            }
            TyKind::Enum(values) => values
                .iter()
                .map(|v| match v {
                    // The reference quotes a member itself rather than going
                    // through `repr`, so the quotes are `"` and unescaped.
                    Value::String(s) => format!("\"{s}\""),
                    _ => python_str(v).into_owned(),
                })
                .collect::<Vec<_>>()
                .join(" | "),
            TyKind::AnyOf(types) => types
                .iter()
                .map(|t| t.render(indent))
                .collect::<Rendered<Vec<_>>>()?
                .join(" | "),
            TyKind::Union(names) => names.join(" | "),
            TyKind::Ref(name) => (*name).to_string(),
        })
    }
}

impl<'a> TyKind<'a> {
    fn parse(schema: &'a Map<String, Value>, registry: &mut Registry<'a>) -> Rendered<Self> {
        if let Some(reference) = schema.get("$ref") {
            let reference = reference.as_str().ok_or(Unrenderable)?;
            return Ok(Self::Ref(registry.resolve(reference)?));
        }
        if let Some(any_of) = schema.get("anyOf") {
            let any_of = any_of.as_array().ok_or(Unrenderable)?;
            return Ok(Self::AnyOf(
                any_of
                    .iter()
                    .map(|t| Ty::parse(t, registry))
                    .collect::<Rendered<_>>()?,
            ));
        }
        if let Some(values) = schema.get("enum") {
            return Self::parse_enum(schema, values);
        }
        if let Some(ty) = schema.get("type") {
            return match ty {
                Value::Array(names) => Self::parse_union(names),
                Value::String(name) if name == "object" => {
                    Ok(Self::Object(ObjectTy::parse(schema, registry)?))
                }
                Value::String(name) if name == "array" => {
                    Ok(Self::Array(Box::new(match schema.get("items") {
                        Some(items) if python_truthy(items) => Ty::parse(items, registry)?,
                        _ => Ty::any(),
                    })))
                }
                Value::String(name) => Ok(Self::Scalar(name)),
                _ => Err(Unrenderable),
            };
        }
        if schema.is_empty() {
            return Ok(Self::Scalar("any"));
        }
        Err(Unrenderable)
    }

    fn constraint_keys(&self) -> &'static [&'static str] {
        match self {
            Self::Scalar("string") => &["maxLength", "minLength", "pattern"],
            Self::Scalar("number" | "integer") => &["maximum", "minimum"],
            Self::Array(_) => &["maxItems", "minItems"],
            _ => &[],
        }
    }

    /// A value contradicting a declared `type` is one of the reference's raises.
    fn parse_enum(schema: &'a Map<String, Value>, values: &'a Value) -> Rendered<Self> {
        let values = values.as_array().ok_or(Unrenderable)?;
        if let Some(declared) = schema.get("type") {
            let declared = match declared {
                Value::String(s) => s.as_str(),
                // A two-name union is accepted only as "T or null".
                Value::Array(names) => match names.as_slice() {
                    [one] => one.as_str().ok_or(Unrenderable)?,
                    [a, b] if a.as_str() == Some("null") => b.as_str().ok_or(Unrenderable)?,
                    [a, b] if b.as_str() == Some("null") => a.as_str().ok_or(Unrenderable)?,
                    _ => return Err(Unrenderable),
                },
                _ => return Err(Unrenderable),
            };
            for value in values {
                // Python's bool is an int, so a boolean satisfies the numeric
                // checks the reference writes with `isinstance`.
                let ok = match declared {
                    "string" => value.is_string(),
                    "number" => value.is_number() || value.is_boolean(),
                    "integer" => value.is_i64() || value.is_u64() || value.is_boolean(),
                    "boolean" => value.is_boolean(),
                    _ => true,
                };
                if !value.is_null() && !ok {
                    return Err(Unrenderable);
                }
            }
        }
        Ok(Self::Enum(values))
    }

    fn parse_union(names: &[Value]) -> Rendered<Self> {
        names
            .iter()
            .map(|name| match name.as_str() {
                Some("string") => Ok("string"),
                Some("number" | "integer") => Ok("number"),
                Some("boolean") => Ok("boolean"),
                Some("null") => Ok("null"),
                Some("object") => Ok("{}"),
                Some("array") => Ok("Array<any>"),
                _ => Err(Unrenderable),
            })
            .collect::<Rendered<Vec<_>>>()
            .map(Self::Union)
    }
}

#[derive(Default)]
struct ObjectTy<'a> {
    properties: Vec<Property<'a>>,
    additional: Option<AdditionalProperties<'a>>,
}

enum AdditionalProperties<'a> {
    Any,
    Never,
    Typed(Box<Ty<'a>>),
    /// Anything else, which the reference rejects only when it renders the
    /// object. So an object it never renders (a self-referential one, whose
    /// fields it takes directly) carries this without complaint.
    Invalid,
}

struct Property<'a> {
    name: &'a str,
    ty: Ty<'a>,
    optional: bool,
    default: Option<&'a Value>,
}

impl<'a> ObjectTy<'a> {
    fn parse(schema: &'a Map<String, Value>, registry: &mut Registry<'a>) -> Rendered<Self> {
        if schema.is_empty() {
            return Ok(Self::default());
        }
        if let Some(Value::Object(defs)) = schema.get("$defs") {
            registry.register(defs);
        }
        let additional = match schema.get("additionalProperties") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(true)) => Some(AdditionalProperties::Any),
            Some(Value::Bool(false)) => Some(AdditionalProperties::Never),
            Some(schema @ Value::Object(_)) => Some(AdditionalProperties::Typed(Box::new(
                Ty::parse(schema, registry)?,
            ))),
            Some(_) => Some(AdditionalProperties::Invalid),
        };
        let Some(Value::Object(props)) = schema.get("properties") else {
            return Ok(Self {
                additional,
                ..Self::default()
            });
        };
        let required = required_names(schema.get("required"))?;
        let properties = props
            .iter()
            .map(|(name, schema)| {
                Ok(Property {
                    name,
                    ty: Ty::parse(schema, registry)?,
                    optional: !required.contains(&Cow::Borrowed(name.as_str())),
                    default: schema.get("default").filter(|d| !d.is_null()),
                })
            })
            .collect::<Rendered<_>>()?;
        Ok(Self {
            properties,
            additional,
        })
    }

    /// Required fields first, each group alphabetical.
    fn render_sorted_fields(&self, indent: &str) -> Rendered<Vec<String>> {
        self.properties
            .iter()
            .filter(|p| !p.optional)
            .chain(self.properties.iter().filter(|p| p.optional))
            .map(|p| p.render(indent))
            .collect()
    }

    /// Declaration order, which is what a `$ref: "#"` interface gets: the reference
    /// builds that body off the parsed property list, bypassing the sort above.
    fn render_declared_fields(&self, indent: &str) -> Rendered<Vec<String>> {
        self.properties.iter().map(|p| p.render(indent)).collect()
    }

    fn render(&self, indent: &str) -> Rendered<String> {
        let nested = nest(indent);
        let mut lines = self.render_sorted_fields(&nested)?;
        if let Some(additional) = &self.additional {
            let ty = match additional {
                AdditionalProperties::Any => "any".to_string(),
                AdditionalProperties::Never => "never".to_string(),
                AdditionalProperties::Typed(ty) => ty.render(&nested)?,
                AdditionalProperties::Invalid => return Err(Unrenderable),
            };
            lines.push(format!("{nested}[k: string]: {ty}"));
        }
        if lines.is_empty() {
            return Ok("{}".to_string());
        }
        Ok(format!("{{{}{indent}}}", join_fields(&lines)))
    }
}

impl Property<'_> {
    fn render(&self, indent: &str) -> Rendered<String> {
        let mut out = self.ty.render_doc(indent)?;
        if let Some(default) = self.default {
            out.push_str(&format!(
                "{indent}// Default: {}\n",
                python_default(default)
            ));
        }
        let optional = if self.optional { "?" } else { "" };
        out.push_str(&format!(
            "{indent}{}{optional}: {}",
            self.name,
            self.ty.render(indent)?
        ));
        Ok(out)
    }
}

fn join_fields(lines: &[String]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    format!("\n{}\n", lines.join(",\n"))
}

fn nest(indent: &str) -> String {
    format!("{indent}{INDENT}")
}

/// The names `required` marks, as `set(required)` enumerates them: a list gives
/// its members, but a string gives its *characters* and a mapping its keys, and
/// anything else is a `TypeError` the caller renders JSON for instead.
fn required_names(required: Option<&Value>) -> Rendered<Vec<Cow<'_, str>>> {
    match required {
        None => Ok(Vec::new()),
        // A member `set` cannot hash is that same `TypeError`. The rest cannot
        // equal a property name, so only the strings survive.
        Some(Value::Array(names)) if names.iter().any(|n| n.is_array() || n.is_object()) => {
            Err(Unrenderable)
        }
        Some(Value::Array(names)) => Ok(names
            .iter()
            .filter_map(Value::as_str)
            .map(Cow::Borrowed)
            .collect()),
        Some(Value::String(s)) => Ok(s.chars().map(|c| Cow::Owned(c.to_string())).collect()),
        Some(Value::Object(map)) => Ok(map.keys().map(|k| Cow::Borrowed(k.as_str())).collect()),
        Some(_) => Err(Unrenderable),
    }
}

/// `repr()` for a number or bool (`json.dumps` would spell those `true`/`3.0`),
/// `json.dumps(..., ensure_ascii=False)` for everything else.
fn python_default(value: &Value) -> String {
    match value {
        Value::Bool(_) | Value::Number(_) => python_repr(value),
        _ => json_dumps(value, ", ", ": "),
    }
}
