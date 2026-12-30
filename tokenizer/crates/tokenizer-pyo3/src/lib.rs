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
//! PyO3 bindings for the fast tokenizer.
//!
//! Each Rust encoder family in `tokenizer-models` gets a `#[pyclass]` wrapper
//! here. Messages and tools are accepted as Python lists of dicts (deserialized
//! through serde from `pyo3::Bound<PyAny>` -> `serde_json::Value` -> per-family
//! `Message`). Returned token IDs are plain `Vec<u32>` -> Python `list[int]`.
//!
//! This is the minimum API needed by MAX (MODELS-1468). The lower-level
//! `MessageRef` zero-alloc path and per-family stats are intentionally omitted;
//! they can be added when a caller needs them.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread,
};

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyAny, PyBytes},
};
use serde_json::Value;
use tokenizer_models::{
    cache::{Config, default_cache_memory_limit},
    deepseek_v3, deepseek_v41,
    dispatch::{
        self, ArtifactTokenizer, BuildMode, ChatEncodeError, Family, FamilyTokenizer, for_model,
    },
    glm5,
    incremental::StreamDecode,
    kimi_k2, kimi_k3, kimi_k25, llama3, template, universal,
};

/// Convert a Python object (typically a list/dict of JSON-ish primitives) to
/// a `serde_json::Value` by routing through the stdlib `json` module, which
/// avoids a dependency on `pythonize`.
fn pyany_to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    parse_json(&json_dumps(obj)?)
}

fn json_dumps(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    obj.py()
        .import("json")?
        .call_method1("dumps", (obj,))?
        .extract()
}

fn parse_json(s: &str) -> PyResult<Value> {
    serde_json::from_str(s)
        .map_err(|e| PyValueError::new_err(format!("could not convert to JSON value: {e}")))
}

fn messages_from_py<M>(messages: &Bound<'_, PyAny>) -> PyResult<Vec<M>>
where
    M: serde::de::DeserializeOwned,
{
    let value = pyany_to_value(messages)?;
    let array = value
        .as_array()
        .ok_or_else(|| PyValueError::new_err("messages must be a list of dicts"))?;
    array
        .iter()
        .map(|v| {
            serde_json::from_value(v.clone())
                .map_err(|e| PyValueError::new_err(format!("invalid message: {e}")))
        })
        .collect()
}

fn tools_from_py(tools: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<Value>>> {
    let Some(obj) = tools else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let value = pyany_to_value(obj)?;
    match value {
        Value::Array(array) => Ok(Some(array)),
        _ => Err(PyValueError::new_err("tools must be a list or None")),
    }
}

fn kwargs_from_py(
    kwargs: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<serde_json::Map<String, Value>>> {
    let Some(obj) = kwargs else { return Ok(None) };
    if obj.is_none() {
        return Ok(None);
    }
    let v = pyany_to_value(obj)?;
    let map = v
        .as_object()
        .ok_or_else(|| PyValueError::new_err("kwargs must be a dict or None"))?;
    Ok(Some(map.clone()))
}

#[pyclass(name = "KimiK2Encoder", module = "max.serve.fast_tokenizer")]
struct PyKimiK2Encoder {
    inner: kimi_k2::KimiK2,
}

#[pymethods]
impl PyKimiK2Encoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::KimiK2)?;
        Ok(Self {
            inner: kimi_k2::KimiK2::new(),
        })
    }

    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<kimi_k2::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        self.inner
            .encode_messages(&msgs, tools_vec.as_deref(), add_generation_prompt)
            .map_err(|e| PyRuntimeError::new_err(format!("encode failed: {e:?}")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

#[pyclass(name = "KimiK25Encoder", module = "max.serve.fast_tokenizer")]
struct PyKimiK25Encoder {
    inner: kimi_k25::KimiK25,
}

#[pymethods]
impl PyKimiK25Encoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::KimiK25)?;
        Ok(Self {
            inner: kimi_k25::KimiK25::new(),
        })
    }

    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, thinking = false))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        thinking: bool,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<kimi_k25::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        self.inner
            .encode_messages(&msgs, tools_vec.as_deref(), add_generation_prompt, thinking)
            .map_err(|e| PyRuntimeError::new_err(format!("encode failed: {e:?}")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

#[pyclass(name = "KimiK27Encoder", module = "max.serve.fast_tokenizer")]
struct PyKimiK27Encoder {
    inner: kimi_k25::KimiK27,
}

#[pymethods]
impl PyKimiK27Encoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::KimiK27)?;
        Ok(Self {
            inner: kimi_k25::KimiK27::new(),
        })
    }

    // K2.7 has no `thinking` gate, so (unlike KimiK25Encoder) no `thinking` arg.
    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<kimi_k25::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        self.inner
            .encode_messages(&msgs, tools_vec.as_deref(), add_generation_prompt)
            .map_err(|e| PyRuntimeError::new_err(format!("encode failed: {e:?}")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

#[pyclass(name = "KimiK3Encoder", module = "max.serve.fast_tokenizer")]
struct PyKimiK3Encoder {
    inner: kimi_k3::KimiK3,
}

#[pymethods]
impl PyKimiK3Encoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::KimiK3)?;
        Ok(Self {
            inner: kimi_k3::KimiK3::new(),
        })
    }

    /// K3 reads `thinking`, `thinking_effort`, `tool_choice`, `response_format`
    /// and `response_schema` from `kwargs`, so it takes no dedicated flag argument
    /// (unlike `KimiK25Encoder`). A refusal is the request's fault, so the
    /// reference's own message is surfaced rather than a numeric error code.
    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, kwargs = None))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<kimi_k3::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        let kwargs_map = kwargs_from_py(kwargs)?;
        self.inner
            .encode_messages(
                &msgs,
                tools_vec.as_deref(),
                add_generation_prompt,
                kwargs_map.as_ref(),
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

#[pyclass(name = "DeepSeekEncoder", module = "max.serve.fast_tokenizer")]
struct PyDeepSeekEncoder {
    inner: deepseek_v3::DeepSeekV3,
}

#[pymethods]
impl PyDeepSeekEncoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::DeepSeekV3)?;
        Ok(Self {
            inner: deepseek_v3::DeepSeekV3::new(),
        })
    }

    #[pyo3(signature = (messages, add_generation_prompt = true))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        add_generation_prompt: bool,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<deepseek_v3::Message> = messages_from_py(messages)?;
        self.inner
            .encode_messages(&msgs, add_generation_prompt)
            .map_err(|e| PyRuntimeError::new_err(format!("encode failed: {e:?}")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

#[pyclass(name = "Llama3Encoder", module = "max.serve.fast_tokenizer")]
struct PyLlama3Encoder {
    inner: llama3::Llama3,
}

#[pymethods]
impl PyLlama3Encoder {
    /// The encoder rendering `template`, the checkpoint's own chat template,
    /// at `flavor`, `"standard"` (3.1 and 3.3) or `"lite"` (3.2).
    #[new]
    #[pyo3(signature = (template, flavor = "standard"))]
    fn new(template: &str, flavor: &str) -> PyResult<Self> {
        require_tables(Family::Llama3)?;
        let flavor = match flavor {
            "standard" => llama3::Flavor::Standard,
            "lite" => llama3::Flavor::Lite,
            other => {
                return Err(PyValueError::new_err(format!(
                    "{other:?} is not a Llama 3 flavor: \"standard\" or \"lite\""
                )));
            }
        };
        llama3::Llama3::new(flavor, template, Config::default())
            .map(|inner| Self { inner })
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, kwargs = None))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<llama3::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        let kwargs_map = kwargs_from_py(kwargs)?;
        self.inner
            .encode_messages(
                &msgs,
                tools_vec.as_deref(),
                add_generation_prompt,
                kwargs_map.as_ref(),
            )
            .map_err(|code| PyRuntimeError::new_err(format!("encode failed (error code {code})")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

/// The encoder of a family framed by its own chat template, built in or
/// registered with [`register_family`], by the family's name.
#[pyclass(name = "TemplateEncoder", module = "max.serve.fast_tokenizer")]
struct PyTemplateEncoder {
    inner: template::TemplateEncoder,
}

#[pymethods]
impl PyTemplateEncoder {
    /// The encoder of `family` at the flavor labelled `flavor`, or at its
    /// default flavor, rendering `template`, the checkpoint's own chat
    /// template, with the family's patches.
    #[new]
    #[pyo3(signature = (family, template, flavor = None))]
    fn new(family: &str, template: &str, flavor: Option<&str>) -> PyResult<Self> {
        let spec = dispatch::template_family_named(family).ok_or_else(|| {
            PyValueError::new_err(format!("{family:?} names no template-framed family"))
        })?;
        if !spec.has_tables() {
            return Err(PyRuntimeError::new_err(format!(
                "the {family} fast path has no tables: install them before building the encoder"
            )));
        }
        let chat = spec.chat.expect("a template-framed family has a chat spec");
        let label = flavor.unwrap_or(chat.default_flavor().label);
        template::TemplateEncoder::for_flavor(spec, label, template, Config::default())
            .map(|inner| Self { inner })
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, kwargs = None))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<template::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        let kwargs_map = kwargs_from_py(kwargs)?;
        self.inner
            .encode_messages(
                &msgs,
                tools_vec.as_deref(),
                add_generation_prompt,
                kwargs_map.as_ref(),
            )
            .map_err(|code| PyRuntimeError::new_err(format!("encode failed (error code {code})")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_all_caches();
    }
}

#[pyclass(name = "UniversalEncoder", module = "max.serve.fast_tokenizer")]
struct PyUniversalEncoder {
    inner: universal::Universal,
}

#[pymethods]
impl PyUniversalEncoder {
    #[new]
    fn new(model_id: &str) -> PyResult<Self> {
        universal::Universal::new(model_id, Config::default())
            .map(|inner| Self { inner })
            .map_err(|e| PyRuntimeError::new_err(format!("could not load model {model_id}: {e:?}")))
    }

    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, kwargs = None))]
    fn encode(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let msgs: Vec<universal::Message> = messages_from_py(messages)?;
        let tools_vec = tools_from_py(tools)?;
        let kwargs_map = kwargs_from_py(kwargs)?;
        self.inner
            .encode_messages(
                &msgs,
                tools_vec.as_deref(),
                add_generation_prompt,
                kwargs_map.as_ref(),
            )
            .map_err(|code| PyRuntimeError::new_err(format!("encode failed (error code {code})")))
    }

    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

/// The ids HF's `tokenizer.json` gives `text` with `add_special_tokens=False`:
/// every added token in it, special or not, is its own id.
fn glm5_encode(text: &str) -> Vec<u32> {
    Family::Glm5
        .spec()
        .expect("glm5 has a spec")
        .load()
        .encode(text, None)
}

/// GLM-5's text encoder, for prompts a caller has already rendered. One
/// instance serves concurrent callers: `encode` releases the GIL and shares
/// no state between calls.
#[pyclass(name = "GlmEncoder", module = "max.serve.fast_tokenizer", frozen)]
struct PyGlmEncoder;

#[pymethods]
impl PyGlmEncoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::Glm5)?;
        // Built here so the first request does not pay for the tables.
        glm5_encode("");
        Ok(Self)
    }

    /// Every id's raw bytes, id order. Byte-level rows are not always UTF-8.
    fn vocab<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        let vocab = Family::Glm5.vocabulary().expect("glm5 publishes its table");
        vocab.rows().map(|row| PyBytes::new(py, row)).collect()
    }

    /// The `special: true` ids, ascending: those no byte-level grammar may match.
    fn special_ids(&self) -> Vec<u32> {
        Family::Glm5
            .vocabulary()
            .expect("glm5 publishes its table")
            .special_ids()
            .to_vec()
    }

    /// SHA-256 of the checkpoint `tokenizer.json` that `encode` encodes as.
    /// A static method, so a caller can check a checkpoint before it installs
    /// tables and builds the encoder.
    #[staticmethod]
    fn tokenizer_json_sha256() -> &'static str {
        glm5::TOKENIZER_JSON_SHA256
    }

    /// Install the tables compiled from the `tokenizer.json` in
    /// `checkpoint_dir`, from the tables cache when an earlier process
    /// compiled them, unless this process already has them. The encoder
    /// cannot be built until it has tables.
    #[staticmethod]
    fn install_tables_from(py: Python<'_>, checkpoint_dir: PathBuf) -> PyResult<()> {
        let spec = Family::Glm5.spec().expect("a fast family has a spec");
        py.detach(|| dispatch::install_spec_tables(spec.artifact.name, spec, &checkpoint_dir))
            .map_err(|e| {
                PyRuntimeError::new_err(format!("could not install tokenizer tables: {e}"))
            })
    }

    /// Encode `text` as that `tokenizer.json` does with
    /// `add_special_tokens=False`, returning the ids as little-endian u32
    /// bytes: a caller views them as an array, where a list would cost a
    /// Python int per id with the GIL held.
    fn encode<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyBytes>> {
        // A panic would otherwise reach Python as `PanicException`, a
        // `BaseException` that a caller falling back on `Exception` misses.
        let ids = py
            .detach(|| {
                unwind_message(|| {
                    glm5_encode(text)
                        .iter()
                        .flat_map(|id| id.to_le_bytes())
                        .collect::<Vec<u8>>()
                })
            })
            .map_err(|panic| PyRuntimeError::new_err(format!("encoder panicked: {panic}")))?;
        Ok(PyBytes::new(py, &ids))
    }
}

fn deepseek_v41_encode(text: &str) -> Vec<u32> {
    Family::DeepSeekV41
        .spec()
        .expect("V4.1 has a spec")
        .load()
        .encode(text, None)
}

#[pyclass(name = "DeepSeekV41ChatEncoder", module = "max.serve.fast_tokenizer")]
struct PyDeepSeekV41ChatEncoder {
    inner: deepseek_v41::DeepSeekV41,
}

#[pymethods]
impl PyDeepSeekV41ChatEncoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::DeepSeekV41)?;
        Ok(Self {
            inner: deepseek_v41::DeepSeekV41::new(),
        })
    }
    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, kwargs = None))]
    fn encode_messages(
        &mut self,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let messages: Vec<deepseek_v41::Message> = messages_from_py(messages)?;
        let tools = tools_from_py(tools)?;
        let kwargs = kwargs_from_py(kwargs)?;
        self.inner
            .encode_messages(
                &messages,
                tools.as_deref(),
                add_generation_prompt,
                kwargs.as_ref(),
            )
            .map_err(encode_err)
    }
    fn cache_len(&self) -> usize {
        self.inner.cache_len()
    }
    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
}

/// DeepSeek V4.1's text encoder, for prompts a caller has already rendered. One
/// instance serves concurrent callers: `encode` releases the GIL and shares
/// no state between calls.
#[pyclass(
    name = "DeepSeekV41Encoder",
    module = "max.serve.fast_tokenizer",
    frozen
)]
struct PyDeepSeekV41Encoder;

#[pymethods]
impl PyDeepSeekV41Encoder {
    #[new]
    fn new() -> PyResult<Self> {
        require_tables(Family::DeepSeekV41)?;
        // Built here so the first request does not pay for the tables.
        deepseek_v41_encode("");
        Ok(Self)
    }

    /// Every id's raw bytes, id order. Byte-level rows are not always UTF-8.
    fn vocab<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        let vocab = Family::DeepSeekV41
            .vocabulary()
            .expect("V4.1 publishes its table");
        vocab.rows().map(|row| PyBytes::new(py, row)).collect()
    }

    /// The `special: true` ids, ascending: those no byte-level grammar may match.
    fn special_ids(&self) -> Vec<u32> {
        Family::DeepSeekV41
            .vocabulary()
            .expect("V4.1 publishes its table")
            .special_ids()
            .to_vec()
    }

    /// SHA-256 of the checkpoint `tokenizer.json` that `encode` encodes as.
    /// A static method, so a caller can check a checkpoint before it installs
    /// tables and builds the encoder.
    #[staticmethod]
    fn tokenizer_json_sha256() -> &'static str {
        deepseek_v41::TOKENIZER_JSON_SHA256
    }

    /// Install the tables compiled from the `tokenizer.json` in
    /// `checkpoint_dir`, from the tables cache when an earlier process
    /// compiled them, unless this process already has them. The encoder
    /// cannot be built until it has tables.
    #[staticmethod]
    fn install_tables_from(py: Python<'_>, checkpoint_dir: PathBuf) -> PyResult<()> {
        let spec = Family::DeepSeekV41
            .spec()
            .expect("a fast family has a spec");
        py.detach(|| dispatch::install_spec_tables(spec.artifact.name, spec, &checkpoint_dir))
            .map_err(|e| {
                PyRuntimeError::new_err(format!("could not install tokenizer tables: {e}"))
            })
    }

    /// Encode `text` as that `tokenizer.json` does with
    /// `add_special_tokens=False`, returning the ids as little-endian u32
    /// bytes: a caller views them as an array, where a list would cost a
    /// Python int per id with the GIL held.
    fn encode<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyBytes>> {
        // A panic would otherwise reach Python as `PanicException`, a
        // `BaseException` that a caller falling back on `Exception` misses.
        let ids = py
            .detach(|| {
                unwind_message(|| {
                    deepseek_v41_encode(text)
                        .iter()
                        .flat_map(|id| id.to_le_bytes())
                        .collect::<Vec<u8>>()
                })
            })
            .map_err(|panic| PyRuntimeError::new_err(format!("encoder panicked: {panic}")))?;
        Ok(PyBytes::new(py, &ids))
    }
}

/// Fails when `family` has no tables, which would otherwise panic on first
/// use. A caller installs them with `install_tables` or `resolve_tables`.
fn require_tables(family: Family) -> PyResult<()> {
    match family.spec() {
        Some(spec) if !spec.has_tables() => Err(PyRuntimeError::new_err(format!(
            "{} has no tokenizer tables: install them with install_tables or \
             resolve_tables before building its encoder",
            spec.artifact.name
        ))),
        _ => Ok(()),
    }
}

/// Runs `f`, returning the message it panicked with rather than unwinding on.
fn unwind_message<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        payload
            .downcast_ref::<&str>()
            .map(|message| (*message).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic without a message".to_owned())
    })
}

/// Error code 5 is the request's fault (e.g. a chat template `raise_exception`);
/// every other code is ours. See `EncoderError::to_code`.
fn encode_err(code: i32) -> PyErr {
    if code == 5 {
        PyValueError::new_err(format!("invalid chat request (error code {code})"))
    } else {
        PyRuntimeError::new_err(format!("encode failed (error code {code})"))
    }
}

/// [`FamilyTokenizer`] binding: a fast-path tokenizer when the model name
/// matches a known family, else the HuggingFace Universal fallback.
///
/// `encode_chat` releases the GIL. A family encoder needs `&mut` access to
/// encode, so `encode_chat` borrows one of `pool_size` encoders. It waits when
/// all encoders are busy. `decode` and `encode_text` use a separate instance,
/// so they never wait for an encode.
#[pyclass(name = "Tokenizer", module = "max.serve.fast_tokenizer", frozen)]
struct PyTokenizer {
    encoders: EncoderPool<FamilyTokenizer>,
    inner: FamilyTokenizer,
}

impl PyTokenizer {
    /// The encoders share one message-cache budget, so a larger pool uses no
    /// more cache memory than one encoder.
    fn build(
        pool_size: usize,
        new: impl Fn(Config) -> Result<FamilyTokenizer, String> + Send + Sync + 'static,
    ) -> PyResult<Result<Self, String>> {
        if pool_size == 0 {
            return Err(PyValueError::new_err("pool_size must be at least 1"));
        }
        let config = Config {
            cache_memory_limit: default_cache_memory_limit() / pool_size,
            ..Config::default()
        };
        let new = move || new(config.clone());
        Ok((|| {
            let encoders = (0..pool_size)
                .map(|_| new())
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self {
                inner: new()?,
                encoders: EncoderPool::new(encoders, Box::new(new)),
            })
        })())
    }
}

type Factory<T> = Box<dyn Fn() -> Result<T, String> + Send + Sync>;

struct PoolState<T> {
    free: Vec<T>,
    /// Encoders that a panic discarded and that the pool did not rebuild yet.
    lost: usize,
}

struct EncoderPool<T> {
    state: Mutex<PoolState<T>>,
    returned: Condvar,
    new: Factory<T>,
}

impl<T> EncoderPool<T> {
    fn new(encoders: Vec<T>, new: Factory<T>) -> Self {
        Self {
            state: Mutex::new(PoolState {
                free: encoders,
                lost: 0,
            }),
            returned: Condvar::new(),
            new,
        }
    }

    fn lock(&self) -> MutexGuard<'_, PoolState<T>> {
        // The guarded section only moves encoders in and out of a `Vec`, so a
        // poisoned lock leaves the state consistent.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for a free encoder. Rebuilds an encoder that a panic discarded.
    fn take(&self) -> Result<EncoderLease<'_, T>, String> {
        let mut state = self.lock();
        loop {
            if let Some(encoder) = state.free.pop() {
                return Ok(self.lease(encoder));
            }
            if state.lost > 0 {
                state.lost -= 1;
                drop(state);
                return match unwind_message(|| (self.new)()).and_then(|built| built) {
                    Ok(encoder) => Ok(self.lease(encoder)),
                    Err(error) => {
                        self.lock().lost += 1;
                        self.returned.notify_one();
                        Err(format!("could not rebuild an encoder: {error}"))
                    }
                };
            }
            state = self
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn lease(&self, encoder: T) -> EncoderLease<'_, T> {
        EncoderLease {
            pool: self,
            encoder: Some(encoder),
        }
    }
}

/// An encoder on loan. The drop puts the encoder back in the pool. After a
/// panic, the encoder can hold a half-updated cache, so the drop discards it.
struct EncoderLease<'a, T> {
    pool: &'a EncoderPool<T>,
    encoder: Option<T>,
}

impl<T> EncoderLease<'_, T> {
    fn get(&mut self) -> &mut T {
        self.encoder.as_mut().expect("an encoder until dropped")
    }
}

impl<T> Drop for EncoderLease<'_, T> {
    fn drop(&mut self) {
        let mut state = self.pool.lock();
        if thread::panicking() {
            state.lost += 1;
        } else if let Some(encoder) = self.encoder.take() {
            state.free.push(encoder);
        }
        self.pool.returned.notify_one();
    }
}

#[pymethods]
impl PyTokenizer {
    #[new]
    #[pyo3(signature = (model, pool_size = 1))]
    fn new(model: &str, pool_size: usize) -> PyResult<Self> {
        let owned = model.to_owned();
        Self::build(pool_size, move |config| {
            for_model(&owned, config, BuildMode::Auto).map_err(|e| e.to_string())
        })?
        .map_err(|e| PyRuntimeError::new_err(format!("could not load tokenizer for {model}: {e}")))
    }

    /// The tokenizer a pipeline artifact's `tokenizer` section names, built for
    /// `model`, as the orchestrator builds it. `family` and `flavor` are the
    /// section's; `None` leaves the family to `model`'s name. `template` is its
    /// default chat template. `tool_use` and the two checkpoint files are read
    /// only by Universal. `tables` is the artifact's compiled tables file.
    /// Without it, the tables are compiled from the directory that holds
    /// `tokenizer_json`, and the tokenizer is Universal when that fails.
    #[staticmethod]
    #[pyo3(signature = (
        model,
        family = None,
        flavor = None,
        template = None,
        tool_use = None,
        tokenizer_json = None,
        tokenizer_config = None,
        tables = None,
        pool_size = 1,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_artifact(
        model: &str,
        family: Option<&str>,
        flavor: Option<&str>,
        template: Option<String>,
        tool_use: Option<String>,
        tokenizer_json: Option<PathBuf>,
        tokenizer_config: Option<PathBuf>,
        tables: Option<PathBuf>,
        pool_size: usize,
    ) -> PyResult<Self> {
        let (family, flavor) = (family.map(str::to_owned), flavor.map(str::to_owned));
        let owned = model.to_owned();
        Self::build(pool_size, move |config| {
            artifact_tokenizer(
                &owned,
                family.as_deref(),
                flavor.as_deref(),
                template.clone(),
                tool_use.clone(),
                tokenizer_json.clone(),
                tokenizer_config.clone(),
                tables.clone(),
                config,
            )
        })?
        .map_err(|e| {
            PyRuntimeError::new_err(format!(
                "could not build the artifact's tokenizer for {model}: {e}"
            ))
        })
    }

    /// Backing family (e.g. `"kimi_k2"`, `"universal"`); confirms whether a fast
    /// path was selected.
    fn family(&self) -> &'static str {
        self.inner.family_name()
    }

    #[pyo3(signature = (messages, tools = None, add_generation_prompt = true, kwargs = None))]
    fn encode_chat(
        &self,
        py: Python<'_>,
        messages: &Bound<'_, PyAny>,
        tools: Option<&Bound<'_, PyAny>>,
        add_generation_prompt: bool,
        kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u32>> {
        let messages_json = json_dumps(messages)?;
        let tools_json = tools
            .filter(|tools| !tools.is_none())
            .map(json_dumps)
            .transpose()?;
        let kwargs_json = kwargs
            .filter(|kwargs| !kwargs.is_none())
            .map(json_dumps)
            .transpose()?;
        py.detach(|| {
            let kwargs_map = match kwargs_json.as_deref().map(parse_json).transpose()? {
                None => None,
                Some(Value::Object(map)) => Some(map),
                Some(_) => return Err(PyValueError::new_err("kwargs must be a dict or None")),
            };
            let value = parse_json(&messages_json)?;
            let messages = value
                .as_array()
                .ok_or_else(|| PyValueError::new_err("messages must be a list of dicts"))?;
            let tools_vec = match tools_json.as_deref().map(parse_json).transpose()? {
                None => None,
                Some(Value::Array(array)) => Some(array),
                Some(_) => return Err(PyValueError::new_err("tools must be a list or None")),
            };
            let mut lease = self.encoders.take().map_err(PyRuntimeError::new_err)?;
            lease
                .get()
                .encode_openai_chat(
                    messages,
                    tools_vec.as_deref(),
                    add_generation_prompt,
                    kwargs_map.as_ref(),
                )
                .map_err(|error| match error {
                    ChatEncodeError::Malformed(message) => PyValueError::new_err(message),
                    ChatEncodeError::Code(code) => encode_err(code),
                })
        })
    }

    fn encode_text(&self, text: &str) -> PyResult<Vec<u32>> {
        self.inner.encode_text(text).map_err(encode_err)
    }

    #[pyo3(signature = (tokens, skip_special_tokens = true))]
    fn decode(&self, tokens: Vec<u32>, skip_special_tokens: bool) -> String {
        self.inner
            .decode_result(&tokens, skip_special_tokens)
            .into_string()
    }
}

/// The tokenizer a pipeline artifact's `tokenizer` section names, built for
/// `model`; see [`PyTokenizer::from_artifact`].
#[allow(clippy::too_many_arguments)]
fn artifact_tokenizer(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
    template: Option<String>,
    tool_use: Option<String>,
    tokenizer_json: Option<PathBuf>,
    tokenizer_config: Option<PathBuf>,
    tables: Option<PathBuf>,
    config: Config,
) -> Result<FamilyTokenizer, String> {
    ArtifactTokenizer::new(
        family,
        flavor,
        template,
        tool_use,
        tokenizer_json,
        tokenizer_config,
    )?
    .with_tables(tables)
    .build(model, config)
}

/// The tables for the tokenizer `family` and `flavor` name (or `model`'s name,
/// when `family` is `None`), compiled from the checkpoint's tokenizer `files`:
/// a map from each file's path in the checkpoint to its path on disk. `None`
/// for Universal, which reads the checkpoint's own files at load.
#[pyfunction]
#[pyo3(signature = (model, files, family = None, flavor = None))]
fn compile_tables<'py>(
    py: Python<'py>,
    model: &str,
    files: std::collections::HashMap<String, PathBuf>,
    family: Option<&str>,
    flavor: Option<&str>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let tables = py
        .detach(|| dispatch::compile_tables(model, family, flavor, files))
        .map_err(|e| {
            PyRuntimeError::new_err(format!(
                "could not compile tokenizer tables for {model}: {e}"
            ))
        })?;
    Ok(tables.map(|tables| PyBytes::new(py, &tables)))
}

/// Install the tables file at `path` for the tokenizer `family` and `flavor`
/// name (or `model`'s name, when `family` is `None`), so every tokenizer this
/// process builds for it reads them. `False` for Universal, which has none.
#[pyfunction]
#[pyo3(signature = (model, path, family = None, flavor = None))]
fn install_tables(
    model: &str,
    path: PathBuf,
    family: Option<&str>,
    flavor: Option<&str>,
) -> PyResult<bool> {
    dispatch::install_tables(model, family, flavor, &path, false).map_err(|e| {
        PyRuntimeError::new_err(format!(
            "could not install tokenizer tables for {model}: {e}"
        ))
    })
}

/// The path of the tables for the tokenizer `family` and `flavor` name (or
/// `model`'s name, when `family` is `None`), compiled from the tokenizer files
/// in `checkpoint_dir` into the tables cache unless already there. `None` for
/// Universal.
#[pyfunction]
#[pyo3(signature = (model, checkpoint_dir, family = None, flavor = None))]
fn resolve_tables(
    py: Python<'_>,
    model: &str,
    checkpoint_dir: PathBuf,
    family: Option<&str>,
    flavor: Option<&str>,
) -> PyResult<Option<PathBuf>> {
    py.detach(|| dispatch::resolve_tables(model, family, flavor, &checkpoint_dir))
        .map_err(|e| {
            PyRuntimeError::new_err(format!(
                "could not resolve tokenizer tables for {model}: {e}"
            ))
        })
}

/// Registers the template-framed family the descriptor `json` describes, so
/// every tokenizer this process builds routes the names it matches to it, and
/// returns its name. A private family's package calls this at import, and a
/// reader calls it with an artifact's `tokenizer/family.json`.
#[pyfunction]
fn register_family(json: &str) -> PyResult<&'static str> {
    dispatch::register_family(json)
        .map_err(|e| PyValueError::new_err(format!("could not register the tokenizer family: {e}")))
}

/// As `register_family`, for the descriptor file at `path`, whose templates
/// may name files beside it.
#[pyfunction]
fn register_family_file(path: std::path::PathBuf) -> PyResult<&'static str> {
    dispatch::register_family_file(&path)
        .map_err(|e| PyValueError::new_err(format!("could not register the tokenizer family: {e}")))
}

/// The self-contained descriptor of the registered family `family` names (or
/// `model`'s name, when `family` is `None`), for an export to write; `None`
/// for a built-in family.
#[pyfunction]
#[pyo3(signature = (model, family = None, flavor = None))]
fn family_descriptor(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
) -> PyResult<Option<&'static str>> {
    dispatch::family_descriptor(model, family, flavor).map_err(PyValueError::new_err)
}

/// `template` with the patches of the template family `family` names at
/// `flavor` (or `model`'s name picks), as an export writes it; unchanged for
/// any other family.
#[pyfunction]
#[pyo3(signature = (model, template, family = None, flavor = None))]
fn patch_chat_template(
    model: &str,
    template: &str,
    family: Option<&str>,
    flavor: Option<&str>,
) -> PyResult<String> {
    dispatch::patch_chat_template(model, family, flavor, template).map_err(|e| {
        PyValueError::new_err(format!("could not patch the chat template of {model}: {e}"))
    })
}

/// Whether `model` routes to a native fast path rather than Universal, as
/// [`Tokenizer`] would build it. Each fast path is checked against
/// HuggingFace's own encoder in `tokenizer-models/tests/hf_differential.rs`.
#[pyfunction]
fn has_fast_path(model: &str) -> bool {
    dispatch::has_fast_path(model)
}

#[pymodule]
fn _fast_tokenizer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(has_fast_path, m)?)?;
    m.add_function(wrap_pyfunction!(compile_tables, m)?)?;
    m.add_function(wrap_pyfunction!(install_tables, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_tables, m)?)?;
    m.add_function(wrap_pyfunction!(register_family, m)?)?;
    m.add_function(wrap_pyfunction!(register_family_file, m)?)?;
    m.add_function(wrap_pyfunction!(family_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(patch_chat_template, m)?)?;
    m.add_class::<PyKimiK2Encoder>()?;
    m.add_class::<PyKimiK25Encoder>()?;
    m.add_class::<PyKimiK27Encoder>()?;
    m.add_class::<PyKimiK3Encoder>()?;
    m.add_class::<PyDeepSeekEncoder>()?;
    m.add_class::<PyLlama3Encoder>()?;
    m.add_class::<PyTemplateEncoder>()?;
    m.add_class::<PyUniversalEncoder>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<PyGlmEncoder>()?;
    m.add_class::<PyDeepSeekV41Encoder>()?;
    m.add_class::<PyDeepSeekV41ChatEncoder>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::{Config, EncoderPool, artifact_tokenizer, has_fast_path, unwind_message};

    #[test]
    fn a_panicked_encoder_is_rebuilt_on_the_next_take() {
        let built = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = built.clone();
        let pool = EncoderPool::new(
            vec![0_u32],
            Box::new(move || {
                Ok(100 + u32::try_from(counter.fetch_add(1, Ordering::SeqCst)).unwrap())
            }),
        );
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _lease = pool.take().unwrap();
            panic!("encode failed");
        }));
        assert!(panicked.is_err());
        let mut lease = pool.take().unwrap();
        assert_eq!(*lease.get(), 100);
        assert_eq!(built.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_rebuild_that_panics_is_an_error_and_is_retried() {
        let pool = EncoderPool::<u32>::new(vec![0], Box::new(|| panic!("bad tables")));
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _lease = pool.take().unwrap();
            panic!("encode failed");
        }));
        for _ in 0..2 {
            let error = pool.take().err().unwrap();
            assert!(error.contains("bad tables"), "{error}");
        }
    }

    #[test]
    fn a_failed_rebuild_is_an_error_and_is_retried() {
        let pool = EncoderPool::<u32>::new(vec![0], Box::new(|| Err("no files".to_owned())));
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _lease = pool.take().unwrap();
            panic!("encode failed");
        }));
        for _ in 0..2 {
            let error = pool.take().err().unwrap();
            assert!(error.contains("no files"), "{error}");
        }
    }

    #[test]
    fn served_models_route_to_a_fast_path() {
        assert!(has_fast_path("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(has_fast_path(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
        ));
        assert!(has_fast_path("google/gemma-4-31B-it"));
        assert!(!has_fast_path("org/some-unknown-model"));
    }

    #[test]
    fn an_artifact_tokenizer_builds_the_family_it_names() {
        // Kimi K3 builds its prompts in code, so it needs no chat template.
        let build = |family: Option<&str>| {
            artifact_tokenizer(
                "org/any-name",
                family,
                None,
                None,
                None,
                None,
                None,
                None,
                Config::default(),
            )
        };
        let named = build(Some("kimi-k3")).expect("kimi-k3 builds");
        assert!(
            named.family_name().starts_with("kimi"),
            "{}",
            named.family_name()
        );
        assert!(build(Some("no-such-family")).is_err());
    }

    #[test]
    fn a_panic_returns_its_message() {
        assert_eq!(unwind_message(|| 7), Ok(7));
        assert_eq!(
            unwind_message(|| -> u32 { panic!("static") }),
            Err("static".to_owned())
        );
        let n = std::hint::black_box(1);
        assert_eq!(
            unwind_message(|| -> u32 { panic!("formatted {n}") }),
            Err("formatted 1".to_owned())
        );
    }
}
