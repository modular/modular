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

//! The `extern "C"` declarations for `cpp/shim.cpp` and the safe wrappers over
//! them.

use std::{
    ffi::{CStr, CString, c_char, c_int},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use formatspec_engine::{
    Accepted, GrammarBackend, GrammarError, Matcher, MatcherStatus, TokenMask, VocabInfo,
    VocabSize, decode_payload, validate_vocab,
};
use formatspec_wire::{GrammarPayload, TokenId};

const BACKEND: &str = "xgrammar";

/// Bounded: an entry holds xgrammar's vocabulary-derived tables, tens of megabytes.
const COMPILER_CACHE_CAPACITY: usize = 4;

#[repr(C)]
struct TokenizerInfoHandle {
    _private: [u8; 0],
}
#[repr(C)]
struct CompilerHandle {
    _private: [u8; 0],
}
#[repr(C)]
struct CompiledGrammarHandle {
    _private: [u8; 0],
}
#[repr(C)]
struct MatcherHandle {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn fsxg_last_error() -> *const c_char;

    fn fsxg_tokenizer_info_new(
        vocab_ptr: *const u8,
        vocab_lens: *const i32,
        vocab_count: i32,
        vocab_size: i32,
        stop_ids: *const i32,
        stop_count: i32,
        special_ids: *const i32,
        special_count: i32,
    ) -> *mut TokenizerInfoHandle;
    fn fsxg_tokenizer_info_free(p: *mut TokenizerInfoHandle);

    fn fsxg_compiler_new(
        ti: *const TokenizerInfoHandle,
        cache_enabled: c_int,
    ) -> *mut CompilerHandle;
    fn fsxg_compiler_free(p: *mut CompilerHandle);

    fn fsxg_compile_structural_tag(
        c: *mut CompilerHandle,
        tag_json: *const c_char,
    ) -> *mut CompiledGrammarHandle;
    fn fsxg_compile_json_schema(
        c: *mut CompilerHandle,
        schema: *const c_char,
    ) -> *mut CompiledGrammarHandle;
    fn fsxg_compile_regex(
        c: *mut CompilerHandle,
        regex: *const c_char,
    ) -> *mut CompiledGrammarHandle;
    fn fsxg_compile_grammar(
        c: *mut CompilerHandle,
        ebnf_str: *const c_char,
        root_rule_name: *const c_char,
    ) -> *mut CompiledGrammarHandle;
    fn fsxg_compiled_grammar_free(p: *mut CompiledGrammarHandle);
    fn fsxg_compiled_grammar_memory_bytes(g: *const CompiledGrammarHandle) -> i64;

    fn fsxg_matcher_new(g: *const CompiledGrammarHandle) -> *mut MatcherHandle;
    fn fsxg_matcher_free(p: *mut MatcherHandle);
    fn fsxg_matcher_fork(m: *const MatcherHandle) -> *mut MatcherHandle;
    fn fsxg_matcher_fill_bitmask(
        m: *mut MatcherHandle,
        bitmask: *mut i32,
        bitmask_words: i32,
        terminated: *mut i32,
    ) -> c_int;
    fn fsxg_matcher_accept_token(
        m: *mut MatcherHandle,
        token_id: i32,
        terminated: *mut i32,
    ) -> c_int;
    fn fsxg_matcher_rollback(m: *mut MatcherHandle, num_tokens: i32, terminated: *mut i32)
    -> c_int;
    fn fsxg_matcher_is_completed(m: *const MatcherHandle) -> c_int;
}

fn last_error() -> String {
    // SAFETY: the shim returns a non-null NUL-terminated string that stays valid
    // until this thread's next shim call, and nothing else calls in between.
    unsafe {
        let raw = fsxg_last_error();
        if raw.is_null() {
            return format!("unknown {BACKEND} error");
        }
        CStr::from_ptr(raw).to_string_lossy().into_owned()
    }
}

/// A non-null handle, or the shim's error for the null it returned.
fn checked<H>(ptr: *mut H, what: &str) -> Result<*mut H, GrammarError> {
    if ptr.is_null() {
        Err(GrammarError::Compile(format!(
            "{BACKEND} {what} failed: {}",
            last_error()
        )))
    } else {
        Ok(ptr)
    }
}

/// A count for the C ABI, refusing to truncate: the shim indexes its buffers by
/// these, so a wrapped value would drive an out-of-bounds read in C++.
fn i32_count(n: usize, what: &str) -> Result<i32, GrammarError> {
    i32::try_from(n).map_err(|_| {
        GrammarError::Compile(format!("{BACKEND} {what} {n} exceeds the C-ABI i32 range"))
    })
}

/// A C string, refusing the interior NUL the C ABI cannot express.
fn cstring(text: &str, what: &str) -> Result<CString, GrammarError> {
    CString::new(text)
        .map_err(|_| GrammarError::Compile(format!("{BACKEND} {what} holds an interior NUL byte")))
}

/// The vocab flattened once into the shape the shim takes.
struct FlatVocab {
    bytes: Vec<u8>,
    lens: Vec<i32>,
}

impl FlatVocab {
    fn new(encoded: &[Vec<u8>]) -> Result<Self, GrammarError> {
        let mut bytes = Vec::with_capacity(encoded.iter().map(Vec::len).sum());
        let mut lens = Vec::with_capacity(encoded.len());
        for token in encoded {
            lens.push(i32_count(token.len(), "token byte length")?);
            bytes.extend_from_slice(token);
        }
        Ok(Self { bytes, lens })
    }
}

/// The tokenizer info and compiler for one stop-token classification, shared by
/// every matcher compiled from them.
struct Compiler {
    compiler: *mut CompilerHandle,
    tokenizer_info: *mut TokenizerInfoHandle,
}

// SAFETY: both handles wrap shared_ptr-backed PImpl objects that this crate only
// ever reads after construction. xgrammar populates the compiled grammar's
// adaptive-token-mask cache at compile time and only reads it during a fill, so
// concurrent fills of distinct matchers sharing one compiler touch no shared
// mutable state; all fill-time mutation lives in per-matcher parser scratch.
// Concurrent compiles through one compiler are sound for the same reason: with
// its own cache off, a compile touches only scratch local to it.
unsafe impl Send for Compiler {}
// SAFETY: as above; sharing is what the concurrent-fill argument covers.
unsafe impl Sync for Compiler {}

impl Drop for Compiler {
    fn drop(&mut self) {
        // SAFETY: each handle came from its matching `_new` and is freed once.
        unsafe {
            fsxg_compiler_free(self.compiler);
            fsxg_tokenizer_info_free(self.tokenizer_info);
        }
    }
}

/// A compiled grammar held only long enough to build a matcher from it, which
/// copies the grammar's shared_ptr.
struct CompiledGrammar(*mut CompiledGrammarHandle);

impl Drop for CompiledGrammar {
    fn drop(&mut self) {
        // SAFETY: handle from a `fsxg_compile_*` call, freed once.
        unsafe { fsxg_compiled_grammar_free(self.0) }
    }
}

/// A matcher at `grammar`'s start state, keeping `compiler` alive for it.
fn build_matcher(
    compiler: Arc<Compiler>,
    grammar: &CompiledGrammar,
) -> Result<Box<dyn Matcher>, GrammarError> {
    // SAFETY: `grammar.0` is live and the matcher copies its shared_ptr, so the
    // template may be freed when `grammar` drops.
    let matcher = unsafe { fsxg_matcher_new(grammar.0) };
    // SAFETY: `grammar.0` is live; the size is read once, here, because only the
    // compiled grammar can report it and the matcher keeps no handle to it.
    let grammar_bytes = unsafe { fsxg_compiled_grammar_memory_bytes(grammar.0) };
    Ok(Box::new(XgrammarMatcher {
        matcher: Exclusive(checked(matcher, "GrammarMatcher construction")?),
        compiler,
        fill_error: None,
        grammar_bytes: usize::try_from(grammar_bytes).unwrap_or(0),
    }))
}

/// The xgrammar backend over one vocabulary.
pub struct XgrammarBackend {
    vocab: FlatVocab,
    vocab_size: VocabSize,
    model_stop_ids: Vec<TokenId>,
    /// Ids whose bytes must not match as ordinary content. A special token's
    /// surface is spellable — Gemma 4 closes a tool-call string with `<|"|>`,
    /// every character of which is legal inside a string — so leaving it in the
    /// content alphabet lets the matcher read a delimiter as five more
    /// characters while the decoder ends the value there.
    special_ids: Vec<TokenId>,
    compilers: Mutex<CompilerCache>,
}

/// Compilers by stop classification, most recently used first.
type CompilerCache = Vec<(Vec<TokenId>, Arc<Compiler>)>;

fn promote(compilers: &mut CompilerCache, stop_ids: &[TokenId]) -> Option<Arc<Compiler>> {
    let index = compilers.iter().position(|(key, _)| key == stop_ids)?;
    let entry = compilers.remove(index);
    let compiler = Arc::clone(&entry.1);
    compilers.insert(0, entry);
    Some(compiler)
}

impl XgrammarBackend {
    /// Build a backend over `vocab`.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Compile`] when the vocab fails [`validate_vocab`] or a
    /// length exceeds the C-ABI range.
    pub fn try_new(vocab: &VocabInfo) -> Result<Self, GrammarError> {
        validate_vocab(vocab)?;
        Ok(Self {
            vocab: FlatVocab::new(&vocab.encoded_vocab)?,
            vocab_size: vocab.vocab_size,
            model_stop_ids: vocab.eos_token_ids.clone(),
            special_ids: vocab.specials.iter().map(|&(id, _)| id).collect(),
            compilers: Mutex::new(Vec::new()),
        })
    }

    /// A compiler for the stop-token classification `stop_ids`, which xgrammar
    /// fixes per compiler, not per matcher. Memoized: a build re-ingests the
    /// whole vocabulary.
    fn compiler_for(&self, stop_ids: &[TokenId]) -> Result<Arc<Compiler>, GrammarError> {
        // A classification is a set, but callers may pass it unsorted or with
        // repeats; canonicalize so `[5, 1]` and `[1, 5]` share one entry.
        let mut stop_ids = stop_ids.to_vec();
        stop_ids.sort_unstable();
        stop_ids.dedup();
        // The guard drops with this statement, so the build runs unlocked: holding
        // the lock across it would stall hits on every other classification.
        let resident = promote(&mut self.lock_compilers(), &stop_ids);
        if let Some(compiler) = resident {
            return Ok(compiler);
        }
        let built = Arc::new(self.build_compiler(&stop_ids)?);
        let mut compilers = self.lock_compilers();
        // A builder that raced this one wins, so every matcher shares one compiler.
        if let Some(resident) = promote(&mut compilers, &stop_ids) {
            return Ok(resident);
        }
        if compilers.len() == COMPILER_CACHE_CAPACITY {
            compilers.pop();
        }
        compilers.insert(0, (stop_ids, Arc::clone(&built)));
        Ok(built)
    }

    fn lock_compilers(&self) -> MutexGuard<'_, CompilerCache> {
        // A poisoned lock cannot have left the cache half-written, so recover it.
        self.compilers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn build_compiler(&self, stop_ids: &[TokenId]) -> Result<Compiler, GrammarError> {
        let stops: Vec<i32> = stop_ids
            .iter()
            .map(|id| i32::try_from(id.get()))
            .collect::<Result<_, _>>()
            .map_err(|_| GrammarError::Compile(format!("{BACKEND} stop id exceeds i32")))?;
        let specials: Vec<i32> = self
            .special_ids
            .iter()
            .map(|id| i32::try_from(id.get()))
            .collect::<Result<_, _>>()
            .map_err(|_| GrammarError::Compile(format!("{BACKEND} special id exceeds i32")))?;
        let vocab_count = i32_count(self.vocab.lens.len(), "vocab entry count")?;
        let vocab_size = i32_count(self.vocab_size.as_usize(), "vocab size")?;
        let stop_count = i32_count(stops.len(), "stop id count")?;
        let special_count = i32_count(specials.len(), "special id count")?;

        // SAFETY: the pointers are into live owned buffers whose lengths are the
        // counts passed alongside them, and the shim only reads them during the
        // call.
        let tokenizer_info = unsafe {
            fsxg_tokenizer_info_new(
                self.vocab.bytes.as_ptr(),
                self.vocab.lens.as_ptr(),
                vocab_count,
                vocab_size,
                stops.as_ptr(),
                stop_count,
                specials.as_ptr(),
                special_count,
            )
        };
        let tokenizer_info = checked(tokenizer_info, "TokenizerInfo construction")?;

        // Cache off: xgrammar's cache keys on the character-FSM hash alone,
        // which is unsound for token edges (shim.h).
        // SAFETY: `tokenizer_info` is a live handle from the call above.
        let compiler = unsafe { fsxg_compiler_new(tokenizer_info, 0) };
        match checked(compiler, "GrammarCompiler construction") {
            Ok(compiler) => Ok(Compiler {
                compiler,
                tokenizer_info,
            }),
            Err(error) => {
                // SAFETY: the info handle is live and otherwise leaks, since no
                // `Compiler` took ownership of it.
                unsafe { fsxg_tokenizer_info_free(tokenizer_info) };
                Err(error)
            }
        }
    }
}

/// The compiler's own entry points, for an artifact that is a bare schema,
/// regex, or grammar rather than a StructuralTag.
///
/// They carry no structural token edges, so they compile under the model's full
/// stop set. The wrap-vs-native parity suite compares them against the same
/// artifact wrapped in a single-node tag, which is what proves the wrapper loses
/// nothing.
impl XgrammarBackend {
    /// # Errors
    ///
    /// [`GrammarError::Compile`] when the schema does not compile.
    pub fn compile_json_schema(&self, schema: &str) -> Result<Box<dyn Matcher>, GrammarError> {
        let schema = cstring(schema, "JSON schema")?;
        let compiler = self.compiler_for(&self.model_stop_ids)?;
        // SAFETY: the compiler handle is live and the shim copies the string.
        let raw = unsafe { fsxg_compile_json_schema(compiler.compiler, schema.as_ptr()) };
        build_matcher(compiler, &CompiledGrammar(checked(raw, "JSON schema")?))
    }

    /// # Errors
    ///
    /// [`GrammarError::Compile`] when the regex does not compile.
    pub fn compile_regex(&self, regex: &str) -> Result<Box<dyn Matcher>, GrammarError> {
        let regex = cstring(regex, "regex")?;
        let compiler = self.compiler_for(&self.model_stop_ids)?;
        // SAFETY: the compiler handle is live and the shim copies the string.
        let raw = unsafe { fsxg_compile_regex(compiler.compiler, regex.as_ptr()) };
        build_matcher(compiler, &CompiledGrammar(checked(raw, "regex")?))
    }

    /// # Errors
    ///
    /// [`GrammarError::Compile`] when the grammar does not compile.
    pub fn compile_grammar(
        &self,
        ebnf: &str,
        root_rule: &str,
    ) -> Result<Box<dyn Matcher>, GrammarError> {
        let ebnf = cstring(ebnf, "grammar")?;
        let root = cstring(root_rule, "root rule")?;
        let compiler = self.compiler_for(&self.model_stop_ids)?;
        // SAFETY: the compiler handle is live and the shim copies both strings.
        let raw = unsafe { fsxg_compile_grammar(compiler.compiler, ebnf.as_ptr(), root.as_ptr()) };
        build_matcher(compiler, &CompiledGrammar(checked(raw, "grammar")?))
    }
}

impl GrammarBackend for XgrammarBackend {
    fn compile(&self, payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError> {
        let decoded = decode_payload(payload, self.vocab_size)?;
        let stop_ids = decoded.effective_stop_ids(&self.model_stop_ids);
        let compiler = self.compiler_for(&stop_ids)?;

        let tag = CString::new(decoded.tag.as_json()).map_err(|_| {
            GrammarError::Compile(format!(
                "{BACKEND} StructuralTag holds an interior NUL byte"
            ))
        })?;
        // SAFETY: both pointers are live for the call; the shim copies the JSON.
        let grammar = unsafe { fsxg_compile_structural_tag(compiler.compiler, tag.as_ptr()) };
        let grammar = CompiledGrammar(checked(grammar, "StructuralTag compilation")?);

        build_matcher(compiler, &grammar)
    }

    fn allocate_mask(&self) -> TokenMask {
        TokenMask::new_disallow_all(self.vocab_size)
    }
}

/// A foreign handle reachable only through `&mut`.
///
/// [`XgrammarMatcher`]'s `Sync` rests on no shared reference being able to reach
/// its handle. Left as a rule, that is a property of every method's receiver,
/// rechecked by whoever reviews the next one. Behind this type the compiler
/// rejects the mistake instead: the only way to the pointer takes `&mut self`.
struct Exclusive<T>(*mut T);

impl<T> Exclusive<T> {
    fn get(&mut self) -> *mut T {
        self.0
    }
}

/// One request's matcher.
pub struct XgrammarMatcher {
    matcher: Exclusive<MatcherHandle>,
    /// Keeps the compiler and tokenizer info alive for this matcher's lifetime.
    compiler: Arc<Compiler>,
    fill_error: Option<GrammarError>,
    /// The compiled grammar's size, shared with every fork. Zero when the shim
    /// could not report it.
    grammar_bytes: usize,
}

// SAFETY: the handle is owned solely by this value and every call takes `&mut
// self`, so no two threads touch one matcher. `Compiler` is `Sync`, so moving
// the `Arc` between threads is sound.
unsafe impl Send for XgrammarMatcher {}

// SAFETY: the handle sits behind `Exclusive`, so a shared reference cannot reach
// it (see `Matcher`'s note on `Sync`), and sharing one between threads therefore
// cannot race on it. This claims nothing about xgrammar's own thread safety.
unsafe impl Sync for XgrammarMatcher {}

impl Drop for XgrammarMatcher {
    fn drop(&mut self) {
        // SAFETY: handle from `fsxg_matcher_new`/`_fork`, freed once.
        unsafe { fsxg_matcher_free(self.matcher.get()) }
    }
}

impl Matcher for XgrammarMatcher {
    fn supports_rollback(&self) -> bool {
        true
    }

    fn fill_mask(&mut self, mask: &mut TokenMask) -> MatcherStatus {
        let words = mask.words_mut();
        let word_count = match i32_count(words.len(), "mask word count") {
            Ok(count) => count,
            Err(error) => {
                self.fill_error = Some(error);
                return MatcherStatus { terminated: true };
            }
        };

        let mut terminated = 0i32;
        // The engine's mask is the same packed layout xgrammar writes, so the
        // shim fills these words in place.
        // SAFETY: `words` is a live mutable slice of exactly `word_count` i32s,
        // and `terminated` is a live local.
        let filled = unsafe {
            fsxg_matcher_fill_bitmask(
                self.matcher.get(),
                words.as_mut_ptr().cast::<i32>(),
                word_count,
                &raw mut terminated,
            )
        };
        if filled < 0 {
            // The fill can throw partway through the buffer, so the mask is
            // indeterminate. Fail closed: allowing every token would emit
            // unconstrained output under a constraint the caller asked for.
            // `fill_mask` cannot return an error, so it surfaces at
            // `take_fill_error`.
            mask.clear_to_disallow_all();
            self.fill_error = Some(GrammarError::Matcher(format!(
                "{BACKEND} mask fill failed: {}",
                last_error()
            )));
        } else if filled == 0 {
            // Every token is allowed and the buffer was left untouched, so the
            // mask still holds the previous step's bits; the engine applies it
            // unconditionally, which would ban everything.
            mask.set_allow_all();
        }
        MatcherStatus {
            terminated: terminated != 0,
        }
    }

    fn accept_token(&mut self, token: TokenId) -> Result<Accepted, GrammarError> {
        let id = i32::try_from(token.get())
            .map_err(|_| GrammarError::Matcher(format!("{BACKEND} token {token} exceeds i32")))?;
        let mut terminated = 0i32;
        // SAFETY: `self.matcher` is live and exclusively borrowed; `terminated`
        // is a live local.
        match unsafe { fsxg_matcher_accept_token(self.matcher.get(), id, &raw mut terminated) } {
            1 => Ok(Accepted::Advanced(MatcherStatus {
                terminated: terminated != 0,
            })),
            0 => Ok(Accepted::Refused),
            _ => Err(GrammarError::Matcher(format!(
                "{BACKEND} accept failed for token {token}: {}",
                last_error()
            ))),
        }
    }

    fn rollback(&mut self, n: usize) -> Result<MatcherStatus, GrammarError> {
        let count = i32::try_from(n).map_err(|_| {
            GrammarError::Matcher(format!("{BACKEND} rollback count {n} exceeds i32"))
        })?;
        let mut terminated = 0i32;
        // SAFETY: `self.matcher` is live and exclusively borrowed; `terminated`
        // is a live local.
        let rc = unsafe { fsxg_matcher_rollback(self.matcher.get(), count, &raw mut terminated) };
        if rc < 0 {
            // A refused unwind leaves the matcher mid-probe, so reporting
            // success here would hand the caller a matcher it cannot trust.
            return Err(GrammarError::Matcher(format!(
                "{BACKEND} rollback of {n} tokens failed: {}",
                last_error()
            )));
        }
        Ok(MatcherStatus {
            terminated: terminated != 0,
        })
    }

    fn is_complete_without_stop_token(&mut self) -> Result<bool, GrammarError> {
        // SAFETY: the handle is live and exclusively borrowed. The shim only
        // observes xgrammar state and converts exceptions to its error channel.
        match unsafe { fsxg_matcher_is_completed(self.matcher.get()) } {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(GrammarError::Matcher(format!(
                "{BACKEND} completion query failed: {}",
                last_error()
            ))),
        }
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        let mut accepted = 0usize;
        for &token in tokens {
            match self.accept_token(token) {
                Ok(Accepted::Advanced(_)) => accepted += 1,
                // The grammar's own answer: the prefix ends here.
                Ok(Accepted::Refused) => break,
                // Not an answer. Stopping here would read as a shorter accepted
                // prefix, which a caller commits against a matcher whose state
                // this failure left unknown.
                Err(error) => {
                    self.fill_error = Some(error);
                    break;
                }
            }
        }
        if accepted > 0 {
            // A failed rollback leaves the matcher mid-probe, so it is reported
            // through the fill-error latch rather than dropped.
            if let Err(error) = self.rollback(accepted) {
                self.fill_error = Some(error);
            }
        }
        accepted
    }

    fn fork(&mut self) -> Option<Box<dyn Matcher>> {
        // SAFETY: `self.matcher` is live and `Fork` only reads it.
        let forked = checked(unsafe { fsxg_matcher_fork(self.matcher.get()) }, "fork").ok()?;
        Some(Box::new(XgrammarMatcher {
            matcher: Exclusive(forked),
            compiler: Arc::clone(&self.compiler),
            fill_error: None,
            grammar_bytes: self.grammar_bytes,
        }))
    }

    fn take_fill_error(&mut self) -> Option<GrammarError> {
        self.fill_error.take()
    }

    fn memory_bytes(&mut self) -> usize {
        self.grammar_bytes
    }
}

/// The faithfulness oracle: every node kind and style the fold can emit is
/// compiled through the real vendored engine, so a shape cannot drift from what
/// the compiler accepts. A shape that only round-trips through our own
/// serialization proves nothing about whether xgrammar takes it.
#[cfg(test)]
mod tests {
    use formatspec_engine::XGRAMMAR_SCHEMA_VERSION;
    use formatspec_wire::{
        BARE_KEY_LITERAL_FORBIDDEN, BARE_KEY_PATTERN_FORBIDDEN, BARE_KEY_TERMINAL, StructuralTag,
    };
    use serde_json::{Value, json};

    use super::*;
    use crate::test_util::{STOP, STRING_DELIM, TOOL_CLOSE, TOOL_OPEN, byte_vocab, token_of};

    fn new_backend() -> XgrammarBackend {
        XgrammarBackend::try_new(&byte_vocab()).expect("backend")
    }

    /// A payload whose whole format is `node`.
    fn single_node_tag(node: Value) -> GrammarPayload {
        GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION,
            tag: StructuralTag::from_value(&json!({
                "type": "structural_tag", "format": node
            })),
            gate: formatspec_engine::Gate::default(),
        }
    }

    fn compiles(format: Value) -> Result<(), GrammarError> {
        new_backend().compile(&single_node_tag(format)).map(|_| ())
    }

    fn city_schema_matcher() -> Box<dyn Matcher> {
        json_schema_matcher(json!({"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]}))
    }

    fn json_schema_matcher(json_schema: Value) -> Box<dyn Matcher> {
        let schema = json!({
            "type": "json_schema", "json_schema": json_schema,
            "any_whitespace": false, "separators": [",", ":"],
        });
        new_backend()
            .compile(&single_node_tag(schema))
            .expect("the schema compiles")
    }

    fn accept_bytes(m: &mut dyn Matcher, bytes: &[u8]) {
        for &byte in bytes {
            assert!(
                m.accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced(),
                "the grammar refused {:?} from {:?}",
                char::from(byte),
                String::from_utf8_lossy(bytes),
            );
        }
    }

    #[test]
    fn a_compiled_grammar_reports_its_size_to_every_fork() {
        let mut small = city_schema_matcher();
        let size = small.memory_bytes();
        assert!(size > 0, "the shim reports the compiled grammar's bytes");
        let mut fork = small.fork().expect("forks");
        assert_eq!(fork.memory_bytes(), size, "a fork shares the grammar");

        let properties: serde_json::Map<String, Value> = (0..24)
            .map(|i| (format!("field_{i}"), json!({"type": "string"})))
            .collect();
        let required: Vec<String> = properties.keys().cloned().collect();
        let mut large = json_schema_matcher(
            json!({"type": "object", "properties": properties, "required": required}),
        );
        assert!(
            large.memory_bytes() > size,
            "a grammar with more states holds more masks"
        );
    }

    #[test]
    fn a_structural_stop_edge_completes_without_terminating_and_survives_fork_rollback() {
        let mut matcher = new_backend()
            .compile(&single_node_tag(json!({
                "type": "sequence",
                "elements": [
                    {"type": "token", "token": token_of(b'a').get()},
                    {"type": "token", "token": STOP.get()},
                ],
            })))
            .expect("structural stop edge compiles");

        assert!(
            !matcher
                .is_complete_without_stop_token()
                .expect("the backend answers at the start")
        );
        assert!(
            matcher
                .accept_token(token_of(b'a'))
                .expect("the prefix is decided")
                .is_advanced()
        );
        let mut fork = matcher.fork().expect("xgrammar matcher forks");
        assert!(
            !fork
                .is_complete_without_stop_token()
                .expect("the fork preserves the incomplete prefix")
        );

        let structural_stop = fork
            .accept_token(STOP)
            .expect("the grammar accepts its structural stop token");
        assert!(structural_stop.is_advanced());
        assert!(
            !structural_stop.status().expect("advanced").terminated,
            "the edge is structural because it was removed from xgrammar's stop set"
        );
        assert!(
            fork.is_complete_without_stop_token()
                .expect("the root is fully matched without stop termination")
        );
        assert!(
            !matcher
                .is_complete_without_stop_token()
                .expect("advancing the fork leaves the original unchanged")
        );

        let rollback = fork.rollback(1).expect("rollback structural stop edge");
        assert!(!rollback.terminated);
        assert!(
            !fork
                .is_complete_without_stop_token()
                .expect("rollback restores an incomplete root")
        );
        assert!(
            fork.accept_token(STOP)
                .expect("structural stop edge can be accepted again")
                .is_advanced()
        );
        assert!(
            fork.is_complete_without_stop_token()
                .expect("the replayed edge completes the root")
        );
    }

    /// A tool envelope: free text until the open token, then one constrained call.
    fn tool_envelope() -> Value {
        json!({
            "type": "token_triggered_tags",
            "trigger_tokens": [TOOL_OPEN],
            "at_least_one": false,
            "stop_after_first": true,
            "tags": [{
                "type": "tag",
                "begin": {"type": "token", "token": TOOL_OPEN},
                "content": {"type": "json_schema", "json_schema": {"type": "object"},
                            "any_whitespace": false, "separators": [",", ":"]},
                "end": {"type": "token", "token": TOOL_CLOSE},
            }],
        })
    }

    fn schema_node() -> Value {
        json!({"type": "json_schema", "json_schema": {"type": "object"},
               "any_whitespace": false, "separators": [",", ":"]})
    }

    /// "Either a tool call or schema-shaped output" as one grammar — an
    /// alternation of a triggered envelope with a schema — compiles, and then
    /// enforces nothing.
    ///
    /// This is the shape the fold must not build for a request carrying both
    /// tools and a `response_format`. A triggered envelope is "free text until a
    /// trigger token", so as one branch of an alternation its free region admits
    /// every token, and the schema it is offered alongside stops constraining
    /// anything. A grammar that compiles and permits everything is the worst
    /// outcome available: the request looks enforced and is not.
    ///
    /// A failure here is good news — it would mean the backend started
    /// constraining this shape too.
    #[test]
    fn an_alternation_of_a_triggered_envelope_with_a_schema_enforces_nothing() {
        let backend = new_backend();
        let mut matcher = backend
            .compile(&single_node_tag(json!({
                "type": "or",
                "elements": [tool_envelope(), schema_node()],
            })))
            .expect("xgrammar compiles the alternation");
        let mut mask = backend.allocate_mask();

        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(token_of(b'{')),
            "the schema branch can open an object"
        );
        assert!(
            mask.is_allowed(TokenId(TOOL_OPEN)),
            "the tool branch can open a call"
        );

        // Take the schema branch, then offer a byte no object admits after `{`.
        assert!(
            matcher
                .accept_token(token_of(b'{'))
                .expect("the backend decides")
                .is_advanced(),
            "the schema branch opens"
        );
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(token_of(b'z')),
            "the free region swallows it: nothing is being enforced"
        );
    }

    /// The shape that does work: an alternation of a bare tag with a schema, with
    /// no triggered wrapper, so both branches are constrained from the first token.
    ///
    /// This is what the fold builds for a request carrying tools and a
    /// `response_format`. A schema means the request must produce structure, so
    /// there is no prose to leave free — and with the free region gone the
    /// alternation constrains both branches, which is what the triggered form
    /// could not do.
    #[test]
    fn an_alternation_of_a_bare_tag_with_a_schema_constrains_both_branches() {
        let backend = new_backend();
        let call = json!({
            "type": "tag",
            "begin": {"type": "token", "token": TOOL_OPEN},
            "content": {"type": "json_schema", "json_schema": {"type": "object"},
                        "any_whitespace": false, "separators": [",", ":"]},
            "end": {"type": "token", "token": TOOL_CLOSE},
        });
        let mut matcher = backend
            .compile(&single_node_tag(json!({
                "type": "or",
                "elements": [call, schema_node()],
            })))
            .expect("compiles");
        let mut mask = backend.allocate_mask();

        matcher.fill_mask(&mut mask);
        assert!(mask.is_allowed(TokenId(TOOL_OPEN)), "a call may open");
        assert!(mask.is_allowed(token_of(b'{')), "or the schema may open");
        assert!(
            !mask.is_allowed(token_of(b'z')),
            "but prose may not: both branches are enforced from token 0"
        );

        // Committing to the schema branch keeps the schema enforced.
        assert!(
            matcher
                .accept_token(token_of(b'{'))
                .expect("the backend decides")
                .is_advanced(),
            "the schema branch opens"
        );
        matcher.fill_mask(&mut mask);
        assert!(
            !mask.is_allowed(token_of(b'z')),
            "the object schema still holds after its open brace"
        );
        assert!(mask.is_allowed(token_of(b'"')), "a key may follow");
    }

    /// The key-value surface: the `json` style carrying a token in place of the
    /// string quote plus the bare-key parameters, which is why it needs no style
    /// of its own.
    fn key_value_schema() -> Value {
        json!({
            "type": "json_schema",
            "style": "json",
            "json_schema": {"type": "object"},
            "any_whitespace": false,
            "separators": [",", ":"],
            "max_whitespace_cnt": 1,
            "require_object_root": true,
            "reject_unsupported": true,
            "strict_mode": false,
            "string_value_delimiter_token": STRING_DELIM,
            "additional_bare_key_terminal": BARE_KEY_TERMINAL,
            "bare_key_literal_forbidden": BARE_KEY_LITERAL_FORBIDDEN,
            "bare_key_pattern_forbidden": BARE_KEY_PATTERN_FORBIDDEN,
        })
    }

    /// AGENT-914: a `$ref` beside siblings is conjoined with its target, so the
    /// bare-key guards must see the siblings too. A sibling pattern that matches
    /// the empty key is refused rather than emitted as a nameless `{:`.
    #[test]
    fn a_property_names_ref_sibling_reaches_the_bare_key_guard() {
        let mut format = key_value_schema();
        format["json_schema"] = json!({"type": "object",
            "$defs": {"k": {"type": "string"}},
            "propertyNames": {"$ref": "#/$defs/k", "pattern": "^a*$"}});
        let error = compiles(format.clone()).expect_err("the empty key is refused");
        assert!(error.to_string().contains("empty bare key"), "{error}");
        format["json_schema"]["propertyNames"]["pattern"] = json!("^a+$");
        compiles(format).expect("a non-empty key pattern compiles");
    }

    #[test]
    fn every_node_kind_the_fold_emits_compiles() {
        let leaf = json!({"type": "const_string", "value": "x"});
        let cases: Vec<(&str, Value)> = vec![
            ("const_string", leaf.clone()),
            ("regex", json!({"type": "regex", "pattern": "[0-9]{1,9}"})),
            (
                "json_schema",
                json!({"type": "json_schema", "json_schema": {"type": "object"}}),
            ),
            ("json_schema{key_value}", key_value_schema()),
            ("token", json!({"type": "token", "token": TOOL_OPEN})),
            (
                "sequence",
                json!({"type": "sequence", "elements": [leaf.clone()]}),
            ),
            ("or", json!({"type": "or", "elements": [leaf.clone()]})),
            ("plus", json!({"type": "plus", "content": leaf.clone()})),
            (
                "optional",
                json!({"type": "optional", "content": leaf.clone()}),
            ),
            (
                "any_tokens",
                json!({
                    "type": "tag", "begin": "",
                    "content": {"type": "any_tokens", "exclude_tokens": [TOOL_CLOSE]},
                    "end": {"type": "token", "token": TOOL_CLOSE}
                }),
            ),
            (
                "any_text",
                json!({
                    "type": "optional",
                    "content": {
                        "type": "tag",
                        "begin": {"type": "token", "token": TOOL_OPEN},
                        "content": {"type": "sequence", "elements": [
                            {"type": "any_text", "excludes": ["</think>"]}
                        ]},
                        "end": {"type": "token", "token": TOOL_CLOSE}
                    }
                }),
            ),
            (
                "tag{token boundaries}",
                json!({
                    "type": "tag",
                    "begin": {"type": "token", "token": TOOL_OPEN},
                    "content": leaf.clone(),
                    "end": {"type": "token", "token": TOOL_CLOSE}
                }),
            ),
            (
                "tag{text boundaries}",
                json!({"type": "tag", "begin": "<call>", "content": leaf.clone(), "end": "</call>"}),
            ),
            (
                "token_triggered_tags",
                json!({
                    "type": "token_triggered_tags",
                    "trigger_tokens": [TOOL_OPEN],
                    "at_least_one": false,
                    "stop_after_first": false,
                    "tags": [{
                        "type": "tag",
                        "begin": {"type": "token", "token": TOOL_OPEN},
                        "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "call:get_weather"},
                            key_value_schema()
                        ]},
                        "end": {"type": "token", "token": TOOL_CLOSE}
                    }]
                }),
            ),
        ];
        for (kind, format) in cases {
            assert!(compiles(format).is_ok(), "{kind} must compile");
        }
    }

    #[test]
    fn a_non_ascii_property_name_compiles_and_stays_excluded() {
        let backend = new_backend();
        for property_name in ["\u{e9}t\u{e9}", "\u{1f600}"] {
            let mut matcher = backend
                .compile(&single_node_tag(json!({
                    "type": "json_schema",
                    "style": "json",
                    "json_schema": {
                        "type": "object",
                        "properties": {(property_name): {"type": "string"}},
                    },
                    "any_whitespace": false,
                    "separators": [",", ":"],
                    "strict_mode": false,
                })))
                .unwrap_or_else(|error| panic!("{property_name:?} must compile: {error}"));
            let mut mask = backend.allocate_mask();

            // Stop on the quote that would close an exact duplicate key.
            let prefix = format!("{{\"{property_name}\":\"x\",\"{property_name}");
            for byte in prefix.bytes() {
                assert!(
                    matcher
                        .accept_token(token_of(byte))
                        .expect("the backend decides")
                        .is_advanced(),
                    "byte {byte:#04x} belongs to a second {property_name:?} key"
                );
            }
            matcher.fill_mask(&mut mask);
            assert!(
                mask.is_allowed(token_of(b's')),
                "a longer {property_name:?} key may continue"
            );
            assert!(
                !mask.is_allowed(token_of(b'"')),
                "{property_name:?} may not close a second time"
            );
        }
    }

    #[test]
    fn a_nul_in_a_property_name_does_not_exclude_its_prefix() {
        let backend = new_backend();
        let mut matcher = backend
            .compile(&single_node_tag(json!({
                "type": "json_schema",
                "style": "json",
                "json_schema": {
                    "type": "object",
                    "properties": {"a\u{0}b": {"type": "string"}},
                },
                "any_whitespace": false,
                "separators": [",", ":"],
                "strict_mode": false,
            })))
            .expect("a NUL in a property name compiles");
        let mut mask = backend.allocate_mask();

        for byte in "{\"a".bytes() {
            assert!(
                matcher
                    .accept_token(token_of(byte))
                    .expect("the backend decides")
                    .is_advanced(),
                "byte {byte:#04x} opens an additional key"
            );
        }
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(token_of(b'"')),
            "\"a\" is an additional key, not the declared one"
        );
    }

    #[test]
    fn an_upstream_xml_style_compiles() {
        for style in ["minimax_xml", "deepseek_xml", "glm_xml"] {
            let format = json!({
                "type": "json_schema",
                "style": style,
                "any_whitespace": true,
                "json_schema": {"type": "object", "properties": {"a": {"type": "string"}}}
            });
            assert!(compiles(format).is_ok(), "style {style} must compile");
        }
    }

    #[test]
    fn an_unimplemented_style_is_rejected() {
        // A bespoke per-model style name must fail loudly rather than compile to
        // something subtly different.
        let result = compiles(json!({
            "type": "json_schema", "style": "gemma", "json_schema": {"type": "object"}
        }));
        assert!(result.is_err(), "a bespoke style must not silently compile");
    }

    /// The arguments node a V4.1 tool-call request compiles: the native
    /// `deepseek_v41_xml` style over a tool-arguments object, with the
    /// template's `json.dumps` separators and whitespace runs capped at one
    /// character between parameters.
    fn dsml_arguments_node(arguments: Value) -> Value {
        json!({
            "type": "json_schema", "style": "deepseek_v41_xml",
            "any_whitespace": true, "separators": [", ", ": "],
            "max_whitespace_cnt": 1, "require_object_root": true,
            "reject_unsupported": true, "strict_mode": false,
            "json_schema": arguments,
        })
    }

    /// The arguments object with one required string parameter `city`, the
    /// smallest schema that still forces a complete marker pair.
    fn city_arguments() -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}},
               "required": ["city"], "additionalProperties": false})
    }

    /// The arguments object with one required parameter `v`, the shape the
    /// per-parameter correlation rows drive.
    fn one_argument(parameter: Value) -> Value {
        json!({"type": "object", "properties": {"v": parameter},
               "required": ["v"], "additionalProperties": false})
    }

    /// One V4.1 parameter with the `string` attribute spelled out, for the
    /// refusal rows.
    ///
    /// The DSML tags are written by escape, so this file never carries the bare
    /// tags a host may strip from tool payloads.
    fn dsml_parameter_attr(key: &str, attribute: &str, value: &str) -> String {
        format!(
            "<\u{ff5c}DSML\u{ff5c} parameter name=\"{key}\" string=\"{attribute}\">{value}</\u{ff5c}DSML\u{ff5c} parameter>\n"
        )
    }

    /// One DSML parameter as the reference encoder writes it: the spaced open
    /// marker with the parameter's name and `string` attribute, the value, the
    /// spaced close marker, and the newline the reader requires after each
    /// parameter close. The attribute is `true` for a raw value and `false`
    /// for a JSON one.
    fn dsml_parameter(key: &str, string: bool, value: &str) -> String {
        dsml_parameter_attr(key, if string { "true" } else { "false" }, value)
    }

    /// The V3.2 marker pair: the same names with no space after the tag's
    /// fullwidth bar, the spelling V4.1 replaced.
    fn dsml_v32_parameter(key: &str, value: &str) -> String {
        format!(
            "<\u{ff5c}DSML\u{ff5c}parameter name=\"{key}\" string=\"true\">{value}</\u{ff5c}DSML\u{ff5c}parameter>"
        )
    }

    /// Whether a V4.1 arguments object lets `text` through byte by byte and
    /// still allows stopping once it has.
    fn dsml_writes(arguments: &Value, text: &str) -> bool {
        dsml_node_writes(&dsml_arguments_node(arguments.clone()), text)
    }

    /// Whether one V4.1 arguments node lets `text` through byte by byte and
    /// still allows stopping once it has.
    fn dsml_node_writes(node: &Value, text: &str) -> bool {
        let backend = new_backend();
        let mut matcher = backend
            .compile(&single_node_tag(node.clone()))
            .expect("the V4.1 arguments compile");
        let mut mask = backend.allocate_mask();
        for byte in text.bytes() {
            matcher.fill_mask(&mut mask);
            if !mask.is_allowed(token_of(byte)) {
                return false;
            }
            assert!(
                matcher
                    .accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced()
            );
        }
        matcher.fill_mask(&mut mask);
        mask.is_allowed(STOP)
    }

    /// The compile refusal for one V4.1 parameter `v`, the error-by-name rows.
    fn dsml_refusal(parameter: Value) -> String {
        refusal(dsml_arguments_node(one_argument(parameter)))
    }

    /// The native style reaches the vendored engine, and the grammar it builds
    /// spells the spaced marker pair the reference encoder writes — the
    /// attribute included, nothing looser.
    #[test]
    fn the_v4_1_style_compiles_and_spells_its_markers_exactly() {
        assert!(
            dsml_writes(&city_arguments(), &dsml_parameter("city", true, "Toulouse")),
            "the exact spaced pair is the whole parameter"
        );

        // The `string` attribute is part of the marker: dropped, or spelled with
        // a value the schema cannot imply, no byte of the value may follow.
        let dropped = "<\u{ff5c}DSML\u{ff5c} parameter name=\"city\">Toulouse</\u{ff5c}DSML\u{ff5c} parameter>".to_string();
        assert!(
            !dsml_writes(&city_arguments(), &dropped),
            "the attribute cannot be dropped: {dropped}"
        );
        assert!(
            !dsml_writes(
                &city_arguments(),
                &dsml_parameter_attr("city", "maybe", "Toulouse")
            ),
            "the attribute cannot be invented"
        );

        // Mid-marker the grammar is a literal: one byte short of the close
        // bracket only the close bracket is allowed.
        let backend = new_backend();
        let mut matcher = backend
            .compile(&single_node_tag(dsml_arguments_node(city_arguments())))
            .expect("the native engine compiles the V4.1 style");
        let mut mask = backend.allocate_mask();
        let head = "<\u{ff5c}DSML\u{ff5c} parameter name=\"city\" string=\"true\"";
        for byte in head.bytes() {
            assert!(
                matcher
                    .accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced(),
                "every byte of the open marker is forced"
            );
        }
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(token_of(b'>')),
            "the marker ends with its close bracket"
        );
        assert!(
            !mask.is_allowed(token_of(b'x')),
            "no other byte may end the attribute"
        );
    }

    /// The correlation the style is named for: `string="true"` frames a raw
    /// value, `string="false"` a JSON one, and the attribute belongs to the
    /// parameter's schema rather than to a guess from the value's bytes.
    #[test]
    fn a_v4_1_string_parameter_is_raw_and_an_integer_parameter_is_json() {
        let arguments = json!({"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city", "days"], "additionalProperties": false});
        let whole = format!(
            "{}{}",
            dsml_parameter("city", true, "Toulouse"),
            dsml_parameter("days", false, "3"),
        );
        assert!(
            dsml_writes(&arguments, &whole),
            "a raw string and a JSON integer"
        );

        let raw_days = format!(
            "{}{}",
            dsml_parameter("city", true, "Toulouse"),
            dsml_parameter("days", true, "3"),
        );
        assert!(
            !dsml_writes(&arguments, &raw_days),
            "an integer parameter is refused the raw form"
        );
        let quoted_city = format!(
            "{}{}",
            dsml_parameter("city", false, "\"Toulouse\""),
            dsml_parameter("days", false, "3"),
        );
        assert!(
            !dsml_writes(&arguments, &quoted_city),
            "a string parameter is refused the JSON form"
        );

        // `string="false"` frames its value tightly: padding is refused rather than
        // stripped, so a model cannot burn tokens on blanks the reader would discard.
        let padded = format!(
            "{}{}",
            dsml_parameter("city", true, "Toulouse"),
            dsml_parameter("days", false, " 3 "),
        );
        assert!(
            !dsml_writes(&arguments, &padded),
            "a JSON value may not be padded"
        );

        // Digits under `string="true"` are a string: the attribute says which
        // reader takes the bytes, so the value is never parsed against its look.
        let digits = one_argument(json!({"type": "string"}));
        assert!(
            dsml_writes(&digits, &dsml_parameter("v", true, "42")),
            "a string parameter may hold digits"
        );
        assert!(
            !dsml_writes(&digits, &dsml_parameter("v", false, "\"42\"")),
            "the same digits are not a JSON string unless the attribute says so"
        );
    }

    /// A raw V4.1 value runs to the first close tag its reader scans for, so a
    /// pattern that can spell that whole tag — the fullwidth bar bytes too, not
    /// just its ASCII lead — leaves the value no unambiguous end: `a` + close +
    /// `b` + close would read back as `a`. Such a pattern is refused by name,
    /// and so is a search that is not a whole match; a pattern over safe
    /// characters is enforced, with digits still a raw string.
    #[test]
    fn a_v4_1_bare_value_pattern_is_refused_or_enforced_by_what_it_can_spell() {
        // These can spell every byte of the close tag, bar bytes included.
        for pattern in ["^.*$", "^.+$", "^[^x]*$"] {
            let message = dsml_refusal(json!({"type": "string", "pattern": pattern}));
            assert!(
                message.contains("closing delimiter"),
                "{pattern}: {message}"
            );
        }
        for pattern in ["^https", "[a-z]+$", "abc"] {
            let message = dsml_refusal(json!({"type": "string", "pattern": pattern}));
            assert!(message.contains("anchored"), "{pattern}: {message}");
        }

        let slug = one_argument(json!({"type": "string", "pattern": "^[a-z-]+$"}));
        assert!(
            dsml_writes(&slug, &dsml_parameter("v", true, "my-collection")),
            "an anchored pattern over safe characters is enforced"
        );
        assert!(
            !dsml_writes(&slug, &dsml_parameter("v", true, "My Collection")),
            "the pattern is enforced, not dropped"
        );
        let digits = one_argument(json!({"type": "string", "pattern": "^[0-9]+$"}));
        assert!(
            dsml_writes(&digits, &dsml_parameter("v", true, "42")),
            "digits are still a raw string under string=\"true\""
        );
        assert!(!dsml_writes(&digits, &dsml_parameter("v", true, "4x")));
    }

    /// Without `reject_unsupported` a close-reaching pattern is not a refusal:
    /// the value falls back to the close-excluded run, so the pattern is no
    /// longer enforced — but the value still cannot spell its own close, the
    /// truncation the refusal exists to prevent.
    #[test]
    fn a_close_reaching_pattern_relaxes_to_the_close_excluded_run() {
        let mut node = dsml_arguments_node(one_argument(
            json!({"type": "string", "pattern": "^[^x]*$"}),
        ));
        node["reject_unsupported"] = json!(false);
        assert!(
            dsml_node_writes(&node, &dsml_parameter("v", true, "has an x in it")),
            "the pattern is relaxed, not enforced"
        );
        let close = "</\u{ff5c}DSML\u{ff5c} parameter>";
        assert!(
            !dsml_node_writes(
                &node,
                &dsml_parameter("v", true, &format!("head{close}tail"))
            ),
            "a relaxed value still cannot spell its own close"
        );
    }

    /// A container parameter is one JSON value in the template's own separators,
    /// and the schema's types hold all the way down it.
    #[test]
    fn a_v4_1_object_parameter_holds_nested_arrays_and_objects() {
        let arguments = json!({"type": "object",
            "properties": {"spec": {"type": "object",
                "properties": {
                    "host": {"type": "string"},
                    "ports": {"type": "array", "items": {"type": "integer"}},
                    "tags": {"type": "array", "items": {"type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"]}}},
                "required": ["host", "ports", "tags"]}},
            "required": ["spec"], "additionalProperties": false});
        let whole = dsml_parameter(
            "spec",
            false,
            r#"{"host": "localhost", "ports": [80, 443], "tags": [{"name": "a"}, {"name": "b"}]}"#,
        );
        assert!(
            dsml_writes(&arguments, &whole),
            "a container parameter is one JSON value"
        );

        let bad_item = dsml_parameter(
            "spec",
            false,
            r#"{"host": "localhost", "ports": [80, "443"], "tags": [{"name": "a"}]}"#,
        );
        assert!(
            !dsml_writes(&arguments, &bad_item),
            "the array's items are integers"
        );
        let bad_member = dsml_parameter(
            "spec",
            false,
            r#"{"host": "localhost", "ports": [80, 443], "tags": [{"label": "a"}]}"#,
        );
        assert!(
            !dsml_writes(&arguments, &bad_member),
            "the item's name is required"
        );
        assert!(
            !dsml_writes(
                &arguments,
                &dsml_parameter("spec", true, r#"{"host": "localhost"}"#)
            ),
            "an object parameter is not a raw string"
        );
    }

    /// A union gets one alternative per option, each with the attribute its own
    /// value shape implies — and the JSON alternative holds no JSON string, because the
    /// encoder writes every string raw.
    #[test]
    fn a_v4_1_union_parameter_takes_one_alternative_per_option() {
        let mode = one_argument(json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}));
        assert!(dsml_writes(&mode, &dsml_parameter("v", true, "abc")));
        // A JSON alternative is framed tightly: padding is refused rather than stripped.
        assert!(dsml_writes(&mode, &dsml_parameter("v", false, "7")));
        assert!(!dsml_writes(&mode, &dsml_parameter("v", false, " 7 ")));

        let typed = one_argument(json!({"type": ["string", "integer"]}));
        assert!(dsml_writes(&typed, &dsml_parameter("v", true, "x")));
        assert!(dsml_writes(&typed, &dsml_parameter("v", false, "9")));

        assert!(
            !dsml_writes(&mode, &dsml_parameter("v", false, "abc")),
            "the JSON alternative is not free prose"
        );
        assert!(
            !dsml_writes(&mode, &dsml_parameter("v", false, "\"abc\"")),
            "the JSON alternative holds no JSON string"
        );
    }

    /// A mixed enum and a const correlate the same way per value: a string value
    /// raw, every other literal in its JSON spelling, and nothing beside.
    #[test]
    fn a_v4_1_enum_or_const_parameter_takes_only_its_values() {
        let color = one_argument(json!({"enum": ["red", 3, null]}));
        assert!(
            dsml_writes(&color, &dsml_parameter("v", true, "red")),
            "a string value is raw"
        );
        assert!(
            dsml_writes(&color, &dsml_parameter("v", false, "3")),
            "an integer value is JSON"
        );
        assert!(
            dsml_writes(&color, &dsml_parameter("v", false, "null")),
            "a null value is JSON"
        );
        assert!(
            !dsml_writes(&color, &dsml_parameter("v", true, "blue")),
            "an enum holds its own strings"
        );
        assert!(
            !dsml_writes(&color, &dsml_parameter("v", false, "red")),
            "raw prose is not one of the JSON values"
        );
        assert!(
            !dsml_writes(&color, &dsml_parameter("v", true, "3")),
            "the integer value is not a raw string"
        );

        let fixed = one_argument(json!({"const": "shipped"}));
        assert!(dsml_writes(&fixed, &dsml_parameter("v", true, "shipped")));
        assert!(!dsml_writes(&fixed, &dsml_parameter("v", true, "other")));
        assert!(!dsml_writes(
            &fixed,
            &dsml_parameter("v", false, "\"shipped\"")
        ));

        let seven = one_argument(json!({"const": 7}));
        // A constant JSON value is framed tightly, like any other JSON alternative.
        assert!(dsml_writes(&seven, &dsml_parameter("v", false, "7")));
        assert!(!dsml_writes(&seven, &dsml_parameter("v", false, " 7 ")));
        assert!(!dsml_writes(&seven, &dsml_parameter("v", true, "7")));

        // A root constant object is a parameter list with one fixed parameter,
        // not a braced JSON object.
        let fixed_root = json!({"const": {"a": 1}});
        assert!(dsml_writes(&fixed_root, &dsml_parameter("a", false, "1")));
        assert!(!dsml_writes(&fixed_root, &dsml_parameter("a", false, "2")));
        assert!(!dsml_writes(&fixed_root, r#"{"a": 1}"#));
    }

    /// An untyped parameter offers both alternatives: the raw string, or a JSON value
    /// the encoder could have written — which is never a string, since a string
    /// is always written raw.
    #[test]
    fn an_untyped_v4_1_parameter_takes_the_raw_or_the_non_string_json_form() {
        let any = one_argument(json!({}));
        assert!(dsml_writes(&any, &dsml_parameter("v", true, "free text")));
        assert!(dsml_writes(&any, &dsml_parameter("v", false, "5")));
        assert!(dsml_writes(&any, &dsml_parameter("v", false, "[1, 2]")));
        assert!(
            !dsml_writes(&any, &dsml_parameter("v", false, "\"quoted\"")),
            "a JSON string is never written under string=\"false\""
        );
    }

    /// An `additionalProperties` schema types the dynamic parameters the same
    /// way a declared one does, so a regression cannot silently flip their
    /// attribute.
    #[test]
    fn a_typed_additional_property_correlates_its_attribute_like_a_declared_one() {
        let integers = json!({"type": "object", "additionalProperties": {"type": "integer"}});
        assert!(
            dsml_writes(&integers, &dsml_parameter("count", false, "3")),
            "an integer value is JSON under a typed additional property"
        );
        assert!(
            !dsml_writes(&integers, &dsml_parameter("count", true, "3")),
            "the raw form is refused for an integer additional property"
        );
        assert!(
            !dsml_writes(&integers, &dsml_parameter("count", false, "three")),
            "the JSON form is typed, not free prose"
        );

        let strings = json!({"type": "object", "additionalProperties": {"type": "string"}});
        assert!(
            dsml_writes(&strings, &dsml_parameter("note", true, "free text")),
            "a string value is raw under a typed additional property"
        );
        assert!(
            !dsml_writes(&strings, &dsml_parameter("note", false, "\"free text\"")),
            "the JSON form is refused for a string additional property"
        );
    }

    /// A `propertyNames` pattern constrains the dynamic keys themselves: a key
    /// the pattern refuses never opens its parameter.
    #[test]
    fn a_property_names_pattern_constrains_the_dynamic_keys() {
        let arguments = json!({"type": "object",
            "propertyNames": {"pattern": "^[a-z]+$"},
            "additionalProperties": {"type": "string"}});
        assert!(
            dsml_writes(&arguments, &dsml_parameter("alpha", true, "ok")),
            "a key the pattern accepts opens its parameter"
        );
        assert!(
            !dsml_writes(&arguments, &dsml_parameter("Alpha", true, "ok")),
            "a key the pattern refuses never opens its parameter"
        );
    }

    /// A declared name that can spell the attribute boundary or the parameter
    /// close tag forces a document the reference reader mis-frames, so under
    /// `reject_unsupported` the compile refuses it by name.
    #[test]
    fn a_declared_name_that_can_misframe_the_reader_is_refused_by_name() {
        fn named(name: &str) -> Value {
            let mut properties = serde_json::Map::new();
            properties.insert(name.to_string(), json!({"type": "string"}));
            json!({"type": "object", "properties": properties,
                   "required": [name], "additionalProperties": false})
        }

        let boundary = refusal(dsml_arguments_node(named("a\" string=\"true")));
        assert!(
            boundary.contains("property name"),
            "the attribute boundary in a name is refused: {boundary}"
        );

        let close = "</\u{ff5c}DSML\u{ff5c} parameter>";
        let framing = refusal(dsml_arguments_node(named(&format!("a{close}b"))));
        assert!(
            framing.contains("property name"),
            "the close tag in a name is refused: {framing}"
        );

        // Without reject_unsupported the name is served the way the reference
        // encoder writes it — the format's own breakage, not the grammar's.
        let mut node = dsml_arguments_node(named("a\" string=\"true"));
        node["reject_unsupported"] = json!(false);
        assert!(
            compiles(node).is_ok(),
            "without reject_unsupported a mis-framing name matches the reference encoder"
        );
    }

    /// A `$ref` parameter's suffix does not depend on its key, so one rule is
    /// shared per URI; it is allocated before the reference resolves, so a
    /// recursive schema terminates; and it carries the schema's types at every
    /// depth it is used.
    #[test]
    fn a_v4_1_ref_parameter_shares_one_rule_and_recurses() {
        let arguments = json!({
            "$defs": {
                "node": {"type": "object",
                    "properties": {"name": {"type": "string"}, "child": {"$ref": "#/$defs/node"}},
                    "required": ["name"]},
                "point": {"type": "object", "properties": {"x": {"type": "integer"}},
                    "required": ["x"]}},
            "type": "object",
            "properties": {
                "left": {"$ref": "#/$defs/point"},
                "right": {"$ref": "#/$defs/point"},
                "tree": {"$ref": "#/$defs/node"},
                "wrapped": {"type": "object",
                    "properties": {"inner": {"$ref": "#/$defs/point"}},
                    "required": ["inner"]}},
            "required": ["left", "right", "tree", "wrapped"],
            "additionalProperties": false});
        let whole = format!(
            "{}{}{}{}",
            dsml_parameter("left", false, r#"{"x": 1}"#),
            dsml_parameter("right", false, r#"{"x": 2}"#),
            dsml_parameter(
                "tree",
                false,
                r#"{"name": "a", "child": {"name": "b", "child": {"name": "c"}}}"#
            ),
            dsml_parameter("wrapped", false, r#"{"inner": {"x": 3}}"#),
        );
        assert!(
            dsml_writes(&arguments, &whole),
            "two parameters share one ref rule and a recursive ref terminates"
        );

        let bad_left = format!(
            "{}{}{}{}",
            dsml_parameter("left", false, r#"{"x": "1"}"#),
            dsml_parameter("right", false, r#"{"x": 2}"#),
            dsml_parameter("tree", false, r#"{"name": "a"}"#),
            dsml_parameter("wrapped", false, r#"{"inner": {"x": 3}}"#),
        );
        assert!(
            !dsml_writes(&arguments, &bad_left),
            "the point's x is an integer"
        );
        let bad_inner = format!(
            "{}{}{}{}",
            dsml_parameter("left", false, r#"{"x": 1}"#),
            dsml_parameter("right", false, r#"{"x": 2}"#),
            dsml_parameter("tree", false, r#"{"name": "a"}"#),
            dsml_parameter("wrapped", false, r#"{"inner": {"x": "3"}}"#),
        );
        assert!(
            !dsml_writes(&arguments, &bad_inner),
            "the ref inside a parameter's JSON carries the same types"
        );
        let bad_tree = format!(
            "{}{}{}{}",
            dsml_parameter("left", false, r#"{"x": 1}"#),
            dsml_parameter("right", false, r#"{"x": 2}"#),
            dsml_parameter("tree", false, r#"{"name": "a", "child": {"name": 5}}"#),
            dsml_parameter("wrapped", false, r#"{"inner": {"x": 3}}"#),
        );
        assert!(
            !dsml_writes(&arguments, &bad_tree),
            "the recursive ref keeps the node's own types"
        );
    }

    /// The rule cache is keyed by encoding context, so one definition resolves
    /// once per place it is used: as a root option it is the brace-less
    /// parameter list itself, inside a parameter's JSON it is a braced object.
    #[test]
    fn a_v4_1_ref_renders_braceless_at_the_root_and_braced_inside() {
        let arguments = json!({
            "$defs": {"entry": {"type": "object",
                "properties": {"k": {"type": "string"}},
                "required": ["k"], "additionalProperties": false}},
            "anyOf": [
                {"$ref": "#/$defs/entry"},
                {"type": "object", "properties": {"wrap": {"$ref": "#/$defs/entry"}},
                    "required": ["wrap"], "additionalProperties": false}]});
        assert!(
            dsml_writes(&arguments, &dsml_parameter("k", true, "v")),
            "the root option renders as a parameter list, not braced JSON"
        );
        assert!(
            dsml_writes(&arguments, &dsml_parameter("wrap", false, r#"{"k": "v"}"#)),
            "the same ref inside a parameter is braced JSON"
        );

        assert!(
            !dsml_writes(&arguments, r#"{"k": "v"}"#),
            "the root takes no braced JSON"
        );
        assert!(
            !dsml_writes(
                &arguments,
                &dsml_parameter("wrap", false, &dsml_parameter("k", true, "v"))
            ),
            "a parameter's value is not itself a parameter list"
        );
    }

    /// An arguments object with no properties is an empty parameter list: at
    /// most one character of framing whitespace, and nothing else.
    #[test]
    fn a_v4_1_arguments_object_with_no_properties_admits_only_whitespace() {
        let empty = json!({"type": "object", "properties": {}, "required": [],
            "additionalProperties": false});
        assert!(dsml_writes(&empty, ""), "no parameters is a complete call");
        assert!(
            dsml_writes(&empty, "\n"),
            "one character of framing whitespace"
        );
        assert!(
            !dsml_writes(&empty, "\n\n"),
            "the whitespace run stays capped"
        );
        assert!(
            !dsml_writes(&empty, &dsml_parameter("a", true, "x")),
            "an empty parameter list admits no parameter"
        );
        assert!(
            !dsml_writes(&empty, r#"{"a": 1}"#),
            "the root is a parameter list, not braced JSON"
        );

        let const_empty = json!({"const": {}});
        assert!(
            dsml_writes(&const_empty, ""),
            "a root constant object with no members reaches the same empty list"
        );
        assert!(
            !dsml_writes(&const_empty, &dsml_parameter("a", true, "x")),
            "and admits no parameter either"
        );
    }

    /// The root `{}` means "any arguments", so it is the parameter list itself
    /// and never one bare value: any name the template can write, either value
    /// form, any number of parameters — including none.
    #[test]
    fn an_unconstrained_v4_1_root_takes_any_parameter() {
        let any = json!({});
        assert!(dsml_writes(
            &any,
            &dsml_parameter("anything", true, "free text")
        ));
        assert!(dsml_writes(&any, &dsml_parameter("n", false, "5")));
        assert!(
            dsml_writes(
                &any,
                &format!(
                    "{}{}",
                    dsml_parameter("a", true, "x"),
                    dsml_parameter("b", false, "6")
                )
            ),
            "any number of parameters"
        );
        assert!(dsml_writes(&any, ""), "including none");
        assert!(
            dsml_writes(&any, &dsml_parameter("2fast 備考", true, "x")),
            "a generated name is any name the template writes"
        );
        assert!(
            !dsml_writes(&any, &dsml_parameter(" lead", true, "x")),
            "but not one a stripping reader reads as another"
        );
        assert!(
            !dsml_writes(&any, r#"{"a": 1}"#),
            "the root is not braced JSON"
        );
    }

    /// Every proper prefix of a parameter is a truncated marker — mid-marker,
    /// mid-attribute, mid-value, or mid-close — and a truncation must not
    /// announce a complete call.
    #[test]
    fn a_truncated_v4_1_parameter_never_terminates_the_document() {
        let backend = new_backend();
        let mut template = backend
            .compile(&single_node_tag(dsml_arguments_node(city_arguments())))
            .expect("the V4.1 arguments compile");
        let whole = dsml_parameter("city", true, "Toulouse");
        let mut mask = backend.allocate_mask();

        for cut in 1..whole.len() {
            let mut matcher = template.fork().expect("the grammar forks");
            for &byte in &whole.as_bytes()[..cut] {
                assert!(
                    matcher
                        .accept_token(token_of(byte))
                        .expect("the matcher decides")
                        .is_advanced(),
                    "byte {byte:#04x} of a cut at {cut} is on the grammar's path"
                );
            }
            matcher.fill_mask(&mut mask);
            assert!(
                !mask.is_allowed(STOP),
                "a cut at byte {cut} must not terminate the document"
            );
        }

        for &byte in whole.as_bytes() {
            assert!(
                template
                    .accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced()
            );
        }
        template.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(STOP),
            "the complete parameter closes the document"
        );
    }

    /// V3.2 wrote `｜DSML｜parameter` with no space; V4.1's markers are a new
    /// spelling, not a family the old ones still belong to.
    #[test]
    fn the_v4_1_style_refuses_the_unspaced_v3_2_markers() {
        let city = city_arguments();
        assert!(dsml_writes(
            &city,
            &dsml_parameter("city", true, "Toulouse")
        ));
        assert!(
            !dsml_writes(&city, &dsml_v32_parameter("city", "Toulouse")),
            "the unspaced V3.2 pair is refused"
        );

        // The space belongs to the close marker as much as to the open one: the
        // old close never terminates the value, so the call never completes.
        let spaced_open = "<\u{ff5c}DSML\u{ff5c} parameter name=\"city\" string=\"true\">Toulouse</\u{ff5c}DSML\u{ff5c}parameter>".to_string();
        assert!(
            !dsml_writes(&city, &spaced_open),
            "the unspaced close marker never ends the parameter"
        );
    }

    /// The style is read from the format node, not out of the caller's schema
    /// data, so a mention there is data: the grammar stays the JSON schema's own.
    #[test]
    fn a_user_schema_that_mentions_the_v4_1_style_still_compiles_as_json() {
        let backend = new_backend();
        let mut matcher = backend
            .compile(&single_node_tag(json!({
                "type": "json_schema",
                "style": "json",
                "json_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "default": {"style": "deepseek_v41_xml"},
                    "examples": [
                        {"city": "Toulouse", "style": "deepseek_v41_xml"},
                        {"type": "json_schema", "style": "deepseek_v41_xml"}
                    ]
                },
                "any_whitespace": false,
                "separators": [",", ":"]
            })))
            .unwrap_or_else(|error| {
                panic!("a mention in caller data is not a request for the style: {error}")
            });
        let mut mask = backend.allocate_mask();
        matcher.fill_mask(&mut mask);
        assert!(mask.is_allowed(token_of(b'{')), "the JSON object opens");
        assert!(
            !mask.is_allowed(token_of(b'<')),
            "a DSML parameter may not open: the mention is not a request for the style"
        );
        accept_bytes(matcher.as_mut(), br#"{"city":"Toulouse"}"#);
    }

    /// The V4.1 node inside the fold's triggered wrapper reaches the native
    /// engine as part of one grammar, and the wrapper keeps it enforced: no free
    /// region opens around the parameters.
    #[test]
    fn a_styled_node_nested_in_a_tag_wrapper_compiles_and_enforces() {
        let backend = new_backend();
        let wrapped = json!({
            "type": "token_triggered_tags",
            "trigger_tokens": [TOOL_OPEN],
            "at_least_one": false,
            "stop_after_first": false,
            "tags": [{
                "type": "tag",
                "begin": {"type": "token", "token": TOOL_OPEN},
                "content": {
                    "type": "sequence",
                    "elements": [
                        {"type": "const_string", "value": "call:get_weather"},
                        dsml_arguments_node(json!({
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                            "additionalProperties": false
                        }))
                    ]
                },
                "end": {"type": "token", "token": TOOL_CLOSE}
            }]
        });
        let mut matcher = backend
            .compile(&single_node_tag(wrapped))
            .expect("a nested V4.1 node compiles through the native engine");
        let mut mask = backend.allocate_mask();

        assert!(
            matcher
                .accept_token(TokenId(TOOL_OPEN))
                .expect("the backend decides")
                .is_advanced(),
            "the trigger opens the call"
        );
        accept_bytes(matcher.as_mut(), b"call:get_weather");
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(token_of(b'<')),
            "the DSML parameter may open"
        );
        assert!(
            !mask.is_allowed(token_of(b'z')),
            "the region after the call marker is not free"
        );

        let call = dsml_parameter("city", true, "Toulouse");
        accept_bytes(matcher.as_mut(), call.as_bytes());
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(TokenId(TOOL_CLOSE)),
            "the completed parameter lets the call close"
        );
    }

    /// Drive both matchers over `text` byte by byte, requiring identical masks and
    /// identical accept decisions at every step. Comparing whole masks, not just
    /// the accepts, is what makes this a language comparison rather than a
    /// spot-check.
    fn agree_over(backend: &XgrammarBackend, a: &mut dyn Matcher, b: &mut dyn Matcher, text: &str) {
        let (mut mask_a, mut mask_b) = (backend.allocate_mask(), backend.allocate_mask());
        for (step, byte) in text.bytes().enumerate() {
            a.fill_mask(&mut mask_a);
            b.fill_mask(&mut mask_b);
            assert_eq!(
                mask_a.words(),
                mask_b.words(),
                "masks diverge at step {step} of {text:?}"
            );
            let token = TokenId(u32::from(byte));
            assert_eq!(
                a.accept_token(token).expect("a decides"),
                b.accept_token(token).expect("b decides"),
                "accept decisions diverge on {:?} at step {step}",
                char::from(byte)
            );
        }
    }

    #[test]
    fn a_lone_json_schema_node_matches_the_native_schema_compile() {
        let backend = new_backend();
        let schema = r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}"#;
        let mut native = backend.compile_json_schema(schema).expect("native compile");
        let mut via_tag = backend
            .compile(&single_node_tag(json!({
                "type": "json_schema",
                "json_schema": serde_json::from_str::<Value>(schema).expect("schema"),
                "any_whitespace": false,
                "separators": [",", ":"]
            })))
            .expect("tag compile");
        agree_over(&backend, native.as_mut(), via_tag.as_mut(), r#"{"a":"x"}"#);
    }

    #[test]
    fn a_lone_regex_node_matches_the_native_regex_compile() {
        let backend = new_backend();
        let pattern = "[0-9]{1,4}";
        let mut native = backend.compile_regex(pattern).expect("native compile");
        let mut via_tag = backend
            .compile(&single_node_tag(
                json!({"type": "regex", "pattern": pattern}),
            ))
            .expect("tag compile");
        agree_over(&backend, native.as_mut(), via_tag.as_mut(), "1234");
    }

    /// Accept `token`, asserting the grammar advanced, and report termination.
    fn advance(matcher: &mut dyn Matcher, token: TokenId) -> bool {
        matcher
            .accept_token(token)
            .expect("the backend decides")
            .status()
            .expect("the grammar allows this token")
            .terminated
    }

    fn const_string_matcher(value: &str) -> (XgrammarBackend, Box<dyn Matcher>) {
        let backend = new_backend();
        let matcher = backend
            .compile(&single_node_tag(
                json!({"type": "const_string", "value": value}),
            ))
            .expect("compiles through xgrammar");
        (backend, matcher)
    }

    #[test]
    fn a_const_string_tag_drives_to_termination() {
        let (backend, mut matcher) = const_string_matcher("ab");
        let mut mask = backend.allocate_mask();

        let outcome = matcher.fill_mask(&mut mask);
        assert!(!outcome.terminated);
        assert!(matcher.take_fill_error().is_none());
        assert!(
            mask.is_allowed(token_of(b'a')),
            "the grammar must allow 'a'"
        );
        assert!(!mask.is_allowed(token_of(b'b')), "'b' is not yet reachable");

        assert!(!advance(matcher.as_mut(), token_of(b'a')));
        matcher.fill_mask(&mut mask);
        assert!(mask.is_allowed(token_of(b'b')));

        // Satisfying the grammar is not termination: xgrammar terminates once the
        // stop token is consumed, so the completed body leaves the matcher
        // accepting.
        assert!(!advance(matcher.as_mut(), token_of(b'b')));
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(STOP),
            "a satisfied grammar must allow stopping"
        );
        assert!(
            advance(matcher.as_mut(), STOP),
            "consuming the stop token terminates"
        );
    }

    #[test]
    fn a_token_the_grammar_forbids_is_refused_rather_than_failing() {
        let (_backend, mut matcher) = const_string_matcher("ab");
        // A refusal is the grammar's answer. Reporting it as a backend failure
        // would make a routine rejection indistinguishable from a broken matcher.
        assert_eq!(
            matcher.accept_token(token_of(b'z')).expect("an answer"),
            Accepted::Refused
        );
    }

    #[test]
    fn a_fork_advances_independently_of_its_source() {
        let (backend, mut matcher) = const_string_matcher("ab");
        let mut forked = matcher.fork().expect("xgrammar forks");
        // `advance` asserts the fork took the token; termination is not the point.
        let _ = advance(forked.as_mut(), token_of(b'a'));

        // The source is untouched, so it still expects the first byte.
        let mut mask = backend.allocate_mask();
        matcher.fill_mask(&mut mask);
        assert!(mask.is_allowed(token_of(b'a')));
    }

    #[test]
    fn a_prefix_probe_reports_its_length_without_committing() {
        let (backend, mut matcher) = const_string_matcher("ab");

        // Two of the three probed tokens are acceptable; the third diverges.
        let probe = [token_of(b'a'), token_of(b'b'), token_of(b'z')];
        assert_eq!(matcher.accepted_prefix_len(&probe), 2);
        assert!(
            matcher.take_fill_error().is_none(),
            "the rollback must succeed"
        );

        // The probe did not commit, so the matcher still expects the first byte.
        let mut mask = backend.allocate_mask();
        matcher.fill_mask(&mut mask);
        assert!(
            mask.is_allowed(token_of(b'a')),
            "a probe must leave the matcher where it was"
        );
    }

    /// Keyed narrower, the cache would hand a grammar the wrong stop set silently.
    #[test]
    fn a_compiler_is_reused_per_stop_classification() {
        let backend = new_backend();
        let with_stop = backend.compiler_for(&[STOP]).expect("builds");
        let structural = backend.compiler_for(&[]).expect("builds");
        assert!(
            !Arc::ptr_eq(&with_stop, &structural),
            "a grammar that places the stop id needs its own classification"
        );
        assert!(
            Arc::ptr_eq(
                &with_stop,
                &backend.compiler_for(&[STOP]).expect("resident")
            ),
            "a resident classification must not re-ingest the vocabulary"
        );
    }

    /// Each retained compiler costs a re-ingested vocabulary, so the bound and
    /// the recency order both matter: promotion must save an entry from
    /// eviction, and eviction must take the least recently used one.
    #[test]
    fn the_cache_evicts_the_least_recently_used_classification() {
        let backend = new_backend();
        let first = backend.compiler_for(&[token_of(b'a')]).expect("builds");
        let second = backend.compiler_for(&[token_of(b'b')]).expect("builds");
        backend.compiler_for(&[token_of(b'c')]).expect("builds");
        backend.compiler_for(&[token_of(b'd')]).expect("builds");

        // Promoting the oldest entry hands the eviction to the next-oldest.
        assert!(Arc::ptr_eq(
            &first,
            &backend.compiler_for(&[token_of(b'a')]).expect("resident")
        ));
        backend.compiler_for(&[STOP]).expect("evicts one entry");
        assert_eq!(backend.lock_compilers().len(), COMPILER_CACHE_CAPACITY);

        assert!(
            Arc::ptr_eq(
                &first,
                &backend.compiler_for(&[token_of(b'a')]).expect("promoted")
            ),
            "the promoted entry must survive the eviction"
        );
        assert!(
            !Arc::ptr_eq(
                &second,
                &backend.compiler_for(&[token_of(b'b')]).expect("rebuilds")
            ),
            "the least-recently-used entry must have been evicted"
        );
    }

    /// The `Send`/`Sync` contract on [`Compiler`] asserts concurrent compiles
    /// through one handle are sound; exercise it rather than assert it.
    #[test]
    fn distinct_payloads_compile_in_parallel_through_one_compiler() {
        let backend = new_backend();
        std::thread::scope(|scope| {
            for value in ["a", "b", "c", "d", "e", "f", "g", "h"] {
                let backend = &backend;
                scope.spawn(move || {
                    let mut matcher = backend
                        .compile(&single_node_tag(
                            json!({"type": "const_string", "value": value}),
                        ))
                        .expect("compiles");
                    let mut mask = backend.allocate_mask();
                    matcher.fill_mask(&mut mask);
                    assert!(
                        mask.is_allowed(token_of(value.as_bytes()[0])),
                        "each matcher must speak its own payload's language"
                    );
                    assert!(
                        !mask.is_allowed(token_of(b'z')),
                        "each matcher must speak only its own payload's language"
                    );
                });
            }
        });
        assert_eq!(
            backend.lock_compilers().len(),
            1,
            "every thread must share the model classification's compiler"
        );
    }

    #[test]
    fn a_stop_classification_is_a_set_not_a_sequence() {
        let backend = new_backend();
        let forward = backend
            .compiler_for(&[STOP, token_of(b'a')])
            .expect("builds");
        let reordered = backend
            .compiler_for(&[token_of(b'a'), STOP, token_of(b'a')])
            .expect("resident");
        assert!(
            Arc::ptr_eq(&forward, &reordered),
            "order and repeats must not multiply compiler entries"
        );
    }

    #[test]
    fn distinct_payloads_compile_through_one_compiler() {
        let backend = new_backend();
        for value in ["a", "b"] {
            backend
                .compile(&single_node_tag(
                    json!({"type": "const_string", "value": value}),
                ))
                .expect("compiles");
        }
        assert_eq!(
            backend.lock_compilers().len(),
            1,
            "both payloads leave the model's stop set intact"
        );
    }

    #[test]
    fn a_malformed_tag_is_a_compile_error_not_a_panic() {
        // `Box<dyn Matcher>` is not `Debug`, so discard the Ok side before
        // asserting on the error.
        let result = new_backend()
            .compile(&single_node_tag(json!({"type": "not_a_real_node_kind"})))
            .map(|_| ());
        assert!(
            matches!(result, Err(GrammarError::Compile(_))),
            "an unknown node kind must be a compile error, got {result:?}"
        );
    }

    /// The node the fold emits for Qwen's `<parameter=...>` arguments.
    fn qwen_arguments_node(arguments: Value) -> Value {
        json!({
            "type": "json_schema", "style": "qwen_xml", "any_whitespace": true,
            "separators": [",", ":"], "max_whitespace_cnt": 1,
            "require_object_root": true, "reject_unsupported": true, "strict_mode": false,
            "json_schema": arguments,
        })
    }

    /// The arguments node for one required parameter `v`.
    fn qwen_xml_node(parameter: Value) -> Value {
        qwen_arguments_node(json!({"type": "object", "properties": {"v": parameter},
                                   "required": ["v"], "additionalProperties": false}))
    }

    /// Whether the Qwen template's own spelling of `value` reads to the end of the
    /// arguments, where the grammar may stop.
    fn qwen_writes(parameter: &Value, value: &str) -> bool {
        let mut m = new_backend()
            .compile(&single_node_tag(qwen_xml_node(parameter.clone())))
            .expect("the parameter compiles");
        let text = format!("<parameter=v>\n{value}\n</parameter>\n");
        let mut mask = new_backend().allocate_mask();
        for byte in text.bytes() {
            m.fill_mask(&mut mask);
            if !mask.is_allowed(token_of(byte)) {
                return false;
            }
            assert!(
                m.accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced()
            );
        }
        m.fill_mask(&mut mask);
        mask.is_allowed(STOP)
    }

    fn refusal(node: Value) -> String {
        match compiles(node) {
            Err(GrammarError::Compile(message)) => message,
            other => panic!("expected a compile refusal, got {other:?}"),
        }
    }

    fn qwen_refusal(parameter: Value) -> String {
        refusal(qwen_xml_node(parameter))
    }

    const M3_NS: &str = "]<]minimax[>[";

    /// The node the fold emits for a MiniMax-M3 tool's arguments; `paired`
    /// is the strict fold's tag pairing, which an envelope drops.
    fn m3_arguments_node(arguments: Value, paired: bool) -> Value {
        let mut node = json!({
            "type": "json_schema", "style": "minimax_m3_xml", "xml_tag_prefix": M3_NS,
            "any_whitespace": true, "separators": [",", ":"], "max_whitespace_cnt": 1,
            "require_object_root": true, "reject_unsupported": true, "strict_mode": false,
            "json_schema": arguments,
        });
        if paired {
            node["xml_require_paired_tags"] = json!(true);
        }
        node
    }

    /// One M3 member, as the chat template's `to_xml` renders it.
    fn m3_member(key: &str, body: &str) -> String {
        format!("{M3_NS}<{key}>{body}{M3_NS}</{key}>")
    }

    /// Whether the unpaired M3 arguments node for `arguments` lets `text`
    /// through byte by byte and may stop after it.
    fn m3_writes(arguments: &Value, text: &str) -> bool {
        m3_writes_with(arguments, false, text)
    }

    /// [`m3_writes`] for the node paired or not, as the fold emits it.
    fn m3_writes_with(arguments: &Value, paired: bool, text: &str) -> bool {
        let backend = new_backend();
        let mut m = backend
            .compile(&single_node_tag(m3_arguments_node(
                arguments.clone(),
                paired,
            )))
            .expect("the M3 arguments compile");
        let mut mask = backend.allocate_mask();
        for byte in text.bytes() {
            m.fill_mask(&mut mask);
            if !mask.is_allowed(token_of(byte)) {
                return false;
            }
            assert!(
                m.accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced()
            );
        }
        m.fill_mask(&mut mask);
        mask.is_allowed(STOP)
    }

    /// MiniMax-M3 spells a key as its member tag, and the template writes any
    /// key there verbatim, so a key the schema does not list may be any name
    /// the reader takes back: CJK, spaces, punctuation. Held to an identifier
    /// charset the model rewrites `備考` as `remarks` (AGENT-921). A name with
    /// a tag delimiter, a control character or leading whitespace stays
    /// refused: the reader drops a tag whose name is blank.
    #[test]
    fn an_m3_any_key_object_takes_any_tag_name_the_template_writes() {
        let open = json!({"type": "object"});
        for key in [
            "備考",
            "Offset (°C)",
            "メール通知",
            "温度 (°C)",
            "some-key.v2",
            "a:b",
            "emoji 🙂",
            "Ünïcödé",
            "trailing ",
            "a\u{3000}b",
            "a/b",
            "km/h",
            "a/",
        ] {
            assert!(m3_writes(&open, &m3_member(key, "x")), "{key:?}");
        }
        for key in [
            "/b",
            " lead",
            "a\tb",
            "a<b",
            "a\nb",
            "",
            "\u{3000}",
            "\u{a0}lead",
            "\u{2003}",
            "a\u{85}b",
            "a\u{9f}b",
        ] {
            assert!(!m3_writes(&open, &m3_member(key, "x")), "{key:?}");
        }
        let nested = json!({"type": "object",
            "properties": {"data": {"type": "object", "additionalProperties": {"type": "string"}}},
            "required": ["data"]});
        assert!(m3_writes(
            &nested,
            &m3_member(
                "data",
                &(m3_member("値", "1") + &m3_member("Offset (°C)", "-2"))
            )
        ));
        assert!(m3_writes(
            &nested,
            &m3_member("data", &m3_member("a/b", "1"))
        ));
        assert!(!m3_writes(
            &nested,
            &m3_member("data", &m3_member("/b", "1"))
        ));
    }

    /// An undeclared key beside declared ones may be any tag name but a
    /// declared one, non-ASCII names included.
    #[test]
    fn an_m3_undeclared_key_excludes_the_declared_names() {
        let arguments = json!({"type": "object",
            "properties": {"備考": {"type": "string"}}, "required": ["備考"],
            "minProperties": 2, "additionalProperties": {"type": "string"}});
        let declared = m3_member("備考", "a");
        for extra in ["値", "備", "備考2", "Offset (°C)", "x"] {
            assert!(
                m3_writes(&arguments, &(declared.clone() + &m3_member(extra, "b"))),
                "{extra:?}"
            );
        }
        assert!(!m3_writes(
            &arguments,
            &(declared.clone() + &m3_member("備考", "b"))
        ));
    }

    /// A tool's top-level keys are its call's member tags, which have no
    /// enclosing tag to hold them as a JSON leaf, so the root keeps every
    /// undeclared key its schema admits under the strict fold's tag pairing
    /// too, closed by any name the key takes. Pairing once dropped them all, so
    /// the model wrote an empty call for a key it had already named
    /// (AGENT-920). Below the root the paired policy still drops them.
    #[test]
    fn a_paired_m3_root_takes_undeclared_keys() {
        let strings = json!({"type": "object", "additionalProperties": {"type": "string"}});
        let numbers = json!({"type": "object", "additionalProperties": {"type": "number"}});
        let open = json!({"type": "object"});
        let beside = json!({"type": "object",
            "properties": {"id": {"type": "string"}}, "required": ["id"],
            "additionalProperties": {"type": "string"}});
        let unlisted = json!({"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]});
        let id = m3_member("id", "A-17");
        let city = m3_member("city", "Paris");
        for (arguments, text) in [
            (
                &strings,
                m3_member("備考", "要確認") + &m3_member("担当者", "山田"),
            ),
            (&strings, m3_member("remarks", "x")),
            (&strings, m3_member("Unit price (€)", "12.50")),
            (&numbers, m3_member("Offset (°C)", "-2.5")),
            (
                &open,
                m3_member("値", "42") + &m3_member("メール通知", "true"),
            ),
            (&open, m3_member("note", "x")),
            (&beside, id.clone() + &m3_member("備考", "要確認")),
            (&beside, id.clone() + &m3_member("note", "x")),
            (&beside, id.clone()),
            (&unlisted, city.clone() + &m3_member("備考", "x")),
        ] {
            assert!(m3_writes_with(arguments, true, &text), "{arguments} {text}");
        }
        for (arguments, text) in [
            (&numbers, m3_member("Offset (°C)", "warm")),
            (&beside, m3_member("備考", "要確認")),
            (&beside, id.clone() + &m3_member("id", "B")),
            (&strings, m3_member("/b", "x")),
        ] {
            assert!(
                !m3_writes_with(arguments, true, &text),
                "{arguments} {text}"
            );
        }
        let closed = json!({"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"],
            "additionalProperties": false});
        assert!(!m3_writes_with(
            &closed,
            true,
            &(city.clone() + &m3_member("note", "x"))
        ));
        let nested = json!({"type": "object",
            "properties": {"data": unlisted}, "required": ["data"],
            "additionalProperties": false});
        assert!(m3_writes_with(&nested, true, &m3_member("data", &city)));
        assert!(!m3_writes_with(
            &nested,
            true,
            &m3_member("data", &(city + &m3_member("note", "x")))
        ));
    }

    /// A member tag may not start as M3's invoke head does, `<invoke name="`:
    /// the reader takes such a tag for the next call and cuts this one short.
    #[test]
    fn an_m3_key_never_spells_the_invoke_head() {
        let open = json!({"type": "object"});
        let beside = json!({"type": "object",
            "properties": {"a": {"type": "string"}}, "required": ["a"],
            "minProperties": 2, "additionalProperties": {"type": "string"}});
        for key in [
            "invoke",
            "invoke name",
            "invoke name=x",
            "invoke name=\"",
            "invoke name=\"f\"",
        ] {
            let refused = key.starts_with("invoke name=\"");
            assert_eq!(m3_writes(&open, &m3_member(key, "x")), !refused, "{key:?}");
            assert_eq!(
                m3_writes(&beside, &(m3_member("a", "x") + &m3_member(key, "y"))),
                !refused,
                "{key:?}"
            );
        }
    }

    /// An object whose only properties are false schemas folds them into its
    /// forbidden names, and its variable keys still exclude them.
    #[test]
    fn an_m3_object_of_forbidden_properties_excludes_them() {
        let arguments = json!({"type": "object",
            "properties": {"備考": false, "bar": false}, "additionalProperties": true});
        for key in ["備考2", "備", "barn", "x"] {
            assert!(m3_writes(&arguments, &m3_member(key, "x")), "{key:?}");
        }
        for key in ["備考", "bar"] {
            assert!(!m3_writes(&arguments, &m3_member(key, "x")), "{key:?}");
        }
    }

    /// The exclusion trie escapes each declared codepoint into a char class:
    /// an astral one takes the 8-digit escape, and one that is special inside
    /// a class (`]`, `-`) stays literal there.
    #[test]
    fn an_m3_undeclared_key_excludes_astral_and_class_special_names() {
        let arguments = json!({"type": "object",
            "properties": {"a-]🙂": {"type": "string"}}, "required": ["a-]🙂"],
            "minProperties": 2, "additionalProperties": {"type": "string"}});
        let declared = m3_member("a-]🙂", "a");
        for extra in ["a-]", "a-]🙂x", "a-x", "🙂", "a-]🙃"] {
            assert!(
                m3_writes(&arguments, &(declared.clone() + &m3_member(extra, "b"))),
                "{extra:?}"
            );
        }
        assert!(!m3_writes(
            &arguments,
            &(declared.clone() + &m3_member("a-]🙂", "b"))
        ));
    }

    /// One flat XML style's root key position: the style, the separators its
    /// FormatSpec node states, how its template writes one string member, and
    /// the keys it refuses besides the common ones (Qwen's `a>b` is the key
    /// `a` and a value starting `b>`, so only the other styles list it).
    struct KeyStyle {
        style: &'static str,
        separators: Option<[&'static str; 2]>,
        member: fn(&str, &str) -> String,
        delimiters: &'static [&'static str],
    }

    /// Every flat XML style. DSML's tags are written by escape so this file
    /// never carries the bare tags a host may strip.
    fn key_styles() -> [KeyStyle; 7] {
        [
            KeyStyle {
                style: "qwen_xml",
                separators: Some([",", ":"]),
                member: |k, v| format!("<parameter={k}>\n{v}\n</parameter>\n"),
                delimiters: &[],
            },
            KeyStyle {
                style: "glm_xml",
                separators: None,
                member: |k, v| format!("<arg_key>{k}</arg_key><arg_value>{v}</arg_value>"),
                delimiters: &["a>b"],
            },
            KeyStyle {
                style: "hy_v4_xml",
                separators: None,
                member: |k, v| {
                    format!(
                        "<arg_key:opensource>{k}</arg_key:opensource>\
                         <arg_value:opensource>{v}</arg_value:opensource>"
                    )
                },
                delimiters: &["a>b"],
            },
            KeyStyle {
                style: "minimax_xml",
                separators: Some([",", ":"]),
                member: |k, v| format!("<parameter name=\"{k}\">{v}</parameter>"),
                delimiters: &["a\"b", "a>b"],
            },
            KeyStyle {
                style: "deepseek_xml",
                separators: Some([",", ":"]),
                member: |k, v| {
                    format!(
                        "<\u{ff5c}DSML\u{ff5c}parameter name=\"{k}\" string=\"true\">{v}\
                         </\u{ff5c}DSML\u{ff5c}parameter>"
                    )
                },
                delimiters: &["a\"b", "a>b", "a\u{ff5c}b"],
            },
            KeyStyle {
                style: "deepseek_v41_xml",
                separators: Some([", ", ": "]),
                member: |k, v| dsml_parameter(k, true, v),
                delimiters: &["a\"b", "a>b", "a\u{ff5c}b"],
            },
            KeyStyle {
                style: "deepseek_v4_xml",
                separators: Some([", ", ": "]),
                member: |k, v| {
                    format!(
                        "<\u{ff5c}DSML\u{ff5c}parameter name=\"{k}\" string=\"true\">{v}\
                         </\u{ff5c}DSML\u{ff5c}parameter>\n"
                    )
                },
                delimiters: &["a\"b", "a>b", "a\u{ff5c}b"],
            },
        ]
    }

    impl KeyStyle {
        fn node(&self, arguments: Value) -> Value {
            let mut node = json!({
                "type": "json_schema", "style": self.style, "any_whitespace": true,
                "max_whitespace_cnt": 1, "require_object_root": true,
                "reject_unsupported": true, "strict_mode": false, "json_schema": arguments,
            });
            if let Some(separators) = self.separators {
                node["separators"] = json!(separators);
            }
            node
        }

        /// Whether the arguments node for `arguments` lets `text` through byte
        /// by byte and may stop after it.
        fn writes(&self, arguments: &Value, text: &str) -> bool {
            let backend = new_backend();
            let mut m = backend
                .compile(&single_node_tag(self.node(arguments.clone())))
                .unwrap_or_else(|error| panic!("{}: {error}", self.style));
            let mut mask = backend.allocate_mask();
            for byte in text.bytes() {
                m.fill_mask(&mut mask);
                if !mask.is_allowed(token_of(byte)) {
                    return false;
                }
                assert!(
                    m.accept_token(token_of(byte))
                        .expect("the matcher decides")
                        .is_advanced()
                );
            }
            m.fill_mask(&mut mask);
            mask.is_allowed(STOP)
        }
    }

    /// Every XML style's template writes a key the schema does not list
    /// verbatim, so an undeclared key may be any name its reader takes back:
    /// CJK, spaces, punctuation, a Latin-1 sign before a hex letter. Held to
    /// an identifier charset the model rewrites `備考` as `remarks`
    /// (AGENT-920). A key with the style's own delimiter, an angle bracket or
    /// a control character, a blank key, and one that starts with whitespace
    /// stay refused. A trailing space is the stripping readers' to drop.
    #[test]
    fn an_xml_any_key_object_takes_any_key_the_template_writes() {
        let open = json!({"type": "object", "additionalProperties": {"type": "string"}});
        for style in key_styles() {
            for key in [
                "備考",
                "Offset (°C)",
                "メール通知",
                "some-key.v2",
                "a:b",
                "a/b",
                "emoji 🙂",
                "Ünïcödé",
                "é1",
                "a\u{3000}b",
                "trail ",
                "trail\u{2003}",
            ] {
                assert!(
                    style.writes(&open, &(style.member)(key, "x")),
                    "{} {key:?}",
                    style.style
                );
            }
            for key in [
                "",
                " lead",
                "a\tb",
                "a<b",
                "a\nb",
                "\u{3000}",
                "\u{a0}lead",
                "a\u{85}b",
            ]
            .iter()
            .chain(style.delimiters)
            {
                assert!(
                    !style.writes(&open, &(style.member)(key, "x")),
                    "{} {key:?}",
                    style.style
                );
            }
        }
    }

    /// An undeclared key beside declared ones may be any key but a declared
    /// or forbidden one, non-ASCII names included; the exclusion is exact, so
    /// a prefix, an extension or an inner space still passes. A declared name
    /// with whitespace after it is refused too, since a stripping reader
    /// would read it as the declared name.
    #[test]
    fn an_xml_undeclared_key_excludes_exactly_the_declared_names() {
        let arguments = json!({"type": "object",
            "properties": {"備考": {"type": "string"}, "gone": false}, "required": ["備考"],
            "minProperties": 2, "additionalProperties": {"type": "string"}});
        for style in key_styles() {
            let declared = (style.member)("備考", "a");
            for extra in [
                "値",
                "備",
                "備考2",
                "備考 x",
                "Offset (°C)",
                "gon",
                "gone2",
                "gon ",
            ] {
                assert!(
                    style.writes(
                        &arguments,
                        &(declared.clone() + &(style.member)(extra, "b"))
                    ),
                    "{} {extra:?}",
                    style.style
                );
            }
            for extra in ["備考", "gone", "備考 ", "備考\u{3000} ", "gone ", " 備考"] {
                assert!(
                    !style.writes(
                        &arguments,
                        &(declared.clone() + &(style.member)(extra, "b"))
                    ),
                    "{} {extra:?}",
                    style.style
                );
            }
        }
    }

    /// A declared or forbidden name with whitespace at its edge is excluded as
    /// the name a stripping reader reads it as, so the undeclared branch
    /// cannot spell it again: the declared `id ` refuses `id`, `id ` and
    /// `id  ` as undeclared keys (each would carry a value past `id `'s own
    /// schema), the declared ` lead` refuses `lead`, and the forbidden
    /// `gone ` refuses `gone` and `gone `.
    #[test]
    fn an_xml_undeclared_key_excludes_a_name_with_edge_whitespace() {
        let arguments = json!({"type": "object",
            "properties": {
                "id ": {"type": "string", "maxLength": 1},
                " lead": {"type": "string", "maxLength": 1},
                "gone ": false,
            },
            "additionalProperties": {"type": "string"}});
        for style in key_styles() {
            for declared in ["id ", " lead"] {
                assert!(
                    style.writes(&arguments, &(style.member)(declared, "1")),
                    "{} {declared:?}",
                    style.style
                );
            }
            for extra in ["x", "id x", "idx", "leadx", "gone2", "gon "] {
                assert!(
                    style.writes(&arguments, &(style.member)(extra, "oops")),
                    "{} {extra:?}",
                    style.style
                );
            }
            for extra in ["id ", "id", "id  ", "lead", "lead ", "gone", "gone "] {
                assert!(
                    !style.writes(&arguments, &(style.member)(extra, "oops")),
                    "{} {extra:?}",
                    style.style
                );
            }
        }
        // MiniMax-M3's readers keep a trailing space, so its exclusion stays
        // exact.
        let arguments = json!({"type": "object",
            "properties": {"gone ": false}, "additionalProperties": true});
        assert!(m3_writes(&arguments, &m3_member("gone", "x")));
        assert!(!m3_writes(&arguments, &m3_member("gone ", "x")));
    }

    /// A declared key holding a Latin-1 character before a hex digit, `°C` or
    /// `é1`, is one the model can write. The grammar printer spelled `°` as
    /// `\xb0`, which the compiler reads back with every hex digit after it, so
    /// `°C` became U+0B0C and the declared key was unwritable.
    #[test]
    fn a_declared_key_with_a_latin1_sign_before_a_hex_digit_is_writable() {
        for style in key_styles() {
            for key in ["Offset (°C)", "é1", "µA"] {
                let arguments = json!({"type": "object",
                    "properties": {key: {"type": "string"}}, "required": [key]});
                assert!(
                    style.writes(&arguments, &(style.member)(key, "x")),
                    "{} {key:?}",
                    style.style
                );
            }
        }
        let arguments = json!({"type": "object",
            "properties": {"Offset (°C)": {"type": "string"}}, "required": ["Offset (°C)"]});
        assert!(m3_writes(&arguments, &m3_member("Offset (°C)", "x")));
    }

    /// A `propertyNames` schema at the root is generated in the style's key
    /// alphabet, not the identifier charset, and keeps its own constraints:
    /// a length counts codepoints, an `enum` spells its non-ASCII members,
    /// and a pattern stays confined to what the key may hold (AGENT-924).
    #[test]
    fn an_xml_property_names_key_takes_the_styles_alphabet() {
        let bounded = json!({"type": "object", "propertyNames": {"maxLength": 4},
            "additionalProperties": {"type": "string"}});
        let named = json!({"type": "object",
            "propertyNames": {"enum": ["備考", "Offset (°C)"]},
            "additionalProperties": {"type": "string"}});
        let patterned = json!({"type": "object", "propertyNames": {"pattern": "^[^a-z]+$"},
            "additionalProperties": {"type": "string"}});
        for style in key_styles() {
            let member = |key: &str| (style.member)(key, "x");
            for key in ["備考", "a b", "abcd", "°C"] {
                assert!(
                    style.writes(&bounded, &member(key)),
                    "{} {key:?}",
                    style.style
                );
            }
            for key in ["abcde", "a b ", " ab", "", "a<b"] {
                assert!(
                    !style.writes(&bounded, &member(key)),
                    "{} {key:?}",
                    style.style
                );
            }
            for key in ["備考", "Offset (°C)"] {
                assert!(
                    style.writes(&named, &member(key)),
                    "{} {key:?}",
                    style.style
                );
            }
            for key in ["備", "x"] {
                assert!(
                    !style.writes(&named, &member(key)),
                    "{} {key:?}",
                    style.style
                );
            }
            for key in ["備考", "ABC"] {
                assert!(
                    style.writes(&patterned, &member(key)),
                    "{} {key:?}",
                    style.style
                );
            }
            for key in ["abc", "A<B"] {
                assert!(
                    !style.writes(&patterned, &member(key)),
                    "{} {key:?}",
                    style.style
                );
            }
        }
    }

    /// A `propertyNames` value the style's key cannot spell is refused rather
    /// than compiled into a key the reader would misread.
    #[test]
    fn an_xml_property_names_value_the_key_cannot_spell_is_refused() {
        for style in key_styles() {
            for name in ["a>b", " lead"] {
                let arguments = json!({"type": "object", "propertyNames": {"const": name},
                    "additionalProperties": {"type": "string"}});
                let message = refusal(style.node(arguments));
                assert!(
                    message.contains("propertyNames"),
                    "{} {message}",
                    style.style
                );
            }
        }
    }

    /// Each shape of a `propertyNames` length bound counts codepoints: a
    /// one-character key, the run between two non-blank edges, and an empty
    /// middle, on a stripping alphabet and on MiniMax-M3's, which keeps a
    /// trailing space.
    #[test]
    fn an_xml_property_names_length_bound_takes_each_shape() {
        let bounded = |bounds: Value| {
            json!({"type": "object", "propertyNames": bounds,
                "additionalProperties": {"type": "string"}})
        };
        let cases: [(Value, &[&str], &[&str]); 4] = [
            (
                json!({"minLength": 3}),
                &["a b", "abc", "備考x"],
                &["ab", "a", "a  "],
            ),
            (json!({"maxLength": 1}), &["備", "a"], &["ab", " "]),
            (
                json!({"maxLength": 2}),
                &["ab", "備考", "a"],
                &["abc", "a "],
            ),
            (
                json!({"minLength": 2, "maxLength": 3}),
                &["ab", "a b"],
                &["a", "abcd", "a  "],
            ),
        ];
        for style in key_styles() {
            for (bounds, takes, refuses) in &cases {
                let arguments = bounded(bounds.clone());
                for key in *takes {
                    assert!(
                        style.writes(&arguments, &(style.member)(key, "x")),
                        "{} {bounds} {key:?}",
                        style.style
                    );
                }
                for key in *refuses {
                    assert!(
                        !style.writes(&arguments, &(style.member)(key, "x")),
                        "{} {bounds} {key:?}",
                        style.style
                    );
                }
            }
        }
        let m3 = |bounds: Value| json!({"type": "object", "propertyNames": bounds});
        assert!(m3_writes(
            &m3(json!({"maxLength": 1})),
            &m3_member("備", "x")
        ));
        assert!(!m3_writes(
            &m3(json!({"maxLength": 1})),
            &m3_member("ab", "x")
        ));
        assert!(m3_writes(
            &m3(json!({"minLength": 3})),
            &m3_member("ab ", "x")
        ));
        assert!(!m3_writes(
            &m3(json!({"minLength": 3})),
            &m3_member("ab", "x")
        ));
    }

    /// A regex class member printed as `\xNN` before a hex digit keeps both
    /// members: a class body has no separators, so `[\u00b0C]` printed as
    /// `[\xb0C]` read back as the one codepoint U+0B0C, and `[\u00b0A-F]` as
    /// a range starting at U+0B0A that does not compile. Both a value
    /// `pattern` and a `propertyNames` one go through the regex converter.
    #[test]
    fn a_regex_class_with_a_latin1_member_before_a_hex_digit_keeps_both() {
        let valued = json!({"type": "object",
            "properties": {"t": {"type": "string", "pattern": "^[\\u00b0C]+$"}},
            "required": ["t"], "additionalProperties": false});
        let named = json!({"type": "object",
            "propertyNames": {"pattern": "^[\\u00b0A-F]+$"},
            "additionalProperties": {"type": "string"}});
        for style in key_styles() {
            for (arguments, key, value, takes) in [
                (&valued, "t", "°C°", true),
                (&valued, "t", "C", true),
                (&valued, "t", "\u{b0c}", false),
                (&named, "°A", "x", true),
                (&named, "F°", "x", true),
                (&named, "\u{b0a}", "x", false),
            ] {
                assert_eq!(
                    style.writes(arguments, &(style.member)(key, value)),
                    takes,
                    "{} {key:?} {value:?}",
                    style.style
                );
            }
        }
    }

    /// MiniMax-M3's member tags take the same alphabet under `propertyNames`
    /// as without it, and its literals still may not start as the invoke head
    /// (AGENT-924).
    #[test]
    fn an_m3_property_names_key_takes_any_tag_name() {
        let bounded = json!({"type": "object", "propertyNames": {"maxLength": 40}});
        for key in ["備考", "Offset (°C)", "trailing ", "a/b"] {
            assert!(m3_writes(&bounded, &m3_member(key, "x")), "{key:?}");
        }
        for key in ["/b", " lead", ""] {
            assert!(!m3_writes(&bounded, &m3_member(key, "x")), "{key:?}");
        }
        let named = json!({"type": "object", "propertyNames": {"enum": ["備考", "°C"]}});
        assert!(m3_writes(&named, &m3_member("°C", "x")));
        assert!(!m3_writes(&named, &m3_member("x", "x")));
        let reserved = json!({"type": "object",
            "propertyNames": {"const": "invoke name=\"f\""}});
        assert!(refusal(m3_arguments_node(reserved, false)).contains("propertyNames"));
    }

    /// Whether the key-value arguments node for `arguments` takes `body`, a
    /// call body with no string values, byte by byte and may stop after it.
    fn key_value_writes(arguments: Value, body: &str) -> bool {
        let mut node = key_value_schema();
        node["json_schema"] = arguments;
        node_writes(&node, body)
    }

    /// Gemma's template writes a key verbatim before its colon, at every
    /// depth, so an undeclared key may be any name its readers take back:
    /// CJK, spaces, commas, punctuation, a Latin-1 sign before a hex letter.
    /// Held to an identifier charset the model rewrites `備考` as `remarks`
    /// (AGENT-920). A key holding a colon, brace, bracket or control
    /// character stays refused, as does a blank one and one that starts with
    /// a comma or whitespace, which the readers skip; a trailing space is
    /// theirs to trim.
    #[test]
    fn a_key_value_any_key_object_takes_any_key_the_template_writes() {
        let open = json!({"type": "object", "additionalProperties": {"type": "number"}});
        let member = json!({"type": "object",
            "properties": {"fields": {"type": "object",
                "additionalProperties": {"type": "number"}}},
            "required": ["fields"]});
        for key in [
            "備考",
            "Offset (°C)",
            "Lead time, days",
            "km/h",
            "a\"b\\c",
            "emoji 🙂",
            "é1",
            "a,",
            "a\u{3000}b",
            "trail ",
        ] {
            assert!(
                key_value_writes(open.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
            assert!(
                key_value_writes(member.clone(), &format!("{{fields:{{{key}:1}}}}")),
                "{key:?}"
            );
        }
        for key in [
            "",
            " lead",
            ",lead",
            "a{b",
            "a}b",
            "a[b",
            "a]b",
            "a\tb",
            "a\nb",
            "\u{3000}",
            "\u{a0}lead",
            "a\u{85}b",
            "a\u{7f}b",
        ] {
            assert!(
                !key_value_writes(open.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
            assert!(
                !key_value_writes(member.clone(), &format!("{{fields:{{{key}:1}}}}")),
                "{key:?}"
            );
        }
        // An any-typed value's nested objects, inside an array too, take the
        // same keys.
        let any = json!({"type": "object", "properties": {"v": {}}, "required": ["v"]});
        assert!(key_value_writes(
            any.clone(),
            "{v:[{備考:{Offset (°C):1}}]}"
        ));
        assert!(!key_value_writes(any, "{v:[{a]b:1}]}"));
    }

    /// An undeclared key beside declared ones may be any key but a declared
    /// or forbidden one; the exclusion is exact, so a prefix, an extension or
    /// an inner space still passes. A declared name with whitespace after it
    /// is refused too, since the readers would trim it to the declared name.
    #[test]
    fn a_key_value_undeclared_key_excludes_exactly_the_declared_names() {
        let arguments = json!({"type": "object",
            "properties": {"備考": {"type": "number"}, "gone": false}, "required": ["備考"],
            "minProperties": 2, "additionalProperties": {"type": "number"}});
        for extra in [
            "値",
            "備",
            "備考2",
            "備考 x",
            "Offset (°C)",
            "gon",
            "gone2",
            "gon ",
            "gone,",
        ] {
            assert!(
                key_value_writes(arguments.clone(), &format!("{{備考:1,{extra}:2}}")),
                "{extra:?}"
            );
        }
        for extra in [
            "備考",
            "gone",
            "備考 ",
            "備考\u{3000} ",
            "gone ",
            " 備考",
            ",gone",
        ] {
            assert!(
                !key_value_writes(arguments.clone(), &format!("{{備考:1,{extra}:2}}")),
                "{extra:?}"
            );
        }
    }

    /// A declared or required key the template writes is one the grammar
    /// spells, a space or comma inside it included; one the readers would
    /// misread is refused by name rather than compiled.
    #[test]
    fn a_key_value_declared_key_is_any_key_the_readers_take_back() {
        let declared = json!({"type": "object",
            "properties": {"Offset (°C)": {"type": "number"}, "é1": {"type": "number"}},
            "required": ["Offset (°C)", "é1", "Lead time, days"],
            "additionalProperties": {"type": "number"}});
        assert!(key_value_writes(
            declared,
            "{Offset (°C):1,é1:2,Lead time, days:3}"
        ));
        for name in [" lead", "trail ", ",x", "a]b", "a:b", "a\u{85}b"] {
            let mut node = key_value_schema();
            node["json_schema"] =
                json!({"type": "object", "properties": {name: {"type": "number"}}});
            assert!(refusal(node).contains("bare key"), "{name:?}");
        }
    }

    /// A `propertyNames` schema is generated in the same alphabet, not the
    /// identifier charset: a length counts codepoints, an `enum` spells its
    /// non-ASCII members, and a value the key cannot spell is refused.
    #[test]
    fn a_key_value_property_names_key_takes_the_alphabet() {
        let bounded = json!({"type": "object", "propertyNames": {"maxLength": 4},
            "additionalProperties": {"type": "number"}});
        for key in ["備考", "a b", "abcd", "°C", "a,"] {
            assert!(
                key_value_writes(bounded.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
        }
        for key in ["abcde", "a b ", " ab", ",ab", "a[b"] {
            assert!(
                !key_value_writes(bounded.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
        }
        let named = json!({"type": "object",
            "propertyNames": {"enum": ["備考", "Offset (°C)"]},
            "additionalProperties": {"type": "number"}});
        for key in ["備考", "Offset (°C)"] {
            assert!(
                key_value_writes(named.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
        }
        for key in ["備", "x"] {
            assert!(
                !key_value_writes(named.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
        }
        for name in [" lead", ",x", "a:b"] {
            let mut node = key_value_schema();
            node["json_schema"] = json!({"type": "object", "propertyNames": {"const": name}});
            assert!(refusal(node).contains("propertyNames"), "{name:?}");
        }
    }

    /// The readers trim a key's Unicode whitespace, so a key spelled through a
    /// pattern, which cannot be held to the edge rules, holds none: `.` or a
    /// negated class may not reach U+00A0, U+3000 or the like, whose key reads
    /// back as a blank or another name. A key without whitespace still passes.
    #[test]
    fn a_key_value_pattern_key_holds_no_unicode_whitespace() {
        let pattern_properties = json!({"type": "object",
            "patternProperties": {"^.+$": {"type": "number"}}});
        let property_names = json!({"type": "object", "propertyNames": {"pattern": "^.+$"},
            "additionalProperties": {"type": "number"}});
        for arguments in [pattern_properties, property_names] {
            for key in ["y", "備考", "°C"] {
                assert!(
                    key_value_writes(arguments.clone(), &format!("{{{key}:1}}")),
                    "{key:?}"
                );
            }
            for key in ["\u{3000}", "\u{a0}y", "y\u{2003}", "a\u{202f}b", " y", "y "] {
                assert!(
                    !key_value_writes(arguments.clone(), &format!("{{{key}:1}}")),
                    "{key:?}"
                );
            }
        }
        let wildcard = json!({"type": "object", "propertyNames": {"pattern": "^a.$"},
            "additionalProperties": {"type": "number"}});
        assert!(key_value_writes(wildcard.clone(), "{ab:1}"));
        for key in ["a\u{3000}", "a\u{a0}"] {
            assert!(
                !key_value_writes(wildcard.clone(), &format!("{{{key}:1}}")),
                "{key:?}"
            );
        }
    }

    /// An XML style's propertyNames pattern is held off whitespace the same
    /// way: its reader strips a key too, so `.` may not spell a leading,
    /// trailing or blank whitespace key the any-key rule refuses.
    #[test]
    fn an_xml_property_names_pattern_key_holds_no_whitespace() {
        let arguments = json!({"type": "object", "propertyNames": {"pattern": "^.+$"},
            "additionalProperties": {"type": "string"}});
        for style in key_styles() {
            for key in ["y", "備考", "a.b"] {
                assert!(
                    style.writes(&arguments, &(style.member)(key, "x")),
                    "{}: {key:?}",
                    style.style
                );
            }
            for key in [" lead", "trail ", "\u{3000}", "\u{a0}y", "y\u{2003}"] {
                assert!(
                    !style.writes(&arguments, &(style.member)(key, "x")),
                    "{}: {key:?}",
                    style.style
                );
            }
        }
    }

    /// Whether `node` lets `text` through byte by byte and may stop after it.
    fn node_writes(node: &Value, text: &str) -> bool {
        let backend = new_backend();
        let mut m = backend
            .compile(&single_node_tag(node.clone()))
            .unwrap_or_else(|error| panic!("the node compiles: {error}"));
        let mut mask = backend.allocate_mask();
        for byte in text.bytes() {
            m.fill_mask(&mut mask);
            if !mask.is_allowed(token_of(byte)) {
                return false;
            }
            assert!(
                m.accept_token(token_of(byte))
                    .expect("the matcher decides")
                    .is_advanced()
            );
        }
        m.fill_mask(&mut mask);
        mask.is_allowed(STOP)
    }

    /// Qwen's arguments node with the `| string` templates' Python literals.
    fn python_literals_node(arguments: Value) -> Value {
        let mut node = qwen_arguments_node(arguments);
        node["xml_python_literals"] = json!(true);
        node
    }

    fn qwen_member(key: &str, value: &str) -> String {
        format!("<parameter={key}>\n{value}\n</parameter>\n")
    }

    /// A `| string` history renders `null`, `true` and `false` as `None`,
    /// `True` and `False`, and the model copies them back (AGENT-920). A
    /// top-level value whose schema admits one of those values, and has no
    /// string arm that already takes the word, takes its spelling too; the
    /// JSON spelling stays, and any other word stays refused.
    #[test]
    fn a_qwen_value_takes_the_python_literals_its_schema_admits() {
        let one = |parameter: Value| {
            python_literals_node(json!({"type": "object", "properties": {"v": parameter},
                "required": ["v"], "additionalProperties": false}))
        };
        let writes = |parameter: &Value, value: &str| {
            node_writes(&one(parameter.clone()), &qwen_member("v", value))
        };
        let nullable = json!({"type": ["integer", "null"]});
        for value in ["None", "null", "7"] {
            assert!(writes(&nullable, value), "{value}");
        }
        for value in ["True", "Nonee", "x"] {
            assert!(!writes(&nullable, value), "{value}");
        }
        let boolean = json!({"type": "boolean"});
        for value in ["True", "False", "true", "false"] {
            assert!(writes(&boolean, value), "{value}");
        }
        assert!(!writes(&boolean, "None"));
        // The enum's only string is `on`, so `None` is its null's spelling.
        let listed = json!({"enum": ["on", null]});
        for value in ["on", "None", "null"] {
            assert!(writes(&listed, value), "{value}");
        }
        assert!(!writes(&listed, "True"));
        // A string arm already takes every word as itself.
        let text = json!({"type": ["string", "null"]});
        assert!(writes(&text, "None"));
        // A string arm's pattern or length bound decides whether it takes the
        // word: the converter compiles the pattern over an empty vocabulary
        // and matches the word against it (`RegexSpells`).
        let lowercase = json!({"anyOf": [{"type": "string", "pattern": "^[a-z]+$"},
            {"type": "null"}]});
        for value in ["None", "null", "abc"] {
            assert!(writes(&lowercase, value), "{value}");
        }
        assert!(!writes(&lowercase, "True"));
        let letters = json!({"anyOf": [{"type": "string", "pattern": "^[A-Za-z]+$"},
            {"type": "null"}]});
        for value in ["None", "null", "Abc"] {
            assert!(writes(&letters, value), "{value}");
        }
        let short = json!({"anyOf": [{"type": "string", "maxLength": 3}, {"type": "boolean"}]});
        for value in ["True", "False", "true", "abc"] {
            assert!(writes(&short, value), "{value}");
        }
        assert!(!writes(&short, "Falsey"));
        // Without the option the Python spellings stay refused.
        let plain = qwen_arguments_node(json!({"type": "object",
            "properties": {"v": nullable}, "required": ["v"]}));
        assert!(!node_writes(&plain, &qwen_member("v", "None")));
    }

    /// A `const` or `enum` takes only the spellings of the values it lists,
    /// so `const: true` never takes `False`. A conjunction that refuses
    /// `null` takes no `None`: the value's whole schema decides, through a
    /// `$ref` too.
    #[test]
    fn python_literals_follow_the_values_a_schema_admits() {
        // xgrammar refuses a conjunction's conflicting types under
        // `reject_unsupported`, so these compile as MAX Serve's builtins do,
        // with it off.
        let writes = |parameter: Value, value: &str| {
            let mut node = python_literals_node(json!({"type": "object",
                "properties": {"v": parameter}, "required": ["v"]}));
            node["reject_unsupported"] = json!(false);
            node_writes(&node, &qwen_member("v", value))
        };
        assert!(writes(json!({"type": "boolean", "const": true}), "True"));
        assert!(!writes(json!({"type": "boolean", "const": true}), "False"));
        assert!(writes(json!({"enum": [false]}), "False"));
        assert!(!writes(json!({"enum": [false]}), "True"));
        let refused = json!({"type": ["integer", "null"], "allOf": [{"type": "integer"}]});
        assert!(!writes(refused, "None"));
        let through_ref = json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/N"}},
            "required": ["v"], "$defs": {"N": {"type": ["boolean", "null"]}}});
        assert!(node_writes(
            &python_literals_node(through_ref),
            &qwen_member("v", "None")
        ));
    }

    /// Only a declared top-level value takes the Python spellings: the
    /// template writes a nested value as JSON.
    #[test]
    fn python_literals_stay_at_the_top_level() {
        let nested = json!({"type": "object", "properties": {
            "o": {"type": "object", "properties": {"x": {"type": ["integer", "null"]}}}
        }, "required": ["o"]});
        let node = python_literals_node(nested);
        assert!(node_writes(&node, &qwen_member("o", r#"{"x":null}"#)));
        assert!(!node_writes(&node, &qwen_member("o", r#"{"x":None}"#)));
    }

    /// MiniMax-M3's arguments node with its omitted-null convention.
    fn m3_nullable_node(arguments: Value) -> Value {
        let mut node = m3_arguments_node(arguments, false);
        node["xml_nullable_members_optional"] = json!(true);
        node
    }

    /// MiniMax-M3's template leaves a `null` argument out of the call, so the
    /// model leaves it out too (AGENT-920). With the option an object may
    /// omit a required member whose whole schema admits `null`, at any depth
    /// and through a `$ref`; a member that refuses `null` stays required.
    #[test]
    fn an_m3_object_may_omit_a_required_nullable_member() {
        let schema = json!({
            "type": "object",
            "properties": {
                "a": {"type": ["string", "null"]},
                "b": {"type": "integer"},
                "c": {"$ref": "#/$defs/N"},
                "o": {
                    "type": "object",
                    "properties": {
                        "x": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "y": {"type": "integer"}
                    },
                    "required": ["x", "y"]
                }
            },
            "required": ["a", "b", "c", "o"],
            "$defs": {"N": {"type": "null"}}
        });
        let node = m3_nullable_node(schema.clone());
        let bare = m3_member("b", "1") + &m3_member("o", &m3_member("y", "3"));
        assert!(node_writes(&node, &bare));
        let full = m3_member("a", "s")
            + &m3_member("b", "1")
            + &m3_member("c", "null")
            + &m3_member("o", &(m3_member("x", "2") + &m3_member("y", "3")));
        assert!(node_writes(&node, &full));
        assert!(
            !node_writes(
                &node,
                &(m3_member("b", "1") + &m3_member("o", &m3_member("x", "2")))
            ),
            "y refuses null and stays required"
        );
        assert!(
            !node_writes(&node, &m3_member("o", &m3_member("y", "3"))),
            "b refuses null and stays required"
        );
        assert!(
            !node_writes(&m3_arguments_node(schema, false), &bare),
            "without the option every required member stays required"
        );
    }

    /// A member whose `enum` or conjunction refuses `null` stays required:
    /// the backend reads the whole schema, as the reader does before it
    /// fills an omitted member in. One whose conjunction or typed `enum`
    /// admits `null` may be left out.
    #[test]
    fn an_m3_member_that_refuses_null_stays_required() {
        let schema = json!({
            "type": "object",
            "properties": {
                "s": {"enum": ["a", "b"]},
                "n": {"type": ["integer", "null"], "allOf": [{"type": "integer"}]},
                "k": {"type": ["string", "null"], "enum": ["keep"]},
                "ok": {"type": ["integer", "null"], "allOf": [{"minimum": 0}]},
                "e": {"type": ["string", "null"], "enum": ["a", null]}
            },
            "required": ["s", "n", "k", "ok", "e"]
        });
        // xgrammar refuses a `type` beside an `enum` under
        // `reject_unsupported`, so this compiles with it off.
        let mut node = m3_nullable_node(schema);
        node["reject_unsupported"] = json!(false);
        let required = m3_member("s", "a") + &m3_member("n", "1") + &m3_member("k", "keep");
        assert!(
            node_writes(&node, &required),
            "`ok` and `e` admit null and may be left out"
        );
        for kept in ["ok", "e"] {
            let value = if kept == "ok" { "0" } else { "a" };
            assert!(
                node_writes(&node, &(required.clone() + &m3_member(kept, value))),
                "{kept} may also be written"
            );
        }
        for dropped in ["s", "n", "k"] {
            let text: String = [("s", "a"), ("n", "1"), ("k", "keep")]
                .iter()
                .filter(|(key, _)| *key != dropped)
                .map(|(key, value)| m3_member(key, value))
                .collect();
            assert!(!node_writes(&node, &text), "{dropped} stays required");
        }
    }

    /// A typed `enum` that lists `null` its `type` refuses, the case the
    /// reader declines to fill, never compiles to an omittable member:
    /// FormatSpec compiles with `reject_unsupported` on, where xgrammar
    /// refuses the pair outright (AGENT-920).
    #[test]
    fn a_typed_enum_that_refuses_null_never_becomes_omittable() {
        let schema = json!({
            "type": "object",
            "properties": {"t": {"type": "string", "enum": ["a", null]}, "b": {"type": "integer"}},
            "required": ["t", "b"]
        });
        let message = refusal(m3_nullable_node(schema));
        assert!(message.contains("enum"), "{message}");
    }

    /// A pinned container literal, which the planner expands into an object
    /// marked `x-modular-literal`, keeps its `null` member required: the
    /// reader fills an omitted member only from a declared `required`, and a
    /// `const` has none. So does a required name no `properties` declares,
    /// which the reader has no member schema for (AGENT-920).
    #[test]
    fn an_m3_literal_and_an_undeclared_required_name_stay_required() {
        let literal = |marked: bool| {
            let mut pinned = json!({"type": "object", "properties": {"a": {"const": null}},
                "required": ["a"], "additionalProperties": false});
            if marked {
                pinned["x-modular-literal"] = json!(true);
            }
            m3_nullable_node(json!({"type": "object",
                "properties": {"mode": {"anyOf": [pinned]}}, "required": ["mode"]}))
        };
        let pinned = m3_member("mode", &m3_member("a", "null"));
        let emptied = m3_member("mode", "");
        assert!(node_writes(&literal(true), &pinned));
        assert!(
            !node_writes(&literal(true), &emptied),
            "the literal's null member stays required"
        );
        assert!(
            node_writes(&literal(false), &emptied),
            "an unmarked object's null member may be left out"
        );
        let undeclared = m3_nullable_node(json!({"type": "object",
            "properties": {"o": {"type": "object", "required": ["x"]}}, "required": ["o"]}));
        assert!(node_writes(
            &undeclared,
            &m3_member("o", &m3_member("x", "1"))
        ));
        assert!(
            !node_writes(&undeclared, &m3_member("o", "")),
            "an undeclared required name stays required"
        );
    }

    /// The Python spellings are a `qwen_xml` root value's; another style
    /// refuses the option rather than adding them at every depth.
    #[test]
    fn python_literals_are_refused_outside_qwen_xml() {
        let mut node = m3_arguments_node(
            json!({"type": "object", "properties": {"v": {"type": ["integer", "null"]}}}),
            false,
        );
        node["xml_python_literals"] = json!(true);
        assert!(refusal(node).contains("xml_python_literals"));
    }

    /// The Qwen reader strips one whitespace character off each end of a value,
    /// so a bounded value may be framed with one. MiMo-V2's reader keeps every
    /// byte, so with `xml_value_framing_kept` a bounded value is framed with
    /// none, and `^\s$` takes exactly one whitespace character.
    #[test]
    fn a_kept_value_framing_frames_a_bounded_value_with_no_whitespace() {
        let one_space = json!({"type": "string", "pattern": "^\\s$"});
        let stripped = qwen_xml_node(one_space);
        let mut kept = stripped.clone();
        kept["xml_value_framing_kept"] = json!(true);
        let member = |value: &str| format!("<parameter=v>{value}</parameter>");

        assert!(node_writes(&stripped, &member("\n \n")));
        assert!(
            node_writes(&stripped, &member("  ")),
            "a stripping reader's framing takes a space beside the value"
        );

        assert!(node_writes(&kept, &member(" ")));
        assert!(
            !node_writes(&kept, &member("  ")),
            "a kept framing admits no space beside the value"
        );
        assert!(!node_writes(&kept, &member("\n \n")));

        let literal = json!({"const": "a"});
        let mut kept_literal = qwen_xml_node(literal);
        kept_literal["xml_value_framing_kept"] = json!(true);
        assert!(node_writes(&kept_literal, &member("a")));
        assert!(!node_writes(&kept_literal, &member("a ")));

        let mut other = m3_arguments_node(
            json!({"type": "object", "properties": {"v": {"type": "string"}}}),
            false,
        );
        other["xml_value_framing_kept"] = json!(true);
        assert!(refusal(other).contains("xml_value_framing_kept"));
    }

    /// References that fan out reach one definition along exponentially many
    /// paths within a small schema; deciding a member's nullability or a
    /// value's Python spellings visits a bounded number of nodes, so the
    /// compile stays fast (AGENT-920).
    #[test]
    fn admission_through_fanned_out_references_stays_bounded() {
        let fan = |next: &str| json!({"anyOf": vec![json!({"$ref": next}); 100]});
        let schema = json!({
            "type": "object",
            "properties": {"v": fan("#/$defs/D3")},
            "required": ["v"],
            "$defs": {
                "D3": fan("#/$defs/D2"),
                "D2": fan("#/$defs/D1"),
                "D1": fan("#/$defs/D0"),
                "D0": {"type": ["integer", "null"]}
            }
        });
        let started = std::time::Instant::now();
        for node in [
            python_literals_node(schema.clone()),
            m3_nullable_node(schema),
        ] {
            compiles(node).expect("the fanned-out schema compiles");
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn a_bounded_bare_value_closes_on_the_templates_newline() {
        let path = json!({"type": "string", "minLength": 1});
        assert!(qwen_writes(&path, "/etc/hostname"));
        assert!(
            !qwen_writes(&path, ""),
            "minLength 1 refuses an empty value"
        );

        let name = json!({"type": "string", "minLength": 2, "maxLength": 5});
        assert!(qwen_writes(&name, "hub"));
        assert!(qwen_writes(&name, "abcde"));
        assert!(!qwen_writes(&name, "a"));
        assert!(!qwen_writes(&name, "abcdef"));
    }

    #[test]
    fn a_bare_value_regex_is_enforced_when_it_cannot_spell_the_close() {
        let slug = json!({"type": "string", "pattern": "^[a-z0-9-]+$"});
        assert!(qwen_writes(&slug, "my-collection"));
        assert!(!qwen_writes(&slug, "My Collection"));

        let url = json!({"type": "string", "format": "uri"});
        assert!(qwen_writes(&url, "https://example.com/a?b=c"));
        assert!(!qwen_writes(&url, "not a uri"));
    }

    #[test]
    fn a_bare_value_regex_that_can_spell_the_close_is_refused_by_name() {
        for pattern in [
            "^.+$",
            "^[^/]+$",
            "^\\S+$",
            "^a<b$",
            "^[ -~]+$",
            "^[\\x20-\\x7E]+$",
            "^\\x3c$",
        ] {
            let message = qwen_refusal(json!({"type": "string", "pattern": pattern}));
            assert!(
                message.contains("closing delimiter"),
                "{pattern}: {message}"
            );
        }
        // The quoted local part of an address admits `<`.
        let message = qwen_refusal(json!({"type": "string", "format": "email"}));
        assert!(message.contains("closing delimiter"), "{message}");

        for pattern in ["^[\\x41-\\x5A]+$", "^\\d{4}-[a-z.]+$", "^[a-z\\]]+$"] {
            assert!(
                compiles(qwen_xml_node(json!({"type": "string", "pattern": pattern}))).is_ok(),
                "{pattern}"
            );
        }
    }

    #[test]
    fn a_bare_value_pattern_whose_search_is_not_its_whole_match_is_refused_by_name() {
        for pattern in ["^https", "[a-z]+$", "abc", "^a|b$", "^ab\\$"] {
            let message = qwen_refusal(json!({"type": "string", "pattern": pattern}));
            assert!(message.contains("anchored"), "{pattern}: {message}");
        }
        for pattern in ["^(a|b)$", "^[$|]+$", "^a\\\\$"] {
            assert!(
                compiles(qwen_xml_node(json!({"type": "string", "pattern": pattern}))).is_ok(),
                "{pattern}"
            );
        }
    }

    /// An any-typed value inside a parameter's JSON is JSON. A bare-value string
    /// there would run to `</parameter>`, admitting any text after it.
    #[test]
    fn a_nested_any_value_is_json_not_a_bare_run() {
        for (parameter, valid, runaway) in [
            (
                json!({"type": "object"}),
                r#"{"a": ["x", {"b": null}]}"#,
                r#"{"a": 1 zzz}"#,
            ),
            (
                json!({"type": "object", "properties": {"a": {}}}),
                r#"{"a": ["x", {"b": null}]}"#,
                r#"{"a": 1 zzz}"#,
            ),
            (
                json!({"type": "array"}),
                r#"[1, ["x", {"b": null}]]"#,
                "[1 zzz]",
            ),
            (
                json!({"type": "object", "additionalProperties": {}}),
                r#"{"a": "x", "c": {"b": 2}}"#,
                r#"{"a": 1 zzz}"#,
            ),
        ] {
            assert!(qwen_writes(&parameter, valid), "{parameter} {valid}");
            assert!(!qwen_writes(&parameter, runaway), "{parameter} {runaway}");
        }
    }

    #[test]
    fn a_top_level_any_value_still_reads_to_the_close() {
        assert!(qwen_writes(&json!({}), "free text, {a: 1 zzz"));
    }

    /// An object whose every key must match `pattern`, with string values.
    fn keyed_by(pattern: &str) -> Value {
        json!({"type": "object", "patternProperties": {pattern: {"type": "string"}}})
    }

    #[test]
    fn pattern_properties_below_the_parameter_tag_compile_and_are_enforced() {
        let open = keyed_by("^[a-z_]+$");
        assert!(qwen_writes(&open, r#"{"abc_def":"x"}"#));
        assert!(qwen_writes(&open, r#"{"a":"x","b":"y"}"#));
        assert!(qwen_writes(&open, "{}"));
        assert!(
            !qwen_writes(&open, r#"{"ABC":"x"}"#),
            "the key is the pattern's"
        );
        assert!(
            !qwen_writes(&open, r#"{"abc":1}"#),
            "the value is the pattern's"
        );

        let mut closed = keyed_by("^[A-Z_]+$");
        closed["additionalProperties"] = json!(false);
        assert!(qwen_writes(&closed, r#"{"ABC_D":"x"}"#));
        assert!(!qwen_writes(&closed, r#"{"abc":"x"}"#));

        let deeper = json!({"type": "array", "items": keyed_by("^[a-z_]+$")});
        assert!(qwen_writes(&deeper, r#"[{"a":"x"}]"#));
        assert!(!qwen_writes(&deeper, r#"[{"A":"x"}]"#));
    }

    #[test]
    fn pattern_properties_on_the_arguments_object_stay_refused_by_name() {
        let message = refusal(qwen_arguments_node(keyed_by("^[a-z_]+$")));
        assert!(
            message.contains("patternProperties with empty properties on an XML object"),
            "{message}"
        );
    }

    /// Qwen's reader reads an object-valued parameter as one balanced JSON value,
    /// so a key a pattern admits below the tag may spell `</parameter>`. Other
    /// XML styles' readers may take the value to its first close delimiter, so
    /// no key there may spell it.
    #[test]
    fn a_nested_key_pattern_that_can_spell_the_close_is_refused_off_qwen() {
        assert!(!qwen_writes(
            &keyed_by("^[a-z_]+$"),
            r#"{"</parameter>":"x"}"#
        ));
        for (pattern, key) in [
            ("^.+$", "</parameter>"),
            ("^[^/]+$", "<parameter=v>"),
            ("^\\S+$", "</parameter>"),
            ("^[a-z</>]+$", "</parameter>"),
            ("^\\x3c/parameter>$", "</parameter>"),
        ] {
            let object = format!(r#"{{"{key}":"x"}}"#);
            assert!(qwen_writes(&keyed_by(pattern), &object), "{pattern}");
            let deeper = json!({"type": "array", "items": keyed_by(pattern)});
            assert!(qwen_writes(&deeper, &format!("[{object}]")), "{pattern}");
            for style in ["minimax_xml", "glm_xml", "deepseek_xml"] {
                for parameter in [keyed_by(pattern), deeper.clone()] {
                    let mut node = qwen_xml_node(parameter);
                    node["style"] = json!(style);
                    let message = refusal(node);
                    assert!(
                        message.contains("closing delimiter"),
                        "{style} {pattern}: {message}"
                    );
                }
            }
        }
    }

    /// The parser refuses declared keys beside a key pattern before the converter
    /// sees the object, at any depth, as it did before.
    #[test]
    fn declared_properties_beside_pattern_properties_stay_refused_as_before() {
        let mut both = keyed_by("^[a-z_]+$");
        both["properties"] = json!({"a": {"type": "string"}});
        let expected = "declared or required properties combined with patternProperties";
        let message = refusal(qwen_arguments_node(both.clone()));
        assert!(message.contains(expected), "{message}");
        let message = qwen_refusal(both);
        assert!(message.contains(expected), "{message}");
    }

    /// JSON-Schema-Test-Suite's ecmascript-regex cases 16 and 17, plus an
    /// anchored pattern: a closed pattern-keyed object with `true` values holds
    /// every key, not just the first.
    #[test]
    fn a_closed_pattern_keyed_object_with_any_values_holds_every_key() {
        for (pattern, key) in [
            ("\\wcole", "xcole"),
            ("[a-z]cole", "ecole"),
            ("^[A-Z_]+$", "ABC"),
        ] {
            let closed = json!({
                "type": "object",
                "patternProperties": {pattern: true},
                "additionalProperties": false
            });
            assert!(
                qwen_writes(&closed, &format!(r#"{{"{key}": [1, {{"a": null}}]}}"#)),
                "{pattern}"
            );
            assert!(!qwen_writes(&closed, r#"{"value": 1}"#), "{pattern}");
            assert!(
                !qwen_writes(&closed, &format!(r#"{{"{key}": 1, "value": 2}}"#)),
                "{pattern}"
            );
        }
    }

    /// The `AcceptToken` fix in `xgrammar.patch`: a multi-byte token both an
    /// atomic token edge and the byte path take must keep the continuation
    /// after the rule the atomic path entered.
    #[test]
    fn atomic_and_byte_paths_keep_parent_continuations() {
        let backend = new_backend();
        let format = json!({"type": "sequence", "elements": [
            {"type": "or", "elements": [
                {"type": "tag", "begin": {"type": "token", "token": TOOL_OPEN},
                 "content": {"type": "json_schema", "json_schema": {"type": "string", "const": "x"}},
                 "end": "z"},
                {"type": "const_string", "value": "<|tool_call>q"}
            ]},
            {"type": "const_string", "value": "!"}
        ]});
        let mut matcher = backend.compile(&single_node_tag(format)).expect("compiles");
        let mut mask = backend.allocate_mask();
        assert!(
            matcher
                .accept_token(TokenId(TOOL_OPEN))
                .unwrap()
                .is_advanced()
        );
        for byte in b"\"x\"z!" {
            matcher.fill_mask(&mut mask);
            assert!(
                mask.is_allowed(token_of(*byte)),
                "missing continuation {byte}"
            );
            assert!(matcher.accept_token(token_of(*byte)).unwrap().is_advanced());
        }
        matcher.fill_mask(&mut mask);
        assert!(mask.is_allowed(STOP));
    }

    /// xgrammar refuses a closed-object `oneOf` it cannot prove disjoint for
    /// every caller; FormatSpec rewrites one to its exclusive `anyOf` before
    /// lowering (`plan/converter_refusals.rs`).
    #[test]
    fn closed_oneof_is_refused_as_declared() {
        let arm = |name: &str| json!({"type": "object", "additionalProperties": false, "properties": {name: {"type": "integer"}}});
        let error = new_backend()
            .compile(&single_node_tag(json!({"type": "json_schema",
                "json_schema": {"oneOf": [arm("a"), arm("b")]},
                "reject_unsupported": true, "strict_mode": false})))
            .err()
            .expect("an unprovable oneOf is refused");
        assert!(
            error.to_string().contains("non-provably-disjoint"),
            "{error}"
        );
    }

    /// Definitions chained through `$ref`, each an object whose one property
    /// refers to the next: the shape that overflowed a decoder's compile thread.
    fn reference_chain(links: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..links {
            let next = if i + 1 < links {
                json!({"$ref": format!("#/$defs/d{}", i + 1)})
            } else {
                json!({"type": "string"})
            };
            defs.insert(
                format!("d{i}"),
                json!({"type": "object", "properties": {"next": next}, "required": ["next"]}),
            );
        }
        json!({"$ref": "#/$defs/d0", "$defs": defs})
    }

    /// Runs `f` on a thread with Rust's default 2 MiB stack, the size a host's
    /// compile worker gets unless it asks for more.
    fn on_default_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(f)
            .expect("spawns")
            .join()
            .expect("the thread returns")
    }

    #[test]
    fn a_reference_chain_too_deep_for_the_stack_is_refused_rather_than_compiled() {
        let error = on_default_stack(|| {
            compiles(json!({"type": "json_schema", "json_schema": reference_chain(900)}))
        })
        .expect_err("refused before the converter recurses");
        assert!(error.to_string().contains("$refs are expanded"), "{error}");
    }

    #[test]
    fn a_reference_chain_at_the_depth_bound_compiles_and_masks_on_a_default_stack() {
        on_default_stack(|| {
            let mut m = json_schema_matcher(reference_chain(340));
            accept_bytes(m.as_mut(), br#"{"next":{"next":"#);
            let mut mask = TokenMask::new_disallow_all(byte_vocab().vocab_size);
            m.fill_mask(&mut mask);
            assert!(mask.is_allowed(token_of(b'{')), "the next link opens");
        });
    }

    /// The stack a schema admitted at the depth bound compiles on, as
    /// [`a_reference_chain_at_the_depth_bound_compiles_and_masks_on_a_default_stack`]
    /// shows. An admitted schema the converter nests well past the bound
    /// overflows it.
    const SMALL_STACK: usize = 2 << 20;

    /// Names the file of schemas the child compiles.
    const CHILD_SCHEMAS: &str = "FORMATSPEC_XGRAMMAR_SMALL_STACK_SCHEMAS";

    /// A deterministic source of small numbers.
    struct Seeded(u64);

    impl Seeded {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % bound as u64).expect("small")
        }
    }

    /// `name` with the bytes `mask` selects percent-encoded: another spelling
    /// of the same pointer.
    fn spelled(name: &str, mask: usize) -> String {
        name.bytes()
            .enumerate()
            .map(|(bit, byte)| {
                if mask >> bit & 1 == 1 {
                    format!("%{byte:02X}")
                } else {
                    char::from(byte).to_string()
                }
            })
            .collect()
    }

    /// `definitions` definitions that refer to each other and themselves
    /// through four spellings, under up to `nesting` objects each.
    fn random_cycle(rng: &mut Seeded, definitions: usize, nesting: usize) -> Value {
        let node = |rng: &mut Seeded| {
            let mut properties = serde_json::Map::new();
            for p in 0..1 + rng.below(3) {
                let mut value = if rng.below(3) == 0 {
                    json!({"type": "string"})
                } else {
                    let name = format!("$defs/d{}", rng.below(definitions));
                    json!({"$ref": format!("#/{}", spelled(&name, rng.below(4)))})
                };
                for _ in 0..rng.below(nesting + 1) {
                    value = json!({"type": "object", "properties": {"x": value}});
                }
                properties.insert(format!("p{p}"), value);
            }
            json!({"type": "object", "properties": properties})
        };
        let defs: serde_json::Map<String, Value> = (0..definitions)
            .map(|i| (format!("d{i}"), node(rng)))
            .collect();
        let uses = node(rng);
        json!({"type": "object", "properties": uses["properties"], "$defs": defs})
    }

    /// A definition that refers back to itself through `spellings` spellings,
    /// each under `nesting` objects.
    fn unrolled(spellings: usize, nesting: usize) -> Value {
        let properties: serde_json::Map<String, Value> = (0..spellings)
            .map(|i| {
                let uri = format!("#/$defs/{}", spelled("abcdefghij", i));
                let mut value = json!({"$ref": uri});
                for _ in 0..nesting {
                    value = json!({"type": "object", "properties": {"x": value}});
                }
                (format!("r{i}"), value)
            })
            .collect();
        json!({
            "$ref": "#/$defs/abcdefghij",
            "$defs": {"abcdefghij": {"type": "object", "properties": properties}}
        })
    }

    /// Definitions chained through pointers into their interiors, each
    /// referring back to itself: xgrammar expands each whole from the middle.
    fn chained_through_interiors(definitions: usize, nesting: usize, defs_first: bool) -> Value {
        let interior = |i: usize| format!("#/$defs/A{i}{}", "/properties/a".repeat(nesting - 1));
        let mut defs = serde_json::Map::new();
        for i in (1..=definitions).rev() {
            let mut node = json!({"type": "object", "properties": {
                "back": {"$ref": format!("#/$defs/A{i}")},
                "next": {"$ref": interior(i + 1)}
            }});
            for _ in 1..nesting {
                node = json!({"type": "object", "properties": {"a": node}});
            }
            defs.insert(format!("A{i}"), node);
        }
        let uses = json!({"start": {"$ref": interior(1)}});
        if defs_first {
            json!({"$defs": defs, "type": "object", "properties": uses})
        } else {
            json!({"type": "object", "properties": uses, "$defs": defs})
        }
    }

    /// pydantic v1's recursive model, whose self-referring field carries a
    /// description and so is written as a one-member `allOf`. xgrammar inlines
    /// that member by value, unrecorded, at every level.
    fn pydantic_v1_node(defs_first: bool, optional: bool) -> Value {
        let parent =
            json!({"description": "the parent", "allOf": [{"$ref": "#/definitions/Node"}]});
        let parent = if optional {
            json!({"anyOf": [parent, {"type": "null"}]})
        } else {
            parent
        };
        let node = json!({"title": "Node", "type": "object", "properties": {
            "name": {"type": "string"}, "parent": parent
        }});
        let mut schema = node.as_object().expect("object").clone();
        let definitions = json!({"Node": node});
        if defs_first {
            let mut first = serde_json::Map::new();
            first.insert("definitions".into(), definitions);
            first.extend(schema);
            schema = first;
        } else {
            schema.insert("definitions".into(), definitions);
        }
        Value::Object(schema)
    }

    /// Schemas whose `allOf` inlines a definition that contains it: every one
    /// overflows any stack.
    fn allof_cycles() -> Vec<Value> {
        let mut schemas = Vec::new();
        for defs_first in [false, true] {
            for optional in [false, true] {
                schemas.push(pydantic_v1_node(defs_first, optional));
            }
        }
        schemas.push(
            json!({"$ref": "#/$defs/A", "$defs": {"A": {"type": "object",
            "properties": {"x": {"allOf": [{"$ref": "#/$defs/A"}]}}}}}),
        );
        schemas.push(json!({"type": "object", "properties": {"x": {"allOf": [{"$ref": "#"}]}}}));
        schemas
    }

    /// `links` definitions, each inlining the next through a one-member
    /// `allOf`: no cycle, but every link nests by value.
    fn allof_chain(links: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..links {
            let next = if i + 1 < links {
                json!({"description": "next", "allOf": [{"$ref": format!("#/$defs/d{}", i + 1)}]})
            } else {
                json!({"type": "string"})
            };
            defs.insert(
                format!("d{i}"),
                json!({"type": "object", "properties": {"next": next}}),
            );
        }
        json!({"$ref": "#/$defs/d0", "$defs": defs})
    }

    /// A chain whose keys carry a malformed percent escape, which xgrammar
    /// resolves literally unless it rejects unsupported schemas.
    fn malformed_escape_chain(links: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..links {
            let next = if i + 1 < links {
                json!({"$ref": format!("#/$defs/d{}%zz", i + 1)})
            } else {
                json!({"type": "string"})
            };
            defs.insert(
                format!("d{i}%zz"),
                json!({"type": "object", "properties": {"next": next}}),
            );
        }
        json!({"$ref": "#/$defs/d0%zz", "$defs": defs})
    }

    /// Definitions that copy in an ancestor through `allOf`, closing the cycle
    /// only through `$defs`, which xgrammar never parses as schema.
    fn allof_through_defs() -> Vec<Value> {
        vec![
            json!({"type": "object", "properties": {
                "name": {"type": "string"},
                "children": {"type": "array", "items": {"$ref": "#/$defs/Child"}}
            }, "$defs": {"Child": {"allOf": [{"$ref": "#"}], "description": "a child"}}}),
            json!({"$ref": "#/$defs/T", "$defs": {"T": {
                "type": "object",
                "properties": {"inner": {"$ref": "#/$defs/T/$defs/Inner"}},
                "$defs": {"Inner": {"allOf": [{"$ref": "#/$defs/T"}]}}
            }}}),
        ]
    }

    /// `branches` `anyOf` branches folding `siblings` keywords each, the shape
    /// the check's fold hub keeps linear.
    fn wide_fold(branches: usize, siblings: usize) -> Value {
        let mut properties = serde_json::Map::new();
        for i in 0..siblings {
            properties.insert(format!("p{i}"), json!({"type": "string"}));
        }
        let branches: Vec<Value> = (0..branches)
            .map(|i| json!({"required": [format!("p{}", i % siblings.max(1))]}))
            .collect();
        json!({"type": "object", "properties": properties, "anyOf": branches})
    }

    /// `links` definitions, each folding the reference to the next into its
    /// one `anyOf` branch: the fold's levels add up along the chain.
    fn fold_chain(links: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..links {
            let next = if i + 1 < links {
                json!({"$ref": format!("#/$defs/d{}", i + 1)})
            } else {
                json!({"type": "string"})
            };
            defs.insert(
                format!("d{i}"),
                json!({"type": "object", "properties": {"n": next}, "anyOf": [{"required": ["n"]}]}),
            );
        }
        json!({"$ref": "#/$defs/d0", "$defs": defs})
    }

    /// `schema` with the property `from` renamed `to` in every `properties`
    /// map, and in every `$ref` pointer through one; `None` where a map
    /// already has a property `to`.
    fn renamed(schema: &Value, from: &str, to: &str) -> Option<Value> {
        fn rename(node: &Value, from: &str, to: &str, names: bool) -> Option<Value> {
            Some(match node {
                Value::Array(items) => Value::Array(
                    items
                        .iter()
                        .map(|item| rename(item, from, to, false))
                        .collect::<Option<_>>()?,
                ),
                Value::Object(map) => {
                    if names && map.contains_key(from) && map.contains_key(to) {
                        return None;
                    }
                    let mut out = serde_json::Map::new();
                    for (key, value) in map {
                        let value = if key == "$ref"
                            && let Value::String(uri) = value
                        {
                            let segment = format!("/properties/{from}");
                            let parts: Vec<&str> = uri.split(&segment).collect();
                            let mut joined = parts[0].to_owned();
                            for part in &parts[1..] {
                                let whole = part.is_empty() || part.starts_with('/');
                                joined.push_str(&if whole {
                                    format!("/properties/{to}")
                                } else {
                                    segment.clone()
                                });
                                joined.push_str(part);
                            }
                            Value::String(joined)
                        } else {
                            rename(value, from, to, key == "properties")?
                        };
                        let key = if names && key == from {
                            to
                        } else {
                            key.as_str()
                        };
                        out.insert(key.to_owned(), value);
                    }
                    Value::Object(out)
                }
                other => other.clone(),
            })
        }
        rename(schema, from, to, false)
    }

    /// `definitions` definitions in one cycle, each reaching the next under
    /// `nesting` objects inside its property `x`.
    fn cycle_through_property(definitions: usize, nesting: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..definitions {
            let mut node = json!({"$ref": format!("#/$defs/D{}", (i + 1) % definitions)});
            for _ in 0..nesting {
                node = json!({"type": "object", "properties": {"y": node}});
            }
            defs.insert(
                format!("D{i}"),
                json!({"type": "object", "properties": {"x": node}}),
            );
        }
        json!({"$ref": "#/$defs/D0", "$defs": defs})
    }

    /// The families whose properties the fuzz renames, with the names to
    /// rename: a property spelled like a keyword is still a schema, so each
    /// variant must compile wherever the neutral one does.
    fn renaming_families() -> Vec<(Value, &'static [&'static str])> {
        let mut families: Vec<(Value, &'static [&'static str])> = vec![
            (
                json!({"$ref": "#/$defs/A", "$defs": {"A": {"type": "object",
                    "properties": {"x": {"description": "d", "allOf": [{"$ref": "#/$defs/A"}]}}}}}),
                &["x"],
            ),
            (allof_chain(150), &["next"]),
            (fold_chain(160), &["n"]),
            (cycle_through_property(30, 10), &["x", "y"]),
            (cycle_through_property(60, 25), &["x"]),
        ];
        for defs_first in [false, true] {
            for optional in [false, true] {
                families.push((pydantic_v1_node(defs_first, optional), &["parent"]));
            }
        }
        for schema in allof_through_defs() {
            families.push((schema, &["children", "inner"]));
        }
        families
    }

    /// The keywords the fuzz names properties after.
    const KEYWORD_NAMES: [&str; 16] = [
        "const",
        "enum",
        "default",
        "examples",
        "$defs",
        "definitions",
        "allOf",
        "anyOf",
        "oneOf",
        "$ref",
        "items",
        "properties",
        "not",
        "if",
        "then",
        "else",
    ];

    /// Unions beside each other, inside each other and beside `allOf`, which
    /// xgrammar folds without looping, and chains of them through `$ref`s
    /// that reach the bound through the folds' depth.
    fn union_neighbours() -> Vec<Value> {
        let mut schemas = vec![
            json!({"type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                               "x": {"type": "string"}, "y": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                "oneOf": [{"required": ["x"]}, {"required": ["y"]}]}),
            json!({"type": "object", "properties": {"a": {"type": "string"}},
                "anyOf": [{"anyOf": [{"required": ["a"]}, {"type": "object"}]}, {"type": "object"}]}),
            json!({"type": "object", "properties": {"a": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"type": "object"}],
                "allOf": [{"$ref": "#/$defs/B"}],
                "$defs": {"B": {"type": "object", "properties": {"b": {"type": "string"}}}}}),
        ];
        let chain = |links: usize| {
            let mut defs = serde_json::Map::new();
            for i in 0..links {
                let next = if i + 1 < links {
                    json!({"$ref": format!("#/$defs/d{}", i + 1)})
                } else {
                    json!({"type": "string"})
                };
                defs.insert(
                    format!("d{i}"),
                    json!({"type": "object",
                        "anyOf": [{"properties": {"n": next}}, {"type": "object"}],
                        "oneOf": [{"required": ["n"]}, {"maxProperties": 0}]}),
                );
            }
            json!({"$ref": "#/$defs/d0", "$defs": defs})
        };
        for depth in [1, 3, 6] {
            let mut branch = json!({"required": ["a"]});
            for _ in 0..depth {
                branch = json!({"anyOf": [branch, {"type": "object"}]});
            }
            schemas.push(json!({"type": "object",
                "properties": {"a": {"type": "string"}, "x": {"type": "string"}},
                "anyOf": [branch, {"type": "object"}],
                "oneOf": [{"required": ["x"]},
                          {"type": "object", "properties": {"y": {"type": "integer"}}}]}));
        }
        // A union inside an `allOf` member is folded with the merged object's
        // keywords, which its own hub does not charge: a chain of them shows
        // that stays inside the stack.
        let merged_chain = |links: usize| {
            let mut defs = serde_json::Map::new();
            for i in 0..links {
                let next = if i + 1 < links {
                    json!({"$ref": format!("#/$defs/d{}", i + 1)})
                } else {
                    json!({"type": "string"})
                };
                defs.insert(
                    format!("d{i}"),
                    json!({"type": "object",
                        "properties": {"m": {"type": "object", "properties": {"k": {"type": "string"}}}},
                        "allOf": [{"anyOf": [{"properties": {"n": next}}, {"type": "object"}]}]}),
                );
            }
            json!({"$ref": "#/$defs/d0", "$defs": defs})
        };
        for links in [60, 120, 160] {
            schemas.push(merged_chain(links));
        }
        // A wide inner union on a fold cycle, and one whose single deep branch
        // must still be charged.
        let wide = |width: usize, deep: Option<usize>| {
            let mut branches: Vec<Value> = (0..width)
                .map(|i| json!({"properties": {"k": {"const": i}}}))
                .collect();
            if let Some(levels) = deep {
                let mut node = json!({"type": "string"});
                for _ in 0..levels {
                    node = json!({"type": "object", "properties": {"d": node}});
                }
                branches[width / 2] = json!({"properties": {"d": node}});
            }
            json!({"type": "object",
                "properties": {"k": {"type": "integer"}, "x": {"type": "string"}},
                "anyOf": [{"anyOf": branches}, {"type": "object"}],
                "oneOf": [{"required": ["x"]}, {"properties": {"y": {"type": "integer"}}}]})
        };
        schemas.push(wide(1_100, None));
        schemas.push(wide(1_100, Some(50)));
        let mut nested = json!({"type": "string"});
        for _ in 0..30 {
            nested = json!({"anyOf": [{"type": "object", "properties": {"n": nested}}, {"type": "null"}]});
        }
        schemas.push(nested);
        for links in [40, 80, 120] {
            schemas.push(chain(links));
        }
        schemas
    }

    /// pydantic v1's recursive models, each describing its link to the next as
    /// a one-member `allOf`, every one listing children of the first. With
    /// `conflicting`, the link also says it is a string, which `MergeAllOf`
    /// cannot merge with the object it copies: without `reject_unsupported`,
    /// xgrammar falls back to parsing the member and expanding its `$ref`.
    fn described_chain(models: usize, conflicting: bool, defs_first: bool) -> Value {
        let mut definitions = serde_json::Map::new();
        for i in 0..models {
            let mut properties = serde_json::Map::new();
            properties.insert("name".into(), json!({"type": "string"}));
            properties.insert(
                "children".into(),
                json!({"type": "array", "items": {"$ref": "#/definitions/M0"}}),
            );
            if i + 1 < models {
                let mut next = json!({"description": "the next one",
                    "allOf": [{"$ref": format!("#/definitions/M{}", i + 1)}]});
                if conflicting {
                    next["type"] = json!("string");
                }
                properties.insert("next".into(), next);
            }
            definitions.insert(
                format!("M{i}"),
                json!({"type": "object", "properties": properties}),
            );
        }
        let root = json!({"root": {"$ref": "#/definitions/M0"}});
        if defs_first {
            json!({"definitions": definitions, "type": "object", "properties": root})
        } else {
            json!({"type": "object", "properties": root, "definitions": definitions})
        }
    }

    /// A `json_schema` format node for `schema`, with `extra` fields beside it.
    fn format_node(schema: Value, extra: &Value) -> Value {
        let mut node = json!({"type": "json_schema", "json_schema": schema});
        node.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        node
    }

    /// The schema families the depth check has been wrong about, at sizes
    /// around the bound, under the converters that treat `$ref` differently,
    /// and seeded random cycles, each as a `json_schema` format node.
    fn stress_formats() -> Vec<Value> {
        let mut schemas = Vec::new();
        for links in [100, 200, 340] {
            schemas.push(reference_chain(links));
        }
        // xgrammar's own compile is quadratic in the spellings, so the bound is
        // reached through depth instead.
        for (spellings, nesting) in [(50, 0), (10, 14), (30, 14), (40, 14)] {
            schemas.push(unrolled(spellings, nesting));
        }
        for definitions in [2, 4, 8, 20, 40, 160] {
            for defs_first in [false, true] {
                schemas.push(chained_through_interiors(definitions, 55, defs_first));
            }
        }
        schemas.extend(allof_cycles());
        for links in [100, 150, 250] {
            schemas.push(allof_chain(links));
        }
        schemas.extend(allof_through_defs());
        for models in [30, 60] {
            for defs_first in [false, true] {
                schemas.push(described_chain(models, false, defs_first));
            }
            schemas.push(described_chain(models, true, false));
        }
        schemas.extend(union_neighbours());
        // xgrammar's own fold is quadratic, so the width stays modest here; the
        // check's side is covered at 50,000 by 50,000 in formatspec-engine.
        schemas.push(wide_fold(100, 100));
        for links in [100, 160, 180] {
            schemas.push(fold_chain(links));
        }
        for (schema, names) in renaming_families() {
            for from in names {
                for to in KEYWORD_NAMES {
                    schemas.extend(renamed(&schema, from, to));
                }
            }
        }
        let mut rng = Seeded(0x9e37_79b9_7f4a_7c15);
        for _ in 0..300 {
            let definitions = 1 + rng.below(6);
            let nesting = rng.below(60);
            schemas.push(random_cycle(&mut rng, definitions, nesting));
        }
        let mut formats: Vec<Value> = Vec::new();
        for strict in [false, true] {
            let extra = json!({"reject_unsupported": strict});
            formats.extend(
                schemas
                    .iter()
                    .map(|schema| format_node(schema.clone(), &extra)),
            );
        }
        // xgrammar's default reads a malformed escape literally.
        for links in [300, 1_000, 8_000] {
            formats.push(format_node(
                malformed_escape_chain(links),
                &json!({"reject_unsupported": false}),
            ));
        }
        // The XML styles key a URI apart at the root object, below it, and in
        // a JSON leaf, so a recursive definition nests up to three times.
        let leaf = |mut schema: Value| {
            if let Some(defs) = schema.get_mut("$defs").and_then(Value::as_object_mut) {
                for def in defs.values_mut() {
                    if let Some(def) = def.as_object_mut() {
                        def.insert("x-modular-json-leaf".into(), json!(true));
                    }
                }
            }
            schema
        };
        for style in ["qwen_xml", "minimax_m3_xml"] {
            let extra = json!({"style": style});
            for (spellings, nesting) in [(3, 14), (10, 14), (12, 14)] {
                formats.push(format_node(leaf(unrolled(spellings, nesting)), &extra));
            }
            for links in [100, 340] {
                formats.push(format_node(leaf(reference_chain(links)), &extra));
            }
            for schema in allof_cycles() {
                formats.push(format_node(schema, &extra));
            }
        }
        formats
    }

    fn format_payload(format: &Value) -> GrammarPayload {
        single_node_tag(format.clone())
    }

    /// Run by [`admitted_schemas_compile_on_a_small_stack`] in a child process,
    /// since a stack overflow aborts it.
    #[test]
    #[ignore = "the child half of admitted_schemas_compile_on_a_small_stack"]
    fn compile_schemas_on_a_small_stack() {
        let Ok(path) = std::env::var(CHILD_SCHEMAS) else {
            return;
        };
        let schemas: Vec<Value> =
            serde_json::from_str(&std::fs::read_to_string(path).expect("reads")).expect("parses");
        std::thread::Builder::new()
            .stack_size(SMALL_STACK)
            .spawn(move || {
                let backend = new_backend();
                for (index, schema) in schemas.iter().enumerate() {
                    eprintln!("compiling schema {index}");
                    // A refusal is fine; only an overflow, which aborts, is not.
                    drop(backend.compile(&format_payload(schema)));
                }
            })
            .expect("spawns")
            .join()
            .expect("the compile thread returns");
    }

    fn admits(format: &Value) -> bool {
        formatspec_engine::check_schema_depths(&format_payload(format)).is_ok()
    }

    /// Each family reaches both sides of the bound, so the compile below runs
    /// the admitted side at its deepest.
    #[test]
    fn the_stress_families_straddle_the_bound() {
        for style in [
            json!({}),
            json!({"style": "qwen_xml"}),
            json!({"style": "minimax_m3_xml"}),
        ] {
            for schema in allof_cycles() {
                assert!(
                    !admits(&format_node(schema, &style)),
                    "an allOf cycle never ends"
                );
            }
        }
        for schema in allof_through_defs() {
            assert!(admits(&format_node(schema, &json!({}))), "the copy ends");
        }
        let unions = union_neighbours();
        for schema in &unions[..7] {
            for strict in [false, true] {
                let extra = json!({"reject_unsupported": strict});
                assert!(
                    admits(&format_node(schema.clone(), &extra)),
                    "the folds end"
                );
            }
        }
        // A wide inner union on a fold cycle is admitted, with or without one
        // deep branch.
        for schema in &unions[9..11] {
            for strict in [false, true] {
                let extra = json!({"reject_unsupported": strict});
                assert!(
                    admits(&format_node(schema.clone(), &extra)),
                    "one branch a stack"
                );
            }
        }
        // The `allOf`-member union chain reaches the bound at 120 links.
        assert!(admits(&format_node(unions[7].clone(), &json!({}))));
        assert!(!admits(&format_node(unions[8].clone(), &json!({}))));
        assert!(admits(&format_node(wide_fold(100, 100), &json!({}))));
        assert!(admits(&format_node(fold_chain(160), &json!({}))));
        assert!(!admits(&format_node(fold_chain(180), &json!({}))));
        // Renaming a property never moves a family across the bound.
        for (schema, names) in renaming_families() {
            let expected = admits(&format_node(schema.clone(), &json!({})));
            for from in names {
                for to in KEYWORD_NAMES {
                    if let Some(variant) = renamed(&schema, from, to) {
                        let actual = admits(&format_node(variant, &json!({})));
                        assert_eq!(actual, expected, "{from} renamed {to}");
                    }
                }
            }
        }
        // Described model chains fit at 60, merged or, where `MergeAllOf`
        // cannot merge, parsed member by member.
        for strict in [false, true] {
            let extra = json!({"reject_unsupported": strict});
            for defs_first in [false, true] {
                assert!(admits(&format_node(
                    described_chain(60, false, defs_first),
                    &extra
                )));
            }
            assert!(admits(&format_node(
                described_chain(60, true, false),
                &extra
            )));
        }
        let strict = json!({"reject_unsupported": true});
        assert!(admits(&format_node(allof_chain(150), &strict)));
        assert!(!admits(&format_node(allof_chain(250), &strict)));
        let lenient = json!({"reject_unsupported": false});
        assert!(admits(&format_node(malformed_escape_chain(300), &lenient)));
        assert!(!admits(&format_node(
            malformed_escape_chain(1_000),
            &lenient
        )));
        let xml = json!({"style": "minimax_m3_xml"});
        assert!(admits(&format_node(unrolled(10, 14), &xml)));
        assert!(!admits(&format_node(unrolled(12, 14), &xml)));
    }

    /// Every schema the depth check admits compiles on the stack the bound is
    /// sized for: the check must not understate how deep the converter nests.
    #[test]
    fn admitted_schemas_compile_on_a_small_stack() {
        let admitted: Vec<Value> = stress_formats().into_iter().filter(admits).collect();
        assert!(admitted.len() > 600, "{} admitted", admitted.len());
        let path = std::env::temp_dir().join(format!(
            "formatspec-xgrammar-small-stack-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_string(&admitted).expect("serializes"))
            .expect("writes");
        let child = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "--exact",
                "ffi::tests::compile_schemas_on_a_small_stack",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_SCHEMAS, &path)
            .output()
            .expect("the child runs");
        drop(std::fs::remove_file(&path));
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            child.status.success(),
            "an admitted schema overflowed {SMALL_STACK} bytes of stack: {}",
            stderr.lines().rev().take(4).collect::<Vec<_>>().join(" | ")
        );
        assert!(
            stderr.contains(&format!("compiling schema {}", admitted.len() - 1)),
            "the child compiled every schema"
        );
    }
}
