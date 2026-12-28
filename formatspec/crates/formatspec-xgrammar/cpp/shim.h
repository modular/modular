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
/*
 * The only C++/Rust seam for the xgrammar backend.
 *
 * Handles are opaque heap pointers to xgrammar's PImpl wrappers; Rust owns them
 * and frees them through the matching fsxg_*_free. Every entry is nothrow at
 * the boundary: xgrammar throws on a malformed grammar or vocab, and an
 * exception crossing into Rust is undefined behavior, so constructors convert
 * one to a null handle plus a thread-local message readable with
 * fsxg_last_error.
 */
#ifndef FORMATSPEC_XGRAMMAR_SHIM_H
#define FORMATSPEC_XGRAMMAR_SHIM_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The shared library's whole export surface. Everything else, xgrammar's own
 * symbols included, is compiled hidden, so a second copy of xgrammar in the
 * process cannot merge with this one's grammar state.
 */
#define FSXG_API __attribute__((visibility("default")))

typedef struct fsxg_tokenizer_info fsxg_tokenizer_info;
typedef struct fsxg_compiler fsxg_compiler;
typedef struct fsxg_compiled_grammar fsxg_compiled_grammar;
typedef struct fsxg_matcher fsxg_matcher;

/* This thread's last error. Valid until the next shim call; never null. */
FSXG_API const char *fsxg_last_error(void);

/*
 * TokenizerInfo over an already-decoded vocab: vocab_lens[i] is the length of
 * token i's bytes inside the concatenated vocab_ptr. The bytes are the tokens'
 * true bytes, so the metadata vocab type is RAW; a second decode pass inside
 * xgrammar would corrupt them. add_prefix_space is fixed false: xgrammar only
 * stores it.
 *
 * stop_ids are the stop tokens for THIS grammar, not the model's whole set:
 * xgrammar fixes stop classification here, so an id the grammar places
 * structurally must be excluded or the grammar can never emit it.
 *
 * special_ids are the ids whose bytes must not match as ordinary content. A
 * special token's surface is spellable text -- Gemma 4 closes a tool-call
 * string with <|"|>, every character of which is legal string content -- so
 * leaving it in the content alphabet lets the matcher read a delimiter as more
 * characters while the decoder ends the value there. They stay emittable where
 * the grammar names them with Token().
 */
FSXG_API fsxg_tokenizer_info *
fsxg_tokenizer_info_new(const uint8_t *vocab_ptr, const int32_t *vocab_lens,
                        int32_t vocab_count, int32_t vocab_size,
                        const int32_t *stop_ids, int32_t stop_count,
                        const int32_t *special_ids, int32_t special_count);
FSXG_API void fsxg_tokenizer_info_free(fsxg_tokenizer_info *);

/*
 * GrammarCompiler over the tokenizer info. Pass cache_enabled=0 to disable
 * xgrammar's internal compiled-grammar cache: it keys on the character-FSM hash
 * alone, so two structural tags that collide there but carry different token
 * edges swap masks. The sound full-key cache belongs one layer up in the engine
 * runtime.
 */
FSXG_API fsxg_compiler *fsxg_compiler_new(const fsxg_tokenizer_info *,
                                          int cache_enabled);
FSXG_API void fsxg_compiler_free(fsxg_compiler *);

/*
 * Compile inputs are retained in an in-memory ring of eight entries, at most
 * 4 MiB of payload/root bytes each. This on-demand JSON snapshot is oldest
 * first, includes failed attempts, and contains sensitive request data.
 * The returned string belongs to this thread until its next snapshot call;
 * null means failure (fsxg_last_error). Not async-signal-safe. Nothing is
 * automatically persisted on exit; retrieve while the process is running or
 * inspect the ring in a core dump.
 *
 * New compilers read FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS (default 100000,
 * positive integer). The cap applies after conversion to grammar expressions,
 * before optimization and token-mask compilation. Over-limit compiles return
 * null with an ordinary error. Converter depth/node limits remain independent.
 */
FSXG_API const char *fsxg_recent_compile_inputs_json(void);

FSXG_API fsxg_compiled_grammar *
fsxg_compile_structural_tag(fsxg_compiler *, const char *tag_json);

/*
 * The native compile entries, for proving a single-node StructuralTag accepts
 * the same language as the direct call. json_schema compiles with the compact
 * whitespace the fold emits, not xgrammar's unbounded default, so the two sides
 * are comparable.
 */
FSXG_API fsxg_compiled_grammar *fsxg_compile_json_schema(fsxg_compiler *,
                                                         const char *schema);
FSXG_API fsxg_compiled_grammar *fsxg_compile_regex(fsxg_compiler *,
                                                   const char *regex);
FSXG_API fsxg_compiled_grammar *
fsxg_compile_grammar(fsxg_compiler *, const char *ebnf_str,
                     const char *root_rule_name);
FSXG_API void fsxg_compiled_grammar_free(fsxg_compiled_grammar *);

/*
 * Approximate bytes the compiled grammar holds, its per-state token masks
 * included (xgrammar's CompiledGrammar::MemorySizeBytes), or -1 on error. The
 * matchers built from it share these bytes, so a template cache budgets on it.
 */
FSXG_API int64_t
fsxg_compiled_grammar_memory_bytes(const fsxg_compiled_grammar *);

FSXG_API fsxg_matcher *fsxg_matcher_new(const fsxg_compiled_grammar *);
FSXG_API void fsxg_matcher_free(fsxg_matcher *);

/*
 * A deep copy of the per-request parser state that shares the immutable
 * compiled grammar with the source, so advancing one never touches the other.
 */
FSXG_API fsxg_matcher *fsxg_matcher_fork(const fsxg_matcher *);

/*
 * Fill the next-token bitmask into `bitmask_words` int32 words (the engine's
 * packed mask). Returns 1 when the mask must be applied, 0 when every token is
 * allowed and the buffer was NOT written, -1 on error. `*terminated` reports
 * whether the stop token has been consumed, so the caller needs no second call.
 */
FSXG_API int fsxg_matcher_fill_bitmask(fsxg_matcher *, int32_t *bitmask,
                                       int32_t bitmask_words,
                                       int32_t *terminated);

/* 1 accepted, 0 grammar-rejected, -1 internal error; `*terminated` as above. */
FSXG_API int fsxg_matcher_accept_token(fsxg_matcher *, int32_t token_id,
                                       int32_t *terminated);
/* 1 on success, -1 internal error; `*terminated` as above. xgrammar throws when
 * `num_tokens` exceeds the accepted steps, and a refused unwind leaves the
 * matcher mid-probe, so this reports rather than returning void. */
FSXG_API int fsxg_matcher_rollback(fsxg_matcher *, int32_t num_tokens,
                                   int32_t *terminated);

/* 1 when the grammar's root document is complete without requiring a stop
 * token, 0 when incomplete, and -1 when xgrammar could not answer. */
FSXG_API int fsxg_matcher_is_completed(const fsxg_matcher *);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // FORMATSPEC_XGRAMMAR_SHIM_H
