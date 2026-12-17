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

#include "shim.h"
#include <picojson.h>

#include <dlpack/dlpack.h>
#include <xgrammar/compiler.h>
#include <xgrammar/grammar.h>
#include <xgrammar/matcher.h>
#include <xgrammar/tokenizer_info.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace xgrammar;

namespace {

thread_local std::string g_last_error;

// Match formatspec_wire::MAX_PAYLOAD_BYTES, including for direct shim callers.
constexpr size_t kMaxPayloadBytes = 4 * 1024 * 1024;
constexpr size_t kBreadcrumbCount = 8;

struct CompileBreadcrumb {
  uint64_t sequence = 0;
  std::string kind;
  std::string payload;
  std::string root;
  bool truncated = false;
};
std::mutex g_breadcrumb_mutex;
std::array<CompileBreadcrumb, kBreadcrumbCount> g_breadcrumbs;
uint64_t g_compile_sequence = 0;

void record_compile(const char *kind, const char *input,
                    const char *root = "") {
  const size_t length = strnlen(input, kMaxPayloadBytes + 1);
  const size_t root_length = strnlen(root, kMaxPayloadBytes + 1);
  const size_t stored_length = std::min(length, kMaxPayloadBytes);
  const size_t stored_root_length =
      std::min(root_length, kMaxPayloadBytes - stored_length);
  CompileBreadcrumb entry{0, kind, std::string(input, stored_length),
                          std::string(root, stored_root_length),
                          length != stored_length ||
                              root_length != stored_root_length};
  {
    std::lock_guard<std::mutex> lock(g_breadcrumb_mutex);
    entry.sequence = ++g_compile_sequence;
    g_breadcrumbs[(entry.sequence - 1) % kBreadcrumbCount] = std::move(entry);
  }
  if (length > kMaxPayloadBytes ||
      root_length > kMaxPayloadBytes - stored_length) {
    throw std::runtime_error("xgrammar compile payload exceeds 4 MiB limit");
  }
}

DLTensor make_cpu_int32_1d(int32_t *data, int64_t *shape) {
  DLTensor t;
  std::memset(&t, 0, sizeof(t));
  t.data = data;
  t.device.device_type = kDLCPU;
  t.device.device_id = 0;
  t.ndim = 1;
  t.dtype.code = kDLInt;
  t.dtype.bits = 32;
  t.dtype.lanes = 1;
  t.shape = shape;
  t.strides = nullptr;
  t.byte_offset = 0;
  return t;
}

// xgrammar splits one grammar's compile across this many threads. It is a
// per-compile pool, so it bounds the burst a single admission can spend, not
// the runtime's total parallelism.
constexpr int kCompileThreads = 8;

} // namespace

// Each handle owns its xgrammar wrapper by value; every one is a cheap
// shared_ptr, so new/delete on the Rust side is the whole ownership story.
struct fsxg_tokenizer_info {
  TokenizerInfo info;
  explicit fsxg_tokenizer_info(TokenizerInfo i) : info(std::move(i)) {}
};
struct fsxg_compiler {
  GrammarCompiler compiler;
  explicit fsxg_compiler(GrammarCompiler c) : compiler(std::move(c)) {}
};
struct fsxg_compiled_grammar {
  CompiledGrammar grammar;
  explicit fsxg_compiled_grammar(CompiledGrammar g) : grammar(std::move(g)) {}
};
struct fsxg_matcher {
  GrammarMatcher matcher;
  explicit fsxg_matcher(GrammarMatcher m) : matcher(std::move(m)) {}
};

// The boundary's exception conversion, in one place: an exception reaching Rust
// is undefined behavior, so every entry ends in ON_ERROR with the cause left in
// g_last_error.
#define FSXG_CATCH(WHAT, ON_ERROR)                                             \
  catch (const std::exception &e) {                                            \
    g_last_error = e.what();                                                   \
    ON_ERROR;                                                                  \
  }                                                                            \
  catch (...) {                                                                \
    g_last_error = "unknown error in " WHAT;                                   \
    ON_ERROR;                                                                  \
  }

// `new HANDLE(EXPR)` under that conversion. EXPR comes last so its own commas
// need no extra parens.
#define FSXG_NEW_BODY(HANDLE, WHAT, EXPR)                                      \
  try {                                                                        \
    return new HANDLE(EXPR);                                                   \
  }                                                                            \
  FSXG_CATCH(WHAT, return nullptr)

// An int-returning step, with -1 for a fault so it stays distinguishable from a
// grammar reject.
#define FSXG_STEP_BODY(WHAT, BODY)                                             \
  try {                                                                        \
    BODY                                                                       \
  }                                                                            \
  FSXG_CATCH(WHAT, return -1)

extern "C" {

const char *fsxg_last_error(void) { return g_last_error.c_str(); }

fsxg_tokenizer_info *
fsxg_tokenizer_info_new(const uint8_t *vocab_ptr, const int32_t *vocab_lens,
                        int32_t vocab_count, int32_t vocab_size,
                        const int32_t *stop_ids, int32_t stop_count,
                        const int32_t *special_ids, int32_t special_count) {
  try {
    std::vector<std::string> encodedVocab;
    encodedVocab.reserve(static_cast<size_t>(vocab_count));
    size_t offset = 0;
    for (int32_t i = 0; i < vocab_count; ++i) {
      const size_t len = static_cast<size_t>(vocab_lens[i]);
      encodedVocab.emplace_back(
          reinterpret_cast<const char *>(vocab_ptr) + offset, len);
      offset += len;
    }

    // The bytes are already the tokens' true bytes, so RAW: any other vocab
    // type would run a second decode pass over them inside xgrammar.
    std::vector<int32_t> stops(stop_ids, stop_ids + stop_count);
    std::vector<int32_t> specials(special_ids, special_ids + special_count);
    return new fsxg_tokenizer_info(TokenizerInfo(
        encodedVocab, VocabType::RAW, vocab_size, std::move(stops),
        /*add_prefix_space=*/false, std::move(specials)));
  }
  FSXG_CATCH("fsxg_tokenizer_info_new", return nullptr)
}

void fsxg_tokenizer_info_free(fsxg_tokenizer_info *p) { delete p; }

fsxg_compiler *fsxg_compiler_new(const fsxg_tokenizer_info *ti,
                                 int cache_enabled) {
  FSXG_NEW_BODY(fsxg_compiler, "fsxg_compiler_new",
                GrammarCompiler(ti->info, kCompileThreads, cache_enabled != 0));
}

void fsxg_compiler_free(fsxg_compiler *p) { delete p; }

const char *fsxg_recent_compile_inputs_json(void) {
  try {
    // Serialize outside the writer lock; diagnostic reads must not stall
    // admission.
    std::array<CompileBreadcrumb, kBreadcrumbCount> entries;
    {
      std::lock_guard<std::mutex> lock(g_breadcrumb_mutex);
      entries = g_breadcrumbs;
    }
    std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) {
      return a.sequence < b.sequence;
    });
    picojson::array result;
    for (const auto &entry : entries) {
      if (entry.sequence == 0)
        continue;
      picojson::object item;
      item["sequence"] = picojson::value(std::to_string(entry.sequence));
      item["kind"] = picojson::value(entry.kind);
      item["payload"] = picojson::value(entry.payload);
      item["root"] = picojson::value(entry.root);
      item["truncated"] = picojson::value(entry.truncated);
      result.emplace_back(item);
    }
    thread_local std::string snapshot;
    snapshot = picojson::value(result).serialize();
    return snapshot.c_str();
  }
  FSXG_CATCH("fsxg_recent_compile_inputs_json", return nullptr)
}

fsxg_compiled_grammar *fsxg_compile_structural_tag(fsxg_compiler *c,
                                                   const char *tag_json) {
  try {
    record_compile("structural_tag", tag_json);
    return new fsxg_compiled_grammar(
        c->compiler.CompileStructuralTag(std::string(tag_json)));
  }
  FSXG_CATCH("fsxg_compile_structural_tag", return nullptr)
}

fsxg_compiled_grammar *fsxg_compile_json_schema(fsxg_compiler *c,
                                                const char *schema) {
  std::optional<std::pair<std::string, std::string>> separators =
      std::make_pair(std::string(","), std::string(":"));
  try {
    record_compile("json_schema", schema);
    return new fsxg_compiled_grammar(
        c->compiler.CompileJSONSchema(std::string(schema),
                                      /*any_whitespace=*/false,
                                      /*indent=*/std::nullopt, separators));
  }
  FSXG_CATCH("fsxg_compile_json_schema", return nullptr)
}

fsxg_compiled_grammar *fsxg_compile_regex(fsxg_compiler *c, const char *regex) {
  try {
    record_compile("regex", regex);
    return new fsxg_compiled_grammar(
        c->compiler.CompileRegex(std::string(regex)));
  }
  FSXG_CATCH("fsxg_compile_regex", return nullptr)
}

fsxg_compiled_grammar *fsxg_compile_grammar(fsxg_compiler *c,
                                            const char *ebnf_str,
                                            const char *root_rule_name) {
  try {
    record_compile("grammar", ebnf_str, root_rule_name);
    return new fsxg_compiled_grammar(c->compiler.CompileGrammar(
        std::string(ebnf_str), std::string(root_rule_name)));
  }
  FSXG_CATCH("fsxg_compile_grammar", return nullptr)
}

void fsxg_compiled_grammar_free(fsxg_compiled_grammar *p) { delete p; }

int64_t fsxg_compiled_grammar_memory_bytes(const fsxg_compiled_grammar *g) {
  try {
    return static_cast<int64_t>(g->grammar.MemorySizeBytes());
  }
  FSXG_CATCH("fsxg_compiled_grammar_memory_bytes", return -1)
}

fsxg_matcher *fsxg_matcher_new(const fsxg_compiled_grammar *g) {
  FSXG_NEW_BODY(fsxg_matcher, "fsxg_matcher_new", GrammarMatcher(g->grammar));
}

void fsxg_matcher_free(fsxg_matcher *p) { delete p; }

fsxg_matcher *fsxg_matcher_fork(const fsxg_matcher *m) {
  FSXG_NEW_BODY(fsxg_matcher, "fsxg_matcher_fork", m->matcher.Fork());
}

int fsxg_matcher_fill_bitmask(fsxg_matcher *m, int32_t *bitmask,
                              int32_t bitmask_words, int32_t *terminated) {
  FSXG_STEP_BODY("fill_bitmask", {
    *terminated = m->matcher.IsTerminated() ? 1 : 0;
    // A terminated matcher has no next-token set. Report all-disallowed rather
    // than calling into xgrammar, which treats it as a precondition failure.
    if (m->matcher.IsTerminated()) {
      std::memset(bitmask, 0,
                  sizeof(int32_t) * static_cast<size_t>(bitmask_words));
      return 1;
    }
    int64_t shape[1] = {bitmask_words};
    DLTensor tensor = make_cpu_int32_1d(bitmask, shape);
    return m->matcher.FillNextTokenBitmask(&tensor, 0, false) ? 1 : 0;
  });
}

int fsxg_matcher_accept_token(fsxg_matcher *m, int32_t token_id,
                              int32_t *terminated) {
  FSXG_STEP_BODY("accept_token", {
    const bool accepted = m->matcher.AcceptToken(token_id, false);
    *terminated = m->matcher.IsTerminated() ? 1 : 0;
    return accepted ? 1 : 0;
  });
}

int fsxg_matcher_rollback(fsxg_matcher *m, int32_t num_tokens,
                          int32_t *terminated) {
  FSXG_STEP_BODY("rollback", {
    m->matcher.Rollback(num_tokens);
    *terminated = m->matcher.IsTerminated() ? 1 : 0;
    return 1;
  });
}

int fsxg_matcher_is_completed(const fsxg_matcher *m) {
  FSXG_STEP_BODY("is_completed", { return m->matcher.IsCompleted() ? 1 : 0; });
}

} // extern "C"
