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
//
// Reads the launch description the compiler plugin embeds in every Vulkan
// SPIR-V module as `OpModuleProcessed "mojo.vulkan.abi {json}"`. The JSON is
// small and fixed-shape, so a minimal reader suffices. Adapted from
// adityaGoCT/mojo-adreno's driver/json.h and driver/plugin.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_LAUNCHDESCRIPTION_H
#define PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_LAUNCHDESCRIPTION_H

#include "VulkanProtocol.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace vulkan_driver {

struct Json {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  double number = 0;
  std::string text;
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> fields;

  const Json *get(const char *key) const {
    for (const auto &field : fields)
      if (field.first == key)
        return &field.second;
    return nullptr;
  }
  int64_t integer(const char *key, int64_t fallback = -1) const {
    const Json *value = get(key);
    return value && value->kind == Number ? static_cast<int64_t>(value->number)
                                          : fallback;
  }
};

struct JsonParser {
  const char *p;
  const char *end;

  void space() {
    while (p < end && std::isspace(static_cast<unsigned char>(*p)))
      ++p;
  }

  bool parse(Json &out) {
    space();
    if (p >= end)
      return false;
    if (*p == '{') {
      out.kind = Json::Object;
      ++p;
      space();
      if (p < end && *p == '}')
        return ++p, true;
      for (;;) {
        Json key, value;
        if (!parse(key) || key.kind != Json::String)
          return false;
        space();
        if (p >= end || *p++ != ':' || !parse(value))
          return false;
        out.fields.emplace_back(key.text, std::move(value));
        space();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        return p < end && *p++ == '}';
      }
    }
    if (*p == '[') {
      out.kind = Json::Array;
      ++p;
      space();
      if (p < end && *p == ']')
        return ++p, true;
      for (;;) {
        Json value;
        if (!parse(value))
          return false;
        out.items.push_back(std::move(value));
        space();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        return p < end && *p++ == ']';
      }
    }
    if (*p == '"') {
      out.kind = Json::String;
      for (++p; p < end && *p != '"'; ++p) {
        if (*p == '\\' && p + 1 < end)
          ++p;
        out.text += *p;
      }
      return p < end && *p++ == '"';
    }
    if (!std::strncmp(p, "null", 4)) {
      p += 4;
      return true;
    }
    if (static_cast<size_t>(end - p) >= 4 && !std::strncmp(p, "true", 4)) {
      out.kind = Json::Bool;
      out.number = 1;
      p += 4;
      return true;
    }
    if (static_cast<size_t>(end - p) >= 5 && !std::strncmp(p, "false", 5)) {
      out.kind = Json::Bool;
      p += 5;
      return true;
    }
    char *next = nullptr;
    std::string tmp(p, end - p);
    out.kind = Json::Number;
    out.number = std::strtod(tmp.c_str(), &next);
    if (next == tmp.c_str())
      return false;
    p += next - tmp.c_str();
    return true;
  }
};

/// The launch description embedded in a SPIR-V module, or false.
inline bool findLaunchDescription(const uint32_t *words, size_t count,
                                  Json &out) {
  static const char prefix[] = "mojo.vulkan.abi ";
  if (count < 5 || words[0] != 0x07230203)
    return false;
  for (size_t at = 5; at < count;) {
    uint32_t n = words[at] >> 16;
    uint32_t opcode = words[at] & 0xffff;
    if (!n || at + n > count)
      break;
    if (opcode == 330) { // OpModuleProcessed
      const char *text = reinterpret_cast<const char *>(&words[at + 1]);
      size_t length = strnlen(text, (n - 1) * 4);
      if (length > sizeof prefix - 1 &&
          !std::strncmp(text, prefix, sizeof prefix - 1)) {
        JsonParser parser{text + sizeof prefix - 1, text + length};
        return parser.parse(out) && out.kind == Json::Object;
      }
    }
    at += n;
  }
  return false;
}

struct LaunchLeaf {
  int64_t arg = -1;
  int64_t offset = 0;
  uint32_t bytes = 8;
  int blockDim = -1;
  bool used = true;
  bool written = true;
};

struct LaunchDescription {
  std::string kernel;
  std::string entry = "main";
  std::vector<LaunchLeaf> buffers;
  std::vector<LaunchLeaf> slots;
  std::vector<uint64_t> argBytes;
  bool hasParams = false;
};

inline uint32_t scalarBytes(const std::string &type) {
  if (type == "i1" || type == "i8")
    return 1;
  if (type == "i16" || type == "half" || type == "bfloat")
    return 2;
  if (type == "i32" || type == "float")
    return 4;
  return 8;
}

inline bool parseLaunchDescription(const std::string &spirv,
                                   LaunchDescription &out, std::string &why) {
  const uint32_t *words = reinterpret_cast<const uint32_t *>(spirv.data());
  size_t count = spirv.size() / 4;
  if (spirv.size() < 20 || spirv.size() % 4 != 0 || words[0] != 0x07230203) {
    why = "not a SPIR-V module";
    return false;
  }
  Json json;
  if (!findLaunchDescription(words, count, json)) {
    why = "SPIR-V module without a mojo.vulkan.abi launch description";
    return false;
  }
  const Json *abi = json.get("abi");
  if (!abi || abi->kind != Json::String || abi->text != "mojo-vulkan-1") {
    why = "unsupported launch description ABI";
    return false;
  }
  if (const Json *kernel = json.get("kernel");
      kernel && kernel->kind == Json::String)
    out.kernel = kernel->text;
  if (const Json *entry = json.get("entry");
      entry && entry->kind == Json::String)
    out.entry = entry->text;
  if (out.entry.empty() || out.entry.size() >= 128) {
    why = "launch description has an invalid entry point name";
    return false;
  }

  const Json *args = json.get("args");
  if (!args || args->kind != Json::Array) {
    why = "launch description has no args array";
    return false;
  }
  for (const Json &arg : args->items) {
    int64_t bytes = arg.integer("bytes");
    if (bytes < 0 || bytes > (1 << 20)) {
      why = "launch description has an invalid argument size";
      return false;
    }
    out.argBytes.push_back(static_cast<uint64_t>(bytes));
  }
  const Json *buffers = json.get("buffers");
  if (buffers && buffers->kind == Json::Array) {
    for (size_t i = 0; i < buffers->items.size(); ++i) {
      const Json &b = buffers->items[i];
      int64_t arg = b.integer("arg");
      int64_t offset = b.integer("offset");
      if (b.integer("binding") != static_cast<int64_t>(i))
        return why = "launch description bindings are not consecutive", false;
      if (arg < 0 || static_cast<size_t>(arg) >= out.argBytes.size() ||
          offset < 0 ||
          static_cast<uint64_t>(offset) + 8 > out.argBytes[arg]) {
        why = "launch description buffer points outside its argument";
        return false;
      }
      const Json *access = b.get("access");
      std::string mode = access && access->kind == Json::String
                             ? access->text
                             : std::string();
      out.buffers.push_back(LaunchLeaf{arg, offset, 8, -1, mode != "none",
                                       mode == "write" || mode == "read_write"});
    }
  }
  if (out.buffers.size() > VK_DRIVER_MAX_BINDINGS) {
    why = "kernel needs more than 64 storage buffers";
    return false;
  }
  const Json *params = json.get("params");
  if (params && params->kind == Json::Object) {
    out.hasParams = true;
    const Json *slots = params->get("slots");
    if (!slots || slots->kind != Json::Array) {
      why = "launch description params has no slots";
      return false;
    }
    for (const Json &s : slots->items) {
      const Json *value = s.get("value");
      if (value && value->kind == Json::String) {
        if (value->text.size() < 11 ||
            value->text.substr(0, 10) != "block_dim.") {
          why = "unsupported value slot in launch description";
          return false;
        }
        char dim = value->text.back();
        if (dim != 'x' && dim != 'y' && dim != 'z') {
          why = "unsupported block dimension in launch description";
          return false;
        }
        LaunchLeaf leaf;
        leaf.blockDim = dim == 'x' ? 0 : dim == 'y' ? 1 : 2;
        leaf.used = false;
        out.slots.push_back(leaf);
      } else {
        int64_t arg = s.integer("arg");
        int64_t offset = s.integer("offset");
        const Json *type = s.get("type");
        uint32_t bytes =
            scalarBytes(type && type->kind == Json::String ? type->text : "");
        if (arg < 0 || static_cast<size_t>(arg) >= out.argBytes.size() ||
            offset < 0 ||
            static_cast<uint64_t>(offset) + bytes > out.argBytes[arg]) {
          why = "launch description params slot points outside its argument";
          return false;
        }
        out.slots.push_back(
            LaunchLeaf{arg, offset, bytes, -1, true, false});
      }
    }
    if (out.slots.size() > (1u << 16)) {
      why = "launch description has too many params slots";
      return false;
    }
  }
  return true;
}

} // namespace vulkan_driver

#endif // PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_LAUNCHDESCRIPTION_H
