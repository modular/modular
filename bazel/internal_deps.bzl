"""Dependencies that only the internal build has.

The open-source counterpart of the internal //bazel:internal_deps.bzl, so a
BUILD file that both trees build loads one label. The lists are empty and the
helpers return nothing here, HAS_DKV is false, and REQUIRES_DKV marks a test
incompatible. A test's MiniMax-M3 tokenizer data also makes it incompatible.
"""

MACH_PROFILER_SHIM = []

MACH_PRIVATE_ARCHITECTURES = []

MACH_PRIVATE_RECIPES = []

MINIMAX_M3_TEST_DATA = ["//bazel:minimax_m3_tokenizer"]

MINIMAX_M3_TEST_ENV = {}

def on_dkv_platform(values):  # buildifier: disable=unused-variable
    """Dependencies or crate features a target takes where dKV builds."""
    return []

def off_dkv_platform(values):  # buildifier: disable=unused-variable
    """Dependencies a target takes where dKV does not build."""
    return []

def internal_only(values):  # buildifier: disable=unused-variable
    """Dependencies or data that exist only in the internal repo."""
    return []

# `target_compatible_with` for a test that cannot build without dKV.
REQUIRES_DKV = ["@platforms//:incompatible"]

# Whether this tree has dKV, for a target that runs cargo itself.
HAS_DKV = False
