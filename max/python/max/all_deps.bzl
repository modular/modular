"""Lists all of the MAX Python API subtargets"""

load("//bazel:internal_deps.bzl", "internal_only")
load("//max/python/max/pipelines/architectures:all_arches.bzl", "ALL_ARCHITECTURES")

ALL_MAX_PYTHON_DEPS = ALL_ARCHITECTURES + [
    "//max/python/max:_core",
    "//max/python/max:_kv_core",
    "//max/python/max:tensor",
    "//max/python/max/_entrypoints",
    "//max/python/max/_entrypoints:_pipelines",
    "//max/python/max/_entrypoints:gpu-query",
    "//max/python/max/_entrypoints:pipelines",
    "//max/python/max/_entrypoints:replay_recording",
    "//max/python/max/_interpreter_ops",
    "//max/python/max/_xgrammar",
    "//max/python/max/diagnostics",
    "//max/python/max/driver",
    "//max/python/max/dtype",
    "//max/python/max/engine",
    "//max/python/max/experimental",
    "//max/python/max/experimental/cascade",
    "//max/python/max/experimental/cascade/deployment:routing",
    "//max/python/max/experimental/cascade/serve:main_lib",
    "//max/python/max/experimental/cascade/workers",
    "//max/python/max/nn",
    "//max/python/max/tensor/testing",
    "//max/python/max/experimental/torch",
    "//max/python/max/transforms",
    "//max/python/max/graph",
    "//max/python/max/mlir",
    "//max/python/max/nn/legacy",
    "//max/python/max/nn/legacy/hooks",
    "//max/python/max/pipelines",
    "//max/python/max/pipelines/architectures",
    "//max/python/max/pipelines/architectures/eagle_common",
    "//max/python/max/pipelines/modeling",
    "//max/python/max/profiler",
    "//max/python/max/serve",
    "//max/python/max/serve/mocks",
    "//max/python/max/serve/telemetry:serve_run",
    "//max/python/max/support",
] + internal_only([
    # Public once the export carries //tokenizer.
    "//max/python/max/serve/fast_tokenizer",
])
