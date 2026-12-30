"""No-op GPU toolchain alias for standalone dragonfly builds.

Provides the same TemplateVariableInfo interface as gpu_toolchain_alias in the
monorepo, but without any @@// reference that would fail when dragonfly is
built standalone (e.g. `bazelw run format`).
"""

def _no_gpu_toolchain_impl(_ctx):
    return [
        platform_common.TemplateVariableInfo({
            "GPU_ASAN_OPTIONS": "use_sigaltstack=0,abort_on_error=1,disable_coredump=0",
            "GPU_CACHE_ENV": "__NO_GPU",
            "GPU_LIT_FEATURE": "NONE-GPU",
            "GPU_BRAND_LIT_FEATURE": "NONE-GPU",
        }),
    ]

no_gpu_toolchain = rule(implementation = _no_gpu_toolchain_impl)
