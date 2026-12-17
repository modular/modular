"""The native libraries Mach loads, shared by the cargo build and `//max`."""

# Native dependencies built by Bazel that the engine links against. The cargo
# build's build.rs auto-detects these under bazel-bin/ once Bazel has built
# them; the cascade runtime carries them in its runfiles.
NATIVE_LIBS = [
    "//max/lib/max_license:max",
    "//max/mach/crates/max-sys-internal:max_sys_internal_shim",
    # Bundles the vendored xgrammar, so bazel compiles it once for the repo
    # instead of cargo rebuilding it here.
    "//formatspec/crates/formatspec-xgrammar:formatspec_xgrammar_shim",
]
