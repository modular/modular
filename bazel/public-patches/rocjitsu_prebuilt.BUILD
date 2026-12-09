# Defines the imported rocjitsu gfx1250 emulator (bin/rocjitsu, its
# LD_PRELOAD interposer, the race/logging/throughput plugins, two 32 GiB
# device configs, and the ROCm 10.1 runtime libraries a gfx1250 Mojo binary
# loads under it). Produced by utils/build-rocjitsu.sh and published as the
# @rocjitsu_prebuilt bazel artifact; consumed by the `rocjitsu_test` macro's
# test wrapper, which launches a gfx1250 binary under the emulator.

package(default_visibility = ["//visibility:public"])

# The emulator binary. Named separately from the tree below because the test
# needs one path to `$(rlocationpath ...)` at, and derives everything else --
# the interposer, the plugins, the configs, the ROCm libraries -- from the
# artifact root that it sits in.
filegroup(
    name = "rocjitsu",
    srcs = ["bin/rocjitsu"],
    target_compatible_with = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

# The whole artifact. It has to arrive as one tree: `rocjitsu` dlopens the
# plugins and LD_PRELOADs `lib/librocjitsu.so` from beside itself, and the ROCm
# libraries reach each other through `$ORIGIN`-relative rpaths, so a runfiles
# tree missing any of them does not run.
filegroup(
    name = "all",
    srcs = glob(["**"]),
    target_compatible_with = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

# The two configs are not filegroups of their own: `all` carries them, and a
# consumer that wants one picks it out of the artifact root (`configs/`) -- the
# race one by default, the plugin-free one for `--no-race`.
