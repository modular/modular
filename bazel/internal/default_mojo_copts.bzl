"""Defines copts that all Mojo toolchains should use"""

DEFAULT_MOJO_COPTS = select({
    "//:linux_x86_64": [
        "-target-triple=x86_64-unknown-linux-gnu",
        "--target-cpu=x86-64-v3",
    ],
    "//:linux_aarch64": [
        "-target-triple=aarch64-unknown-linux-gnu",
        "--target-cpu=neoverse-n1",
    ],
    "@platforms//os:macos": [
        "--target-cpu=apple-m1",
    ],
}) + select({
    "//:asan": ["--sanitize=address"],
    "//:tsan": ["--sanitize=thread"],
    "//conditions:default": [],
})

# Also applies to `build` actions
DEFAULT_MOJO_PRECOMPILE_COPTS = select({
    "//:modular_config_ci_build": ["-Werror"],
    "//conditions:default": [],
})
