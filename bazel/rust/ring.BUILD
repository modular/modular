load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "ring-cc",
    srcs = glob([
        "crypto/**/*.c",
        "crypto/**/*.h",
        "crypto/**/*.inl",
        "include/ring-core/**/*.h",
        "pregenerated/ring_core_generated/**",
        "pregenerated/**/*.S",
        "third_party/**/*.h",
        "third_party/**/*.S",
    ]),
    includes = [
        "crypto",
        "include",
        "pregenerated",
    ],
    visibility = ["//visibility:public"],
)
