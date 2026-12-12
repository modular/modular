"""Shared constraints for the rust_kv tests."""

# modular_rust_test already excludes asan and ubsan.
TEST_COMPATIBLE_WITH = ["@platforms//os:linux"]

# GPU (dlopen'd CUDA/ROCm) targets. They load the vendor runtime at run time
# and carry no architecture-specific code, so any Linux CPU builds them.
GPU_PLATFORM = [
    "@platforms//os:linux",
]
