---
agent_approval:
  owner_authored: true
  cross_team: false
---

# Open-source Bazel build review

Everything under `oss/modular/bazel/` is exported to the public `modular`
repository and shared across internal and open-source builds.

## Read first

- `docs/internal/ReviewingPlatformEngineeringChanges.md`, for changes from
  outside Platform Engineering.
- `oss/modular/bazel/docs/dynamic-linking.md`, for changes to shared-library
  linking, visibility, or DSO boundaries.
- `docs/internal/bazel/topics/HermeticBuilds.md`, for changes to custom rules,
  repository rules, or toolchains.

## Blocking

- Any reference to internal-only targets, internal URLs or buckets, internal
  runner labels, or partner names: changes here are exported publicly and must
  build standalone in the open-source repository.
- A change to a test or tool runner under `oss/modular/bazel/internal/` (such
  as `run_rust_test.sh` or `run_tests_per_process.sh`) that masks a non-zero
  exit code, breaks signal handling, or reads undeclared host paths outside
  remote execution.
- A patch under `oss/modular/bazel/public-patches/` that introduces ODR or
  symbol-visibility hazards across shared libraries (such as global
  `-fvisibility=default` or duplicating static state across DSOs), or inserts
  target-specific hooks into generic upstream compiler code.
- A `.bzl` rule change that duplicates action execution or leaks
  environment-variable path-mapping errors into remote actions.

## Not blocking

- A new patch under `oss/modular/bazel/public-patches/` (especially LLVM
  patches) without a linked upstream PR or tracking issue in the `.MODULE.bazel`
  file explaining how and when the patch will be removed.
- A new patch assigned to `@modularml/sdlc` in CODEOWNERS when another team
  owns the component the patch serves.
- Updating a vendored dependency without checking whether existing patches
  under `oss/modular/bazel/public-patches/` have landed upstream and can be
  dropped.

## Never a finding

- Rules already covered by `docs/internal/ReviewingBazelChanges.md` or enforced
  by `//:lint` (including missing CODEOWNERS entries for `.patch` files, which
  `lint_owners` checks).
