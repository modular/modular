---
agent_approval:
  owner_authored: true
  cross_team: false
---

# Open-source GitHub configuration review

Files under `oss/modular/.github/` are exported to the public `modular`
repository and run on untrusted external pull requests.

## Read first

- `docs/internal/ReviewingPlatformEngineeringChanges.md`, for changes from
  outside Platform Engineering.

## Blocking

- A public workflow that exposes write secrets (such as `BUILDBUDDY_TOKEN` or
  write-scoped tokens) to untrusted fork pull requests, or checks out and
  executes untrusted PR code under `pull_request_target` with elevated
  permissions.
- Any reference to internal-only targets, internal `--config` flags missing
  from `oss/modular/.bazelrc`, internal runner labels, internal URLs, or
  partner names.

## Not blocking

- Comments in public workflows that preserve internal change history or ticket
  narration instead of explaining the current behavior.

## Skip

- `oss/modular/.github/CODEOWNERS`, which is generated from
  `.github/CODEOWNERS` by `bazel/lint/sync_codeowners.py`.
