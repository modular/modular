# Example plugin: agent guide

This directory is a vendor-agnostic template for bringing up new hardware as
Modular plugins on the MAX driver. The bring-up docs are in `plugins/docs/`: to
bring up a device, start at [`plugins/docs/AGENTS.md`](../docs/AGENTS.md),
which covers the rules for a bring-up, then
[bring-up.md](../docs/bring-up.md). [README.md](README.md) has
this directory's layout.

This file covers only what applies when you edit the template, or a copy of it
in this repository.

`CLAUDE.md` is a symlink to this file. Edit this file, not the symlink.

## Before you push a change

- Run the template's tests with its one config, and record the result in the PR.
  CI doesn't run them:

  ```bash
  ./bazelw test --config=example //plugins/example/... --test_output=all --curses=no --noshow_progress
  ```

  `mock_device_visible` prints `Total available devices: 1`.

- A change to a template file that the bring-up docs cite, such as a file name,
  a test target, or a name in the workflow's rename table, needs the matching
  change in `plugins/docs/` in the same PR.

## Repo rules

- Ownership: `.github/CODEOWNERS` assigns `/plugins/example` to its owners. A
  copy of the template adds its own line there; `bazel/lint/lint_owners.py`
  fails on any file no CODEOWNERS line covers.
- No partner names or vendor code names anywhere in the monorepo.
- ASCII only, in code, comments and docs.
- New `.cpp`, `.h` and `.mojo` files need the MAX License notice.
  `./bazelw run //:format` inserts it.
- Commit tag: `[Plugins]`. `plugins/` is published, except its `internal/`
  directories, so a commit needs `BEGIN_PUBLIC`/`END_PUBLIC`; see
  `.agents/skills/commit/SKILL.md`.

## Improving the docs

Follow "Improve these docs" in [`plugins/docs/AGENTS.md`](../docs/AGENTS.md).
Edit the pages in `plugins/docs/`, not this file.

When a check fails, look up the symptom in
[troubleshooting.md](../docs/troubleshooting.md).
