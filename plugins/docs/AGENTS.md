# Hardware plugin docs: agent entry point

Hardware bring-up starts at [`bring-up.md`](bring-up.md). It begins by copying
the example plugin, `plugins/example/`, then replaces its stubs one step at a
time. Pass each step's Verify checks before you start the next. For the
concepts, read [`overview.md`](overview.md). When a check fails, look up the
symptom in [`troubleshooting.md`](troubleshooting.md).

## Rules agents most often break

- Don't model new hardware support on legacy code or on the other device
  directories under `plugins/`. The repository still holds per-vendor
  `DeviceContext` backends and kernels that branch on `is_nvidia_gpu()` or
  `is_amd_gpu()`. A new device starts from the example plugin and goes through
  targets, hooks, and plugins. The workflow's "Don't model on" section names
  the files to avoid.
- Keep the driver's API name equal to `GPUInfo.api`. A mismatched API name
  reports zero devices with no error.
- Build and test with the plugin's one config, `--config=<name>`, alone. Don't
  add `--config=hal-device-context`: the plugin's platform already turns it
  on. Don't combine it with a `remote-*` config or another plugin's config:
  the last `--platforms` wins silently, so the plugin is off or the run is
  local. CI doesn't run these tests, so run them locally and record the
  result in the PR.
- A loader that can't open a plugin skips it without an error, so a green run
  isn't proof. Check the evidence each Verify section names, such as the printed
  device count.
- Verify with `./bazelw test`, not a standalone `mojo` run. The prebuilt `std`
  and `max` packages shadow source edits, so a standalone run can pass against
  code you didn't change.
- Stop at a "Not yet documented" alert. It marks a procedure we don't know yet.
  Ask your operator instead of inventing one.

## Improve these docs

When you learn something these pages get wrong or leave out, fix it, within
these limits:

- Fix a step in `bring-up.md` only after its check passes with the fix applied.
- In `bring-up.md`, write only what the reader needs to act or to recover:
  what to change, how to check it, and what to do when the check fails.
  Leave out how the code works inside and why it was designed that way. Do
  keep a short explanation of a concept the step depends on, such as a Bazel
  platform, or of a constraint that the reader could otherwise break. Put a
  symptom's detail in `troubleshooting.md` and link to it from the step.
- Cite code by path and symbol, never by line number: write
  `normalize_target_arch` in `max/mojo/max/_plugin/cuda/targets.mojo`, not
  `targets.mojo:73`. A line number goes stale with any edit above it, and the
  update procedure in `MAINTAINING.md` checks paths and symbols, not lines.
  Apply the same rule to the docs in a vendor's plugin directory.
- Keep findings about one vendor's device in that vendor's own directory.
  These pages get only the general lesson, with no partner names, because
  they're public.
- Don't link a file with an all-caps name, such as `AGENTS.md` or
  `MAINTAINING.md`, from the README's lists of pages. Those files are for
  agents and maintainers, not readers.
- To bring these pages up to date with `main`, follow
  [`MAINTAINING.md`](MAINTAINING.md).
