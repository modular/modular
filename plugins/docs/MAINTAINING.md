<!-- rumdl-disable-file MD060 -->

# Maintain the hardware plugin docs

This page is for an agent or a person who brings the pages in `plugins/docs/`
up to date with `main`. It's the only file an update run needs to start. An
update run reviews the commits that landed since the last update, edits the
pages that they affect, and opens one draft PR.

## Last synced

`origin/main @ 589a1f2fbaf`

The docs were last fully reviewed against this commit. Each update PR changes
this line to the `origin/main` commit it reviewed up to.

## Code map

Each row is a path whose changes can make a page wrong, and the pages and
sections that depend on it. Step 2 reads the first column, so add or remove a
row here, not in the command. Code that the pages cite only as something to
avoid, such as the legacy runtime, isn't listed: step 4 still checks that it
exists.

| Path                                                        | Pages and sections that depend on it                                                                                                                                                                                                                           |
|-------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `plugins/docs/`                                             | Every page. A code author already edited the docs; confirm the edit instead of redoing it                                                                                                                                                                      |
| `plugins/example/BUILD.bazel`                               | bring-up: Step 2. troubleshooting: Symptoms                                                                                                                                                                                                                    |
| `plugins/example/bazel/`                                    | bring-up: Step 1 (rename table), Step 2. AGENTS: Rules. troubleshooting: Environment variables                                                                                                                                                                 |
| `plugins/example/Mojo/`                                     | bring-up: Step 3                                                                                                                                                                                                                                               |
| `plugins/example/Target/`                                   | bring-up: Bring-up milestones, Step 1, Step 5 (the stubbed optional groups, `<Name>DriverStubTest`, `Validate.h`). driver-plugin: Before M1, Call-path map, Conformance suite                                                                                  |
| `plugins/example/max/`                                      | bring-up: Step 2, Step 4, Step 6, Registration overlays, Hardware tests                                                                                                                                                                                        |
| `plugins/opencl/Mojo/`                                      | bring-up: Step 3 (the alert names it as a backend that emits device code)                                                                                                                                                                                      |
| `plugins/opencl/bazel/opencl.bazelrc`                       | bazel-device-configs: Worked example (the runtime config)                                                                                                                                                                                                      |
| `Mojo/stdlib/std/_plugin/`                                  | bring-up: Step 4. troubleshooting: Symptoms. README: Terms                                                                                                                                                                                                     |
| `Mojo/stdlib/std/math/math.mojo`                            | bring-up: Step 4 (the `unary_math_fn` hook)                                                                                                                                                                                                                    |
| `Mojo/stdlib/std/_gpu/host/info.mojo`                       | bring-up: Step 4 (`TargetInfo`), Registration overlays. troubleshooting: Symptoms                                                                                                                                                                              |
| `Mojo/stdlib/std/sys/info.mojo`                             | bring-up: Step 4 (`CompilationTarget.gpu_info()`)                                                                                                                                                                                                              |
| `Mojo/stdlib/std/builtin/device_passable.mojo`              | bring-up: Device memory                                                                                                                                                                                                                                        |
| `Mojo/stdlib/test/_plugin/`                                 | bring-up: Step 4                                                                                                                                                                                                                                               |
| `Mojo/lib/Support/max_license/PluginUtils.cpp`              | bring-up: Step 3. troubleshooting: Symptoms, Environment variables and flags                                                                                                                                                                                   |
| `Mojo/lib/Support/Configuration.cpp`                        | bring-up: Step 3 (the plugin list, the plugin directory). troubleshooting: Symptoms, Environment variables and flags                                                                                                                                           |
| `Mojo/lib/Target/max_license/Plugin/PluginTraits.cpp`       | bring-up: Step 3 (the duplicate-target warning). troubleshooting: Symptoms                                                                                                                                                                                     |
| `Support/lib/BazelRunfiles.cpp`                             | troubleshooting: Environment variables and flags                                                                                                                                                                                                               |
| `Support/lib/Configuration.cpp`                             | troubleshooting: Environment variables and flags                                                                                                                                                                                                               |
| `bazel/internal/modular.cfg.in`                             | bring-up: Step 3 (the generated plugin path). troubleshooting: Symptoms, Environment variables and flags                                                                                                                                                       |
| `max/mojo/max/_plugin/`                                     | bring-up: Step 3, Step 4, Step 6 (the launch hooks and their defaults), Device memory, Execution config, Registration overlays, Don't model on. overview: What a vendor ships, What's stable. README: Terms. troubleshooting: Symptoms                         |
| `max/mojo/max/_driver/max_license/README.md`                | overview: The MAX driver, Unlocking chip-specific features, What's stable. driver-plugin: the Changing alert                                                                                                                                                   |
| `max/mojo/max/_driver/max_license/hal/`                     | driver-plugin: How the driver loads the `.so`, Call-path map (M4: `DenseArgPacker`). bring-up: Device memory, Execution config. troubleshooting: Environment variables and flags (`MODULAR_DRIVER_REPORT_GROUPS`)                                              |
| `max/mojo/max/_driver/max_license/hal_backend/`             | bring-up: Step 2 (`hal_backend_layer`)                                                                                                                                                                                                                         |
| `max/mojo/max/_driver/max_license/device_context_dispatch/` | driver-plugin: How the driver loads the `.so`, Call-path map (M1: `compute_capability()`; M2: `get_memory_info()`). bring-up: Device memory, Execution config. overview: What's stable. bring-up: Step 5 (Verify)                                              |
| `max/mojo/max/gpu/host/_legacy/device_attribute.mojo`       | driver-plugin: M1 (`DeviceAttribute` IDs)                                                                                                                                                                                                                      |
| `max/mojo/test/gpu/codegen/`                                | bring-up: Step 4                                                                                                                                                                                                                                               |
| `max/mojo/test/asyncrt/test_function.mojo`                  | bring-up: Step 6                                                                                                                                                                                                                                               |
| `max/kernels/src/layout/_plugin/`                           | bring-up: Device memory. overview: What's stable. README: Terms                                                                                                                                                                                                |
| `max/kernels/src/layout/tile_tensor.mojo`                   | bring-up: Device memory                                                                                                                                                                                                                                        |
| `SDK/include/HAL/`                                          | driver-plugin: every section. bring-up: Step 5 (which groups the template stubs). overview: The MAX driver, What's stable. troubleshooting: Symptoms                                                                                                           |
| `Target/BUILD.bazel`                                        | bring-up: Prerequisites. driver-plugin: Conformance suite (the `CPUPluginTest` cross-check)                                                                                                                                                                    |
| `Target/lib/CPU/`                                           | bring-up: Step 5. driver-plugin: M1 (`M_driver_device_attribute`), Loading the vendor library                                                                                                                                                                  |
| `Target/lib/CUDA/Loader/`                                   | driver-plugin: Loading the vendor library                                                                                                                                                                                                                      |
| `Target/lib/HIP/HIPApi.h`                                   | driver-plugin: Loading the vendor library                                                                                                                                                                                                                      |
| `Target/test/PluginTest.cpp`                                | driver-plugin: M2 (memory info), Conformance suite. bring-up: Step 5 (Verify, If it fails). troubleshooting: Symptoms, Environment variables and flags                                                                                                         |
| `Target/test/ArgumentContractTest.cpp`                      | bring-up: Step 5 (Contract details). driver-plugin: Conformance suite                                                                                                                                                                                          |
| `Target/test/Fixture.h`                                     | driver-plugin: Conformance suite. bring-up: Step 5 (Verify, If it fails). troubleshooting: Symptoms, Environment variables and flags                                                                                                                           |
| `Target/test/HALSymbolGroup.h`                              | driver-plugin: Before M1. troubleshooting: Symptoms                                                                                                                                                                                                            |
| `MLRT/test/Driver/HAL/test_e2e_driver.mojo`                 | bring-up: Step 6                                                                                                                                                                                                                                               |

### Also watch

These shared files change often for reasons unrelated to the docs, so the
command for each one keeps only the commits whose diff has a line that matches
the pattern.

| Path                                        | Pattern              | Pages and sections that depend on it                                    |
|---------------------------------------------|----------------------|-------------------------------------------------------------------------|
| `MODULE.bazel`                              | `example`            | bring-up: Step 2 (the `max_mojo` select arms)                           |
| `oss/modular/oss.MODULE.bazel`              | `example`            | bring-up: Step 2 (the `max_mojo` select arms)                           |
| `oss/modular/bazel/common.MODULE.bazel`     | `example`            | bring-up: Step 2 (`register_toolchains`)                                |
| `.bazelrc`                                  | `example`            | bring-up: Step 2 (the import of `example.bazelrc`)                      |
| `oss/modular/.bazelrc`                      | `example`            | bring-up: Step 2 (the import of `example.bazelrc`)                      |
| `BUILD.bazel`                               | `hal_device_context` | bring-up: Step 2 (`hal_enabled_setting`)                                |
| `BUILD.bazel`                               | `compiler-plugin`    | bring-up: Step 3 (`//:install` targets)                                 |
| `oss/modular/bazel/internal/common.bazelrc` | `hal-device-context` | overview: What's stable                                                 |

## Procedure

Run every command from the repository root.

1. Fetch `main`:

   ```bash
   git fetch origin main
   ```

2. List the commits to review. Set `LAST` to the "Last synced" commit and `TO`
   to the commit this update reviews up to, then run `git log` over the code
   map's first column:

   ```bash
   LAST=$(sed -n 's/^`origin\/main @ \([0-9a-f]*\)`$/\1/p' plugins/docs/MAINTAINING.md)
   TO=$(git rev-parse --short=11 origin/main)
   sed -n '/^## Code map/,/^### Also watch/p' plugins/docs/MAINTAINING.md |
     grep -o '^| `[^`]*`' | tr -d '|` ' |
     xargs git log --format='%h %ad %s' --date=short --reverse --no-merges \
       "$LAST..$TO" --
   ```

   For each "Also watch" row, add `-G '<pattern>'` to the same `git log` and
   pass the row's path instead of the map. Add `--name-only` to see which map
   paths each commit touched. Later steps reuse `TO`; set it again in each new
   shell.

3. Triage each listed commit and give it one of the labels below. Most
   commits have no impact. Start from `git show --stat <commit>`, and read the
   diff of a map path only when it touches a symbol, file, or behavior that the
   row's sections describe.

   - No impact: nothing the pages state changed.
   - Wording change: a name, path, symbol, message, or default that a page
     quotes changed. The steps still work.
   - Procedure change: a step's Change, Verify, or If it fails section no
     longer holds, such as a new required symbol, a renamed test target, or new
     Bazel wiring.

   A subject or a file list can hide a change that matters. Before you label a
   commit No impact:

   - Read its commit message, unless the subject alone settles it. The message
     usually states the behavior change.
   - If it's in an "Also watch" list, read its diff. A change made for another
     plugin can still change a shared line that a page describes.
   - If it changes a behavior, search every page for the old behavior, not
     only the sections the code map names.
   - If a page describes the code it touches as a group, such as "the
     overrides" or "the optional groups", check each member at `TO`, and make
     the page name them.
   - If it changes a contract that the template implements, such as the
     symbol manifest, the conformance suite, or a hooks trait, check that the
     template and its tests still match what the steps tell a reader to copy.
   - If it removes a default from a hooks trait, or turns one into a
     `comptime assert`, check whether the template overrides that member. If
     it doesn't, a step that tells the reader to keep the defaults is now
     wrong, and the template's code for that step may no longer compile.
     Search every page for "default", and check the step as step 6 says.
   - If it adds a requirement to the conformance suite, such as an
     environment variable or a test input, check what the template's
     conformance target sets, and whether step 5 and the conformance suite
     section tell the reader to set it.

   When many commits refactor one directory, check the pages' claims about it
   at `TO` instead of reading each diff.

4. Check the cited paths. This prints each backticked path that doesn't
   exist at `TO`. It tries each path from the repository root, then from the
   template and from the MAX driver's directories, where the pages' relative
   paths start, with `<name>` and `<Name>` replaced by the template's names.
   What's left is a missing path, or a path that the pages say doesn't exist
   yet; judge each one instead of filtering it out. Set `TO` first: if it's
   empty, `git cat-file` checks the index instead of the commit.

   ```bash
   TO=<the commit from step 2>
   grep -on '`[A-Za-z.][A-Za-z0-9_.<>/-]*/[A-Za-z0-9_.<>/-]*`' \
     plugins/docs/*.md |
     while IFS=: read -r page line span; do
       p=${span#?}; p=${p%?}; p=${p%/}
       p=${p//<name>/example}; p=${p//<Name>/Template}
       for root in '' plugins/example/ max/mojo/ max/mojo/max/_driver/ \
         max/mojo/max/_driver/max_license/; do
         git cat-file -e "$TO:$root$p" 2>/dev/null && continue 2
       done
       echo "$page:$line: $p"
     done
   ```

   For each map row that a listed commit touched, run
   `git grep -n <symbol> "$TO" -- <path>` for each symbol the row's sections
   cite from that path.

5. Edit the pages for each wording change, procedure change, missing path, and
   missing symbol. Edit only the section the code map names, follow
   `docs/internal/MarkdownStyleGuide.md`, and lint each page you change. Add
   only what changes what the reader does or checks, as `AGENTS.md` describes:
   a code change that alters only the internals gets no new text. If
   `rumdl` isn't on your `PATH`, run the formatter through Bazel. It selects
   changed Markdown files by default, rather than accepting a per-page path:

   ```bash
   ./bazelw run //oss/modular/bazel/lint:rumdl.fix
   ```

6. For any procedure change, run the template's tests, from
   `plugins/example/AGENTS.md`, and record the result for the PR:

   ```bash
   ./bazelw test --config=example //plugins/example/... --test_output=all --curses=no --noshow_progress
   ```

   `mock_device_visible` prints `Total available devices: 1`.

   These tests don't launch a kernel, so they don't cover step 6 of the
   workflow. When a change touches the launch path, such as a launch hook in
   `MaxPluginHooks` or `Queue._pack_and_launch()`, also compile a launch for the
   template's target. Add a temporary test beside
   `plugins/example/max/test/mock_device_visible.mojo` that calls
   `DeviceContext.enqueue_function()`, run it with the command above, and delete
   it. Record in the PR whether it compiles and, if not, the first error.

7. Change "Last synced" on this page to the commit from step 2.
8. Commit, then open a draft PR against `main`, with the rules below.

### Escalate instead of inventing

Stop and ask the operator when a commit adds something the pages can't explain
from the code alone:

- A new hook, capability, or procedure with no known steps: add a
  `> [!IMPORTANT]` alert that starts with "Not yet documented:", in the format
  that `bring-up.md` uses, and ask the operator for the steps.
- A change that makes a stability label in `overview.md` wrong, such as an
  Interim workaround that the planned design removed.
- A step whose check you can't run, or that fails after your edit.

### Commit and PR rules

Commit with the `commit` skill and open a draft PR, as the repository's
`AGENTS.md` describes. Keep the PR to `plugins/docs/`: code fixes go in their
own PR. In prose, say "the MAX driver".

## Done check

The update is done when all of these hold:

- Every path that step 4 reports missing is fixed, or confirmed as a relative
  path or placeholder.
- Every commit that step 2 listed is triaged. The PR body summarizes the
  changes that affect the docs and the pages and sections updated.
- "Last synced" names the commit that step 2 recorded.
- For a procedure change, the PR body records the template test result.
