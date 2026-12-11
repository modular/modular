# Smoke test review

## Read first

- `.agents/skills/model-bringup/SKILL.md` and its
  `references/idiomatic-bringup.md`. Flag every violation of their rules,
  citing the rule.

## Blocking

- A PR that adds a model and also changes the smoke test itself: a new
  timeout, dataset or eval task, a loosened tolerance, or fewer questions
  than the `--num-questions` default. The test change goes in its own PR.
- A smoke test entry that a CI job runs, where an HF repo it pulls
  (including a `draft_model.model_path`) has no row in
  `CloudInfra/services/huggingface-cache-populator/hf-repo-lock.tsv`, or in
  `private-hf-repo-lock.tsv` for a gated repo, on the base branch or in
  the PR.
- A HW tag in `smoke_test_github_matrix.py` (such as a `_MACH_*` tag), or a
  list in `smoke_tests/internal`, that keeps Mach from serving an entry it
  should run. A red Mach job is the signal to implement the model on Mach
  or drop it from the matrix. The `mach-ci` filter in
  `serveSmokeTestBase.yaml` is the one allowed skip: it lists what it skips
  in the run summary.
