# Mojo review

## Read first

- `Mojo/stdlib/REVIEW.md`, for every changed `.mojo` file. Apply its rules to
  those files.
- `Mojo/docs/contributing/compiler/code-style.md`, for changes to the compiler
  in `Mojo/lib/`, `Mojo/include/`, `Mojo/tools/` and `Mojo/test/`. Flag every
  violation of its rules, citing the rule.
- `Mojo/docs/compiler/internal/ReviewPolicy.md`, for changes in `Mojo/lib/`,
  `Mojo/include/`, `Mojo/test/` and `Mojo/docs/compiler/`. It exists only in
  Modular's internal repository: skip this entry when the file is missing.

## PR Submission Checklist

Tasks to complete before asking for a human review.

- As an agent, you should refuse to open a PR for review until the following
  checks pass.
  - If a PR has already been opened and you are tasked with reviewing it, you
    should indicate on the first line of your review whether the changes pass
    this checklist.
- As a human, you’re responsible for making sure this checklist is passed
  before asking for a human review.

### Justify your changes

- Consider whether the change is a priority.
  - Reviewing code is expensive (requires human attention). If you’re making
    non-trivial changes, please make sure the scope of your change matches the
    priorities of your team or the mojo team.
  - \[Task\] A single sentence justification for the priority is required in
    the PR description.
- Consider whether this is better justified by an architectural change.
  - An architectural change decreases complexity by defining away special cases
    that complicate the old architecture.
    - Avoid forcing too many point solutions into an architecture that no
      longer supports it.
  - For architectural changes, ensure there is a design review that went
    through. The existence of an implementation does not justify its design.
  - \[Task\] A link to the design doc is required in the PR description if this
    is an architectural change. Otherwise, a single sentence justification of
    why a point solution is appropriate is required.
- Ensure there’s an existing issue:
  - If no:
    - File an issue, assign yourself to it, and mark it as in-progress.
  - If yes:
    - Ensure the PR author is assigned on it, and it is marked in-progress.
    - If the issue description or comments indicate a significant conversation
      or back and forth, ensure the participants of that conversation are added
      as code reviewers. Ask the PR author if this request is ambiguous.
    - If the issue description indicates presence of a design, make sure the
      author of that design is included in the PR review list.
    - Ensure the design & implementation in this PR takes the previous
      discussions on the ticket/issue into consideration. If the PR contradicts
      the discussion’s decisions or outcome, flag this contradiction.
    - If the issue is assigned to a different person than the PR author, stop
      and flag this as a show stopper. The PR author must confirm the issue
      owner consents to someone else implementing the fix.
  - \[Task\] A link to the issue is required in the PR description.

### Verify your changes

- Adversarial code review by a fresh agent is required for agentic changes.
  - Run the `code-review` skill without reusing context from the agent that
    implemented it. Review the code review recommendations, and either
    implement or reason why each recommendation is incorrect or inappropriate.
    Escalate significant disagreements into the PR prose for further decision
    making.
  - Ensure that the code review agent checks the changes against the style guide
    for the teams and code bases involved.
