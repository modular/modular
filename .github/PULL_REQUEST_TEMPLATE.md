<!--
Thanks for your pull request! For anything beyond a trivial fix (typo,
one-line bug fix, doc tweak), please get a maintainer's go-ahead on an issue
first. See the [contributor guide](https://github.com/modular/modular/blob/main/CONTRIBUTING.md).

Title: `[Component] Imperative summary`, for example
`[stdlib] Fix off-by-one in List.pop()`. It becomes the commit title.

"Commit message" below becomes the commit body when this PR is merged, and
reviewers keep only that section. Write it the way you'd write a commit
message:
- Start with why the change is needed, then say what it does. Mention
  anything a reader of `git log` would need: behavior or API changes, and
  anything non-obvious.
- Use plain paragraphs. Leave out headings, file-by-file lists, and
  restating the title.
- Put testing details, benchmarks, and other notes for reviewers under
  "For reviewers" instead.
- Replace `#` with the issue number, or delete the line for a trivial fix.
- If AI tools helped, add an `Assisted-by: AI` line under the `Fixes` line
  (see the [AI Tool Use Policy](https://github.com/modular/modular/blob/main/AI_TOOL_POLICY.md)).
-->

## Commit message

Fixes #

## For reviewers

<!--
Everything from here down is dropped from the commit message.

Extra details that may be relevant to the reviewer, but not included in the
commit message. Such as explanations for testing methodologies, links to
relevant conversations in the forum or other tickets, etc.
-->

## Checklist

- [ ] A maintainer agreed to this change on the linked issue, or it's a
      trivial fix
- [ ] The PR is small and focused (see
      [pull request sizes](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/issue-pr-etiquette.md#keep-pull-requests-small))
- [ ] I ran `./bazelw run format`
- [ ] I added or updated tests to cover my changes
- [ ] If AI tools helped, the commit message has an `Assisted-by: AI` line
