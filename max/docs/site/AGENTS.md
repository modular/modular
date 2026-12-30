# MAX docs site

These files are part of the source for
[max.modular.com](https://max.modular.com). The API references and CLI pages are
built from other sources. Write and edit pages per
[`docs/internal/MarkdownStyleGuide.md`](../../../docs/internal/MarkdownStyleGuide.md).

Adding a page here needs a DOCS ticket. Search Linear for one that asks for
the page, and ask the user if there is none. Put the ticket in a commit
message after `END_PUBLIC` (for example, `Related to DOCS-1234.`). The
DOCS-ticket check reads the commit messages, not the branch name, PR
title, or description. Editing an existing page does not need a ticket.

## Link lists use `ListingCards`

To list links to other pages, use the `ListingCards` and `ListingCard`
components, as in [`gpu/intro-tutorial.mdx`](docs/gpu/intro-tutorial.mdx).
The site also serves every page as a `.md` file for LLMs, and
`ListingCards` becomes a Markdown list of links, so agents can find
every page.

Each card is written by hand. Nothing updates it when its page changes, so
when you change a page, update its card too:

- When you add, remove, rename, or move a page, add, remove, or fix its card
  on the parent index page.
- When you change a page's `title` or `sidebar_label`, update the card's
  `title` to match.
- A card's `description` is a short summary of what the page covers, not
  always a copy of the page's `description` frontmatter.
- Keep the cards in the same order as the pages in
  [`docs/sidebars.json`](docs/sidebars.json).
