# Mojo docs site

These files are the source for [mojolang.org/docs](https://mojolang.org/docs).
See [README.md](README.md) for how the site builds and for the cheat-sheet PDF
workflow. Write and edit pages per
[`docs/internal/MarkdownStyleGuide.md`](../../../docs/internal/MarkdownStyleGuide.md).

Adding a page here needs a DOCS ticket. Search Linear for one that asks for
the page, and ask the user if there is none. Put the ticket in a commit
message after `END_PUBLIC` (for example, `Related to DOCS-1234.`). The
DOCS-ticket check reads the commit messages, not the branch name, PR
title, or description. Editing an existing page does not need a ticket.

## Link lists use `ListingCards`

To list links to other pages, use the `ListingCards` and `ListingCard`
components, as in [`reference/index.mdx`](reference/index.mdx).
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
  [`docs_root/sidebars.json`](docs_root/sidebars.json).

## Cheat-sheet PDFs

The PDFs in `reference/cheat-sheets/assets/` don't regenerate with the site.
When you change a cheat-sheet MDX file, tell the user that the PDF needs
regenerating. The steps in [README.md](README.md#cheat-sheets) need the
internal `modular-fe` repo.
