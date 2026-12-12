# MAX docs site

These files are part of the source for
[max.modular.com](https://max.modular.com). The API references and CLI pages are
built from other sources. Write and edit pages per
[`docs/internal/MarkdownStyleGuide.md`](../../../docs/internal/MarkdownStyleGuide.md).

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
