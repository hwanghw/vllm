# html-design — notice

`runtime/htmlplan.js`, `runtime/htmlplan.css` and `runtime/pack.mjs` are copied from the
**html-plan** plugin (claude-community marketplace, v1.0.0, by Thariq Shihipar, MIT license).

Changes made for html-design:

- `htmlplan.js`
  - exposes `HtmlPlan.dom` (define, h, svg, openComment, …) so `htmldesign.js` can add blocks;
  - boots on `DOMContentLoaded` (or at once if the document is complete), so every deferred script registers first;
  - tags flow edges and sequence messages with `data-from` / `data-to` and actors with `data-actor`, for `doc-anim`;
  - `upgradeWithin()` also upgrades `doc-class` (popovers);
  - the comment popover saves automatically: on every pause in typing (300 ms) and again whenever it closes
    (Done, Esc, Ctrl+Enter, clicking elsewhere, opening another comment). Save/Cancel are replaced by Done;
    an emptied box or Remove deletes the comment;
  - the contents list shows each section's number (`§01`, `§02`, …) before its title, styled by `.toc-n` in
    `htmldesign.css` (off with `<body data-numbers="off">`, like the heading numbers);
  - the contents list starts with a **↑ Top of the page** entry that scrolls to the top and clears the `#hash`; it
    targets the page `<header>`, so the scroll-spy lights it while the header is on screen;
  - tables inside `.mx-eq` (matrix equations, see `htmldesign.css`) are not wrapped in a scrolling `.table-wrap`.
- `pack.mjs`
  - loads `htmldesign.js` parsers; knows `doc-class` and `doc-anim`, lints them, embeds class excerpts and checks that
    `@ path:line` really is the class; recurses into `doc-anim`;
  - inlines `htmldesign.css` / `htmldesign.js`;
  - replaces the plan's word budget and ASD-STE100 checks with explainer checks (overview, `p.lead`, ELI5 heading tags,
    glossary, read-path, captions, prose `path:line` citations, plain-English words);
  - drops the "call tree has no diff marks" warning;
  - checks code-walk animations (`doc-anim` with one `doc-code` + `[data-step data-line]` frames): every frame has a
    `data-line` inside the code's line range.

New files: `runtime/htmldesign.js`, `runtime/htmldesign.css`, `scripts/render-check.mjs`, `SKILL.md`,
`references/blocks.md`, `examples/kv-cache-manager.html`.

## Local changes for the DeepInfer codedocs (this copy only)

Copied from `~/.claude/skills/html-design/runtime/` on 2026-12-22, then patched:

- `pack.mjs`, the prose `path:line` citation check: the path prefixes also cover `deepinfer/ examples/ scripts/
  deep_cluster/ doc/` and the extension `.sh`; and a lookbehind `(?<![\w/.-])` stops it from matching the tail of a
  longer path (for example `tests/…` inside `vendor/DeepSelect/tests/…`).
- `htmlplan.js`, the `<code>path:line</code>` → GitHub link regex: prefixes also cover `deepinfer scripts deep_cluster
  doc`, extension `.sh`. `vendor/` is deliberately left out: vendor paths are git submodules, so a blob link at the
  DeepInfer commit would 404.

## Changes for the SGLang series (codedocs/sglang)

This folder is a copy of the html-design skill's `runtime/` taken on 2026-12-25, with two small patches:

- `htmlplan.js`: `codeHref()` sends `vllm/...` paths to `<meta name="code-base-vllm">` (the vLLM pin) and everything else to
  `code-base` (the SGLang pin); `srt/...` is short for `python/sglang/srt/...`. `linkCodeCitations()` knows SGLang's folders.
- `pack.mjs`: the check on `path:line` citations in prose knows the same folders and the same `srt/` short form.
