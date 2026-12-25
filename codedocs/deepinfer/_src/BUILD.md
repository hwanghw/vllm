# Rebuild the DeepInfer pages

```bash
node /home/wangh/src/myvllm/codedocs/deepinfer/_src/scripts/build.mjs
```

Options: `--no-render` skips the headless-Chrome checks; `--only=<src>` packs one page (for example
`--only=gs-01-build-and-run`). Set `DEEPINFER_REPO=/path/to/DeepInfer` if the checkout is not at
`/home/wangh/src/myDeepInfer` (it must be at commit `cdd32f0` for the line pins to match).

What it does, in order (see the header of `scripts/build.mjs`):

1. copies `shared/dt-widgets.css.html` into each written page source;
2. writes the README track tables from `pages.cjs`;
3. `node terms/apply.cjs` — hover cards, edits sources in place, idempotent;
4. `node runtime/pack.mjs _src/<src>.src.html --root <DeepInfer checkout> -o <page>` for each written page;
5. `node scripts/check-facts.mjs` — cited paths and line numbers exist, `DEEPINFER_*` names exist, no links to planned pages;
6. `node scripts/linkcheck.mjs` and `scripts/render-check.mjs` (puppeteer from `~/.cache/html-design-tools`;
   screenshots go to `/tmp/deepinfer-render-<uid>/`).

Needs Node 18+. Nothing is fetched from the network.
