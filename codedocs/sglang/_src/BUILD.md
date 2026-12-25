# Rebuild the SGLang pages

```bash
cd /home/wangh/src/myvllm/codedocs/sglang/_src
node scripts/build.mjs                          # every written page, then the link check
node scripts/build.mjs 01-scheduler-and-batching   # one page
node scripts/cites.mjs 01-scheduler-and-batching   # show the code line behind every citation
cd ~/.cache/html-design-tools && PUPPETEER_HOME=$PWD node ~/.claude/skills/html-design/scripts/render-check.mjs <page> <outdir>
```

- `pages.cjs` lists the pages. Set a page to `done` when its source exists; until then the README shows it as plain text.
- Two checkouts are read, never changed: SGLang at `bd2e0edd77` (`/home/wangh/src/mysglang`, or `SGLANG_REPO`) and vLLM at
  `2cff16864d` (`VLLM_PIN`, default under `~/.cache/html-design-tools/codedocs-build/vllm-pins/`).
- In a page, write `srt/managers/scheduler.py:5280` for SGLang (short for `python/sglang/srt/...`) and
  `vllm/v1/core/sched/scheduler.py:805` for vLLM. The runtime links each one to the right repository and pin.
  In `doc-code src=` and other blocks use the full path, `python/sglang/srt/...`.
- `runtime/` is a patched copy of the html-design skill's runtime. `runtime/NOTICE.md` lists the patches.
- The page template and the state of each page are in `PLAN.md`.

Needs Node 18+ and, for the link and render checks, puppeteer from `~/.cache/html-design-tools`. Nothing is fetched.
