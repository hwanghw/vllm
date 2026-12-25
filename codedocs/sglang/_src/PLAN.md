# Plan v2: SGLang series at codedocs/sglang/ (replanned after the build and research)

## What changed from v1, and why
- 15 pages instead of about 25. Startup merges into model execution, and quantization into LoRA: each is thin alone.
- "SGLang vs vLLM" becomes a fixed closing section on every topic page, plus one matrix page, instead of a second set of pages. The two designs are easier to compare right after reading how SGLang does it, and nothing is said twice.
- The prefix-cache page is new work, not a summary of blogs: today's cache is one unified radix tree with a Rust core, and the public walk-throughs we found describe the old one.
- Corrected assumptions: the default policy is first come, first served, not longest prefix match. Jump-forward decoding is gone. HiSparse, elastic EP and batch invariance are in vLLM too, so they get the badge "both".
- A real trace comes before the main example is drawn, because its steps are so far worked out by hand.

## The main idea of the series
- Both engines now have most of the same features; the shape differs. SGLang: every GPU rank runs a scheduler, prefill runs first and separately, the prefix cache is a tree, every token has its own cache slot. vLLM: one engine core plans, prefill and decode share a token budget, prefix blocks are found by hash, a block table gives the address.

## Pages
- 00 Hub: one request end to end, reading order, feature list, TODO list (multimodal, diffusion, non-NVIDIA).
- 01 Scheduler and batching: prefill first, chunking, admission by estimate, taking requests back when memory runs out.
- 02 Prefix cache: the unified radix tree against vLLM's block hashes. Links attention-tutorial/11 for the basics.
- 03 Model execution: batches, token slots, CUDA graphs, startup and memory sizing.
- 04 Attention backends: default per GPU, and how the backend sets the cache's page size.
- 05 MoE, expert parallelism and load balancing. 06 Distributed.
- 06a Prefill/decode disaggregation. 07 Speculative decoding. 08 Sampling and constrained decoding. 09 Overlap scheduler.
- 11 HiCache: GPU, host and storage tiers, with opt-in unified memory as a section.
- 12 Router and frontend language: what vLLM's tree does not have.
- 14 LoRA and quantization.
- 16 SGLang vs vLLM: the feature matrix, linking to every comparison section.
- Also: attention-tutorial/11 gains today's SGLang behavior and "SGLang only" / "vLLM only" / "both" badges.

## Every topic page has
- The idea in one screen, vLLM's own example (requests A/B/C, "The cat sat on", same step numbers) traced through SGLang, the code that matters line by line, why it is built this way (PRs), then "SGLang vs vLLM": same, different, why, flags and defaults, when it matters.
- file:line at the pins on both sides. No speed claims without version, date, GPU and source.

## Decisions on open questions
- Keep the pin bd2e0edd77. Teach page 02 from the Python core and note that the Rust core runs by default. Page 04 uses H100, with a section on data-center Blackwell.
- Traces run locally with Qwen3-0.6B and a small chunk size. H100 and multi-GPU behavior is explained from code and marked as not run.

## Units, two at a time (SG1 starts now in a free slot; it touches only the new folder)
- SG1: trace, page scaffolding, 00 and 01. Alone first, because the other pages copy its shape.
- SG2: 02 and the page 11 update. SG3: 03 and 09.
- SG4: 04 and 08. SG5: 07 and 11.
- SG6: 06 and 06a. SG7: 05 and 14.
- SG8: 12 and 16, built from the comparison sections.
- SG9: final review: hover cards, dark and phone pass, links, consistency, links from the vLLM pages.

## Rules carried over
- No commits or staging. Lean mode. Pages can still be merged, split or dropped, with the reason in sglang/_src/PLAN.md. Resume after usage limits. CUDA and CuTe gaps go to the shared gaps list.

## Page template (copy 01-scheduler-and-batching.src.html)
1. Eyebrow, title, one-sentence subtitle, the two pins with dates, previous and next page (plain text if not written).
2. **In one screen**: the idea in one short paragraph, at most 5 points that link to sections, one `doc-flow` whose boxes link to sections.
3. **Before you read**: 2 or 3 links, each saying what it gives.
4. **The run behind this page**: requests A, B, C, D, the settings, the machine (Qwen3-0.6B, RTX 5070 Ti Laptop), and what was not run (H100, several GPUs: read from code).
5. The behavior first, as a stepper and a table from the trace, with vLLM's step next to it. Then the code.
6. Code sections. Each starts with one or two plain sentences, gives input and output with values, then `doc-code` with pins that use the example's numbers. "Why it is built this way" cites PRs; when no PR gives a reason, say so.
7. **SGLang vs vLLM** (`id="sglang-vs-vllm"`), always with these five ids: `vs-example` (same example side by side), `vs-same`, `vs-differs` (SGLang, vLLM, what it means), `vs-flags` (flags and defaults of both), `vs-when` (when it matters). Page 16 links to these ids.
8. Pitfalls, Glossary, Read the code, References (`pitfalls`, `glossary`, `read-path`, `references`).

Tips:
- `doc-flow` and `doc-machine`: 2 columns. Three columns with notes collapse into one long column on desktop.
- `doc-machine` event names are single words (`-cut->`).
- Write `srt/...:line` and `vllm/...:line`; then run `scripts/cites.mjs <page>` and compare every line with its claim.
- Take steps, slots and token ids from `~/.cache/html-design-tools/codedocs-build/sglang/trace/` (`SUMMARY.md`, `run.sh`, `show.py`); `gen01.py` there made the stepper and grids of page 01.
- Set the page to `done` in `pages.cjs`, and turn the "not written yet" mentions in 00 and 01 into links.

## Facts from the trace and code that correct earlier notes
- Rows are handed out from the end: with 4 rows A has 4, B 3, C 2. Row 0 is padding. Slots start at 1.
- A request that ends by length costs no extra step (since PR #42720). One that ends at a stop token does.
- A retracted request goes to the back of the queue; vLLM puts a preempted one at the front. Its output KV is dropped, not cached.
- A request refused for memory is tried once; then the batch is marked full and the queue is not scanned until a request leaves.
- Forward modes are EXTEND, DECODE and MIXED. There is no PREFILL mode.

## Progress
- 2026-12-25: the `.src.html` files are the source of truth for every page. The gen*.py scripts in the trace folder made first drafts; do not rerun them over edited pages.
- SG1 done 2026-12-25: trace, scaffolding, README, 00, 01.
- Both SG1 layout faults fixed by the main session (2026-12-25). `doc-machine` draws a back arrow through other boxes when states loop: use a small hand-made SVG, as in 01 #lists.
- SG3 done 2026-12-25: 03 and 09. Their sources are generated: edit `gen03.py` / `gen09.py` in the build folder's `sglang/trace/` and re-run, then build. Tip: `doc-code lines=` takes one contiguous range; the build does not report a pin on a wrong line.
- SG2 done 2026-12-25: 02 and the update of attention-tutorial page 11 (badges, SGLang today, who-has-what table). From now on edit both `.src.html` files directly; do not rerun `trace/gen02.py` or `trace/edit11.py`, they would undo later edits. Tip: the Rust tree core (default) raises NotImplementedError on `tree_core.root_node`, so trace hooks must not touch it.
- SG4 done 2026-12-25: 04 and 08, and their links from 00-03 and 09. Edit the `.src.html` files directly. Runs: `trace/sg4_*` in the build folder. H100, B200 and vLLM columns are read from the code, not run. Tip: `build.mjs` writes the README table from `pages.cjs`.
- SG5 done 2026-12-25: 07 and 11, and their links from 00, 02 and 09 (the header of 08 still says 07 is not written). Edit the `.src.html` files directly. Runs: `trace/sg5_*` in the build folder. HiCache on WSL2 needs `pin_memory` instead of `cudaHostRegister` (see `sg5_hicache.py`). Unified memory, MTP, DFLASH and several GPUs were not run.
- SG6 done 2026-12-25: 06 and 06a, and their links from 00, 01, 07 and 09. Edit the `.src.html` files directly. Nothing was run on several GPUs. Runs: `trace/sg6_*` in the build folder: a prefill and a decode server one after the other with the `fake` transfer backend, which moves no data. At this pin the fake backend needs `FakeKVManager.deferred_bootstrap = None` on a prefill server (see `sg6_pd.py`). The survey's claim that `@capacity_decision` makes ranks agree is wrong.
- SG8 done 2026-12-25: 12 and 16, and their links from 00, 06, 06a and 11. Edit the `.src.html` files directly. Runs: `trace/sg8_*` in the build folder (frontend language on Qwen3-0.6B). The router was read, not run; `sg8_route.py` follows its code. The router's default path is `src/policies_reorg/`, not `src/policies/`. Do not use the table class `mx`: the runtime uses it for matrices.
- SG7 done 2026-12-25: 05 and 14, and their links from 00, 04, 06, 12 and 16. Edit the `.src.html` files directly. Runs: `trace/sg7_*` in the build folder. No real MoE model, all-to-all backend or several GPUs were run; 05 uses a toy example with SGLang's own routing, sorting and packing code. Not run: LoRA together with quantization.
- SG9 done 2026-12-25: final review of all 16 pages. Hover cards are in (84), and the vLLM pages link here. Edit the `.src.html` files directly; do not rerun older generators. Each page except the README has a phone CSS block just before `</style>`: wide drawings and tables scroll in their own frame.
