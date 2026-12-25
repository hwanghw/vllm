# DeepInfer codedocs: plan and progress

Output: `/home/wangh/src/myvllm/codedocs/deepinfer/` (moved here from `myDeepInfer/codedocs/` on 2026-12-22 at the
user's request). Code cited: the DeepInfer checkout at `/home/wangh/src/myDeepInfer`, commit `cdd32f0` (override the
path with `DEEPINFER_REPO`). Rebuild: see `BUILD.md`.

## Progress

- [x] `_src/` set up: runtime copy (patched, see `runtime/NOTICE.md`), `terms/apply.cjs` (adapted), fresh `terms/dict.cjs`,
      `pages.cjs` (single page list + README descriptions), `shared/dt-widgets.css.html`, `scripts/{build,check-facts,linkcheck,render-check}.mjs`
- [x] Hugging Face config fetched into `data/` (1017 config + tokenizer_config; 1214 config, see below)
- [x] `README.html` (track tables generated from `pages.cjs`; all 37 pages done; reading orders `#paths`, callout `#must-read`, full order `#order`; up-link to `../README.html`)
- [x] `arch-overview-tutorial/arch-overview-tutorial.html` (toy scheduler)
- [x] `getting-started/01-build-and-run.html` (preflight checker)
- [x] `getting-started/02-offline-api.html` (launch planner, toy sampler)
- [x] `getting-started/03-benchmark-eval-tests.html` (batch 6, 2026-12-24: run planner, Pareto calculator, answer extractor, Pass@k toy, test picker; see "Batch 6" below)
- [x] `deepseek-from-zero/01` … `05` (batch 2a: layer-map builder, Engram hash/gate toys, mHC + Sinkhorn toys, attention toy + RoPE/YaRN plot, compress/index/attend toy + sparsity calculator)
- [x] `deepseek-from-zero/06` … `09` (batch 2b: sharing/YoCo truncation toy, MoE router toy, draft-and-verify toy, whole-model calculator)
  - [x] page 09 data: `data/whole_model_numbers.py` + `data/checkpoint-1017-tensors.json` (all checks pass; see `data/SOURCE.md`)
  - [x] 06 cross-layer sharing and YoCo (built; pages 01 and 05 now link to it; dict.cjs DS6 terms added)
  - [x] 07 MoE (built; page 06 next-link and page 01 reading table updated; DS7 terms added)
  - [x] 08 head and DSpark drafter (built; page 07 next-link and page 01 reading table updated; DS8 terms added)
  - [x] 09 whole model in numbers (built; calculator = JS port of `data/whole_model_numbers.py`, verified equal on the real config; page 08 next-link and page 01 reading table updated; DS9 terms added)
- [x] `deepinfer-architecture/00` … `08` (07 production system, 08 vs vLLM)
  - [x] 00 hub (batch 3a; request-trip simulator `#hub-toy`; 05–08 shown as "coming soon" text)
  - [x] 01 processes and parallelism (batch 3a; rank-layout toy `#rank-layout-toy`, launch anim `#launch-anim`)
  - [x] 02 engine and scheduler (batch 3a; two-DP-rank scheduler toy `#scheduler-toy`, vote anim `#dp-vote-anim`)
  - [x] 03 KV and state cache (batch 3a; freelist/buddy allocator toy `#block-allocator-toy`, KV calculator `#kv-calculator`)
  - [x] 04 worker and model runner (batch 3a; graph-bucket toy `#graph-bucket-toy`, ZOS timeline `#zos-timeline-anim`)
  - [x] batch 3a extras: dict.cjs DI0–DI4 + 14 terms (some "More" links repointed to 01–04); ds-09 page-nav → hub;
        arch-overview links to the hub (#trip) and to 04#zos-timeline; README tables regenerated
  - [x] 05–08 (batch 3b, done 2026-12-23; full build clean: check-facts 0 problems, linkcheck 0 broken incl. vLLM anchors; order 05 → 06 → 07 → 08, then cross-links and a final check)
    - [x] 05 start-up (`di-05-startup.src.html`; toy `#startup-planner`; built clean except the link to 06 until 06 is done)
    - [x] 06 vision encoder (`di-06-vision-encoder.src.html`; toy `#image-layout-toy`, port of compute_image_layout; request "2" = 484 tokens, carrots.jpeg = 444)
    - [x] 07 production system (`di-07-production-system.src.html`; toys `#hit-policy-toy` (model of Q&A, not code) and `#eplb-slots-toy` (port))
    - [x] 08 DeepInfer vs vLLM (`di-08-deepinfer-vs-vllm.src.html`; 2026-12-24 update: `#only-deepinfer`, `#sm100`, `#gpu-picker`, see "di-08 update" below; 53 comparison rows in 14 `table.cmp` tables, each with links to both sides; 12-step side-by-side walk-through `#vs-walk`; `#which-to-use`)
    - [x] cross-links: README "Where to start" → 08; hub deep-dives table rows 05–08 and vs-vllm lead → 08; arch-overview → 05, 07, 08; di-04 next → 05; dict.cjs DI5–DI8 + 15 terms
    - batch 3b unverified/inferred (marked on the pages): no GPU run (dummy batch, graph sizes, block counts computed);
      vLLM line numbers from myvllm 6a8fa26 while the user edits it (check-facts re-verifies ranges each build);
      Q&A numbers (80% balance, moe_lb, 100 PiB, 14.4 TB/GPU) are DeepSeek's reports; "why" cells marked "Our reading"
      are inferences; 1.8 imbalance rationale, bias_vl purpose, lazy-JIT first-compile timing are inferences.
    - [x] linkcheck.mjs now loads vLLM pages and checks anchors into them; check-facts.mjs checks `myvllm/<path>:L-M` citations
- [x] `deepinfer-features/01` … `09` (batch 4a = 01–05, batch 4b = 06–09)
  - [x] 01 DSpark confidence verification (`ft-01-…`; toy `#cv-toy`/`#cv-w` = port of `MTPVarlen::schedule()` + 2,000-step varlen vs fixed-5 run; anim `#cv-zos-anim`; worked example `#example-choose-q` checked with the port: Q = 16, seqlens 6/4/6)
  - [x] 02 SWA bounded replay (`ft-02-…`; toy `#replay-toy`/`#rp-w` = port of `yoco_swa_visibility()` + clip/slot rules per chunk; anim `#rp-chunk-anim`; examples `#example-chunks` (10,000 tokens: 140 rows, or 144 with 2,048 chunks). Inferred and marked: placeholder-row purpose, mask-mode ring writes before the rectangle; encoder replay hook `swa_valid_start` set by nothing in the repo)
  - [x] 03 async scheduling (`ft-03-…`; toy `#zos-toy`/`#zs-w` = dependency model of `execute_model_step()` on CPU/GPU lanes, toy ms; anim `#zs-prefill-anim`; example `#example-inflight` continues di-04's 47 → 50 (counter updates marked as our reading); ZOS default comes from `EngineArgs` (arg_utils.py:50-55), not environ.py)
  - [x] 04 MoE EP + EPLB (`ft-04-…`; toy `#eplb-toy`/`#ep-w` = ports of resolve_num_extra_experts, eplb_replicate_ref, eplb_batch_greedy_ref (+policy ordering) and the gate's replica hash; worked example `#example-replace` (8 experts, 2 GPUs: moe_lb 1.6 → 1.0, checked in node); anim `#ep-cycle-anim`. Marked as reading: per-step score favours bursty experts; FORCE_LOAD_BALANCE purpose)
  - [x] 05 balanced CP (`ft-05-…`; toy `#cp-toy`/`#cp-w` = port of `prepare_cp_mirror_ref()` (cross-checked against the Python ref on 4 inputs) + causal/window work per rank vs contiguous; example `#example-split` (request "1", --ep 4 --cp 2: 24 rows/rank, work 411 vs 450, contiguous 231 vs 630); anim `#cp-layer-anim`. Marked as reading: why CP worsens EP balance)
  - [x] batch 4a cross-links: di-08 row ids (`#verify-count`, `#window-state`, `#cp-row`, `#expert-kernels`, `#eplb-row`; `#async` existed) now link to the feature pages; coming-soon mentions converted in di-01, di-05, di-08 (5 rows), ds-02 (+ a prose link under the embed code), ds-06, ds-08, arch-overview; dict.cjs: FT1–FT5 consts, 6 new terms, More of bounded replay/CP/EPLB/ZOS repointed to ft pages
  - batch 4a open points (not verifiable from the repo, marked on the pages as inference): placeholder-row purpose (ft-02); mask-mode ring writes before the rectangle (ft-02); in-flight counter values in `#example-inflight` (ft-03, accepted counts invented); per-step EPLB score favouring bursty experts and FORCE_LOAD_BALANCE purpose (ft-04); why CP worsens EP balance (ft-05); toy timings in ft-03 are not measurements. Nothing was run on GPUs.
  - [x] 06 batch invariance (`ft-06-…`; toy `#bi-toy`/`#bi-w` = port of the split_k heuristic in `vendor/DeepGEMM/csrc/experimental/v41f_qkv_lora.hpp:104-111` + fp32 split-K sum of a seeded 5,120-long dot product; anim `#varlen-anim`; examples `#example-split` (148 SMs assumed: m ≤ 256 → 5 splits, 257–384 → 3), `#example-keys` (request "1": seed 1, subsequence 123, first Philox word 0x43f7dca1; JS Philox checked against 3 Random123 KAT vectors). di-08 row id `#determinism-row` (on the td) links here; ft-05 next link added; dict.cjs FT6–FT9 consts + split-K, split-KV, Philox, sample position; "batch invariance" More → ft-06. Marked as reading: why kernels split at small m, FlashMLA flag is a guard at 640 keys, DeepEP single reduction because placement follows traffic, the varlen stream argument)
  - [x] 07 sampler (`ft-07-sampler`; toy `#sp-toy`/`#sp-w` = port of fused_sample_ref shaping + float_to_fixed + randint over a JS Philox4x32-10 + CDF walk, 8 made-up candidates, list order stands in for DeepSelect's unsorted top-k order; anim `#draw-anim`; di-08 `#sampler-row` links here; dict: force top-k, radix select; top-k/top-p and logprobs More → ft-07. Its masks table says "feature 08, coming soon" — relink to 08 #bitmask when 08 is done. NOTE: sampler_utils.py is 196 lines; process_sampling 122-196, prepare_top_info 33-46, compute_prompt_logprobs 96-119)
  - [x] 08 structured outputs (`ft-08-structured-outputs`; toy `#grammar-toy`/`#so-w` = char-level NFA for the example's JSON schema over a 26-token toy vocab, mask word in hex, greedy pick, whitespace toggle, mask-off toggle; toy assumptions: schema property order, whitespace between any JSON tokens; anim `#so-step-anim`; examples `#example-json`, `#example-size` (256 seqs is an illustration); di-08 `#so-row`; dict: token bitmask, XGrammar, so_status; structured outputs More → ft-08. ft-07 masks table now links 08 #bitmask)
  - [x] 09 low precision (`ft-09-low-precision`; toy `#lp-toy`/`#lp-w` = 32 seeded bf16 numbers quantized as FP8 E4M3 + ue8m0/32, MXFP4 E2M1 + ue8m0/32, FP4 E2M1 + E4M3/16 with the scale rules of store_kv_cache.py; value rounding RNE + saturate is a toy assumption; default seed 13 chosen as representative, averages over seeds 1–200 quoted on the page; byte figures copied from ds-04/ds-07/ds-09/di-03; di-08 `#formats-row`; dict: ue8m0/E8M0, E2M1, E4M3; FP8 and FP4 More → ft-09. Corrected ds-09 glossary E8M0 line: FP4 compressed KV scales are E4M3 per 16 (cache_common.py:104-112), index keys ue8m0 per 32; byte counts unchanged)
  - [x] batch 4b wrap-up: di-08 rows #determinism-row, #sampler-row, #so-row, #formats-row added (on the first td) and linked; ft-05 → 06 next link; 06–09 prev/next chain. Left alone: ds-02:135 still says "architecture page 06, coming soon" though di-06 is done (outside batch 4b scope); di-08 "Kernels 0N (coming soon)" texts wait for kernels-tutorial
- [x] `kernels-tutorial/00` … `05` (batch 5, started 2026-12-23; order 00 → 05, then cross-links, then a full build)
  - [x] 00 index + SM100 background (`kn-00-index`; anchors `#sm100-tcgen05` `#sm100-tmem` `#sm100-2sm` `#sm100-blockscale` `#sm100-tma`)
  - [x] 01 TileLang in DeepInfer (`kn-01-tilelang-in-deepinfer`)
  - [x] 02 FlashMLA sparse (`kn-02-flashmla-sparse`)
  - [x] 03 DeepGEMM FP8/FP4 + Mega MoE (`kn-03-deepgemm-fp8-fp4-mega-moe`)
  - [x] 04 DeepEP + userbuffer (`kn-04-deepep-and-userbuffer`)
  - [x] 05 DeepSelect top-k (`kn-05-deepselect-topk`)
  - [x] cross-links: di-08 "Kernels 0N (coming soon)" (rows `#expert-kernels`, Attention, Kernel compilation) → real links; arch-overview `#kernels-pages`, ds-05/ft-04/ft-07/ft-09 `#kernel-pages` paragraphs, ft-09 next → kn-00; dict.cjs KN0–KN5 consts, 12 new terms (tcgen05, UMMA, TMEM, CTA pair, block-scaled MMA, UTCCP, TMA, gather4, CLC, PDL, expanded layout, SymmBuffer), More of SM100/FlashMLA/DeepGEMM/DeepEP/DeepSelect/TileLang/DeepJIT/Mega MoE repointed to kn pages; "Kernel anchors for di-08" section below
  - Resume note: each page is set to `done` in `pages.cjs` as soon as its source exists, so forward links from earlier
    kernel pages to later ones make check-facts fail until the later pages exist. Use `--only=<src> --no-render` while
    writing; the final full build must pass.
- [x] Link from the vLLM index (`../README.html`) to `deepinfer/README.html` (user-approved exception)

To add a page: write `_src/<src>.src.html` (copy the head of an existing page, keep the `gen:dt-css` markers), set its
status to `'done'` in `pages.cjs`, add More targets for its terms in `terms/dict.cjs` if useful, run the build.

## Batch 6: getting-started 03 + README index (started 2026-12-24)

Checklist (keep current):
- [x] gs-03 source `_src/gs-03-benchmark-eval-tests.src.html` written; `pages.cjs` status → done; DESC updated
- [x] gs-02 page-nav next → gs-03 (was "coming soon" text); gs-03 next → architecture hub
- [x] dict.cjs: GS3 const + Pass@k, avg_SPS, decode PPL, Pareto curve terms
- [x] README: complete index (generated tables), better one-liners in DESC, reading orders (newcomer, model-curious,
      kernel-curious, vLLM user, engine, performance), callout to di-08 and di-08#sm100; "coming soon"/"planned" text removed
- [x] full build clean (check-facts 0 problems, linkcheck 0 broken, render-check 38 pages 0 problems; 2026-12-24)
- Sources read for gs-03: examples/{benchmark,_trace,_config,_launch,offline_inference,refresh_offline_decode_ppl}.py,
  examples/sweep/*, examples/README.md, eval/**, tests/**, pyproject.toml, CONTRIBUTING.md, tilelang_ops/conftest.py.
- Nothing run. Published Pareto points are read by eye from doc/images/{decode,prefill}_pareto.png (DeepSeek's runs).

## Kernel anchors for di-08

Stable ids on the kernels-tutorial pages (batch 5) for the di-08 "What only DeepInfer has" and SM100 sections to link. Paths are relative to `deepinfer-architecture/`. One line per anchor: `anchor | what it explains`.

- `../kernels-tutorial/00-index.html#part-map` | table: every model part → kernel → call site → library → SM100 features
- `../kernels-tutorial/00-index.html#part-explorer` | toy: pick a part, see call chain, kernel source, features, what fails on an H100
- `../kernels-tutorial/00-index.html#layer-anim` | animation: one decode step through one compressed layer, kernel by kernel
- `../kernels-tutorial/00-index.html#arch-flags` | why SM100 only: sm_100a/sm_103a builds, DeepGEMM arch-10 asserts, the engine's GPU check
- `../kernels-tutorial/00-index.html#sm100-gens` | background table: SM90 vs SM100 vs SM120 features
- `../kernels-tutorial/00-index.html#sm100-tcgen05` | tcgen05: single-thread MMA into TMEM; the MMA-warp / load-warp / math-warpgroup kernel shape
- `../kernels-tutorial/00-index.html#sm100-tmem` | tensor memory: 512 columns; FlashMLA and DeepGEMM column maps (both use all 512)
- `../kernels-tutorial/00-index.html#sm100-2sm` | 2-SM CTA pairs: DeepGEMM expert GEMMs and Mega MoE use them; FlashMLA only for 128 heads
- `../kernels-tutorial/00-index.html#sm100-blockscale` | block-scaled FP8/FP4 MMA kinds and who uses which; FlashMLA dequantizes instead
- `../kernels-tutorial/00-index.html#sm100-tma` | TMA, gather4 for sparse KV rows, multicast vs 2-SM loads
- `../kernels-tutorial/00-index.html#sm100-clc` | cluster launch control (persistent FlashMLA) and PDL
- `../kernels-tutorial/00-index.html#vllm` | how vLLM chooses kernels per GPU for DeepSeek-V4.1
- `../kernels-tutorial/01-tilelang-in-deepinfer.html#inventory` | the 55 TileLang factories by group
- `../kernels-tutorial/01-tilelang-in-deepinfer.html#dispatch` | ops.py backend dispatch
- `../kernels-tutorial/01-tilelang-in-deepinfer.html#lazy` | lazy JIT of TileLang ops
- `../kernels-tutorial/01-tilelang-in-deepinfer.html#store-kv` | the KV-cache store kernel (FP8/FP4/index formats, 8 rows per CTA)
- `../kernels-tutorial/01-tilelang-in-deepinfer.html#pdl` | PDL in every TileLang kernel; no tensor cores
- `../kernels-tutorial/01-tilelang-in-deepinfer.html#vllm` | vLLM writes this glue in Triton
- `../kernels-tutorial/02-flashmla-sparse.html#kv-format` | 528 B FP8 / 288 B FP4 key rows and flat slot indices
- `../kernels-tutorial/02-flashmla-sparse.html#which-kernel` | the fused norm+RoPE+attention+RoPE+FP8-cast kernel, h64 1-CTA, for every layer
- `../kernels-tutorial/02-flashmla-sparse.html#pipeline` | four warpgroups, one MMA thread, multi-rail fold, CLC persistence
- `../kernels-tutorial/02-flashmla-sparse.html#pipeline-anim` | animation: one query token's job block by block
- `../kernels-tutorial/02-flashmla-sparse.html#dequant` | FP8/FP4 → bf16 in shared memory; why not FP8 MMA (our reading)
- `../kernels-tutorial/02-flashmla-sparse.html#intensity-toy` | toy: 64 heads per key make decode attention compute-bound
- `../kernels-tutorial/02-flashmla-sparse.html#vllm` | vLLM calls the same kernel on SM100 ("mega attention"), swap-AB kernel for 16/32 heads
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#call-sites` | the eight DeepGEMM calls and why each is SM100-only
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#fp8-fp4-gemm` | block-scaled FP8 × FP4 GEMM, the UMMA loop, UTCCP scales
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#bs-gemm-toy` | toy: block-scaled dot product on small numbers
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#tiles` | contiguous layout, 256 alignment, swap AB, persistent tile order
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#scheduler-toy` | toy: tiles and padding of one grouped GEMM
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#mega-moe` | Mega MoE: the whole MoE layer in one kernel inside an NVLink domain
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#mega-gate` | fused router (scores, bias, top-6, EPLB map)
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#mega-mhc` | fused mHC post+pre mix, norm and FP8 cast
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#indexer-logits` | FP4 indexer scores, sparse forms over candidate blocks
- `../kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html#vllm` | vLLM: Mega MoE as one backend, more formats and SM90/SM120 targets
- `../kernels-tutorial/04-deepep-and-userbuffer.html#userbuffer` | one owner for EP/CP/Engram/symmetric buffers
- `../kernels-tutorial/04-deepep-and-userbuffer.html#moe-path` | dispatch/combine with expanded layout, shared expert as combine bias
- `../kernels-tutorial/04-deepep-and-userbuffer.html#dc-toy` | toy: dispatch and combine on 4 GPUs
- `../kernels-tutorial/04-deepep-and-userbuffer.html#overlap` | deferred epilogues; shared expert overlapped with combine
- `../kernels-tutorial/04-deepep-and-userbuffer.html#sm-budget` | analytical communication SM count, limit_num_sms
- `../kernels-tutorial/04-deepep-and-userbuffer.html#cp-bucket` | CP all-gathers on copy engines (0 SMs)
- `../kernels-tutorial/04-deepep-and-userbuffer.html#sym-buffer` | DeepGEMM SymmBuffer for Mega MoE
- `../kernels-tutorial/04-deepep-and-userbuffer.html#vllm` | vLLM's DeepEP prepare/finalize classes and DBO
- `../kernels-tutorial/05-deepselect-topk.html#call-sites` | every DeepSelect call (indexer, candidate blocks, sampler, DFlash)
- `../kernels-tutorial/05-deepselect-topk.html#scan` | scan / filter / compact with a random block order
- `../kernels-tutorial/05-deepselect-topk.html#topk-toy` | toy: work counted for random vs adversarial inputs
- `../kernels-tutorial/05-deepselect-topk.html#bound` | expected-work bound (1 + k/B2)·L·H_m
- `../kernels-tutorial/05-deepselect-topk.html#tricks` | bit-mask filter, packed bf16 compares, float-add trick, clusters
- `../kernels-tutorial/05-deepselect-topk.html#vllm` | vLLM: DeepSelect as one top-k backend, SM100 prefill only in auto mode

## Additions on 2026-12-22: MLA from zero (ds-04) and the keys-read figure (ds-05)

- **ds-04 §2 "What is MLA, from zero"** (`#mla`, inserted after §1 `#vs-qwen3`; later sections shift by one: q-path is
  now §3 … attn-real §9, and the page's own §-references were renumbered; no anchor removed). Sub-anchors:
  `#mla-problem`, `#mla-lineage`, `#mla-v41`, `#mla-toy`, `#mla-bytes`. Added to "In one screen" as the first item.
  - Static SVG (`.mla-svg`, 1 px = 56 bytes): cache per token per layer for MHA / GQA / MQA (Qwen3-8B head shape;
    GQA real, MHA and MQA illustrative), MLA (DeepSeek-V2 paper sizes 512 + 64, bf16 assumed), V4.1-Flash window (528 B,
    real) and long range (890 B per token for all 40 layers, real).
  - V2 vs V4.1 table, from `mla_attn.py:227-246` (Wv inputs (448 + 64) × 8 include the RoPE part; `Wkv` has 0 output
    features, so only A; one RMSNorm over 512) and `mla_attn.py:176` (one KV head). "V4.1 trains the absorbed form
    directly" is marked as our reading.
  - Toy `#ml-w` (hidden 8, latent 4, heads 2–4 of 3, RoPE pair 2; seed 2405): path A explicit per-head K/V vs path B
    cached latent + absorbed query; modes none / RoPE inside the key (mismatch shown) / decoupled RoPE key. Checked in
    headless Chrome: |A − B| ≈ 1e-16 for none and decoupled, mismatch for "inside", no console errors.
  - Worked example `#mla-bytes` + widget `#mb-w`: 41 and 100,000 tokens for MHA (Qwen3-8B shape), GQA Qwen3-8B,
    MLA V2 sizes (60 layers), V4.1 as MHA (64 × 512, illustrative), V4.1 528 B × 40 (illustrative), V4.1 unshared
    (10,324 B/token, page 09) and V4.1 as it runs (890 B/token + fixed 3,478,272 B; 3,514,228 B for 41 tokens,
    92,478,272 B for 100,000). Numbers from `data/whole_model_numbers.py`.
  - Glossary: MHA, GQA, MQA, MLA, latent, absorb, decoupled RoPE key. References: Vaswani 2017, Shazeer 2019,
    Ainslie 2023. dict.cjs: new MHA, GQA, latent (ds-04 only), absorb (ds-04 only); MLA "More" → `#mla`, MQA → `#mla-lineage`.
- **ds-05 figure `#keys-read`** in §4 `#combine`: static SVG (`.cs-svg`) of the keys one query reads in a C2 layer of a
  100,000-token prompt: window 128 (positions 99,872–99,999), 50,000 compressed keys, top 512 picks (cover 1,024
  tokens), 640 keys read; zooms for 2 tokens → 1 key (key j at position 2j) and for the window with the 64 keys under
  it; a C1 line (100,000 keys; layers 24/28/32/36 score 16,384 candidates). Pick positions are illustrative (caption says so).
- Not verified here: DeepSeek-V2 sizes (512 latent, 64 RoPE, 128 heads × 128, q rank 1,536, 60 layers) and its
  absorb description come from the V2 paper as recalled, not from a config file fetched into `data/`.

## Notes from batch 2b (deepseek-from-zero 06–09)

- `data/whole_model_numbers.py` is the source of truth for page 09 (and the counts quoted on 07–08). It passes all
  checks: tensor list = checkpoint headers (116 patterns), total = Hub `safetensors.total` 763,205,315,794, and the
  base card's 552B / 196B / 890 B per token. The card's "16B / 8B activated" match only when the embedding lookup is
  left out (decode 16,130,588,784 incl. the head; prefill 7,895,563,064 = layers 0–19 + layer 20's compressor and
  index-K, YoCo truncation assumed). That definition is marked as inferred on page 09.
- Page 09's calculator is a JavaScript port of the script, inlined in the page; if the script changes, re-port and
  re-verify (the scratch test compared every group, KV and memory figure).
- Weights copied on every GPU are 11.53 GB (all but routed experts and Engram tables); Engram scales assumed split
  1/ENP like the tables (inferred). Engine default memory fraction is 0.90 (`deepinfer/engine/arg_utils.py:34`).
- Page 08 facts: the drafter shares the trunk's embedding and head; draft KV is FP8 in each draft layer's window
  cache; confidence-scheduled verification needs `DEEPINFER_ENABLE_MTP_VARLEN` (off by default).
- The next page after 09 is the deepinfer-architecture hub, shown as "coming soon" text in 09's page-nav.

## Pipeline notes for later batches

- One list: `pages.cjs`. `build.mjs`, `terms/apply.cjs`, `check-facts.mjs` and the README tables all read it. A page
  marked `planned` is shown as "coming soon" text, and `check-facts.mjs` fails if any page links to it.
- `terms/apply.cjs` skips a term's "More" link while its target page is not written; it fills in on the next build
  after the page is marked done. The README gets no hover terms (as in the reference).
- `shared/dt-widgets.css.html` is copied into every written page between the `gen:dt-css` markers on each build.
  Edit the shared file, not the copies.
- The runtime is linked from sources by relative path (`runtime/htmlplan.css` …); pack inlines it, so built pages are
  standalone (checked: no server, no network).
- Runtime patches (pack.mjs prose-citation regex, htmlplan.js code-link regex) are listed in `runtime/NOTICE.md`.
  `vendor/` paths are not turned into GitHub links (submodules would 404), but `check-facts.mjs` still checks them.
- Code links: `<meta name="code-base">` points at `github.com/deepseek-ai/DeepInfer/blob/cdd32f0…/` (checked: HTTP 200).
- pack warns when a sentence passes 32 words.
  The README keeps three style warnings (no ELI5, no animation, wide map) on purpose, as the reference README does.
- Headless Chrome works on this WSL2 machine (`~/.cache/html-design-tools` puppeteer); linkcheck and render-check run
  in the build.

## Facts not verified, or ambiguous in the code (say so on the pages that use them)

- No SM100 GPU was available: nothing was run end to end. Output values of `offline_inference.py` are not shown.
- Real token ids: batch 1 pages show illustrative splits. Since batch 2a, `tokenizer.json` (1017) was fetched to the
  scratchpad only (see `data/SOURCE.md`) and `data/engram_real.py` computed the real ids of the running prompt with
  `tokenizers` 0.21.4. BOS was added by hand; DeepInfer's `LlamaTokenizerFast` wrapper itself was not run.
- `_n_prefill_layer` resolved by the code: `is_yoco_consumer_layer()` (yoco.py:19-21) makes layer 20 the first consumer;
  ds-01 shows a warn note. Pages 06–09 should follow the code.
- Engram table byte sizes (98.3 GB per layer + ~3.1 GB scales) assume 1 byte per FP8 number and 1 byte per ue8m0 scale;
  the meta scale tensors are declared fp32 (containers.py:135). Stated as computed/inferred on ds-02.
- Attention sink = exp(sink) added to the softmax denominator: from FlashMLA's docstring (flash_mla_interface.py:105), not
  from reading the kernel.
- The indexer score has no 1/sqrt(128): `MQA.softmax_scale` (index_attn.py:79) is unused. Whether training folded a scale
  into `weights_proj` is unknown (ranking is unaffected). ds-05 says so.
- Why shifted HC exists, why compressed layers use base 160,000 + YaRN, why inverse RoPE is applied on the output: the
  pages give reasons marked "inferred"; the code does not say. The relative-position property of inverse RoPE is checked
  numerically by the ds-04 toy (shift all positions, output unchanged).
- The mHC `base` values in hc_blocks.py (±3, 0) are meta placeholders; trained values were not available (no weights).
- The DeepSeek-V4.1 technical report PDF linked from the model card was not read.
- `_schedule_decode()`: the comment (scheduler.hpp:601) says it preempts the shortest output; the code preempts the
  longest. The arch tour follows the code and shows a warn note.
- `lookahead_tokens`: only a minimum prefill chunk length check is visible (scheduler.hpp:554); its purpose is undocumented.
- `draft_tok` / `accept_tok` meanings are inferred from the accept-rate arithmetic in offline_inference.py:79-83.
- The build log says FlashMLA's setup.py uses the same lspci detection as DeepSelect; at cdd32f0 it does not
  (`vendor/FlashMLA/setup.py:324-341` checks only `/dev/davinci_manager`). Only DeepSelect's setup.py calls lspci.
- The FlashMLA RAM figure (~3 GiB per compile process) comes from one build log, not from the code.

## What every page shares (deepseek-from-zero)

- **Running prompt**: request `"1"` of DP rank 0 in `examples/offline_inference.py`, the English three-question prompt
  (`examples/_prompts.py:72-77`). With BOS (`hugging_face/tokenizer.py:59-61`) it is **41 tokens, positions 0–40**.
  The **focus token** is the final ":" at position 40 (id 28). Toys use the last line, positions 31–40:
  Question 10375 · : 28 · ␣Who 11780 · ␣wrote 8398 · ␣Romeo 68117 · ␣and 305 · ␣Juliet 58383 · ?⏎ 2755 · Answer 7805 · : 28.
  Compressed (Engram) ids: 2891 28 826 6912 52274 260 44925 33 2786 28. The full 41-token lists (ids, pieces, compressed
  ids) are in the ds-02 script and `data/engram_real.json`. The expected answer is " William"/" Shakespeare" (gs-02 toy).
- Toy conventions: vanilla JS, `mulberry32` seeded weights, `randn` by Box–Muller; toy sizes stated in the toy's intro;
  real numbers only from `config.json` or the code. Every toy formula is a port of a cited reference function.
- Page shape: kicker "DeepSeek-V4.1-Flash from zero · page NN of 09", overview with doc-flow, ELI5 + why boxes,
  doc-code with pins, one doc-anim, dt-w toys, real-numbers table, quizzes, glossary, read-path, references, page-nav.

## Notes for the agent writing deepseek-from-zero 06–09

- 05's next link is "page 06, coming soon" text; 01 and 05 mention page 06 as coming soon. When 06 is done, turn those
  into links (ds-01 §4 "Why share", ds-05 §5 and page-nav) and mark it `done` in `pages.cjs`.
- **No HCHead in V4.1-Flash**: `hc_shifted` defaults True (config.py:299), `DeepseekModel.hc_head` is None
  (deepseek.py:108), `MainPredictHeadHC` declares no HC params (heads.py:61-62). The final fold is the last pre mix
  (deepseek.py:257-258). Page 08 must not describe an HC head for this checkpoint (the plan line mentions one).
- **Sparsity thresholds** (ds-05 calculator): top-512 drops keys only past ~1,024 tokens in C2 layers and 512 in C1;
  candidate blocks (layer 20 → 24/28/32/36) narrow only past 16,384 tokens. For the running prompt nothing is dropped and
  the 128-token window covers all 41 tokens.
- Sharing facts already shown on 01/05 (for 06 to deepen): KV sources 2/8/14/20, index sources 2/8/14/20/24/28/32/36,
  index-K follows KV sources, candidate source 20; `_compute_kv_ca_index()` attn.py:558-622; YoCo consumers are layers
  20–39 (`yoco_swa_share_hidden` is False via `_GPT_DEFAULTS`, so every layer still fuses q_a with its own SWA KV).
- Numbers computed: attention 126,615,552 weights/layer (5,064,622,080 for 40); C2 compressor 5,242,880; C1 2,621,440;
  indexer q_B 5,242,880 + weights_proj 163,840 + k_proj 65,536; HC fn 491,520 FP32 per sub-layer (157,286,400 B total);
  Engram projection 157,286,400/layer; embedding 661,913,600; Engram rows 384,006,168 and 384,016,682.
- KV formats: SWA FP8 with one scale per 32 (model_metadata_utils.py:37-39); compressed KV FP4 with one scale per 16;
  index K FP4 (128 numbers). Decode steps are 1 + 5 drafts (DEEPINFER_USE_NEXTN_DECODE default 5, environ.py:130).
- Prefill logits: only the selected rows go through lm_head (target_sampling.py:228; prepare_sample.cpp picks the last
  row per prompt), so the running prompt's prefill gives [1, 129,280] logits.
- `data/engram_real.py` reproduces CompressedVocabulary/EngramLayout/NgramHashMapping/engram_hash. Run it with a venv that
  has tokenizers==0.21.4, numpy==2.3.5, sympy: `python -I engram_real.py <tokenizer.json> deepseek-v4.1-flash-config.json`.
- Useful line numbers verified at cdd32f0 (many earlier notes were off): hc.py `HCLayerMixin` 50, `_hc_fused_post_pre`
  165-218, `_mega_mhc` 220-308, `_hc_pre` 310-356, `HCHead` 359; builder.py `V41Builder` 34, `build_model` 93;
  engram_parameters.py is 64 lines (lcm padding 26-30, projection 58-62).
- Helper (not stored): a stub-DOM runner that executes a page's inline script in node was used to check every toy.

## Notes from batch 3a (deepinfer-architecture 00–04)

- Every major section, diagram, step-through and toy has a stable descriptive `id`; anchors other pages link to
  (01#cp-broadcast, 01#inside-a-rank, 02#dp-vote, 02#preemption, 02#seq-state-machine, 03#slot-mapping, 03#fork-clone,
  03#state-slots, 03#example-blocks, 04#zos-timeline, 04#graph-bucket-toy, …) must not be renamed.
- `terms/apply.cjs` rewrites sources in place (hover cards); exact-string edits to prose must allow for `<span class="tip">`.
- Toys checked with the stub-DOM runner (scratchpad, not stored): scheduler toy (chunking, ALL/ANY, second vote,
  LATER/NEVER, preemption of running[0] even when no request needs a block), allocator toy (freelist FIFO order,
  buddy splits/merges back to [8–15]), calculators, graph buckets (195 graphs for max_num_seqs=256).
- Comment-vs-code mismatch kept consistent with arch-overview: `_schedule_decode()` comment (scheduler.hpp:601) says
  "shortest output", the code preempts `running[l]` = longest (warn note `02#preemption-mismatch`).
- Docstring-vs-code mismatch: `LLMEngine._init_cache()` docstring says minimum over workers; CUDA path averages the
  SUM all-reduce (base.py:262-265). Warn note `03#kv-sizing-mismatch`.

### Facts not verified, or computed (marked on the pages)
- 114,048 B per KV block (113,920 padded to lcm(128, 288)) and 3,478,464 B per state slot (3,478,272 padded to
  lcm(32, 528)): computed from the alignment code, not read from a log.
- `zero_states` is declared, cleared and passed on but never filled in this release (grep over csrc/ and deepinfer/).
- Multimodal `schedulable` timing for text requests (the head may vote "no" at decode_step 0 and wait for step 70):
  follows from the code, not measured. When request "4" gets in: our reading.
- ZOS example on 04: the CPU-side base `seqlen_k` = 47 before correction is our reading of `prepare_zos_inputs()`.
- Nothing was run on a GPU; all per-step values for the running example are derived from the code.

## Notes for 08-deepinfer-vs-vllm

Format: `topic | DeepInfer page#anchor | vLLM page#anchor` (paths relative to `codedocs/deepinfer/` and `codedocs/`;
from `deepinfer/deepinfer-architecture/` the vLLM links are `../../vllm-inference/…`). Every anchor below was checked
to exist in the built pages. The binding row has no vLLM counterpart; `13-startup#workers` is the nearest existing id.
vLLM's request state machine (`doc-machine name="req"` on 00) has no id; `00#life` is the nearest.

- request lifecycle | deepinfer-architecture/00-deepinfer-inference.html#request-life | vllm-inference/00-vllm-inference.html#life
- step contents (all-prefill or all-decode vs mixed budget) | deepinfer-architecture/00-deepinfer-inference.html#step-type | vllm-inference/01-continuous-batching.html#prefill-decode
- always-on drafts vs optional speculative decoding | deepinfer-architecture/00-deepinfer-inference.html#step-type | vllm-inference/07-speculative-decoding.html#sd-loop
- process model (engine + scheduler + driver worker in one process) | deepinfer-architecture/01-processes-and-parallelism.html#inside-a-rank | vllm-inference/00-vllm-inference.html#procs
- launching DP ranks | deepinfer-architecture/01-processes-and-parallelism.html#launch | vllm-inference/06-distributed-vllm.html#layers
- worker RPC (shm MessageQueue to CP workers) | deepinfer-architecture/01-processes-and-parallelism.html#cp-broadcast | vllm-inference/06-distributed-vllm.html#a-mq
- parallel layout (DP attention + EP experts, no TP/PP) | deepinfer-architecture/01-processes-and-parallelism.html#process-groups | vllm-inference/05-distributed.html#putting-it-together-the-device-mesh
- attention DP with MoE EP | deepinfer-architecture/01-processes-and-parallelism.html#attention-dp-moe-ep | vllm-inference/05-distributed.html#wide-ep-data-parallel-attention-expert-parallel-
- context parallelism | deepinfer-architecture/01-processes-and-parallelism.html#vs-vllm | vllm-inference/06-distributed-vllm.html#context-parallelism-dcp-and-pcp
- CPU/NUMA binding (no vLLM counterpart; nearest id) | deepinfer-architecture/01-processes-and-parallelism.html#binding | vllm-inference/13-startup.html#workers
- engine step loop | deepinfer-architecture/02-engine-and-scheduler.html#engine-step | vllm-inference/01-continuous-batching.html#one-engine-step
- scheduler location (C++ in engine process vs Python EngineCore) | deepinfer-architecture/02-engine-and-scheduler.html#scheduler-classes | vllm-inference/01-continuous-batching.html#where-the-loop-runs
- DP lockstep (ALL/ANY vote vs coordinator waves) | deepinfer-architecture/02-engine-and-scheduler.html#dp-vote | vllm-inference/06-distributed-vllm.html#the-dp-coordinator-load-stats-and-waves
- placeholder steps vs DP padding | deepinfer-architecture/02-engine-and-scheduler.html#dp-vote-anim | vllm-inference/06-distributed-vllm.html#padding-every-rank-runs-the-same-batch-size
- admission and token budget (whole prompt up front, one chunk per step) | deepinfer-architecture/02-engine-and-scheduler.html#prefill-pass | vllm-inference/01-continuous-batching.html#the-budget-in-real-numbers
- preemption (stop longest output vs recompute newest) | deepinfer-architecture/02-engine-and-scheduler.html#preemption | vllm-inference/01-continuous-batching.html#preemption-when-the-blocks-run-out
- preemption trace | deepinfer-architecture/02-engine-and-scheduler.html#scheduler-toy | vllm-inference/01-continuous-batching.html#cb-preempt
- stop checks (no stop strings) | deepinfer-architecture/02-engine-and-scheduler.html#process-outputs | vllm-inference/01-continuous-batching.html#stop-table
- request state machine | deepinfer-architecture/02-engine-and-scheduler.html#seq-state-machine | vllm-inference/00-vllm-inference.html#life
- block layout (all owning layers in one row) | deepinfer-architecture/03-kv-and-state-cache.html#block-layout | vllm-inference/03-model-execution.html#bp-layout
- window / state handling (per-request slot vs KV cache groups) | deepinfer-architecture/03-kv-and-state-cache.html#state-slots | vllm-inference/02-kv-cache-manager.html#attention-types
- block pool and free policy | deepinfer-architecture/03-kv-and-state-cache.html#block-allocators | vllm-inference/02-kv-cache-manager.html#the-block-pool-a-free-queue-and-reference-counts
- allocation per step | deepinfer-architecture/03-kv-and-state-cache.html#block-budget | vllm-inference/02-kv-cache-manager.html#allocate-slots
- slot mapping | deepinfer-architecture/03-kv-and-state-cache.html#slot-mapping | vllm-inference/02-kv-cache-manager.html#bp-worker
- prefix sharing (explicit fork vs hash prefix caching) | deepinfer-architecture/03-kv-and-state-cache.html#fork-clone | vllm-inference/02-kv-cache-manager.html#prefix-caching-finding-blocks-by-hash
- KV sizing (SUM-average vs minimum over ranks) | deepinfer-architecture/03-kv-and-state-cache.html#how-many-blocks | vllm-inference/13-startup.html#extensible
- worker step round | deepinfer-architecture/04-worker-and-model-runner.html#worker-round | vllm-inference/03-model-execution.html#me-step
- async scheduling (ZOS vs batch queue) | deepinfer-architecture/04-worker-and-model-runner.html#zos-timeline | vllm-inference/09-cpu-gpu-overlap.html#async
- input preparation (C++ vs Python buffers) | deepinfer-architecture/04-worker-and-model-runner.html#input-metadata | vllm-inference/03-model-execution.html#the-batch-the-model-sees
- CUDA graphs (full decode graphs, 3 runners vs piecewise + full) | deepinfer-architecture/04-worker-and-model-runner.html#cuda-graphs | vllm-inference/03-model-execution.html#three-ways-to-run-the-forward-pass
- graph padding | deepinfer-architecture/04-worker-and-model-runner.html#graph-bucket-toy | vllm-inference/03-model-execution.html#padded-full-step
- sampling and verification | deepinfer-architecture/04-worker-and-model-runner.html#sampling-and-post | vllm-inference/07-speculative-decoding.html#rejection-sampling

## di-08 update: done 2026-12-24 (parts A, B, C)

Checklist (keep current):
- [x] A: `#only-deepinfer` section in di-08 (after `#example-request-1`): filter toy `#unique-filter`, table `#unique-table`
      with row ids `u-cpp-scheduler u-cpp-input u-graph-sampling u-buddy u-sampler-topk` (only in DeepInfer, 5),
      `u-varlen u-zos u-cp u-sm100-set u-deepep u-determinism` (in both, done differently, 6),
      `u-swa-replay u-mega-gate u-mega-mhc u-mega-moe u-fused-attn u-engram u-eplb u-numa` (also in vLLM, 8);
      note `#unique-method`. Hover cards are written as empty `<template><h5>Title</h5><p></p></template>` with dict
      titles; apply.cjs's refresh fills them.
- [x] B: `#sm100` with `#sm100-offers` (table `#sm100-features`), `#sm100-evidence` (table `#sm100-gates`),
      `#sm100-vs-vllm` (table `#sm100-kernel-map`, boxes `#sm100-tradeoff`), toy `#gpu-picker` (`#gp-w`, select
      `#gp-gpu`: h100/b200/b300/rtx50; data in the page's second script, citations in strings are not checked by
      check-facts, verified by hand 2026-12-24).
- [x] "In one screen" paragraph + `Only here` row; `#topic-index` rows; links `#u-*` from 13 comparison rows.
- [x] Rows corrected: `#window-state` (vLLM SWA bounded replay), `#verify-count` (vLLM uses confidences, GPU budget),
      `#cp-row` (PCP mirror), `#expert-kernels` (Mega MoE backend + mega gate), Attention (same FlashMLA kernel on
      SM100), Graph modes (vLLM graphs drafting, not sampling), NUMA (`numa_bind`), V4.1 hardware (model.py:242-319,
      V4 xpu/cpu), `#fairness` note.
- [x] ft-02 `#vllm` and ft-05 `#vllm` rewritten (vLLM has bounded replay; PCP uses the mirror split).
- [x] dict.cjs: "Adaptive verification (vLLM)" and "SWA bounded replay" texts updated.
- [x] C: ds-02:135 link; E8M0 stragglers: none.
- Not verified: which GEMM / indexer-logits kernel vLLM calls per layer on SM90/SM120 (vendored files only, marked
  "our reading"); vLLM router on non-SM100 (our reading: unfused); DeepEP on SM120; how vLLM's PCP exchanges V4.1
  keys; that the wheels hold no PTX (read from the flags, wheels not inspected); `DeepseekV41HopperAttention`
  (specialized_decode/hopper) is defined but not referenced from `_select_dsv4_attn_cls` in this checkout.

### Research notes (from the paused run)

Paused 2026-12-23 at the user's request: finish parts A and B after `kernels-tutorial/00`–`05` exist, so di-08 can link
to them. **No edit to di-08 has been made yet.** Task brief (parts A, B, C) is in the coordinator's prompt; summary:
A = new section "What only DeepInfer has" (tags: Only in DeepInfer / In both, done differently / Also in vLLM; cite both
sides; place after `#walkthrough`; add to "In one screen"; note + link in matching table rows). B = new section "SM100:
why DeepInfer targets one GPU generation" (what SM100 offers, which components depend on it, how this differs from
vLLM's multi-backend approach, a model-part → kernel table, and a GPU-picker toy Hopper / B200 / B300 / RTX 50xx).
C = small fixes (done, below).

### Part C (done)
- ds-02:135 "architecture page 06, coming soon" → link `../deepinfer-architecture/06-vision-encoder.html#merge`.
  Possible wording mismatch left alone: ds-02 says image placeholder ids "embed to zero"; di-06 `#merge` says the lookup
  gives "garbage rows" that `replace_input_embeds()` overwrites. Check `deepseek_vl.py:198-243` and fix one of them.
- E8M0 stragglers for FP4 compressed-KV scales: **none found**. Grep (templates stripped) over all `*.src.html` and
  `terms/dict.cjs`: every E8M0/ue8m0 mention is for weights, Engram rows, index keys or the index query (ds-05:209,
  `index_attn.py:543`), all correct; per-16 mentions (ds-05:184, :445, ft-09) say E4M3 or name no format.

### Important: myvllm has TWO V4 trees
`myvllm/vllm/models/deepseek_v4/` (V4: attention.py, compressor.py, sparse_mla.py, nvidia/{flashmla,flashinfer_sparse,
dspark,mtp,model}.py, amd/, xpu/, cpu/, common/) and `myvllm/vllm/models/deepseek_v41/` (V4.1: nvidia/{flashmla,
flashinfer_sparse,flash_mla_mega_attn,decoder_replay_cudagraph,dspark,model_state,pipeline}.py, nvidia/ops/{mega_mhc,mhc,
engram_*,fused_markov,candidate_indexer,swapab_decode_attn}.py, nvidia/specialized_decode/{ampere,hopper,attention,moe,
engram,sampling,...}, amd/ (akr_*, mono/, largestep/), common/engram.py, decoder_replay_layers.py). di-08 cites the
deepseek_v41 paths, which is right for V4.1. vLLM's V4.1 support is much deeper than di-08 says.

### Candidates checked so far (tag, DeepInfer evidence, vLLM evidence)
- **SWA bounded replay**: Also in vLLM (vLLM is ahead on the encoder side). vLLM: `myvllm/vllm/config/cache.py:404-409`
  (`swa_bounded_replay: bool = True`, rebuild window after a prefix hit + decoder layers run on each request's trailing
  window); `myvllm/vllm/models/deepseek_v41/decoder_replay_layers.py:1-14` (decoder-side replay batch);
  `myvllm/vllm/models/deepseek_v41/nvidia/model_state.py:170-233` (`_skip_tail_min_remaining` cites DeepInfer's
  clip_prefix; `DeepseekV41ModelState` docstring: encoder-side `replay_start` + decoder side);
  `nvidia/decoder_replay_cudagraph.py` (replay graphs). DeepInfer: decoder use only, encoder hook `swa_valid_start`
  unset (ft-02 `#two-uses`); KEEP = 140 vs vLLM's keep = window (+ graph margin). DeepInfer-only remainder: the `mask`
  mode used to check `compact` (`examples/yoco/yoco_equiv.py`). **ft-02 `#vllm` is wrong** ("vLLM has no counterpart")
  and must be corrected; di-08 `#window-state` row should say so.
- **Confidence-scheduled variable-length verification**: In both, done differently. vLLM
  `myvllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:68-156` takes `confidence_probs` and scores each
  request by the product of per-position confidences (:144), plus the cost model (:28-31, :169). DeepInfer: C++
  `csrc/engine/mtp_varlen.hpp:160-282` + GPU re-plan under ZOS (ft-01 `#gpu-replan`). Still to check: whether vLLM
  re-plans on the GPU with async scheduling, and the DP sync.
- **Mirror-balanced CP for prefill**: In both, done differently. vLLM PCP splits each prefill into 2 × PCP chunks, rank r
  gets chunks r and 2·PCP−1−r (`myvllm/vllm/v1/worker/gpu/pcp_manager.py:270-310`). DeepInfer cuts on compression
  groups and all-gathers keys (ft-05 `#groups`, `#gathers`). ft-05 `#vllm` does not mention the mirror split in vLLM:
  correct it.
- **Mega Gate / Mega-MHC kernels**: Also in vLLM (same DeepGEMM kernels vendored). vLLM: `myvllm/vllm/third_party/deep_gemm/`
  (mega_gate, mega_mhc), `myvllm/vllm/utils/deep_gemm.py`, `myvllm/vllm/model_executor/layers/mhc.py`,
  `myvllm/vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`. DeepInfer: `vendor/DeepGEMM/csrc/jit_kernels/impls/sm100_bf16_mega_gate.hpp:15`,
  `vendor/DeepGEMM/deep_gemm/include/deep_gemm/scheduler/mega_gate.cuh`, `v4_modules/hc.py:220-308` (`_mega_mhc`).
- **C++ scheduler**: Only in DeepInfer (so far). `ls myvllm/csrc` shows no scheduler/engine/metadata/block files; vLLM's
  scheduler is Python (`myvllm/vllm/v1/core/sched/scheduler.py:107`). Same evidence pattern for **C++ input metadata**
  (vLLM: Python + Triton, `myvllm/vllm/v1/worker/gpu/model_runner.py:227`; DeepInfer `csrc/engine/input_metadata/`).
- **Buddy allocator**: Only in DeepInfer. `grep -rli buddy myvllm/vllm/v1 myvllm/csrc` → nothing. Freelist itself is
  common (vLLM `BlockPool` free queue). Benefit is small (option, default freelist): say so.
- Not yet checked: ZOS in-flight prefill vs vLLM async (ft-03 says vLLM has batch queue of 2 + placeholders); CUDA
  graphs capturing target sampling/verification (vLLM: check `spec_decode/` and `nvidia/dspark.py` for graphed
  rejection sampling); hit-policy and production hooks (`do_save_kvcache`, engine types) vs vLLM KV connectors;
  NUMA binding; Engram host tables (vLLM has `nvidia/ops/engram_{pool,peer,fabric_table}.py` — likely both); EPLB
  details; batch invariance (both).

### SM100 evidence found so far
- `vendor/DeepSelect/setup.py:126-137`: needs NVCC ≥ 12.9 ("sm100 compilation requires NVCC 12.9 or higher");
  `-gencode arch=compute_100a,code=sm_100a` and `compute_103a,code=sm_103a` only; sm_80 and sm_90a lines commented out
  ("skip build for sm80 and sm90"). No `compute_XX` PTX target → no JIT fallback on other GPUs (our reading: `code=sm_100a`
  emits SASS only).
- `vendor/FlashMLA/setup.py:26-29`: `CUDA_ARCHS = ["sm_100a", "sm_103a"]`; arch-specific, not family `sm_100f`, because
  kernels use `cvt ... .scaled::n2::ue8m0`; sm_103a "enables better code generation for exp". Kernel tree
  `csrc/cuda_kernels/sm100/{prefill/dense,prefill/sparse,decode/sparse}` (setup.py:41-49).
- DeepGEMM is JIT (DeepJIT); arch checks at run time, e.g. `vendor/DeepGEMM/csrc/jit_kernels/impls/epilogue_class.hpp:139`
  (`get_arch_major() == 10 and "Bias GEMM requires SM100"`), :152 (`cvt.rs` needs arch-specific `sm_100a`).
  tcgen05 PTX wrapper: `vendor/DeepGEMM/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh`; SM100 impls:
  `impls/sm100_fp8_fp4_gemm_1d1d.cuh`, `impls/sm100_bf16_mega_moe_inference.cuh`, `impls/sm100_tf32_hc_prenorm_gemm.cuh`,
  `scheduler/sm100_sparse_mqa_logits_metadata.cuh`. (sm90 impls exist too: `impls/sm90_fp8_gemm_1d1d.cuh`,
  `sm90_fp8_mqa_logits.cuh` — DeepGEMM itself is not SM100-only; which DeepInfer calls need SM100 is still to map.)
- FlashMLA first-party files using tcgen05/TMEM/UMMA: `csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.cuh`,
  `sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh`, `sm100/decode/sparse/head64/kernel.cuh`,
  `sm100/prefill/dense/collective/sm100_fmha_*_mainloop_tma_warpspecialized.hpp`.
- DeepEP setup.py: no arch flags (JIT); TileLang ops: no sm100 string in `tilelang_ops/*.py` (grep) — check `tl/cuda/`
  and TileLang target selection.
- Still to do: grep for `cta_group::2` / 2-SM, block_scale / `kind::mxf4`, multicast, and NVLink/NVL72 mentions; tie
  to gs-01 `#hardware` (user's SM120 GPU builds but cannot run); vLLM side per part (FlashMLA vs FlashInfer sparse,
  `specialized_decode/{hopper,ampere}`, amd/, xpu/, cpu/, kernel selection in `nvidia/model.py:275-310`).

### vLLM rows in di-08 that need correcting (found so far)
- `#window-state` (and ft-02 `#vllm`): vLLM has SWA bounded replay, encoder + decoder, default on.
- `#cp-row` (and ft-05 `#vllm`): vLLM PCP uses the same mirror chunk assignment.
- `#verify-count`: vLLM's adaptive verification also uses DSpark confidences, not only a cost model.
- `#fairness` note: "Where DeepInfer is ahead" list should drop items vLLM also has.
- `#coverage` "V4.1 hardware" and the Attention row: also cite `deepseek_v4/{xpu,cpu}` (V4) and `deepseek_v41/amd/`.

### Left to do at the pause (all done 2026-12-24, see the checklist above)
1. Finish the unchecked candidates above; then write section A (`id="only-deepinfer"`), with a tag count.
2. Finish SM100 evidence; write section B (`id="sm100"`), table `id="sm100-kernel-map"`, toy `id="gpu-picker"`; link
   kernels-tutorial pages once written.
3. Update di-08 rows listed above, "In one screen", `#topic-index`; fix ft-02 and ft-05 `#vllm` sections.
4. Rebuild (`node _src/scripts/build.mjs`), confirm check-facts and linkcheck pass, update this file.

## Hugging Face checkpoints

- 1017 (DeepInfer's default, `examples/_config.py:31`): revision `08c8657`, 48 safetensors, about 510 GB.
- 1214: `deepseek-ai/DeepSeek-V4.1-Flash-1214` exists (created 2026-12-12, modified 2026-12-14, revision `1589eba`).
  Its `config.json` is byte-for-byte identical to 1017's: same architecture, dimensions, layers and experts. Its
  safetensors total about the same size (510,311,320,090 bytes vs 510,311,062,017). Pages were not changed for it;
  DeepInfer still defaults to 1017 and its PPL baselines are tied to that checkpoint. Details in `data/SOURCE.md`.

---

# The plan (copy of plan-for-review.md, 2026-12-22)

# Plan: DeepInfer codedocs (HTML tutorials, architecture, DeepSeek-V4.1-Flash from zero)

Code baseline: `cdd32f0` (branch `codedocs`). Abbreviations: `me/` = `deepinfer/model_executor/`, `v4/` = `me/models/v4_modules/`, `tl/` = `me/layers/tilelang_ops/`.

## Style to follow (from myvllm/codedocs)
- Same pipeline: hand-written `_src/<name>.src.html` built with the html-design runtime (`htmlplan`/`htmldesign` css+js), then `pack.mjs` inlines everything, so each output page is one standalone file.
- Same page shape: kicker "series · page NN of MM", h1, dek, meta (commit), "In one screen" overview box, `p.lead` per section, ELI5 boxes, `why` boxes, Glossary, Read the code, References, bottom `page-nav` (prev · README · next).
- Same exhibits: `doc-flow` / `doc-seq` / `doc-class` / `doc-anim` step-throughs and code walks, `doc-code src= lines=` with pins (real code), inline SVG for tensor shapes, hover-card terms (`_src/terms/dict.cjs` + `apply.cjs`), quizzes.
- Same index: README.html with "Where to start", one table per track, reading paths, "What every page shares" (running examples, names).

## Folder and file tree under /home/wangh/src/myvllm/codedocs/deepinfer/ (series folders and _src/ live under deepinfer/)
- `README.html`: roadmap of all tracks, reading paths, shared running example. Sources: README.md, doc/inference_deployment_qa.md.
- `_src/`: `*.src.html` sources, `terms/` hover dictionary, `PLAN.md` (as in the reference).

`getting-started/`
- `01-build-and-run.html`: prerequisites, `build.sh`, vendor build, env vars, first offline run. Src: build.sh, scripts/build_vendor.sh, scripts/build.sh, requirements-*.txt, deepinfer/environ.py, examples/offline_inference.py, examples/_config.py.
- `02-offline-api.html`: `LLM.generate`, `SamplingParams`, VL prompts, `so_args`, `seq_seed`, ep/dp/cp flags. Src: deepinfer/entrypoints/llm.py, deepinfer/sampling_params.py, examples/_prompts.py, examples/_structured_output.py, examples/_launch.py.
- `03-benchmark-eval-tests.html`: benchmark.py stages, Pareto sweeps, eval (AIME/HLE/GPQA), decode-PPL regression, pytest markers. Src: examples/benchmark.py, examples/sweep/, eval/, tests/, CONTRIBUTING.md.

`arch-overview-tutorial/`
- `arch-overview-tutorial.html`: one-page tour: Python front, C++ scheduler, workers, model, kernels, and what the open-source release leaves out. Src: deepinfer/engine/, csrc/engine/, deepinfer/worker/, me/models/, vendor/.

`deepinfer-architecture/` (hub + deep dives, like vllm-inference/)
- `00-deepinfer-inference.html`: hub; one request from `generate()` to tokens, linking every deep dive. Src: entrypoints/llm.py, engine/llm_engine.py (`add_request`, `step`), csrc/engine/scheduler.hpp, worker/worker.py.
- `01-processes-and-parallelism.html`: DP-rank processes, CP worker processes, attention DP × MoE EP, process groups, CPU/GPU binding. Src: examples/_launch.py, llm_engine.py `_init_workers`, me/parallel_utils/{parallel_state,communication_op,nccl_memory}.py, distributed/shm_broadcast.py, deep_cluster/.
- `02-engine-and-scheduler.html`: the C++ scheduler: waiting/running/prompted, chunked prefill, decode batches, preemption, engine types (NORMAL/PROMPT/COMPLETION), FLOPs estimate. Src: csrc/engine/{scheduler,sequence,flops_estimator}.hpp, pybind_scheduler.cpp, engine/engine_type.py.
- `03-kv-and-state-cache.html`: paged block KV (main + indexer K), per-sequence state slots (SWA), fork/clone/zero, pinning. Src: csrc/engine/{block_manager.hpp,block_allocator.cpp}, worker/cache_engine.py, tl/{store_kv_cache,state_cache,load_paged_kv_cache}.py.
- `04-worker-and-model-runner.html`: input metadata (C++ `prepare_tensor_input_v4`), forward, CUDA graphs (main, target sampling, DFlash). Src: worker/{worker,model_runner,cuda_graph_runner,target_sampling_cuda_graph_runner}.py, me/input_metadata/, csrc/engine/input_metadata/.
- `05-startup.html`: HF config parse, weight load and repack, memory profile, KV sizing, graph capture, decode-perf curve, TileLang lazy JIT. Src: hugging_face/, me/model_loader.py, worker/base.py, worker/decode_perf_cache.py, tl/lazy.py.
- `06-vision-encoder.html`: image preprocessing pool, ViT, downsample + MLP projector, image tokens into the LM. Src: deepinfer/ve/, me/models/vision_encoder/, me/models/deepseek_vl.py, tl/image_embed_ops.py.
- `07-production-system.html`: E/P/D disaggregation, load balancers, 3FS KV storage, autoscaling: what is in this repo and what is not. Src: doc/inference_deployment_qa.md, engine_type.py, `do_save_kvcache` hooks.
- `08-deepinfer-vs-vllm.html` (NEW): side-by-side of the two engines: process model, scheduler (C++ vs Python), KV cache layout, CUDA graphs, async scheduling, spec decoding (DSpark vs vLLM spec decode), parallelism (DP/EP/CP), sampler, structured outputs, kernels, model coverage; linked from README and the hub. Src: DeepInfer paths above + /home/wangh/src/myvllm (code) and myvllm/codedocs/vllm-inference/ (for matching terms).

`deepseek-from-zero/` (in the spirit of qwen3-from-zero: one running prompt, toy numbers, then real shapes)
- `01-v41-flash-at-a-glance.html`: config to layer map (`compress_ratios`, SWA vs compressed layers, `n_prefill_layer`, nextn), vs Qwen3. Src: hugging_face/config.py, me/models/deepseek.py, decoder_layer.py.
- `02-embedding-and-engram.html`: token embedding, Engram n-gram hash tables gated into chosen layers. Src: v4/{containers,engram,engram_metadata,engram_parameters}.py, tl/gather_engram_tokens_zos.py.
- `03-mhc-hyper-connections.html`: the `hc_mult`-way residual trunk, pre/post mixes, Sinkhorn normalization, HC head. Src: v4/{hc,hc_blocks,hc_lazy,mhc_ops,mhc_modeling}.py.
- `04-attention-core.html`: q LoRA, one shared KV head, grouped o LoRA, attention sink, YaRN RoPE, sliding-window layers. Src: v4/{mla_attn,attn,rope,norm,v41f_projections}.py.
- `05-compressed-sparse-attention.html`: Compressor, KProject, MQA lightning indexer, top-k blocks (DeepSelect), FlashMLA sparse prefill/decode. Src: v4/{compress,index_attn}.py, me/layers/attention_backend.py, tl/candidate_blocks.py.
- `06-cross-layer-sharing-and-yoco.html`: encoder/decoder halves (CED), KV/index source layers, YOCO consumer layers. Src: v4/{cross_layer,yoco}.py, config.py `_shared_layer_cfg`.
- `07-moe.html`: TopKGate, shared expert, MXFP4 routed experts, `swiglu_limit`, routed scaling. Src: v4/{moe,mlp}.py.
- `08-head-and-dspark-drafter.html`: HC head, lm head, DFlash draft layers, Markov head, confidence head. Src: v4/heads.py, me/models/mtp/dflash.py, decoder_layer.py `DFlashDecoderLayer`, attn.py `DFlashAttention`.
- `09-whole-model-in-numbers.html`: every weight counted, KV bytes per token (FP4 main, MXFP4 index, MXFP8 SWA), memory per GPU at EP64, how DeepInfer runs it. Src: config.py, model_metadata_utils.py, Q&A.

`deepinfer-features/` (deep dives)
- `01-dspark-confidence-verification.html`: draft, confidence, variable-length verify, GPU-side length re-plan. Src: mtp/dflash.py, csrc/engine/mtp_varlen.hpp, tl/schedule_mtp_varlen.py, me/layers/target_sampling.py.
- `02-swa-bounded-replay.html`: encoder/decoder bounded replay, mask vs compact modes, keep-140 rule. Src: v4/yoco.py, me/input_metadata/yoco.py, prepare_tensor_input_v4.cpp, examples/yoco/.
- `03-async-scheduling.html`: zero-overhead scheduler timeline, in-flight prefill, deferred release. Src: csrc/engine/zos.cpp, me/input_metadata/prepare_tensor_input_zos.py, worker/zos_status.py, llm_engine.py.
- `04-moe-ep-eplb.html`: DeepEP dispatch/combine, Mega MoE, redundant experts, rearrangement and shuffle. Src: v4/mlp.py, me/eplb/, tl/eplb_schedule.py, parallel_utils/userbuffer.py.
- `05-balanced-cp.html`: mirror CP split for prefill, CP all-gather, compressed-KV plan. Src: parallel_utils/cp.py, tl/{prepare_cp_mirror,cp_compress_plan}.py, v4/cp_compress.py.
- `06-batch-invariance-and-determinism.html`: what changes with batch shape and how it is pinned; `seq_seed` sampling. Src: environ.py, attn.py, v41f_projections.py, tl/random_sampling.py, csrc/engine/prepare_sample.cpp.
- `07-sampler.html`: logits to tokens, fused sampling, top-k via DeepSelect, logprobs. Src: me/layers/{sampler,sampler_utils}.py, tl/{sampler,fused_sample}.py, me/sampling_inputs.py.
- `08-structured-outputs.html`: xgrammar compile pool, matcher, bitmask on device. Src: deepinfer/structure_output/, tl/structure_output.py.
- `09-low-precision.html`: FP8 blocks with ue8m0 scales, MXFP4 experts, FP4 KV. Src: config.py checks, me/layers/linear.py, v4/{utils,containers,mlp}.py.

`kernels-tutorial/`
- `00-index.html`: which library runs which part of the model. Src: vendor/*/README.md.
- `01-tilelang-in-deepinfer.html`: `ops.py` backend dispatch, lazy JIT, a walk through `swa_index` and `store_kv_cache`. Src: tl/{ops,lazy,swa_index,store_kv_cache}.py, tl/cuda/.
- `02-flashmla-sparse.html`: Src: vendor/FlashMLA, attention_backend.py.
- `03-deepgemm-fp8-fp4-mega-moe.html`: Src: vendor/DeepGEMM, v4/mlp.py `_grouped_gemm`.
- `04-deepep-and-userbuffer.html`: Src: vendor/DeepEP, parallel_utils/{userbuffer,cp}.py.
- `05-deepselect-topk.html`: Src: vendor/DeepSelect (docs/DeepSelect-deep-dive.md), index_attn.py, sampler_utils.py.

## Order to write
1. `_src/` setup, terms dictionary, README skeleton. 2. arch-overview, then getting-started 01-02. 3. deepseek-from-zero 01-09. 4. architecture hub and 01-07. 5. feature deep dives 01-09. 6. kernels-tutorial. 7. getting-started 03, then fill README.

## Decisions (from your answers)
- Language: English.
- Depth: every page gets an in-browser toy model / step-through, as in qwen3-from-zero.
- Real dimensions: fetch the DeepSeek-V4.1-Flash `config.json` from Hugging Face (config only, no weights).
- Shared assets: copy `terms/` scripts and the runtime into this `_src/`; pages stay standalone via `pack.mjs`.
- Keep `07-production-system`.
- Add `deepinfer-architecture/08-deepinfer-vs-vllm.html`.

- Output location: /home/wangh/src/myvllm/codedocs/deepinfer/ (not myDeepInfer/codedocs). Code citations still point at the DeepInfer repo, commit cdd32f0.
- Scope: NVIDIA GPUs and CUDA only. No Ascend page; Ascend/NPU code paths (npu_ops/, tl/asc/, *-Ascend vendors) are left out of all pages.

## Estimate
38 pages (README 1 + getting-started 3 + overview 1 + architecture 9 + from-zero 9 + features 9 + kernels 6). The vLLM set has about 45.

## Final consistency review (started 2026-12-24)

Findings log: `_src/REVIEW.md` (one entry per issue: page, anchor, what was wrong, fix, evidence; "Needs a decision" at the end).

Checklist (keep current):
- [x] 1a. Shared facts: commit, HF revisions, model numbers, totals, KV/state bytes, FP4/index/FP8 key bytes, window/top-512 — consistent; ds-01 revisions added (REVIEW 1.1), ds-04 attention total reconciled (1.4)
- [x] 1b. Rerun `data/whole_model_numbers.py`; compare with pages — output byte-identical to stored JSON; checks_passed true
- [x] 1c. Running prompt (request "1", 41 tokens, ":" at 40) agrees everywhere — consistent; gs-01 prompt citation :72-77 (1.3)
- [x] 1d. Grep stale values: E8M0 vs E4M3 for FP4 KV scales, other totals/KV sizes/layer or expert counts, "V4" for "V4.1" — no E8M0 stragglers; "V4 model" in InputMetadataV4 card fixed (1.5); ft-09 changelog note removed (1.2)
- [x] 2. ds-02 vs di-06: image placeholder embedding rows (read the merge code; make both pages agree) — di-06 changed to "sentinel rows are zeros" (REVIEW 2.1)
- [x] 3a. Uniqueness tags agree with di-08 #only-deepinfer (features, architecture, kernels, arch-overview, from-zero, README) — ft-01, ft-09, di-08 formats row, di-01 NUMA fixed (3.1-3.3, 3.9)
- [x] 3b. SM100/SM120/Hopper statements agree (di-08 #sm100, kn-00, gs-03, gs-01) — consistent; gs-01 sm_100a glossary aligned (4.5)
- [x] 3c. Env vars, flags, defaults quoted on several pages agree with each other and the code — gs-02 ZOS default, ft-02 compact mode (3.5, 3.6)
- [x] 3d. Numbering, prev/next chains, "In one screen" lists match sections — prev/next chain, 4 wrong § numbers, README track numbers (3.7, 3.8, 3.10)
- [x] 4. Glossary vs dict.cjs; same term defined alike; no duplicate dict entries; "More" targets best page — sentinel id, 8 misapplied hover cards, top-k text, 20 More links (4.1-4.5)
- [x] 5. README index lists every page with an accurate one-liner; no "coming soon"/placeholder text anywhere — di-08 and ds-02 one-liners, no placeholders (5.1, 5.2); NPU sentence removed (3.11)
- [x] 6. Full build: check-facts, linkcheck, render-check pass; re-anchor moved myvllm citations; no external scripts/iframes/remote assets — see final numbers below

Final build (2026-12-24): build ok; check-facts 38 sources, 3717 citations (199 in myvllm), 0 problems; linkcheck 38 pages,
3248 local links (254 anchors into 21 vLLM pages), 0 broken; render-check 38/38 clean; no external scripts, iframes or
remote assets in the 38 built pages. Open items: REVIEW.md "Needs a decision" (4).
