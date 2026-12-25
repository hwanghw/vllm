# Final consistency review: findings log

Started 2026-12-24. DeepInfer at `cdd32f0` (read-only), vLLM from the myvllm checkout (`6a8fa26`, being edited).
One entry per issue: page, anchor, what was wrong, the fix, the evidence. Line numbers are `.src.html` lines at the
time of the fix. Progress checklist: `PLAN.md`, "Final consistency review".

## 1. Shared facts

### 1.0 What was checked and found consistent (no entry needed)
- `data/whole_model_numbers.py` rerun on the 1017 config + tensor list: output byte-identical to the stored
  `whole_model_numbers.json`, `checks_passed: true`. Totals on the pages match it: 763,205,315,794 params;
  backbone 551,880,835,184 (552B); Engram tables 196,613,849,600 (196B); decode 16,130,588,784; prefill 7,895,563,064;
  890 B/token global KV (10,324 unshared); SWA ring 3,269,376 + compressor 208,896 = 3,478,272 (slot 3,478,464);
  KV block 113,920 → 114,048; keys 288 / 68 / 528 B.
- Commit: every page's `code-base` meta and every "code as of" line says `cdd32f0` (38 pages).
- FP4 compressed-KV scales: every mention says E4M3 per 16 (or names no format); E8M0/ue8m0 mentions are for
  weights, MXFP4 experts, Engram rows, window KV and index keys. Code: `tilelang_ops/cache_common.py:104-112`
  (`V41_FP4_FORMAT`, `elements_per_sf=16`, `sf_format="e4m3"`); window `V41_FORMAT` :95-103 (32 per ue8m0 scale).

### 1.1 ds-01 `#checkpoint`: Hub revisions missing from the checkpoint table
- What was wrong: the table of V4.1-Flash checkpoints gave dates only; the revision ids the series reads (1017 at
  `08c8657`, 1214 at `1589eba`) appear nowhere on the from-zero track, while README and arch-overview cite `08c8657`.
- Fix: added "Revision `08c8657`, the one this series reads" to the 1017 row and "(revision `1589eba`)" to the 1214 row.
- Evidence: `_src/data/SOURCE.md` (1017 revision `08c8657f…`; 1214 revision `1589ebaa…`; configs byte-identical).

### 1.2 ft-09 `#fp4-kv`: a changelog note in reader-facing text
- What was wrong: an info note said "DeepSeek page 09's glossary entry for E8M0 used to say …": history of the docs
  themselves, meaningless to a reader of the current pages.
- Fix: rewrote it as a plain warning that compressed keys (E4M3 per 16) and index keys (ue8m0 per 32) use different
  scales of the same byte size.
- Evidence: `tilelang_ops/cache_common.py:104-112` (`V41_FP4_FORMAT`), :113-120 (`FP4_INDEX_KV_FORMAT`, ue8m0, 32).

### 1.3 gs-01 `#output`: running-prompt citation range
- What was wrong: `examples/_prompts.py:72-76`; every other page cites the prompt as `:72-77` (the whole tuple).
- Fix: `:72-77`.
- Evidence: `examples/_prompts.py:72-77` is the second `test_data` tuple (request "1"), closing `),` on line 77.

## 2. Image placeholder rows (ds-02 vs di-06)

### 2.1 di-06 `#merge`: "garbage rows" was wrong; ds-02 was right
- What was wrong: di-06's lead said the token-embedding lookup "gives garbage rows for the sentinel ids" before
  `replace_input_embeds()` overwrites them; ds-02 (`#embedding` section, pin on deepseek.py:160 and the prose after it) says
  the placeholder ids embed to zero.
- Fix: di-06 lead now says the sentinel rows come back as zeros because the lookup returns 0 for any id outside the
  table, with both citations; the "Lookup" pin on the `get_input_embeddings` code adds "sentinel rows are zeros".
  ds-02 unchanged.
- Evidence: `deepinfer/model_executor/models/deepseek.py:160` (docstring: ids out of range, negative or ≥ vocab_size
  VL sentinel tokens, get zero vectors); `embed_tokens` is a `VocabParallelEmbedding` whose forward is
  `gather(self.weight, input_)` (`layers/vocab_parallel_embedding.py:22-24`); `tilelang_ops/gather.py:39`
  ("y[i] = x[index[i]] if index[i] in [0, n) else 0"); sentinels are `[vocab_size, vocab_size + NUM_SPECIAL)`
  (`deepseek_vl.py:176-179`).

### 1.4 ds-04 `#attn-real`: attention total vs ds-09, and a wrong hover card
- What was wrong: "All 40 layers 5,064,622,080" while ds-09 `#weights` and ft-09 say 5,064,696,320, with no
  reconciliation; and the "(+ two norm weights and 64 sink logits)" note carried the vocabulary **Logits** hover card.
- Fix: the note now reads "(+ 1,856 more: two norm weights, 1,280 + 512, and 64 sink values)"; the 40-layer row adds
  "(5,064,696,320 with the norms and sinks, the figure on page 09)" with a link to ds-09 `#weights`.
- Evidence: `whole_model_numbers.json` `params_by_group.attention` = 5,064,696,320 = 40 × (126,615,552 + 1,280 + 512 + 64).

### 1.5 di-04 glossary / dict `InputMetadataV4`: "the V4 model"
- What was wrong: "one forward pass of the V4 model" (V4.1 meant; V4 is only the class-name family).
- Fix: "of the model (V4 names the model family; V4.1-Flash uses it)" in dict.cjs and the di-04 glossary; the cards on
  di-04 and di-08 are refreshed by apply.cjs.
- Evidence: config `model_type` deepseek_v41; `InputMetadataV4` serves the V4.1 model (`deepinfer/model_executor/input_metadata/`).

## 3. Cross-page claims

### 3.1 ft-01 `#vllm`: understated vLLM (uniqueness vs di-08)
- What was wrong: said vLLM's adaptive verification "fits a cost model … vLLM fits the KV-read cost explicitly", omitting
  that it also spends the budget by DSpark confidences. di-08 `#u-varlen` tags the feature "In both, done differently".
- Fix: added the confidence step with its citation, "decides on the GPU", and "Both use the drafter's confidences, so this
  is one idea done two ways, not a DeepInfer-only feature". Citation `:169` → `:168-175` (whole `fit_verify_cost_model` head).
- Evidence: `myvllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:133-156` (`assign_draft_token_budget`:
  "Every (request, step) slot is scored by its survival probability, the running product of that request's per-position
  confidences"), :168-175 (`fit_verify_cost_model`), re-read 2026-12-24.

### 3.2 ft-09 `#vllm` and di-08 `#formats-row`: vLLM's V4.1 KV formats
- What was wrong: ft-09 said "vLLM's KV cache can be FP8, with one scale per layer or per KV head … DeepInfer … stores its
  compressed KV in FP4", implying FP4 compressed KV is DeepInfer-only. di-08's formats row said nothing on KV.
- Fix: ft-09 now says the myvllm tree has the same records for V4.1 (`fp8_ds_mla` 528 B; `nvfp4_ds_mla` = 288-byte FP4 key,
  256 B E2M1 + 32 E4M3), and that an unspecific `--kv-cache-dtype` resolves to `nvfp4_ds_mla` with the fused FlashMLA
  kernel. di-08 vLLM cell adds "For V4.1 KV, the same 528-byte FP8 and 288-byte FP4 records".
- Evidence: `myvllm/vllm/models/deepseek_v41/attention.py:611-617` (`swa_bytes_per_token = 528`, comment "nvfp4_ds_mla keeps
  the MXFP8 sliding-window record and stores the compressed cache as NVFP4 (256 B of e2m1 pairs + 32 e4m3 scales)",
  `compressed_bytes_per_token = 288`); `myvllm/vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:245-248`.

### 3.3 di-08 `#formats-row`: vLLM quantization method count
- What was wrong: "39 methods"; the current `QuantizationMethods` literal has 36 (myvllm is being edited).
- Fix: "36 methods". Evidence: `myvllm/vllm/model_executor/layers/quantization/__init__.py:15-55` (36 string entries).

### 3.4 Changelog sentences about the docs themselves (5 places)
- What was wrong: reader-facing text describing earlier versions of the pages: ft-02 `#vllm` ("An earlier version of this
  section said vLLM had no counterpart; it does."), ft-05 `#vllm` ("… did not say that vLLM uses the mirror split."),
  di-08 `#u-varlen` cell ("The earlier version of this page said vLLM used only a cost model."), di-08 `#window-state`
  ("An earlier version of this row left vLLM's replay out."), di-08 Attention row ("An earlier version of this row did not
  say vLLM runs the same kernel on SM100."). Plus ft-09 (1.2).
- Fix: removed; the current statements stand on their own. Evidence: grep "earlier version" now finds nothing.

### 3.5 gs-02 `#env`: ZOS default
- What was wrong: `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` default "1 for NORMAL engines"; arch-overview, ft-03 and dict say
  NORMAL and COMPLETION.
- Fix: "1 for NORMAL and COMPLETION engines, 0 for PROMPT (set by `EngineArgs`)".
- Evidence: `deepinfer/engine/engine_type.py:16-17` (`self in (EngineType.NORMAL, EngineType.COMPLETION)`),
  `deepinfer/engine/arg_utils.py:51-55` (`os.environ.setdefault(...)`), `deepinfer/environ.py:199` (bool, default off).

### 3.6 ft-02 "In one screen": bounded replay "at every prefill"
- What was wrong: "Where it applies: the decoder half at every prefill, in the repo" – reads as always on; di-08
  `#u-swa-replay`, ds-06 and the ft-02 settings table say it is off by default.
- Fix: "… at every prefill when `compact` mode is on (off by default), in the repo".
- Evidence: `deepinfer/environ.py:207` (`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` default "off").

### 3.7 Reading-order chain (prev/next) did not follow README `#order`
- What was wrong: README `#order` says "Each page also ends with a link to the next" in the order tour → getting started →
  architecture 00–08 → from zero 01–09 → features 01–09 → kernels 00–05, but: di-00 had no Previous; di-08 had no Next;
  ds-01's Previous was arch-overview; ds-09's Next was the hub (di-00); ft-01's Previous was di-08; kn-05's Next looped
  back to di-08.
- Fix: di-00 Previous → gs-03; di-08 adds Next → ds-01 (hub link kept); ds-01 Previous → di-08; ds-09 Next → ft-01;
  ft-01 Previous → ds-09; kn-05 ends with "Last page of the reading order; for the whole picture again: DeepInfer vs vLLM".
- Evidence: README `#order` list; page-nav of all 37 pages extracted and compared after the fix (one linear chain).

### 3.8 Section numbers (§) that point at the wrong section
- ds-02 "In one screen": "Gate … (§6)" but Gate is the 7th section (`#fetch` §6 had no item). Fix: added a "Fetch … (§6)"
  item linking `#fetch`, Gate → §7.
- di-04 "In one screen": "Sample this step … (§5)" but §5 is the graph toy; sampling is §6 `#sampling-and-post`. Fix: §6,
  linked.
- kn-04 "In one screen": "(§7)" linking `#vllm`, which is §8. Fix: §8.
- ds-04: source section comments were stale after the MLA insertion (two "3"s); renumbered 1–9 to match the h2 order
  (no visible change; the page's own § links were already right).
- Evidence: every `<a href="…#id">§N</a>` on all pages checked against the h2 order of the target page (script in the
  scratchpad); 0 mismatches after the fix. Unlinked § lists in "In one screen" boxes checked by eye against the h2 lists.

## 4. Glossary and hover terms

### 4.1 di-06 glossary "sentinel id" vs dict "Image sentinel ids"
- What was wrong: glossary said sentinel ids are "vocab + 0 … + 4"; the dict and the di-06 example say the token list
  uses vocab + 2 (IMAGE) for the first image position and vocab + 1 (PAD) for the rest.
- Fix: glossary now gives +2 / +1, says offsets 0–4 are reserved, and that START/NEWLINE/END live only in `mm_token_type`.
- Evidence: `deepinfer/multimodal_tokens.py:17-28` (`ImageTokenOffset` 0–4), `csrc/engine/scheduler.hpp:259-294`
  (images are `MM_TOKEN_IMAGE + MM_TOKEN_IMAGE_PAD*N` in token_ids), `vision_encoder/vl_aligner.py:103-111`
  (replacement keyed on `mm_token_type`).

### 4.2 Hover cards attached to the wrong sense of a word (apply.cjs first-match)
- di-06 `#overview`: "decode the JPEG" had the LLM **Decode** card → reworded "decompress the JPEG", card removed.
- ds-02 `#compress-vocab`: "Tokens that decode to the same text" had **Decode** → "Tokens whose text is the same".
- ds-07 `#router` why-box: "all 384 logits" (router scores) had the vocabulary **Logits** card → "all 384 raw scores".
- ds-04 `#attn-real`: "64 sink logits" had **Logits** (see 1.4).
- di-08 `#coverage`: "No LoRA" (adapters) had **Low-rank projection**, whose text says it has nothing to do with LoRA
  fine-tuning → card removed; the entry gets `notPages: [DI8]` (every LoRA on di-08 means adapters).
- gs-03 `#which-tool` ELI5: "the wheels spin on rollers" (a car) had the Python **Wheel** card → removed; entry gets
  `notPages: [GS3]`.
- **top-k / top-p** was defined only as sampling, but its first match on 13 pages is the indexer's top-512, the router's
  top-6, a toy's k or DeepSelect in general. Fix: the dict text now defines top-k generally, keeps the sampler order, and
  says the indexer and router use the same word for the best k keys / experts (refreshed on every page).
- Evidence: every script-made card listed with 70 characters of context (scratchpad `tips.py`) and read.

### 4.3 dict.cjs "More" links pointed at the overview instead of the detail page
- Changed (old → new): CUDA graph arch-overview#model-runner → di-04#cuda-graphs; Prefill, Decode, prompt_run
  arch-overview#scheduler → di-00#step-type; Chunked prefill arch-overview#sched-prefill → di-02#prefill-pass;
  KV cache arch-overview#inference → di-03#block-layout; DP, EP arch-overview#processes → di-01#attention-dp-moe-ep;
  LLMEngine arch-overview#engine → di-02#engine-step; Engine type arch-overview#left-out → di-02#engine-types;
  Draft tokens arch-overview#inference → ds-08#block; DSpark arch-overview#inference → ds-08#why;
  max_num_seqs gs-02#launch-flags → gs-02#llm (the defaults table).
- Added where there was none: Speculative decoding → ds-08#why; MTP → ft-01#why-varlen; TileKernels → kn-00#libraries;
  JIT → di-05#lazy-jit; max_num_batched_tokens, max_model_len, gpu_memory_utilization → gs-02#llm.
- Left without More on purpose: generic hardware/ML terms (HBM, SM, GEMM, bf16, NCCL, gloo, RDMA, Logits, RMSNorm, EOS,
  TP, Wheel …) that no page explains further.

### 4.4 Checked, no change needed
- 18 terms are defined in more than one page glossary; none contradict each other or dict.cjs after 4.1 (e.g. KV block,
  state slot, ZOS, placeholder step, decode curve, bounded replay, C2/C1, attention sink, radix select).
- No duplicate or near-duplicate dict entries: no match string belongs to two entries; overlapping pairs (Compress ratio /
  C1–C2, State cache / State slot, JIT / Lazy JIT / DeepJIT, Speculative decoding / DSpark / Draft tokens / MTP) define
  different things.
- gs-01 glossary `sm_100a` ("runs on no other GPU family") vs di-08 ("runs only on compute capability 10.0"): see 4.5.

### 4.5 gs-01 glossary `sm_100a`
- What was wrong: "runs on no other GPU family" – suggests it runs on the whole SM10x family; arch-specific `a` targets run
  only on the exact compute capability (di-08 glossary, kn-00 `#arch-flags`: "the code runs only on that exact compute
  capability"). That is why FlashMLA and DeepSelect build `sm_103a` separately.
- Fix: "runs only on compute capability 10.0. `sm_103a` is the same for 10.3 (B300), so the wheels build both."
- Evidence: `vendor/FlashMLA/setup.py:26-29` (arch-specific `sm_100a`/`sm_103a` instead of family `sm_100f`),
  `vendor/DeepSelect/setup.py:131-136` ("Compile sm100 and sm103 separately").

- Follow-up after the first rebuild: with the "all 384 logits" card gone, apply.cjs moved **Logits** to "flattens big
  logits" (router logits again). Fix: `notPages: [DS7]` on the Logits entry and the card unwrapped; every "logits" on
  ds-07 is the router's.

### 3.9 di-01 `#binding`: vLLM NUMA note contradicted di-08
- What was wrong: the "How vLLM does this" note said only that the vLLM pages describe no CPU-affinity step ("no exact
  counterpart, recorded as such for page 08"), while di-08 `#u-numa` tags NUMA binding "Also in vLLM" (`numa_bind`).
- Fix: the note now says vLLM's code has the same step (`numa_bind`, automatic when the host allows it; DeepInfer always
  binds), cites `myvllm/vllm/config/parallel.py:519-536`, links di-08 `#u-numa`, and keeps the pointer to the nearest vLLM
  page. The meta remark "recorded as such for page 08" is gone.
- Evidence: `myvllm/vllm/config/parallel.py:519-536` (`numa_bind: bool | None = None`, "Workers are pinned to their GPU's
  NUMA-local CPUs … If None (default), vLLM binds only when the environment supports it"), re-read 2026-12-24.

### 3.10 README "In one screen" and "Where to start": § numbers vs track numbers
- What was wrong: README headings are "Track 1 · Getting started" … "Track 6 · Kernels", but the links said "§1"–"§6" in
  h2 order mixed with track order: "Architecture tour (§1)" linked `#start` (Where to start), "Getting started (§2)" is
  Track 1, while §3–§6 happened to match Tracks 3–6.
- Fix: all seven links now say "Track N" and point at the track heading ("Architecture tour (Track 2)" → `#overview-track`).
- Evidence: README h2 list: `#start`, `#getting-started` (Track 1), `#overview-track` (Track 2), `#architecture` (Track 3) ….

### 3.11 di-03 `#how-many-blocks`: an Ascend code path in an NVIDIA-only doc set
- What was wrong: "The NPU path adds a MIN all-reduce over 1 GiB pages; CUDA does not." The scope (README `#conventions`,
  PLAN decisions) leaves Ascend/NPU paths out.
- Fix: sentence removed (the CUDA behaviour before it is unchanged).

## 5. README index and placeholders

### 5.1 One-liners
- All 37 pages of `pages.cjs` are in the README track tables (generated from `pages.cjs` DESC) and in `#order`.
- di-08 one-liner listed only the topic-by-topic comparison. Fix: adds "what only DeepInfer has (19 candidates checked
  against the myvllm tree), and why it targets SM100 only, with a GPU picker" (sections `#only-deepinfer`, `#sm100`,
  `#gpu-picker`).
- ds-02 one-liner "2- to 4-gram hash tables of 384 million rows each" read as 384 M rows per table; the 384,006,168 and
  384,016,682 are per Engram layer (24 tables each). Fix: "hashed 2- to 4-gram tables of about 384 million rows per layer";
  dict "Engram" card likewise ("per Engram layer"). Evidence: config `engram_num_embeddings`; ds-02 `#hash`.
- Others read against their pages: accurate.

### 5.2 Placeholders
- grep for "coming soon", "planned", TODO/TBD/FIXME, lorem over sources and built pages: none in reader-facing text
  (only the `pages.cjs` comment explaining the `planned` status, and toy-variable names).

## 6. Build and self-containment
- `node _src/scripts/build.mjs`: build ok; check-facts 38 sources, 3717 citations (199 in myvllm), 0 problems; linkcheck
  38 pages, 3248 local links (254 anchors into 21 vLLM-codedocs pages), 0 broken; render-check 38/38 with no problems
  (same numbers on the final rebuild).
- No myvllm citation or vLLM-page anchor needed re-anchoring in this pass: every one still resolved (myvllm is being edited
  in another session, so the ones this review added were re-read on 2026-12-24).
- Built pages: no `<script src=`, no `<iframe`, no remote `src`/`href` on link, img or script (code links to GitHub at
  `cdd32f0` and the vLLM-codedocs links are ordinary `<a>` links).
- Remaining build warnings are style warnings from pack (long sentences/paragraphs, wide flows on phones, pages without
  an animation); none is a fact or link problem and they were present before this review.

## Needs a decision

1. **di-00 "page 02 §1" for `scheduler.schedule()`.** The di-00 call-table row "Vote, pick requests, reserve blocks,
   build SequenceMetadata" links di-02 §1 `#engine-step` (the step that calls the scheduler, with an overview of all of
   it). The pieces themselves are §3 `#dp-vote`, §4–5 the two passes and §6 `#schedule-output`. Either target is
   defensible; not changed.
2. **Reading-order chain.** This review made the prev/next links one line in the README `#order` order (tour → getting
   started → architecture → from zero → features → kernels). The architecture hub (di-00) previously had no Previous and
   the from-zero track used to start from the tour. If the from-zero track is meant as a second entry point straight from
   the tour, ds-01's Previous could go back to the tour; I followed the README text.
3. **"State cache (compressor)" dict entry** could add that it lives in the state slot (di-03 `#state-slots`), to match the
   di-03 glossary; wording choice only.
4. **pack style warnings** (long sentences on most pages, wide doc-flows on gs-01/gs-03/README/ds-01, no doc-anim on
   di-08, README, kn-00, ft-09): a style pass, not a consistency issue; out of scope for this review.

## Decisions taken (2026-12-24, user: "follow your recommendation")

1. di-00 `scheduler.schedule()` row now links page 02 §3–§6 (`#dp-vote`), where the pieces are explained.
2. ds-01 Previous stays di-08: one prev/next chain that follows the README reading order.
3. "State cache (compressor)" card now says it lives in the request's state slot next to the SWA ring (208,896 of 3,478,272 B; di-03 table).
4. Style warnings (long sentences, wide diagrams, no animation on the index) left as they are.
