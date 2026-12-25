# Plan: more vLLM inference deep dives

Agreed 2026-11-30. All nine items shipped by 2026-12-01. Quantization was added on 2026-12-04 as deep dive 15; the series now has 15 deep dives. Sources are `codedocs/_src/<name>.src.html`; edit those directly (the one-off generator scripts lived in a session scratchpad).
Code baseline: commit `b2c69fecae` (`/home/wangh/src/myvllm/vllm`).

| # | Topic | Becomes | Status |
|---|---|---|---|
| 1 | Speculative decoding | deep dive 7, `vllm-inference/14-speculative-decoding.html` | done 2026-11-30 (source `speculative-decoding.src.html`, generator kept in the session scratchpad) |
| 2 | The sampler (temperature, penalties, top-k/top-p, Gumbel, logprobs, prompt logprobs, min_tokens) | deep dive 8, `vllm-inference/07-sampling.html` | done 2026-12-01 (source `sampling.src.html`) |
| 3 | Structured output, and in general how CPU and GPU work is scheduled to keep the GPU busy (async scheduling, bitmask on CPU while GPU runs, async output copy, batch queue) | deep dive 9, `vllm-inference/06-cpu-gpu-overlap.html` | done 2026-12-01 |
| 4 | Compiler fusion passes (`vllm/compilation/passes/`) | deep dive 10, `vllm-inference/11-fusion-passes.html` | done 2026-12-01 |
| 5 | How the MoE kernel is chosen (`fused_moe/oracle/`, `modular_kernel.py`, prepare / experts / finalize) | new §6 "Which kernel runs the experts" + walks M6–M8 in deep dive 4 (`moe-vs-dense`) | done 2026-12-01 |
| 6 | KV offloading (`v1/kv_offload/`, `v1/simple_kv_offload/`) | deep dive 11 in two parts: 11A `vllm-inference/08-kv-offloading-simple.html` (SimpleCPUOffloadConnector), 11B `vllm-inference/09-kv-offloading.html` (OffloadingConnector) | done 2026-12-01; split into parts A and B 2026-12-04 (sources `kv-offloading-simple.src.html`, `kv-offloading.src.html`) |
| 7 | Pooling and embedding models (`v1/pool`, `worker/gpu/pool`) | deep dive 12, `vllm-inference/17-pooling.html` | done 2026-12-01 |
| 8 | Start-up path (load weights → profile → size KV cache → compile → capture → warm-up) | deep dive 13, `vllm-inference/02-startup.html` | done 2026-12-01 |
| 9 | LoRA serving (`vllm/lora/`, `num_active_loras` in graph dispatch) | deep dive 14, `vllm-inference/16-lora.html` | done 2026-12-01 |
| 10 | Quantization (`layers/quantization/`, `kernels/linear/`, FP8 / INT4 / FP4 formats, kernel choice per GPU, FP8 KV cache) | deep dive 15, `vllm-inference/10-quantization.html` | done 2026-12-04 (source `quantization.src.html`; report `QUANT-REPORT.md`) |

Not in this round (from the review, may come later): multimodal encoder scheduling, front-end
request path (input/output processor, stop strings, parallel sampling, aborts), metrics, sleep mode,
HiSparse, Mamba runtime state.

## How each page is built (same as deep dives 1–6)

- Source in `codedocs/_src/<name>.src.html`, built with
  `node ~/.claude/skills/html-design/runtime/pack.mjs <src> --root /home/wangh/src/myvllm -o ../vllm-inference/<name>.html`.
- Check with `render-check.mjs` (run from `~/.cache/html-design-tools`) and look at screenshots.
- Reuse the running example: requests A (12-token prompt), B, C; step 3 = 8 tokens; block_size 4;
  Llama-3-8B shapes; H100 numbers.
- Every page: overview, ELI5 where hard, diagrams + sequence charts, animations, real code with pins,
  line-by-line code walks with `bubble` (generator `scratchpad/walks/lib.cjs` style), git-history bugs
  with issue + commit-diff links, references from the web, glossary, read-the-code list.
- Hover cards: add new terms to `terms/dict.cjs`, register the page in `terms/apply.cjs` (DIR map), then run `node terms/apply.cjs --write` (without --write it only reports). It is idempotent, and it refreshes every script-made card from the dictionary, so changing a card text or its More link updates all pages.
- Deep dive 11 has two parts, 11A and 11B (kickers "deep dive 11A of 15", "11B of 15"); the series count stays 15. Page-nav: 10 → 11A → 11B → 12. A further split of one topic should follow the same pattern instead of renumbering.
- Each new deep dive: bump every page's kicker ("deep dive N of M"), the hub's "… deep dives follow" count, both hub reading lists, and the previous page's page-nav.
- Link the new page from the hub (`vllm-inference.src.html`) and the related deep dives; keep terms
  consistent with the hub's "Same thing, different names" table.
