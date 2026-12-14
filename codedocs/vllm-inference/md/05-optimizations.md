# 05 · The Optimized Way

**Goal:** now that you know the basic loop (chapters 01–04), see the techniques
that make it *fast*. Each optimization attacks a specific bottleneck at a specific
stage. This is the first half of "the next step" the learning path promised.

## Where each optimization acts

```mermaid
flowchart LR
    subgraph SCHEDULE["Scheduler stage"]
        CB["Continuous batching"]
        CP["Chunked prefill"]
    end
    subgraph MEMORY["Memory stage"]
        PC["Prefix caching"]
        QKV["KV-cache quantization"]
    end
    subgraph KERNEL["Kernel / compile stage"]
        CG["CUDA graphs"]
        TC["torch.compile"]
        QW["Weight quantization"]
    end
    subgraph DECODE["Decode-strategy stage"]
        SD["Speculative decoding"]
    end

    CB --> PC --> CG --> SD
```

## 1. Continuous batching & chunked prefill (recap)

Covered in [chapter 02](02-scheduling-continuous-batching.md). The single most
important throughput win: no phase separation, one shared token budget, prefill
chunks and decodes mixed in every batch. Everything below stacks on top of it.

## 2. CUDA graphs — eliminate launch overhead

Decode steps launch hundreds of tiny kernels; Python/CUDA launch overhead can
dominate when each kernel is short. A **CUDA graph** records the whole sequence of
launches once and replays it as a single unit for a fixed batch shape.

```mermaid
flowchart TD
    WU["capture_model()<br/>gpu_model_runner.py:6792"] --> DR["_dummy_run() at each<br/>captured batch size<br/>gpu_model_runner.py:5817"]
    DR --> CAP["CUDAGraphWrapper.__call__ captures<br/>on first call, replays after<br/>compilation/cuda_graph.py:233"]
    RUN(["runtime step"]) --> DISP["CudagraphDispatcher<br/>cudagraph_dispatcher.py:15<br/>pick FULL / PIECEWISE / NONE + batch key"]
    DISP -->|match| REPLAY["replay captured graph"]
    DISP -->|no match| EAGER["run eagerly"]
```

- **Capture** happens at warmup: `capture_model` (`gpu_model_runner.py:6792`) runs
  `_dummy_run` (`gpu_model_runner.py:5817`) at each configured batch size.
- **Dispatch** at runtime: `CudagraphDispatcher`
  (`vllm/v1/cudagraph_dispatcher.py:15`) is the single source of truth for whether
  a step's shape has a replayable graph and which mode applies.
- **Replay**: `CUDAGraphWrapper` (`vllm/compilation/cuda_graph.py:145`, `__call__`
  at `:233`) captures on first call and replays thereafter.
- **FULL vs PIECEWISE**: a *full* graph captures the entire forward; *piecewise*
  captures per-subgraph so attention (whose shape varies) stays outside the graph
  while the rest is captured. See `vllm/compilation/piecewise_backend.py`.

## 3. torch.compile — fuse and specialize

vLLM compiles the model with a custom backend (`vllm/compilation/`) to fuse
elementwise ops, specialize kernels, and cooperate with piecewise CUDA-graph
capture. Optimization levels trade compile time for runtime speed. This is mostly
transparent to the inference loop but sits between the model definition and the
kernels.

## 4. Prefix caching (recap)

Covered in [chapter 03](03-kv-cache-paged-attention.md): shared prompt prefixes
are hashed per block and reused across requests, so a system prompt or few-shot
preamble is computed once. Gated in `KVCacheManager` / `BlockPool`.

## 5. Speculative decoding — more tokens per step

Decode is bandwidth-bound: one forward pass emits one token but reads the whole
KV cache. Speculative decoding amortizes that pass by **proposing several tokens
cheaply, then verifying them in one target-model forward**.

```mermaid
flowchart LR
    S(["decode step"]) --> P["Proposer suggests<br/>k draft tokens<br/>vllm/v1/spec_decode/*"]
    P --> V["Target model verifies<br/>all k in ONE forward"]
    V --> R["RejectionSampler accepts a prefix,<br/>resamples the first mismatch<br/>vllm/v1/sample/rejection_sampler.py"]
    R -->|"accepted n≤k"| S
```

Proposer strategies (`vllm/v1/spec_decode/`):

- `ngram_proposer.py` / `ngram_proposer_gpu.py` — copy likely continuations from
  the prompt/history (no draft model).
- `eagle.py` — EAGLE: a lightweight draft head predicting the target's next
  features.
- `medusa.py` — Medusa: multiple decoding heads.
- `draft_model.py` — a separate small draft model.
- `llm_base_proposer.py` — shared base plumbing.

Acceptance is exact: `RejectionSampler`
(`vllm/v1/sample/rejection_sampler.py`) guarantees the output distribution matches
the target model, so quality is unchanged — only speed improves when guesses hit.

## 6. Quantization — smaller weights, smaller KV

Lower-precision weights (and optionally KV cache) shrink memory and boost
bandwidth-bound decode.

- Registry & API: `vllm/model_executor/layers/quantization/__init__.py`
  (`QUANTIZATION_METHODS`) and `base_config.py` (`QuantizationConfig`,
  `QuantizeMethodBase`).
- Schemes: `fp8.py`, `auto_awq.py`, `auto_gptq.py`, `compressed_tensors/`,
  `bitsandbytes.py`, `modelopt.py`, `mxfp4.py`.
- **KV-cache quantization**: `quantization/kv_cache.py` — store K/V in FP8/NVFP4
  to fit more tokens per block (wired via `_init_kv_cache_quant` in the attention
  module).
- Quant methods plug into `LinearMethodBase` from
  `vllm/model_executor/layers/linear.py`, so a quantized linear is a drop-in for
  the sharded linears you'll meet in [chapter 06](06-distributed.md).

## Read these files, in this order

1. `vllm/v1/cudagraph_dispatcher.py:15` — runtime graph mode selection (small, clarifying).
2. `vllm/compilation/cuda_graph.py:145` — `CUDAGraphWrapper` capture/replay.
3. `vllm/v1/worker/gpu_model_runner.py:6792` — `capture_model`: what gets captured, when.
4. `vllm/v1/spec_decode/eagle.py` + `vllm/v1/spec_decode/llm_base_proposer.py` — a proposer end to end.
5. `vllm/v1/sample/rejection_sampler.py` — how proposals are verified exactly.
6. `vllm/model_executor/layers/quantization/base_config.py` — the quantization hook.

## Cross-references

- [`docs/design/cuda_graphs.md`](../../docs/design/cuda_graphs.md) and
  [`docs/design/optimization_levels.md`](../../docs/design/optimization_levels.md)
  — CUDA-graph modes and the optimization-level knobs.
- [`docs/design/torch_compile.md`](../../docs/design/torch_compile.md) — the
  compile pipeline.

---

Prev ← [04 · Prefill, decode, attention & sampling](04-prefill-decode-attention.md)
· Next → [06 · The distributed way](06-distributed.md)
