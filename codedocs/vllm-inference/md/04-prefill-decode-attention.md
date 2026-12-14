# 04 · Prefill, Decode, Attention & Sampling

**Goal:** open up one `execute_model` call. See how the runner flattens a mixed
batch into tensors, how attention reads/writes the paged KV cache, how **prefill**
and **decode** differ only in *shape*, and how logits become the next tokens.

## Where this runs

Everything here is inside a **GPU worker** process, in the `GPUModelRunner`
(`vllm/v1/worker/gpu_model_runner.py`). The worker received a `SchedulerOutput`
(chapter 02) and must turn it into a forward pass.

```mermaid
flowchart TD
    SO["SchedulerOutput<br/>(from EngineCore)"] --> US["_update_states()<br/>gpu_model_runner.py:1185<br/>add/remove/reorder reqs in the persistent InputBatch"]
    US --> PI["_prepare_inputs()<br/>gpu_model_runner.py:1953<br/>build flat tensors + attn metadata"]
    PI --> EM["execute_model()<br/>gpu_model_runner.py:4159<br/>model forward → logits"]
    EM --> ST["sample_tokens()<br/>gpu_model_runner.py:4545<br/>logits → token ids"]
    ST --> OUT["sampled token ids<br/>→ back to EngineCore"]
```

- **`_update_states`** (`gpu_model_runner.py:1185`) reconciles the *persistent*
  `InputBatch` (`vllm/v1/worker/gpu_input_batch.py`) with the scheduler output —
  the batch is kept on-GPU across steps and mutated in place to avoid realloc.
- **`_prepare_inputs`** (`gpu_model_runner.py:1953`) is where the magic of "one
  code path for prefill and decode" happens (below).
- **`execute_model`** (`gpu_model_runner.py:4159`) runs the model forward (writing
  KV in place), then `self.model.compute_logits(...)` for the sampling positions.
- **`sample_tokens`** (`gpu_model_runner.py:4545`) runs the sampler.

## The ragged batch: one path for both

`_prepare_inputs` concatenates *all* scheduled tokens from *all* requests into
single flat 1-D tensors, and records where each request starts:

- `query_start_loc` — prefix-sum of per-request token counts (ragged boundaries).
- `seq_lens` — each request's total context length so far.
- `slot_mapping` — physical KV slot for every token being written this step
  (chapter 03).
- `logits_indices` — which flattened positions actually need logits (only the
  *last* token of each request that is ready to sample).

A request contributing many tokens is a *prefill chunk*; a request contributing
one token is a *decode*. The tensors don't care — they're just different lengths.

```
 Flattened token stream for one step (query_start_loc marks the cuts):

  positions:  |‹———— Req A prefill chunk (query_len = 6) ————›|‹Req B decode›|‹Req C decode›|
  tokens:      a0  a1  a2  a3  a4  a5                           b_new          c_new
  query_start_loc = [0, 6, 7, 8]
  logits_indices  = [5, 6, 7]     ← only last-of-request positions produce logits
```

## Attention: write then read the paged cache

Each model calls the `Attention` module (`vllm/model_executor/layers/attention/attention.py:223`,
`forward` at `attention.py:488`), which dispatches to a backend
`AttentionImpl.forward` (`vllm/v1/attention/backend.py:916`). The metadata for the
step is built once by `AttentionMetadataBuilder.build`
(`vllm/v1/attention/backend.py:690`).

Taking the FlashAttention backend (`vllm/v1/attention/backends/flash_attn.py`,
`forward` at `flash_attn.py:837`) as the concrete example, every attention layer
does two things:

```mermaid
sequenceDiagram
    autonumber
    participant M as Model layer
    participant A as AttentionImpl.forward<br/>(flash_attn.py:837)
    participant KV as Paged KV cache<br/>(one big tensor)
    M->>A: q, k, v  (for this step's tokens)
    A->>KV: reshape_and_cache_flash(k, v, slot_mapping)<br/>flash_attn.py:1122  — WRITE new K/V
    A->>KV: flash_attn_varlen_func(q, block_table, seq_lens)  — READ all K/V
    KV-->>A: attention output
    A-->>M: attn_out
```

1. **Write:** `reshape_and_cache_flash` (`flash_attn.py:1122`) scatters this step's
   fresh K/V into the pool using `slot_mapping`.
2. **Read:** `flash_attn_varlen_func` gathers K/V back through each request's
   `block_table` and `seq_lens`, applies the causal mask, and produces the output.

`FlashAttentionMetadata` (`flash_attn.py:243`) is the per-step bundle:
`query_start_loc`, `seq_lens`, `block_table`, `slot_mapping`, plus cascade fields
for shared-prefix optimization.

## Prefill vs decode — concretely

They are the same function; the difference is entirely in the shapes:

| Aspect | Prefill (chunk) | Decode |
| --- | --- | --- |
| `query_len` per request | many (chunk size, e.g. 512) | exactly 1 (or `1 + num_spec`) |
| KV write | a slab of many tokens | a single token |
| KV read | `context_len + query_len` | the whole `seq_len` |
| Bottleneck | **compute-bound** (big Q·Kᵀ, causal mask within chunk) | **memory-bandwidth-bound** (Q is one row, must stream all KV) |
| Sampling | only the *final* chunk's last token samples | every step samples |
| Blocks | most new allocations + prefix-cache hits | ≤1 new block as seq crosses a boundary |

`seq_len = context_len + query_len` — the ASCII in `flash_attn.py:244` shows this.
For a pure-decode batch, FlashAttention even captures a dedicated
`max_query_len=1` CUDA graph.

A crucial optimization: during a **non-final prefill chunk** there is nothing to
sample, so `logits_indices` is empty for it and
`_is_all_reqs_chunked_prefill` (`gpu_model_runner.py:4149`) lets the runner skip
the sampler entirely for pure-prefill steps.

## Sampling: logits → tokens

`execute_model` calls `self.model.compute_logits(...)` to get logits at the
`logits_indices` positions; then the sampler runs:

- `Sampler` (`vllm/v1/sample/sampler.py:20`), `forward` (`sampler.py:72`) — applies
  logits processors, then `sample` (`sampler.py:243`) branches on
  `SamplingMetadata`:
  - **greedy** — `greedy_sample` (`sampler.py:240`), argmax.
  - **random** — temperature + top-k / top-p (`vllm/v1/sample/ops/topk_topp_sampler.py`),
    penalties (`ops/penalties.py`).
  - logprobs via `compute_logprobs` (`sampler.py:305`).
- `SamplingMetadata` (`vllm/v1/sample/metadata.py`) carries temperatures, top-k/p,
  penalty state, and the `all_greedy` / `all_random` fast-path flags.
- With speculative decoding on, the branch goes through
  `vllm/v1/sample/rejection_sampler.py` instead (→ chapter 05).

The sampled token ids become each request's next input token and are returned to
the `EngineCore`, which appends them (`update_from_output`, chapter 02) and starts
the next step.

## Read these files, in this order

1. `vllm/v1/worker/gpu_model_runner.py:1953` — `_prepare_inputs`: the ragged batch.
2. `vllm/v1/worker/gpu_model_runner.py:4159` — `execute_model`: forward → logits.
3. `vllm/v1/attention/backend.py:916` — the `AttentionImpl.forward` contract.
4. `vllm/v1/attention/backends/flash_attn.py:837` — write (`reshape_and_cache_flash`) then paged read.
5. `vllm/model_executor/layers/attention/attention.py:488` — the `Attention` module that models call.
6. `vllm/v1/worker/gpu_model_runner.py:4545` + `vllm/v1/sample/sampler.py:72` — sampling.

## Cross-references

- [`docs/design/attention_backends.md`](../../docs/design/attention_backends.md) —
  the attention backend abstraction and how backends are selected.
- [Chapter 03](03-kv-cache-paged-attention.md) — `slot_mapping` / `block_table`,
  the tensors this chapter consumes.

---

Prev ← [03 · KV cache & paged attention](03-kv-cache-paged-attention.md) · Next →
[05 · The optimized way](05-optimizations.md)
