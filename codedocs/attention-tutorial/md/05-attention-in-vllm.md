# 05 · Attention Inside vLLM — the real code

> Prerequisites: [Ch.01 Q/K/V](01-qkv-explained.md), [Ch.02 KV cache &
> decoder-only](02-transformers-and-decoder-only.md), [Ch.03
> FlashAttention](03-flashattention.md), [Ch.04 PagedAttention](04-paged-attention.md).
> Goal: see exactly how vLLM runs attention on the GPU — writing K/V into paged
> blocks and reading them back with a fast kernel — and where "decoder-only" lives
> in code.

Everything so far has been concepts. Now we point at the functions. This chapter
assumes the codebase layout from the sibling series
[`../vllm-inference/`](../vllm-inference/README.md); here we zoom in on **just the
attention step**.

## The three layers of attention code

```mermaid
flowchart TD
    M["The model (e.g. Llama)<br/>calls an Attention module per layer"] --> AM
    AM["Attention (nn.Module)<br/>vllm/model_executor/layers/attention/attention.py:223<br/>forward() at :488"] --> IMPL
    IMPL["AttentionImpl (a backend)<br/>vllm/v1/attention/backend.py:916<br/>e.g. FlashAttentionImpl.forward() flash_attn.py:837"] --> KV["paged KV cache<br/>(the blocks from Ch.04)"]
```

1. **The model** — each transformer layer creates Q, K, V (Chapter 01) and calls
   an `Attention` module.
2. **The `Attention` module** (`vllm/model_executor/layers/attention/attention.py`)
   — a thin `nn.Module` (class at line 223, `forward` at line 488) that holds this
   layer's slice of the KV cache and forwards to a **backend**.
3. **The backend** (`AttentionImpl`) — the actual kernel, chosen at startup
   (FlashAttention, FlashInfer, Triton, …). This is where FlashAttention (Ch.03)
   and PagedAttention (Ch.04) meet.

## What one attention step does: write, then read

Take the FlashAttention backend
(`vllm/v1/attention/backends/flash_attn.py`, `forward` at line 837). Every
attention layer, every step, does exactly two memory operations on the paged KV
cache:

```mermaid
sequenceDiagram
    autonumber
    participant L as Model layer
    participant A as FlashAttentionImpl.forward()<br/>(flash_attn.py:837)
    participant KV as Paged KV cache<br/>(scattered blocks, Ch.04)
    L->>A: q, k, v  (for THIS step's tokens)
    A->>KV: ① reshape_and_cache_flash(k, v, slot_mapping)<br/>flash_attn.py:1122 — WRITE new K,V into blocks
    A->>KV: ② flash_attn_varlen_func(q, block_table, seq_lens)<br/>— READ all past K,V, run FlashAttention
    KV-->>A: attention output
    A-->>L: attn_out
```

- **① Write** — `reshape_and_cache_flash` scatters this step's freshly-computed K
  and V into the request's paged blocks, using a `slot_mapping` (the per-token "put
  this token's K/V into physical slot X" list — the block table from Ch.04, flat).
- **② Read** — `flash_attn_varlen_func` is the FlashAttention kernel (Ch.03). It
  reads all the cached K/V back by following each request's `block_table` and
  `seq_lens`, applies the causal mask (Ch.02), and produces the output.

**This single picture is the whole series coming together:** Q/K/V (Ch.01) →
causal masking (Ch.02) → FlashAttention kernel (Ch.03) → reading from paged blocks
(Ch.04).

## Where the block table & sizes live

The physical KV cache is one big tensor per layer. Its shape
(`get_kv_cache_shape`, `flash_attn.py:134`) is roughly:

```
   [ num_blocks , 2 , block_size , num_kv_heads , head_size ]
        │         │       │            │             │
   all blocks   K and V  tokens     the "heads"    the "head size"
   in the pool           per block  from Ch.01     from Ch.01
```

Notice `num_kv_heads` and `head_size` — the **multi-head** dimensions from
[Chapter 01](01-qkv-explained.md#multi-head-attention--several-attentions-in-parallel).
The per-step tensors that steer the read (`query_start_loc`, `seq_lens`,
`block_table`, `slot_mapping`) are bundled in `FlashAttentionMetadata`
(`flash_attn.py:243`) and built once per step by the metadata builder
(`AttentionMetadataBuilder.build`, `vllm/v1/attention/backend.py:690`).

> **Want to see actual numbers flow into this shape?**
> [Chapter 06](06-qkv-generation-and-kv-cache.md) works a full example: it
> generates Q/K/V for a prompt, fills these `[…, block_size, num_kv_heads,
> head_size]` slots during prefill, and grows them one row per decode step.

## Prefill and decode use the *same* code

Chapter 02 named two phases. In vLLM they are **not** two code paths — they're the
same `forward`, differing only in **how many query rows** each request contributes:

```
 PREFILL (process the whole prompt at once)
   q: many rows  (e.g. 512 prompt tokens)
   ① write 512 tokens' K/V into blocks
   ② attend: 512 queries × (all keys so far)      ← compute-heavy

 DECODE (generate one token)
   q: ONE row
   ① write 1 token's K/V into a block
   ② attend: 1 query × (all cached keys)          ← memory-heavy (stream KV cache)
```

```mermaid
flowchart LR
    subgraph P["Prefill"]
        PQ["Q = 512 rows"] --> PA["attend to all keys"]
    end
    subgraph D["Decode"]
        DQ["Q = 1 row"] --> DA["attend to all cached keys"]
    end
```

The FlashAttention kernel handles both because it's a **variable-length** kernel
(`flash_attn_varlen_func`) — each request can have a different number of query
rows and a different sequence length in the same batch. That's what lets vLLM mix
prefills and decodes from many requests into one GPU call (continuous batching —
see [sibling series ch.02](../vllm-inference/02-scheduling-continuous-batching.md)).

## Backends: FlashAttention is one of several

vLLM abstracts the kernel behind `AttentionBackend`
(`vllm/v1/attention/backend.py`) so it can pick the best one for your hardware and
model. You saw the directory in the other series
(`vllm/v1/attention/backends/`): `flash_attn.py`, `flashinfer.py`, `triton_attn.py`,
the `mla/` backends for DeepSeek-style Multi-head Latent Attention, ROCm backends
for AMD, and so on. All implement the same `AttentionImpl.forward`
(`backend.py:916`) contract — write K/V to paged blocks, run the kernel, return the
output.

```mermaid
flowchart TD
    ATT["Attention module<br/>(same for every model)"] --> REG{"pick backend<br/>(GPU + model)"}
    REG --> FA["FlashAttention"]
    REG --> FI["FlashInfer"]
    REG --> TR["Triton"]
    REG --> MLA["MLA (DeepSeek)"]
```

## "Decoder-only" in the code (revisiting Ch.02's answer)

The attention module carries an `attn_type` that defaults to `DECODER`
(`vllm/model_executor/layers/attention/attention.py:248`):

```python
attn_type: str = AttentionType.DECODER
```

- For a normal LLM (Llama, Qwen, …) every attention layer is `DECODER`: causal
  masking (Ch.02), reads only past keys.
- For an encoder-decoder like **Whisper**, some layers are `ENCODER` /
  `ENCODER_DECODER` (cross-attention). The same backend machinery handles them via
  the `AttentionType` enum (`backend.py:33`).

So vLLM's attention step is **decoder-first** — the fast paths, the KV cache, and
PagedAttention are all built for causal decoding — but the abstraction admits the
other types. (Full discussion:
[Chapter 02 → "is vLLM decoder-only?"](02-transformers-and-decoder-only.md#so-is-vllm-decoder-only).)

## The complete picture

```mermaid
sequenceDiagram
    autonumber
    participant Model as Transformer layer
    participant Attn as Attention module
    participant Back as FlashAttention backend
    participant Blocks as Paged KV blocks

    Note over Model: produced Q, K, V for this step (Ch.01)
    Model->>Attn: forward(q, k, v)
    Attn->>Back: impl.forward(q, k, v, kv_cache, metadata)
    Back->>Blocks: reshape_and_cache_flash → WRITE new K,V (Ch.04 blocks)
    Back->>Blocks: flash_attn_varlen_func → READ past K,V (Ch.03 kernel)
    Note over Back,Blocks: causal mask applied (Ch.02)
    Blocks-->>Back: attention output
    Back-->>Attn: attn_out
    Attn-->>Model: attn_out  → feed-forward → next layer
```

Repeat for every layer; the final layer's output becomes the logits, which get
sampled into the next token (the loop from the [primer](README.md)).

## Recap

- vLLM attention = **Attention module → backend (`AttentionImpl`) → paged KV
  cache**.
- Each step does two things: **write** new K/V into paged blocks
  (`reshape_and_cache_flash`) and **read** all past K/V with a FlashAttention
  kernel (`flash_attn_varlen_func`). That is Ch.01–04 unified.
- **Prefill and decode share the same variable-length kernel**; they differ only
  in the number of query rows.
- Attention is **decoder-first** by default (`AttentionType.DECODER`) but the
  backend supports encoder/encoder-decoder too.

## Where to go next

- Continuous batching & the scheduler that feeds these attention calls:
  [sibling series ch.02](../vllm-inference/02-scheduling-continuous-batching.md).
- The KV-cache block allocator & prefix caching in code:
  [sibling series ch.03](../vllm-inference/03-kv-cache-paged-attention.md).
- The full forward pass around attention (input prep, sampling):
  [sibling series ch.04](../vllm-inference/04-prefill-decode-attention.md).
- In-repo design docs:
  [`docs/design/paged_attention.md`](../../docs/design/paged_attention.md),
  [`docs/design/attention_backends.md`](../../docs/design/attention_backends.md).

## Sources

- vLLM attention backend design:
  [`docs/design/attention_backends.md`](../../docs/design/attention_backends.md)
- FlashAttention: <https://arxiv.org/abs/2205.14135> · PagedAttention:
  <https://blog.vllm.ai/2023/06/20/vllm.html>

---

Prev ← [04 · PagedAttention](04-paged-attention.md) · Back to
[README / start](README.md)
