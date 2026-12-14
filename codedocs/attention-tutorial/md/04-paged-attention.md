# 04 · PagedAttention — vLLM's big idea

> Prerequisite: the **KV cache** from [Chapter 02](02-transformers-and-decoder-only.md).
> Goal: understand the memory problem PagedAttention solves and exactly how it
> works, following the vLLM launch blog:
> <https://blog.vllm.ai/2023/06/20/vllm.html> (paper:
> <https://arxiv.org/abs/2309.06180>).

## Recap: the KV cache is big *and* unpredictable

From Chapter 02, every request carries a **KV cache** — the stored keys and values
of all its tokens — and attention reads it on every decode step. The blog gives
the scale:

> *"The KV cache is **Large**: Takes up to 1.7 GB for a single sequence in
> LLaMA-13B. **Dynamic**: Its size depends on the sequence length, which is highly
> variable and unpredictable."*

Big + unpredictable is a nasty combination for memory management. Let's see why
the "obvious" approach fails badly.

## The problem: reserving one big contiguous slab wastes most of your memory

Before vLLM, systems stored each request's KV cache in **one contiguous chunk of
memory**, sized for the *maximum possible* length (e.g. 2048 tokens) — because the
cache must grow and you can't easily grow a contiguous block that has neighbors.

Think of it like seating: you don't know how many people are in each party, so you
reserve a **20-seat table for every party**, even parties of 3.

```
   Request A: prompt 6 tokens, will generate ~20 → reserve 2048 slots
   ┌───────────────────────────── reserved 2048 ──────────────────────────────┐
   │██████ used (26)   ░░░░░░░░░░░░░░░░ reserved-but-unused (huge) ░░░░░░░░░░░░│
   └───────────────────────────────────────────────────────────────────────────┘
                        ▲ internal fragmentation: paid for, never used

   Gaps left between requests that are too small to reuse:
   ▲ external fragmentation
```

Two kinds of waste:

- **Internal fragmentation** — you reserved 2048 but used 26; the rest is dead.
- **External fragmentation** — leftover gaps between requests too small to reuse.

The blog's headline finding:

> *"existing systems waste **60% – 80% of memory** due to fragmentation and
> over-reservation."*

Wasted memory = fewer requests fit on the GPU = lower throughput. Memory *is* the
bottleneck for LLM serving.

## The insight: borrow "paging" from operating systems

Operating systems solved almost exactly this problem decades ago. A program thinks
it has one big continuous block of memory, but the OS actually stores it in
fixed-size **pages** scattered anywhere in physical RAM, with a **page table**
mapping the program's view to the real locations.

> *"PagedAttention, an attention algorithm inspired by the classic idea of
> **virtual memory and paging in operating systems**."*

vLLM applies the same trick to the KV cache.

## How PagedAttention works: blocks + a block table

Instead of one contiguous slab per request, PagedAttention chops the KV cache into
fixed-size **blocks** (e.g. 16 tokens each). A request's tokens fill blocks as it
grows; the blocks can live **anywhere** in GPU memory, in any order.

> *"PagedAttention allows storing continuous keys and values in **non-contiguous
> memory space**… it partitions the KV cache of each sequence into **blocks**…
> contiguous **logical blocks** of a sequence are mapped to non-contiguous
> **physical blocks** via a **block table**."*

```
   Request A's LOGICAL view (what attention sees — a neat sequence):
   ┌─ logical 0 ─┬─ logical 1 ─┬─ logical 2 ─┐
   │ tok 0..15   │ tok 16..31  │ tok 32..37  │
   └──────┬──────┴──────┬──────┴──────┬──────┘
          │ block table maps each logical block → some physical block
          ▼             ▼             ▼
   PHYSICAL GPU memory (blocks scattered anywhere):
   ┌────┬────┬────┬────┬────┬────┬────┬────┐
   │ p7 │ p2 │ .. │ .. │ p9 │ .. │ p0 │ .. │
   └────┴────┴────┴────┴────┴────┴────┴────┘
     ▲cat's block2      ▲block0      ▲block1
```

The **block table** for request A might be `[7, 0, 9]` — "my logical blocks 0,1,2
live in physical blocks 7, 0, 9." Attention follows this table to find each token's
K/V, so it still reads the sequence in the right order, even though the blocks are
scattered.

Now the waste nearly vanishes, because you only ever allocate a block when you
actually need it, and the **only** unused space is the tail of the last,
partially-filled block:

> *"memory waste only happens in the last block of a sequence. In practice, this
> results in near-optimal memory usage, with a mere waste of **under 4%**."*

```
   60–80% wasted   ──────────────►   under 4% wasted
   (contiguous, over-reserved)       (paged blocks)
```

## Bonus superpower: sharing memory between requests

Because K/V now live in blocks referenced by a table, **two requests can point at
the same physical block** — instant sharing, zero copying. This is huge when one
prompt produces several outputs (parallel sampling, beam search): they all share
the prompt's blocks.

> *"different sequences… can share the blocks by mapping their logical blocks to
> the same physical block."*

To stay safe when a shared sequence starts to diverge, vLLM uses reference counts
and **copy-on-write** — exactly like an OS:

> *"PagedAttention keeps track of the **reference counts** of the physical blocks
> and implements the **Copy-on-Write** mechanism."*

```mermaid
flowchart TD
    subgraph shared["Shared prompt blocks (ref count = 2)"]
        B0["block: 'The capital of France is'"]
    end
    S1["Sample 1: … ' Paris.'"] --> B0
    S2["Sample 2: … ' the city of'"] --> B0
    B0 -. "when a sample writes a NEW token<br/>into a shared block →<br/>copy it first (copy-on-write)" .-> COW["private copy"]
```

The blog reports this sharing *"can reduce the memory usage of complex sampling
algorithms… by up to **55%**… [and] can improve the throughput by up to
**2.2×**."*

## The result: much higher throughput

Less wasted memory → more requests batched together → far higher throughput. The
blog's headline numbers vs. Hugging Face:

> *"up to **24× higher throughput** compared to HuggingFace Transformers"* and
> *"up to **3.5× higher throughput** than HuggingFace Text Generation Inference
> (TGI)"* — without changing the model or its outputs.

```
   Throughput (higher = better), from the vLLM blog:
   HF Transformers  ▏1×
   HF TGI           ▏~ up to 8× (varies)
   vLLM             ██████████████████████████ up to 24×
```

## How PagedAttention relates to everything else in this series

```mermaid
flowchart LR
    QKV["Attention (Ch.01)<br/>produces K, V per token"] --> KVC["KV cache (Ch.02)<br/>store K,V to avoid recompute"]
    KVC --> PA["PagedAttention (this ch.)<br/>store the cache in scattered blocks"]
    FA["FlashAttention (Ch.03)<br/>fast kernel"] -->|reads K,V from| PA
    PA --> VLLM["vLLM inference (Ch.05)<br/>puts it all together"]
    FA --> VLLM
```

- **Attention** creates K/V. **KV cache** saves them. **PagedAttention** stores the
  cache efficiently in blocks. **FlashAttention** is the fast kernel that reads
  those blocks. **Chapter 05** shows the code that combines them.

## Recap

- Contiguous KV allocation over-reserves → **60–80% memory wasted**.
- **PagedAttention** stores the KV cache in fixed-size **blocks** mapped by a
  **block table** (OS paging for the KV cache) → **under 4% wasted**.
- Blocks enable **sharing + copy-on-write** across requests (up to 55% less memory,
  2.2× throughput for parallel sampling).
- Net effect: **up to 24× throughput** vs HF — vLLM's founding result.

## Sources

- vLLM blog, *Easy, Fast, and Cheap LLM Serving with PagedAttention* (all quotes
  above): <https://blog.vllm.ai/2023/06/20/vllm.html>
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*, SOSP 2023: <https://arxiv.org/abs/2309.06180>
- In-repo design doc: [`docs/design/paged_attention.md`](../../docs/design/paged_attention.md)

---

Prev ← [03 · FlashAttention](03-flashattention.md) · Next →
[05 · Attention inside vLLM](05-attention-in-vllm.md)
