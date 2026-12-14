# 03 · FlashAttention — making attention fast

> Prerequisite: [Chapter 01](01-qkv-explained.md) (the n×n attention matrix) and
> [Chapter 02](02-transformers-and-decoder-only.md). Goal: understand *why* naive
> attention is slow on a GPU and how **FlashAttention** fixes it — in plain terms.
> Paper: Dao et al., <https://arxiv.org/abs/2205.14135>.

## The problem isn't the math — it's the memory traffic

Recall the attention formula from Chapter 01:

```
   scores = Q·Kᵀ          →   an n × n matrix
   A      = softmax(scores/√dₖ)
   out    = A·V
```

For a sequence of `n` tokens, that middle matrix is **n × n**. For `n = 8,192`
tokens that's **67 million** numbers — *per attention head, per layer*. The naive
implementation does this:

1. compute `scores` (n×n) and **write it to GPU memory**,
2. read it back, compute `softmax`, **write** the result,
3. read it again, multiply by `V`, **write** the output.

The arithmetic is cheap. The killer is **shuffling that giant n×n matrix in and
out of memory** three times. Attention is **memory-bound**, not compute-bound.

## GPU memory is a hierarchy (this is the key insight)

A GPU has two very different kinds of memory:

```
   ┌─────────────────────────────────────────────┐
   │  SRAM (on-chip)   ~20 MB   ⚡ VERY fast       │  ← where compute happens
   ├─────────────────────────────────────────────┤
   │  HBM (main GPU mem) ~40–80 GB   🐢 ~10× slower│  ← where big tensors live
   └─────────────────────────────────────────────┘
```

- **HBM** ("high-bandwidth memory") is the big number on a GPU's spec sheet
  (e.g. "80 GB"). Roomy, but relatively slow.
- **SRAM** is tiny on-chip scratchpad memory — *much* faster, but only megabytes.

Naive attention parks the whole n×n matrix in slow **HBM** and streams it back and
forth. That HBM traffic is the bottleneck.

> Analogy: HBM is a big warehouse across town; SRAM is the small workbench in front
> of you. Naive attention drives to the warehouse for every screw. The fix is to
> bring a *box* of parts to your bench and finish a whole sub-assembly before
> driving back.

## FlashAttention's idea: tiling + never store the big matrix

FlashAttention is an **IO-aware, exact** attention algorithm. "Exact" = same
answer as before, not an approximation. "IO-aware" = it's designed around memory
traffic. Two moves:

1. **Tiling.** Chop Q, K, V into small **blocks** that fit in fast SRAM. Load a
   block of Q and a block of K/V into SRAM, compute their piece of the attention
   *there*, accumulate into the output — then move to the next block. The full
   n×n matrix is **never assembled in HBM**.
2. **Fusion.** Do score → softmax → ×V as *one* fused GPU kernel on data already
   in SRAM, instead of three separate passes through HBM.

```mermaid
flowchart LR
    subgraph HBM["HBM (slow, big)"]
        Q["Q"]:::t
        K["K"]:::t
        V["V"]:::t
        O["output"]:::t
    end
    subgraph SRAM["SRAM (fast, tiny)"]
        C["load a Q-tile + K/V-tile →<br/>score · softmax · ×V<br/>(fused, in place)"]
    end
    Q --> C
    K --> C
    V --> C
    C -->|"write only the small output"| O
    classDef t fill:#4a5568,color:#fff;
```

## The one hard part: "online softmax"

There's a catch. Softmax normalizes over a **whole row** (it needs the sum across
*all* keys). But tiling processes keys a block at a time — you don't have the whole
row yet. How do you softmax a piece?

FlashAttention keeps a **running summary** as it walks the blocks: the max score so
far and the running sum of exponentials. When a new block arrives, it **rescales**
the partial result to account for the new information. After the last block, the
running summary equals the exact full-row softmax — so the answer is identical to
naive attention, just computed incrementally.

```
   block 1 → partial output + (running max, running sum)
   block 2 → rescale partial, add block 2's contribution, update running stats
   ...
   block m → final output  ==  exact softmax(QKᵀ/√dₖ)·V   ✅
```

You don't need the algebra — just the idea: **you can compute an exact softmax
incrementally by carrying a running max and sum, and rescaling as you go.**

## Why it's a big deal (the numbers)

By avoiding HBM round-trips of the n×n matrix, FlashAttention slashes memory
traffic. The paper shows standard attention needs `Θ(Nd + N²)` HBM accesses while
FlashAttention needs `Θ(N²d²/M)` (where `M` is SRAM size) — for typical values,
**up to ~9× fewer HBM accesses**, translating to large real-world speedups and the
ability to handle **much longer sequences** without running out of memory (because
the n×n matrix never has to exist).

Result: same exact output, several times faster, far less memory. That is why
FlashAttention became the default attention kernel across the industry.

## The follow-ups (context)

- **FlashAttention-2** (2023) — reorganizes the work across GPU threads for better
  parallelism and occupancy; roughly ~2× faster than FA-1.
- **FlashAttention-3** (2024) — specialized for NVIDIA **Hopper** GPUs (H100),
  using their new hardware features and FP8. 

vLLM ships multiple FlashAttention versions and picks one based on your GPU — you
saw the file `vllm/v1/attention/backends/flash_attn.py` in the other series; the
version is selected in `fa_utils.py`.

## How this connects to vLLM

FlashAttention answers **"how do we compute one attention operation fast?"**
PagedAttention (next chapter) answers a *different* question: **"how do we store
the KV cache for many concurrent requests without wasting memory?"** They're
complementary, and vLLM uses both:

```mermaid
flowchart LR
    subgraph one["one attention op"]
        FA["FlashAttention<br/>fast kernel (SRAM tiling)"]
    end
    subgraph many["KV memory for many requests"]
        PA["PagedAttention<br/>block-based storage"]
    end
    FA -->|"reads K,V that are stored by"| PA
```

In vLLM, the fast kernel reads the keys and values **out of paged blocks** — so
FlashAttention and PagedAttention run together. Chapter 05 shows the exact code
where a vLLM attention step (1) writes new K/V into paged blocks and (2) calls a
FlashAttention kernel to read them back.

## Recap

- Naive attention is **memory-bound**: it shuttles a huge **n×n** matrix through
  slow **HBM** three times.
- GPUs have slow-big **HBM** and fast-tiny **SRAM**.
- **FlashAttention** tiles Q/K/V into SRAM, fuses the steps, and uses **online
  softmax** so it never stores the n×n matrix — **exact** result, much less memory
  traffic, big speedups, longer sequences.
- It's the "fast kernel" half; **PagedAttention** is the "smart storage" half.

## Sources

- Dao, Fu, Ermon, Rudra, Ré, *FlashAttention: Fast and Memory-Efficient Exact
  Attention with IO-Awareness* (2022): <https://arxiv.org/abs/2205.14135>
- Hugging Face, *FlashAttention: Making Attention I/O-Aware*:
  <https://huggingface.co/blog/garg-aayush/flash-attention>
- FlashAttention-2: <https://arxiv.org/abs/2307.08691> · FlashAttention-3:
  <https://arxiv.org/abs/2407.08608>

---

Prev ← [02 · Transformers & decoder-only](02-transformers-and-decoder-only.md) ·
Next → [04 · PagedAttention](04-paged-attention.md)
