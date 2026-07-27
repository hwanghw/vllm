# Attention, From Zero → How vLLM Uses It

A self-contained tutorial series. It assumes **no prior knowledge of attention**
and builds up to the exact mechanism vLLM runs on the GPU.

We go in this order:

1. **The intuition** *(below)* — what problem attention solves, in plain words.
2. **[Q, K, V explained](01-qkv-explained.md)** — the three vectors, with a full
   worked numeric example you can follow by hand. Softmax, scaling, multi-head.
3. **[Transformers & decoder-only models](02-transformers-and-decoder-only.md)** —
   the *Attention Is All You Need* paper, encoder vs decoder vs **decoder-only**,
   causal masking, and why the **KV cache** exists. **Answers: is vLLM
   decoder-only?**
4. **[FlashAttention](03-flashattention.md)** — the paper that made attention fast
   by respecting GPU memory hierarchy (tiling, online softmax).
5. **[PagedAttention](04-paged-attention.md)** — vLLM's own innovation, from the
   [vLLM blog](https://blog.vllm.ai/2023/06/20/vllm.html): treat the KV cache like
   OS virtual memory.
6. **[Attention inside vLLM](05-attention-in-vllm.md)** — how the real code wires
   all of the above into prefill and decode, with the exact functions.
7. **[How Q/K/V are generated & what the KV cache holds](06-qkv-generation-and-kv-cache.md)**
   — a hands-on deep dive: the projection math with real numbers, all Q/K/V for a
   whole prompt, and the cache filling and growing token by token.
8. **[The residual stream: position & context](07-residual-stream-position-and-context.md)**
   — with worked numbers: how *position* and *context* enter every K/V, how the
   hidden state is built layer by layer, and why K/V can't be precomputed.

```mermaid
flowchart LR
    I["Why attention?<br/>(this page)"] --> QKV["01 · Q/K/V<br/>+ worked example"]
    QKV --> TF["02 · Transformers<br/>decoder-only, KV cache"]
    TF --> FA["03 · FlashAttention<br/>(fast kernels)"]
    TF --> PA["04 · PagedAttention<br/>(smart memory)"]
    FA --> V["05 · Attention in vLLM<br/>(the real code)"]
    PA --> V
    V --> DD["06 · Q/K/V generation<br/>& the KV cache (deep dive)"]
    DD --> RS["07 · Residual stream<br/>position & context"]
    QKV -.-> DD
```

---

# Part 0: Why attention? (the intuition)

## The problem: words only mean something *in context*

Read this sentence:

> "The animal didn't cross the street because **it** was too tired."

What does **"it"** refer to — the animal or the street? Obviously the *animal*
(streets don't get tired). You knew that by **looking at the other words** and
deciding which ones matter for understanding "it".

That is the entire idea of attention: **to understand a word, mix in information
from the other words that are relevant to it.** "it" should pull meaning from
"animal", and mostly ignore "street".

## Before attention: the model read left-to-right, one word at a time

Older models (RNNs/LSTMs) processed text sequentially, squeezing everything seen
so far into a single fixed "memory" vector. Two problems:

- **Forgetting:** by the time you reach "it", the memory of "animal" 20 words back
  is faded.
- **No parallelism:** word *n* can't be processed until word *n−1* is done — slow
  on GPUs, which love doing many things at once.

```
   RNN (sequential, forgetful):
   The → animal → didn't → cross → ... → it   (memory blurs along the chain)
```

## The attention idea: let every word look directly at every other word

Attention throws out the single fading memory. Instead, **every word can look
directly at every other word in one shot**, and decide how much to borrow from
each.

```mermaid
flowchart TD
    it(["it"])
    the["The"] -.->|"0.02"| it
    animal["animal"] ==>|"0.71"| it
    street["street"] -.->|"0.05"| it
    tired["tired"] -.->|"0.14"| it
    classDef w fill:#2b6cb0,color:#fff;
    class animal w
```

The numbers on the arrows are **attention weights** — how much "it" borrows from
each word. They're big for "animal", small for the rest. The new, context-aware
representation of "it" is a **weighted blend** of the other words' information.

Two wins fall out immediately:

- **No forgetting** — "it" reaches "animal" directly, no matter the distance.
- **Full parallelism** — every word computes its blend at the same time. Perfect
  for GPUs (and the reason vLLM can be fast).

## The one question attention must answer

For a given word, **how much should it pay attention to each other word?**

Everything in Chapter 01 — Queries, Keys, Values, dot products, softmax — is just
the concrete machinery for computing those weights and doing the blend. That's
where we go next.

## Sources & further reading

These tutorials weave in explanations from:

- Vaswani et al., *Attention Is All You Need* (2017) — the original Transformer
  paper: <https://arxiv.org/abs/1706.03762>
- Jay Alammar, *The Illustrated Transformer* — the classic visual explainer:
  <https://jalammar.github.io/illustrated-transformer/>
- E. Pichka, *What is Q, K, V in the Transformer* :
  <https://epichka.com/blog/2023/qkv-transformer/>
- Dao et al., *FlashAttention* (2022): <https://arxiv.org/abs/2205.14135>
- Kwon et al., *PagedAttention / vLLM* (SOSP 2023) and the vLLM launch blog:
  <https://arxiv.org/abs/2309.06180> · <https://blog.vllm.ai/2023/06/20/vllm.html>

Each chapter repeats the specific sources it draws on.

---

Next → [01 · Q, K, V explained](01-qkv-explained.md)
