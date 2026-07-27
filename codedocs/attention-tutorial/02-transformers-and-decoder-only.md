# 02 · Transformers, Decoder-Only Models & the KV Cache

> Prerequisite: [Chapter 01 (Q/K/V)](01-qkv-explained.md). Goal: see how attention
> is assembled into a full model, what "decoder-only" means, why generation needs
> a **KV cache**, and **whether vLLM is decoder-only**.

## *Attention Is All You Need* — the paper that started it

In 2017, Vaswani et al. proposed the **Transformer** (paper:
<https://arxiv.org/abs/1706.03762>). Its radical claim was in the title: you don't
need recurrence (RNNs) or convolutions — **attention alone** is enough. Stack
attention layers and you get a model that:

- looks at all words at once (no forgetting),
- trains in parallel (fast on GPUs),
- and became the foundation of essentially every modern LLM.

A Transformer layer is mostly: **multi-head attention** (Chapter 01) → a small
**feed-forward network**, with residual connections and normalization around them.
Stack N such layers and you have the model. What differs between model *families*
is **which attention pattern** the layers use.

## Three arrangements: encoder, decoder, encoder-decoder

The original Transformer had two halves. Modern models pick one of three setups:

```mermaid
flowchart LR
    subgraph ENC["Encoder-only (e.g. BERT)"]
        E["every word sees<br/>ALL words<br/>(bidirectional)"]
    end
    subgraph DEC["Decoder-only (e.g. GPT, Llama)"]
        D["every word sees<br/>only PAST words<br/>(causal / masked)"]
    end
    subgraph ED["Encoder-decoder (e.g. T5, Whisper)"]
        EE["encoder: read input"] --> DD["decoder: write output,<br/>attends to encoder"]
    end
```

| Type | Attention pattern | Good at | Examples |
| --- | --- | --- | --- |
| **Encoder-only** | Bidirectional — each token sees all tokens | Understanding/embeddings, classification | BERT |
| **Decoder-only** | Causal — each token sees only earlier tokens | **Generating text** | GPT, Llama, Qwen, Mistral |
| **Encoder-decoder** | Encoder reads input; decoder generates while attending to it | Translation, speech-to-text | T5, Whisper |

The models people call "LLMs" and chat with are almost all **decoder-only**. Let's
see why that arrangement is exactly what text generation needs.

## Causal masking — the heart of decoder-only

When generating text left-to-right, a word **must not** peek at words that come
after it (they don't exist yet). So decoder attention is **masked**: a token's
query may only match keys of tokens **at or before** its own position.

Revisit our Chapter 01 example — "sat" (position 2) generating in a decoder can
attend to "cat" (pos 1) and "sat" (pos 2) but **not** "mat" (pos 3, the future):

```
                 can "sat" attend to it?
   cat (pos 1)   ✅ yes (past)
   sat (pos 2)   ✅ yes (itself)
   mat (pos 3)   ❌ NO  (future — masked out)
```

Mechanically, masking sets the future scores to **−∞** before softmax, so their
weight becomes 0:

```
   scores (from Ch.01):   cat=1.414   sat=0.000   mat=0.707
   apply causal mask:     cat=1.414   sat=0.000   mat=−∞
   softmax:               cat=0.80    sat=0.20     mat=0.00
```

Visually, the n×n attention matrix becomes lower-triangular — everything above the
diagonal (the future) is blocked:

```
          cat  sat  mat            ✅ = allowed
   cat  [  ✅   ❌   ❌ ]           ❌ = masked (future)
   sat  [  ✅   ✅   ❌ ]
   mat  [  ✅   ✅   ✅ ]
```

This single rule — "only look at the past" — is what makes a model a text
*generator*.

## Why generation needs a KV cache

Now the payoff. Generating with a decoder-only model is the autoregressive loop
from the [primer](README.md): predict a token, append it, repeat.

Watch what attention needs at each step:

```
 Step 1: prompt "The capital of France is"  → predict " Paris"
         "is" attends to K,V of: The, capital, of, France, is
 Step 2: sequence "... is Paris"            → predict " ,"
         "Paris" attends to K,V of: The, capital, of, France, is, Paris
 Step 3: "... is Paris ,"                   → predict " which"
         "," attends to K,V of: The, capital, of, France, is, Paris, ,
```

**Notice:** the Key and Value vectors of "The, capital, of, France, is" are needed
at *every* step, and they **never change** once computed. Recomputing them each
step would be enormous wasted work (quadratic in sequence length).

So we compute each token's **K** and **V** once and **store them** — this store is
the **KV cache**. Later steps just read it.

```mermaid
flowchart LR
    subgraph NOCACHE["Without KV cache ❌"]
        A["step 5 recomputes K,V for<br/>tokens 1,2,3,4,5 — redundant"]
    end
    subgraph CACHE["With KV cache ✅"]
        B["tokens 1–4: read cached K,V<br/>token 5: compute K,V once, append"]
    end
```

This is why the KV cache exists, and why it dominates memory during serving. Two
facts to carry forward:

- The KV cache is **large** — up to **1.7 GB for a single sequence** in LLaMA-13B
  ([vLLM blog](https://blog.vllm.ai/2023/06/20/vllm.html)). Roughly, each token
  costs `2 (K&V) × layers × hidden_size × bytes` — about **800 KB per token** for
  a 13B model.
- The KV cache is **dynamic** — it grows one token per step, and you don't know
  the final length in advance.

Those two properties — big and unpredictable — are precisely what make KV-cache
memory hard, and what [Chapter 04 (PagedAttention)](04-paged-attention.md) solves.

## Prefill vs decode (named here, used everywhere)

The loop above quietly has **two phases**, distinguished by how much attention
work happens:

| Phase | What | Attention shape |
| --- | --- | --- |
| **Prefill** | Process the whole prompt at once, fill the KV cache | many queries × many keys |
| **Decode** | Generate one token at a time | **one** query × all cached keys |

We will see in [Chapter 05](05-attention-in-vllm.md) that vLLM uses the *same*
attention code for both — they differ only in the number of query rows.

## So… is vLLM decoder-only?

**Short answer: vLLM is built and optimized for decoder-only autoregressive
generation, but it is not *limited* to it.** It also runs encoder-decoder and
encoder-only models.

The evidence is right in the attention layer. vLLM defines an `AttentionType`
(`vllm/v1/attention/backend.py:33`):

```python
class AttentionType(str, Enum):
    DECODER         = "decoder"          # ← the default
    ENCODER         = "encoder"
    ENCODER_ONLY    = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"
```

And every attention module defaults to `DECODER`
(`vllm/model_executor/layers/attention/attention.py:248`):

```python
attn_type: str = AttentionType.DECODER
```

What this means in practice:

- **Decoder-only** (GPT, Llama, Qwen, Mistral, …) — the primary, most-optimized
  path. Continuous batching, the KV cache, and PagedAttention are all designed
  around it.
- **Encoder-decoder** — supported, e.g. **Whisper** speech-to-text
  (`vllm/model_executor/models/whisper.py`). The decoder half uses cross-attention
  into the encoder.
- **Encoder-only / pooling** — supported for **embedding** models (via
  `runner_type = "pooling"`, `vllm/config/model.py`), which produce vectors rather
  than generated text.

```mermaid
flowchart TD
    V["vLLM"] --> D["Decoder-only<br/>(default, most optimized)<br/>text generation"]
    V --> ED["Encoder-decoder<br/>(e.g. Whisper)"]
    V --> EO["Encoder-only / pooling<br/>(embeddings)"]
    classDef hot fill:#2b6cb0,color:#fff;
    class D hot
```

So when people say "vLLM is a decoder-only engine," they mean its *design center*
— continuous batching + KV cache + PagedAttention — targets autoregressive
decoders. But the codebase deliberately supports the other attention types too.

## Recap

- The **Transformer** stacks multi-head attention + feed-forward layers.
- **Decoder-only** models use **causal masking** (only look at the past) — the
  arrangement that makes text generation possible.
- Generation reuses each token's K/V forever, so we cache them: the **KV cache**
  (big + dynamic → the central memory problem).
- vLLM is **optimized for decoder-only** but also supports encoder-decoder and
  encoder-only models.
- Next: how to run attention *fast* (FlashAttention) and store the KV cache
  *efficiently* (PagedAttention).

## Sources

- Vaswani et al., *Attention Is All You Need* (2017):
  <https://arxiv.org/abs/1706.03762>
- Jay Alammar, *The Illustrated Transformer*:
  <https://jalammar.github.io/illustrated-transformer/>
- vLLM blog, *Easy, Fast, and Cheap LLM Serving with PagedAttention*:
  <https://blog.vllm.ai/2023/06/20/vllm.html>

---

Prev ← [01 · Q/K/V explained](01-qkv-explained.md) · Next →
[03 · FlashAttention](03-flashattention.md)
