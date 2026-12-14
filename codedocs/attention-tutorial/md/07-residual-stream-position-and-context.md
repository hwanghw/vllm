# 07 · The Residual Stream — How Position & Context Shape Every K/V

> [Chapter 06](06-qkv-generation-and-kv-cache.md) built the KV cache and claimed
> something important: a token's **K** and **V** are **not** a property of the
> token alone — they depend on the token's **position** and its **context**. This
> chapter proves that from scratch, with hand-checkable numbers, and shows *why*
> it means K/V can't be precomputed (only cached, or reused via prefix caching).
>
> Self-contained, but it reuses the "The cat sat" toy from Chapter 06
> (`d_model = 4`, `d_head = 2`, one head).

## The question this chapter answers

A projection is just `k = x · W_K` with frozen `W_K`. If `x` were always the
token's **embedding**, then `k` would be a fixed number per token — you could
compute it once for the whole vocabulary and never recompute. So the real question
is: **what actually goes into `x`?** Two things make it more than the embedding:

1. **Position** — *where* the token sits (Part A).
2. **Context** — *what came before it* (Part B).

Both change `x`, so both change `k` and `v`.

---

## Part A — Position

### Why position is needed at all

Attention (Chapter 01) is a **weighted average** of value vectors. An average has
no built-in sense of **order** or **distance** — on content alone it cannot tell
"cat sat" from "sat cat", or know that two words are 1 apart vs 100 apart. So the
model must be *told* each token's position. (In a decoder the causal mask gives a
weak sense of "before/after", but explicit position information is what really
carries order and distance.)

### How position is injected: `h⁰ = embedding + position`

The classic method adds a **position vector** `p` to the token embedding *before*
the first layer:

```
   h⁰(token at position i)  =  e(token)  +  p(i)
```

`p(i)` is either **learned** (one trained vector per slot) or a fixed
**sinusoidal** pattern. Sinusoidal (from the original Transformer) is a
deterministic formula — for model width `d_model`:

```
   p(pos)[2i]   = sin( pos / 10000^(2i/d_model) )
   p(pos)[2i+1] = cos( pos / 10000^(2i/d_model) )
```

For our toy `d_model = 4` (dimension pair 0,1 uses frequency 1; pair 2,3 uses
frequency 1/100), the first three position vectors are:

```
   p(0) = [ 0.000,  1.000,  0.000,  1.000 ]
   p(1) = [ 0.841,  0.540,  0.010,  1.000 ]
   p(2) = [ 0.909, -0.416,  0.020,  1.000 ]
```

Each position gets its own fixed vector. (Modern models such as Llama instead use
**RoPE**, which *rotates* `q` and `k` by an angle proportional to the position
inside the attention step; the effect is the same — position changes `k` — and it
encodes *relative* distance between tokens.)

### Worked demo: the same token at two positions → different `k`, `v`

We use the **same** learned projections from Chapter 06, shown here again:

```
        W_K                 W_V
      [ 1  1 ]            [ 2  0 ]
      [ 0  1 ]            [ 0  1 ]
      [ 1  1 ]            [ 0  2 ]
      [ 1  0 ]            [ 1  0 ]
```

Reminder of the rule: `k = h⁰ · W_K` means `k[j] = Σᵢ h⁰[i] · W_K[i][j]` — i.e.
dot the vector `h⁰` with each **column** of `W_K` (and likewise `W_V` for `v`).

**Step 1 — build `h⁰` by adding a position vector.** Take the token **"cat"**,
embedding `e = [0, 2, 0, 1]`, and (for clean arithmetic) use the simple position
vectors `p(1) = [1,0,0,0]` and `p(2) = [0,1,0,0]`:

```
   no position :  h⁰ = e                 = [0, 2, 0, 1]
   position 1  :  h⁰ = e + [1,0,0,0]     = [1, 2, 0, 1]
   position 2  :  h⁰ = e + [0,1,0,0]     = [0, 3, 0, 1]
```

So yes — **`h⁰` is computed**, by *adding* the position vector to the embedding.

**Step 2 — project `h⁰` into `k` and `v`.** Fully, for "cat @ position 1"
(`h⁰ = [1,2,0,1]`), dotting against each column:

```
 k[0] = [1,2,0,1] · col0(W_K)=[1,0,1,1] = 1·1 + 2·0 + 0·1 + 1·1 = 2
 k[1] = [1,2,0,1] · col1(W_K)=[1,1,1,0] = 1·1 + 2·1 + 0·1 + 1·0 = 3   → k = [2, 3]
 v[0] = [1,2,0,1] · col0(W_V)=[2,0,0,1] = 1·2 + 2·0 + 0·0 + 1·1 = 3
 v[1] = [1,2,0,1] · col1(W_V)=[0,1,2,0] = 1·0 + 2·1 + 0·2 + 1·0 = 2   → v = [3, 2]
```

Doing the identical projection for all three cases:

```
   cat, no position :  h⁰=[0,2,0,1] → k=[1,2]   v=[1,2]
   cat @ position 1 :  h⁰=[1,2,0,1] → k=[2,3]   v=[3,2]
   cat @ position 2 :  h⁰=[0,3,0,1] → k=[1,3]   v=[1,3]
```

```mermaid
flowchart LR
    E["e(cat) = [0,2,0,1]"] -->|"+ position 1 [1,0,0,0]"| H1["h⁰ = [1,2,0,1]"]
    E -->|"+ position 2 [0,1,0,0]"| H2["h⁰ = [0,3,0,1]"]
    H1 -->|"· W_K , · W_V"| KV1["k = [2,3]   v = [3,2]"]
    H2 -->|"· W_K , · W_V"| KV2["k = [1,3]   v = [1,3]"]
```

**Same token, different slot → different `k` and `v`.** That is the first reason
K/V aren't a fixed per-token value. To keep Chapter 06's numbers intact, the rest
of this chapter drops position and isolates the bigger effect — **context**.

---

## Part B — Context and the residual stream

### The residual stream: how hidden state accumulates

A model is a **stack** of layers. Each layer does not replace the hidden state; it
**adds** to it (the *residual connection*):

```
   hˡ  =  hˡ⁻¹  +  (attention + feed-forward applied to hˡ⁻¹)
```

So the hidden state is a running total that gets richer as it flows up the stack.
Crucially, **layer ℓ projects its input `hˡ⁻¹` into that layer's Q/K/V** — and
`hˡ⁻¹` has already absorbed earlier tokens. Only layer 1 sees the raw embeddings.

```mermaid
flowchart TB
    subgraph H0["h⁰ · token embeddings (+ position)"]
        direction LR
        a0["The"]
        b0["cat"]
        c0["sat"]
    end
    subgraph H1["h¹ · after attention layer 1"]
        direction LR
        a1["The"]
        b1["cat"]
        c1["sat"]
    end
    subgraph H2["h² · after attention layer 2 · ⋯"]
        direction LR
        a2["The"]
        b2["cat"]
        c2["sat"]
    end
    a0 --> a1
    a0 --> b1
    b0 --> b1
    a0 --> c1
    b0 --> c1
    c0 --> c1
    a1 --> a2
    a1 --> b2
    b1 --> b2
    a1 --> c2
    b1 --> c2
    c1 --> c2
    H2 --> TOP["⋯ more layers → hᴸ → next-token scores"]
```

*Each layer's attention lets a position read itself and the earlier positions (the
arrows), so by layer 2 "sat" already reflects "The" and "cat".*

### Worked example: `h⁰ → h¹` (one layer)

Reusing the `q`/`k`/`v` from Chapter 06 (no position now):

```
 token   q        k        v
 The    [1,1]    [2,2]    [2,2]
 cat    [1,3]    [1,2]    [1,2]
 sat    [2,1]    [2,1]    [3,0]
```

**Step A — attention output at every position** (each attends causally over tokens
up to itself; recipe from Chapter 06 Part 3):

```
 pos 1  "The":  sees {The}            weights: The 1.00
                attn_out = 1.00·[2,2]                       = [2.00, 2.00]
 pos 2  "cat":  sees {The, cat}       weights: The 0.67, cat 0.33
                attn_out = 0.67·[2,2] + 0.33·[1,2]          = [1.67, 2.00]
 pos 3  "sat":  sees {The, cat, sat}  weights: The 0.576, cat 0.140, sat 0.284
                attn_out = 0.576·[2,2]+0.140·[1,2]+0.284·[3,0] = [2.14, 1.43]
```

**Step B — add the attention output back (residual)** to get `h¹`. A simple output
matrix `W_O` maps `[o₀,o₁] → [o₀,o₁,o₀,o₁]`, then `h¹ = h⁰ + attn_out·W_O`:

```
 token   h⁰ (embedding)     attn_out · W_O          h¹
 The    [1, 0, 1, 0]  +  [2.00,2.00,2.00,2.00]  =  [3.00, 2.00, 3.00, 2.00]
 cat    [0, 2, 0, 1]  +  [1.67,2.00,1.67,2.00]  =  [1.67, 4.00, 1.67, 3.00]
 sat    [1, 0, 0, 1]  +  [2.14,1.43,2.14,1.43]  =  [3.14, 1.43, 2.14, 2.43]
```

The full step chain for **"sat"**, with every value:

```mermaid
flowchart TB
    subgraph V["values of tokens 1..i (what gets blended in)"]
        vT["v(The) = [2, 2]"]
        vC["v(cat) = [1, 2]"]
        vS["v(sat) = [3, 0]"]
    end
    Q["query q(sat) = [2, 1]"] --> S1["1 · score = q·k, then ÷√2<br/>The 4.24 · cat 2.83 · sat 3.54"]
    S1 --> S2["2 · softmax → weights<br/>The 0.576 · cat 0.140 · sat 0.284"]
    vT --> S3
    vC --> S3
    vS --> S3
    S2 --> S3["3 · blend = Σ weight·value<br/>0.576·[2,2] + 0.140·[1,2] + 0.284·[3,0]"]
    S3 --> AO["attn_out(sat) = [2.14, 1.43]"]
    AO --> S4["4 · × W_O (2-dim → 4-dim)<br/>[2.14, 1.43, 2.14, 1.43]"]
    H0["h⁰(sat) = [1, 0, 0, 1]"] --> S5
    S4 --> S5["5 · + residual (add h⁰)"]
    S5 --> H1["h¹(sat) = [3.14, 1.43, 2.14, 2.43]"]
```

`h¹_The` was built from **The** alone, `h¹_cat` from **The + cat**, `h¹_sat` from
**The + cat + sat**. That is literally "`hⁱ` built from tokens 1..i."

### The payoff: same token, *different context* → different K/V

Now the demonstration that motivates the whole KV cache. Take the **same** token
"cat" at the **same** position (2), but change the word before it — **"The cat"**
vs **"a cat"**. We need one more token, `a`, with embedding `[2,0,0,0]`; projected
it gives `q_a=[2,0]`, `k_a=[2,2]`, `v_a=[4,0]`.

"cat" attends over `{previous word, cat}` in each context:

```
 context "The cat":  weights The 0.67, cat 0.33
     attn_out = 0.67·v(The)[2,2] + 0.33·v(cat)[1,2] = [1.67, 2.00]
     h¹(cat)  = [0,2,0,1] + [1.67,2.00,1.67,2.00]   = [1.67, 4.00, 1.67, 3.00]

 context "a cat":    weights a 0.67, cat 0.33
     attn_out = 0.67·v(a)[4,0]   + 0.33·v(cat)[1,2] = [3.01, 0.66]
     h¹(cat)  = [0,2,0,1] + [3.01,0.66,3.01,0.66]   = [3.01, 2.66, 3.01, 1.66]
```

Same token, same position — **different hidden state**, purely because the earlier
word differed. (Here the attention *weights* even matched; the result differs
because the **value** pulled from "a" `[4,0]` differs from "The" `[2,2]`. Context
enters through the values.)

Now let the **next layer** project these with its own key matrix `W_K²` (which
reads dimensions 0 and 2, say):

```
 k²(cat) after "The cat" :  [1.67,4.00,1.67,3.00] · W_K²  =  [1.67, 1.67]
 k²(cat) after "a cat"   :  [3.01,2.66,3.01,1.66] · W_K²  =  [3.01, 3.01]
```

```mermaid
flowchart TB
    subgraph A["context: “The cat”"]
        direction TB
        A1["cat attends to The, cat<br/>attn_out = [1.67, 2.00]"] --> A2["h¹(cat) = [1.67, 4.00, 1.67, 3.00]"]
        A2 --> A3["layer-2 key<br/>k²(cat) = [1.67, 1.67]"]
    end
    subgraph B["context: “a cat”"]
        direction TB
        B1["cat attends to a, cat<br/>attn_out = [3.01, 0.66]"] --> B2["h¹(cat) = [3.01, 2.66, 3.01, 1.66]"]
        B2 --> B3["layer-2 key<br/>k²(cat) = [3.01, 3.01]"]
    end
    A3 -.->|"same token, different context → different K/V"| B3
```

**`k²(cat)` is `[1.67,1.67]` in one sentence and `[3.01,3.01]` in the other.** A
deep-layer K/V is a function of the token's *whole preceding context*, not the
token id. (Only layer 1 — `k¹(cat) = [1,2]` regardless of what precedes — would be
per-token, and even that shifts once you add position, Part A.)

---

## Part C — Why you can't precompute all K/V (only cache it)

Put Parts A and B together: a token's K/V depends on *(token, position, entire
preceding context)*. The number of possible contexts is `vocab_size ^ length` —
astronomically large — so there is **no finite table** of "all K/V" to precompute.

What the **KV cache** does is the right-sized version of the idea:

- compute each `k`,`v` **once**, but only for the **actual tokens in the actual
  context of the running request**;
- causal masking freezes each position's context (it never sees the future), so a
  computed `k`,`v` never changes → safe to reuse for the rest of that generation.

And when two requests genuinely share the same context — an **identical prefix** of
tokens in the same order — their `k`,`v` really are identical, so vLLM **does**
reuse them instead of recomputing. That is **prefix caching**
([vLLM-inference Ch.03](../vllm-inference/03-kv-cache-paged-attention.md) /
[Ch.04](04-paged-attention.md)): "precompute and remember," applied to the one
case where it is valid.

## Recap

- `k = x·W_K`, but `x` is **not** just the embedding. It carries **position**
  (added before layer 1, or via RoPE) and **context** (deeper layers project the
  contextualized hidden state, not the embedding).
- We saw both with numbers: "cat" at position 1 vs 2 → different `k`,`v`; and "cat"
  after "The" vs after "a" → different `h¹` → different layer-2 `k²`.
- Therefore K/V can't be tabulated per token. The KV cache stores them per running
  sequence; vLLM reuses them across requests only for identical prefixes.

## Cross-references

- [Chapter 06](06-qkv-generation-and-kv-cache.md) — Q/K/V generation and the KV
  cache this chapter deepens.
- [Chapter 01](01-qkv-explained.md) — the attention math.
- [Chapter 04](04-paged-attention.md) — how the cache is stored in paged blocks.
- [vLLM-inference Ch.03](../vllm-inference/03-kv-cache-paged-attention.md) — the
  block allocator and prefix-cache hashing in real vLLM code.

---

Prev ← [06 · Q/K/V generation & the KV cache](06-qkv-generation-and-kv-cache.md) ·
Back to [README](README.md)
