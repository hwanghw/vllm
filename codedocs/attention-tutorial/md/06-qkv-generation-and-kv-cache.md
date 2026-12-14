# 06 · How Q/K/V Are Generated & What the KV Cache Actually Holds

> Deep dive that expands two things the earlier chapters stated but didn't fully
> show: (a) the *projection* that turns a word into its Q, K, V vectors (Chapter
> 01 handed you the vectors ready-made), and (b) exactly what sits in vLLM's **KV
> cache** and how it grows (Chapters 02/04/05). Everything here is one small
> worked example you can check by hand.

> **No prior knowledge assumed.** You do *not* need to have read the other
> chapters. Part 0 below explains, from scratch, every term this chapter uses —
> what an embedding is, where `W_Q`/`W_K`/`W_V` come from, and how the sizes
> `d_model` and `d_head` are decided. (The other chapters add context but aren't
> required.)

## Part 0 — Where do all these numbers come from?

This chapter multiplies a token's **embedding** by three matrices **W_Q**, **W_K**,
**W_V**. Before the mechanics, here is plainly *where each of those comes from* —
no transformer background needed.

### A model is just a big pile of learned numbers

A language model is an enormous collection of numbers called **parameters** (or
**weights**) — millions to billions of them. There are two separate phases:

- **Training** (done **once**, by the model's creators): the model is shown huge
  amounts of text and repeatedly nudges *all* its numbers until it predicts the
  next word well. This is where every number — embeddings, `W_Q/W_K/W_V`, and the
  rest — gets its value.
- **Inference** (what vLLM does, and what this chapter is about): those numbers are
  now **frozen**, and we just *use* them to generate text. Nothing is learned at
  inference.

```mermaid
flowchart LR
    D["huge amounts of text"] --> T["TRAINING (once)<br/>tune ALL the numbers"]
    T --> M["the finished model =<br/>frozen learned numbers<br/>(embeddings, W_Q/W_K/W_V, ...)"]
    M --> I["INFERENCE (vLLM)<br/>look up & multiply those<br/>fixed numbers to make text"]
```

So whenever this chapter says *"learned matrix"*, it just means **a block of those
frozen numbers that training produced.** Our toy example hand-picks small numbers
in their place so you can follow the arithmetic.

### Where the embedding comes from

Text is first split into **tokens** (word-pieces), and each token is turned into an
integer **token id** — e.g. `"sat"` → id `8134`. The model holds an **embedding
table**: a big lookup table with **one row per token** in its vocabulary, where
each row is a vector of numbers. This table is part of the learned parameters.

Embedding a token = **looking up its row**. That row *is* the embedding `x`:

```
  "sat"  →  token id 8134  →  read row 8134 of the embedding table  →  x

  Embedding table  (learned;  vocab_size rows  ×  d_model columns)
          col0  col1  col2  col3
   id 0 [  .     .     .     .  ]
   id 1 [  .     .     .     .  ]
    ...
  id8134[ 1.0   0.0   0.0   1.0 ]   ← "sat"'s embedding  (our toy: x = [1,0,0,1])
    ...
```

An embedding is **not computed** — it's a learned row the model *looks up*. It's a
rough "meaning fingerprint" for the token; the attention layers then refine it
using context.

### Where W_Q, W_K, W_V come from

The model is a stack of **attention layers** (a real model has many — e.g. 32).
**Each layer owns its own three matrices** `W_Q`, `W_K`, `W_V`. They are also
**learned parameters** — more of those frozen numbers — living inside the layer.
(With multi-head attention, there is one set *per head*; see below.)

At inference they are constants. Training is what decided their values — i.e.
training decided *how* a token's embedding should be turned into a query, a key,
and a value. Our toy `4×2` matrices are stand-ins for those learned numbers.

**Are they different per token? No — the same matrices apply to every token.**
Within one layer (and one head), the *identical* `W_Q`/`W_K`/`W_V` multiply *every*
token's embedding. A token's `q`, `k`, `v` come out different **only because its
embedding differs**, not because the matrices differ. (In matrix form that's
`Q = X · W_Q`, where `X` stacks all token embeddings and the one `W_Q` hits every
row — Part 2 shows exactly this.) Where the matrices *do* differ:

| Across… | Same or different? | Why it matters |
| --- | --- | --- |
| tokens / positions / time steps | **same** (shared) | one `k`,`v` computed once stays valid → cacheable (Part 5) |
| heads in a layer | **different** | each head has its own `W_Q/W_K/W_V` (Part 6) |
| layers | **different** | every attention layer owns a full, separate set |

So a model with **L layers × H heads** holds **L × H** independent `W_Q/W_K/W_V`
sets (all frozen after training). A layer often stores one big matrix and *slices*
it into H heads, but conceptually it is L×H sets.

### How d_model and d_head are decided

These are **sizes**, and they are **design choices** (called *hyperparameters*) the
model's architects pick **before** training — they are *not* learned:

| Size | What it is | Decided how? | Typical | Our toy |
| --- | --- | --- | --- | --- |
| `d_model` | length of each embedding = the model's "width" | chosen by design | 768 · 4096 · 8192 | **4** |
| `num_heads` | how many attentions run in parallel (Part 6) | chosen by design | 8 · 32 · 64 | 2 (implied) |
| `d_head` | length of each `q`/`k`/`v` vector | **derived**: `d_model / num_heads` | 64 · 128 | **2** |

- Bigger `d_model` = more capacity, but more compute and memory.
- `d_head` is not chosen directly; the width `d_model` is **split evenly across the
  heads**, so `d_head = d_model / num_heads`. Example: `d_model=512`, `num_heads=8`
  → `d_head=64`.
- In our toy we use `d_model = 4` and follow a **single head** with `d_head = 2`
  (as if `num_heads = 2`). That is why each `W` below is `4 × 2`: it maps a
  `d_model=4` embedding down to a `d_head=2` vector.

With that grounding, the rest of the chapter is just arithmetic.

## Part 1 — Where Q, K, V actually come from

A token does not *have* a query, key, and value. It has **one** vector — its
**embedding** `x` (the looked-up row from Part 0) — and the model *manufactures*
Q, K, V from it by multiplying by the three learned matrices `W_Q`, `W_K`, `W_V`
(also from Part 0).

```
   embedding x   ──►  x · W_Q  =  q   (query)
   (one vector)  ──►  x · W_K  =  k   (key)
                 ──►  x · W_V  =  v   (value)
```

- `x` is the token's embedding: a row vector of length `d_model`.
- `W_Q`, `W_K`, `W_V` are learned weight matrices of shape `d_model × d_head`.
- The results `q`, `k`, `v` are row vectors of length `d_head` (usually **smaller**
  than `d_model` — the projection also shrinks the dimension).

That's the whole "generation" step: **three matrix multiplications per token.**

### Let's do one multiplication by hand

Take `d_model = 4` and `d_head = 2`. Here are the three weight matrices (4 rows, 2
columns each) — normally learned, here just chosen to keep the numbers clean:

```
        W_Q             W_K             W_V
      [ 1  0 ]        [ 1  1 ]        [ 2  0 ]
      [ 0  1 ]        [ 0  1 ]        [ 0  1 ]
      [ 0  1 ]        [ 1  1 ]        [ 0  2 ]
      [ 1  1 ]        [ 1  0 ]        [ 1  0 ]
```

Take the token **"sat"** with embedding `x = [1, 0, 0, 1]`. To get its query, dot
`x` with each **column** of `W_Q`:

```
 q = x · W_Q
   q[0] = [1,0,0,1] · column0 [1,0,0,1] = 1·1 + 0·0 + 0·0 + 1·1 = 2
   q[1] = [1,0,0,1] · column1 [0,1,1,1] = 1·0 + 0·1 + 0·1 + 1·1 = 1
 q_sat = [2, 1]
```

Same idea for the key and value:

```
 k_sat = x · W_K = [ (1·1+0·0+0·1+1·1), (1·1+0·1+0·1+1·0) ] = [2, 1]
 v_sat = x · W_V = [ (1·2+0·0+0·0+1·1), (1·0+0·1+0·2+1·0) ] = [3, 0]
```

So the single embedding `[1,0,0,1]` became **three** 2-D vectors:
`q=[2,1]`, `k=[2,1]`, `v=[3,0]`. Different matrices ⇒ different "views" of the same
token, exactly as Chapter 01's YouTube analogy described (what I *seek* / what I
*offer* / what I *give*).

## Part 2 — Q, K, V for a whole prompt

Now do that for every token in the prompt **"The cat sat"**. Using the same three
matrices and these embeddings:

```
 token   embedding x        →   q = x·W_Q   k = x·W_K   v = x·W_V
 The     [1, 0, 1, 0]           [1, 1]      [2, 2]      [2, 2]
 cat     [0, 2, 0, 1]           [1, 3]      [1, 2]      [1, 2]
 sat     [1, 0, 0, 1]           [2, 1]      [2, 1]      [3, 0]
```

Stacked, these are three matrices — one row per token:

```
        Q (3×2)        K (3×2)        V (3×2)
 The  [ 1  1 ]       [ 2  2 ]       [ 2  2 ]
 cat  [ 1  3 ]       [ 1  2 ]       [ 1  2 ]
 sat  [ 2  1 ]       [ 2  1 ]       [ 3  0 ]
```

This is the state right after the projections, for **one attention layer, one
head**. Hold this picture — the **K** and **V** matrices are what get cached.

## Part 3 — How attention is calculated (and prefill fills the cache)

Now the payoff: what "run attention" actually *means*, step by step, assuming
nothing.

**What attention is for.** Each token improves its own vector by pulling in
information from the other tokens that are relevant to it — "sat" should absorb a
lot from "cat" (its subject) and little from "The". Attention is the exact recipe
that decides *how much* to pull from each token, then does the pulling. It uses the
three vectors we built in Parts 1–2:

- the querying token's **query** `q` — "what am I looking for?"
- every token's **key** `k` — "what do I offer?"
- every token's **value** `v` — "the information I'll hand over"

**The recipe — four steps.** For the querying token, ranging over all tokens it is
allowed to look at:

```mermaid
flowchart LR
    Q["query q<br/>(the token asking)"] --> S["1 · SCORE<br/>q · each key<br/>= raw relevance"]
    S --> SC["2 · SCALE<br/>divide by √d_head"]
    SC --> SM["3 · SOFTMAX<br/>scores to weights<br/>(all positive, sum to 1)"]
    SM --> B["4 · BLEND<br/>weighted sum<br/>of the values"]
    B --> O["output<br/>context-aware vector"]
```

1. **Score** — dot the query with each key: `score = q · k`. A dot product is large
   when two vectors point the same way, so it measures **how relevant** that token
   is to the query. You get one number per token.
2. **Scale** — divide every score by `√d_head`. Large vectors make large dot
   products, which make the next step lopsided; dividing keeps them in a sane
   range. (Here `d_head = 2`, so divide by `√2 ≈ 1.414`.)
3. **Softmax** — turn the scores into **weights**: all positive and summing to 1 —
   i.e. "what fraction of my attention goes to each token." (Softmax raises `e` to
   each score and divides by the total, so a higher score gets a higher weight.)
4. **Blend** — the output is the **weighted sum of the values**:
   `output = Σ (weight × v)`. That sum is the querying token's new, context-aware
   vector.

**Now our prompt.** In a decoder (a text generator, Part 6 / Ch.02), the next word
is predicted from the **last** token, "sat". Its query `q_sat = [2,1]` attends over
the keys and values of all tokens so far — The, cat, sat.

*Steps 1–2* — score `q_sat` against each key, then scale by `√2 ≈ 1.414`:

```
 q_sat·k_The = [2,1]·[2,2] = 6   → 6/1.414 = 4.24
 q_sat·k_cat = [2,1]·[1,2] = 4   → 4/1.414 = 2.83
 q_sat·k_sat = [2,1]·[2,1] = 5   → 5/1.414 = 3.54
```

*Steps 3–4* — softmax the scaled scores into weights, then blend the values:

```
 weights:  The 0.576   cat 0.140   sat 0.284      (sum = 1)
 output = 0.576·[2,2] + 0.140·[1,2] + 0.284·[3,0]
        = [2.14, 1.43]
```

`[2.14, 1.43]` is "sat"'s context-aware vector (mostly a mix of The's and sat's
values). After the rest of the network it becomes the scores over the vocabulary
that pick the next token (say **"on"**).

### Why the query needs *every* past key and value

Re-read the recipe and notice what the query cannot skip. To produce its one output
vector, the query had to:

- **dot against every earlier token's key** (Step 1) — otherwise it has no weight
  for that token and literally cannot tell how much it matters, and
- **sum over every earlier token's value** (Step 4) — because the values are the
  actual information being mixed in.

So attention is *inherently* a look-back over all the tokens the query can see.
"sat" cannot compute its context vector without **The**'s and **cat**'s **keys**
(to get the weights) and their **values** (to get the content). Remove any single
past `k` or `v` and the weighted sum is simply wrong.

```
   q_sat  ── needs ──►  k_The k_cat k_sat   (to compute the weights)
          ── needs ──►  v_The v_cat v_sat   (to blend into the output)
```

That is **why attention needs the past K and V** — on *every* step, for *every*
new token. And because those past `k`/`v` never change once computed, we don't want
to recompute them each step — we **store** them. That store is the KV cache, which
we fill next.

**Here is the key event for this chapter — the cache gets filled.** During prefill
we computed `k` and `v` for all three prompt tokens. We **store them**:

```
   KV CACHE after prefill (one layer, one head)
   ┌──────┬───────────┬───────────┐
   │ pos  │  K row    │  V row    │
   ├──────┼───────────┼───────────┤
   │  0   │ The [2,2] │ The [2,2] │
   │  1   │ cat [1,2] │ cat [1,2] │
   │  2   │ sat [2,1] │ sat [3,0] │
   └──────┴───────────┴───────────┘
   (the Q rows are NOT stored — see Part 5)
```

## Part 4 — Decode: one new token, append to the cache

Now generate the next token after "on" (position 3). Decode processes **exactly
one** token. Its embedding (say `on = [0,1,1,0]`) is projected — **one** q, **one**
k, **one** v:

```
 q_on = [0,1,1,0]·W_Q = [0, 2]
 k_on = [0,1,1,0]·W_K = [1, 2]
 v_on = [0,1,1,0]·W_V = [0, 3]
```

**Append** `k_on`, `v_on` to the cache (it grows by one row); `q_on` is used right
away and thrown away:

```
   KV CACHE after decoding "on"
   ┌──────┬───────────┬───────────┐
   │ pos  │  K row    │  V row    │
   ├──────┼───────────┼───────────┤
   │  0   │ The [2,2] │ The [2,2] │
   │  1   │ cat [1,2] │ cat [1,2] │
   │  2   │ sat [2,1] │ sat [3,0] │
   │  3   │ on  [1,2] │ on  [0,3] │  ← newly appended this step
   └──────┴───────────┴───────────┘
```

Attention for "on": `q_on = [0,2]` reads **all four** cached keys/values (only
`k_on`,`v_on` were computed this step; `The/cat/sat` came free from the cache):

```
 scores: [0,2]·[2,2]=4 | ·[1,2]=4 | ·[2,1]=2 | ·[1,2]=4
 → weights ≈ The 0.31, cat 0.31, sat 0.08, on 0.31
 → output ≈ [1.15, 2.16]   → predict the next token, and repeat
```

Each decode step repeats this: **compute 1 new (q,k,v) → append (k,v) → attend
over the whole cache → emit 1 token.** The cache grows by exactly one row per step.

```mermaid
sequenceDiagram
    autonumber
    participant T as new token
    participant P as projections (W_Q/W_K/W_V)
    participant C as KV cache
    participant A as attention
    T->>P: embedding x
    P->>P: q = x·W_Q,  k = x·W_K,  v = x·W_V
    P->>C: append k, v   (cache grows +1 row)
    P->>A: q  (kept only for this step)
    C->>A: ALL past k, v  (reused, never recomputed)
    A-->>T: output, then next token
    Note over P,C: only k and v are stored (q is discarded)
```

## Part 5 — Why cache **K** and **V**, but not **Q**?

Part 3 showed a query needs *all* past keys and values. But should we also keep the
past *queries*? Look at what each vector is used for:

- A token's **k** and **v** are read by the queries of *every later token*, at
  *every future step*. "The"'s key/value are consulted when generating token 4, 5,
  6, … forever. → **worth storing.**
- A token's **q** is used **once** — only at the step that token is the newest one,
  to look back. After that step, that query is never needed again. → **discard it.**

```
        used by future steps?      → cache it?
   K         yes (every step)            ✅
   V         yes (every step)            ✅
   Q         no  (only its own step)     ❌
```

That asymmetry is the whole reason the cache is called the **KV** cache. Without
it, generating token `n` would recompute `k` and `v` for all `n-1` earlier tokens
every step — the quadratic waste Chapter 02 warned about.

### Why not precompute every token's K/V once, forever?

Tempting — `k = x·W_K` with frozen weights — but **K/V are not a property of the
token alone.** The `x` fed into the projection carries two extra things:

- **Position** — models fold in *where* a token sits, so the same token at two
  positions produces different `k`,`v`.
- **Context** — every layer after the first projects the *contextualized hidden
  state* from the layer below (not the raw embedding), so "cat" after "The" and
  "cat" after "a" get different `k`,`v`.

There are `vocab_size ^ length` possible contexts — no finite table to precompute.
So the KV cache stores `k`,`v` **once, only for the actual tokens of the running
request** (causal masking freezes each position's context, so they never change).
And when two requests share an identical prefix, vLLM reuses their `k`,`v` —
**prefix caching**
([vLLM-inference Ch.03](../vllm-inference/03-kv-cache-paged-attention.md) /
[Ch.04](04-paged-attention.md)).

➡️ **The full story, worked with numbers** — how position and context enter, the
residual stream that builds the hidden state layer by layer, and a "same token,
different context → different K/V" demonstration — is
[**Chapter 07 · The Residual Stream**](07-residual-stream-position-and-context.md).

## Part 6 — Scaling from our toy to a real model

Our example was **one layer, one head, `d_head = 2`**. A real model multiplies
this out:

- **Per layer, per head**, there is a separate `W_Q/W_K/W_V` and a separate slice
  of KV cache. The token's total cached footprint is the sum over all of them.
- Cache size per token ≈ `2 (K and V) × num_layers × num_kv_heads × head_size ×
  bytes`.

For **Llama-13B** (40 layers, hidden 5120, fp16) that is roughly
`2 × 40 × 5120 × 2 bytes ≈ 800 KB per token` — matching the *"up to 1.7 GB for a
single sequence"* figure from the [vLLM blog](https://blog.vllm.ai/2023/06/20/vllm.html)
(Ch.02/04). A single token's K/V is small; thousands of tokens across many
concurrent requests is what makes the cache huge.

> **Why `num_kv_heads`, not `num_heads`?** Modern models often use **grouped-query
> attention (GQA)**: many *query* heads share a smaller number of *key/value*
> heads. Fewer KV heads ⇒ a smaller cache. That's exactly why vLLM's cache shape
> (next part) is sized by `num_kv_heads`, which can be less than the number of
> query heads.

## Part 7 — How this cache is laid out in vLLM

Our little table (`pos → K row, V row`) is conceptually vLLM's KV cache. Chapter 05
showed the real tensor shape:

```
   [ num_blocks , 2 , block_size , num_kv_heads , head_size ]
        │          │       │            │            │
   pool of blocks  K/V   tokens per   KV heads    our d_head
                          block       (Part 6)    (=2 in our toy)
```

The one twist from [PagedAttention (Ch.04)](04-paged-attention.md): the rows aren't
one contiguous list — they're chopped into fixed-size **blocks** scattered in GPU
memory, with a **block table** mapping token positions to physical blocks. With
`block_size = 4`, our four tokens fill exactly one block:

```
   Logical positions (what attention sees):   0:The  1:cat  2:sat  3:on
                                                 │      │      │      │
   block table for this request:  [ 7 ]   ──►  physical block #7 in the pool
                                                 ▼
   Physical block #7 (block_size = 4 slots):
   ┌───────────┬───────────┬───────────┬───────────┐
   │ slot0     │ slot1     │ slot2     │ slot3     │
   │ K/V: The  │ K/V: cat  │ K/V: sat  │ K/V: on   │
   └───────────┴───────────┴───────────┴───────────┘
   token 5 would need a 2nd block (say #2); block table becomes [7, 2]
```

Mapping back to the real code you saw in [Chapter 05](05-attention-in-vllm.md):

- Projecting `x → q,k,v` happens inside the model's layer, just before the
  `Attention` module.
- **Appending** `k,v` to the block (our "cache grows +1 row") is
  `reshape_and_cache_flash(...)` writing via the `slot_mapping`
  (`flash_attn.py:1122`).
- **Reading all past k,v** for the query is `flash_attn_varlen_func(...)` following
  the `block_table` (`flash_attn.py:837`).

So the toy table in Parts 3–4 *is* what those two function calls do — just across
many layers, heads, blocks, and requests at once.

## Recap

- Q, K, V are **manufactured** from a token's single embedding by three learned
  matrix multiplies (`x·W_Q`, `x·W_K`, `x·W_V`) — that's the "generation" step.
- For a prompt, stack them into `Q`, `K`, `V` matrices (one row per token).
- **Prefill** computes k,v for all prompt tokens and **stores them** in the KV
  cache; **decode** computes one new (q,k,v) per step and **appends** k,v, growing
  the cache by one row.
- Only **K and V** are cached (reused by all future queries); **Q** is discarded
  after its step.
- Scaled up over layers × heads (and shrunk by GQA), this is vLLM's paged KV cache
  — written by `reshape_and_cache_flash` and read by `flash_attn_varlen_func`.

## Cross-references

- [Chapter 01](01-qkv-explained.md) — the attention math these vectors feed into.
- [Chapter 04](04-paged-attention.md) — why the cache is stored in scattered blocks.
- [Chapter 05](05-attention-in-vllm.md) — the exact functions that write/read it.
- Deep-dive on the block allocator in code:
  [vllm-inference ch.03](../vllm-inference/03-kv-cache-paged-attention.md).

---

Prev ← [05 · Attention inside vLLM](05-attention-in-vllm.md) · Back to
[README](README.md)
