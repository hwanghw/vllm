# 01 · Query, Key, Value — explained with a worked example

> Prerequisite: the [Part 0 intuition](README.md#part-0-why-attention-the-intuition).
> Goal: understand **exactly** how attention computes "how much should this word
> look at that word", with real numbers you can check by hand.

## The analogy that makes Q, K, V click

Think about **searching on YouTube**:

- You type a **Query**: *"how to poach an egg"*.
- YouTube compares your query against every video's **Key** (its title/tags).
- Where the query matches a key well, you get that video's **Value** (the actual
  video) ranked highly.

Attention does the same for words. Every word produces three vectors:

| Vector | Role | YouTube analogy |
| --- | --- | --- |
| **Query (Q)** | "What am I looking for?" | your search box text |
| **Key (K)** | "What do I offer / what am I about?" | a video's title |
| **Value (V)** | "The actual information I'll hand over" | the video itself |

A word's **query** is matched against **every** word's **key**. Good matches get
high weight, and the output is a weighted blend of the **values**.

> **Why three separate vectors and not just the word itself?** Because *similarity
> is not relevance.* The word "it" is not *similar* to "animal", but "animal" is
> highly *relevant* to "it". Separate learned Q/K/V let the model express "I (it)
> am looking for a noun to resolve" (query) vs "I (animal) am a noun you can
> resolve to" (key) — patterns that raw word similarity can't capture.
> *(This point is made well in the database analogy of the QKV write-ups linked
> at the end.)*

## Where do Q, K, V come from?

Each word starts as an **embedding** — a vector of numbers representing the word.
The model has three learned weight matrices `W_Q`, `W_K`, `W_V`. It multiplies
each word's embedding by each matrix to get that word's query, key, and value:

```
   embedding  ──►  × W_Q  ──►  Query
              ──►  × W_K  ──►  Key
              ──►  × W_V  ──►  Value
```

`W_Q`, `W_K`, `W_V` are **learned during training** — they are *how* the model
decides what each word "looks for", "offers", and "contributes". For this
tutorial we'll skip the multiplication and just hand you the resulting Q/K/V
vectors, so the attention math is clear.

> **Want the multiplication done with real numbers** — plus all Q/K/V for a whole
> prompt and how they fill the KV cache? That's
> [Chapter 06](06-qkv-generation-and-kv-cache.md).

## Scaled dot-product attention — the formula

The whole mechanism is one line (from *Attention Is All You Need*):

```
   Attention(Q, K, V) = softmax( Q·Kᵀ / √dₖ ) · V
```

Don't panic — we'll do it step by step with numbers. The pieces:

- **`Q·Kᵀ`** — dot products = similarity scores between a query and each key.
- **`√dₖ`** — divide by the square root of the key dimension, to keep numbers from
  getting huge (explained below).
- **`softmax`** — turn scores into weights that are positive and sum to 1.
- **`· V`** — weighted sum of the value vectors = the output.

## A fully worked example (follow along by hand)

Sentence: **"cat sat mat"** (3 words). We'll compute the new representation of the
word **"sat"** — i.e., what should "sat" pay attention to?

We are given these vectors (dimension `dₖ = 2`):

```
 word    Key (K)        Value (V)
 cat     [1.0, 0.0]     [10,  0]
 sat     [0.0, 1.0]     [ 0, 10]
 mat     [0.5, 1.0]     [ 5,  5]

 Query of "sat":  Q = [2.0, 0.0]
```

Read the values as "meaning fingerprints": cat's value points one way, sat's
another, mat's in between.

### Step 1 — score: dot the query against every key

The dot product `[a,b]·[c,d] = a·c + b·d`.

```
 score(sat → cat) = Q·K_cat = 2.0·1.0 + 0.0·0.0 = 2.0
 score(sat → sat) = Q·K_sat = 2.0·0.0 + 0.0·1.0 = 0.0
 score(sat → mat) = Q·K_mat = 2.0·0.5 + 0.0·1.0 = 1.0
```

So before normalizing, "sat" matches **cat** most (2.0), **mat** a little (1.0),
**itself** not at all (0.0).

### Step 2 — scale: divide by √dₖ

`dₖ = 2`, so `√dₖ ≈ 1.414`:

```
 2.0 / 1.414 = 1.414
 0.0 / 1.414 = 0.0
 1.0 / 1.414 = 0.707
```

> **Why scale?** With big vectors, dot products can grow large; feeding large
> numbers into softmax makes it "spiky" (all weight on one word) and its gradients
> tiny, which hurts learning. Dividing by √dₖ *"reduces the variance of the
> dot-product before the softmax"* (per the QKV explainer linked below), keeping
> training stable.

### Step 3 — softmax: scores → weights that sum to 1

Softmax exponentiates each score and divides by the total:

```
 e^1.414 = 4.11
 e^0.000 = 1.00
 e^0.707 = 2.03
 sum      = 7.14

 weight(cat) = 4.11 / 7.14 = 0.576
 weight(sat) = 1.00 / 7.14 = 0.140
 weight(mat) = 2.03 / 7.14 = 0.284
                              ─────
                    total  =  1.000  ✓
```

**"sat" will build its new meaning from 57.6% cat + 28.4% mat + 14.0% itself.**

```mermaid
flowchart LR
    sat(["sat (query)"])
    cat["cat"] ==>|0.576| sat
    matn["mat"] -->|0.284| sat
    self["sat"] -->|0.140| sat
    classDef hot fill:#2b6cb0,color:#fff;
    class cat hot
```

### Step 4 — blend: weighted sum of the value vectors

```
 output = 0.576·[10, 0] + 0.140·[0, 10] + 0.284·[5, 5]
        = [5.76, 0.00] + [0.00, 1.40] + [1.42, 1.42]
        = [7.18, 2.82]
```

**Result:** the new representation of "sat" is `[7.18, 2.82]` — heavily
cat-flavored (`x≈7.18`, close to cat's value `[10,0]`), with a touch of the
others. "sat" has absorbed context: it now "knows" its subject is the cat.

That is one attention computation, end to end. Every word does this
simultaneously (each with its own query), so all words get re-expressed in
context at once.

## The same thing, in matrix form

In practice we don't loop word by word; we stack all queries into a matrix `Q`,
all keys into `K`, all values into `V`, and compute every word's output in one
shot:

```
   scores  =  Q · Kᵀ          # every query · every key  →  (n × n) grid
   weights =  softmax(scores / √dₖ)   # normalize each row
   output  =  weights · V     # (n × n)·(n × dᵥ) → (n × dᵥ)
```

```
        K_cat K_sat K_mat                     the (n×n) "attention matrix":
 Q_cat [  .    .    .  ]        row = a word's query
 Q_sat [ .58  .14  .28 ]  ◄── the row we computed above
 Q_mat [  .    .    .  ]        each row sums to 1
```

Hold onto that **n × n attention matrix** — it is the villain of
[Chapter 03 (FlashAttention)](03-flashattention.md): for a 10,000-token prompt it
has 100,000,000 entries, and *that* is the memory bottleneck FlashAttention fixes.

## Multi-head attention — several attentions in parallel

One attention can only capture one kind of relationship. Real models run several
in parallel, called **heads**. Each head has its own `W_Q/W_K/W_V`, so each learns
a different pattern — e.g. one head tracks "which subject goes with this verb",
another tracks "which adjective modifies this noun".

```mermaid
flowchart TD
    X["word representations"] --> H1["head 1<br/>(subject↔verb)"]
    X --> H2["head 2<br/>(adjective↔noun)"]
    X --> H3["head 3<br/>(long-range refs)"]
    H1 & H2 & H3 --> C["concatenate<br/>+ mix (Wₒ)"] --> O["output"]
```

The heads' outputs are concatenated and mixed by another matrix. In the original
Transformer's base model there were **8 heads**, each of dimension **64**
(`d_model = 512 = 8 × 64`). This "number of heads" and "head size" will show up
directly in vLLM's KV-cache shape in [Chapter 05](05-attention-in-vllm.md).

> **Note for later:** the K and V vectors are exactly what vLLM stores in its **KV
> cache**. Chapter 02 explains why caching them saves enormous work during
> generation, and [Chapter 06](06-qkv-generation-and-kv-cache.md) walks through a
> worked example of the cache filling up token by token.

## Recap

- Each word emits **Query** ("what I seek"), **Key** ("what I offer"), **Value**
  ("what I give").
- Attention = `softmax(Q·Kᵀ / √dₖ) · V`: score by dot product, scale, softmax to
  weights, blend the values.
- Our worked example: "sat" ended up 57.6% cat — it absorbed context.
- **Multi-head** runs several attentions in parallel to capture different
  relationships.
- The **n×n attention matrix** and the **K/V vectors** are the two things the rest
  of this series is about (fast kernels, and caching/paging).

## Sources

- E. Pichka, *What is Q, K, V in the Transformer Architecture*:
  <https://epichka.com/blog/2023/qkv-transformer/>
- M. Brenndoerfer, *Query, Key, Value: The Foundation of Transformer Attention*:
  <https://mbrenndoerfer.com/writing/query-key-value-attention-mechanism>
- Vaswani et al., *Attention Is All You Need* (2017):
  <https://arxiv.org/abs/1706.03762>

---

Prev ← [README / intuition](README.md) · Next →
[02 · Transformers & decoder-only models](02-transformers-and-decoder-only.md)
