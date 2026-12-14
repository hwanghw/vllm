# vLLM Architecture, Explained From Zero

A companion tutorial to [`docs/design/arch_overview.md`](../../docs/design/arch_overview.md).

That design doc is excellent but assumes you already know what "inference",
"tokens", and "KV cache" mean. **This series assumes you know none of that.** It
walks the *same* sections in the *same* order, but stops to explain every concept
with a diagram, then shows you the **real code** behind it.

> Read the matching section of `arch_overview.md` first (it's short), then read
> the tutorial chapter here for the beginner explanation + code + sequence charts.

## Chapters (mirroring `arch_overview.md`)

| Tutorial chapter | Extends this section of `arch_overview.md` |
| --- | --- |
| [00 · What is LLM inference?](#part-0-what-is-llm-inference-read-this-first) *(below)* | — the background the design doc assumes |
| [01 · Entrypoints](01-entrypoints.md) | "Entrypoints" (LLM class, online serving) |
| [02 · The multi-process architecture](02-process-architecture.md) | "V1 Process Architecture" |
| [03 · The engine (the beating heart)](03-llm-engine.md) | "LLM Engine" |
| [04 · Worker, Model Runner, Model](04-worker-model-runner-model.md) | "Worker" / "Model Runner" / "Model" |
| [05 · VllmConfig & the class hierarchy](05-class-hierarchy-vllmconfig.md) | "Class Hierarchy" |

> Want the *other* angle — a deep-dive reading path organized by mechanism
> (scheduler, paged attention, sampling) rather than by architecture? See the
> sibling series in [`../vllm-inference/`](../vllm-inference/README.md). This
> series is the gentle on-ramp; that one goes deeper per subsystem.

---

# Part 0: What is LLM inference? (read this first)

Everything vLLM does is in service of one small loop. If you understand this
loop, the whole architecture makes sense. Let's build it up from nothing.

## An LLM is a next-token predictor

Strip away the hype. At runtime, a large language model is a function:

```
        text so far  ──►  [ the model ]  ──►  a probability for every possible next token
```

It does **not** output a sentence. It outputs a *score for each possible next
word-piece*. That's it. To get a sentence, you call it over and over.

## Step 1: text becomes tokens (numbers)

Models don't read letters; they read **tokens** — integer IDs for common
word-pieces. A **tokenizer** converts between the two. This is the "input
processing / tokenization" the design doc mentions.

```
   "The capital of France is"
            │  tokenizer.encode()
            ▼
   [ 464, 3139, 286, 4881, 318 ]      ← token IDs (what the model actually sees)
```

Going the other way — turning generated token IDs back into text — is
**detokenization** (`tokenizer.decode()`). vLLM does this at the very end.

## Step 2: one forward pass = one prediction

Feeding the token IDs through the model once is called a **forward pass**. Out
comes a vector of scores called **logits** — one score per token in the
vocabulary (often 32,000–150,000 numbers). We turn logits into an actual chosen
token by **sampling** (e.g. "pick the highest", or "pick randomly weighted by the
scores"):

```
   [464, 3139, 286, 4881, 318]  ──►  forward pass  ──►  logits: [ …151k scores… ]
                                                              │  sample()
                                                              ▼
                                                        token 6342  →  " Paris"
```

## Step 3: autoregression — do it again, and again

We append the new token to the sequence and run the model *again* to get the next
one. This loop — predict, append, repeat — is **autoregressive generation**:

```mermaid
flowchart LR
    A["tokens so far"] --> B["forward pass<br/>(the model)"]
    B --> C["logits<br/>(scores)"]
    C --> D["sample<br/>1 token"]
    D --> E{"stop token<br/>or max length?"}
    E -->|no| F["append token"]
    F --> A
    E -->|yes| G["decode to text<br/>= the answer"]
```

Generating "Paris is a city" is really four passes, each producing one token.
A 500-token answer is 500 forward passes. **This is why LLM serving is expensive**
— and why vLLM exists.

## Step 4: the KV cache — don't redo old work

Here's the key inefficiency. On every pass, the attention mechanism inside the
model needs some intermediate values (called **keys** and **values**, or **K**
and **V**) for *all previous tokens*. Naively, each new token would recompute K
and V for the entire history — quadratic waste.

Instead, we compute each token's K and V **once** and stash them in a **KV cache**.
Later passes just read the cache.

```
   Without KV cache (wasteful):        With KV cache (vLLM):
   pass 5 recomputes K,V for            pass 5 reuses cached K,V for
   tokens 1,2,3,4,5   ← redundant       tokens 1..4, computes only token 5
```

Managing this cache — how it's stored in GPU memory, reused, and shared between
users — is one of vLLM's biggest jobs (see the sibling series' chapter on paged
attention).

## Step 5: two very different phases — *prefill* and *decode*

The loop naturally splits into two kinds of work:

| Phase | What it does | Shape | Feels like |
| --- | --- | --- | --- |
| **Prefill** | Process the *whole prompt* at once to fill the KV cache | many tokens in one pass | reading the question |
| **Decode** | Generate output tokens **one at a time** | one token per pass | writing the answer |

```
   PROMPT ("The capital of France is")            OUTPUT
   ┌──────────── prefill ────────────┐   ┌──── decode ────┬──── decode ────┬─ …
   process all 5 prompt tokens,          generate " Paris"   generate " ,"    …
   fill KV cache for positions 1..5      (1 token)           (1 token)
```

Prefill is **compute-heavy** (lots of math at once). Decode is
**memory-heavy** (little math, but must read the whole KV cache each step). vLLM
is engineered around this difference.

## Step 6: serving *many* users at once

A real server has hundreds of concurrent requests, each at a different point in
its loop. vLLM constantly re-packs all of them into one efficient GPU batch every
step — this is **continuous batching**. Making that fast, and doing it across
many GPUs, is what the rest of the architecture is about.

## How this maps to `arch_overview.md`

Now the design doc's sections have meaning:

```mermaid
flowchart TD
    U(["You: llm.generate('...')"]) --> E["ENTRYPOINTS<br/>(ch 01)<br/>the front door"]
    E --> P["PROCESS ARCHITECTURE<br/>(ch 02)<br/>which OS process does what"]
    P --> EN["ENGINE<br/>(ch 03)<br/>runs the predict→append loop:<br/>tokenize · schedule · execute · detokenize"]
    EN --> W["WORKER + MODEL RUNNER + MODEL<br/>(ch 04)<br/>runs one forward pass on a GPU"]
    W --> CFG["VllmConfig<br/>(ch 05)<br/>the settings every layer reads"]
```

- **Entrypoints** — how you hand vLLM a prompt (Python `LLM` or an HTTP server).
- **Process architecture** — vLLM splits the work across several OS processes so
  the GPU never waits on Python.
- **LLM Engine** — the object that actually runs Steps 1–4 above in a loop.
- **Worker / Model Runner / Model** — the part that performs one forward pass on
  one GPU.
- **VllmConfig** — one settings object threaded through everything.

Turn to **[Chapter 01 · Entrypoints](01-entrypoints.md)** to see the front door,
with real code.
