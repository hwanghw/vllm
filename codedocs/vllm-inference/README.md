# How vLLM Does Inference — A Source-Code Learning Path

A guided reading path through vLLM's **V1** engine. Each chapter names the exact
files and functions to open (as clickable `path:line` anchors), with Mermaid
flowcharts / sequence diagrams for control flow and ASCII diagrams for memory
layout. Read the prose here, then open the source next to it.

> This is a *reading guide*, not a replacement for the code. Where the repo
> already ships an authoritative design doc (in [`docs/design/`](../../docs/design/)),
> each chapter links to it under **Cross-references**.

## The learning path

```mermaid
flowchart TD
    R["README — big picture &<br/>process architecture"] --> C1
    C1["01 · Request lifecycle<br/>generate() → tokens"] --> C2
    C2["02 · Scheduling &<br/>continuous batching"] --> C3
    C3["03 · KV cache &<br/>paged attention"] --> C4
    C4["04 · Prefill, decode,<br/>attention & sampling"] --> C5
    C5["05 · The optimized way<br/>CUDA graphs, spec decode, quant"] --> C6
    C6["06 · The distributed way<br/>TP / PP / DP, disaggregation"]

    subgraph BASICS["Fundamentals — how inference works"]
        C1
        C2
        C3
        C4
    end
    subgraph NEXT["Next step — optimized & distributed"]
        C5
        C6
    end
```

| Chapter | Question it answers |
| --- | --- |
| [01 · Request lifecycle](01-request-lifecycle.md) | How does a prompt travel from `llm.generate()` to generated text? |
| [02 · Scheduling & continuous batching](02-scheduling-continuous-batching.md) | How does vLLM decide which requests (and how many tokens) run each step? |
| [03 · KV cache & paged attention](03-kv-cache-paged-attention.md) | Where do keys/values live in GPU memory, and how does prefix caching reuse them? |
| [04 · Prefill, decode, attention & sampling](04-prefill-decode-attention.md) | What actually happens inside one forward pass, and how do prefill and decode differ? |
| [05 · The optimized way](05-optimizations.md) | CUDA graphs, `torch.compile`, chunked prefill, speculative decoding, quantization. |
| [06 · The distributed way](06-distributed.md) | Tensor/pipeline/data/expert parallelism, multi-process execution, disaggregated prefill. |

## The mental model (four ideas)

Everything downstream is an elaboration of these four ideas. Keep them in mind:

- **Paged attention** — the KV cache is not one contiguous buffer per request.
  It is a pool of fixed-size **blocks** (like OS memory pages). Each request
  holds a *block table* mapping its token positions to physical blocks. This
  kills fragmentation and enables sharing. → Chapter 03.
- **Continuous batching** — there is *no* separate "prefill phase" and "decode
  phase". Every engine step re-forms a batch from all in-flight requests and
  gives each a slice of a shared **token budget**. → Chapter 02.
- **Prefill vs decode** — *prefill* processes many prompt tokens at once
  (compute-bound); *decode* processes exactly one new token per request per step
  (memory-bandwidth-bound). They share one code path, differing only in shape. →
  Chapter 04.
- **Chunked prefill** — a long prompt's prefill is split across steps so it fits
  the token budget and rides in the same batch as other requests' decodes. It is
  an *emergent property* of the scheduler, not a separate code path. → Chapters 02 & 04.

## The V1 process architecture

vLLM V1 is **multi-process** to keep the GPU busy while the CPU does tokenization
and HTTP. Understanding the process split explains most of the code structure.

```mermaid
flowchart LR
    Client(["HTTP / Python<br/>client"])

    subgraph API["API server process(es)"]
        HTTP["OpenAI API handler<br/>+ InputProcessor (tokenize)<br/>+ OutputProcessor (detokenize)"]
    end

    subgraph CORE["EngineCore process<br/>(1 per data-parallel rank)"]
        SCHED["Scheduler<br/>+ KVCacheManager"]
        EXEC["Executor"]
    end

    subgraph WORKERS["GPU worker processes (1 per GPU)"]
        W0["Worker 0<br/>GPUModelRunner"]
        W1["Worker 1<br/>GPUModelRunner"]
    end

    Client -- HTTP --> HTTP
    HTTP -- "EngineCoreRequest (ZMQ)" --> SCHED
    SCHED --> EXEC
    EXEC -- "SchedulerOutput (shm)" --> W0 & W1
    W0 & W1 -- "sampled tokens" --> EXEC
    SCHED -- "EngineCoreOutputs (ZMQ)" --> HTTP
    HTTP -- "streamed text" --> Client
```

- **API server process** — HTTP, tokenization (`InputProcessor`), detokenization
  (`OutputProcessor`). Talks to the engine core over ZMQ. Default 1, scales with
  data parallelism.
- **EngineCore process** — owns the `Scheduler`, the `KVCacheManager`, and the
  executor. Runs a busy loop: schedule → execute → collect outputs. One per
  data-parallel rank.
- **GPU worker process** — one per GPU. Loads weights, runs the forward pass,
  owns its slice of the KV cache. Receives `SchedulerOutput` via shared memory.
- **DP coordinator process** (only with `--data-parallel-size > 1`) — load
  balances across engine-core ranks and synchronizes MoE forward passes.

For a deployment with `TP` tensor-parallel × `PP` pipeline-parallel × `DP`
data-parallel GPUs and `A` API servers: `A` API processes + `DP` engine-core
processes + (`TP`×`PP`×`DP`) worker processes (+1 coordinator if `DP>1`).

## How to use this guide

1. Read a chapter's prose top to bottom.
2. Open each `path:line` reference in your editor as you hit it — the anchors are
   clickable in most IDEs and on GitHub.
3. Run a tiny model locally (`LLM(model="facebook/opt-125m")`) and set
   breakpoints in `EngineCore.step()` and `Scheduler.schedule()` to watch the
   loop turn.
4. When a chapter says "recap → 03", you've already seen the mechanism; the later
   chapter only adds the optimization/distribution angle.

## Cross-references

- [`docs/design/arch_overview.md`](../../docs/design/arch_overview.md) — the
  canonical architecture overview (source of the process diagram above).
- [`docs/design/`](../../docs/design/) — deeper design notes on paged attention,
  prefix caching, CUDA graphs, `torch.compile`, multiprocessing, and more. Each
  chapter links the relevant ones.
