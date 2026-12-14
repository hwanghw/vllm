# 02 · Scheduling & Continuous Batching

**Goal:** understand the single most important idea in vLLM throughput — the
scheduler picks, every step, *which* requests run and *how many tokens* each
computes, from one shared budget. There is no prefill phase and no decode phase.

## The key insight: one budget, no phases

Read the docstring at the top of `Scheduler.schedule()`
(`vllm/v1/core/sched/scheduler.py:427`). It states outright that there is *no
"decode phase" or "prefill phase"*. Instead:

- Each request tracks `num_computed_tokens` (how far it's been processed) and a
  target `num_tokens_with_spec` (prompt + generated + speculative tokens).
- Each step, the scheduler distributes a **token budget** across requests so each
  one's `num_computed_tokens` advances toward its target.
- A brand-new request with a 2000-token prompt and an old request needing 1 decode
  token are treated uniformly: they just ask for different numbers of tokens.

This single mechanism yields **continuous batching**, **chunked prefill**, and
prefill/decode mixing for free.

## The two queues

```
              add_request()
                   │
                   ▼
        ┌──────────────────────┐      preempted (out of KV blocks)
        │   waiting  (queue)   │◄───────────────────────────┐
        │  FCFS or priority    │                            │
        └──────────┬───────────┘                            │
                   │ pulled in when budget remains          │
                   ▼                                         │
        ┌──────────────────────┐                            │
        │   running  (list)    │────────────────────────────┘
        │  scheduled each step │
        └──────────┬───────────┘
                   │ finished
                   ▼
                 done
```

- `self.waiting` (`scheduler.py:182`) — a policy-ordered queue (FCFS or priority;
  see `vllm/v1/core/sched/request_queue.py`) of requests not yet running.
- `self.running` (`scheduler.py:185`) — the list of requests actively being
  computed. The scheduler walks these **first** each step.

## One `schedule()` pass

```mermaid
flowchart TD
    START([schedule called]) --> BUDGET["token_budget = max_num_batched_tokens"]
    BUDGET --> RUNLOOP{"for each req in<br/>self.running"}

    RUNLOOP -->|"has budget"| NEWTOK["num_new_tokens =<br/>min(remaining prompt+gen,<br/>token_budget,<br/>long_prefill_threshold)"]
    NEWTOK --> ALLOC{"KV blocks<br/>available?"}
    ALLOC -->|yes| APPEND["allocate_slots();<br/>add to batch;<br/>token_budget -= num_new_tokens"]
    ALLOC -->|"no"| PREEMPT["preempt tail of running<br/>→ back to waiting<br/>(scheduler.py:603)"]
    PREEMPT --> RUNLOOP
    APPEND --> RUNLOOP

    RUNLOOP -->|"budget left &<br/>running exhausted"| WAITLOOP{"pull from<br/>self.waiting"}
    WAITLOOP -->|"fits budget & KV"| ADMIT["get_computed_blocks()<br/>(prefix cache hit);<br/>allocate_slots();<br/>move to running"]
    ADMIT --> WAITLOOP
    WAITLOOP -->|"budget = 0 OR<br/>no KV OR empty"| OUT([return SchedulerOutput])
    RUNLOOP -->|"budget = 0"| OUT
```

Key points inside the loop:

- **Running first.** Already-admitted requests get priority so in-flight work
  finishes; only leftover budget admits new work from `waiting`.
- **Preemption.** If a running request needs a new KV block and the pool is
  empty, the scheduler evicts the *tail* of `running` back to `waiting`
  (`scheduler.py:603`), freeing its blocks. Those requests resume later.
- **Prefix caching on admit.** When pulling from `waiting`, the scheduler asks the
  KV cache for already-computed prefix blocks (`get_computed_blocks`) so a shared
  prompt prefix is never recomputed (→ chapter 03).

## Chunked prefill falls out of the budget

There is no `chunked_prefill()` function. When a request's remaining prompt is
larger than the leftover `token_budget` (or exceeds `long_prefill_token_threshold`),
the scheduler simply clips `num_new_tokens` to what fits
(`scheduler.py:507`-ish). The request computes that many tokens this step and the
rest next step — its `num_computed_tokens` advances chunk by chunk. That is
chunked prefill.

Because the budget is shared, a long prefill *chunk* and several *decode* tokens
from other requests land in the **same** batch:

```
 Engine step:   t0        t1        t2        t3        t4
               ────────────────────────────────────────────
 Req A (long   [==chunk1==][==chunk2==][=chunk3=]·         ·     prefill (chunked)
   prompt)                                        └ decode ┘
 Req B (short   [=prefill=]· · · · · · · · · · · · · · · · ·     then decodes
   prompt)                 d    d    d    d    d
 Req C (arrives      [====prefill====]· · · · · · · · · · ·
   at t1)                            d    d    d    d
               ────────────────────────────────────────────
 Batch content:  A1+B     A2+Bd+Cpf  A3+Bd+Cd  Bd+Cd   Bd+Cd    ← mixed each step
```

Each column is one `execute_model` call. This mixing keeps the GPU saturated
(prefill is compute-bound, decode is bandwidth-bound; blending them uses both).

## The output contract: `SchedulerOutput`

`schedule()` returns a `SchedulerOutput` (`vllm/v1/core/sched/output.py:193`) —
the *only* thing the model runner needs to execute a step. It carries:

- `NewRequestData` (`output.py:35`) — requests entering the batch (prompt ids,
  block ids, sampling params).
- `CachedRequestData` (`output.py:116`) — requests continuing (their new block
  ids and resumed positions).
- `num_scheduled_tokens` per request — how many tokens each computes this step
  (the whole prefill/decode distinction, reduced to a number).
- spec-decode tokens, encoder inputs, finished IDs, KV-connector metadata.

After the model runs, `update_from_output()` (`scheduler.py:1580`) ingests the
sampled tokens, appends them to each `Request`, checks stop conditions, frees KV
blocks for finished requests, and builds `EngineCoreOutputs`.

## Async scheduling (overlap)

`vllm/v1/core/sched/async_scheduler.py` is a subclass that adjusts token
bookkeeping so scheduling of step *N+1* can overlap the GPU execution of step
*N*, hiding CPU scheduling latency behind GPU compute. Same contract, more
pipelining.

## Read these files, in this order

1. `vllm/v1/core/sched/scheduler.py:427` — `schedule()` and its docstring (the core idea).
2. `vllm/v1/core/sched/output.py:193` — `SchedulerOutput` / `NewRequestData` / `CachedRequestData`.
3. `vllm/v1/core/sched/scheduler.py:1580` — `update_from_output()`: closing the loop.
4. `vllm/v1/core/sched/scheduler.py:603` — the preemption path.
5. `vllm/v1/core/sched/request_queue.py` — FCFS vs priority ordering.
6. `vllm/v1/core/sched/interface.py` — the `SchedulerInterface` contract.
7. `vllm/v1/core/sched/async_scheduler.py` — the overlap variant.

## Cross-references

- The `schedule()` docstring is the best "design doc" for this topic — read it in
  full.
- [Chapter 03](03-kv-cache-paged-attention.md) — `allocate_slots` /
  `get_computed_blocks`, the KV side of admission and preemption.

---

Prev ← [01 · Request lifecycle](01-request-lifecycle.md) · Next →
[03 · KV cache & paged attention](03-kv-cache-paged-attention.md)
