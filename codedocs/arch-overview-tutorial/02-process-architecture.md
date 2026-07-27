# 02 · The Multi-Process Architecture

> Extends the **"V1 Process Architecture"** section of
> [`arch_overview.md`](../../docs/design/arch_overview.md).

## First, why more than one process at all?

A GPU is fast; Python is slow. If a single Python process had to (a) receive
HTTP, (b) tokenize text, (c) run the GPU, and (d) detokenize results, the GPU
would sit **idle** waiting for the CPU to finish (a), (b), (d). That's wasted
money.

vLLM's fix: split the jobs across **separate OS processes** that run at the same
time. While the GPU crunches step *N*, another process is already tokenizing the
requests for step *N+1*. Nothing waits.

> A **process** is an independent running program with its own memory. Separate
> processes can't just call each other's functions — they pass messages. vLLM
> uses **ZMQ** (a message library) between the front end and the engine, and
> **shared memory** between the engine and the GPU workers.

## The cast of processes

```mermaid
flowchart TB
    Client(["HTTP / Python client"])

    subgraph API["① API server process(es)"]
        H["• receive HTTP<br/>• tokenize (text → token IDs)<br/>• detokenize (token IDs → text)<br/>• stream results back"]
    end

    subgraph CORE["② EngineCore process (1 per DP rank)"]
        S["• Scheduler (who runs this step)<br/>• KV cache manager<br/>• the busy loop"]
    end

    subgraph WK["③ GPU worker processes (1 per GPU)"]
        W0["Worker 0<br/>weights + KV cache<br/>+ forward pass"]
        W1["Worker 1"]
    end

    COORD["④ DP Coordinator<br/>(only if data-parallel)"]

    Client -->|HTTP| H
    H -->|"EngineCoreRequest<br/>(ZMQ message)"| S
    S -->|"SchedulerOutput<br/>(shared memory)"| W0 & W1
    W0 & W1 -->|sampled tokens| S
    S -->|"EngineCoreOutputs<br/>(ZMQ message)"| H
    H -->|streamed text| Client
    COORD -.->|load balance| S
```

### ① API server process — the translator

Talks HTTP, turns your text into token IDs (Part 0, Step 1), and turns generated
token IDs back into text at the end. It does **no GPU math**. It forwards a
compact `EngineCoreRequest` (just token IDs + sampling params) to the engine over
ZMQ.

- Default: **1** process (scales up with data parallelism).
- Code: `vllm/entrypoints/openai/api_server.py`, `vllm/v1/utils.py`.

### ② EngineCore process — the brain

Owns the **Scheduler** (decides which requests run each step) and the **KV cache
manager** (Part 0, Step 4). It runs the never-ending *busy loop*: pull new
requests → schedule a batch → tell the workers to run the model → send outputs
back.

- **1 per data-parallel rank** (just 1 in a normal single-model setup).
- Code: `vllm/v1/engine/core.py`, `vllm/v1/engine/utils.py`.

Here is the actual loop it runs — remarkably small:

```python
# vllm/v1/engine/core.py:1374
def run_busy_loop(self):
    """Core busy loop of the EngineCore."""
    while self._handle_shutdown():
        self._process_input_queue()    # 1) grab any newly-arrived requests
        self._process_engine_step()    # 2) run ONE step, push outputs out
```

`_process_engine_step` just calls `self.step_fn()` (the engine `step()` we dissect
in Chapter 03) and drops the results onto the output queue
(`vllm/v1/engine/core.py:1415`).

### ③ GPU worker processes — the muscle

Each GPU gets **one dedicated worker process**. It holds that GPU's copy (or
shard) of the model weights and its slice of the KV cache, and it does the actual
forward passes. Workers receive the per-step plan (`SchedulerOutput`) from the
engine via a fast shared-memory channel.

- **1 per GPU.** Total workers = `tensor_parallel × pipeline_parallel` per engine.
- Code: `vllm/v1/executor/multiproc_executor.py`, `vllm/v1/worker/gpu_worker.py`.
- Details in [Chapter 04](04-worker-model-runner-model.md).

### ④ DP Coordinator — the traffic cop (conditional)

Only exists when you run **data parallelism** (`--data-parallel-size > 1`, i.e.
several full copies of the model). It balances incoming requests across the
copies and synchronizes them for MoE models.

- **1** process, and only when `DP > 1`.
- Code: `vllm/v1/engine/coordinator.py`.

## How many processes will I have?

The design doc gives the formula. Restated simply: for `A` API servers, `DP` data
parallel, `PP` pipeline stages, `TP` tensor-parallel shards, and `N = DP·PP·TP`
GPUs:

```
   total = A  +  DP  +  N  ( + 1 if DP > 1 )
           │     │      │
     API servers │   one worker per GPU
             engine cores
```

Two worked examples straight from the design doc:

```
   vllm serve -tp=4           (4 GPUs, one model, tensor-parallel)
   = 1 API + 1 engine + 4 workers                       = 6 processes

   vllm serve -tp=2 -dp=4     (8 GPUs, 4 model copies × 2 shards each)
   = 4 API + 4 engines + 8 workers + 1 coordinator      = 17 processes
```

Don't worry about *what* TP/DP/PP mean yet — [Chapter 04](04-worker-model-runner-model.md)
and the sibling series' distributed chapter cover them. For now, the takeaway is:
**more GPUs and more parallelism = more processes, following that formula.**

## The life of one request, across processes

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as ① API server
    participant EC as ② EngineCore
    participant W as ③ GPU workers
    Client->>API: "The capital of France is"
    API->>API: tokenize → [464, 3139, 286, 4881, 318]
    API->>EC: EngineCoreRequest (ZMQ)
    loop busy loop, many steps
        EC->>EC: Scheduler picks the batch
        EC->>W: SchedulerOutput (shared mem)
        W->>W: forward pass → sample 1 token
        W-->>EC: token id
        EC-->>API: EngineCoreOutputs (ZMQ)
        API->>API: detokenize → " Paris"
        API-->>Client: stream " Paris"
    end
```

Notice how each process does one job and hands off. That hand-off is exactly what
lets the GPU worker stay busy while the API server is off tokenizing the next
request.

## Recap

- vLLM is **multi-process** so the GPU never waits on Python.
- Four roles: **API server** (translate), **EngineCore** (brain/loop), **GPU
  workers** (muscle), **DP coordinator** (traffic cop, only with data
  parallelism).
- Process count follows `A + DP + N (+1)`.
- Next we crack open the EngineCore's `step()` — the single most important
  function in vLLM.

## Cross-references

- [`docs/design/multiprocessing.md`](../../docs/design/multiprocessing.md) — the
  process split and IPC in depth.

---

Prev ← [01 · Entrypoints](01-entrypoints.md) · Next →
[03 · The engine (the beating heart)](03-llm-engine.md)
