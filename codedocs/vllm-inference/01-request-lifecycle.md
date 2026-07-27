# 01 · Request Lifecycle — from `generate()` to tokens

**Goal:** trace a single prompt from the Python/HTTP entry point, through
tokenization, into the engine loop, and back out as generated text. This chapter
is the skeleton; later chapters zoom into the scheduler (02), KV cache (03), and
the forward pass (04).

## The one-paragraph summary

You call `llm.generate(prompt)`. The **InputProcessor** tokenizes the prompt into
an `EngineCoreRequest`. That request crosses into the **EngineCore** process
(in-process for offline, over ZMQ for the server) and is handed to the
**Scheduler**. The engine then spins a loop: each turn the scheduler picks work,
the **Executor** runs the model on the GPU workers, and sampled token IDs come
back. The **OutputProcessor** detokenizes those IDs into text and applies stop
conditions, yielding a `RequestOutput`. The loop repeats until the request
finishes.

## The layers

```mermaid
flowchart TD
    subgraph FRONT["Front end (API server / Python process)"]
        LLM["LLM.generate()<br/>vllm/entrypoints/llm.py:411"]
        IP["InputProcessor.process_inputs()<br/>tokenize + multimodal<br/>vllm/v1/engine/input_processor.py:242"]
        OP["OutputProcessor.process_outputs()<br/>detokenize + stop checks<br/>vllm/v1/engine/output_processor.py:586"]
        CC["EngineCoreClient<br/>in-proc OR ZMQ transport<br/>vllm/v1/engine/core_client.py"]
    end

    subgraph BACK["EngineCore process"]
        EC["EngineCore.step()<br/>vllm/v1/engine/core.py:581"]
        SCHED["Scheduler.schedule()<br/>→ chapter 02"]
        EXE["Executor.execute_model()<br/>→ chapter 06"]
    end

    LLM --> IP --> CC
    CC -- "EngineCoreRequest" --> EC
    EC --> SCHED --> EXE
    EXE -- "sampled tokens" --> EC
    EC -- "EngineCoreOutputs" --> CC
    CC --> OP --> LLM
```

### Entry points

- **Offline batch (`LLM`)** — `LLM` is a thin façade: `LLM`
  (`vllm/entrypoints/llm.py:66`), `generate()` (`vllm/entrypoints/llm.py:411`).
  The actual drive loop lives in the mixin `OfflineInferenceMixin`
  (`vllm/entrypoints/offline_utils.py:49`): `_add_request()`
  (`offline_utils.py:552`) feeds requests in, and `_run_engine()`
  (`offline_utils.py:573`) repeatedly calls `self.llm_engine.step()` until every
  request is finished, collecting `RequestOutput`s.
- **Online serving (`AsyncLLM`)** — `vllm/entrypoints/openai/api_server.py`
  bootstraps uvicorn and builds an `AsyncLLM`. Route handlers call
  `engine_client.generate(...)`, an async generator that streams tokens back over
  HTTP.

### The engine layer

There are two engine front ends over the *same* `EngineCore`:

- **`LLMEngine`** (synchronous, offline) — `vllm/v1/engine/llm_engine.py:48`.
  `add_request()` (`llm_engine.py:218`) tokenizes then forwards to the core;
  `step()` (`llm_engine.py:296`) does one turn: pull `EngineCoreOutputs` → run
  the `OutputProcessor` (detokenize) → apply stop strings → return
  `RequestOutput`s.
- **`AsyncLLM`** (asynchronous, server) — same responsibilities, but
  `add_request` and a background output-handler task run concurrently so
  tokenization/detokenization overlap with GPU work.

Both talk to the core through an **`EngineCoreClient`**
(`vllm/v1/engine/core_client.py`), which has two shapes:

- **`InprocClient`** — runs `EngineCore` in the same process; `step()` is a direct
  method call. Simplest to read and debug.
- **`SyncMPClient` / `AsyncMPClient`** — run a separate `EngineCoreProc` and talk
  to it over **ZMQ**. This is the multi-process server path.

### The engine core (the loop owner)

`EngineCore` (`vllm/v1/engine/core.py:103`) is where scheduling meets execution:

- `add_request()` (`core.py:436`) pushes a `Request` into the scheduler.
- `step()` (`core.py:581`) is the atomic inference step:
  `scheduler.schedule()` → `model_executor.execute_model(...)` →
  `scheduler.update_from_output(...)` → returns `EngineCoreOutputs`.
- `EngineCoreProc.run_busy_loop()` (`core.py:1374`) wraps `step()` for the
  multi-process server: drain the input queue (new requests / aborts), run a
  step, push outputs to the output queue — forever.
- `DPEngineCoreProc` (`core.py:1868`) is the data-parallel variant (→ chapter 06).

### Tokenize in, detokenize out

- **In:** `InputProcessor.process_inputs()`
  (`vllm/v1/engine/input_processor.py:242`) validates sampling params, renders and
  tokenizes the prompt, processes multimodal inputs, and produces an
  `EngineCoreRequest`.
- **Out:** `OutputProcessor.process_outputs()`
  (`vllm/v1/engine/output_processor.py:586`) turns `EngineCoreOutput`s into
  detokenized text (via `vllm/v1/engine/detokenizer.py`), applies stop
  conditions, and pushes `RequestOutput`s to per-request collectors.

## The sequence, end to end

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant LLM as LLM / AsyncLLM
    participant IP as InputProcessor
    participant CC as EngineCoreClient
    participant EC as EngineCore
    participant SCH as Scheduler
    participant EX as Executor (GPU workers)
    participant OP as OutputProcessor

    User->>LLM: generate(prompt, sampling_params)
    LLM->>IP: process_inputs(prompt)
    IP-->>LLM: EngineCoreRequest (token ids)
    LLM->>CC: add_request(EngineCoreRequest)
    CC->>EC: (in-proc call OR ZMQ)
    EC->>SCH: add_request(Request)

    loop each engine step until finished
        EC->>SCH: schedule()
        SCH-->>EC: SchedulerOutput
        EC->>EX: execute_model(SchedulerOutput)
        EX-->>EC: sampled token ids
        EC->>SCH: update_from_output(...)
        SCH-->>EC: EngineCoreOutputs
        EC-->>CC: EngineCoreOutputs
        CC->>OP: process_outputs(...)
        OP-->>User: RequestOutput (streamed text)
    end
```

## The data that flows

| Struct | Where | Role |
| --- | --- | --- |
| `EngineCoreRequest` | `vllm/v1/engine/__init__.py` | `msgspec.Struct` carrying token ids + params across the process boundary (in). |
| `Request` | `vllm/v1/request.py:59` | The engine-internal, mutable request: `prompt_token_ids`, `output_token_ids`, `num_computed_tokens`, status, KV/structured-output state. Lives for the whole request. |
| `SchedulerOutput` | `vllm/v1/core/sched/output.py:193` | The per-step instruction set from scheduler → runner (→ chapter 02). |
| `EngineCoreOutputs` | `vllm/v1/engine/__init__.py` | Results back to the front end (sampled ids, finish reasons). |
| `SamplingParams` | `vllm/sampling_params.py` | User's decode config carried on every request. |

## Read these files, in this order

1. `vllm/entrypoints/llm.py:411` — `generate()`: where a user starts.
2. `vllm/entrypoints/offline_utils.py:573` — `_run_engine()`: the offline drive loop.
3. `vllm/v1/engine/llm_engine.py:296` — `LLMEngine.step()`: the whole turn, concisely.
4. `vllm/v1/engine/core.py:581` — `EngineCore.step()`: schedule → execute → update.
5. `vllm/v1/engine/core.py:1374` — `run_busy_loop()`: the multi-process heartbeat.
6. `vllm/v1/request.py:59` + `vllm/v1/engine/__init__.py` — the data structures.
7. `vllm/v1/engine/input_processor.py:242` & `vllm/v1/engine/output_processor.py:586` — tokenize / detokenize.

## Cross-references

- [`docs/design/arch_overview.md`](../../docs/design/arch_overview.md) — entry
  points and the V1 process architecture.
- [`docs/design/multiprocessing.md`](../../docs/design/multiprocessing.md) — why
  and how the front end and engine core are separate processes.

---

Next → [02 · Scheduling & continuous batching](02-scheduling-continuous-batching.md)
