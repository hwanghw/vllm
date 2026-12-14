# 03 · The Engine — the beating heart

> Extends the **"LLM Engine"** section of
> [`arch_overview.md`](../../docs/design/arch_overview.md).

This is the most important chapter. The engine is the object that runs the
predict → append loop from [Part 0](README.md#part-0-what-is-llm-inference-read-this-first),
turning the four abstract jobs the design doc lists into real function calls.

> **⚠️ A path note for this codebase.** The design doc's "LLM Engine" section
> links to `vllm/engine/llm_engine.py` and `vllm/engine/async_llm_engine.py`.
> Those are the older **V0** files. The engine that actually runs in this tree is
> **V1**:
>
> | Design doc says | Actually runs (V1) |
> | --- | --- |
> | `vllm/engine/llm_engine.py` → `LLMEngine` | `vllm/v1/engine/llm_engine.py` → `LLMEngine` |
> | `vllm/engine/async_llm_engine.py` → `AsyncLLMEngine` | `vllm/v1/engine/async_llm.py` → **`AsyncLLM`** |
>
> The *concepts* in the design doc are exactly right; just read the V1 files. This
> chapter uses V1 throughout.

## The four jobs, and where they live

The design doc says the engine handles four things. Here is each, mapped to code:

```mermaid
flowchart LR
    IN["1 · Input processing<br/>text → token IDs"] --> SCH["2 · Scheduling<br/>who runs this step"]
    SCH --> EXE["3 · Model execution<br/>run the forward pass"]
    EXE --> OUT["4 · Output processing<br/>token IDs → text"]
```

| Job | What it means (Part 0) | Code |
| --- | --- | --- |
| Input processing | Tokenize the prompt (Step 1) | `vllm/v1/engine/input_processor.py` |
| Scheduling | Pick which requests & how many tokens run (Step 6) | `vllm/v1/core/sched/scheduler.py` |
| Model execution | One forward pass (Steps 2–4) | `vllm/v1/executor/…` → `vllm/v1/worker/…` |
| Output processing | Detokenize + check stop conditions | `vllm/v1/engine/output_processor.py` |

## Two engines, one core

There are two engine front ends, but they wrap the **same** inner `EngineCore`:

- **`LLMEngine`** (`vllm/v1/engine/llm_engine.py`) — **synchronous**, used offline.
  You call `step()` yourself in a loop (remember Chapter 01's `while` loop).
- **`AsyncLLM`** (`vllm/v1/engine/async_llm.py`) — **asynchronous**, used by the
  server. A background task calls the loop for you and streams tokens out.

```mermaid
flowchart TD
    subgraph FRONT["Front end (API server process)"]
        LE["LLMEngine (sync)<br/>OR<br/>AsyncLLM (async)"]
    end
    subgraph BACK["EngineCore process"]
        ECORE["EngineCore<br/>Scheduler + Executor"]
    end
    LE <-->|"in-process call OR ZMQ"| ECORE
```

## `LLMEngine.step()` — one turn of the outer loop

Recall from Chapter 01 that offline `generate()` just calls `step()` over and
over. Here is what one `step()` does on the **front-end** side
(`vllm/v1/engine/llm_engine.py:296`, trimmed):

```python
def step(self) -> list[RequestOutput]:
    # 1) Ask the engine core for the latest results
    outputs = self.engine_core.get_output()

    # 2) Turn token IDs into text, apply stop conditions
    processed = self.output_processor.process_outputs(outputs.outputs, ...)

    # 3) Stop any request that just hit a stop-string
    self.engine_core.abort_requests(processed.reqs_to_abort)

    # 4) (record stats)
    return processed.request_outputs
```

So the *front-end* `step()` is mostly **job #4 (output processing)**. The heavy
lifting — scheduling and running the model — happens inside `engine_core`. Let's
go there.

## `EngineCore.step()` — where the magic happens

This is the function to memorize. It is jobs #2 and #3, and it's tiny
(`vllm/v1/engine/core.py:581`, trimmed):

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    # nothing to do?
    if not self.scheduler.has_requests():
        return {}, False

    # (2) SCHEDULE: choose the batch for this step
    scheduler_output = self.scheduler.schedule(...)

    # (3) EXECUTE: run the model forward pass on the GPU workers
    future = self.model_executor.execute_model(scheduler_output, non_block=True)
    model_output = future.result()
    if model_output is None:
        model_output = self.model_executor.sample_tokens(...)   # logits → tokens

    # (bookkeeping) record sampled tokens, free finished KV blocks, build outputs
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )
    return engine_core_outputs, ...
```

Three lines are the entire inference engine:

1. **`scheduler.schedule()`** — build this step's batch. Which requests? How many
   tokens each? (The prefill/decode mix from Part 0, Step 5.) → deep dive in the
   [sibling series ch. 02](../vllm-inference/02-scheduling-continuous-batching.md).
2. **`model_executor.execute_model()`** — send the batch to the GPU workers and
   run one forward pass → logits → sampled tokens. → [Chapter 04](04-worker-model-runner-model.md).
3. **`scheduler.update_from_output()`** — record the new tokens onto each request,
   free KV cache for finished ones, and package results.

Everything else in vLLM is an optimization *around* these three calls.

## Putting the two loops together

The **outer** loop (front end) and the **inner** step (engine core) fit like this:

```mermaid
sequenceDiagram
    autonumber
    participant Caller as generate() loop (ch 01)
    participant LE as LLMEngine.step()
    participant EC as EngineCore.step()
    participant SCH as Scheduler
    participant EX as Executor + GPU (ch 04)
    participant OP as OutputProcessor

    loop until all requests finished
        Caller->>LE: step()
        LE->>EC: get_output()  (results of a prior step)
        EC->>SCH: schedule()
        SCH-->>EC: SchedulerOutput (the batch plan)
        EC->>EX: execute_model(batch)
        EX-->>EC: sampled token ids
        EC->>SCH: update_from_output()
        EC-->>LE: EngineCoreOutputs
        LE->>OP: process_outputs() (detokenize)
        OP-->>Caller: RequestOutput (text so far)
    end
```

> In the real multi-process server these two run in *different processes* and
> overlap (pipelining): while the engine core executes step *N*, the API server
> is already detokenizing step *N-1*. That overlap is why the split from
> [Chapter 02](02-process-architecture.md) exists.

## The async side (server)

`AsyncLLM` does the same jobs but never blocks. Its `generate()`
(`vllm/v1/engine/async_llm.py:525`) adds the request, then simply awaits tokens
as a background *output handler* task delivers them:

```python
# vllm/v1/engine/async_llm.py:577 (trimmed)
finished = False
while not finished:
    out = q.get_nowait() or await q.get()   # wait for the next token(s)
    finished = out.finished
    yield out                                # hand this chunk to the HTTP layer
```

The background handler pulls from the engine core and runs the `OutputProcessor`,
so `generate()` here is a consumer, not the driver. Same engine core underneath —
just a different way of turning the crank.

## Recap

- The engine performs **four jobs**: input → schedule → execute → output.
- The whole thing reduces to three calls inside **`EngineCore.step()`**:
  `schedule()` → `execute_model()` → `update_from_output()`.
- `LLMEngine` (sync) lets *you* call `step()`; `AsyncLLM` (async) runs it in the
  background and streams.
- In this codebase, read the **V1** files (`vllm/v1/engine/…`), not the V0 paths
  the design doc links.
- Next: what happens inside `execute_model()` — the Worker, Model Runner, and
  Model.

## Cross-references

- Deep dive on `schedule()`:
  [sibling series ch. 02](../vllm-inference/02-scheduling-continuous-batching.md).
- Deep dive on the request lifecycle end-to-end:
  [sibling series ch. 01](../vllm-inference/01-request-lifecycle.md).

---

Prev ← [02 · The multi-process architecture](02-process-architecture.md) · Next →
[04 · Worker, Model Runner, Model](04-worker-model-runner-model.md)
