# 01 · Entrypoints — the front door

> Extends the **"Entrypoints"** section of
> [`arch_overview.md`](../../docs/design/arch_overview.md). Prerequisite: the
> [Part 0 primer](README.md#part-0-what-is-llm-inference-read-this-first).

There are exactly **two** ways to hand vLLM a prompt. Both end up at the same
engine (Chapter 03); they differ only in how *you* call in.

```mermaid
flowchart TD
    subgraph OFFLINE["Offline — a Python script"]
        A["llm = LLM(model=...)"] --> B["llm.generate(prompts)"]
    end
    subgraph ONLINE["Online — an HTTP server"]
        C["vllm serve model"] --> D["POST /v1/completions"]
    end
    B --> E(["the same engine<br/>(Chapter 03)"])
    D --> E
```

## Path A — the `LLM` class (offline / batch)

Use this when you have a fixed list of prompts and just want the answers in a
Python program. No server, no network.

The design doc shows this usage:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="facebook/opt-125m")          # load model onto the GPU (once)
params = SamplingParams(temperature=0.8, top_p=0.95)  # how to pick tokens
outputs = llm.generate(["The capital of France is"], params)
print(outputs[0].outputs[0].text)             # " Paris ..."
```

- `LLM(model=...)` — loads weights onto the GPU and builds the engine. Expensive;
  you do it once and reuse it.
- `SamplingParams` — the "how to choose the next token" knobs from Part 0, Step 2
  (temperature, top-p, max length, stop strings…). Code:
  `vllm/sampling_params.py`.
- `llm.generate(...)` — hands the prompts to the engine and blocks until every
  answer is complete.

**Code:** `LLM` lives in `vllm/entrypoints/llm.py` (`class LLM`, line 66;
`generate()`, line 411).

### What `generate()` actually does: a simple loop

`LLM` itself is thin. The real driving loop lives in a mixin,
`OfflineInferenceMixin._run_engine` (`vllm/entrypoints/offline_utils.py:573`).
Stripped to its essence, it is *exactly* the autoregressive loop from Part 0, but
driving many prompts at once:

```python
# vllm/entrypoints/offline_utils.py:590 (trimmed)
outputs = []
while self.llm_engine.has_unfinished_requests():   # until every prompt is done
    step_outputs = self.llm_engine.step()          # advance ALL requests one step
    for output in step_outputs:
        if output.finished:                        # this prompt hit a stop token
            outputs.append(output)
return sorted(outputs, key=lambda x: int(x.request_id))
```

Read that `while` loop carefully — it is the heart of offline inference:

1. Are any prompts still generating? If yes…
2. `step()` = run **one** engine step (one batch through the model).
3. Collect any prompts that just finished.
4. Repeat.

One `step()` may advance *all* in-flight prompts together (that's the batching
from Part 0, Step 6). We open up `step()` in Chapter 03.

## Path B — the OpenAI-compatible server (online)

Use this when you want a long-running service that many clients hit over HTTP,
streaming tokens back as they're generated. You start it with:

```bash
vllm serve facebook/opt-125m
# then, from anywhere:
curl http://localhost:8000/v1/completions -d '{"model": "...", "prompt": "Hi"}'
```

- The `vllm` CLI is `vllm/entrypoints/cli/main.py`.
- The server itself is `vllm/entrypoints/openai/api_server.py`.

The important difference from offline: the server is **asynchronous**. It cannot
block on one request — it must juggle thousands. So instead of the simple `while`
loop, it builds an `AsyncLLM` engine that runs the loop in the background.

Here is where the server creates that engine (real code, trimmed):

```python
# vllm/entrypoints/openai/api_server.py:148 (trimmed)
async def build_async_engine_client_from_engine_args(engine_args, ...):
    # 1) Turn CLI/HTTP args into ONE config object (Chapter 05)
    vllm_config = engine_args.create_engine_config(usage_context=usage_context)

    from vllm.v1.engine.async_llm import AsyncLLM
    # 2) Build the async engine from that config
    async_llm = AsyncLLM.from_vllm_config(vllm_config=vllm_config, ...)
    yield async_llm          # every HTTP handler shares this one engine
```

Two things to notice, both previews of later chapters:

- Everything is configured by a single `vllm_config` object — that's
  Chapter 05's `VllmConfig`.
- The engine class is `AsyncLLM` (in `vllm/v1/engine/async_llm.py`). It's the
  async sibling of the offline `LLMEngine` — same job, different concurrency
  model. Chapter 03 covers both.

## Offline vs online, side by side

```mermaid
sequenceDiagram
    autonumber
    participant You
    participant LLM as LLM (offline)
    participant Eng as engine
    You->>LLM: generate([p1, p2, p3])
    loop until all finished (blocking)
        LLM->>Eng: step()
        Eng-->>LLM: partial outputs
    end
    LLM-->>You: [answer1, answer2, answer3]
```

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as API server (online)
    participant Async as AsyncLLM
    Client->>API: POST /v1/completions (stream)
    API->>Async: generate(request_id, prompt)
    Note over Async: background loop advances<br/>many requests concurrently
    loop tokens arrive
        Async-->>API: next token
        API-->>Client: stream chunk
    end
```

The offline caller *owns* the loop (it calls `step()`); the online server *hands
the loop to a background task* and just consumes tokens as they appear. The
`AsyncLLM.generate()` docstring spells out its four jobs — make a stream, process
the input, register with the detokenizer, add to the engine core
(`vllm/v1/engine/async_llm.py:525`).

## Try it / where to look

- Open `vllm/entrypoints/llm.py:411` and `vllm/entrypoints/offline_utils.py:573`
  together — the second is where `generate()`'s loop really lives.
- Open `vllm/entrypoints/openai/api_server.py:148` to see the async engine born.

## Recap

- **Offline (`LLM`)**: you call `generate()`, which runs a blocking
  `while has_unfinished: step()` loop.
- **Online (`vllm serve`)**: an HTTP server builds an `AsyncLLM` that runs the
  loop in the background and streams tokens.
- Both converge on the **engine** and its `step()` — our next chapter, right after
  we see *which process* each piece runs in.

---

Next → [02 · The multi-process architecture](02-process-architecture.md)
