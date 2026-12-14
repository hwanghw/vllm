# 05 · VllmConfig & the Class Hierarchy

> Extends the **"Class Hierarchy"** section of
> [`arch_overview.md`](../../docs/design/arch_overview.md).

You've now met every actor: entrypoints → engine → executor → worker → model
runner → model. One question remains: **how does a setting you type on the command
line (like `--tensor-parallel-size 4`) reach the tiny linear layer deep inside the
model that has to act on it?**

The answer is one object, passed to everyone: **`VllmConfig`**.

## The problem it solves

The class hierarchy is *deep*: an engine builds an executor, which builds workers,
which build a model runner, which builds a model, which builds dozens of layers.
If each layer needed its own hand-picked arguments, adding one new feature would
mean editing every constructor in the chain.

```
   Without a shared config (painful):
   Engine(tp, dtype, quant, ...) → Worker(tp, dtype, quant, ...)
        → ModelRunner(tp, dtype, quant, ...) → Model(tp, dtype, quant, ...)
                                                   ↑ add a feature = edit them ALL
```

vLLM's fix: bundle **every** setting into one `VllmConfig` object and pass *that*
to everyone. Each class reads only the fields it cares about.

```mermaid
flowchart TD
    CFG["VllmConfig<br/>(one object, all settings)"]
    CFG --> E["Engine"]
    CFG --> EX["Executor"]
    CFG --> W["Worker"]
    CFG --> MR["Model Runner"]
    CFG --> M["Model"]
    CFG --> L["every Layer"]
    style CFG fill:#4a5568,color:#fff
```

## What's inside `VllmConfig`

It's a container of smaller, topic-focused configs
(`vllm/config/vllm.py:308`):

```python
# vllm/config/vllm.py:308 (trimmed to the main fields)
class VllmConfig:
    model_config: ModelConfig          # which model, dtype, context length…
    cache_config: CacheConfig          # KV cache block size, GPU memory fraction…
    parallel_config: ParallelConfig    # tensor/pipeline/data parallel sizes
    scheduler_config: SchedulerConfig  # max batch size, max tokens per step…
    device_config: DeviceConfig        # cuda / cpu / …
    lora_config: LoRAConfig | None     # optional adapters
    quant_config: QuantizationConfig | None  # optional weight quantization
    # …and more
```

So `--tensor-parallel-size 4` lands in
`vllm_config.parallel_config.tensor_parallel_size`, and any class that shards
weights can read it from the one object it already holds. Recall
[Chapter 01](01-entrypoints.md): the server built this object *first*
(`engine_args.create_engine_config(...)`) before creating the engine — it is the
very first thing constructed and the last thing every layer reads.

The design doc calls it well: *"the complete config object `VllmConfig` can be
treated as an engine-level global state shared among all vLLM classes."*

## Three design choices the design doc highlights

### 1. Extensibility — add a field, not a hundred arguments

Because everyone already receives `VllmConfig`, a new feature that only the model
runner needs is just a new field on the config. No constructor in the chain
changes. This is why vLLM can move as fast as it does.

### 2. Uniformity — every model is built the same way

The model runner supports 50+ model types. If each had a different constructor,
the runner would need fragile per-model logic. Instead, **every** model uses the
identical signature (you saw it for OPT in [Chapter 04](04-worker-model-runner-model.md)):

```python
def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

```mermaid
flowchart LR
    MR["Model Runner"] -->|"__init__(vllm_config=…, prefix=…)"| OPT["OPTForCausalLM"]
    MR -->|same call| LLA["LlamaForCausalLM"]
    MR -->|same call| VLM["a Vision-Language model"]
```

The leading `*` makes it **keyword-only** — you *must* write
`vllm_config=...`, which prevents old positional calls from silently passing wrong
arguments. It also makes **composition** easy: a vision-language model just builds
a vision sub-model and a language sub-model, handing each the same `vllm_config`
with a different `prefix` (`"vision"` / `"language"`).

### 3. Sharding & quantization *at* initialization (not after)

This is subtle but important for large models. Say a 405B-parameter model needs
~810 GB of weights, split across 16 GPUs (≈50 GB each).

```
   ❌ Load-then-shard:  every GPU loads all 810 GB, THEN slices its 50 GB
                        → needs 810 GB per GPU. Impossible.

   ✅ Shard-at-init:    every layer creates ONLY its 50 GB slice as it's built
                        → never materializes the full weight. Works.
```

vLLM chooses shard-at-init: each layer, reading `parallel_config` from the
`VllmConfig` it was handed, constructs only the shard it owns. Quantization works
the same way — weights are created already-quantized. The `prefix` argument lets
different parts of the model quantize differently (non-uniform quantization).

```mermaid
sequenceDiagram
    autonumber
    participant MR as Model Runner
    participant M as Model.__init__
    participant L as A linear layer
    MR->>M: __init__(vllm_config, prefix="")
    M->>L: build layer (passes vllm_config down)
    L->>L: read parallel_config.tensor_parallel_size
    L->>L: allocate ONLY this GPU's shard (+ quantize if configured)
    Note over L: full weight never exists in memory
```

## The one caveat

Because every component needs a full `VllmConfig` to construct, unit-testing a
single class in isolation is awkward. vLLM mitigates this with a default-config
factory (all fields defaulted), so a test can set just the few fields it cares
about. Many vLLM tests are end-to-end anyway.

## Recap

- **`VllmConfig`** is one object holding all settings, passed to every class;
  each reads only what it needs.
- It enables three things: **extensibility** (add a field, not arguments),
  **uniformity** (every model shares `__init__(self, *, vllm_config, prefix="")`),
  and **shard/quantize at init** (never materialize full weights).
- This is the glue that lets the whole hierarchy from Chapters 01–04 stay simple.

## You've finished the tour

```mermaid
flowchart LR
    C1["01 · Entrypoints"] --> C2["02 · Processes"] --> C3["03 · Engine"] --> C4["04 · Worker/Runner/Model"] --> C5["05 · VllmConfig"]
```

From here:

- Re-read [`docs/design/arch_overview.md`](../../docs/design/arch_overview.md) —
  it should now read easily, and its class-hierarchy figure will make sense.
- Go deeper on any mechanism with the sibling series
  [`../vllm-inference/`](../vllm-inference/README.md): scheduling & continuous
  batching, paged attention & the KV cache, the forward pass, optimizations, and
  distributed execution.

## Cross-references

- [`docs/design/huggingface_integration.md`](../../docs/design/huggingface_integration.md)
  — how config choices decide which model class you ultimately get.

---

Prev ← [04 · Worker, Model Runner, Model](04-worker-model-runner-model.md) · Back
to [README / start](README.md)
