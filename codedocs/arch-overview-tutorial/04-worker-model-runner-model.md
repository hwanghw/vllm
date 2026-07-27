# 04 · Worker, Model Runner, Model

> Extends the **"Worker"**, **"Model Runner"**, and **"Model"** sections of
> [`arch_overview.md`](../../docs/design/arch_overview.md).

In [Chapter 03](03-llm-engine.md) the engine called
`model_executor.execute_model(batch)` and got back sampled tokens. This chapter
opens that box. It's a clean three-layer nesting:

```mermaid
flowchart TD
    EX["Executor<br/>(engine core's remote control<br/>for the GPUs)"] --> WK
    subgraph WK_BOX["one per GPU"]
        WK["Worker<br/>owns the GPU + its memory"] --> MR
        MR["Model Runner<br/>prepares tensors, runs forward,<br/>captures CUDA graphs"] --> MD
        MD["Model<br/>the actual torch.nn.Module<br/>(weights + math)"]
    end
```

Think of it as: **Executor** = the remote control the engine holds; **Worker** =
one GPU's manager; **Model Runner** = the stagehand that preps inputs and runs the
show; **Model** = the performer (the neural network).

## The Executor — one command, all GPUs

The engine core doesn't talk to each GPU individually. It talks to **one**
`Executor`, which fans the command out to every worker and gathers the results.

- `vllm/v1/executor/abstract.py` — the interface (`execute_model`,
  `collective_rpc`).
- `vllm/v1/executor/uniproc_executor.py` — the trivial case: 1 GPU, no
  subprocesses. **Read this first.**
- `vllm/v1/executor/multiproc_executor.py` — the normal multi-GPU case: it spawns
  the worker processes and broadcasts the batch plan to them over shared memory.

## The Worker — one process per accelerator

> The design doc: *"vLLM follows the common practice of using one process to
> control one accelerator device… identified by their `rank` and `local_rank`."*

Plain-language translation:

- **One GPU ⇢ one Worker process.** With 4 GPUs you have 4 workers.
- **`rank`** = the worker's global ID across the whole job (0, 1, 2, 3…). Used to
  coordinate who-does-what when the model is split across GPUs.
- **`local_rank`** = the worker's ID *on its own machine*. Used to pick which
  physical GPU to grab (`cuda:local_rank`) and local files/shared memory.

On a single 4-GPU box, `rank == local_rank`. Across 2 machines of 4 GPUs each,
machine 2's first worker has `local_rank = 0` but `rank = 4`.

**Code:** `vllm/v1/worker/gpu_worker.py` (`class GPUWorker`). Its life has clear
phases — worth reading in order:

```
 init_device()                 gpu_worker.py:303   grab the GPU, join the
                                                    distributed group
 load_model()                  gpu_worker.py:434   load (its shard of) the weights
 determine_available_memory()  gpu_worker.py:459   measure spare VRAM → KV cache size
 compile_or_warm_up_model()    gpu_worker.py:678   compile + record CUDA graphs
 execute_model()               gpu_worker.py:1018  ← called every engine step
```

The first four run **once at startup**. Only the last runs every step. When the
engine's `execute_model` reaches a worker, the worker simply forwards the batch to
its Model Runner.

## The Model Runner — the stagehand

> The design doc: *"Every worker has one model runner… responsible for loading and
> running the model. Much of the model execution logic resides here, such as
> preparing input tensors and capturing cudagraphs."*

This is where the messy-but-crucial work happens. The GPU can't eat a Python list
of requests — it needs neatly-packed tensors. The Model Runner's job is to build
them, call the model, and sample.

**Code:** `vllm/v1/worker/gpu_model_runner.py`, `execute_model()` at line 4159.
The shape of one call:

```python
# vllm/v1/worker/gpu_model_runner.py:4159 (conceptual outline)
def execute_model(self, scheduler_output):
    # 1) PREPARE: flatten all scheduled requests into GPU tensors
    #    (token IDs, positions, and the KV-cache addresses for each token)
    ...
    # 2) FORWARD: run the neural network — writes new K,V into the KV cache
    hidden_states = self.model(input_ids, positions, ...)
    # 3) LOGITS: turn the final hidden state into per-token scores
    logits = self.model.compute_logits(hidden_states)
    # 4) SAMPLE: pick the next token for each request
    return self.sampler(logits, ...)
```

Those four sub-steps are Part 0's Steps 1–4, now concrete. Two ideas deserve a
beginner explanation:

### Why "prepare input tensors" is a whole step

The scheduler handed over a *mix* — some requests doing prefill (many tokens),
some doing decode (one token). The Model Runner concatenates them all into one
flat sequence and records where each request begins, plus the exact KV-cache slot
for every token. This packing is what lets a single forward pass serve dozens of
requests at once. (Full detail:
[sibling series ch. 04](../vllm-inference/04-prefill-decode-attention.md).)

### What "capturing CUDA graphs" means

A decode step launches *hundreds* of tiny GPU operations; the CPU cost of
*launching* them can exceed the GPU cost of *running* them. A **CUDA graph**
records the whole sequence of launches once, so later steps replay it as a single
action — like recording a macro. That's the `compile_or_warm_up_model()` phase at
startup. (Full detail:
[sibling series ch. 05](../vllm-inference/05-optimizations.md#2-cuda-graphs--eliminate-launch-overhead).)

## The Model — just a `torch.nn.Module`

> The design doc: *"Every model runner object has one model object, which is the
> actual `torch.nn.Module` instance."*

The model is an ordinary PyTorch neural network. What's special is that **every**
vLLM model shares one constructor signature, so the Model Runner can build any of
50+ models without special-casing. Here is a real one (OPT):

```python
# vllm/model_executor/models/opt.py:343
class OPTForCausalLM(nn.Module, SupportsPP, SupportsLoRA):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config   # reads what it needs from the ONE config
        quant_config = vllm_config.quant_config
        self.model = OPTModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ...                            # projects hidden state → vocab scores
```

Notice `def __init__(self, *, vllm_config, prefix="")` — that uniform,
keyword-only signature is a deliberate design choice explained in
[Chapter 05](05-class-hierarchy-vllmconfig.md). Every model, from OPT to Llama to
a vision-language model, is built the same way.

## The full forward pass, as a sequence

```mermaid
sequenceDiagram
    autonumber
    participant EC as EngineCore.step() (ch 03)
    participant EX as Executor
    participant W as Worker (per GPU)
    participant MR as Model Runner
    participant M as Model (nn.Module)
    participant KV as KV cache

    EC->>EX: execute_model(SchedulerOutput)
    EX->>W: run this batch
    W->>MR: execute_model(batch)
    MR->>MR: prepare tensors (pack requests, KV slots)
    MR->>M: forward(input_ids, positions)
    M->>KV: write new K,V   /   read all past K,V
    M-->>MR: hidden states
    MR->>MR: compute_logits + sample
    MR-->>W: sampled token ids
    W-->>EX: sampled token ids
    EX-->>EC: sampled token ids
```

This is the inside of the single `execute_model` arrow from Chapter 03's diagram.

## Recap

- **Executor** → **Worker** (1 per GPU) → **Model Runner** → **Model** is a clean
  nesting.
- A Worker is one process per GPU; `rank`/`local_rank` name it globally/locally.
- The **Model Runner** turns a batch of requests into tensors, runs the forward
  pass (reading/writing the KV cache), computes logits, and samples — and it
  captures CUDA graphs to cut launch overhead.
- The **Model** is a plain `nn.Module` with a *uniform* constructor so any model
  plugs in. That uniformity — and the config object it reads — is Chapter 05.

## Cross-references

- Forward pass, prefill vs decode, attention in depth:
  [sibling series ch. 04](../vllm-inference/04-prefill-decode-attention.md).
- Multi-GPU parallelism (TP/PP/DP) and worker spawning:
  [sibling series ch. 06](../vllm-inference/06-distributed.md).

---

Prev ← [03 · The engine](03-llm-engine.md) · Next →
[05 · VllmConfig & the class hierarchy](05-class-hierarchy-vllmconfig.md)
