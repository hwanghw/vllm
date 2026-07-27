# 06 · The Distributed Way

**Goal:** scale the single-GPU loop across many GPUs and nodes. This is the second
half of "the next step". You'll see how one scheduler drives N workers, the four
kinds of parallelism (tensor / pipeline / data / expert), and disaggregated
prefill where prefill and decode run on *different* machines.

## The shape of distributed execution

Recall the process split from the [README](README.md): one **EngineCore** owns the
scheduler and drives a set of **GPU workers** through an **Executor**.

```mermaid
flowchart TD
    EC["EngineCore.step()<br/>(1 per data-parallel rank)"] --> EXE["Executor<br/>vllm/v1/executor/abstract.py"]
    EXE -->|"SchedulerOutput via<br/>shared-memory MessageQueue"| W0 & W1 & W2 & W3
    subgraph GPUS["GPU workers (1 process per GPU)"]
        W0["Worker 0<br/>GPUModelRunner"]
        W1["Worker 1"]
        W2["Worker 2"]
        W3["Worker 3"]
    end
    W0 & W1 & W2 & W3 -->|"NCCL collectives<br/>(all-reduce / all-gather)"| W0
    W0 -->|"sampled tokens"| EXE
```

### The executor: driving many workers

`Executor` (`vllm/v1/executor/abstract.py`) defines the RPC surface
(`collective_rpc`, `execute_model`). Read the implementations in increasing
complexity:

1. `uniproc_executor.py` — TP=1, PP=1, no subprocess. The simplest possible case;
   read it first to see the interface with nothing else in the way.
2. `multiproc_executor.py` — the default multi-GPU-on-one-node path.
   `MultiprocExecutor` (`multiproc_executor.py:103`) spawns one `WorkerProc`
   (`multiproc_executor.py:568`) per rank via `worker_main`
   (`multiproc_executor.py:821`). Scheduler output is fanned out to every worker
   over a shared-memory `MessageQueue`
   (`vllm/distributed/device_communicators/shm_broadcast.py`).
3. `ray_executor.py` — multi-node via Ray actors (`RayWorkerWrapper`,
   `initialize_ray_cluster`).

### The worker lifecycle

Each `GPUWorker` (`vllm/v1/worker/gpu_worker.py`) goes through:

```
 init_device()                 gpu_worker.py:303   set up distributed env,
                                                    ensure_model_parallel_initialized
 load_model()                  gpu_worker.py:434   load (sharded) weights
 determine_available_memory()  gpu_worker.py:459   profile → KV cache byte budget
 compile_or_warm_up_model()    gpu_worker.py:678   torch.compile + CUDA-graph capture
 execute_model()               gpu_worker.py:1018  per-step forward (loop body)
```

## The four parallelisms

The process groups are defined in `vllm/distributed/parallel_state.py` (adapted
from Megatron-LM): `get_tp_group` (`:1387`), `get_pp_group` (`:1403`),
`get_dp_group` (`:1411`), set up by `initialize_model_parallel`
(`parallel_state.py:1740`).

```mermaid
flowchart LR
    subgraph TP["Tensor Parallel — split each layer's matrices"]
        direction TB
        t0["GPU0: heads 0–7"] --- t1["GPU1: heads 8–15"]
        t0 -. all-reduce .- t1
    end
    subgraph PP["Pipeline Parallel — split the layer stack"]
        direction LR
        p0["GPU0: layers 0–15"] --> p1["GPU1: layers 16–31"]
    end
    subgraph DP["Data Parallel — replicate the whole model"]
        direction TB
        d0["EngineCore 0<br/>full model"]
        d1["EngineCore 1<br/>full model"]
    end
```

### Tensor parallelism (TP) — split within a layer

Weight matrices are sharded across the TP group. The sharding lives in the linear
layers (`vllm/model_executor/layers/linear.py`):

- `ColumnParallelLinear` (`linear.py:418`) — split output dim; each GPU computes a
  slice, results **all-gathered**.
- `RowParallelLinear` (`linear.py:1612`) — split input dim; partial sums
  **all-reduced**.
- `QKVParallelLinear` (`linear.py:1021`) / `MergedColumnParallelLinear`
  (`linear.py:660`) — fused attention/MLP projections, sharded by head.
- `VocabParallelEmbedding` / `ParallelLMHead`
  (`vllm/model_executor/layers/vocab_parallel_embedding.py`) — shard the vocab.

The collectives are called through `vllm/distributed/communication_op.py`
(`tensor_model_parallel_all_reduce`, `_all_gather`, …), which dispatch to backend
implementations in `vllm/distributed/device_communicators/` (`pynccl.py`,
`custom_all_reduce.py` for the fast path).

```
 One transformer layer under TP=2 (the two GPUs run in lockstep):

   x ──► [ColumnParallelLinear]──► attn heads 0..h/2 ─┐
     └─► (same x on GPU1)         attn heads h/2..h ──┤
                                                      ├─►[RowParallelLinear]─► all-reduce ─► y
                                                      │      (each GPU owns half the contraction)
   Two collectives per layer: all-gather after column-split, all-reduce after row-split.
```

### Pipeline parallelism (PP) — split across layers

Layers are partitioned into stages on different GPUs; activations flow stage to
stage via the PP group. Microbatching keeps stages busy. Driven through
`get_pp_group()` send/recv.

### Data parallelism (DP) — replicate the engine

Each DP rank is a *full* model replica with its own `EngineCore` process
(`DPEngineCoreProc`, `vllm/v1/engine/core.py:1868`). A coordinator
(`vllm/v1/engine/coordinator.py`) load-balances requests across ranks and, for MoE
models, synchronizes forward passes. Helpers in `vllm/v1/worker/dp_utils.py`.

### Expert parallelism (EP) — split MoE experts

For Mixture-of-Experts models, experts are distributed across ranks. Dispatch and
combine happen in `vllm/model_executor/layers/fused_moe/` (all-to-all comms), and
`vllm/distributed/eplb/` rebalances hot experts across EP ranks (Expert-Parallel
Load Balancing). `vllm/distributed/elastic_ep/` adds dynamic scaling.

## Disaggregated prefill — split by *phase*, not by tensor

Prefill (compute-bound) and decode (bandwidth-bound) have opposite hardware
sweet-spots. Disaggregation runs them on separate node pools: a **prefill node**
computes the KV cache, ships it over the network, and a **decode node** generates
tokens from it.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant P as Prefill node<br/>(EngineCore + workers)
    participant KV as KV connector<br/>(NIXL / Mooncake / LMCache)
    participant D as Decode node<br/>(EngineCore + workers)

    C->>P: request
    P->>P: prefill forward → fills KV blocks
    P->>KV: save_kv_layer() / wait_for_save()
    KV-->>D: transfer KV (RDMA)
    D->>D: start_load_kv() → decode loop
    D-->>C: streamed tokens
```

The abstraction is `KVConnectorBase_V1`
(`vllm/distributed/kv_transfer/kv_connector/v1/base.py:171`). Its docstring cleanly
splits the API into:

- **Scheduler-side** primitives — `get_num_new_matched_tokens`
  (`base.py:454`), `update_state_after_alloc`, `request_finished`.
- **Worker-side** primitives — `start_load_kv` (`base.py:293`), `save_kv_layer`,
  `wait_for_save`, `get_finished`.

Implementations: `nixl/` (RDMA, the most complete), `mooncake/`,
`lmcache_connector.py`, `offloading_connector.py`, `multi_connector.py`; selected
by `vllm/distributed/kv_transfer/kv_connector/factory.py`. Worker-side load/save
is injected into the forward loop by
`vllm/v1/worker/kv_connector_model_runner_mixin.py`.

## Read these files, in this order

1. `vllm/v1/executor/abstract.py` → `uniproc_executor.py` → `multiproc_executor.py:103` — one scheduler, N workers.
2. `vllm/v1/worker/gpu_worker.py:303` — the worker lifecycle (init → load → profile → warmup → execute).
3. `vllm/distributed/parallel_state.py:1740` — TP/PP/DP process groups.
4. `vllm/model_executor/layers/linear.py:418` & `:1612` — where TP sharding actually lives.
5. `vllm/v1/engine/core.py:1868` — `DPEngineCoreProc` for data parallelism.
6. `vllm/distributed/kv_transfer/kv_connector/v1/base.py:171` — disaggregated prefill / KV transfer.

## Cross-references

- [`docs/design/arch_overview.md`](../../docs/design/arch_overview.md) — the V1
  process architecture and process-count math.
- [`docs/design/multiprocessing.md`](../../docs/design/multiprocessing.md) —
  process split and IPC.
- [`vllm/distributed/kv_transfer/README.md`](../../vllm/distributed/kv_transfer/README.md)
  — the disaggregated-prefill design and workflow.

---

Prev ← [05 · The optimized way](05-optimizations.md) · Back to
[README / learning path](README.md)

## You've finished the path

You now have the full arc: a request enters (01), the scheduler batches it (02),
the KV cache holds its state in pages (03), the forward pass computes and samples
(04), optimizations make it fast (05), and parallelism makes it scale (06). From
here, pick one subsystem and go deep with the design docs each chapter links.
