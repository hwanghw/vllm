# 03 · KV Cache & Paged Attention

**Goal:** understand where keys and values physically live, why vLLM stores them
in fixed-size **blocks**, and how that same block structure gives you **prefix
caching** (reuse of shared prompt prefixes) almost for free.

## Why a KV cache at all?

In autoregressive decoding, attention at position *t* needs the keys/values of
*all* previous positions. Recomputing them every step is quadratic waste, so vLLM
caches K and V per token. The question is only: *how do you lay that cache out in
GPU memory?*

Naively, one contiguous buffer per request sized to `max_seq_len` wastes memory
(most requests are short) and fragments (variable lengths). vLLM's answer is
**paged attention**: a global pool of fixed-size blocks, handed out on demand,
exactly like OS virtual memory pages.

## The physical layout (ASCII)

The KV cache is one big flat tensor **per attention layer**, allocated once at
startup. Its shape (see `get_kv_cache_shape`,
`vllm/v1/attention/backends/flash_attn.py:134`) is:

```
   kv_cache[layer]  shape ≈ [num_blocks, 2, block_size, num_kv_heads, head_size]
                                  │       │      │            │           │
     total blocks in the pool ───┘       │      │            │           └ per-head dim
     K and V ────────────────────────────┘      │            └ KV heads (TP-sharded)
     tokens per block (e.g. 16) ─────────────────┘

   ┌─────────── one physical KV-cache tensor (a pool of blocks) ───────────┐
   │ block 0    block 1    block 2    block 3    block 4   ...  block N-1   │
   │ [16 tok]   [16 tok]   [16 tok]   [16 tok]   [16 tok]       [16 tok]    │
   └───────────────────────────────────────────────────────────────────────┘
        ▲          ▲          ▲
        │          │          │        Requests do NOT own contiguous ranges.
   ┌────┴────┐  ┌──┴───┐   ┌──┴───┐    Each holds a *block table*: a list of
   │ Req A   │  │ Req A│   │ Req B│    block ids that may be scattered anywhere.
   │ table:  │  │      │   │      │
   │ [0, 2,  │  │      │   │[1, 4]│
   │  ... ]  │  │      │   │      │
   └─────────┘  └──────┘   └──────┘
```

Two lookup tables translate *logical* token positions into *physical* slots:

- **`block_table`** — per request, an ordered list of block ids. Position *t* of
  the request lives in `block_table[t // block_size]`. Built in
  `vllm/v1/worker/block_table.py`.
- **`slot_mapping`** — per token in the *current* step, the flat slot index
  `block_id * block_size + (t % block_size)` where its new K/V will be written.
  This is what the attention kernel uses to *scatter* fresh K/V into the pool.

That indirection — logical position → block table → physical block+offset — is
precisely what "paged" means.

## The building blocks in code

- **`KVCacheBlock`** (`vllm/v1/core/kv_cache_utils.py:118`) — one block's
  metadata: `block_id`, `ref_cnt` (how many requests share it), `_block_hash`
  (for prefix caching), and `prev/next_free_block` pointers.
- **`FreeKVCacheBlockQueue`** (`kv_cache_utils.py:184`) — a doubly linked list of
  free blocks used as an **LRU** free list (eviction order for prefix caching).
- **`BlockPool`** (`vllm/v1/core/block_pool.py:143`) — the allocator:
  - `get_new_blocks(n)` (`block_pool.py:647`) — pop `n` blocks off the free queue,
    evicting their stale prefix-cache entries and bumping `ref_cnt`.
  - `free_blocks(...)` (`block_pool.py:719`) — return blocks to the free queue in
    eviction-priority order.
  - `touch(...)` (`block_pool.py:702`) — reclaim a still-cached free block when a
    new request hits its prefix (ref it instead of recomputing).

## Blocks ↔ requests: the manager

`KVCacheManager` (`vllm/v1/core/kv_cache_manager.py:117`) is the bridge the
scheduler calls:

- `get_computed_blocks(request)` (`kv_cache_manager.py:225`) — the **prefix-cache
  lookup**: find the longest run of the request's blocks already in the cache,
  return them plus `num_new_computed_tokens`. Called during admission (chapter 02).
- `allocate_slots(...)` (`kv_cache_manager.py:340`) — reserve blocks for the
  tokens this request will compute this step (called for prefill chunks and when a
  decode crosses a block boundary).
- `free(request)` (`kv_cache_manager.py:563`) — release a finished request's
  blocks back to the pool.

`KVCacheBlocks` (`kv_cache_manager.py:33`) is the handle passed around — it wraps
`blocks[group][idx]` and exposes `get_block_ids()` that become
`attn_metadata.block_table`.

## Prefix caching (automatic APC)

If two requests share a prompt prefix (a system prompt, a few-shot preamble, a
chat history), their identical prefix blocks contain identical K/V — so store them
once and share.

The mechanism is **content hashing per block**:

```mermaid
flowchart LR
    T["prompt tokens"] --> B["split into<br/>block_size chunks"]
    B --> H["hash_block_tokens(<br/>parent_hash, token_ids, extra_keys)<br/>kv_cache_utils.py:596"]
    H --> M{"BlockHashToBlockMap<br/>block_pool.py:33"}
    M -->|hit| REUSE["touch(): ref existing block<br/>→ skip recompute"]
    M -->|miss| ALLOC["get_new_blocks():<br/>compute, then cache_full_blocks()"]
```

- Each *full* block's hash chains its parent's hash, so a hit on block *k* implies
  the entire prefix `0..k` matched — a Merkle-style chain.
  `generate_block_hash_extra_keys` (`kv_cache_utils.py:558`) folds in
  multimodal/LoRA/prompt-embeds identity so caches don't collide across those.
- `BlockHashToBlockMap` (`block_pool.py:33`) is the `hash → block` index;
  `cache_full_blocks` inserts completed blocks; eviction removes the entry.
- **The `num_tokens - 1` rule** (`kv_cache_manager.py:255`): even on a *full*
  prefix hit, the last token is recomputed — the model still needs to run that
  position to produce next-token logits. You never get "zero forward work".

## How big is the cache? (sizing)

The pool size is derived at startup, not configured directly:

```mermaid
flowchart LR
    A["gpu_worker.determine_available_memory()<br/>gpu_worker.py:459<br/>(profile_run + measure peak)"] --> B["free bytes for KV"]
    B --> C["get_num_blocks()<br/>kv_cache_utils.py:993<br/>free_bytes / page_size_bytes"]
    C --> D["KVCacheConfig.num_blocks"]
    D --> E["allocate flat [num_blocks, ...] tensors<br/>bind into each Attention.kv_cache"]
```

- `determine_available_memory` (`vllm/v1/worker/gpu_worker.py:459`) runs a dummy
  forward (`profile_run`) and measures peak GPU memory, leaving the rest for KV.
- `get_num_blocks` (`kv_cache_utils.py:993`) divides that budget by
  `page_size_bytes` (bytes per block, from the layer's `KVCacheSpec`).
- Specs live in `vllm/v1/kv_cache_interface.py` (`FullAttentionSpec`,
  `SlidingWindowSpec`, `MLAAttentionSpec`, …). `get_kv_cache_groups`
  (`kv_cache_utils.py`) groups compatible layers; hybrid models (attention +
  Mamba) get multiple groups — see the coordinator
  (`vllm/v1/core/kv_cache_coordinator.py`) and
  `docs/design/hybrid_kv_cache_manager.md`.

## Read these files, in this order

1. `vllm/v1/core/kv_cache_utils.py:118` — `KVCacheBlock` and `FreeKVCacheBlockQueue` (what a block *is*).
2. `vllm/v1/core/block_pool.py:143` — `BlockPool`: allocate / free / touch, and the hash map.
3. `vllm/v1/core/kv_cache_manager.py:225` — `get_computed_blocks` (cache hit) and `allocate_slots`.
4. `vllm/v1/core/kv_cache_utils.py:596` — `hash_block_tokens`: how prefix caching keys blocks.
5. `vllm/v1/worker/block_table.py` — how block ids become the runtime `block_table`.
6. `vllm/v1/kv_cache_interface.py` — the specs that drive sizing; then `gpu_worker.py:459`.

## Cross-references

- [`docs/design/paged_attention.md`](../../docs/design/paged_attention.md) — the
  canonical paged-attention explainer.
- [`docs/design/prefix_caching.md`](../../docs/design/prefix_caching.md) — block
  hashing and cache reuse in depth.
- [`docs/design/hybrid_kv_cache_manager.md`](../../docs/design/hybrid_kv_cache_manager.md)
  — multiple KV-cache groups for attention + Mamba/sliding-window models.

---

Prev ← [02 · Scheduling & continuous batching](02-scheduling-continuous-batching.md)
· Next → [04 · Prefill, decode, attention & sampling](04-prefill-decode-attention.md)
