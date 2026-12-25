# Where these files come from

| File | Source URL | Fetched |
|---|---|---|
| `deepseek-v4.1-flash-config.json` | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/main/config.json | 2026-12-22 |
| `deepseek-v4.1-flash-tokenizer_config.json` | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/main/tokenizer_config.json | 2026-12-22 |

- Repo id `deepseek-ai/DeepSeek-V4.1-Flash-1017` is DeepInfer's default model (`examples/_config.py:31`, `DEFAULT_MODEL_NAME`), commit `cdd32f0`.
- Hugging Face repo revision at fetch time: `08c8657f02291e11b6f6b63e0e16014f8e748518` (lastModified 2026-11-10T02:22:56Z), from https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.
- `generation_config.json` does not exist in that repo (HTTP 404). No weights were downloaded.
- The files are byte-for-byte copies; do not edit them. Pages quote numbers from here.
- Checkpoint size (cited in getting-started/01): the Hub file list at the same revision
  (`https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017?blobs=true`, fetched 2026-12-22) shows
  84 files, 48 of them `.safetensors`, summing to 510,311,062,017 bytes (`usedStorage` 510,750,942,072). Only that
  metadata JSON was fetched; it is not stored here.

## The 1214 checkpoint (checked 2026-12-22; pages not changed)

| File | Source URL | Fetched |
|---|---|---|
| `deepseek-v4.1-flash-1214-config.json` | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json | 2026-12-22 |

- `deepseek-ai/DeepSeek-V4.1-Flash-1214` exists under the deepseek-ai org: created 2026-12-12T15:40:56Z, last modified
  2026-12-14T15:00:11Z, revision `1589ebaad349c28fa53ee02584ff0b48c1728522` (from the Hub API). The org's V4.1 repos are
  `DeepSeek-V4.1-Flash` (2026-09-10), `DeepSeek-V4.1-Flash-1017` (2026-10-17) and `DeepSeek-V4.1-Flash-1214`.
- Its `config.json` is **byte-for-byte identical** to the 1017 one (`cmp` reports no difference; 87 flattened keys,
  0 differ). Same architecture, dimensions, layers and experts; the difference is in the weights only.
- DeepInfer at `cdd32f0` still defaults to 1017 (`examples/_config.py:31`), and its PPL baselines are tied to that
  checkpoint (`examples/README.md`, "Decode PPL regression").

## tokenizer.json and the Engram check (batch 2a, 2026-12-22)

- `tokenizer.json` fetched 2026-12-22 from https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/main/tokenizer.json
  (6,367,257 bytes, sha256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`). Kept in a scratch folder
  only, not stored here.
- `engram_real.py` (here) re-implements `CompressedVocabulary`, `EngramLayout`, `NgramHashMapping` and TileKernels'
  `engram_hash_ref` and was run with tokenizers 0.21.4 (the version pinned in DeepInfer's `requirements.txt`), numpy
  2.3.5 and sympy. BOS (id 0) is added by hand, as `hugging_face/tokenizer.py:59-61` makes the wrapper do.
- Output: `engram_real.json`. It reproduces `engram_compressed_vocab_size` (99,092) and both `engram_num_embeddings`
  (384,006,168 and 384,016,682) of `config.json` exactly, which checks the re-implementation.

## Checkpoint tensor list and the page 09 numbers (batch 2b, 2026-12-22)

| File | What | Source |
|---|---|---|
| `checkpoint-1017-tensors.json` | every tensor of the 1017 checkpoint grouped by name pattern (dtype, shape, count, bytes), per-dtype totals, and the Hub API's `safetensors` block | safetensors headers at revision `08c8657`, read by `fetch_checkpoint_headers.py` with HTTP range requests (8 bytes + header JSON per file, 48 files); no tensor data fetched |
| `whole_model_numbers.py` → `whole_model_numbers.json` | page 09's numbers, computed from `deepseek-v4.1-flash-config.json` only | run `python -I whole_model_numbers.py deepseek-v4.1-flash-config.json checkpoint-1017-tensors.json > whole_model_numbers.json` |

- The script rebuilds the checkpoint's 96,085 tensors from the config and checks (1) that every name pattern, shape,
  dtype and count equals the headers, (2) that the logical parameter count, 763,205,315,794 (FP4 counted as numbers,
  the 23.6 G scale bytes not counted), equals the Hub's published `safetensors.total`, (3) the base model card's figures
  (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, README at revision `314113f`): 552B backbone, 8B / 16B
  activated (prefill / decode), 196B Engram, 890 bytes of global KV per token. All pass.
- The activated counts match the card only if the embedding table (a lookup) is left out, and the lm head is counted in
  decode but not in prefill. That reading is an inference; with the embedding they would round to 9B and 17B.
- The 1017 model card states no parameter counts; the base model card (`DeepSeek-V4.1-Flash`) does.
