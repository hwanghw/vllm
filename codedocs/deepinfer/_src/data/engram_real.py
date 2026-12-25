"""Reproduce DeepInfer's Engram preprocessing for the running prompt, outside DeepInfer.

Copies the logic of deepinfer/model_executor/models/v4_modules/engram_metadata.py (CompressedVocabulary,
EngramLayout, NgramHashMapping) and of TileKernels' engram_hash_ref / make_offsets (tile_kernels/torch/engram.py
at 370fc7f), so it needs only `tokenizers`, `numpy` and `sympy`. Run:
    python engram_real.py /path/to/tokenizer.json /path/to/config.json > engram_real.json
The tokenizer.json is the Hugging Face file of deepseek-ai/DeepSeek-V4.1-Flash-1017 (see SOURCE.md); it is not
stored here because of its size (6,367,257 bytes).
"""
import json
import sys

import numpy as np
from sympy import nextprime
from tokenizers import Regex, Tokenizer, normalizers

tok_path, cfg_path = sys.argv[1], sys.argv[2]
cfg = json.load(open(cfg_path))
text = cfg["text_config"]
tokenizer = Tokenizer.from_file(tok_path)

# CompressedVocabulary (engram_metadata.py:16-55)
pad_id = tokenizer.token_to_id("<｜▁pad▁｜>")
assert pad_id == 2
sentinel = "\ue000"
normalizer = normalizers.Sequence([
    normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
    normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
    normalizers.Strip(), normalizers.Replace(sentinel, " "),
])
key_to_id, old2new, keys = {}, [], []
for token_id in range(tokenizer.get_vocab_size()):
    t = tokenizer.decode([token_id], skip_special_tokens=False)
    key = tokenizer.id_to_token(token_id) if "\ufffd" in t else (normalizer.normalize_str(t) or t)
    keys.append(key)
    old2new.append(key_to_id.setdefault(key, len(key_to_id)))
compressed_vocab = len(key_to_id)

# EngramLayout.from_cfg (engram_metadata.py:67-95)
n_tables = text["engram_max_ngram_size"] - 1
heads = text["engram_n_heads"]
seen, layer_vocab = set(), {}
for layer in text["engram_layer_ids"]:
    per = []
    for _ in range(n_tables):
        start, sizes = text["engram_vocab_size"] - 1, []
        for _ in range(heads):
            p = int(nextprime(start))
            while p in seen:
                p = int(nextprime(p))
            seen.add(p); sizes.append(p); start = p
        per.append(sizes)
    layer_vocab[layer] = per

# NgramHashMapping (engram_metadata.py:98-116), seed 0
bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
mult = {}
for layer in text["engram_layer_ids"]:
    rng = np.random.default_rng(int(0 + 10007 * int(layer)))
    mult[layer] = (rng.integers(0, bound, size=(text["engram_max_ngram_size"],), dtype=np.int64) * 2 + 1).tolist()

prompt = ("Question: What is the largest planet in the solar system?\nAnswer: Jupiter\n\n"
          "Question: How many legs does a spider have?\nAnswer: Eight\n\n"
          "Question: Who wrote Romeo and Juliet?\nAnswer:")  # examples/_prompts.py:73-75
ids = [0] + tokenizer.encode(prompt, add_special_tokens=False).ids  # DeepInfer adds BOS id 0 (hugging_face/tokenizer.py:59-61)
pieces = [tokenizer.decode([i], skip_special_tokens=False) for i in ids]
cids = [old2new[i] for i in ids]
N = text["engram_max_ngram_size"]
cpad = old2new[2]  # CompressedTokenizer.compressed_pad_token = lookup_table[DEEPINFER_ENGRAM_PAD_TOKEN=2]
rows = [[cids[p - r] if p >= r else cpad for r in range(N)] for p in range(len(cids))]  # prepare_prefill_ngram_ref

def hashes(layer, row):
    # engram_hash_ref: XOR of token*multiplier, then mod each head's prime, plus the table offset
    flat = [s for sizes in layer_vocab[layer] for s in sizes]
    offs = [sum(flat[:k]) for k in range(len(flat))]
    h = (row[0] * mult[layer][0]) & ((1 << 64) - 1)
    out = []
    for i in range(1, N):
        h ^= (row[i] * mult[layer][i]) & ((1 << 64) - 1)
        hs = h - (1 << 64) if h >= (1 << 63) else h  # int64 view
        for j, s in enumerate(layer_vocab[layer][i - 1]):
            k = (i - 1) * heads + j
            out.append(int(hs % s) + offs[k])  # torch % follows the divisor's sign (python semantics)
    return out

res = {
    "vocab_size": tokenizer.get_vocab_size(),
    "compressed_vocab_size": compressed_vocab,
    "config_engram_compressed_vocab_size": text.get("engram_compressed_vocab_size"),
    "compressed_pad_token": cpad,
    "table_rows": {str(l): sum(sum(s) for s in v) for l, v in layer_vocab.items()},
    "config_engram_num_embeddings": text["engram_num_embeddings"],
    "first_primes": {str(l): v[0][:3] for l, v in layer_vocab.items()},
    "multipliers": {str(l): m for l, m in mult.items()},
    "prompt_num_tokens": len(ids),
    "tokens": [{"id": i, "piece": p, "key": keys[i], "cid": c} for i, p, c in zip(ids, pieces, cids)],
    "last_rows": rows[-11:],
    "last_hashes": {str(l): hashes(l, rows[-1]) for l in text["engram_layer_ids"]},
}
json.dump(res, sys.stdout, ensure_ascii=False, indent=1)
