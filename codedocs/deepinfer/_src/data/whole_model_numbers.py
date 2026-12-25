"""Every number on deepseek-from-zero/09-whole-model-in-numbers, computed from config.json alone.

Usage: python -I whole_model_numbers.py deepseek-v4.1-flash-config.json checkpoint-1017-tensors.json > whole_model_numbers.json

1. Build the checkpoint's tensor list (names, shapes, dtypes) from the config, using the same rules as DeepInfer at
   cdd32f0: _source_map() / _shared_layer_cfg() (hugging_face/config.py:64-89) for which layers own a compressor,
   an indexer and index-K weights; the containers in v4_modules/{mla_attn,hc_blocks,moe,heads,engram_parameters}.py
   for shapes; 32 x 32 FP8 blocks with one UE8M0 scale byte each (prepare_meta_fp8, containers.py:113-135); FP4
   experts packed two per byte with one scale per 32 numbers.
2. CHECK 1: the derived tensor list equals the checkpoint's (every name pattern, shape, dtype and count), read from
   the safetensors headers (checkpoint-1017-tensors.json, see fetch_checkpoint_headers.py).
3. CHECK 2: the logical parameter count (FP4 counted as numbers, scale tensors not counted) equals the total the
   Hugging Face Hub publishes for the checkpoint (API field safetensors.total).
4. CHECK 3: the model card's figures (DeepSeek-V4.1-Flash README): 552B backbone parameters, 8B / 16B activated per
   token in prefill / decode, 196B Engram parameters, 890 bytes of global KV cache per token.
5. KV bytes per token and per request, and weight memory per GPU for several EP sizes.
Exits with status 1 if a check fails. Needs only the Python standard library.
"""
import collections
import json
import math
import re
import sys

CARD = {  # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md
    'backbone_params_B': 552, 'activated_prefill_B': 8, 'activated_decode_B': 16, 'engram_params_B': 196,
    'global_kv_bytes_per_token': 890,
}
BLOCK = 32  # FP8 weight block (quantization_config.weight_block_size) and FP4 / MXFP8 scale group


def source_map(ids, n_layer):
    """config.py:64-67: each layer from the first source on maps to the nearest source at or before it."""
    ids = sorted(ids)
    return {layer: max(s for s in ids if s <= layer) for layer in range(ids[0], n_layer)}


def build(cfg):
    t, v = cfg['text_config'], cfg['vision_config']
    H, V = t['hidden_size'], t['vocab_size']
    nh, hd, rope = t['num_attention_heads'], t['head_dim'], t['qk_rope_head_dim']
    ql, og, ol = t['q_lora_rank'], t['o_groups'], t['o_lora_rank']
    inter, m = t['moe_intermediate_size'], t['hc_mult']
    n_layer, nextn = t['num_hidden_layers'], t['num_nextn_predict_layers']
    ratios = t['compress_ratios']
    kv_map = source_map(t['kv_source_layer_ids'], n_layer)
    idx_map = source_map(t['index_source_layer_ids'], n_layer)
    idxk_map = source_map(t.get('index_k_source_layer_ids', t['kv_source_layer_ids']), n_layer)
    ih, idim = t['index_n_heads'], t['index_head_dim']
    T = {}  # name -> (dtype, shape)

    def fp8(name, o, i):
        T[name + '.weight'] = ('F8_E4M3', [o, i])
        T[name + '.scale'] = ('F8_E8M0', [math.ceil(o / BLOCK), math.ceil(i / BLOCK)])

    def fp4(name, o, i):
        T[name + '.weight'] = ('I8', [o, i // 2])
        T[name + '.scale'] = ('F8_E8M0', [o, i // BLOCK])

    def bf16(name, *shape):
        T[name] = ('BF16', list(shape))

    def f32(name, *shape):
        T[name] = ('F32', list(shape))

    def block(p, layer, n_experts):
        r = ratios[layer] if layer < n_layer else 0
        f32(f'{p}.attn.attn_sink', nh)
        bf16(f'{p}.attn.q_norm.weight', ql)
        bf16(f'{p}.attn.kv_norm.weight', hd)
        fp8(f'{p}.attn.wq_a', ql, H)
        fp8(f'{p}.attn.wq_b', nh * hd, ql)
        fp8(f'{p}.attn.wkv', hd, H)
        fp8(f'{p}.attn.wo_a', og * ol, hd * nh // og)
        fp8(f'{p}.attn.wo_b', H, og * ol)
        if r and kv_map[layer] == layer:  # compressor (SoftmaxAPEGatedColumnParallelLora): A, Gate for C2, norm
            bf16(f'{p}.attn.compressor.wkv.weight', hd, H)
            if r != 1:
                bf16(f'{p}.attn.compressor.wgate.weight', hd, H)
            bf16(f'{p}.attn.compressor.norm.weight', hd)
        if r and idx_map[layer] == layer:  # MQAIndexer: q_B, weights_proj; k_proj / k_norm only on index-K sources
            fp8(f'{p}.attn.indexer.wq_b', ih * idim, ql)
            bf16(f'{p}.attn.indexer.weights_proj.weight', ih, H)
            if idxk_map[layer] == layer:
                bf16(f'{p}.attn.indexer.wk.weight', idim, hd)
                bf16(f'{p}.attn.indexer.k_norm.weight', idim)
        bf16(f'{p}.attn_norm.weight', H)
        bf16(f'{p}.ffn_norm.weight', H)
        for kind in ('attn', 'ffn'):  # SigmoidHCBlockMixin: (2 + m) * m mixes from m * H inputs
            f32(f'{p}.hc_{kind}_base', (2 + m) * m)
            f32(f'{p}.hc_{kind}_fn', (2 + m) * m, m * H)
            f32(f'{p}.hc_{kind}_scale', 3)
        bf16(f'{p}.ffn.gate.weight', n_experts, H)
        f32(f'{p}.ffn.gate.bias', n_experts)
        f32(f'{p}.ffn.gate.bias_vl', n_experts)
        fp8(f'{p}.ffn.shared_experts.w1', inter * t['n_shared_experts'], H)
        fp8(f'{p}.ffn.shared_experts.w3', inter * t['n_shared_experts'], H)
        fp8(f'{p}.ffn.shared_experts.w2', H, inter * t['n_shared_experts'])
        for e in range(n_experts):
            fp4(f'{p}.ffn.experts.{e}.w1', inter, H)
            fp4(f'{p}.ffn.experts.{e}.w3', inter, H)
            fp4(f'{p}.ffn.experts.{e}.w2', H, inter)

    bf16('embed.weight', V, H)
    for name in ('image_start', 'image_end', 'image_newline'):
        bf16(name, H)
    for layer in range(n_layer):
        block(f'layers.{layer}', layer, t['n_routed_experts'])
    eng_ids = t['engram_layer_ids']
    n_ngram = t['engram_max_ngram_size'] - 1
    eng_in = n_ngram * t['engram_n_heads'] * t['engram_head_dim']
    for j, layer in enumerate(eng_ids):  # engram_parameters.py:58-64
        T[f'layers.{layer}.engram.embed.weight'] = ('F8_E4M3', [t['engram_num_embeddings'][j], t['engram_head_dim']])
        T[f'layers.{layer}.engram.embed.scale'] = ('F8_E8M0', [t['engram_num_embeddings'][j], t['engram_head_dim'] // BLOCK])
        fp8(f'layers.{layer}.engram.wkv', H * (m + 1), eng_in)
        bf16(f'layers.{layer}.engram.q_weight', m, H)
        bf16(f'layers.{layer}.engram.k_weight', m, H)
    bf16('norm.weight', H)
    bf16('head.weight', V, H)
    for s in range(nextn):  # DFlashNextPredictHeadHC (heads.py:65-108); embedding and lm head are shared
        block(f'mtp.{s}', n_layer + 1 + s, t['dspark_n_routed_experts'])
        if s == 0:
            fp8('mtp.0.main_proj', H, len(t['dspark_target_layer_ids']) * H)
            bf16('mtp.0.main_norm.weight', H)
        if s == nextn - 1:
            bf16(f'mtp.{s}.norm.weight', H)
            bf16(f'mtp.{s}.markov_head.embed.weight', V, t['dspark_markov_rank'])
            bf16(f'mtp.{s}.markov_head.head.weight', V, t['dspark_markov_rank'])
            bf16(f'mtp.{s}.confidence_head.proj.weight', 1, H + t['dspark_markov_rank'])
    D, I = v['hidden_size'], v['intermediate_size']
    patch_in = 3 * v['patch_size'] ** 2
    bf16('vision.patch_embed.proj.weight', D, patch_in)
    bf16('vision.patch_embed.proj.bias', D)
    for b in range(v['num_hidden_layers']):
        p = f'vision.blocks.{b}'
        bf16(f'{p}.attn.wqkv.weight', 3 * D, D)
        bf16(f'{p}.attn.wqkv.bias', 3 * D)
        bf16(f'{p}.attn.wo.weight', D, D)
        bf16(f'{p}.attn.wo.bias', D)
        bf16(f'{p}.mlp.w1.weight', 2 * I, D)
        bf16(f'{p}.mlp.w2.weight', D, I)
        bf16(f'{p}.norm1.weight', D)
        bf16(f'{p}.norm2.weight', D)
    bf16('vision.norm.weight', D)
    ds = v['downsample_ratio']
    bf16('aligner.w1.weight', H, D * ds * ds)
    bf16('aligner.w1.bias', H)
    bf16('aligner.w2.weight', H, H)
    bf16('aligner.w2.bias', H)
    return T, dict(kv_map=kv_map, idx_map=idx_map, idxk_map=idxk_map)


NBYTES = {'BF16': 2, 'F32': 4, 'F8_E4M3': 1, 'F8_E8M0': 1, 'I8': 1}


def numel(shape):
    return math.prod(shape)


def logical(dt, shape):  # parameters as the Hub counts them: FP4 bytes hold two numbers; scale tensors are not parameters
    return 0 if dt == 'F8_E8M0' else numel(shape) * (2 if dt == 'I8' else 1)


def group(name):
    if name.startswith(('vision.', 'aligner.', 'image_')):
        return 'vision'
    if name.startswith('mtp.'):
        return 'dflash_experts' if '.experts.' in name else 'dflash_other'
    if '.engram.embed.' in name:
        return 'engram_tables'
    if '.engram.' in name:
        return 'engram_proj'
    if '.ffn.experts.' in name:
        return 'routed_experts'
    if 'shared_experts' in name:
        return 'shared_experts'
    if name == 'embed.weight':
        return 'embedding'
    if name in ('head.weight', 'norm.weight'):
        return 'head'
    if '.attn.compressor.' in name:
        return 'compressors'
    if '.attn.indexer.' in name:
        return 'indexers'
    if '.attn.' in name:
        return 'attention'
    if '.hc_' in name:
        return 'hc'
    if '.ffn.gate.' in name:
        return 'router'
    return 'norms'  # attn_norm / ffn_norm


def main(cfg_path, ckpt_path):
    cfg = json.load(open(cfg_path))
    ckpt = json.load(open(ckpt_path))
    t = cfg['text_config']
    T, maps = build(cfg)
    fails = []

    # CHECK 1: tensor list equals the checkpoint's
    pat = collections.Counter()
    for k, (dt, shape) in T.items():
        pat[(re.sub(r'\.\d+\.', '.N.', k), dt, tuple(shape))] += 1
    real = {(p['pattern'], p['dtype'], tuple(p['shape'])): p['count'] for p in ckpt['patterns']}
    if dict(pat) != real:
        fails.append(f'tensor list differs: missing {set(real) - set(pat)}, extra {set(pat) - set(real)}, '
                     f'count mismatch {[k for k in real if k in pat and pat[k] != real[k]]}')
    nbytes = collections.Counter()
    for dt, shape in T.values():
        nbytes[dt] += numel(shape) * NBYTES[dt]
    if dict(nbytes) != ckpt['bytes_by_dtype']:
        fails.append(f'bytes by dtype differ: {dict(nbytes)} vs {ckpt["bytes_by_dtype"]}')

    # parameter groups
    G = collections.Counter()
    GB = collections.Counter()  # bytes as stored, scales included
    for k, (dt, shape) in T.items():
        G[group(k)] += logical(dt, shape)
        GB[group(k)] += numel(shape) * NBYTES[dt]
    total = sum(G.values())
    # CHECK 2: the Hub's published count
    hub = ckpt['hub_api_safetensors']['total']
    if total != hub:
        fails.append(f'total {total} != Hub safetensors.total {hub}')

    n_layer = t['num_hidden_layers']
    E, k_act = t['n_routed_experts'], t['num_experts_per_tok']
    expert = 3 * t['hidden_size'] * t['moe_intermediate_size']
    backbone = total - G['vision'] - G['engram_tables'] - G['dflash_experts'] - G['dflash_other']

    # activated per token (decode): every backbone weight that multiplies the token's vector: all but the routed experts
    # not picked, the Engram tables and the embedding table (both are lookups: a token reads one row, or for Engram
    # (max_ngram - 1) * n_heads rows of head_dim numbers per Engram layer). That reading of the card is an inference:
    # with the embedding counted, decode rounds to 17B and prefill to 9B instead of the card's 16B and 8B.
    engram_read = len(t['engram_layer_ids']) * (t['engram_max_ngram_size'] - 1) * t['engram_n_heads'] * t['engram_head_dim']
    per_layer = collections.Counter()
    for k, (dt, shape) in T.items():
        mm = re.match(r'layers\.(\d+)\.', k)
        if mm and '.ffn.experts.' not in k and '.engram.embed.' not in k:
            per_layer[int(mm.group(1))] += logical(dt, shape)
    act_layers = sum(per_layer.values()) + n_layer * k_act * expert
    act_decode = act_layers + G['head']
    # prefill (YoCo compact mode, long prompt): layers 0 .. n_prefill-1 for every token; of layer n_prefill only the
    # compressor and index-K projection that write the decoder's global KV (attn.py:731-782); the lm head runs only for
    # the last token, so it is left out.
    n_prefill = next(i for i, r in enumerate(t['compress_ratios']) if r == 1)
    enc = sum(per_layer[i] for i in range(n_prefill)) + n_prefill * k_act * expert
    boundary = sum(logical(*T[k]) for k in T if k.startswith(f'layers.{n_prefill}.attn.compressor.') or
                   k.startswith(f'layers.{n_prefill}.attn.indexer.wk') or k.startswith(f'layers.{n_prefill}.attn.indexer.k_norm'))
    act_prefill = enc + boundary

    # CHECK 3: model card figures
    hd, idim = t['head_dim'], t['index_head_dim']
    main_key = hd // 2 + hd // 16  # FP4 + one scale byte per 16 (cache_engine.py:152, model_metadata_utils.py:37-39)
    index_key = idim // 2 + idim // 32  # FP4 + one UE8M0 byte per 32 (cache_engine.py:75-82)
    swa_tok = hd + hd // 32  # FP8 + one UE8M0 byte per 32 (cache_engine.py:156-157)
    kv_src = sorted(set(maps['kv_map'].values()))
    idxk_src = sorted(set(maps['idxk_map'].values()))
    kv_parts = {f'main KV, source layer {s} (C{t["compress_ratios"][s]})': main_key / t['compress_ratios'][s] for s in kv_src}
    kv_parts.update({f'index K, source layer {s} (C{t["compress_ratios"][s]})': index_key / t['compress_ratios'][s] for s in idxk_src})
    global_kv = sum(kv_parts.values())
    checks = {
        'backbone_B': (round(backbone / 1e9), CARD['backbone_params_B']),
        'activated_decode_B': (round(act_decode / 1e9), CARD['activated_decode_B']),
        'activated_prefill_B': (round(act_prefill / 1e9), CARD['activated_prefill_B']),
        'engram_tables_B (rounded down)': (math.floor(G['engram_tables'] / 1e9), CARD['engram_params_B']),
        'global_kv_bytes_per_token': (global_kv, CARD['global_kv_bytes_per_token']),
    }
    for name, (got, want) in checks.items():
        if got != want:
            fails.append(f'card check {name}: computed {got}, card {want}')

    # per-request state: SWA ring of window + backtracking tokens in every layer with a window (40 main + 3 draft),
    # FP32 compressor state of the C2 KV sources (cache_engine.py:90-93, 182-245; environ.py:232-235)
    window = t['sliding_window']
    max_nextn = t['dspark_block_size']
    ring = window + max(0, 3 * max_nextn + 1)  # DEEPINFER_MAX_BACKTRACKING_TOKENS defaults to 0; drafting on
    swa_layers = n_layer + t['num_nextn_predict_layers']
    swa_request = swa_layers * ring * swa_tok
    comp_state = sum((t['compress_ratios'][s] + 3 * max_nextn + 1 - 1) * 2 * hd * 4 for s in kv_src if t['compress_ratios'][s] > 1)

    # weight memory per GPU (bytes as stored). Replicated on every GPU: all but the routed experts and Engram tables.
    exp_bytes = 3 * (t['hidden_size'] * t['moe_intermediate_size'] // 2 + t['hidden_size'] * t['moe_intermediate_size'] // BLOCK)
    replicated = sum(GB[g] for g in GB if g not in ('routed_experts', 'dflash_experts', 'engram_tables'))
    eng_scale_bytes = sum(numel(T[k][1]) for k in T if '.engram.embed.scale' in k)
    eng_table_bytes = sum(numel(T[k][1]) for k in T if '.engram.embed.weight' in k)
    mem = {}
    for ep in (8, 16, 32, 64):
        def phys(n, lo=32):  # eplb/__init__.py:24-31
            return n + lo + (-(n + lo) % ep)
        main_local = phys(E) // ep
        draft_local = phys(t['dspark_n_routed_experts']) // ep
        mem[ep] = {
            'physical_experts_main': phys(E), 'local_experts_main': main_local,
            'physical_experts_draft': phys(t['dspark_n_routed_experts']), 'local_experts_draft': draft_local,
            'routed_bytes': n_layer * main_local * exp_bytes,
            'draft_routed_bytes': t['num_nextn_predict_layers'] * draft_local * exp_bytes,
            'replicated_bytes': replicated,
            'engram_scale_share_bytes': eng_scale_bytes // ep,  # inferred: scales sharded like the tables (ENP = EP in decode)
            'engram_table_host_bytes_per_rank': eng_table_bytes // ep,
        }
        mem[ep]['gpu_weight_bytes'] = (mem[ep]['routed_bytes'] + mem[ep]['draft_routed_bytes'] +
                                       mem[ep]['replicated_bytes'] + mem[ep]['engram_scale_share_bytes'])

    out = {
        'config': 'deepseek-v4.1-flash-config.json (1017; identical to 1214)',
        'checks_passed': not fails, 'failures': fails,
        'num_tensors': len(T), 'checkpoint_num_tensors': ckpt['num_tensors'],
        'params_by_group': dict(G), 'bytes_by_group': dict(GB), 'bytes_by_dtype': dict(nbytes),
        'total_params': total, 'hub_total': hub, 'backbone_params': backbone,
        'expert_params_each': expert, 'routed_params_main': G['routed_experts'],
        'per_layer_non_expert': {str(k): v for k, v in sorted(per_layer.items())},
        'activated_decode': act_decode, 'activated_decode_with_embedding_and_engram_rows': act_decode + G['embedding'] + engram_read,
        'activated_prefill': act_prefill, 'activated_prefill_with_embedding_and_engram_rows': act_prefill + G['embedding'] + engram_read,
        'engram_read_per_token': engram_read, 'n_prefill_layer': n_prefill, 'prefill_boundary_params': boundary,
        'kv_main_key_bytes': main_key, 'kv_index_key_bytes': index_key, 'swa_token_bytes': swa_tok,
        'global_kv_parts': kv_parts, 'global_kv_bytes_per_token': global_kv,
        'global_kv_bytes_per_block_128': global_kv * 128,
        'swa_ring_tokens': ring, 'swa_layers': swa_layers, 'swa_bytes_per_request': swa_request,
        'compressor_state_bytes_per_request': comp_state,
        'unshared_global_kv_bytes_per_token': sum((main_key + index_key) / r for r in t['compress_ratios'][:n_layer] if r),
        'expert_bytes_each': exp_bytes, 'memory_per_gpu': mem,
        'engram_table_bytes': eng_table_bytes, 'engram_scale_bytes': eng_scale_bytes,
        'card': CARD, 'card_checks': {k: list(v) for k, v in checks.items()},
    }
    json.dump(out, sys.stdout, indent=1)
    print()
    if fails:
        print('\n'.join(fails), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
