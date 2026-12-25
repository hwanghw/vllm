// One list of every page in codedocs: where its source is, where the built page goes, and whether it exists yet.
// build.mjs, terms/apply.cjs and the check scripts all read this file. Add a page here first, then write its source.
//
//   src    : the source is _src/<src>.src.html
//   out    : the built page, relative to myvllm/codedocs/deepinfer/
//   title  : the title used in README tables and page-nav links
//   status : 'done' (source exists, page is built) or 'planned' (README shows it as "coming soon")
//   terms  : true when terms/apply.cjs may add hover cards to the page (README has none, as in the reference)
const path = require('path');

const SRC = __dirname;                                   // myvllm/codedocs/deepinfer/_src
const DOCS = path.resolve(__dirname, '..');              // myvllm/codedocs/deepinfer (built pages go here)
// The DeepInfer checkout that doc-code src= and the fact checks read (pack --root). It is a separate repo, so it is
// an absolute path; override with DEEPINFER_REPO=/path/to/DeepInfer when it lives elsewhere.
const ROOT = process.env.DEEPINFER_REPO || '/home/wangh/src/myDeepInfer';
const COMMIT = 'cdd32f0ce5827ccdb817745d961d27c5353ec61e';
const CODE_BASE = `https://github.com/deepseek-ai/DeepInfer/blob/${COMMIT}/`;

const P = (track, src, out, title, status, extra = {}) => ({ track, src, out, title, status, terms: status === 'done', ...extra });

const PAGES = [
  P('index', 'README', 'README.html', 'DeepInfer codedocs: a roadmap', 'done', { terms: false }),

  // Track: getting started
  P('getting-started', 'gs-01-build-and-run', 'getting-started/01-build-and-run.html', 'Build DeepInfer and run it once', 'done'),
  P('getting-started', 'gs-02-offline-api', 'getting-started/02-offline-api.html', 'The offline API: LLM, SamplingParams and the launch flags', 'done'),
  P('getting-started', 'gs-03-benchmark-eval-tests', 'getting-started/03-benchmark-eval-tests.html', 'Benchmarks, evaluation and tests', 'done'),

  // Track: architecture tour
  P('overview', 'arch-overview-tutorial', 'arch-overview-tutorial/arch-overview-tutorial.html', 'DeepInfer Architecture, Explained From Zero', 'done'),

  // Track: DeepInfer architecture (hub + deep dives)
  P('architecture', 'di-00-deepinfer-inference', 'deepinfer-architecture/00-deepinfer-inference.html', 'How DeepInfer does inference (the hub)', 'done'),
  P('architecture', 'di-01-processes-and-parallelism', 'deepinfer-architecture/01-processes-and-parallelism.html', 'Processes and parallelism', 'done'),
  P('architecture', 'di-02-engine-and-scheduler', 'deepinfer-architecture/02-engine-and-scheduler.html', 'The engine and the C++ scheduler', 'done'),
  P('architecture', 'di-03-kv-and-state-cache', 'deepinfer-architecture/03-kv-and-state-cache.html', 'The KV cache and the state cache', 'done'),
  P('architecture', 'di-04-worker-and-model-runner', 'deepinfer-architecture/04-worker-and-model-runner.html', 'The worker and the model runner', 'done'),
  P('architecture', 'di-05-startup', 'deepinfer-architecture/05-startup.html', 'Start-up', 'done'),
  P('architecture', 'di-06-vision-encoder', 'deepinfer-architecture/06-vision-encoder.html', 'The vision encoder', 'done'),
  P('architecture', 'di-07-production-system', 'deepinfer-architecture/07-production-system.html', 'The production system around DeepInfer', 'done'),
  P('architecture', 'di-08-deepinfer-vs-vllm', 'deepinfer-architecture/08-deepinfer-vs-vllm.html', 'DeepInfer vs vLLM', 'done'),

  // Track: DeepSeek from zero
  P('from-zero', 'ds-01-v41-flash-at-a-glance', 'deepseek-from-zero/01-v41-flash-at-a-glance.html', 'DeepSeek-V4.1-Flash at a glance', 'done'),
  P('from-zero', 'ds-02-embedding-and-engram', 'deepseek-from-zero/02-embedding-and-engram.html', 'The embedding and Engram', 'done'),
  P('from-zero', 'ds-03-mhc-hyper-connections', 'deepseek-from-zero/03-mhc-hyper-connections.html', 'mHC: hyper-connections', 'done'),
  P('from-zero', 'ds-04-attention-core', 'deepseek-from-zero/04-attention-core.html', 'The attention core', 'done'),
  P('from-zero', 'ds-05-compressed-sparse-attention', 'deepseek-from-zero/05-compressed-sparse-attention.html', 'Compressed sparse attention', 'done'),
  P('from-zero', 'ds-06-cross-layer-sharing-and-yoco', 'deepseek-from-zero/06-cross-layer-sharing-and-yoco.html', 'Cross-layer sharing and YoCo', 'done'),
  P('from-zero', 'ds-07-moe', 'deepseek-from-zero/07-moe.html', 'The mixture of experts', 'done'),
  P('from-zero', 'ds-08-head-and-dspark-drafter', 'deepseek-from-zero/08-head-and-dspark-drafter.html', 'The head and the DSpark drafter', 'done'),
  P('from-zero', 'ds-09-whole-model-in-numbers', 'deepseek-from-zero/09-whole-model-in-numbers.html', 'The whole model in numbers', 'done'),

  // Track: feature deep dives
  P('features', 'ft-01-dspark-confidence-verification', 'deepinfer-features/01-dspark-confidence-verification.html', 'DSpark and confidence-scheduled verification', 'done'),
  P('features', 'ft-02-swa-bounded-replay', 'deepinfer-features/02-swa-bounded-replay.html', 'SWA bounded replay', 'done'),
  P('features', 'ft-03-async-scheduling', 'deepinfer-features/03-async-scheduling.html', 'Asynchronous scheduling (ZOS)', 'done'),
  P('features', 'ft-04-moe-ep-eplb', 'deepinfer-features/04-moe-ep-eplb.html', 'MoE expert parallelism and EPLB', 'done'),
  P('features', 'ft-05-balanced-cp', 'deepinfer-features/05-balanced-cp.html', 'Balanced context parallelism', 'done'),
  P('features', 'ft-06-batch-invariance-and-determinism', 'deepinfer-features/06-batch-invariance-and-determinism.html', 'Batch invariance and deterministic sampling', 'done'),
  P('features', 'ft-07-sampler', 'deepinfer-features/07-sampler.html', 'The sampler', 'done'),
  P('features', 'ft-08-structured-outputs', 'deepinfer-features/08-structured-outputs.html', 'Structured outputs', 'done'),
  P('features', 'ft-09-low-precision', 'deepinfer-features/09-low-precision.html', 'Low precision: FP8, MXFP4 and FP4 KV', 'done'),

  // Track: kernels
  P('kernels', 'kn-00-index', 'kernels-tutorial/00-index.html', 'Which library runs which part', 'done'),
  P('kernels', 'kn-01-tilelang-in-deepinfer', 'kernels-tutorial/01-tilelang-in-deepinfer.html', 'TileLang in DeepInfer', 'done'),
  P('kernels', 'kn-02-flashmla-sparse', 'kernels-tutorial/02-flashmla-sparse.html', 'FlashMLA sparse attention', 'done'),
  P('kernels', 'kn-03-deepgemm-fp8-fp4-mega-moe', 'kernels-tutorial/03-deepgemm-fp8-fp4-mega-moe.html', 'DeepGEMM: FP8, FP4 and Mega MoE', 'done'),
  P('kernels', 'kn-04-deepep-and-userbuffer', 'kernels-tutorial/04-deepep-and-userbuffer.html', 'DeepEP and userbuffer', 'done'),
  P('kernels', 'kn-05-deepselect-topk', 'kernels-tutorial/05-deepselect-topk.html', 'DeepSelect top-k', 'done'),
];

// One-line descriptions for the README track tables (build.mjs writes them between gen:tracks markers in README.src.html).
const DESC = {
  'gs-01-build-and-run': 'What <code>./build.sh</code> does step by step, which GPUs can run the result, the two system packages the README leaves out, and how to read the example\'s output. A preflight checker flags what will fail on your machine.',
  'gs-02-offline-api': 'The <code>--ep</code>/<code>--dp</code>/<code>--cp</code> flags and the processes they start, <code>LLM</code> and <code>EngineArgs</code>, every <code>SamplingParams</code> field, <code>RequestOutput</code>, reproducible runs and structured outputs. A launch planner and a toy sampler.',
  'gs-03-benchmark-eval-tests': 'How DeepInfer is measured and checked: <code>benchmark.py</code>\'s step plan and three metrics, the Pareto sweeps behind the README charts, the AIME / GPQA / HLE harness with answer extraction and Pass@k, and the test suite with its exact decode-PPL regression. A run planner, a chart calculator, an answer extractor, a Pass@k toy and a test picker.',
  'arch-overview-tutorial': 'One prompt from <code>LLM.generate()</code> to tokens: processes, the Python engine, the C++ scheduler (with a live toy), the worker and CUDA graphs, the model, the kernel libraries, and what this release leaves out.',
  'di-00-deepinfer-inference': 'The hub: one request through <code>add_request</code>, <code>step</code>, the scheduler and the worker, linking every deep dive.',
  'di-01-processes-and-parallelism': 'DP-rank processes, CP worker processes, attention DP with MoE EP, process groups and CPU/GPU binding.',
  'di-02-engine-and-scheduler': 'The C++ scheduler in full: queues, chunked prefill, decode batches, preemption, DP votes and engine types.',
  'di-03-kv-and-state-cache': 'Paged KV blocks (main and indexer keys), per-request state slots for sliding-window layers, fork, clone and zero.',
  'di-04-worker-and-model-runner': 'Input metadata built in C++, the forward pass, and the three kinds of CUDA graph.',
  'di-05-startup': 'Config parsing, weight loading and repacking, memory profiling, KV sizing, graph capture and lazy kernel compilation.',
  'di-06-vision-encoder': 'Image preprocessing, the ViT, the projector, and how image tokens enter the language model.',
  'di-07-production-system': 'Encoder/prefill/decode disaggregation, load balancing and KV storage: what the deployment Q&amp;A describes and what is in this repo.',
  'di-08-deepinfer-vs-vllm': 'DeepInfer and vLLM side by side: processes, scheduler, KV cache, CUDA graphs, async scheduling, speculative decoding, parallelism and kernels; what only DeepInfer has (19 candidates checked against the myvllm tree), and why it targets SM100 only, with a GPU picker.',
  'ds-01-v41-flash-at-a-glance': 'From <code>config.json</code> to a layer map of window-only, C2 and C1 layers, the shared sources, the YoCo half and the draft layers; the running prompt; compared with Qwen3.',
  'ds-02-embedding-and-engram': 'Token embedding, and Engram: hashed 2- to 4-gram tables of about 384 million rows per layer, gated into layers 1 and 14. Real token ids and real hashes for the running prompt.',
  'ds-03-mhc-hyper-connections': 'The four-stream residual trunk, its pre and post mixes, Sinkhorn normalisation, and how the four streams fold back into one before the output head.',
  'ds-04-attention-core': 'Low-rank queries, one 512-number vector as key and value for 64 heads, RoPE on 64 numbers with YaRN, the attention sink, and the grouped output projection.',
  'ds-05-compressed-sparse-attention': 'The C2/C1 compressor, the 32-head FP4 indexer that keeps the top 512 compressed keys, candidate blocks, and one FlashMLA call over window plus picked keys. A calculator shows when sparsity starts.',
  'ds-06-cross-layer-sharing-and-yoco': 'Who makes each shared cache and who reads it (Full, Reindex and Reuse layers), the start-up rules, and YoCo: the decoder half takes all its long-range KV from layer 20, so a prefill can run it on the last 140 tokens only. A 10-layer toy with and without truncation.',
  'ds-07-moe': 'The router (sqrt(softplus) scores, a selection bias that picks but does not weigh, weights summing to 1.5), FP4 SwiGLU experts with a ±10 clamp, the shared expert, and Mega MoE vs DeepEP across GPUs. A toy routes the focus token through 8 experts.',
  'ds-08-head-and-dspark-drafter': 'The output head (shifted-HC fold, norm, bf16 head), then DSpark: target features from layers 37–39, a [golden, noise × 4] block through three DFlash draft layers, the Markov and confidence heads, and prefix-acceptance verification. A toy runs one draft-and-verify step.',
  'ds-09-whole-model-in-numbers': 'Every weight counted from config.json and checked against the checkpoint headers, the Hub total and the model card (552B backbone, 16B / 8B active, 890 bytes of KV per token); memory per GPU by EP size; and a calculator for any config and GPU.',
  'ft-01-dspark-confidence-verification': 'Drafting, per-draft confidence scores, how the scheduler picks how many drafts to verify (varlen), the DP sync, and the length correction on the GPU under async scheduling. A toy runs 2,000 steps of varlen against fixed-5.',
  'ft-02-swa-bounded-replay': 'Why a prefill can run the decoder half on its last 140 tokens only: the visibility rule, chunked prefill, mask and compact modes, and the keep-140 rule. A toy replays a long prompt chunk by chunk.',
  'ft-03-async-scheduling': 'The zero-overhead scheduler (ZOS): step N+1 planned while step N runs, the guesses it must make, in-flight prefill, late corrections and deferred release. A CPU/GPU lane toy.',
  'ft-04-moe-ep-eplb': 'Expert parallelism and its load problem: redundant expert slots, how a token picks a replica, load counting, re-placement (replicate, place, shuffle) and DeepEP vs Mega MoE. A toy rebalances 8 experts on 2 GPUs.',
  'ft-05-balanced-cp': 'Context-parallel prefill with a mirrored split so every GPU gets equal causal work, the compressed-KV plan and the CP all-gathers, and why production does not use CP. A toy splits request "1".',
  'ft-06-batch-invariance-and-determinism': 'Why results change with batch shape (split-K, split-KV, varlen), the switches that pin them, and seeded Philox sampling keys per request. A split-K toy.',
  'ft-07-sampler': 'Logits to tokens in the order the fused kernel uses: masks, force top-k, temperature, top-p, top-k, the seeded draw, log-probabilities and verify rows. A toy sampler.',
  'ft-08-structured-outputs': 'Regex, JSON and EBNF grammars with xgrammar: the compile pool, the matcher, the token bitmask on the GPU and its zero-copy path. A grammar toy over a tiny vocabulary.',
  'ft-09-low-precision': 'FP8 weights with ue8m0 block scales, MXFP4 experts, FP4 compressed KV with E4M3 scales and FP8 window KV: formats, rules and bytes. A quantization toy.',
  'kn-00-index': 'The map from every model part to its kernel, call site and library, and the SM100 features they rely on (tcgen05, TMEM, 2-SM pairs, block scaling, TMA, CLC). Start here for the kernels.',
  'kn-01-tilelang-in-deepinfer': 'DeepInfer\'s 55 TileLang kernels: the backend dispatcher, lazy JIT, PDL, and the sliding-window index and KV-store kernels walked line by line.',
  'kn-02-flashmla-sparse': 'FlashMLA\'s fused sparse attention as DeepInfer calls it: the 528-byte key rows, four warpgroups and one MMA thread, dequantization, and why 64 heads per key make decode compute-bound.',
  'kn-03-deepgemm-fp8-fp4-mega-moe': 'DeepGEMM\'s block-scaled FP8 × FP4 GEMMs, tile scheduling and padding, and Mega MoE: the whole MoE layer, router and mHC mix included, in one kernel.',
  'kn-04-deepep-and-userbuffer': 'DeepEP dispatch and combine with the expanded layout, overlap with the shared expert, the communication SM budget, CP all-gathers on copy engines, and the userbuffer owner of all of it.',
  'kn-05-deepselect-topk': 'DeepSelect\'s scan, filter and compact top-k with a random block order and its expected-work bound, and every place DeepInfer calls it (indexer, candidate blocks, sampler).',
};

const byOut = Object.fromEntries(PAGES.map((p) => [p.out, p]));
const bySrc = Object.fromEntries(PAGES.map((p) => [p.src, p]));
module.exports = { SRC, DOCS, ROOT, COMMIT, CODE_BASE, PAGES, DESC, byOut, bySrc };
