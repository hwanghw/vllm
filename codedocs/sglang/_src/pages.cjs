// The one list of pages in the SGLang series. build.mjs and the checks read it. Add or change a page here first.
//   src    : the source is _src/<src>.src.html
//   out    : the built page, relative to codedocs/sglang/
//   status : 'done' (source exists, page is built) or 'planned' (README shows it as plain text, never a link)
const path = require('path');
const SRC = __dirname;
const DOCS = path.resolve(__dirname, '..');
const HOME = process.env.HOME;
// Two read-only checkouts, both at the pins. doc-code src= and the citation checks read them.
const SGLANG = process.env.SGLANG_REPO || '/home/wangh/src/mysglang';
const SGLANG_SHA = 'bd2e0edd7747395cd614e9f96d967e03fd2a42e9';
const VLLM_SHA = '2cff16864dabd1e839f7a363e492ac28a5feebb7';
const VLLM = process.env.VLLM_PIN || `${HOME}/.cache/html-design-tools/codedocs-build/vllm-pins/${VLLM_SHA}`;

const P = (src, title, status, desc) => ({ src, out: `${src}.html`, title, status, desc });
const PAGES = [
  P('README', 'SGLang codedocs: a roadmap', 'done', ''),
  P('00-sglang-inference', 'How SGLang runs one request (the hub)', 'done', 'Processes, queues and messages; the shared example in 12 steps; what SGLang and vLLM each have.'),
  P('01-scheduler-and-batching', 'The scheduler and batching', 'done', 'Prefill first, chunked prefill, admission by estimate, taking requests back, and mixed chunks.'),
  P('02-prefix-cache', 'The prefix cache', 'done', 'One radix tree for all cached prefixes, next to vLLM\'s block hashes.'),
  P('03-model-execution', 'Model execution', 'done', 'From a batch to a forward pass: token slots, CUDA graphs, startup and memory sizing.'),
  P('04-attention-backends', 'Attention backends', 'done', 'The default per GPU, and how the backend sets the cache\'s page size.'),
  P('05-moe', 'MoE, expert parallelism and load balancing', 'done', 'Routing tokens to experts, across GPUs, and moving experts when load is uneven.'),
  P('06-distributed', 'Many GPUs', 'done', 'Tensor, pipeline and data parallelism, with a scheduler in every rank.'),
  P('06a-pd-disaggregation', 'Prefill and decode on separate servers', 'done', 'Why to split them, and how the KV cache travels.'),
  P('07-speculative-decoding', 'Speculative decoding', 'done', 'Drafting several tokens and checking them in one pass.'),
  P('08-sampling-and-constrained-decoding', 'Sampling and constrained decoding', 'done', 'From logits to a token, and how a JSON schema limits the choice.'),
  P('09-overlap-scheduler', 'The overlap scheduler', 'done', 'Planning the next step while the GPU still runs this one.'),
  P('11-hicache', 'HiCache: GPU, host and storage', 'done', 'Three levels of KV cache, and the opt-in unified memory pool.'),
  P('12-router-and-frontend', 'The router and the frontend language', 'done', 'Two parts that vLLM\'s own tree does not have.'),
  P('14-lora-and-quantization', 'LoRA and quantization', 'done', 'Many adapters on one base model, and smaller weights.'),
  P('16-sglang-vs-vllm', 'SGLang vs vLLM: the whole matrix', 'done', 'Every comparison section in one table.'),
];
module.exports = { SRC, DOCS, SGLANG, VLLM, SGLANG_SHA, VLLM_SHA, PAGES };
