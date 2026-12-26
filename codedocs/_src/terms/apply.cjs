const fs=require('fs'), path=require('path');
const {D}=require('./dict.cjs');
const SRC='/home/wangh/src/myvllm/codedocs/_src';
const DIR={'whats-new':'vllm-inference','vllm-inference':'vllm-inference','continuous-batching':'vllm-inference','continuous-batching-first-principles':'vllm-inference','continuous-batching-architecture':'vllm-inference','continuous-batching-async':'vllm-inference','kv-cache-manager':'vllm-inference','hybrid-kv-cache':'vllm-inference','gdn-replayssm':'vllm-inference','model-execution':'vllm-inference','moe-vs-dense':'vllm-inference','distributed':'vllm-inference','distributed-vllm':'vllm-inference','pd-disaggregation':'vllm-inference','speculative-decoding':'vllm-inference','sampling':'vllm-inference','sampling_legacy':'vllm-inference','distributed-vllm_legacy':'vllm-inference','cpu-gpu-overlap':'vllm-inference','cpu-gpu-overlap_legacy':'vllm-inference','fusion-passes':'vllm-inference','kv-offloading':'vllm-inference','kv-offloading-simple':'vllm-inference','pooling':'vllm-inference','startup':'vllm-inference','lora':'vllm-inference','quantization':'vllm-inference','arch-overview-tutorial':'arch-overview-tutorial','attention-tutorial':'attention-tutorial','flash-attention-in-vllm':'attention-tutorial','attention-backends':'attention-tutorial','flashinfer-in-vllm':'attention-tutorial','flashinfer-paper':'flashinfer-tutorial','flashinfer-concepts':'flashinfer-tutorial','flashinfer-kernels':'flashinfer-tutorial','flashinfer-build':'flashinfer-tutorial','flashinfer-whats-new':'flashinfer-tutorial','triton-attn-in-vllm':'attention-tutorial','flashattention-1-explained':'attention-tutorial','flashattention-2-explained':'attention-tutorial','flashattention-3-explained':'attention-tutorial','flashattention-4-explained':'attention-tutorial','fa4-cute-dsl':'attention-tutorial','fa4-sm100-forward':'attention-tutorial','fa4-inference-features':'attention-tutorial','fa4-in-vllm':'attention-tutorial','fa4-code-1-overview':'attention-tutorial','fa4-code-2-host':'attention-tutorial','fa4-code-3-producers':'attention-tutorial','fa4-code-4-consumers':'attention-tutorial','fa4-code-5-input-features':'attention-tutorial','fa4-code-6-variants':'attention-tutorial','fa4-sm100-changes':'attention-tutorial','pagedattention-explained':'attention-tutorial','vllm-blog-2023-explained':'attention-tutorial','radixattention-explained':'attention-tutorial','rubin-whats-new':'rubin-sm107','rubin-attention':'rubin-sm107','rubin-lut-b':'rubin-sm107','cute-01-layouts':'cute-tutorial','cute-02-tensors-and-atoms':'cute-tutorial','cute-03-gemm':'cute-tutorial','cute-04-cpp-and-debugging':'cute-tutorial','kv-offload-flow':'vllm-inference','kv-offload-worker':'vllm-inference','kv-offload-tiers':'vllm-inference','kv-offload-performance':'vllm-inference','model-architecture':'vllm-inference','hf-transformers-llama':'vllm-inference','qwen-architectures':'vllm-inference','kv-cache-manager_legacy':'vllm-inference','kv-offloading_legacy':'vllm-inference','kv-offloading-simple_legacy':'vllm-inference','flashattention-3-explained_legacy':'attention-tutorial','qwen3-dense-from-zero':'qwen3-from-zero','qwen3-moe-from-zero':'qwen3-from-zero','qwen3-dense-vs-moe':'qwen3-from-zero','qwen3-next-from-zero':'qwen3-from-zero','qwen3-next-vs-moe':'qwen3-from-zero','qwen4-from-zero':'qwen3-from-zero','qwen3.8-27b-vs-8b':'qwen3-from-zero','cuda-02-paged-attention-kernel':'cuda-tutorial','cuda-03-performance':'cuda-tutorial','cuda-04-lab':'cuda-tutorial','cuda-05-end-to-end':'cuda-tutorial','cuda-06-today':'cuda-tutorial','cuda-core-concepts':'cuda-tutorial','cuda-fast-and-correct':'cuda-tutorial','cuda-moving-data-and-graphs':'cuda-tutorial','cuda-tensor-cores-and-warp-jobs':'cuda-tutorial','cuda-start-here':'cuda-tutorial'};
const DRY=!process.argv.includes('--write'); // dry by default: a bare run or require() must never write (incident 2026-12-24)
const src={}; for(const p in DIR) src[p]=fs.readFileSync(`${SRC}/${p}.src.html`,'utf8');
const esc=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
const strip=s=>s.replace(/<span class="eli5-tag">[\s\S]*?<\/span>/g,'').replace(/<[^>]+>/g,'').replace(/&amp;/g,'&').trim();
const slug=s=>strip(s).toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'').slice(0,48);
// resolve "more" targets, adding stable ids to headings
function resolve(page,sel){
  if(sel.startsWith('#')){ if(!src[page].includes(`id="${sel.slice(1)}"`) && !new RegExp(`\\banchor=(?:[\\w-]+,)*${esc(sel.slice(1))}(?![\\w-])`).test(src[page])) throw new Error(`missing id ${sel} in ${page}`); return sel.slice(1);}
  const re=/<(h[23])((?:\s[^>]*)?)>([\s\S]*?)<\/\1>/g; let m, h2i=0;
  while((m=re.exec(src[page]))){ if(m[1]==='h2')h2i++; if(strip(m[3])===sel || strip(m[3]).startsWith(sel)){
      const idm=m[2].match(/id="([^"]+)"/); if(idm) return idm[1];
      if(m[1]==='h2' && Object.values(src).some(s=>s.includes(`#s${h2i}"`))) return 's'+h2i;
      const id=slug(m[3]); const open=`<${m[1]}${m[2]} id="${id}">`;
      src[page]=src[page].slice(0,m.index)+open+src[page].slice(m.index+(`<${m[1]}${m[2]}>`).length); return id; } }
  throw new Error(`heading "${sel}" not found in ${page}`);
}
// built file names (03-model-execution, ...) come from the maps in rebuild-all.sh, so no renumbering step is needed afterwards
const NAMES={}; for(const m of fs.readFileSync(process.env.HOME+'/.cache/html-design-tools/codedocs-build/rebuild-all.sh','utf8').matchAll(/\[([\w.-]+)\]=([\w.-]+)/g)) NAMES[m[1]]=m[2];
const outName=n=>n.endsWith('_legacy')?outName(n.slice(0,-7))+'_legacy':(NAMES[n]||n);
const href=(from,to,id)=>from===to?`#${id}`:(DIR[from]===DIR[to]?`${outName(to)}.html#${id}`:`../${DIR[to]}/${outName(to)}.html#${id}`);
for(const e of D) if(e.o.more) e.target=[e.o.more[0],resolve(e.o.more[0],e.o.more[1])];
function regions(s,res){const out=[];for(const re of res)for(const m of s.matchAll(re))out.push([m.index,m.index+m[0].length]);return out;}
const inR=(rs,i)=>rs.some(([a,b])=>i>=a&&i<b);
// words that the readers of these pages already know, or that the page itself teaches
const KNOWN=[[/^(cuda-|flashinfer-paper|qwen-arch)/,['Logits']],[/^(cute-02|rubin-lut-b)/,['Decode']],[/^qwen-arch/,['Draft tokens']],[/^continuous-batching-async/,['Thread block']],[/^(cuda|cute)-/,['Thread block','Warp','SM (streaming multiprocessor)','Kernel (GPU)','Tensor cores','HBM','CUDA stream']],[/^cute-/,['CuTe DSL','CUTLASS']],[/^flashinfer-/,['FlashInfer']],[/^triton-/,['Triton','Kernel (GPU)','Launch grid','Attention backend']],[/^kv-offload/,['KV cache offloading']],[/^qwen3-(dense|moe)-from/,['Residual stream','Embedding table']],[/^flashattention-3/,['FA3 (FlashAttention-3)','FlashAttention']],[/^flash|^fa4/,['FlashAttention']]];
const report={};
for(const page in DIR){
  let s=src[page];
  const refsA=s.indexOf('═ refs'), refsB=refsA<0?-1:s.indexOf('<!-- ═',refsA+10);
  const base=regions(s,[/<title\b[\s\S]*?<\/title>/g,/<script\b[\s\S]*?<\/script>/g,/<style\b[\s\S]*?<\/style>/g,/<pre\b[\s\S]*?<\/pre>/g,/<svg\b[\s\S]*?<\/svg>/g,/<template\b[\s\S]*?<\/template>/g,/<(h[1-6])\b[\s\S]*?<\/\1>/g,/<header\b[\s\S]*?<\/header>/g,/<dl class="glossary">[\s\S]*?<\/dl>/g,/<a\b[\s\S]*?<\/a>/g,/<div class="walk-vars">[\s\S]*?<\/div>/g,/<ol class="read-path">[\s\S]*?<\/ol>/g,/<span class="tip"[^>]*>[\s\S]*?<\/template>\s*<\/span>/g,/<table class="alias[\s\S]*?<\/table>/g,/<select\b[\s\S]*?<\/select>/g,
    // non-prose: diagram legends and keys, figures, token rows, and the custom blocks whose text is labels or trace data (doc-note stays: it is prose)
    /<(div|span|ul|ol|p)(?=[\s>])[^>]*class="[^"]*\b(flow-legend|fl-legend|fl-item|bp-legend|[\w-]*-key|legend|tok-row)\b[^"]*"[^>]*>[\s\S]*?<\/\1>/g,/<!-- ?gen:([\w-]+)(?::start)? ?-->[\s\S]*?<!-- ?(?:\/gen:\1|gen:\1:end) ?-->/g,/<(button|summary|nav)\b[\s\S]*?<\/\1>/g,/<figure\b[\s\S]*?<\/figure>/g,/<(doc-(?:code|flow|trace-map|trace|anim|seq|class|machine|schema|calls|tree))(?=[\s>])[\s\S]*?<\/\1>/g]);
  if(refsA>0&&refsB>0) base.push([refsA,refsB]);
  const tags=regions(s,[/<[^>]+>/g]), code=regions(s,[/<code>[\s\S]*?<\/code>/g]), bold=regions(s,[/<b>[\s\S]*?<\/b>/g,/<strong>[\s\S]*?<\/strong>/g,/<dfn>[\s\S]*?<\/dfn>/g]);
  const tipText=[...s.matchAll(/<span class="tip"[^>]*>([\s\S]*?)<template>/g)].map(m=>strip(m[1]).toLowerCase());
  const used=[], edits=[]; report[page]=[];
  const ORDER=[...D].sort((x,y)=>Math.max(...y.m.map(t=>t.length))-Math.max(...x.m.map(t=>t.length)));
  for(const e of ORDER){
    if(e.o.pages && !e.o.pages.includes(page)) continue;
    if(e.o.notPages && e.o.notPages.includes(page)) continue;
    if(KNOWN.some(([re,titles])=>re.test(page)&&titles.includes(e.h))) continue;
    if(e.m.some(x=>tipText.includes(x.replace(/^c:/,'').toLowerCase()))) continue;
    let best=null;
    for(const x of e.m){
      const isC=x.startsWith('c:'), t=isC?x.slice(2):x;
      const re=isC?new RegExp(`<code>${esc(t)}</code>`,'g'):new RegExp(`(?<![\\w\\-/.#])${esc(t)}(?![\\w\\-/])`,'g'+(e.o.ci?'i':''));
      for(const m of s.matchAll(re)){const i=m.index;
        if(inR(base,i)) continue; if(e.o.notAfter&&e.o.notAfter.test(strip(s.slice(Math.max(0,i-60),i).replace(/^[^<]*>/,''))+(/\s$/.test(s.slice(0,i))?' ':''))) continue; if(!isC&&(inR(code,i)||inR(tags,i))) continue; if(used.some(([p,q])=>i<q&&i+m[0].length>p)) continue;
        if(best===null||i<best.i) best={i,len:m[0].length,isC,bold:inR(bold,i)}; break;}
    }
    if(!best) continue;
    if(best.bold){report[page].push('·'+e.h+' (bold)');continue;}
    if(used.some(([a,b])=>best.i<b&&best.i+best.len>a)) continue;
    used.push([best.i,best.i+best.len]);
    const more=e.target?`<p class="tip-more"><a href="${href(page,e.target[0],e.target[1])}">More ›</a></p>`:'';
    edits.push([best.i,best.len,`<span class="tip">${s.substr(best.i,best.len)}<template><h5>${e.h}</h5><p>${e.b}</p>${more}</template></span>`]);
    report[page].push(e.h); if(process.env.CTX && new RegExp(process.env.CTX).test(e.h)) console.log("  ["+page+"] "+e.h+" :: "+strip(s.slice(Math.max(0,best.i-110),best.i+best.len+60)).replace(/\s+/g," "));
  }
  edits.sort((a,b)=>b[0]-a[0]); for(const [i,l,r] of edits) s=s.slice(0,i)+r+s.slice(i+l);
  src[page]=s;
}
// refresh: rebuild every script-made card (title matches a dictionary entry) from the current dictionary
const byTitle=new Map(D.map(e=>[e.h,e]));let refreshed=0;
// refresh: existing cards are left alone, text and link: many are page-specific although they share a title with an entry.
// To change a shared text, edit dict.cjs and run once with --was='old text' (HTML of the old <p> body).
const WAS=process.argv.filter(a=>a.startsWith('--was=')).map(a=>a.slice(6));
for(const page in DIR){src[page]=src[page].replace(/<template><h5>([^<]*)<\/h5><p>([\s\S]*?)<\/p>(<p class="tip-more">[\s\S]*?<\/p>)?<\/template>/g,(m,h,b)=>{const e=byTitle.get(h);if(!e||!WAS.includes(b))return m;
  const more=e.target?`<p class="tip-more"><a href="${href(page,e.target[0],e.target[1])}">More ›</a></p>`:"";const r=`<template><h5>${e.h}</h5><p>${e.b}</p>${more}</template>`;if(r!==m){refreshed++;if(process.env.REF)console.log('REF',page,h,(m.match(/href="[^"]*/)||[''])[0],'->',(r.match(/href="[^"]*/)||[''])[0]);}return r;});}
console.log("refreshed cards:",refreshed);
for(const p in report) console.log(`== ${p} (${report[p].filter(x=>!x.startsWith('·')).length}): ${report[p].join(' | ')}`);
if(!DRY) for(const p in DIR) fs.writeFileSync(`${SRC}/${p}.src.html`,src[p]);
