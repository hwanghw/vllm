// check-facts.mjs — check the citations in every written page source against the DeepInfer checkout (pages.cjs ROOT):
//   1. every <code>path</code> or <code>path:L</code> / <code>path:L-M</code> with a repo-looking path names a real
//      file, and the lines are inside it (":L" right after a cited path, e.g. "<code>:587</code>", reuses that path);
//      ("myvllm/<path>:L-M" citations are checked the same way against the myvllm checkout);
//   2. every DEEPINFER_* name appears somewhere in the checkout's code or docs;
//   3. every local href in the source points at a written page (or an id on this page), never at a planned one.
// Exit 1 on any problem.
import { readFileSync, existsSync, readdirSync, statSync } from 'node:fs';
import { join, resolve, dirname, normalize } from 'node:path';
import { createRequire } from 'node:module';
const req = createRequire(import.meta.url);
const { SRC, DOCS, ROOT, PAGES } = req('../pages.cjs');
const done = PAGES.filter((p) => p.status === 'done');
const doneOut = new Set(done.map((p) => normalize(join(DOCS, p.out))));
const plannedOut = new Set(PAGES.filter((p) => p.status !== 'done').map((p) => normalize(join(DOCS, p.out))));
const lineCount = {}; const lines = (f) => (lineCount[f] ??= readFileSync(join(ROOT, f), 'utf8').split('\n').length);
// all DEEPINFER_* names in the checkout (code, docs, scripts), skipping build output and vendor trees
const names = new Set();
const walk = (d) => { for (const n of readdirSync(d)) { if (/^(\.git|\.venv|build|vendor|node_modules|__pycache__|_so)$/.test(n)) continue; const f = join(d, n); const s = statSync(f); if (s.isDirectory()) walk(f); else if (/\.(py|pyi|cpp|hpp|h|md|sh|txt|toml|cfg|yaml|yml|json)$|^Makefile$/.test(n) && s.size < 4e6) for (const m of readFileSync(f, 'utf8').matchAll(/DEEPINFER_[A-Z0-9_]+/g)) names.add(m[0]); } };
walk(ROOT);
const PATH = /^((?:deepinfer|csrc|examples|scripts|tests|deep_cluster|doc|vendor|eval|benchmarks)\/[\w./-]+|build\.sh|setup\.py|Makefile|README\.md|requirements[\w-]*\.txt)(?::(\d+)(?:-(\d+))?)?$/;
// vLLM citations are written "myvllm/<path>:L-M" (the prefix keeps the runtime from linking them to DeepInfer) and are
// checked against the myvllm checkout two folders above DOCS. That tree changes under concurrent edits; ranges are as read.
const VROOT = resolve(DOCS, '..', '..');
const VPATH = /^myvllm\/([\w./-]+?)(?::(\d+)(?:-(\d+))?)?$/;
const vLineCount = {}; const vlines = (f) => (vLineCount[f] ??= readFileSync(join(VROOT, f), 'utf8').split('\n').length);
let bad = 0, checked = 0, vchecked = 0;
const say = (page, msg) => { bad++; console.log(`  ${page}: ${msg}`); };
for (const p of done) {
  const f = join(SRC, `${p.src}.src.html`); if (!existsSync(f)) { say(p.src, 'source missing'); continue; }
  const html = readFileSync(f, 'utf8').replace(/<script\b(?![^>]*text\/plain)[\s\S]*?<\/script>/gi, '');
  let last = null;
  for (const m of html.matchAll(/<code>([^<]+)<\/code>/g)) {
    const t = m[1].trim();
    const cont = t.match(/^:(\d+)(?:-(\d+))?$/);
    const mm = t.match(PATH), vm = t.match(VPATH);
    let file, a, b;
    if (vm || (cont && last && last.startsWith('myvllm:'))) {
      const vf = vm ? vm[1].replace(/\/$/, '') : last.slice(7); const va = vm ? vm[2] : cont[1], vb = vm ? vm[3] : cont[2];
      if (vm) last = 'myvllm:' + vf; checked++; vchecked++;
      if (!existsSync(join(VROOT, vf))) { say(p.src, `no such myvllm path: ${t}`); continue; }
      if (va && statSync(join(VROOT, vf)).isFile()) { const n = vlines(vf); if (+va > n || (vb && +vb > n) || (vb && +vb < +va)) say(p.src, `${t}: myvllm file has ${n} lines`); }
      continue;
    }
    if (mm) { file = mm[1].replace(/\/$/, ''); a = mm[2]; b = mm[3]; last = file; }
    else if (cont && last) { file = last; a = cont[1]; b = cont[2]; }
    else continue;
    checked++;
    if (!existsSync(join(ROOT, file))) { say(p.src, `no such path: ${t}`); continue; }
    if (a && statSync(join(ROOT, file)).isFile()) { const n = lines(file); if (+a > n || (b && +b > n) || (b && +b < +a)) say(p.src, `${t}: file has ${n} lines`); }
  }
  for (const m of html.matchAll(/DEEPINFER_[A-Z0-9_]+/g)) { checked++; if (!names.has(m[0])) say(p.src, `unknown env var ${m[0]}`); }
  const outDir = dirname(join(DOCS, p.out));
  for (const m of html.matchAll(/<a\s[^>]*href="([^"]+)"/g)) {
    const h = m[1]; if (/^(https?:|mailto:|#)/.test(h)) continue;
    const target = normalize(resolve(outDir, h.split('#')[0])); checked++;
    if (plannedOut.has(target)) say(p.src, `links to a planned page: ${h} (show it as "coming soon" text)`);
    else if (!doneOut.has(target) && !existsSync(target)) say(p.src, `link to a missing file: ${h}`);
  }
}
console.log(`check-facts: ${done.length} page sources, ${checked} citations checked (${vchecked} in myvllm), ${bad} problem(s)`);
process.exit(bad ? 1 : 0);
