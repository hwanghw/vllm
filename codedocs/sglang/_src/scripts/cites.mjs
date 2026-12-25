// cites.mjs: print the code line behind every `path:line` citation in a page source, so a person can compare
// the claim with the code. pack.mjs only checks that the line exists.
//   node cites.mjs <src> [...]
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';
const { SRC, SGLANG, VLLM } = createRequire(import.meta.url)('../pages.cjs');
for (const name of process.argv.slice(2)) {
  const s = readFileSync(join(SRC, `${name}.src.html`), 'utf8'); const seen = new Set();
  for (const m of s.matchAll(/(?<![\w\/.-])((?:vllm|srt|python|rust|sgl-router|docs)\/[\w\/.-]+\.(?:py|rs|mdx|md)):(\d+)(?:[-–](\d+))?/g)) {
    if (seen.has(m[0])) continue; seen.add(m[0]);
    const rel = m[1].replace(/^srt\//, 'python/sglang/srt/'); const f = join(rel.startsWith('vllm/') ? VLLM : SGLANG, rel);
    const L = existsSync(f) ? readFileSync(f, 'utf8').split('\n') : null;
    console.log(`${m[0]}\n    ${L ? (L[m[2] - 1] ?? '** NO SUCH LINE **').trim().slice(0, 110) : '** NO SUCH FILE **'}${m[3] && L ? '  …  ' + (L[m[3] - 1] ?? '** NO SUCH LINE **').trim().slice(0, 60) : ''}`);
  }
}
