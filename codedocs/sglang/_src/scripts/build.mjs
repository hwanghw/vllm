// build.mjs: write the README page table, pack pages, check links.
//   node build.mjs [<src> ...] [--no-links]      no names = every page with status 'done'
import { readFileSync, writeFileSync, existsSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
const { SRC, DOCS, SGLANG, VLLM, PAGES } = createRequire(import.meta.url)('../pages.cjs');
const args = process.argv.slice(2); const names = args.filter((a) => !a.startsWith('--'));
const unknown = names.filter((n) => !PAGES.some((p) => p.src === n)); if (unknown.length) { console.error(`not in pages.cjs: ${unknown}`); process.exit(2); }
const done = PAGES.filter((p) => p.status === 'done'); const build = names.length ? done.filter((p) => names.includes(p.src)) : done;
const run = (file, a) => spawnSync(process.execPath, [file, ...a], { cwd: SRC, encoding: 'utf8', maxBuffer: 1 << 26 });
let fail = 0;

{ // the README's table comes from pages.cjs, so a planned page can never become a dead link
  const rows = PAGES.filter((p) => p.src !== 'README').map((p) => `  <tr><td>${p.src.match(/^\w+/)[0]}</td><td>${p.status === 'done' ? `<a href="${p.out}">${p.title}</a>` : `${p.title} <small class="soon">not written yet</small>`}</td><td>${p.desc}</td></tr>`).join('\n');
  const f = join(SRC, 'README.src.html'); const s = readFileSync(f, 'utf8');
  const t = s.replace(/(<!-- gen:pages:start -->)[\s\S]*?(<!-- gen:pages:end -->)/, (_, a, b) => `${a}\n<table class="rm-table">\n  <tr><th>#</th><th>Page</th><th>What it covers</th></tr>\n${rows}\n</table>\n${b}`);
  if (t !== s) writeFileSync(f, t);
}
for (const p of build) {
  const out = join(DOCS, p.out);
  const r = run(join(SRC, 'runtime/pack.mjs'), [join(SRC, `${p.src}.src.html`), '--root', SGLANG, '--root', VLLM, '-o', out]);
  console.log((r.stdout + r.stderr).split('\n').filter((l) => !/^\s+· filled </.test(l)).join('\n').trim());
  if (r.status !== 0) { fail++; console.error(`FAILED to pack ${p.src}`); } else console.log(`  ${p.out}  ${Math.round(statSync(out).size / 1024)} KB`);
}
if (!args.includes('--no-links')) { const r = run(join(SRC, 'scripts/linkcheck.mjs'), done.map((p) => join(DOCS, p.out)).filter(existsSync)); process.stdout.write(r.stdout + r.stderr); if (r.status) fail++; }
console.log(fail ? `build finished with ${fail} problem(s)` : 'build ok'); process.exit(fail ? 1 : 0);
