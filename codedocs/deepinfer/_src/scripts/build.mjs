// build.mjs — rebuild every written DeepInfer page. Run from anywhere:
//   node /home/wangh/src/myvllm/codedocs/deepinfer/_src/scripts/build.mjs [--no-render] [--only=<src>]
// Steps:
//   1. copy shared/dt-widgets.css.html into each written page source, between the gen:dt-css markers;
//   2. write the README track tables from pages.cjs (between the gen:tracks markers);
//   3. node terms/apply.cjs  (hover cards; edits the sources in place; idempotent);
//   4. pack each written page: node runtime/pack.mjs _src/<src>.src.html --root <DeepInfer checkout> -o <out>;
//   5. node scripts/check-facts.mjs  (paths, line numbers, env vars, links to planned pages);
//   6. node scripts/linkcheck.mjs on the built pages, then render-check.mjs on each (both need headless Chrome;
//      if it cannot start, say so and open the pages in a browser instead). --no-render skips step 6.
import { readFileSync, writeFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
const req = createRequire(import.meta.url);
const { SRC, DOCS, ROOT, PAGES, DESC } = req('../pages.cjs');
const args = process.argv.slice(2);
const only = (args.find((a) => a.startsWith('--only=')) || '').slice(7);
const done = PAGES.filter((p) => p.status === 'done' && (!only || p.src === only));
const node = process.execPath;
const run = (file, a, opt = {}) => spawnSync(node, [file, ...a], { cwd: SRC, encoding: 'utf8', ...opt });
let fail = 0;

// 1. shared widget CSS
const css = readFileSync(join(SRC, 'shared/dt-widgets.css.html'), 'utf8').trim();
for (const p of PAGES.filter((x) => x.status === 'done' && x.src !== 'README')) {
  const f = join(SRC, `${p.src}.src.html`); if (!existsSync(f)) continue;
  const s = readFileSync(f, 'utf8');
  const t = s.replace(/(<!-- gen:dt-css:start[^>]*-->)[\s\S]*?(<!-- gen:dt-css:end -->)/, `$1\n${css}\n$2`);
  if (t !== s) writeFileSync(f, t);
}

// 2. README track tables
const TRACKS = [
  ['getting-started', 'Track 1 · Getting started', 'Build DeepInfer, call it, and test it.'],
  ['overview', 'Track 2 · Architecture tour', 'One page for the whole engine. Read it first.'],
  ['architecture', 'Track 3 · DeepInfer architecture: the hub and deep dives', 'The engine part by part, down to the code, ending with a comparison with vLLM.'],
  ['from-zero', 'Track 4 · DeepSeek-V4.1-Flash from zero', 'The model piece by piece, with a toy copy in every page and the real shapes from <code>config.json</code>.'],
  ['features', 'Track 5 · Feature deep dives', 'The features the README lists, one page each.'],
  ['kernels', 'Track 6 · Kernels', 'The kernel libraries under the model.'],
];
const ids = { 'getting-started': 'getting-started', overview: 'overview-track', architecture: 'architecture', 'from-zero': 'from-zero', features: 'features', kernels: 'kernels' };
const num = (out) => (out.match(/\/(\d\d)-/) || [, '—'])[1];
let tracks = '';
for (const [tr, h, lead] of TRACKS) {
  const ps = PAGES.filter((p) => p.track === tr);
  const n = ps.filter((p) => p.status === 'done').length;
  tracks += `\n<h2 id="${ids[tr]}">${h}</h2>\n<p class="lead">${lead} ${n} of ${ps.length} written.</p>\n<table class="rm-table">\n  <tr><th>#</th><th>Page</th><th>What it covers</th></tr>\n`;
  for (const p of ps) {
    const title = p.status === 'done' ? `<a href="${p.out}">${p.title}</a>` : `<span class="rm-soon">${p.title}<small>coming soon</small></span>`;
    tracks += `  <tr><td>${num(p.out)}</td><td>${title}</td><td>${DESC[p.src] || ''}</td></tr>\n`;
  }
  tracks += '</table>\n';
}
{
  const f = join(SRC, 'README.src.html'); const s = readFileSync(f, 'utf8');
  const t = s.replace(/(<!-- gen:tracks:start[^>]*-->)[\s\S]*?(<!-- gen:tracks:end -->)/, `$1${tracks}$2`);
  if (t !== s) writeFileSync(f, t);
}

// 3. hover terms
{ const r = run(join(SRC, 'terms/apply.cjs'), []); process.stdout.write(r.stdout); if (r.status) { process.stderr.write(r.stderr); console.error('terms/apply.cjs failed'); process.exit(1); } }

// 4. pack
const built = [];
for (const p of done) {
  const src = join(SRC, `${p.src}.src.html`); if (!existsSync(src)) { console.error(`missing source ${src}`); fail++; continue; }
  const out = join(DOCS, p.out); mkdirSync(dirname(out), { recursive: true });
  const r = run(join(SRC, 'runtime/pack.mjs'), [src, '--root', ROOT, '-o', out]);
  const log = (r.stdout + r.stderr).split('\n').filter((l) => !/^\s+· filled </.test(l)).join('\n');
  console.log(log.trim());
  if (r.status !== 0 || !existsSync(out)) { fail++; console.error(`✗ pack failed: ${p.src}`); continue; }
  built.push(out);
}

// 5. fact checks
{ const r = run(join(SRC, 'scripts/check-facts.mjs'), []); process.stdout.write(r.stdout); if (r.status) fail++; }

// 6. links and rendering
if (!args.includes('--no-render') && built.length) {
  const all = PAGES.filter((p) => p.status === 'done').map((p) => join(DOCS, p.out)).filter(existsSync);
  const r = run(join(SRC, 'scripts/linkcheck.mjs'), all); process.stdout.write(r.stdout + r.stderr); if (r.status === 1) fail++;
  for (const out of built) {
    const shots = join('/tmp', `deepinfer-render-${process.getuid()}`, out.slice(DOCS.length + 1).replace(/[\/.]/g, '_'));
    const rc = run(join(SRC, 'scripts/render-check.mjs'), [out, shots], { env: { ...process.env, PUPPETEER_HOME: process.env.PUPPETEER_HOME || join(process.env.HOME, '.cache/html-design-tools') } });
    console.log(`render-check ${out.slice(DOCS.length + 1)}: ${(rc.stdout + rc.stderr).trim().split('\n').slice(-12).join('\n  ')}`);
    if (rc.status === 1) fail++;
  }
}
for (const out of built) console.log(`  ${out.slice(DOCS.length + 1)}  ${Math.round(statSync(out).size / 1024)} KB`);
console.log(fail ? `✗ build finished with ${fail} problem(s)` : '✓ build ok');
process.exit(fail ? 1 : 0);
