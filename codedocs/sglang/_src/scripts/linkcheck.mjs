// linkcheck.mjs — load each built page in headless Chrome after the runtime ran, collect every id (also inside
// <template>s) and check every local href: the file must exist and the #id must exist in it.
// Adapted from ~/.cache/html-design-tools/linkcheck-xc.mjs: puppeteer is looked up like render-check.mjs does,
// and anchors into pages outside this folder (the vLLM codedocs) are checked by loading those pages too.
//   node linkcheck.mjs page.html [page.html …]      exit 1 if anything is broken, 3 if Chrome cannot start
import { createRequire } from 'node:module';
import { readdirSync, existsSync } from 'node:fs';
import { join, resolve, dirname, relative } from 'node:path';
const tryReq = (dir) => { try { return createRequire(dir.replace(/\/?$/, '/') + 'x.js')('puppeteer'); } catch { return null; } };
const here = new URL('.', import.meta.url).pathname;
const pptr = tryReq(here) || (process.env.PUPPETEER_HOME && tryReq(process.env.PUPPETEER_HOME)) || tryReq(join(process.env.HOME, '.cache/html-design-tools'));
if (!pptr) { console.error('puppeteer not found; set PUPPETEER_HOME (see render-check.mjs)'); process.exit(2); }
const puppeteer = pptr.default || pptr;
const pages = process.argv.slice(2).map((p) => resolve(p));
const base = join(process.env.HOME, '.cache/puppeteer/chrome-headless-shell');
let exe; try { const c = join(base, readdirSync(base).sort().pop(), 'chrome-headless-shell-linux64/chrome-headless-shell'); if (existsSync(c)) exe = c; } catch {}
let b; try { b = await puppeteer.launch({ executablePath: exe, args: ['--no-sandbox', '--allow-file-access-from-files'] }); } catch (e) { console.error('headless Chrome did not start: ' + e.message.split('\n')[0]); process.exit(3); }
const ids = {}, links = {};
const load = async (page) => {
  const p = await b.newPage(); await p.setViewport({ width: 1280, height: 1000 });
  await p.goto('file://' + page, { waitUntil: 'networkidle0' }); await new Promise((r) => setTimeout(r, 1200));
  const r = await p.evaluate(() => {
    const ids = new Set(), hrefs = [];
    const walk = (root, inTpl) => {
      root.querySelectorAll('[id]').forEach((e) => ids.add(e.id));
      root.querySelectorAll('a[href]').forEach((a) => hrefs.push([a.getAttribute('href'), inTpl, (a.textContent || '').trim().slice(0, 40)]));
      root.querySelectorAll('template').forEach((t) => walk(t.content, true));
    };
    walk(document, false);
    return { ids: [...ids], hrefs };
  });
  await p.close(); return r;
};
// Load 6 pages at a time: almost all of a load is waiting for the runtime to settle.
const pool = async (items, fn) => { const q = [...items]; await Promise.all(Array.from({ length: 6 }, async () => { while (q.length) await fn(q.shift()); })); };
await pool(pages, async (page) => { const r = await load(page); ids[page] = new Set(r.ids); links[page] = r.hrefs; });
const root = dirname(dirname(here.replace(/\/$/, '')));
// Anchors into pages outside this folder (the vLLM codedocs) are checked too: load each such target once, ids only.
const external = new Set();
for (const page of pages) for (const [h] of links[page]) {
  if (/^(https?:|mailto:|javascript:|data:)/.test(h) || !h.includes('#')) continue;
  const [path] = h.split('#'); if (!path) continue;
  const target = resolve(dirname(page), path);
  if (target.endsWith('.html') && !ids[target] && !target.startsWith(root + '/') && existsSync(target)) external.add(target);
}
await pool(external, async (t) => { ids[t] = new Set((await load(t)).ids); });
await b.close();
let externalAnchors = 0;
const rel = (f) => relative(root, f);
let total = 0; const broken = [];
for (const page of pages) for (const [h, inTpl, txt] of links[page]) {
  if (/^(https?:|mailto:|javascript:|data:)/.test(h)) continue;
  total++;
  const [path, frag] = h.split('#');
  const target = path ? resolve(dirname(page), path) : page;
  if (!existsSync(target)) { broken.push(`${rel(page)}: ${h} (missing file)${inTpl ? ' [template]' : ''} "${txt}"`); continue; }
  if (frag && target.endsWith('.html')) {
    const set = ids[target];
    if (!set) { broken.push(`${rel(page)}: ${h} (target not loaded)`); continue; }
    if (!target.startsWith(root + '/')) externalAnchors++;
    if (!set.has(decodeURIComponent(frag))) broken.push(`${rel(page)}: ${h} (missing id)${inTpl ? ' [template]' : ''} "${txt}"`);
  }
}
console.log(`linkcheck: pages ${pages.length}, local links ${total} (${externalAnchors} anchors into ${external.size} pages outside this folder, checked), broken ${broken.length}`);
for (const x of broken) console.log('  ' + x);
process.exit(broken.length ? 1 : 0);
