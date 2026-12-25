// render-check.mjs — open an html-design page in headless Chrome, report runtime problems, step every
// doc-anim, step every doc-trace and click every call on its map, check phone width, and save screenshots
// (full.png, phone.png, anim-N.png, trace-N.png) to <out-dir>.
//
//   node render-check.mjs page.packed.html <out-dir> [--dark]
//
// Needs the npm package "puppeteer". It is looked up next to this script, then in $PUPPETEER_HOME, then in
// the current folder. One-time setup (any folder you like):
//   mkdir -p ~/.cache/html-design-tools && cd ~/.cache/html-design-tools && npm init -y && npm i puppeteer
//   export PUPPETEER_HOME=~/.cache/html-design-tools
// Headless Chrome can fail under WSL2 or in a sandbox. If launch fails, tell the user and ask them to open
// the page in their own browser instead.
import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';
const tryReq = (dir) => { try { return createRequire(dir.replace(/\/?$/, '/') + 'x.js')('puppeteer'); } catch { return null; } };
const here = new URL('.', import.meta.url).pathname;
const pptr = tryReq(here) || (process.env.PUPPETEER_HOME && tryReq(process.env.PUPPETEER_HOME)) || tryReq(process.cwd());
if (!pptr) { console.error('puppeteer not found — see the setup lines at the top of this script'); process.exit(2); }
const puppeteer = pptr.default || pptr;
import { readdirSync, mkdirSync } from 'node:fs';
import { resolve, join } from 'node:path';
const [page_, out, ...rest] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const base = join(process.env.HOME, '.cache/puppeteer/chrome-headless-shell');
let exe; try { const ver = readdirSync(base).sort().pop(); const c = join(base, ver, 'chrome-headless-shell-linux64/chrome-headless-shell'); if (existsSync(c)) exe = c; } catch {}
let browser; try { browser = await puppeteer.launch({ executablePath: exe, args: ['--no-sandbox', '--allow-file-access-from-files'] }); } catch (e) { console.error('headless Chrome did not start: ' + e.message.split('\n')[0] + '\nOpen the page in a normal browser instead.'); process.exit(3); }
const p = await browser.newPage();
const problems = [];
p.on('console', (m) => { if (['error', 'warning'].includes(m.type())) problems.push(`console.${m.type()}: ${m.text()}`); });
p.on('pageerror', (e) => problems.push('pageerror: ' + e.message));
if (rest.includes('--dark')) await p.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'dark' }]);
await p.setViewport({ width: 1280, height: 900 });
await p.goto('file://' + resolve(page_), { waitUntil: 'load' });
await p.waitForFunction(() => document.documentElement.dataset.nwReady === '1', { timeout: 8000 }).catch(() => problems.push('runtime never set nwReady'));
await new Promise((r) => setTimeout(r, 600));
const errs = await p.$$eval('.nw-err', (els) => els.map((e) => e.textContent.slice(0, 300)));
errs.forEach((e) => problems.push('nw-err: ' + e));
// figures that overflow their frame or are empty
const figs = await p.$$eval('doc-flow, doc-seq, doc-class, doc-machine, doc-anim', (els) => els.map((e) => ({ tag: e.tagName.toLowerCase(), id: e.id, svg: !!e.querySelector('svg'), h: e.getBoundingClientRect().height })));
figs.filter((f) => f.tag !== 'doc-anim' && (!f.svg || f.h < 40)).forEach((f) => problems.push(`empty figure <${f.tag}#${f.id}>`));
// drive every animation: step through to the end
const anims = await p.$$('doc-anim');
for (let i = 0; i < anims.length; i++) {
  const n = await anims[i].evaluate((el) => el._anim ? el._anim.count : -1);
  if (n < 0) { problems.push(`doc-anim #${i} has no controller`); continue; }
  for (let k = 0; k < n; k++) { await anims[i].evaluate((el, k) => el._anim.go(k), k); await new Promise((r) => setTimeout(r, 120)); }
  await anims[i].evaluate((el) => el._anim.go(Math.min(1, el._anim.count - 1)));
  await anims[i].screenshot({ path: join(out, `anim-${i}.png`) }).catch(() => {});
}
// drive every doc-trace: each stop of its stepper, then each call on its map (which must move the stepper there)
const traces = await p.$$('doc-trace, doc-trace-map'); let traceSteps = 0;
for (let i = 0; i < traces.length; i++) {
  const r = await traces[i].evaluate((el) => {
    const out = { name: `<${el.tagName.toLowerCase()}#${el.id || el.getAttribute('for')}>`, steps: 0, bars: 0, errs: [] };
    const tr = el._trace || document.getElementById(el.getAttribute('for') || '')?._trace;
    const view = el.getAttribute('view') || 'stepper';
    if (el.tagName === 'DOC-TRACE' && view !== 'timeline' && !el._trace) out.errs.push('no stepper controller');
    if (el._trace) {
      for (let k = 0; k < el._trace.count; k++) {
        el._trace.go(k);
        if (el._trace.pos !== k) out.errs.push(`stop ${k + 1} did not show`);
        if (!el.querySelector('.tr-now')?.textContent.trim()) out.errs.push(`stop ${k + 1} has an empty card`);
      }
      out.steps = el._trace.count;
    }
    if ((el.tagName === 'DOC-TRACE-MAP' || view !== 'stepper') && !el._tmap) out.errs.push('no map');
    if (el._tmap) {
      const bars = [...el.querySelectorAll('.tm-bar')]; out.bars = bars.length; if (!bars.length) out.errs.push('empty map');
      for (const b of bars) {
        b.click();
        if (tr) { const api = tr.api; const fr = api.M.T.events[api.cur].frame; if (fr !== +b.dataset.f) out.errs.push(`map call ${b.textContent.trim()} did not open in the stepper`); }
      }
    }
    if (el._trace) el._trace.go(0);
    return out;
  });
  r.errs.forEach((e) => problems.push(`${r.name}: ${e}`)); traceSteps += r.steps;
  await traces[i].screenshot({ path: join(out, `trace-${i}.png`) }).catch(() => {});
}
await p.evaluate(() => window.scrollTo(0, 0));
await p.screenshot({ path: join(out, 'full.png'), fullPage: true });
await p.setViewport({ width: 390, height: 844 });
await new Promise((r) => setTimeout(r, 300));
const overflow = await p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
if (overflow > 4) problems.push(`phone width: page overflows horizontally by ${overflow}px`);
await p.screenshot({ path: join(out, 'phone.png'), fullPage: false });
const respond = await p.evaluate(() => !!document.querySelector('.nw-respond'));
if (!respond) problems.push('no Respond button');
console.log(JSON.stringify({ figures: figs.length, anims: anims.length, traces: traces.length, traceSteps, problems }, null, 1));
await browser.close();
