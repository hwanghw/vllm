/* htmldesign.js — html-design additions to the htmlplan runtime.
   Load AFTER htmlplan.js. Adds:
     <doc-class>  a UML class diagram (classes, members, inheritance / composition / use)
     <doc-anim>   a step-through animation over a doc-flow / doc-seq / doc-class, or over HTML frames
     <doc-trace>  one run of the code across calls and processes: a debugger-style stepper and a swimlane map
     doc-code walk mode  <doc-code walk> / <body data-code-walk>: the code beside a bubble that explains the selected line
   Pure parsers + layout live on globalThis.HtmlPlan so pack.mjs can lint with them. */
(function () {
'use strict';
const NW = globalThis.HtmlPlan || (globalThis.HtmlPlan = {});
const HAS_DOM = typeof document !== 'undefined';

/* ───────────────────────── doc-class: parser ───────────────────────── */
const KINDS = new Set(['class', 'abstract', 'interface', 'dataclass', 'enum', 'protocol', 'mixin']);
const TONES = new Set(['accent', 'green', 'amber', 'red', 'blue', 'purple', 'muted']);
// relation operators → { kind, flip } ; the line is drawn src → dst and the marker sits at dst
const REL = [
  ['<|--', 'inherit', true], ['--|>', 'inherit', false],
  ['<|..', 'realize', true], ['..|>', 'realize', false],
  ['*--', 'compose', true], ['--*', 'compose', false],
  ['o--', 'aggregate', true], ['--o', 'aggregate', false],
  ['<--', 'assoc', true], ['-->', 'assoc', false],
  ['<..', 'depend', true], ['..>', 'depend', false],
  ['--', 'link', false],
];
const REL_RE = new RegExp(`^([\\w.]+)\\s+(${REL.map((r) => r[0].replace(/[|*.]/g, '\\$&')).join('|')})\\s+([\\w.]+)(?:\\s*:\\s*(.*))?$`);

/** Class DSL → { classes:{name:{name,kind,file,line,note,tone,fields,methods}}, order, rels:[{src,dst,kind,label,ln}], grid, errors } */
NW.parseClass = function parseClass(text) {
  const m = { classes: {}, order: [], rels: [], grid: [], errors: [] };
  let cur = null;
  const cls = (name, ln) => { if (!m.classes[name]) { m.classes[name] = { name, kind: 'class', file: '', line: 0, note: '', tone: '', fields: [], methods: [], ln, declared: false }; m.order.push(name); } return m.classes[name]; };
  String(text).split('\n').forEach((raw, i) => {
    const ln = i + 1; if (!raw.trim() || /^\s*\/\//.test(raw)) return;
    if (/^\s+\S/.test(raw)) {                                        // indented → a member of the class above
      if (!cur) { m.errors.push(`line ${ln}: member "${raw.trim()}" has no class above it`); return; }
      let t = raw.trim(); let key = false; if (t.startsWith('!')) { key = true; t = t.slice(1).trim(); }
      (/\(/.test(t) ? cur.methods : cur.fields).push({ text: t, key }); return;
    }
    const line = raw.trim(); cur = null; let mm;
    if (line.startsWith('|')) { m.grid.push(line.replace(/^\||\|$/g, '').split('|').map((c) => c.trim()).map((c) => (c && c !== '.' && c !== '·') ? (cls(c, ln), c) : null)); return; }
    if ((mm = line.match(REL_RE))) {
      const [, a, op, b, label] = mm; const r = REL.find((x) => x[0] === op); cls(a, ln); cls(b, ln);
      const [src, dst] = r[2] ? [b, a] : [a, b];
      m.rels.push({ src, dst, kind: r[1], label: (label || '').trim(), ln }); return;
    }
    if ((mm = line.match(/^(\w+)\s+([\w.]+)\s*(.*)$/)) && KINDS.has(mm[1].toLowerCase())) {
      const c = cls(mm[2], ln); c.kind = mm[1].toLowerCase(); c.declared = true; c.ln = ln; let rest = mm[3];
      const note = rest.match(/(?:^|\s)#\s+(.*)$/); if (note) { c.note = note[1].trim(); rest = rest.slice(0, note.index); }
      const tone = rest.match(/\[([\w\s,]+)\]/); if (tone) { tone[1].split(/[\s,]+/).filter(Boolean).forEach((t) => { if (TONES.has(t)) c.tone = t; else m.errors.push(`line ${ln}: unknown tone "${t}" (tones: ${[...TONES].join(' ')})`); }); rest = rest.replace(tone[0], ''); }
      const at = rest.match(/@\s*([^\s:]+):(\d+)/); if (at) { c.file = at[1]; c.line = +at[2]; rest = rest.replace(at[0], ''); }
      if (rest.trim()) m.errors.push(`line ${ln}: could not read "${rest.trim()}" after class ${c.name} — expected  @ path:line  [tone]  # note`);
      cur = c; return;
    }
    m.errors.push(`line ${ln}: couldn't parse "${line}" — expected  class Name @ path:line # note  |  (indented) member  |  A <|-- B  |  A *-- B : label  |  | A | B |`);
  });
  m.order.forEach((n) => { if (!m.classes[n].declared) m.errors.push(`class "${n}" is used in a relation or grid but never declared — add  class ${n}`); });
  if (m.grid.length) {
    const seen = {}; m.grid.forEach((row) => row.forEach((id) => { if (!id) return; if (seen[id]) m.errors.push(`grid: "${id}" appears twice`); seen[id] = 1; }));
    m.order.forEach((id) => { if (!seen[id]) m.errors.push(`grid: class "${id}" has no cell — add it to a | row |`); });
  }
  return m;
};

const STEREO = { abstract: '«abstract»', interface: '«interface»', dataclass: '«dataclass»', enum: '«enum»', protocol: '«protocol»', mixin: '«mixin»' };
const CH_MONO = 7.25, CH_NAME = 8.1, ROW = 17, HEAD = 30, PADX = 12;
/** Pure layout: boxes on a grid, straight edges clipped to the box borders. */
NW.layoutClass = function layoutClass(m) {
  const names = m.order; const grid = m.grid.length ? m.grid : (() => { const g = []; for (let i = 0; i < names.length; i += 3) g.push(names.slice(i, i + 3)); return g; })();
  const box = {};
  names.forEach((n) => {
    const c = m.classes[n]; const st = STEREO[c.kind] || '';
    const memW = Math.max(0, ...[...c.fields, ...c.methods].map((x) => x.text.length * CH_MONO));
    const w = Math.ceil(Math.max(120, c.name.length * CH_NAME + 2 * PADX + 6 + ((c.note || c.file) ? 16 : 0), st.length * 6.6 + 2 * PADX, memW + 2 * PADX));
    const head = HEAD + (st ? 13 : 0);
    const hf = c.fields.length ? c.fields.length * ROW + 10 : 0; const hm = c.methods.length ? c.methods.length * ROW + 10 : 0;
    box[n] = { n, c, st, w, h: head + hf + hm + ((hf || hm) ? 0 : 0), head, hf, hm };
  });
  // a gap wide enough for the longest relation label drawn between two side-by-side classes
  const longLbl = Math.max(0, ...m.rels.map((r) => (r.label || '').length));
  const COLGAP = Math.round(Math.min(200, Math.max(64, longLbl * 6.9 + 34))), ROWGAP = 58, PAD = 14;
  const cols = Math.max(...grid.map((r) => r.length));
  const colW = Array.from({ length: cols }, (_, ci) => Math.max(0, ...grid.map((r) => (r[ci] && box[r[ci]] ? box[r[ci]].w : 0))));
  const rowH = grid.map((r) => Math.max(0, ...r.map((id) => (id && box[id] ? box[id].h : 0))));
  let y = PAD; grid.forEach((r, ri) => { let x = PAD; r.forEach((id, ci) => { if (id && box[id]) { const b = box[id]; b.x = x + (colW[ci] - b.w) / 2; b.y = y + (rowH[ri] - b.h) / 2; b.r = ri; b.col = ci; b.cx = b.x + b.w / 2; b.cy = b.y + b.h / 2; } x += colW[ci] + COLGAP; }); y += rowH[ri] + ROWGAP; });
  const W = Math.ceil(PAD * 2 + colW.reduce((a, b) => a + b, 0) + COLGAP * (cols - 1)); const H = Math.ceil(y - ROWGAP + PAD);
  const clip = (b, tx, ty) => { const dx = tx - b.cx, dy = ty - b.cy; if (!dx && !dy) return [b.cx, b.cy]; const sx = dx ? (b.w / 2) / Math.abs(dx) : Infinity, sy = dy ? (b.h / 2) / Math.abs(dy) : Infinity; const s = Math.min(sx, sy); return [b.cx + dx * s, b.cy + dy * s]; };
  const edges = []; const warnings = [];
  m.rels.forEach((r) => {
    const A = box[r.src], B = box[r.dst]; if (!A || !B || A.x == null || B.x == null) return;
    let p1, p2;
    const ovX = Math.min(A.x + A.w, B.x + B.w) - Math.max(A.x, B.x); const ovY = Math.min(A.y + A.h, B.y + B.h) - Math.max(A.y, B.y);
    if (ovX > 24 && Math.abs(A.cy - B.cy) > 1) { const x = (Math.max(A.x, B.x) + Math.min(A.x + A.w, B.x + B.w)) / 2; const down = B.cy > A.cy; p1 = [x, down ? A.y + A.h : A.y]; p2 = [x, down ? B.y : B.y + B.h]; }
    else if (ovY > 16) { const yy = (Math.max(A.y, B.y) + Math.min(A.y + A.h, B.y + B.h)) / 2; const right = B.cx > A.cx; p1 = [right ? A.x + A.w : A.x, yy]; p2 = [right ? B.x : B.x + B.w, yy]; }
    else { p1 = clip(A, B.cx, B.cy); p2 = clip(B, A.cx, A.cy); }
    // does the segment pass through a third box?
    Object.values(box).forEach((o) => { if (o === A || o === B || o.x == null) return; for (let t = 0.05; t < 0.96; t += 0.05) { const px = p1[0] + (p2[0] - p1[0]) * t, py = p1[1] + (p2[1] - p1[1]) * t; if (px > o.x + 2 && px < o.x + o.w - 2 && py > o.y + 2 && py < o.y + o.h - 2) { warnings.push(`relation ${r.src} → ${r.dst} crosses class ${o.n} — move one of them in the grid`); break; } } });
    edges.push({ r, p1, p2, lx: (p1[0] + p2[0]) / 2, ly: (p1[1] + p2[1]) / 2, vertical: Math.abs(p1[0] - p2[0]) < 2 });
  });
  return { box, edges, W, H, warnings };
};

/* ───────────────────────── doc-anim: step parser ───────────────────────── */
/** Steps DSL → { steps:[{say, lit:[], go:[{from,to,label}], msg:[n], ln}], errors } */
NW.parseAnim = function parseAnim(text) {
  const m = { steps: [], errors: [] }; let cur = null;
  String(text).split('\n').forEach((raw, i) => {
    const ln = i + 1; const line = raw.trim(); if (!line || line.startsWith('//')) return; let mm;
    if ((mm = line.match(/^step\b\s*:?\s*(.*)$/i))) { cur = { say: mm[1].trim(), lit: [], go: [], msg: [], ln }; m.steps.push(cur); if (!cur.say) m.errors.push(`line ${ln}: step has no narration — write  step <one sentence>`); return; }
    if (!cur) { m.errors.push(`line ${ln}: "${line}" comes before the first  step`); return; }
    if ((mm = line.match(/^lit\s+(.+)$/i))) { cur.lit.push(...mm[1].split(/[\s,]+/).filter(Boolean)); return; }
    if ((mm = line.match(/^go\s+([\w.-]+)\s*->\s*([\w.-]+)(?:\s*:\s*(.*))?$/i))) { cur.go.push({ from: mm[1], to: mm[2], label: (mm[3] || '').trim() }); return; }
    if ((mm = line.match(/^msg\s+([\d\s,]+)$/i))) { cur.msg.push(...mm[1].split(/[\s,]+/).filter(Boolean).map(Number)); return; }
    m.errors.push(`line ${ln}: couldn't parse "${line}" — expected  step <narration>  |  lit a b  |  go a -> b : token  |  msg 3`);
  });
  return m;
};
/** Check the steps against the figure they drive. kind: flow|seq|class; fig: that block's parsed model. */
NW.checkAnim = function checkAnim(anim, kind, fig) {
  const errs = [];
  const ids = kind === 'flow' ? new Set(Object.keys(fig.nodes)) : kind === 'seq' ? new Set(fig.actors.map((a) => a.id)) : new Set(Object.keys(fig.classes));
  const nMsg = kind === 'seq' ? fig.steps.filter((s) => s.kind === 'msg').length : 0;
  anim.steps.forEach((s, k) => {
    s.lit.forEach((id) => { if (!ids.has(id)) errs.push(`step ${k + 1}: lit "${id}" — the ${kind} has no such ${kind === 'seq' ? 'participant' : kind === 'class' ? 'class' : 'node'} (has: ${[...ids].join(' ')})`); });
    s.go.forEach((g) => {
      if (kind === 'flow' && !fig.edges.some((e) => (e.from === g.from && e.to === g.to) || (e.both && e.from === g.to && e.to === g.from))) errs.push(`step ${k + 1}: go ${g.from} -> ${g.to} — no such arrow in the flow`);
      if (kind === 'seq' && !fig.steps.some((e) => e.kind === 'msg' && e.from === g.from && e.to === g.to)) errs.push(`step ${k + 1}: go ${g.from} -> ${g.to} — no such message in the sequence`);
      if (kind === 'class' && !fig.rels.some((e) => (e.src === g.from && e.dst === g.to) || (e.src === g.to && e.dst === g.from))) errs.push(`step ${k + 1}: go ${g.from} -> ${g.to} — no such relation in the class diagram`);
    });
    s.msg.forEach((n) => { if (kind !== 'seq') errs.push(`step ${k + 1}: msg only works on a doc-seq`); else if (n < 1 || n > nMsg) errs.push(`step ${k + 1}: msg ${n} — the sequence has ${nMsg} messages`); });
  });
  return errs;
};

/* ───────────────────────── doc-trace: parser, lint, excerpts ─────────────────────────
   One plain-text trace of one run drives the stepper, the timeline map and the print outline.
     title: …   example: …   state: <label of the shared-state pane>
     == Lane · when                                   a place and a time (column 0)
     > call(arg=value) @ file[:a-b] tag= title= see= by= via= vialabel= anchor=
       : what the call does
       365-367 prose | k=v; $shared=v                 a line step (values land in this call)
       - prose | k=v                                  a step with no line
       < return value | caller_var=v                  the return (values land in the caller)
   Optional detail, at the call's body indent (a call with any of these is "enriched"):
       in: name: type = example -- note               one parameter (also seeds the call's locals)
       out: return: type = example -- note            the result; out: self.x / $shared for side effects
       init: Class(args) @ file:line -- note          how self was built (the constructor call site)
       self: attr: type = value @ file:line -- note   an attribute of self this method reads, and where it is set
       365 prose | in: a=1; b=2 | out: k=v            a line step with separate reads and writes
   Indentation (2 spaces) is call depth. */
const trEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const trRanges = (s) => (s ? String(s).split(',').map((p) => { const [a, b] = p.split('-').map(Number); return [a, b || a]; }) : []);
function trSplitArgs(s) {
  const out = []; let depth = 0, cur = '', q = null;
  for (const ch of s) {
    if (q) { cur += ch; if (ch === q) q = null; continue; }
    if (ch === '"' || ch === "'") { q = ch; cur += ch; continue; }
    if ('([{'.includes(ch)) depth++;
    if (')]}'.includes(ch)) depth--;
    if (ch === ',' && depth === 0) { out.push(cur.trim()); cur = ''; continue; }
    cur += ch;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}
function trVars(s) {
  if (!s) return [];
  return s.split(';').map((p) => p.trim()).filter(Boolean).map((p) => {
    const i = p.indexOf('='); let k = i < 0 ? p : p.slice(0, i).trim(); const v = i < 0 ? '' : p.slice(i + 1).trim();
    const global = k.startsWith('$'); if (global) k = k.slice(1).trim();
    return { k, v, global };
  });
}
function trAttrs(s) { const a = {}; const re = /(\w+)=("([^"]*)"|\S+)/g; let m; while ((m = re.exec(s))) a[m[1]] = m[3] !== undefined ? m[3] : m[2]; return a; }
function trCall(body) {
  let sig, rest;
  const p = body.indexOf('('); const firstAttr = body.search(/\s(@|\w+=)/);
  if (p >= 0 && (firstAttr < 0 || p < firstAttr)) {
    let d = 0, j = p;
    for (; j < body.length; j++) { if (body[j] === '(') d++; else if (body[j] === ')' && --d === 0) break; }
    sig = body.slice(0, j + 1); rest = body.slice(j + 1);
  } else if (firstAttr >= 0) { sig = body.slice(0, firstAttr); rest = body.slice(firstAttr); } else { sig = body; rest = ''; }
  sig = sig.trim();
  let file = null, range = null; const at = rest.match(/@\s*(\S+)/);
  if (at) { const [f, r] = at[1].split(':'); file = f; range = r ? trRanges(r)[0] : null; rest = rest.replace(at[0], ''); }
  const attrs = trAttrs(rest); const leftover = rest.replace(/(\w+)=("([^"]*)"|\S+)/g, '').trim();
  const paren = sig.indexOf('('); const name = paren >= 0 ? sig.slice(0, paren) : sig;
  const args = paren >= 0 ? trSplitArgs(sig.slice(paren + 1, -1)).map((a) => { const i = a.search(/=(?!=)/); return i > 0 && /^\w+$/.test(a.slice(0, i).trim()) ? { k: a.slice(0, i).trim(), v: a.slice(i + 1).trim() } : { k: a, v: '' }; }) : [];
  return { sig, name: name.trim(), short: name.trim().split('.').pop(), args, file, range, attrs, leftover, call: paren >= 0 };
}
/* "name: type = value @ file:line -- note" → { k, type, v, at, note }; init: keeps the whole expression as k */
function trField(s, kind) {
  let note = '', at = ''; s = String(s);
  const ni = s.indexOf(' -- '); if (ni >= 0) { note = s.slice(ni + 4).trim(); s = s.slice(0, ni); }
  const am = s.match(/\s@\s*([\w./-]+:\d+(?:-\d+)?)\s*$/); if (am) { at = am[1]; s = s.slice(0, am.index); }
  s = s.trim(); if (kind === 'init') return { k: s, type: '', v: '', at, note };
  let k = s, type = '', v = '';
  const ei = s.indexOf(' = '); if (ei >= 0) { k = s.slice(0, ei); v = s.slice(ei + 3).trim(); }
  const ci = k.indexOf(': '); if (ci >= 0) { type = k.slice(ci + 2).trim(); k = k.slice(0, ci); }
  return { k: k.trim(), type, v, at, note };
}
const trSplitBar = (s) => { const i = s.indexOf(' | '); return i < 0 ? [s.trim(), ''] : [s.slice(0, i).trim(), s.slice(i + 3).trim()]; };

/** Trace text → { title, example, state, frames, events, lanes, whens, anchors, errors, warnings } */
NW.parseTrace = function parseTrace(text) {
  const T = { title: '', example: '', state: '', frames: [], events: [], lanes: [], whens: [], anchors: {}, errors: [], warnings: [] };
  const stack = []; let lane = '', when = '', whenIdx = -1;
  const err = (ln, m) => T.errors.push(`trace line ${ln}: ${m}`), warn = (ln, m) => T.warnings.push(`trace line ${ln}: ${m}`);
  const close = (f, val, vars, ln, explicit) => {
    f.closed = true; f.ret = val; f.retVars = vars; f.explicitRet = explicit;
    const e = { i: T.events.length, type: 'ret', frame: f.id, lane: f.lane, when: f.when, whenIdx: f.whenIdx, value: val, ln, vars: vars.map((v) => ({ ...v, toParent: !v.global })) };
    T.events.push(e); f.retEvent = e.i; f.steps.push(e.i);
    if (!explicit && f.depth > 0) warn(f.ln, `${f.short}() never returns: add  < value  under it (indented like its lines)`);
  };
  String(text).split('\n').forEach((raw, i) => {
    const ln = i + 1; if (!raw.trim() || /^\s*#/.test(raw)) return;
    const indent = raw.match(/^ */)[0].length; const line = raw.trim(); let m;
    if (indent === 0 && (m = line.match(/^(title|example|state):\s*(.*)$/))) { T[m[1]] = m[2]; return; }
    if (line.startsWith('== ')) {
      if (indent) err(ln, '"== lane · when" must start in column 0');
      while (stack.length) { const s = stack.pop(); if (!s.frame.closed) close(s.frame, null, [], ln, false); }
      let label = line.slice(3).trim(), caption = ''; const ci = label.indexOf(' -- '); if (ci >= 0) { caption = label.slice(ci + 4).trim(); label = label.slice(0, ci).trim(); }
      [lane, when = ''] = label.split(/\s+·\s+/);
      if (!T.lanes.includes(lane)) T.lanes.push(lane);
      T.whens.push({ label, lane, when, caption, start: T.events.length }); whenIdx = T.whens.length - 1; return;
    }
    const isRet = line.startsWith('< ') || line === '<';
    while (stack.length && stack[stack.length - 1].indent >= indent) {
      const s = stack.pop();
      if (!s.frame.closed) { if (isRet && s.indent === indent) err(ln, `"<" sits at the indent of its own "> ${s.frame.short}" line: indent it under the call`); close(s.frame, null, [], ln, false); }
    }
    const top = stack.length ? stack[stack.length - 1].frame : null;
    if (top) {   // a call may sit under the line step that makes it (deeper); every other line sits at the body's indent
      if (line.startsWith('> ')) { if (top.bodyIndent != null && indent < top.bodyIndent) err(ln, `call at indent ${indent} is shallower than the lines of ${top.short}() (indent ${top.bodyIndent})`); }
      else if (top.bodyIndent == null) top.bodyIndent = indent;
      else if (indent !== top.bodyIndent) err(ln, `indent ${indent} does not match the other lines of ${top.short}() (indent ${top.bodyIndent})`);
    }
    if (line.startsWith('> ')) {
      if (whenIdx < 0) err(ln, 'a call before the first "== lane · when" line');
      const c = trCall(line.slice(2));
      if (c.leftover) err(ln, `could not read "${c.leftover}" after the call — expected  @ file:a-b  and  key=value  attributes`);
      const f = { id: T.frames.length, sig: c.sig, name: c.name, short: c.short, args: c.args, file: c.file, range: c.range, isCall: c.call, ...c.attrs, lane, when, whenIdx, parent: top ? top.id : null, depth: stack.length, children: [], steps: [], summary: '', ret: null, retVars: [], closed: false, indent, bodyIndent: null, ln };
      if (top) { f.callerEvent = top.lastStep; top.children.push(f.id); }
      T.frames.push(f);
      const e = { i: T.events.length, type: 'call', frame: f.id, lane, when, whenIdx, ln, vars: f.args.filter((a) => a.v).map((a) => ({ k: a.k, v: a.v, global: false })) };
      T.events.push(e); f.callEvent = e.i; f.steps.push(e.i);
      for (const id of String(f.anchor || '').split(',').map((x) => x.trim()).filter(Boolean)) { if (T.anchors[id] != null) err(ln, `anchor "${id}" is used twice`); else T.anchors[id] = f.id; }
      stack.push({ frame: f, indent }); return;
    }
    if (!top) { err(ln, `"${line.slice(0, 40)}" is outside any call — start a call with  > name()`); return; }
    if (line.startsWith(': ')) { top.summary = top.summary ? top.summary + ' ' + line.slice(2) : line.slice(2); return; }
    if ((m = line.match(/^brief:\s+(.*)$/))) { top.brief = m[1].trim(); return; }
    if ((m = line.match(/^(in|out|self|init):\s+(.*)$/))) {
      const fd = trField(m[2], m[1]); fd.ln = ln; if (!fd.k) { err(ln, `"${m[1]}:" needs a name — ${m[1]}: name: type = example -- note`); return; }
      const F = (top.fields ||= { in: [], out: [], self: [], init: [] }); F[m[1]].push(fd);
      if (m[1] === 'in' && fd.v && /^\w+$/.test(fd.k) && !top.args.some((a) => a.k === fd.k)) T.events[top.callEvent].vars.push({ k: fd.k, v: fd.v, global: false, fromIn: true });
      return;
    }
    if (isRet) { const [val, vars] = trSplitBar(line.slice(1).trim()); close(top, val, trVars(vars), ln, true); stack.pop(); return; }
    if ((m = line.match(/^(\d[\d,\-]*)\s+(.*)$/)) || (m = line.match(/^(-)\s+(.*)$/))) {
      const [prose, bar] = trSplitBar(m[2]); let vars = bar, ins = [], io = false;
      if (/^(in|out):\s/.test(bar) || /\s\|\s(in|out):\s/.test(bar)) {   // "in: a=1 | out: k=v": reads shown apart, writes set values as before
        io = true; vars = '';
        for (const seg of bar.split(/\s\|\s(?=(?:in|out):\s)/)) { const mm = seg.match(/^(in|out):\s*(.*)$/); if (!mm || mm[1] === 'out') vars = (vars ? vars + '; ' : '') + (mm ? mm[2] : seg); else ins = ins.concat(trVars(mm[2])); }
      }
      const e = { i: T.events.length, type: 'line', frame: top.id, lane, when, whenIdx, ln, lines: m[1] === '-' ? [] : trRanges(m[1]), text: prose, vars: trVars(vars), ...(io ? { ins, io } : {}) };
      T.events.push(e); top.steps.push(e.i); top.lastStep = e.i; return;
    }
    err(ln, `could not read "${line.slice(0, 50)}" — expected  > call  |  : summary  |  brief: few words  |  in:/out:/self:/init: field  |  12-14 prose | k=v  |  - prose  |  < value`);
  });
  while (stack.length) { const s = stack.pop(); if (!s.frame.closed) close(s.frame, null, [], 0, false); }
  for (const f of T.frames) if (f.via) {
    const src = [...T.frames].reverse().find((g) => g.id < f.id && (g.name === f.via || g.short === f.via));
    if (src) f.viaFrame = src.id; else T.errors.push(`trace line ${f.ln}: via=${f.via} names no earlier call`);
  }
  if (!T.frames.length) T.errors.push('the trace has no calls');
  return T;
};

/** The lines a frame's code pane shows. getLine(file, n) → text | undefined. A range of ≤ 70 lines shows whole;
    a longer one, or none, shows the signature and every stepped line ± 2, with folds between. */
NW.traceExcerpt = function traceExcerpt(T, f, getLine) {
  if (!f.file) return [];
  const want = new Set(); const [a, b] = f.range || [1, Infinity];
  const add = (n) => { if (n >= a && n <= b && getLine(f.file, n) !== undefined) want.add(n); };
  if (f.range && b - a + 1 <= 70) { for (let n = a; n <= b; n++) add(n); }
  else {
    if (f.range) { let n = a; add(n); while (n < a + 12 && getLine(f.file, n) !== undefined && !/:\s*(#.*)?$/.test(getLine(f.file, n))) add(++n); }
    for (const si of f.steps) { const e = T.events[si]; for (const [x, y] of e.lines || []) for (let n = x - 2; n <= y + 2; n++) add(n); }
  }
  return [...want].sort((x, y) => x - y);
};

const trWords = (t) => String(t || '').replace(/`[^`]*`/g, 'x').trim().split(/\s+/).filter(Boolean).length;
/** Lint a parsed trace. opts: { ids:Set (page ids), lines(file) → string[] | null, href(url) → error text | null } */
NW.lintTrace = function lintTrace(T, opts = {}) {
  const errors = [...T.errors], warnings = [...T.warnings];
  const at = (x) => `trace line ${x.ln}`;
  const checkLink = (href, where) => {
    if (!href || /^(https?:|mailto:)/.test(href)) return;
    if (href.startsWith('#')) { if (opts.ids && !opts.ids.has(href.slice(1)) && T.anchors[href.slice(1)] == null) errors.push(`${where}: link ${href} points at no id on this page`); return; }
    const msg = opts.href && opts.href(href); if (msg) errors.push(`${where}: link ${href} — ${msg}`);
  };
  const linksIn = (s) => [...String(s || '').matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]);
  const rich = T.frames.some((g) => g.fields);
  for (const f of T.frames) {
    if (f.fields) {   // init:/self: "@ file:line" must name the class / attribute on that line; in:/out: only need the line to exist
      for (const kind of ['init', 'self', 'in', 'out']) for (const fd of f.fields[kind]) {
        if (!fd.at || !opts.lines) continue;
        const ci = fd.at.lastIndexOf(':'); const path = fd.at.slice(0, ci); const n = +fd.at.slice(ci + 1).split('-')[0]; const FL = opts.lines(path);
        if (!FL) { errors.push(`trace line ${fd.ln}: ${kind}: @ ${path} — file not found under --root`); continue; }
        if (n < 1 || n > FL.length) { errors.push(`trace line ${fd.ln}: ${kind}: line ${n} is past the end of ${path} (${FL.length} lines)`); continue; }
        const word = kind === 'init' ? ((fd.k.match(/^([\w.]+)\s*\(/) || [])[1] || '').split('.').pop() : kind === 'self' ? fd.k.replace(/^self\./, '').split(/[.[]/)[0] : '';
        if (word && !new RegExp(kind === 'init' ? `\\b${word}\\s*\\(` : `\\b${word}\\b`).test(FL[n - 1])) errors.push(`trace line ${fd.ln}: ${kind}: ${path}:${n} is "${FL[n - 1].trim().slice(0, 60)}", which does not ${kind === 'init' ? 'call ' + word + '(' : 'mention ' + word}`);
      }
      for (const fd of f.fields.in.concat(f.fields.out)) linksIn(fd.note).forEach((h) => checkLink(h, `trace line ${fd.ln}`));
    }
    if (rich && !(f.fields && (f.fields.in.length || f.fields.out.length))) warnings.push(`${at(f)}: ${f.short}() has no in:/out: lines, but other calls in this trace do`);
    if (f.see) { const ls = linksIn(f.see); (ls.length ? ls : [f.see]).forEach((h) => checkLink(h, at(f))); }
    linksIn(f.summary).concat(linksIn(f.by)).forEach((h) => checkLink(h, at(f)));
    const lim = f.fields ? 90 : 45;
    if (trWords(f.summary) > lim) warnings.push(`${at(f)}: ${f.short}() summary is ${trWords(f.summary)} words — ${f.fields ? 'two to four sentences, ≤ ~80 words' : 'one or two sentences, ≤ ~40 words'}`);
    if (!f.summary) warnings.push(`${at(f)}: ${f.short}() has no ": what it does" line`);
    if (f.brief && trWords(f.brief) > 14) warnings.push(`${at(f)}: ${f.short}() brief: is ${trWords(f.brief)} words — the map shows two short lines, keep it ≤ ~12`);
    const L = f.file && opts.lines ? opts.lines(f.file) : null;
    if (f.file && opts.lines && !L) { errors.push(`${at(f)}: @ ${f.file} — file not found under --root`); continue; }
    if (!L) continue;
    const chk = (n, what) => { if (n < 1 || n > L.length) { errors.push(`${what}: line ${n} is past the end of ${f.file} (${L.length} lines)`); return false; } return true; };
    if (f.range) {
      const [a, b] = f.range;
      if (chk(a, at(f)) && chk(b, at(f)) && f.isCall && /^\w+$/.test(f.short)) {
        const py = /\.pyi?$/.test(f.file);
        const re = py ? new RegExp(`\\b(def|class)\\s+${f.short}\\b`) : new RegExp(`\\b${f.short}\\s*\\(`);
        // C/C++/CUDA: the name and its "(" may follow a template<…> line, so look at the first 3 lines
        const head = py ? [L[a - 1]] : L.slice(a - 1, Math.min(a + 2, b));
        if (!head.some((l) => re.test(l))) { const real = L.findIndex((l) => re.test(l)); errors.push(`${at(f)}: ${f.file}:${a} is "${L[a - 1].trim().slice(0, 50)}", not \`def ${f.short}\`${real >= 0 ? ` — it is at line ${real + 1}` : ''}`); }
      }
    }
    for (const si of f.steps) {
      const e = T.events[si]; if (e.type !== 'line') continue;
      for (const [x, y] of e.lines) { if (!chk(x, at(e)) || !chk(y, at(e))) continue; if (f.range && (x < f.range[0] || y > f.range[1])) errors.push(`${at(e)}: lines ${x}-${y} are outside ${f.short}() (${f.range[0]}-${f.range[1]})`); }
    }
  }
  for (const e of T.events) {
    if (e.type !== 'line') continue;
    linksIn(e.text).forEach((h) => checkLink(h, at(e)));
    if (trWords(e.text) > 32) warnings.push(`${at(e)}: step narration is ${trWords(e.text)} words — one sentence, ≤ ~25 words`);
    if (e.type === 'line' && !e.lines.length && !e.text) errors.push(`${at(e)}: empty step`);
  }
  return { errors, warnings };
};

if (!HAS_DOM) { if (typeof module !== 'undefined') module.exports = NW; return; }

/* ═════════════════════════ DOM ═════════════════════════ */
const D = NW.dom; if (!D) { console.error('[htmldesign] load htmlplan.js (html-design copy) before htmldesign.js'); return; }
const { define, h, svg, $$, words, capHtml, errBox, fitFigure, openComment, commentable, secLabel, closePop, S, upgradeWithin } = D;
const codeHref = D.codeHref || (() => null), codeLink = D.codeLink || (() => null), codeHost = D.codeHost || (() => 'source');
const own = (el, sel) => [...el.children].filter((c) => c.matches(sel));
const ownSrc = (el) => { const s = own(el, 'script[type="text/plain"]')[0]; return s ? NW.util.dedent(s.textContent) : ''; };

/* ── doc-class ─────────────────────────────────────── */
function classMarkers() {
  const mk = (id, d, cls) => svg('marker', { id, viewBox: '0 0 14 14', refX: 13, refY: 7, markerWidth: 12, markerHeight: 12, orient: 'auto-start-reverse', markerUnits: 'userSpaceOnUse' }, svg('path', { d, class: cls }));
  return svg('defs', null,
    mk('hd-tri', 'M1,1 L13,7 L1,13 z', 'hollow'),
    mk('hd-dia', 'M1,7 L7,2 L13,7 L7,12 z', 'solid'),
    mk('hd-odia', 'M1,7 L7,2 L13,7 L7,12 z', 'hollow'),
    mk('hd-arr', 'M2,2 L13,7 L2,12', 'open'));
}
const MARK_OF = { inherit: 'hd-tri', realize: 'hd-tri', compose: 'hd-dia', aggregate: 'hd-odia', assoc: 'hd-arr', depend: 'hd-arr', link: null };
const LEGEND = { inherit: 'is a (inherits)', realize: 'implements', compose: 'owns (lifetime)', aggregate: 'holds a reference', assoc: 'calls / uses', depend: 'depends on' };
define('doc-class', (el) => {
  const m = NW.parseClass(ownSrc(el)); errBox(el, m.errors, 'doc-class');
  const L = NW.layoutClass(m);
  const root = svg('svg', { class: 'nw cls', xmlns: 'http://www.w3.org/2000/svg', viewBox: `0 0 ${L.W} ${L.H}`, width: L.W, height: L.H, role: 'img' });
  root.append(classMarkers());
  const excerpts = {}; own(el, 'script[data-excerpt]').forEach((sc) => { excerpts[sc.dataset.excerpt] = { text: sc.textContent.replace(/^\n/, '').replace(/\n$/, ''), start: +sc.dataset.start || 1, sha: sc.dataset.sha || '' }; sc.remove(); });
  L.edges.forEach(({ r, p1, p2, lx, ly, vertical }) => {
    const dash = r.kind === 'realize' || r.kind === 'depend';
    const g = svg('g', { class: `cedge k-${r.kind}${dash ? ' dash' : ''}`, 'data-from': r.src, 'data-to': r.dst },
      svg('path', { d: `M${p1[0].toFixed(1)},${p1[1].toFixed(1)} L${p2[0].toFixed(1)},${p2[1].toFixed(1)}`, 'marker-end': MARK_OF[r.kind] ? `url(#${MARK_OF[r.kind]})` : null }));
    if (r.label) { const tw = r.label.length * 6.9 + 10; const x = vertical ? lx + 6 + tw / 2 : lx; g.append(svg('rect', { class: 'lbl', x: x - tw / 2, y: ly - 9, width: tw, height: 18, rx: 4 }), svg('text', { x, y: ly + 0.5 }, r.label)); }
    root.append(g);
  });
  Object.values(L.box).forEach((b) => {
    if (b.x == null) return; const c = b.c;
    const g = svg('g', { class: ['cnode', c.tone && 't-' + c.tone, c.kind !== 'class' && 'k-' + c.kind].filter(Boolean).join(' '), 'data-class': c.name, tabindex: 0 });
    g.append(svg('rect', { class: 'box', x: b.x, y: b.y, width: b.w, height: b.h, rx: 6 }));
    g.append(svg('rect', { class: 'head', x: b.x, y: b.y, width: b.w, height: b.head, rx: 6 }), svg('rect', { class: 'head', x: b.x, y: b.y + b.head - 8, width: b.w, height: 8 }));
    let ty = b.y + 19; if (b.st) { g.append(svg('text', { class: 'st', x: b.cx, y: b.y + 14 }, b.st)); ty += 12; }
    g.append(svg('text', { class: 'nm', x: b.cx, y: ty }, c.name));
    let y = b.y + b.head;
    const sect = (list) => { if (!list.length) return; g.append(svg('line', { x1: b.x, x2: b.x + b.w, y1: y, y2: y })); y += 5; list.forEach((mb) => { g.append(svg('text', { class: 'mb' + (mb.key ? ' key' : ''), x: b.x + PADX, y: y + 12 }, mb.text)); y += ROW; }); y += 5; };
    sect(c.fields); sect(c.methods);
    if (c.note || c.file) g.append(svg('text', { class: 'more', x: b.x + b.w - 9, y: b.y + 11 }, '…'));
    root.append(g);
    const key = `class:${el.id || $$('doc-class').indexOf(el)}:${c.name}`; if (S.comments[key]) g.classList.add('has-comment');
    const open = () => {
      const exc = c.file ? excerpts[`${c.file}:${c.line}`] : null;
      const extra = h('div', { style: 'margin:0 0 8px;font-size:14px' },
        h('div', { style: 'font-weight:650;margin-bottom:4px' }, c.name, b.st ? h('small', { style: 'margin-left:6px;color:var(--ink-3)' }, b.st) : null),
        c.note ? h('div', { style: 'color:var(--ink-2)' }, c.note) : null,
        c.file ? h('div', { style: 'font:12px var(--mono);color:var(--ink-3);margin-top:4px' }, `${c.file}:${c.line}`, codeLink(c.file, c.line, c.line) ? ' ' : null, codeLink(c.file, c.line, c.line)) : null,
        exc ? (() => { const dc = h('doc-code', { file: c.file, start: String(exc.start), hl: String(c.line), lang: 'py' }); dc.append(h('script', { type: 'text/plain' }, exc.text)); return h('div', { style: 'margin-top:8px' }, dc); })() : null);
      openComment({ key, label: `${secLabel(el)} › class diagram › ${c.name}`, anchor: g, extra, onState: (on) => g.classList.toggle('has-comment', on) });
      requestAnimationFrame(() => { const pop = document.querySelector('.nw-pop'); if (pop) upgradeWithin(pop); });
    };
    g.addEventListener('click', open); g.addEventListener('keydown', (e) => { if (e.key === 'Enter') open(); });
  });
  own(el, 'script').forEach((s) => s.remove()); [...el.childNodes].forEach((n) => { if (n.nodeType === 3) n.remove(); });
  const frame = h('div', { class: 'fig-frame' }); frame.append(root);
  const used = [...new Set(m.rels.map((r) => r.kind))].filter((k) => LEGEND[k]);
  const legend = used.length ? h('span', { class: 'legend' }, used.map((k) => h('span', null, h('i', { class: 'cl-' + k }), LEGEND[k]))) : null;
  el.prepend(el.getAttribute('label') ? h('div', { class: 'mk-label' }, el.getAttribute('label')) : '', frame, h('div', { class: 'fig-cap' }, h('span', { html: capHtml(el.getAttribute('caption') || '') }), legend));
  if (L.W > 760) el.classList.add('wide');
  fitFigure(frame, root, L.W);
});

/* ── ELI5: the section heading says that it explains in plain words ── */
define('details.eli5', (el) => {
  let n = el, hd = null;
  while (n && !hd) { let p = n.previousElementSibling; while (p && !hd) { if (p.matches('h2, h3')) hd = p; else { const inner = p.querySelectorAll?.('h2, h3'); if (inner?.length) hd = inner[inner.length - 1]; } p = p.previousElementSibling; } n = n.parentElement; if (n === document.body) break; }
  if (hd && !hd.querySelector('.eli5-tag')) { const a = hd.querySelector('a.anchor'); const tag = h('span', { class: 'eli5-tag', title: 'This section explains the idea in plain words first' }, 'ELI5'); a ? a.before(tag) : hd.append(tag); }
});

/* ── the contents rail can be hidden; the choice is remembered ── */
define('body.design', (body) => {
  const rail = document.querySelector('.nw-toc.rail'); if (!rail) return;
  const KEY = 'html-design:toc-hidden';
  let saved = null; try { saved = localStorage.getItem(KEY); } catch {}
  const btn = h('button', { class: 'toc-toggle', type: 'button' });
  const set = (hidden, keep) => {
    body.classList.toggle('toc-hidden', hidden);
    btn.textContent = hidden ? '☰' : '‹ Hide';
    btn.title = hidden ? 'Show the contents list (press t)' : 'Hide the contents list (press t)';
    btn.setAttribute('aria-expanded', String(!hidden));
    if (keep) { try { localStorage.setItem(KEY, hidden ? '1' : '0'); } catch {} }
    window.dispatchEvent(new Event('resize'));   // figures re-fit the new column width
  };
  btn.addEventListener('click', () => set(!body.classList.contains('toc-hidden'), true));
  document.addEventListener('keydown', (e) => { if (e.key !== 't' || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.('input, textarea, select, [contenteditable]')) return; btn.click(); });
  body.append(btn); set(saved === '1' || body.dataset.toc === 'hidden' && saved !== '0', false);
});


/* ── hover notes: <span class="tip">text<template>card html</template></span> ──
   Hover or focus shows the card; a tap toggles it (touch); Esc or moving away hides it. */
(() => {
  let card = null, owner = null, hideT = 0;
  // A tap fires pointerdown, focus (which opens the card), emulated mouse events, then click.
  // Remember the tap, so its own click does not toggle the card shut and its emulated mouseleave does not hide it.
  let touchT = 0, pressT = 0, tapOpened = null;
  const tapping = (ms = 1000) => Date.now() - touchT < ms;
  document.addEventListener('pointerdown', (e) => { pressT = Date.now(); if (e.pointerType === 'touch') touchT = pressT; }, true);
  const hide = () => { clearTimeout(hideT); card?.remove(); card = null; owner?.classList.remove('tip-on'); owner = null; };
  const show = (el) => {
    if (owner === el) { clearTimeout(hideT); return; }
    hide();
    const tpl = el.querySelector(':scope > template'); const text = el.getAttribute('data-tip');
    if (!tpl && !text) return;
    owner = el; el.classList.add('tip-on');
    const body = tpl ? tpl.content.cloneNode(true) : text.split('\n').map((line) => h('div', { class: 'tip-line' }, line || ' '));
    card = h('div', { class: 'tip-card' + (tpl ? '' : ' tip-data') + (el.dataset?.tipKind ? ' tip-' + el.dataset.tipKind : ''), role: 'tooltip' }, h('div', { class: 'tip-body' }, body));
    card.addEventListener('mouseenter', () => clearTimeout(hideT));
    card.addEventListener('mouseleave', () => { hideT = setTimeout(hide, 150); });
    document.body.append(card);
    const r = el.getBoundingClientRect(); const cw = card.offsetWidth, ch = card.offsetHeight;
    const vw = document.documentElement.clientWidth, vh = window.innerHeight;
    const left = Math.min(Math.max(8, r.left), vw - cw - 8);
    const below = r.bottom + 6 + ch <= vh || r.top - 6 - ch < 0;
    card.style.left = (left + window.scrollX) + 'px';
    card.style.top = ((below ? r.bottom + 6 : r.top - 6 - ch) + window.scrollY) + 'px';
  };
  define('span.tip', (el) => {
    el.tabIndex = 0;
    el.setAttribute('role', 'button');
    el.addEventListener('mouseenter', () => { clearTimeout(hideT); hideT = setTimeout(() => show(el), 80); });
    el.addEventListener('mouseleave', () => { if (tapping()) return; clearTimeout(hideT); hideT = setTimeout(hide, 150); });
    el.addEventListener('focus', () => { show(el); tapOpened = Date.now() - pressT < 800 ? el : null; });   // a mouse press or a tap focuses, then clicks
    el.addEventListener('blur', () => { hideT = setTimeout(hide, 150); });
    el.addEventListener('click', (e) => {
      e.preventDefault(); e.stopPropagation();
      if (tapOpened === el) { tapOpened = null; if (owner !== el) show(el); return; }   // the same tap's focus already opened it
      tapOpened = null; owner === el ? hide() : show(el);
    });
  });
  // data-tip="text" on any element (SVG shapes included): plain-text card, one line per \n
  const tipOf = (t) => (t instanceof Element ? t.closest('[data-tip]') : null);
  document.addEventListener('mouseover', (e) => { const el = tipOf(e.target); if (!el) return; clearTimeout(hideT); if (owner !== el) hideT = setTimeout(() => show(el), 80); });
  // a tap's emulated mouseout must not close the card it opened
  document.addEventListener('mouseout', (e) => { if (tapping(800)) return; const el = tipOf(e.target); if (!el || el.contains(e.relatedTarget)) return; clearTimeout(hideT); hideT = setTimeout(hide, 150); });
  document.addEventListener('focusin', (e) => { const el = tipOf(e.target); if (el) show(el); });
  document.addEventListener('focusout', (e) => { if (tipOf(e.target)) hideT = setTimeout(hide, 150); });
  document.addEventListener('click', (e) => { const el = tipOf(e.target); if (!el) return; owner === el ? hide() : show(el); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
  document.addEventListener('pointerdown', (e) => { if (card && !card.contains(e.target) && !owner?.contains(e.target)) hide(); }, true);
  window.addEventListener('scroll', () => { if (card && owner && !owner.matches(':hover') && !card.matches(':hover')) hide(); }, { passive: true });
})();

/* ── doc-anim ──────────────────────────────────────── */
const reduce = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/* ── doc-code walk mode: the code with a bubble beside it that explains the selected line ──
   <doc-code walk> (bubble on the right) or walk="left"; <body data-code-walk> (or ="left") turns it on for every
   doc-code with pins; walk="off" opts one block out. The pins still render as rows; on screen they are hidden and
   the bubble shows them one line at a time; print shows the rows. */
const walkSideOf = (el) => {
  const pick = (v) => (v === 'left' ? 'left' : 'right');
  const a = el.getAttribute('walk'); if (a === 'off' || a === 'false') return null; if (a != null) return pick(a);
  const b = document.body?.getAttribute('data-code-walk'); return b == null || b === 'off' ? null : pick(b);
};
const WALKS = [];
const walkStacked = () => window.matchMedia?.('(max-width: 700px)').matches;
let walkRaf = 0;
const walkTick = () => { if (walkRaf) return; walkRaf = requestAnimationFrame(() => { walkRaf = 0; WALKS.forEach((w) => w.vis && w.arrow()); }); };
const walkRO = 'ResizeObserver' in window ? new ResizeObserver((ents) => ents.forEach((en) => en.target._walk?.place())) : null;
const walkIO = 'IntersectionObserver' in window ? new IntersectionObserver((ents) => ents.forEach((en) => { const w = en.target._walk; if (w) { w.vis = en.isIntersecting; if (w.vis) w.arrow(); } })) : null;
window.addEventListener('scroll', walkTick, { passive: true }); window.addEventListener('resize', walkTick);
D.codeHooks?.push((el) => {
  if (el.closest('doc-anim, doc-trace, doc-schema, template, .tip-card, .tr-step, .tm-pop')) return;
  const side = walkSideOf(el); if (!side) return;
  const body = el.querySelector(':scope > .c-body'); if (!body) return;
  const rows = [...body.querySelectorAll('tbody > tr')];
  const lines = [], steps = [], stepOf = new Map(); let lineTr = null;
  rows.forEach((tr) => {
    if (tr.classList.contains('pin-row')) {
      if (!lineTr) return;
      let s = stepOf.get(lineTr); if (!s) { s = { tr: lineTr, pins: [], k: steps.length }; stepOf.set(lineTr, s); steps.push(s); }
      s.pins.push(tr.querySelector('.c-pin'));
    } else if (tr.dataset.nwT) { lineTr = tr; lines.push(tr); }
  });
  if (!steps.length) return;
  const N = steps.length; const file = el.getAttribute('file') || el.getAttribute('title') || 'code';
  const idx = new Map(lines.map((tr, i) => [tr, i]));
  lines.forEach((tr) => {
    const td = tr.querySelector('td.src'); if (td) { const ind = Math.min(40, (td.textContent.match(/^[ \t]*/)[0].replace(/\t/g, '    ')).length); td.style.setProperty('--wk-ind', ind + 2 + 'ch'); td.append(h('span', { class: 'wk-t' }, ...td.childNodes)); }
    const ln = tr.querySelector('td.ln'); if (ln) ln.title = 'Show the note for this line';
    if (stepOf.has(tr)) tr.classList.add('wk-pin');
  });
  el.classList.add('c-walked'); el.dataset.walkSide = side;
  const notes = steps.map((s) => h('div', { class: 'c-wnote', hidden: '' }, s.pins.map((p) => p.cloneNode(true))));
  const lnLab = h('b', { class: 'c-wln' }); const msg = h('p', { class: 'c-wmsg', hidden: '' });
  const cbtn = h('button', { type: 'button', class: 'c-wcb', title: 'Comment on this line', 'aria-label': 'Comment on this line' }, '+');
  const prev = h('button', { type: 'button', class: 'c-wbtn', title: 'Previous note (← or k)' }, '‹ prev');
  const next = h('button', { type: 'button', class: 'c-wbtn', title: 'Next note (→ or j)' }, 'next ›');
  const pos = h('span', { class: 'c-wpos' });
  const endBox = h('span', { class: 'c-wend', hidden: '' }, 'end of block');
  const live = h('div', { class: 'c-wlive', 'aria-live': 'polite' }, h('div', { class: 'c-wtop' }, lnLab), msg, ...notes);
  const bub = h('div', { class: 'c-wbub' }, cbtn, live, h('div', { class: 'c-wnav' }, prev, pos, next, endBox),
    WALKS.length ? null : h('div', { class: 'c-whint' }, 'Click a line for its note, or click elsewhere in the block for the next one · ← →'));   // the first walk of the page only
  const spacer = h('div', { class: 'c-wsp' }); const col = h('div', { class: 'c-wcol' }, spacer, bub);
  const wrap = h('div', { class: 'c-walk', tabindex: 0, role: 'group', 'aria-label': `Code walk, ${N} notes: select a line, or press the arrow keys to step` });
  body.replaceWith(wrap); wrap.append(body, col);
  let sel = null, ref = null, k = 0;
  const scale = () => (wrap.offsetHeight ? wrap.getBoundingClientRect().height / wrap.offsetHeight : 1) || 1;
  const w = { el, vis: false };
  w.arrow = () => {
    if (!sel || walkStacked() || !wrap.offsetHeight) return;
    const s = scale(), r = sel.getBoundingClientRect(), b = bub.getBoundingClientRect();
    const y = (r.top + r.height / 2 - b.top) / s;
    bub.classList.toggle('c-wnoarrow', y < 12 || y > b.height / s - 12);
    bub.style.setProperty('--wk-ay', Math.round(y) + 'px');
  };
  w.place = () => {
    if (!sel || !wrap.offsetHeight) return;
    if (walkStacked()) { spacer.style.height = '0px'; return; }
    const s = scale(), r = sel.getBoundingClientRect(), c = col.getBoundingClientRect();
    const top = (r.top + r.height / 2 - c.top) / s - 20;
    spacer.style.height = Math.max(0, Math.min(top, body.offsetHeight - bub.offsetHeight)) + 'px';
    w.arrow();
  };
  const nextWalk = () => WALKS[WALKS.indexOf(w) + 1];
  const keyOf = (tr) => tr.dataset.nwT; const refOf = (tr) => keyOf(tr).split(':').pop();
  const show = (tr, user) => {
    const own = stepOf.get(tr); const i = idx.get(tr);
    let st = own; if (!st) { for (let j = N - 1; j >= 0; j--) if (idx.get(steps[j].tr) < i) { st = steps[j]; break; } }
    const before = !st; if (!st) st = steps[0];
    sel?.classList.remove('wk-sel'); sel?.removeAttribute('aria-current'); ref?.classList.remove('wk-ref');
    sel = tr; k = st.k; sel.classList.add('wk-sel'); sel.setAttribute('aria-current', 'true');
    ref = own ? null : st.tr; ref?.classList.add('wk-ref');
    lnLab.textContent = refOf(tr).replace(/^L/, 'Line ');
    msg.hidden = !!own;
    if (!own) msg.textContent = before ? `No note on this line; the first note is on line ${refOf(st.tr).slice(1)}, below:` : `No note on this line; the note above it, on line ${refOf(st.tr).slice(1)}:`;
    notes.forEach((n, j) => { n.hidden = j !== k; });
    pos.textContent = `${k + 1} / ${N}`;
    prev.disabled = own ? k === 0 : false;
    const last = own && k === N - 1; next.hidden = last; endBox.hidden = !last;
    if (last) { const nw = nextWalk(); endBox.replaceChildren(h('span', null, 'End of this block.'), nw ? h('button', { type: 'button', class: 'c-wbtn c-wnext', onclick: (e) => { e.stopPropagation(); nw.el.removeAttribute('collapsed'); nw.el.scrollIntoView({ block: 'start', behavior: reduce() ? 'auto' : 'smooth' }); nw.el.querySelector('.c-walk')?.focus({ preventScroll: true }); } }, 'next block ›') : ''); }
    cbtn.classList.toggle('on', !!S.comments[keyOf(tr)]);
    w.place();
    if (user) {
      const r = sel.getBoundingClientRect(); const topEdge = walkStacked() ? bub.getBoundingClientRect().bottom : 0;
      if (r.top < topEdge + 4 || r.bottom > window.innerHeight - 8) sel.scrollIntoView({ block: 'center', behavior: reduce() ? 'auto' : 'smooth' });
    }
  };
  const stepNext = () => { if (stepOf.has(sel)) { if (k < N - 1) show(steps[k + 1].tr, true); else { endBox.classList.remove('c-wflash'); void endBox.offsetWidth; endBox.classList.add('c-wflash'); } return; } const i = idx.get(sel); const s = steps.find((x) => idx.get(x.tr) > i); show((s || steps[N - 1]).tr, true); };
  const stepPrev = () => { if (stepOf.has(sel)) { if (k > 0) show(steps[k - 1].tr, true); } else show(steps[k].tr, true); };
  prev.onclick = (e) => { e.stopPropagation(); stepPrev(); };
  next.onclick = (e) => { e.stopPropagation(); stepNext(); };
  cbtn.onclick = (e) => {
    e.stopPropagation(); const tr = sel; const key = keyOf(tr); const t = stepOf.get(tr)?.pins[0]?.querySelector('b.t')?.textContent;
    openComment({ key, label: `${secLabel(el)} › ${file}:${refOf(tr)}${t ? ` (note “${t}”)` : ''}`, anchor: cbtn, onState: (on) => { tr.classList.toggle('has-comment', on); if (sel === tr) cbtn.classList.toggle('on', on); } });
  };
  const focusWrap = () => { if (!wrap.contains(document.activeElement)) wrap.focus({ preventScroll: true }); };
  // the gutter number selects the line here (its own click opens a comment; that moves to the bubble's + button)
  wrap.addEventListener('click', (e) => { const ln = e.target.closest?.('td.ln'); if (!ln || !body.contains(ln)) return; e.stopPropagation(); const tr = ln.closest('tr'); if (idx.has(tr)) { show(tr, true); focusWrap(); } }, true);
  wrap.addEventListener('click', (e) => {
    const t = e.target;
    if (t.closest('a[href], button, input, textarea, select, label, summary, span.tip, [data-tip], .nw-cbtn')) return;
    if (window.getSelection && String(window.getSelection()).length) return;   // selecting text is not a click
    const tr = t.closest('.wk-t')?.closest('tr');
    if (tr && idx.has(tr)) show(tr, true); else stepNext();
    focusWrap();
  });
  wrap.addEventListener('keydown', (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input, textarea, select')) return;
    if (e.key === 'ArrowRight' || e.key === 'j') { stepNext(); e.preventDefault(); }
    else if (e.key === 'ArrowLeft' || e.key === 'k') { stepPrev(); e.preventDefault(); }
  });
  wrap._walk = w; WALKS.push(w); walkRO?.observe(wrap); walkIO?.observe(wrap);
  el._walk = { show: (line) => { const tr = lines.find((x) => refOf(x) === 'L' + line); if (tr) show(tr, true); return !!tr; }, next: stepNext, prev: stepPrev, get line() { return +refOf(sel).slice(1); }, get k() { return k; }, N };
  show(steps[0].tr, false);
});
const FIG = 'doc-flow, doc-seq, doc-class';
define('doc-anim', (el) => {
  const fig = own(el, FIG)[0]; const frames = own(el, '[data-step]'); const code = own(el, 'doc-code')[0];
  const parsed = fig ? NW.parseAnim(ownSrc(el)) : { steps: frames.map((f) => ({ say: f.dataset.step, lit: [], go: [], msg: [] })), errors: [] };
  if (fig && frames.length) parsed.errors.push('use either one figure + a steps script, or [data-step] frames — not both');
  if (fig && code) parsed.errors.push('a code walk is one doc-code + [data-step] frames — no figure');
  if (parsed.steps.length < 2) parsed.errors.push('an animation needs at least 2 steps');
  errBox(el, parsed.errors, 'doc-anim');
  own(el, 'script').forEach((s) => s.remove());
  const steps = parsed.steps; const N = steps.length; if (!N) return;
  const kind = fig ? fig.tagName.toLowerCase().slice(4) : 'frames';
  // code walk: the doc-code stays put; each frame names the line(s) it explains: data-line="5" / "12-13" / "4,7"
  const lineSet = (spec) => { const set = new Set(); String(spec || '').split(',').forEach((p) => { const [a, b] = p.split('-').map(Number); if (a) for (let i = a; i <= (b || a); i++) set.add(i); }); return set; };
  const markLines = (spec) => {
    if (!code) return;
    const set = lineSet(spec);
    code.querySelectorAll('tr.an-line').forEach((r) => r.classList.remove('an-line'));
    code.querySelectorAll('td.ln[data-ln]').forEach((td) => { if (set.has(+td.dataset.ln)) td.parentElement.classList.add('an-line'); });
  };
  // bubble mode (code walk + bubble attribute): the step's text and frame sit in a callout right under the highlighted line; a click on the code or the bubble goes on
  const bubble = !!(code && !fig && el.hasAttribute('bubble'));
  let bRow = null, bBox = null, userMoved = false, bubbleOn = true, bTog = null;
  const setBubble = (on) => {
    bubbleOn = on; el.classList.toggle('an-bubble-off', !on);
    if (bTog) { bTog.textContent = on ? 'Hide bubble' : 'Show bubble'; bTog.setAttribute('aria-pressed', on ? 'false' : 'true'); }
    if (!on) bRow?.remove(); else if (cur >= 0) placeBubble(cur);
  };
  if (bubble) {
    bBox = h('div', { class: 'an-bubble', role: 'button', tabindex: 0, title: 'Click for the next frame (Shift+click: previous)' });
    bRow = h('tr', { class: 'an-brow' }, h('td', { class: 'ln' }), h('td', null, bBox));
    bTog = h('button', { class: 'an-btn an-btog', title: 'Hide or show the explanation bubble', 'aria-pressed': 'false', onclick: () => setBubble(!bubbleOn) }, 'Hide bubble');
    bBox.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === 'ArrowRight') { stop(); userMoved = true; go(cur + 1); e.preventDefault(); } else if (e.key === 'ArrowLeft') { stop(); userMoved = true; go(cur - 1); e.preventDefault(); } });
    code.addEventListener('click', (e) => {
      if (e.target.closest('a, button, td.ln, .c-head, .c-pin') && !e.target.closest('.an-bubble')) return;
      if (e.shiftKey) window.getSelection?.().removeAllRanges();   // Shift+click goes back; it also starts a selection
      else if (window.getSelection && String(window.getSelection()).length) return;   // selecting code text is not a click
      stop(); userMoved = true; go(e.shiftKey ? cur - 1 : (cur >= N - 1 ? 0 : cur + 1));
    });
  }
  const placeBubble = (k) => {
    if (!bubbleOn) return;
    const rows = code.querySelectorAll('tr.an-line'); const last = rows[rows.length - 1]; if (!last) return;
    let after = last; while (after.nextElementSibling && after.nextElementSibling.classList.contains('pin-row')) after = after.nextElementSibling;
    after.after(bRow);
    const fr = frames[k]; const hasBody = fr && fr.textContent.trim();
    const hint = k < N - 1 ? (k + 1) + ' / ' + N + ' · click for the next frame ›' : N + ' / ' + N + ' · click to start again ↺';
    bBox.replaceChildren(h('button', { class: 'an-bx', title: 'Hide the bubble', 'aria-label': 'Hide the bubble', onclick: (e) => { e.stopPropagation(); setBubble(false); } }, '×'), h('div', { class: 'an-bsay' }, h('span', { class: 'an-n' }, String(k + 1)), h('span', { html: capHtml(steps[k].say) })));
    if (hasBody) { fr.classList.add('an-show'); bBox.append(fr); }
    bBox.append(h('div', { class: 'an-bhint' }, hint));
    if (userMoved && bRow.scrollIntoView) bRow.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  };
  const interval = +(el.getAttribute('interval') || 3400);
  // narration: one <p> per step so each can take a comment
  const narr = h('div', { class: 'an-say', 'aria-live': 'polite' });
  const says = steps.map((s, k) => { const p = h('p', { 'data-k': k, hidden: '' }, h('span', { class: 'an-n' }, `${k + 1}`), h('span', { html: capHtml(s.say) })); narr.append(p); return p; });
  const dots = h('span', { class: 'an-dots' }, steps.map((_, k) => h('button', { class: 'an-dot', title: `Frame ${k + 1}`, 'aria-label': `Frame ${k + 1}`, onclick: () => { stop(); go(k); } })));
  const btnPrev = h('button', { class: 'an-btn', title: 'Previous frame (←)', 'aria-label': 'Previous frame', onclick: () => { stop(); userMoved = true; go(cur - 1); } }, '‹');
  const btnPlay = h('button', { class: 'an-btn play', title: 'Play (space)', 'aria-label': 'Play', onclick: () => (timer ? stop() : play()) }, '▶ Play');
  const btnNext = h('button', { class: 'an-btn', title: 'Next frame (→)', 'aria-label': 'Next frame', onclick: () => { stop(); userMoved = true; go(cur + 1); } }, '›');
  const count = h('span', { class: 'an-count' });
  const bar = h('div', { class: 'an-bar', tabindex: 0 }, btnPrev, btnPlay, btnNext, dots, count);
  bar.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight') { stop(); go(cur + 1); e.preventDefault(); } else if (e.key === 'ArrowLeft') { stop(); go(cur - 1); e.preventDefault(); } else if (e.key === ' ') { timer ? stop() : play(); e.preventDefault(); } });
  el.append(bar, narr);
  if (bTog) bar.insertBefore(bTog, count);
  if (el.getAttribute('caption')) el.append(h('div', { class: 'fig-cap', html: capHtml(el.getAttribute('caption')) }));
  says.forEach((p, k) => commentable(p, `anim:${el.id || $$('doc-anim').indexOf(el)}:${k}`, () => `${secLabel(el)} › animation frame ${k + 1} “${words(steps[k].say, 7)}”`));

  let cur = -1, timer = null, tokenRAF = 0;
  const svgRoot = () => fig?.querySelector('svg.nw');
  const clearFx = () => { const r = svgRoot(); if (!r) return; cancelAnimationFrame(tokenRAF); r.querySelectorAll('.an-token').forEach((t) => t.remove()); r.querySelectorAll('.an-lit, .an-dim, .an-on, .mc-cur, .mc-past').forEach((n) => n.classList.remove('an-lit', 'an-dim', 'an-on', 'mc-cur', 'mc-past')); };
  const nodeSel = { flow: (id) => `g.node[data-node="${CSS.escape(id)}"]`, seq: (id) => `g.actor[data-actor="${CSS.escape(id)}"]`, class: (id) => `g.cnode[data-class="${CSS.escape(id)}"]` };
  const allNodes = { flow: 'g.node', seq: 'g.actor', class: 'g.cnode' };
  const edgeFor = (r, g, after) => {
    if (kind === 'seq') { const ms = [...r.querySelectorAll('g.msg')]; return ms.find((e) => +e.dataset.step > after && e.dataset.from === g.from && e.dataset.to === g.to) || ms.find((e) => e.dataset.from === g.from && e.dataset.to === g.to); }
    const sel = kind === 'flow' ? 'g.edge' : 'g.cedge'; const es = [...r.querySelectorAll(sel)];
    return es.find((e) => e.dataset.from === g.from && e.dataset.to === g.to) || es.find((e) => e.dataset.from === g.to && e.dataset.to === g.from);
  };
  function moveToken(r, path, label, reverse) {
    const len = path.getTotalLength(); if (!len) return;
    const t = svg('g', { class: 'an-token' }, svg('circle', { r: 6 }));
    if (label) { const tw = label.length * 6.8 + 14; t.append(svg('rect', { x: 9, y: -10, width: tw, height: 20, rx: 10 }), svg('text', { x: 9 + tw / 2, y: 0.5 }, label)); }
    r.append(t);
    const place = (f) => { const p = path.getPointAtLength((reverse ? 1 - f : f) * len); t.setAttribute('transform', `translate(${p.x.toFixed(1)},${p.y.toFixed(1)})`); };
    const arrive = () => t.classList.add('arrived');   // the label must not cover the node it reached
    if (reduce()) { place(1); arrive(); return; }
    const t0 = performance.now(), dur = Math.min(1400, 500 + len * 2.2);
    const tick = (now) => { const f = Math.min(1, (now - t0) / dur); place(f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2); if (f < 1) tokenRAF = requestAnimationFrame(tick); else arrive(); };
    tokenRAF = requestAnimationFrame(tick);
  }
  function go(k) {
    k = Math.max(0, Math.min(N - 1, k)); cur = k; const s = steps[k];
    says.forEach((p, i) => { p.hidden = i !== k; }); dots.querySelectorAll('.an-dot').forEach((d, i) => d.classList.toggle('on', i <= k));
    count.textContent = `${k + 1} / ${N}`; btnPrev.disabled = k === 0; btnNext.disabled = k === N - 1;
    if (kind === 'frames') { frames.forEach((f, i) => f.classList.toggle('an-show', i === k)); markLines(frames[k]?.dataset.line); if (bubble) placeBubble(k); return; }
    const r = svgRoot(); if (!r) return; clearFx();
    // in a sequence, every message before this step's first message is "past"
    let lastMsg = 0; for (let i = 0; i < k; i++) { steps[i].msg.forEach((n) => { lastMsg = Math.max(lastMsg, n); }); }
    const lit = new Set(s.lit); s.go.forEach((g) => { lit.add(g.from); lit.add(g.to); });
    if (lit.size) { r.querySelectorAll(allNodes[kind]).forEach((n) => n.classList.add('an-dim')); lit.forEach((id) => r.querySelector(nodeSel[kind](id))?.classList.replace('an-dim', 'an-lit')); }
    const onEdges = [];
    if (kind === 'seq') {
      const msgs = [...r.querySelectorAll('g.msg')]; const cur2 = new Set(s.msg);
      s.go.forEach((g) => { const e = edgeFor(r, g, lastMsg); if (e) cur2.add(+e.dataset.step); });
      const first = Math.min(...cur2, Infinity);
      msgs.forEach((g) => { const n = +g.dataset.step; if (cur2.has(n)) { g.classList.add('mc-cur'); onEdges.push({ e: g, label: (s.go.find((x) => x.from === g.dataset.from && x.to === g.dataset.to) || {}).label }); } else if (n < first || (first === Infinity && n <= lastMsg)) g.classList.add('mc-past'); });
      // Only follow the message once the reader steps the animation; scrolling on the
      // initial go(0) would make the page jump to the last sequence animation on load.
      if (userMoved) onEdges[0]?.e.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    } else s.go.forEach((g) => { const e = edgeFor(r, g); if (e) { e.classList.add('an-on'); onEdges.push({ e, label: g.label, reverse: e.dataset.from !== g.from }); } });
    onEdges.forEach(({ e, label, reverse }) => { const p = e.querySelector('path'); if (p) moveToken(r, p, label, reverse); });
  }
  function play() { if (cur >= N - 1) go(0); btnPlay.textContent = '❚❚ Pause'; btnPlay.setAttribute('aria-label', 'Pause'); userMoved = true; timer = setInterval(() => { if (cur >= N - 1) { stop(); return; } go(cur + 1); }, interval); }
  function stop() { clearInterval(timer); timer = null; btnPlay.textContent = cur >= N - 1 ? '↺ Replay' : '▶ Play'; btnPlay.setAttribute('aria-label', 'Play'); }
  el._anim = { count: N, go, play, stop, get cur() { return cur; } };
  el.classList.add(fig ? 'an-fig' : 'an-frames'); if (code && !fig) el.classList.add('an-code'); if (bubble) el.classList.add('an-bubbled');
  if (fig?.classList.contains('wide')) el.classList.add('wide');   // the bar and narration follow a wide figure
  // the figure is drawn by its own block first; start once it exists
  // code walk: give every frame the tallest frame's height so the page does not jump between steps
  const evenFrames = () => { let mx = 0; frames.forEach((f) => { f.style.minHeight = ''; const was = f.classList.contains('an-show'); f.classList.add('an-show'); mx = Math.max(mx, f.offsetHeight); if (!was) f.classList.remove('an-show'); }); if (mx) frames.forEach((f) => { f.style.minHeight = mx + 'px'; }); };
  const start = () => { if (fig && !svgRoot()) return requestAnimationFrame(start); if (code && !code.querySelector('td.ln')) return requestAnimationFrame(start);
    if (code && !bubble) { evenFrames(); let rt = 0; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(evenFrames, 200); }); }
    go(0); if (el.hasAttribute('autoplay') && !reduce()) { const io = new IntersectionObserver((en) => { if (en[0].isIntersecting) { io.disconnect(); play(); } }, { threshold: 0.5 }); io.observe(el); } };
  start();
});

/* ── doc-trace: one run of the code, as a debugger-style stepper and a swimlane map ──
   <doc-trace id view="stepper|timeline|both" caption><script type="text/plain">trace</script></doc-trace>
   <doc-trace-map for="id" caption></doc-trace-map>  the same trace's map, placed elsewhere
   <a href="#id" data-call="name[:n]">  opens the n-th call of name in that trace; anchor= ids do the same */
const TR = {};   // trace id → api
const trMd = (s) => {   // `code`, [text](href), **bold**; bare foo() and snake_case become code
  const parts = []; let rest = String(s || '');
  rest = rest.replace(/`([^`]+)`|\[([^\]]+)\]\(([^)\s]+)\)|\*\*([^*]+)\*\*/g, (m, c, t, hr, b) => { parts.push(c ? `<code>${trEsc(c)}</code>` : t ? `<a href="${trEsc(hr)}">${trMd(t)}</a>` : `<b>${trEsc(b)}</b>`); return `\u0000${parts.length - 1}\u0000`; });
  rest = trEsc(rest).replace(/(?<![\w#&;/])([A-Za-z_][\w.]*\(\)|[A-Za-z][A-Za-z0-9]*_[\w.]*[A-Za-z0-9\]])/g, (m) => `<code>${m}</code>`);
  return rest.replace(/\u0000(\d+)\u0000/g, (m, n) => parts[+n]);
};
const TR_KW = new Set('and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield self None True False'.split(' '));
function trHighlight(src, names) {   // Python-ish; names with a known value become focusable value spans
  let out = '', i = 0;
  const rules = [[/#[^\n]*/y, 'c'], [/"""[^]*?(?:"""|$)|'''[^]*?(?:'''|$)/y, 's'], [/[rbuf]?"(?:\\.|[^"\\])*"?|[rbuf]?'(?:\\.|[^'\\])*'?/y, 's'], [/\b\d[\d_]*(?:\.\d+)?\b/y, 'n'], [/[A-Za-z_]\w*(?=\s*\()/y, 'fcall'], [/[A-Za-z_]\w*/y, 'id']];
  outer: while (i < src.length) {
    for (const [re, kind] of rules) {
      re.lastIndex = i; const m = re.exec(src);
      if (m && m.index === i && m[0]) {
        const t = m[0]; let cls = kind;
        if (kind === 'id' || kind === 'fcall') cls = TR_KW.has(t) ? 'k' : kind === 'fcall' ? 'f' : /^[A-Z][a-z]/.test(t) ? 't' : '';
        let hh = cls ? `<span class="tk-${cls}">${trEsc(t)}</span>` : trEsc(t);
        if ((kind === 'id' || kind === 'fcall') && names && names.has(t)) hh = `<span class="tr-tv" tabindex="0" role="button" data-tv="${trEsc(t)}" aria-label="${trEsc(names.get(t))}">${hh}</span>`;
        out += hh; i += t.length; continue outer;
      }
    }
    out += trEsc(src[i]); i++;
  }
  return out;
}
const trFmt = (ls) => ls.map(([a, b]) => (a === b ? String(a) : a + '–' + b)).join(', ');
const trShortFile = (p) => (p || '').split('/').pop();

/* value tips: hover (mouse), focus (keyboard) or tap (touch, pinned until a tap elsewhere or Esc) */
const trTip = (() => {
  let card = null, owner = null, pinned = false, hideT = 0;
  const hide = () => { clearTimeout(hideT); card?.remove(); card = null; owner?.classList.remove('tr-tv-on'); owner = null; pinned = false; };
  const show = (el, pin) => {
    if (owner === el) { if (pin) pinned = true; clearTimeout(hideT); return; }
    hide(); const txt = el.getAttribute('aria-label') || ''; const i = txt.indexOf(' = ');
    owner = el; pinned = !!pin; el.classList.add('tr-tv-on');
    card = h('div', { class: 'tr-tipcard', role: 'tooltip' }, h('div', { class: 'tr-tipbody', html: i < 0 ? trEsc(txt) : `${trEsc(txt.slice(0, i))} = <b>${trEsc(txt.slice(i + 3))}</b>` }));
    document.body.append(card);
    const r = el.getBoundingClientRect(); const cw = card.offsetWidth, ch = card.offsetHeight; const vw = document.documentElement.clientWidth;
    const below = r.bottom + 6 + ch <= window.innerHeight || r.top - 6 - ch < 0;
    card.style.left = (Math.min(Math.max(8, r.left), vw - cw - 8) + window.scrollX) + 'px';
    card.style.top = ((below ? r.bottom + 6 : r.top - 6 - ch) + window.scrollY) + 'px';
  };
  let lastPointer = 'mouse';
  document.addEventListener('pointerdown', (e) => { lastPointer = e.pointerType || 'mouse'; const el = e.target.closest?.('.tr-tv'); if (card && !el && !card.contains(e.target)) hide(); }, true);
  document.addEventListener('pointerover', (e) => { if (e.pointerType !== 'mouse') return; const el = e.target.closest?.('.tr-tv'); if (el) { clearTimeout(hideT); hideT = setTimeout(() => show(el, false), 60); } });
  document.addEventListener('pointerout', (e) => { if (e.pointerType !== 'mouse' || pinned) return; const el = e.target.closest?.('.tr-tv'); if (el && !el.contains(e.relatedTarget)) { clearTimeout(hideT); hideT = setTimeout(hide, 120); } });
  document.addEventListener('click', (e) => { const el = e.target.closest?.('.tr-tv'); if (!el) return; e.stopPropagation(); if (owner === el && pinned) hide(); else show(el, true); }, true);
  document.addEventListener('focusin', (e) => { const el = e.target.closest?.('.tr-tv'); if (el && lastPointer === 'mouse' && el.matches(':focus-visible')) show(el, false); });
  document.addEventListener('focusout', (e) => { if (e.target.closest?.('.tr-tv') && !pinned) hideT = setTimeout(hide, 120); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && card) hide(); });
  window.addEventListener('scroll', () => { if (card && !pinned) hide(); }, { passive: true });
  return { hide, get pinned() { return pinned; }, get open() { return !!card; } };
})();

function trCodeOf(el) {   // pack embeds the stepped lines as <script type="application/json" data-trace-code>
  const sc = [...el.children].find((c) => c.matches('script[data-trace-code]'));
  if (!sc) return { files: {}, sha: '' };
  try { const j = JSON.parse(sc.textContent); sc.remove(); return { files: j.files || {}, sha: j.sha || '' }; } catch (e) { return { files: {}, sha: '', bad: e.message }; }
}

function trModel(el) {
  const T = NW.parseTrace(ownSrc(el)); const C = trCodeOf(el);
  const getLine = (file, n) => C.files[file]?.[n];
  const laneIdx = (l) => T.lanes.indexOf(l);
  const fname = (f) => f.short + (f.isCall ? '()' : '');
  const lineOf = (fid, i) => {   // the line a frame is on at event i: its last line step at or before i
    const f = T.frames[fid]; let lines = null;
    for (const s of f.steps) { if (s > i) break; const e = T.events[s]; if (e.type === 'line' && e.lines.length) lines = e.lines; }
    return lines || (f.range ? [[f.range[0], f.range[0]]] : null);
  };
  const where = (fid, i) => { const f = T.frames[fid]; if (!f.file) return f.lane; const l = lineOf(fid, i); return `${trShortFile(f.file)}${l ? ':' + trFmt(l.slice(-1)) : ''}`; };
  const tag = (f) => f.tag || ((f.title || '').match(/^([A-Z]\d+[a-z]?)\b/) || [])[1] || '';
  const nav = T.events.filter((e) => !(e.type === 'ret' && e.value == null)).map((e) => e.i);   // silent ends are not stops
  // the parent's line that makes each call (for "Called by" and the call chip)
  T.frames.forEach((f) => { f.siteLines = f.parent != null ? (f.callerEvent != null ? T.events[f.callerEvent].lines : null) : null; });
  return { T, C, getLine, laneIdx, fname, lineOf, where, tag, nav };
}

/* state at event `upto`: locals per frame, shared state, what just changed */
function trState(T, upto) {
  const locals = new Map(), shared = new Map(), changed = new Set(), changedShared = new Set();
  const get = (fid) => { if (!locals.has(fid)) locals.set(fid, new Map()); return locals.get(fid); };
  for (let i = 0; i <= upto; i++) {
    const e = T.events[i]; const f = T.frames[e.frame];
    for (const v of e.vars || []) {
      if (v.global) { shared.set(v.k, v.v); if (i === upto) changedShared.add(v.k); continue; }
      const target = v.toParent ? f.parent : e.frame; if (target == null) continue;
      get(target).set(v.k, v.v); if (i === upto) changed.add(target + ':' + v.k);
    }
  }
  return { shared, changed, changedShared, local: (fid) => locals.get(fid) || new Map() };
}
const trStack = (T, i) => { const out = []; let f = T.frames[T.events[i].frame]; while (f) { out.unshift(f.id); f = f.parent != null ? T.frames[f.parent] : null; } return out; };

function trRenderCode(M, f, { hl = [], inline = [], names = new Map(), chip = '' } = {}) {
  const lines = NW.traceExcerpt(M.T, f, M.getLine);
  if (!f.file) return `<div class="tr-empty">No Python source: ${trEsc(f.summary ? 'this call runs on the device.' : 'this runs outside Python.')}</div>`;
  if (!lines.length) return `<div class="tr-empty">No excerpt embedded for <code>${trEsc(f.file)}</code> — build the page with pack.mjs --root.</div>`;
  const inR = (n) => hl.some(([a, b]) => n >= a && n <= b); const last = Math.max(-1, ...hl.map((r) => r[1]));
  let out = '', prev = null;
  for (const n of lines) {
    if (prev !== null && n > prev + 1) out += `<div class="tr-fold"><span>⋯ ${n - prev - 1} lines</span></div>`;
    let tail = '', row = '';
    if (n === last && inline.length) {
      const vals = inline.map((v) => `<span>${trEsc(v.k)} = <b>${trEsc(v.v)}</b></span>`).join('');
      const fits = (M.getLine(f.file, n) || '').length + inline.reduce((t, v) => t + v.k.length + v.v.length + 6, 0) <= 88;
      if (fits) tail = `<span class="tr-inline">${vals}</span>`;
      row = `<div class="tr-valrow${fits ? '' : ' show'}"><span class="tr-inline">${vals}</span></div>`;
    }
    if (n === last && chip) tail += chip;
    out += `<div class="tr-l${inR(n) ? ' on' : ''}" data-n="${n}"><span class="tr-n">${n}</span><span class="tr-t">${trHighlight(M.getLine(f.file, n), names) || ' '}${tail}</span></div>${row}`;
    prev = n;
  }
  return out;
}

/* "GitHub ↗" for a repo file and lines, as an html string (empty without the code-base meta) */
const trGh = (file, a, b, label) => { const u = codeHref(file, a, b); return u ? ` <a class="code-gh" href="${trEsc(u)}" target="_blank" rel="noopener" title="Open ${trEsc(file)}${a ? ':' + a + (b && +b !== +a ? '-' + b : '') : ''} on ${codeHost(file)}">${label || codeHost(file) + ' ↗'}</a>` : ''; };
const trAtGh = (at) => { if (!at) return ''; const ci = at.lastIndexOf(':'); const [a, b] = at.slice(ci + 1).split('-'); return trGh(at.slice(0, ci), +a, +(b || a), '↗'); };
/* enriched calls: in:/out: lists, the instance (init:/self:), line-step reads and writes */
const trFieldHtml = (fd) => `<li><code class="tr-fk">${trEsc(fd.k)}</code>${fd.type ? `<span class="tr-ft">: ${trEsc(fd.type)}</span>` : ''}${fd.v ? ` = <code class="tr-fv">${trEsc(fd.v)}</code>` : ''}${fd.at ? ` <small class="tr-fat" title="${trEsc(fd.at)}">${trEsc(trShortFile(fd.at))}${trAtGh(fd.at)}</small>` : ''}${fd.note ? `<span class="tr-fn">${trMd(fd.note)}</span>` : ''}</li>`;
const trFields = (list) => (list && list.length ? `<ul class="tr-fl">${list.map(trFieldHtml).join('')}</ul>` : '');
const trCls = (f) => { const i = f.name.lastIndexOf('.'); return i > 0 ? f.name.slice(0, i) : null; };
function trInstance(T, f) {   // this call's own init:/self:, else what other calls on the same class said
  const has = (g) => g.fields && (g.fields.init.length || g.fields.self.length); const cls = trCls(f);
  const peers = T.frames.filter((g) => has(g) && (g === f || (cls && trCls(g) === cls))); if (!peers.length) return null;
  const init = ((has(f) && f.fields.init.length ? f : peers.find((g) => g.fields.init.length)) || { fields: { init: [] } }).fields.init;
  const seen = new Set(), self = []; for (const g of [f, ...peers]) for (const fd of (g.fields && g.fields.self) || []) if (!seen.has(fd.k)) { seen.add(fd.k); self.push(fd); }
  return { cls: cls || f.short, init, self, own: new Set(((f.fields && f.fields.self) || []).map((x) => x.k)) };
}
const trInstHtml = (I) => I.init.map((fd) => `<div class="tr-init">built by <code>${trEsc(fd.k)}</code>${fd.at ? ` <small class="tr-fat" title="${trEsc(fd.at)}">${trEsc(trShortFile(fd.at))}${trAtGh(fd.at)}</small>` : ''}${fd.note ? `<span class="tr-fn">${trMd(fd.note)}</span>` : ''}</div>`).join('')
  + (I.self.length ? `<dl class="tr-kv tr-self">${I.self.map((fd) => `<dt${I.own.has(fd.k) ? ' class="use"' : ''}>${trEsc(fd.k)}</dt><dd>${fd.v ? trEsc(fd.v) : ''}${fd.type ? ` <span class="tr-ft">${trEsc(fd.type)}</span>` : ''}${fd.at ? ` <small class="tr-fat" title="${trEsc(fd.at)}">set at ${trEsc(trShortFile(fd.at))}${trAtGh(fd.at)}</small>` : ''}${fd.note ? `<span class="tr-fn">${trMd(fd.note)}</span>` : ''}</dd>`).join('')}</dl>` : '');
const trIoHtml = (e) => { if (!e.io) return ''; const chips = (vs) => vs.map((v) => `<span><code>${trEsc((v.global ? '$' : '') + v.k)}</code>${v.v ? ` = <b>${trEsc(v.v)}</b>` : ''}</span>`).join('');
  return `<div class="tr-io">${e.ins.length ? `<div class="tr-io-in"><i>in</i>${chips(e.ins)}</div>` : ''}${e.vars.length ? `<div class="tr-io-out"><i>out</i>${chips(e.vars)}</div>` : ''}</div>`; };

const trSig = (M, f) => (f.isCall ? trEsc(f.name.split('.').slice(-2).join('.')) + '(' + f.args.map((a) => (a.v ? `${trEsc(a.k)}=<span class="tr-arg">${trEsc(a.v)}</span>` : trEsc(a.k))).join(', ') + ')' : trEsc(f.sig));
function trCalledBy(M, f) {
  const { T } = M;
  if (f.by) return trMd(f.by);
  if (f.parent != null) { const p = T.frames[f.parent]; const l = f.siteLines && f.siteLines.length ? f.siteLines : M.lineOf(p.id, f.callEvent); return `<code>${trEsc(M.fname(p))}</code> at <a href="#" data-tr-sel="${p.id}" title="Show the caller's code"><code>${trEsc(p.file ? trShortFile(p.file) + (l ? ':' + trFmt(l) : '') : p.lane)}</code></a>`; }
  if (f.viaFrame != null) { const s = T.frames[f.viaFrame]; return `no direct caller here: <a href="#" data-tr-go="${s.callEvent}"><code>${trEsc(M.fname(s))}</code></a> (${trEsc(s.lane)}) hands it over through <code>${trEsc(f.vialabel || 'a queue')}</code>`; }
  return `the ${trEsc(f.lane)} loop`;
}

/* ── the stepper ── */
function trStepper(el, M) {
  const { T, nav } = M; const id = el.id || 'trace';
  const lanesBar = h('div', { class: 'tr-lanes', role: 'tablist', 'aria-label': 'Places and times in this run' },
    T.whens.map((w, k) => h('button', { class: `tr-seg lane-${M.laneIdx(w.lane)}`, type: 'button', 'data-k': k, title: `Go to ${w.label}` }, w.lane, h('span', null, w.when || ''))));
  const btn = (cls, label, title, key) => h('button', { class: 'tr-btn ' + cls, type: 'button', title: title + (key ? ` (${key})` : ''), 'aria-label': title }, label);
  const bBack = btn('', h('span', null, '‹ ', h('span', { class: 'lbl' }, 'Back')), 'Back to where you were', '←');
  const bNext = btn('primary', 'Next call ›', 'Next call', '→');
  const bInto = btn('', h('span', null, '↓ ', h('span', { class: 'lbl' }, 'Into')), 'Step into: the next line or call, inside calls', '↓');
  const bOver = btn('', h('span', null, '↷ ', h('span', { class: 'lbl' }, 'Over')), 'Step over: skip the inside of this call');
  const bOut = btn('', h('span', null, '↑ ', h('span', { class: 'lbl' }, 'Out')), 'Step out: run to the end of this call', '↑');
  const bMap = btn('tr-mapbtn', h('span', null, '⇱ ', h('span', { class: 'lbl' }, 'Map')), 'Show this call on the map', 'M'); bMap.hidden = true;
  const scrub = h('input', { type: 'range', min: 0, max: nav.length - 1, value: 0, 'aria-label': 'Position in the trace' });
  const count = h('span', { class: 'tr-count' });
  const ctl = h('div', { class: 'tr-ctl' }, bBack, bNext, bInto, bOver, bOut, bMap, scrub, count);
  const maps = [];   // maps of this trace (view="both" or <doc-trace-map for>) register here; the button shows once there is one
  const toMap = () => { const m = maps[0]; if (!m) return; m.mark(T.events[cur].frame); const bar = m.selected(); (bar || m.host).scrollIntoView({ block: bar ? 'center' : 'start' });
    if (bar) { bar.classList.remove('tm-flash'); void bar.offsetWidth; bar.classList.add('tm-flash'); setTimeout(() => bar.classList.remove('tm-flash'), 1600); bar.focus({ preventScroll: true }); } };
  const now = h('div', { class: 'tr-now', 'aria-live': 'polite' });
  const codeHead = h('div', { class: 'tr-codehead' }); const code = h('div', { class: 'tr-cv', tabindex: 0, 'aria-label': 'Code of the current call' });
  const stackBox = h('div'), locHead = h('h4', null, 'Locals'), locals = h('dl', { class: 'tr-kv' }), shared = h('dl', { class: 'tr-kv' });
  const instHead = h('h4', null, 'Instance'), instBox = h('div'), instPane = h('div', { class: 'tr-pane tr-inst', hidden: '' }, instHead, instBox);
  const right = h('div', { class: 'tr-right' }, h('div', { class: 'tr-pane' }, h('h4', null, 'Call stack'), stackBox), h('div', { class: 'tr-pane' }, locHead, locals), h('div', { class: 'tr-pane' }, h('h4', null, T.state || 'Shared state'), shared), instPane);
  const main = h('div', { class: 'tr-main' }, h('div', { class: 'tr-left' }, now, codeHead, code), right);
  const root = h('div', { class: 'tr-step', tabindex: -1 }, lanesBar, ctl, main);
  const anchors = h('div', { class: 'tr-anchors' }, Object.keys(T.anchors).map((a) => h('span', { id: a, class: 'tr-anchor' })));
  let cur = nav[0], sel = null; const hist = []; const subs = [];
  const after = (i) => nav.find((j) => j > i);
  const isDesc = (fid, anc) => { let f = M.T.frames[fid]; while (f && f.parent != null) { if (f.parent === anc) return true; f = M.T.frames[f.parent]; } return false; };
  const nextCall = () => nav.find((j) => j > cur && T.events[j].type === 'call');
  const overT = () => { const e = T.events[cur]; if (e.type === 'call') return after(T.frames[e.frame].retEvent); return nav.find((j) => j > cur && !isDesc(T.events[j].frame, e.frame)); };
  const outT = () => { const e = T.events[cur]; const fid = e.type === 'ret' ? T.frames[e.frame].parent : e.frame; if (fid == null) return null; const r = T.frames[fid].retEvent; return nav.includes(r) && r > cur ? r : after(r); };
  function go(i, keep) { if (i == null || i === cur) return; if (!keep) hist.push(cur); cur = i; sel = null; render(); }
  const names = (vars) => { const m = new Map(); for (const [k, v] of vars) { const t = k.split('.').pop().replace(/\W.*$/, ''); if (t && /^[A-Za-z_]\w*$/.test(t)) m.set(t, `${k} = ${v}`); } return m; };
  function cardHtml(e) {
    const f = T.frames[e.frame]; const tg = M.tag(f);
    const lane = `<span class="tr-chip lane-${M.laneIdx(e.lane)}">${trEsc(e.lane)}${e.when ? ' · ' + trEsc(e.when) : ''}</span>`;
    const head = (kind) => `<div class="tr-kind"><span class="k">${kind}</span>${lane}${tg ? `<span class="tr-tag lane-${M.laneIdx(f.lane)}">${trEsc(tg)}</span>` : ''}<button class="tr-cbtn" type="button" title="Comment on this call" aria-label="Comment on this call">+</button></div>`;
    const crumb = trStack(T, cur).map((fid, k, a) => (k === a.length - 1 ? `<b>${trEsc(M.fname(T.frames[fid]))}</b>` : trEsc(M.fname(T.frames[fid])))).join(' › ');
    if (e.type === 'call') {
      return head('Call') + (f.title ? `<div class="tr-title">${trMd(f.title)}</div>` : '') + `<div class="tr-sig">${trSig(M, f)}</div>`
        + `<dl class="tr-kv tr-card"><dt>Called by</dt><dd>${trCalledBy(M, f)}</dd>${f.summary ? `<dt>Does</dt><dd>${trMd(f.summary)}</dd>` : ''}${f.fields && f.fields.in.length ? `<dt>Inputs</dt><dd>${trFields(f.fields.in)}</dd>` : ''}${f.fields && f.fields.out.length ? `<dt>Outputs</dt><dd>${trFields(f.fields.out)}</dd>` : ''}${f.ret != null && !(f.fields && f.fields.out.some((x) => x.k === 'return')) ? `<dt>Returns</dt><dd><code>${trEsc(f.ret)}</code></dd>` : ''}${f.see ? `<dt>Read</dt><dd>${/\]\(/.test(f.see) ? trMd(f.see) : `<a href="${trEsc(f.see)}">${trEsc(f.see)}</a>`}</dd>` : ''}</dl><div class="tr-crumb">${crumb}</div>`;
    }
    if (e.type === 'ret') {
      const p = f.parent != null ? T.frames[f.parent] : null;
      const into = e.vars.filter((v) => !v.global).map((v) => `<code>${trEsc(v.k)} = ${trEsc(v.v)}</code>`).join(', ');
      return head('Return') + `<div class="tr-sig">${trEsc(M.fname(f))} → ${trEsc(e.value)}</div><p class="tr-text">${p ? `Back in <code>${trEsc(M.fname(p))}</code>${into ? ': ' + into : ''}.` : 'Done.'}</p>${f.fields && f.fields.out.length ? `<dl class="tr-kv tr-card"><dt>Outputs</dt><dd>${trFields(f.fields.out)}</dd></dl>` : ''}<div class="tr-crumb">${crumb}</div>`;
    }
    return head(e.lines.length ? 'Line ' + trFmt(e.lines) : 'Step') + `<p class="tr-text">${trMd(e.text)}</p>${trIoHtml(e)}<div class="tr-crumb">${crumb}</div>`;
  }
  function render() {
    const e = T.events[cur]; const st = trState(T, cur); const stack = trStack(T, cur);
    const f = T.frames[sel != null ? sel : e.frame];
    now.innerHTML = cardHtml(e);
    const cb = now.querySelector('.tr-cbtn'); const ckey = `trace:${id}:${T.frames[e.frame].short}:${e.i}`;
    cb.classList.toggle('has-comment', !!S.comments?.[ckey]);
    cb.onclick = (ev) => { ev.stopPropagation(); openComment({ key: ckey, label: `${secLabel(el)} › trace ${id} › call ${nav.indexOf(cur) + 1} “${words(now.querySelector('.tr-text, .tr-sig')?.textContent || '', 7)}”`, anchor: cb, onState: (on) => cb.classList.toggle('has-comment', on) }); };
    // what the code pane shows
    let hl = [], inline = [], chip = '', cf = f;
    if (sel != null) hl = M.lineOf(sel, cur) || [];
    else if (e.type === 'line') { hl = e.lines; inline = e.vars.filter((v) => !v.global); }
    else if (e.type === 'call') {
      if (f.file && f.range) {
        inline = e.vars.filter((v) => !v.fromIn); let n = f.range[0]; while (M.getLine(f.file, n) !== undefined && !/:\s*(#.*)?$/.test(M.getLine(f.file, n)) && n < f.range[0] + 12) n++; hl = [[f.range[0], n]];
      } else if (f.parent != null) { cf = T.frames[f.parent]; hl = f.siteLines || M.lineOf(f.parent, cur) || []; chip = `<button class="tr-chipcall" type="button" data-tr-into="1">calls ${trEsc(M.fname(f))} ›</button>`; }
    } else if (e.type === 'ret') { if (f.file) hl = M.lineOf(f.id, cur) || []; inline = [{ k: 'return', v: e.value }]; }
    const vars = st.local(cf.id); const I = trInstance(T, cf);
    const hov = new Map(); if (I) for (const fd of I.self) if (fd.v) hov.set('self.' + fd.k.replace(/^self\./, ''), fd.v);
    if (sel == null && e.type === 'line' && e.io) for (const v of e.ins) hov.set(v.k, v.v);
    for (const [k, v] of vars) hov.set(k, v); const nm = names(hov);
    instPane.hidden = !I; right.classList.toggle('has-inst', !!I);
    if (I) { instHead.textContent = 'Instance · ' + I.cls.split('.').pop(); instBox.innerHTML = trInstHtml(I); }
    code.innerHTML = trRenderCode(M, cf, { hl, inline, chip, names: nm });
    const ghR = (hl && hl.length && (e.type === 'line' || sel != null)) ? [Math.min(...hl.map((r) => r[0])), Math.max(...hl.map((r) => r[1]))] : cf.range;
    codeHead.innerHTML = cf.file ? `<span><b>${trEsc(trShortFile(cf.file))}</b> · ${trEsc(M.fname(cf))}${trGh(cf.file, ghR && ghR[0], ghR && ghR[1])}</span>${sel != null ? '<button type="button" class="tr-insp" data-tr-unsel="1">inspecting a caller · back ✕</button>' : `<span class="tr-dir">${trEsc(cf.file.split('/').slice(0, -1).join('/'))}</span>`}` : `<span><b>${trEsc(M.fname(cf))}</b> · ${trEsc(cf.lane)}</span>`;
    const on = code.querySelector('.tr-l.on'); code.scrollTop = on ? Math.max(0, on.offsetTop - code.clientHeight / 3) : 0;
    // stack, innermost first, grouped by place
    let sh = '', lastLane = null;
    for (const fid of [...stack].reverse()) {
      const g = T.frames[fid]; const li = M.laneIdx(g.lane);
      if (g.lane !== lastLane) { sh += `<div class="tr-proc lane-${li}">${trEsc(g.lane)}${g.when ? ' · ' + trEsc(g.when) : ''}</div>`; lastLane = g.lane; }
      sh += `<button type="button" class="tr-frame lane-${li}${fid === e.frame ? ' cur' : ''}${fid === sel ? ' sel' : ''}" data-tr-sel="${fid}"><code>${trEsc(M.fname(g))}</code><small>${trEsc(M.where(fid, cur))}</small></button>`;
    }
    const rootF = T.frames[stack[0]];
    if (rootF.viaFrame != null) { const s = T.frames[rootF.viaFrame]; sh += `<button type="button" class="tr-via" data-tr-go="${s.callEvent}">⇠ started by <code>${trEsc(M.fname(s))}</code> in ${trEsc(s.lane)}, through <code>${trEsc(rootF.vialabel || 'a queue')}</code></button>`; }
    stackBox.innerHTML = sh;
    locHead.textContent = 'Locals · ' + M.fname(cf);
    const kv = (map, isNew) => [...map].map(([k, v]) => { const n = isNew(k) ? ' class="new"' : ''; return `<dt${n}>${trEsc(k)}</dt><dd${n}>${trEsc(v)}</dd>`; }).join('');
    locals.innerHTML = vars.size ? kv(vars, (k) => st.changed.has(cf.id + ':' + k)) : '<dd class="tr-none">none yet</dd>';
    shared.innerHTML = st.shared.size ? kv(st.shared, (k) => st.changedShared.has(k)) : '<dd class="tr-none">nothing yet</dd>';
    lanesBar.querySelectorAll('.tr-seg').forEach((b, k) => { b.classList.toggle('on', k === e.whenIdx); b.setAttribute('aria-selected', String(k === e.whenIdx)); });
    const seg = lanesBar.querySelector('.tr-seg.on'); if (seg) { const l = seg.offsetLeft - lanesBar.offsetLeft, r = l + seg.offsetWidth; if (l < lanesBar.scrollLeft || r > lanesBar.scrollLeft + lanesBar.clientWidth) lanesBar.scrollLeft = Math.max(0, l - 24); }
    const pos = nav.indexOf(cur); scrub.value = pos; count.textContent = `${pos + 1} / ${nav.length}`;
    bBack.disabled = !hist.length; bNext.disabled = nextCall() == null; bInto.disabled = pos >= nav.length - 1; bOver.disabled = overT() == null; bOut.disabled = outT() == null;
    subs.forEach((fn) => fn(cur));
  }
  bNext.onclick = () => go(nextCall()); bInto.onclick = () => go(after(cur)); bOver.onclick = () => go(overT()); bOut.onclick = () => go(outT()); bMap.onclick = toMap;
  bBack.onclick = () => { if (hist.length) { cur = hist.pop(); sel = null; render(); } };
  scrub.oninput = () => go(nav[+scrub.value]);
  lanesBar.addEventListener('click', (ev) => { const b = ev.target.closest('.tr-seg'); if (b) go(after(T.whens[+b.dataset.k].start - 1) ?? nav[0]); });
  root.addEventListener('keydown', (ev) => {
    if (ev.target.closest('input, textarea') || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const b = { ArrowRight: bNext, ArrowLeft: bBack, ArrowDown: bInto, ArrowUp: bOut, m: bMap, M: bMap }[ev.key];
    if (b) { ev.preventDefault(); if (!b.disabled) b.click(); }
  });
  root.addEventListener('click', (ev) => {
    const s = ev.target.closest('[data-tr-sel]'); if (s) { ev.preventDefault(); const fid = +s.dataset.trSel; sel = fid === T.events[cur].frame ? null : fid; render(); return; }
    const g = ev.target.closest('[data-tr-go]'); if (g) { ev.preventDefault(); go(+g.dataset.trGo); return; }
    if (ev.target.closest('[data-tr-unsel]')) { sel = null; render(); return; }
    if (ev.target.closest('[data-tr-into]')) go(after(cur));
  });
  const printOut = h('div', { class: 'tr-print' });
  printOut.innerHTML = T.frames.map((f) => `<section style="margin-left:${f.depth * 16}px"><h5>${trSig(M, f)} <small>${trEsc(f.lane)}${f.when ? ' · ' + trEsc(f.when) : ''}${f.file ? ' · ' + trEsc(f.file) + (f.range ? ':' + f.range.join('-') : '') : ''}</small></h5>${f.summary ? `<p>${trMd(f.summary)}${f.ret != null ? ` Returns <code>${trEsc(f.ret)}</code>.` : ''}</p>` : ''}${f.fields ? ['init', 'self', 'in', 'out'].filter((k) => f.fields[k].length).map((k) => `<div class="tr-pf"><b>${k}</b>${trFields(f.fields[k])}</div>`).join('') : ''}<ol>${f.steps.map((s) => T.events[s]).filter((x) => x.type === 'line').map((x) => `<li>${x.lines.length ? `<code>${trFmt(x.lines)}</code> ` : ''}${trMd(x.text)}${x.io && x.ins.length ? ' <small>(in: ' + x.ins.map((v) => trEsc(v.k + ' = ' + v.v)).join('; ') + ')</small>' : ''}${x.vars.length ? ' <small>(' + (x.io ? 'out: ' : '') + x.vars.map((v) => trEsc(v.k + ' = ' + v.v)).join('; ') + ')</small>' : ''}</li>`).join('')}</ol></section>`).join('');
  const goFrame = (fid) => go(T.frames[fid].callEvent);
  const findCall = (spec) => { const [nm, nth] = String(spec).split(':'); const hits = T.frames.filter((f) => f.short === nm || f.name === nm || M.fname(f) === nm); return hits[(+nth || 1) - 1]; };
  render();
  const addMap = (m) => { maps.push(m); bMap.hidden = false; };
  return { root, anchors, printOut, go, goFrame, findCall, get cur() { return cur; }, nav, onChange: (fn) => subs.push(fn), addMap, toMap, M };
}

/* a call's map line: its brief:, else the first sentence of its summary */
function trBrief(f) {
  if (f.brief) return f.brief;
  const s = String(f.summary || '').trim(); const re = /[.!?](?=\s+[A-Z`"(\[]|$)/g; let m;
  while ((m = re.exec(s))) { if (!/\b(e\.g|i\.e|vs|etc|cf)$/i.test(s.slice(0, m.index))) return s.slice(0, m.index + 1); }
  return s;
}
const trClip = (v, n = 64) => { v = String(v || ''); return v.length > n ? v.slice(0, n - 1) + '…' : v; };
/* a lane row's caption: its "== lane · when -- caption", else the segment's calls (one call: with its summary) */
function trWhenCaption(M, k) {
  const w = M.T.whens[k]; if (w.caption) return w.caption;
  const fs = M.T.frames.filter((f) => f.whenIdx === k); if (!fs.length) return '';
  const d = Math.min(...fs.map((f) => f.depth)); const top = fs.filter((f) => f.depth === d);
  const names = [...new Set(top.map((f) => M.fname(f)))];
  return names.length === 1 ? `${names[0]}: ${top[0].summary || trBrief(top[0])}` : names.join(' → ');
}
/* the map's call popover: hover or keyboard focus shows it; on touch the first tap pins it (with a button to open the call), a second tap opens the call */
const trMapPop = (() => {
  let card = null, owner = null, pinned = false, t = 0, lastPointer = 'mouse', down = null;
  const hide = () => { clearTimeout(t); card?.remove(); card = null; owner?.classList.remove('tm-on'); owner = null; pinned = false; };
  const show = (bar, html, pin, onGo) => {
    if (owner === bar && card) { if (pin) { pinned = true; card.classList.add('pinned'); } return; }
    hide(); owner = bar; pinned = !!pin; bar.classList.add('tm-on');
    card = h('div', { class: 'tm-pop' + (pin ? ' pinned' : ''), role: 'tooltip', html });
    if (pin && onGo) { const b = h('button', { type: 'button', class: 'tm-pop-go' }, 'Open in the stepper ›'); b.onclick = (e) => { e.stopPropagation(); hide(); onGo(); }; card.append(b); }
    document.body.append(card);
    const r = bar.getBoundingClientRect(); const cw = card.offsetWidth, ch = card.offsetHeight; const vw = document.documentElement.clientWidth;
    const below = r.bottom + 6 + ch <= window.innerHeight || r.top - 6 - ch < 0;
    card.style.left = (Math.min(Math.max(8, r.left), vw - cw - 8) + window.scrollX) + 'px';
    card.style.top = ((below ? r.bottom + 6 : r.top - 6 - ch) + window.scrollY) + 'px';
  };
  document.addEventListener('pointerdown', (e) => { lastPointer = e.pointerType || 'mouse'; down = lastPointer === 'mouse' ? null : { el: e.target, at: Date.now() }; if (card && !card.contains(e.target) && !(owner && owner.contains(e.target))) hide(); }, true);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && card) hide(); });
  window.addEventListener('scroll', () => { if (card && !pinned && !owner?.contains(document.activeElement)) hide(); }, { passive: true });   // the card scrolls with the page; a focused box keeps it
  return { show, hide, later: (fn, ms) => { clearTimeout(t); t = setTimeout(fn, ms); }, get owner() { return owner; }, get pinned() { return pinned; }, get touch() { return lastPointer !== 'mouse'; }, tapped: (el) => !!down && el.contains(down.el) && Date.now() - down.at < 1500 };
})();
function trMapPopHtml(M, f) {
  const io = (k) => (f.fields && f.fields[k].length ? f.fields[k].map((fd) => fd.k + (fd.v ? ' = ' + fd.v : '')) : k === 'in' ? f.args.filter((a) => a.v).map((a) => a.k + ' = ' + a.v) : f.ret != null && f.ret !== '' ? ['return ' + f.ret] : []);
  const list = (xs) => xs.slice(0, 4).map((x) => `<li><code>${trEsc(trClip(x, 90))}</code></li>`).join('') + (xs.length > 4 ? `<li class="more">+ ${xs.length - 4} more in the stepper</li>` : '');
  const by = h('div', { html: trCalledBy(M, f) }).textContent; const ins = io('in'), outs = io('out');
  return `<div class="tm-pop-h"><code>${trEsc(M.fname(f))}</code><span class="tr-chip lane-${M.laneIdx(f.lane)}">${trEsc(f.lane)}${f.when ? ' · ' + trEsc(f.when) : ''}</span></div>`
    + (f.summary ? `<p>${trMd(f.summary)}</p>` : '')
    + `<dl><dt>Called by</dt><dd>${trEsc(trClip(by, 140))}</dd>${ins.length ? `<dt>In</dt><dd><ul>${list(ins)}</ul></dd>` : ''}${outs.length ? `<dt>Out</dt><dd><ul>${list(outs)}</ul></dd>` : ''}</dl>`;
}

/* ── the swimlane map: time runs down, one column per place; dashed boxes are calls still running ── */
function trMap(host, M, api, opts = {}) {
  const { T } = M; const deepBox = h('input', { type: 'checkbox' }); deepBox.checked = !!opts.deep;
  const tools = h('div', { class: 'tm-tools' }, h('span', { class: 'tm-hint' }, api ? 'Click a call to open it in the stepper below.' : 'Click a call for its card.'), h('span', { class: 'sp' }), h('label', null, deepBox, ' show nested calls'));
  const grid = h('div', { class: 'tm' }); const legend = h('div', { class: 'tm-legend' }); const det = h('div', { class: 'tm-det', hidden: '' });
  const box = h('div', { class: 'tm-box' }, tools, grid, legend, det);
  host.append(box);
  const vias = T.frames.filter((f) => f.viaFrame != null);
  let selected = api ? T.events[api.cur].frame : null;
  const compact = () => host.clientWidth < 520;
  const weight = T.lanes.map((l) => Math.min(24, Math.max(15, ...T.frames.filter((f) => f.lane === l && f.depth <= 1).map((f) => M.fname(f).length + f.depth * 2 + (M.tag(f) ? 4 : 0)))));
  function build() {
    const deep = deepBox.checked; const cmp = compact(); box.classList.toggle('compact', cmp);
    const shown = T.frames.filter((f) => deep || f.depth <= 1 || f.viaFrame != null);
    const shownSet = new Set(shown.map((f) => f.id));
    let row = 2, lastWhen = -1; const rowOf = {}; const items = [];
    if (cmp) grid.style.gridTemplateColumns = '1fr';
    else grid.style.gridTemplateColumns = `minmax(52px, 70px) ${weight.map((w) => `minmax(0, ${w}fr)`).join(' ')}`;
    if (!cmp) items.push('<div class="tm-corner" style="grid-row:1;grid-column:1"></div>' + T.lanes.map((l, k) => `<div class="tm-lh lane-${k}" style="grid-row:1;grid-column:${k + 2}">${trEsc(l)}</div>`).join(''));
    for (const f of shown) {
      if (f.whenIdx !== lastWhen) {
        const w = T.whens[f.whenIdx]; const n = shown.filter((g) => g.whenIdx === f.whenIdx).length; const cap = trWhenCaption(M, f.whenIdx); const li = M.laneIdx(w.lane);
        items.push(`<div class="tm-when lane-${li}" style="grid-row:${row} / span ${cmp ? 1 : n + (cap ? 1 : 0)};grid-column:${cmp ? '1' : '1 / -1'}"><span><b>${trEsc(w.lane)}</b> ${trEsc(w.when || '')}</span>${cmp && cap ? `<span class="tm-cap">${trMd(cap)}</span>` : ''}</div>`);
        if (!cmp && cap) { items.push(`<div class="tm-cap lane-${li}" style="grid-row:${row};grid-column:2 / -1" title="${trEsc(h('div', { html: trMd(cap) }).textContent)}">${trMd(cap)}</div>`); row++; }
        lastWhen = f.whenIdx; if (cmp) row++;
      }
      rowOf[f.id] = row; row++;
    }
    const lastRow = (f) => Math.max(rowOf[f.id], ...f.children.filter((c) => shownSet.has(c)).map((c) => lastRow(T.frames[c])));
    const viaN = new Map(vias.map((f, k) => [f.id, k + 1]));
    for (const f of shown) {
      const li = M.laneIdx(f.lane); const end = lastRow(f) + 1; const parent = end - rowOf[f.id] > 1; const tg = M.tag(f);
      const col = cmp ? '1' : String(li + 2); const indent = cmp ? f.depth * 14 : f.depth * 8;
      const head = `${viaN.has(f.id) ? `<span class="tm-vn" title="hand-off ${viaN.get(f.id)}">${viaN.get(f.id)}</span>` : ''}${tg ? `<span class="tag">${trEsc(tg)}</span>` : ''}<span class="nm">${trEsc(M.fname(f)).replace(/(?<=[A-Za-z0-9])([_.])(?=[A-Za-z0-9])/g, '$1<wbr>')}</span>`;
      const brief = trBrief(f); const desc = brief ? `<span class="tm-desc">${trMd(brief)}</span>` : '';
      // a parent box spans its callees' rows: a hidden copy of its head sizes its own first row, so the callees start below its text
      if (!cmp && parent) items.push(`<div class="tm-sz" aria-hidden="true" style="grid-column:${col};grid-row:${rowOf[f.id]};margin-left:${indent}px"><span class="tm-r1">${head}</span>${desc}</div>`);
      items.push(`<button type="button" class="tm-bar lane-${li}${parent ? ' parent' : ''}${f.viaFrame != null ? ' async' : ''}" data-f="${f.id}" style="grid-column:${col};grid-row:${rowOf[f.id]} / ${cmp ? rowOf[f.id] + 1 : end};margin-left:${indent}px" aria-label="${trEsc(M.fname(f) + (brief ? ': ' + h('div', { html: trMd(brief) }).textContent : ''))}"><span class="tm-r1">${head}</span>${desc}</button>`);
    }
    if (trMapPop.owner && grid.contains(trMapPop.owner)) trMapPop.hide();
    grid.innerHTML = items.join('') + '<svg class="tm-arrows" aria-hidden="true"></svg>';
    legend.innerHTML = vias.length ? `<div class="tm-lh2">Hand-offs with no direct caller</div>` + vias.map((f, k) => { const s = T.frames[f.viaFrame]; return `<div class="tm-li"><span class="tm-vn">${k + 1}</span><code>${trEsc(M.fname(s))}</code> → <code>${trEsc(M.fname(f))}</code> through <code>${trEsc(f.vialabel || 'a queue')}</code></div>`; }).join('') : '';
    fitRows(); mark(); requestAnimationFrame(arrows);
  }
  function fitRows() {   // a parent box's first row fits its own text, as laid out in the box itself
    for (const sz of grid.querySelectorAll('.tm-sz')) {
      const b = sz.nextElementSibling, r1 = b.querySelector('.tm-r1'), d = b.querySelector('.tm-desc');
      sz.style.minHeight = (r1.offsetHeight + (d ? d.offsetHeight + 2 : 0) + 11) + 'px';
    }
  }
  function arrows() {   // dashed hand-off arrows; a label goes where it hits no box, else only its number shows
    const svgEl = grid.querySelector('.tm-arrows'); if (!svgEl) return;
    fitRows();
    if (compact()) { svgEl.innerHTML = ''; return; }
    const z = grid.getBoundingClientRect(); const sc = z.width / (grid.offsetWidth || z.width) || 1;
    const rect = (r) => ({ l: (r.left - z.left) / sc, t: (r.top - z.top) / sc, r: (r.right - z.left) / sc, b: (r.bottom - z.top) / sc });
    const boxes = [...grid.querySelectorAll('.tm-bar')].map((b) => rect(b.getBoundingClientRect()));
    const within = (a, c) => a.l >= c.l - 1 && a.r <= c.r + 1 && a.t >= c.t - 1 && a.b <= c.b + 1;
    const cub = (P, t) => { const u = 1 - t; return [0, 1].map((i) => u * u * u * P[0][i] + 3 * u * u * t * P[1][i] + 3 * u * t * t * P[2][i] + t * t * t * P[3][i]); };
    // a route is a cubic P[0..3], optionally after a straight lead-in from P.lead to P[0] (the first half of t)
    const at = (P, t) => (!P.lead ? cub(P, t) : t < 0.5 ? [0, 1].map((i) => P.lead[i] + (P[0][i] - P.lead[i]) * t * 2) : cub(P, (t - 0.5) * 2));
    const crosses = (P, ra, rb) => boxes.filter((r) => !within(ra, r) && !within(rb, r) && Array.from({ length: 24 }, (_, i) => at(P, (i + 1) / 25)).some(([x, y]) => x > r.l + 1 && x < r.r - 1 && y > r.t + 1 && y < r.b - 1)).length;
    // each arrow leaves its source's bottom; when that path would cross another box it leaves the side facing its target instead
    const routes = vias.map((f) => {
      const a = grid.querySelector(`.tm-bar[data-f="${f.viaFrame}"]`), b = grid.querySelector(`.tm-bar[data-f="${f.id}"]`); if (!a || !b) return null;
      const ra = rect(a.getBoundingClientRect()), rb = rect(b.getBoundingClientRect());
      const x1 = ra.l + Math.min(ra.r - ra.l - 8, 30), y1 = ra.b, x2 = rb.l + Math.min(rb.r - rb.l - 8, 30), y2 = rb.t, my = (y1 + y2) / 2;
      const down = [[x1, y1], [x1, my], [x2, my], [x2, y2]]; const nd = crosses(down, ra, rb); if (!nd) return down;
      const cands = [[down, nd]];   // else: leave from the side facing the target, or drop down the source's column and swing across just above the target
      const ys = ra.t + Math.min(12, (ra.b - ra.t) / 2), sx = x2 > ra.r ? ra.r : x2 < ra.l ? ra.l : null;
      if (sx != null && y2 > ys + 20) { const side = [[sx, ys], [x2, ys], [x2, ys], [x2, y2]]; cands.push([side, crosses(side, ra, rb)]); }
      if (y2 > y1 + 40) { const hh = Math.min(46, y2 - y1), late = [[x1, y2 - hh], [x1, y2 - hh * 0.5], [x2, y2 - hh * 0.5], [x2, y2]]; late.lead = [x1, y1]; cands.push([late, crosses(late, ra, rb)]); }
      return cands.reduce((m, c) => (c[1] < m[1] ? c : m))[0];
    });
    const gw = grid.offsetWidth;
    for (const c of grid.querySelectorAll('.tm-cap')) {   // a caption an arrow would cross moves right of it if it fits there whole, else ends before it, else moves right cut short
      c.style.marginLeft = c.style.maxWidth = ''; const rc = rect(c.getBoundingClientRect()); let xl = Infinity, xr = -1;
      // xr is where the crossing arrow leaves the caption's row, even past the caption's own end, so a short caption moved right clears it
      for (const P of routes) if (P) { let hit = false, lx = Infinity, rx = -1; for (let t = 0; t <= 1; t += 0.02) { const [px, py] = at(P, t); if (py >= rc.t - 3 && py <= rc.b + 3 && px >= rc.l - 8) { rx = Math.max(rx, px); if (px <= rc.r + 8) { hit = true; lx = Math.min(lx, px); } } } if (hit) { xl = Math.min(xl, lx); xr = Math.max(xr, rx); } }
      if (xr < 0) continue;
      const full = c.scrollWidth + 8, right = gw - (xr + 12), left = xl - 12 - rc.l, shift = xr + 12 - rc.l;
      if (right >= full || (right >= 180 && right >= left)) { c.style.marginLeft = shift + 'px'; c.style.maxWidth = `calc(100% - ${shift}px)`; }
      else if (left >= 120) c.style.maxWidth = left + 'px';
    }
    const bars = [...grid.querySelectorAll('.tm-bar, .tm-cap, .tm-when > span')].map((b) => rect(b.getBoundingClientRect()));
    const taken = [];
    let out = '<defs><marker id="tm-ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="tm-head"/></marker></defs>';
    const pts = routes.filter(Boolean).flatMap((P) => Array.from({ length: 41 }, (_, i) => at(P, i / 40)));   // a label sits on no arrow's path
    const hits = (bx) => bars.concat(taken).some((r) => !(bx.r < r.l || bx.l > r.r || bx.b < r.t || bx.t > r.b)) || (bx.r - bx.l > 20 && pts.some(([x, y]) => x > bx.l + 1 && x < bx.r - 1 && y > bx.t + 1 && y < bx.b - 1));
    const order = Array.from({ length: 19 }, (_, i) => 0.5 + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 0.05);
    vias.forEach((f, k) => {
      const P = routes[k]; if (!P) return;
      out += `<path class="tm-arrow" d="M${P.lead ? P.lead.join(',') + ' L' : ''}${P[0][0]},${P[0][1]} C${P[1][0]},${P[1][1]} ${P[2][0]},${P[2][1]} ${P[3][0]},${P[3][1] - 1}" marker-end="url(#tm-ah)"/>`;
      const label = f.vialabel || ''; const w = label.length * 6.4 + 22, hgt = 16; const n = k + 1;
      let placed = null;
      for (const t of order) {   // points on the curve from its middle out, label to the right, then to the left
        const [px, py] = at(P, t);
        for (const bx of [{ l: px + 6, t: py - hgt / 2, r: px + 6 + w, b: py + hgt / 2 }, { l: px - 6 - w, t: py - hgt / 2, r: px - 6, b: py + hgt / 2 }]) { if (bx.l >= 0 && bx.r <= z.width / sc && !hits(bx)) { placed = bx; break; } }
        if (placed) break;
      }
      if (placed) { taken.push(placed); out += `<g class="tm-lbl"><rect x="${placed.l}" y="${placed.t}" width="${w}" height="${hgt}" rx="8"/><circle cx="${placed.l + 8}" cy="${placed.t + 8}" r="6"/><text class="n" x="${placed.l + 8}" y="${placed.t + 11.5}">${n}</text><text x="${placed.l + 18}" y="${placed.t + 12}">${trEsc(label)}</text></g>`; return; }
      let [cx, cy] = at(P, 0.5);   // only the number: the first point where its dot hits no box or caption
      for (const t of order) { const [px, py] = at(P, t); const bx = { l: px - 8, t: py - 8, r: px + 8, b: py + 8 }; if (!hits(bx)) { cx = px; cy = py; taken.push(bx); break; } }
      out += `<g class="tm-lbl only"><circle cx="${cx}" cy="${cy}" r="7"/><text class="n" x="${cx}" y="${cy + 3.5}">${n}</text></g>`;
    });
    svgEl.innerHTML = out;
  }
  function mark(fid) {
    if (fid !== undefined) selected = fid;
    let cur = selected;   // the deepest shown ancestor of the current call
    while (cur != null && !grid.querySelector(`.tm-bar[data-f="${cur}"]`)) cur = T.frames[cur].parent;
    grid.querySelectorAll('.tm-bar').forEach((b) => { const on = +b.dataset.f === cur; b.classList.toggle('sel', on); if (on) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); });
  }
  function detail(fid) {   // without a stepper: the call's card under the map
    const f = T.frames[fid]; det.hidden = false;
    det.innerHTML = `<div class="tr-kind"><span class="k">${trEsc(M.fname(f))}</span><span class="tr-chip lane-${M.laneIdx(f.lane)}">${trEsc(f.lane)}${f.when ? ' · ' + trEsc(f.when) : ''}</span></div><div class="tr-sig">${trSig(M, f)}</div><dl class="tr-kv tr-card"><dt>Called by</dt><dd>${trCalledBy(M, f)}</dd>${f.summary ? `<dt>Does</dt><dd>${trMd(f.summary)}</dd>` : ''}${f.fields && f.fields.in.length ? `<dt>Inputs</dt><dd>${trFields(f.fields.in)}</dd>` : ''}${f.fields && f.fields.out.length ? `<dt>Outputs</dt><dd>${trFields(f.fields.out)}</dd>` : ''}${f.ret != null ? `<dt>Returns</dt><dd><code>${trEsc(f.ret)}</code></dd>` : ''}${f.see ? `<dt>Read</dt><dd>${trMd(f.see)}</dd>` : ''}</dl>`
      + (f.file ? `<div class="tr-codehead"><span><b>${trEsc(trShortFile(f.file))}</b>${trGh(f.file, f.range && f.range[0], f.range && f.range[1])}</span></div><div class="tr-cv">${trRenderCode(M, f, { hl: f.steps.flatMap((s) => T.events[s].lines || []) })}</div>` : '');
  }
  const open = (fid) => {
    if (api) { api.goFrame(fid); const r = api.root.getBoundingClientRect(); if (r.top < 0 || r.top > window.innerHeight * 0.6) api.root.scrollIntoView({ block: 'start' }); }
    else { mark(fid); detail(fid); }
  };
  grid.addEventListener('click', (ev) => {
    const b = ev.target.closest('.tm-bar'); if (!b) return; const fid = +b.dataset.f;
    if (trMapPop.tapped(b) && !(trMapPop.owner === b && trMapPop.pinned)) { trMapPop.show(b, trMapPopHtml(M, T.frames[fid]), true, () => open(fid)); return; }   // first tap: what the call does
    trMapPop.hide(); open(fid);
  });
  grid.addEventListener('pointerover', (ev) => { if (ev.pointerType !== 'mouse') return; const b = ev.target.closest('.tm-bar'); if (!b || trMapPop.owner === b || trMapPop.pinned) return; trMapPop.later(() => trMapPop.show(b, trMapPopHtml(M, T.frames[+b.dataset.f]), false), 220); });
  grid.addEventListener('pointerout', (ev) => { if (ev.pointerType !== 'mouse' || trMapPop.pinned) return; const b = ev.target.closest('.tm-bar'); if (b && !b.contains(ev.relatedTarget)) trMapPop.later(trMapPop.hide, 100); });
  grid.addEventListener('focusin', (ev) => { const b = ev.target.closest('.tm-bar'); if (b && !trMapPop.touch && b.matches(':focus-visible')) trMapPop.show(b, trMapPopHtml(M, T.frames[+b.dataset.f]), false); });
  grid.addEventListener('focusout', (ev) => { if (ev.target.closest('.tm-bar') && !trMapPop.pinned) trMapPop.later(trMapPop.hide, 100); });
  deepBox.onchange = build;
  let lw = 0; const ro = new ResizeObserver(() => { const w = host.clientWidth; if (w && Math.abs(w - lw) > 1) { const was = box.classList.contains('compact'); lw = w; if (was !== compact()) build(); else arrows(); } }); ro.observe(host);
  if (api) api.onChange((i) => mark(T.events[i].frame));
  build();
  if (api && api.addMap) api.addMap({ host, mark, selected: () => grid.querySelector('.tm-bar.sel') });
  return { build, arrows, mark, count: () => grid.querySelectorAll('.tm-bar').length, click: (fid) => grid.querySelector(`.tm-bar[data-f="${fid}"]`)?.click() };
}

define('doc-trace', (el) => {
  const M = trModel(el); el._trModel = M; const view = el.getAttribute('view') || 'stepper';
  own(el, 'script').forEach((s) => s.remove());
  const errs = [...M.T.errors]; if (M.C.bad) errs.push('embedded code is not valid JSON: ' + M.C.bad);
  if (!['stepper', 'timeline', 'both'].includes(view)) errs.push(`view="${view}" — use stepper, timeline or both`);
  errBox(el, errs, 'doc-trace'); if (!M.T.frames.length) return;
  el.classList.add('tr-' + view);
  if (M.T.title || M.T.example) el.append(h('div', { class: 'tr-head' }, M.T.title ? h('div', { class: 'tr-h', html: trMd(M.T.title) }) : null, M.T.example ? h('div', { class: 'tr-ex', html: '<b>Example</b> ' + trMd(M.T.example) }) : null));
  let api = null;
  if (view !== 'timeline') { api = trStepper(el, M); }
  if (view !== 'stepper') { const mh = h('div', { class: 'tm-host' }); el.append(mh); el._tmap = trMap(mh, M, api, { deep: el.hasAttribute('deep') }); }
  if (api) { el.append(api.anchors, api.root, api.printOut); el._trace = { count: api.nav.length, go: (k) => api.go(api.nav[Math.max(0, Math.min(api.nav.length - 1, k))], true), goCall: (s) => { const f = api.findCall(s); if (f) api.goFrame(f.id); return !!f; }, get pos() { return api.nav.indexOf(api.cur); }, api }; if (el.id) TR[el.id] = api; }
  else Object.keys(M.T.anchors).forEach((a) => el.prepend(h('span', { id: a, class: 'tr-anchor' })));
  if (el.getAttribute('caption')) el.append(h('div', { class: 'fig-cap', html: capHtml(el.getAttribute('caption')) }));
  // deep link on load: an anchor id, or #<trace id>
  const hid = decodeURIComponent(location.hash.slice(1)); if (api && M.T.anchors[hid] != null) api.goFrame(M.T.anchors[hid]);
});
define('doc-trace-map', (el) => {
  const tid = el.getAttribute('for'); const t = tid && document.getElementById(tid);
  if (!t || t.tagName !== 'DOC-TRACE') { errBox(el, [`for="${tid || ''}" names no <doc-trace>`], 'doc-trace-map'); return; }
  const api = TR[tid]; const M = api ? api.M : t._trModel;
  if (!M) { errBox(el, [`<doc-trace id="${tid}"> has not been drawn yet`], 'doc-trace-map'); return; }
  const mh = h('div', { class: 'tm-host' }); el.append(mh); el._tmap = trMap(mh, M, api, { deep: el.hasAttribute('deep') });
  if (el.getAttribute('caption')) el.append(h('div', { class: 'fig-cap', html: capHtml(el.getAttribute('caption')) }));
});
// links into a trace: href="#anchor" (an anchor= id) or href="#trace-id" data-call="name[:n]"
function trFollow(a) {
  const hid = decodeURIComponent((a.getAttribute('href') || '').replace(/^.*#/, ''));
  const call = a.getAttribute('data-call');
  if (call) { const t = document.getElementById(hid); const api = t && TR[t.id]; const f = api && api.findCall(call); if (f) { api.goFrame(f.id); return true; } return false; }
  for (const api of Object.values(TR)) if (api.M.T.anchors[hid] != null) { api.goFrame(api.M.T.anchors[hid]); return true; }
  return false;
}
document.addEventListener('click', (e) => { const a = e.target.closest?.('a[href*="#"]'); if (!a) return; const href = a.getAttribute('href'); if (!href.startsWith('#') || !trFollow(a) || !a.hasAttribute('data-call')) return;
  // a data-call link names the trace element; with view="both" its map comes first, so show the stepper instead
  const t = document.getElementById(decodeURIComponent(href.slice(1))); const api = t && TR[t.id];
  if (api && t.classList.contains('tr-both')) { e.preventDefault(); if (location.hash !== href) history.pushState(null, '', href); api.anchors.scrollIntoView(); } });
window.addEventListener('hashchange', () => { const hid = decodeURIComponent(location.hash.slice(1)); for (const api of Object.values(TR)) if (api.M.T.anchors[hid] != null) api.goFrame(api.M.T.anchors[hid]); });

})();
