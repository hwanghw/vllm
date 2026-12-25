#!/usr/bin/env python3
"""termcards: add a hover card at every termcheck finding, and a glossary entry for each term a page uses.

Usage: ~/venv/bin/python termcards.py [--write] [--ctx] [page ...]      default: all pages, dry run
Card text: the page's own card for that term if it has one, else acronyms.py. Existing cards are never changed.
Pages that a generator writes completely (GENERATED) get the same edits in the generator's fragment files; run the
generator afterwards. Generated blocks of the other pages are skipped (see termcheck.GEN)."""
import html, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import termcheck as tc
from acronyms import C

B = Path("/home/wangh/.cache/html-design-tools/codedocs-build")
RB = (B / "rebuild-all.sh").read_text()
NAMES = dict(re.findall(r"\[([\w.-]+)\]=([\w.-]+)", RB))
GLOSS_BASIC = {"KV", "HBM", "MLP", "FP8", "BF16", "TTFT", "ITL", "TPOT", "FA", "FLOP"}  # basic terms worth a glossary line; GPU and benchmark names are not
GENERATED = {"cuda-07-demo-code-walk": "demo-walk/src/*.html", "cuda-08-example-slides": "slides08/gen/*.html",
             "flash-attention-slides": "attn-slides/flash/*.html", "native-attention-slides": "attn-slides/native/*.html"}
ATT = re.compile(r"^(attention-tutorial|attention-backends|flashinfer-in-vllm|triton-attn-in-vllm|.*-attention-slides|flash-attention-in-vllm|flashattention-.*|pagedattention-.*|vllm-blog-.*|radixattention-.*|fa4-.*)$")
CARD = re.compile(r'<span class="tip"(?![^>]*data-)[^>]*>([^<]*)<template>(\s*<h5>([^<]*)</h5>[\s\S]*?)</template>')


def folder(p):
    p = p.removesuffix("_legacy")
    for rx, d in ((r"cuda-", "cuda-tutorial"), (r"cute-", "cute-tutorial"), (r"rubin-", "rubin-sm107"), (r"qwen(?!-arch)", "qwen3-from-zero"),
                  (r"flashinfer-(?!in-vllm)", "flashinfer-tutorial"), (r"arch-overview", "arch-overview-tutorial"), (r"README$", "")):
        if re.match(rx, p):
            return d
    return "attention-tutorial" if ATT.match(p) else "vllm-inference"


def outname(p):
    return outname(p[:-7]) + "_legacy" if p.endswith("_legacy") else NAMES.get(p, p)


def href(frm, target):
    p, a = target.split("#")
    if p == frm:
        return "#" + a
    d = folder(p)
    pre = "" if d == folder(frm) else (f"{d}/" if frm == "README" else f"../{d}/")
    return f"{pre}{outname(p)}.html#{a}"


def shared(name, page):
    t, b, g = C[name]
    return f"<h5>{t}</h5><p>{b}</p>" + (f'<p class="tip-more"><a href="{href(page, g)}">More ›</a></p>' if g else "")


def own_cards(s):
    out = {}
    for m in CARD.finditer(s):
        vis, inner, title = html.unescape(m.group(1)).strip(), m.group(2).strip(), html.unescape(m.group(3)).strip()
        for k in {vis, vis.rstrip("s")}:
            if re.match(rf"{re.escape(k)}(?: \(|$)", title, re.I) or re.search(rf"\({re.escape(k)}\)$", title):
                out.setdefault(k.lower(), inner)
    return out


def glossary(s, page):
    m = re.search(r'<dl class="glossary[^"]*">([\s\S]*?)</dl>', s)
    if not m:
        return s, []
    dts = [html.unescape(re.sub(r"<[^>]+>", "", x)).strip() for x in re.findall(r"<dt\b[^>]*>([\s\S]*?)</dt>", m.group(1))]
    have = lambda t: any(re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"s?(?![A-Za-z0-9])", d, re.I) for d in dts)
    add, seen = [], set()
    for i, txt, name, sec, title, allowed in tc.findings(s, covered_too=True, page=page):
        if allowed or name not in C or (name in tc.BASIC and name not in GLOSS_BASIC):
            continue
        t, b, _ = C[name]
        short = re.sub(r"\s*\(.*$", "", t)
        if t in seen or have(name) or have(short) or have(html.unescape(t)):
            continue
        seen.add(t)
        add.append(f"<dt>{t}</dt><dd>{b}</dd>")
    add.sort(key=str.lower)
    if add:
        e = m.end() - len("</dl>")
        s = s[:e] + "\n".join(add) + "\n" + s[e:]
    return s, add


def main():
    write, ctx = "--write" in sys.argv, "--ctx" in sys.argv
    pages = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(f.name[:-9] for f in tc.SRC.glob("*.src.html"))
    total = gl = 0
    for p in pages:
        f = tc.SRC / f"{p}.src.html"
        s = f.read_text()
        own, edits, taken = own_cards(s), [], []
        for i, txt, name, sec, title, allowed in tc.findings(s, page=p):
            if allowed or any(a < i + len(txt) and i < b for a, b in taken):
                continue
            inner = own.get(name.lower()) or (shared(name, p) if name in C else None)
            if inner is None:
                print(f"  MISS {p}: {name}")
                continue
            taken.append((i, i + len(txt)))
            edits.append((i, txt, f'<span class="tip">{txt}<template>{inner}</template></span>'))
            if ctx:
                print(f"  {p} s{sec} {name}:", re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", re.sub(r"<template>[\s\S]*?</template>", "", s[max(0, i - 400):i + 40])))[-90:])
        if p in GENERATED:
            frags = {q: q.read_text() for q in sorted(B.glob(GENERATED[p]))}
            n = 0
            for i, txt, new in edits:
                for w in (90, 60, 40, 25):
                    key = s[max(0, i - w):i + len(txt) + w]
                    hit = [q for q, t in frags.items() if t.count(key) == 1]
                    if len(hit) == 1 and sum(t.count(key) for t in frags.values()) == 1:
                        q, k = hit[0], len(s[max(0, i - w):i])
                        frags[q] = frags[q].replace(key, key[:k] + new + key[k + len(txt):])
                        n += 1
                        break
                else:
                    print(f"  NOT IN A FRAGMENT {p}: {txt} :: {re.sub('<[^>]*>', '', s[max(0, i - 80):i + 40])!r}")
            if write:
                for q, t in frags.items():
                    if t != q.read_text():
                        q.write_text(t)
            total += n
            print(f"== {p}: {n} cards (fragments)")
            continue
        for i, txt, new in sorted(edits, reverse=True):
            s = s[:i] + new + s[i + len(txt):]
        s, add = glossary(s, p)
        total += len(edits); gl += len(add)
        if edits or add:
            print(f"== {p}: {len(edits)} cards, {len(add)} glossary entries")
            if write:
                f.write_text(s)
    print(f"TOTAL {total} cards, {gl} glossary entries{'' if write else ' (dry run)'}")


if __name__ == "__main__":
    main()
