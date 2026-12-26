#!/usr/bin/env python3
"""termcheck: list terms whose first prose use in an h2 section has no hover card or link.

Usage: ~/venv/bin/python termcheck.py [page ...] [--all] [--ctx]
  page   _src basename (fa4-code-1-overview) or path; default = every page.
  --all  also print allow-listed hits (to audit the allow-list).
  --ctx  print 60 characters of context around each finding.
Exit code 1 if anything is reported.

Term list: every acronym-like token (2+ characters of [A-Z0-9] with at least one capital letter,
optional plural "s", e.g. CTA, CTAs, E8K, BF16, SM100) plus the JARGON patterns below.

Section: the text from one <h2> to the next (section 0 = overview before the first h2).
Prose = the page minus the regions the terms applier (codedocs/_src/terms/apply.cjs) never touches:
title, script, style, pre, svg, template (tip card bodies), headings, header, nav, glossary dl,
walk-vars, read-path, the refs block, select, figure, legends/keys, table.alias and the
doc-* custom blocks (code, anim, flow, seq, calls, tree, ...), whose text is code, labels or trace data.
A use is covered when it sits in the visible text of a span.tip, inside an <a>, or inside a <dfn>.
Uses inside <code> are code identifiers and are skipped (the next prose use counts as first use).

ALLOW (documented): tokens that are not terms a reader needs explained -
  * series and page labels (08, 8A-8E, 03A), which are links in the nav and read-path;
  * units (KB, MB, GB, TB, KiB, MiB, GiB, MHz, GHz, B/s);
  * universally known words: GPU, CPU, API, CUDA, NVIDIA, PyTorch, OK, ID, PR (PR numbers are links);
  * roman/ordinal noise: I, II, III, IV;
  * example-local labels defined in the page's own example or trace: R0-R9 (D3 requests),
    K0-K63 / V0-V63 (key and value blocks), WG0/WG1 (warpgroup labels), H/L (Q tiles);
  * numbers with a unit or size suffix (8K, 64K, 180GB, 1000W), math like 2N, NOTE [..] comment titles,
    the site's ELI5 tag;
  * names inside compound names that are allowed as a whole: DeepSeek-V3, GPT-.., GLM-.., RTX 5070 Ti,
    "B100 180GB SXM6 (1000W)" (the paper's own wording).
Sections titled Glossary, References or Read the code are exempt: they define or list terms.

Site-wide additions (2026-12-25):
  * BASIC terms need a card once per page, not once per h2: number formats, GPU models, FLOP units, everyday
    cache words and benchmark names. Repeating them in every section only adds dotted underlines.
    The same holds for a term that stands in the page's own <h1>, and for the shapes TP2, PP4, MTP3 (the card is TP, PP, MTP).
  * PLAIN words a reader of these pages knows (JSON, HTTP, RAM, AWS, README, ...), and names of companies and models.
  * CAPS are labels, not terms: enum values, words printed by a tool or a table (PASS, FULL, WRITE), stressed words (NOT).
  * labels of a page's own example, walk or table: a letter plus digits (A1, G3, T2, E12), hex block hashes;
    sizes and model-size suffixes (1M, 235B, 4M, A3B, 15T).
  * KNOWN_ON: words the pages of a series teach or assume (SM and CUTLASS in the CUDA and CuTe tutorials).
  * generated blocks (<!-- gen:x -->) are rewritten by their generators at build time and are skipped, as are buttons and
    summaries, where a card would get in the way of the click.
"""
import re, sys, html
from pathlib import Path

SRC = Path("/home/wangh/src/myvllm/codedocs/_src")

JARGON = {  # canonical name -> regex (matched on prose text, word-bounded)
    "work tile": r"work[ -]tiles?", "phase bit": r"phase bits?", "varlen": r"varlen",
    "swizzle": r"swizzl(?:e|es|ed|ing)", "warpgroup": r"warp ?groups?", "mbarrier": r"mbarriers?",
    "tcgen05": r"tcgen05(?:\.\w+)?", "2-CTA": r"2-CTA", "split-KV": r"split[- ]KV",
    "pack-GQA": r"pack(?:ed)?[- ]?GQA", "paged KV": r"paged[- ]KV", "cp.async": r"cp\.async",
    "persistent kernel": r"persistent (?:kernel|scheduler|CTA)s?", "ping-pong": r"ping-pong",
    "ex2": r"ex2", "CuTe DSL": r"CuTe[- ]DSL", "swap-AB": r"swap[- ]?AB", "IO-aware": r"IO-aware(?:ness)?",
    "SS/TS MMA": r"(?:SS|TS)[- ]MMA",
}
ALLOW = {"GPU", "GPUs", "CPU", "API", "CUDA", "NVIDIA", "OK", "ID", "IDs", "PR", "PRs", "I", "II", "III",
         "IV", "KB", "MB", "GB", "TB", "KiB", "MiB", "GiB", "MHz", "GHz", "H", "L"}
ALLOW_RE = re.compile(r"^(?:\d{2}[A-Ea-e]?|\d[A-E]|R\d|[KV]\d{1,2}|WG\d|\d+(?:K|GB|W)|2N|NOTE|ELI5)$")
SWALLOW = [r"DeepSeek-V\d+(?:\.\d+)?", r"GPT-[\w.]+", r"GLM-[\w.]+", r"RTX \d+(?: Ti)?(?: Laptop)?",
           r"B100 180GB SXM6 \(1000W\)",
           r"QK[- ][Nn]orm\w*", r"L2[- ]normali[sz]\w*", r"relative L2", r"AA(?=-)", r"R-SWA", r"Qwen[\w.-]+", r"[\w.]+-VL\b[\w-]*"]
BASIC = set("""KV A100 H100 H200 H20 B200 B300 GB200 GB300 GB10 A10G A800 H800 L40S SXM SXM4 SXM5 NVL72
  FP8 FP4 FP16 FP32 FP64 BF16 INT4 INT8 FLOP GFLOP TFLOP PFLOP MFLOP TFLOPS MLP FFN HBM DRAM L1 L2 LRU FIFO LIFO EOS HF
  GSM8K MMLU MMMLU MGSM GPQA AIME AIME24 AIME25 HMMT25 BFCL TAU1 TAU2 SWE HLE RULER MRCR AA LCR BBH MATH INCLUDE
  SM80 SM90 SM100 SM103 SM107 SM110 SM120 SM121 TTFT TPOT ITL CUTLASS PTX SASS XOR RMS FA1 FA2 FA3 FA4 FA AITER TGI UMBP""".split())
PLAIN = set("""AI AMD IBM AWS JSON HTTP HTML XML YAML PDF URL UUID UTC USD RMB ASCII RGB TCP OS RAM SSD VRAM OOM CI CLI LLM LM GPT RTX
  PRO DGX HGX AGX WSL WSL2 README TODO RFC MP S3 NFS BSD POSIX CC SOSP ICLR LMSYS LMQL MLC TVM LLVM OCP BLOOM MPT OPT BERT GLM HY
  ZAYA MIMIC SARATHI DDN WDC HRM OAI VR AV ARM IEEE SLURM IBM XPU NPU TPU TDX NVML NVCC WAITING APEX MPS NVSHMEM IMEX
  M2N MI300 MI325X MI355X L5 W2 MI350X GH200 LPDDR5X HBM3 NVL NVL4 9955HX R610 R620 3FS GA SOL FMHA GT SERDES SPEED""".split())
CAPS = set("""PASS FAIL FULL READ WRITE HIT MISS READY RETRY NONE ANY STREAM COMPUTE SANITIZER RACECHECK SUMMARY ERROR REG STACK SHARED
  LOCAL CONSTANT TEXTURE SURFACE SAMPLER ARCH OFF INTERNAL FABRIC AFTER ARCHITECTURE WHILE SUM OR AND WRONG POWER PAD IF DO DOES NOT
  LAST MEAN CLS OBJ FS GEMM2 IINCLUDE SHFL UTMALDG MNK TV BK LBO SBO LBHNC BLHNC MX MXFP NV CDF EF IHC SS RS WG DPX TF32
  ROUTER LAB""".split())
LABEL_RE = re.compile(r"^(?:[A-IMO-TX]\d{1,2}|(?=.*\d)[0-9A-F]{2,3}|A\d+B|\d+(?:M|B|T|X|G|KB)|1[0-9][A-F]|(?:TP|PP|DP|EP|TEP|DEP|PCP|DCP|MTP|EAGLE)\d+"
                      r"|SM(?:70|75|86|89|101|110)|M\d|X\d+|FP6|UE5M3|Q\d|V100)$")
NOT_LABEL = {"H20", "L1", "L2", "FP4"}
KNOWN_ON = [(re.compile(r"^qwen3-dense-vs-moe$"), {"MMLU", "GPQA", "AIME", "AIME24", "RULER"}),  # its §8 defines them in a table
            (re.compile(r"^(cuda|cute)-"), {"SM", "warpgroup", "CuTe DSL", "CTA", "MMA"} | {"PTX", "SASS"}),
            (re.compile(r"^flashinfer|^attention-backends"), {"FLASHINFER"}), (re.compile(r"^triton|^attention-backends"), {"TRITON"})]
GEN = r"<!-- ?gen:([\w-]+)(?::start)? ?-->[\s\S]*?<!-- ?(?:/gen:\1|gen:\1:end) ?-->"
EXEMPT = ("Glossary", "References", "Read the code", "How to read the paper", "How to read the blog")

SKIP = [r"<title\b[\s\S]*?</title>", r"<script\b[\s\S]*?</script>", r"<style\b[\s\S]*?</style>",
        r"<pre\b[\s\S]*?</pre>", r"<svg\b[\s\S]*?</svg>", r"<template\b[\s\S]*?</template>",
        r"<(h[1-6])\b[\s\S]*?</\1>", r"<header\b[\s\S]*?</header>", r"<nav\b[\s\S]*?</nav>",
        r'<dl class="glossary">[\s\S]*?</dl>', r'<div class="walk-vars">[\s\S]*?</div>',
        r'<ol class="read-path">[\s\S]*?</ol>', r"<select\b[\s\S]*?</select>", r"<figure\b[\s\S]*?</figure>",
        r'<table class="alias[\s\S]*?</table>',
        r'<(div|span|ul|ol|p)(?=[\s>])[^>]*class="[^"]*\b(flow-legend|fl-legend|fl-item|bp-legend|[\w-]*-key|legend|tok-row)\b[^"]*"[^>]*>[\s\S]*?</\1>',
        r"<(doc-(?:code|flow|trace-map|trace|anim|seq|class|machine|schema|calls|tree))(?=[\s>])[\s\S]*?</\1>",
        r"<(button|summary)\b[\s\S]*?</\1>", GEN, r"<!--[\s\S]*?-->"]
TOKEN = re.compile(r"(?<![A-Za-z0-9_.#/&])([A-Za-z0-9]+)(?![A-Za-z0-9_])")


def regions(s, pats):
    out = []
    for p in pats:
        out += [(m.start(), m.end()) for m in re.finditer(p, s)]
    out.sort()
    return out


def inside(rs, i):
    return any(a <= i < b for a, b in rs)


def acronym(tok):
    base = tok[:-1] if len(tok) > 2 and tok.endswith("s") else tok
    if len(base) < 2 or not re.fullmatch(r"[A-Z0-9]+", base) or not re.search(r"[A-Z]", base):
        return None
    return base


def findings(s, covered_too=False, page=""):
    """[(pos, matched text, canonical term, section index, section title, allowed)] for one page text."""
    skip = regions(s, SKIP)
    refs_a = s.find("═ refs")
    if refs_a > 0:
        refs_b = s.find("<!-- ═", refs_a + 10)
        if refs_b > 0:
            skip.append((refs_a, refs_b))
    tags = regions(s, [r"<[^>]+>"])
    code = regions(s, [r"<code\b[^>]*>[\s\S]*?</code>"])
    covered = regions(s, [r'<span class="tip"[^>]*>[\s\S]*?(?=<template>)', r"<a\b[\s\S]*?</a>",
                          r"<dfn\b[\s\S]*?</dfn>"])
    h2s = [m.start() for m in re.finditer(r"<h2\b", s)]
    titles = [html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
              for m in re.finditer(r"<h2\b[^>]*>([\s\S]*?)</h2>", s)]
    body = s.find("</header>")
    def section(i):
        k = sum(1 for h in h2s if h <= i)
        return k
    hits = []  # (pos, canonical)
    for m in TOKEN.finditer(s):
        a = acronym(m.group(1))
        if a:
            hits.append((m.start(), a, m.group(0)))
    for name, pat in JARGON.items():
        for m in re.finditer(r"(?<![A-Za-z0-9_])" + pat + r"(?![A-Za-z0-9_])", s, re.I if name not in ("2-CTA",) else 0):
            hits.append((m.start(), name, m.group(0)))
    spans = [(m.start(), m.end()) for p in SWALLOW for m in re.finditer(p, s)]
    jspans = [(i, i + len(t)) for i, n, t in hits if n in JARGON]
    hits = [h for h in hits if not any(a <= h[0] < b for a, b in spans)
            and (h[1] in JARGON or not any(a <= h[0] < b for a, b in jspans))]
    hits.sort()
    first = {}
    for i, name, txt in hits:
        if i < body or inside(skip, i) or inside(tags, i) or inside(code, i):
            continue
        sec = section(i)
        if sec and titles[sec - 1].startswith(EXEMPT):
            continue
        key = (sec, name)
        if key not in first:
            first[key] = (i, txt)
    out = []
    h1 = re.search(r"<h1\b[^>]*>([\s\S]*?)</h1>", s)
    basic = BASIC | {n for n in {k[1] for k in first} if h1 and re.search(rf"\b{re.escape(n)}\b", h1.group(1))}
    if page == "README":  # a list of links: one card per page is enough
        basic = {k[1] for k in first}
    known = PLAIN | CAPS | set().union(*[w for rx, w in KNOWN_ON if rx.search(page)])
    met = set()
    for (sec, name), (i, txt) in sorted(first.items(), key=lambda kv: kv[1][0]):
        if name in basic:
            if name in met and not covered_too:
                continue
            met.add(name)
        if covered_too or not inside(covered, i):
            out.append((i, txt, name, sec, "overview" if sec == 0 else titles[sec - 1][:50],
                        bool(name in ALLOW or name in known or ALLOW_RE.match(name) or (LABEL_RE.match(name) and name not in NOT_LABEL))))
    return out


def check(path, show_all=False, ctx=False):
    s = path.read_text()
    out = []
    for i, txt, name, sec, title, allowed in findings(s, page=path.name[:-9]):
        if allowed and not show_all:
            continue
        line = s.count("\n", 0, i) + 1
        c = ""
        if ctx:
            c = " :: " + re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s[max(0, i - 60):i + 40]))
        out.append(f"  s{sec} [{title}] L{line}: {name}{' (allow)' if allowed else ''}{c}")
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pages = args or sorted(f.name[:-9] for f in SRC.glob("*.src.html"))
    total = 0
    for p in pages:
        path = Path(p) if p.endswith(".html") else SRC / f"{p}.src.html"
        if not path.exists():
            print(f"== {p}: (missing)")
            continue
        out = check(path, "--all" in sys.argv, "--ctx" in sys.argv)
        n = sum(1 for o in out if "(allow)" not in o)
        total += n
        print(f"== {path.name}: {n}")
        print("\n".join(out)) if out else None
    print(f"TOTAL {total}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
