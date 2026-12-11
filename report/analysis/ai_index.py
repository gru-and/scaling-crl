"""Sentence index of the report with the latest AI-detector result per sentence.

Reads the section files in the order of main.tex, splits the prose into sentences
and matches each one against the scan log ai_check/scans.csv (one row per sentence
per scan; append new scans there, never edit old rows). Writes
ai_check/sentence_index.csv and prints a per-section summary.

A sentence counts as scanned only if its current text matches a logged sentence
(fuzzy, ignoring math and punctuation). After a rewrite it shows up as
'not_scanned' again until it is checked.

Usage:  python analysis/ai_index.py
"""
import csv
import re
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "ai_check" / "scans.csv"
OUT = ROOT / "ai_check" / "sentence_index.csv"
SKIP = {"declaration"}
MATCH = 0.85


def section_files():
    main = (ROOT / "main.tex").read_text(encoding="utf-8")
    for name in re.findall(r"\\input\{sections/([^}]+)\}", main):
        if name in SKIP:
            continue
        yield name
        sub = (ROOT / "sections" / f"{name}.tex").read_text(encoding="utf-8")
        for inner in re.findall(r"\\input\{sections/([^}]+)\}", sub):
            yield inner


BREAK = "\n\n"


def prose(tex):
    """LaTeX -> plain prose blocks; equations, environments and headings end a block."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{(table|figure|tabular|equation|align)\*?\}.*?\\end\{\1\*?\}", BREAK, tex, flags=re.S)
    tex = re.sub(r"\\\[.*?\\\]", BREAK, tex, flags=re.S)
    tex = re.sub(r"\\(sub)*section\*?\{[^}]*\}|\\label\{[^}]*\}|\\input\{[^}]*\}", BREAK, tex)
    tex = re.sub(r"\\paragraph\{([^}]*)\}", BREAK, tex)
    tex = re.sub(r"\\(begin|end)\{[^}]*\}|\\noindent\b", " ", tex)
    tex = re.sub(r"\\[cC]ref\{[^}]*\}", "REF", tex)
    tex = re.sub(r"~?\\cite[pt]?\{[^}]*\}", "", tex)
    tex = re.sub(r"\\(emph|textit|textbf|texttt)\{([^}]*)\}", r"\2", tex)
    tex = tex.replace("\\,", " ").replace("~", " ").replace("--", "-").replace("\\%", "%")
    tex = tex.replace("i.e.\\ ", "i.e. ").replace("e.g.\\ ", "e.g. ").replace("\\_", "_")
    tex = re.sub(r"\\(vspace|hspace)\*?\{[^}]*\}", " ", tex)
    blocks = re.split(r"\n\s*\n", tex)
    return [b for b in (re.sub(r"\s+", " ", b).strip() for b in blocks) if b]


def sentences(blocks):
    parts = []
    for text in blocks:
        protected = re.sub(r"\b(i\.e|e\.g|vs|cf|et al)\.\s", lambda m: m.group(0).replace(" ", "\u00a0"), text)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z$\\(])", protected):
            s = s.replace("\u00a0", " ").strip()
            if len(s.split()) >= 3:
                parts.append(s)
    return parts


def key(s):
    s = re.sub(r"\$[^$]*\$", " ", s)                       # inline math in LaTeX
    s = re.sub(r"\b(phi|psi|gamma|lambda)\b|\[\d+\]|\(s, ?a\)|\(g\)", " ", s)
    s = s.replace("REF", " ").replace("Table", " ").replace("Section", " ")
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def load_log():
    if not LOG.exists():
        return []
    with LOG.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for i, r in enumerate(rows):
        r["order"], r["key"] = i, key(r["sentence"])
    return rows


def best(k, log):
    hit, score = None, 0.0
    for r in log:                                           # later rows win on ties
        q = 1.0 if r["key"] == k else SequenceMatcher(None, k, r["key"]).ratio()
        if q >= MATCH and q >= score:
            hit, score = r, q
    return hit, score


def main():
    log = load_log()
    sent_log = [r for r in log if r["scope"] in ("sentence", "document")]
    para_log = [r for r in log if r["scope"] == "paragraph"]
    out = []
    for sec in section_files():
        path = ROOT / "sections" / f"{sec}.tex"
        for n, s in enumerate(sentences(prose(path.read_text(encoding="utf-8"))), 1):
            k = key(s)
            r, q = best(k, sent_log)        # latest sentence-level (or whole-group) result
            p, pq = best(k, para_log)       # latest result of the paragraph scanned on its own
            out.append(dict(
                section=sec, n=n, sentence=s,
                paragraph=p["group"].split()[-1] if p else "",
                para_ai=p["group_ai"] if p else "", para_mixed=p["group_mixed"] if p else "",
                para_human=p["group_human"] if p else "",
                para_label=p["label"].replace("para_", "") if p else "not_scanned",
                sentence_label=(r["label"] if r["scope"] == "sentence" else "") if r else "",
                sentence_scan=f'{r["date"]} {r["text_version"]} ({r["scope"]}, match {q:.2f})' if r else "",
                para_scan=f'{p["date"]} {p["text_version"]} (doc {p["gptzero_doc"]}, match {pq:.2f})' if p else "",
                detector=(p or r)["detector"] if (p or r) else ""))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"{len(out)} sentences -> {OUT.relative_to(ROOT)}")
    print(f"  {'section':16s} {'n':>3s}  paragraph labels | sentence labels")
    for sec in dict.fromkeys(o["section"] for o in out):
        rows = [o for o in out if o["section"] == sec]
        pc, sc = {}, {}
        for o in rows:
            pc[o["para_label"]] = pc.get(o["para_label"], 0) + 1
            if o["sentence_label"]:
                sc[o["sentence_label"]] = sc.get(o["sentence_label"], 0) + 1
        print(f"  {sec:16s} {len(rows):3d}  " + ", ".join(f"{k} {v}" for k, v in sorted(pc.items()))
              + (" | " + ", ".join(f"{k} {v}" for k, v in sorted(sc.items())) if sc else ""))


if __name__ == "__main__":
    main()
