"""Score OCR predictions on set-v1, exactly as the published benchmark did.

    python -I scoring/score.py SET PREDICTIONS.jsonl
    python -I scoring/score.py --check          # re-score every file in results/set-v1, compare with scores_set_v1.json

SET is one of: lines_oldbooks, lines_mixed_synth, pages, pages_modern (pages without the two old-book pages).
PREDICTIONS.jsonl has one {"id": ..., "pred": ...} per line, ids as in data/set-v1/<SET>.jsonl.
For pages and pages_modern, "pred" is the page text with one line per newline.

Needs Python 3.9+ and python-bidi (pip install python-bidi). The mixed-lines scorer also uses ICU's
libicuuc through ctypes when it is installed (it is on most Linux systems); see hmb/bidi.py.

The three normalisations below are copied from the code that produced the published numbers:
old-book lines from our Tesseract training's dev scorer, pages from heb_rivok's example scorer,
mixed lines from hebrew-mixed-bench (vendored in hmb/). Apache-2.0, Rivok Labs.
"""
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SET = ROOT / "data" / "set-v1"
sys.path.insert(0, str(HERE))


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ------------------------------------------------------------------ old-book lines
OB_FOLD = str.maketrans({"״": '"', "׳": "'", "־": "-", "“": '"', "”": '"', "„": '"', "″": '"', "‘": "'", "’": "'",
                         "‚": "'", "′": "'", "–": "-", "—": "-", "−": "-", " ": " ", " ": " ", " ": " "})
OB_FOLD[0x05BA] = "ֹ"      # holam haser for vav = holam: the same dot in most fonts
OB_BIDI = dict.fromkeys(map(ord, "‎‏؜‪‫‬‭‮⁦⁧⁨⁩‍"))


def ob_norm(t):
    t = unicodedata.normalize("NFC", (t or "").translate(OB_BIDI).translate(OB_FOLD))
    return " ".join(t.split())


def score_oldbooks(rows, P):
    tot, per = [0, 0], {}
    for r in rows:
        g, p = ob_norm(r["text"]), ob_norm(P[r["id"]])
        e = lev(p, g)
        tot[0] += e; tot[1] += len(g)
        b = per.setdefault(r["book"], [0, 0]); b[0] += e; b[1] += len(g)
    return {"n": len(rows), "CER": 100 * tot[0] / tot[1], **{f"CER_{k}": 100 * v[0] / v[1] for k, v in per.items()}}


# ------------------------------------------------------------------ mixed lines
def score_mixed(rows, P):
    from hmb.metrics import score_rows
    agg = score_rows([{"label": r["text"], "pred": P[r["id"]], "slice": r["slice"]} for r in rows])
    return {"n": len(rows), **{f"CER_{k}": 100 * v["edits"] / v["chars"] for k, v in agg.items()},
            "exact_all": 100 * agg["all"]["exact"] / agg["all"]["n"]}


# ------------------------------------------------------------------ pages
PG_FOLD = str.maketrans({"״": '"', "׳": "'", "־": "-", "–": "-", "—": "-", "“": '"', "”": '"', "„": '"', "’": "'", "‘": "'"})
PG_BIDI = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮⁦⁧⁨⁩"))
TOK_CTRL = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮⁦⁧⁨⁩﻿"))
TOK_FOLD = str.maketrans({"׳": "'", "״": '"', "־": "-", "–": "-", "—": "-"})


def pg_norm(s):
    s = " ".join(unicodedata.normalize("NFC", s).translate(PG_BIDI).split())
    return re.sub(r" +([,.;:!?])", r"\1", s)


def tokens(text):
    t = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    t = re.sub(r"[|#*`]+|\$+", " ", t)
    t = unicodedata.normalize("NFD", t.translate(TOK_CTRL))
    t = "".join(c for c in t if not unicodedata.category(c) == "Mn")
    t = unicodedata.normalize("NFC", t).translate(TOK_FOLD)
    t = re.sub(r"(?<=[א-ת])(?=\d)|(?<=\d)(?=[א-ת])", " ", t)
    out = []
    for w in t.split():
        w = w.strip(".,:;!?()[]{}\"'-–_/\\₪%*•")
        if w:
            out.append(w)
    return out


def score_pages(rows, P):
    e = c = tp = np_ = ng = 0
    per = {}
    for r in rows:
        ref = pg_norm(" ".join(r["lines"])).translate(PG_FOLD)
        hyp = pg_norm(" ".join(P[r["id"]].split("\n"))).translate(PG_FOLD)
        d = lev(hyp, ref)
        e += d; c += len(ref)
        gw, pw = Counter(tokens(" ".join(r["lines"]))), Counter(tokens(P[r["id"]]))
        tp += sum((gw & pw).values()); np_ += sum(pw.values()); ng += sum(gw.values())
        per[r["id"]] = round(100 * d / len(ref), 1)
    prec, rec = tp / max(np_, 1), tp / max(ng, 1)
    return {"n": len(rows), "pageCER": 100 * e / c, "wordF1": 100 * 2 * prec * rec / max(prec + rec, 1e-9),
            "words_found": 100 * rec, "per_page": per}


SCORERS = {"lines_oldbooks": score_oldbooks, "lines_mixed_synth": score_mixed, "pages": score_pages, "pages_modern": score_pages}
OLD_PAGES = {"bostenay_1872_p42", "masa_baarav_1922_p4"}


def score(set_name, preds_path):
    data = "pages" if set_name == "pages_modern" else set_name
    rows = [json.loads(l) for l in open(SET / f"{data}.jsonl", encoding="utf-8")]
    if set_name == "pages_modern":
        rows = [r for r in rows if r["id"] not in OLD_PAGES]
    P = {x["id"]: x["pred"] for x in map(json.loads, open(preds_path, encoding="utf-8"))}
    missing = [r["id"] for r in rows if r["id"] not in P]
    if missing:
        sys.exit(f"{len(missing)} ids have no prediction, e.g. {missing[:3]}")
    return SCORERS[set_name](rows, P)


def check():
    ref = json.load(open(ROOT / "results" / "set-v1" / "scores_set_v1.json", encoding="utf-8"))
    bad = n = 0
    for set_name, engines in ref.items():
        for engine, want in engines.items():
            f = ROOT / "results" / "set-v1" / f"preds_{set_name}_{engine}.jsonl"
            if not f.exists():
                print(f"  no predictions file for {set_name} / {engine}"); continue
            got = score(set_name, f)
            for k, v in want.items():
                if isinstance(v, (int, float)) and abs(got.get(k, float("nan")) - v) > 1e-9:
                    print(f"  MISMATCH {set_name} / {engine} / {k}: published {v}, now {got.get(k)}"); bad += 1
            n += 1
    print(f"{n} engine-set results re-scored, {bad} mismatches")
    return bad == 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if check() else 1)
    if len(sys.argv) != 3 or sys.argv[1] not in SCORERS:
        sys.exit(__doc__)
    print(json.dumps(score(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=1))
