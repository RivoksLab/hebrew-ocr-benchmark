#!/usr/bin/env python3
"""Score raw GlotOCR predictions (results/glotraw_<engine>.jsonl) with GlotOCR's own CER
(heb_rivok-release/eval/metrics.glot_cer, verbatim copy of their evaluation/metrics/utils.py), the same
scorer as every other GlotOCR number in this folder. Mean CER over samples, per variant.

    /mnt/data/micromamba-envs/bench-ocr/bin/python -I score_glot.py ENGINE [ENGINE ...]
"""
import json, statistics, sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH.parent / "heb_rivok-release" / "eval"))
import metrics as M  # noqa: E402

idx = {(r["id"], r["variant"]): r for r in map(json.loads, open(BENCH / "set-glot/index.jsonl", encoding="utf-8"))}
summary = {}
for eng in sys.argv[1:]:
    raw = [json.loads(l) for l in open(BENCH / f"results/glotraw_{eng}.jsonl", encoding="utf-8")]
    out, res = BENCH / f"results/glot_{eng}.jsonl", {}
    with open(out, "w", encoding="utf-8") as f:
        for p in raw:
            r = idx[(p["id"], p["variant"])]
            gt = M.normalize_text(r["text"])
            rec = {"engine": eng, "variant": p["variant"], "id": p["id"], "language": r["language"], "gt": gt,
                   "pred": p["pred"], "cer": M.glot_cer(p["pred"], gt),
                   "cer_nomarks": M.glot_cer(M.strip_marks(p["pred"]), M.strip_marks(gt)), "sec": p.get("sec")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            res.setdefault(p["variant"], []).append(rec)
    summary[eng] = {v: {"n": len(x), "CER": round(100 * statistics.mean(r["cer"] for r in x), 1),
                        "CER_nomarks": round(100 * statistics.mean(r["cer_nomarks"] for r in x), 1),
                        "median": round(100 * statistics.median(r["cer"] for r in x), 1),
                        "sec_per_line": round(statistics.mean((r["sec"] or 0) for r in x), 2)}
                    for v, x in res.items()}
    print(eng, json.dumps(summary[eng]))
path = BENCH / "results/scores_glot_extra.json"
old = json.load(open(path)) if path.exists() else {}
old.update(summary)
json.dump(old, open(path, "w"), indent=1)
