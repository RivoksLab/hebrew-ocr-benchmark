#!/usr/bin/env python3
"""CPU-only latency for the classic engines (Tesseract family, paddleocr-hebrew), one image at a time,
≤6 threads, so they line up with the VLM timings (which are per image, sequential, 6 threads).

    OMP_NUM_THREADS=6 OMP_THREAD_LIMIT=6 python -I time_cpu.py

Lines: the first 30 mixed lines + the first 30 old-book lines; pages: all 9. Median seconds per image,
model loading excluded for paddleocr-hebrew (loaded once, as in normal use); Tesseract is timed per
process call, which includes its own model load (that is how it is normally used).
Writes results/cpu_timing.json.
"""
import json, os, statistics, sys, time
from pathlib import Path

# No effect on Tesseract: run_engines.tess() sets OMP_THREAD_LIMIT=1, so its times here are on one thread. Use time_default.py.
os.environ.setdefault("OMP_THREAD_LIMIT", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_engines as R  # noqa: E402

R.setup_models()
sets = {s: [json.loads(l) for l in open(R.SET / f"{s}.jsonl", encoding="utf-8")]
        for s in ("lines_mixed_synth", "lines_oldbooks", "pages")}
lines = sets["lines_mixed_synth"][:30] + sets["lines_oldbooks"][:30]
pages = sets["pages"]
out = {}
for eng, spec in R.ENGINES.items():
    t_line, t_page = [], []
    if spec is None:  # paddleocr-hebrew
        R.paddle_lines([R.SET / lines[0]["image"]])  # warm-up: loads the models once
        for r in lines:
            t0 = time.time(); R.paddle_lines([R.SET / r["image"]]); t_line.append(time.time() - t0)
        for r in pages:
            t0 = time.time(); R.paddle_page(R.SET / r["image"]); t_page.append(time.time() - t0)
    else:
        td, lang_heb, lang_mixed = spec
        for r in lines:
            lang = lang_heb if r in sets["lines_oldbooks"] else lang_mixed
            psm = 13 if r in sets["lines_oldbooks"] else 7
            t0 = time.time(); R.tess(R.SET / r["image"], td, lang, psm); t_line.append(time.time() - t0)
        for r in pages:
            t0 = time.time(); R.tess(R.SET / r["image"], td, lang_mixed, None); t_page.append(time.time() - t0)
    out[eng] = {"sec_per_line_median": round(statistics.median(t_line), 3),
                "sec_per_page_median": round(statistics.median(t_page), 2), "n_lines": len(t_line), "n_pages": len(t_page)}
    print(eng, out[eng], flush=True)
json.dump(out, open(R.RES / "cpu_timing.json", "w"), indent=1)
