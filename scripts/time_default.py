#!/usr/bin/env python3
"""CPU time of one engine with its default settings: no thread limit, one image at a time.

    python time_default.py NAME ../data/set-v1 tesseract TESSDATA_DIR LANG_LINES LANG_MIXED   # e.g. heb heb+eng
    python time_default.py NAME ../data/set-v1 v2 MODELS_DIR                                  # paddleocr-hebrew 2.0.0
    python time_default.py NAME ../data/set-v1 v1 MODELS_DIR                                  # paddleocr-hebrew 0.1.2

60 lines (30 mixed, 30 from old books) and the 9 pages, 3 rounds; median of the rounds' medians. Tesseract is timed as a
command, so its time includes loading the model. v1 and v2 are loaded before the clock starts. Prints one JSON line.
"""
import json, os, statistics, subprocess, sys, time
from pathlib import Path

name, src, kind, model, *langs = sys.argv[1:]
src = Path(src)
rows = {s: [json.loads(l) for l in open(src / f"{s}.jsonl", encoding="utf-8")] for s in ("lines_mixed_synth", "lines_oldbooks", "pages")}
lines = [(src / r["image"], "mixed") for r in rows["lines_mixed_synth"][:30]] + [(src / r["image"], "old") for r in rows["lines_oldbooks"][:30]]
pages = [(src / r["image"], "page") for r in rows["pages"]]
for k in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS"):
    os.environ.pop(k, None)

if kind == "tesseract":
    def read(p, what):
        psm = {"mixed": ["--psm", "7"], "old": ["--psm", "13"], "page": []}[what]
        subprocess.run(["tesseract", str(p), "stdout", "-l", langs[0] if what == "old" else langs[1], "--tessdata-dir", model, *psm], capture_output=True, check=True)
elif kind == "v2":
    import cv2
    from paddleocr_hebrew import PageReader
    ocr = PageReader(model, providers=["CPUExecutionProvider"])
    def read(p, what):
        return ocr.read(str(p)) if what == "page" else ocr.read_line(cv2.imread(str(p)))
else:
    import cv2
    from paddleocr_hebrew import HebrewOCR
    from paddleocr_hebrew.plan_e_rec import PlanECascade
    ocr, d = HebrewOCR(model, providers=["CPUExecutionProvider"]), Path(model) / "server-svtrv2"
    rec = PlanECascade(str(d / "ctc.onnx"), str(d / "nrtr-encoder.onnx"), str(d / "nrtr-decstep.onnx"), str(Path(model) / "charset_v2f.txt"), providers=["CPUExecutionProvider"])
    def read(p, what):
        return ocr.read(str(p)) if what == "page" else rec.rec_crops([cv2.imread(str(p))], mode="cascade")

read(*lines[0]); read(*pages[0])        # warm-up
res = {"line": [], "page": []}
for _ in range(3):
    for k, items in (("line", lines), ("page", pages)):
        t = []
        for p, what in items:
            t0 = time.perf_counter(); read(p, what); t.append(time.perf_counter() - t0)
        res[k].append(statistics.median(t))
print(json.dumps({"engine": name, "sec_per_line_median": round(statistics.median(res["line"]), 4), "sec_per_page_median": round(statistics.median(res["page"]), 3),
                  "page_rounds": [round(x, 3) for x in res["page"]], "load_average": round(os.getloadavg()[0], 1)}))
