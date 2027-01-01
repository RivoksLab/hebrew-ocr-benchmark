#!/usr/bin/env python3
"""paddleocr-hebrew 2.0.0 on the three sets and on GlotOCR-bench, CPU only.

    pip install "paddleocr-hebrew==2.0.0" huggingface_hub
    hf download Rivok/paddleocr-hebrew-v2 --local-dir models
    python run_paddle_v2.py set-v1 ../data/set-v1 models OUT_DIR
    python run_paddle_v2.py glot INDEX.jsonl models OUT_DIR      # lines with id, variant ("plain" or "old") and image
    python run_paddle_v2.py time ../data/set-v1 models OUT_DIR   # as time_cpu.py: 60 lines, 9 pages, 6 threads, median of 3 rounds

Single lines go through read_line, pages and GlotOCR pictures through read. Writes one JSON line per image: {"id", "pred"}.
"""
import json, statistics, sys, time
from pathlib import Path

import cv2
from paddleocr_hebrew import PageReader

mode, src, models, out = sys.argv[1], *map(Path, sys.argv[2:5])
ocr = PageReader(models, providers=["CPUExecutionProvider"], threads=6)
rows = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
line = lambda p: ocr.read_line(cv2.imread(str(p)))
out.mkdir(parents=True, exist_ok=True)


def write(name, preds):
    with open(out / name, "w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if mode == "set-v1":
    for s in ("lines_mixed_synth", "lines_oldbooks", "pages"):
        read = line if s != "pages" else lambda p: ocr.read(str(p))["text"]
        write(f"preds_{s}_paddleocr-hebrew_2.0.0.jsonl", [{"id": r["id"], "pred": read(src / r["image"])} for r in rows(src / f"{s}.jsonl")])
elif mode == "glot":
    write("glot_preds.jsonl", [{"id": r["id"], "variant": r["variant"], "pred": " ".join(l["text"] for l in ocr.read(str(src.parent / r["image"]))["lines"]).strip()} for r in rows(src)])
else:
    lines = rows(src / "lines_mixed_synth.jsonl")[:30] + rows(src / "lines_oldbooks.jsonl")[:30]
    pages = rows(src / "pages.jsonl")
    line(src / lines[0]["image"])  # warm-up
    a, b = [], []
    for _ in range(3):
        for read, items, res in ((line, lines, a), (lambda p: ocr.read(str(p)), pages, b)):
            t = []
            for r in items:
                t0 = time.perf_counter(); read(src / r["image"]); t.append(time.perf_counter() - t0)
            res.append(statistics.median(t))
    print({"sec_per_line_median": round(statistics.median(a), 3), "sec_per_page_median": round(statistics.median(b), 2)})
