#!/usr/bin/env python3
"""paddleocr-hebrew (PyPI release) on GlotOCR-bench Hebrew script, scored exactly as the
Tesseract-family release numbers (heb_rivok-release/eval/metrics.glot_cer = GlotOCR's own
evaluation/metrics/utils.py CER). Evaluation only (GlotOCR Open Evaluation License).

    python -I glot_paddle.py --out ../results/glot_paddle_0.1.2.jsonl [--limit 5]
"""
import argparse, io, json, sys, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "heb_rivok-release" / "eval"))
import metrics as M  # noqa: E402  (glot_cer, normalize_text, strip_marks)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--pipelines", default="line,word")
a = ap.parse_args()

bench = pq.read_table(hf_hub_download("cis-lmu/GlotOCR-bench", "v1.0/Hebr_000.parquet",
                                      repo_type="dataset")).to_pylist()
bench = bench[: a.limit] if a.limit else bench
mdir = snapshot_download("Rivok/paddleocr-hebrew", allow_patterns=[
    "charset_v2f.txt", "word-det/*", "line-det/*", "server-svtrv2/*", "config.json"])

from paddleocr_hebrew import HebrewOCR  # noqa: E402
import importlib.metadata as md  # noqa: E402
ver = md.version("paddleocr-hebrew")

with open(a.out, "w", encoding="utf-8") as f:
    for pipe in a.pipelines.split(","):
        ocr = (HebrewOCR.line if pipe == "line" else HebrewOCR.word)(mdir, providers=["CPUExecutionProvider"])
        for prof in ("img_plain", "img_old_document"):
            t0 = time.time()
            for row in bench:
                bgr = np.array(Image.open(io.BytesIO(row[prof]["bytes"])).convert("RGB"))[:, :, ::-1].copy()
                try:
                    pred = " ".join(l["text"] for l in ocr.read_array(bgr)["lines"]).strip()
                except Exception as e:  # count as empty output, keep going
                    pred = ""
                gt = M.normalize_text(row["text"])
                f.write(json.dumps({"engine": f"paddleocr-hebrew {ver} ({pipe})", "variant": prof, "id": row["id"],
                                    "language": row["language"], "gt": gt, "pred": pred,
                                    "cer": M.glot_cer(pred, gt),
                                    "cer_nomarks": M.glot_cer(M.strip_marks(pred), M.strip_marks(gt))},
                                   ensure_ascii=False) + "\n")
            print(f"{pipe}/{prof}: {len(bench)} in {time.time()-t0:.0f}s", flush=True)
