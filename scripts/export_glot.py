#!/usr/bin/env python3
"""Export GlotOCR-bench v1.0 Hebrew script (100 samples x {plain, old_document}) to PNG files plus an
index, so every engine reads identical inputs. Evaluation only (GlotOCR Open Evaluation License):
keep local, never publish or train on these.

    /mnt/data/micromamba-envs/bench-ocr/bin/python -I export_glot.py
"""
import io, json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "set-glot"
bench = pq.read_table(hf_hub_download("cis-lmu/GlotOCR-bench", "v1.0/Hebr_000.parquet",
                                      repo_type="dataset")).to_pylist()
(OUT / "img").mkdir(parents=True, exist_ok=True)
with open(OUT / "index.jsonl", "w", encoding="utf-8") as f:
    for row in bench:
        for prof, var in (("img_plain", "plain"), ("img_old_document", "old")):
            p = OUT / "img" / f"{row['id']}_{var}.png"
            if not p.exists():
                Image.open(io.BytesIO(row[prof]["bytes"])).convert("RGB").save(p)
            f.write(json.dumps({"id": row["id"], "variant": var, "language": row["language"],
                                "image": f"img/{p.name}", "text": row["text"]}, ensure_ascii=False) + "\n")
print(len(bench), "samples ->", OUT)
