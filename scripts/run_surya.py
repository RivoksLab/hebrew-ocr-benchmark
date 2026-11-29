#!/usr/bin/env python3
"""Surya OCR (surya-ocr 0.24.0, model Surya 2.5) on the Hebrew sets, locally on CPU through llama.cpp
(no Docker, no vllm). Uses Surya's default path, full-page OCR (one model call per image; it returns
HTML blocks in reading order); the text is the blocks' HTML with tags removed.

    /mnt/data/micromamba-envs/surya/bin/python -I run_surya.py --sets glot,lines_mixed_synth,pages [--limit N]

Outputs follow run_vlm.py: results/glotraw_surya_2.5.jsonl, results/preds_<set>_surya_2.5.jsonl (resumable).
"""
import os
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
os.environ.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")
os.environ.setdefault("LLAMA_CPP_BINARY", str(BENCH / "tools/llama.cpp/build/bin/llama-server"))
os.environ.setdefault("LLAMA_CPP_NGL", "0")                      # CPU; the GPU is kept for whisper-server
os.environ.setdefault("LLAMA_CPP_EXTRA_ARGS", "--threads 6")
os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "1")
os.environ.setdefault("TORCH_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "6")

import argparse, html, json, re, sys, time  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_vlm  # noqa: E402
from run_vlm import load  # noqa: E402  (same sets, same output files)

ENGINE = "surya_2.5"


def block_text(h):
    h = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h\d|caption)>", "\n", h)
    h = re.sub(r"(?i)</t[dh]>", " ", h)
    return html.unescape(re.sub(r"<[^>]+>", "", h))


def page_text(page):
    blocks = sorted((b for b in page.blocks if not b.skipped), key=lambda b: b.reading_order)
    return "\n".join(t for t in (block_text(b.html).strip() for b in blocks) if t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="glot")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--res", default="", help="write outputs here instead of results/ (timing runs)")
    a = ap.parse_args()
    if a.res:
        run_vlm.RES = Path(a.res); run_vlm.RES.mkdir(parents=True, exist_ok=True)
    from surya.inference import SuryaInferenceManager
    from surya.recognition import RecognitionPredictor
    rec = RecognitionPredictor(SuryaInferenceManager())
    for s in a.sets.split(","):
        base, rows, outpat, key = load(s)
        rows = rows[: a.limit] if a.limit else rows
        out = Path(str(outpat).format(ENGINE))
        done = {key(json.loads(l)) for l in open(out, encoding="utf-8")} if out.exists() else set()
        t_set = time.time()
        with open(out, "a", encoding="utf-8") as f:
            for r in rows:
                if key(r) in done:
                    continue
                if a.max_hours and time.time() - t_set > a.max_hours * 3600:
                    print(f"{s}: time cap reached", flush=True); break
                t0 = time.time()
                try:
                    page = rec([Image.open(base / r["image"]).convert("RGB")], full_page=True)[0]
                    pred = page_text(page)
                except Exception as e:
                    pred = ""; print("ERR", key(r), repr(e)[:200], flush=True)
                if s != "pages":
                    pred = " ".join(pred.split())
                out_rec = {"id": r["id"], "pred": pred, "sec": round(time.time() - t0, 2)}
                if s == "glot":
                    out_rec["variant"] = r["variant"]
                f.write(json.dumps(out_rec, ensure_ascii=False) + "\n"); f.flush()
        n = sum(1 for _ in open(out, encoding="utf-8"))
        print(f"{s} / {ENGINE}: {n}/{len(rows)} done, {time.time() - t_set:.0f}s this run", flush=True)


if __name__ == "__main__":
    main()
