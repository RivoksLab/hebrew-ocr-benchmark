#!/usr/bin/env python3
"""Run the free local engines on public test set v1 and score each set with its existing scorer.

    OMP_NUM_THREADS=6 python -I run_engines.py [--engines a,b] [--sets x,y]

Engines (released files only; Tesseract 5.5.0):
  ubuntu_heb_fast   Ubuntu's heb (= tessdata_fast heb), +eng on mixed lines and pages
  best_heb          Google tessdata_best heb (float), +eng on mixed lines and pages
  best_script_heb   Google tessdata_best script/Hebrew (float; includes Latin), alone
  heb_rivok_2.0     heb_rivok 2.0 float (heb_rivok-release/tessdata_best), alone
  heb_rivok_lite_2.0 heb_rivok_lite 2.0 float, +eng on mixed lines and pages
  heb_rivok_2.2     heb_rivok 2.2 int8 (heb_rivok-release-2.2/tessdata), alone; added 2027-01-01
  heb_rivok_lite_2.2 heb_rivok_lite 2.2 int8, +eng on mixed lines and pages; added 2027-01-01
  paddleocr-hebrew_0.1.2  PyPI 0.1.2 + Rivok/paddleocr-hebrew models: lines = recognition only
                    (Plan E cascade, as the package runs it); pages = HebrewOCR default pipeline
Tesseract modes: old-book lines --psm 13 (as the published release numbers); mixed lines --psm 7
(hebrew-mixed-bench's default); pages: Tesseract's default page mode.

Scorers (one per set, reused, not rewritten):
  lines_oldbooks    tesseract-heb-ft/v2data/train_v2/dev_score.norm + lev, pooled CER (the published
                    "four old books" metric; niqqud kept, so engines without vowel marks pay on Selichot)
  lines_mixed_synth hebrew-mixed-bench hmb.metrics.score_rows: logical-order micro-CER + exact match
  pages             page CER: make_examples.norm + FOLD on the whole page, lines joined in reading
                    order (order-sensitive, our definition), plus word F1 (order-free) with
                    heb_rivok-release/eval/metrics.tokens (the published "words found" tokeniser)
"""
import argparse, json, os, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ROOT = BENCH.parent
SET = BENCH / "set-v1"
RES = BENCH / "results"
SYS_TD = Path("/usr/share/tesseract-ocr/5/tessdata")
MODELS = BENCH / "models"

ENGINES = {  # name: (tessdata dir, lang for heb-only lines, lang for mixed lines and pages)
    "ubuntu_heb_fast": (SYS_TD, "heb", "heb+eng"),
    "best_heb": (MODELS / "google_best", "heb", "heb+eng"),
    "best_script_heb": (MODELS / "google_best", "Hebrew", "Hebrew"),
    "heb_rivok_2.0": (MODELS / "rivok_best", "heb_rivok", "heb_rivok"),
    "heb_rivok_lite_2.0": (MODELS / "rivok_best", "heb_rivok_lite", "heb_rivok_lite+eng"),
    "heb_rivok_2.2": (ROOT / "heb_rivok-release-2.2/tessdata", "heb_rivok", "heb_rivok"),
    "heb_rivok_lite_2.2": (MODELS / "rivok_2.2", "heb_rivok_lite", "heb_rivok_lite+eng"),  # tessdata/ of 2.2, with the eng of rivok_best
    "paddleocr-hebrew_0.1.2": None,
    # boro11204/hebrew-ocr-offline @9687c86 (Apache-2.0): heb4 = tessdata_best heb fine-tuned on Vilna Shas 1925
    # and Prague 1815 square-script lines (Nov 2026). Added 2026-11-25. heb_rashi7 is Rashi-script only: not run.
    "boro_heb4": (MODELS / "boro", "heb4", "heb4+eng"),
}


def setup_models():
    links = {MODELS / "google_best/heb.traineddata": ROOT / "tesseract-heb-ft/models/best/heb.traineddata",
             MODELS / "google_best/Hebrew.traineddata": ROOT / "tesseract-heb-ft/models/ext_script_best/Hebrew.traineddata",
             MODELS / "google_best/eng.traineddata": SYS_TD / "eng.traineddata",
             MODELS / "rivok_best/heb_rivok.traineddata": ROOT / "heb_rivok-release/tessdata_best/heb_rivok.traineddata",
             MODELS / "rivok_best/heb_rivok_lite.traineddata": ROOT / "heb_rivok-release/tessdata_best/heb_rivok_lite.traineddata",
             MODELS / "rivok_best/eng.traineddata": SYS_TD / "eng.traineddata"}
    for dst, src in links.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(src)


def tess(img, td, lang, psm):
    cmd = ["tesseract", str(img), "stdout", "-l", lang, "--tessdata-dir", str(td)]
    if psm is not None:
        cmd += ["--psm", str(psm)]
    r = subprocess.run(cmd, capture_output=True, env=dict(os.environ, OMP_THREAD_LIMIT="1"), timeout=300)
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-300:])
    return r.stdout.decode("utf-8", "replace")


_paddle = {}


def paddle_models():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("Rivok/paddleocr-hebrew", allow_patterns=[
        "charset_v2f.txt", "word-det/*", "line-det/*", "server-svtrv2/*", "config.json"]))


def paddle_lines(paths):
    if "rec" not in _paddle:
        os.environ["HMB_PADDLE_MODELS"] = str(paddle_models())
        sys.path.insert(0, str(ROOT / "hebrew-mixed-bench"))
        from hmb import systems
        _paddle["rec"] = systems.make_paddle("cascade", threads=6)
    return _paddle["rec"](paths)


def paddle_page(path):
    if "page" not in _paddle:
        from paddleocr_hebrew import HebrewOCR
        _paddle["page"] = HebrewOCR(str(paddle_models()), providers=["CPUExecutionProvider"])
    return "\n".join(l["text"] for l in _paddle["page"].read(str(path))["lines"])


def predict(set_name, engine, rows):
    out = RES / f"preds_{set_name}_{engine}.jsonl"
    if out.exists():
        return [json.loads(l) for l in open(out, encoding="utf-8")]
    t0 = time.time()
    imgs = [SET / r["image"] for r in rows]
    if engine.startswith("paddleocr"):
        preds = [paddle_page(p) for p in imgs] if set_name == "pages" else paddle_lines(imgs)
    else:
        td, lang_heb, lang_mixed = ENGINES[engine]
        lang = lang_heb if set_name == "lines_oldbooks" else lang_mixed
        psm = {"lines_oldbooks": 13, "lines_mixed_synth": 7, "pages": None}[set_name]
        with ThreadPoolExecutor(6) as ex:
            preds = list(ex.map(lambda p: tess(p, td, lang, psm), imgs))
        if set_name != "pages":
            preds = [" ".join(p.split()) for p in preds]
    recs = [{"id": r["id"], "pred": p} for r, p in zip(rows, preds)]
    with open(out, "w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"  {set_name} / {engine}: {len(rows)} in {time.time() - t0:.0f}s", flush=True)
    return recs


# ------------------------------------------------------------------ scorers (imported)
def score_oldbooks(rows, preds):
    argv, sys.argv = sys.argv, sys.argv[:1]
    sys.path.insert(0, str(ROOT / "tesseract-heb-ft/v2data/train_v2"))
    import dev_score as S
    sys.argv = argv
    P = {x["id"]: x["pred"] for x in preds}
    tot, per = [0, 0], {}
    for r in rows:
        g, p = S.norm(r["text"]), S.norm(P[r["id"]])
        e = S.lev(p, g)
        tot[0] += e; tot[1] += len(g)
        b = per.setdefault(r["book"], [0, 0]); b[0] += e; b[1] += len(g)
    return {"n": len(rows), "CER": 100 * tot[0] / tot[1], **{f"CER_{k}": 100 * v[0] / v[1] for k, v in per.items()}}


def score_mixed(rows, preds):
    sys.path.insert(0, str(ROOT / "hebrew-mixed-bench"))
    from hmb.metrics import score_rows
    P = {x["id"]: x["pred"] for x in preds}
    agg = score_rows([{"label": r["text"], "pred": P[r["id"]], "slice": r["slice"]} for r in rows])
    return {"n": len(rows), **{f"CER_{k}": 100 * v["edits"] / v["chars"] for k, v in agg.items()},
            "exact_all": 100 * agg["all"]["exact"] / agg["all"]["n"]}


def score_pages(rows, preds):
    sys.path.insert(0, str(ROOT / "heb_rivok-release/examples"))
    sys.path.insert(0, str(ROOT / "heb_rivok-release/eval"))
    from make_examples import FOLD, norm, lev
    import metrics as M
    P = {x["id"]: x["pred"] for x in preds}
    e = c = tp = np_ = ng = 0
    per = {}
    for r in rows:
        ref = norm(" ".join(r["lines"])).translate(FOLD)
        hyp = norm(" ".join(P[r["id"]].split("\n"))).translate(FOLD)
        d = lev(hyp, ref)
        e += d; c += len(ref)
        gw, pw = Counter(M.tokens(" ".join(r["lines"]))), Counter(M.tokens(P[r["id"]]))
        tp += sum((gw & pw).values()); np_ += sum(pw.values()); ng += sum(gw.values())
        per[r["id"]] = round(100 * d / len(ref), 1)
    prec, rec = tp / max(np_, 1), tp / max(ng, 1)
    written = [k for k in per if k not in ("bostenay_1872_p42", "masa_baarav_1922_p4")]
    return {"n": len(rows), "pageCER": 100 * e / c, "wordF1": 100 * 2 * prec * rec / max(prec + rec, 1e-9),
            "words_found": 100 * rec, "per_page": per}


SCORERS = {"lines_oldbooks": score_oldbooks, "lines_mixed_synth": score_mixed, "pages": score_pages}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--sets", default=",".join(SCORERS))
    a = ap.parse_args()
    setup_models()
    RES.mkdir(exist_ok=True)
    scores_path = RES / "scores_set_v1.json"
    scores = json.load(open(scores_path)) if scores_path.exists() else {}
    for s in a.sets.split(","):
        rows = [json.loads(l) for l in open(SET / f"{s}.jsonl", encoding="utf-8")]
        for eng in a.engines.split(","):
            preds = predict(s, eng, rows)
            scores.setdefault(s, {})[eng] = SCORERS[s](rows, preds)
            json.dump(scores, open(scores_path, "w"), ensure_ascii=False, indent=1)
            print(f"{s:18s} {eng:24s} " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                                                    for k, v in scores[s][eng].items() if k != "per_page"}), flush=True)


if __name__ == "__main__":
    main()
