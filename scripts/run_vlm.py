#!/usr/bin/env python3
"""Open vision-language models via the local Ollama server (127.0.0.1:11434) or a local llama-server
(--model http://127.0.0.1:PORT) on the Hebrew sets. Local only: images go to local processes, nowhere else.

    python3 -I run_vlm.py --model gemma3:4b --engine gemma3_4b --sets glot,lines_mixed_synth,pages [--limit N]

Writes raw predictions, resumable (ids already done are skipped):
  glot  -> results/glotraw_<engine>.jsonl   {id, variant, pred, sec}   (score with score_glot.py)
  other -> results/preds_<set>_<engine>.jsonl {id, pred, sec}           (score with run_engines.py --engines <engine>)

Prompt (fixed; modelled on GlotOCR's description: "transcribe the text in the image, return it
wrapped in tags, and provide no commentary or explanation"):
"""
import argparse, base64, json, re, time, urllib.request
from pathlib import Path

PROMPTS = {
    "generic": ("Transcribe the text in this image exactly as it appears, keeping its line breaks. "
                "Return only the transcription wrapped in <text></text> tags, with no commentary or explanation."),
    # dots.ocr's own documented plain-OCR prompt (rednote-hilab/dots.ocr dots_ocr/utils/prompts.py, "prompt_ocr")
    "dots": "Extract the text content from this image.",
}
PROMPT = PROMPTS["generic"]
BENCH = Path(__file__).resolve().parents[1]
RES = BENCH / "results"


def load(set_name):
    if set_name == "glot":
        base = BENCH / "set-glot"
        rows = [json.loads(l) for l in open(base / "index.jsonl", encoding="utf-8")]
        return base, rows, RES / f"glotraw_{{}}.jsonl", lambda r: f"{r['id']}|{r['variant']}"
    base = BENCH / "set-v1"
    rows = [json.loads(l) for l in open(base / f"{set_name}.jsonl", encoding="utf-8")]
    return base, rows, RES / f"preds_{set_name}_{{}}.jsonl", lambda r: r["id"]


def clean(t):
    m = re.search(r"<text>(.*?)(?:</text>|$)", t, re.S)
    t = m.group(1) if m else t
    t = re.sub(r"^```[a-z]*\n?|```$", "", t.strip())
    return t.strip()


def ask_openai(url, img_path, num_predict, prompt=None):
    """llama-server (OpenAI-compatible) at a local URL."""
    b64 = base64.b64encode(img_path.read_bytes()).decode()
    body = {"temperature": 0, "seed": 0, "max_tokens": num_predict, "cache_prompt": False,  # no KV reuse: honest timings
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt or PROMPT}]}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def ask(model, img_path, num_predict, threads, prompt=None):
    if model.startswith("http://127.0.0.1"):
        return ask_openai(model, img_path, num_predict, prompt)
    body = {"model": model, "stream": False, "keep_alive": "30m",
            "messages": [{"role": "user", "content": PROMPT,
                          "images": [base64.b64encode(img_path.read_bytes()).decode()]}],
            "options": {"temperature": 0, "seed": 0, "num_thread": threads, "num_ctx": 8192,
                        "num_gpu": 0,  # CPU only: no layers on the GPU (kept for whisper-server)
                        "num_predict": num_predict}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["message"]["content"]


def apply_server_override(url, engine):
    """If RES/timing/server_override.json lists a llama-server command for this engine, replace the
    llama-server listening on url's port with it (used when a launcher's fixed settings do not fit in VRAM;
    the override keeps the same weights). The replacement is stopped when this process exits."""
    import atexit, os, signal, subprocess
    f = BENCH / "results" / "timing" / "server_override.json"
    if not url.startswith("http://127.0.0.1") or not f.exists():
        return
    cmd = json.load(open(f)).get(engine)
    if not cmd:
        return
    port = url.rsplit(":", 1)[1].strip("/")
    out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True).stdout
    for pid in set(re.findall(r"pid=(\d+)", out)):
        if b"llama-server" in Path(f"/proc/{pid}/cmdline").read_bytes():
            os.kill(int(pid), signal.SIGTERM)
            for _ in range(60):
                if not Path(f"/proc/{pid}").exists(): break
                time.sleep(0.5)
    log = open(BENCH / "results" / "timing" / f"override_server_{engine}.log", "w")
    srv = subprocess.Popen(cmd + ["--host", "127.0.0.1", "--port", port], stdout=log, stderr=subprocess.STDOUT)
    atexit.register(lambda: (srv.terminate(), srv.wait(30)))
    for _ in range(240):
        try:
            if b"ok" in urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5).read(): break
        except Exception:
            pass
        if srv.poll() is not None: raise SystemExit(f"override server for {engine} exited")
        time.sleep(1)
    print(f"server override applied for {engine}: {' '.join(cmd[-8:])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--sets", default="glot")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--prompt", default="generic", choices=sorted(PROMPTS))
    ap.add_argument("--res", default="", help="write outputs here instead of results/ (probes)")
    ap.add_argument("--max-hours", type=float, default=0, help="stop a set after this long (0 = no cap)")
    a = ap.parse_args()
    global RES
    if a.res:
        RES = Path(a.res); RES.mkdir(parents=True, exist_ok=True)
    apply_server_override(a.model, a.engine)
    for s in a.sets.split(","):
        base, rows, outpat, key = load(s)
        rows = rows[: a.limit] if a.limit else rows
        out = Path(str(outpat).format(a.engine))
        done = set()
        if out.exists():
            done = {key(json.loads(l)) for l in open(out, encoding="utf-8")}
        num_predict = 2048 if s == "pages" else 384
        t_set = time.time()
        with open(out, "a", encoding="utf-8") as f:
            for r in rows:
                if key(r) in done:
                    continue
                if a.max_hours and time.time() - t_set > a.max_hours * 3600:
                    print(f"{s}: time cap reached", flush=True); break
                t0 = time.time()
                try:
                    pred = clean(ask(a.model, base / r["image"], num_predict, a.threads, PROMPTS[a.prompt]))
                except Exception as e:
                    pred = ""; print("ERR", key(r), e, flush=True)
                if s != "pages":
                    pred = " ".join(pred.split())
                rec = {"id": r["id"], "pred": pred, "sec": round(time.time() - t0, 2)}
                if s == "glot":
                    rec["variant"] = r["variant"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        n = sum(1 for _ in open(out, encoding="utf-8"))
        print(f"{s} / {a.engine}: {n}/{len(rows)} done, {time.time() - t_set:.0f}s this run", flush=True)


if __name__ == "__main__":
    main()
