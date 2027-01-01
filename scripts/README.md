# Scripts, as used

These ran the engines for the published benchmark. They are here so you can see exactly what was run
(Tesseract page-segmentation modes, prompts for the vision models, thread counts, timing method).
They point at folders and Python environments on our machine and at our other repositories, so they
won't run unchanged. To score your own engine, use `../scoring/score.py` instead.

- `build_set_v1.py`: built `data/set-v1` and its manifest.
- `run_engines.py`: Tesseract models and paddleocr-hebrew on the three sets.
- `run_surya.py`, `run_vlm.py`: Surya and the vision models (dots.ocr, Gemma 3, Qwen3-VL via llama.cpp's server).
- `export_glot.py`, `score_glot.py`, `glot_paddle.py`: GlotOCR-bench.
- `run_paddle_v2.py`: paddleocr-hebrew 2.0.0 on the three sets and GlotOCR-bench, and its timing. This one runs on its own.
- `time_default.py`: CPU timings with default settings (`../results/cpu_timing.json`).
- `time_cpu.py`: the earlier CPU timings. Its Tesseract runs used one thread.
