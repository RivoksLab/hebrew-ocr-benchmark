"""CER / exact match per slice.

Primary metric (all slices): plain character error rate on LOGICAL-order strings after
`text.norm` -- order-sensitive. A system that reads the right characters in the wrong order
(e.g. puts an English model number on the wrong side of a Hebrew word) is penalised.

Secondary, for comparison with our earlier numbers (vlm_eval/score.py, paddleocr-hebrew
eval/run_eval.md): "display-normalised" CER = min over base direction L/R of the distance
between the visual-order forms of prediction and label. It forgives some reading-order
errors; the gap between the two shows how much.

Visual CER (reported alongside, also order-sensitive): distance between the visual forms of
prediction and label under the LABEL's paragraph direction only (Hebrew -> RTL). Some different
logical strings render identically: in an RTL line `54.68 ליטר x 6.62` and `54.68 ליטר 6.62 x`
look the same, so no reader of the crop can tell which one the label holds; plain logical CER
penalises one of them, visual CER does not. A run placed on the wrong side of the line
(`Google Ads ניהול קמפיין` for `ניהול קמפיין Google Ads`) is an error under both.

nums_only lines have no letters and therefore no paragraph direction of their own: the same
crop is `12.90 ₪` read as an LTR line and `₪ 12.90` read as an RTL line of a Hebrew document.
Labels use the LTR form (the benchmark convention); a prediction is scored against both
logical forms and the better one counts (`alt_label`). Order inside each form still counts.

micro-CER = sum(edits) / sum(label chars) over the slice; exact = share of lines whose
normalised prediction equals the normalised label.
"""
from collections import defaultdict

from .bidi import display
from .text import HEB_LETTER, LATIN, SLICES, has_niqqud, lev, norm


def display_dist(p, g):
    return min(lev(display(p, rtl), display(g, rtl)) for rtl in (False, True))


def alt_label(label, slc):
    """The other acceptable logical form for a line without letters (RTL-paragraph reading), else None."""
    if slc != "nums_only":
        return None
    a = display(label, True)
    return a if a != label else None


def visual_dist(p, g, slc):
    """Edit distance between visual forms under the label's paragraph direction (both for nums_only)."""
    if slc == "nums_only" or not HEB_LETTER.search(g) and not LATIN.search(g):
        return min(lev(display(p, rtl), display(g, rtl)) for rtl in (False, True))
    rtl = bool(HEB_LETTER.search(g))
    return lev(display(p, rtl), display(g, rtl))


def score_rows(rows, strip_niqqud=True):
    """rows: dicts with label, pred, slice, sec, err. Returns {slice: stats} plus 'all'."""
    agg = defaultdict(lambda: {"n": 0, "chars": 0, "edits": 0, "edits_disp": 0, "edits_vis": 0, "exact": 0,
                               "exact_vis": 0, "sec": 0.0, "errors": 0, "niqqud_preds": 0, "order_hidden": 0,
                               "equivalent": 0})
    for r in rows:
        g = norm(r["label"], strip_niqqud)
        p = norm(r["pred"], strip_niqqud)
        e = lev(p, g)
        alt = alt_label(g, r["slice"])
        if alt is not None and lev(p, alt) < e:
            e, g = lev(p, alt), alt
        ed = display_dist(p, g)
        ev = visual_dist(p, g, r["slice"])
        for key in (r["slice"], "all"):
            a = agg[key]
            a["n"] += 1
            a["chars"] += max(1, len(g))
            a["edits"] += e
            a["edits_disp"] += ed
            a["edits_vis"] += ev
            a["exact"] += p == g
            a["exact_vis"] += ev == 0
            a["equivalent"] += ev == 0 < e     # renders exactly like the label, yet logical CER counts errors

            a["sec"] += r.get("sec") or 0
            a["errors"] += bool(r.get("err"))
            a["niqqud_preds"] += has_niqqud(r["pred"])
            a["order_hidden"] += ed < ev       # the old min(L,R) metric forgives a visible order error
    out = {}
    for k, a in agg.items():
        out[k] = {**a, "cer": 100 * a["edits"] / a["chars"], "cer_display": 100 * a["edits_disp"] / a["chars"],
                  "cer_visual": 100 * a["edits_vis"] / a["chars"], "exact_vis_pct": 100 * a["exact_vis"] / a["n"],
                  "exact_pct": 100 * a["exact"] / a["n"], "sec_per_crop": a["sec"] / a["n"]}
    return out


def table_md(results, slices=None):
    """results: {system: score_rows output}. Markdown table: CER % / exact % per slice."""
    slices = slices or [s for s in SLICES if any(s in r for r in results.values())] + ["all"]
    head = "| system | " + " | ".join(slices) + " | s/crop |"
    sub = "|---|" + "|".join("---:" for _ in slices) + "|---:|"
    lines = [head, sub]
    for name, res in results.items():
        cells = []
        for s in slices:
            r = res.get(s)
            cells.append(f"{r['cer']:.1f} / {r['exact_pct']:.0f}%" if r else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {res['all']['sec_per_crop']:.2f} |")
    return "\n".join(lines)
