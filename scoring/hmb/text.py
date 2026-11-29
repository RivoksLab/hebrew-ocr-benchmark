"""Text utilities shared by the generator, the harness and the privacy tools.

Reading-order convention (labels are always in logical order):
  * a line that contains any Hebrew letter is an RTL paragraph;
  * a line without Hebrew letters is an LTR paragraph.
This matches how the generator draws lines and how paddleocr-hebrew orders a row
(`heb_postprocess.order_row`): a crop alone is enough to reproduce the label.

Scoring normalisation (both sides, before any edit distance):
  1. Hebrew presentation forms (U+FB1D-FB4F) are decomposed (NFKD);
  2. niqqud and cantillation marks (combining marks U+0591-U+05C7) are stripped by
     default -- the labels are unvocalised by construction, so this only forgives stray
     marks in predictions; the share of predictions that contained marks is reported;
  3. BiDi controls (LRM, RLM, ALM, LRE..RLO, LRI..PDI) are stripped;
  4. look-alike punctuation is folded (gershayim -> ", geresh -> ', maqaf -> -,
     typographic quotes -> ASCII, NBSP -> space, minus sign -> -);
  5. NFC, whitespace collapsed to single spaces, trimmed.
Latin case is kept (strict).
"""
import re
import unicodedata

HEB_LETTER = re.compile(r"[א-תװ-ײיִ-ﭏ]")
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
DIGIT = re.compile(r"[0-9]")
BIDI_CTRL = "‎‏؜‪‫‬‭‮⁦⁧⁨⁩"
_BIDI_TABLE = dict.fromkeys(map(ord, BIDI_CTRL))
FOLD = {
    "״": '"', "׳": "'", "־": "-",            # gershayim, geresh, maqaf
    "“": '"', "”": '"', "„": '"', "″": '"',
    "‘": "'", "’": "'", "‚": "'", "′": "'",
    " ": " ", " ": " ", " ": " ", "−": "-",
}
_FOLD_TABLE = {ord(k): v for k, v in FOLD.items()}

SLICES = ["heb_only", "heb_nums", "heb_english", "nums_only", "eng_only"]


def is_niqqud(c):
    return "֑" <= c <= "ׇ" and unicodedata.category(c) == "Mn"


def has_niqqud(t):
    return any(is_niqqud(c) for c in unicodedata.normalize("NFD", t or ""))


def norm(t, strip_niqqud=True, fold=True):
    t = t or ""
    t = "".join(unicodedata.normalize("NFKD", c) if "יִ" <= c <= "ﭏ" else c for c in t)
    t = unicodedata.normalize("NFD", t)
    if strip_niqqud:
        t = "".join(c for c in t if not is_niqqud(c))
    t = t.translate(_BIDI_TABLE)
    if fold:
        t = t.translate(_FOLD_TABLE)
    return " ".join(unicodedata.normalize("NFC", t).split())


def slice_of(label):
    """Benchmark slice from the label text alone.

    heb_english: Hebrew + Latin (digits allowed) -- the order-sensitive slice
    heb_nums:    Hebrew + digits, no Latin
    heb_only:    Hebrew, no Latin, no digits (punctuation and symbols allowed)
    eng_only:    Latin, no Hebrew (digits allowed)
    nums_only:   digits, no letters (prices, dates, phones, IDs)
    symbols:     none of the above (separators etc.; not scored)
    """
    h, l, d = bool(HEB_LETTER.search(label)), bool(LATIN.search(label)), bool(DIGIT.search(label))
    if h and l:
        return "heb_english"
    if h:
        return "heb_nums" if d else "heb_only"
    if l:
        return "eng_only"
    return "nums_only" if d else "symbols"


def paragraph_dir(text):
    """'rtl' if the line has a Hebrew letter, else 'ltr' (the benchmark convention)."""
    return "rtl" if HEB_LETTER.search(text) else "ltr"


def lev(a, b):
    """Levenshtein distance (insert/delete/substitute = 1)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
