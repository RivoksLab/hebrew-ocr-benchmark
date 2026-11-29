"""Display-order (visual) strings from logical text, via two independent UBA implementations.

* ICU (`libicuuc`, called through ctypes) is the reference. It implements the full
  Unicode Bidirectional Algorithm including rule N0 (bracket pairs).
* python-bidi is reported alongside. Version 0.6.12 gets some bracket pairs wrong:
  `Apple iPhone 16 Pro (256GB) - שחור` in an RTL paragraph comes out as
  `רוחש - (Apple iPhone 16 Pro (256GB` (closing bracket moved and mirrored), where
  ICU, FriBidi/raqm and browsers keep `(256GB)` together.

Both return the left-to-right visual string with mirrored brackets for RTL runs.
"""
import ctypes
import glob
import re

_ICU = None


def _load_icu():
    global _ICU
    if _ICU is not None:
        return _ICU or None
    cands = sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libicuuc.so.*") + glob.glob("/usr/lib/libicuuc.so.*")
                   + glob.glob("/usr/lib64/libicuuc.so.*") + glob.glob("/usr/lib/aarch64-linux-gnu/libicuuc.so.*"))
    for path in cands:
        m = re.search(r"libicuuc\.so\.(\d+)$", path)
        if not m:
            continue
        try:
            lib = ctypes.CDLL(path)
            sfx = "_" + m.group(1)

            def fn(name, res, args, lib=lib, sfx=sfx):
                f = getattr(lib, name + sfx)
                f.restype, f.argtypes = res, args
                return f
            _ICU = {
                "open": fn("ubidi_open", ctypes.c_void_p, []),
                "close": fn("ubidi_close", None, [ctypes.c_void_p]),
                "setPara": fn("ubidi_setPara", None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint8,
                                                      ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]),
                "write": fn("ubidi_writeReordered", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                                                                     ctypes.c_uint16, ctypes.POINTER(ctypes.c_int)]),
                "countRuns": fn("ubidi_countRuns", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]),
                "getVisualRun": fn("ubidi_getVisualRun", ctypes.c_int, [ctypes.c_void_p, ctypes.c_int32,
                                                                        ctypes.POINTER(ctypes.c_int32),
                                                                        ctypes.POINTER(ctypes.c_int32)]),
                "path": path,
            }
            return _ICU
        except (OSError, AttributeError):
            continue
    _ICU = False
    return None


def icu_available():
    return _load_icu() is not None


def icu_display(text, rtl):
    """Visual (left-to-right) string for `text` in an RTL (rtl=True) or LTR paragraph."""
    icu = _load_icu()
    if icu is None:
        raise RuntimeError("ICU (libicuuc) not found")
    if not text:
        return ""
    u = text.encode("utf-16-le")
    n = len(u) // 2
    src = ctypes.create_string_buffer(u, len(u) + 2)
    dst = ctypes.create_string_buffer(len(u) * 2 + 8)
    err = ctypes.c_int(0)
    b = icu["open"]()
    try:
        icu["setPara"](b, src, n, 1 if rtl else 0, None, ctypes.byref(err))
        if err.value > 0:
            raise RuntimeError(f"ubidi_setPara error {err.value}")
        m = icu["write"](b, dst, n * 2 + 4, 2 | 8, ctypes.byref(err))   # DO_MIRRORING | REMOVE_BIDI_CONTROLS
        if err.value > 0:
            raise RuntimeError(f"ubidi_writeReordered error {err.value}")
        return dst.raw[:m * 2].decode("utf-16-le")
    finally:
        icu["close"](b)


def icu_runs(text, rtl):
    """Directional runs in visual (left-to-right) order: list of (start, length, is_rtl), indices into `text`."""
    icu = _load_icu()
    if icu is None:
        raise RuntimeError("ICU (libicuuc) not found")
    if not text:
        return []
    if any(ord(c) > 0xFFFF for c in text):
        raise ValueError("icu_runs: characters outside the BMP are not supported")
    u = text.encode("utf-16-le")
    src = ctypes.create_string_buffer(u, len(u) + 2)
    err = ctypes.c_int(0)
    b = icu["open"]()
    try:
        icu["setPara"](b, src, len(text), 1 if rtl else 0, None, ctypes.byref(err))
        n = icu["countRuns"](b, ctypes.byref(err))
        if err.value > 0:
            raise RuntimeError(f"ubidi error {err.value}")
        out = []
        for i in range(n):
            st, ln = ctypes.c_int32(0), ctypes.c_int32(0)
            d = icu["getVisualRun"](b, i, ctypes.byref(st), ctypes.byref(ln))
            out.append((st.value, ln.value, d == 1))
        return out
    finally:
        icu["close"](b)


def pybidi_display(text, rtl):
    from bidi.algorithm import get_display
    try:
        return get_display(text, base_dir="R" if rtl else "L")
    except AssertionError:          # python-bidi 0.6 trips on some exotic characters
        return text


def display(text, rtl):
    """ICU when available, python-bidi otherwise."""
    return icu_display(text, rtl) if icu_available() else pybidi_display(text, rtl)
