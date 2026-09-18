"""How cv2.resize makes one new pixel, flag by flag, on real numbers.

Every weight and every sum here is worked out in Python and then checked against what
cv2.resize actually returns for that pixel, so the arithmetic on the slide is the
arithmetic OpenCV did. Run this file on its own to see the checks.
"""
import os

import numpy as np
import cv2

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN

W = 960
SRC = 6                      # a 6 x 6 patch of real pixels
DST = 12                     # blown up to 12 x 12
OR, OC = 5, 7                # the output pixel we follow


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def patch():
    """A real 6 x 6 piece of the course photograph, in grey."""
    img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "..", "session 3", "images", "nature.jpeg"))
    assert img is not None
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey[880:1160, 760:1040], (SRC, SRC), interpolation=cv2.INTER_AREA)


def src_centre(o, scale):
    """OpenCV's map from an output pixel back to source coordinates."""
    return (o + 0.5) * scale - 0.5


def cubic_w(t, a=-0.75):
    """OpenCV's cubic kernel, a = -0.75."""
    def k(x):
        x = abs(x)
        if x <= 1:
            return (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1
        if x < 2:
            return a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a
        return 0.0
    return [k(t + 1), k(t), k(1 - t), k(2 - t)]


def contributions():
    """Work out, for our one output pixel, what each flag reads and what it returns."""
    p = patch()
    scale = SRC / DST
    fy, fx = src_centre(OR, scale), src_centre(OC, scale)
    y0, x0 = int(np.floor(fy)), int(np.floor(fx))
    ty, tx = fy - y0, fx - x0
    out = {}

    # nearest: OpenCV truncates the scaled coordinate, it does not round the centre
    ny, nx = min(SRC - 1, int(OR * scale)), min(SRC - 1, int(OC * scale))
    out["NEAREST"] = dict(cells=[(ny, nx, 1.0)], value=float(p[ny, nx]),
                          note="one source pixel, taken whole: OpenCV truncates %d x %.2f to row %d and %d x %.2f to column %d."
                               % (OR, scale, ny, OC, scale, nx))

    # linear: the 2 x 2 around the sample point, weighted by distance
    cells, val = [], 0.0
    for dy in (0, 1):
        for dx in (0, 1):
            wgt = (ty if dy else 1 - ty) * (tx if dx else 1 - tx)
            yy, xx = min(y0 + dy, SRC - 1), min(x0 + dx, SRC - 1)
            cells.append((yy, xx, wgt))
            val += wgt * p[yy, xx]
    out["LINEAR"] = dict(cells=cells, value=val,
                         note="the 2 x 2 around the sample point, each weighted by how close it is.")

    # cubic: 4 x 4, weights from OpenCV's cubic kernel
    wy, wx = cubic_w(ty), cubic_w(tx)
    cells, val = [], 0.0
    for dy in range(4):
        for dx in range(4):
            yy = min(max(y0 - 1 + dy, 0), SRC - 1)
            xx = min(max(x0 - 1 + dx, 0), SRC - 1)
            wgt = wy[dy] * wx[dx]
            cells.append((yy, xx, wgt))
            val += wgt * p[yy, xx]
    out["CUBIC"] = dict(cells=cells, value=val,
                        note="4 x 4, with weights that can go negative: that is what sharpens the edge.")
    return p, out


def area_block():
    """The shrinking case: INTER_AREA averages a whole block into one pixel."""
    p = patch()
    block = p[2:4, 2:4].astype(float)
    small = cv2.resize(p, (SRC // 2, SRC // 2), interpolation=cv2.INTER_AREA)
    return p, block, float(block.mean()), float(small[1, 1])


def grid(f, values, x, y, cell, mark=None, px=12.5):
    """Draw a number grid; mark maps (r, c) -> weight for the cells being read."""
    mark = mark or {}
    lo, hi = float(values.min()), float(values.max())

    def colour_of(r, c, v):
        base = blend(WHITE, INK, 0.12 + 0.55 * (v - lo) / max(hi - lo, 1e-9))
        if (r, c) in mark:
            return blend(base, MARK if mark[(r, c)] > 0 else FLAG, 0.55)
        return base

    def text_of(r, c, v):
        dark = (v - lo) / max(hi - lo, 1e-9) > 0.55 or (r, c) in mark
        return "%d" % v, (WHITE if dark else INK)

    f.grid(values, x, y, cell, colour_of=colour_of, text_of=text_of, px=px)


def gif(out_dir):
    p, flags = contributions()
    scale = SRC / DST
    frames = []
    for name in ("NEAREST", "LINEAR", "CUBIC"):
        d = flags[name]
        real = float(cv2.resize(p, (DST, DST), interpolation=getattr(cv2, "INTER_" + name))[OR, OC])
        f = Frame(W, 520)
        f.text(24, 22, "cv2.INTER_%s: how one new pixel is worked out" % name, 22, "bold")
        f.text(24, 56, "cv2.resize(patch, (%d, %d), interpolation=cv2.INTER_%s)  --  real pixels, %d x %d up to %d x %d"
               % (DST, DST, name, SRC, SRC, DST, DST), 14, "mono", QUIET)

        f.text(24, 92, "the source, 6 x 6", 13, "monob", INK)
        mark = {(r, c): w for r, c, w in d["cells"]}
        grid(f, p.astype(float), 24, 112, 44, mark=mark)
        f.text(24, 396, "the sample point lands at row %.2f, column %.2f" % (src_centre(OR, scale), src_centre(OC, scale)),
               12.5, "mono", QUIET)

        f.text(330, 92, "the weights", 13, "monob", MARK)
        rows = sorted({r for r, _, _ in d["cells"]})
        cols = sorted({c for _, c, _ in d["cells"]})
        wgrid = np.zeros((len(rows), len(cols)))
        for r, c, w in d["cells"]:
            wgrid[rows.index(r), cols.index(c)] += w
        cell = 44 if len(cols) < 4 else 36
        f.grid(wgrid, 330, 112, cell,
               colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(v) * 1.6, .75)),
               text_of=lambda r, c, v: ("%.2f" % v, INK), px=11.5)

        f.text(330, 292, "multiply, then add them up", 13, "monob", INK)
        big_terms = sorted(d["cells"], key=lambda t: -abs(t[2]))[:3]
        for j, (r, c, wgt) in enumerate(big_terms):
            f.text(330, 314 + j * 20, "%6.2f x %3d" % (wgt, p[r, c]), 13, "mono", INK)
        if len(d["cells"]) > 3:
            f.text(330, 314 + 3 * 20, "   ... %d more" % (len(d["cells"]) - 3), 13, "mono", QUIET)
        f.text(330, 400, "= %.1f  ->  %d" % (d["value"], round(d["value"])), 20, "bold", MARK)
        f.text(330, 430, "cv2.resize gives %d, the same" % real if abs(real - d["value"]) <= 1 else "MISMATCH",
               13.5, "monob", GREEN if abs(real - d["value"]) <= 1 else FLAG)

        f.text(600, 92, "the output, 12 x 12", 13, "monob", INK)
        big = cv2.resize(p, (DST, DST), interpolation=getattr(cv2, "INTER_" + name))
        f.image(big, 600, 112, 264, 264, nearest=True)
        f.rect(600 + OC * 22, 112 + OR * 22, 600 + (OC + 1) * 22, 112 + (OR + 1) * 22, outline=FLAG, w=2.5)
        f.text(600, 396, "one pixel of %d, the rest work the same way" % (DST * DST), 12.5, "mono", QUIET)

        f.text(24, 458, d["note"], 15.5, "serif", INK)
        f.text(24, 482, "Blue weights add, orange weights subtract, and they always come to 1.", 15.5, "serif", QUIET)
        frames.append(f)

    # the shrinking case, where the arithmetic is an average
    p, block, mean, real = area_block()
    f = Frame(W, 520)
    f.text(24, 22, "cv2.INTER_AREA: the shrinking case, where a whole block becomes one pixel", 22, "bold")
    f.text(24, 56, "cv2.resize(patch, (%d, %d), interpolation=cv2.INTER_AREA)  --  the same 6 x 6, halved"
           % (SRC // 2, SRC // 2), 14, "mono", QUIET)
    f.text(24, 92, "the source, 6 x 6", 13, "monob", INK)
    grid(f, p.astype(float), 24, 112, 44, mark={(2, 2): 1, (2, 3): 1, (3, 2): 1, (3, 3): 1})
    f.text(330, 92, "the weights", 13, "monob", MARK)
    f.grid(np.full((2, 2), 0.25), 330, 112, 60,
           colour_of=lambda r, c, v: blend(WHITE, MARK, .45),
           text_of=lambda r, c, v: ("0.25", INK), px=13)
    f.text(330, 292, "add them, divide by four", 13, "monob", INK)
    f.text(330, 318, "(%s) / 4" % " + ".join("%d" % v for v in block.flatten()), 13.5, "mono", INK)
    f.text(330, 400, "= %.1f  ->  %d" % (mean, round(mean)), 20, "bold", MARK)
    f.text(330, 430, "cv2.resize gives %d, the same" % real if abs(real - mean) <= 1 else "MISMATCH",
           13.5, "monob", GREEN if abs(real - mean) <= 1 else FLAG)
    f.text(600, 92, "the output, 3 x 3", 13, "monob", INK)
    small = cv2.resize(p, (SRC // 2, SRC // 2), interpolation=cv2.INTER_AREA)
    f.image(small, 600, 112, 264, 264, nearest=True)
    f.rect(600 + 1 * 88, 112 + 1 * 88, 600 + 2 * 88, 112 + 2 * 88, outline=FLAG, w=2.5)
    f.text(24, 458, "Shrinking, nothing is invented: each output pixel is the plain average of the pixels it replaces.", 15.5, "serif", INK)
    f.text(24, 482, "That is why INTER_AREA is the one to reach for when the picture gets smaller.", 15.5, "serif", QUIET)
    frames.append(f)
    return D.save_gif(frames, os.path.join(out_dir, "interp_how.gif"), ms=2600, hold_last=3200)


def check():
    """Every number the slide shows, against cv2."""
    p, flags = contributions()
    for name, d in flags.items():
        real = float(cv2.resize(p, (DST, DST), interpolation=getattr(cv2, "INTER_" + name))[OR, OC])
        assert abs(real - d["value"]) <= 1, (name, real, d["value"])
        print("%-8s hand %.2f   cv2 %.0f   ok" % (name, d["value"], real))
    _, block, mean, real = area_block()
    assert abs(real - mean) <= 1, (mean, real)
    print("%-8s hand %.2f   cv2 %.0f   ok" % ("AREA", mean, real))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "slides_kit"))
    check()
