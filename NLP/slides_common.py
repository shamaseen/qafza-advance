"""What every NLP chapter's build.py needs before it can draw anything.

The deck shell and the drawing primitives are the Computer Vision slides kit, unchanged
-- this module only finds it, and adds the two things a text course needs that a vision
course does not: a plot box, and a way to wrap a sentence to a width.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(os.path.dirname(HERE), "Computer Vision", "slides_kit")
for path in (KIT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

import draw as D                                          # noqa: E402
from draw import (Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN,  # noqa: E402,F401
                  MARK_SOFT, FLAG_SOFT)
import deck                                               # noqa: E402,F401

W = 960


def frame(title, say=None, h=470):
    """The house layout: title at the top, one line of context under it."""
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    if say:
        f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def lines(f, x, y, text_lines, px=15.5, gap=24, kind="serif", fill=INK):
    for k, line in enumerate(text_lines):
        f.text(x, y + k * gap, line, px, kind, fill)


def wrap(f, text, width_px, px=15.5, kind="serif"):
    """Greedy wrap by measured width, because a character count lies for a serif."""
    out, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if f.tw(trial, px, kind) <= width_px:
            line = trial
        else:
            out.append(line)
            line = word
    if line:
        out.append(line)
    return out


class Axes:
    """A plot box: data coordinates in, pixels out."""

    def __init__(self, f, x0, y0, x1, y1, xlim, ylim, box=True):
        self.f, self.rect, self.xlim, self.ylim = f, (x0, y0, x1, y1), xlim, ylim
        if box:
            f.rect(x0, y0, x1, y1, outline=RULE)

    def px(self, x, y):
        x0, y0, x1, y1 = self.rect
        (xa, xb), (ya, yb) = self.xlim, self.ylim
        return (x0 + (x - xa) / (xb - xa) * (x1 - x0), y1 - (y - ya) / (yb - ya) * (y1 - y0))

    def line(self, xs, ys, fill=MARK, w=2.0):
        self.f.poly([self.px(x, y) for x, y in zip(xs, ys)], fill=fill, w=w)

    def bar(self, x, y, width, fill=MARK):
        x0, y0 = self.px(x - width / 2, 0)
        x1, y1 = self.px(x + width / 2, y)
        self.f.rect(x0, y1, x1, y0, fill=fill)

    def ticks(self, xs=(), ys=(), xfmt="%g", yfmt="%g", grid=True):
        x0, y0, x1, y1 = self.rect
        for x in xs:
            px, _ = self.px(x, self.ylim[0])
            self.f.line(px, y1, px, y1 + 4, RULE)
            self.f.text(px, y1 + 8, xfmt % x, 11.5, "mono", QUIET, anchor="ma")
        for y in ys:
            _, py = self.px(self.xlim[0], y)
            if grid:
                self.f.line(x0, py, x1, py, FAINT)
            self.f.text(x0 - 8, py, yfmt % y, 11.5, "mono", QUIET, anchor="rm")
