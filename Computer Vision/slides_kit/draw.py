"""Drawing and GIF helpers for the Chapter 4 session 1-2 slide visuals.

Frames are drawn at SS x their size and shrunk, so text and lines stay clean.
GIFs share ONE palette taken from a montage of the whole animation, so a colour
that only appears late (a highlight, a result) is never dropped.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SERIF   = "/usr/share/fonts/opentype/stix-word/STIX-Regular.otf"
SERIF_B = "/usr/share/fonts/opentype/stix-word/STIX-Bold.otf"
MONO    = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_B  = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
# Arabic needs its own face: the STIX and JetBrains faces carry no Arabic glyphs.
# Pillow must be built with raqm, or the letters come out unjoined and reversed --
# check it with PIL.features.check("raqm") in any build that draws Arabic.
ARABIC  = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
ARABIC_B = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf"

INK   = (22, 36, 46)
QUIET = (90, 107, 118)
RULE  = (214, 221, 225)
FAINT = (236, 240, 242)
FIELD = (247, 248, 249)
WHITE = (255, 255, 255)
MARK  = (42, 120, 214)
FLAG  = (235, 104, 52)
GREEN = (47, 143, 82)
MARK_SOFT = (214, 229, 247)
FLAG_SOFT = (251, 225, 213)

SS = 2
_fonts = {}


def font(px, kind="serif"):
    key = (round(px * SS), kind)
    if key not in _fonts:
        path = {"serif": SERIF, "bold": SERIF_B, "mono": MONO, "monob": MONO_B,
                "ar": ARABIC, "arb": ARABIC_B}[kind]
        size = key[0]
        if kind in ("serif", "bold"):
            size = int(round(size * 1.12))
        _fonts[key] = ImageFont.truetype(path, size)
    return _fonts[key]


class Frame:
    def __init__(self, w, h, bg=FIELD):
        self.w, self.h = w, h
        self.im = Image.new("RGB", (w * SS, h * SS), bg)
        self.d = ImageDraw.Draw(self.im)

    @staticmethod
    def _p(*v):
        return [x * SS for x in v]

    def line(self, x0, y0, x1, y1, fill=RULE, w=1.0):
        self.d.line(self._p(x0, y0, x1, y1), fill=fill, width=max(1, round(w * SS)))

    def poly(self, pts, fill=MARK, w=2.0):
        self.d.line([c for p in pts for c in self._p(*p)], fill=fill, width=max(1, round(w * SS)), joint="curve")

    def shape(self, pts, fill=None, outline=None, w=1.0):
        """A filled polygon - what an isometric volume is drawn from."""
        self.d.polygon([c for p in pts for c in self._p(*p)], fill=fill, outline=outline,
                       width=max(1, round(w * SS)))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=1.0, r=0):
        box = self._p(x0, y0, x1, y1)
        width = max(1, round(w * SS))
        if r:
            self.d.rounded_rectangle(box, radius=r * SS, fill=fill, outline=outline, width=width)
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=width)

    def dot(self, x, y, r=4, fill=MARK):
        self.d.ellipse(self._p(x - r, y - r, x + r, y + r), fill=fill)

    def text(self, x, y, s, px=15, kind="serif", fill=INK, anchor="la"):
        self.d.text(self._p(x, y), s, font=font(px, kind), fill=fill, anchor=anchor)

    def tw(self, s, px=15, kind="serif"):
        return self.d.textlength(s, font=font(px, kind)) / SS

    def arrow(self, x0, y0, x1, y1, fill=QUIET, w=1.5, head=7):
        self.line(x0, y0, x1, y1, fill, w)
        a = math.atan2(y1 - y0, x1 - x0)
        pts = [(x1, y1), (x1 - head * math.cos(a - .42), y1 - head * math.sin(a - .42)),
               (x1 - head * math.cos(a + .42), y1 - head * math.sin(a + .42))]
        self.d.polygon([c for p in pts for c in self._p(*p)], fill=fill)

    def image(self, arr, x, y, w, h, border=RULE, nearest=False):
        """Paste a numpy image (gray or BGR) into a box, keeping OpenCV's BGR honest."""
        a = np.asarray(arr)
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        pil = Image.fromarray(a[:, :, ::-1].copy() if a.ndim == 3 else a).convert("RGB")
        pil = pil.resize((round(w * SS), round(h * SS)), Image.NEAREST if nearest else Image.LANCZOS)
        self.im.paste(pil, (round(x * SS), round(y * SS)))
        if border:
            self.rect(x, y, x + w, y + h, outline=border, w=1)

    def grid(self, values, x, y, cell, colour_of=None, text_of=None, px=None, line=RULE, kind="mono"):
        """A table of cells; colour_of(r, c, v) -> fill, text_of(r, c, v) -> (str, colour) or None."""
        rows, cols = values.shape
        for r in range(rows):
            for c in range(cols):
                v = values[r, c]
                fill = colour_of(r, c, v) if colour_of else WHITE
                self.rect(x + c * cell, y + r * cell, x + (c + 1) * cell, y + (r + 1) * cell, fill=fill, outline=line, w=0.8)
                if text_of:
                    t = text_of(r, c, v)
                    if t:
                        self.text(x + (c + .5) * cell, y + (r + .5) * cell, t[0], px or cell * .36, kind, t[1], anchor="mm")

    def out(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def gray_fill(v):
    v = int(v)
    return (v, v, v)


def on_gray(v):
    """Readable text colour on a gray cell."""
    return WHITE if int(v) < 128 else INK


def save_png(frame, path):
    frame.out().save(path, optimize=True)


def save_gif(frames, path, ms=90, hold_last=0, hold_first=0):
    """frames: list of PIL RGB images (or Frame). ms: per-frame duration."""
    imgs = [f.out() if isinstance(f, Frame) else f for f in frames]
    # one palette for the whole animation, from a montage of evenly spaced frames
    pick = imgs[::max(1, len(imgs) // 16)][:16]
    tw, th = imgs[0].size
    cols = 4
    montage = Image.new("RGB", (tw * cols, th * math.ceil(len(pick) / cols)), FIELD)
    for k, im in enumerate(pick):
        montage.paste(im, ((k % cols) * tw, (k // cols) * th))
    palette = montage.quantize(colors=255, method=Image.MEDIANCUT)
    q = [im.quantize(palette=palette, dither=Image.NONE) for im in imgs]
    durations = [ms] * len(q)
    if hold_first:
        durations[0] = hold_first
    if hold_last:
        durations[-1] = hold_last
    q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=False, disposal=1)
    return path
