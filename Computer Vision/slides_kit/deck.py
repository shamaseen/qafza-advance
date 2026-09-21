"""Build a slide deck from a list of slides, using the shared shell in deck_template.html.

The shell carries the look, the keys (arrows, 1-9 for parts, g, f, p) and the whiteboard
(d draw, b board, e eraser, z undo, c clear), so every chapter's deck behaves the same.

A slide is an HTML <section>. Use the helpers below for the common shapes, and write the
TOC's links as href="#@3" -- @3 is replaced by the number of the first slide in part 3.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "deck_template.html")


def title(byline, heading, lead, footer_left="press &rarr; to start, <b>d</b> to draw, <b>b</b> for a whiteboard"):
    return ('<section class="slide">\n  <p class="byline">%s</p>\n  <h1>%s</h1>\n'
            '  <p class="lead" style="margin-top:22px">%s</p>\n'
            '  <footer><span>%s</span><span>? for every key</span></footer>\n</section>'
            % (byline, heading, lead, footer_left))


def toc(heading, items, note=""):
    """items: [(part, bold, rest)]"""
    rows = "\n".join('    <a href="#@%d"><i>%d</i><span><b>%s</b> %s</span></a>' % (p, p, b, r) for p, b, r in items)
    extra = '\n  <p style="margin-top:18px">%s</p>' % note if note else ""
    return '<section class="slide">\n  <h2>%s</h2>\n  <nav class="toc">\n%s\n  </nav>%s\n</section>' % (heading, rows, extra)


def pic(part, image, say, alt=None):
    return ('<section class="slide pic" data-part="%d">\n  <img src="images/%s" alt="%s">\n'
            '  <p class="say">%s</p>\n</section>' % (part, image, alt or image.split(".")[0].replace("_", " "), say))


def vid(part, video, say, poster=None):
    """A rendered animation. Video, not GIF: the same manim scene is 1.2 MB here and 20 MB as a GIF.

    It autoplays muted and loops, which every browser allows; the poster frame is what a
    printed deck and a headless screenshot show.
    """
    poster_attr = ' poster="images/%s"' % poster if poster else ""
    return ('<section class="slide pic" data-part="%d">\n'
            '  <video src="images/%s"%s autoplay loop muted playsinline></video>\n'
            '  <p class="say">%s</p>\n</section>' % (part, video, poster_attr, say))


def table(part, heading, head, rows, after=""):
    """Any number of columns; every row must have as many cells as the header."""
    assert all(len(r) == len(head) for r in rows), "row/header width mismatch"
    body = "\n".join("    <tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r) for r in rows)
    cols = "".join("<th>%s</th>" % h for h in head)
    extra = '\n  <p style="margin-top:14px">%s</p>' % after if after else ""
    return ('<section class="slide" data-part="%d">\n  <h2>%s</h2>\n  <table class="t">\n'
            '    <tr>%s</tr>\n%s\n  </table>%s\n</section>' % (part, heading, cols, body, extra))


def text(part, heading, paragraphs):
    ps = "\n".join("  <p>%s</p>" % p for p in paragraphs)
    return '<section class="slide" data-part="%d">\n  <h2>%s</h2>\n%s\n</section>' % (part, heading, ps)


def build(path, page_title, slides, parts):
    """Write the deck. Checks that every image exists and every TOC link lands on its part."""
    first = {}
    for n, s in enumerate(slides, 1):
        m = re.search(r'data-part="(\d+)"', s.split(">", 1)[0])
        if m and int(m.group(1)) not in first:
            first[int(m.group(1))] = n
    stage = "\n\n".join(slides)
    stage = re.sub(r'href="#@(\d+)"', lambda m: 'href="#%d"' % first[int(m.group(1))], stage)
    stage = stage.replace('<section class="slide', '<section class="slide on', 1) if 'class="slide on' not in stage else stage
    base = os.path.dirname(os.path.abspath(path))
    missing = [s for s in re.findall(r'src="([^"]+)"', stage) if not os.path.exists(os.path.join(base, s))]
    assert not missing, "missing images: %s" % missing
    assert sorted(first) == list(range(1, parts + 1)), "parts found %s, expected 1..%d" % (sorted(first), parts)
    html = open(TEMPLATE, encoding="utf-8").read()
    html = html.replace("{{TITLE}}", page_title).replace("{{PARTS}}", str(parts)).replace("{{STAGE}}", stage)
    open(path, "w", encoding="utf-8").write(html)
    print("wrote %s: %d slides, parts start at %s" % (os.path.basename(path), len(slides), first))
    return first
