# USAGE
# python3 task1_clean_html.py
#
# NLP chapter 2, task 1 - get the text out of a page
# Fill in the TODOs. The worked answer is in solutions/task1_clean_html.py.

import re

from bs4 import BeautifulSoup

HTML = """<html><head><title>Notes</title>
<style>.hide{display:none}</style><script>var x = 1;</script></head>
<body><h1>Week&nbsp;one</h1>
<p>Tokenisation is <b>not</b> simple.</p>
<!-- ignore me -->
<p>Mail <a href="mailto:x@qafza.com">x@qafza.com</a>&mdash;or not.</p>
</body></html>"""

# ------------------- 1. The regex way -------------------
# TODO 1: strip the tags with a regular expression and collapse the whitespace.
naive = ""

# ------------------- 2. The parser way -------------------
# TODO 2: parse the page, remove the <script> and <style> elements entirely, and take
#         the text. BeautifulSoup(HTML, "html.parser"), then .decompose() on each.
#         One catch: &nbsp; decodes to U+00A0, which looks like a space and is not one.
#         Fold it to an ordinary space, or the "Week one" check below will fail.
clean = ""

print("regex  :", naive[:120])
print("parser :", clean[:120])

# ------------------- 3. The checks -------------------
if not clean:
    print("\nfill in the TODOs above and these checks will run")
else:
    assert "var x" not in clean, "the script contents are still in the text"
    assert "display:none" not in clean, "the stylesheet is still in the text"
    assert "&nbsp;" not in clean and "&mdash;" not in clean, "HTML entities were not decoded"
    assert "Week one" in clean, "the non-breaking space should have become an ordinary one"
    assert len(clean) < len(HTML) / 2, "the cleaned text should be far shorter than the page"
    print("\nclean text, %d characters from a %d character page" % (len(clean), len(HTML)))

# TODO 4: print the page title and every link href, using the parsed document.
