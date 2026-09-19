# USAGE
# python3 solutions/task1_clean_html.py
#
# NLP chapter 2, task 1 - the worked answer.

import re
import unicodedata

from bs4 import BeautifulSoup

HTML = """<html><head><title>Notes</title>
<style>.hide{display:none}</style><script>var x = 1;</script></head>
<body><h1>Week&nbsp;one</h1>
<p>Tokenisation is <b>not</b> simple.</p>
<!-- ignore me -->
<p>Mail <a href="mailto:x@qafza.com">x@qafza.com</a>&mdash;or not.</p>
</body></html>"""

# ------------------- 1. The regex way -------------------
naive = " ".join(re.sub(r"<[^>]+>", " ", HTML).split())

# ------------------- 2. The parser way -------------------
soup = BeautifulSoup(HTML, "html.parser")
for tag in soup(["script", "style"]):
    tag.decompose()
raw_text = soup.get_text(" ", strip=True)
# &nbsp; decodes to U+00A0, a non-breaking space: it looks exactly like a space and is
# not one, so "Week one" would not match until it is folded to an ordinary space.
clean = unicodedata.normalize("NFKC", raw_text).replace("\u00a0", " ")

print("regex  :", naive[:120])
print("parser :", clean[:120])

# ------------------- 3. The checks -------------------
assert "var x" not in clean, "the script contents are still in the text"
assert "display:none" not in clean, "the stylesheet is still in the text"
assert "&nbsp;" not in clean and "&mdash;" not in clean, "HTML entities were not decoded"
assert "Week one" in clean, "the non-breaking space should have become an ordinary one"
assert len(clean) < len(HTML) / 2, "the cleaned text should be far shorter than the page"
print("\nclean text, %d characters from a %d character page" % (len(clean), len(HTML)))

# what the regex left behind, for comparison
leftovers = [bit for bit in ("var x", "display:none", "&nbsp;", "&mdash;") if bit in naive]
print("the regex left %d of those behind: %s" % (len(leftovers), leftovers))

# ------------------- 4. The structure is data too -------------------
print("\nthe non-breaking space: %r before folding, %r after"
      % (raw_text[raw_text.index("Week"):raw_text.index("Week") + 8],
         clean[clean.index("Week"):clean.index("Week") + 8]))

print("\ntitle :", soup.title.string)
print("links :", [a.get("href") for a in soup.find_all("a")])
# A regex sees angle brackets; a parser sees a document. The title and the links are
# usually worth more than the body text, and only one of these two gives you them.
