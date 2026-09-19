# USAGE
# python3 02_html_to_text.py
# python3 02_html_to_text.py --file page.html
#
# Getting the text out of a web page, with a regex and with a parser. The regex is
# faster to write and wrong in ways you will not notice until they are in your model.

import argparse
import re

from bs4 import BeautifulSoup

ap = argparse.ArgumentParser()
ap.add_argument("-f", "--file", default=None, help="an HTML file; omit for the built-in sample")
args = vars(ap.parse_args())

SAMPLE = """<html><head><title>Qafza</title>
<style>.hide{display:none}</style><script>var t = "not text";</script></head>
<body><h1>Course&nbsp;notes</h1>
<p>Tokenisation is <b>not</b> as simple as <code>split()</code>.</p>
<!-- a comment nobody should read -->
<ul><li>one</li><li>two</li></ul>
<p>Contact: <a href="mailto:x@qafza.com">x@qafza.com</a>&mdash;or not.</p>
</body></html>"""

html = open(args["file"], encoding="utf-8").read() if args["file"] else SAMPLE
print("the page: %s characters" % "{:,}".format(len(html)))

# ------------------- A regex -------------------
naive = " ".join(re.sub(r"<[^>]+>", " ", html).split())
print("\nre.sub(r\"<[^>]+>\", \" \", html)")
print(" ", naive[:200])
left = re.findall(r"&\w+;|var |display:none", naive)
print("  %s characters, and %d pieces of markup still in there: %s"
      % ("{:,}".format(len(naive)), len(left), left))

# ------------------- A parser -------------------
soup = BeautifulSoup(html, "html.parser")
for tag in soup(["script", "style"]):
    tag.decompose()                     # a parser can also be told what to throw away
text = soup.get_text(" ", strip=True)
print("\nBeautifulSoup(html).get_text()")
print(" ", text[:200])
print("  %s characters, entities decoded, script and style gone" % "{:,}".format(len(text)))

# ------------------- The bits the regex got wrong -------------------
print("\nwhat the parser also gives you for free:")
print("  title  :", soup.title.string if soup.title else "none")
print("  links  :", [a.get("href") for a in soup.find_all("a")])
print("  list   :", [li.get_text() for li in soup.find_all("li")])
print("\nA regex sees angle brackets. A parser sees a document, and the structure in it is")
print("often the data you actually wanted.")
