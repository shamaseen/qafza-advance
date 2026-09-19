# USAGE
# python3 03_unicode_normalise.py
# python3 03_unicode_normalise.py --text "café"
#
# Two strings can print identically and compare unequal. Every vocabulary you build
# after that point has two entries for one word.

import argparse
import unicodedata

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text", default=None, help="a string of your own to inspect")
args = vars(ap.parse_args())

PAIRS = [("café", "café", "e-acute as one codepoint, and as e + combining accent"),
         ("ﬁle", "file", "the fi ligature, and two plain letters"),
         ("ＡＢ", "AB", "full-width letters, and ASCII")]

print("%-10s %-10s %-8s %-8s %-8s %s" % ("a", "b", "a == b", "NFC", "NFKC", "what they are"))
for a, b, note in PAIRS:
    nfc = unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)
    nfkc = unicodedata.normalize("NFKC", a) == unicodedata.normalize("NFKC", b)
    print("%-10s %-10s %-8s %-8s %-8s %s" % (a, b, a == b, nfc, nfkc, note))
    print("           %s" % "  ".join("U+%04X" % ord(c) for c in a))
    print("           %s" % "  ".join("U+%04X" % ord(c) for c in b))

# ------------------- The four forms -------------------
probe = args["text"] or "café"
print("\n%r through the four normal forms:" % probe)
for form in ("NFC", "NFD", "NFKC", "NFKD"):
    out = unicodedata.normalize(form, probe)
    print("  %-5s len %d   %s" % (form, len(out), "  ".join("U+%04X" % ord(c) for c in out)))

# ------------------- Why it matters -------------------
words = ["café", "café", "café"]
print("\nvocabulary from %r: %d entries" % (words, len(set(words))))
print("after NFC          : %d entries" % len({unicodedata.normalize("NFC", w) for w in words}))
print("\nNormalise once, at the door, before anything else touches the string.")
