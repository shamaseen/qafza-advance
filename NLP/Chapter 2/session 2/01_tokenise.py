# USAGE
# python3 01_tokenise.py
# python3 01_tokenise.py --text "Dr. Smith isn't coming."
#
# Four tokenizers on one awkward sentence. Whichever you pick changes the vocabulary,
# the matrix, and every number after it.

import argparse

from nltk.tokenize import (word_tokenize, wordpunct_tokenize, regexp_tokenize,
                           TreebankWordTokenizer)

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text",
                default="Dr. Smith isn't coming to the U.S.A. on Jan. 5th; he'll email nlp@qafza.com instead.",
                help="the sentence to tokenise")
args = vars(ap.parse_args())
SENT = args["text"]

print("sentence:", SENT)

# ------------------- Four answers -------------------
RESULTS = [("text.split()", SENT.split()),
           ("nltk.word_tokenize", word_tokenize(SENT)),
           ("wordpunct_tokenize", wordpunct_tokenize(SENT)),
           ("regexp_tokenize(r'\\w+')", regexp_tokenize(SENT, r"\w+")),
           ("TreebankWordTokenizer", TreebankWordTokenizer().tokenize(SENT))]
for name, toks in RESULTS:
    print("\n%-26s %d tokens" % (name, len(toks)))
    print("  ", toks)

# ------------------- Where they disagree -------------------
base = set(RESULTS[1][1])
print("\nagainst nltk.word_tokenize:")
for name, toks in RESULTS:
    only_here = set(toks) - base
    only_there = base - set(toks)
    if name != "nltk.word_tokenize":
        print("  %-26s adds %-28s misses %s" % (name, sorted(only_here)[:3], sorted(only_there)[:3]))

# ------------------- Why it matters -------------------
print("\nwhat each one did with the hard parts:")
for name, toks in RESULTS:
    keeps_usa = "U.S.A." in toks
    splits_contraction = "n't" in toks or "'t" in toks
    keeps_email = any("@" in t and "." in t for t in toks)
    print("  %-26s U.S.A. whole %-6s contraction split %-6s email whole %s"
          % (name, keeps_usa, splits_contraction, keeps_email))
print("\nNone of these is correct in general. Pick one, write it down, and use the same one")
print("for training and for serving - a mismatch there is a bug you will not see in testing.")
