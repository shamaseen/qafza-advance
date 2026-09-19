# USAGE
# python3 04_spelling.py
# python3 04_spelling.py --word recieve
#
# Norvig's spelling corrector: every string one edit away from the word, kept if the
# corpus has seen it, and the commonest of those wins. Thirty lines, no model.

import argparse
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-w", "--word", default=None, help="a misspelling to correct")
args = vars(ap.parse_args())

# ------------------- The dictionary is just counts -------------------
texts, _, tier = ND.movie_reviews(200)
WORDS = Counter(re.findall(r"[a-z']+", " ".join(texts).lower()))
print("dictionary: %s words, %s tokens, from %s"
      % ("{:,}".format(len(WORDS)), "{:,}".format(sum(WORDS.values())), tier))

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def edits1(word):
    """Every string one edit away: delete, transpose, replace, insert."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return set([a + b[1:] for a, b in splits if b] +
               [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1] +
               [a + c + b[1:] for a, b in splits if b for c in LETTERS] +
               [a + c + b for a, b in splits for c in LETTERS])


def correct(word):
    if word in WORDS:
        return word, "the corpus has it %s times" % "{:,}".format(WORDS[word])
    candidates = edits1(word)
    known = {w for w in candidates if w in WORDS}
    if known:
        best = max(known, key=WORDS.get)
        return best, "%d strings one edit away, %d known, commonest is %r (%s times)" \
            % (len(candidates), len(known), best, "{:,}".format(WORDS[best]))
    return word, "nothing one edit away is in this corpus"


# ------------------- Try it -------------------
probes = [args["word"]] if args["word"] else ["actres", "teh", "beautifull", "wierd", "korrect", "recieve"]
for probe in probes:
    fixed, why = correct(probe)
    arrow = "->" if fixed != probe else "  "
    print("\n%-12s %s %-12s %s" % (probe, arrow, fixed, why))

print("\nThe dictionary is a corpus, so it contains the corpus's own typos. A word that")
print("appears in these reviews is 'correct' here, whatever the dictionary on your shelf says.")
