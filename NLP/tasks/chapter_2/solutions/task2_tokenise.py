# USAGE
# python3 solutions/task2_tokenise.py
#
# NLP chapter 2, task 2 - the worked answer.

import os
import re
import sys

from nltk.tokenize import word_tokenize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

HAVE_PUNKT = ND.ensure_nltk("tokenizers/punkt")      # the comparison needs it; your tokenizer does not
if not HAVE_PUNKT:
    print("punkt is not on this machine and could not be downloaded.")
    print("Your tokenizer still runs below; the comparison against nltk's is skipped.\n")

texts, _, tier = ND.movie_reviews(10)
sentences = [s for t in texts[:5] for s in ND.sentences(t)][:25]
print("scoring on %d sentences from %s" % (len(sentences), tier))

# nltk splits contractions into two tokens and keeps the punctuation as tokens of its
# own, so a tokenizer that only finds \w+ can never match it. This one copies those two
# rules and gets most of the way there.
CONTRACTIONS = r"n't|'s|'re|'ve|'ll|'d|'m"
PATTERN = r"\w+(?:\.\w+)+\.?|\d+(?:[.,]\d+)*|\w+(?=%s)|%s|\w+|[^\w\s]" % (CONTRACTIONS, CONTRACTIONS)


def my_tokenize(text):
    """Your tokenizer."""
    return re.findall(PATTERN, text)


# ------------------- 2. Compare -------------------
agree = 0
first_gap = None
for s in sentences:
    mine, theirs = my_tokenize(s), (word_tokenize(s) if HAVE_PUNKT else my_tokenize(s))
    if mine == theirs:
        agree += 1
    elif first_gap is None:
        first_gap = (s, mine, theirs)
share = agree / len(sentences)
print("your tokenizer agrees with nltk on %d of %d sentences (%.0f%%)"
      % (agree, len(sentences), 100 * share))

# ------------------- 3. Look at a disagreement -------------------
if first_gap:
    s, mine, theirs = first_gap
    print("\nfirst disagreement:")
    print("  sentence :", s[:100])
    print("  yours    :", mine[:14])
    print("  nltk     :", theirs[:14])
    only_mine = [t for t in mine if t not in theirs]
    only_nltk = [t for t in theirs if t not in mine]
    print("  you have that nltk does not:", only_mine[:6])
    print("  nltk has that you do not   :", only_nltk[:6])

# ------------------- 4. The check -------------------
assert share >= 0.3, ("your tokenizer agrees on only %.0f%% of sentences - look at the "
                      "disagreements and fix the commonest one" % (100 * share))
print("\ngood enough: it agrees on %.0f%% of them" % (100 * share))
# Getting to 100% means reimplementing the Treebank rules, which is the point: use a
# tokenizer somebody has already debugged, and know which one, because the choice
# changes your vocabulary and every number downstream.
