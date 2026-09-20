# USAGE
# python3 task2_tokenise.py
#
# NLP chapter 2, task 2 - write a tokenizer, then find out where it is wrong
# Fill in the TODOs. The worked answer is in solutions/task2_tokenise.py.

import os
import re
import sys

from nltk.tokenize import word_tokenize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

HAVE_PUNKT = ND.ensure_nltk("tokenizers/punkt")      # the comparison needs it; your tokenizer does not
if not HAVE_PUNKT:
    print("punkt is not on this machine and could not be downloaded.")
    print("Your tokenizer still runs below; the comparison against nltk's is skipped.\n")

texts, _, tier = ND.movie_reviews(10)
sentences = [s for t in texts[:5] for s in ND.sentences(t)][:25]
print("scoring on %d sentences from %s" % (len(sentences), tier))


def my_tokenize(text):
    """Your tokenizer."""
    # TODO 1: return a list of tokens. Start with re.findall(r"\w+", text) and improve it
    #         until it agrees with nltk more often - contractions and abbreviations are
    #         where the disagreements are.
    return []


# ------------------- 2. Compare -------------------
agree = 0
for s in sentences:
    mine, theirs = my_tokenize(s), (word_tokenize(s) if HAVE_PUNKT else my_tokenize(s))
    if mine == theirs:
        agree += 1
share = agree / len(sentences) if sentences else 0
print("your tokenizer agrees with nltk on %d of %d sentences (%.0f%%)"
      % (agree, len(sentences), 100 * share))

# ------------------- 3. Look at a disagreement -------------------
# TODO 2: print the first sentence where you disagree, with both token lists, so you can
#         see what nltk did differently.

# ------------------- 4. The check -------------------
if not my_tokenize("a test"):
    print("\nfill in TODO 1 above and this check will run")
else:
    assert share >= 0.3, ("your tokenizer agrees on only %.0f%% of sentences - look at the "
                          "disagreements and fix the commonest one" % (100 * share))
    print("\ngood enough: it agrees on %.0f%% of them" % (100 * share))
