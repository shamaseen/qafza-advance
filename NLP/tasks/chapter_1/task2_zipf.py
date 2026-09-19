# USAGE
# python3 task2_zipf.py
#
# NLP chapter 1, task 2 - how few words carry half a corpus
# Fill in the TODOs. The worked answer is in solutions/task2_zipf.py.

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

tokens, tier = ND.words()
print("corpus:", tier, "-", "{:,}".format(len(tokens)), "tokens")

# ------------------- 1. Count -------------------
# TODO 1: count how often each word appears, and sort the counts, biggest first.
counts = Counter()
freqs = []

# ------------------- 2. Half the corpus -------------------
# TODO 2: find the smallest k such that the k commonest words account for at least
#         half of all the tokens. Walk the sorted counts and keep a running total.
k = 0

# ------------------- 3. Report -------------------
total = sum(freqs) if freqs else 0
print("types            :", "{:,}".format(len(freqs)))
print("half the corpus  :", "{:,}".format(k), "words")

# the check: k words must reach half, and k-1 words must not
if not freqs or not k:
    print("\nfill in the TODOs above and this check will run")
else:
    assert sum(freqs[:k]) >= total / 2, "your k does not reach half the corpus"
    assert sum(freqs[:k - 1]) < total / 2, "a smaller k would have done: yours is not the smallest"
    print("\nk is the smallest number of words that covers half the corpus")

# TODO 4: print how many words appear exactly once, and what percentage of the
#         vocabulary that is.
