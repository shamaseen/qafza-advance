# USAGE
# python3 solutions/task2_zipf.py
#
# NLP chapter 1, task 2 - the worked answer.

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

tokens, tier = ND.words()
print("corpus:", tier, "-", "{:,}".format(len(tokens)), "tokens")

# ------------------- 1. Count -------------------
counts = Counter(tokens)
freqs = sorted(counts.values(), reverse=True)
total = sum(freqs)

# ------------------- 2. Half the corpus -------------------
running, k = 0, 0
for k, c in enumerate(freqs, 1):
    running += c
    if running >= total / 2:
        break

# ------------------- 3. Report -------------------
print("types            :", "{:,}".format(len(freqs)))
print("half the corpus  :", "{:,}".format(k), "words   (%.2f%% of the vocabulary)"
      % (100 * k / len(freqs)))
print("the ten commonest:", ", ".join(w for w, _ in counts.most_common(10)))

assert freqs, "fill in TODO 1 first"
assert sum(freqs[:k]) >= total / 2, "your k does not reach half the corpus"
assert sum(freqs[:k - 1]) < total / 2, "a smaller k would have done: yours is not the smallest"
print("\nk is the smallest number of words that covers half the corpus")

# ------------------- 4. The other end of the curve -------------------
once = sum(1 for c in freqs if c == 1)
print("words seen exactly once: %s  (%.0f%% of the vocabulary)"
      % ("{:,}".format(once), 100 * once / len(freqs)))
# So a handful of words carry half the text and tell you almost nothing about its
# topic, while most of the vocabulary is seen once and carries almost all the topic.
# Every decision in chapters 2 and 3 - stopwords, min_df, TF-IDF, subwords - is a
# response to that shape.
