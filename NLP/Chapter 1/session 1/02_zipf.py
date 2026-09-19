# USAGE
# python3 02_zipf.py
# python3 02_zipf.py --top 20
#
# Count every word in a real corpus and look at how unevenly they are spread. This one
# fact explains stopword lists, vocabulary cuts, and why rare words are always a problem.

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--top", type=int, default=15, help="how many of the commonest words to print")
args = vars(ap.parse_args())

# ------------------- Count the corpus -------------------
tokens, tier = ND.words()
counts = Counter(tokens)
freqs = sorted(counts.values(), reverse=True)
total = sum(freqs)
print("corpus   :", tier)
print("tokens   : {:,}".format(total))
print("types    : {:,}  (different words)".format(len(freqs)))
print("richness : %.4f types per token" % (len(freqs) / total))

# ------------------- The commonest words -------------------
print("\nthe %d commonest words:" % args["top"])
for rank, (word, n) in enumerate(counts.most_common(args["top"]), 1):
    print("  %2d  %-8s %8s   %5.2f%% of the corpus" % (rank, word, "{:,}".format(n), 100 * n / total))

# ------------------- How few words carry half of it -------------------
running = 0
for k, c in enumerate(freqs, 1):
    running += c
    if running >= total / 2:
        break
print("\nhalf of every word in the corpus is one of just %s words," % "{:,}".format(k))
print("out of the %s the corpus uses at all." % "{:,}".format(len(freqs)))

# ------------------- The other end -------------------
once = sum(1 for c in freqs if c == 1)
print("\nwords that appear exactly once: %s  (%.0f%% of the vocabulary)"
      % ("{:,}".format(once), 100 * once / len(freqs)))
print("those are the informative ones, and there is almost no data on any of them.")

# ------------------- Zipf's prediction -------------------
print("\nZipf says frequency is roughly proportional to 1/rank. Checking:")
print("  rank    actual     1st/rank")
for r in (1, 2, 5, 10, 100, 1000):
    if r <= len(freqs):
        print("  %-6d  %8s   %8d" % (r, "{:,}".format(freqs[r - 1]), freqs[0] // r))
