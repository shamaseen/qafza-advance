# USAGE
# python3 01_load_corpus.py
# python3 01_load_corpus.py --docs 50
#
# Where the text comes from, what a "document" is, and the three tiers the course uses
# so that nothing here ever dies on a missing download.

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--docs", type=int, default=20, help="how many documents to summarise")
args = vars(ap.parse_args())

# ------------------- The corpus -------------------
texts, labels, tier = ND.movie_reviews(args["docs"] // 2)
print("tier      :", tier)
print("documents :", len(texts))
print("labels    :", {0: labels.count(0), 1: labels.count(1)})

# ------------------- What one document looks like -------------------
doc = texts[0]
print("\nthe first document: %s characters, %d lines" % ("{:,}".format(len(doc)), doc.count("\n") + 1))
print("-" * 70)
print(doc[:300].strip())
print("-" * 70)

# ------------------- The shape of the whole thing -------------------
lengths = [len(t.split()) for t in texts]
lengths.sort()
print("\nlength in words: shortest %d, median %d, longest %d"
      % (lengths[0], lengths[len(lengths) // 2], lengths[-1]))
print("total words    : {:,}".format(sum(lengths)))

# ------------------- The other corpora this course uses -------------------
ng_texts, ng_y, ng_names, ng_tier = ND.newsgroups()
print("\n20 newsgroups  : %s documents across %s  (%s)"
      % ("{:,}".format(len(ng_texts)), ng_names, ng_tier))
ar_texts, ar_labels, ar_tier = ND.ajgt()
print("AJGT (Arabic)  : %s tweets, %d positive  (%s)"
      % ("{:,}".format(len(ar_texts)), sum(ar_labels), ar_tier))
print("\nEvery loader returns the tier it used, so a result can always say where it came from.")
