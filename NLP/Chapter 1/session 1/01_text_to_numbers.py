# USAGE
# python3 01_text_to_numbers.py
# python3 01_text_to_numbers.py --text "Dog bites man."
#
# The first thing NLP does to a sentence: split it into tokens, collect a vocabulary,
# and count. Everything in chapters 3 and 4 is a better answer to the same question.

import argparse

from sklearn.feature_extraction.text import CountVectorizer
from nltk.tokenize import word_tokenize

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text", default="Dog bites man.", help="the sentence to look at")
args = vars(ap.parse_args())

DOCS = ["Dog bites man.", "Man bites dog.", "Dog eats meat.", "Man eats food."]

# ------------------- Tokens -------------------
tokens = word_tokenize(args["text"].lower())
print("sentence :", args["text"])
print("tokens   :", tokens, "->", len(tokens), "of them, punctuation included")
print("words    :", [t for t in tokens if t.isalpha()])

# ------------------- A vocabulary -------------------
vec = CountVectorizer()
X = vec.fit_transform(DOCS).toarray()
vocab = list(vec.get_feature_names_out())
print("\nthe four documents:")
for i, d in enumerate(DOCS):
    print("  %d  %s" % (i + 1, d))
print("vocabulary (%d words):" % len(vocab), vocab)

# ------------------- Counting -------------------
print("\nthe count matrix, one row per document:")
print("     " + "  ".join("%-6s" % w for w in vocab))
for i, row in enumerate(X):
    print("  %d  " % (i + 1) + "  ".join("%-6d" % v for v in row))

# ------------------- What it cost us -------------------
print("\nrow 1 :", X[0].tolist(), "  (dog bites man)")
print("row 2 :", X[1].tolist(), "  (man bites dog)")
print("identical:", (X[0] == X[1]).all(), "- counting throws the word order away")

# your sentence, in the same vocabulary
yours = vec.transform([args["text"]]).toarray()[0]
print("\nyour sentence in this vocabulary:", yours.tolist())
unseen = [t for t in tokens if t.isalpha() and t not in vocab]
print("words it does not know:", unseen or "none")
