# USAGE
# python3 task1_text_to_numbers.py
#
# NLP chapter 1, task 1 - text becomes numbers
# Fill in the TODOs. The worked answer is in solutions/task1_text_to_numbers.py.
#
# You build the vocabulary and the count matrix by hand, then check them against
# scikit-learn. If your matrix is right, the assert at the end passes silently.

import re

from sklearn.feature_extraction.text import CountVectorizer

DOCS = ["Dog bites man.", "Man bites dog.", "Dog eats meat.", "Man eats food."]


def tokenise(doc):
    """Lowercase, and keep only the runs of letters."""
    # TODO 1: return a list of lowercase word tokens, dropping punctuation.
    #         re.findall(r"[a-z]+", doc.lower()) is one way.
    return []


# ------------------- 2. The vocabulary -------------------
# TODO 2: build a sorted list of every distinct word across all four documents.
vocab = []

# ------------------- 3. The matrix -------------------
# TODO 3: build a list of rows, one per document. Each row has one count per
#         vocabulary word, in vocabulary order.
matrix = []

# ------------------- 4. Check it -------------------
print("vocabulary:", vocab)
for i, row in enumerate(matrix):
    print("  %s -> %s" % (DOCS[i], row))

reference = CountVectorizer().fit_transform(DOCS).toarray().tolist()
ref_vocab = list(CountVectorizer().fit(DOCS).get_feature_names_out())
if not vocab or not matrix:
    print("\nfill in the TODOs above and this check will run")
    print("sklearn's vocabulary, for reference:", ref_vocab)
else:
    assert vocab == ref_vocab, "your vocabulary is not sklearn's: %s vs %s" % (vocab, ref_vocab)
    assert matrix == reference, "your counts are not sklearn's"
    print("\nyour matrix matches CountVectorizer exactly")

# TODO 5: print whether rows 1 and 2 are identical, and say in a comment why.
