# USAGE
# python3 solutions/task1_text_to_numbers.py
#
# NLP chapter 1, task 1 - the worked answer.

import re

from sklearn.feature_extraction.text import CountVectorizer

DOCS = ["Dog bites man.", "Man bites dog.", "Dog eats meat.", "Man eats food."]


def tokenise(doc):
    """Lowercase, and keep only the runs of letters."""
    return re.findall(r"[a-z]+", doc.lower())


# ------------------- 2. The vocabulary -------------------
vocab = sorted({w for doc in DOCS for w in tokenise(doc)})

# ------------------- 3. The matrix -------------------
matrix = []
for doc in DOCS:
    words = tokenise(doc)
    matrix.append([words.count(v) for v in vocab])

# ------------------- 4. Check it -------------------
print("vocabulary:", vocab)
for i, row in enumerate(matrix):
    print("  %-16s -> %s" % (DOCS[i], row))

reference = CountVectorizer().fit_transform(DOCS).toarray().tolist()
ref_vocab = list(CountVectorizer().fit(DOCS).get_feature_names_out())
assert vocab == ref_vocab, "your vocabulary is not sklearn's: %s vs %s" % (vocab, ref_vocab)
assert matrix == reference, "your counts are not sklearn's"
print("\nyour matrix matches CountVectorizer exactly")

# ------------------- 5. What counting threw away -------------------
same = matrix[0] == matrix[1]
print("rows 1 and 2 identical:", same)
assert same, "'dog bites man' and 'man bites dog' should count the same"
# Why: a count vector records how many times each word appears and nothing else.
# Word order is not in the representation at all, so two sentences made of the same
# words are the same point in this space. Bag of n-grams (chapter 3) is the first
# repair for this, and attention (chapter 6) is the last one.
