# USAGE
# python3 task3_normalise.py
#
# NLP chapter 3... no, chapter 2, task 3 - normalising, and what it buys
# Fill in the TODOs. The worked answer is in solutions/task3_normalise.py.

import os
import sys

from nltk.stem import PorterStemmer, WordNetLemmatizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

porter, lemma = PorterStemmer(), WordNetLemmatizer()
if not ND.ensure_nltk("corpora/wordnet"):        # the lemmatizer is a dictionary lookup
    print("wordnet is not on this machine and could not be downloaded.")
    print("Run: python3 -m nltk.downloader wordnet omw-1.4")
    print("Stemming needs no data and still works; lemmatising is a dictionary lookup")
    print("and genuinely cannot run without the dictionary.")
    raise SystemExit(0)

# ------------------- 1. The two tools, on words you can check -------------------
# TODO 1: print the stem and the lemma of each of these, and see where they differ.
PROBE = ["studies", "studying", "better", "geese", "was", "universities"]

# ------------------- 2. On a corpus -------------------
texts, _, tier = ND.movie_reviews(50)
tokens = [w.lower() for t in texts for w in ND.tokenise(t) if w.isalpha()]
print("\ncorpus: %s, %s tokens" % (tier, "{:,}".format(len(tokens))))

# TODO 2: build three vocabularies from `tokens`: the words as they are, their Porter
#         stems, and their WordNet lemmas (use pos="v").
vocab_raw = set()
vocab_stem = set()
vocab_lemma = set()

for name, v in (("as written", vocab_raw), ("stemmed", vocab_stem), ("lemmatised", vocab_lemma)):
    if v:
        print("  %-12s %s words" % (name, "{:,}".format(len(v))))

# ------------------- 3. The checks -------------------
if not vocab_raw:
    print("\nfill in the TODOs above and these checks will run")
else:
    assert porter.stem("studies") == "studi", "Porter should chop 'studies' to a non-word"
    assert lemma.lemmatize("studies", "v") == "study", "the lemmatizer should return a real word"
    shrink = 1 - len(vocab_stem) / len(vocab_raw)
    assert shrink >= 0.20, "stemming should cut the vocabulary by at least 20%%, yours cut %.0f%%" % (100 * shrink)
    print("\nstemming cut the vocabulary by %.0f%%" % (100 * shrink))

# TODO 4: say in a comment which of the two you would use for a search engine, and which
#         for a report a person is going to read.
