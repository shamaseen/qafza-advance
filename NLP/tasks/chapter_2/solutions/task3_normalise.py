# USAGE
# python3 solutions/task3_normalise.py
#
# NLP chapter 2, task 3 - the worked answer.

import os
import sys

from nltk.stem import PorterStemmer, WordNetLemmatizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

porter, lemma = PorterStemmer(), WordNetLemmatizer()
if not ND.ensure_nltk("corpora/wordnet"):        # the lemmatizer is a dictionary lookup
    print("wordnet is not on this machine and could not be downloaded.")
    print("Run: python3 -m nltk.downloader wordnet omw-1.4")
    print("Stemming needs no data and still works; lemmatising is a dictionary lookup")
    print("and genuinely cannot run without the dictionary.")
    raise SystemExit(0)

# ------------------- 1. The two tools, on words you can check -------------------
PROBE = ["studies", "studying", "better", "geese", "was", "universities"]
print("%-14s %-12s %-12s" % ("word", "Porter", "WordNet(v)"))
for w in PROBE:
    print("%-14s %-12s %-12s" % (w, porter.stem(w), lemma.lemmatize(w, "v")))

# ------------------- 2. On a corpus -------------------
texts, _, tier = ND.movie_reviews(50)
tokens = [w.lower() for t in texts for w in ND.tokenise(t) if w.isalpha()]
print("\ncorpus: %s, %s tokens" % (tier, "{:,}".format(len(tokens))))

vocab_raw = set(tokens)
vocab_stem = {porter.stem(w) for w in tokens}
vocab_lemma = {lemma.lemmatize(w, "v") for w in tokens}

for name, v in (("as written", vocab_raw), ("stemmed", vocab_stem), ("lemmatised", vocab_lemma)):
    print("  %-12s %s words" % (name, "{:,}".format(len(v))))

# ------------------- 3. The checks -------------------
assert porter.stem("studies") == "studi", "Porter should chop 'studies' to a non-word"
assert lemma.lemmatize("studies", "v") == "study", "the lemmatizer should return a real word"
shrink = 1 - len(vocab_stem) / len(vocab_raw)
assert shrink >= 0.20, "stemming should cut the vocabulary by at least 20%%, yours cut %.0f%%" % (100 * shrink)
print("\nstemming cut the vocabulary by %.0f%%, lemmatising by %.0f%%"
      % (100 * shrink, 100 * (1 - len(vocab_lemma) / len(vocab_raw))))

# ------------------- 4. Which to use -------------------
# A search engine: the stemmer. It is fast, it collapses more forms together, and nobody
# ever sees 'studi' - it only has to match the same stem computed from the query.
# A report somebody reads, or a feature you will explain to a stakeholder: the
# lemmatizer. It returns real words, at the cost of a tagger in front of it and roughly
# ten times the running time.
