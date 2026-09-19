# USAGE
# python3 task3_ppmi_svd.py
#
# NLP chapter 3, task 3 - word vectors by counting
# Fill in the TODOs. The worked answer is in solutions/task3_ppmi_svd.py.

import os
import sys
from collections import Counter

import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, _, tier = ND.movie_reviews(200)
tokens = [w.lower() for t in texts for w in word_tokenize(t) if w.isalpha()]
freq = Counter(tokens)
STOP = set(stopwords.words("english"))
keep = [w for w, _ in freq.most_common(2600) if w not in STOP][:2000]
index = {w: i for i, w in enumerate(keep)}
print("corpus %s: %s tokens, %s words kept" % (tier, "{:,}".format(len(tokens)), "{:,}".format(len(keep))))

# ------------------- 1. Count the company -------------------
# TODO 1: fill CO[a, b] with how often word b appears within 4 positions of word a.
CO = np.zeros((len(keep), len(keep)), np.float32)

# ------------------- 2. PPMI -------------------
# TODO 2: turn the counts into PPMI: max(0, log( p(a,b) / (p(a) p(b)) )).
#         p(a,b) = CO / CO.sum(), p(a) = row sums / total, p(b) = column sums / total.
PPMI = np.zeros_like(CO)

# ------------------- 3. Compress -------------------
# TODO 3: TruncatedSVD to 50 components, fit_transform on PPMI.
E = None

# ------------------- 4. The checks -------------------
def cos(a, b):
    va, vb = E[index[a]], E[index[b]]
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))


if E is None:
    print("\nfill in the TODOs above and these checks will run")
else:
    for a, b, c in (("murder", "mystery", "school"), ("school", "student", "murder")):
        if all(w in index for w in (a, b, c)):
            print("cos(%s, %s) = %.3f   cos(%s, %s) = %.3f" % (a, b, cos(a, b), a, c, cos(a, c)))
            assert cos(a, b) > cos(a, c), "%r should be closer to %r than to %r" % (a, b, c)
    print("\nwords that keep the same company came out close together")

# TODO 5: print the five nearest neighbours of three words of your choice.
