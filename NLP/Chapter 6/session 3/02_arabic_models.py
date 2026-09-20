# USAGE
# python3 02_arabic_models.py
# python3 02_arabic_models.py -t "الفيلم كان رائعا جدا و الاخراج ممتاز"
#
# What actually changes when the text is Arabic: the tokenizer first, the model second,
# and a character n-gram baseline that is harder to beat than it looks.

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text", default=None)
args = vars(ap.parse_args())

texts, labels, tier = ND.ajgt()
if not texts:
    raise SystemExit("export NLP/data/ajgt_1800.csv first - see NLP/README.md")
SENT = args["text"] or texts[0]
print("%s: %s tweets, %d positive" % (tier, "{:,}".format(len(texts)), sum(labels)))
print("\n%s\n" % SENT)

# ------------------- 1. The tokenizer, which is the whole first problem -------------------
MODELS = [("bert-tiny (English)", "prajjwal1/bert-tiny"),
          ("bert-mini-arabic", "asafaya/bert-mini-arabic"),
          ("AraBERT v02 twitter", "aubmindlab/bert-base-arabertv02-twitter")]
print("%-26s %8s %10s %8s  %s" % ("tokenizer", "pieces", "per word", "unk", "first pieces"))
n_words = len(SENT.split())
counts = {}
for label, name in MODELS:
    try:
        tk = AutoTokenizer.from_pretrained(name)
    except Exception as exc:
        print("%-26s %s" % (label, "not available locally (%s)" % type(exc).__name__))
        continue
    pieces = tk.tokenize(SENT)
    counts[label] = len(pieces)
    unk = sum(1 for p in pieces if p == tk.unk_token)
    print("%-26s %8d %10.1f %8d  %s" % (label, len(pieces), len(pieces) / n_words, unk,
                                        " ".join(pieces[:6])))

if len(counts) > 1:
    eng = counts["bert-tiny (English)"]
    best = min(v for k, v in counts.items() if k != "bert-tiny (English)")
    print("\nThe English tokenizer reports no unknown tokens - it falls back to single letters.")
    print("It spends %d pieces where an Arabic vocabulary spends %d: %.1f times the sequence"
          % (eng, best, eng / best))
    print("length, and since attention costs the square of that, %.1f times the attention work."
          % ((eng / best) ** 2))
    print("Nothing warns you. Count pieces per word on your own text, every time.")

# ------------------- 2. Normalisation, which chapter 2 introduced -------------------
raw_vocab = len({w for t in texts for w in t.split()})
norm_vocab = len({w for t in texts for w in ND.normalise_arabic(t).split()})
print("\nvocabulary over %s tweets: %s raw, %s after alef/ya/tashkeel normalisation (-%.1f%%)"
      % ("{:,}".format(len(texts)), "{:,}".format(raw_vocab), "{:,}".format(norm_vocab),
         100 * (1 - norm_vocab / raw_vocab)))
print("Normalise to match whatever the model was pretrained on. AraBERT ships its own")
print("preprocessor for exactly this reason - a mismatch costs you pieces and accuracy.")

# ------------------- 3. The baseline that is hard to beat -------------------
print("\nfive-fold cross-validation on %s tweets" % "{:,}".format(len(texts)))
norm = [ND.normalise_arabic(t) for t in texts]
y = np.array(labels)
for label, texts_in, kw in (("word TF-IDF", texts, dict(min_df=2)),
                            ("word TF-IDF, normalised", norm, dict(min_df=2)),
                            ("char 3-5 grams", texts, dict(analyzer="char_wb", ngram_range=(3, 5),
                                                           min_df=2)),
                            ("char 3-5 grams, normalised", norm, dict(analyzer="char_wb",
                                                                      ngram_range=(3, 5), min_df=2))):
    t0 = time.perf_counter()
    V = TfidfVectorizer(sublinear_tf=True, **kw).fit_transform(texts_in)
    scores = cross_val_score(LogisticRegression(max_iter=2000), V, y, cv=5)
    print("  %-30s %.1f%% +/- %.1f   %s features   %.1f s"
          % (label, 100 * scores.mean(), 100 * scores.std(), "{:,}".format(V.shape[1]),
             time.perf_counter() - t0))

print("\nCharacter n-grams work on dialect because they do not need the word to be spelled the")
print("way you expect. Jordanian tweets are not MSA: a model pretrained on news carries a")
print("vocabulary this text does not use, and its score will say so.")
print("\nThe order to work in: measure the tokenizer, normalise to match the model, run the")
print("character baseline, and only then decide whether a pretrained Arabic model is worth")
print("its cost. AraBERT and CAMeLBERT are the ones to try, MARBERT if the text is dialect.")
