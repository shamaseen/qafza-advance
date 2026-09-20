# USAGE
# python3 solutions/task2_tokenizer_audit.py
#
# NLP chapter 6, task 2 - the worked answer.

import os
import sys
import warnings

warnings.filterwarnings("ignore")

from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
texts, labels, tier = ND.movie_reviews(n_per_class=200)
ar_texts, ar_labels, ar_tier = ND.ajgt()
print("%s, and %s" % (tier, ar_tier))

DOMAIN = ["the patient presented with tachycardia and hypotension",
          "kubernetes pods are crashlooping after the helm upgrade",
          "SELECT id FROM users WHERE created_at > '2024-01-01'",
          "our Q3 EBITDA margin compressed 240bps year over year"]

# ------------------- 1. Pieces per word -------------------
print("\n%-56s %6s %8s %10s" % ("sentence", "words", "pieces", "per word"))
ratios = []
for s in DOMAIN:
    words = len(s.split())
    pieces = tok.tokenize(s)
    ratios.append(len(pieces) / words)
    print("%-56s %6d %8d %10.2f" % (s[:54], words, len(pieces), ratios[-1]))
print("worst: %.2f pieces per word - jargon is spelled out, so it costs positions"
      % max(ratios))
print("  %s" % " ".join(tok.tokenize(DOMAIN[0])))

# ------------------- 2. The same measurement on Arabic -------------------
def per_word(docs):
    words = sum(len(d.split()) for d in docs)
    pieces = sum(len(tok.tokenize(d)) for d in docs)
    return pieces / words


english_ratio = per_word(texts[:200])
arabic_ratio = per_word(ar_texts[:200])

# ------------------- The check -------------------
print("\nEnglish %.2f pieces per word, Arabic %.2f" % (english_ratio, arabic_ratio))
assert arabic_ratio > 2 * english_ratio, \
    "an English tokenizer on Arabic should cost far more pieces per word"
print("the English tokenizer costs %.1f times more pieces on Arabic"
      % (arabic_ratio / english_ratio))

# ------------------- 3. Unknown tokens -------------------
unk = sum(1 for d in ar_texts[:200] for p in tok.tokenize(d) if p == tok.unk_token)
total = sum(len(tok.tokenize(d)) for d in ar_texts[:200])
print("\nunknown tokens in 200 Arabic tweets: %d of %s pieces" % (unk, "{:,}".format(total)))

# TODO 3, answered:
# WordPiece falls back to single characters, and BERT's vocabulary contains the Arabic
# letters, so almost every string can be spelled out: the count above is a handful of
# pieces out of thousands, from emoji and rare symbols. The failure is not
# a missing token, it is a meaningless one: the model gets a sequence of letters where it
# expects word pieces, and nothing in its pretraining taught it what those letter
# sequences mean. Measure pieces per word instead - it goes from about 1.2 to over 3 - and
# compare the model's score against a character n-gram baseline on the same data. A
# pretrained model that cannot beat TF-IDF on character n-grams is being tokenized badly.

# ------------------- 4. What fits in the window -------------------
LIMIT = 512
print("\nat %.2f pieces per word, a %d-position window holds about %d Arabic words"
      % (arabic_ratio, LIMIT, int(LIMIT / arabic_ratio)))
print("the same window holds about %d English words" % int(LIMIT / english_ratio))

# TODO 4, answered:
# A document of 400 words fits in English and is cut roughly in half in Arabic - silently,
# because truncation is the default. The end of every long document is simply not read,
# and the model reports a confident answer about the part it saw. If the label depends on
# the conclusion of a document, which it often does, the score drops for a reason that
# never appears in any error message. Either use an Arabic tokenizer, which brings the
# ratio back to about 1.3, or chunk the document and combine the predictions.
