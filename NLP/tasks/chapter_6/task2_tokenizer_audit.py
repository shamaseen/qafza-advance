# USAGE
# python3 task2_tokenizer_audit.py
#
# NLP chapter 6, task 2 - audit a tokenizer before you trust a model
# Fill in the TODOs. The worked answer is in solutions/task2_tokenizer_audit.py.

import os
import sys
import warnings

warnings.filterwarnings("ignore")

from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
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
# TODO 1: for each sentence in DOMAIN, print the number of whitespace words, the number of
#         tokenizer pieces, and pieces per word. tok.tokenize(sentence) gives you the pieces.
ratios = []

# ------------------- 2. The same measurement on Arabic -------------------
# TODO 2: compute the average pieces per word for the first 200 English reviews and for the
#         first 200 Arabic tweets, with this same English tokenizer. Print both.
english_ratio = None
arabic_ratio = None

# ------------------- The check -------------------
if arabic_ratio is None or not ratios:
    print("fill in the TODOs above and this check will run")
else:
    print("\nEnglish %.2f pieces per word, Arabic %.2f" % (english_ratio, arabic_ratio))
    assert arabic_ratio > 2 * english_ratio, \
        "an English tokenizer on Arabic should cost far more pieces per word"
    print("the English tokenizer costs %.1f times more pieces on Arabic"
          % (arabic_ratio / english_ratio))

# TODO 3: count how many pieces are the unknown token, tok.unk_token, across those Arabic
#         tweets. The answer is probably zero. In a comment, explain how the model can be
#         badly wrong on this text while never reporting a single unknown token, and what
#         you would measure instead to catch it.

# TODO 4: a 512-position model is given Arabic text at the ratio you measured. How many
#         Arabic words fit? Print the number, and say in a comment what that does to a
#         document that would have fitted comfortably in English.
