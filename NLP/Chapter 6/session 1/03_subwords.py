# USAGE
# python3 03_subwords.py
# python3 03_subwords.py --vocab 2000 -t "unhappiness is unaffordable"
#
# Train a byte-pair vocabulary on real text in under a second, watch a word split, and
# measure the thing sub-words were invented for: out-of-vocabulary going to zero.

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-v", "--vocab", type=int, default=1000)
ap.add_argument("-t", "--text", default="unhappiness cinematography brilliant qafza zzzquil")
args = vars(ap.parse_args())

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoTokenizer

texts, labels, tier = ND.movie_reviews(n_per_class=300)
print("%s: %s documents" % (tier, "{:,}".format(len(texts))))

# ------------------- Train a vocabulary, three sizes -------------------
PROBE = args["text"].split()
for size in (300, args["vocab"], 8000):
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    t0 = time.perf_counter()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=size, show_progress=False,
                                                      special_tokens=["<unk>"]))
    secs = time.perf_counter() - t0
    print("\nvocabulary %s, trained in %.2f s" % ("{:,}".format(size), secs))
    for w in PROBE:
        pieces = tk.encode(w).tokens
        print("  %-18s %-52s %d piece%s" % (w, " ".join(pieces), len(pieces),
                                            "" if len(pieces) == 1 else "s"))

# ------------------- What it is actually for -------------------
half = len(texts) // 2
train_words = {w for t in texts[:half] for w in t.lower().split()}
held = [w for t in texts[half:] for w in t.lower().split()]
oov = 100 * sum(1 for w in held if w not in train_words) / len(held)
print("\nheld-out words the training vocabulary never saw: %.2f%% of %s tokens"
      % (oov, "{:,}".format(len(held))))

hf = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
unk = sum(1 for w in held if hf.unk_token in hf.tokenize(w))
print("the same words through bert-tiny's WordPiece vocabulary, unknown: %.2f%%"
      % (100 * unk / len(held)))
assert unk == 0, "a sub-word vocabulary should not need <unk> for ordinary English"

pieces_per_word = sum(len(hf.tokenize(w)) for w in held[:5000]) / 5000
print("the price: %.2f pieces per word, so a 200-word document is about %d positions"
      % (pieces_per_word, int(200 * pieces_per_word)))

# ------------------- BPE and WordPiece, side by side -------------------
print("\n%-18s %-34s %s" % ("word", "our BPE (8,000)", "bert-tiny WordPiece (30,522)"))
for w in PROBE:
    print("%-18s %-34s %s" % (w, " ".join(tk.encode(w).tokens), " ".join(hf.tokenize(w))))
print("\nSame idea, different merge rule: BPE merges the commonest pair, WordPiece merges the")
print("pair that most improves a language model's likelihood. The '##' marks a piece that")
print("continues a word, so the split can be undone exactly.")

print("\nThree things worth remembering:")
print("  1. Vocabulary size is a trade: fewer pieces per word against more embedding rows.")
print("  2. The tokenizer belongs to the model. Swapping it invalidates every weight.")
print("  3. Count pieces, not words, when you budget sequence length - especially for a")
print("     language the vocabulary was not trained on, which chapter 6's Arabic slide measures.")
