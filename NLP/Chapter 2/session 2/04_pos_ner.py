# USAGE
# python3 04_pos_ner.py
# python3 04_pos_ner.py --text "Qafza opened an office in Amman."
#
# Part-of-speech tags, named entities, and the accuracy of the tagger measured against
# the Penn Treebank's own answers.

import argparse

import nltk
from nltk.corpus import treebank
from nltk.tokenize import word_tokenize

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text",
                default="Qafza opened an office in Amman last March and hired twelve engineers.",
                help="the sentence to tag")
ap.add_argument("-n", "--sentences", type=int, default=200, help="Treebank sentences to score against")
args = vars(ap.parse_args())

# ------------------- Tag one sentence -------------------
tokens = word_tokenize(args["text"])
tagged = nltk.pos_tag(tokens)
print("tags:")
for word, tag in tagged:
    print("  %-14s %s" % (word, tag))

# ------------------- Find the names -------------------
tree = nltk.ne_chunk(tagged)
print("\nnamed entities:")
found = False
for node in tree:
    if isinstance(node, nltk.Tree):
        print("  %-20s %s" % (" ".join(w for w, _ in node), node.label()))
        found = True
if not found:
    print("  none found")

# ------------------- How good is the tagger? -------------------
gold = treebank.tagged_sents()[:args["sentences"]]
hits = total = 0
mistakes = []
for sent in gold:
    words = [w for w, _ in sent]
    for (w, gold_tag), (_, pred) in zip(sent, nltk.pos_tag(words)):
        total += 1
        if pred == gold_tag:
            hits += 1
        elif len(mistakes) < 8:
            mistakes.append((w, gold_tag, pred))

print("\nscored against the Treebank on %d sentences (%s tokens): %.1f%% agreement"
      % (len(gold), "{:,}".format(total), 100 * hits / total))
print("roughly one token in %d is tagged wrong. Eight of them:" % round(1 / (1 - hits / total)))
for w, gold_tag, pred in mistakes:
    print("  %-16s gold %-6s predicted %s" % (w, gold_tag, pred))
print("\nEvery downstream rule inherits those mistakes, which is the argument for measuring")
print("the tagger on your own text before you build anything on top of it.")
