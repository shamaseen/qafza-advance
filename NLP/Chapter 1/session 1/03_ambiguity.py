# USAGE
# python3 03_ambiguity.py
# python3 03_ambiguity.py --sentence "I saw the man with the telescope"
#
# A grammar small enough to read, and a sentence it can parse two ways. The parser hands
# you both readings; choosing between them needs knowledge the sentence does not contain.

import argparse

import nltk

ap = argparse.ArgumentParser()
ap.add_argument("-s", "--sentence", default="I saw the man with the telescope",
                help="a sentence this small grammar can cover")
args = vars(ap.parse_args())

# ------------------- A grammar you can read -------------------
GRAMMAR = nltk.CFG.fromstring("""
S  -> NP VP
PP -> P NP
NP -> Det N | Det N PP | 'I'
VP -> V NP | VP PP
Det -> 'the' | 'a'
N  -> 'man' | 'telescope' | 'dog' | 'park'
V  -> 'saw' | 'walked'
P  -> 'with' | 'in'
""")

print("the grammar:")
for rule in GRAMMAR.productions():
    print("   ", rule)

# ------------------- Parse -------------------
words = args["sentence"].split()
parser = nltk.ChartParser(GRAMMAR)
try:
    trees = list(parser.parse(words))
except ValueError as exc:
    raise SystemExit("this grammar has no rule for one of those words: %s" % exc)

print("\nsentence :", args["sentence"])
print("parses   :", len(trees))
if not trees:
    raise SystemExit("no parse: the grammar cannot cover that sentence")

# ------------------- What the readings differ on -------------------
for i, tree in enumerate(trees, 1):
    print("\nreading %d" % i)
    print(tree.pformat(margin=70))
    # where the prepositional phrase hangs is the whole difference
    for subtree in tree.subtrees():
        if subtree.label() == "VP" and any(c.label() == "PP" for c in subtree if isinstance(c, nltk.Tree)):
            print("  the PP attaches to the verb: the telescope is how you looked")
        if subtree.label() == "NP" and any(c.label() == "PP" for c in subtree if isinstance(c, nltk.Tree)):
            print("  the PP attaches to the noun: the telescope belongs to the man")

print("\nBoth are grammatical. Nothing in the words decides between them, and a person")
print("picks one instantly from knowing who is likely to be holding a telescope.")
print("That knowledge is the hard part of NLP; the grammar is the easy part.")
