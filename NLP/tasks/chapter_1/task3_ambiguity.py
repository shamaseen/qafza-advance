# USAGE
# python3 task3_ambiguity.py
#
# NLP chapter 1, task 3 - counting the readings
# Fill in the TODOs. The worked answer is in solutions/task3_ambiguity.py.
#
# Each prepositional phrase you add can attach in more places than the last. Count how
# fast that gets out of hand.

import nltk

GRAMMAR = nltk.CFG.fromstring("""
S  -> NP VP
PP -> P NP
NP -> Det N | Det N PP | 'I'
VP -> V NP | VP PP
Det -> 'the' | 'a'
N  -> 'man' | 'telescope' | 'dog' | 'park' | 'hill'
V  -> 'saw' | 'walked'
P  -> 'with' | 'in' | 'on'
""")

SENTENCES = [
    "I saw the dog",
    "I saw the man with the telescope",
    "I saw the man in the park with the telescope",
    "I saw the man on the hill with the telescope in the park",
]

# ------------------- 1. Parse each sentence -------------------
# TODO 1: build a chart parser from GRAMMAR, and for each sentence count its parses.
parser = None
counts = []

for sent, n in zip(SENTENCES, counts):
    print("%-58s %d parses" % (sent, n))

# ------------------- 2. The check -------------------
# The number of parses doubles with every prepositional phrase you add.
if not counts:
    print("fill in TODO 1 above and this check will run")
else:
    assert counts == [1, 2, 4, 8], "expected 1, 2, 4, 8 parses, got %s" % counts
    print("\nparses double with every prepositional phrase")

# TODO 3: print the two readings of sentence 2 and say, in a comment, what a human
#         uses to pick one of them.
