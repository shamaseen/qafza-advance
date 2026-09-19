# USAGE
# python3 solutions/task3_ambiguity.py
#
# NLP chapter 1, task 3 - the worked answer.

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
parser = nltk.ChartParser(GRAMMAR)
counts = [len(list(parser.parse(s.split()))) for s in SENTENCES]

for sent, n in zip(SENTENCES, counts):
    print("%-58s %d parses" % (sent, n))

# ------------------- 2. The check -------------------
assert counts == [1, 2, 4, 8], "expected 1, 2, 4, 8 parses, got %s" % counts
print("\nparses double with every prepositional phrase")

# ------------------- 3. The two readings -------------------
print("\nthe two readings of '%s':" % SENTENCES[1])
for i, tree in enumerate(parser.parse(SENTENCES[1].split()), 1):
    print("\nreading %d" % i)
    print(tree.pformat(margin=70))

# What a human uses to pick one: everything the sentence does not say. Who is likely to
# own a telescope, what was being talked about a moment ago, whether the speaker is
# standing on a hill. None of that is in the words, so no parser can get it from the
# words. This is why the hard part of NLP is knowledge, not grammar - and why the
# models in chapters 5 and 6 spend all their capacity on context.
