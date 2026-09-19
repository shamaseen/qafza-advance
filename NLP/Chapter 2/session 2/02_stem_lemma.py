# USAGE
# python3 02_stem_lemma.py
# python3 02_stem_lemma.py --words studies,better,geese
#
# Stemmers chop the end off a word. A lemmatizer looks it up, and needs to be told what
# part of speech it is. They disagree more often than you would expect.

import argparse

from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer, WordNetLemmatizer

ap = argparse.ArgumentParser()
ap.add_argument("-w", "--words", default=None, help="comma-separated words of your own")
args = vars(ap.parse_args())

WORDS = (args["words"].split(",") if args["words"] else
         ["studies", "studying", "better", "running", "flies", "happier",
          "geese", "was", "universities", "meeting", "caresses", "ponies"])

porter, snowball, lancaster = PorterStemmer(), SnowballStemmer("english"), LancasterStemmer()
lemma = WordNetLemmatizer()

# ------------------- Four answers per word -------------------
print("%-14s %-12s %-12s %-12s %-12s" % ("word", "Porter", "Snowball", "Lancaster", "WordNet(v)"))
disagree = 0
for w in WORDS:
    row = (porter.stem(w), snowball.stem(w), lancaster.stem(w), lemma.lemmatize(w, "v"))
    if len(set(row)) > 1:
        disagree += 1
    print("%-14s %-12s %-12s %-12s %-12s" % ((w,) + row))
print("\nthe four disagree on %d of the %d words" % (disagree, len(WORDS)))

# ------------------- The part of speech matters -------------------
print("\nthe lemmatizer needs to know the part of speech:")
for w, pos in (("better", "a"), ("better", "v"), ("meeting", "n"), ("meeting", "v"),
               ("saw", "n"), ("saw", "v")):
    print("  lemmatize(%-9s pos=%r) -> %s" % (w + ",", pos, lemma.lemmatize(w, pos)))

# ------------------- What it costs -------------------
print("\nA stemmer is fast and crude: 'studies' and 'studying' both become %r, which is not"
      % porter.stem("studies"))
print("a word, and that is fine if you only ever compare it with other stems.")
print("A lemmatizer gives you real words, needs a tagger in front of it, and is slower.")
print("Use a stemmer for search and retrieval; a lemmatizer when a human will read the output.")
