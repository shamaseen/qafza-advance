"""The corpora every NLP chapter, script and task loads through.

Three tiers, in order, so nothing in this course ever dies on a missing download:

  1. the real corpus, if it is already on this machine
  2. fetch it once (nltk or scikit-learn), into the usual cache
  3. TINY -- a 24-document corpus written into this file

Every loader returns `(data, tier)` so a script can say which tier its numbers came
from. A figure or a task built on tier 3 is still a real computation on real text; it is
just smaller, and it says so.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# ---------------------------------------------------------------- tier 3, always here
# The four sentences the Text Representation slides use throughout, straight from the
# source deck. Small enough to hold in your head, which is the point.
TOY = ["Dog bites man.", "Man bites dog.", "Dog eats meat.", "Man eats food."]

# 20 labelled sentences: enough to fit a classifier that beats its baseline, no more.
TINY = [
    ("this film is a masterpiece, the acting is superb", 1),
    ("a beautiful, moving story told with real warmth", 1),
    ("brilliant script and a cast at the top of its game", 1),
    ("i loved every minute, easily the best this year", 1),
    ("charming, funny and genuinely surprising", 1),
    ("the photography alone is worth the ticket", 1),
    ("a smart, tightly written thriller that earns its ending", 1),
    ("wonderful performances carry a simple premise", 1),
    ("delightful from the first scene to the last", 1),
    ("gripping, and it stays with you afterwards", 1),
    ("a dull, lifeless mess with nothing to say", 0),
    ("the plot makes no sense and the acting is worse", 0),
    ("i want those two hours of my life back", 0),
    ("badly paced, badly shot, badly acted", 0),
    ("a tired sequel nobody asked for", 0),
    ("the dialogue is painful and the jokes fall flat", 0),
    ("boring, predictable and far too long", 0),
    ("a waste of a good cast on a terrible script", 0),
    ("clumsy effects and a story that goes nowhere", 0),
    ("not funny, not clever, not worth your evening", 0),
]


def find_course_file(rel, start=None, levels=6):
    """Walk up from `start` looking for `rel`, the way the CV tasks do."""
    here = os.path.abspath(start or os.getcwd())
    for _ in range(levels):
        candidate = os.path.join(here, rel)
        if os.path.exists(candidate):
            return candidate
        here = os.path.dirname(here)
    return None


# ------------------------------------------------------------------------ nltk corpora
def ensure_nltk(resource, package=None, tries=3):
    """True if the corpus is usable, downloading it once if it is not."""
    import nltk
    package = package or resource.split("/")[-1]
    for attempt in range(tries):
        try:
            nltk.data.find(resource)
            return True
        except LookupError:
            if attempt == tries - 1:
                return False
            nltk.download(package, quiet=True)
    return False


def tokenise(text):
    """word_tokenize when punkt is here, a regex when it is not.

    Chapter 2 teaches the difference between these two; everywhere else a task only needs
    *some* tokens, and should not die on a machine that has never downloaded punkt.
    """
    if ensure_nltk("tokenizers/punkt"):
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    import re
    return re.findall(r"\w+(?:'\w+)?|[^\w\s]", text)


def sentences(text):
    """sent_tokenize when punkt is here, a regex when it is not."""
    if ensure_nltk("tokenizers/punkt"):
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(text)
    import re
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# enough of a stop list to keep a task running when nltk's corpus is not on the machine
FALLBACK_STOP = set("""a about after all also am an and any are as at be because been but by
can do does for from had has have he her his how i if in into is it its me my no nor not of
on or our out over own same she so some such than that the their them then there these they
this those to too under until up very was we were what when where which who why will with
you your""".split())


def stop_words():
    """(set, tier). nltk's English stop list, or the small one written above."""
    if ensure_nltk("corpora/stopwords"):
        from nltk.corpus import stopwords
        return set(stopwords.words("english")), "nltk stopwords"
    return set(FALLBACK_STOP), "FALLBACK (no stopwords corpus on this machine)"


def movie_reviews(n_per_class=200, seed=0):
    """(texts, labels, tier). 2,000 real reviews, or the 20 sentences of TINY."""
    import random
    if ensure_nltk("corpora/movie_reviews"):
        from nltk.corpus import movie_reviews as mr
        pos = [mr.raw(f) for f in mr.fileids("pos")]
        neg = [mr.raw(f) for f in mr.fileids("neg")]
        rng = random.Random(seed)
        rng.shuffle(pos), rng.shuffle(neg)
        pos, neg = pos[:n_per_class], neg[:n_per_class]
        texts = pos + neg
        labels = [1] * len(pos) + [0] * len(neg)
        return texts, labels, "nltk movie_reviews"
    texts = [t for t, _ in TINY]
    labels = [y for _, y in TINY]
    return texts, labels, "TINY (no corpus on this machine)"


def words(limit=None):
    """A flat token list of a real corpus, for counting. Falls back to TINY."""
    if ensure_nltk("corpora/movie_reviews"):
        from nltk.corpus import movie_reviews as mr
        toks = [w.lower() for w in mr.words()]
        return (toks[:limit] if limit else toks), "nltk movie_reviews"
    toks = [w for t, _ in TINY for w in re.findall(r"[a-z']+", t.lower())]
    return toks, "TINY (no corpus on this machine)"


# ------------------------------------------------------------------- 20 newsgroups
FOUR = ["alt.atheism", "comp.graphics", "sci.med", "soc.religion.christian"]


def newsgroups(categories=None, subset="train"):
    """(texts, labels, names, tier) from scikit-learn, or TINY as two 'categories'."""
    try:
        from sklearn.datasets import fetch_20newsgroups
        bunch = fetch_20newsgroups(subset=subset, categories=categories or FOUR,
                                   remove=("headers", "footers", "quotes"),
                                   shuffle=True, random_state=0)
        return list(bunch.data), list(bunch.target), list(bunch.target_names), "20 newsgroups"
    except Exception as exc:                      # no network and nothing cached
        print("20 newsgroups unavailable (%s), falling back to TINY" % type(exc).__name__,
              file=sys.stderr)
        return ([t for t, _ in TINY], [y for _, y in TINY], ["negative", "positive"],
                "TINY (no newsgroups on this machine)")


# ------------------------------------------------------------------------- Arabic
AR_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰـ]")   # tashkeel + tatweel


def normalise_arabic(text):
    """The four normalisations every Arabic pipeline starts with."""
    text = AR_DIACRITICS.sub("", text)            # strip vowel marks and the stretch mark
    text = re.sub(r"[آأإٱ]", "ا", text)          # alef forms -> alef
    text = re.sub(r"ى", "ي", text)                              # alef maqsura -> ya
    text = re.sub(r"ة", "ه", text)                              # ta marbuta -> ha
    return text


def ajgt():
    """(texts, labels, tier). 1,800 Jordanian tweets, half positive, from data/."""
    path = os.path.join(DATA, "ajgt_1800.csv") if os.path.exists(os.path.join(DATA, "ajgt_1800.csv")) \
        else find_course_file(os.path.join("NLP", "data", "ajgt_1800.csv"))
    if path:
        import csv
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        return [r["text"] for r in rows], [int(r["label"]) for r in rows], "AJGT 1,800 tweets"
    return [], [], "missing (export data/ajgt_1800.csv first)"


if __name__ == "__main__":
    texts, labels, tier = movie_reviews(50)
    print("movie_reviews : %4d docs   %s" % (len(texts), tier))
    toks, tier = words()
    print("words         : %4d tokens, %d types   %s" % (len(toks), len(set(toks)), tier))
    tr, y, names, tier = newsgroups()
    print("newsgroups    : %4d docs   %s   %s" % (len(tr), names, tier))
    ar, ay, tier = ajgt()
    print("ajgt          : %4d tweets   %s" % (len(ar), tier))
    if ar:
        print("  raw        :", ar[0][:60])
        print("  normalised :", normalise_arabic(ar[0])[:60])
