"""Chapter 2 slides:  python3 build.py   (needs nltk, scikit-learn, beautifulsoup4, Pillow)

The seven stages of a pipeline, each drawn from its own output: the HTML is really
parsed, the tokenizers really disagree, the tagger is really scored against the Treebank
gold tags, and the precision and recall on the metrics slide are asserted against
scikit-learn before the frame is written.
"""
import os
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from slides_common import (D, Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN,
                           deck, frame, blend, wrap, Axes, W)
import nlp_data as ND

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)

from nltk.tokenize import word_tokenize, sent_tokenize, regexp_tokenize, TreebankWordTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

TEXTS, LABELS, TIER = ND.movie_reviews(200)

# ================================================================== 1. the pipeline
vec = TfidfVectorizer(min_df=2)
Xall = vec.fit_transform(TEXTS)
Xtr, Xte, ytr, yte = train_test_split(TEXTS, LABELS, test_size=0.3, random_state=0, stratify=LABELS)
v2 = TfidfVectorizer(min_df=2)
clf = LogisticRegression(max_iter=1000).fit(v2.fit_transform(Xtr), ytr)
acc = clf.score(v2.transform(Xte), yte)
raw_tokens = sum(len(word_tokenize(t)) for t in TEXTS[:50])
kept_tokens = sum(len([w for w in word_tokenize(t.lower()) if w.isalpha()]) for t in TEXTS[:50])

STAGES = [("acquire", "%d documents" % len(TEXTS), "reviews, already labelled"),
          ("extract", "%s characters" % "{:,}".format(sum(len(t) for t in TEXTS)), "plain text, no markup left"),
          ("pre-process", "%s tokens -> %s" % ("{:,}".format(raw_tokens), "{:,}".format(kept_tokens)),
           "lowercased, punctuation dropped"),
          ("features", "%s columns" % "{:,}".format(Xall.shape[1]), "TF-IDF, min_df=2"),
          ("model", "%.0f%% accuracy" % (100 * acc), "logistic regression"),
          ("evaluate", "on %d held-out documents" % len(Xte), "never seen in training"),
          ("deploy, watch", "and then it drifts", "chapter 2, last part")]
frames = []
for step in range(1, len(STAGES) + 1):
    f = frame("Seven stages, and the numbers that come out of each",
              "One corpus (%s) walked through the whole pipeline." % TIER, 400)
    for i, (name, value, note) in enumerate(STAGES):
        on = i < step
        x = 24 + i * 133
        f.rect(x, 110, x + 124, 210, fill=blend(WHITE, MARK, .12) if on else FIELD,
               outline=RULE if on else FAINT, r=4)
        f.text(x + 62, 120, name, 13, "bold" if on else "serif", INK if on else RULE, anchor="ma")
        if on:
            for j, line in enumerate(wrap(f, value, 112, 11.5, "mono")):
                f.text(x + 62, 146 + j * 16, line, 11.5, "mono", MARK, anchor="ma")
            for j, line in enumerate(wrap(f, note, 112, 10.5, "serif")):
                f.text(x + 62, 182 + j * 13, line, 10.5, "serif", QUIET, anchor="ma")
        if i < len(STAGES) - 1 and on:
            f.arrow(x + 126, 160, x + 131, 160, QUIET, 1.2, head=4)
    f.text(24, 244, "Every stage throws something away, and every stage can be the one that breaks you. "
           "The model is one box of seven.", 15.5, "serif", INK)
    f.text(24, 272, "Most of the work in a real project is the three boxes to its left, and most of the "
           "surprises are in the two to its right.", 15.5, "serif", INK)
    f.text(24, 308, "This chapter walks them in order. Nothing here is deep learning; all of it survives "
           "into the chapters that are.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "pipeline.gif"), ms=1100, hold_last=2800)

# ============================================================== 2. HTML to text
from bs4 import BeautifulSoup

HTML = """<html><head><title>Qafza</title>
<style>.hide{display:none}</style><script>var t = "not text";</script></head>
<body><h1>Course&nbsp;notes</h1>
<p>Tokenisation is <b>not</b> as simple as <code>split()</code>.</p>
<!-- a comment nobody should read -->
<ul><li>one</li><li>two</li></ul>
<p>Contact: <a href="mailto:x@qafza.com">x@qafza.com</a>&mdash;or not.</p>
</body></html>"""
naive = re.sub(r"<[^>]+>", " ", HTML)
soup_text = BeautifulSoup(HTML, "html.parser").get_text(" ", strip=True)
leftovers = len(re.findall(r"&\w+;|var |display:none", naive))

frames = []
for step in range(3):
    f = frame("Getting the text out of a web page", "The same page, two ways to strip the markup.", 470)
    f.text(24, 96, "the page", 13, "monob", INK)
    for j, line in enumerate(HTML.splitlines()[:7]):
        f.text(24, 118 + j * 18, line[:74], 11, "mono", QUIET)
    if step >= 1:
        f.text(24, 258, "a regex: re.sub(r\"<[^>]+>\", \" \", html)", 13, "monob", FLAG)
        for j, line in enumerate(wrap(f, " ".join(naive.split()), 880, 13, "mono")[:3]):
            f.text(24, 282 + j * 18, line, 13, "mono", INK)
        f.text(24, 342, "%s characters, and %d pieces of markup still in the text "
               "(entities, script, style)" % ("{:,}".format(len(naive.strip())), leftovers),
               12.5, "mono", FLAG)
    if step >= 2:
        f.text(24, 376, "BeautifulSoup(html, \"html.parser\").get_text(\" \", strip=True)", 13, "monob", MARK)
        for j, line in enumerate(wrap(f, soup_text, 880, 13, "mono")[:2]):
            f.text(24, 400 + j * 18, line, 13, "mono", INK)
        f.text(24, 440, "%s characters, entities decoded, script and style gone"
               % "{:,}".format(len(soup_text)), 12.5, "mono", GREEN)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "html_strip.gif"), ms=2000, hold_last=3000)

# ================================================================= 3. unicode
PAIRS = [("caf\u00e9", "cafe\u0301", "e-acute, one codepoint vs two"),
         ("\ufb01le", "file", "the fi ligature vs two letters"),
         ("\uff21\uff22", "AB", "full-width letters vs ASCII")]
f = frame("Two strings that look identical and are not",
          "Normalisation is the step everybody skips once, and only once.", 440)
y = 100
for a, b, note in PAIRS:
    f.text(24, y, repr(a)[1:-1], 17, "serif", INK)
    f.text(190, y, repr(b)[1:-1], 17, "serif", INK)
    f.text(340, y + 2, "equal? %s" % (a == b), 13, "monob", GREEN if a == b else FLAG)
    f.text(470, y + 2, "len %d vs %d" % (len(a), len(b)), 13, "mono", QUIET)
    f.text(600, y + 2, "NFC equal? %s" % (unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)),
           13, "monob", GREEN if unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b) else FLAG)
    f.text(24, y + 24, note, 13, "serif", QUIET)
    f.text(24, y + 44, "  ".join("U+%04X" % ord(c) for c in a) + "    vs    " +
           "  ".join("U+%04X" % ord(c) for c in b), 11.5, "mono", QUIET)
    y += 92
nfkc_fixed = sum(1 for a, b, _ in PAIRS if unicodedata.normalize("NFKC", a) == unicodedata.normalize("NFKC", b))
f.text(24, 380, "NFC composes what can be composed, and fixes the first pair. NFKC also folds "
       "compatibility forms, and fixes %d of the %d." % (nfkc_fixed, len(PAIRS)), 15.5, "serif", INK)
f.text(24, 408, "Normalise once, at the door. Two spellings of the same word are two vocabulary "
       "entries, two weights, and half the evidence each.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "unicode.png"))

# ================================================================ 4. spelling
WORDS = Counter(re.findall(r"[a-z']+", " ".join(TEXTS).lower()))


def edits1(word):
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in letters]
    inserts = [a + c + b for a, b in splits for c in letters]
    return set(deletes + transposes + replaces + inserts)


def correct(word):
    if word in WORDS:
        return word, "already a word"
    known = {w for w in edits1(word) if w in WORDS}
    if known:
        best = max(known, key=WORDS.get)
        return best, "%d candidates one edit away, %d of them known" % (len(edits1(word)), len(known))
    return word, "nothing one edit away is in the corpus"


PROBES = ["actres", "recieve", "teh", "beautifull", "wierd", "korrect"]
results = [(p, ) + correct(p) for p in PROBES]
frames = []
for step in range(1, len(results) + 1):
    f = frame("Spelling correction, from nothing but word counts",
              "Norvig's corrector: every string one edit away, kept if the corpus has seen it.", 430)
    f.text(24, 96, "vocabulary built from %s: %s words, %s tokens"
           % (TIER, "{:,}".format(len(WORDS)), "{:,}".format(sum(WORDS.values()))), 13, "mono", QUIET)
    for i, (probe, fixed, note) in enumerate(results[:step]):
        y = 128 + i * 46
        f.text(24, y, probe, 16, "monob", FLAG)
        f.arrow(150, y + 10, 190, y + 10, QUIET, 1.5)
        f.text(206, y, fixed, 16, "monob", GREEN if fixed != probe else QUIET)
        f.text(340, y + 2, note, 13, "serif", QUIET)
        if fixed != probe:
            f.text(820, y + 2, "seen %s times" % "{:,}".format(WORDS[fixed]), 12, "mono", QUIET)
    f.text(24, 402, "The last one is the honest case: %s is not corrected, because nothing one edit "
           "away from it is in this corpus." % results[-1][0], 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "spelling.gif"), ms=1200, hold_last=3000)

# ============================================================== 5. sentence split
PARA = ("Dr. Smith moved to the U.S.A. in 1999. He paid $3.14 for a coffee... "
        "Then he wrote to prof. Jones about N.L.P. and waited.")
naive_sents = [s.strip() for s in PARA.split(".") if s.strip()]
punkt_sents = sent_tokenize(PARA)
f = frame("Where does a sentence end?",
          "One paragraph, split on the full stop and split by punkt.", 430)
f.text(24, 96, PARA[:100], 15, "serif", INK)
f.text(24, 118, PARA[100:], 15, "serif", INK)
f.text(24, 160, "text.split(\".\")", 13, "monob", FLAG)
for i, s in enumerate(naive_sents[:6]):
    f.text(44, 184 + i * 20, "%d  %s" % (i + 1, s[:60]), 12.5, "mono", QUIET)
f.text(24, 310, "%d fragments, and none of the abbreviations survived" % len(naive_sents), 13, "monob", FLAG)
f.text(500, 160, "nltk.sent_tokenize", 13, "monob", MARK)
for i, s in enumerate(punkt_sents):
    for j, line in enumerate(wrap(f, "%d  %s" % (i + 1, s), 420, 12.5, "mono")):
        f.text(520, 184 + i * 40 + j * 18, line, 12.5, "mono", QUIET)
f.text(500, 310, "%d sentences, abbreviations kept whole" % len(punkt_sents), 13, "monob", GREEN)
f.text(24, 356, "Punkt is a model, not a rule: it was trained on where full stops really end sentences, "
       "and it knows Dr. and U.S.A.", 15.5, "serif", INK)
f.text(24, 384, "are not the end of one. Splitting on a full stop costs you %d false sentence breaks in "
       "two lines of text." % (len(naive_sents) - len(punkt_sents)), 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "sent_split.png"))

# ================================================================= 6. tokenisers
SENT = "Dr. Smith isn't coming to the U.S.A. on Jan. 5th; he'll email nlp@qafza.com instead."
TOKENISERS = [("text.split()", SENT.split()),
              ("nltk.word_tokenize", word_tokenize(SENT)),
              ("regexp_tokenize(r\"\\w+\")", regexp_tokenize(SENT, r"\w+")),
              ("TreebankWordTokenizer", TreebankWordTokenizer().tokenize(SENT))]
frames = []
for step in range(1, len(TOKENISERS) + 1):
    f = frame("Four tokenizers, four different answers",
              "One awkward sentence: abbreviations, a contraction, an email address.", 470)
    f.text(24, 96, SENT, 15, "serif", INK)
    for i, (name, toks) in enumerate(TOKENISERS[:step]):
        y = 140 + i * 78
        f.text(24, y, name, 13, "monob", MARK)
        f.text(880, y, "%d tokens" % len(toks), 13, "monob", INK, anchor="ra")
        x = 24
        for t in toks:
            wpx = f.tw(t, 12, "mono") + 14
            if x + wpx > 900:
                break
            f.rect(x, y + 22, x + wpx, y + 46, fill=blend(WHITE, MARK, .10), outline=RULE, r=3)
            f.text(x + wpx / 2, y + 27, t, 12, "mono", INK, anchor="ma")
            x += wpx + 4
    f.text(24, 452, "split() keeps \"U.S.A.\" but also keeps \"instead.\"; word_tokenize splits \"isn't\" into "
           "is + n't; \\w+ throws the email address apart.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "tokenise.gif"), ms=1500, hold_last=3000)

# ============================================================== 7. stem and lemma
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer, WordNetLemmatizer

PROBE_WORDS = ["studies", "studying", "better", "running", "flies", "happier",
               "geese", "was", "universities", "meeting", "caresses", "ponies"]
porter, snowball, lancaster = PorterStemmer(), SnowballStemmer("english"), LancasterStemmer()
lemma = WordNetLemmatizer()
rows = []
for w in PROBE_WORDS:
    rows.append((w, porter.stem(w), snowball.stem(w), lancaster.stem(w), lemma.lemmatize(w, "v")))
disagree = sum(1 for r in rows if len({r[1], r[2], r[3], r[4]}) > 1)

f = frame("Cutting a word down: four ways, four answers",
          "Stemmers chop; a lemmatizer looks the word up and needs to know its part of speech.", 470)
HEAD = ["word", "Porter", "Snowball", "Lancaster", "WordNet (verb)"]
for j, h in enumerate(HEAD):
    f.text(30 + j * 186, 96, h, 13, "monob", MARK if j else INK)
for i, row in enumerate(rows):
    y = 120 + i * 25
    for j, cell in enumerate(row):
        odd = j > 0 and cell != row[0]
        f.text(30 + j * 186, y, cell, 13.5, "mono" if j else "monob",
               INK if j == 0 else (FLAG if odd else QUIET))
f.text(24, 428, "The four disagree on %d of the %d words. Porter turns 'studies' into '%s'; the lemmatizer "
       "returns '%s'." % (disagree, len(rows), porter.stem("studies"), lemma.lemmatize("studies", "v")),
       15.5, "serif", INK)
f.text(24, 452, "'better' only becomes 'good' if you tell the lemmatizer it is an adjective: %s."
       % lemma.lemmatize("better", "a"), 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "stem_lemma.png"))

# ================================================================ 8. stopwords
from nltk.corpus import stopwords

STOP = set(stopwords.words("english"))
sample = TEXTS[0]
sample_toks = [w for w in word_tokenize(sample.lower()) if w.isalpha()]
kept = [w for w in sample_toks if w not in STOP]


def score(strip_stop, keep_negations=False):
    stop = set()
    if strip_stop:
        stop = set(STOP)
        if keep_negations:
            stop -= {"not", "no", "nor", "never", "n't"}
    v = TfidfVectorizer(min_df=2, stop_words=list(stop) if stop else None)
    m = LogisticRegression(max_iter=1000).fit(v.fit_transform(Xtr), ytr)
    return float(m.score(v.transform(Xte), yte))


acc_with = score(False)
acc_without = score(True)
acc_keep_not = score(True, keep_negations=True)
STEPS = [("keep every word", acc_with, "%s tokens in this review" % "{:,}".format(len(sample_toks))),
         ("drop the %d stopwords" % len(STOP), acc_without,
          "%s tokens left, %.0f%% thrown away" % ("{:,}".format(len(kept)),
                                                  100 * (1 - len(kept) / len(sample_toks)))),
         ("drop them, but keep the negations", acc_keep_not, "'not', 'no', 'never', \"n't\" stay")]
frames = []
for step in range(1, len(STEPS) + 1):
    f = frame("Stopwords: what removing them actually costs",
              "The same model, the same split, three vocabularies.", 470)
    f.text(24, 96, "one review, before and after", 13, "monob", INK)
    f.text(24, 120, wrap(f, " ".join(sample_toks[:24]), 900, 13, "mono")[0], 13, "mono", QUIET)
    f.text(24, 144, wrap(f, " ".join(kept[:20]), 900, 13, "mono")[0], 13, "mono", INK)
    for i, (name, a, note) in enumerate(STEPS[:step]):
        y = 190 + i * 74
        f.rect(24, y, 936, y + 62, fill=blend(WHITE, MARK, .06), outline=RULE, r=4)
        f.text(40, y + 10, name, 15, "bold", INK)
        f.text(40, y + 34, note, 13, "mono", QUIET)
        f.rect(600, y + 18, 600 + 240 * a, y + 40, fill=blend(WHITE, MARK, .5))
        f.rect(600, y + 18, 840, y + 40, outline=RULE)
        f.text(screen_x := 860, y + 18, "%.1f%%" % (100 * a), 16, "bold", INK)
    f.text(24, 424, "Removing stopwords cut the review by %.0f%% and moved accuracy by %+.1f points."
           % (100 * (1 - len(kept) / len(sample_toks)), 100 * (acc_without - acc_with)), 15.5, "serif", INK)
    f.text(24, 448, "The list contains 'not'. On a sentiment task that is the word you least want to lose - "
           "keeping the negations scores %.1f%%." % (100 * acc_keep_not), 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "stopwords.gif"), ms=1600, hold_last=3000)

# ================================================================= 9. POS and NER
import nltk
from nltk.corpus import treebank

TAG_SENT = "Qafza opened an office in Amman last March and hired twelve engineers."
tagged = nltk.pos_tag(word_tokenize(TAG_SENT))
chunks = nltk.ne_chunk(tagged)
ents = [(" ".join(w for w, _ in t), t.label()) for t in chunks if isinstance(t, nltk.Tree)]

gold = treebank.tagged_sents()[:200]
hits = total = 0
for sent in gold:
    words = [w for w, _ in sent]
    for (w, gold_tag), (_, pred) in zip(sent, nltk.pos_tag(words)):
        total += 1
        hits += pred == gold_tag
tag_acc = hits / total

f = frame("Tags, and the names inside a sentence",
          "nltk.pos_tag labels every token; nltk.ne_chunk groups the ones that name something.", 440)
x = 24
for word, tag in tagged:
    wpx = max(f.tw(word, 14, "serif"), f.tw(tag, 11.5, "mono")) + 16
    if x + wpx > 930:
        break
    f.rect(x, 100, x + wpx, 152, fill=blend(WHITE, MARK, .08), outline=RULE, r=3)
    f.text(x + wpx / 2, 106, word, 14, "serif", INK, anchor="ma")
    f.text(x + wpx / 2, 130, tag, 11.5, "mono", MARK, anchor="ma")
    x += wpx + 5
f.text(24, 172, "the tags are Penn Treebank: NNP proper noun, VBD past-tense verb, CD number, IN preposition",
       12.5, "mono", QUIET)
f.text(24, 210, "named entities found", 13, "monob", MARK)
for i, (text, label) in enumerate(ents):
    f.rect(24 + i * 220, 234, 24 + i * 220 + 200, 272, fill=blend(WHITE, GREEN, .12), outline=RULE, r=3)
    f.text(124 + i * 220, 240, text, 14, "serif", INK, anchor="ma")
    f.text(124 + i * 220, 258, label, 11.5, "mono", GREEN, anchor="ma")
f.text(24, 306, "Scored against the Treebank's own tags on %d sentences (%s tokens), nltk.pos_tag agrees "
       "%.1f%% of the time." % (len(gold), "{:,}".format(total), 100 * tag_acc), 15.5, "serif", INK)
f.text(24, 334, "That is good, and it is not perfect: roughly one token in %d is tagged wrong, and "
       "anything downstream inherits it." % round(1 / (1 - tag_acc)), 15.5, "serif", INK)
f.text(24, 366, "It also got one wrong here: nltk calls Qafza a %s. Off-the-shelf NER knows the names it "
       "was trained on, and yours is not one." % ents[0][1].lower(), 15.5, "serif", INK)
f.text(24, 396, "Tags feed rules ('adjective next to a product name'), features, and the chunkers that "
       "pull structured records out of prose.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "pos_ner.png"))

# ================================================================== 10. metrics
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

pred = clf.predict(v2.transform(Xte))
cm = confusion_matrix(yte, pred)
tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
sk_p, sk_r, sk_f, _ = precision_recall_fscore_support(yte, pred, average="binary")
assert abs(precision - sk_p) < 1e-12 and abs(recall - sk_r) < 1e-12 and abs(f1 - sk_f) < 1e-12, \
    "the hand metrics and sklearn's disagree"

CELLS = [("true negative", tn, 0, 0), ("false positive", fp, 0, 1),
         ("false negative", fn, 1, 0), ("true positive", tp, 1, 1)]
METRIC_STEPS = [("the confusion matrix", [], ""),
                ("precision", [1, 2], "of everything we called positive, how much was: %d / (%d + %d) = %.3f"
                 % (tp, tp, fp, precision)),
                ("recall", [2, 3], "of everything that was positive, how much we caught: %d / (%d + %d) = %.3f"
                 % (tp, tp, fn, recall)),
                ("F1", [1, 2, 3], "their harmonic mean: 2PR / (P + R) = %.3f" % f1)]
frames = []
for step, (name, highlight, formula) in enumerate(METRIC_STEPS):
    f = frame("Precision, recall and F1, from the four numbers that matter",
              "A real model on %d held-out reviews." % len(yte), 440)
    for label, value, r, c in CELLS:
        idx = r * 2 + c
        x, y = 150 + c * 200, 120 + r * 100
        hot = idx in highlight
        f.rect(x, y, x + 190, y + 90, fill=blend(WHITE, MARK if hot else FAINT, .45 if hot else .6),
               outline=RULE, r=4)
        f.text(x + 95, y + 14, label, 12.5, "mono", INK, anchor="ma")
        f.text(x + 95, y + 40, str(value), 26, "bold", INK, anchor="ma")
    f.text(150, 100, "predicted negative", 12, "mono", QUIET)
    f.text(350, 100, "predicted positive", 12, "mono", QUIET)
    f.text(140, 160, "really", 12, "mono", QUIET, anchor="ra")
    f.text(140, 176, "negative", 12, "mono", QUIET, anchor="ra")
    f.text(140, 260, "really", 12, "mono", QUIET, anchor="ra")
    f.text(140, 276, "positive", 12, "mono", QUIET, anchor="ra")
    if step:
        f.text(560, 140, name, 20, "bold", MARK)
        for j, line in enumerate(wrap(f, formula, 360, 14, "serif")):
            f.text(560, 176 + j * 22, line, 14, "serif", INK)
        f.text(560, 250, "sklearn agrees to 12 decimal places", 12.5, "mono", GREEN)
    f.text(24, 340, "Accuracy alone would be %.1f%%. It hides which mistake you are making, and the two "
           "mistakes rarely cost the same." % (100 * (tp + tn) / len(yte)), 15.5, "serif", INK)
    f.text(24, 368, "A spam filter that deletes one real invoice is worse than one that lets ten adverts "
           "through, and only precision and recall say so.", 15.5, "serif", INK)
    f.text(24, 404, "Every number here was computed from the four cells and then checked against "
           "precision_recall_fscore_support.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "metrics.gif"), ms=1800, hold_last=3200)

# =============================================================== 11. the baseline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# one topic against the rest, cut to one document in ten: what a real queue looks like
ng_texts, ng_y, ng_names, _ = ND.newsgroups(subset="train")
RARE = ng_names.index("sci.med") if "sci.med" in ng_names else 0
pos_docs = [t for t, l in zip(ng_texts, ng_y) if l == RARE]
neg_docs = [t for t, l in zip(ng_texts, ng_y) if l != RARE]
imb_texts = neg_docs + pos_docs[:int(len(neg_docs) / 9)]
imb_labels = [0] * len(neg_docs) + [1] * int(len(neg_docs) / 9)
itr, ite, iytr, iyte = train_test_split(imb_texts, imb_labels, test_size=0.3, random_state=0,
                                        stratify=imb_labels)
d_pred = DummyClassifier(strategy="most_frequent").fit(itr, iytr).predict(ite)
iv = TfidfVectorizer(min_df=2, sublinear_tf=True)
real = LogisticRegression(max_iter=2000, class_weight="balanced").fit(iv.fit_transform(itr), iytr)
r_pred = real.predict(iv.transform(ite))

f = frame("The baseline that makes accuracy useless",
          "One topic against the rest, one document in ten: the shape of a real inbox, fraud feed or "
          "ticket queue.", 452)
BARS = [("always answer 'not this topic'", accuracy_score(iyte, d_pred),
         f1_score(iyte, d_pred, zero_division=0), FLAG),
        ("a model that actually tries", accuracy_score(iyte, r_pred), f1_score(iyte, r_pred), MARK)]
for i, (name, a, fone, col) in enumerate(BARS):
    y = 112 + i * 118
    f.text(24, y, name, 16, "bold", INK)
    for j, (metric, value) in enumerate((("accuracy", a), ("F1 on the rare class", fone))):
        yy = y + 30 + j * 34
        f.text(40, yy, metric, 13, "mono", QUIET)
        f.rect(300, yy, 300 + 420 * value, yy + 22, fill=blend(WHITE, col, .5))
        f.rect(300, yy, 720, yy + 22, outline=RULE)
        f.text(736, yy, "%.3f" % value, 15, "monob", INK)
f.text(24, 366, "The do-nothing answer scores %.1f%% accuracy and an F1 of %.3f: it never once gets the "
       "class you care about right."
       % (100 * accuracy_score(iyte, d_pred), f1_score(iyte, d_pred, zero_division=0)), 15.5, "serif", INK)
f.text(24, 392, "The model adds %.1f points of accuracy, which is not the story. The story is F1 %.3f "
       "against %.3f: precision %.2f, recall %.2f."
       % (100 * (accuracy_score(iyte, r_pred) - accuracy_score(iyte, d_pred)), f1_score(iyte, r_pred),
          f1_score(iyte, d_pred, zero_division=0), precision_score(iyte, r_pred),
          recall_score(iyte, r_pred)), 15.5, "serif", INK)
f.text(24, 424, "Report the baseline next to your number, always. Without it, %.0f%% sounds like a result."
       % (100 * accuracy_score(iyte, d_pred)), 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "imbalance.png"))

# ==================================================================== 12. drift
tr_texts, tr_y, names, _ = ND.newsgroups(subset="train")
te_texts, te_y, _, _ = ND.newsgroups(subset="test")
# split the training period in two, so "held out" really means held out
fit_x, hold_x, fit_y, hold_y = train_test_split(tr_texts, tr_y, test_size=0.25,
                                                random_state=0, stratify=tr_y)
dv = TfidfVectorizer(min_df=2)
dclf = LogisticRegression(max_iter=1000).fit(dv.fit_transform(fit_x), fit_y)
in_sample = dclf.score(dv.transform(fit_x), fit_y)
same_period = dclf.score(dv.transform(hold_x), hold_y)
held_out = dclf.score(dv.transform(te_texts), te_y)
frames = []
DRIFT = [("on the messages it trained on", in_sample, MARK),
         ("on held-out messages from the same period", same_period, MARK),
         ("on messages posted later", held_out, FLAG)]
for step in range(1, len(DRIFT) + 1):
    f = frame("The number you report is not the number you get",
              "20 newsgroups is split by time: the test set was posted after the training set.", 420)
    for i, (name, value, col) in enumerate(DRIFT[:step]):
        y = 110 + i * 70
        f.text(24, y, name, 15, "serif", INK)
        f.rect(420, y, 420 + 420 * value, y + 26, fill=blend(WHITE, col, .5))
        f.rect(420, y, 840, y + 26, outline=RULE)
        f.text(856, y + 2, "%.1f%%" % (100 * value), 16, "bold", INK)
    f.text(24, 326, "Held out from the same period it scores %.1f%%. On messages posted later, the same "
           "model scores %.1f%%, falling by %.0f points"
           % (100 * same_period, 100 * held_out, 100 * (same_period - held_out)), 15.5, "serif", INK)
    f.text(24, 350, "that no held-out split would ever have shown you.", 15.5, "serif", INK)
    f.text(24, 380, "Nothing broke. The world moved and the model did not. That is why the last stage of "
           "the pipeline is a monitor, not a launch party.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "drift.gif"), ms=1500, hold_last=3000)

# ================================================================== 13. Arabic
from PIL import features as pil_features

assert pil_features.check("raqm"), "Pillow needs raqm, or Arabic renders unjoined and backwards"
ar_texts, ar_labels, ar_tier = ND.ajgt()
changed = [t for t in ar_texts if ND.normalise_arabic(t) != t]
vocab_raw = {w for t in ar_texts for w in t.split()}
vocab_norm = {w for t in ar_texts for w in ND.normalise_arabic(t).split()}
example = changed[0]

f = frame("The same pipeline, in Arabic",
          "%s. Every step above still applies; three of them need different assumptions." % ar_tier, 486)
f.text(24, 100, "before normalising", 13, "monob", FLAG)
f.text(930, 128, example[:64], 19, "ar", INK, anchor="ra")
f.text(24, 168, "after normalising", 13, "monob", MARK)
f.text(930, 196, ND.normalise_arabic(example)[:64], 19, "ar", INK, anchor="ra")
ROWS = [("strip tashkeel and tatweel", "the vowel marks and the stretch character are decoration"),
        ("fold the alef forms", "\u0623 \u0625 \u0622 all become \u0627, because people type them interchangeably"),
        ("alef maqsura to ya, ta marbuta to ha", "the same word, two endings, depending on the writer")]
for i, (head, body) in enumerate(ROWS):
    y = 240 + i * 34
    f.text(24, y, head, 14, "bold", INK)
    parts = body.split("\u0623 \u0625 \u0622")
    if len(parts) > 1:
        f.text(360, y, "the three hamza forms all become alef, because people type them interchangeably",
               14, "serif", QUIET)
    else:
        f.text(360, y, body, 14, "serif", QUIET)
f.text(24, 366, "Normalisation changes %d of the %s tweets and takes the vocabulary from %s words to %s."
       % (len(changed), "{:,}".format(len(ar_texts)), "{:,}".format(len(vocab_raw)),
          "{:,}".format(len(vocab_norm))), 15.5, "serif", INK)
f.text(24, 394, "A %.1f%% cut sounds small. It is %d words that were splitting their evidence in two,"
       % (100 * (1 - len(vocab_norm) / len(vocab_raw)), len(vocab_raw) - len(vocab_norm)), 15.5, "serif", INK)
f.text(24, 418, "and every one of them is now a single feature with twice the evidence behind it.",
       15.5, "serif", INK)
f.text(24, 450, "What does not transfer: the English stopword list, the Porter stemmer, and any tokenizer "
       "that assumes a space separates words.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "arabic_normalise.png"))

print("chapter 2: html %d->%d chars | punkt %d vs naive %d sentences | tokenisers %s | "
      "stem/lemma disagree on %d/%d | stopwords %.1f%%->%.1f%% (keep negations %.1f%%) | tagger %.1f%% | "
      "P %.3f R %.3f F1 %.3f | imbalance %.0f%% acc / %.2f F1 | drift %.1f%% in-sample / %.1f%% same period / %.1f%% later | arabic %d changed"
      % (len(naive.strip()), len(soup_text), len(punkt_sents), len(naive_sents),
         [len(t) for _, t in TOKENISERS], disagree, len(rows), 100 * acc_with, 100 * acc_without,
         100 * acc_keep_not, 100 * tag_acc, precision, recall, f1,
         100 * accuracy_score(iyte, d_pred), f1_score(iyte, d_pred, zero_division=0),
         100 * in_sample, 100 * same_period, 100 * held_out, len(changed)))

# ========================================================================= the deck
slides = [
    deck.title("Qafza advanced course, NLP chapter 2", "The NLP Pipeline",
               "Seven stages from a raw file to a model somebody is still watching a year later."),
    deck.toc("Five parts", [(1, "Getting the data.", "Where text comes from, and what shape it arrives in."),
                            (2, "Cleaning it up.", "Markup, Unicode, spelling, sentences."),
                            (3, "Pre-processing.", "Tokenise, normalise, tag &mdash; and what each step costs."),
                            (4, "Features and a model.", "Start with a rule, then earn the model."),
                            (5, "Evaluation, and after.", "The metrics that matter, and the drift that follows.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "pipeline.gif", "The seven stages, with the real number each one produced on this chapter's corpus."),
    deck.table(1, "Four ways to get the data", ("where it comes from", "what it costs you"),
               [("A public dataset", "free and instant, and it is never quite your problem"),
                ("Scraping or an API", "your problem exactly, plus HTML, rate limits and a legal question"),
                ("Product instrumentation", "the best data there is, and it arrives three months after you ask"),
                ("Augmentation", "more rows from the rows you have: synonyms, back-translation, noise")],
               "Label a hundred documents yourself before you build anything. It is the cheapest hour in the project."),
    deck.pic(2, "html_strip.gif", "A regex strips the tags and leaves the script, the style and the entities behind. A parser does not."),
    deck.pic(2, "unicode.png", "Two strings that print identically and compare unequal. Normalise once, at the door."),
    deck.pic(2, "spelling.gif", "A corrector built from nothing but word counts &mdash; and the case where it honestly cannot help."),
    deck.pic(2, "sent_split.png", "Splitting on the full stop is wrong the first time an abbreviation appears, which is immediately."),
    deck.pic(3, "tokenise.gif", "Four tokenizers on one sentence, and four different token counts. The one you pick changes every number downstream."),
    deck.pic(3, "stem_lemma.png", "Stemmers chop, lemmatizers look words up. They disagree more often than you would like."),
    deck.pic(3, "stopwords.gif", "Removing stopwords is not free: it takes out <code>not</code>, and this is a sentiment task."),
    deck.pic(3, "pos_ner.png", "Tags and names, with the tagger scored against the Treebank's own answers."),
    deck.table(4, "Start with a heuristic, then earn the model", ("stage", "what you do"),
               [("Week one", "a keyword list and a regex. It ships, it is readable, and it sets the baseline"),
                ("Week two", "keep the rule as a <b>feature</b>, and let the model decide how much to trust it"),
                ("Week three", "the rule becomes a <b>pre-filter</b>: it handles the easy 60% and the model sees the rest"),
                ("Later", "the model is the system, and the rule is the fallback when the model is unsure")],
               "Every step here is measured against the one before it. If it does not beat the rule, it is not an improvement."),
    deck.pic(5, "metrics.gif", "Precision, recall and F1 out of four numbers &mdash; computed by hand, then checked against scikit-learn."),
    deck.pic(5, "imbalance.png", "And why accuracy on its own is a trap: the do-nothing answer scores 90% here and never once finds the class you care about."),
    deck.table(5, "Two kinds of evaluation", ("kind", "what it asks"),
               [("Intrinsic", "is the model right? precision, recall, F1, perplexity, BLEU &mdash; measured on held-out labels"),
                ("Extrinsic", "did anything get better? tickets resolved, time saved, complaints avoided"),
                ("The gap", "a model can gain two F1 points and save nobody any time. Only the second one pays for the project")],
               "Agree the extrinsic number before you start. It is the only one anyone outside the team will ask about."),
    deck.pic(5, "drift.gif", "The last stage is not a launch. The world moves, and the same model quietly gets worse."),
    deck.pic(5, "arabic_normalise.png", "The same pipeline in Arabic: three stages need different assumptions, and one of them halves your vocabulary problem."),
]
deck.build(os.path.join(HERE, "chapter_2.html"), "NLP Chapter 2, The NLP Pipeline", slides, parts=5)
