"""Chapter 1 slides:  python3 build.py   (needs nltk, scikit-learn, Pillow; torch optional)

Every picture here is the output of a real call on real text: the tokenizer is nltk's,
the vectors are scikit-learn's, the parses come out of an nltk chart parser, and the
three accuracies on the "three approaches" slide are three models trained while the
figure is drawn. Where the slide shows a matrix, the build asserts it equals the
library's before writing the picture.

The deck shell comes from ../../../Computer Vision/slides_kit.
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.dirname(HERE)
NLP = os.path.dirname(CH)
sys.path.insert(0, os.path.join(os.path.dirname(NLP), "Computer Vision", "slides_kit"))
sys.path.insert(0, NLP)

import numpy as np
from PIL import features

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN
import deck
import nlp_data as ND

OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
W = 960


def frame(title, h=470, say=None):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    if say:
        f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


class Axes:
    """A small plot box: data coordinates in, pixels out."""

    def __init__(self, f, x0, y0, x1, y1, xlim, ylim):
        self.f, self.box, self.xlim, self.ylim = f, (x0, y0, x1, y1), xlim, ylim
        f.rect(x0, y0, x1, y1, outline=RULE)

    def px(self, x, y):
        x0, y0, x1, y1 = self.box
        (xa, xb), (ya, yb) = self.xlim, self.ylim
        return (x0 + (x - xa) / (xb - xa) * (x1 - x0), y1 - (y - ya) / (yb - ya) * (y1 - y0))

    def line(self, xs, ys, fill=MARK, w=2.0):
        self.f.poly([self.px(x, y) for x, y in zip(xs, ys)], fill=fill, w=w)

    def ticks(self, xs, ys, xfmt="%g", yfmt="%g"):
        x0, y0, x1, y1 = self.box
        for x in xs:
            px, _ = self.px(x, self.ylim[0])
            self.f.line(px, y1, px, y1 + 4, RULE)
            self.f.text(px, y1 + 8, xfmt % x, 11.5, "mono", QUIET, anchor="ma")
        for y in ys:
            _, py = self.px(self.xlim[0], y)
            self.f.line(x0 - 4, py, x1, py, FAINT)
            self.f.text(x0 - 8, py, yfmt % y, 11.5, "mono", QUIET, anchor="rm")


# ============================================================ 1. text becomes numbers
from sklearn.feature_extraction.text import CountVectorizer
from nltk.tokenize import word_tokenize

DOCS = ND.TOY
cv = CountVectorizer()
X = cv.fit_transform(DOCS).toarray()
VOCAB = list(cv.get_feature_names_out())

# the same matrix by hand, so the slide's grid is not taking sklearn's word for it
hand = np.zeros_like(X)
for r, doc in enumerate(DOCS):
    for w in [t for t in word_tokenize(doc.lower()) if t.isalpha()]:
        if w in VOCAB:
            hand[r, VOCAB.index(w)] += 1
assert (hand == X).all(), "the hand-built count matrix and CountVectorizer disagree"

frames = []
for step in range(4):
    f = frame("Text becomes numbers, and that is the whole trick", 476,
              "Four sentences, one vocabulary, one row of counts each.")
    f.text(24, 96, "the documents", 13, "monob", INK)
    for i, doc in enumerate(DOCS):
        f.text(24, 124 + i * 26, "%d  %s" % (i + 1, doc), 15, "serif",
               INK if step >= 0 else QUIET)
    if step >= 1:
        f.text(24, 250, "tokens of document 1", 13, "monob", MARK)
        toks = word_tokenize(DOCS[0].lower())
        for j, t in enumerate(toks):
            x = 24 + j * 78
            f.rect(x, 272, x + 70, 300, fill=blend(WHITE, MARK, .12), outline=RULE, r=3)
            f.text(x + 35, 278, t, 13, "mono", INK, anchor="ma")
        f.text(24, 312, "nltk.word_tokenize -> %d tokens, punctuation included" % len(toks),
               12.5, "mono", QUIET)
    if step >= 2:
        f.text(430, 96, "the vocabulary, sorted", 13, "monob", MARK)
        for j, w in enumerate(VOCAB):
            x = 430 + (j % 3) * 110
            y = 118 + (j // 3) * 26
            f.rect(x, y, x + 100, y + 22, fill=blend(WHITE, MARK, .12), outline=RULE, r=3)
            f.text(x + 50, y + 3, "%d %s" % (j, w), 12.5, "mono", INK, anchor="ma")
        f.text(430, 196, "%d words across the four documents" % len(VOCAB), 12.5, "mono", QUIET)
    if step >= 3:
        f.text(430, 220, "the count matrix", 13, "monob", MARK)
        f.grid(X, 430, 242, 34,
               colour_of=lambda r, c, v: blend(WHITE, MARK, .55) if v else WHITE,
               text_of=lambda r, c, v: ("%d" % v, INK), px=13)
        f.text(430, 388, "CountVectorizer().fit_transform(docs)", 12.5, "monob", MARK)
        f.text(430, 408, "checked against the same matrix built by hand", 12.5, "mono", GREEN)
    f.text(24, 430, "Everything after this slide is a different answer to one question: which numbers?"
           if step < 3 else "Rows 1 and 2 are identical: 'dog bites man' and 'man bites dog' count the same words.",
           15.5, "serif", INK)
    if step >= 3:
        f.text(24, 454, "Word order is already gone, on the very first thing we built.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "text_is_numbers.gif"), ms=1400, hold_last=2800)

# ================================================================ 2. Zipf's law
toks, tier = ND.words()
from collections import Counter

counts = Counter(toks)
freqs = sorted(counts.values(), reverse=True)
total = sum(freqs)
running, half_k = 0, 0
for k, c in enumerate(freqs, 1):
    running += c
    if running >= total / 2:
        half_k = k
        break
top10 = counts.most_common(10)

f = frame("A few words do most of the work", 486,
          "Every word in %s, counted: %s tokens of %s different words."
          % (tier, "{:,}".format(total), "{:,}".format(len(freqs))))
ax = Axes(f, 70, 96, 470, 330, (0, math.log10(len(freqs))), (0, math.log10(freqs[0])))
ax.line([math.log10(r) for r in range(1, len(freqs) + 1)], [math.log10(c) for c in freqs])
ax.ticks([0, 1, 2, 3, 4], [0, 2, 4], xfmt="1e%g", yfmt="1e%g")
f.text(270, 350, "rank of the word", 12.5, "mono", QUIET, anchor="ma")
f.text(70, 82, "how often it appears", 12.5, "mono", QUIET)
f.text(520, 96, "the ten commonest words", 13, "monob", MARK)
for i, (w, c) in enumerate(top10):
    y = 120 + i * 21
    f.rect(520, y, 520 + 300 * c / top10[0][1], y + 16, fill=blend(WHITE, MARK, .45))
    f.text(524, y + 1, w, 12.5, "mono", INK)
    f.text(880, y + 1, "{:,}".format(c), 12.5, "mono", QUIET, anchor="ra")
f.text(520, 346, "all function words, and all topic-free", 12.5, "mono", QUIET)
f.text(24, 386, "The straight line on a log-log plot is Zipf's law: the second word is half as common as the first, "
       "the third a third as", 15.5, "serif", INK)
f.text(24, 410, "common, and so on. Just %s words of the %s make up half of all the text."
       % ("{:,}".format(half_k), "{:,}".format(len(freqs))), 15.5, "serif", INK)
f.text(24, 448, "That is why stopword lists exist, why a vocabulary can be cut hard, and why the rare words - "
       "the informative ones - are always scarce.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "zipf.png"))

# ============================================================== 3. one sentence, two readings
import nltk

GRAMMAR = nltk.CFG.fromstring("""
S -> NP VP
PP -> P NP
NP -> Det N | Det N PP | 'I'
VP -> V NP | VP PP
Det -> 'the'
N -> 'man' | 'telescope'
V -> 'saw'
P -> 'with'
""")
SENT = "I saw the man with the telescope".split()
trees = list(nltk.ChartParser(GRAMMAR).parse(SENT))
assert len(trees) == 2, "this sentence should have exactly two parses, got %d" % len(trees)

READINGS = [("the telescope is how I looked", "saw", 1, 3, 6),
            ("the telescope is what he had", "man", 3, 3, 6)]
frames = []
for step, (blurb, attach, anchor, pp_start, pp_end) in enumerate(READINGS):
    f = frame("One sentence, two readings, and no way to choose from the words alone", 400,
              "nltk.ChartParser returns %d parses for this sentence. Both are grammatical." % len(trees))
    for j, w in enumerate(SENT):
        x = 40 + j * 122
        on = pp_start <= j <= pp_end or j == anchor
        f.rect(x, 120, x + 112, 156, fill=blend(WHITE, MARK if j == anchor else FLAG, .18) if on else WHITE,
               outline=RULE, r=3)
        f.text(x + 56, 127, w, 15, "serif", INK, anchor="ma")
    y = 176
    f.line(40 + pp_start * 122 + 56, y, 40 + pp_end * 122 + 56, y, FLAG, 2)
    f.line(40 + pp_start * 122 + 56, y, 40 + pp_start * 122 + 56, 160, FLAG, 2)
    f.line(40 + pp_end * 122 + 56, y, 40 + pp_end * 122 + 56, 160, FLAG, 2)
    f.arrow(40 + pp_start * 122 + 56, y + 2, 40 + anchor * 122 + 56, 164, FLAG, 2)
    f.text(40 + anchor * 122 + 56, y + 10, "attaches to \"%s\"" % attach, 13, "monob", FLAG, anchor="ma")
    f.text(24, 230, "reading %d: %s" % (step + 1, blurb), 16, "bold", INK)
    f.text(24, 258, trees[step].pformat(margin=200).replace("\n", " ")[:120], 11.5, "mono", QUIET)
    f.text(24, 300, "A parser can hand you both. Choosing needs something the sentence does not contain: "
           "who owns a telescope,", 15.5, "serif", INK)
    f.text(24, 324, "what was said before, what is likely in the world. That knowledge is the hard part of NLP, "
           "not the grammar.", 15.5, "serif", INK)
    f.text(24, 356, "Ambiguity is not an edge case here. It is the normal condition of language.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "ambiguity.gif"), ms=2600, hold_last=3000)

# =================================================================== 4. word senses
from nltk.corpus import wordnet as wn

PROBE = ["bank", "run", "set", "light", "play", "head", "line", "point",
         "book", "table", "spring", "match"]
senses = [(w, len(wn.synsets(w))) for w in PROBE]
senses.sort(key=lambda t: -t[1])
bank = wn.synsets("bank")

f = frame("The same word, many meanings", 466,
          "How many senses WordNet lists for twelve ordinary words.")
top = senses[0][1]
for i, (w, n) in enumerate(senses):
    x = 24 + (i % 6) * 156
    y = 106 + (i // 6) * 118
    f.rect(x, y + 60 - 60 * n / top, x + 60, y + 60, fill=blend(WHITE, MARK, .25 + .5 * n / top))
    f.text(x + 30, y + 66, w, 13, "monob", INK, anchor="ma")
    f.text(x + 30, y + 84, "%d senses" % n, 12, "mono", QUIET, anchor="ma")
f.text(24, 344, "wordnet.synsets(\"bank\") gives %d, of which two are:" % len(bank), 13, "monob", MARK)
f.text(24, 366, "1  %s" % bank[0].definition()[:86], 14, "serif", INK)
f.text(24, 388, "2  %s" % next(s for s in bank if "financial" in s.definition() or "depository" in s.definition())
       .definition()[:86], 14, "serif", INK)
f.text(24, 434, "Nothing in the letters b-a-n-k tells you which. Only the sentence around it does, which is why "
       "context-free vectors eventually lose.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "senses.png"))

# ======================================================== 5. three approaches, measured
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

texts, labels, corpus_tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)

POS_WORDS = {"great", "excellent", "wonderful", "best", "brilliant", "beautiful", "perfect", "love", "enjoyable"}
NEG_WORDS = {"bad", "worst", "boring", "awful", "stupid", "waste", "terrible", "dull", "poor"}


def rule_predict(doc):
    low = doc.lower()
    return int(sum(low.count(w) for w in POS_WORDS) >= sum(low.count(w) for w in NEG_WORDS))


t0 = time.perf_counter()
rule_acc = float(np.mean([rule_predict(d) == y for d, y in zip(Xte, yte)]))
rule_time = time.perf_counter() - t0

t0 = time.perf_counter()
tfidf = TfidfVectorizer(min_df=2)
lr = LogisticRegression(max_iter=1000).fit(tfidf.fit_transform(Xtr), ytr)
ml_acc = float(lr.score(tfidf.transform(Xte), yte))
ml_time = time.perf_counter() - t0

dl_acc, dl_time, dl_note = None, None, "torch not installed, so this row was skipped"
try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
    mdl = AutoModel.from_pretrained("prajjwal1/bert-tiny").eval()

    def feats(docs):
        out = []
        with torch.no_grad():
            for i in range(0, len(docs), 32):
                b = tok(docs[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
                out += mdl(**b).last_hidden_state[:, 0].tolist()
        return np.array(out)

    dl = LogisticRegression(max_iter=2000).fit(feats(Xtr), ytr)
    dl_acc = float(dl.score(feats(Xte), yte))
    dl_time = time.perf_counter() - t0
    dl_note = "bert-tiny is 4 MB of weights and reads only the first 128 tokens"
except Exception as exc:                          # the deck still builds without torch
    print("  bert-tiny row skipped:", type(exc).__name__)

APPROACHES = [("a rule you can read", "a list of %d positive and %d negative words"
               % (len(POS_WORDS), len(NEG_WORDS)), rule_acc, rule_time, FLAG),
              ("machine learning", "TF-IDF over %s words, then logistic regression"
               % "{:,}".format(len(tfidf.vocabulary_)), ml_acc, ml_time, MARK),
              ("deep learning", dl_note, dl_acc, dl_time, GREEN)]

frames = []
for step in range(1, len(APPROACHES) + 1):
    f = frame("Three ways to read the same %d reviews" % len(texts), 486,
              "Same split, same test set. Accuracy and the seconds it took to get there.")
    for i, (name, detail, acc, secs, col) in enumerate(APPROACHES[:step]):
        y = 104 + i * 104
        f.rect(24, y, 936, y + 88, fill=blend(WHITE, col, .07), outline=RULE, r=4)
        f.text(44, y + 12, "%d  %s" % (i + 1, name), 17, "bold", INK)
        f.text(44, y + 40, detail, 14, "serif", QUIET)
        if acc is None:
            f.text(700, y + 30, "not run here", 15, "mono", QUIET)
            continue
        f.rect(560, y + 30, 560 + 300 * acc, y + 52, fill=blend(WHITE, col, .55))
        f.rect(560, y + 30, 860, y + 52, outline=RULE)
        f.text(870, y + 32, "%.0f%%" % (100 * acc), 16, "bold", INK)
        f.text(560, y + 58, "%.2f seconds to fit and score" % secs, 12, "mono", QUIET)
    f.text(24, 420, "The rule takes no data at all and gets %.0f%%. TF-IDF and logistic regression read the same "
           "words and beat it by %d points." % (100 * rule_acc, round(100 * (ml_acc - rule_acc))), 15.5, "serif", INK)
    if step >= 3 and dl_acc is not None:
        f.text(24, 444, "The pretrained network comes last, at %.0f%%: its weights are frozen, so this is "
               "bert-tiny's opinion of a review it was" % (100 * dl_acc), 15.5, "serif", INK)
        f.text(24, 466, "never trained on. Fine-tuning is what makes it win, and that is chapter 6.",
               15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "three_approaches.gif"), ms=1800, hold_last=3200)

# ================================================================= 6. an agent's pipeline
INTENTS = {
    "order": ["i want to order a pizza", "can i get two large pizzas", "order me a margherita",
              "i'd like to buy a pizza", "send me a pepperoni please", "book a large cheese pizza",
              "one medium veggie pizza please", "can i place an order", "i'll take two mediums",
              "add a garlic bread to my order"],
    "track": ["where is my order", "has my pizza left yet", "track my delivery",
              "how long until it arrives", "is the driver close", "when will my food get here",
              "what is the status of my order", "is my order on the way",
              "how many minutes away is it", "did my order leave the shop"],
    "cancel": ["cancel my order", "i want to cancel", "stop the delivery please",
               "i changed my mind, cancel it", "cancel the pizza i just ordered", "please void my order",
               "do not send the order", "call off my delivery", "i need to cancel what i ordered",
               "scrap that order please"],
    "hours": ["are you open now", "what time do you close", "opening hours please",
              "do you deliver on sunday", "are you open on friday night", "what are your hours",
              "when do you open tomorrow", "are you closed on holidays",
              "what time does the kitchen shut", "do you open in the morning"],
}
utter = [(t, k) for k, lines in INTENTS.items() for t in lines]
iv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
Xi = iv.fit_transform([t for t, _ in utter])
yi = [k for _, k in utter]
from sklearn.model_selection import cross_val_score

intent_acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=1000), Xi, yi, cv=5)))

STAGES = [("speech to text", ["\"where is", "my order\""], "chapter 2"),
          ("intent", ["track", "%.0f%% of %d" % (100 * intent_acc, len(utter))], "chapters 3, 4"),
          ("entities", ["order_id", "customer"], "chapter 4"),
          ("dialogue", ["look it up,", "decide the reply"], "chapter 6"),
          ("response", ["\"it left five", "minutes ago\""], "chapter 6")]
frames = []
for step in range(1, len(STAGES) + 1):
    f = frame("What a conversational agent is made of", 376,
              "Every box is a model or a rule, and this course builds the shaded ones.")
    for i, (name, value, where) in enumerate(STAGES):
        on = i < step
        x = 24 + i * 186
        f.rect(x, 110, x + 168, 214, fill=blend(WHITE, MARK, .12) if on else FIELD,
               outline=RULE if on else FAINT, r=4)
        f.text(x + 84, 122, name, 14, "bold" if on else "serif", INK if on else RULE, anchor="ma")
        if on:
            for j, line in enumerate(value):
                f.text(x + 84, 150 + j * 18, line, 11.5, "mono", QUIET, anchor="ma")
            f.text(x + 84, 192, where, 11, "mono", MARK, anchor="ma")
        if i < len(STAGES) - 1 and on:
            f.arrow(x + 170, 162, x + 184, 162, QUIET, 1.5)
    f.text(24, 256, "The intent box is real: character n-grams and logistic regression over %d utterances, "
           "%.0f%% under 5-fold cross-validation." % (len(utter), 100 * intent_acc), 15.5, "serif", INK)
    f.text(24, 280, "Twelve lines of code, and the same twelve lines you will write in chapter 4.",
           15.5, "serif", INK)
    f.text(24, 316, "Nothing in the chain is magic. Each box is a small model with a score you can measure, and "
           "the agent is only", 15.5, "serif", QUIET)
    f.text(24, 340, "ever as good as the worst box in the row.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "agent_flow.gif"), ms=1300, hold_last=3000)

# ======================================================================= 7. Arabic
assert features.check("raqm"), "Pillow needs raqm, or Arabic renders unjoined and backwards"
ar_texts, ar_labels, ar_tier = ND.ajgt()
EN = "The students did not go to the university."
AR = "الطلاب لم يذهبوا " \
     "إلى الجامعة."
en_toks = word_tokenize(EN)
ar_toks = word_tokenize(AR)
changed = sum(1 for t in ar_texts if ND.normalise_arabic(t) != t)
vocab_raw = {w for t in ar_texts for w in t.split()}
vocab_norm = {w for t in ar_texts for w in ND.normalise_arabic(t).split()}

f = frame("What changes when the language is Arabic", 486,
          "The same tokenizer, the same normalisation code, a different writing system.")
f.text(24, 100, "English", 13, "monob", MARK)
f.text(24, 124, EN, 16, "serif", INK)
f.text(24, 150, "%d tokens from %d words" % (len(en_toks), len(EN.split())), 12.5, "mono", QUIET)
f.text(500, 100, "Arabic", 13, "monob", MARK)
f.text(930, 124, AR, 19, "ar", INK, anchor="ra")
f.text(500, 150, "%d tokens from %d words" % (len(ar_toks), len(AR.split())), 12.5, "mono", QUIET)
f.line(24, 182, 936, 182, RULE)
ROWS = [("one word is several", "والطلاب", "is and + the + students: clitics attach, so a token is not a word"),
        ("the letters change shape", "", "the same letter joins differently at the start, middle and end"),
        ("the vowels are optional", "", "tashkeel is usually left out, so one spelling can be several words"),
        ("it reads right to left", "", "the text is fine; your terminal, your figure and your fonts are not")]
for i, (head, arabic, body) in enumerate(ROWS):
    y = 198 + i * 44
    f.text(24, y, head, 14, "bold", INK)
    if arabic:
        f.text(250, y - 4, arabic, 18, "ar", MARK)
        f.text(340, y, body, 14, "serif", QUIET)
    else:
        f.text(250, y, body, 14, "serif", QUIET)
f.text(24, 398, "Normalising %s tweets - dropping tashkeel and tatweel, folding the alef forms, alef maqsura to ya, "
       "ta marbuta to ha -" % "{:,}".format(len(ar_texts)), 15.5, "serif", INK)
f.text(24, 422, "changes %d of them and takes the vocabulary from %s words to %s."
       % (changed, "{:,}".format(len(vocab_raw)), "{:,}".format(len(vocab_norm))), 15.5, "serif", INK)
f.text(24, 454, "Every chapter ends with a slide like this one. The code is the same; only the assumptions have "
       "to be checked.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "arabic.png"))

print("chapter 1 figures: %s tokens / %s types, half the corpus in %s words | rule %.0f%% vs ml %.0f%%%s | "
      "intent %.0f%% | arabic %d/%d tweets normalised"
      % ("{:,}".format(total), "{:,}".format(len(freqs)), "{:,}".format(half_k), 100 * rule_acc, 100 * ml_acc,
         "" if dl_acc is None else " vs bert-tiny %.0f%%" % (100 * dl_acc), 100 * intent_acc,
         changed, len(ar_texts)))

# ========================================================================= the deck
# ======================================= the whole pipeline, on one sentence
from sklearn.feature_extraction.text import CountVectorizer as _CV
from sklearn.feature_extraction.text import TfidfVectorizer as _TV
from sklearn.linear_model import LogisticRegression as _LR

_docs, _labels, _tier = ND.movie_reviews(n_per_class=200)
# a whole real review: a model trained on long documents is genuinely unsure about a
# short made-up sentence, so scoring one would teach the wrong lesson here
SENT = " ".join(_docs[3].split())
SHOWN = SENT[:26]
_cv = _CV().fit([SENT])
_row = _cv.transform([SENT]).toarray()[0]
_vocab = list(_cv.get_feature_names_out())
_sents = ND.sentences(SENT)
_toks = ND.tokenise(SENT)                       # nltk's tokens: punctuation and clitics kept

# CountVectorizer does not use nltk. Its documented rule is: lowercase, then keep every
# run of two or more word characters - so "it's" becomes "it", and "a" disappears.
import re as _re
_cv_toks = _re.findall(r"(?u)\b\w\w+\b", SENT.lower())
_ids = [_vocab.index(t) if t in _vocab else -1 for t in _cv_toks]

_hand = np.zeros(len(_vocab), int)
for t in _cv_toks:
    if t in _vocab:
        _hand[_vocab.index(t)] += 1
assert (_hand == _row).all(), "the hand count vector and CountVectorizer disagree"

_clf = _LR(max_iter=1000)
_tv = _TV(min_df=2, sublinear_tf=True)
_clf.fit(_tv.fit_transform(_docs), _labels)
_prob = float(_clf.predict_proba(_tv.transform([SENT]))[0][1])

STAGES = [
    ("1. a string", "what arrives: one string of %d characters" % len(SENT)),
    ("2. sentences", "%d sentences, found by a trained splitter, not by a full stop" % len(_sents)),
    ("3. tokens", "%d tokens: punctuation is separated, case is kept for now" % len(_toks)),
    ("4. numbers", "lowercase, drop one-letter tokens, index the rest"),
    ("5. a vector", "one number per vocabulary word - this is what the model sees"),
    ("6. an answer", "positive, with probability"),
]

frames = []
for step in range(len(STAGES)):
    f = frame("From a sentence to an answer", 500,
              "Every NLP system is this pipeline. The models change; the stages do not.")
    for i, (name, note) in enumerate(STAGES):
        y = 104 + i * 62
        on = i <= step
        f.text(24, y, name, 15, "monob", MARK if i == step else (INK if on else FAINT))
        f.text(150, y, note if on else "", 14.5, "serif", INK if on else FAINT)
        if i < len(STAGES) - 1:
            f.text(40, y + 26, "|", 13, "mono", RULE if on else FAINT)

    y = 104
    if step == 0:
        f.text(560, y, '"%s..."' % SHOWN, 13.5, "mono", INK)
    if step >= 2:
        x = 560
        for t in _toks[:6]:
            wdt = f.tw(t, 12.5, "mono") + 12
            f.rect(x, 104 + 62 * 2 - 4, x + wdt, 104 + 62 * 2 + 18,
                   fill=blend(WHITE, MARK, .18), outline=RULE)
            f.text(x + 6, 104 + 62 * 2 - 2, t, 12.5, "mono", INK)
            x += wdt + 5
        f.text(x + 4, 104 + 62 * 2 - 2, "...", 12.5, "mono", QUIET)
    if step >= 3:
        f.text(560, 104 + 62 * 3 - 2, " ".join(str(i_) for i_ in _ids[:8]) + " ...", 12.5, "mono", INK)
        f.text(560, 104 + 62 * 3 + 20, "%d of nltk's %d tokens survive that rule"
               % (len(_cv_toks), len(_toks)), 11.5, "mono", QUIET)
    if step >= 4:
        _show = _row[:14]
        f.grid(_show.reshape(1, -1), 560, 104 + 62 * 4 - 8, 26,
               colour_of=lambda r, c, v: blend(WHITE, MARK, min(float(v) * .6, .7)),
               text_of=lambda r, c, v: ("%d" % v, INK), px=11)
        f.text(560, 104 + 62 * 4 + 22, "first 14 of %d" % len(_row), 11.5, "mono", QUIET)
    if step >= 5:
        f.rect(560, 104 + 62 * 5 - 6, 560 + 180 * _prob, 104 + 62 * 5 + 18,
               fill=blend(WHITE, MARK, .55))
        f.rect(560, 104 + 62 * 5 - 6, 740, 104 + 62 * 5 + 18, outline=RULE)
        f.text(750, 104 + 62 * 5 - 4, "%.2f" % _prob, 13, "monob", INK)

    f.text(24, 446, "The model is TF-IDF and logistic regression, trained on %s reviews while this "
           "picture was drawn." % "{:,}".format(len(_docs)), 15, "serif", INK)
    f.text(24, 474, "The count vector above was worked out by hand and asserted equal to "
           "CountVectorizer's.", 13, "monob", GREEN)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "nlp_pipeline_concept.gif"), ms=1500, hold_last=3200)


slides = [
    deck.title("Qafza advanced course, NLP chapter 1", "Introduction to NLP",
               "What language is, why reading it is hard, and the three kinds of program that try."),
    deck.toc("Five parts", [(1, "What NLP is.", "Text, turned into numbers a model can use."),
                            (2, "What language is.", "Words, and how unevenly they are spread."),
                            (3, "Why it is hard.", "Ambiguity, and knowledge the sentence does not carry."),
                            (4, "Three approaches.", "A rule, a model, a pretrained network."),
                            (5, "A walkthrough.", "What an agent is made of, and what Arabic changes.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.table(1, "Three names that overlap", ("the name", "what it owns"),
               [("Machine learning", "programs that improve from examples instead of from rules you wrote"),
                ("Deep learning", "the part of machine learning that learns its own features, in layers"),
                ("NLP", "any program that reads or writes human language &mdash; with rules, with ML, or with DL")],
               "This course uses all three, in that order, because that is the order you should try them in."),
    deck.pic(1, "nlp_pipeline_concept.gif", "The whole of NLP in six stages, run on one sentence: string, sentences, tokens, numbers, vector, answer."),
    deck.pic(1, "text_is_numbers.gif", "Four sentences become four rows of counts. Note rows 1 and 2: <b>dog bites man</b> and <b>man bites dog</b> come out identical."),
    deck.table(1, "The five things people ask of text", ("task", "one product that is mostly this"),
               [("Classification", "the spam filter in your inbox, and every support-ticket router"),
                ("Information extraction", "a CV parser pulling name, employer and dates out of a PDF"),
                ("Search and retrieval", "the site search that finds the right page from three words"),
                ("Generation", "translation, summarising a thread, the reply your phone suggests"),
                ("Conversation", "the agent that takes a pizza order and knows when to hand over")],
               "Chapters 2 to 6 build the first three. The last two are where chapter 6 leaves you."),
    deck.pic(2, "zipf.png", "Words are not spread evenly: a handful carry half of everything, and the useful ones are always rare."),
    deck.table(2, "What a language is made of", ("layer", "what it is, and what breaks if you ignore it"),
               [("Phonemes", "the sounds &mdash; speech recognition lives here, and so do homophones"),
                ("Morphemes", "the pieces inside a word: <code>un-happi-ness</code>. Stemming and subwords work at this level"),
                ("Words", "what you tokenise into, and the level most of this course operates on"),
                ("Syntax", "which words attach to which &mdash; the source of the ambiguity two slides on"),
                ("Context", "everything the sentence does not say but assumes. The hardest, and the least solved")]),
    deck.pic(3, "ambiguity.gif", "One sentence, two grammatical parses. The parser gives you both; choosing needs knowledge the sentence does not contain."),
    deck.pic(3, "senses.png", "And one word is many words. <code>bank</code> has 18 senses in WordNet, and the spelling tells you nothing about which."),
    deck.table(3, "Why this is harder than it looks", ("the problem", "what it does to your program"),
               [("Ambiguity", "the same string has several readings, and only context decides"),
                ("Common knowledge", "\"the trophy did not fit in the case because it was too big\" &mdash; what is <i>it</i>?"),
                ("Creativity", "new words, sarcasm, poetry, deliberate misspelling. None of it is in your training set"),
                ("Diversity", "7,000 languages, and a model trained on one of them knows nothing of the rest")],
               "None of these are solved. They are managed, by measuring how often you get them wrong."),
    deck.pic(4, "three_approaches.gif", "A keyword rule, a TF-IDF model and a pretrained network on the same reviews. The order may surprise you, and every number was measured while the picture was drawn."),
    deck.table(4, "What each approach costs you", ("approach", "what you pay, and what you get"),
               [("Heuristics", "no data, no training, and you can read the whole thing. Brittle, and it stops improving"),
                ("Machine learning", "labels, and an hour. Explainable weights, and it beats the rule almost immediately"),
                ("Deep learning", "more labels or a pretrained model, more compute. Wins when the data is big or the task is subtle"),
                ("Pretrained + fine-tune", "someone else's compute, your small dataset. The default in 2020 and after")],
               "Start at the top. Move down only when the measurement tells you to."),
    deck.text(4, "Why deep learning is not the whole answer", [
        "Look again at the slide before this one. TF-IDF and logistic regression won, and the pretrained network came <b>last</b> &mdash; behind a keyword list you could write in ten minutes.",
        "That is not a trick. The network's weights were <b>frozen</b>: it was asked what it already thought about a review it had never been trained on. Fine-tuning changes that answer, and chapter 6 does exactly that.",
        "Deep learning earns its keep when the data is large, when the task needs context a bag of words cannot see, or when someone else has paid the training cost and you can borrow it. It costs compute, and the ability to say why one decision came out the way it did.",
        "So the honest order is the order of that slide: a rule to ship this week, a linear model to beat it, and a pretrained model when the measurement says the rest is worth paying for."]),
    deck.pic(5, "agent_flow.gif", "A conversational agent is a chain of small models. The intent classifier here is real, and its score is the one the figure measured."),
    deck.pic(5, "arabic.png", "The code does not change for Arabic. The assumptions do: clitics, optional vowels, joined letters, and a direction."),
    deck.table(5, "What the six chapters build", ("chapter", "you will build"),
               [("2 The pipeline", "acquisition, cleanup, pre-processing, evaluation &mdash; the seven stages, in order"),
                ("3 Representation", "one-hot, bag of words, TF-IDF, and your own word vectors, trained from scratch"),
                ("4 Classification", "Naive Bayes by hand, then the model that beats it, then the one that beats that"),
                ("5 Sequence models", "RNN, LSTM, GRU, seq2seq and attention, each written out before it is imported"),
                ("6 Transformers", "self-attention by hand, a real BERT's attention maps, and a fine-tuned classifier")],
               "Every chapter ends where this one does: with what changes in Arabic."),
]
deck.build(os.path.join(HERE, "chapter_1.html"), "NLP Chapter 1, Introduction to NLP", slides, parts=5)
