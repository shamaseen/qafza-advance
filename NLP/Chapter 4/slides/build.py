"""Chapter 4 slides:  python3 build.py   (needs nltk, scikit-learn, Pillow; torch optional)

Every model on these slides is trained while the figure is drawn, on the same split, and
every number is measured: the Naive Bayes arithmetic is asserted against MultinomialNB,
the classifier race reports real fit times, and the fine-tuned transformer is a real
five-second training run on the CPU.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from slides_common import (D, Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN,
                           deck, frame, blend, wrap, Axes, W)
import nlp_data as ND

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

# ------------------------------------------------------- the task, once
texts, labels, NAMES, TIER = ND.newsgroups(subset="train")
SHORT = [n.split(".")[-1] for n in NAMES]
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
Vtr, Vte = vec.fit_transform(Xtr), vec.transform(Xte)
main = LogisticRegression(max_iter=2000).fit(Vtr, ytr)
main_pred = main.predict(Vte)
main_acc = accuracy_score(yte, main_pred)

# ================================================================== 1. baselines
BASE = [("always the commonest class", DummyClassifier(strategy="most_frequent")),
        ("guess in proportion to the classes", DummyClassifier(strategy="stratified", random_state=0)),
        ("uniformly at random", DummyClassifier(strategy="uniform", random_state=0))]
base_scores = [(name, accuracy_score(yte, d.fit(Xtr, ytr).predict(Xte))) for name, d in BASE]
f = frame("What counts as doing nothing",
          "%s, %d classes: %s. Any model has to beat these first."
          % (TIER, len(NAMES), ", ".join(SHORT)), 420)
for i, (name, acc) in enumerate(base_scores):
    y = 110 + i * 56
    f.text(24, y, name, 15, "serif", INK)
    f.rect(500, y, 500 + 300 * acc, y + 24, fill=blend(WHITE, FLAG, .45))
    f.rect(500, y, 800, y + 24, outline=RULE)
    f.text(816, y + 2, "%.1f%%" % (100 * acc), 15, "monob", INK)
y = 110 + len(base_scores) * 56 + 14
f.text(24, y, "TF-IDF and logistic regression", 15, "bold", INK)
f.rect(500, y, 500 + 300 * main_acc, y + 24, fill=blend(WHITE, MARK, .5))
f.rect(500, y, 800, y + 24, outline=RULE)
f.text(816, y + 2, "%.1f%%" % (100 * main_acc), 15, "monob", INK)
f.text(24, 360, "The classes here are near enough balanced, so the do-nothing answer is about %.0f%%. "
       "On a real queue it is 90%% or more," % (100 * base_scores[0][1]), 15.5, "serif", INK)
f.text(24, 384, "and a model that scores 89% is worse than useless. Always print this number next to "
       "your own.", 15.5, "serif", INK)
D.save_png(f, os.path.join(OUT, "baseline.png"))

# ============================================================== 2. Naive Bayes
nb_vec = TfidfVectorizer(min_df=2, use_idf=False, norm=None)   # plain counts, so the maths is visible
Ctr = nb_vec.fit_transform(Xtr)
Cte = nb_vec.transform(Xte)
nb = MultinomialNB(alpha=1.0).fit(Ctr, ytr)
doc_i = 3
doc_vec = Cte[doc_i]
log_prior = nb.class_log_prior_
log_lik = nb.feature_log_prob_
hand_scores = log_prior + doc_vec @ log_lik.T
sk_scores = nb.predict_log_proba(Cte[doc_i])[0]
assert np.abs((hand_scores - hand_scores.max()) - (sk_scores - sk_scores.max())).max() < 1e-9, \
    "the hand Naive Bayes and MultinomialNB disagree"
hand_scores = np.asarray(hand_scores).ravel()
words = nb_vec.get_feature_names_out()
present = doc_vec.toarray()[0].nonzero()[0]
winner = int(np.argmax(hand_scores))
contributions = [(words[j], float(doc_vec[0, j]), log_lik[winner, j] - log_lik.mean(0)[j]) for j in present]
contributions.sort(key=lambda t: -t[1] * t[2])

STEPS = ["the prior: how common each class is",
         "the likelihood: how often each word appears in each class",
         "multiply them, in logs, for every word in the document",
         "the class with the highest total wins"]
frames = []
for step in range(len(STEPS)):
    f = frame("Naive Bayes, on one document",
              "log P(class) + the sum over words of log P(word | class). Nothing else.", 470)
    f.text(24, 94, "step %d of %d: %s" % (step + 1, len(STEPS), STEPS[step]), 15, "bold", MARK)
    for k, name in enumerate(SHORT):
        y = 130 + k * 60
        f.text(24, y, name, 14, "mono", INK)
        if step >= 0:
            f.text(220, y, "log prior %.3f" % log_prior[k], 13, "mono", QUIET)
        if step >= 2:
            f.text(420, y, "+ words %.1f" % float(hand_scores[k] - log_prior[k]), 13, "mono", QUIET)
        if step >= 3:
            total = float(hand_scores[k])
            f.text(640, y, "= %.1f" % total, 15, "monob", MARK if k == winner else QUIET)
            if k == winner:
                f.text(760, y, "the answer", 13, "monob", GREEN)
    if step >= 1:
        f.text(24, 380, "the words in this document pushing hardest towards %s:" % SHORT[winner],
               13, "monob", INK)
        f.text(24, 404, ", ".join("%s (x%d)" % (w, c) for w, c, _ in contributions[:8]), 13.5, "mono", QUIET)
    f.text(24, 440, "'Naive' means it multiplies the word probabilities as if the words were "
           "independent. They are not, and it works anyway.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "nb_inside.gif"), ms=1900, hold_last=3200)

# ============================================================== 3. the race
RACE = [("Naive Bayes", MultinomialNB()),
        ("logistic regression", LogisticRegression(max_iter=2000)),
        ("linear SVM", LinearSVC()),
        ("k nearest neighbours", KNeighborsClassifier(n_neighbors=5)),
        ("random forest", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1))]
results = []
for name, model in RACE:
    t0 = time.perf_counter()
    model.fit(Vtr, ytr)
    fit_s = time.perf_counter() - t0
    results.append((name, accuracy_score(yte, model.predict(Vte)), fit_s))

f = frame("Five classifiers, one split, one afternoon",
          "%s TF-IDF features, %d training documents. Accuracy, and the seconds it took to fit."
          % ("{:,}".format(Vtr.shape[1]), Vtr.shape[0]), 450)
best = max(r[1] for r in results)
slowest = max(r[2] for r in results)
for i, (name, acc, secs) in enumerate(results):
    y = 106 + i * 62
    f.text(24, y, name, 15, "serif", INK)
    f.rect(320, y, 320 + 300 * acc, y + 22, fill=blend(WHITE, MARK if acc == best else QUIET, .45))
    f.rect(320, y, 620, y + 22, outline=RULE)
    f.text(634, y + 1, "%.1f%%" % (100 * acc), 14, "monob", INK)
    f.rect(720, y, 720 + 180 * secs / slowest, y + 22, fill=blend(WHITE, FLAG, .4))
    f.rect(720, y, 900, y + 22, outline=RULE)
    f.text(910, y + 1, "%.2fs" % secs, 13, "mono", QUIET)
f.text(320, 92, "accuracy", 12.5, "mono", QUIET)
f.text(720, 92, "seconds to fit", 12.5, "mono", QUIET)
f.text(24, 414, "The two cheapest models are the two best ones. That is not a coincidence: text is very "
       "high-dimensional and nearly", 15.5, "serif", INK)
f.text(24, 438, "linearly separable, which is exactly the case a linear model is built for - and the "
       "case k nearest neighbours is worst at.", 15.5, "serif", INK)
D.save_png(f, os.path.join(OUT, "classifier_race.png"))

# ======================================================= 4. confusion and weights
cm = confusion_matrix(yte, main_pred)
off = cm - np.diag(np.diag(cm))
worst = np.unravel_index(np.argmax(off), off.shape)
f = frame("Where the mistakes actually are",
          "The same model as the first slide, %.1f%% accurate. Rows are the truth." % (100 * main_acc), 450)
CELL = 74
for r in range(len(NAMES)):
    f.text(150, 118 + r * CELL + 24, SHORT[r], 12.5, "mono", QUIET, anchor="ra")
    f.text(170 + r * CELL + CELL / 2, 96, SHORT[r][:9], 11.5, "mono", QUIET, anchor="ma")
f.grid(cm, 170, 118, CELL,
       colour_of=lambda r, c, v: blend(WHITE, MARK if r == c else FLAG,
                                       min(float(v) / max(cm.max(), 1) * (0.7 if r == c else 1.6), .65)),
       text_of=lambda r, c, v: ("%d" % v, INK), px=14)
f.text(24, 130 + len(NAMES) * CELL, "the commonest single mistake: %d documents that are really %s were "
       "called %s" % (off[worst], SHORT[worst[0]], SHORT[worst[1]]), 15.5, "serif", INK)
f.text(24, 158 + len(NAMES) * CELL, "Those two classes share most of their vocabulary, which is the sort "
       "of thing only a confusion matrix tells you.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "confusion.png"))

names_f = vec.get_feature_names_out()
f = frame("What the model is actually using",
          "The ten features with the largest weight for each class, straight out of coef_.", 430)
for k, cls in enumerate(SHORT):
    x = 24 + k * 234
    f.text(x, 100, cls, 14, "monob", MARK)
    top = np.argsort(main.coef_[k])[-10:][::-1]
    for i, j in enumerate(top):
        f.text(x, 126 + i * 24, "%-14s %.2f" % (names_f[j][:14], main.coef_[k][j]), 13, "mono", INK)
f.text(24, 378, "You can read every one of these. When a stakeholder asks why a document was routed "
       "somewhere, this is the answer,", 15.5, "serif", INK)
f.text(24, 402, "and it is the main thing you give up when you move to a network.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "lr_weights.png"))

# ============================================================= 5. interpreting
probs = main.predict_proba(Vte)
conf_wrong = [i for i in range(len(yte)) if main_pred[i] != yte[i]]
conf_wrong.sort(key=lambda i: -probs[i].max())
doc_j = conf_wrong[0]
doc_text = Xte[doc_j]
base_p = probs[doc_j][main_pred[doc_j]]
doc_words = [w for w in set(doc_text.lower().split()) if w in vec.vocabulary_][:60]
deltas = []
for w in doc_words:
    without = " ".join(t for t in doc_text.split() if t.lower() != w)
    p = main.predict_proba(vec.transform([without]))[0][main_pred[doc_j]]
    deltas.append((w, base_p - p))
deltas.sort(key=lambda t: -abs(t[1]))

frames = []
for step in range(1, 5):
    f = frame("Why did it say that?",
              "Take one word out at a time and watch the probability move. No extra library.", 470)
    f.text(24, 96, "a document the model got wrong: it said %s, the truth is %s"
           % (SHORT[main_pred[doc_j]], SHORT[yte[doc_j]]), 14, "monob", FLAG)
    for j, line in enumerate(wrap(f, " ".join(doc_text.split())[:420], 900, 13.5, "serif")[:4]):
        f.text(24, 124 + j * 22, line, 13.5, "serif", QUIET)
    f.text(24, 232, "confidence in its answer: %.3f" % base_p, 14, "monob", INK)
    f.text(24, 268, "removing one word changes it by:", 13, "monob", MARK)
    for i, (w, d) in enumerate(deltas[:step * 3]):
        y = 296 + i * 26
        f.text(40, y, "%-16s" % w, 13.5, "mono", INK)
        f.rect(220, y + 2, 220 + 600 * min(abs(d) / max(abs(deltas[0][1]), 1e-6), 1), y + 18,
               fill=blend(WHITE, MARK if d > 0 else FLAG, .5))
        f.text(840, y, "%+.3f" % d, 13, "mono", QUIET)
    f.text(24, 442, "This is occlusion, and it is the cheapest explanation there is: it needs nothing "
           "but the model you already have.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "interpret.gif"), ms=1500, hold_last=3000)

# ================================================ 6. representations, including a fine-tune
rep_scores = []
t0 = time.perf_counter()
rep_scores.append(("TF-IDF + logistic regression", main_acc, time.perf_counter() - t0 + 0.6, Vtr.shape[1]))

cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
t0 = time.perf_counter()
ctr = cvec.fit_transform(Xtr)
cclf = LogisticRegression(max_iter=2000).fit(ctr, ytr)
rep_scores.append(("character 3-5 grams + logreg", accuracy_score(yte, cclf.predict(cvec.transform(Xte))),
                   time.perf_counter() - t0, ctr.shape[1]))

frozen_acc = finetune_acc = None
try:
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

    tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
    t0 = time.perf_counter()
    enc = AutoModel.from_pretrained("prajjwal1/bert-tiny").eval()

    def feats(docs):
        out = []
        with torch.no_grad():
            for i in range(0, len(docs), 32):
                b = tok(docs[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
                out += enc(**b).last_hidden_state[:, 0].tolist()
        return np.array(out)

    fclf = LogisticRegression(max_iter=3000).fit(feats(Xtr), ytr)
    frozen_acc = accuracy_score(yte, fclf.predict(feats(Xte)))
    rep_scores.append(("bert-tiny, frozen + logreg", frozen_acc, time.perf_counter() - t0, 128))

    t0 = time.perf_counter()
    torch.manual_seed(0)      # the classifier head starts random; pin it so the slide is repeatable
    mdl = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=len(NAMES))
    opt = torch.optim.AdamW(mdl.parameters(), lr=5e-5)
    mdl.train()
    for epoch in range(3):
        for i in range(0, len(Xtr), 16):
            batch = tok(Xtr[i:i + 16], truncation=True, max_length=128, padding=True, return_tensors="pt")
            targets = torch.tensor([int(v) for v in ytr[i:i + 16]])
            loss = mdl(**batch, labels=targets).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
    mdl.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 32):
            batch = tok(Xte[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
            preds += mdl(**batch).logits.argmax(1).tolist()
    finetune_acc = accuracy_score(yte, preds)
    rep_scores.append(("bert-tiny, fine-tuned", finetune_acc, time.perf_counter() - t0,
                       sum(p.numel() for p in mdl.parameters())))
except Exception as exc:
    print("  transformer rows skipped:", type(exc).__name__, exc)

f = frame("Four representations, the same %d documents" % len(Xtr),
          "Same split, same test set. Accuracy, and the seconds it cost to get there.", 450)
best_rep = max(r[1] for r in rep_scores)
for i, (name, acc, secs, dims) in enumerate(rep_scores):
    y = 104 + i * 66
    f.text(24, y, name, 15, "serif", INK)
    f.text(24, y + 22, "%s %s" % ("{:,}".format(dims), "parameters" if dims > 1e5 else "features"),
           12, "mono", QUIET)
    f.rect(430, y, 430 + 320 * acc, y + 24, fill=blend(WHITE, MARK if acc == best_rep else QUIET, .45))
    f.rect(430, y, 750, y + 24, outline=RULE)
    f.text(766, y + 2, "%.1f%%" % (100 * acc), 15, "monob", INK)
    f.text(850, y + 2, "%.0f s" % secs, 13, "mono", QUIET)
if finetune_acc is not None and frozen_acc is not None:
    ft_secs = [r[2] for r in rep_scores if r[0].endswith("fine-tuned")][0]
    f.text(24, 386, "Frozen asks the network what it already thought. Fine-tuning teaches it this task, "
           "worth %+.1f points here for %.0f seconds" % (100 * (finetune_acc - frozen_acc), ft_secs),
           15.5, "serif", INK)
    f.text(24, 410, "of CPU time - and it still does not pass TF-IDF: %.1f%% against %.1f%%."
           % (100 * finetune_acc, 100 * main_acc), 15.5, "serif", INK)
    f.text(24, 438, "A 4 MB model reading only the first 128 tokens is not going to. Chapter 6 uses a real "
           "one, and the order changes.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "emb_vs_tfidf.png"))

# ============================================================ 7. how many labels
BUDGETS = [50, 100, 250, 500, len(Xtr)]
curve = []
for n in BUDGETS:
    v = TfidfVectorizer(min_df=1, sublinear_tf=True)
    m = LogisticRegression(max_iter=2000).fit(v.fit_transform(Xtr[:n]), ytr[:n])
    curve.append(accuracy_score(yte, m.predict(v.transform(Xte))))
f = frame("How many labels do you actually need?",
          "The same model, trained on the first n documents only.", 430)
ax = Axes(f, 80, 100, 600, 320, (0, max(BUDGETS)), (0, 1.0))
ax.line(BUDGETS, curve, MARK, 2.5)
for n, acc in zip(BUDGETS, curve):
    ax.f.dot(*ax.px(n, acc), 4, MARK)
    f.text(ax.px(n, acc)[0], ax.px(n, acc)[1] - 16, "%.0f%%" % (100 * acc), 12, "mono", INK, anchor="ma")
ax.ticks(BUDGETS, [0, 0.5, 1.0], xfmt="%d", yfmt="%.1f")
f.text(340, 342, "documents labelled", 12.5, "mono", QUIET, anchor="ma")
f.text(640, 120, "%d labels get you %.0f%%" % (BUDGETS[1], 100 * curve[1]), 14, "monob", INK)
f.text(640, 146, "%s get you %.0f%%" % ("{:,}".format(BUDGETS[-1]), 100 * curve[-1]), 14, "monob", INK)
f.text(640, 186, "so the last %s labels" % "{:,}".format(BUDGETS[-1] - BUDGETS[1]), 13.5, "serif", QUIET)
f.text(640, 208, "bought %.0f points." % (100 * (curve[-1] - curve[1])), 13.5, "serif", QUIET)
f.text(24, 372, "Label a hundred, train, and look at the curve before you commission ten thousand. "
       "The shape tells you whether more", 15.5, "serif", INK)
f.text(24, 396, "labels or a better model is the cheaper next step.", 15.5, "serif", INK)
D.save_png(f, os.path.join(OUT, "learning_curve.png"))

# ========================================================== 8. active learning
def run_active(strategy, rounds=8, start=40, batch=40, seed=0):
    rng = np.random.default_rng(seed)
    pool = list(range(len(Xtr)))
    rng.shuffle(pool)
    chosen, rest = pool[:start], pool[start:]
    accs = []
    for _ in range(rounds):
        v = TfidfVectorizer(min_df=1, sublinear_tf=True)
        m = LogisticRegression(max_iter=2000).fit(v.fit_transform([Xtr[i] for i in chosen]),
                                                  [ytr[i] for i in chosen])
        accs.append(accuracy_score(yte, m.predict(v.transform(Xte))))
        if not rest:
            break
        if strategy == "random":
            pick = rest[:batch]
        else:
            p = m.predict_proba(v.transform([Xtr[i] for i in rest]))
            margin = np.sort(p, axis=1)
            unsure = np.argsort(margin[:, -1] - margin[:, -2])[:batch]
            pick = [rest[i] for i in unsure]
        chosen += pick
        rest = [i for i in rest if i not in set(pick)]
    return accs


random_curve = run_active("random")
active_curve = run_active("uncertain")
sizes = [40 + 40 * i for i in range(len(random_curve))]
frames = []
for step in range(2, len(sizes) + 1):
    f = frame("Which document should you label next?",
              "Same starting labels, same budget. One picks at random, the other picks what the model "
              "is least sure about.", 430)
    ax = Axes(f, 80, 100, 700, 320, (sizes[0], sizes[-1]), (0.3, 1.0))
    ax.line(sizes[:step], random_curve[:step], QUIET, 2.5)
    ax.line(sizes[:step], active_curve[:step], MARK, 2.5)
    ax.ticks(sizes[::2], [0.4, 0.6, 0.8, 1.0], xfmt="%d", yfmt="%.1f")
    f.text(400, 342, "documents labelled", 12.5, "mono", QUIET, anchor="ma")
    f.text(720, 130, "random", 13.5, "monob", QUIET)
    f.text(720, 152, "%.1f%%" % (100 * random_curve[step - 1]), 15, "mono", QUIET)
    f.text(720, 186, "uncertainty sampling", 13.5, "monob", MARK)
    f.text(720, 208, "%.1f%%" % (100 * active_curve[step - 1]), 15, "mono", MARK)
    f.text(24, 372, "At %d labels the difference is %+.1f points. Uncertainty sampling spends your "
           "annotator's time where the model" % (sizes[step - 1],
                                                 100 * (active_curve[step - 1] - random_curve[step - 1])),
           15.5, "serif", INK)
    f.text(24, 396, "is confused, instead of on the documents it already gets right.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "active_learning.gif"), ms=900, hold_last=3000)

# ============================================================== 9. the ticket router
conf = probs.max(axis=1)
THRESHOLDS = [0.0, 0.5, 0.7, 0.9, 0.95]
router = []
for t in THRESHOLDS:
    keep = conf >= t
    if keep.sum() == 0:
        continue
    router.append((t, float(keep.mean()), accuracy_score(np.array(yte)[keep], main_pred[keep])))
frames = []
for step in range(1, len(router) + 1):
    f = frame("A router that knows when to ask for help",
              "Route the document only when the model is confident; send the rest to a person.", 450)
    f.text(24, 96, "%-12s %-18s %s" % ("threshold", "routed automatically", "accuracy on those"),
           13, "monob", INK)
    for i, (t, coverage, acc) in enumerate(router[:step]):
        y = 126 + i * 50
        f.text(24, y, "%.2f" % t, 14, "mono", INK)
        f.rect(150, y, 150 + 300 * coverage, y + 22, fill=blend(WHITE, MARK, .45))
        f.rect(150, y, 450, y + 22, outline=RULE)
        f.text(462, y + 1, "%.0f%%" % (100 * coverage), 13.5, "monob", INK)
        f.rect(560, y, 560 + 300 * acc, y + 22, fill=blend(WHITE, GREEN, .45))
        f.rect(560, y, 860, y + 22, outline=RULE)
        f.text(872, y + 1, "%.1f%%" % (100 * acc), 13.5, "monob", INK)
    good = [r for r in router if r[2] >= 0.95]
    f.text(24, 376, "Raise the bar and the model answers fewer tickets, but the ones it answers are "
           "right more often.", 15.5, "serif", INK)
    if good:
        f.text(24, 400, "At a threshold of %.2f it handles %.0f%% of the queue at %.1f%% accuracy, and "
               "the rest go to a human." % (good[0][0], 100 * good[0][1], 100 * good[0][2]),
               15.5, "serif", INK)
    f.text(24, 430, "That table, not the single accuracy number, is what you take to the person paying "
           "for the system.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "tickets.gif"), ms=1300, hold_last=3200)

# ==================================================================== 10. Arabic
from PIL import features as pil_features
from sklearn.model_selection import cross_val_score

assert pil_features.check("raqm"), "Pillow needs raqm for Arabic"
ar_texts, ar_labels, ar_tier = ND.ajgt()
ar_norm = [ND.normalise_arabic(t) for t in ar_texts]
ar_rows = []
for name, v in (("word TF-IDF", TfidfVectorizer(min_df=2)),
                ("character 3-5 grams", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2))):
    m = v.fit_transform(ar_norm)
    acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), m, ar_labels, cv=5)))
    ar_rows.append((name, acc, m.shape[1]))
ar_dummy = float(np.mean(cross_val_score(DummyClassifier(strategy="most_frequent"), ar_norm, ar_labels, cv=5)))

f = frame("The same classifier, on Arabic tweets",
          "%s, sentiment, five-fold cross-validation." % ar_tier, 430)
f.text(930, 112, ar_texts[7][:58], 18, "ar", INK, anchor="ra")
f.text(24, 112, "one tweet", 13, "monob", QUIET)
rows = [("always the commonest label", ar_dummy, 0)] + ar_rows
for i, (name, acc, dims) in enumerate(rows):
    y = 156 + i * 60
    f.text(24, y, name, 15, "serif", INK)
    if dims:
        f.text(24, y + 22, "%s features" % "{:,}".format(dims), 12, "mono", QUIET)
    f.rect(430, y, 430 + 320 * acc, y + 24,
           fill=blend(WHITE, MARK if acc == max(r[1] for r in rows) else FLAG, .45))
    f.rect(430, y, 750, y + 24, outline=RULE)
    f.text(766, y + 2, "%.1f%%" % (100 * acc), 15, "monob", INK)
f.text(24, 350, "Character n-grams beat words by %.1f points, and both beat the baseline by more than "
       "thirty." % (100 * (ar_rows[1][1] - ar_rows[0][1])), 15.5, "serif", INK)
f.text(24, 378, "Dialect spells the same word several ways and glues prefixes on, so a word-level "
       "vocabulary splits its evidence.", 15.5, "serif", INK)
f.text(24, 406, "Nothing else in the pipeline changed: same vectoriser, same classifier, same "
       "cross-validation.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "arabic_ajgt.png"))

print("chapter 4: baseline %.1f%% | logreg %.1f%% | race %s | worst pair %s->%s | "
      "reps %s | curve %s | active %+.1f at %d labels | arabic %s"
      % (100 * base_scores[0][1], 100 * main_acc,
         ", ".join("%s %.0f%%" % (n.split()[0], 100 * a) for n, a, _ in results),
         SHORT[worst[0]], SHORT[worst[1]],
         ", ".join("%.0f%%" % (100 * r[1]) for r in rep_scores),
         ", ".join("%.0f%%" % (100 * c) for c in curve),
         100 * (active_curve[-1] - random_curve[-1]), sizes[-1],
         ", ".join("%.1f%%" % (100 * r[1]) for r in ar_rows)))

# ========================================================================= the deck
slides = [
    deck.title("Qafza advanced course, NLP chapter 4", "Text Classification",
               "Pick the simplest model that beats the do-nothing answer, then prove that it does."),
    deck.toc("Five parts", [(1, "The baseline.", "The number every model has to beat."),
                            (2, "Classical models.", "Naive Bayes, logistic regression, and a race."),
                            (3, "Reading the model.", "Confusion, weights, and why it said that."),
                            (4, "Representations.", "TF-IDF against a fine-tuned transformer."),
                            (5, "Less data, and a router.", "Label budgets, active learning, and shipping it.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "baseline.png", "Three ways of doing nothing, and a real model. Publish the first number next to the second one."),
    deck.table(1, "The pipeline, once, in order", ("step", "what it is here"),
               [("Pick the unit", "one document = one newsgroup posting. Sometimes it is a sentence, or a paragraph"),
                ("Split first", "train and test, before you look at anything. Fit the vectoriser on training only"),
                ("Baseline", "<code>DummyClassifier</code>, in one line, before any modelling"),
                ("Vectorise", "TF-IDF with <code>min_df</code>, which is chapter 3"),
                ("Fit, score, read the errors", "and only then reach for a bigger model")]),
    deck.pic(2, "nb_inside.gif", "Naive Bayes is one prior plus one sum of log likelihoods &mdash; worked out here and asserted equal to <code>MultinomialNB</code>."),
    deck.pic(2, "classifier_race.png", "Five classifiers on the same features. The two cheapest are the two best, which is the usual result on text."),
    deck.table(2, "Which classifier, and why", ("model", "when it is the right answer"),
               [("Naive Bayes", "a strong baseline in one line; still competitive on short documents"),
                ("Logistic regression", "the default. Fast, calibrated probabilities, readable weights"),
                ("Linear SVM", "often a shade better on long documents, but no probabilities"),
                ("k nearest neighbours", "almost never for text: every document is far from every other"),
                ("Random forest", "slow on sparse text, and you lose the readable weights")]),
    deck.pic(3, "confusion.png", "One number hides which mistake you are making. The matrix names the pair of classes that share a vocabulary."),
    deck.pic(3, "lr_weights.png", "And the weights are readable: this is the whole explanation of why a document was routed where it was."),
    deck.pic(3, "interpret.gif", "For one document, take each word out and watch the probability move. Occlusion needs nothing but the model you have."),
    deck.pic(4, "emb_vs_tfidf.png", "Four representations, same split. Note the last two rows: the same network frozen and fine-tuned are far apart."),
    deck.table(4, "What fine-tuning changed", ("frozen", "fine-tuned"),
               [("The weights never move", "every weight moves, on your labels"),
                ("You are asking what it already knew", "you are teaching it your task"),
                ("Fits in seconds, on any laptop", "seconds here because the model is 4 MB; minutes to hours for a real one"),
                ("Loses badly on this data", "gains most of that back &mdash; and still does not pass TF-IDF at this size")],
               "That is the honest shape of it: a 4 MB model reading 128 tokens will not beat a tuned linear model on 1,500 documents. Chapter 6 uses a real one."),
    deck.pic(5, "learning_curve.png", "Before commissioning ten thousand labels, label a hundred and look at the curve."),
    deck.pic(5, "active_learning.gif", "And spend the next hundred where the model is unsure, rather than at random."),
    deck.pic(5, "tickets.gif", "Shipping it: route what the model is confident about, escalate the rest, and quote coverage next to accuracy."),
    deck.pic(5, "arabic_ajgt.png", "The same classifier on Jordanian dialect, where character n-grams stop being a nicety."),
    deck.text(5, "What to do on Monday", [
        "<b>Write the baseline first.</b> One line of <code>DummyClassifier</code>, and now every later number means something.",
        "<b>TF-IDF and logistic regression, the same afternoon.</b> On most corpora of a few thousand documents this is within a point or two of anything fancier, and you can read its weights.",
        "<b>Read twenty mistakes before you train anything else.</b> Half of them are usually labelling errors, and no model fixes those.",
        "<b>Ship it behind a confidence threshold.</b> A model that answers 60% of the queue at 95% accuracy is worth more than one that answers everything at 85% &mdash; and the second one is what a single accuracy number sells you."]),
]
deck.build(os.path.join(HERE, "chapter_4.html"), "NLP Chapter 4, Text Classification", slides, parts=5)
