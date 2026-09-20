# NLP — Tasks

Twenty-four tasks, four per chapter. Each one is a script with the steps already written
as comments: open it, fill in the TODOs, run it. The worked answer sits next to it in
`solutions/`.

```bash
cd "NLP/tasks/chapter_3"
python3 task1_tfidf_by_hand.py              # your turn
python3 solutions/task1_tfidf_by_hand.py    # the answer
```

Every starter runs as it stands — it loads its data, prints what it has, and tells you
which TODO to fill in — so you can check your setup before writing a line. Every solution
ends in an `assert` that fails loudly if the answer is wrong, and most of those asserts
compare your arithmetic against the library's: hand TF-IDF against `TfidfVectorizer`,
hand Naive Bayes against `MultinomialNB`, a hand RNN cell against `nn.RNNCell`, hand
attention against `F.scaled_dot_product_attention`.

Requirements: `pip install nltk scikit-learn`. Chapters 5 and 6 also need
`torch transformers`. Nothing needs a GPU.

**Every task runs with no network.** `nlp_data.py` falls back to a 20-document corpus
written inside the file, and every task was run that way. The checks that compare your
arithmetic against a library still assert on that corpus — hand TF-IDF, Naive Bayes, the
RNN cell, attention — because arithmetic does not need data. The checks that compare
*models* stand down and say so: twenty documents cannot support "beat the baseline by 30
points", and a task that asserted it would be measuring the fallback rather than your
work. Fetch the real corpus and those checks come back.

On this machine chapters 5 and 6 run in the `tf` conda environment, because the default
python's torch cannot hand a tensor to NumPy:

```bash
~/anaconda3/envs/tf/bin/python solutions/task1_rnn_cell_by_hand.py
```

---

## Chapter 1 — Introduction to NLP

| | task | what you build |
|---|---|---|
| 1 | `task1_text_to_numbers.py` | a sentence to a count vector by hand, asserted equal to `CountVectorizer` |
| 2 | `task2_zipf.py` | the rank-frequency curve of a real corpus, and how few words carry half of it |
| 3 | `task3_ambiguity.py` | counting the readings: the real parse trees of one sentence, and the ambiguity named from data |
| 4 | `task4_rule_vs_model.py` | write a keyword rule, then beat it with TF-IDF — accuracy and fit time for both |

## Chapter 2 — The NLP pipeline

| | task | what you build |
|---|---|---|
| 1 | `task1_clean_html.py` | get the text out of a page — and meet the `&nbsp;` that breaks a naive assert |
| 2 | `task2_tokenise.py` | write a tokenizer, then find out where it is wrong against `word_tokenize` |
| 3 | `task3_normalise.py` | lowercasing, stemming and stop words: what each one buys, and what it costs |
| 4 | `task4_metrics_by_hand.py` | precision, recall and F1 by hand, asserted against `classification_report` |

## Chapter 3 — Text representation

| | task | what you build |
|---|---|---|
| 1 | `task1_tfidf_by_hand.py` | TF-IDF from the definition, within 1e-12 of scikit-learn's |
| 2 | `task2_order_and_cosine.py` | what counting throws away, and how much of it bigrams give back |
| 3 | `task3_ppmi_svd.py` | word vectors by counting: PPMI on a co-occurrence matrix, then SVD |
| 4 | `task4_word2vec_numpy.py` | train them instead — skip-gram with negative sampling, and a loss that goes down |

## Chapter 4 — Text classification

| | task | what you build |
|---|---|---|
| 1 | `task1_naive_bayes_by_hand.py` | one prior plus a sum of log likelihoods, asserted against `MultinomialNB` |
| 2 | `task2_beat_the_baseline.py` | a model that beats `DummyClassifier`, with the baseline published next to it |
| 3 | `task3_explain_a_prediction.py` | occlusion: remove a word, watch the probability move, and name the evidence |
| 4 | `task4_route_tickets.py` | coverage at a precision target, chosen on validation and checked on test |

## Chapter 5 — Sequence models

| | task | what you build |
|---|---|---|
| 1 | `task1_rnn_cell_by_hand.py` | `h = tanh(x W_x + h W_h + b)` in numpy, within 1e-6 of `nn.RNNCell`, then the gradient's reach measured |
| 2 | `task2_open_the_forget_gate.py` | the same LSTM at chance and at 100%, decided by one bias value |
| 3 | `task3_attention_by_hand.py` | scaled dot-product attention and its causal mask, both asserted against torch |
| 4 | `task4_padding_done_right.py` | the padding bug that raises no error, and `pack_padded_sequence` fixing it exactly |

## Chapter 6 — Transformers

| | task | what you build |
|---|---|---|
| 1 | `task1_multihead_by_hand.py` | project, split, attend, join — asserted against `nn.MultiheadAttention`, then why more heads cost nothing |
| 2 | `task2_tokenizer_audit.py` | pieces per word on jargon and on Arabic, and what that does to a 512-position window |
| 3 | `task3_find_the_crossover.py` | TF-IDF against a fine-tuned transformer at four label budgets, and the point where they swap |
| 4 | `task4_serve_with_a_threshold.py` | an abstain threshold chosen on validation, and the precision it loses on test |

---

## If a task fails

The starter prints which TODO to fill in and stops — that is not a failure. A solution
that fails its assert is: read the message, because every one of them names the two
things that were supposed to agree. If a download is the problem, `python3 nlp_data.py`
prints which tier each corpus came from, and the `TINY` tier means it is running on the
copy written inside the file.
