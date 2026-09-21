# Natural Language Processing

Six chapters, from counting words to fine-tuning a transformer. Each chapter is a slide
deck you teach from, **one notebook you run live**, and four tasks whose solutions end in
an assert. The notebook is the session: open it, run it top to bottom, and the chapter is
taught.

**Every figure in every deck is computed.** Nothing is drawn to look like a tokenizer or
a TF-IDF matrix: the build runs the real call, and where a slide shows arithmetic the
build asserts it matches the library before the picture is written. A caption that claims
an effect carries the measured number next to it.

## The six chapters

| chapter | what it teaches | deck | notebook | tasks |
|---|---|---|---|---|
| 1 Introduction to NLP | what language is, why it is hard, and the three kinds of program that read it | 17 slides | `chapter_1.ipynb` | 4 |
| 2 The NLP Pipeline | acquisition, cleanup, pre-processing, features, modelling, evaluation, and what happens after | 18 slides | `chapter_2.ipynb` (+ an OCR appendix) | 4 |
| 3 Text Representation | one-hot, bag of words, n-grams, TF-IDF, embeddings, contextual vectors | 19 slides | `chapter_3.ipynb` | 4 |
| 4 Text Classification | Naive Bayes to a fine-tuned language model, and the baseline each must beat | 17 slides | `chapter_4.ipynb` | 4 |
| 5 Sequence Models | RNN, LSTM, GRU, seq2seq, attention | 14 slides | `chapter_5.ipynb` | 4 |
| 6 Transformers | self-attention, BERT and friends, tokenizers, fine-tuning, serving | 21 slides | `chapter_6.ipynb` (+ `serving_fastapi.ipynb`) | 4 |

**106 slides, 6 chapter notebooks, 24 tasks with worked answers.** One notebook per
chapter: open it, run it top to bottom, and you have taught the chapter. Every figure in
it is the picture from the deck, and every number under the picture is computed while the
notebook runs.

```bash
cd "NLP/Chapter 5/notebooks"
jupyter lab chapter_5.ipynb          # or: jupyter notebook
```

Chapters 1-4 run in any python with nltk and scikit-learn. Chapters 5 and 6 need torch
and transformers; on this machine that is the `tf` environment, registered as the
**Python (tf)** kernel:

```bash
~/anaconda3/envs/tf/bin/python -m ipykernel install --user --name qafza-tf --display-name "Python (tf)"
```

Each chapter keeps its original PowerPoint beside the deck (`Chapter N/*.pptx`) as source
material and extended reading. The HTML deck is the spine you teach from; the pptx is
where the extra applied slides live.

The reference book is `Practical Natural Language Processing (O'Reilly 2020).pdf`, and
`NLP Outline.docx` is the course outline these chapters follow.

## Running it

```bash
python3 check_env.py          # what this machine can run, and what it still needs
python3 nlp_data.py           # the corpora, and which tier each one came from
```

```bash
cd "NLP/Chapter 5/slides" && ~/anaconda3/envs/tf/bin/python build.py   # rebuild a deck
open "NLP/Chapter 5/slides/chapter_5.html"                             # teach from it
```

Chapters 1–4 need only **nltk + scikit-learn**, on the CPU, in the default python.
Chapters 5–6 add **torch + transformers**, still on the CPU with small models —
`prajjwal1/bert-tiny` is 18 MB and already cached here. Nothing in this course needs a
GPU; if you have one it is used, and if you do not the numbers are the same, just slower.

On this machine torch prints a NumPy-version and a CUDA-capability warning on import.
Both are harmless for this course, but `tensor.numpy()` does raise — the scripts use
`.tolist()`, and the two chapters that need more run in the `tf` conda environment.

## The corpora

| source | size | used by |
|---|---|---|
| nltk `punkt`, `stopwords`, `wordnet`, `movie_reviews`, `treebank`, POS tagger, NE chunker | ~95 MB, downloaded once | chapters 1–4 |
| scikit-learn 20 newsgroups | 14 MB, cached on first use | chapters 2, 4, 6 |
| `prajjwal1/bert-tiny` | 18 MB, already cached | chapters 3, 6 |
| `data/ajgt_1800.csv` | 160 KB, in the repo | the Arabic note in every chapter |

`nlp_data.py` loads all of them through one door, in three tiers: the real corpus if it
is here, fetch it once if it is not, and failing both a 24-document corpus written into
the file. Every loader returns the tier it used, so a script can say where its numbers
came from. **Nothing in this course dies on a missing download.**

## Arabic

The course is taught in English. Each chapter ends with one slide on what changes for
Arabic, and that slide is computed like every other: the 1,800 Jordanian tweets in
`data/ajgt_1800.csv`, tokenised and normalised by the same code you just watched run on
English.

Normalisation — stripping tashkeel and tatweel, folding the alef forms, alef maqsura to
ya, ta marbuta to ha — is in `nlp_data.normalise_arabic`. On AJGT it changes **425 of the
1,800 tweets** and shrinks the vocabulary from 7,031 words to 6,937.

Drawing Arabic in a figure needs Pillow built with **raqm**, or the letters come out
unjoined and left-to-right. `check_env.py` reports it, and every build that draws Arabic
asserts it.
