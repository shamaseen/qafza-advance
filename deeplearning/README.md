# Deep Learning

What a neuron is, how a network learns from its error, and how to train one on real handwriting without letting it memorise.

## Where this sits in the course

**CV 1-4 → deep learning → CV 5-6 → NLP 1-6 → GenAI 1-2 → Final Project.**

In CV 1-4 a person chose every kernel and threshold. Here a network learns its own features from examples. A rule we
wrote reads 52.9% of new handwritten letters; the notebook's network reads 86.8% of the same letters (and 86.5% of the
test letters, opened once). CV chapter 5 then replaces the dense layer, which cannot afford a photograph, with a small learned
window. NLP 4-6 use the same pieces: dense layers, softmax, cross-entropy, backpropagation and dropout.

## What is here

```
deeplearning/
  README.md, CREDITS.md
  Chapter 1/
    Introduction to Deep Learning & Neural Networks.pptx    the course author's slides
    slides/chapter_1.html                                  the deck; it needs images/ and photos/ beside it
    notebooks/chapter_1.ipynb                              the notebook: EMNIST, from the first look to the test
    notebooks/runs.json                                    every number of the notebook's run, read by the deck
  tasks/                                                   seven tasks with solutions, see tasks/README.md
```

- **The deck.** Open `Chapter 1/slides/chapter_1.html` in a browser. The arrow keys step through a slide, **n** opens the speaker notes in English and Arabic, **s** a speaker window. To move the deck, copy the whole `slides/` folder.
- **The notebook.** Run it from its own folder. It saves `emnist_best.keras` and `emnist_training.csv` there.

```bash
pip install tensorflow "tensorflow-datasets>=4.9.6" matplotlib jupyter     # Python 3.10 or newer
cd "deeplearning/Chapter 1/notebooks" && jupyter notebook chapter_1.ipynb
```

About 6 minutes of computing on the course laptop's processor, and one download of 536 MB.

## The deck, part by part

1. **What deep learning is:** the network learns the features and the rule, and more letters keep helping it
2. **One neuron, then a network:** weights, bias, the bend, softmax, and the notebook's network 784 → 512 → 256 → 47
3. **Learning from the error:** forward, loss, backward, update, on one small network that you can check by hand; then gradient descent, the learning rate, and cross-entropy, the loss of every network in the course that chooses a class
4. **When the gradient misbehaves:** why it vanishes or explodes in a deep network, and what keeps it alive
5. **Training one well:** mini-batches, Adam, overfitting, early stopping, dropout, and what the network still misreads

## The notebook, step by step

| | |
|---|---|
| 1, 2 | Look at the letters, turn them upright, scale them, keep 10,000 aside |
| 3 | A rule that a person writes: 52.9% |
| 4, 5 | Build the network, count its 545,327 weights, take one training step by hand |
| 6 | Train it: lowest validation loss at epoch 5; after 20 epochs 94.8% on the training letters, 83.2% on new ones |
| 7 | Dropout at five rates, both scores with every neuron on: 0.1 is best |
| 8 | Dropout, batch norm and callbacks together: 86.8% on the validation letters |
| 9 | The test set, once: 86.5%, and the letters it still misreads |

These numbers come from the run saved in `Chapter 1/notebooks/runs.json`.

## Tasks

Seven tasks in `tasks/chapter_1/`, in order. The first three need no training and no download. See `tasks/README.md`.

The decks and notebooks are built with a private kit; the course README says where it is.
