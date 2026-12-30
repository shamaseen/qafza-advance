# Deep learning tasks

Seven short notebooks that practise the deep learning lesson (`../Chapter 1/slides/chapter_1.html`) and its notebook
(`../Chapter 1/notebooks/chapter_1.ipynb`). Do them in order.

- Each task is a notebook in `chapter_1/`. Write your code where you see `YOUR_CODE`, and your sentences, between quotes, where you see `YOUR_TEXT`. Run from the top. A check after each step prints `OK` or says what is wrong.
- Tasks 1 to 3 need no training and no download. Tasks 4 to 7 use `chapter_1/emnist.py`: the notebook's letters and network. Keep that file beside the tasks. The first time, it downloads EMNIST (536 MB) unless the notebook has done it.
- The computer needs up to 3 minutes per task. Plan 10 to 20 minutes of your own time.
- The worked solutions, with the answers to the Think questions, are in `chapter_1/solutions/`.

| task | question | slides of the deck *Introduction to Deep Learning & Neural Networks* | notebook |
|---|---|---|---|
| 1 `task1_count_weights` | how many numbers must a network learn? | "The notebook's network: 784 pixels in, 47 classes out", "A network is layers of neurons, one after another" | section 3 |
| 2 `task2_worked_example` | can your own code give the deck's numbers? | "Forward pass: the same neuron six times, every value computed", "Loss: one number says how wrong the answer is", "The chain rule gives the same gradient: three slopes, multiplied", "Update: every weight takes a small step against its gradient" | section 4 |
| 3 `task3_vanishing_gradient` | how much gradient reaches layer 1 of a deep network? | "Multiplied once per layer, the gradient vanishes or explodes", "The gradient is multiplied by each activation's slope", "With He initialization, the gradient survives 20 ReLU layers" | section 4, for `GradientTape` |
| 4 `task4_mixed_pixels` | can a network read letters whose pixels are mixed up? | "One matrix product, plus the biases, gives every sum in a layer", "The notebook's network: 784 pixels in, 47 classes out" | sections 1 to 5 |
| 5 `task5_dropout_batchnorm` | what do dropout and batch norm do, one at a time? | "Dropout switches off random hidden neurons at each step", "Some dropout narrows the gap; too much hurts both", "Batch norm keeps layer 8's activations in a usable range" | sections 6 and 7 |
| 6 `task6_when_to_stop` | which weights do you keep, and when may the learning rate drop? | "After epoch 5 the loss on new data climbs: stop, and keep epoch 5", "A falling learning rate settles; a fixed high one keeps jumping" | section 7 |
| 7 `task7_own_callback` | how do you write your own callback? | "After epoch 5 the loss on new data climbs: stop, and keep epoch 5" | section 7 |

```bash
pip install tensorflow "tensorflow-datasets>=4.9.6" matplotlib jupyter     # Python 3.10 or newer
jupyter notebook chapter_1/task1_count_weights.ipynb
```
