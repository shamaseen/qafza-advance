# USAGE
# python3 task4_padding_done_right.py
#
# NLP chapter 5, task 4 - the bug that does not raise an exception
# Batching sentences of different lengths changes the answer unless you say where each
# one ends. Fill in the TODOs. The worked answer is in solutions/task4_padding_done_right.py.

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

torch.manual_seed(0)
IN, HID = 8, 6

SENTENCES = ["the delivery was late",
             "awful",
             "the driver called twice and waited outside for ten minutes"]
vocab = sorted({w for s in SENTENCES for w in s.split()})
PAD = len(vocab)                                  # its own id, not a real word
emb = nn.Embedding(len(vocab) + 1, IN, padding_idx=PAD)
rnn = nn.LSTM(IN, HID, batch_first=True)

ids = [torch.tensor([vocab.index(w) for w in s.split()]) for s in SENTENCES]
lengths = torch.tensor([len(i) for i in ids])
print("lengths:", lengths.tolist())

# The answer we want: each sentence run on its own, with no padding anywhere.
alone = []
with torch.no_grad():
    for i in ids:
        _, (h, _) = rnn(emb(i).unsqueeze(0))
        alone.append(h[0, 0])
alone = torch.stack(alone)

# ------------------- 1. Build the padded batch -------------------
# TODO 1: make a tensor of shape (3, max length) holding every sentence, with PAD filling
#         the rest of each row. torch.full is the easy way to start it.
padded = None

# ------------------- 2. The wrong way, so you can see what it costs -------------------
# TODO 2: run the padded batch straight through the LSTM and keep the final hidden state
#         (the h from `out, (h, c) = rnn(emb(padded))`). Print how far each row is from
#         the matching row of `alone`.
naive = None

# ------------------- 3. The right way -------------------
# TODO 3: do it again with pack_padded_sequence(..., batch_first=True, enforce_sorted=False)
#         so the LSTM stops at each sentence's real end, and compare to `alone` again.
packed_result = None

# ------------------- The checks -------------------
if packed_result is None or naive is None:
    print("fill in the TODOs above and these checks will run")
else:
    print("\n%-14s %12s %12s" % ("sentence", "padded", "packed"))
    for r, s in enumerate(SENTENCES):
        print("%-14s %12.2e %12.2e" % (s.split()[0] + "...",
                                       float((naive[r] - alone[r]).abs().max()),
                                       float((packed_result[r] - alone[r]).abs().max())))
    assert float((packed_result - alone).abs().max()) < 1e-6, \
        "packing should give exactly the one-at-a-time answer"
    assert float((naive[1] - alone[1]).abs().max()) > 1e-3, \
        "the padded run should have changed the short sentence"
    print("packed matches exactly; padded does not")

# TODO 4: in a comment, answer this: the padded run produced no error, no warning, and a
#         perfectly reasonable-looking vector. Which sentence in this batch was hurt most,
#         and what does that tell you about how this bug shows up in a real dataset where
#         lengths vary a lot? (Think about which rows of your data get the worst
#         predictions, and whether a single accuracy number would reveal it.)
