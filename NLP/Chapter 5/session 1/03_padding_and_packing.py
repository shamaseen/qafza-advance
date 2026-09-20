# USAGE
# python3 03_padding_and_packing.py
#
# Sentences come in different lengths and a tensor does not. Padding fixes the shape and
# breaks the answer, unless you tell the RNN where the real text stops.

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

torch.manual_seed(0)
IN, HID = 8, 5

SENTENCES = ["the food was cold",
             "bad",
             "i waited an hour and then they lost my order"]
vocab = sorted({w for s in SENTENCES for w in s.split()})
PAD = len(vocab)                                 # its own id, so no real word is confused for padding
emb = nn.Embedding(len(vocab) + 1, IN, padding_idx=PAD)
rnn = nn.RNN(IN, HID, batch_first=True)

ids = [torch.tensor([vocab.index(w) for w in s.split()]) for s in SENTENCES]
lengths = torch.tensor([len(i) for i in ids])
print("lengths:", lengths.tolist())

# ------------------- One at a time: the answer we want -------------------
alone = []
with torch.no_grad():
    for i in ids:
        out, h = rnn(emb(i).unsqueeze(0))
        alone.append(h[0, 0])

# ------------------- Padded into one batch, read to the end -------------------
padded = torch.full((len(ids), int(lengths.max())), PAD, dtype=torch.long)
for r, i in enumerate(ids):
    padded[r, :len(i)] = i
with torch.no_grad():
    out_pad, h_pad = rnn(emb(padded))
naive = h_pad[0]

# ------------------- Padded, but packed so the RNN stops at the real end -------------------
with torch.no_grad():
    packed = pack_padded_sequence(emb(padded), lengths, batch_first=True, enforce_sorted=False)
    out_packed, h_packed = rnn(packed)
correct = h_packed[0]

print("\n%-14s %10s %10s" % ("sentence", "padded", "packed"))
for r, s in enumerate(SENTENCES):
    print("%-14s %10.2e %10.2e" % (s.split()[0] + "...",
                                   float((naive[r] - alone[r]).abs().max()),
                                   float((correct[r] - alone[r]).abs().max())))
print("(difference from reading that sentence on its own)")

assert float((correct - torch.stack(alone)).abs().max()) < 1e-6, "packing should be exact"
assert float((naive[1] - alone[1]).abs().max()) > 1e-3, "padding should have changed the short one"

# ------------------- Why -------------------
print("\nThe padded run keeps stepping after the sentence ends: %d extra steps for 'bad'."
      % (int(lengths.max()) - int(lengths[1])))
print("Even with padding_idx, so the pad embedding is all zeros, each extra step still runs")
print("h = tanh(0 @ W_x + h @ W_h + b): the state keeps moving, and the final vector belongs")
print("to a sentence that was never written.")
print("\nThree ways out, in order of how often they are right:")
print("  1. pack_padded_sequence, as above - exact, and it is what the last hidden state means")
print("  2. gather out[r, lengths[r] - 1] yourself from the padded output - same answer, more code")
print("  3. sort by length into batches, so most batches barely pad at all - saves the compute")
print("\nThe same hole is in mean pooling over a padded batch: divide by the real length, not")
print("by the padded width, or every short sentence gets pulled towards zero.")
lens = lengths.unsqueeze(1).float()
mask = (padded != PAD).float().unsqueeze(2)
with torch.no_grad():
    wrong_mean = out_pad.mean(1)
    right_mean = (out_pad * mask).sum(1) / lens
print("mean pooling, padded vs masked, worst difference: %.2e"
      % float((wrong_mean - right_mean).abs().max()))
