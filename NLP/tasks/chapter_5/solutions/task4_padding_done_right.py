# USAGE
# python3 solutions/task4_padding_done_right.py
#
# NLP chapter 5, task 4 - the worked answer.

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

torch.manual_seed(0)
IN, HID = 8, 6

SENTENCES = ["the delivery was late",
             "awful",
             "the driver called twice and waited outside for ten minutes"]
vocab = sorted({w for s in SENTENCES for w in s.split()})
PAD = len(vocab)
emb = nn.Embedding(len(vocab) + 1, IN, padding_idx=PAD)
rnn = nn.LSTM(IN, HID, batch_first=True)

ids = [torch.tensor([vocab.index(w) for w in s.split()]) for s in SENTENCES]
lengths = torch.tensor([len(i) for i in ids])
print("lengths:", lengths.tolist())

alone = []
with torch.no_grad():
    for i in ids:
        _, (h, _) = rnn(emb(i).unsqueeze(0))
        alone.append(h[0, 0])
alone = torch.stack(alone)

# ------------------- 1. Build the padded batch -------------------
padded = torch.full((len(ids), int(lengths.max())), PAD, dtype=torch.long)
for r, i in enumerate(ids):
    padded[r, :len(i)] = i

# ------------------- 2. The wrong way -------------------
with torch.no_grad():
    _, (h_pad, _) = rnn(emb(padded))
naive = h_pad[0]

# ------------------- 3. The right way -------------------
with torch.no_grad():
    packed = pack_padded_sequence(emb(padded), lengths, batch_first=True, enforce_sorted=False)
    _, (h_packed, _) = rnn(packed)
packed_result = h_packed[0]

# ------------------- The checks -------------------
print("\n%-14s %8s %12s %12s" % ("sentence", "words", "padded", "packed"))
for r, s in enumerate(SENTENCES):
    print("%-14s %8d %12.2e %12.2e" % (s.split()[0] + "...", int(lengths[r]),
                                       float((naive[r] - alone[r]).abs().max()),
                                       float((packed_result[r] - alone[r]).abs().max())))
assert float((packed_result - alone).abs().max()) < 1e-6, \
    "packing should give exactly the one-at-a-time answer"
assert float((naive[1] - alone[1]).abs().max()) > 1e-3, \
    "the padded run should have changed the short sentence"
print("packed matches exactly; padded does not")

worst = int((naive - alone).abs().max(1).values.argmax())
print("\nworst row: %r, %d word%s in a batch padded to %d"
      % (SENTENCES[worst], int(lengths[worst]), "" if lengths[worst] == 1 else "s",
         int(lengths.max())))
print("it was stepped through %d positions of padding before anyone read its state"
      % (int(lengths.max()) - int(lengths[worst])))

# TODO 4, answered:
# The shortest sentence is hurt most, and it is hurt in proportion to how much padding it
# received - which is decided by the longest sentence that happened to land in its batch.
# So the same sentence gets a different vector depending on who it was batched with, and
# the rows that suffer are systematically the short ones: the one-word complaints, the
# titles, the tweets. A single accuracy number hides this completely, because short texts
# are usually a minority of the data. You find it by scoring by length bucket, which is
# worth doing whether or not you think you have this bug.
#
# The same hole appears in mean pooling over a padded batch (divide by the real length,
# not the padded width) and in attention (mask the padded positions before the softmax).
