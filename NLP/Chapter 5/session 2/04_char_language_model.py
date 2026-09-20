# USAGE
# python3 04_char_language_model.py
# python3 04_char_language_model.py --steps 1500 --temperature 0.3
#
# The task an LSTM is actually built for: predict the next character, then feed your own
# prediction back in. Trained on a few hundred kilobytes of movie reviews, on a CPU.

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-s", "--steps", type=int, default=1200)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--window", type=int, default=80)
ap.add_argument("-t", "--temperature", type=float, default=0.8)
ap.add_argument("--seed-text", default="the movie ")
args = vars(ap.parse_args())

texts, labels, tier = ND.movie_reviews(n_per_class=250)
corpus = "\n".join(texts)[:400_000]
chars = sorted(set(corpus))
index = {c: i for i, c in enumerate(chars)}
data = torch.tensor([index[c] for c in corpus])
print("%s: %s characters, %d distinct" % (tier, "{:,}".format(len(corpus)), len(chars)))


class CharLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(chars), 48)
        self.lstm = nn.LSTM(48, args["hidden"], batch_first=True)
        with torch.no_grad():
            self.lstm.bias_ih_l0[args["hidden"]:2 * args["hidden"]].fill_(1.0)
        self.out = nn.Linear(args["hidden"], len(chars))

    def forward(self, x, state=None):
        e, state = self.lstm(self.emb(x), state)
        return self.out(e), state


torch.manual_seed(0)
model = CharLM()
opt = torch.optim.Adam(model.parameters(), 3e-3)
W, BATCH = args["window"], 64

t0 = time.perf_counter()
for step in range(1, args["steps"] + 1):
    starts = torch.randint(0, len(data) - W - 1, (BATCH,))
    x = torch.stack([data[s:s + W] for s in starts])
    y = torch.stack([data[s + 1:s + W + 1] for s in starts])       # the label is the input, shifted
    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    last_loss = float(loss.detach())
    if step % 200 == 0:
        print("step %5d  loss %.3f  perplexity %.1f  (%.0f s)"
              % (step, last_loss, math.exp(last_loss), time.perf_counter() - t0))

# ------------------- Sampling: feed the prediction back in -------------------
def sample(prompt, n=300, temperature=1.0):
    model.eval()
    state = None
    ids = torch.tensor([[index.get(c, 0) for c in prompt]])
    with torch.no_grad():
        logits, state = model(ids, state)
        out = prompt
        nxt = logits[:, -1]
        for _ in range(n):
            probs = F.softmax(nxt / max(temperature, 1e-6), dim=-1)
            pick = int(torch.multinomial(probs, 1))
            out += chars[pick]
            logits, state = model(torch.tensor([[pick]]), state)     # one character at a time
            nxt = logits[:, -1]
    return out


print("\n----- temperature %.2f -----" % args["temperature"])
print(sample(args["seed_text"], temperature=args["temperature"]))
print("\n----- temperature 0.2, almost greedy -----")
print(sample(args["seed_text"], n=160, temperature=0.2))
print("\n----- temperature 1.5, almost random -----")
print(sample(args["seed_text"], n=160, temperature=1.5))

# ------------------- What it learned, and what it did not -------------------
final_ppl = math.exp(last_loss)
uniform_ppl = len(chars)
print("\nperplexity %.1f against %d for guessing uniformly: the model is %.0f times less"
      % (final_ppl, uniform_ppl, uniform_ppl / final_ppl))
print("surprised by the next character than a coin with %d sides." % uniform_ppl)
assert final_ppl < uniform_ppl / 2, "the language model should be well under the uniform baseline"

print("\nIt was never told what a word is. Spaces, word shapes and the habit of closing a")
print("bracket are all things it read off the characters. What it does not have is any")
print("plan beyond the next character, which is why a long sample drifts.")
print("\nThis is the whole of language modelling, at a scale you can watch. Swap characters")
print("for sub-word pieces, the LSTM for a transformer, and 400 KB for a terabyte, and the")
print("training loop above does not change.")
