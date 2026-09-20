# USAGE
# python3 01_lstm_and_gru_cells.py
#
# Both gated cells written out in torch arithmetic, checked against nn.LSTMCell and
# nn.GRUCell, with the parameter counts derived rather than looked up.

import torch
import torch.nn as nn

torch.manual_seed(0)
IN, HID, T = 6, 5, 8
xs = torch.randn(T, 1, IN)

# ------------------- LSTM, by hand -------------------
lstm = nn.LSTMCell(IN, HID)
Wi, Wh = lstm.weight_ih.detach(), lstm.weight_hh.detach()
bi, bh = lstm.bias_ih.detach(), lstm.bias_hh.detach()

h, c = torch.zeros(1, HID), torch.zeros(1, HID)
hand_h, hand_c = torch.zeros(1, HID), torch.zeros(1, HID)
print("step  forget gate (mean)  input gate (mean)   |c|")
for t in range(T):
    x = xs[t]
    z = x @ Wi.T + hand_h @ Wh.T + bi + bh          # one matrix multiply for all four gates
    i_g, f_g, g_g, o_g = z.chunk(4, 1)              # torch's order: i, f, g, o
    i_g, f_g, o_g = torch.sigmoid(i_g), torch.sigmoid(f_g), torch.sigmoid(o_g)
    g_g = torch.tanh(g_g)
    hand_c = f_g * hand_c + i_g * g_g               # the cell is added to, not overwritten
    hand_h = o_g * torch.tanh(hand_c)
    with torch.no_grad():
        h, c = lstm(x, (h, c))
    print("%3d   %17.3f %17.3f %7.3f"
          % (t + 1, float(f_g.mean()), float(i_g.mean()), float(hand_c.norm())))

lstm_gap = float((hand_h - h).abs().max())
print("\nLSTM: max difference from nn.LSTMCell %.2e" % lstm_gap)
assert lstm_gap < 1e-6, "the hand LSTM and torch's disagree"

# ------------------- GRU, by hand -------------------
gru = nn.GRUCell(IN, HID)
Wi, Wh = gru.weight_ih.detach(), gru.weight_hh.detach()
bi, bh = gru.bias_ih.detach(), gru.bias_hh.detach()

h = torch.zeros(1, HID)
hand = torch.zeros(1, HID)
for t in range(T):
    x = xs[t]
    xr, xz, xn = (x @ Wi.T + bi).chunk(3, 1)        # torch's order: reset, update, new
    hr, hz, hn = (hand @ Wh.T + bh).chunk(3, 1)
    r = torch.sigmoid(xr + hr)
    z = torch.sigmoid(xz + hz)
    n = torch.tanh(xn + r * hn)                     # the reset gate sits inside the tanh
    hand = (1 - z) * n + z * hand                   # one gate decides keep versus replace
    with torch.no_grad():
        h = gru(x, h)

gru_gap = float((hand - h).abs().max())
print("GRU : max difference from nn.GRUCell  %.2e" % gru_gap)
assert gru_gap < 1e-6, "the hand GRU and torch's disagree"

# ------------------- The parameter counts, derived -------------------
def count(gates, in_d, hid_d):
    """gates * (input matrix + recurrent matrix + two bias vectors)"""
    return gates * (in_d * hid_d + hid_d * hid_d + 2 * hid_d)


for name, gates, module in (("RNN", 1, nn.RNN(IN, HID)), ("GRU", 3, nn.GRU(IN, HID)),
                            ("LSTM", 4, nn.LSTM(IN, HID))):
    hand_n = count(gates, IN, HID)
    real_n = sum(p.numel() for p in module.parameters())
    print("%-5s %d gate(s): %5d parameters by formula, %5d by torch" % (name, gates, hand_n, real_n))
    assert hand_n == real_n, "the %s formula is wrong" % name

print("\nThe LSTM is four copies of the RNN's arithmetic and the GRU three. That is the whole")
print("difference in cost. What you buy is the line 'c = f * c + i * g': a path from step 1")
print("to step 100 with no repeated matrix on it.")
