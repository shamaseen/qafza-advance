# USAGE
# python3 make_visuals_training.py            (or it runs from make_visuals.py)
#
# The pictures for "training deep networks": activations, vanishing gradients and
# initialisation, the optimisers, and learning-rate schedules.
#
# Same rule as make_visuals.py: nothing is hand-drawn. Every curve, every number and
# every path below comes out of the numpy code in this file, and the asserts at the
# bottom fail the build if a demo stops showing what its caption claims.

import argparse
import math
import os

import numpy as np

from make_visuals import (Plot, save_gif, font, SURFACE, INK, MUTED, GRID, S1, S2, S3,
                          two_moons, sigmoid, SS)

PANEL = (42, 120, 214)


# ----------------------------------------------------------------- activations
def erf(x):
    return np.vectorize(math.erf)(x)


ACTS = [
    ("ReLU", lambda x: np.maximum(x, 0), "max(0, x)", "dead below zero"),
    ("Leaky ReLU", lambda x: np.where(x > 0, x, 0.1 * x), "x if x>0 else 0.1x", "never fully dead"),
    ("PReLU", lambda x: np.where(x > 0, x, 0.25 * x), "x if x>0 else a*x", "a is learned, one per map"),
    ("ELU", lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1), "exp(x)-1 below zero", "smooth, mean nearer 0"),
    ("SELU", lambda x: 1.0507 * np.where(x > 0, x, 1.67326 * (np.exp(np.minimum(x, 0)) - 1)),
     "ELU x 1.05", "self-normalising, strict rules"),
    ("GELU", lambda x: 0.5 * x * (1 + erf(x / np.sqrt(2))), "x P(X<=x)", "the transformer default"),
    ("Swish", lambda x: x * sigmoid(x), "x sigmoid(x)", "smooth, dips below 0"),
    ("Mish", lambda x: x * np.tanh(np.log1p(np.exp(np.minimum(x, 30)))), "x tanh(softplus x)", "smoother still, slower"),
]


def deriv(fn, x):
    h = 1e-4
    return (fn(x + h) - fn(x - h)) / (2 * h)


def activation_zoo(out):
    """Eight activations, each with its slope, and the saturation measured."""
    W_, H_ = 960, 700
    p = Plot(0, 0, 1, 1, (0, 1), (0, 1), w=W_, h=H_)
    d = p.d
    d.text((24 * SS, 18 * SS), "The activations, and what each one does to the slope",
           font=font(15, bold=True, serif=True), fill=INK)
    d.text((24 * SS, 46 * SS),
           "Solid: the function. Dashed: its derivative - the number the gradient gets multiplied by.",
           font=font(11, serif=True), fill=MUTED)

    xs = np.linspace(-6, 6, 600)
    # two measured numbers per activation: the largest slope it can pass on, and how
    # much of this range it is flat over
    slope = {}
    for name, fn in [("sigmoid", sigmoid), ("tanh", np.tanh)] + [(n_, f_) for n_, f_, _, _ in ACTS]:
        d = deriv(fn, xs)
        slope[name] = (float(np.abs(d).max()), float((np.abs(d) < 0.05).mean()))

    PW, PH = 216, 168
    for k, (name, fn, formula, note) in enumerate(ACTS):
        col, row = k % 4, k // 4
        x0, y0 = 24 + col * 234, 104 + row * 268
        sub = Plot(x0, y0, x0 + PW, y0 + PH, (-4, 4), (-1.6, 4), w=W_, h=H_)
        sub.im, sub.d = p.im, p.d                      # draw into the one canvas
        sub.grid(xticks=(-4, 0, 4), yticks=(0, 2, 4))
        sub.line(xs, fn(xs), PANEL, width=2)
        sub.line(xs, deriv(fn, xs), S2, width=1)
        p.text(x0, y0 - 26, name, INK, size=12, bold=True)
        p.text(x0, y0 - 10, formula, MUTED, size=9.5, mono=True)
        p.text(x0, y0 + PH + 28, note, MUTED, size=10)
        p.text(x0, y0 + PH + 46, "largest slope %.2f" % slope[name][0], MUTED, size=9.5, mono=True)
        p.text(x0, y0 + PH + 62, "flat on %.0f%% of [-6, 6]" % (100 * slope[name][1]), MUTED, size=9.5, mono=True)

    p.text(24, H_ - 42, "The number that matters is the largest slope. Sigmoid's never exceeds %.2f, so twenty layers "
           "multiply the gradient by at most %.2f^20 - that is" % (slope["sigmoid"][0], slope["sigmoid"][0]),
           INK, size=11)
    p.text(24, H_ - 24, "about %.0e. Every activation above can pass on a slope of %.0f, which is why they replaced it. "
           "Start with ReLU; reach for the rest when it stalls."
           % (slope["sigmoid"][0] ** 20, slope["ReLU"][0]), MUTED, size=11)
    p.out().save(out + "/20_activations_zoo.png", optimize=True)
    return "20_activations_zoo.png", slope


# ------------------------------------------------ vanishing gradients and init
def signal_walk(kind, init, depth=20, width=100, n=256, seed=0):
    """One forward pass and one backward pass; the spread at every layer."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, width))
    acts, Ws = [a], []
    for _ in range(depth):
        fan_in, fan_out = width, width
        if init == "naive":
            sd = 1.0
        elif init == "glorot":
            sd = math.sqrt(2.0 / (fan_in + fan_out))
        else:                                    # he
            sd = math.sqrt(2.0 / fan_in)
        W = rng.normal(0, sd, (width, width))
        z = acts[-1] @ W
        a = sigmoid(z) if kind == "sigmoid" else np.maximum(z, 0)
        Ws.append(W)
        acts.append(a)
    fwd = [float(x.std()) for x in acts]

    g = rng.normal(0, 1, (n, width))             # a gradient arriving at the top
    back = [float(g.std())]
    for L in range(depth - 1, -1, -1):
        a_out = acts[L + 1]
        slope = a_out * (1 - a_out) if kind == "sigmoid" else (a_out > 0).astype(float)
        g = (g * slope) @ Ws[L].T
        back.append(float(g.std()))
    return fwd, back[::-1]


RUNS = [("sigmoid, Glorot init", "sigmoid", "glorot", S2),          # vanishes
        ("ReLU, naive N(0, 1)", "relu", "naive", (188, 80, 160)),    # explodes
        ("ReLU, He init", "relu", "he", S1)]                         # holds


def vanishing(out, depth=20):
    walks = {label: signal_walk(kind, init, depth=depth) for label, kind, init, _ in RUNS}
    frames = []
    for step in range(depth + 1):
        p = Plot(58, 54, 420, 194, (0, depth), (-15, 18),
                 title="Vanishing and exploding, in one picture", w=560, h=260)
        p.grid(xticks=(0, 5, 10, 15, 20), yticks=(-14, -7, 0, 7, 14), yfmt="1e{:g}")
        for (label, _, _, col) in RUNS:
            back = walks[label][1]
            xs = list(range(depth, depth - step - 1, -1))
            ys = [math.log10(max(back[i], 1e-30)) for i in xs]
            if len(xs) > 1:
                p.line(xs, ys, col, width=2)
            if xs:
                p.dot(xs[-1], ys[-1], col, r=3)
        p.text(430, 60, "spread of the gradient", INK, size=10, bold=True)
        for j, (label, _, _, col) in enumerate(RUNS):
            back = walks[label][1]
            y = 80 + j * 40
            p.d.rectangle([430 * SS, (y - 6) * SS, 444 * SS, (y + 4) * SS], fill=col)
            p.text(450, y - 8, label, INK, size=9.5)
            p.text(450, y + 6, "layer 1: %.1e" % back[0], MUTED, size=9.5, mono=True)
        p.text(58, 212, "Each layer multiplies the gradient by its weights and by the activation's slope. Both can run away.",
               MUTED, size=10)
        p.text(58, 228, "Sigmoid caps the slope at 0.25, so the signal dies. N(0, 1) weights over 100 units multiply it "
               "by about 7 a layer, so it blows up.", MUTED, size=10)
        p.text(58, 244, "He init sizes the weights to the fan-in, which is the whole trick: 2/fan_in for ReLU, "
               "2/(fan_in+fan_out) for sigmoid or tanh.", MUTED, size=10)
        frames.append(p.out())
    n = save_gif(frames, out + "/21_vanishing.gif", duration=150, hold=2600)
    return "21_vanishing.gif", n, {lbl: walks[lbl][1][0] for lbl, _, _, _ in RUNS}


def init_spread(out, depth=20):
    """Forward: how the activations' spread holds up, per initialisation."""
    p = Plot(58, 54, 470, 200, (0, depth), (-4, 18),
             title="Initialisation decides whether the signal survives the depth", w=560, h=260)
    p.grid(xticks=(0, 5, 10, 15, 20), yticks=(-4, 0, 6, 12, 18), yfmt="1e{:g}")
    ends = {}
    for label, kind, init, col in RUNS:
        fwd, _ = signal_walk(kind, init, depth=depth)
        ys = [math.log10(max(v, 1e-9)) for v in fwd]
        p.line(list(range(len(fwd))), ys, col, width=2)
        p.label(depth, ys[-1], " %.2f" % fwd[-1], col, size=9.5, mono=True)
        ends[label] = fwd[-1]
    p.text(58, 216, "The forward pass has the same problem as the backward one: the spread either shrinks away or "
           "runs off.", MUTED, size=10)
    p.text(58, 230, "He init holds it near 1 for twenty layers. Naive N(0, 1) weights reach 1e16, where every number "
           "is a saturated mess.", MUTED, size=10)
    p.text(58, 246, "Keras does this for you: Dense(..., kernel_initializer=\"he_normal\") - the default is Glorot.",
           MUTED, size=10)
    p.out().save(out + "/22_init.png", optimize=True)
    return "22_init.png", ends


# -------------------------------------------------------------- the optimisers
def bowl(x, y):
    """A long narrow valley: the shape every optimiser story is told on."""
    return 0.1 * x ** 2 + 2.0 * y ** 2


def bowl_grad(x, y):
    return 0.2 * x, 4.0 * y


OPTS = ["SGD", "Momentum", "Nesterov", "AdaGrad", "RMSProp", "Adam"]
OPT_COLS = {"SGD": (120, 120, 120), "Momentum": S2, "Nesterov": (188, 80, 160),
            "AdaGrad": (150, 140, 40), "RMSProp": S3, "Adam": S1}
OPT_LR = {"SGD": 0.18, "Momentum": 0.08, "Nesterov": 0.08, "AdaGrad": 1.4, "RMSProp": 0.22, "Adam": 0.35}


def run_optimiser(name, steps=60, start=(-9.0, 2.6)):
    x, y = start
    path = [(x, y)]
    lr = OPT_LR[name]
    m = np.zeros(2); v = np.zeros(2); acc = np.zeros(2)
    for t in range(1, steps + 1):
        if name == "Nesterov":
            look = np.array([x, y]) + 0.9 * m
            g = np.array(bowl_grad(*look))
        else:
            g = np.array(bowl_grad(x, y))
        if name == "SGD":
            step = -lr * g
        elif name in ("Momentum", "Nesterov"):
            m = 0.9 * m - lr * g
            step = m
        elif name == "AdaGrad":
            acc += g * g
            step = -lr * g / (np.sqrt(acc) + 1e-8)
        elif name == "RMSProp":
            acc = 0.9 * acc + 0.1 * g * g
            step = -lr * g / (np.sqrt(acc) + 1e-8)
        else:                                    # Adam
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            mh, vh = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)
            step = -lr * mh / (np.sqrt(vh) + 1e-8)
        x, y = float(x + step[0]), float(y + step[1])
        path.append((x, y))
    return path


def optimisers(out, steps=60):
    from PIL import Image
    paths = {n: run_optimiser(n, steps) for n in OPTS}
    reached = {n: next((k for k, (px_, py_) in enumerate(paths[n]) if bowl(px_, py_) < 0.05), None)
               for n in OPTS}
    fastest = min((k for k in OPTS if reached[k] is not None), key=lambda k: reached[k])

    W_, H_ = 780, 340
    gx = np.linspace(-11, 11, 440)
    gy = np.linspace(-3.6, 3.6, 160)
    ZZ = bowl(*np.meshgrid(gx, gy))
    t = np.log1p(ZZ) / np.log1p(ZZ.max())                 # the valley, as a picture
    rgb = np.stack([(255 - 70 * t), (255 - 58 * t), (255 - 30 * t)], -1).astype(np.uint8)
    surface = Image.fromarray(rgb)

    frames = []
    for step in range(0, steps + 1, 2):
        p = Plot(58, 66, 470, 250, (-11, 11), (-3.6, 3.6),
                 title="The optimisers, on one long narrow valley", w=W_, h=H_)
        x0, y0, x1, y1 = [int(v) for v in p.box]
        p.im.paste(surface.resize((x1 - x0, y1 - y0), Image.BILINEAR), (x0, y0))
        p.grid(xticks=(-10, -5, 0, 5, 10), yticks=(-2, 0, 2))
        for n in OPTS:
            pts = paths[n][:step + 1]
            if len(pts) > 1:
                p.line([q[0] for q in pts], [q[1] for q in pts], OPT_COLS[n], width=2)
            p.dot(pts[-1][0], pts[-1][1], OPT_COLS[n], r=3)
        p.dot(0, 0, INK, r=3)
        p.text(492, 62, "steps to the floor", INK, size=10, bold=True)
        p.text(492, 76, "(loss below 0.05)", MUTED, size=9)
        for j, n in enumerate(OPTS):
            y = 100 + j * 26
            p.d.rectangle([492 * SS, (y - 5) * SS, 506 * SS, (y + 4) * SS], fill=OPT_COLS[n])
            p.text(512, y - 7, "%-9s lr %.2f" % (n, OPT_LR[n]), INK, size=9.5, mono=True)
            got = reached[n]
            shown = "%d" % got if got is not None and got <= step else ("-" if got is None else "")
            p.text(760, y - 7, shown, MUTED, size=9.5, mono=True, anchor="ra")
        p.text(58, 272, "step %d of %d. Plain SGD zig-zags across the valley and never reaches the floor in %d steps;"
               % (step, steps, steps), MUTED, size=10)
        p.text(58, 288, "momentum carries it along instead of across, and %s gets there first, in %d."
               % (fastest, reached[fastest]), MUTED, size=10)
        p.text(58, 304, "AdaGrad, RMSProp and Adam scale each direction by its own recent gradients, which is why they "
               "turn down the valley at once.", MUTED, size=10)
        p.text(58, 322, "Same surface, same start. One learning rate each, tuned per optimiser - as you would have to "
               "in practice.", MUTED, size=10)
        frames.append(p.out())
    n = save_gif(frames, out + "/23_optimisers.gif", duration=150, hold=2800)
    return "23_optimisers.gif", n, reached


# ------------------------------------------------------- learning-rate schedules
def schedule_lr(kind, t, epochs, base=6.0):
    if kind == "constant":
        return base
    if kind == "step":
        return base * 0.5 ** (t // (epochs // 4))
    if kind == "exponential":
        return base * 0.97 ** t
    if kind == "1cycle":                          # up, then down, then well below
        half = epochs * 0.45
        if t < half:
            return base * (0.25 + 0.75 * t / half)
        if t < 2 * half:
            return base * (1.0 - 0.9 * (t - half) / half)
        return base * 0.05
    raise ValueError(kind)


def train_with_schedule(kind, epochs=120, hidden=24, seed=2):
    """The same tiny network on two moons, trained under one schedule."""
    X, y = two_moons(240, seed=seed, noise=0.22)
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, math.sqrt(2 / 2), (2, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, 1)); b2 = np.zeros(1)
    losses, lrs = [], []
    for t in range(epochs):
        lr = schedule_lr(kind, t, epochs)
        h = np.maximum(X @ W1 + b1, 0)
        p = sigmoid(h @ W2 + b2).ravel()
        loss = float(-np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)))
        losses.append(loss); lrs.append(lr)
        dz = ((p - y) / len(y)).reshape(-1, 1)
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = dz @ W2.T * (h > 0)
        gW1 = X.T @ dh; gb1 = dh.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return lrs, losses


SCHEDULES = [("constant", S2), ("step", (150, 140, 40)), ("exponential", S3), ("1cycle", S1)]


def lr_schedules(out, epochs=120):
    runs = {k: train_with_schedule(k, epochs) for k, _ in SCHEDULES}
    wobble = {k: float(np.abs(np.diff(v[1][-30:])).mean()) for k, v in runs.items()}
    p = Plot(58, 62, 300, 150, (0, epochs), (0, 6.5),
             title="Learning-rate schedules, and what each one buys", w=560, h=260)
    p.grid(xticks=(0, 40, 80, 120), yticks=(0, 3, 6))
    for k, col in SCHEDULES:
        p.line(range(epochs), runs[k][0], col, width=2)
    p.text(58, 46, "the rate", MUTED, size=9.5)

    q = Plot(340, 62, 530, 150, (0, epochs), (0, 0.7), w=560, h=260)
    q.im, q.d = p.im, p.d
    q.grid(xticks=(0, 60, 120), yticks=(0, 0.35, 0.7))
    for k, col in SCHEDULES:
        q.line(range(epochs), runs[k][1], col, width=2)
    p.text(340, 46, "the training loss it produced", MUTED, size=9.5)

    for j, (k, col) in enumerate(SCHEDULES):
        y = 172 + (j // 2) * 18
        x = 58 + (j % 2) * 250
        p.d.rectangle([x * SS, (y - 5) * SS, (x + 12) * SS, (y + 4) * SS], fill=col)
        p.text(x + 18, y - 7, "%-12s loss %.3f, wobble %.4f" % (k, runs[k][1][-1], wobble[k]),
               INK, size=9.5, mono=True)
    p.text(58, 216, "Same network, same data, same starting rate of %.0f - only the curve differs."
           % schedule_lr("constant", 0, epochs), MUTED, size=10)
    p.text(58, 230, "A rate that high moves fast but cannot settle: at the end the constant run still jumps by %.4f "
           "a step, the 1cycle run by %.4f." % (wobble["constant"], wobble["1cycle"]), MUTED, size=10)
    p.text(58, 246, "That settling is what a schedule buys. 1cycle - up, down, then far below the start - is the one "
           "to try first.", MUTED, size=10)
    p.out().save(out + "/24_lr_schedules.png", optimize=True)
    return "24_lr_schedules.png", {k: runs[k][1][-1] for k, _ in SCHEDULES}, wobble


def main(out):
    os.makedirs(out, exist_ok=True)
    name, slope = activation_zoo(out)
    print("%s  largest slope: sigmoid %.2f, tanh %.2f, ReLU %.2f"
          % (name, slope["sigmoid"][0], slope["tanh"][0], slope["ReLU"][0]))

    name, n, grads = vanishing(out)
    print("%s  %d frames   gradient reaching layer 1: %s"
          % (name, n, "  ".join("%s %.1e" % (k.split(",")[0], v) for k, v in grads.items())))

    name, ends = init_spread(out)
    print("%s  spread at layer 20: %s" % (name, "  ".join("%s %.3f" % (k.split(",")[1].strip(), v)
                                                          for k, v in ends.items())))

    name, n, reached = optimisers(out)
    print("%s  %d frames   steps to the floor: %s"
          % (name, n, "  ".join("%s %s" % (k, v) for k, v in reached.items())))

    name, finals, wobble = lr_schedules(out)
    print("%s  final loss: %s" % (name, "  ".join("%s %.3f" % kv for kv in finals.items())))
    print("    wobble over the last 30 epochs: %s" % "  ".join("%s %.4f" % kv for kv in wobble.items()))

    # the demos only ship if they still show what the captions say
    assert grads["sigmoid, Glorot init"] < 1e-6, "the vanishing demo stopped vanishing"
    assert grads["ReLU, naive N(0, 1)"] > 1e6, "the exploding demo stopped exploding"
    assert 0.1 < grads["ReLU, He init"] < 10, "He init no longer holds the gradient"
    assert 0.1 < ends["ReLU, He init"] < 10, "He init no longer holds the forward spread"
    assert reached["Adam"] is not None and reached["SGD"] is None, \
        "the optimiser demo no longer separates Adam from plain SGD"
    assert finals["1cycle"] < finals["constant"] and wobble["1cycle"] < wobble["constant"] / 4, \
        "the schedule demo no longer shows 1cycle settling"
    name, n, plain_end, clipped_end = clipping(out)
    print("%s  %d frames   without clipping w ends at %+.0f, with clipvalue=5 at %+.2f"
          % (name, n, plain_end, clipped_end))

    name, reg = regularisers(out)
    print("%s  %s" % (name, "  ".join("%s: max|w| %.2f, %.0f%% near zero, val %.3f"
                                      % (k, v[0], 100 * v[1], v[2]) for k, v in reg.items())))

    name, n, best_epoch, stop, saves = callbacks(out)
    print("%s  %d frames   best epoch %d, stopped at %d, checkpoint written %d times"
          % (name, n, best_epoch, stop, saves))

    assert abs(plain_end) >= 50 > abs(clipped_end), "the clipping demo no longer diverges without clipping"
    assert reg["l1"][1] > 0.5, "l1 no longer drives most weights to zero"
    assert reg["maxnorm"][0] < 1.05, "max-norm is no longer capping the weights"
    assert min(reg["l2"][2], reg["maxnorm"][2]) < reg["none"][2], \
        "the penalties no longer beat no penalty on validation"
    assert stop > best_epoch, "the callback demo no longer overfits, so nothing stops it"

    print("\neight training pictures written to", out)




# ------------------------------------------------------------ gradient clipping
def cliff_loss(w):
    """A gentle bowl with a cliff: exactly the shape that blows a run up."""
    return 0.5 * w ** 2 + 60.0 * np.maximum(0.0, np.abs(w) - 3.0) ** 2


def cliff_grad(w):
    return w + 120.0 * np.sign(w) * max(0.0, abs(w) - 3.0)


def clip_walk(clip, start=4.2, lr=0.06, steps=26):
    w, path = start, [start]
    for _ in range(steps):
        g = cliff_grad(w)
        if clip is not None:
            g = max(-clip, min(clip, g))         # this is keras clipvalue
        w = w - lr * g
        if not np.isfinite(w) or abs(w) > 50:
            path.append(float(np.sign(w) * 50)); break
        path.append(float(w))
    return path


def clipping(out):
    plain = clip_walk(None)
    clipped = clip_walk(5.0)
    ws = np.linspace(-9, 9, 400)
    frames = []
    for step in range(max(len(plain), len(clipped))):
        p = Plot(58, 66, 500, 196, (-9, 9), (0, 260),
                 title="Gradient clipping: a cap on the step, not on the loss", w=560, h=290)
        p.grid(xticks=(-8, -4, 0, 4, 8), yticks=(0, 100, 200))
        p.line(ws, cliff_loss(ws), GRID, width=3)
        for path, col, lab in ((plain, S2, "no clipping"), (clipped, S1, "clipvalue=5")):
            pts = path[:step + 1]
            p.line(pts, [min(cliff_loss(np.array([v]))[0], 259) for v in pts], col, width=2)
            for v in pts[-1:]:
                p.dot(v, min(cliff_loss(np.array([v]))[0], 259), col, r=4)
        p.text(58, 210, "step %d.  no clipping: w = %+.1f    clipvalue=5: w = %+.2f"
               % (step, plain[min(step, len(plain) - 1)], clipped[min(step, len(clipped) - 1)]),
               INK, size=10, mono=True)
        p.text(58, 232, "Past |w| = 3 the slope goes over 100. One ordinary step then throws the weight further out "
               "than it started,", MUTED, size=10)
        p.text(58, 246, "and the run never comes back. Clipping caps the step at 5 and it walks down calmly.",
               MUTED, size=10)
        p.text(58, 264, "Keras: SGD(clipvalue=5) caps each weight's step; clipnorm=1.0 caps the whole gradient's "
               "length instead.", MUTED, size=10)
        frames.append(p.out())
    n = save_gif(frames, out + "/25_clipping.gif", duration=260, hold=2600)
    return "25_clipping.gif", n, plain[-1], clipped[-1]


# ------------------------------------------------------------- the regularisers
def train_reg(kind, epochs=1200, hidden=80, lam=0.02, seed=4, n=30):
    """The same net under no penalty, l2, l1 or max-norm. Returns its weights."""
    X, y = two_moons(n, seed=seed, noise=0.30)
    Xv, yv = two_moons(400, seed=seed + 50, noise=0.30)
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.8, (2, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.8, (hidden, 1)); b2 = np.zeros(1)
    lr = 0.5
    for _ in range(epochs):
        h = np.maximum(X @ W1 + b1, 0)
        p = sigmoid(h @ W2 + b2).ravel()
        dz = ((p - y) / len(y)).reshape(-1, 1)
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = dz @ W2.T * (h > 0)
        gW1 = X.T @ dh; gb1 = dh.sum(0)
        if kind == "l2":
            gW1 += lam * W1; gW2 += lam * W2
        elif kind == "l1":
            gW1 += lam * np.sign(W1); gW2 += lam * np.sign(W2)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
        if kind == "maxnorm":                     # rescale any column that grew too long
            for W in (W1, W2):
                norms = np.linalg.norm(W, axis=0, keepdims=True)
                W *= np.minimum(1.0, 1.0 / np.maximum(norms, 1e-9))
    hv = np.maximum(Xv @ W1 + b1, 0)
    pv = sigmoid(hv @ W2 + b2).ravel()
    val = float(-np.mean(yv * np.log(pv + 1e-9) + (1 - yv) * np.log(1 - pv + 1e-9)))
    return np.concatenate([W1.ravel(), W2.ravel()]), val


REGS = [("none", S2), ("l2", S3), ("l1", S1), ("maxnorm", (150, 140, 40))]


def regularisers(out):
    runs = {k: train_reg(k) for k, _ in REGS}
    stats = {k: (float(np.abs(w).max()), float((np.abs(w) < 1e-2).mean()), v) for k, (w, v) in runs.items()}
    p = Plot(0, 0, 1, 1, (0, 1), (0, 1), w=560, h=316)
    p.d.text((24 * SS, 18 * SS), "What each penalty does to the weights themselves",
             font=font(13, bold=True, serif=True), fill=INK)
    for k, (name, col) in enumerate(REGS):
        w = runs[name][0]
        x0 = 30 + k * 132
        sub = Plot(x0, 60, x0 + 108, 166, (-2.2, 2.2), (0, 0.55), w=560, h=316)
        sub.im, sub.d = p.im, p.d
        sub.grid(xticks=(-2, 0, 2), yticks=())
        hist, edges = np.histogram(w, bins=31, range=(-2.2, 2.2), density=True)
        for j, hgt in enumerate(hist):
            xa, xb = edges[j], edges[j + 1]
            xa_, ya_ = sub.px(xa, 0); xb_, yb_ = sub.px(xb, min(hgt, 0.55))
            sub.d.rectangle([xa_, yb_, xb_, ya_], fill=col)
        p.text(x0, 44, name, INK, size=11, bold=True)
        mx, sparse, val = stats[name]
        p.text(x0, 192, "largest |w| %.2f" % mx, MUTED, size=9, mono=True)
        p.text(x0, 206, "near zero  %.0f%%" % (100 * sparse), MUTED, size=9, mono=True)
        p.text(x0, 220, "val loss   %.3f" % val, MUTED, size=9, mono=True)
    p.text(24, 248, "Every histogram is the same network on the same data, trained the same way - only the penalty "
           "differs.", MUTED, size=10)
    p.text(24, 262, "l2 pulls every weight towards zero and leaves none of them large. l1 pushes %.0f%% of them to "
           "zero exactly:" % (100 * stats["l1"][1]), MUTED, size=10)
    p.text(24, 276, "that is why it is the one that prunes. Max-norm caps the length of each unit's weight vector "
           "(here at 1.0) and", MUTED, size=10)
    p.text(24, 290, "touches nothing else - the largest weight falls from %.2f to %.2f."
           % (stats["none"][0], stats["maxnorm"][0]), MUTED, size=10)
    p.out().save(out + "/26_regularisers.png", optimize=True)
    return "26_regularisers.png", stats


# ------------------------------------------------------------------- callbacks
def callback_run(epochs=120, hidden=80, seed=7, patience=8):
    """A real overfitting run, with the two callbacks' bookkeeping recorded."""
    X, y = two_moons(60, seed=seed, noise=0.34)
    Xv, yv = two_moons(400, seed=seed + 9, noise=0.34)
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.9, (2, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.9, (hidden, 1)); b2 = np.zeros(1)
    lr, tr, va, saved = 0.6, [], [], []
    best, best_epoch, stop = np.inf, 0, None
    for t in range(epochs):
        h = np.maximum(X @ W1 + b1, 0)
        p_ = sigmoid(h @ W2 + b2).ravel()
        tr.append(float(-np.mean(y * np.log(p_ + 1e-9) + (1 - y) * np.log(1 - p_ + 1e-9))))
        hv = np.maximum(Xv @ W1 + b1, 0)
        pv = sigmoid(hv @ W2 + b2).ravel()
        v = float(-np.mean(yv * np.log(pv + 1e-9) + (1 - yv) * np.log(1 - pv + 1e-9)))
        va.append(v)
        if v < best - 1e-4:                        # ModelCheckpoint(save_best_only=True)
            best, best_epoch = v, t
            saved.append(t)
        elif stop is None and t - best_epoch >= patience:   # EarlyStopping(patience)
            stop = t
        dz = ((p_ - y) / len(y)).reshape(-1, 1)
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = dz @ W2.T * (h > 0)
        W1 -= lr * (X.T @ dh); b1 -= lr * dh.sum(0); W2 -= lr * gW2; b2 -= lr * gb2
    return tr, va, saved, best_epoch, stop if stop is not None else epochs - 1


def callbacks(out):
    tr, va, saved, best_epoch, stop = callback_run()
    frames = []
    for t in range(1, stop + 6):
        now = min(t, stop)
        p = Plot(58, 66, 420, 196, (0, len(tr)), (0, 1.0),
                 title="What the callbacks are watching", w=560, h=290)
        p.grid(xticks=(0, 20, 40, 60), yticks=(0, 0.5, 1.0))
        p.line(range(now + 1), tr[:now + 1], S1, width=2)
        p.line(range(now + 1), va[:now + 1], S2, width=2)
        for e in [e for e in saved if e <= now][-6:]:          # the last few saves only
            if va[e] <= 1.0:
                p.dot(e, va[e], S3, r=2, ring=False)
        if now >= best_epoch and va[best_epoch] <= 1.0:
            p.dot(best_epoch, va[best_epoch], S3, r=5)
            p.label(best_epoch, va[best_epoch], " best", S3, size=9, dy=-12)
        if t > stop:
            px_, py_ = p.px(stop, 0); _, py2 = p.px(stop, 1.0)
            p.d.line([(px_, py2), (px_, py_)], fill=INK, width=SS)
            p.label(stop, 0.92, " stopped", INK, size=9)
        p.text(430, 70, "epoch %d" % now, INK, size=10, bold=True)
        p.text(430, 90, "train %.3f" % tr[now], S1, size=9.5, mono=True)
        p.text(430, 104, "val   %.3f" % va[now], S2, size=9.5, mono=True)
        p.text(430, 126, "ModelCheckpoint", INK, size=9.5)
        p.text(430, 140, "saved %d times" % len([e for e in saved if e <= now]), MUTED, size=9.5, mono=True)
        p.text(430, 154, "best epoch %d" % best_epoch, MUTED, size=9.5, mono=True)
        p.text(430, 176, "EarlyStopping", INK, size=9.5)
        p.text(430, 190, "patience 8", MUTED, size=9.5, mono=True)
        p.text(58, 214, "Validation bottoms out at epoch %d and then climbs: everything after that is memorising."
               % best_epoch, MUTED, size=10)
        p.text(58, 228, "ModelCheckpoint(save_best_only=True) wrote the file %d times, the last at that epoch."
               % len(saved), MUTED, size=10)
        p.text(58, 242, "EarlyStopping(patience=8) stopped the run at epoch %d, %d epochs after the best one."
               % (stop, stop - best_epoch), MUTED, size=10)
        p.text(58, 264, "restore_best_weights=True then rewinds to epoch %d. Without it you ship the weights from "
               "epoch %d." % (best_epoch, stop), INK, size=10)
        frames.append(p.out())
    n = save_gif(frames, out + "/27_callbacks.gif", duration=130, hold=3000)
    return "27_callbacks.gif", n, best_epoch, stop, len(saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "images"))
    main(vars(ap.parse_args())["out"])
