# USAGE
# python3 01_what_it_knows.py
# python3 01_what_it_knows.py -t "the [MASK] was delicious ."
#
# Before fine-tuning anything, look at what the pretrained model already has: the word it
# expects in a gap, the attention it pays, and whether its vectors know a word's sense.

import argparse
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", default="prajjwal1/bert-tiny")
ap.add_argument("-t", "--text", default=None, help="a sentence containing [MASK]")
args = vars(ap.parse_args())

tok = AutoTokenizer.from_pretrained(args["model"])
mlm = AutoModelForMaskedLM.from_pretrained(args["model"])
enc_model = AutoModel.from_pretrained(args["model"], attn_implementation="eager")
print("%s: %s parameters, %s vocabulary pieces, %d layers of %d heads"
      % (args["model"], "{:,}".format(sum(p.numel() for p in mlm.parameters())),
         "{:,}".format(tok.vocab_size), enc_model.config.num_hidden_layers,
         enc_model.config.num_attention_heads))


# ------------------- 1. What word does it expect here? -------------------
def fill(sentence, k=5):
    b = tok(sentence, return_tensors="pt")
    with torch.no_grad():
        logits = mlm(**b).logits
    pos = int((b["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0])
    probs = torch.softmax(logits[0, pos], -1)
    top = probs.topk(k)
    return list(zip(tok.convert_ids_to_tokens(top.indices.tolist()), top.values.tolist()))


SENTENCES = [args["text"]] if args["text"] else [
    "i drank a cup of [MASK] .",
    "she opened the [MASK] and went outside .",
    "paris is the capital of [MASK] .",
    "the [MASK] said the patient would recover .",
    "he deposited the money at the [MASK] .",
]
print("\nfill in the blank")
for s in SENTENCES:
    guesses = fill(s)
    print("  %-46s %s" % (s, "  ".join("%s %.2f" % g for g in guesses)))
print("Nobody labelled any of that. It is the pretraining objective, run forwards.")

# ------------------- 2. Does it know which sense of a word? -------------------
WORD = "bank"
SAME = ("he sat on the bank of the river .", "the river flooded its bank .")
DIFF = ("he sat on the bank of the river .", "she deposited money at the bank .")


def layers_for(sentence, target):
    """Every layer's vector for one word in one sentence, input embedding first."""
    b = tok(sentence, return_tensors="pt")
    idx = tok.convert_ids_to_tokens(b["input_ids"][0]).index(target)
    with torch.no_grad():
        out = enc_model(**b, output_hidden_states=True)
    return [h[0, idx] for h in out.hidden_states]


same_a, same_b = (layers_for(s_, WORD) for s_ in SAME)
diff_a, diff_b = (layers_for(s_, WORD) for s_ in DIFF)

static = enc_model.embeddings.word_embeddings(
    torch.tensor([tok.convert_tokens_to_ids(WORD)]))[0]
print("\nthe embedding row for %r is one vector, so its cosine with itself is %.3f"
      % (WORD, float(F.cosine_similarity(static, static, dim=0))))
assert abs(float(F.cosine_similarity(static, static, dim=0)) - 1.0) < 1e-5

print("\ncosine between the two occurrences of %r, layer by layer" % WORD)
print("%-22s %10s %10s %10s" % ("", "same sense", "different", "gap"))
gaps = []
for li in range(len(same_a)):
    cs = float(F.cosine_similarity(same_a[li], same_b[li], dim=0))
    cd = float(F.cosine_similarity(diff_a[li], diff_b[li], dim=0))
    gaps.append(cs - cd)
    label = "embedding + position" if li == 0 else "after layer %d" % li
    print("%-22s %10.3f %10.3f %10.3f" % (label, cs, cd, cs - cd))

print("\nRow 1 is not 1.000 because the input already carries the position embedding, and the")
print("word sits at a different index in the two sentences. The content is identical there.")
print("\nAfter that, every layer mixes in context, and the two senses end up %.3f apart in"
      % gaps[-1])
print("cosine - which is the mechanism working and also an honest measure of how little of it")
print("a 4 MB model has. A full-size BERT separates these much further; chapter 3's word")
print("vectors cannot separate them at all, because one string gets one vector.")
assert len(gaps) == enc_model.config.num_hidden_layers + 1, "one row per layer, plus the input"

# ------------------- 3. Where does its attention go? -------------------
SENT = "the tired man sat on the bank of the river"
b = tok(SENT, return_tensors="pt")
with torch.no_grad():
    outs = enc_model(**b, output_attentions=True)
toks = tok.convert_ids_to_tokens(b["input_ids"][0])
print("\nattention paid to [CLS] and [SEP], per head")
print("%-10s %s" % ("", "  ".join("head %d" % (h + 1) for h in range(outs.attentions[0].shape[1]))))
for li, att in enumerate(outs.attentions):
    row = []
    for h in range(att.shape[1]):
        a = att[0, h]
        row.append("%5.0f%%" % (100 * float(a[:, 0].mean() + a[:, -1].mean())))
    print("layer %-4d %s" % (li + 1, "   ".join(row)))
print("Much of a head's weight goes to [CLS] and [SEP]. A head with nothing to say parks")
print("its attention there - so a pretty attention map is not an explanation.")

print("\nNone of this needed a label, a GPU or a training loop. Before you fine-tune, run")
print("this on your own sentences: if the model cannot fill your domain's blanks at all,")
print("it was pretrained on the wrong text and fine-tuning will be an uphill fight.")
