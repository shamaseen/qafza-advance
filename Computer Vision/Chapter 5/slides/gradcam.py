"""Where a trained classifier looks: Grad-CAM on a real ResNet18, checked by occlusion.

    CUDA_VISIBLE_DEVICES="" ~/anaconda3/envs/tf/bin/python gradcam.py

Needs torch, torchvision and the cached ImageNet weights. Writes gradcam.npz for the
ordinary build to draw.

A heatmap is easy to make and easy to over-read, so this one is tested: if Grad-CAM is
pointing at the evidence, covering the hot region should cost the model far more
confidence than covering a random region of the same size. Both are measured here.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models._meta import _IMAGENET_CATEGORIES as NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(os.path.dirname(HERE))
PHOTO = os.path.join(CV, "Chapter 4", "session 1", "images", "nature.jpg")
CKPT = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

torch.manual_seed(0)
model = torchvision.models.resnet18()
model.load_state_dict(torch.load(CKPT))
model.eval()
assert sum(p.numel() for p in model.parameters()) == 11_689_512

bgr = cv2.resize(cv2.imread(PHOTO), (224, 224), interpolation=cv2.INTER_AREA)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def tensor(img):
    return torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0)


# Grad-CAM: keep layer4's activations and the gradient of one class score with respect to them
store = {}
model.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
model.layer4.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))


def gradcam(cls):
    model.zero_grad()
    logits = model(tensor(rgb))
    logits[0, cls].backward()
    act, grad = store["act"][0], store["grad"][0]           # (512, 7, 7) each
    weights = grad.mean(dim=(1, 2))                          # one number per channel
    cam = F.relu((weights[:, None, None] * act).sum(0))
    cam = cam / (cam.max() + 1e-9)
    return cv2.resize(cam.detach().numpy(), (224, 224), interpolation=cv2.INTER_LINEAR)


with torch.no_grad():
    probs = F.softmax(model(tensor(rgb)), -1)[0].numpy()
top = np.argsort(-probs)[:5]

# pick the two classes to explain: the top one, and the most probable one it is not
first = int(top[0])
second = int(top[1])
cams = {first: gradcam(first), second: gradcam(second)}


def prob_after(mask, cls):
    """Replace the masked pixels with a heavy blur of the picture and score it again."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), 12)
    img = np.where(mask[..., None], blurred, rgb)
    with torch.no_grad():
        return float(F.softmax(model(tensor(img)), -1)[0, cls])


checks = {}
rng = np.random.default_rng(0)
for cls, cam in cams.items():
    base = float(probs[cls])
    hot = cam >= np.quantile(cam, 0.80)                      # the hottest 20% of the picture
    area = int(hot.sum())
    hot_p = prob_after(hot, cls)
    rand = []
    for _ in range(24):                                      # random squares of the same area
        side = int(round(np.sqrt(area)))
        y, x = rng.integers(0, 224 - side), rng.integers(0, 224 - side)
        m = np.zeros((224, 224), bool)
        m[y:y + side, x:x + side] = True
        rand.append(prob_after(m, cls))
    checks[cls] = (base, hot_p, float(np.mean(rand)), float(np.std(rand)))

np.savez_compressed(os.path.join(HERE, "gradcam.npz"), photo=bgr,
                    top=top, top_p=probs[top], names=np.array([NAMES[i] for i in top]),
                    classes=np.array([first, second]),
                    cam_first=cams[first], cam_second=cams[second],
                    checks=np.array([checks[first], checks[second]]))
for cls in (first, second):
    b, h, r, sd = checks[cls]
    print("%-22s p %.3f | hot 20%% blurred -> %.3f | random 20%% -> %.3f (sd %.3f)"
          % (NAMES[cls], b, h, r, sd))
print("top 5:", ", ".join("%s %.2f" % (NAMES[i], probs[i]) for i in top))
