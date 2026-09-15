# Shared data plumbing for Chapter 6.
#
# One idea runs through this whole file: the segmentation masks are the only
# labels we actually have. Boxes, counts and the person/no-person flag are all
# DERIVED from them. Nothing here is annotated twice.
#
# 00_dataset_prep.ipynb runs these functions and checks their output; the three
# task notebooks and the serving notebook just import what they need.

import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

# ------------------- Where everything lives -------------------
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"                       # VOCdevkit is unpacked in here
VOC = DATA / "VOCdevkit" / "VOC2012"
YOLO = HERE / "yolo"                       # the three YOLO-format exports
RUNS = HERE / "runs"                       # trained weights land here

VOC_URL = ("http://host.robots.ox.ac.uk/pascal/VOC/voc2012/"
           "VOCtrainval_11-May-2012.tar")  # redirects to the Oxford mirror

# VOC palette conventions. Both mask files are 8-bit palette PNGs.
PERSON_CLASS = 15        # aeroplane=1 ... person=15 ... tvmonitor=20
VOID = 255               # the pale border drawn around every object: NOT a class


# ------------------- Getting the data -------------------
def download_voc(root: Path = DATA) -> Path:
    """~2 GB. Skips the download if VOCdevkit is already unpacked."""
    root.mkdir(parents=True, exist_ok=True)
    if VOC.exists():
        print("VOC2012 already present at", VOC)
        return VOC
    tar = root / "VOCtrainval_11-May-2012.tar"
    if not tar.exists():
        print("downloading VOC2012 (~2 GB), this takes a while...")
        urllib.request.urlretrieve(VOC_URL, tar)
    print("extracting...")
    with tarfile.open(tar) as t:
        t.extractall(root)
    print("ready at", VOC)
    return VOC


def split_ids(split: str) -> list:
    """The segmentation subset: 1,464 train / 1,449 val."""
    txt = VOC / "ImageSets" / "Segmentation" / f"{split}.txt"
    return txt.read_text().split()


def image_path(image_id: str) -> Path:
    return VOC / "JPEGImages" / f"{image_id}.jpg"


# ------------------- Masks -> everything else -------------------
def person_instance_masks(image_id: str) -> np.ndarray:
    """Boolean array [N, H, W], one plane per person in the image.

    SegmentationObject numbers the instances (1, 2, 3...) and SegmentationClass
    says what each pixel is. An instance is a person when its pixels are class
    15. Void pixels (255) are excluded from that vote - they are the soft border
    VOC paints around every object and belong to no class at all.
    """
    obj = np.array(Image.open(VOC / "SegmentationObject" / f"{image_id}.png"))
    cls = np.array(Image.open(VOC / "SegmentationClass" / f"{image_id}.png"))

    masks = []
    for inst_id in np.unique(obj):
        if inst_id in (0, VOID):                  # background / border
            continue
        inst = obj == inst_id
        classes = cls[inst & (cls != VOID)]       # what class is this instance?
        if classes.size and np.bincount(classes).argmax() == PERSON_CLASS:
            masks.append(inst)
    if not masks:
        h, w = obj.shape
        return np.zeros((0, h, w), dtype=bool)
    return np.stack(masks)


def person_boxes(masks: np.ndarray):
    """[N, H, W] booleans -> [N, 4] xyxy boxes, via torchvision's own utility.

    This one line is what the whole chapter is built around: a box is just the
    extent of a mask, so anything with masks already has boxes for free.
    """
    import torch
    from torchvision.ops import masks_to_boxes
    if len(masks) == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    return masks_to_boxes(torch.from_numpy(masks).to(torch.uint8))


def binary_person_mask(masks: np.ndarray, shape=None) -> np.ndarray:
    """All the people flattened into one plane - the semantic segmentation target."""
    if len(masks) == 0:
        return np.zeros(shape, dtype=np.uint8)
    return masks.any(0).astype(np.uint8)


def build_index(split: str) -> list:
    """One record per image: the three tasks' labels, all from the same masks."""
    records = []
    for image_id in split_ids(split):
        masks = person_instance_masks(image_id)
        boxes = person_boxes(masks).tolist()
        records.append({
            "image_id": image_id,
            "n_people": len(masks),          # -> detection / counting
            "has_person": len(masks) > 0,    # -> classification
            "boxes": boxes,                  # -> detection
        })
    return records


INDEX = HERE / "index.json"


def save_index(records_by_split: dict, path: Path = INDEX):
    """Deriving the labels takes a minute or two; the task notebooks read this."""
    import json
    path.write_text(json.dumps(records_by_split))
    return path


def load_index(path: Path = INDEX) -> dict:
    import json
    if not path.exists():
        raise SystemExit("index.json is missing - run 00_dataset_prep.ipynb first")
    return json.loads(path.read_text())


# ------------------- VOC's own answer key, for checking ours -------------------
def voc_person_flags(split: str) -> dict:
    """VOC ships per-class image lists: '<id> 1' present, '-1' absent, '0' hard.

    Nothing trains on this. It exists so build_index() can be checked against a
    label we did not derive ourselves - if the class index or the void handling
    were wrong, the agreement rate would fall off a cliff.
    """
    txt = VOC / "ImageSets" / "Main" / f"person_{split}.txt"
    flags = {}
    for line in txt.read_text().splitlines():
        image_id, flag = line.split()
        flags[image_id] = int(flag)
    return flags


# ------------------- Exports: one mask, three label formats -------------------
def export_yolo_cls(records_by_split: dict, out: Path = YOLO / "cls"):
    """YOLO classification wants folders: <split>/<class name>/<image>.jpg"""
    import shutil
    for split, records in records_by_split.items():
        for name in ("person", "no_person"):
            (out / split / name).mkdir(parents=True, exist_ok=True)
        for r in records:
            name = "person" if r["has_person"] else "no_person"
            dst = out / split / name / f"{r['image_id']}.jpg"
            if not dst.exists():
                shutil.copy(image_path(r["image_id"]), dst)
    return out


def export_yolo_det(records_by_split: dict, out: Path = YOLO / "det"):
    """YOLO detection wants '<cls> <cx> <cy> <w> <h>', normalised 0-1."""
    import shutil
    for split, records in records_by_split.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in records:
            src = image_path(r["image_id"])
            dst = out / "images" / split / src.name
            if not dst.exists():
                shutil.copy(src, dst)
            W, H = Image.open(src).size
            lines = []
            for x1, y1, x2, y2 in r["boxes"]:
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            # an image with no people gets an empty file - that is how YOLO
            # is told "this is a genuine negative", not "this is unlabelled"
            (out / "labels" / split / f"{r['image_id']}.txt").write_text(
                "\n".join(lines))
    return out


def mask_to_polygons(mask: np.ndarray, epsilon_frac: float = 0.004) -> list:
    """Boolean mask -> list of [x1, y1, x2, y2, ...] contours in pixel units.

    Ultralytics ships convert_segment_masks_to_yolo_seg() which does something
    similar, but it keys the class off the mask's pixel VALUE. Doing the contour
    ourselves keeps the class explicit and the behaviour obvious.
    """
    import cv2
    m = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < 20:            # specks, not people
            continue
        approx = cv2.approxPolyDP(c, epsilon_frac * cv2.arcLength(c, True), True)
        if len(approx) >= 3:                   # YOLO needs at least 3 points
            polys.append(approx.reshape(-1).tolist())
    return polys


def export_yolo_seg(records_by_split: dict, out: Path = YOLO / "seg"):
    """YOLO segmentation wants '<cls> <x1> <y1> <x2> <y2> ...', normalised 0-1."""
    import shutil
    for split, records in records_by_split.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in records:
            src = image_path(r["image_id"])
            dst = out / "images" / split / src.name
            if not dst.exists():
                shutil.copy(src, dst)
            W, H = Image.open(src).size
            lines = []
            for inst in person_instance_masks(r["image_id"]):
                for poly in mask_to_polygons(inst):
                    xy = [f"{v / (W if i % 2 == 0 else H):.6f}"
                          for i, v in enumerate(poly)]
                    lines.append("0 " + " ".join(xy))
            (out / "labels" / split / f"{r['image_id']}.txt").write_text(
                "\n".join(lines))
    return out


def write_yaml(path: Path, root: Path, task: str):
    """The dataset descriptor both YOLO detection and segmentation need."""
    path.write_text(
        f"# {task}: one class, derived from VOC2012 person masks\n"
        f"path: {root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n")
    return path


# ------------------- torch datasets -------------------
class PersonSegDataset:
    """image -> binary person mask, for semantic segmentation."""

    def __init__(self, records, size=320, train=True):
        self.records, self.size, self.train = records, size, train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch
        r = self.records[i]
        img = Image.open(image_path(r["image_id"])).convert("RGB").resize(
            (self.size, self.size), Image.BILINEAR)
        masks = person_instance_masks(r["image_id"])
        h, w = (masks.shape[1], masks.shape[2]) if len(masks) else img.size[::-1]
        mask = Image.fromarray(binary_person_mask(masks, (h, w)) * 255).resize(
            (self.size, self.size), Image.NEAREST)     # NEAREST: never blend labels
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        y = torch.from_numpy((np.array(mask) > 127).astype(np.int64))
        return (x - mean) / std, y


class PersonDetDataset:
    """image -> {boxes, labels, masks}, the shape torchvision detectors expect."""

    def __init__(self, records):
        self.records = [r for r in records if r["n_people"] > 0]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch
        r = self.records[i]
        img = Image.open(image_path(r["image_id"])).convert("RGB")
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        boxes = torch.tensor(r["boxes"], dtype=torch.float32)
        target = {
            "boxes": boxes,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),   # 1 = person
            "image_id": torch.tensor([i]),
        }
        return x, target


def collate(batch):
    """Detection images are different sizes, so they travel as a list."""
    return tuple(zip(*batch))


# ------------------- Device -------------------
def pick_device(verbose=True):
    """torch.cuda.is_available() is not enough on a very new card.

    It returns True for a GPU whose compute capability the installed wheel was
    never built for, and you only find out later with 'no kernel image is
    available for execution'. So actually launch a kernel and see.
    """
    import torch
    if not torch.cuda.is_available():
        if verbose:
            print("no CUDA visible - using CPU")
        return torch.device("cpu")
    try:
        a = torch.randn(64, 64, device="cuda")
        (a @ a).sum().item()                 # forces a real kernel launch
        if verbose:
            print("using GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    except Exception as e:
        if verbose:
            print("CUDA is present but unusable, falling back to CPU")
            print("  ", str(e).splitlines()[0][:120])
            print("   (RTX 50-series needs a PyTorch wheel built for sm_120)")
        return torch.device("cpu")
