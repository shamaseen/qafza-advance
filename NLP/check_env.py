# USAGE
# python3 check_env.py
#
# What this machine can already run, and what it still needs. Run it before a session:
# it answers "will chapter 5 work on my laptop" without opening a notebook.

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------- Libraries -------------------
NEEDED = [("numpy", "1-6"), ("sklearn", "1-6"), ("nltk", "1-4"), ("PIL", "slides"),
          ("matplotlib", "notebooks"), ("bs4", "2"), ("torch", "5-6"),
          ("transformers", "3, 4, 6"), ("tokenizers", "6")]
OPTIONAL = [("fastapi", "chapter 6, notebook 2"), ("uvicorn", "chapter 6, notebook 2"),
            ("nest_asyncio", "chapter 6, notebook 2"), ("requests", "chapter 6, notebook 2"),
            ("pytesseract", "chapter 2, the OCR appendix")]
print("libraries")
missing = []
for name, chapters in NEEDED:
    try:
        mod = importlib.import_module(name)
        print("  ok       %-14s %-8s chapters %s" % (name, getattr(mod, "__version__", ""), chapters))
    except Exception as exc:
        missing.append(name)
        print("  MISSING  %-14s %-8s chapters %s   (%s)" % (name, "", chapters, type(exc).__name__))

print("\noptional, for two notebooks")
for name, why in OPTIONAL:
    try:
        importlib.import_module(name)
        print("  ok       %-14s %s" % (name, why))
    except Exception:
        print("  MISSING  %-14s %-28s pip install %s" % (name, why, name))

# ------------------- Corpora -------------------
print("\ncorpora")
try:
    import nltk
    for res, pkg in (("tokenizers/punkt", "punkt"), ("corpora/stopwords", "stopwords"),
                     ("corpora/movie_reviews", "movie_reviews"), ("corpora/treebank", "treebank"),
                     ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
                     ("chunkers/maxent_ne_chunker_tab", "maxent_ne_chunker_tab")):
        try:
            nltk.data.find(res)
            print("  ok       %s" % pkg)
        except LookupError:
            print("  MISSING  %-34s python3 -m nltk.downloader %s" % (pkg, pkg))
    try:
        from nltk.corpus import wordnet as wn
        print("  ok       wordnet (%d senses of 'bank')" % len(wn.synsets("bank")))
    except Exception:
        print("  MISSING  wordnet                            python3 -m nltk.downloader wordnet omw-1.4")
except ImportError:
    print("  nltk is not installed, so no corpus check")

ajgt = os.path.join(HERE, "data", "ajgt_1800.csv")
print("  %s   data/ajgt_1800.csv (the Arabic note in every chapter)"
      % ("ok      " if os.path.exists(ajgt) else "MISSING "))

# ------------------- Models already cached -------------------
print("\nmodels in the local HuggingFace cache")
hub = os.path.expanduser("~/.cache/huggingface/hub")
if os.path.isdir(hub):
    for entry in sorted(os.listdir(hub)):
        if entry.startswith("models--"):
            size = sum(os.path.getsize(os.path.join(root, f))
                       for root, _, files in os.walk(os.path.join(hub, entry)) for f in files)
            print("  %-52s %6.0f MB" % (entry.replace("models--", "").replace("--", "/"), size / 1e6))
else:
    print("  no cache yet: chapter 6 will download bert-tiny (18 MB) on first run")

# ------------------- Drawing -------------------
print("\nslides")
try:
    from PIL import features, ImageFont
    print("  %s raqm (Arabic shaping)" % ("ok      " if features.check("raqm") else "MISSING "))
    for path in ("/usr/share/fonts/opentype/stix-word/STIX-Regular.otf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                 "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"):
        try:
            ImageFont.truetype(path, 12)
            print("  ok       %s" % os.path.basename(path))
        except OSError:
            print("  MISSING  %s" % path)
except ImportError:
    print("  Pillow is not installed, so the decks cannot be built")

# ------------------- The verdict -------------------
print("\nwhat this machine can run")
classical = not ({"numpy", "sklearn", "nltk"} & set(missing))
deep = not ({"torch", "transformers"} & set(missing))
print("  chapters 1-4 (nltk + scikit-learn)      %s" % ("yes" if classical else "no, install the missing libraries above"))
print("  chapters 5-6 (torch + transformers)     %s" % ("yes" if deep else "no, install the missing libraries above"))
if deep:
    try:
        import torch
        import numpy as np
        try:
            torch.zeros(2).numpy()
            note = "torch can hand tensors to numpy"
        except RuntimeError:
            note = "torch cannot call .numpy() here -- use .tolist(), or run chapters 5-6 in the tf env"
        print("  %s" % note)
        if torch.cuda.is_available():
            print("  a GPU is available (%s), but nothing in this course needs one"
                  % torch.cuda.get_device_name(0))
        else:
            print("  CPU only, which is what the chapters are written for")
    except Exception:
        pass
print("\npython %s" % sys.version.split()[0])
print(sys.executable)
