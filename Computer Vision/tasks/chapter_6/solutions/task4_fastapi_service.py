# USAGE
# python3 solutions/task4_fastapi_service.py            # test the API without starting a server
# python3 solutions/task4_fastapi_service.py --serve    # then open http://127.0.0.1:8000/docs
#
# Chapter 6, task 4 - Put a vision model behind an API (worked answer)
# Practises: deck *One Dataset, Three Tasks, One API* (Computer Vision/Chapter 6/slides/chapter_6.html), slides
# "An endpoint is an address: send a photo, get JSON back", "One request: the photo goes in, 3 boxes come back as JSON",
# "Four endpoints, one per question"; notebook Chapter 6/04_serving_fastapi.ipynb.
# The "model" is the coin counter of chapters 1 and 4 (OpenCV, no weights to download), so the API is the
# lesson: the chapter's notebook puts YOLO behind the same four endpoints.
# A server is a script, not a notebook: uvicorn runs this file (04_serving_fastapi.ipynb says the same).
# Needs: pip install fastapi uvicorn python-multipart httpx opencv-python numpy

import argparse
import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

MIN_AREA = 500                                     # outlines smaller than this are specks, not objects

app = FastAPI(title="Qafza coin counter")


@app.get("/health")
def health():
    """Is the service up? Clients call this before sending pictures."""
    return {"status": "ok", "opencv": cv2.__version__}


def find_objects(image):
    """The chapter 4 pipeline: gray, blur, Canny edges, thicken, outer contours bigger than MIN_AREA."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (11, 11), 0)
    edges = cv2.dilate(cv2.Canny(gray, 30, 150), None, iterations=2)
    outlines, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in outlines if cv2.contourArea(c) > MIN_AREA]


def decode(data):
    """Uploaded bytes -> a BGR picture, or an HTTP 400 error the client can read."""
    # >>> TODO 1: decode `data` into a picture `image` and return it; raise HTTPException 400 when it is not a picture
    # hint: np.frombuffer(data, np.uint8) makes the bytes an array; cv2.imdecode(..., cv2.IMREAD_COLOR) decodes it
    # hint: imdecode returns None for anything that is not a picture: raise HTTPException(status_code=400, detail=...)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # None if it is not a picture
    if image is None:
        raise HTTPException(status_code=400, detail="that file is not a picture OpenCV can read")  # client's fault
    return image
    # <<<


@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    """Is there at least one object? (chapter 6's classification task)"""
    return {"has_objects": len(find_objects(decode(await file.read()))) > 0}


@app.post("/count")
async def count(file: UploadFile = File(...)):
    """How many objects? (the count the chapter derives from boxes)"""
    # >>> TODO 2: return the dict {"count": N}, N = how many outlines find_objects finds in the uploaded picture
    # hint: data = await file.read(); then decode(data), then find_objects(...)
    return {"count": len(find_objects(decode(await file.read())))}   # JSON: one number
    # <<<


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """Where are they? One (x1, y1, x2, y2) box per object, the format of chapter 6's notebooks."""
    # >>> TODO 3: build the list `boxes` (one dict {"x1", "y1", "x2", "y2"} per outline) and return {"count": N, "boxes": boxes}
    # hint: x, y, w, h = cv2.boundingRect(outline); then x2 = x + w and y2 = y + h
    # hint: JSON cannot hold NumPy numbers: wrap each value in int(...)
    boxes = []
    for outline in find_objects(decode(await file.read())):
        x, y, w, h = cv2.boundingRect(outline)                                     # smallest upright box
        boxes.append({"x1": int(x), "y1": int(y), "x2": int(x + w), "y2": int(y + h)})  # plain ints for JSON
    return {"count": len(boxes), "boxes": boxes}
    # <<<


@app.post("/segment")
async def segment(file: UploadFile = File(...)):
    """Which pixels? A black-and-white mask, sent as a PNG file written in base64 text (chapter 6, "Four endpoints, one per question")."""
    # >>> TODO 4: store the outlines in `outlines`, the filled mask in `mask` and its base64 PNG text in `text`
    # (the return line below the TODO uses all three)
    # hint: mask = np.zeros(image.shape[:2], np.uint8); cv2.drawContours(mask, outlines, -1, 255, -1)
    # hint: png = cv2.imencode(".png", mask)[1].tobytes(); text = base64.b64encode(png).decode("ascii")
    image = decode(await file.read())
    outlines = find_objects(image)
    mask = np.zeros(image.shape[:2], np.uint8)                       # all background (0)
    cv2.drawContours(mask, outlines, -1, 255, -1)                    # every object filled with 255
    png = cv2.imencode(".png", mask)[1].tobytes()                    # lossless file bytes (task 2.1: PNG keeps numbers)
    text = base64.b64encode(png).decode("ascii")                     # bytes -> text that fits inside JSON
    # <<<
    return {"count": len(outlines), "width": int(mask.shape[1]), "height": int(mask.shape[0]), "mask_png_base64": text}


def course_coins():
    """Chapter 4's coins.jpg, found by walking up from this file (None outside the course folder)."""
    for folder in Path(__file__).resolve().parents:
        if (folder / "Computer Vision/Chapter 4/coins.jpg").exists():
            return folder / "Computer Vision/Chapter 4/coins.jpg"
    return None


def self_test():
    """Call every endpoint in-process with TestClient: no server, no port, no browser."""
    from fastapi.testclient import TestClient
    client = TestClient(app)

    dots = np.zeros((120, 240, 3), np.uint8)                          # three white dots on black
    for x in (40, 120, 200):
        cv2.circle(dots, (x, 60), 18, (255, 255, 255), -1)
    png = cv2.imencode(".png", dots)[1].tobytes()                     # what a client would upload
    upload = {"file": ("dots.png", png, "image/png")}

    r = client.get("/health")
    print("GET  /health   ->", r.status_code, r.json())

    picture = decode(png)                                             # TODO 1 on its own: bytes -> picture
    print("decode(png)    ->", picture.shape)
    assert picture.shape == (120, 240, 3), "a colour picture the size of the upload"

    r = client.post("/count", files=upload)
    print("POST /count    ->", r.status_code, r.json())
    assert r.status_code == 200 and r.json()["count"] == 3

    r = client.post("/detect", files=upload)
    print("POST /detect   ->", r.status_code, r.json()["count"], "boxes, first", r.json()["boxes"][0])
    assert r.json()["count"] == 3 and all(b["x1"] < b["x2"] and b["y1"] < b["y2"] for b in r.json()["boxes"])

    r = client.post("/classify", files=upload)
    print("POST /classify ->", r.status_code, r.json())
    assert r.json() == {"has_objects": True}

    r = client.post("/segment", files=upload)
    body = r.json()
    mask = cv2.imdecode(np.frombuffer(base64.b64decode(body["mask_png_base64"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    print("POST /segment  ->", r.status_code, "mask", mask.shape, "white share %.3f" % (mask > 0).mean())
    assert mask.shape == (body["height"], body["width"]) == dots.shape[:2], "the mask has the picture's size"
    assert all(mask[60, x] == 255 for x in (40, 120, 200)) and mask[5, 5] == 0, "dots white, background black"

    r = client.post("/count", files={"file": ("notes.txt", b"not a picture", "text/plain")})
    print("POST /count with a text file ->", r.status_code, r.json())
    assert r.status_code == 400

    coins = course_coins()
    if coins is None:
        print("coins.jpg not found: run this inside the course folder for the last test")
        return
    r = client.post("/count", files={"file": ("coins.jpg", coins.read_bytes(), "image/jpeg")})
    print("POST /count with coins.jpg ->", r.status_code, r.json())
    # 24: the service runs the same Canny-and-contours pipeline that counted the 24 coins in chapters 1 and 4,
    # and no two coins touch. Two touching coins would come back as one (chapter 6, task 1).
    assert r.json()["count"] == 24
    print("all endpoint tests passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="start the server instead of testing it")
    if ap.parse_args().serve:
        import uvicorn                                                 # the web server that runs `app`
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        self_test()
