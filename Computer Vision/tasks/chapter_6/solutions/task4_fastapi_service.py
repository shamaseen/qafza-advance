# USAGE
# python3 solutions/task4_fastapi_service.py            # test the API without a server
# python3 solutions/task4_fastapi_service.py --serve    # then open http://127.0.0.1:8000/docs
#
# Chapter 6, task 4 - Put a vision model behind an API (worked answer)
# Needs: pip install fastapi uvicorn python-multipart httpx

import argparse
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

MIN_AREA = 50

app = FastAPI(title="Qafza blob counter")


@app.get("/health")
def health():
    return {"status": "ok", "opencv": cv2.__version__}


def decode(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise HTTPException(status_code=400, detail="that file is not an image OpenCV can read")
    return image


def find_blobs(gray):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (binary > 0).mean() > 0.5:
        binary = cv2.bitwise_not(binary)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    return [{"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": int(area)}
            for x, y, w, h, area in stats[1:] if area >= MIN_AREA]


@app.post("/count")
async def count(file: UploadFile = File(...)):
    return {"count": len(find_blobs(decode(await file.read())))}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    boxes = find_blobs(decode(await file.read()))
    return {"count": len(boxes), "boxes": boxes}


def self_test():
    from fastapi.testclient import TestClient
    client = TestClient(app)

    canvas = np.zeros((120, 240), dtype="uint8")
    for x in (40, 120, 200):
        cv2.circle(canvas, (x, 60), 18, 255, -1)
    png = cv2.imencode(".png", canvas)[1].tobytes()

    r = client.get("/health")
    print("GET  /health ->", r.status_code, r.json())

    r = client.post("/count", files={"file": ("dots.png", png, "image/png")})
    print("POST /count  ->", r.status_code, r.json())
    assert r.status_code == 200 and r.json()["count"] == 3

    r = client.post("/detect", files={"file": ("dots.png", png, "image/png")})
    print("POST /detect ->", r.status_code, r.json())
    assert r.json()["count"] == 3 and all(b["area"] > 900 for b in r.json()["boxes"])

    r = client.post("/count", files={"file": ("notes.txt", b"not an image", "text/plain")})
    print("POST /count with a text file ->", r.status_code, r.json())
    assert r.status_code == 400


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="start the server instead of testing it")
    if ap.parse_args().serve:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        self_test()
