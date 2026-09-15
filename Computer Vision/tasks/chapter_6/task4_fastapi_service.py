# USAGE
# python3 task4_fastapi_service.py            # test the API without starting a server
# python3 task4_fastapi_service.py --serve    # then open http://127.0.0.1:8000/docs
#
# Chapter 6, task 4 - Put a vision model behind an API
# Chapter 6 serves its models with FastAPI. Build the same shape of service
# around a small OpenCV blob counter, and test it without ever starting a server.
# Needs: pip install fastapi uvicorn python-multipart httpx
# The worked answer is in solutions/task4_fastapi_service.py.

import argparse
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="Qafza blob counter")


@app.get("/health")
def health():
    return {"status": "ok", "opencv": cv2.__version__}


# ------------------- 1. Read an upload -------------------
# TODO: decode(data) -> a grayscale image with cv2.imdecode(np.frombuffer(data, np.uint8), ...)
#       if it comes back None, raise HTTPException(status_code=400, detail=...)

# ------------------- 2. The "model" -------------------
# TODO: find_blobs(gray) -> a list of boxes
#       Otsu threshold; if more than half the picture is white, invert it so the
#       objects are white; then cv2.connectedComponentsWithStats and keep the
#       components of at least 50 px, as dicts with x, y, w, h, area

# ------------------- 3. Endpoints -------------------
# TODO: POST /count  -> {"count": n}
# TODO: POST /detect -> {"count": n, "boxes": [...]}
#       both take `file: UploadFile = File(...)` and read it with `await file.read()`


def self_test():
    from fastapi.testclient import TestClient
    client = TestClient(app)
    r = client.get("/health")
    print("GET /health ->", r.status_code, r.json())
    # TODO: draw three white dots on a black canvas, cv2.imencode(".png", ...), and
    #       POST it to /count and /detect -- you should get 3
    # TODO: POST a text file to /count -- you should get a 400, not a crash


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="start the server instead of testing it")
    if ap.parse_args().serve:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        self_test()
