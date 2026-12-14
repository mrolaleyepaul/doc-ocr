"""FastAPI service: upload a photo/scan/PDF of a document, get back its
reference ID and topic.

Run:  uvicorn app:app --reload
Test: curl -F "file=@letter.jpg" http://localhost:8000/extract
"""
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pdf2image import convert_from_bytes
import cv2
import numpy as np

from extract import extract
from preprocess import load_image, preprocess

MIN_CONFIDENCE = 0.6   # below this the app should ask the user to confirm/edit
MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(title="Document OCR", version="1.0")


def _to_image(data: bytes, content_type: str | None, filename: str | None) -> np.ndarray:
    is_pdf = (content_type == "application/pdf") or (filename or "").lower().endswith(".pdf")
    if is_pdf:
        page = convert_from_bytes(data, dpi=300, first_page=1, last_page=1)[0]
        return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
    return load_image(data)


def _field(f) -> dict:
    return {
        "value": f.value,
        "confidence": f.confidence,
        "method": f.method,
        "needs_review": f.value is None or f.confidence < MIN_CONFIDENCE,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
async def extract_fields(file: UploadFile = File(...),
                         debug: bool = Query(False, description="Include raw OCR lines")):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 15 MB)")
    try:
        img = _to_image(data, file.content_type, file.filename)
    except Exception:
        raise HTTPException(415, "Unsupported or corrupt file. Send JPG, PNG or PDF.")

    bw, gray = preprocess(img)
    result = extract(bw, gray)
    body = {
        "reference_id": _field(result.reference_id),
        "topic": _field(result.topic),
    }
    if debug:
        body["ocr_lines"] = [{"text": l.text, "conf": round(l.conf, 1)} for l in result.lines]
    return body
