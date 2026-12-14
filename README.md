# Document OCR: Reference ID + Topic

Upload a photo, scan or PDF of a printed letter, memo or circular. The service returns its **reference ID** and **topic (subject)**.

## Setup

```bash
# System packages (Ubuntu/Debian). On Windows, install Tesseract from the UB-Mannheim build; the app finds it in C:\Program Files automatically.
sudo apt install tesseract-ocr poppler-utils
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Or with Docker: `docker build -t doc-ocr . && docker run -p 8000:8000 doc-ocr`

## API

`POST /extract` (multipart, field `file`: JPG, PNG or PDF; only the first page of a PDF is read)

```bash
curl -F "file=@letter.jpg" http://localhost:8000/extract
```

```json
{
  "reference_id": {"value": "GH/ICT/215/Vol.III/47", "confidence": 0.81, "method": "labelled", "needs_review": false},
  "topic": {"value": "DEPLOYMENT OF ICT OFFICERS TO MINISTRIES, DEPARTMENTS AND AGENCIES", "confidence": 0.85, "method": "after_salutation", "needs_review": false}
}
```

Add `?debug=true` to also get the raw OCR lines. This helps when a field comes back wrong.

**`needs_review: true`** means the value is missing or has low confidence. The mobile app should then show the value in an editable field for the user to confirm before it's inserted into the document.

## How it works

1. **preprocess.py**: turns sideways or upside-down photos the right way up (it tries all four rotations), upscales the image, removes shadows, denoises, straightens tilted photos (±10°) and binarises.
2. **extract.py**: runs Tesseract and then applies these rules:
   - **Reference ID**:
     1. A labelled line (`Ref:`, `Our Ref.`, `Ref. No:`, `File No.` …). `Our Ref` is preferred over `Your Ref`.
     2. Fallback: an unlabelled ID like `HSA/SWB/54/TII/124` in the top half of the page (common in Abia State letters).
     3. If nothing is found, it reads the page again in grayscale and in a different layout mode. Results from that are marked `partial` and always set `needs_review`.
     - The value is cleaned up: a trailing date is removed, `S4` → `54`, and the volume part is fixed (`T11` → `TII`, `T.11` → `T.II`, `175/1/11` → `175/I/11`).
   - **Topic**:
     1. A labelled line (`RE:`, `SUBJECT:`, `TOPIC:`).
     2. Otherwise, the capitalised heading directly under `Sir,` / `Dear …`.
     3. Otherwise, the capitalised heading block directly above the first paragraph. This skips the letterhead and the addressee block.
     4. Last resort: the first capitalised heading after the reference line.
     - Subjects that wrap onto 2–3 lines are joined.

## Tests

`tests/make_samples.py` generates sample documents (a clean letter, a tilted and shadowed phone photo, a memo, and a PDF). `tests/run_tests.py` checks the extraction on all of them. All four pass.

`tests/test_real_letters.py` checks 11 real Abia State letters, 3 of them photographed sideways, (see the instructions at the top of the file). Results: 10/11 reference IDs and 11/11 topics. The miss is a handwritten leave form, which comes back partial with `needs_review: true`.

## Tuning for your documents

The rules are regular expressions in `extract.py` (`REF_LABEL`, `TOPIC_LABEL`, `SALUTATION`). If your office uses other labels, such as `Circular No.` or `Our File No.`, add them there. To catch regressions, add real scanned samples to the tests.
