import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fastapi.testclient import TestClient
from app import app

c = TestClient(app)
expected = {
    "letter_clean.png": ("GH/ICT/215/Vol.III/47", "DEPLOYMENT OF ICT OFFICERS TO MINISTRIES, DEPARTMENTS AND AGENCIES"),
    "letter_photo.jpg": ("GH/ICT/215/Vol.III/47", "DEPLOYMENT OF ICT OFFICERS TO MINISTRIES, DEPARTMENTS AND AGENCIES"),
    "memo.png": ("OHS/CIR/2026/018", "Annual Performance Evaluation Report (APER) Exercise"),
    "memo.pdf": ("OHS/CIR/2026/018", "Annual Performance Evaluation Report (APER) Exercise"),
}
ok = True
for name, (ref, topic) in expected.items():
    with open(os.path.join(HERE, "samples", name), "rb") as f:
        r = c.post("/extract?debug=true", files={"file": (name, f)}).json()
    gr, gt = r["reference_id"]["value"], r["topic"]["value"]
    good = gr == ref and gt == topic
    ok &= good
    print(("PASS" if good else "FAIL"), name)
    print("   ref  :", gr, r["reference_id"]["confidence"], r["reference_id"]["method"])
    print("   topic:", gt, r["topic"]["confidence"], r["topic"]["method"])
    if not good:
        for l in r["ocr_lines"]:
            print("      |", l["text"], l["conf"])
print("ALL PASS" if ok else "SOME FAILED")
