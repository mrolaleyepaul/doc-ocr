"""Checks the 11 real office letters. Put the photos in tests/real/ named doc1.jpg ... doc11.jpg
(in the order sent on WhatsApp). Run:  python tests/test_real_letters.py   (add -v to see OCR text)
doc5 is a handwritten form; it is expected to come back partial with needs_review = true."""
import sys, time, json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fastapi.testclient import TestClient
from app import app
c = TestClient(app)
E = {
 1: ("HSA/SWB/54/TII/124", "REQUEST FOR THE DEPLOYMENT OF SECURITY PERSONNEL AROUND THE OFFICE OF THE HEAD OF SERVICE, UMUAIA"),
 2: ("MI CT/AD.134/TR/58", "BOND OF AUTHENTICITY FOR SUBMISSION OF LIST OF THE DECEASED STAFF"),
 3: ("HSA/SWB/39/T.II/35", "2025 PROMOTION OMISSION OF MY EXAM NO AND RESULT - SEB/25/PROM/1434"),
 4: ("MOT/AD/175/I/11", "SUBMISSION OF STAFF WORKPLAN FOR THE MONTH OF AUGUST, 2026"),
 5: ("HSA/BOT/MDD/59/V.III", "APPLICATION FOR MY 20 ANNUAL LEAVE"),
 6: ("MOPASP/AD/016/VOL.I/90", "SUBMISSION OF WORK PLAN FOR MINISTRY OF POVERTY ALLEVIATION AND SOCIAL PROTECTION AUGUST, 2026 WORK PLAN"),
 7: ("MLGCA/AD/23/V/113", "FORWARDING OF THE AUGUST, 2026 WORK PLAN"),
 8: ("ABSTB/86/VOL.1", "SUBMISSION OF WEEKLY WORK PLAN FOR THE MONTH OF JULY AND AUGUST"),
 9: ("MPPU/AD/586/I/23", "SUBMISSION OF THE MINISTRY OF POWER AND PUBLIC UTILITIES WORK PLAN"),
 10: ("MOA/WP/VOL.I/102", "AUGUST 2026 WORK-PLAN OF MINISTRY OF AGRICULTURE"),
 11: ("MTC/AD/282/14", "SUBMISSION OF OCTOBER, 2026 WORK PLAN"),
}
show = "-v" in sys.argv
only = [int(a) for a in sys.argv[1:] if a.isdigit()]
score = [0,0]
for k,(er,et) in E.items():
    if only and k not in only: continue
    t=time.time()
    with open(os.path.join(HERE, "real", f"doc{k}.jpg"),"rb") as f:
        r=c.post("/extract?debug=true",files={"file":("d.jpg",f)}).json()
    gr, gt = r["reference_id"]["value"], r["topic"]["value"]
    okr, okt = gr==er, gt==et
    score[0]+=okr; score[1]+=okt
    print(f"doc{k} ({time.time()-t:.1f}s)  REF {'OK ' if okr else 'BAD'} {gr!r} [{r['reference_id']['method']} {r['reference_id']['confidence']}]")
    print(f"           TOPIC {'OK ' if okt else 'BAD'} {gt!r} [{r['topic']['method']} {r['topic']['confidence']}]")
    if show:
        for l in r["ocr_lines"][:30]: print("        |", l["text"], l["conf"])
print("ref", score[0], "topic", score[1])
