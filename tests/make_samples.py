import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

F = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples") + os.sep
os.makedirs(OUT, exist_ok=True)


def page(lines, name):
    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    y = 80
    for text, bold, size, x in lines:
        if not text:
            y += 30
            continue
        font = ImageFont.truetype(FB if bold else F, size)
        if x == "c":
            w = d.textlength(text, font=font)
            xx = (1240 - w) / 2
        else:
            xx = x
        d.text((xx, y), text, fill="black", font=font)
        if bold and size == 26 and text.isupper():
            d.line((xx, y + size + 4, xx + d.textlength(text, font=font), y + size + 4), fill="black", width=2)
        y += size + 18 if text else 30
    img.save(OUT + name)
    return img


letter = [
    ("ABIA STATE GOVERNMENT", True, 34, "c"),
    ("OFFICE OF THE SECRETARY TO THE STATE GOVERNMENT", True, 24, "c"),
    ("Government House, Umuahia", False, 22, "c"),
    ("", False, 0, 0),
    ("Our Ref: GH/ICT/215/Vol.III/47", False, 24, 100),
    ("Date: 10th December, 2026", False, 24, 100),
    ("", False, 0, 0),
    ("The Permanent Secretary,", False, 24, 100),
    ("Ministry of Finance,", False, 24, 100),
    ("Umuahia.", False, 24, 100),
    ("", False, 0, 0),
    ("Sir,", False, 24, 100),
    ("DEPLOYMENT OF ICT OFFICERS TO MINISTRIES,", True, 26, 100),
    ("DEPARTMENTS AND AGENCIES", True, 26, 100),
    ("", False, 0, 0),
    ("I am directed to inform you that the State Government has approved", False, 22, 100),
    ("the deployment of ICT officers to all Ministries, Departments and", False, 22, 100),
    ("Agencies with effect from January 2027.", False, 22, 100),
]
img = page(letter, "letter_clean.png")

# Phone-photo version: rotated, shadowed, noisy, smaller, JPEG
a = np.array(img)[:, :, ::-1]
h, w = a.shape[:2]
m = cv2.getRotationMatrix2D((w / 2, h / 2), 3.5, 1.0)
a = cv2.warpAffine(a, m, (w, h), borderValue=(200, 200, 200))
grad = np.tile(np.linspace(0.55, 1.0, w), (h, 1))[:, :, None]
a = np.clip(a * grad + np.random.normal(0, 12, a.shape), 0, 255).astype(np.uint8)
a = cv2.resize(a, (900, int(900 * h / w)))
cv2.imwrite(OUT + "letter_photo.jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 70])

memo = [
    ("OFFICE OF THE HEAD OF SERVICE", True, 32, "c"),
    ("ABIA STATE", True, 26, "c"),
    ("INTERNAL MEMO", True, 26, "c"),
    ("", False, 0, 0),
    ("From: Head of Service", False, 24, 100),
    ("To: All Permanent Secretaries", False, 24, 100),
    ("Ref. No: OHS/CIR/2026/018", False, 24, 100),
    ("Date: 3rd November, 2026", False, 24, 100),
    ("", False, 0, 0),
    ("SUBJECT: Annual Performance Evaluation Report (APER) Exercise", True, 24, 100),
    ("", False, 0, 0),
    ("Please ensure that all officers on your nominal roll complete the", False, 22, 100),
    ("APER forms before the deadline stated below.", False, 22, 100),
]
memo_img = page(memo, "memo.png")
memo_img.save(OUT + "memo.pdf", resolution=150)
