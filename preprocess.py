"""Image clean-up before OCR.

Phone photos of printed letters are usually tilted, unevenly lit and small.
Each step below targets one of those problems.
"""
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

TARGET_WIDTH = 2000  # Tesseract reads best at roughly 300 DPI for an A4 page


def load_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def _resize(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    if w < TARGET_WIDTH:
        scale = TARGET_WIDTH / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray


def _skew_angle(gray: np.ndarray) -> float:
    """Find the tilt by trying angles and keeping the one whose horizontal
    projection is sharpest (text lines line up into crisp rows).
    Works on a small copy, so it is fast."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = ink.shape
    center = (w / 2, h / 2)

    def score(a):
        m = cv2.getRotationMatrix2D(center, a, 1.0)
        rot = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST)
        prof = rot.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(prof) ** 2))

    coarse = max(np.arange(-10, 10.01, 1.0), key=score)
    return float(max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=score))


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Straighten a tilted page."""
    angle = _skew_angle(gray)
    if abs(angle) < 0.2:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _even_lighting(gray: np.ndarray) -> np.ndarray:
    """Remove shadows: divide by a heavily blurred background estimate."""
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    return cv2.divide(gray, bg, scale=255)


_ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE,
              180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _readability(gray: np.ndarray) -> int:
    """How many real, confidently-read words Tesseract finds."""
    d = pytesseract.image_to_data(gray, config="--oem 1 --psm 6", output_type=Output.DICT)
    return sum(1 for w, c in zip(d["text"], d["conf"])
               if float(c) >= 60 and sum(ch.isalpha() for ch in w) >= 3)


def _fix_orientation(gray: np.ndarray) -> np.ndarray:
    """Phone photos are often sideways or upside down. Try the four
    rotations on a small copy and keep the one that reads best."""
    scale = 1000 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.threshold(_even_lighting(small), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    best_angle, best = 0, _readability(small)
    if best < 25:  # upright page reads plenty of words; only search when it doesn't
        for angle in (90, 270, 180):
            n = _readability(cv2.rotate(small, _ROTATIONS[angle]))
            if n > best:
                best_angle, best = angle, n
    return gray if best_angle == 0 else cv2.rotate(gray, _ROTATIONS[best_angle])


def preprocess(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (black-and-white image, cleaned grayscale image).
    Black-and-white reads best in most cases; the grayscale copy is a second
    chance for faint or small print (e.g. a reference on a dotted form line)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = _fix_orientation(gray)
    gray = _resize(gray)
    gray = _even_lighting(gray)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    gray = _deskew(gray)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    return bw, gray
