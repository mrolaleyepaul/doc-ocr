"""Find out why OCR returns nothing.
Usage:  python diagnose.py path\\to\\letter.jpg
"""
import sys

import cv2
import pytesseract

import extract  # noqa: F401  (sets the Windows Tesseract path)
from preprocess import preprocess

path = sys.argv[1] if len(sys.argv) > 1 else "tests/samples/letter_photo.jpg"
print("1. Tesseract program :", pytesseract.pytesseract.tesseract_cmd)
try:
    print("2. Tesseract version :", pytesseract.get_tesseract_version())
    print("3. Languages         :", pytesseract.get_languages(config=""))
except Exception as e:
    print("   ERROR running Tesseract:", repr(e))
    sys.exit(1)

img = cv2.imread(path)
if img is None:
    print("4. ERROR: could not open image:", path)
    sys.exit(1)
print("4. Image size        :", img.shape)

raw = pytesseract.image_to_string(img)
print("5. Text from ORIGINAL image (first 300 chars):\n", raw[:300] or "   <EMPTY>")

bw, gray = preprocess(img)
cv2.imwrite("debug_bw.png", bw)
cv2.imwrite("debug_gray.png", gray)
print("6. Cleaned image size:", bw.shape, "| black pixels: %.1f%%" % (100 * (bw == 0).mean()))
print("7. Text from CLEANED image (first 300 chars):\n",
      pytesseract.image_to_string(bw, config="--oem 1 --psm 4")[:300] or "   <EMPTY>")
print("\nSaved debug_bw.png and debug_gray.png - open them to see what Tesseract is reading.")
