"""OCR + field extraction for official letters, memos and circulars.

Finds two fields:
  reference_id  e.g. "HSA/SWB/39/T.II/35" (labelled "Ref:", "Our Ref." ... or unlabelled
                at the top of the letter)
  topic         the subject line, e.g. "RE: FORWARDING OF THE AUGUST, 2026 WORK PLAN"
                or the capitalised heading above the first paragraph

Tuned on real Abia State Government letters (Head of Service, ministries, boards).
"""
import os
import re
import shutil
from dataclasses import dataclass, field

import pytesseract
from pytesseract import Output

# Windows: find Tesseract even if it is not on PATH
if os.name == "nt" and not shutil.which("tesseract"):
    for _p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
               r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
               os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
        if os.path.exists(_p):
            pytesseract.pytesseract.tesseract_cmd = _p
            break


@dataclass
class Line:
    text: str
    conf: float      # mean word confidence, 0-100
    top: int
    height: int      # mean word height in px


@dataclass
class Field:
    value: str | None = None
    confidence: float = 0.0   # 0-1, how sure we are this is the right field
    method: str = "none"      # which rule found it
    line_index: int | None = None


@dataclass
class Result:
    reference_id: Field = field(default_factory=Field)
    topic: Field = field(default_factory=Field)
    lines: list[Line] = field(default_factory=list)


# ---------------------------------------------------------------- OCR

def ocr_lines(img, psm: int = 4) -> list[Line]:
    data = pytesseract.image_to_data(img, config=f"--oem 1 --psm {psm}", output_type=Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, word in enumerate(data["text"]):
        if word.strip() and float(data["conf"][i]) >= 0:
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            groups.setdefault(key, []).append(i)
    lines = []
    for idxs in groups.values():
        lines.append(Line(
            text=" ".join(data["text"][i] for i in idxs).strip(),
            conf=sum(float(data["conf"][i]) for i in idxs) / len(idxs),
            top=min(data["top"][i] for i in idxs),
            height=int(sum(data["height"][i] for i in idxs) / len(idxs)),
        ))
    lines.sort(key=lambda l: l.top)
    return lines


# ---------------------------------------------------------------- reference ID

REF_LABEL = re.compile(
    r"""(?ix)
    \b(?P<who>our|your|my)?\s*
    (?:ref(?:erence)?|file|circular|memo)\.?\s*
    (?:no|number|n[o0])?\.?\s*[:;.\-]?[\s_.]*
    (?P<val>[A-Z0-9][A-Z0-9/.\-_ ]*[A-Z0-9.)])
    """
)
# Bare IDs such as HSA/SWB/54/TII/124 or MLGCA/AD/23/V/113
REF_BARE = re.compile(r"(?<![A-Z])[A-Z]{2,8}(?:\s?[/\-]\s?[A-Za-z0-9.()]{1,12}){2,}")
MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_TAIL = re.compile(
    rf"\s+(?:date\b.*|\d{{1,2}}\S{{0,4}}\s*{MONTHS}\b.*|\d{{1,2}}[/.\-]\d{{1,2}}[/.\-]\d{{2,4}}.*)$", re.I)
ROMAN_SEG = re.compile(r"^(?P<pre>T\.?|V\.?|VOL\.?\s?)?(?P<num>[1Il|iIVvX][1Il|iIVvXT]{0,3})$", re.I)


def _fix_segment(seg: str, is_volume: bool) -> str:
    # Volume part (second to last): "T11" -> "TII", "T.11" -> "T.II", "1" -> "I"
    m = ROMAN_SEG.match(seg)
    pre = (m.group("pre") or "").upper().replace(" ", "") if m else ""
    if m and pre.startswith("VOL") and m.group("num").isdigit():
        return seg
    if m and (is_volume or pre):
        num = m.group("num").translate(str.maketrans("1l|iT", "IIIII")).upper()
        return (m.group("pre") or "").replace(" ", "") + num
    # Number parts: OCR reads 5 as S and 0 as O, e.g. "S4" -> "54"
    if any(c.isdigit() for c in seg) and len(seg) <= 6 and re.fullmatch(r"[0-9SOo]+", seg):
        return seg.translate(str.maketrans("SOo", "500"))
    return seg


def _clean_ref(val: str) -> str:
    val = DATE_TAIL.sub("", val)                  # drop a date printed on the same line
    val = re.sub(r"\s*([/\-])\s*", r"\1", val)    # "GH / ICT / 12" -> "GH/ICT/12"
    val = re.split(r"\s{2,}|\s(?=[a-z])|\s(?i:(?=our\b))", val)[0]
    val = re.sub(r"\s+\d{1,2}$", "", val)        # leftover day of a date: ".../35 2"
    val = val.strip(" .:;,-_/")
    segs = val.split("/")
    if len(segs) >= 3:
        segs = [_fix_segment(s, i == len(segs) - 2) for i, s in enumerate(segs)]
        val = "/".join(segs)
    return val


def _looks_like_id(val: str) -> bool:
    return bool(val) and len(val) >= 5 and any(c.isdigit() for c in val) and \
        val.count("/") + val.count("-") >= 2


def _find_ref_in(lines: list[Line]) -> Field:
    best = Field()
    for i, ln in enumerate(lines):
        for m in REF_LABEL.finditer(ln.text):
            val = _clean_ref(m.group("val"))
            if not _looks_like_id(val):
                continue
            score = 0.95 if (m.group("who") or "").lower() != "your" else 0.85
            score *= min(1.0, max(ln.conf, 60) / 80)
            if score > best.confidence:
                best = Field(val, round(score, 2), "labelled", i)
    if best.value:
        return best
    # Unlabelled ID near the top of the page (very common in these letters)
    for i, ln in enumerate(lines[:max(1, len(lines) // 2)]):
        m = REF_BARE.search(ln.text)
        if m:
            val = _clean_ref(m.group())
            if _looks_like_id(val):
                return Field(val, round(0.85 * min(1.0, max(ln.conf, 55) / 75), 2), "unlabelled", i)
    return best


# ---------------------------------------------------------------- topic

TOPIC_LABEL = re.compile(r"^\W*(?:in\s+)?(?:re|subject|subj|topic|title)\s*[:.;\-]\s*(?P<val>.+)$", re.I)
SALUTATION = re.compile(r"^\W*(?:dear\b.*|sir\s*[,.]?|madam\s*[,.]?|sir\s*/\s*madam.*)\s*$", re.I)
NOT_TOPIC = re.compile(r"\b(ref|date|tel|telephone|phone|e-?mail|p\.?\s?m\.?\s?b|www\.|@)\b", re.I)


def _upper_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def _alpha_words(s: str) -> list[str]:
    return [w for w in s.split() if sum(c.isalpha() for c in w) >= 2]


def _is_heading(ln: Line, min_words: int = 2) -> bool:
    return (len(_alpha_words(ln.text)) >= min_words and _upper_ratio(ln.text) >= 0.8
            and ln.conf >= 50 and not NOT_TOPIC.search(ln.text))


def _is_body(ln: Line) -> bool:
    """An ordinary sentence of the letter: long, mostly lower-case."""
    return len(_alpha_words(ln.text)) >= 6 and _upper_ratio(ln.text) < 0.4


def _clean_topic(text: str) -> str:
    text = re.sub(r"[\u2013\u2014]", "-", text)          # en/em dash -> "-"
    text = re.sub(r"_+-?|\.{3,}", " ", text)              # blanks on forms: "20___", "....."
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .:;-_|")


def _join_continuation(lines: list[Line], start: int, first: str) -> tuple[str, float, int]:
    """Subjects wrap onto 2-4 lines; keep joining capitalised lines.
    The last line can be a single word ("STAFF", "PLAN")."""
    parts, confs, end = [first], [lines[start].conf], start
    for j in range(start + 1, min(start + 5, len(lines))):
        nxt = lines[j]
        gap = nxt.top - (lines[end].top + lines[end].height)
        if (_is_heading(nxt, min_words=1) and gap < nxt.height * 2.2
                and not SALUTATION.match(nxt.text) and not TOPIC_LABEL.match(nxt.text)):
            parts.append(nxt.text)
            confs.append(nxt.conf)
            end = j
        else:
            break
    return _clean_topic(" ".join(parts)), sum(confs) / len(confs), end


def find_topic(lines: list[Line], ref_index: int | None) -> Field:
    def make(i, first, base, method):
        text, conf, _ = _join_continuation(lines, i, first)
        return Field(text, round(base * min(1.0, conf / 80), 2), method, i)

    # 1. Explicit label: "RE: ...", "SUBJECT: ..."
    for i, ln in enumerate(lines):
        m = TOPIC_LABEL.match(ln.text)
        if m and len(_alpha_words(m.group("val"))) >= 2:
            return make(i, m.group("val"), 0.95, "labelled")

    # 2. Capitalised heading straight after "Sir," / "Dear ..."
    sal = next((i for i, ln in enumerate(lines) if SALUTATION.match(ln.text)), None)
    if sal is not None:
        for i in range(sal + 1, min(sal + 3, len(lines))):
            if _is_heading(lines[i]):
                return make(i, lines[i].text, 0.9, "after_salutation")

    # 3. Capitalised heading block that sits directly above the first paragraph.
    #    This skips the letterhead and the addressee block above it.
    start = (ref_index + 1) if ref_index is not None else 0
    i = start
    while i < len(lines):
        if _is_heading(lines[i]):
            text, conf, end = _join_continuation(lines, i, lines[i].text)
            if end + 1 < len(lines) and _is_body(lines[end + 1]) and len(text.split()) >= 3:
                return Field(text, round(0.85 * min(1.0, conf / 80), 2), "above_body", i)
            i = end + 1
        else:
            i += 1

    # 4. Last resort: first capitalised line after the reference
    for i in range(start, len(lines)):
        if _is_heading(lines[i]) and len(_alpha_words(lines[i].text)) >= 3:
            return make(i, lines[i].text, 0.5, "first_heading")
    return Field()


# ---------------------------------------------------------------- entry point

def extract(bw_img, gray_img=None) -> Result:
    lines = ocr_lines(bw_img)
    ref = _find_ref_in(lines)
    topic = find_topic(lines, ref.line_index)

    # Second chance on the grayscale image for anything missed or unsure
    if gray_img is not None and (ref.confidence < 0.6 or topic.confidence < 0.6):
        lines2 = ocr_lines(gray_img)
        ref2 = _find_ref_in(lines2)
        topic2 = find_topic(lines2, ref2.line_index)
        if ref2.confidence > ref.confidence:
            ref = ref2
        if topic2.confidence > topic.confidence:
            topic = topic2
    # Last try for the reference: read the page as one uniform block (helps on
    # forms where handwriting shares the line). Kept low-confidence on purpose.
    if gray_img is not None and not ref.value:
        ref3 = _find_ref_in(ocr_lines(gray_img, psm=6))
        if ref3.value:
            ref = Field(ref3.value, min(ref3.confidence, 0.4), "partial", ref3.line_index)
    return Result(reference_id=ref, topic=topic, lines=lines)
