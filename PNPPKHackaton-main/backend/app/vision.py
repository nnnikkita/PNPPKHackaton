import os
import re
import shutil
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def tesseract_executable() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    program_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    candidate = Path(program_files) / "Tesseract-OCR" / "tesseract.exe"
    if candidate.is_file():
        return str(candidate)
    return None


def tesseract_available() -> bool:
    return tesseract_executable() is not None


def phosphor_binary(frame: np.ndarray) -> np.ndarray:
    """Prepare green phosphor / CRT-like text for Tesseract (dark glyphs on light bg)."""
    if frame.ndim == 3:
        base = frame[:, :, 1]
    else:
        base = frame
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    base = clahe.apply(base)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    base = cv2.morphologyEx(base, cv2.MORPH_CLOSE, kernel, iterations=1)
    base = cv2.resize(base, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(base, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(binary)) < 127:
        binary = cv2.bitwise_not(binary)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    return binary


def normalize_display(frame: np.ndarray) -> np.ndarray:
    return phosphor_binary(frame)


def crop_roi(image: np.ndarray, rect: list[float]) -> np.ndarray:
    h, w = image.shape[:2]
    x, y, rw, rh = rect
    x1, y1 = int(max(0, x) * w), int(max(0, y) * h)
    x2, y2 = int(min(1, x + rw) * w), int(min(1, y + rh) * h)
    return image[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]


def _pad_for_ocr(image: np.ndarray) -> np.ndarray:
    border = 255 if float(np.mean(image)) < 160 else 0
    return cv2.copyMakeBorder(image, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=int(border))


def _run_tesseract(
    executable: str,
    path: str,
    *,
    psm: int,
    lang: str,
    tsv: bool,
    whitelist: str | None = None,
) -> subprocess.CompletedProcess:
    cmd = [executable, path, "stdout", "-l", lang, "--psm", str(psm)]
    cmd.extend(["-c", "preserve_interword_spaces=1", "-c", "tessedit_do_invert=0"])
    if whitelist:
        cmd.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
    if tsv:
        cmd.append("tsv")
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=12,
        encoding="utf-8",
        errors="replace",
    )


def _parse_tsv(stdout: str) -> tuple[str, float]:
    rows = stdout.splitlines()[1:]
    words, confs = [], []
    for row in rows:
        cols = row.split("\t")
        if len(cols) >= 12 and cols[11].strip():
            words.append(cols[11].strip())
            try:
                confidence = float(cols[10])
                if confidence >= 0:
                    confs.append(confidence / 100.0)
            except ValueError:
                pass
    text = " ".join(words).strip()
    mean = sum(confs) / len(confs) if confs else 0.0
    return text, mean


def ocr_plain(
    image: np.ndarray,
    psm: int = 6,
    lang: str = "rus",
    whitelist: str | None = None,
) -> str:
    executable = tesseract_executable()
    if not executable or image.size == 0:
        return ""
    proc = image
    if min(proc.shape[:2]) < 40:
        proc = cv2.resize(proc, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    proc = _pad_for_ocr(proc)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        path = handle.name
    try:
        Image.fromarray(proc).save(path)
        output = _run_tesseract(
            executable, path, psm=psm, lang=lang, tsv=False, whitelist=whitelist
        )
        if output.returncode != 0:
            return ""
        return output.stdout.strip()
    except Exception:
        return ""
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def ocr_tsv(
    image: np.ndarray,
    psm: int = 7,
    lang: str = "rus",
    whitelist: str | None = None,
) -> tuple[str, float]:
    executable = tesseract_executable()
    if not executable or image.size == 0:
        return "", 0.0
    proc = image
    if min(proc.shape[:2]) < 40:
        proc = cv2.resize(proc, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    proc = _pad_for_ocr(proc)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        path = handle.name
    try:
        Image.fromarray(proc).save(path)
        output = _run_tesseract(
            executable, path, psm=psm, lang=lang, tsv=True, whitelist=whitelist
        )
        if output.returncode != 0:
            return "", 0.0
        return _parse_tsv(output.stdout)
    except Exception:
        return "", 0.0
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def page_quality(text: str) -> float:
    if not text:
        return -1.0
    cyr = sum(1 for ch in text if "А" <= ch <= "я" or ch in "Ёё")
    digits = sum(1 for ch in text if ch.isdigit())
    weird = sum(1 for ch in text if ch in "@#$%^&*_={}[]<>~")
    keywords = 0
    upper = text.upper()
    for token in ("КУРС", "ВЫСТАВ", "ОЖИД", "НАВИГ", "КООРД", "БИН", "ГЕОГР", "ИНД"):
        if token in upper:
            keywords += 3
    if re.search(r"\d{1,2}:\d{2}", text):
        keywords += 2
    return cyr * 1.5 + digits + keywords * 4 - weird * 2 + min(len(text), 120) * 0.05


def _best_ocr_region(image: np.ndarray, psms: tuple[int, ...]) -> str:
    parts = []
    for lang in ("rus", "eng+rus"):
        for psm in psms:
            parts.append(ocr_plain(image, psm=psm, lang=lang))
    return max(parts, key=page_quality) if parts else ""


def ocr_page(image: np.ndarray) -> str:
    best_text = _best_ocr_region(image, (4, 6))
    h = image.shape[0]
    top = image[0:max(1, int(h * 0.24)), :]
    mid = image[int(h * 0.18):max(int(h * 0.18) + 1, int(h * 0.78)), :]
    top_text = _best_ocr_region(top, (6, 7, 8))
    mid_text = _best_ocr_region(mid, (4, 6, 11))
    chunks = [chunk for chunk in (top_text, mid_text, best_text) if page_quality(chunk) >= 6]
    if not chunks:
        return best_text
    # Keep unique lines while preferring higher-quality regions first.
    seen = set()
    lines = []
    for chunk in chunks:
        for line in chunk.splitlines():
            key = re.sub(r"\s+", "", line.lower())
            if len(key) < 3 or key in seen:
                continue
            seen.add(key)
            lines.append(line)
    return "\n".join(lines)


def ocr_best(image: np.ndarray, kind: str, psm: int = 7) -> tuple[str, float]:
    if kind in {"number", "angle", "coordinate", "time"}:
        attempts = [
            ("eng", psm, "0123456789:.,°'\"BbLlHhNSEW-+ "),
            ("eng+rus", psm, None),
            ("rus", psm, None),
        ]
    elif kind == "state":
        attempts = [("rus", psm, None), ("rus", 8, None), ("eng+rus", psm, None)]
    else:
        attempts = [("rus", psm, None), ("eng+rus", psm, None), ("rus", 6, None)]

    best_text, best_conf, best_score = "", 0.0, -1.0
    for lang, mode, whitelist in attempts:
        text, confidence = ocr_tsv(image, mode, lang, whitelist)
        if not text:
            continue
        cyr = sum(1 for ch in text if "А" <= ch <= "я" or ch in "Ёё")
        digits = sum(1 for ch in text if ch.isdigit())
        score = confidence * 10 + len(text)
        if kind in {"text", "state"}:
            score += cyr * 2
        if kind in {"number", "angle", "coordinate", "time"}:
            score += digits * 2
        if score > best_score:
            best_score = score
            best_text, best_conf = text, confidence
    return best_text, best_conf


def normalize_ocr_chars(text: str) -> str:
    table = str.maketrans({
        "‘": "'", "’": "'", "`": "'", "´": "'",
        "“": '"', "”": '"', "«": '"', "»": '"',
        "º": "°", "•": ".", "—": "-", "–": "-",
    })
    return re.sub(r"[ \t]+", " ", text.translate(table)).strip()


def clean_value(text: str, kind: str) -> str:
    value = normalize_ocr_chars(text)
    if kind in {"number", "angle", "coordinate", "time"}:
        value = (
            value.replace("O", "0")
            .replace("О", "0")
            .replace("З", "3")
            .replace("Q", "0")
        )
    return value


def looks_like_garbage(text: str, kind: str) -> bool:
    if not text:
        return True
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 2:
        return True
    letters = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    cyr = sum(1 for ch in text if "А" <= ch <= "я" or ch in "Ёё")
    if kind in {"number", "angle", "coordinate", "time"}:
        return digits < 2
    if kind == "state":
        return cyr < 4
    if kind == "text":
        return cyr < 3 and letters < 4
    return digits + cyr < max(3, len(compact) // 3)


# Accept missing labels: OCR often turns "B:" into ":" and "L:" into ";"|".
COORD_BODY_RE = re.compile(
    r"(?P<body>\d{1,3}\s*[°º]?\s*\d{1,2}\s*['’` ]\s*\d{1,2}\s*[\"”']?\s*\d{0,2})"
)
COURSE_RE = re.compile(
    r"(?:Курс|KYPC|Курc|Kypc)\s*[:;]?\s*(?P<body>[0-9OОQ °º'\"`'.]{2,24})",
    re.IGNORECASE,
)
HEIGHT_RE = re.compile(
    r"(?:^|[\s|])[HhНн]\s*[:;]?\s*[—\-–]?\s*(?P<body>\d+[.,]?\d*)\s*(?:м|m)?",
    re.IGNORECASE | re.MULTILINE,
)
TIME_RE = re.compile(r"(?<!\d)(?P<body>\d{1,2}[:.\s]\d{2})(?!\d)")


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


_LATIN_LOOKALIKES = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М", "H": "Н",
    "O": "О", "P": "Р", "C": "С", "T": "Т", "X": "Х", "Y": "У",
})


def classify_state(text: str, aliases: dict[str, list[str]]) -> tuple[str, str | None, float]:
    folded = normalize_ocr_chars(text).upper().replace("Ё", "Е").translate(_LATIN_LOOKALIKES)
    folded = re.sub(r"[^0-9A-ZА-Я]+", "", folded)
    best_state, best_word, best_score = "unknown", None, 0.0
    for state, words in aliases.items():
        for word in words:
            needle = re.sub(r"[^0-9A-ZА-Я]+", "", word.upper().replace("Ё", "Е"))
            if not needle:
                continue
            if needle in folded:
                return state, word, 0.99
            width = len(needle)
            for idx in range(0, max(1, len(folded) - width + 1)):
                chunk = folded[idx:idx + width]
                score = _similarity(chunk, needle)
                if score > best_score:
                    best_score = score
                    best_state, best_word = state, word
            # Prefer canonical dictionary label, not OCR mangling.
            canonical = words[0]
            if best_state == state:
                best_word = canonical
    if best_score >= 0.62:
        return best_state, best_word, best_score
    return "unknown", None, 0.0


def _clean_coord_body(body: str) -> str:
    body = clean_value(body, "coordinate")
    body = body.replace(" ", "")
    body = re.sub(r"[^0-9°'\"]+", "", body)
    return body


def _extract_time(page: str) -> str | None:
    # Clock lives in the top status line; scanning whole page picks coordinate tails like 04"00.
    head_lines = [line for line in page.splitlines() if line.strip()][:2]
    head = "\n".join(head_lines) if head_lines else page
    # Repair OCR splits like "16:5 68" / "16:5]68".
    head = re.sub(r"(\d{1,2})[:.](\d)\s*[\]\|\[\s]+(\d)\b", r"\1:\2\3", head)
    candidates = []
    for match in TIME_RE.finditer(head):
        raw = re.sub(r"[.\s]", ":", match.group("body"))
        raw = re.sub(r":+", ":", raw)
        hour_s, minute_s = raw.split(":", 1)
        try:
            hour, minute = int(hour_s), int(minute_s)
        except ValueError:
            continue
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            score = 3 if hour >= 10 else 1
            if 12 <= hour <= 23:
                score += 1
            candidates.append((score, f"{hour:02d}:{minute:02d}"))
    digits = re.sub(r"\D", "", head)
    for idx in range(max(0, len(digits) - 3)):
        hour = int(digits[idx:idx + 2])
        minute = int(digits[idx + 2:idx + 4])
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            score = 2 if hour >= 10 else 1
            candidates.append((score, f"{hour:02d}:{minute:02d}"))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _coord_hit(body: str, prefix: str, confidence: float) -> dict[str, Any] | None:
    cleaned = _clean_coord_body(body)
    if sum(ch.isdigit() for ch in cleaned) < 4:
        return None
    return {"value": f"{prefix} {cleaned}", "confidence": confidence, "status": "ok"}


def extract_from_page(text: str, aliases: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    page = normalize_ocr_chars(text)
    found: dict[str, dict[str, Any]] = {}

    clock = _extract_time(page)
    if clock:
        found["time"] = {"value": clock, "confidence": 0.9, "status": "ok"}

    state_name, state_word, state_score = classify_state(page, aliases)
    if state_name != "unknown" and state_word:
        found["state"] = {
            "value": state_word,
            "confidence": round(state_score, 3),
            "status": "ok",
        }

    course = COURSE_RE.search(page)
    if course:
        body = clean_value(course.group("body"), "angle")
        angle = re.search(r"\d{1,3}(?:[°º]?\d{0,2}['\"]?\d{0,2}[\"']?)?", body.replace(" ", ""))
        if angle and sum(ch.isdigit() for ch in angle.group(0)) >= 1:
            found["course"] = {"value": f"Курс: {angle.group(0)}", "confidence": 0.8, "status": "ok"}

    height = HEIGHT_RE.search(page)
    if height:
        body = clean_value(height.group("body"), "number").replace(",", ".")
        found["height"] = {"value": f"H: {body}", "confidence": 0.85, "status": "ok"}

    # Line-oriented fallback: PU-13 often has "B ... Курс" then "L ... H".
    for raw_line in page.splitlines():
        line = normalize_ocr_chars(raw_line)
        if not line:
            continue
        upper = line.upper()
        if "КУРС" in upper or "KYPC" in upper:
            left = re.split(r"курс|kypc", line, flags=re.IGNORECASE, maxsplit=1)[0]
            match = COORD_BODY_RE.search(left) or COORD_BODY_RE.search(line)
            if match and "latitude" not in found:
                hit = _coord_hit(match.group("body"), "B:", 0.8)
                if hit:
                    found["latitude"] = hit
            if "course" not in found:
                right = re.split(r"курс|kypc", line, flags=re.IGNORECASE, maxsplit=1)
                if len(right) > 1:
                    cbody = clean_value(right[1], "angle")
                    angle = re.search(
                        r"\d{1,3}(?:[°º]?\d{0,2}['\"]?\d{0,2}[\"']?)?",
                        cbody.replace(" ", ""),
                    )
                    if angle and sum(ch.isdigit() for ch in angle.group(0)) >= 1:
                        found["course"] = {
                            "value": f"Курс: {angle.group(0)}",
                            "confidence": 0.8,
                            "status": "ok",
                        }
            continue

        if re.search(r"[HhНн]\s*[:;]", line) or re.search(r"\b\d+[.,]\d+\s*м\b", line, re.I):
            match = COORD_BODY_RE.search(line)
            if match and "longitude" not in found:
                # Prefer the first coordinate-like token on H-line as longitude.
                hit = _coord_hit(match.group("body"), "L:", 0.75)
                if hit:
                    found["longitude"] = hit
            if "height" not in found:
                hmatch = HEIGHT_RE.search(line)
                if hmatch:
                    body = clean_value(hmatch.group("body"), "number").replace(",", ".")
                    found["height"] = {"value": f"H: {body}", "confidence": 0.85, "status": "ok"}
            continue

        # Bare coordinate lines where label was lost: ": 57 59'55" / "; 056 16'04"
        if re.match(r"^[\s:;|,]*\d", line):
            match = COORD_BODY_RE.search(line)
            if not match:
                continue
            hit = _coord_hit(match.group("body"), "B:" if "latitude" not in found else "L:", 0.7)
            if not hit:
                continue
            if "latitude" not in found:
                found["latitude"] = hit
            elif "longitude" not in found:
                found["longitude"] = hit

    first_line = page.splitlines()[0] if "\n" in page else page
    menu = TIME_RE.split(first_line)[0]
    for noise in ("ОЖИДАНИЕ", "ВЫСТАВКА", "НАВИГАЦИЯ", "БВК"):
        menu = re.split(noise, menu, flags=re.IGNORECASE)[0]
    menu = re.sub(r"[\[\]\|]+", " ", menu)
    menu = re.sub(r"\s+", " ", menu).strip(" .:;-")
    digits = sum(1 for ch in menu if ch.isdigit())
    cyr = sum(1 for ch in menu if "А" <= ch <= "я" or ch in "Ёё")
    if (
        len(menu) >= 6
        and cyr >= 4
        and digits <= max(4, cyr // 2)
        and not re.match(r"^[BbВвLl]\s*[:;]", menu)
        and "КУРС" not in menu.upper()
    ):
        found["menu"] = {"value": menu, "confidence": 0.75, "status": "ok"}
    return found


def _field_payload(label: str, value: str | None, confidence: float, status: str) -> dict[str, Any]:
    return {
        "label": label,
        "value": value,
        "confidence": round(float(confidence), 3),
        "status": status,
    }


def recognize(frame: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    prepared = phosphor_binary(frame)
    engine_ready = tesseract_available()
    aliases = config.get("state_aliases", {})

    page_text = ocr_page(prepared) if engine_ready else ""
    extracted = extract_from_page(page_text, aliases) if page_text else {}

    fields: dict[str, dict[str, Any]] = {}
    for roi in config.get("rois", []):
        name = roi["name"]
        label = roi.get("label", name)
        kind = roi.get("type", "text")
        value = None
        confidence = 0.0
        status = "ocr_unavailable" if not engine_ready else "review_required"

        if engine_ready:
            patch = crop_roi(prepared, roi["rect"])
            text, confidence = ocr_best(patch, kind, roi.get("psm", 7))
            cleaned = clean_value(text, kind) if text else ""
            if cleaned and not looks_like_garbage(cleaned, kind) and confidence >= 0.5:
                value = cleaned
                status = "ok"

        page_hit = extracted.get(name)
        if page_hit and page_hit.get("value"):
            page_conf = float(page_hit.get("confidence") or 0)
            if status != "ok" or page_conf >= confidence:
                value = page_hit["value"]
                confidence = max(confidence, page_conf)
                status = page_hit.get("status", "ok")

        if name == "state" and value:
            state_name, state_word, state_score = classify_state(value, aliases)
            if state_word:
                value = state_word
                confidence = max(confidence, state_score)
                status = "ok"
            elif looks_like_garbage(value, "state"):
                value = None
                status = "review_required"

        if value and looks_like_garbage(str(value), kind) and name not in extracted:
            value = None
            status = "review_required"

        fields[name] = _field_payload(label, value, confidence, status)

    state_text = fields.get("state", {}).get("value") or page_text
    state, _, _ = classify_state(state_text, aliases)
    return {
        "fields": fields,
        "state": state,
        "processed": prepared,
        "page_text": page_text,
    }
