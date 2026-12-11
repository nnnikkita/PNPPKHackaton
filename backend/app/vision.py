import cv2
import numpy as np
import re
import shutil
import subprocess
from typing import Any

def normalize_display(frame: np.ndarray) -> np.ndarray:
    """Prepare a monochrome display crop/frame for OCR."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    # Green phosphor displays are bright; adaptive threshold tolerates uneven lighting.
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, -8
    )

def crop_roi(image: np.ndarray, rect: list[float]) -> np.ndarray:
    h, w = image.shape[:2]
    x, y, rw, rh = rect
    x1, y1 = int(max(0, x) * w), int(max(0, y) * h)
    x2, y2 = int(min(1, x + rw) * w), int(min(1, y + rh) * h)
    return image[y1:max(y1+1,y2), x1:max(x1+1,x2)]

def ocr_text(image: np.ndarray, psm: int = 7, whitelist: str | None = None) -> tuple[str, float]:
    """Tesseract OCR adapter. Returns empty/zero confidence when unavailable."""
    if not shutil.which("tesseract"):
        return "", 0.0
    import tempfile, os
    from PIL import Image
    proc_img = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    proc_img = cv2.copyMakeBorder(proc_img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    try:
        Image.fromarray(proc_img).save(path)
        cmd = ["tesseract", path, "stdout", "-l", "eng+rus", "--psm", str(psm), "tsv"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        rows = out.stdout.splitlines()[1:]
        words, confs = [], []
        for row in rows:
            cols = row.split("\t")
            if len(cols) >= 12 and cols[11].strip():
                words.append(cols[11].strip())
                try:
                    c = float(cols[10])
                    if c >= 0: confs.append(c / 100.0)
                except ValueError:
                    pass
        return " ".join(words).strip(), (sum(confs)/len(confs) if confs else 0.0)
    except Exception:
        return "", 0.0
    finally:
        try: os.unlink(path)
        except OSError: pass

def clean_value(text: str, kind: str) -> str:
    value = re.sub(r"\s+", " ", text).strip()
    if kind in {"number", "angle", "coordinate", "time"}:
        value = value.replace("O", "0").replace("О", "0").replace("З", "3")
    return value

def classify_state(text: str, aliases: dict[str, list[str]]) -> str:
    t = text.upper().replace(" ", "")
    for state, words in aliases.items():
        if any(w.upper().replace(" ", "") in t for w in words):
            return state
    return "unknown"

def recognize(frame: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    prepared = normalize_display(frame)
    fields = {}
    for roi in config.get("rois", []):
        patch = crop_roi(prepared, roi["rect"])
        text, confidence = ocr_text(patch, roi.get("psm", 7))
        value = clean_value(text, roi.get("type", "text"))
        fields[roi["name"]] = {
            "label": roi.get("label", roi["name"]),
            "value": value or None,
            "confidence": round(confidence, 3),
            "status": "ok" if value and confidence >= 0.55 else "review_required",
        }
    state_text = fields.get("state", {}).get("value") or ""
    state = classify_state(state_text, config.get("state_aliases", {}))
    return {"fields": fields, "state": state, "processed": prepared}
