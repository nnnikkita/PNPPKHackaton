import csv
import io
import json
import shutil
import sqlite3
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from .vision import recognize, tesseract_available

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
EVIDENCE = DATA / "evidence"
DB = DATA / "pu13.sqlite"
LEGACY_DB = BASE.parent / "data" / "pu13.json"
LEGACY_EVIDENCE = BASE.parent / "data" / "evidence"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DATA.mkdir(exist_ok=True)
EVIDENCE.mkdir(exist_ok=True)

app = FastAPI(title="PU-13 Vision API", version="0.1.0")

STATE_LABELS = {
    "waiting": "ОЖИДАНИЕ",
    "alignment": "ВЫСТАВКА",
    "navigation": "НАВИГАЦИЯ",
}


def decode_image_bytes(raw: bytes):
    """Decode image bytes in-memory. Avoids OpenCV Unicode path failures on Windows."""
    if not raw:
        return None
    array = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def write_evidence(path: Path, frame) -> bool:
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS cycles (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT,
                status TEXT NOT NULL,
                frames_processed INTEGER NOT NULL,
                duration_seconds REAL NOT NULL,
                recognition_ratio REAL NOT NULL,
                warnings_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cycle_id TEXT NOT NULL REFERENCES cycles(id),
                timestamp TEXT NOT NULL,
                event TEXT NOT NULL,
                message TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cycle_id TEXT NOT NULL REFERENCES cycles(id),
                position INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                source TEXT,
                media_time_seconds REAL,
                state TEXT,
                evidence TEXT
            );
            CREATE TABLE IF NOT EXISTS fields (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL REFERENCES frames(id),
                name TEXT NOT NULL,
                label TEXT,
                value TEXT,
                confidence REAL,
                status TEXT
            );
            """
        )


def save_cycle(cycle: dict) -> None:
    with connect() as connection:
        connection.execute(
            """
            INSERT INTO cycles (
                id, created_at, filename, status, frames_processed,
                duration_seconds, recognition_ratio, warnings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cycle["id"],
                cycle["created_at"],
                cycle.get("filename"),
                cycle["status"],
                cycle["frames_processed"],
                cycle["duration_seconds"],
                cycle["recognition_ratio"],
                json.dumps(cycle.get("warnings") or [], ensure_ascii=False),
            ),
        )
        for event in cycle.get("events") or []:
            connection.execute(
                "INSERT INTO events (cycle_id, timestamp, event, message) VALUES (?, ?, ?, ?)",
                (cycle["id"], event["timestamp"], event["event"], event["message"]),
            )
        for position, row in enumerate(cycle.get("results") or []):
            cursor = connection.execute(
                """
                INSERT INTO frames (
                    cycle_id, position, timestamp, source, media_time_seconds, state, evidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cycle["id"],
                    position,
                    row["timestamp"],
                    row.get("source"),
                    row.get("media_time_seconds"),
                    row.get("state"),
                    row.get("evidence"),
                ),
            )
            frame_id = cursor.lastrowid
            for name, field in (row.get("fields") or {}).items():
                connection.execute(
                    """
                    INSERT INTO fields (frame_id, name, label, value, confidence, status)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frame_id,
                        name,
                        field.get("label"),
                        field.get("value"),
                        field.get("confidence"),
                        field.get("status"),
                    ),
                )


def migrate_legacy() -> None:
    if not LEGACY_DB.is_file():
        return
    with connect() as connection:
        existing = connection.execute("SELECT COUNT(*) AS n FROM cycles").fetchone()["n"]
    if existing:
        return
    try:
        payload = json.loads(LEGACY_DB.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    for cycle in payload.get("cycles") or []:
        cycle.setdefault("warnings", [])
        cycle.setdefault("events", [])
        cycle.setdefault("results", [])
        cycle.setdefault("duration_seconds", 0)
        cycle.setdefault("recognition_ratio", 0)
        cycle.setdefault("frames_processed", len(cycle["results"]))
        try:
            save_cycle(cycle)
        except sqlite3.Error:
            continue


def cycle_from_row(connection: sqlite3.Connection, row: sqlite3.Row) -> dict:
    events = [
        {"timestamp": item["timestamp"], "event": item["event"], "message": item["message"]}
        for item in connection.execute(
            "SELECT timestamp, event, message FROM events WHERE cycle_id = ? ORDER BY id",
            (row["id"],),
        )
    ]
    results = []
    frames = connection.execute(
        """
        SELECT id, timestamp, source, media_time_seconds, state, evidence
        FROM frames WHERE cycle_id = ? ORDER BY position, id
        """,
        (row["id"],),
    )
    for frame in frames:
        fields = {}
        for field in connection.execute(
            "SELECT name, label, value, confidence, status FROM fields WHERE frame_id = ? ORDER BY id",
            (frame["id"],),
        ):
            fields[field["name"]] = {
                "label": field["label"],
                "value": field["value"],
                "confidence": field["confidence"],
                "status": field["status"],
            }
        results.append({
            "timestamp": frame["timestamp"],
            "source": frame["source"],
            "media_time_seconds": frame["media_time_seconds"],
            "state": frame["state"],
            "fields": fields,
            "evidence": frame["evidence"],
        })
    try:
        warnings = json.loads(row["warnings_json"] or "[]")
    except json.JSONDecodeError:
        warnings = []
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "filename": row["filename"],
        "status": row["status"],
        "frames_processed": row["frames_processed"],
        "duration_seconds": row["duration_seconds"],
        "recognition_ratio": row["recognition_ratio"],
        "warnings": warnings,
        "events": events,
        "results": results,
    }


def load_cycles() -> list[dict]:
    with connect() as connection:
        rows = connection.execute("SELECT * FROM cycles ORDER BY created_at DESC").fetchall()
        return [cycle_from_row(connection, row) for row in rows]


def load_cycle(cycle_id: str) -> dict | None:
    with connect() as connection:
        row = connection.execute("SELECT * FROM cycles WHERE id = ?", (cycle_id,)).fetchone()
        if row is None:
            return None
        return cycle_from_row(connection, row)


def resolve_config(config_name: str) -> dict:
    if Path(config_name).name != config_name or not config_name.endswith(".json"):
        raise HTTPException(400, "Unknown configuration")
    cfg_path = BASE / "configs" / config_name
    if not cfg_path.is_file():
        raise HTTPException(400, "Unknown configuration")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Invalid configuration") from exc
    if not isinstance(cfg, dict):
        raise HTTPException(400, "Invalid configuration")
    return cfg


def sample_every(cfg: dict) -> int:
    raw = (cfg.get("cycle") or {}).get("sample_every_n_frames", 5)
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 5


def alignment_timeout(cfg: dict) -> float:
    raw = (cfg.get("cycle") or {}).get("alignment_timeout_seconds", 600)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 600.0


def evidence_file(filename: str) -> Path:
    safe_name = Path(filename).name
    current = EVIDENCE / safe_name
    if current.is_file():
        return current
    return LEGACY_EVIDENCE / safe_name


init_db()
migrate_legacy()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "PU-13 Vision API",
        "ocr": tesseract_available(),
        "database": str(DB),
    }


@app.get("/api/configs")
def configs():
    items = []
    for path in sorted((BASE / "configs").glob("*.json")):
        title = path.stem
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("name"):
                title = str(payload["name"])
        except (OSError, json.JSONDecodeError):
            continue
        items.append({"name": path.name, "title": title})
    return items


@app.post("/api/process")
async def process(file: UploadFile = File(...), config_name: str = "pu13_default.json"):
    cfg = resolve_config(config_name)
    suffix = Path(file.filename or "").suffix.lower()
    raw = await file.read()
    tmpdir = Path(tempfile.mkdtemp(prefix="pu13_"))
    source_frames = []
    try:
        if suffix in IMAGE_SUFFIXES:
            frame = decode_image_bytes(raw)
            if frame is None:
                raise HTTPException(400, "Image could not be decoded.")
            source_frames.append((Path(file.filename or "image").name, frame, None))
        elif suffix == ".zip":
            src = tmpdir / "upload.zip"
            src.write_bytes(raw)
            try:
                archive = zipfile.ZipFile(src)
            except zipfile.BadZipFile as exc:
                raise HTTPException(400, "ZIP archive is unreadable.") from exc
            with archive:
                for name in archive.namelist():
                    if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                        continue
                    frame = decode_image_bytes(archive.read(name))
                    source_frames.append((name, frame, None))
            source_frames.sort(key=lambda item: item[0])
            if source_frames and all(frame is None for _, frame, _ in source_frames):
                raise HTTPException(400, "Images inside ZIP could not be decoded.")
        elif suffix in VIDEO_SUFFIXES:
            # ASCII-only temp name: OpenCV VideoCapture also breaks on Unicode paths.
            src = tmpdir / f"upload{suffix}"
            src.write_bytes(raw)
            every = sample_every(cfg)
            capture = cv2.VideoCapture(str(src))
            if not capture.isOpened():
                raise HTTPException(
                    400,
                    "Cannot open media. Use PNG/JPG, MP4/AVI/MOV, or ZIP of images.",
                )
            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % every == 0:
                    source_frames.append((f"frame_{index:08d}", frame, index / fps))
                index += 1
            capture.release()
        else:
            raise HTTPException(
                400,
                "Unsupported file type. Use PNG/JPG, MP4/AVI/MOV, or ZIP of images.",
            )
        if not source_frames or all(frame is None for _, frame, _ in source_frames):
            raise HTTPException(400, "No readable frames found.")

        cycle_id = str(uuid.uuid4())[:8]
        results, events = [], []
        started = time.time()
        alignment_open = False
        alignment_started_at = None
        saw_alignment = False
        has_media_time = False
        previous_state = None
        timeout_s = alignment_timeout(cfg)
        terminal = "incomplete"
        warnings = []
        if not tesseract_available():
            warnings.append(
                "Tesseract не установлен: значения полей не распознаны, статус ocr_unavailable."
            )

        for name, frame, media_time in source_frames:
            if frame is None:
                continue
            if media_time is not None:
                has_media_time = True
            result = recognize(frame, cfg)
            now = utc_now()
            state = result["state"]

            if (
                alignment_open
                and alignment_started_at is not None
                and media_time is not None
                and float(media_time) - alignment_started_at > timeout_s
            ):
                events.append({
                    "timestamp": now,
                    "event": "alignment_timeout",
                    "message": "Превышено допустимое время гирокомпасирования",
                })
                terminal = "timeout"
                alignment_open = False
                alignment_started_at = None

            if state != "unknown" and state != previous_state:
                if previous_state is not None:
                    from_label = STATE_LABELS.get(previous_state, previous_state)
                    to_label = STATE_LABELS.get(state, state)
                    events.append({
                        "timestamp": now,
                        "event": "state_changed",
                        "message": f"Переход {from_label} → {to_label}",
                        "from_state": previous_state,
                        "to_state": state,
                    })
                    if state == "navigation" and previous_state in {"waiting", "alignment"}:
                        terminal = "passed"
                        alignment_open = False
                        alignment_started_at = None
                else:
                    events.append({
                        "timestamp": now,
                        "event": "state_detected",
                        "message": f"Обнаружено состояние {STATE_LABELS.get(state, state)}",
                        "to_state": state,
                    })

                if state == "alignment":
                    alignment_open = True
                    alignment_started_at = (
                        float(media_time) if media_time is not None else None
                    )
                    saw_alignment = True
                previous_state = state

            evidence_name = f"{cycle_id}_{len(results):05d}.jpg"
            if not write_evidence(EVIDENCE / evidence_name, frame):
                continue
            results.append({
                "timestamp": now,
                "source": name,
                "media_time_seconds": media_time,
                "state": state,
                "fields": result["fields"],
                "evidence": evidence_name,
            })
        if not results:
            raise HTTPException(400, "Frames could not be decoded.")
        if saw_alignment and not has_media_time:
            warnings.append(
                "У кадров нет меток времени, поэтому таймаут гирокомпасирования не проверялся."
            )
        duration = round(time.time() - started, 3)
        recognized = sum(1 for row in results for field in row["fields"].values() if field["status"] == "ok")
        total = sum(len(row["fields"]) for row in results)
        cycle = {
            "id": cycle_id,
            "created_at": utc_now(),
            "filename": file.filename,
            "status": terminal,
            "frames_processed": len(results),
            "duration_seconds": duration,
            "recognition_ratio": round(recognized / total, 3) if total else 0,
            "warnings": warnings,
            "events": events,
            "results": results,
        }
        save_cycle(cycle)
        return cycle
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@app.get("/api/cycles")
def cycles():
    return [
        {
            "id": cycle["id"],
            "created_at": cycle["created_at"],
            "filename": cycle["filename"],
            "status": cycle["status"],
            "frames_processed": cycle["frames_processed"],
            "recognition_ratio": cycle["recognition_ratio"],
        }
        for cycle in load_cycles()
    ]


@app.get("/api/cycles/{cycle_id}")
def get_cycle(cycle_id: str):
    cycle = load_cycle(cycle_id)
    if cycle is None:
        raise HTTPException(404, "Cycle not found")
    return cycle


@app.get("/api/cycles/{cycle_id}/csv")
def export_csv(cycle_id: str):
    cycle = load_cycle(cycle_id)
    if cycle is None:
        raise HTTPException(404, "Cycle not found")
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow([
        "cycle_id", "timestamp", "source", "media_time_seconds", "state",
        "field", "value", "confidence", "verdict", "evidence",
    ])
    for row in cycle["results"]:
        for key, field in row["fields"].items():
            writer.writerow([
                cycle_id, row["timestamp"], row["source"], row["media_time_seconds"], row["state"],
                key, field["value"], field["confidence"], field["status"], row["evidence"],
            ])
    data = ("\ufeff" + buffer.getvalue()).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="pu13_{cycle_id}.csv"'},
    )


@app.get("/api/evidence/{filename}")
def evidence(filename: str):
    path = evidence_file(filename)
    if not path.is_file():
        raise HTTPException(404, "Evidence not found")
    return FileResponse(path, media_type="image/jpeg")
