import csv, io, json, os, shutil, tempfile, time, uuid, zipfile
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from .vision import recognize

BASE = Path(__file__).resolve().parents[1]
DATA = BASE.parent / "data"
EVIDENCE = DATA / "evidence"
DB = DATA / "pu13.json"
CONFIG = BASE / "configs" / "pu13_default.json"
DATA.mkdir(exist_ok=True); EVIDENCE.mkdir(exist_ok=True)
app = FastAPI(title="PU-13 Vision API", version="0.1.0")

def load_db():
    if DB.exists():
        try: return json.loads(DB.read_text(encoding="utf-8"))
        except Exception: pass
    return {"cycles":[]}

def save_db(db):
    DB.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")

def utc_now():
    return datetime.now(timezone.utc).isoformat()

@app.get("/health")
def health():
    return {"status":"ok","service":"PU-13 Vision API"}

@app.post("/api/process")
async def process(file: UploadFile = File(...), config_name: str = "pu13_default.json"):
    cfg_path = BASE / "configs" / config_name
    if not cfg_path.exists(): raise HTTPException(400, "Unknown configuration")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    suffix = Path(file.filename or "").suffix.lower()
    raw = await file.read()
    tmpdir = Path(tempfile.mkdtemp(prefix="pu13_"))
    source_frames = []
    try:
        src = tmpdir / (file.filename or "upload.bin")
        src.write_bytes(raw)
        if suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    if Path(n).suffix.lower() in {".png",".jpg",".jpeg"}:
                        target = tmpdir / Path(n).name
                        target.write_bytes(z.read(n))
                        source_frames.append((n, cv2.imread(str(target)), None))
            source_frames.sort(key=lambda x:x[0])
        else:
            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened(): raise HTTPException(400, "Cannot open video. Use MP4/AVI/MOV or ZIP of images.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok: break
                if idx % max(1, int(fps // 5)) == 0:
                    source_frames.append((f"frame_{idx:08d}", frame, idx / fps))
                idx += 1
            cap.release()
        if not source_frames: raise HTTPException(400, "No readable frames found.")
        cycle_id = str(uuid.uuid4())[:8]
        results, events = [], []
        start_ts = time.time()
        alignment_started = None
        terminal = "incomplete"
        for name, frame, media_time in source_frames:
            if frame is None: continue
            result = recognize(frame, cfg)
            now = utc_now()
            state = result["state"]
            if state == "alignment" and alignment_started is None:
                alignment_started = time.time()
                events.append({"timestamp":now,"event":"alignment_started","message":"Обнаружено состояние ВЫСТАВКА"})
            if state == "navigation" and alignment_started is not None:
                events.append({"timestamp":now,"event":"alignment_completed","message":"Обнаружен переход в НАВИГАЦИЮ"})
                terminal = "passed"
                alignment_started = None
            if alignment_started is not None and time.time() - alignment_started > cfg.get("cycle",{}).get("alignment_timeout_seconds",600):
                events.append({"timestamp":now,"event":"alignment_timeout","message":"Превышено допустимое время гирокомпасирования"})
                terminal = "timeout"
                alignment_started = None
            evidence_name = f"{cycle_id}_{len(results):05d}.jpg"
            cv2.imwrite(str(EVIDENCE / evidence_name), frame)
            fields = result["fields"]
            results.append({
                "timestamp":now, "source":name, "media_time_seconds":media_time,
                "state":state, "fields":fields, "evidence":evidence_name
            })
        if not results: raise HTTPException(400, "Frames could not be decoded.")
        duration = round(time.time()-start_ts, 3)
        recognized = sum(1 for r in results for f in r["fields"].values() if f["status"]=="ok")
        total = sum(len(r["fields"]) for r in results)
        cycle = {
            "id":cycle_id,"created_at":utc_now(),"filename":file.filename,
            "status":terminal,"frames_processed":len(results),"duration_seconds":duration,
            "recognition_ratio":round(recognized/total,3) if total else 0,
            "events":events,"results":results
        }
        db=load_db(); db["cycles"].insert(0,cycle); save_db(db)
        return cycle
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

@app.get("/api/cycles")
def cycles():
    return [{"id":c["id"],"created_at":c["created_at"],"filename":c["filename"],
             "status":c["status"],"frames_processed":c["frames_processed"],
             "recognition_ratio":c["recognition_ratio"]} for c in load_db()["cycles"]]

@app.get("/api/cycles/{cycle_id}")
def get_cycle(cycle_id: str):
    for c in load_db()["cycles"]:
        if c["id"] == cycle_id: return c
    raise HTTPException(404,"Cycle not found")

@app.get("/api/cycles/{cycle_id}/csv")
def export_csv(cycle_id: str):
    cycle = next((c for c in load_db()["cycles"] if c["id"]==cycle_id),None)
    if not cycle: raise HTTPException(404,"Cycle not found")
    buf=io.StringIO()
    w=csv.writer(buf, delimiter=";")
    w.writerow(["cycle_id","timestamp","source","media_time_seconds","state","field","value","confidence","verdict","evidence"])
    for row in cycle["results"]:
        for key, field in row["fields"].items():
            w.writerow([cycle_id,row["timestamp"],row["source"],row["media_time_seconds"],row["state"],
                        key,field["value"],field["confidence"],field["status"],row["evidence"]])
    data=("\ufeff"+buf.getvalue()).encode("utf-8")
    return StreamingResponse(io.BytesIO(data),media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition":f'attachment; filename="pu13_{cycle_id}.csv"'})

@app.get("/api/evidence/{filename}")
def evidence(filename: str):
    path=EVIDENCE / Path(filename).name
    if not path.exists(): raise HTTPException(404,"Evidence not found")
    return FileResponse(path,media_type="image/jpeg")
