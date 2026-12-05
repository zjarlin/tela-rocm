"""Minimal job-based HTTP front end for the torch/ROCm H3 renderer.

  POST /v1/videos        {"prompt": ..., "width":512, "height":768, "frames":124, "seed":0, "steps":6}
                         -> {"id": "...", "status": "queued"}
  GET  /v1/videos/{id}   -> {"id", "status", "progress", "files": {...}, "error": ...}
  GET  /v1/videos/{id}/video.mp4|audio.wav   the finished artefacts
  GET  /health           -> {"ok": true, "loaded": bool}

A single worker thread owns the GPU (the model can only live on one device), so requests queue.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

OUT = Path(os.environ.get("TELA_OUT", "/mmh3/out/tela"))
OUT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="tela-rocm", version="0.1.0")
# the module is imported even when only the API is inspected, so torch/the models load lazily
_state = {"renderer": None, "lock": threading.Lock()}


def get_renderer():
    with _state["lock"]:
        if _state["renderer"] is None:
            from .render import Renderer
            _state["renderer"] = Renderer()
        return _state["renderer"]


class Job:
    def __init__(self, req: dict):
        self.id = uuid.uuid4().hex[:16]
        self.req = req
        self.status = "queued"
        self.progress = 0
        self.total = int(req.get("steps", 6))
        self.error = None
        self.files = {}
        self.t0 = time.time()


JOBS: dict[str, Job] = {}
QUEUE: "queue.Queue[Job]" = queue.Queue()


class VideoRequest(BaseModel):
    prompt: str
    width: int = 512
    height: int = 768
    frames: int = 124
    seed: int = 0
    steps: int = 6
    audio: bool = True


def worker():
    while True:
        job = QUEUE.get()
        try:
            job.status = "running"
            from .render import save_mp4, save_wav
            r = get_renderer()
            d = OUT / job.id
            d.mkdir(parents=True, exist_ok=True)

            def progress(i, n, sigma):
                job.progress = i
                job.total = n

            px, wave = r.render(job.req["prompt"], job.req.get("width", 512), job.req.get("height", 768),
                                job.req.get("frames", 124), job.req.get("seed", 0),
                                job.req.get("steps", 6), audio=job.req.get("audio", True),
                                progress=progress)
            mp4 = d / "video.mp4"
            save_mp4(px.permute(0, 3, 1, 2).cpu(), str(mp4))
            job.files["video"] = f"/v1/videos/{job.id}/video.mp4"
            if wave is not None:
                wav = d / "audio.wav"
                save_wav(wave, str(wav))
                job.files["audio"] = f"/v1/videos/{job.id}/audio.wav"
            job.files["meta"] = f"/v1/videos/{job.id}/meta.json"
            (d / "meta.json").write_text(json.dumps({
                "id": job.id, "request": job.req, "seconds": round(time.time() - job.t0, 1),
            }, ensure_ascii=False, indent=2))
            job.status = "done"
        except Exception as exc:  # keep the worker alive; report through the job
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            QUEUE.task_done()


@app.on_event("startup")
def start_worker():
    threading.Thread(target=worker, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "loaded": _state["renderer"] is not None,
            "queued": QUEUE.qsize(), "jobs": len(JOBS)}


@app.post("/v1/videos")
def create(req: VideoRequest):
    job = Job(req.model_dump())
    JOBS[job.id] = job
    QUEUE.put(job)
    return {"id": job.id, "status": job.status}


@app.get("/v1/videos/{vid}")
def status(vid: str):
    job = JOBS.get(vid)
    if job is None:
        raise HTTPException(404, "unknown job")
    return {"id": job.id, "status": job.status, "progress": job.progress, "total": job.total,
            "files": job.files, "error": job.error, "elapsed": round(time.time() - job.t0, 1)}


@app.get("/v1/videos/{vid}/{name}")
def artifact(vid: str, name: str):
    if name not in ("video.mp4", "audio.wav", "meta.json"):
        raise HTTPException(404, "unknown artifact")
    p = OUT / vid / name
    if not p.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(str(p), filename=name)


@app.delete("/v1/videos/{vid}")
def delete(vid: str):
    """Drop the server-side artefacts (the caller may already have downloaded them)."""
    import shutil
    job = JOBS.pop(vid, None)
    d = OUT / vid
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    if job is None:
        raise HTTPException(404, "unknown job")
    return {"deleted": vid}


@app.delete("/v1/videos")
def delete_all():
    import shutil
    n = 0
    for d in OUT.iterdir():
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    JOBS.clear()
    return {"deleted": n}
