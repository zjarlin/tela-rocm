"""Minimal job-based HTTP front end for the torch/ROCm H3 renderer.

  POST /v1/videos        {"prompt": ..., "width":512, "height":768, "frames":124, "seed":0, "steps":6}
                         -> {"id": "...", "status": "queued"}
  POST /v1/videos/i2v    multipart: image=<png>, prompt=..., width/height/frames/seed/steps

Both POSTs are content-addressed and therefore idempotent: the id is a hash of the request
(plus the conditioning image, plus ``render_tag``). Re-posting a request whose artefacts are
already on disk returns ``done`` immediately instead of re-rendering; re-posting one that is
still queued or running attaches to it instead of duplicating it. A gateway restart, or a
retry after a dropped connection, therefore costs no GPU time.
  GET  /v1/videos/{id}   -> {"id", "status", "progress", "files": {...}, "error": ...}
  GET  /v1/videos/{id}/video.mp4|audio.wav|meta.json
  DELETE /v1/videos/{id} drop the server-side artefacts
  DELETE /v1/videos      drop everything
  POST /v1/unload        free the GPU now (models reload lazily on the next job)
  GET  /health           -> {"ok": true, "loaded": bool, ...}

One worker thread owns the GPU (a model can only live on one device), so requests queue.
The renderer is dropped after TELA_IDLE_SECONDS without work, which is what keeps the DCU free
between episodes; the next request pays the ~2 min reload.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

OUT = Path(os.environ.get("TELA_OUT", "/mmh3/out/tela"))
OUT.mkdir(parents=True, exist_ok=True)
IDLE = float(os.environ.get("TELA_IDLE_SECONDS", "900"))
# Bump when a change in the decode/sampler path means the same request would produce a
# different clip; it participates in the content id so stale artefacts cannot be reused.
RECIPE = os.environ.get("TELA_RECIPE", "")

app = FastAPI(title="tela-rocm", version="0.1.0")
# the module is imported even when only the API is inspected, so torch/the models load lazily
_state = {"renderer": None, "lock": threading.Lock(), "last": time.time()}
# Guards the check-then-queue sequence in the create endpoints (they run in a threadpool).
_submit = threading.Lock()


def get_renderer():
    with _state["lock"]:
        if _state["renderer"] is None:
            from .render import Renderer
            _state["renderer"] = Renderer()
        _state["last"] = time.time()
        return _state["renderer"]


def unload():
    """Free the GPU. Only safe when nothing is queued or running.

    The flush runs even when there is no renderer: a job that died while loading (OOM,
    malformed request) leaves its blocks in the caching allocator, and without this the
    process never gets that VRAM back. ``had_renderer`` is captured before ``del`` because
    deleting the local name would make the later ``r is None`` read an unbound variable.
    """
    with _state["lock"]:
        r, _state["renderer"] = _state["renderer"], None
    had_renderer = r is not None
    if had_renderer:
        del r
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    except Exception:
        pass
    print("[tela] unloaded (idle)" if had_renderer else "[tela] cache flushed (no renderer)",
          flush=True)
    return had_renderer


def content_id(req: dict, blob: bytes, render_tag: str = "") -> str:
    """Address a job by what it renders, not by when it was asked for.

    A 311-frame shot takes ~35 min on this board, so a retry that silently starts over is the
    most expensive failure mode the gateway has. Hashing the request and the conditioning
    image makes the retry a no-op when the artefacts already exist.
    """
    h = hashlib.sha256()
    h.update(json.dumps({"req": req, "render_tag": render_tag, "recipe": RECIPE},
                        ensure_ascii=False, sort_keys=True).encode())
    h.update(b"\0")
    h.update(hashlib.sha256(blob).digest())
    return h.hexdigest()[:16]


def artifacts(vid: str) -> dict:
    d = OUT / vid
    files = {}
    for name, key in (("video.mp4", "video"), ("audio.wav", "audio"), ("meta.json", "meta")):
        if (d / name).exists():
            files[key] = f"/v1/videos/{vid}/{name}"
    return files


def job_from_disk(vid: str):
    """Rebuild a finished job after a restart: the artefacts outlive the process.

    ``meta.json`` is the completion marker because the worker writes it last; a crash
    mid-write leaves a video.mp4 that must not be mistaken for a finished render.
    """
    d = OUT / vid
    if not vid or "/" in vid or not (d / "meta.json").exists():
        return None
    req = {}
    try:
        req = json.loads((d / "meta.json").read_text()).get("request", {})
    except Exception:
        pass
    job = Job(req)
    job.id = vid
    job.status = "done"
    job.progress = job.total
    job.files = artifacts(vid)
    return job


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
    import torch
    while True:
        job = QUEUE.get()
        try:
            job.status = "running"
            _state["last"] = time.time()
            from .render import save_mp4, save_wav
            r = get_renderer()
            d = OUT / job.id
            d.mkdir(parents=True, exist_ok=True)

            def progress(i, n, sigma):
                job.progress = i
                job.total = n
                _state["last"] = time.time()

            image = None
            if job.req.get("image"):
                import numpy as np
                from PIL import Image
                arr = torch.from_numpy(np.asarray(Image.open(job.req["image"]).convert("RGB"))).float()
                image = arr.permute(2, 0, 1).unsqueeze(0) / 255.0
            px, wave = r.render(job.req["prompt"], job.req.get("width", 512), job.req.get("height", 768),
                                job.req.get("frames", 124), job.req.get("seed", 0),
                                job.req.get("steps", 6), audio=job.req.get("audio", True),
                                progress=progress, image=image)
            # PyAV infers the container from the suffix, so the temp file must still end in
            # .mp4 (a ".mp4.part" name raises "Could not determine output format" *after* the
            # decode, which is the worst possible moment to lose 35 minutes of work).
            mp4, tmp_mp4 = d / "video.mp4", d / "video.part.mp4"
            save_mp4(px.permute(0, 3, 1, 2).cpu(), str(tmp_mp4))
            tmp_mp4.replace(mp4)
            job.files["video"] = f"/v1/videos/{job.id}/video.mp4"
            if wave is not None:
                wav, tmp_wav = d / "audio.wav", d / "audio.part.wav"
                save_wav(wave, str(tmp_wav))
                tmp_wav.replace(wav)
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
            # A failed render can leave a partially built graph, the keyframe encoder's
            # weights and a fragmented allocator behind. Dropping only the job is not
            # enough: on this board a single OOM used to strand ~10 GiB, so every later
            # job died too. Drop the renderer and flush the cache so the next request
            # starts from a clean board (it pays the ~2 min reload, nothing more).
            try:
                unload()
            except Exception:
                traceback.print_exc()
        finally:
            _state["last"] = time.time()
            QUEUE.task_done()


def janitor():
    while True:
        time.sleep(15)
        if QUEUE.qsize() or any(j.status in ("queued", "running") for j in JOBS.values()):
            continue
        if _state["renderer"] is not None and time.time() - _state["last"] > IDLE:
            try:
                unload()
            except Exception:
                traceback.print_exc()


@app.on_event("startup")
def start_threads():
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()


@app.get("/health")
def health():
    # ``busy`` is what an outer supervisor needs: a render can run for 35 minutes with no
    # HTTP traffic at all (the caller only polls every 5 s, and those polls die with the
    # tunnel), so "no recent request" must never be mistaken for "no work". mmh3d used to
    # stop this container on a 20-minute idle timer while a shot was still decoding.
    running = sum(1 for j in JOBS.values() if j.status == "running")
    return {"ok": True, "loaded": _state["renderer"] is not None,
            "idle_seconds": round(time.time() - _state["last"], 1),
            "queued": QUEUE.qsize(), "running": running,
            "busy": bool(QUEUE.qsize() or running), "jobs": len(JOBS)}


@app.post("/v1/unload")
def unload_now():
    if QUEUE.qsize() or any(j.status in ("queued", "running") for j in JOBS.values()):
        raise HTTPException(409, "busy")
    return {"unloaded": unload()}


def submit(job_id: str, body: dict, blob: bytes = b""):
    """Attach to a known job, revive a finished one from disk, or queue a new render.

    A job that ended in ``error`` is *re-queued* rather than attached to: its id is a pure
    function of the request, so attaching would pin every retry to the old failure for the
    life of the process (only a restart cleared it). That made "retry the shot" impossible
    on the caller side, which is the whole point of content-addressed ids.
    """
    job = JOBS.get(job_id)
    if job is not None and job.status != "error":
        return {"id": job_id, "status": job.status, "attached": True}
    if job is not None:
        job.status, job.error, job.progress, job.files = "queued", None, 0, {}
        job.total, job.t0 = int(job.req.get("steps", 6)), time.time()
        QUEUE.put(job)
        return {"id": job_id, "status": "queued", "retried": True}
    done = job_from_disk(job_id)
    if done is not None:
        JOBS[job_id] = done
        return {"id": job_id, "status": done.status, "cached": True}
    if blob:
        d = OUT / job_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "condition.png").write_bytes(blob)
        body = dict(body, image=str(d / "condition.png"))
    job = Job(body)
    job.id = job_id
    JOBS[job.id] = job
    QUEUE.put(job)
    return {"id": job.id, "status": job.status}


@app.post("/v1/videos")
def create(req: VideoRequest, render_tag: str = ""):  # query param, not a form field
    body = req.model_dump()
    job_id = content_id(body, b"", render_tag)
    with _submit:
        return submit(job_id, body)


@app.post("/v1/videos/i2v")
def create_i2v(image: UploadFile = File(...), prompt: str = Form(...), width: int = Form(512),
               height: int = Form(768), frames: int = Form(124), seed: int = Form(0),
               steps: int = Form(6), audio: bool = Form(True), render_tag: str = Form("")):
    """First-frame conditioning: same job model, the PNG is stored beside the job's artefacts."""
    blob = image.file.read()
    body = {"prompt": prompt, "width": width, "height": height, "frames": frames,
            "seed": seed, "steps": steps, "audio": audio}
    job_id = content_id(body, blob, render_tag)
    with _submit:
        return submit(job_id, dict(body, render_tag=render_tag), blob)


@app.get("/v1/videos/{vid}")
def status(vid: str):
    # The artefacts are the durable record; JOBS is just the in-process view of them.
    job = JOBS.get(vid) or job_from_disk(vid)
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
    """Drop the server-side artefacts (the caller may already have downloaded them). Idempotent."""
    import shutil
    job = JOBS.pop(vid, None)
    d = OUT / vid
    existed = d.exists()
    if existed:
        shutil.rmtree(d, ignore_errors=True)
    if job is None and not existed:
        raise HTTPException(404, "unknown job")
    return {"deleted": vid, "job": job is not None}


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
