"""Regression tests for the content-addressed job ids in server.py.

A 311-frame i2v is ~35 minutes of DCU time. Before the ids were derived from the request,
a gateway restart in the middle of a shot discarded the finished clip and started over:
that is exactly what happened on 2026-12-07 01:41 (job 0fa0d0bf81764387 finished, the
gateway was restarted at 01:49, the same shot was re-rendered at 01:54).

These run on a CPU box with fastapi/pydantic stubbed, like test_server_unload.py.
"""
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub_web_deps():
    try:
        import fastapi  # noqa: F401
        return
    except ImportError:
        pass

    class _App:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: (lambda fn: fn)

    class _HTTPException(Exception):
        def __init__(self, status_code=500, detail=""):
            super().__init__(detail)
            self.status_code = status_code

    fastapi = types.ModuleType("fastapi")
    fastapi.FastAPI = _App
    fastapi.File = lambda *a, **k: None
    fastapi.Form = lambda *a, **k: None
    fastapi.UploadFile = object
    fastapi.HTTPException = _HTTPException
    sys.modules["fastapi"] = fastapi

    pydantic = types.ModuleType("pydantic")

    class _BaseModel:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

        def model_dump(self):
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    pydantic.BaseModel = _BaseModel
    sys.modules["pydantic"] = pydantic

    responses = types.ModuleType("fastapi.responses")
    responses.FileResponse = object
    fastapi.responses = responses
    sys.modules["fastapi.responses"] = responses


_stub_web_deps()


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = importlib.import_module("tela_rocm.server")
        self.addCleanup(setattr, self.server, "OUT", self.server.OUT)
        self.server.OUT = Path(self.tmp.name)
        self.server.JOBS.clear()
        while not self.server.QUEUE.empty():
            self.server.QUEUE.get_nowait()

    def _finished(self, vid, body):
        d = self.server.OUT / vid
        d.mkdir(parents=True, exist_ok=True)
        (d / "condition.png").write_bytes(b"png")
        (d / "video.mp4").write_bytes(b"mp4")
        (d / "audio.wav").write_bytes(b"wav")
        (d / "meta.json").write_text(json.dumps({"id": vid, "request": body}))

    def test_id_is_a_function_of_the_request(self):
        a = self.server.content_id({"prompt": "x", "frames": 124, "seed": 1}, b"img")
        b = self.server.content_id({"prompt": "x", "frames": 124, "seed": 1}, b"img")
        c = self.server.content_id({"prompt": "x", "frames": 124, "seed": 2}, b"img")
        d = self.server.content_id({"prompt": "x", "frames": 124, "seed": 1}, b"other")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c, "the seed must be part of the id")
        self.assertNotEqual(a, d, "the conditioning image must be part of the id")

    def test_render_tag_changes_the_id(self):
        """A decode-path change must not resurrect clips made by the old path."""
        a = self.server.content_id({"prompt": "x"}, b"img")
        b = self.server.content_id({"prompt": "x"}, b"img", "tiled-vae-2")
        self.assertNotEqual(a, b)

    def test_reposting_a_finished_job_returns_it_without_rendering(self):
        """The 01:41 regression: after a restart the clip is on disk; do not re-render it."""
        body = {"prompt": "snow", "width": 512, "height": 768, "frames": 311,
                "seed": 7, "steps": 6, "audio": True}
        vid = self.server.content_id(body, b"png")
        self._finished(vid, body)
        self.server.JOBS.clear()          # simulate the restart

        out = self.server.submit(vid, body, b"png")
        self.assertEqual(out["status"], "done")
        self.assertTrue(out.get("cached"))
        self.assertEqual(self.server.QUEUE.qsize(), 0, "a cached hit must not queue a render")

    def test_status_survives_a_restart(self):
        body = {"prompt": "snow", "frames": 124}
        vid = self.server.content_id(body, b"")
        self._finished(vid, body)
        self.server.JOBS.clear()

        st = self.server.status(vid)
        self.assertEqual(st["status"], "done")
        self.assertIn("video", st["files"])

    def test_resubmitting_a_live_job_attaches(self):
        out = self.server.submit("abc123", {"prompt": "x"})
        self.assertEqual(out["status"], "queued")
        again = self.server.submit("abc123", {"prompt": "x"})
        self.assertTrue(again.get("attached"))
        self.assertEqual(self.server.QUEUE.qsize(), 1, "must not duplicate a queued job")

    def test_an_errored_job_is_retried_not_attached(self):
        """The id is a function of the request, so attaching to an errored job would pin every
        retry to that failure until the process restarts. Retry must re-queue it."""
        body = {"prompt": "snow", "frames": 124}
        vid = self.server.content_id(body, b"")
        first = self.server.submit(vid, body)
        self.assertEqual(first["status"], "queued")
        job = self.server.JOBS[vid]
        while not self.server.QUEUE.empty():
            self.server.QUEUE.get_nowait()
        job.status, job.error = "error", "OOM"

        again = self.server.submit(vid, body)
        self.assertEqual(again["status"], "queued")
        self.assertTrue(again.get("retried"))
        self.assertIsNone(job.error)
        self.assertEqual(self.server.QUEUE.qsize(), 1, "the retry must be queued again")

    def test_a_video_without_meta_is_not_a_finished_job(self):
        """A crash mid-write leaves video.mp4; meta.json is written last and is the marker."""
        vid = "deadbeefdeadbeef"
        d = self.server.OUT / vid
        d.mkdir(parents=True, exist_ok=True)
        (d / "video.mp4").write_bytes(b"trunc")
        self.assertIsNone(self.server.job_from_disk(vid))


if __name__ == "__main__":
    unittest.main()
