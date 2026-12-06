"""The artefacts must be written atomically, and under a name PyAV can still open.

PyAV picks the muxer from the file suffix. Writing through "video.mp4.part" therefore raised
"Could not determine output format" *after* a full 294-frame decode, which threw away half an
hour of DCU time on 2026-12-07. This pins the invariant: the temp name keeps the real suffix,
the final file is renamed into place, and meta.json (the completion marker) is written last.
"""
import importlib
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


class _Torch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.cuda = types.SimpleNamespace(empty_cache=lambda: None, ipc_collect=lambda: None)


class _Px:
    """Stands in for the [1,3,T,H,W] frame tensor."""

    def permute(self, *a):
        return self

    def cpu(self):
        return self


class ArtifactTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = importlib.import_module("tela_rocm.server")
        self.addCleanup(setattr, self.server, "OUT", self.server.OUT)
        self.server.OUT = Path(self.tmp.name)

    def _run_once(self, job):
        paths = {}

        class _Render:
            def render(self, *a, **k):
                return _Px(), None

        render_mod = types.ModuleType("tela_rocm.render")

        def save_mp4(px, path, fps=24):
            paths["video"] = path
            Path(path).write_bytes(b"mp4")

        def save_wav(wave, path, sample_rate=32000):
            paths["audio"] = path
            Path(path).write_bytes(b"wav")

        render_mod.save_mp4 = save_mp4
        render_mod.save_wav = save_wav

        class _Queue:
            calls = 0

            def get(self):
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt
                return job

            def task_done(self):
                pass

        self.server._state["renderer"] = _Render()
        with mock.patch.object(self.server, "QUEUE", _Queue()), \
             mock.patch.object(self.server, "get_renderer", return_value=_Render()), \
             mock.patch.dict(sys.modules, {"tela_rocm.render": render_mod, "torch": _Torch()}):
            with self.assertRaises(KeyboardInterrupt):
                self.server.worker()
        return paths

    def test_temp_video_name_keeps_the_mp4_suffix(self):
        job = self.server.Job({"prompt": "x", "frames": 124})
        job.id = "job1"
        paths = self._run_once(job)
        self.assertTrue(paths["video"].endswith(".mp4"),
                        "PyAV infers the muxer from the suffix; got %r" % paths["video"])
        self.assertFalse(paths["video"].endswith(".mp4.part"))
        d = self.server.OUT / "job1"
        self.assertTrue((d / "video.mp4").exists(), "the temp file must be renamed into place")
        self.assertTrue((d / "meta.json").exists(), "meta.json marks the job finished")
        self.assertEqual([p.name for p in d.glob("*.part.*")], [])


if __name__ == "__main__":
    unittest.main()
