"""Regression tests for server.unload().

Run on a plain CPU box (fastapi/pydantic are stubbed): no GPU, no torch required.

Two bugs are pinned here, both on the path that matters after an OOM:

1. ``del r`` used to unbind the local name before the final ``if r is None`` read, so an
   unload() with a still-live renderer raised UnboundLocalError -> HTTP 500. (Observed on
   the DCU box on 2026-12-06 right after a 311-frame OOM.)
2. An older revision returned early when ``renderer is None`` and therefore never ran
   ``torch.cuda.empty_cache()`` -- the one case where the allocator really is holding the
   ~20 GiB left behind by a job that died while loading.
"""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub_web_deps():
    """Import server.py on a plain CPU box: fastapi/pydantic are transport-only here."""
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

from tela_rocm import server  # noqa: E402


class _FakeRenderer:
    pass


class _FakeTorch(types.ModuleType):
    """Stands in for torch so the test can observe empty_cache() regardless of hardware."""

    def __init__(self):
        super().__init__("torch")
        self.flushes = 0
        self.cuda = types.SimpleNamespace(
            empty_cache=self._flush,
            ipc_collect=lambda: None,
        )

    def _flush(self):
        self.flushes += 1


class UnloadTest(unittest.TestCase):
    def setUp(self):
        server._state["renderer"] = None
        self.torch = _FakeTorch()
        self._patch = mock.patch.dict(sys.modules, {"torch": self.torch})
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        server._state["renderer"] = None

    def test_unload_without_renderer_still_flushes_allocator(self):
        """The OOM path: nothing to drop, but the cache must still be flushed."""
        self.assertFalse(server.unload())
        self.assertEqual(self.torch.flushes, 1, "empty_cache must run even with no renderer")
        self.assertIsNone(server._state["renderer"])

    def test_unload_with_renderer_does_not_raise_and_reports_true(self):
        """Regression: 'del r' used to leave 'r' unbound -> UnboundLocalError -> HTTP 500."""
        server._state["renderer"] = _FakeRenderer()
        self.assertTrue(server.unload())
        self.assertIsNone(server._state["renderer"])
        self.assertEqual(self.torch.flushes, 1)

    def test_unload_is_idempotent(self):
        server._state["renderer"] = _FakeRenderer()
        self.assertTrue(server.unload())
        self.assertFalse(server.unload())
        self.assertEqual(self.torch.flushes, 2, "each call flushes, including the empty one")


if __name__ == "__main__":
    unittest.main()


class WorkerFailureTest(unittest.TestCase):
    """A failed job must drop the renderer and flush, or the next job inherits the OOM.

    This is the regression that cost hours on the DCU box: one OOM stranded ~10 GiB, and
    every later render died at the same allocation until the service was restarted.
    """

    def setUp(self):
        server._state["renderer"] = None
        self.torch = _FakeTorch()
        self._patch = mock.patch.dict(sys.modules, {"torch": self.torch})
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        server._state["renderer"] = None
        server._state["last"] = 0.0

    def test_failed_job_unloads_the_renderer(self):
        class _Render:
            def render(self, *a, **k):
                raise RuntimeError("HIP out of memory")

        class _Queue:
            calls = 0

            def get(self):
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt  # stop the infinite worker loop
                return server.Job({"prompt": "x", "frames": 124})

            def task_done(self):
                pass

        fake_render_mod = types.ModuleType("tela_rocm.render")
        fake_render_mod.save_mp4 = lambda *a, **k: None
        fake_render_mod.save_wav = lambda *a, **k: None

        server._state["renderer"] = _Render()
        with mock.patch.object(server, "QUEUE", _Queue()), \
             mock.patch.object(server, "get_renderer", return_value=_Render()), \
             mock.patch.dict(sys.modules, {"tela_rocm.render": fake_render_mod}):
            with self.assertRaises(KeyboardInterrupt):
                server.worker()

        self.assertIsNone(server._state["renderer"],
                          "a failed job must not keep the poisoned renderer")
        self.assertGreaterEqual(self.torch.flushes, 1,
                                "a failed job must flush the allocator it poisoned")


if __name__ == "__main__":
    unittest.main()


class HealthBusyTest(unittest.TestCase):
    """The outer supervisor (mmh3d) decides whether to stop this container from /health.

    A long render emits no HTTP responses for minutes at a time; if /health did not say
    "busy" the supervisor would treat the silence as idleness and stop the container in
    the middle of a 35-minute shot.
    """

    def setUp(self):
        import tela_rocm.server as s
        self.s = s
        self.saved = dict(self.s.JOBS), self.s.QUEUE
        self.s.JOBS = {}
        from queue import Queue
        self.s.QUEUE = Queue()

    def tearDown(self):
        self.s.JOBS, self.s.QUEUE = self.saved

    def _job(self, status):
        from types import SimpleNamespace
        return SimpleNamespace(status=status, id='x', req={}, total=1)

    def test_idle_reports_not_busy(self):
        h = self.s.health()
        self.assertFalse(h['busy'])
        self.assertEqual(h['running'], 0)

    def test_running_job_reports_busy(self):
        self.s.JOBS['a'] = self._job('running')
        h = self.s.health()
        self.assertTrue(h['busy'])
        self.assertEqual(h['running'], 1)

    def test_queued_job_reports_busy(self):
        self.s.QUEUE.put(self._job('queued'))
        h = self.s.health()
        self.assertTrue(h['busy'])
        self.assertEqual(h['queued'], 1)

    def test_finished_job_is_not_busy(self):
        self.s.JOBS['a'] = self._job('done')
        h = self.s.health()
        self.assertFalse(h['busy'])
        self.assertEqual(h['jobs'], 1)
