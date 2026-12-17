"""Unit tests for POST /v1/lora and GET /v1/lora endpoints."""
import http.client
import json
import queue
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Server, Service, StrataEngine, make_handler

ROOT = Path(__file__).resolve().parent.parent


class _FakeLoraStdin:
    def __init__(self, on_write):
        self._on_write = on_write
        self.writes: list[str] = []

    def write(self, data: str):
        self.writes.append(data)
        self._on_write(data)

    def flush(self):
        pass


class _FakeLoraProc:
    def __init__(self, on_write):
        self.stdin = _FakeLoraStdin(on_write)

    def poll(self):
        return None


def _make_fake_engine(*, batch: bool = False, reply: str = "LORAS 1 0.5\n"):
    eng = object.__new__(StrataEngine)
    eng.batch = 2 if batch else 0
    eng.ended = False
    eng.unloaded = False
    eng.info = {}
    eng.lines = queue.Queue()
    eng.wlock = threading.Lock()
    if batch:
        eng.ctl = threading.Lock()
        eng._ctl_held = False
        eng.CONTROL_WAIT_S = 5.0

    def _on_write(cmd: str):
        if cmd.startswith("LORA?") or cmd.startswith("LORA "):
            eng.lines.put(reply)

    eng.proc = _FakeLoraProc(_on_write)
    eng.alive = lambda: not eng.ended and not eng.unloaded
    eng._engine_died = lambda: RuntimeError("died")
    eng._silent = lambda msg: RuntimeError(msg)
    eng._raise_if_fatal_gpu = lambda _line: None
    return eng


class LoraTests(unittest.TestCase):
    def _start_http(self, engine, *, api_key: str = ""):
        svc = Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.api_key = api_key
        httpd = Server(("127.0.0.1", 0), make_handler(svc))
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        return httpd.server_address[1], svc

    def _post(self, port: int, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            hdrs = {"Content-Type": "application/json"}
            if headers:
                hdrs.update(headers)
            payload = json.dumps(body).encode("utf-8") if body is not None else b"{}"
            conn.request("POST", path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def _get(self, port: int, path: str):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def test_lora_get_returns_count_and_scales(self):
        eng = _make_fake_engine(batch=False, reply="LORAS 2 1 0.5\n")
        port, _ = self._start_http(eng)
        code, body = self._get(port, "/v1/lora")
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["count"], 2)
        self.assertEqual(body["scales"], [1.0, 0.5])

    def test_lora_post_set_success(self):
        eng = _make_fake_engine(batch=False, reply="LORA_OK 1 0.25\n")
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/lora", {"index": 1, "scale": 0.25})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["index"], 1)
        self.assertEqual(body["scale"], 0.25)

    def test_lora_post_busy_returns_409(self):
        eng = _make_fake_engine(batch=False, reply="ERR LORA busy\n")
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/lora", {"index": 0, "scale": 0.5})
        self.assertEqual(code, 409)
        self.assertEqual(body["error"]["type"], "busy")

    def test_lora_post_unsupported_engine_returns_unsupported(self):
        eng = _make_fake_engine(batch=False, reply="ERR expected: GEN ...\n")
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/lora", {"index": 0, "scale": 0.5})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "unsupported")

    def test_lora_post_invalid_scale_returns_422(self):
        eng = _make_fake_engine(batch=False)
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/lora", {"index": 0, "scale": 5})
        self.assertEqual(code, 422)
        self.assertEqual(body["error"]["type"], "invalid_request_error")

    def test_lora_post_wrong_content_type_returns_415(self):
        eng = _make_fake_engine(batch=False)
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/lora", {"index": 0, "scale": 0.5}, 
                                {"Content-Type": "text/plain"})
        self.assertEqual(code, 415)


if __name__ == "__main__":
    unittest.main()