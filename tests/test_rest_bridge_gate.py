"""The REST bridge asks readonly_gate before every tool call (fork, 2026-12-30).

Before this, membot_rest_bridge.py called tool functions in-process, so the
FastMCP middleware that enforces read-only never saw them, and /store and /save
wrote regardless of any flag. Upstream has the same hole at 9529e10.

Control: run TestReadOnlyRefusesWrites against the bridge at c9649e6 (before this
change). It must fail there: the stub records a memory_store call.
"""
import http.client
import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import membot_rest_bridge as br  # noqa: E402

CALLS = []


def _stub(name):
    def fn(**kw):
        CALLS.append(name)
        return {"memory_store": "Stored 1", "save_cartridge": "Saved",
                "mount_cartridge": "Mounted x", "get_status": "status",
                "memory_search": "MEMBOT-META {\"status\": \"no_match\"}\n"}[name]
    return fn


class _Bridge:
    def __init__(self):
        self.srv = HTTPServer(("127.0.0.1", 0), br.BridgeHandler)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def req(self, method, path, body=b"{}", headers=None):
        h = {"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"}
        h.update(headers or {})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=body if method == "POST" else None, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data or b"{}")


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_tool = br._tool
        br._tool = _stub
        cls.b = _Bridge()

    @classmethod
    def tearDownClass(cls):
        cls.b.srv.shutdown()
        br._tool = cls._orig_tool

    def setUp(self):
        CALLS.clear()


class TestReadOnlyRefusesWrites(Base):
    def setUp(self):
        super().setUp()
        br._read_only = True

    def test_store_refused_and_never_called(self):
        code, d = self.b.req("POST", "/store", json.dumps({"content": "x"}).encode())
        self.assertEqual(code, 403)
        self.assertFalse(d["ok"])
        self.assertNotIn("memory_store", CALLS)

    def test_save_refused_and_never_called(self):
        code, _ = self.b.req("POST", "/save")
        self.assertEqual(code, 403)
        self.assertNotIn("save_cartridge", CALLS)

    def test_reads_still_work(self):
        self.assertEqual(self.b.req("POST", "/search", b'{"query":"q"}')[0], 200)
        self.assertEqual(self.b.req("POST", "/mount", b'{"name":"x"}')[0], 200)
        code, d = self.b.req("GET", "/status")
        self.assertEqual(code, 200)
        self.assertFalse(d["service"]["writable"], "/status must report read-only")

    def test_default_is_read_only(self):
        import importlib
        fresh = importlib.reload(br)
        try:
            self.assertTrue(fresh._read_only)
        finally:
            fresh._tool = _stub


class TestWritableAllowsWrites(Base):
    def setUp(self):
        super().setUp()
        br._read_only = False

    def tearDown(self):
        br._read_only = True

    def test_store_and_save_run(self):
        self.assertEqual(self.b.req("POST", "/store", b'{"content":"x"}')[0], 200)
        self.assertEqual(self.b.req("POST", "/save")[0], 200)
        self.assertEqual(CALLS, ["memory_store", "save_cartridge"])


class TestBrowserCannotWrite(Base):
    """Checked with --writable on, so a pass means the browser check refused it."""
    def setUp(self):
        super().setUp()
        br._read_only = False

    def tearDown(self):
        br._read_only = True

    def test_text_plain_simple_request_is_415(self):
        code, _ = self.b.req("POST", "/store", b'{"content":"x"}',
                             {"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        self.assertEqual(CALLS, [])

    def test_foreign_origin_is_403(self):
        code, _ = self.b.req("POST", "/store", b'{"content":"x"}',
                             {"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(CALLS, [])

    def test_rebound_host_is_403(self):
        for host in ("evil.example", "evil.example:8001", "10.0.0.5:8001"):
            with self.subTest(host=host):
                code, _ = self.b.req("POST", "/store", b'{"content":"x"}', {"Host": host})
                self.assertEqual(code, 403)
        self.assertEqual(self.b.req("GET", "/status", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(CALLS, [])

    def test_loopback_host_spellings_pass(self):
        for host in ("localhost:8001", "127.0.0.1", "[::1]:8001"):
            with self.subTest(host=host):
                self.assertEqual(self.b.req("POST", "/search", b"{}", {"Host": host})[0], 200)

    def test_bad_body_is_400_not_a_crash(self):
        self.assertEqual(self.b.req("POST", "/store", b"{nope")[0], 400)
        self.assertEqual(self.b.req("POST", "/store", b"[1]")[0], 400)
        self.assertEqual(CALLS, [])

    def test_negative_content_length_does_not_stall(self):
        # rfile.read(-1) reads to EOF: the client waits for a reply, the server for
        # EOF, and req() times out after 10 s. Clamped to 0 it answers at once.
        code, _ = self.b.req("POST", "/search", b"", {"Content-Length": "-1"})
        self.assertEqual(code, 200)


class TestNonLoopbackBindRefused(unittest.TestCase):
    def test_exit_2_on_0000(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "membot_rest_bridge.py"),
                            "--host", "0.0.0.0", "--port", "0"],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 2, r.stdout[-500:] + r.stderr[-500:])
        self.assertIn("REFUSED", r.stderr)


if __name__ == "__main__":
    unittest.main()
