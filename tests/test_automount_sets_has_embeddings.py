"""A server started with --mount must search with embeddings from its first query. Live server.

THE BUG: the startup mount assigned state["embeddings"] but never state["has_embeddings"],
which defaults to False and which search reads. So after every restart, searches ranked by
sign bits alone until the first store. mount_cartridge always set the flag; the boot path did not.

    0  control  the cart really was auto-mounted, with its passages
    1  BUG      /api/status says hamming+embedding before anything is stored
    2  control  an EMPTY auto-mounted cart does not claim embeddings

Needs no embedding model: it reads /api/status only.
Run:  python tests/test_automount_sets_has_embeddings.py
"""
import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp(prefix="membot-automount-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
os.environ["MEMBOT_DATA_DIR"] = str(TMP)
import membot_server as ms  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {label}   [{detail}]")


def make_cart(name, n):
    d = TMP / "cartridges"
    d.mkdir(exist_ok=True)
    emb = np.random.default_rng(1).normal(size=(n, 768)).astype(np.float32)
    texts = [f"synthetic passage {i}" for i in range(n)]
    path = str(d / f"{name}.cart.npz")
    np.savez(path, embeddings=emb, passages=np.array(texts))
    ms.save_manifest(path, emb, n, texts=texts)


def status_after_boot(name):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    logf = open(TMP / f"{name}.log", "w+")
    p = subprocess.Popen([sys.executable, str(ROOT / "membot_server.py"), "--transport", "http",
                          "--port", str(port), "--mount", name], cwd=ROOT,
                         stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        for _ in range(180):
            if p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as r:
                    return json.load(r)
            except OSError:
                time.sleep(0.25)
        logf.seek(0)
        sys.exit(f"server for {name} did not come up (exit {p.poll()}):\n{logf.read()[-1500:]}")
    finally:
        p.terminate()
        p.wait(10)


make_cart("synthetic", 5)
st = status_after_boot("synthetic")
check("0 control: the cart is mounted", st["cartridge"] == "synthetic" and st["memories"] == 5,
      f"{st['cartridge']}, {st['memories']}")
check("1 embeddings are used before any store", st["search_mode"] == "hamming+embedding", st["search_mode"])
st = status_after_boot("neverseen")      # --mount creates a missing cart, empty
check("2 control: an empty cart claims none", st["memories"] == 0 and "embedding" not in st["search_mode"],
      f"{st['memories']}, {st['search_mode']}")
sys.exit(1 if fails else 0)
