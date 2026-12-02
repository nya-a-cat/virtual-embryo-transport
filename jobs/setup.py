"""Colab: install dependencies, then restore everything in parallel: released + validation data (threaded
downloads) and the external heart reference (jobs/ext_heart.py as a subprocess). Ends with an integrity
report; 'SETUP DONE ok' is printed only if every file is present and the external files pass their checks.

    python tools/rx.py --chain "jobs/setup.py @setup"
"""
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://kg.virtualembryo.ai"
ROOT = Path("/content/vec")
DATA = ROOT / "data"
TOK = (ROOT / "token").read_text().strip()


def api(path):
    req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + TOK,
                                                      "User-Agent": "vec-tools/1"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def fetch_one(item, link_path, sub):
    target = DATA / sub / item["key"]
    for attempt in range(4):
        if target.exists() and target.stat().st_size == item["bytes"]:
            return f"have {target.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        url = api(link_path + "?" + urllib.parse.urlencode({"key": item["key"]}))["url"]   # link valid 15 min
        t = time.time()
        try:
            with urllib.request.urlopen(url, timeout=1800) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 22):
                    dst.write(chunk)
        except Exception as e:                       # noqa: BLE001 - retry on any transfer error
            print(f"retry {target.name}: {e}", flush=True)
            continue
        if target.stat().st_size == item["bytes"]:
            return "got %s %.0f MB %.0fs" % (target.name, item["bytes"] / 1e6, time.time() - t)
    raise RuntimeError(f"download failed: {item['key']}")


def main():
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "anndata", "scanpy", "POT"], check=True)
    print(f"pip done {time.time() - t0:.0f}s", flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    ext = subprocess.Popen([sys.executable, str(ROOT / "repo/jobs/ext_heart.py")],
                           stdout=open(ROOT / "logs/ext_heart.log", "w"), stderr=subprocess.STDOUT)
    jobs = [(item, "/challenge/data/link", "released") for item in api("/challenge/data/manifest")["files"]]
    jobs += [(item, "/challenge/data/validation/link", "validation")
             for item in api("/challenge/data/validation/manifest")["files"]]
    with ThreadPoolExecutor(6) as pool:
        for msg in pool.map(lambda j: fetch_one(*j), jobs):
            print(msg, flush=True)
    print(f"challenge data done {time.time() - t0:.0f}s; waiting for external ingest", flush=True)
    rc = ext.wait()
    ok = rc == 0 and all((DATA / "external" / f"ucsc_heart_{s}.h5ad").exists() for s in ("cd1", "c57bl6"))
    print(f"external ingest rc={rc}", flush=True)
    print(f"SETUP DONE {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
