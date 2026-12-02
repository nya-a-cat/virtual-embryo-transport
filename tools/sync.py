"""Bundle the repo's source into one self-extracting script and run it on the Colab session.

    python tools/sync.py                 # writes .sync_bundle.py and runs it via `colab exec -s vec`
    python tools/sync.py --no-run        # only writes the bundle

The bundle recreates vec/, jobs/, panels/ and veckit/ (Python + json only) under /content/vec/repo,
and writes the challenge API token to /content/vec/token (the token is the team's own; it never
leaves our account's VM). `colab upload` returns HTTP 500 on this account, hence the base64 route.
"""
from __future__ import annotations

import argparse
import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = str(Path.home() / ".local" / "bin" / "colab.exe")
TOKEN = Path.home() / ".config" / "virtual-embryo" / "token"
INCLUDE = [("vec", "*.py"), ("jobs", "*.py"), ("panels", "*"), ("veckit", "*.py")]


def build() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for folder, pattern in INCLUDE:
            for p in sorted((ROOT / folder).rglob(pattern)):
                if p.is_file() and ".venv" not in p.parts and "__pycache__" not in p.parts \
                        and "tests" not in p.parts:
                    z.write(p, p.relative_to(ROOT).as_posix())
    payload = base64.b64encode(buf.getvalue()).decode("ascii")
    tok = base64.b64encode(TOKEN.read_bytes().strip()).decode("ascii")
    return "\n".join([
        "import base64, io, os, shutil, zipfile",
        "os.makedirs('/content/vec', exist_ok=True)",
        "shutil.rmtree('/content/vec/repo', ignore_errors=True)",
        f"zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))).extractall('/content/vec/repo')",
        f"open('/content/vec/token', 'wb').write(base64.b64decode({tok!r}))",
        "n = sum(len(f) for _, _, f in os.walk('/content/vec/repo'))",
        "print('synced', n, 'files to /content/vec/repo')",
    ]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="vec")
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    out = ROOT / ".sync_bundle.py"
    out.write_text(build(), encoding="utf-8")
    print("bundle", out, out.stat().st_size // 1024, "KB")
    if args.no_run:
        return 0
    # The connection to the VM stalls now and then: bound each attempt on the client side and retry.
    for attempt in range(1, 6):
        try:
            r = subprocess.run([COLAB, "exec", "-s", args.session, "--timeout", "120", "-f", str(out)],
                               capture_output=True, text=True, timeout=180)
            if "synced" in r.stdout:
                print(r.stdout.strip().splitlines()[-1])
                return 0
            print(f"attempt {attempt}: no confirmation ({(r.stderr or r.stdout).strip()[-200:]})")
        except subprocess.TimeoutExpired:
            print(f"attempt {attempt}: timed out")
    return 1


if __name__ == "__main__":
    sys.exit(main())
