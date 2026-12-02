"""Download /content/vec/out and /content/vec/logs from the Colab session into results_colab/<timestamp>.tgz,
so results survive the VM being reclaimed.  usage: python tools/pull.py [--no-h5ad]"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = str(Path.home() / ".local" / "bin" / "colab.exe")


def main() -> int:
    excl = "--exclude='*.h5ad'" if "--no-h5ad" in sys.argv else ""
    code = ("import subprocess; print(subprocess.run(\"cd /content/vec && mkdir -p out logs && "
            f"tar czf /content/vec_pull.tgz {excl} out logs && ls -la /content/vec_pull.tgz\", shell=True, "
            "capture_output=True, text=True).stdout)")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
    subprocess.call([COLAB, "exec", "-s", "vec", "--timeout", "300", "-f", f.name])
    dest = ROOT / "results_colab" / f"pull_{time.strftime('%Y%m%d_%H%M')}.tgz"
    dest.parent.mkdir(exist_ok=True)
    rc = subprocess.call([COLAB, "download", "-s", "vec", "/content/vec_pull.tgz", str(dest)])
    print("saved", dest, dest.stat().st_size if dest.exists() else "MISSING")
    return rc


if __name__ == "__main__":
    sys.exit(main())
