"""Run Python on the Colab session.

    python tools/rx.py -c "print(1)"            # inline code
    python tools/rx.py jobs/x.py                # a local file
    python tools/rx.py --bg jobs/x.py arg ...   # start a repo job detached; log -> /content/vec/logs/<name>.log
    python tools/rx.py --tail x                 # print the last lines of a detached job's log
    python tools/rx.py --chain "jobs/a.py @a" "jobs/b.py X @b"   # run detached jobs one after another
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

COLAB = str(Path.home() / ".local" / "bin" / "colab.exe")


def run_code(code: str, session: str, timeout: int) -> int:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
    try:   # client-side bound: the connection to the VM occasionally stalls without returning
        return subprocess.call([COLAB, "exec", "-s", session, "--timeout", str(timeout), "-f", f.name],
                               timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        print("rx: timed out waiting for the Colab session", file=sys.stderr)
        return 124


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ap.add_argument("-c", dest="code")
    ap.add_argument("--bg", action="store_true")
    ap.add_argument("--chain", nargs="+", help='sequential detached jobs: "jobs/x.py arg @log" ...')
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tail")
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--session", default="vec")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    if a.tail:
        code = (f"import subprocess; print(subprocess.run('tail -n {a.n} /content/vec/logs/{a.tail}.log', "
                f"shell=True, capture_output=True, text=True).stdout)")
        return run_code(code, a.session, 120)
    if a.code:
        return run_code(a.code, a.session, a.timeout)
    if a.chain:
        # each item: "script.py arg ... @logname"; run one after another, fully detached from the kernel
        steps = []
        for item in a.chain:
            parts = item.split()
            log = parts[-1][1:] if parts[-1].startswith("@") else Path(parts[0]).stem
            parts = parts[:-1] if parts[-1].startswith("@") else parts
            script = "/content/vec/repo/" + parts[0]   # absolute: tools/sync.py recreates the repo dir
            steps.append(f"OMP_NUM_THREADS={a.threads} python {shlex.quote(script)} "
                         f"{' '.join(shlex.quote(p) for p in parts[1:])} > /content/vec/logs/{log}.log 2>&1")
        inner = "mkdir -p /content/vec/out && cd /content/vec && " + " ; ".join(steps)
        code = ("import os, subprocess; os.makedirs('/content/vec/logs', exist_ok=True); "
                f"subprocess.Popen(['nohup', 'sh', '-c', {inner!r}], stdin=subprocess.DEVNULL, "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True); "
                f"print('started chain of {len(steps)}')")
        return run_code(code, a.session, 120)
    if a.bg:
        name = Path(a.script).stem
        cmd = (f"cd /content/vec/repo && OMP_NUM_THREADS={a.threads} python {shlex.quote(a.script)} "
               f"{' '.join(shlex.quote(x) for x in a.args)} > /content/vec/logs/{name}.log 2>&1")
        code = ("import os, subprocess; os.makedirs('/content/vec/logs', exist_ok=True); "
                f"subprocess.Popen(['nohup', 'sh', '-c', {cmd!r}], stdin=subprocess.DEVNULL, "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True); "
                f"print('started {name}')")
        return run_code(code, a.session, 120)
    return run_code(Path(a.script).read_text(encoding="utf-8"), a.session, a.timeout)


if __name__ == "__main__":
    sys.exit(main())
