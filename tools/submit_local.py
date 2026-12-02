"""Submit one archived, already format-checked prediction file to a P3 test board.

    python tools/submit_local.py --board T3:bcatenin --file <path.h5ad> --sha <16 hex> --model <name>
        (dry run: checks only, plus the free server format check)
    ... --confirm T3:bcatenin      (spends ONE of the two P3 attempts on that board)

Safety: the file hash must match --sha; the phase must be p3 and accepting; the server format check must
return ok for the same board and hash; the scored POST is sent exactly once and is never retried — if it
fails ambiguously the submission list is consulted instead. Every server reply is saved next to the file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

API = "https://kg.virtualembryo.ai"
TOKEN = (Path.home() / ".config" / "virtual-embryo" / "token").read_text().strip()
FIELDS = {
    "T1:test": {"task": "T1"},
    "T2:heart:test_extrap": {"task": "T2", "setting": "heart", "mode": "extrap"},
    "T2:embryo:test_interp": {"task": "T2", "setting": "embryo", "mode": "interp"},
    "T3:bcatenin": {"task": "T3", "target": "bcatenin"},
}
HEAD = {"Authorization": "Bearer " + TOKEN, "Accept": "application/json", "User-Agent": "vec-submit/0.2.0"}
TERMINAL = {"scored", "rejected", "failed", "error", "withdrawn"}


def get(path):
    with urllib.request.urlopen(urllib.request.Request(API + path, headers=HEAD), timeout=60) as r:
        return json.loads(r.read())


def post(fields: dict, path: Path):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                  "Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(API + "/challenge/submissions", data=b"".join(parts), method="POST",
                                 headers={**HEAD, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"text": body[:800]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True, choices=sorted(FIELDS))
    ap.add_argument("--file", required=True, type=Path)
    ap.add_argument("--sha", required=True, help="expected first 16 hex chars of the file's sha256")
    ap.add_argument("--model", required=True)
    ap.add_argument("--confirm", default="")
    a = ap.parse_args()
    out = a.file.with_suffix(".submission.json")
    log = {"board": a.board, "file": str(a.file), "model": a.model}

    sha = hashlib.sha256(a.file.read_bytes()).hexdigest()
    if not sha.startswith(a.sha.lower()):
        print(f"ABORT: sha256 {sha[:16]} != expected {a.sha}")
        return 2
    phase, me = get("/challenge/phase"), get("/challenge/me")
    log.update(sha256=sha, phase=phase, me_before=me)
    print("team", me.get("team_name"), "| track", me.get("track"), "| phase", phase.get("phase"),
          "| accepting", phase.get("accepts_submissions"), "| quota", me.get("quota"))
    if phase.get("phase") != "p3" or not phase.get("accepts_submissions"):
        print("ABORT: not in an accepting P3 phase")
        return 2
    mine = get("/challenge/submissions")
    mine = mine if isinstance(mine, list) else mine.get("submissions") or mine.get("items") or []
    prior = [s for s in mine if s.get("bundle_key") == a.board and s.get("phase") == "p3"
             and s.get("status") not in ("rejected", "failed")]
    print(f"prior P3 entries on {a.board}: {len(prior)}",
          [(s.get('model'), s.get('status'), s.get('headline')) for s in prior])
    if len(prior) >= 2:
        print("ABORT: both attempts on this board are already used")
        return 2

    code, body = post({**FIELDS[a.board], "model": a.model, "format_only": "true"}, a.file)
    log["format_check"] = {"http": code, "body": body}
    ok = code == 200 and body.get("ok") is True and body.get("bundle_key") == a.board \
        and str(body.get("sha256", "")) == sha and not body.get("problems")
    print("format check:", code, "ok" if ok else "NOT OK", json.dumps(body, ensure_ascii=False)[:300])
    if not ok:
        out.write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print("ABORT: format check did not pass for this board / hash")
        return 2
    if a.confirm != a.board:
        print("dry run only (pass --confirm", a.board, "to spend one attempt)")
        return 0

    print("SUBMITTING", a.file.name, "->", a.board, flush=True)
    try:
        # the server requires confirm_final=true on a scored P3 POST (HTTP 409 otherwise); it is sent only
        # here, i.e. only when --confirm <board> was given after the team approved this exact file
        code, body = post({**FIELDS[a.board], "model": a.model, "confirm_final": "true"}, a.file)
    except Exception as e:                                  # noqa: BLE001 - never retry a scored POST
        log["submit_error"] = repr(e)
        out.write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print("POST failed ambiguously:", e, "\nNOT retrying. Check the submission list before doing anything.")
        return 3
    log["submit"] = {"http": code, "body": body}
    out.write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("submit reply:", code, json.dumps(body, ensure_ascii=False)[:500], flush=True)
    sid = body.get("id") or body.get("submission_id") or (body.get("submission") or {}).get("id")
    if code >= 300 or not sid:
        print("no submission id returned; stop and inspect", out)
        return 3
    final = {}
    for _ in range(80):                                     # up to ~20 minutes
        time.sleep(15)
        try:
            final = get(f"/challenge/submissions/{sid}")
        except Exception as e:                               # noqa: BLE001
            print("poll error:", e, flush=True)
            continue
        print("status", final.get("status"), "headline", final.get("headline"), flush=True)
        if str(final.get("status", "")).lower() in TERMINAL:
            break
    log["final"] = final
    log["me_after"] = get("/challenge/me")
    out.write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("FINAL", final.get("status"), "headline", final.get("headline"), "rank", final.get("rank"),
          "of", final.get("board_size"))
    print("metrics", json.dumps(final.get("metrics"), ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
