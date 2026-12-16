#!/usr/bin/env python3
"""Meshy Multi-Image-to-3D batch runner (remote-only, standalone).

NOT a service: no listening port, no tmux, does not touch the running meshy
single-image service on 8004. Reads MESHY_API_KEY / MESHY_PROXY from the
environment ONLY -- never stores a key in this file.

Features:
  * bounded sliding-window submission (default 9 concurrent tasks)
  * auto-retry of rate-limited / failed tasks
  * resume: groups with an existing valid .glb are skipped
  * balance guard: stops submitting when credits run low
  * incremental summary.json so progress survives interruption

Usage (on the remote host):
  export MESHY_API_KEY=...            # from env / conda hook, never committed
  export MESHY_PROXY=http://127.0.0.1:17890
  python multi_view_gen.py --groups 011-019,021-083 \
      --base /data/lzx/TRELLIS.2/front-side-split \
      --out  /data/lzx/TRELLIS.2/multi_view_4k_out
"""
import argparse
import base64
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://api.meshy.ai/openapi/v1"
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELED"}


def now():
    return dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def data_uri(path, mime="image/png"):
    raw = Path(path).read_bytes()
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def make_session(key, proxy):
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {key}",
                      "Content-Type": "application/json"})
    if proxy:
        s.proxies.update({"http": proxy, "https": proxy})
    return s


def request_with_retry(s, method, url, **kw):
    """Retry on 429 / 5xx with bounded backoff; honour Retry-After."""
    for attempt in range(6):
        try:
            r = s.request(method, url, timeout=kw.pop("timeout", 120), **kw)
        except requests.RequestException as e:
            log(f"  {method} {url} network error: {e}; retry {attempt + 1}/6")
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            wait = int(r.headers.get("Retry-After", 0)) or (5 * (attempt + 1))
            log(f"  {method} {url} http={r.status_code}; retry in {wait}s "
                f"({attempt + 1}/6)")
            time.sleep(wait)
            continue
        return r
    return r


def get_balance(s):
    """Balance / Usage requests do NOT count toward the concurrency limit."""
    try:
        r = s.get(f"{API}/balance", timeout=20)
        if r.status_code == 200:
            return r.json().get("balance")
        log(f"balance check http={r.status_code} {r.text[:150]}")
    except Exception as e:
        log(f"balance check failed: {e}")
    return None


def parse_groups(spec, base):
    """spec like '001-010' or '001,002,005'. Never descend into _excluded."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for n in range(int(a), int(b) + 1):
                out.append(f"{n:03d}")
        else:
            out.append(f"{int(part):03d}")
    for g in out:
        p = (base / g).resolve()
        if "_excluded" in p.parts:
            raise SystemExit(f"refusing excluded group {g}: {p}")
    return out


def submit(s, group, base):
    """Submit one task. Returns a task dict whose status is one of
    SUBMITTED / RATE_LIMITED / CREATE_FAILED."""
    fr = base / group / f"{group}_front.png"
    sd = base / group / f"{group}_side.png"
    if not fr.is_file() or not sd.is_file():
        log(f"[{group}] SKIP missing input ({fr.name}={fr.is_file()}, "
            f"{sd.name}={sd.is_file()})")
        return {"group": group, "status": "CREATE_FAILED",
                "error": "missing input"}
    payload = {
        "image_urls": [data_uri(fr), data_uri(sd)],  # front first = front view
        "ai_model": "meshy-7.1",
        "should_texture": True,
        "texture_resolution": "4k",
        "target_formats": ["glb"],
        "multi_view_thumbnails": True,
    }
    log(f"[{group}] submit ({fr.stat().st_size}B front, "
        f"{sd.stat().st_size}B side, 4k texture)")
    for attempt in range(5):
        try:
            r = s.post(f"{API}/multi-image-to-3d", json=payload, timeout=120)
        except requests.RequestException as e:
            log(f"[{group}] POST network error: {e}; retry {attempt + 1}/5")
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            body = r.text
            if "NoMorePendingTasks" in body:
                log(f"[{group}] rate limited: NoMorePendingTasks, wait")
                return {"group": group, "status": "RATE_LIMITED",
                        "error": "NoMorePendingTasks"}
            wait = int(r.headers.get("Retry-After", 0)) or (10 * (attempt + 1))
            log(f"[{group}] http=429; retry in {wait}s ({attempt + 1}/5)")
            time.sleep(wait)
            continue
        if r.status_code in (500, 502, 503, 504):
            wait = 5 * (attempt + 1)
            log(f"[{group}] http={r.status_code}; retry in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code not in (200, 202):
            log(f"[{group}] CREATE FAILED http={r.status_code} body={r.text[:400]}")
            return {"group": group, "status": "CREATE_FAILED",
                    "error": f"http {r.status_code}: {r.text[:400]}"}
        tid = r.json().get("result")
        log(f"[{group}] task_id={tid}")
        return {"group": group, "id": tid, "status": "SUBMITTED",
                "submitted_at": now()}
    return {"group": group, "status": "CREATE_FAILED",
            "error": "POST retries exhausted"}


def download(s, url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = request_with_retry(s, "GET", url, timeout=300, stream=True)
    if r.status_code != 200:
        log(f"    download FAILED http={r.status_code} -> {dest.name}")
        return None
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            f.write(chunk)
    tmp.replace(dest)
    log(f"    saved {dest} ({dest.stat().st_size}B)")
    return str(dest)


def handle_terminal(s, t, d, out):
    """Download artifacts for a SUCCEEDED task; enrich task dict."""
    t["status"] = d.get("status")
    t["credits_used"] = d.get("credits_used")
    t["finished_at"] = now()
    if t["status"] == "SUCCEEDED":
        urls = d.get("model_urls") or {}
        if urls.get("glb"):
            t["glb"] = download(s, urls["glb"],
                                out / t["group"] / f"{t['group']}.glb")
        thumbs = d.get("thumbnail_urls") or {}
        for view, u in thumbs.items():
            download(s, u, out / t["group"] / f"{t['group']}_thumb_{view}.png")
        if d.get("thumbnail_url"):
            download(s, d["thumbnail_url"],
                     out / t["group"] / f"{t['group']}_thumb.png")
    else:
        log(f"  [{t['group']}] TERMINAL {t['status']}: "
            f"{str(d.get('error'))[:300]}")
        t["error"] = str(d.get("error"))[:500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="001-010")
    ap.add_argument("--base", default="/data/lzx/TRELLIS.2/front-side-split")
    ap.add_argument("--out", default="/data/lzx/TRELLIS.2/multi_view_4k_out")
    ap.add_argument("--poll", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=7200,
                    help="per-run global deadline in seconds")
    ap.add_argument("--concurrency", type=int, default=9,
                    help="max concurrent tasks (plan limit is 10)")
    ap.add_argument("--cost", type=int, default=30,
                    help="credits per task; stop submitting below this balance")
    ap.add_argument("--retries", type=int, default=2,
                    help="max retries for a failed task")
    args = ap.parse_args()

    key = os.environ.get("MESHY_API_KEY")
    if not key:
        raise SystemExit("MESHY_API_KEY not set (env only; never in a file)")
    proxy = os.environ.get("MESHY_PROXY") or os.environ.get("HTTPS_PROXY") or ""
    base, out = Path(args.base), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = parse_groups(args.groups, base)

    # Resume: skip any group that already has a valid GLB from an earlier run.
    todo = []
    for g in groups:
        glb = out / g / f"{g}.glb"
        if glb.is_file() and glb.stat().st_size > 1000:
            log(f"[{g}] already has GLB, skip")
            continue
        todo.append(g)
    log(f"start groups={len(groups)} todo={len(todo)} out={out} "
        f"proxy={'on' if proxy else 'none'} concurrency={args.concurrency}")

    s = make_session(key, proxy)
    r = request_with_retry(s, "GET", f"{API}/multi-image-to-3d?page_size=1")
    log(f"api reachable http={r.status_code}")
    if r.status_code not in (200, 401, 403):
        raise SystemExit(f"unexpected api http={r.status_code}: {r.text[:300]}")
    log(f"balance={get_balance(s)} cost/group={args.cost}")

    pending = {}           # tid -> task
    results = []           # finished tasks (SUCCEEDED / FAILED / etc.)
    retries = {}           # group -> attempt count
    queue = list(todo)
    deadline = time.time() + args.timeout
    stop_submit = False
    last_progress = {}

    def write_summary():
        summary = {
            "finished_at": now(),
            "config": {"ai_model": "meshy-7.1", "texture_resolution": "4k",
                       "should_texture": True, "target_formats": ["glb"],
                       "multi_view_thumbnails": True,
                       "inputs": "front+side PNG, front first",
                       "concurrency": args.concurrency},
            "balance": get_balance(s),
            "results": results,
            "pending": [{"group": t["group"], "id": t.get("id")}
                        for t in pending.values()],
            "queued": queue,
        }
        tmp = out / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(out / "summary.json")

    while (pending or queue) and time.time() < deadline:
        # --- fill available slots ---
        while queue and len(pending) < args.concurrency and not stop_submit:
            g = queue[0]
            bal = get_balance(s)
            if bal is not None and bal < args.cost:
                log(f"余额不足 balance={bal} < {args.cost}，停止新提交")
                stop_submit = True
                break
            t = submit(s, g, base)
            status = t.get("status")
            if t.get("id"):
                queue.pop(0)
                pending[t["id"]] = t
            elif status == "RATE_LIMITED":
                # leave g at head of queue, wait for a slot to free
                break
            else:  # CREATE_FAILED
                queue.pop(0)
                attempts = retries.get(g, 0) + 1
                retries[g] = attempts
                t["attempt"] = attempts
                results.append(t)
                if attempts <= args.retries:
                    queue.append(g)  # retry at end of queue
                    log(f"[{g}] queued for retry ({attempts}/{args.retries})")
                write_summary()
            time.sleep(1)

        if not pending:
            if stop_submit or not queue:
                break
            time.sleep(args.poll)
            continue

        # --- poll every in-flight task once ---
        changed = False
        for tid, t in list(pending.items()):
            r = request_with_retry(s, "GET", f"{API}/multi-image-to-3d/{tid}")
            if r.status_code != 200:
                log(f"  [{t['group']}] poll http={r.status_code} {r.text[:200]}")
                continue
            d = r.json()
            st = d.get("status")
            prog = d.get("progress")
            if prog != last_progress.get(tid):
                last_progress[tid] = prog
                log(f"  [{t['group']}] status={st} progress={prog} "
                    f"credits={d.get('credits_used')}")
            if st in TERMINAL:
                handle_terminal(s, t, d, out)
                results.append(t)
                del pending[tid]
                changed = True
                if t["status"] in ("FAILED", "CANCELED"):
                    attempts = retries.get(t["group"], 0) + 1
                    retries[t["group"]] = attempts
                    if attempts <= args.retries:
                        queue.append(t["group"])
                        log(f"[{t['group']}] queued for retry "
                            f"({attempts}/{args.retries})")
        if changed:
            write_summary()
        if pending:
            time.sleep(args.poll)

    # Global timeout: record any still-in-flight tasks without losing them.
    for tid, t in pending.items():
        t["status"] = "TIMEOUT"
        results.append(t)
    write_summary()

    ok = sum(1 for t in results if t.get("status") == "SUCCEEDED")
    fail = sum(1 for t in results if t.get("status") != "SUCCEEDED")
    log(f"DONE total={len(results)} succeeded={ok} failed/other={fail} "
        f"summary={out / 'summary.json'}")


if __name__ == "__main__":
    main()
