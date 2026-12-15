#!/usr/bin/env python3
"""Download every archived Wayback Machine snapshot of every OMIM gene entry page (* and + entries).

Phase 1 (index): query the CDX API per chapter (status 200, adjacent duplicates
collapsed by content digest) -> index.tsv
Phase 2 (download): fetch raw archived HTML (id_ mode, no Wayback toolbar) to
pages/<MIM>/<timestamp>.html. Resumable: existing files are skipped.
"""
import csv, fcntl, gzip, os, sys, time, random, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("GENEVA_OMIM_ARCHIVE") or os.path.join(os.environ.get("GENEVA_DATA", "data"), "archives/omim_genes_wayback")
LIST_URL = "https://omim.org/static/omim/data/mim2gene.txt"
CDX = "https://web.archive.org/cdx/search/cdx?url=omim.org/entry/{nbk}&filter=statuscode:200&collapse=digest&fl=timestamp,original,digest,length"
UA = "omim-wayback-archiver/1.0 (research use)"
WORKERS = int(os.environ.get("WORKERS", "2"))
DELAY = float(os.environ.get("DELAY", "1.0"))  # seconds between requests per worker
log_lock = threading.Lock()

def log(msg):
    with log_lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)

def get(url, tries=8):
    back = 5
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):  # archived response is a block page / missing: no point retrying
                raise
            wait = back * (2 ** i) if e.code in (429, 503, 502, 504, 500) else back
        except Exception as e:
            wait = back * (2 ** i)
        wait = min(wait, 600) + random.random() * 3
        log(f"  retry {i+1}/{tries} in {wait:.0f}s: {url}")
        time.sleep(wait)
    raise RuntimeError(f"failed after {tries} tries: {url}")

def chapters():
    """Gene entries = OMIM type 'gene' (* and + entries)."""
    path = os.path.join(ROOT, "mim2gene.txt")
    if not os.path.exists(path):
        open(path, "wb").write(get(LIST_URL))
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        if f[1] == "gene":
            rows.append((f[0], f[1].replace(" ", "-"), ""))  # mim, type, (no title)
    return rows

def build_index():
    idx = os.path.join(ROOT, "index.tsv")
    done = set()
    if os.path.exists(idx):
        done = {r[0] for r in csv.reader(open(idx), delimiter="\t")}
    chs = chapters()
    with open(idx, "a", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        for n, (nbk, short, title) in enumerate(chs, 1):
            if nbk in done:
                continue
            lines = get(CDX.format(nbk=nbk)).decode().splitlines()
            for ln in lines:
                ts, orig, dig, length = ln.split(" ")
                w.writerow([nbk, short, ts, orig, dig, length])
            if not lines:
                w.writerow([nbk, short, "", "", "", ""])  # marker: no snapshots
            fh.flush()
            log(f"index {n}/{len(chs)} {nbk} {short}: {len(lines)} snapshots")
            time.sleep(DELAY)

SMALL = 2000  # archived size (bytes) below which a capture is almost always an OMIM 403 page

def download(skip=frozenset(), which="large"):
    """which: 'large' = normal captures, 'small' = tiny captures (likely 403 pages), 'all'."""
    idx = os.path.join(ROOT, "index.tsv")
    todo = []
    for row in csv.reader(open(idx), delimiter="\t"):
        if len(row) != 6 or not row[2]:
            continue  # blank marker, or a line the indexer is still writing
        nbk, short, ts, orig, dig, length = row
        small = length.isdigit() and int(length) < SMALL
        if (which == "large" and small) or (which == "small" and not small):
            continue
        out = os.path.join(ROOT, "pages", nbk, f"{ts}.html")
        if not os.path.exists(out) and not os.path.exists(out.replace("/pages/", "/botcheck/")):
            if out not in skip:
                todo.append((ts, orig, out))
    log(f"{len(todo)} {which} snapshots to download")
    counter = {"n": 0, "fail": 0}
    failed_paths = set()
    fails = open(os.path.join(ROOT, "failed.tsv"), "a")

    def job(item):
        ts, orig, out = item
        try:
            data = get(f"https://web.archive.org/web/{ts}id_/{orig}")
            while data[:2] == b"\x1f\x8b":  # archived body may still be gzip-encoded
                data = gzip.decompress(data)
            if any(m in data[:20000] for m in (b"Checking your browser", b"Just a moment...", b"Access Denied", b"<title>Error 403<", b"403 Forbidden")):
                out = out.replace("/pages/", "/botcheck/")  # NCBI bot-check page, not the article
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".part"
            open(tmp, "wb").write(data)
            os.replace(tmp, out)
        except Exception as e:
            counter["fail"] += 1
            failed_paths.add(item[2])
            with log_lock:
                fails.write(f"{ts}\t{orig}\t{e}\n"); fails.flush()
        counter["n"] += 1
        if counter["n"] % 50 == 0:
            log(f"downloaded {counter['n']}/{len(todo)} (failed {counter['fail']})")
        time.sleep(DELAY)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(job, todo))
    log(f"pass done: {counter['n']} attempted, {counter['fail']} failed")
    return len(todo), counter["fail"], failed_paths

if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    if os.path.exists(os.path.join(ROOT, "DONE")):
        sys.exit(0)  # already finished; nothing to do
    lock = open(os.path.join(ROOT, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another instance is running; exiting")
        sys.exit(0)
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase == "index":
        build_index()
    if phase == "all":
        # Download what has been listed so far while the listing keeps going.
        index_ok = []
        def run_index():
            while True:  # keep the listing going through long throttling spells
                try:
                    build_index()
                    index_ok.append(True)
                    return
                except Exception as e:
                    log(f"listing paused after repeated errors ({e}); resuming in 10 min")
                    time.sleep(600)
        indexer = threading.Thread(target=run_index, daemon=True)
        indexer.start()
        skip = set()
        while indexer.is_alive():
            n, _, f = download(skip)
            skip |= f
            if n == 0:
                indexer.join(120)
        indexer.join()
        if not index_ok:
            log("listing stopped with an error; exiting so the service restarts it")
            sys.exit(1)
    if phase in ("download", "all"):
        # Normal captures first, then the tiny (likely 403) ones at the very end.
        # Repeat passes so snapshots that failed (e.g. while offline/asleep) get retried.
        total_failed = 0
        for which in ("large", "small"):
            prev = None
            for _ in range(5):
                todo, failed, _ = download(which=which)
                if failed == 0 or failed == prev:
                    break
                prev = failed
                time.sleep(120)
            total_failed += failed
        if total_failed == 0:
            open(os.path.join(ROOT, "DONE"), "w").write(time.ctime() + "\n")
            log("ALL DONE")
        else:
            log(f"finished with {total_failed} snapshots that could not be downloaded")
