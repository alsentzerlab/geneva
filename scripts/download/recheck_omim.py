import csv, os, time, gzip, urllib.request, collections, sys
R = os.environ.get("GENEVA_OMIM_ARCHIVE") or os.path.join(os.environ.get("GENEVA_DATA", "data"), "archives/omim_genes_wayback")
UA = {"User-Agent": "wayback-archiver/1.0"}
def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return e.code, b""
        except Exception: pass
        time.sleep(min(600, 5 * 2 ** i))
    return None, b""
# 1) retry unretrievable
ok = 0
for l in open(f"{R}/unretrievable.tsv"):
    mim, ts, url = l.split("\t")[:3]
    st, body = get(f"https://web.archive.org/web/{ts}id_/{url}", tries=3)
    if st == 200 and body:
        if body[:2] == b"\x1f\x8b": body = gzip.decompress(body)
        t = body.decode("utf-8", "replace")
        d = "botcheck" if ("Error 403" in t or "403 Forbidden" in t) else "pages"
        os.makedirs(f"{R}/{d}/{mim}", exist_ok=True)
        open(f"{R}/{d}/{mim}/{ts}.html", "wb").write(body); ok += 1
        print("retry got", mim, ts, d, flush=True)
    else: print("retry fail", mim, ts, st, flush=True)
    time.sleep(2)
print(f"RETRY: {ok} recovered", flush=True)
# 2) recheck no-capture entries
rows = collections.defaultdict(list)
for f in csv.reader(open(f"{R}/index.tsv"), delimiter="\t"): rows[f[0]].append(f)
nocap = [m for m, rs in rows.items() if not any(len(r) > 2 and r[2] for r in rs)]
out = open(f"{R}/recheck/nocapture_recheck.tsv", "w")
found = 0
for n, m in enumerate(nocap, 1):
    st, body = get(f"https://web.archive.org/cdx/search/cdx?url=omim.org/entry/{m}&fl=timestamp,original,statuscode,length")
    if st != 200 or body.lstrip().startswith(b"<"):
        out.write(f"{m}\tERROR\n"); print("cdx error", m, flush=True); continue
    lines = body.decode().splitlines()
    codes = collections.Counter(x.split(" ")[2] for x in lines)
    out.write(f"{m}\t{len(lines)}\t{dict(codes)}\n"); out.flush()
    if codes.get("200"): found += 1; print("HAS 200 CAPTURES", m, dict(codes), flush=True)
    time.sleep(1.5)
print(f"RECHECK: {len(nocap)} checked, {found} have 200 captures", flush=True)
