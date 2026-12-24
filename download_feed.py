"""Download the Government of Canada recalls file and check it is safe to use.

Fails loudly if the file is missing, too small, or its layout has changed.
Uses only the Python standard library.
"""
import hashlib
import json
import sys
import time
import urllib.request

URL = "https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json"
FIELDS = {"NID", "Title", "URL", "Organization", "Product", "Issue", "What you should do",
          "Category", "Recall class", "Last updated", "Archived"}
CLASSES = {"Class 1", "Class 2", "Class 3"}
MIN_RECORDS = 30000  # the file held 34,578 records on 2026-12-23


def download(tries=3):
    for n in range(1, tries + 1):
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "food-recall-triage (public portfolio project)"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read(), dict(r.headers)
        except Exception as e:
            print(f"Try {n} of {tries} failed: {type(e).__name__}: {e}")
            if n == tries:
                raise
            time.sleep(10 * n)


def main():
    start = time.time()
    raw, headers = download()
    seconds = time.time() - start
    data = json.loads(raw)
    problems = []
    if len(data) < MIN_RECORDS:
        problems.append(f"only {len(data)} records, expected at least {MIN_RECORDS}")
    odd = [r.get("NID") for r in data if set(r) != FIELDS]
    if odd:
        problems.append(f"{len(odd)} records have different fields, for example {odd[:3]}")
    if len({r.get("NID") for r in data}) != len(data):
        problems.append("record IDs are not unique")
    food = [r for r in data if r.get("Organization") == "CFIA"]
    clean = [r for r in food if r.get("Recall class") in CLASSES]
    if not food:
        problems.append("no food (CFIA) records")
    h = {k.lower(): v for k, v in headers.items()}
    print(f"Downloaded {len(raw):,} bytes in {seconds:.1f} seconds")
    print("Government file time:", h.get("last-modified"))
    print("ETag:", h.get("etag"))
    print("SHA-256:", hashlib.sha256(raw).hexdigest())
    print(f"All records: {len(data):,}")
    print(f"Food records: {len(food):,}, with a clean official class: {len(clean):,}")
    print("Newest food record:", max((r["Last updated"] or "") for r in food) if food else "none")
    if problems:
        print("FAILED CHECKS:", *problems, sep="\n- ")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
