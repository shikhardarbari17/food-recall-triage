"""Download the Government of Canada recalls file and check it is safe to use."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime

URL = "https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json"
FIELDS = {"NID", "Title", "URL", "Organization", "Product", "Issue", "What you should do",
          "Category", "Recall class", "Last updated", "Archived"}
MIN_RECORDS = 30000  # the file held 34,578 records on 2026-12-23


class FeedProblem(Exception):
    """The file is not safe to use. The run stops and the last good results stay in place."""


def older(new_time, last_time):
    return bool(new_time and last_time) and parsedate_to_datetime(new_time) < parsedate_to_datetime(last_time)


def download(old_etag="", last_time="", tries=3):
    """Return (raw bytes, info). Raw is None when the government file has not changed.

    The government's servers keep old copies: on 2026-12-26, 28 of 75 normal requests got one. A unique
    address makes them fetch the newest file (15 of 15). If an older copy still comes back, ask again.
    """
    for n in range(1, tries + 1):
        try:
            headers = {"User-Agent": "food-recall-triage (public portfolio project)"}
            if old_etag:
                headers["If-None-Match"] = old_etag
            with urllib.request.urlopen(urllib.request.Request(f"{URL}?t={time.time_ns()}", headers=headers), timeout=90) as r:
                info = {"etag": r.headers.get("ETag") or "", "file_time": r.headers.get("Last-Modified") or ""}
                if old_etag and info["etag"] == old_etag:
                    return None, info
                if older(info["file_time"], last_time) and n < tries:
                    print(f"Try {n} of {tries}: got an older copy, asking again")
                    continue
                return r.read(), info
        except urllib.error.HTTPError as e:
            if e.code == 304:
                return None, {"etag": old_etag, "file_time": e.headers.get("Last-Modified") or ""}
            error = e
        except Exception as e:
            error = e
        print(f"Try {n} of {tries} failed: {type(error).__name__}: {error}")
        if n < tries:
            time.sleep(10 * n)
    raise FeedProblem(f"could not download the file after {tries} tries")


def check(raw):
    """Return (food records, SHA-256), or raise FeedProblem."""
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise FeedProblem(f"the file is not valid JSON: {e}")
    if not isinstance(data, list) or len(data) < MIN_RECORDS:
        raise FeedProblem(f"expected at least {MIN_RECORDS} records, found {len(data)}")
    odd = [r.get("NID") for r in data if set(r) != FIELDS]
    if odd:
        raise FeedProblem(f"{len(odd)} records have different fields, for example {odd[:3]}")
    if len({r["NID"] for r in data}) != len(data):
        raise FeedProblem("record IDs are not unique")
    food = [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in data if r["Organization"] == "CFIA"]
    if not food:
        raise FeedProblem("no food (CFIA) records")
    return food, hashlib.sha256(raw).hexdigest()
