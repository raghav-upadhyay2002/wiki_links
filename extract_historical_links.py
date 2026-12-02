"""
Extract external links from English Wikipedia articles *as they were on past dates*.

For each article and each snapshot date, find the newest revision at or before that date
(MediaWiki action API), fetch that revision's HTML, and extract links exactly like
extract_external_links.py.

Usage:
  python extract_historical_links.py "Coursera" --start 2017-01-01 --end 2022-12-31 --freq yearly -o history.csv
  python extract_historical_links.py --titles-file titles.txt --start 2017-01-01 --end 2022-12-31 \
         --freq quarterly -o history.csv --resume

Caveats (see README notes in chat):
  * Old revisions are re-rendered with TODAY's templates/modules, so infobox layout can differ from
    what readers saw then. The wikitext of the article (and its explicit links) is the old version.
  * A page that did not exist yet on a snapshot date is skipped for that date.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import date, datetime, timezone
from typing import Optional

import requests

from extract_external_links import USER_AGENT, extract_external_links, fetch_article_html

API = "https://en.wikipedia.org/w/api.php"
STEP_MONTHS = {"yearly": 12, "quarterly": 3, "monthly": 1}
FIELDS = ["snapshot_date", "revision_timestamp", "article", "page_id", "revision_id",
          "url", "anchor_text", "location", "is_official"]


def snapshot_dates(start: date, end: date, freq: str) -> list[date]:
    """start, start+step, ... while <= end; the end date itself is always included last."""
    step, out, k = STEP_MONTHS[freq], [], 0
    while True:
        m = start.month - 1 + k * step
        d = date(start.year + m // 12, m % 12 + 1, min(start.day, 28))
        if d > end:
            break
        out.append(d)
        k += 1
    if not out or out[-1] != end:
        out.append(end)
    return out


def api_get(session: requests.Session, params: dict, retries: int = 6) -> dict:
    for attempt in range(retries):
        r = session.get(API, params={**params, "format": "json", "formatversion": 2},
                        headers={"User-Agent": USER_AGENT}, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 503) and attempt < retries - 1:
            ra = r.headers.get("Retry-After", "")
            time.sleep(min(float(ra), 60) if ra.isdigit() else min(2 ** (attempt + 1), 60))
            continue
        r.raise_for_status()
    return {}


def resolve_titles(session: requests.Session, titles: list[str]) -> dict[str, tuple[int, str]]:
    """title -> (page_id, current canonical title); follows redirects. 50 titles per call."""
    out: dict[str, tuple[int, str]] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        j = api_get(session, {"action": "query", "titles": "|".join(chunk), "redirects": 1})
        q = j.get("query", {})
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
        pages = {p["title"]: p for p in q.get("pages", []) if not p.get("missing")}
        for t in chunk:
            final = redir.get(norm.get(t, t), norm.get(t, t))
            if final in pages:
                out[t] = (pages[final]["pageid"], final)
    return out


def revision_at(session: requests.Session, page_id: int, when: date) -> Optional[tuple[str, str]]:
    """(revision_id, timestamp) of the newest revision at or before `when` (00:00 UTC), else None."""
    params = {"action": "query", "pageids": page_id, "prop": "revisions",
              "rvprop": "ids|timestamp", "rvlimit": 1, "rvdir": "older"}
    if when < date.today():   # today (or later) = "the present": take the newest revision, no rvstart
        params["rvstart"] = datetime(when.year, when.month, when.day, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    j = api_get(session, params)
    pages = j.get("query", {}).get("pages", [])
    revs = pages[0].get("revisions") if pages else None
    if not revs:
        return None   # page did not exist yet on that date
    return str(revs[0]["revid"]), revs[0]["timestamp"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("titles", nargs="*")
    p.add_argument("--titles-file")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--freq", choices=list(STEP_MONTHS), default="yearly")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--resume", action="store_true", help="Append, skipping (page_id, snapshot_date) already done")
    a = p.parse_args()

    titles = list(a.titles)
    if a.titles_file:
        titles += [l.strip() for l in open(a.titles_file, encoding="utf-8") if l.strip()]
    if not titles:
        p.error("give at least one title")
    dates = snapshot_dates(date.fromisoformat(a.start), date.fromisoformat(a.end), a.freq)
    print(f"{len(titles)} articles x {len(dates)} snapshots: {dates[0]} .. {dates[-1]}", file=sys.stderr)

    done: set[tuple[str, str]] = set()
    resuming = a.resume and os.path.exists(a.output)
    if resuming:
        for r in csv.DictReader(open(a.output, newline="", encoding="utf-8")):
            done.add((r["page_id"], r["snapshot_date"]))
    out = open(a.output, "a" if resuming else "w", newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=FIELDS, extrasaction="ignore")
    if not resuming:
        w.writeheader()

    s = requests.Session()
    ids = resolve_titles(s, titles)
    for t in titles:
        if t not in ids:
            print(f"[skip] {t}: page not found", file=sys.stderr)
    failed = 0
    seen_pages: set[int] = set()
    for t in titles:
        if t not in ids:
            continue
        pid, cur_title = ids[t]
        if pid in seen_pages:
            print(f"[skip] {t}: duplicate of page_id {pid}", file=sys.stderr)
            continue
        seen_pages.add(pid)
        html_cache: dict[str, list] = {}   # revision_id -> links (consecutive snapshots often share a revision)
        n_snap = 0
        for d in dates:
            if (str(pid), d.isoformat()) in done:
                continue
            try:
                rev = revision_at(s, pid, d)
                if rev is None:
                    print(f"  {t} @ {d}: page did not exist yet", file=sys.stderr)
                    continue
                revid, rts = rev
                if revid not in html_cache:
                    html = fetch_article_html(cur_title, s, revision=revid)
                    html_cache[revid] = extract_external_links(t, html)
                    time.sleep(a.delay)
                for l in html_cache[revid]:
                    row = {"snapshot_date": d.isoformat(), "revision_timestamp": rts,
                           "article": t, "page_id": pid, "revision_id": revid, "url": l.url,
                           "anchor_text": l.anchor_text, "location": l.location, "is_official": ""}
                    w.writerow(row)
                n_snap += 1
            except requests.RequestException as e:
                print(f"[FAILED] {t} @ {d}: {e}", file=sys.stderr)
                failed += 1
        print(f"{t}: {n_snap} snapshots, {len(html_cache)} distinct revisions", file=sys.stderr)
    out.close()
    if failed:
        print(f"\n{failed} snapshots FAILED. Re-run with --resume to retry only those.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
