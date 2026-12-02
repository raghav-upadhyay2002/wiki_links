"""
Track Wikipedia *references* created in the years 2017-2022 (before ChatGPT's release, 2022-11-30)
through to the present.

For every article we take snapshots of the page:
  baseline  = --start (2016-12-31, the state of the page before 2017)
  window    = year-ends 2017-12-31 ... 2022-12-31 (--freq yearly; quarterly/monthly for finer dating)
  follow-up = year-ends after --end (--track-freq yearly), and a final snapshot of the CURRENT revision
and keep only links in the references section (location == "references"). A reference link is
"created in the window" if it is NOT on the page at the baseline but IS seen at some snapshot <= --end.
Each such link is then followed: is it still on the page today, when was it last seen, when did it go.

Output (one row per reference link created in the window, per article):
  article, page_id, url, canonical_url, site,
  article_existed_at_baseline, first_seen_snapshot, first_seen_revision_id, first_seen_revision_ts,
  last_seen_snapshot, n_snapshots_seen, still_present_now, first_absent_snapshot_after_last_seen

Resolution is the snapshot spacing: "first seen" is the first snapshot that contains the link, so the
true creation date is up to one --freq step earlier. Use --freq monthly for finer dating (slower).

Usage:
  python track_references.py --titles-file titles.txt -o refs_tracked.csv
  python track_references.py "Coursera" -o refs_tracked.csv --freq monthly
  python track_references.py --titles-file titles.txt -o refs_tracked.csv --resume     # retry failures
"""
from __future__ import annotations

import argparse
import calendar
import csv
import os
import sys
import time
from datetime import date

import requests

from clean_links import canonicalize_url, site_of
from extract_external_links import extract_external_links, fetch_article_html
from extract_historical_links import STEP_MONTHS, resolve_titles, revision_at, snapshot_dates

FIELDS = ["article", "page_id", "url", "canonical_url", "site", "article_existed_at_baseline",
          "first_seen_snapshot", "first_seen_revision_id", "first_seen_revision_ts",
          "last_seen_snapshot", "n_snapshots_seen", "still_present_now",
          "first_absent_snapshot_after_last_seen"]


def _step(start: date, end: date, freq: str) -> list[date]:
    """Snapshot dates after `start` up to `end`. Yearly keeps the exact month/day (2016-12-31 -> 2017-12-31 ...)."""
    if freq != "yearly":
        return snapshot_dates(start, end, freq)[1:]
    out = []
    for y in range(start.year + 1, end.year + 1):
        d = date(y, start.month, min(start.day, calendar.monthrange(y, start.month)[1]))
        if d <= end:
            out.append(d)
    return out


def build_dates(start: date, end: date, present: date, freq: str, track_freq: str) -> list[date]:
    window = [start] + _step(start, end, freq)
    if window[-1] != end:
        window.append(end)
    after = _step(end, present, track_freq)
    if not after or after[-1] != present:
        after.append(present)
    out: list[date] = []
    for d in window + after:
        if not out or d > out[-1]:
            out.append(d)
    return out


def ref_links(article: str, html: str) -> dict[str, str]:
    """canonical_url -> a representative original url, for links located in the references section."""
    out: dict[str, str] = {}
    for l in extract_external_links(article, html):
        if l.location != "references":
            continue
        c = canonicalize_url(l.url)
        if c and c not in out:
            out[c] = l.url
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("titles", nargs="*")
    p.add_argument("--titles-file")
    p.add_argument("--start", default="2016-12-31", help="baseline: end of the year BEFORE the window (default 2016-12-31)")
    p.add_argument("--end", default="2022-12-31", help="window end (default 2022-12-31, i.e. years 2017-2022)")
    p.add_argument("--present", default=date.today().isoformat(), help="final snapshot (default: today = current revision)")
    p.add_argument("--freq", choices=list(STEP_MONTHS), default="yearly", help="snapshot spacing inside the window")
    p.add_argument("--track-freq", choices=list(STEP_MONTHS), default="yearly", help="snapshot spacing after the window")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--resume", action="store_true", help="Append, skipping articles (page_id) already in -o")
    a = p.parse_args()

    titles = list(a.titles)
    if a.titles_file:
        titles += [l.strip() for l in open(a.titles_file, encoding="utf-8") if l.strip()]
    if not titles:
        p.error("give at least one title")
    start, end, present = (date.fromisoformat(x) for x in (a.start, a.end, a.present))
    dates = build_dates(start, end, present, a.freq, a.track_freq)
    n_window = sum(d <= end for d in dates)
    print(f"{len(titles)} articles x {len(dates)} snapshots ({n_window} up to {end}, "
          f"{len(dates) - n_window} after)", file=sys.stderr)

    done: set[str] = set()
    resuming = a.resume and os.path.exists(a.output)
    if resuming:
        done = {r["page_id"] for r in csv.DictReader(open(a.output, newline="", encoding="utf-8"))}
    out = open(a.output, "a" if resuming else "w", newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=FIELDS)
    if not resuming:
        w.writeheader()

    s = requests.Session()
    ids = resolve_titles(s, titles)
    failed, seen_pages = 0, set()
    for t in titles:
        if t not in ids:
            print(f"[skip] {t}: page not found", file=sys.stderr)
            continue
        pid, cur_title = ids[t]
        if pid in seen_pages or str(pid) in done:
            continue
        seen_pages.add(pid)

        links_by_rev: dict[str, dict[str, str]] = {}   # revision_id -> {canonical: original}
        snaps: list[tuple[date, str, str, dict]] = []  # (date, revid, ts, links) for snapshots where page existed
        ok = True
        for d in dates:
            try:
                rev = revision_at(s, pid, d)
                if rev is None:
                    continue                           # page did not exist yet
                revid, rts = rev
                if revid not in links_by_rev:
                    links_by_rev[revid] = ref_links(t, fetch_article_html(cur_title, s, revision=revid))
                    time.sleep(a.delay)
                snaps.append((d, revid, rts, links_by_rev[revid]))
            except requests.RequestException as e:
                print(f"[FAILED] {t} @ {d}: {e}", file=sys.stderr)
                ok = False
                break
        if not ok:
            failed += 1                                # nothing written for this article -> --resume retries it
            continue
        if not snaps or snaps[-1][0] != present:
            print(f"[skip] {t}: no snapshot at present", file=sys.stderr)
            continue

        existed_at_baseline = snaps[0][0] == start
        baseline = snaps[0][3] if existed_at_baseline else {}
        window_snaps = [x for x in snaps if x[0] <= end]
        candidates: dict[str, tuple] = {}              # canonical -> first window snapshot containing it
        for sn in window_snaps:
            for c in sn[3]:
                if c not in baseline and c not in candidates:
                    candidates[c] = sn
        rows = []
        for c, (fd, frev, frts, flinks) in candidates.items():
            seen = [sn for sn in snaps if c in sn[3]]
            last = seen[-1]
            after_last = [sn for sn in snaps if sn[0] > last[0]]
            rows.append({
                "article": t, "page_id": pid, "url": flinks[c], "canonical_url": c, "site": site_of(c),
                "article_existed_at_baseline": int(existed_at_baseline),
                "first_seen_snapshot": fd.isoformat(), "first_seen_revision_id": frev,
                "first_seen_revision_ts": frts,
                "last_seen_snapshot": last[0].isoformat(), "n_snapshots_seen": len(seen),
                "still_present_now": int(c in snaps[-1][3]),
                "first_absent_snapshot_after_last_seen": after_last[0][0].isoformat() if after_last else "",
            })
        rows.sort(key=lambda r: (r["first_seen_snapshot"], r["canonical_url"]))
        w.writerows(rows)
        out.flush()
        kept = sum(r["still_present_now"] for r in rows)
        print(f"{t}: {len(rows)} references created in window, {kept} still present "
              f"({len(links_by_rev)} revisions fetched)", file=sys.stderr)
    out.close()
    if failed:
        print(f"\n{failed} articles FAILED. Re-run with --resume to retry only those.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
