"""
Extract external links from English Wikipedia article HTML, following the method of
Piccardi, Redi, Colavizza & West (WWW '21), "On the Value of Wikipedia as a Gateway to the Web".

Paper's steps (Sec. 3.3-3.4) implemented here:
  1. Parse links from the article's *HTML* (not wikitext, which can miss hyperlinks).
  2. Classify every external link by position on the page: infobox | body | references.
  3. Among infobox links, flag "official" links (the entity's own website) with a
     random-forest classifier over 10-ish hand-built features (URL length, char n-gram
     Jaccard similarities, similarity to marker words such as "official"/"website").

One script, two modes:
  * current version (default)           -> the article as it is today
  * versions at specific dates          -> --date D [--date D ...]  or  --start/--end/--freq
    For each date it takes the newest revision at or before that date (MediaWiki action API) and
    extracts links from that revision's HTML. Caveat: old revisions are re-rendered with TODAY's
    templates, so template-generated links (infobox, citation templates) can differ from what readers saw.

Usage:
  python extract_external_links.py "Internet Archive" "Coursera" -o links.csv
  python extract_external_links.py --titles-file titles.txt -o links.csv
  python extract_external_links.py "Coursera" --date 2017-12-31 --date 2022-12-31 -o history.csv
  python extract_external_links.py --titles-file titles.txt --start 2017-12-31 --end 2022-12-31 --freq yearly -o history.csv
  python extract_external_links.py "Coursera" --train labeled.csv --model official.pkl  # see train_official_classifier
"""
from __future__ import annotations

import argparse
import calendar
import csv
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass, asdict
from datetime import date, datetime, timezone
from typing import Iterable, Optional
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup, Tag

# Identify the client generically (Wikimedia asks for a descriptive UA; no personal details).
USER_AGENT = "wiki-external-links-research/0.1 (academic replication script)"
REST_HTML = "https://en.wikipedia.org/api/rest_v1/page/html/{title}"

API = "https://en.wikipedia.org/w/api.php"
STEP_MONTHS = {"yearly": 12, "quarterly": 3, "monthly": 1}

MARKER_WORDS = ("official", "website", "homepage", "url")  # paper's high-precision markers


# --------------------------------------------------------------------------- fetching
def fetch_article_html(title: str, session: Optional[requests.Session] = None, retries: int = 6,
                       revision: Optional[str] = None) -> str:
    """Fetch Parsoid HTML for an English Wikipedia article (the same HTML flavour
    as the WikiHist.html dump, where external links carry rel="mw:ExtLink").
    Pass `revision` (a revision ID) to get a past version instead of the latest.
    On 429/503 it waits for the server's Retry-After (or exponential backoff) and retries."""
    s = session or requests.Session()
    url = REST_HTML.format(title=quote(title.replace(" ", "_"), safe=""))
    if revision:
        url += f"/{revision}"
    for attempt in range(retries):
        r = s.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        if r.status_code == 200:
            return r.text
        if r.status_code in (429, 503) and attempt < retries - 1:
            ra = r.headers.get("Retry-After", "")
            time.sleep(min(float(ra), 60) if ra.isdigit() else min(2 ** (attempt + 1), 60))
            continue
        r.raise_for_status()
    return ""


# --------------------------------------------------------------------------- snapshots (past versions)
def snapshot_dates(start: date, end: date, freq: str) -> list[date]:
    """start, start+step, ... while <= end (month-end aware: Dec 31 stays Dec 31); end is always included."""
    step, out, k = STEP_MONTHS[freq], [], 0
    while True:
        m = start.month - 1 + k * step
        y, mo = start.year + m // 12, m % 12 + 1
        d = date(y, mo, min(start.day, calendar.monthrange(y, mo)[1]))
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


def revisions_between(session: requests.Session, page_id: int, since: date,
                      until: Optional[date] = None) -> list[tuple[str, str]]:
    """Every revision of a page, oldest first, as (revision_id, timestamp): the version that was live
    on `since` (it stays the article until the first later edit) plus every edit after `since`
    up to `until` (default: now)."""
    out: list[tuple[str, str]] = []
    base = revision_at(session, page_id, since)
    if base:
        out.append(base)
    params = {"action": "query", "pageids": page_id, "prop": "revisions", "rvprop": "ids|timestamp",
              "rvlimit": 500, "rvdir": "newer",
              "rvstart": datetime(since.year, since.month, since.day, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if until:
        params["rvend"] = datetime(until.year, until.month, until.day, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    seen = {r[0] for r in out}
    while True:
        j = api_get(session, params)
        pages = j.get("query", {}).get("pages", [])
        for r in (pages[0].get("revisions") or []) if pages else []:
            if str(r["revid"]) not in seen:
                out.append((str(r["revid"]), r["timestamp"]))
                seen.add(str(r["revid"]))
        if "continue" not in j:
            return out
        params.update(j["continue"])
        time.sleep(0.2)


# --------------------------------------------------------------------------- parsing
@dataclass
class ExtLink:
    article: str
    url: str
    anchor_text: str
    location: str          # infobox | body | references
    row_context: str       # text of the enclosing <tr> (used for official-link features)
    page_id: str = ""      # stable page key (survives renames)
    revision_id: str = ""  # exact version the links were extracted from


def parse_page_ids(soup: BeautifulSoup) -> tuple[str, str]:
    """Page ID from <meta property="mw:pageId">; revision ID from <html about=".../revision/NNN">."""
    meta = soup.find("meta", attrs={"property": "mw:pageId"})
    page_id = meta.get("content", "") if meta else ""
    m = re.search(r"/revision/(\d+)", (soup.html.get("about", "") if soup.html else ""))
    return page_id, (m.group(1) if m else "")


def _is_external_link(a: Tag) -> bool:
    href = a.get("href", "")
    rel = a.get("rel") or []
    if "mw:ExtLink" in rel:                      # Parsoid HTML
        return True
    classes = a.get("class") or []
    if "external" in classes:                    # legacy parser HTML fallback
        return True
    return href.startswith(("http://", "https://", "//")) and "mw:WikiLink" not in rel


def _normalise_url(href: str) -> str:
    return "https:" + href if href.startswith("//") else href


def _location(a: Tag) -> str:
    """Partition by position on the page, as in the paper: infobox / references / body.
    Infobox is checked first (infoboxes can themselves contain cited refs)."""
    for parent in a.parents:
        if not isinstance(parent, Tag):
            continue
        classes = set(parent.get("class") or [])
        if parent.name == "table" and "infobox" in classes:
            return "infobox"
    for parent in a.parents:
        if not isinstance(parent, Tag):
            continue
        classes = set(parent.get("class") or [])
        typeof = parent.get("typeof") or ""
        if (parent.name in ("ol", "div") and ({"references", "mw-references"} & classes)) \
                or "mw:Extension/references" in typeof:
            return "references"
    return "body"                                 # includes "External links" / "See also" sections


def _row_context(a: Tag) -> str:
    tr = a.find_parent("tr")
    return tr.get_text(" ", strip=True) if tr else ""


def extract_external_links(article: str, html: str) -> list[ExtLink]:
    soup = BeautifulSoup(html, "lxml")
    page_id, revision_id = parse_page_ids(soup)
    out: list[ExtLink] = []
    for a in soup.find_all("a", href=True):
        if not _is_external_link(a):
            continue
        loc = _location(a)
        out.append(ExtLink(
            article=article,
            url=_normalise_url(a["href"]),
            anchor_text=a.get_text(" ", strip=True),
            location=loc,
            row_context=_row_context(a) if loc == "infobox" else "",
            page_id=page_id,
            revision_id=revision_id,
        ))
    return out


# --------------------------------------------------------------------------- official-link features
def char_ngrams(text: str, ns=(1, 2, 3, 4)) -> set[str]:
    t = text.lower()
    return {t[i:i + n] for n in ns for i in range(len(t) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def official_features(link: ExtLink) -> list[float]:
    """Features in the spirit of paper Sec. 3.4. The paper says '10 features' but lists the
    groups, not every feature, so this version has 12: 1 + 3 + 4 + 4.
      - URL path length
      - Jaccard(title, domain), Jaccard(anchor, domain), Jaccard(title, path)
      - Jaccard(marker word, anchor) for each of 4 marker words
      - Jaccard(marker word, row context) for each of 4 marker words
    """
    u = urlparse(link.url)
    domain, path = u.netloc.lower().removeprefix("www."), u.path
    title_ng = char_ngrams(link.article)
    anchor_ng = char_ngrams(link.anchor_text)
    ctx_ng = char_ngrams(link.row_context)
    feats = [
        float(len(path)),
        jaccard(title_ng, char_ngrams(domain)),
        jaccard(anchor_ng, char_ngrams(domain)),
        jaccard(title_ng, char_ngrams(path)),
    ]
    feats += [jaccard(char_ngrams(w), anchor_ng) for w in MARKER_WORDS]
    feats += [jaccard(char_ngrams(w), ctx_ng) for w in MARKER_WORDS]
    return feats


def train_official_classifier(labeled_csv: str, model_out: str) -> None:
    """Train the random forest. `labeled_csv` columns: article,url,anchor_text,row_context,label
    where label is 'official' or 'other' (the paper hand-labeled 2,000 infobox links)."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_validate

    rows = list(csv.DictReader(open(labeled_csv, newline="", encoding="utf-8")))
    X = np.array([official_features(ExtLink(r["article"], r["url"], r["anchor_text"], "infobox",
                                            r["row_context"])) for r in rows])
    y = np.array([r["label"] == "official" for r in rows])
    clf = RandomForestClassifier(n_estimators=300, random_state=0, class_weight="balanced")
    cv = cross_validate(clf, X, y, cv=5, scoring=("precision", "recall", "f1"))
    for m in ("precision", "recall", "f1"):
        print(f"5-fold {m}: {cv['test_' + m].mean():.3f} (SD {cv['test_' + m].std():.3f})")
    clf.fit(X, y)
    with open(model_out, "wb") as f:
        pickle.dump(clf, f)
    print("saved", model_out)


# --------------------------------------------------------------------------- CLI
def _parse_dates(a, p) -> Optional[list[date]]:
    """Snapshot dates from --date / --start/--end/--freq; None = current-version mode."""
    if a.date and (a.start or a.end):
        p.error("use either --date, or --start/--end/--freq, not both")
    if a.date:
        return sorted({date.fromisoformat(x.strip()) for chunk in a.date for x in chunk.split(",") if x.strip()})
    if a.start or a.end:
        if not (a.start and a.end):
            p.error("--start and --end go together")
        return snapshot_dates(date.fromisoformat(a.start), date.fromisoformat(a.end), a.freq)
    return None


def _official(clf, l: ExtLink):
    if clf is not None and l.location == "infobox":
        return int(clf.predict([official_features(l)])[0])
    return ""


def main(argv: Optional[Iterable[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("titles", nargs="*", help="Article titles")
    p.add_argument("--titles-file", help="File with one article title per line")
    p.add_argument("-o", "--output", default="-", help="CSV output path (default stdout)")
    p.add_argument("--date", action="append", metavar="YYYY-MM-DD",
                   help="Get the article as of this date (repeatable, or comma-separated)")
    p.add_argument("--start", help="Range of dates: first date (with --end and --freq)")
    p.add_argument("--end", help="Range of dates: last date (always included)")
    p.add_argument("--freq", choices=list(STEP_MONTHS), default="yearly", help="Spacing for --start/--end")
    p.add_argument("--all-revisions", action="store_true",
                   help="Get EVERY version (every edit) of each article from --since to --until, not just dates")
    p.add_argument("--since", default="2019-01-01", metavar="YYYY-MM-DD",
                   help="With --all-revisions: first date (default 2019-01-01)")
    p.add_argument("--until", metavar="YYYY-MM-DD", help="With --all-revisions: last date (default: now)")
    p.add_argument("--max-revisions", type=int, metavar="N",
                   help="With --all-revisions: skip articles that have more than N revisions in the range")
    p.add_argument("--model", help="Pickled official-link classifier; adds an is_official column")
    p.add_argument("--train", help="Labeled CSV to train the official-link classifier (needs --model for output)")
    p.add_argument("--delay", type=float, default=0.5, help="Seconds between requests")
    p.add_argument("--resume", action="store_true",
                   help="Append to an existing -o file, skipping what is already in it")
    args = p.parse_args(argv)

    if args.train:
        if not args.model:
            p.error("--train requires --model OUTPUT.pkl")
        train_official_classifier(args.train, args.model)
        return 0

    titles = list(args.titles)
    if args.titles_file:
        titles += [l.strip() for l in open(args.titles_file, encoding="utf-8") if l.strip()]
    if not titles:
        p.error("give at least one title")
    dates = _parse_dates(args, p)
    if args.all_revisions and dates is not None:
        p.error("--all-revisions cannot be combined with --date/--start/--end")
    dated = dates is not None or args.all_revisions   # output has snapshot_date + revision_timestamp

    clf = pickle.load(open(args.model, "rb")) if args.model else None
    fields = ["article", "page_id", "revision_id", "url", "anchor_text", "location", "is_official"]
    if dates:
        fields = ["snapshot_date", "revision_timestamp"] + fields
    elif args.all_revisions:
        fields = ["revision_timestamp"] + fields      # every version: no snapshot_date needed
    if dates:
        print(f"{len(titles)} articles x {len(dates)} snapshots: {dates[0]} .. {dates[-1]}", file=sys.stderr)

    done: set[tuple[str, str]] = set()      # (page_id, snapshot_date) in dated mode; (article, "") in current mode
    seen_pages: set[str] = set()   # different titles/redirects can resolve to the same page
    resuming = args.resume and args.output != "-" and os.path.exists(args.output)
    if resuming:
        for r in csv.DictReader(open(args.output, newline="", encoding="utf-8")):
            done.add((r["page_id"], r.get("snapshot_date") or r.get("revision_timestamp", "")) if dated
                     else (r["article"], ""))
            if not dated:
                seen_pages.add(r["page_id"])
        print(f"resuming: {len(done)} already in {args.output}", file=sys.stderr)
    out = sys.stdout if args.output == "-" else open(args.output, "a" if resuming else "w",
                                                     newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    if not resuming:
        w.writeheader()

    session = requests.Session()
    failed = 0

    if args.all_revisions:
        # ------------------------------------------------ every revision from --since to --until
        since = date.fromisoformat(args.since)
        until = date.fromisoformat(args.until) if args.until else None
        ids = resolve_titles(session, titles)
        for t in titles:
            if t not in ids:
                print(f"[skip] {t}: page not found", file=sys.stderr)
                continue
            pid, cur_title = ids[t]
            if str(pid) in seen_pages:
                print(f"[skip] {t}: duplicate of page_id {pid}", file=sys.stderr)
                continue
            seen_pages.add(str(pid))
            try:
                revs = revisions_between(session, pid, since, until)
            except requests.RequestException as e:
                print(f"[FAILED] {t}: listing revisions: {e}", file=sys.stderr)
                failed += 1
                continue
            if args.max_revisions and len(revs) > args.max_revisions:
                print(f"[skip] {t}: {len(revs)} revisions (more than --max-revisions {args.max_revisions})",
                      file=sys.stderr)
                continue
            print(f"{t}: {len(revs)} revisions to fetch", file=sys.stderr)
            n_ok = 0
            for revid, rts in revs:
                if (str(pid), rts) in done:
                    continue
                try:
                    links = extract_external_links(t, fetch_article_html(cur_title, session, revision=revid))
                except requests.RequestException as e:
                    print(f"[FAILED] {t} rev {revid} ({rts}): {e}", file=sys.stderr)
                    failed += 1
                    continue
                for l in links:
                    row = asdict(l)
                    row.update(revision_timestamp=rts, page_id=pid,
                               revision_id=revid, is_official=_official(clf, l))
                    w.writerow(row)
                out.flush()
                n_ok += 1
                time.sleep(args.delay)
            print(f"{t}: {n_ok}/{len(revs)} revisions saved", file=sys.stderr)
    elif dates is None:
        # ------------------------------------------------ current version of each article
        for t in titles:
            if (t, "") in done:
                continue
            try:
                html = fetch_article_html(t, session)
            except requests.RequestException as e:
                print(f"[FAILED] {t}: {e}", file=sys.stderr)
                failed += 1
                continue
            links = extract_external_links(t, html)
            if not links:
                print(f"[no external links] {t}", file=sys.stderr)
                time.sleep(args.delay)
                continue
            pid = links[0].page_id
            if pid and pid in seen_pages:
                print(f"[skip] {t}: duplicate of page_id {pid}", file=sys.stderr)
                continue
            seen_pages.add(pid)
            for l in links:
                row = asdict(l)
                row["is_official"] = _official(clf, l)
                w.writerow(row)
            print(f"{t}: {len(links)} external links", file=sys.stderr)
            time.sleep(args.delay)
    else:
        # ------------------------------------------------ versions at specific dates
        ids = resolve_titles(session, titles)
        for t in titles:
            if t not in ids:
                print(f"[skip] {t}: page not found", file=sys.stderr)
        for t in titles:
            if t not in ids:
                continue
            pid, cur_title = ids[t]
            if str(pid) in seen_pages:
                print(f"[skip] {t}: duplicate of page_id {pid}", file=sys.stderr)
                continue
            seen_pages.add(str(pid))
            by_rev: dict[str, list[ExtLink]] = {}   # consecutive snapshots often share a revision
            n_snap = 0
            for d in dates:
                if (str(pid), d.isoformat()) in done:
                    continue
                try:
                    rev = revision_at(session, pid, d)
                    if rev is None:
                        print(f"  {t} @ {d}: page did not exist yet", file=sys.stderr)
                        continue
                    revid, rts = rev
                    if revid not in by_rev:
                        by_rev[revid] = extract_external_links(t, fetch_article_html(cur_title, session, revision=revid))
                        time.sleep(args.delay)
                    for l in by_rev[revid]:
                        row = asdict(l)
                        row.update(snapshot_date=d.isoformat(), revision_timestamp=rts, page_id=pid,
                                   revision_id=revid, is_official=_official(clf, l))
                        w.writerow(row)
                    n_snap += 1
                except requests.RequestException as e:
                    print(f"[FAILED] {t} @ {d}: {e}", file=sys.stderr)
                    failed += 1
            print(f"{t}: {n_snap} snapshots, {len(by_rev)} distinct revisions", file=sys.stderr)

    if out is not sys.stdout:
        out.close()
    if failed:
        print(f"\n{failed} FAILED (network/rate limit). Re-run the same command with --resume "
              f"to fetch only those.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
