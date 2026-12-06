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
import threading
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from datetime import date, datetime, timezone
from typing import Iterable, Optional
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup, Tag

from clean_links import canonicalize_url, is_wikimedia

# Wikimedia asks API clients to send a descriptive User-Agent, ideally with a contact detail.
def _make_ua(contact: str = "") -> str:
    return "wiki-external-links-research/0.1 (academic replication script" + (f"; {contact}" if contact else "") + ")"


def _read_contact_file() -> str:
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".wiki_contact"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


# Optional contact detail for Wikimedia (they ask API clients to include one). Never hard-coded here.
# Order: --contact "..."  >  WIKI_CONTACT environment variable  >  a git-ignored file named .wiki_contact.
USER_AGENT = _make_ua(os.environ.get("WIKI_CONTACT") or _read_contact_file())


_tls = threading.local()


def _fetch_version(title: str, cur_title: str, revid: str, delay: float,
                   session: Optional[requests.Session] = None) -> list:
    """Download one revision's HTML and extract its links, then pause `delay` seconds.
    Worker threads each get their own requests.Session."""
    if session is None:
        if not hasattr(_tls, "session"):
            _tls.session = requests.Session()
        session = _tls.session
    links = extract_external_links(title, fetch_article_html(cur_title, session, revision=revid))
    time.sleep(delay)
    return links


def set_contact(contact: str) -> None:
    global USER_AGENT
    USER_AGENT = _make_ua(contact)


WAITS = {"n": 0, "seconds": 0.0}   # how often and how long we waited on Wikipedia (rate limits, resets)


def _wait(seconds: float, why: str) -> None:
    WAITS["n"] += 1
    WAITS["seconds"] += seconds
    print(f"  [wait {seconds:.0f}s] {why}", file=sys.stderr)
    time.sleep(seconds)
REST_HTML = "https://en.wikipedia.org/api/rest_v1/page/html/{title}"

API = "https://en.wikipedia.org/w/api.php"
STEP_MONTHS = {"yearly": 12, "quarterly": 3, "monthly": 1}

MARKER_WORDS = ("official", "website", "homepage", "url")  # paper's high-precision markers


# --------------------------------------------------------------------------- fetching
class RevisionHidden(Exception):
    """The revision's text is hidden (revision-deleted/suppressed): Wikipedia answers 403 and it never
    becomes available, so retrying is pointless. Callers skip the version and note it."""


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
        try:
            r = s.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt < retries - 1:
                _wait(min(2 ** (attempt + 1), 60), f"{type(e).__name__} on '{title}' rev {revision}, retrying")
                continue
            raise
        if r.status_code == 200:
            return r.text
        if r.status_code == 403 and revision and "rest-permission-denied-revision" in r.text:
            raise RevisionHidden(f"revision {revision} of '{title}' is hidden (deleted text)")
        if r.status_code in (429, 503) and attempt < retries - 1:
            ra = r.headers.get("Retry-After", "")
            _wait(min(float(ra), 60) if ra.isdigit() else min(2 ** (attempt + 1), 60),
                  f"HTTP {r.status_code} on '{title}' rev {revision}")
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
        try:
            r = session.get(API, params={**params, "format": "json", "formatversion": 2},
                            headers={"User-Agent": USER_AGENT}, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt < retries - 1:
                _wait(min(2 ** (attempt + 1), 60), f"{type(e).__name__} on API call, retrying")
                continue
            raise
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 503) and attempt < retries - 1:
            ra = r.headers.get("Retry-After", "")
            _wait(min(float(ra), 60) if ra.isdigit() else min(2 ** (attempt + 1), 60),
                  f"HTTP {r.status_code} on API call")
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


def versions_at_dates(revs: list[tuple[str, str]], dates: list[date]) -> list[tuple[date, str, str]]:
    """For each date: (date, revision_id, timestamp) of the newest revision at or before 00:00 UTC of that
    date (the newest revision for today or later). Dates before the page existed are left out.
    Same rule as revision_at, but computed from one revision listing instead of one API call per date."""
    stamps = [r[1] for r in revs]
    out = []
    for d in dates:
        i = len(revs) - 1 if d >= date.today() else bisect_right(stamps, d.strftime("%Y-%m-%dT00:00:00Z")) - 1
        if i >= 0:
            out.append((d, revs[i][0], revs[i][1]))
    return out


def _fetch_many(title: str, cur_title: str, revids: list[str], workers: int, delay: float,
                session: requests.Session) -> list[tuple[str, object]]:
    """Download several revisions (in parallel if workers > 1). Returns [(revision_id, links or exception)]."""
    def one(rv):
        return _fetch_version(title, cur_title, rv, delay, session if workers <= 1 else None)
    out: list[tuple[str, object]] = []
    if workers <= 1:
        for rv in revids:
            try:
                out.append((rv, one(rv)))
            except (requests.RequestException, RevisionHidden) as e:
                out.append((rv, e))
        return out
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [(rv, ex.submit(one, rv)) for rv in revids]
        for rv, f in futs:
            try:
                out.append((rv, f.result()))
            except (requests.RequestException, RevisionHidden) as e:
                out.append((rv, e))
    return out


def link_key(links, scope: str = "all") -> frozenset:
    """The set of canonical, non-Wikimedia URLs of a version. scope 'references' = reference section only.
    Two versions with the same key have the same links, so the later one is not a change."""
    keys = set()
    for l in links:
        if scope == "references" and l.location != "references":
            continue
        c = canonicalize_url(l.url)
        if c and not is_wikimedia(c):
            keys.add(c)
    return frozenset(keys)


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
    p.add_argument("--only-changes", nargs="?", const="all", choices=["all", "references"], metavar="{all,references}",
                   help="With --date/--start/--end: save a snapshot only if its links differ from the previous "
                        "saved snapshot of the same article (the first one is always saved). "
                        "'references' compares only the reference-section links; default 'all' compares every external link.")
    p.add_argument("--model", help="Pickled official-link classifier; adds an is_official column")
    p.add_argument("--train", help="Labeled CSV to train the official-link classifier (needs --model for output)")
    p.add_argument("--delay", type=float, default=0.5, help="Seconds between requests")
    p.add_argument("--workers", type=int, default=1, metavar="N",
                   help="Download N versions at the same time (default 1; works with --all-revisions and --start/--end/--date). "
                        "Each worker still waits --delay after each download. Keep N small (2-4) to be polite to Wikipedia.")
    p.add_argument("--contact", metavar="TEXT",
                   help="Contact detail to put in the User-Agent sent to Wikipedia (e.g. a project page or email "
                        "you choose). Also settable with the WIKI_CONTACT environment variable.")
    p.add_argument("--resume", action="store_true",
                   help="Append to an existing -o file, skipping what is already in it")
    args = p.parse_args(argv)
    if args.contact:
        set_contact(args.contact)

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
    if args.only_changes and dates is None:
        p.error("--only-changes needs --date or --start/--end/--freq")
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
    if args.output != "-":
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)   # e.g. -o data/out.csv
    out = sys.stdout if args.output == "-" else open(args.output, "a" if resuming else "w",
                                                     newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    if not resuming:
        w.writeheader()

    session = requests.Session()
    failed = 0
    n_hidden = 0     # versions whose text Wikipedia has deleted (skipped, not an error)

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
            n_ok, t_start, w_n, w_s = 0, time.time(), WAITS["n"], WAITS["seconds"]
            todo = [(revid, rts) for revid, rts in revs if (str(pid), rts) not in done]
            # Fetch in small windows so Ctrl+C stops quickly; rows are still written in version order.
            window = max(1, args.workers) * 3
            for i in range(0, len(todo), window):
                chunk = todo[i:i + window]
                if args.workers <= 1:
                    results = (_fetch_version(t, cur_title, revid, args.delay, session) for revid, _ in chunk)
                    pairs = zip(chunk, results)
                else:
                    ex = ThreadPoolExecutor(max_workers=args.workers)
                    futs = [ex.submit(_fetch_version, t, cur_title, revid, args.delay) for revid, _ in chunk]
                    pairs = zip(chunk, futs)
                for (revid, rts), res in pairs:
                    try:
                        links = res.result() if hasattr(res, "result") else res
                    except RevisionHidden:
                        print(f"[hidden] {t} rev {revid} ({rts}): text deleted on Wikipedia, version skipped",
                              file=sys.stderr)
                        n_hidden += 1
                        continue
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
                if args.workers > 1:
                    ex.shutdown(wait=True)
            el = time.time() - t_start
            print(f"{t}: {n_ok}/{len(revs)} revisions saved in {el:.0f}s ({el / max(n_ok, 1):.1f}s per version; "
                  f"{WAITS['n'] - w_n} waits on Wikipedia totalling {WAITS['seconds'] - w_s:.0f}s)", file=sys.stderr)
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
        only = args.only_changes
        file_keys: dict[tuple[str, str], set] = {}    # resume + --only-changes: links of each saved snapshot
        known_keys: dict[tuple[str, str], set] = {}   # ... and of each saved revision
        if resuming and only:
            for r in csv.DictReader(open(args.output, newline="", encoding="utf-8")):
                a_ = file_keys.setdefault((r["page_id"], r["snapshot_date"]), set())
                b_ = known_keys.setdefault((r["page_id"], r["revision_id"]), set())
                if only == "references" and r["location"] != "references":
                    continue
                c = canonicalize_url(r["url"])
                if c and not is_wikimedia(c):
                    a_.add(c)
                    b_.add(c)
        ids = resolve_titles(session, titles)
        for t in titles:
            if t not in ids:
                print(f"[skip] {t}: page not found", file=sys.stderr)
        for t in titles:
            if t not in ids:
                continue
            pid, cur_title = ids[t]
            pid_s = str(pid)
            if pid_s in seen_pages:
                print(f"[skip] {t}: duplicate of page_id {pid}", file=sys.stderr)
                continue
            seen_pages.add(pid_s)
            try:   # one listing of the page's revisions replaces one API call per date
                revs = revisions_between(session, pid, dates[0], dates[-1] if dates[-1] < date.today() else None)
            except requests.RequestException as e:
                print(f"[FAILED] {t}: listing revisions: {e}", file=sys.stderr)
                failed += 1
                continue
            plan = versions_at_dates(revs, dates)         # [(date, revision_id, timestamp)] in date order
            need: list[str] = []                          # revisions still to download, in order of first use
            for d, revid, _ in plan:
                if (pid_s, d.isoformat()) in done or revid in need or (only and (pid_s, revid) in known_keys):
                    continue
                need.append(revid)
            results: dict[str, list] = {}
            failed_revs: set[str] = set()
            hidden_revs: set[str] = set()
            st = {"pos": 0, "prev": None, "kept": 0, "stop": False}
            t_start, w_n, w_s = time.time(), WAITS["n"], WAITS["seconds"]

            def advance() -> None:
                """Write snapshots in date order for as long as their revision has been downloaded."""
                while st["pos"] < len(plan) and not st["stop"]:
                    d, revid, rts = plan[st["pos"]]
                    ds = d.isoformat()
                    if (pid_s, ds) in done:                # already in the output file (resume)
                        if only:
                            st["prev"] = frozenset(file_keys.get((pid_s, ds), ()))
                    elif revid in hidden_revs:
                        pass                               # deleted text: nothing to save, nothing to wait for
                    elif revid in failed_revs:
                        if only:                           # keep order: resume continues from here
                            st["stop"] = True
                            return
                    elif revid in results:
                        links = results[revid]
                        if only:
                            key = link_key(links, only)
                            changed = st["prev"] is None or key != st["prev"]
                            st["prev"] = key
                        if not only or changed:
                            for l in links:
                                row = asdict(l)
                                row.update(snapshot_date=ds, revision_timestamp=rts, page_id=pid,
                                           revision_id=revid, is_official=_official(clf, l))
                                w.writerow(row)
                            out.flush()
                            st["kept"] += 1
                    elif only and (pid_s, revid) in known_keys:   # same revision as an already saved one
                        st["prev"] = frozenset(known_keys[(pid_s, revid)])
                    else:
                        return                             # not downloaded yet
                    st["pos"] += 1

            window = max(1, args.workers) * 3
            for i in range(0, len(need), window):
                chunk = need[i:i + window]
                for revid, res in _fetch_many(t, cur_title, chunk, args.workers, args.delay, session):
                    if isinstance(res, RevisionHidden):
                        print(f"[hidden] {t} rev {revid}: text deleted on Wikipedia, version skipped", file=sys.stderr)
                        n_hidden += 1
                        hidden_revs.add(revid)
                    elif isinstance(res, Exception):
                        print(f"[FAILED] {t} rev {revid}: {res}", file=sys.stderr)
                        failed += 1
                        failed_revs.add(revid)
                    else:
                        results[revid] = res
                advance()
                if st["stop"]:
                    break
            advance()
            el = time.time() - t_start
            before = len(dates) - len(plan)
            print(f"{t}: {len(plan)} snapshots ({before} dates before the page existed), "
                  f"{len({r for _, r, _ in plan})} distinct revisions, {st['kept']} saved"
                  f"{' (changes only)' if only else ''} in {el:.0f}s; "
                  f"{WAITS['n'] - w_n} waits on Wikipedia totalling {WAITS['seconds'] - w_s:.0f}s", file=sys.stderr)

    if out is not sys.stdout:
        out.close()
    if n_hidden:
        print(f"\n{n_hidden} versions skipped because Wikipedia has deleted their text (not an error).",
              file=sys.stderr)
    if failed:
        print(f"\n{failed} FAILED (network/rate limit). Re-run the same command with --resume "
              f"to fetch only those.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
