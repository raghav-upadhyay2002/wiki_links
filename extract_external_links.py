"""
Extract external links from English Wikipedia article HTML, following the method of
Piccardi, Redi, Colavizza & West (WWW '21), "On the Value of Wikipedia as a Gateway to the Web".

Paper's steps (Sec. 3.3-3.4) implemented here:
  1. Parse links from the article's *HTML* (not wikitext, which can miss hyperlinks).
  2. Classify every external link by position on the page: infobox | body | references.
  3. Among infobox links, flag "official" links (the entity's own website) with a
     random-forest classifier over 10-ish hand-built features (URL length, char n-gram
     Jaccard similarities, similarity to marker words such as "official"/"website").

Usage:
  python extract_external_links.py "Internet Archive" "Coursera" -o links.csv
  python extract_external_links.py --titles-file titles.txt -o links.csv
  python extract_external_links.py "Coursera" --train labeled.csv --model official.pkl  # see train_official_classifier
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass, asdict
from typing import Iterable, Optional
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup, Tag

# Identify the client generically (Wikimedia asks for a descriptive UA; no personal details).
USER_AGENT = "wiki-external-links-research/0.1 (academic replication script)"
REST_HTML = "https://en.wikipedia.org/api/rest_v1/page/html/{title}"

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
def main(argv: Optional[Iterable[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("titles", nargs="*", help="Article titles")
    p.add_argument("--titles-file", help="File with one article title per line")
    p.add_argument("-o", "--output", default="-", help="CSV output path (default stdout)")
    p.add_argument("--model", help="Pickled official-link classifier; adds an is_official column")
    p.add_argument("--train", help="Labeled CSV to train the official-link classifier (needs --model for output)")
    p.add_argument("--delay", type=float, default=0.5, help="Seconds between requests")
    p.add_argument("--resume", action="store_true",
                   help="Append to an existing -o file, skipping titles already in it")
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

    clf = pickle.load(open(args.model, "rb")) if args.model else None
    fields = ["article", "page_id", "revision_id", "url", "anchor_text", "location", "is_official"]
    seen_pages: set[str] = set()   # different titles/redirects can resolve to the same page
    done_titles: set[str] = set()
    resuming = args.resume and args.output != "-" and os.path.exists(args.output)
    if resuming:
        for r in csv.DictReader(open(args.output, newline="", encoding="utf-8")):
            done_titles.add(r["article"])
            seen_pages.add(r["page_id"])
        print(f"resuming: {len(done_titles)} articles already in {args.output}", file=sys.stderr)
    out = sys.stdout if args.output == "-" else open(args.output, "a" if resuming else "w",
                                                     newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    if not resuming:
        w.writeheader()

    session = requests.Session()
    failed: list[str] = []
    for t in titles:
        if t in done_titles:
            continue
        try:
            html = fetch_article_html(t, session)
        except requests.RequestException as e:
            print(f"[FAILED] {t}: {e}", file=sys.stderr)
            failed.append(t)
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
            row["is_official"] = ""
            if clf is not None and l.location == "infobox":
                row["is_official"] = int(clf.predict([official_features(l)])[0])
            w.writerow(row)
        print(f"{t}: {len(links)} external links", file=sys.stderr)
        time.sleep(args.delay)
    if out is not sys.stdout:
        out.close()
    if failed:
        print(f"\n{len(failed)} titles FAILED (network/rate limit). Re-run the same command with --resume "
              f"to fetch only those.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
