"""
Collapse duplicate external links (http vs https, www vs bare, trailing slash, tracking params,
web.archive.org wrappers, ... and optionally real HTTP redirects) into one canonical entry.

Input : CSV from extract_external_links.py  (article,url,anchor_text,location,is_official)
Output: <prefix>_dedup.csv   one row per UNIQUE link per article (no counts)  <- default
        with --aggregates also: <prefix>_clean.csv (all rows + canonical_url/site),
        <prefix>_unique.csv and <prefix>_sites.csv (counts across articles)

Usage:
  python clean_links.py links.csv -o out/links
  python clean_links.py links.csv -o out/links --resolve-redirects     # follows redirects (network, slow)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests
import tldextract

# Offline: use the suffix list bundled with tldextract, never fetch it.
# include_psl_private_domains: treat foo.blogspot.com / bar.blogspot.com / x.github.io as distinct sites.
_TLD = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)

USER_AGENT = "wiki-external-links-research/0.1 (academic replication script)"

TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "mc_cid", "mc_eid", "igshid", "ref", "ref_src",
    "_ga", "_gl", "cmpid", "campaign", "source", "spm", "share", "feature",
}
TRACKING_PREFIXES = ("utm_", "pk_", "hsa_", "mkt_", "ga_")

# web.archive.org/web/20190101000000/https://example.com/x  (also archive.org/wayback/..., id_ / if_ flags)
_ARCHIVE_RE = re.compile(r"^https?://(?:www\.)?web\.archive\.org/web/\d{1,14}[a-z_]*/(https?:?/?/?.+)$", re.I)
_INDEX_RE = re.compile(r"/index\.(?:html?|php|asp|aspx|jsp)$", re.I)
# Hosts whose www/m/mobile prefix is purely cosmetic
_COSMETIC_SUBDOMAINS = ("www.", "m.", "mobile.")


def unwrap_archive(url: str) -> str:
    """web.archive.org snapshot URLs point at the *original* site; unwrap so they merge with it."""
    m = _ARCHIVE_RE.match(url)
    if not m:
        return url
    inner = m.group(1)
    # archive.org sometimes collapses '//' to '/'
    inner = re.sub(r"^(https?):/{1,2}", r"\1://", inner, flags=re.I)
    return inner


def canonicalize_url(url: str) -> Optional[str]:
    """Return a scheme-less canonical key 'host/path?query', or None if the URL is unusable."""
    url = url.strip()
    if not url:
        return None
    if url.startswith("//"):
        url = "https:" + url
    url = unwrap_archive(url)
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None  # mailto:, ftp:, javascript:, ...

    host = parts.hostname.lower().rstrip(".")
    for pre in _COSMETIC_SUBDOMAINS:
        if host.startswith(pre) and host.count(".") >= 2:
            host = host[len(pre):]
            break
    try:
        port_n = parts.port
    except ValueError:
        return None  # malformed port, e.g. 'http://host:10.1017/...': unusable
    port = f":{port_n}" if port_n and port_n not in (80, 443) else ""

    path = re.sub(r"/{2,}", "/", parts.path) or "/"
    q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
         if k.lower() not in TRACKING_PARAMS and not k.lower().startswith(TRACKING_PREFIXES)]
    query = urlencode(sorted(q))

    # '/x/index.html' == '/x/', but only when there is no query: '/w/index.php?title=X' is a real script call.
    if not query:
        path = _INDEX_RE.sub("/", path)
    if len(path) > 1:
        path = path.rstrip("/")

    # fragment dropped on purpose (same page); scheme dropped so http/https merge
    return urlunsplit(("", host + port, path, query, "")).lstrip("/")


# Wikimedia-owned hosts are not "external" content (Web2Wiki's domain table also excludes wikipedia.org
# and wikidata.org). Matches the host itself and any subdomain, e.g. de.wikipedia.org, geohack.toolforge.org.
WIKIMEDIA_DOMAINS = (
    "wikipedia.org", "wikidata.org", "wikimedia.org", "wikimediafoundation.org", "mediawiki.org",
    "wikibooks.org", "wikinews.org", "wikiquote.org", "wikisource.org", "wikiversity.org",
    "wikivoyage.org", "wiktionary.org", "wikifunctions.org", "toolforge.org", "wmflabs.org",
)


def is_wikimedia(canonical: str) -> bool:
    host = canonical.split("/", 1)[0].split(":")[0]
    return any(host == d or host.endswith("." + d) for d in WIKIMEDIA_DOMAINS)


def site_of(canonical: str) -> str:
    """Registered domain (e.g. 'news.bbc.co.uk/x' -> 'bbc.co.uk'), the 'same website' level."""
    host = canonical.split("/", 1)[0].split(":")[0]
    ext = _TLD(host)
    return ext.registered_domain or host


# --------------------------------------------------------------------------- redirects (optional)
def resolve_redirect(url: str, timeout: float = 8.0) -> str:
    """Follow redirects and return the final URL; on any failure return the input."""
    s = requests.Session()
    h = {"User-Agent": USER_AGENT}
    try:
        r = s.head(url, headers=h, timeout=timeout, allow_redirects=True)
        if r.status_code >= 400 or r.status_code == 405:  # some servers reject HEAD
            r = s.get(url, headers=h, timeout=timeout, allow_redirects=True, stream=True)
            r.close()
        return r.url
    except requests.RequestException:
        return url


def resolve_all(urls: list[str], cache_path: str, workers: int = 16) -> dict[str, str]:
    cache: dict[str, str] = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
    todo = [u for u in urls if u not in cache]
    print(f"resolving {len(todo)} URLs ({len(urls) - len(todo)} cached)...", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for u, final in zip(todo, ex.map(resolve_redirect, todo)):
            cache[u] = final
    json.dump(cache, open(cache_path, "w", encoding="utf-8"))
    return cache


# --------------------------------------------------------------------------- main
def clean(input_csv: str, prefix: str, resolve: bool, workers: int, aggregates: bool = False,
          keep_wikimedia: bool = False, simple: bool = False) -> None:
    rows = list(csv.DictReader(open(input_csv, newline="", encoding="utf-8")))
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)

    # Pass 1: offline canonicalization
    for r in rows:
        r["canonical_url"] = canonicalize_url(r["url"]) or ""

    # Pass 2 (optional): resolve redirects once per distinct canonical URL, then re-canonicalize
    if resolve:
        distinct = sorted({r["canonical_url"] for r in rows if r["canonical_url"]})
        cache = resolve_all(["https://" + c for c in distinct], prefix + "_redirect_cache.json", workers)
        for r in rows:
            if r["canonical_url"]:
                final = cache.get("https://" + r["canonical_url"], "https://" + r["canonical_url"])
                r["canonical_url"] = canonicalize_url(final) or r["canonical_url"]

    for r in rows:
        r["site"] = site_of(r["canonical_url"]) if r["canonical_url"] else ""

    dropped = [r for r in rows if not r["canonical_url"]]
    rows = [r for r in rows if r["canonical_url"]]
    n_wm = 0
    if not keep_wikimedia:
        n_wm = sum(is_wikimedia(r["canonical_url"]) for r in rows)
        rows = [r for r in rows if not is_wikimedia(r["canonical_url"])]
    if not rows:
        sys.exit(f"No usable links in {input_csv} (empty file, or every URL was invalid).")

    # ---- default output: every unique link per article, no counts ----
    def best_url(variants: list[str]) -> str:
        """Representative original URL: prefer live-site https over archive wrappers, then shortest."""
        return sorted(variants, key=lambda u: ("web.archive.org" in u, not u.startswith("https"), len(u)))[0]

    by_article: dict[tuple, dict] = {}
    for r in rows:
        # snapshot_date (historical runs) keeps the same link in different years as separate rows
        key = (r.get("page_id") or r["article"], r.get("snapshot_date") or r.get("revision_timestamp", ""),
               r["canonical_url"])
        e = by_article.setdefault(key, {
            "snapshot_date": r.get("snapshot_date", ""), "revision_timestamp": r.get("revision_timestamp", ""),
            "article": r["article"], "page_id": r.get("page_id", ""), "revision_id": r.get("revision_id", ""),
            "canonical_url": r["canonical_url"], "site": r["site"], "_variants": [], "_locs": set(),
            "anchor_text": r.get("anchor_text", ""), "is_official": "",
        })
        e["_variants"].append(r["url"])
        e["_locs"].add(r["location"])
        if str(r.get("is_official", "")) == "1":
            e["is_official"] = "1"
    dedup = []
    for e in by_article.values():
        e["url"] = best_url(e.pop("_variants"))
        e["location"] = "|".join(sorted(e.pop("_locs")))
        dedup.append(e)
    dedup.sort(key=lambda e: (e["article"], e["snapshot_date"] or e["revision_timestamp"], e["canonical_url"]))
    cols = ["article", "page_id", "revision_id", "url", "canonical_url", "site", "anchor_text", "location",
            "is_official"]
    if "snapshot_date" in rows[0]:
        cols = ["snapshot_date", "revision_timestamp"] + cols
    elif "revision_timestamp" in rows[0]:      # every-version runs: no snapshot_date column
        cols = ["revision_timestamp"] + cols
    with open(prefix + "_dedup.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(dedup)
    print(f"{len(rows)} links -> {len(dedup)} unique links across "
          f"{len({e['article'] for e in dedup})} articles ({len(dropped)} unusable and {n_wm} Wikimedia-owned "
          f"links dropped) -> {prefix}_dedup.csv",
          file=sys.stderr)
    if simple:
        # Compact file: one row per unique URL per article version, only the core columns.
        # Snapshot runs (monthly etc.): the first column is the month and year the snapshot was taken
        # (snapshot_month, YYYY-MM), one row per URL per article per month. Every-version runs have no
        # snapshot date, so they keep revision_timestamp and one row per URL per version.
        by_month = "snapshot_date" in rows[0]
        scols = ["snapshot_month" if by_month else "revision_timestamp",
                 "article", "page_id", "revision_id", "url", "anchor_text", "location"]
        seen_simple: set[tuple] = set()
        simple_rows = []
        for e in dedup:
            if by_month:
                e["snapshot_month"] = e["snapshot_date"][:7]
            k = (e["page_id"] or e["article"], e["snapshot_month"] if by_month else e["revision_id"],
                 e["canonical_url"])
            if k not in seen_simple:
                seen_simple.add(k)
                simple_rows.append(e)
        with open(prefix + "_simple.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=scols, extrasaction="ignore")
            w.writeheader()
            w.writerows(simple_rows)
        print(f"{len(simple_rows)} rows -> {prefix}_simple.csv", file=sys.stderr)
    if not aggregates:
        return

    # ---- optional: cross-article aggregates with counts (--aggregates) ----
    with open(prefix + "_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def aggregate(key: str, path: str, extra_variants: bool) -> int:
        g: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            g[r[key]].append(r)
        with open(path, "w", newline="", encoding="utf-8") as f:
            cols = [key, "n_links", "n_articles", "locations", "any_official", "articles_sample"]
            if extra_variants:
                cols.append("n_original_variants")
                cols.append("original_variants_sample")
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for k, rs in sorted(g.items(), key=lambda kv: -len(kv[1])):
                # count articles by stable page_id when present (falls back to title for old CSVs)
                n_pages = len({r.get("page_id") or r["article"] for r in rs})
                arts = sorted({r["article"] for r in rs})
                row = {
                    key: k,
                    "n_links": len(rs),
                    "n_articles": n_pages,
                    "locations": "|".join(sorted({r["location"] for r in rs})),
                    "any_official": int(any(str(r.get("is_official", "")) == "1" for r in rs)),
                    "articles_sample": "|".join(arts[:5]),
                }
                if extra_variants:
                    variants = sorted({r["url"] for r in rs})
                    row["n_original_variants"] = len(variants)
                    row["original_variants_sample"] = " | ".join(variants[:5])
                w.writerow(row)
        return len(g)

    n_unique = aggregate("canonical_url", prefix + "_unique.csv", True)
    n_sites = aggregate("site", prefix + "_sites.csv", False)
    print(f"aggregates: {n_unique} canonical URLs, {n_sites} sites", file=sys.stderr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input_csv")
    p.add_argument("-o", "--output-prefix", default="links", help="Output path prefix (default: links)")
    p.add_argument("--resolve-redirects", action="store_true", help="Follow HTTP redirects (network, slow)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--aggregates", action="store_true",
                   help="Also write _clean/_unique/_sites CSVs with counts across articles")
    p.add_argument("--keep-wikimedia", action="store_true",
                   help="Keep links to Wikimedia-owned sites (wikipedia.org, wikidata.org, toolforge.org, ...); dropped by default")
    p.add_argument("--simple", action="store_true",
                   help="Also write <prefix>_simple.csv: revision_timestamp, article, page_id, revision_id, url, anchor_text, location")
    a = p.parse_args()
    clean(a.input_csv, a.output_prefix, a.resolve_redirects, a.workers, a.aggregates, a.keep_wikimedia, a.simple)
