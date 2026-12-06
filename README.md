# wiki_links

Collect the external links (and references) of English Wikipedia articles, clean and de-duplicate
them, get articles **as they were on specific dates**, and track references over time.

The extraction method follows Piccardi, Redi, Colavizza & West, *On the Value of Wikipedia as a Gateway
to the Web* (WWW '21): links are read from the article's **HTML** (not wikitext, which can miss
hyperlinks) and classified by position on the page. The URL cleaning, date handling and reference
tracking are this project's own design (see [What comes from the papers](#what-comes-from-the-papers)).

## Files

```
wiki_links/
  extract_external_links.py   fetch articles (today, on dates, monthly, every version) and extract their links
  clean_links.py              merge duplicate links, drop Wikimedia-owned sites, write the simple output
  track_references.py         find references created in a time window and follow them to the present
  make_titles.py              pick random English Wikipedia article titles
  run_batches.sh              run a big collection in batches of 1000 articles, with cleaning, resumable
  titles/                     article lists: titles.txt (100), titles1000.txt, titles10000.txt, smaller test lists
  data/
    monthly10000_all_simple.csv   the 10,000-article monthly collection (final, simple format)
    batches/                      per-batch raw, _dedup, _simple files, logs and title lists (b01 .. b10)
    first100_runs/                the earlier 100-article runs (all months, and references-changed-only)
  archive/                    older outputs and test runs (not used by the scripts)
```

`data/` and `archive/` are not tracked by git (they are large). Scripts stay in the project folder so the
commands below work as written.

```
titles/*.txt ──► extract_external_links.py ──► links.csv ──► clean_links.py ──► <prefix>_dedup.csv / _simple.csv
titles/*.txt ──► track_references.py ──► tracked.csv
make_titles.py ──► titles/titles10000.txt ──► run_batches.sh ──► data/batches/ ──► data/monthly10000_all_simple.csv
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install requests beautifulsoup4 lxml tldextract
.venv/bin/pip install scikit-learn numpy      # only needed for the optional official-link classifier
```

Run everything with `.venv/bin/python` (or activate the environment first).

## 1. Extract links

Replace the placeholders in capitals. Titles are English Wikipedia article titles; redirects are followed.

```bash
# Today's version of one or more articles
python extract_external_links.py "ARTICLE TITLE" ["ANOTHER TITLE" ...] -o OUT.csv

# Today's version of many articles (titles file: one title per line)
python extract_external_links.py --titles-file titles/TITLES.txt -o OUT.csv

# The article as it was on specific dates (repeat --date, or comma-separate)
python extract_external_links.py "ARTICLE TITLE" --date YYYY-MM-DD --date YYYY-MM-DD -o OUT.csv

# The article at regular intervals between two dates (--freq: yearly | quarterly | monthly)
python extract_external_links.py --titles-file titles/TITLES.txt --start YYYY-MM-DD --end YYYY-MM-DD --freq yearly -o OUT.csv

# Monthly snapshots, saved only when the references changed, 4 downloads at a time
python extract_external_links.py --titles-file titles/TITLES.txt --start 2017-01-01 --end 2026-12-03 --freq monthly --only-changes references --workers 4 -o OUT.csv
```

Options:

| Option | Meaning |
|---|---|
| `--delay SECONDS` | Pause between requests (default 0.5). Raise it if you get rate-limited. |
| `--resume` | Append to an existing `-o` file and skip what is already in it. Use this to retry after failures. |
| `--contact TEXT` | A contact detail you choose (project page or email) to include in the User-Agent sent to Wikipedia, which Wikimedia asks API clients to do. Can also be set with the `WIKI_CONTACT` environment variable. Not stored in the code. |
| `--workers N` | Download N versions at the same time (default 1). Works with `--all-revisions` and with `--start/--end/--date`. Each download takes Wikipedia 1 to 5 seconds to render, so 3 to 5 workers is several times faster. Keep it small. |
| `--only-changes [all\|references]` | With `--start/--end/--date`: save a snapshot only if its links differ from the previous saved snapshot of that article (the first is always saved). `references` compares only the reference-section links, `all` (default) every external link. Wikimedia-owned links are ignored in the comparison. All versions are still downloaded to compare; only the output shrinks. Works with `--resume`. |
| `--all-revisions` | Get every version since `--since` (default 2019-01-01), up to `--until`. Not combined with `--date`/`--start`/`--end`. |
| `--model FILE.pkl` | Fill the `is_official` column using a trained official-link classifier (infobox links only). |
| `--train LABELED.csv --model FILE.pkl` | Train that classifier from hand-labeled infobox links. |

How a date works: for each date the script takes the **newest revision at or before 00:00 UTC of that
date**, so the revision can be a few days earlier. Today's date, or later, means the current revision.
If the page did not exist yet on a date, that date is skipped.

Output columns: `article, page_id, revision_id, url, anchor_text, location, is_official`.
Dated runs add `snapshot_date` and `revision_timestamp` in front.

`location` is where the link sits on the page:

- `infobox`: inside an infobox table (checked first)
- `references`: in the references section
- `body`: everything else, including "External links" and "See also"

`page_id` is the stable key of an article (it survives renames). `revision_id` is one specific version of it.

## 2. Clean and de-duplicate

```bash
python clean_links.py INPUT.csv -o OUT_PREFIX
```

This writes `OUT_PREFIX_dedup.csv`: one row per unique link per article (per snapshot date for dated input),
with no counts. Columns: `article, page_id, revision_id, url, canonical_url, site, location, is_official`
(plus `snapshot_date, revision_timestamp` for dated input). If a link appears in several places,
`location` is joined with `|`.

Two links are the same when their `canonical_url` matches. Canonicalization:

- drops the scheme (http/https), `www.`/`m.`/`mobile.`, default ports, fragments and trailing slashes;
- drops tracking parameters (`utm_*`, `fbclid`, `gclid`, `ref`, `feature`, ...) and sorts the rest;
- treats `/index.html`, `/index.php` etc. as the folder, but only when there is no query string;
- unwraps `web.archive.org/web/<timestamp>/<url>` to the original URL;
- `site` is the registered domain (`news.bbc.co.uk` becomes `bbc.co.uk`; `foo.blogspot.com` stays distinct).

Links to Wikimedia-owned sites (wikipedia.org, wikidata.org, wikimedia.org, the sister projects,
mediawiki.org, toolforge.org, wmflabs.org, including subdomains) are dropped, since they are not external
content. An article that has only such links disappears from the output.

| Option | Meaning |
|---|---|
| `--keep-wikimedia` | Keep the Wikimedia-owned links. |
| `--simple` | Also write `<prefix>_simple.csv` with only `snapshot_month, article, page_id, revision_id, url, anchor_text, location`, one row per URL per article per month (`snapshot_month` is YYYY-MM, the month the snapshot was taken). For `--all-revisions` input there is no snapshot, so the first column is `revision_timestamp` and there is one row per URL per version. |
| `--resolve-redirects` | Also follow real HTTP redirects so short/redirecting URLs merge (needs network, slow). |
| `--aggregates` | Also write count tables across articles (`_clean`, `_unique`, `_sites`). Off by default. |

## 3. Track references over time

```bash
python track_references.py --titles-file titles/TITLES.txt -o OUT.csv
python track_references.py "ARTICLE TITLE" -o OUT.csv --start YYYY-MM-DD --end YYYY-MM-DD
```

Defaults cover the years 2017 to 2022, the years before ChatGPT's release on 2022-11-30:

1. Baseline snapshot at `--start` (default 2016-12-31).
2. Snapshots every `--freq` (default yearly) up to `--end` (default 2022-12-31).
3. Follow-up snapshots every `--track-freq` (default yearly) after `--end`, then one of the current revision (`--present`, default today).

Only links in the `references` section are used. A reference counts as **created in the window** if it is not
on the page at the baseline but appears in a snapshot up to `--end`. Each is then followed to the present.
Wikimedia-owned sites are excluded, and links are matched by canonical URL.

Output, one row per reference per article: `article, page_id, url, canonical_url, site,
article_existed_at_baseline, first_seen_snapshot, first_seen_revision_id, first_seen_revision_ts,
last_seen_snapshot, n_snapshots_seen, still_present_now, first_absent_snapshot_after_last_seen`.

Use `--resume` to retry articles that failed. Use `--freq quarterly` or `monthly` for finer dating (slower).

Time: roughly 1 to 2 minutes per article with the defaults, mostly waiting on Wikipedia, so plan for
about 3 hours or more for 100 articles.

## 4. Large collections (thousands of articles)

```bash
# 1. Pick random articles (the first N titles come from --keep, so a bigger list extends a smaller one)
python make_titles.py --n 10000 --keep titles/titles1000.txt -o titles/titles10000.txt

# 2. Collect monthly snapshots in batches of 1000 and clean each batch (keep the Mac awake; safe to stop and re-run)
caffeinate -i ./run_batches.sh titles/titles10000.txt 1 10          # batches 1..10, 10 workers by default

# 3. Merge the batches' simple files into one
head -1 data/batches/monthly_b01_simple.csv > data/monthly10000_all_simple.csv
for f in data/batches/monthly_b*_simple.csv; do tail -n +2 "$f" >> data/monthly10000_all_simple.csv; done
```

Notes from the 10,000-article run (monthly snapshots 2017-01 to 2026-12, 10 workers):

- About 18.5 hours of downloading for 194,705 distinct article versions (about 0.34 s per version). Very large pages
  (long lists, season articles) can be much slower, so batch times vary from 1.5 to 2.9 hours.
- Wikipedia sometimes asks the script to slow down (HTTP 429); it waits and continues. A few huge pages time out
  (HTTP 504); re-running the same command with `--resume` fetches only those, usually on the first or second retry,
  with fewer workers.
- Some old versions have their text deleted on Wikipedia (HTTP 403). They are logged as `[hidden]`, skipped, and are
  not an error: that month has no row for the article.
- The `_simple.csv` columns are `snapshot_month, article, page_id, revision_id, url, anchor_text, location`.
  `--only-changes references` on `extract_external_links.py` keeps only snapshots where the reference links changed.
- Memory: `clean_links.py` loads one file into memory, so clean in batches of about 1000 articles, not all at once.

## Limits to keep in mind

- **Dating is by snapshot.** "First seen 2018-12-31" means the link was added sometime in 2018. A link added and
  removed between two snapshots is never seen.
- **Old revisions are re-rendered with today's templates.** The article text and its explicit links are the old
  version, but links generated by templates (infobox fields, citation templates) can differ from what readers saw.
  The WikiHist.html dataset has every revision rendered to HTML with the templates as they stood at that revision, but it
  ends at 1 March 2019 and is about 7 TB (gzip-compressed), so it cannot cover the ChatGPT era.
- **A link that moves to a different URL counts as removed**, including a live link replaced by an archive copy
  at a different address. (An `archive.org` wrapper of the same URL is treated as the same link.)
- **No link-rot check.** `still_present_now` means the link is still on the Wikipedia page, not that the linked
  site still loads.
- `is_official` stays empty unless you train and pass a classifier.

## What comes from the papers

- From the Gateway paper (WWW '21): extract from HTML; split links into infobox, body and references;
  the official-link classifier idea (random forest on URL-length, character n-gram similarity and
  marker-word features, infobox links only). This version has 12 features where the paper says 10.
- From Web2Wiki (ICWSM '26): excluding Wikimedia domains such as wikipedia.org and wikidata.org.
- Neither paper describes URL canonicalization, de-duplication, historical snapshots or reference tracking.
  Those parts are this project's own design.
