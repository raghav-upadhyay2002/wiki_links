"""
Make a list of random English Wikipedia article titles (main namespace, no redirects).

  python make_titles.py --n 1000 --keep titles.txt -o titles1000.txt

--keep FILE   titles already chosen: they come first in the output, and no random title repeats them.
Titles are random each run (Wikipedia picks them), so keep the output file: it is the record of which
articles were studied.
"""
from __future__ import annotations

import argparse

import requests

from extract_external_links import api_get


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="total number of titles wanted (including --keep)")
    p.add_argument("--keep", help="file of titles to keep first (one per line)")
    p.add_argument("-o", "--output", required=True)
    a = p.parse_args()

    titles = [l.strip() for l in open(a.keep, encoding="utf-8") if l.strip()] if a.keep else []
    seen = set(titles)
    s = requests.Session()
    while len(titles) < a.n:
        j = api_get(s, {"action": "query", "list": "random", "rnnamespace": 0, "rnfilterredir": "nonredirects",
                        "rnlimit": 500})
        for x in j["query"]["random"]:
            if x["title"] not in seen and len(titles) < a.n:
                seen.add(x["title"])
                titles.append(x["title"])
    with open(a.output, "w", encoding="utf-8") as f:
        f.write("\n".join(titles) + "\n")
    print(f"{len(titles)} titles -> {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
