"""
Download the project dataset from SEC EDGAR (public, free, US-government data).

What it downloads for each company (2023 onwards):
  * 10-K annual reports            -> HTML   (data/raw/html/)
  * 10-Q quarterly reports         -> HTML   (data/raw/html/)
  * 8-K earnings press releases    -> HTML   (exhibit 99.1, data/raw/html/)
  * XBRL "company facts"           -> JSON   (data/raw/json/)
A manifest with provenance metadata for every file is written to data/raw/manifest.jsonl.

The third format (PDF) is added by hand: see docs/DATASET.md.

SEC fair-access rules (https://www.sec.gov/os/accessing-edgar-data):
  * identify yourself with a User-Agent containing your name and e-mail
  * max 10 requests per second (this script stays well below that)

Usage:
    python scripts/download_sec.py --user-agent "Your Name your.email@stud.hochschule-heidelberg.de"
    python scripts/download_sec.py --user-agent "..." --tickers NVDA AMD --max-10q 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

# Five semiconductor / big-tech companies: they mention each other
# (competitors, customers), which gives relationship and multi-hop questions.
COMPANIES = {
    "NVDA": 1045810,   # NVIDIA
    "AMD": 2488,       # Advanced Micro Devices
    "INTC": 50863,     # Intel
    "MSFT": 789019,    # Microsoft
    "AAPL": 320193,    # Apple
}

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SLEEP = 0.2  # seconds between requests -> max 5 req/s


class Edgar:
    def __init__(self, user_agent: str):
        if "@" not in user_agent:
            raise SystemExit("--user-agent must contain your name AND e-mail (SEC requirement).")
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})

    def get(self, url: str) -> requests.Response:
        for attempt in range(4):
            time.sleep(SLEEP)
            r = self.s.get(url, timeout=60)
            if r.status_code == 429:          # rate-limited: back off exponentially
                time.sleep(2 ** attempt * 5)
                continue
            r.raise_for_status()
            return r
        raise RuntimeError(f"Gave up on {url}")


def recent_filings(edgar: Edgar, cik: int) -> list[dict]:
    """Turn the column-oriented 'recent filings' block into a list of dicts."""
    data = edgar.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    rec = data["filings"]["recent"]
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument", "items"]
    return [dict(zip(keys, vals)) for vals in zip(*(rec[k] for k in keys))]


def pick(filings: list[dict], since: str, max_10k: int, max_10q: int, max_8k: int) -> list[dict]:
    """Newest first. 8-Ks are restricted to Item 2.02 (= results of operations / earnings)."""
    out, counts = [], {"10-K": 0, "10-Q": 0, "8-K": 0}
    limits = {"10-K": max_10k, "10-Q": max_10q, "8-K": max_8k}
    for f in filings:  # EDGAR returns newest first
        form = f["form"]
        if form not in limits or f["filingDate"] < since or counts[form] >= limits[form]:
            continue
        if form == "8-K" and "2.02" not in (f.get("items") or ""):
            continue
        counts[form] += 1
        out.append(f)
    return out


def archive_url(cik: int, accession: str, filename: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{filename}"


def find_press_release(edgar: Edgar, cik: int, accession: str) -> str | None:
    """An earnings 8-K's useful content is exhibit 99.1, not the cover page."""
    idx = edgar.get(archive_url(cik, accession, "index.json")).json()
    names = [i["name"] for i in idx["directory"]["item"]]
    for n in names:
        low = n.lower()
        if ("ex99" in low or "ex-99" in low or "exhibit99" in low) and low.endswith((".htm", ".html")):
            return n
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-agent", required=True, help='"Your Name your@email"')
    ap.add_argument("--tickers", nargs="+", default=list(COMPANIES))
    ap.add_argument("--since", default="2023-01-01")
    ap.add_argument("--max-10k", type=int, default=3)
    ap.add_argument("--max-10q", type=int, default=3)
    ap.add_argument("--max-8k", type=int, default=4)
    args = ap.parse_args()

    edgar = Edgar(args.user_agent)
    (RAW / "html").mkdir(parents=True, exist_ok=True)
    (RAW / "json").mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.jsonl"
    seen = set()
    if manifest_path.exists():  # incremental: never download the same file twice
        seen = {json.loads(l)["local_path"] for l in manifest_path.open(encoding="utf-8")}

    with manifest_path.open("a", encoding="utf-8") as manifest:
        for ticker in args.tickers:
            cik = COMPANIES[ticker]
            print(f"== {ticker} (CIK {cik})")

            # 1) structured XBRL facts (JSON)
            facts_path = RAW / "json" / f"{ticker}_companyfacts.json"
            if str(facts_path.relative_to(ROOT)) not in seen:
                r = edgar.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
                facts_path.write_bytes(r.content)
                manifest.write(json.dumps({
                    "ticker": ticker, "cik": cik, "form": "XBRL-companyfacts", "format": "json",
                    "filing_date": None, "report_date": None, "accession": None,
                    "url": r.url, "local_path": str(facts_path.relative_to(ROOT)),
                }) + "\n")

            # 2) filings (HTML)
            for f in pick(recent_filings(edgar, cik), args.since, args.max_10k, args.max_10q, args.max_8k):
                acc, form = f["accessionNumber"], f["form"]
                filename = f["primaryDocument"]
                if form == "8-K":
                    filename = find_press_release(edgar, cik, acc)
                    if filename is None:
                        print(f"   skip 8-K {acc}: no exhibit 99")
                        continue
                local = RAW / "html" / f"{ticker}_{form}_{f['reportDate'] or f['filingDate']}_{acc}.html"
                rel = str(local.relative_to(ROOT))
                if rel in seen:
                    continue
                url = archive_url(cik, acc, filename)
                local.write_bytes(edgar.get(url).content)
                manifest.write(json.dumps({
                    "ticker": ticker, "cik": cik, "form": form, "format": "html",
                    "filing_date": f["filingDate"], "report_date": f["reportDate"],
                    "accession": acc, "url": url, "local_path": rel,
                }) + "\n")
                print(f"   {form:5} {f['filingDate']}  {filename}")

    print(f"Done. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
