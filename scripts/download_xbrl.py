"""
download_xbrl.py

Level 2, step 1: download the structured ("XBRL") financial data that each
company files with the SEC, using EDGAR's free "company facts" API:

    https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json

One file per company holds every tagged number the company has ever reported
(revenue, net income, total assets, EPS, ...) with its period, unit, form type
and the accession number of the filing it came from. The result is saved in
data/xbrl/<ticker>_companyfacts.json (a few MB each).

The company list and CIK numbers come from data/filing_manifest.csv.

SEC EDGAR asks every automated client to identify itself and to stay under
10 requests per second. Set your contact first, for example:
    export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"
Then:
    python3 scripts/download_xbrl.py
"""

import csv
import json
import os
import time
import urllib.error
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(SCRIPT_DIR, "..", "data", "filing_manifest.csv")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "data", "xbrl")

USER_AGENT = os.environ.get("SEC_USER_AGENT")
if not USER_AGENT:
    raise SystemExit(
        "Set SEC_USER_AGENT first, e.g.\n"
        '  export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"\n'
        "SEC EDGAR asks every automated client to identify itself with a real contact."
    )

URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


def main():
    companies = {}
    with open(MANIFEST_PATH) as f:
        for row in csv.DictReader(f):
            companies[row["ticker"]] = row["cik"].zfill(10)
    os.makedirs(OUT_DIR, exist_ok=True)

    for ticker, cik in companies.items():
        out_path = os.path.join(OUT_DIR, f"{ticker.lower()}_companyfacts.json")
        if os.path.exists(out_path):
            print(f"{ticker}: already downloaded ({os.path.getsize(out_path) / 1e6:.1f} MB), skipping")
            continue
        url = URL.format(cik=cik)
        print(f"{ticker}: downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except urllib.error.HTTPError as e:
            print(f"  FAILED ({e.code}): {url}")
            continue
        except urllib.error.URLError as e:
            print(f"  FAILED (connection): {e.reason}")
            continue
        json.loads(data)  # make sure it is valid JSON before saving
        with open(out_path, "wb") as f:
            f.write(data)
        print(f"  saved {len(data) / 1e6:.1f} MB to {out_path}")
        time.sleep(0.5)  # well under SEC's 10 requests per second


if __name__ == "__main__":
    main()
