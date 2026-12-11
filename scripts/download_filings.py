"""
download_filings.py

Downloads the remaining SEC filings listed in data/filing_manifest.csv,
straight from SEC EDGAR's own free, no-key APIs:

  1. data.sec.gov/submissions/CIK##########.json
     -> gives each company's full filing history, including the exact
        primary document filename for every accession number.
  2. www.sec.gov/Archives/edgar/data/{cik}/{accession}/{primary_doc}
     -> the actual filing document.

SEC's fair-access policy requires a descriptive User-Agent with a real
name and email on every request, and asks automated tools to stay
under 10 requests/second. This script identifies itself and rate-limits
well under that.

Run from the project root after setting SEC_USER_AGENT (see below):
    python scripts/download_filings.py
"""

import csv
import json
import os
import time
import urllib.error
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(SCRIPT_DIR, "..", "data", "filing_manifest.csv")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "data")

# SEC requires a real contact in the User-Agent or it may reject requests.
# The contact is read from the environment so no personal details live in the
# repository. Set it before running, for example:
#   export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"
USER_AGENT = os.environ.get("SEC_USER_AGENT")
if not USER_AGENT:
    raise SystemExit(
        "Set SEC_USER_AGENT first, e.g.\n"
        '  export SEC_USER_AGENT="Financial-Intelligence-Agent-Project (Your Name, you@example.com)"\n'
        "SEC EDGAR asks every automated client to identify itself with a real contact."
    )

REQUEST_DELAY_SECONDS = 0.3  # well under SEC's 10 req/sec limit


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bytes(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def get_submissions(cik):
    """Fetch a company's full filing history from SEC's submissions API."""
    padded_cik = str(int(cik)).zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{padded_cik}.json"
    return fetch_json(url)


def build_accession_to_doc_map(submissions):
    """Map accession_number -> primary document filename."""
    mapping = {}

    def add_from_block(block):
        for accn, doc in zip(block["accessionNumber"], block["primaryDocument"]):
            mapping[accn] = doc

    add_from_block(submissions["filings"]["recent"])

    # Older filings are paginated separately; only fetched if needed.
    for older_file in submissions["filings"].get("files", []):
        older_url = f"https://data.sec.gov/submissions/{older_file['name']}"
        add_from_block(fetch_json(older_url))
        time.sleep(REQUEST_DELAY_SECONDS)

    return mapping


def main():
    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} filings from manifest.\n")

    ciks = sorted(set(row["cik"] for row in rows))
    doc_maps = {}
    for cik in ciks:
        print(f"Fetching filing history for CIK {cik} ...")
        try:
            submissions = get_submissions(cik)
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            print(f"  FAILED to reach SEC for CIK {cik}: {e}")
            print("  This likely means the same network block applies here too.")
            return
        doc_maps[cik] = build_accession_to_doc_map(submissions)
        time.sleep(REQUEST_DELAY_SECONDS)

    print()
    downloaded, skipped, failed = 0, 0, 0

    for row in rows:
        cik = row["cik"]
        accn = row["accession_number"]
        accn_nodash = accn.replace("-", "")
        cik_int = str(int(cik))

        primary_doc = doc_maps[cik].get(accn)
        if not primary_doc:
            print(f"SKIP (no primary doc found): {row['ticker']} {row['form']} {row['fiscal_period']} ({accn})")
            skipped += 1
            continue

        out_path = os.path.join(OUTPUT_DIR, primary_doc)
        if os.path.exists(out_path):
            print(f"Already have {primary_doc}, skipping.")
            skipped += 1
            continue

        url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{primary_doc}"
        print(f"Downloading {row['ticker']} {row['form']} {row['fiscal_period']}: {primary_doc}")

        try:
            data = fetch_bytes(url)
        except urllib.error.HTTPError as e:
            print(f"  FAILED ({e.code}): {url}")
            failed += 1
            continue
        except urllib.error.URLError as e:
            print(f"  FAILED (connection): {e.reason}")
            failed += 1
            continue

        with open(out_path, "wb") as out_f:
            out_f.write(data)
        print(f"  saved ({len(data):,} bytes)")
        downloaded += 1

        time.sleep(REQUEST_DELAY_SECONDS)

    print(f"\nDone. Downloaded {downloaded}, skipped {skipped}, failed {failed}.")


if __name__ == "__main__":
    main()
