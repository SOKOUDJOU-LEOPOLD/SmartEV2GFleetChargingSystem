"""Download ACN-Data charging sessions (Phase 6) into data/acn/ (never committed).

Usage (from the repo root, after putting ACN_API_TOKEN in .env):
    python scripts/download_acn.py --config configs/data/acn.yaml [--force]

Writes, per site:
- data/acn/raw/<site>/<YYYY-MM>.jsonl  every session that started that month, exactly
                                      as the API returns it (one per line)
and, for all sites together:
- data/acn/sessions.csv       one row per session, flattened (see smartev2g.data.acn)

Sessions are fetched one month at a time and each finished month is saved as its own file,
so a crashed download resumes at the first missing month (--force fetches everything again).
The token is read from .env and never printed or saved anywhere else.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from smartev2g.data.acn import flatten_sessions


def _auth_header(token: str) -> str:
    """ACN-Data uses HTTP Basic auth: the token is the user name, the password is empty."""
    return "Basic " + base64.b64encode(f"{token}:".encode()).decode()


def _get_page(url: str, token: str, cfg: dict) -> dict:
    """One API page. The server sometimes answers 502/503/504 or times out for a moment:
    wait and try again (waits double each time) instead of losing the whole download."""
    request = urllib.request.Request(
        url, headers={"Authorization": _auth_header(token), "User-Agent": "smartev2g"}
    )
    for attempt in range(cfg["max_retries"] + 1):
        try:
            with urllib.request.urlopen(request, timeout=cfg["timeout_s"]) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            code = getattr(err, "code", None)
            if (code is not None and code < 500) or attempt == cfg["max_retries"]:
                raise  # 4xx (e.g. bad token) will not fix itself; or out of retries
            wait = cfg["retry_wait_s"] * 2**attempt
            print(f"    server error ({err}); retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _query(cfg: dict, site: str, token: str, **params) -> dict:
    """One API request with query parameters (e.g. where=..., sort=..., page=...)."""
    url = cfg["api_url"].format(site=site) + "?" + urllib.parse.urlencode(params)
    return _get_page(url, token, cfg)


def _months(cfg: dict, site: str, token: str) -> list[pd.Timestamp]:
    """First day of every month from the site's first to its last session."""
    first, last = (
        _query(cfg, site, token, sort=order, max_results=1)["_items"][0]["connectionTime"]
        for order in ("connectionTime", "-connectionTime")
    )
    fmt = "%a, %d %b %Y %H:%M:%S GMT"
    start = pd.to_datetime(first, format=fmt).to_period("M").to_timestamp()
    stop = pd.to_datetime(last, format=fmt).to_period("M").to_timestamp()
    return list(pd.date_range(start, stop, freq="MS"))


def fetch_month(cfg: dict, site: str, token: str, month: pd.Timestamp) -> list[dict]:
    """Every session of one site that started in one calendar month (UTC).

    Why month by month: the API gets slower the deeper you page (page 85 of a whole site
    takes ~11 s, page 86 hits the server's 30 s gateway limit and fails with 502). A
    month is at most ~10 pages, so every request stays fast.
    """
    fmt = "%a, %d %b %Y %H:%M:%S GMT"
    nxt = month + pd.offsets.MonthBegin(1)
    where = (f'connectionTime>="{month.strftime(fmt)}" '
             f'and connectionTime<"{nxt.strftime(fmt)}"')  # fmt: skip
    sessions, page_no = [], 1
    while True:
        page = _query(cfg, site, token, where=where, max_results=cfg["page_size"], page=page_no)
        sessions += page["_items"]
        if "next" not in page.get("_links", {}):
            return sessions
        page_no += 1
        time.sleep(cfg["pause_s"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data/acn.yaml")
    parser.add_argument("--force", action="store_true", help="download every month again")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    load_dotenv(".env")
    token = os.environ.get("ACN_API_TOKEN", "").strip()
    if not token:
        raise SystemExit("ACN_API_TOKEN is empty: put your token in .env (see .env.example)")

    raw_dir = Path(cfg["out_dir"]) / "raw"
    for site in cfg["sites"]:
        site_dir = raw_dir / site
        site_dir.mkdir(parents=True, exist_ok=True)
        months = _months(cfg, site, token)
        total = 0
        for month in months:
            path = site_dir / f"{month:%Y-%m}.jsonl"
            if path.exists() and not args.force:  # finished month: keep it
                total += sum(1 for _ in path.open(encoding="utf-8"))
                continue
            sessions = fetch_month(cfg, site, token, month)
            part = path.with_suffix(".part")  # write then rename: no half-written month
            with part.open("w", encoding="utf-8") as f:
                for s in sessions:
                    f.write(json.dumps({"site": site, **s}) + "\n")
            part.replace(path)
            total += len(sessions)
            print(f"  {site} {month:%Y-%m}: {len(sessions):,} sessions ({total:,} so far)",
                  flush=True)  # fmt: skip
            time.sleep(cfg["pause_s"])
        print(f"  {site}: done, {total:,} sessions in {len(months)} months", flush=True)

    rows = []
    for site in cfg["sites"]:
        for path in sorted((raw_dir / site).glob("*.jsonl")):
            with path.open(encoding="utf-8") as f:
                rows += [json.loads(line) for line in f]
    table = flatten_sessions(rows).drop_duplicates(subset=["site", "session_id"])
    out = Path(cfg["out_dir"]) / "sessions.csv"
    table.to_csv(out, index=False)
    with_request = int(table["requested_departure"].notna().sum())
    print(f"Wrote {out}: {len(table):,} sessions, {with_request:,} with a requested departure")


if __name__ == "__main__":
    main()
