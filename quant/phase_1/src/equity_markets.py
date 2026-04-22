#!/usr/bin/env python3
"""
equity_markets.py

Polite parallel downloader for tickers listed in src/tickers.json.

**Important:** outputs are forced into <repo-root>/data/* regardless of where the script is located.
Assumes this script lives in <repo-root>/src/ (but it will work even if you move it),
and will write to <repo-root>/data/parquet, data/raw, data/parquet/metadata.

Usage (example):
  python src/equity_markets.py --save-csv --workers 6 --rate 1.5
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple

import pandas as pd
import yfinance as yf
from dateutil.relativedelta import relativedelta
from tqdm import tqdm

# CONFIG defaults
DEFAULT_INTERVAL = "1d"
DEFAULT_WORKERS = 4
DEFAULT_RATE = 1.0  # requests per second (global)
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0  # exponential backoff base

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("equity_ingest")

# rate limiter state
_rate_lock = threading.Lock()
_last_call = 0.0  # monotonic time of last API call


def repo_root() -> str:
    """
    Determine the repository root assuming this script is in <repo-root>/src/.
    Falls back to current working directory if detection fails.
    """
    here = os.path.abspath(os.path.dirname(__file__))
    candidate = os.path.abspath(os.path.join(here, ".."))  # parent of src/
    # if candidate contains a 'data' folder already or looks like a repo root, accept it.
    return candidate


def base_dirs() -> Dict[str, str]:
    root = repo_root()
    data_base = os.path.join(root, "data")
    return {
        "root": root,
        "base": data_base,
        "parquet": os.path.join(data_base, "parquet"),
        "raw": os.path.join(data_base, "raw"),
        "metadata": os.path.join(data_base, "parquet", "metadata"),
    }


def ensure_dirs(dirs: List[str]):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def ticker_safe(ticker: str) -> str:
    return ticker.replace("/", "_").replace("^", "").replace("*", "_").replace(" ", "_")


def sha256_of_df(df: pd.DataFrame) -> str:
    b = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def rate_limit_wait(rate: float):
    """
    Simple global rate limiter: ensures at most `rate` calls per second across threads.
    """
    global _last_call
    if rate <= 0:
        return
    with _rate_lock:
        now = time.monotonic()
        min_gap = 1.0 / rate
        elapsed = now - _last_call
        if elapsed < min_gap:
            to_sleep = min_gap - elapsed
            time.sleep(to_sleep)
            _last_call = time.monotonic()
        else:
            _last_call = now


def load_tickers_from_json(json_path: str) -> List[str]:
    if not os.path.isabs(json_path):
        # resolve relative to repo root: <repo-root>/src/tickers.json
        json_path = os.path.join(repo_root(), "src", json_path)
    if not os.path.exists(json_path):
        logger.error(f"Tickers JSON not found: {json_path}")
        return []
    with open(json_path, "r") as f:
        j = json.load(f)
    tickers = []
    if "indices" in j:
        tickers += [item["ticker"] for item in j["indices"] if "ticker" in item]
    if "stocks" in j:
        tickers += [item["ticker"] for item in j["stocks"] if "ticker" in item]
    return tickers


def load_ticker_map(map_path: str) -> Dict[str, str]:
    if not map_path:
        # default map location: <repo-root>/src/ticker_map.json
        map_path = os.path.join(repo_root(), "src", "ticker_map.json")
    if not os.path.exists(map_path):
        logger.info(f"No ticker mapping file found at {map_path} (that's fine).")
        return {}
    try:
        with open(map_path, "r") as f:
            m = json.load(f)
        if not isinstance(m, dict):
            logger.warning(f"Ticker map at {map_path} is not a JSON object; ignoring.")
            return {}
        logger.info(f"Loaded ticker map with {len(m)} entries from {map_path}")
        return m
    except Exception as e:
        logger.exception(f"Failed to load ticker map {map_path}: {e}")
        return {}


def download_single(ticker: str, yf_ticker: str, start: str, end: str, interval: str) -> Dict:
    safe = ticker_safe(ticker)
    dirs = base_dirs()
    parquet_path = os.path.join(dirs["parquet"], f"{safe}.parquet")
    csv_path = os.path.join(dirs["raw"], f"{safe}.csv")
    meta_path = os.path.join(dirs["metadata"], f"{safe}.metadata.json")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"[{ticker} -> {yf_ticker}] download attempt {attempt}")
            t = yf.Ticker(yf_ticker)
            df = t.history(start=start, end=end, interval=interval, auto_adjust=False)
            if df is None or df.empty:
                msg = f"No data for {ticker} (yf:{yf_ticker}) between {start} and {end}"
                logger.warning(msg)
                return {"ticker": ticker, "yf_ticker": yf_ticker, "success": False, "error": msg}

            df = df.reset_index().rename(columns={"Date": "date"})
            # keep common columns
            keep = [c for c in ["date", "Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
            df = df[keep]
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

            # save outputs into <repo-root>/data/...
            ensure_dirs([dirs["parquet"], dirs["raw"], dirs["metadata"]])
            df.to_parquet(parquet_path, index=False)
            df.to_csv(csv_path, index=False)

            meta = {
                "ticker": ticker,
                "yf_ticker": yf_ticker,
                "file": os.path.relpath(parquet_path, dirs["root"]),
                "rows": int(df.shape[0]),
                "start_data": str(df["date"].min()),
                "end_data": str(df["date"].max()),
                "downloaded_at": str(dt.datetime.utcnow()),
                "sha256": sha256_of_df(df),
                "source": "yfinance/YahooFinance",
                "interval": interval,
                "attempts": attempt,
                "script": os.path.basename(__file__),
            }
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2, default=str)

            logger.info(f"[{ticker}] saved {parquet_path} ({df.shape[0]} rows)")
            return {"ticker": ticker, "yf_ticker": yf_ticker, "success": True, "path": parquet_path, "rows": int(df.shape[0])}
        except Exception as e:
            logger.exception(f"[{ticker}] error on attempt {attempt}: {e}")
            if attempt < MAX_RETRIES:
                backoff = RETRY_BACKOFF_BASE ** (attempt - 1)
                logger.info(f"[{ticker}] backing off {backoff:.1f}s before retry")
                time.sleep(backoff)
            else:
                return {"ticker": ticker, "yf_ticker": yf_ticker, "success": False, "error": str(e)}
    return {"ticker": ticker, "yf_ticker": yf_ticker, "success": False, "error": "unknown"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers-json", type=str, default=None,
                   help="Path to tickers json. Defaults to src/tickers.json in repo root if not set.")
    p.add_argument("--ticker-map", type=str, default=None,
                   help="Optional JSON file mapping logical ticker -> yahoo ticker (defaults to src/ticker_map.json if present).")
    p.add_argument("--tickers", type=str, nargs="*", default=None,
                   help="Optional explicit tickers to download (overrides JSON)")
    p.add_argument("--start", type=str, default=None, help="YYYY-MM-DD start date (default: today - 10 years)")
    p.add_argument("--end", type=str, default=None, help="YYYY-MM-DD end date (default: today)")
    p.add_argument("--interval", type=str, default=DEFAULT_INTERVAL)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Number of parallel workers")
    p.add_argument("--rate", type=float, default=DEFAULT_RATE, help="Global requests per second to Yahoo (politeness)")
    p.add_argument("--force", action="store_true", help="Overwrite existing files")
    p.add_argument("--save-csv", action="store_true", help="Also save raw CSV copies")
    return p.parse_args()


def main():
    args = parse_args()
    dirs = base_dirs()
    ensure_dirs([dirs["parquet"], dirs["raw"], dirs["metadata"]])

    # resolve tickers json default relative to repo root
    default_tickers_json = os.path.join(repo_root(), "src", "tickers.json")
    default_map_json = os.path.join(repo_root(), "src", "ticker_map.json")

    tickers_json = args.tickers_json or default_tickers_json
    ticker_map_path = args.ticker_map or default_map_json

    # compute default start/end
    today = dt.date.today()
    default_end = today.isoformat()
    default_start = (today - relativedelta(years=10)).isoformat()
    start = args.start or default_start
    end = args.end or default_end

    # load tickers
    if args.tickers:
        tickers = args.tickers
    else:
        tickers = load_tickers_from_json(tickers_json)
    if not tickers:
        logger.error("No tickers provided. Exiting.")
        sys.exit(1)

    # load optional map
    ticker_map = load_ticker_map(ticker_map_path)

    # prepare task list
    tasks: List[Tuple[str,str]] = []
    existing_skipped = []
    for ticker in tickers:
        safe = ticker_safe(ticker)
        target = os.path.join(dirs["parquet"], f"{safe}.parquet")
        if os.path.exists(target) and not args.force:
            existing_skipped.append(ticker)
            continue
        yf_ticker = ticker_map.get(ticker, ticker)
        tasks.append((ticker, yf_ticker))

    logger.info(f"Will download {len(tasks)} tickers (skipped {len(existing_skipped)} existing). Workers={args.workers} rate={args.rate} req/s")

    results = []
    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {}
            for (ticker, yf_ticker) in tasks:
                def job(t=ticker, yf=yf_ticker):
                    rate_limit_wait(args.rate)
                    return download_single(t, yf, start, end, args.interval)
                futures[ex.submit(job)] = (ticker, yf_ticker)

            for fut in tqdm(as_completed(futures), total=len(futures), desc="downloads"):
                try:
                    res = fut.result()
                    results.append(res)
                except Exception as e:
                    logger.exception(f"Worker raised unexpected error: {e}")

    # summary
    success = [r for r in results if r.get("success")]
    failed = [r for r in results if not r.get("success")]
    logger.info(f"Download complete: success={len(success)} failed={len(failed)} skipped={len(existing_skipped)}")
    if failed:
        logger.warning("Failed tickers:")
        for f in failed:
            logger.warning(f"- {f.get('ticker')} (yf: {f.get('yf_ticker')}): {f.get('error')}")

    # ingest report (written to <repo-root>/data/ingest_report.json)
    report_path = os.path.join(base_dirs()["base"], "ingest_report.json")
    report = {
        "requested": len(tickers),
        "downloaded": len(success),
        "failed": len(failed),
        "skipped_existing": len(existing_skipped),
        "start": start,
        "end": end,
        "workers": args.workers,
        "rate": args.rate,
        "timestamp": str(dt.datetime.utcnow()),
        "failed_list": [{ "ticker": f.get("ticker"), "yf_ticker": f.get("yf_ticker"), "error": f.get("error")} for f in failed],
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Wrote ingest report: {report_path}")


if __name__ == "__main__":
    main()

