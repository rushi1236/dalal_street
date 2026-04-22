#!/usr/bin/env python3
"""
india_vix.py

Downloads India VIX from Yahoo (^INDIAVIX) and **forces outputs** to <repo-root>/data/*.

Usage:
  python src/india_vix.py
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import time

import pandas as pd
import yfinance as yf
from dateutil.relativedelta import relativedelta

TICKER = "^INDIAVIX"
DEFAULT_INTERVAL = "1d"
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("india_vix")


def repo_root() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    return os.path.abspath(os.path.join(here, ".."))


def base_dirs():
    root = repo_root()
    data_base = os.path.join(root, "data")
    return {
        "root": root,
        "base": data_base,
        "parquet": os.path.join(data_base, "parquet"),
        "raw": os.path.join(data_base, "raw"),
        "metadata": os.path.join(data_base, "parquet", "metadata"),
    }


def ensure_dirs(dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def sha256_of_df(df: pd.DataFrame) -> str:
    b = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def download_vix(start: str, end: str, interval: str):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"Downloading {TICKER} attempt {attempt}")
            t = yf.Ticker(TICKER)
            df = t.history(start=start, end=end, interval=interval, auto_adjust=False)
            if df is None or df.empty:
                logger.warning("No India VIX data returned.")
                return pd.DataFrame()
            df = df.reset_index().rename(columns={"Date": "date"})
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
            return df
        except Exception as e:
            logger.exception(f"Error downloading {TICKER}: {e}")
            if attempt < MAX_RETRIES:
                backoff = RETRY_BACKOFF_BASE ** (attempt - 1)
                time.sleep(backoff)
            else:
                raise
    return pd.DataFrame()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=str, default=None, help="YYYY-MM-DD start date (default: today -10 years)")
    p.add_argument("--end", type=str, default=None, help="YYYY-MM-DD end date (default: today)")
    p.add_argument("--interval", type=str, default=DEFAULT_INTERVAL)
    p.add_argument("--force", action="store_true", help="Overwrite existing files")
    return p.parse_args()


def main():
    args = parse_args()
    dirs = base_dirs()
    ensure_dirs([dirs["parquet"], dirs["raw"], dirs["metadata"]])

    today = dt.date.today()
    default_end = today.isoformat()
    default_start = (today - relativedelta(years=10)).isoformat()

    start = args.start or default_start
    end = args.end or default_end

    parquet_path = os.path.join(dirs["parquet"], "INDIAVIX.parquet")
    csv_path = os.path.join(dirs["raw"], "INDIAVIX.csv")
    meta_path = os.path.join(dirs["metadata"], "INDIAVIX.metadata.json")

    if os.path.exists(parquet_path) and not args.force:
        logger.info("India VIX parquet exists. Use --force to overwrite.")
        return

    df = download_vix(start=start, end=end, interval=args.interval)
    if df.empty:
        logger.error("No data downloaded for India VIX.")
        sys.exit(1)

    ensure_dirs([dirs["parquet"], dirs["raw"], dirs["metadata"]])
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    meta = {
        "ticker": TICKER,
        "file": os.path.relpath(parquet_path, dirs["root"]),
        "rows": int(df.shape[0]),
        "start_data": str(df["date"].min()),
        "end_data": str(df["date"].max()),
        "downloaded_at": str(dt.datetime.utcnow()),
        "sha256": sha256_of_df(df),
        "source": "yfinance/YahooFinance",
        "interval": args.interval,
        "script": os.path.basename(__file__),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    logger.info(f"Saved India VIX to {parquet_path} ({df.shape[0]} rows)")


if __name__ == "__main__":
    main()
