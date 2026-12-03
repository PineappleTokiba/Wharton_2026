"""Build a separate weekly price cache for the GCN's stability profile."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import shutil

import pandas as pd
import yfinance as yf

from src.download_prices import CACHE_COLUMNS, TICKER_PATTERN, _normalize_download, _save_cache
from src.preprocessing import path_risk


SCREEN_START = "2018-01-01"
SCREEN_END = "2019-12-27"  # Include only completed 2019 weeks in the Monday-dated cache.
HISTORY_END = "2026-11-03"  # Exclusive, matching the original SPY cache.
MIN_SCREEN_WEEKS = 100
MIN_WEEKLY_DOLLAR_VOLUME = 25_000_000
TARGET_SIZE = 100
MAX_NAMES_PER_SECTOR = 18
SCORE_WEIGHTS = {
    "annualized_volatility": 0.40,
    "max_drawdown": 0.35,
    "positive_26_week_fraction": 0.25,
}


def read_holdings(path: Path, excluded: set[str]) -> tuple[str, dict[str, str]]:
    """Read the dated iShares fund holdings CSV and retain one symbol per issuer."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    as_of = next((row[1] for row in rows if len(row) > 1 and row[0] == "Fund Holdings as of"), None)
    columns = next((index for index, row in enumerate(rows) if row and row[0] == "Ticker"), None)
    required = {"Ticker", "Name", "Sector", "Type", "Exchange"}
    if not as_of or columns is None or not required.issubset(rows[columns]):
        raise ValueError("Expected a dated iShares holdings CSV with ticker, issuer, sector, type and exchange.")
    equities = []
    for row in rows[columns + 1 :]:
        fields = dict(zip(rows[columns], row))
        if fields.get("Type") != "EQUITY" or fields.get("Exchange", "").startswith("NO MARKET"):
            continue
        ticker = re.sub(r"[.\s]+", "-", fields["Ticker"].strip())
        cusip = fields.get("CUSIP", "").strip()
        company = re.sub(r"\s+(?:CLASS|CL)\s+[A-Z]+$", "", fields["Name"].strip(), flags=re.I)
        issuer = cusip[:6] if len(cusip) == 9 and cusip.isalnum() else company.casefold()
        if fields["Sector"] and TICKER_PATTERN.fullmatch(ticker):
            equities.append((ticker, fields["Sector"], issuer))
    candidates = {}
    issuers = {issuer for ticker, _, issuer in equities if ticker in excluded}
    for ticker, sector, issuer in equities:
        if issuer not in issuers:
            candidates[ticker] = sector
            issuers.add(issuer)
    return as_of, candidates


def download_candidates(candidates: dict[str, str], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    missing = [ticker for ticker in candidates if not (destination / f"{ticker}.csv").exists()]
    for start in range(0, len(missing), 40):
        batch = missing[start : start + 40]
        print(f"Downloading {start + 1}–{start + len(batch)} of {len(missing)} candidates", flush=True)
        data = yf.download(
            batch, start=SCREEN_START, end=HISTORY_END, interval="1wk",
            auto_adjust=True, actions=False, group_by="ticker",
            progress=False, threads=8, timeout=12,
        )
        for ticker in batch:
            try:
                prices = _normalize_download(data[ticker], ticker)
            except (KeyError, ValueError) as error:
                print(f"Skipping {ticker}: {error}", flush=True)
                continue
            prices["sector"] = candidates[ticker]
            _save_cache(prices.reindex(columns=CACHE_COLUMNS), destination / f"{ticker}.csv")


def screen(
    candidates: dict[str, str], cache: Path, size: int = TARGET_SIZE,
    required: tuple[str, ...] = (),
) -> pd.DataFrame:
    records = []
    for ticker, sector in candidates.items():
        path = cache / f"{ticker}.csv"
        if not path.is_file():
            continue
        history = pd.read_csv(path)
        window = history.loc[history["date"].between(SCREEN_START, SCREEN_END)].sort_values("date")
        dollar_volume = (window["adj_close"] * window["volume"]).median()
        if len(window) < MIN_SCREEN_WEEKS or pd.isna(dollar_volume) or dollar_volume < MIN_WEEKLY_DOLLAR_VOLUME:
            continue
        close = window["adj_close"]
        volatility, drawdown = path_risk(close.to_numpy())
        rolling = close.pct_change(26, fill_method=None).dropna()
        records.append({
            "ticker": ticker,
            "sector": sector,
            "weeks": len(window),
            "median_weekly_dollar_volume_proxy": dollar_volume,
            "annualized_volatility": volatility,
            "max_drawdown": drawdown,
            "positive_26_week_fraction": (rolling > 0).mean(),
        })
    if len(records) < size:
        raise ValueError(f"Only {len(records)} equities passed the history and liquidity screen.")
    ranked = pd.DataFrame(records)
    ranked["screen_score"] = sum(
        weight * ranked[column].rank(pct=True, ascending=(column == "positive_26_week_fraction"))
        for column, weight in SCORE_WEIGHTS.items()
    )
    ranked = ranked.sort_values(["screen_score", "ticker"], ascending=[False, True])
    required_rows = ranked.loc[ranked["ticker"].isin(required)]
    missing = sorted(set(required) - set(required_rows["ticker"]))
    if missing:
        raise ValueError(f"Required equities did not pass the history and liquidity screen: {', '.join(missing)}.")
    sectors = Counter(required_rows["sector"])
    if len(required_rows) > size or any(count > MAX_NAMES_PER_SECTOR for count in sectors.values()):
        raise ValueError("Required equities exceed the screen size or sector cap.")
    selected = set(required_rows.index)
    for row in ranked.itertuples():
        if len(selected) == size:
            break
        if row.Index not in selected and sectors[row.sector] < MAX_NAMES_PER_SECTOR:
            selected.add(row.Index)
            sectors[row.sector] += 1
    if len(selected) < size:
        raise ValueError(f"Only {len(selected)} equities passed the sector cap.")
    print(f"Selected {len(selected)} of {len(ranked)} eligible equities across {len(sectors)} groups.")
    return ranked.loc[ranked.index.isin(selected)].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdings", type=Path, help="Downloaded iShares holdings CSV")
    parser.add_argument("--original-cache", type=Path, default=Path("stock_data"))
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for selected prices and screen.csv")
    parser.add_argument("--etfs", type=Path, help="Optional CSV of equity ETF candidates with ticker and sector columns")
    parser.add_argument("--size", type=int, default=TARGET_SIZE)
    parser.add_argument("--require-ticker", action="append", default=[], help="Reserve a screen slot for an eligible ticker")
    parser.add_argument("--download", action="store_true", help="Fetch missing candidate histories from Yahoo Finance")
    args = parser.parse_args()
    previous = {path.stem for path in args.original_cache.glob("*.csv")}
    if "SPY" not in previous:
        parser.error("The original cache must contain SPY.csv.")
    if args.output_dir.exists():
        parser.error("Use a new output directory to avoid mixing candidate universes.")
    if args.size < 1:
        parser.error("Screen size must be positive.")
    as_of, candidates = read_holdings(args.holdings, previous)
    print(f"{as_of} holdings contain {len(candidates)} candidates outside the original cache.", flush=True)
    funds = {}
    if args.etfs:
        with args.etfs.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                ticker, sector = row["ticker"].strip().upper(), row["sector"].strip()
                if not TICKER_PATTERN.fullmatch(ticker) or ticker in {"SPY", "QQQ"} or not sector:
                    parser.error(f"Invalid equity ETF candidate: {ticker!r}.")
                funds[ticker] = sector
        candidates.update(funds)
        print(f"Added {len(funds)} equity ETF candidates.", flush=True)
    required = tuple(dict.fromkeys(ticker.strip().upper() for ticker in args.require_ticker))
    if args.download:
        download_candidates(candidates, args.candidate_cache)
    downloaded = sum((args.candidate_cache / f"{ticker}.csv").is_file() for ticker in candidates)
    print(f"Usable downloads: {downloaded} of {len(candidates)} candidate histories.", flush=True)
    selections = screen(candidates, args.candidate_cache, args.size, required)
    if funds:
        selections["asset_type"] = selections["ticker"].map(lambda ticker: "ETF" if ticker in funds else "Stock")
    if required:
        selections["required"] = selections["ticker"].isin(required)
    selected_cache = args.output_dir / "prices"
    selected_cache.mkdir(parents=True)
    for ticker in selections["ticker"]:
        shutil.copyfile(args.candidate_cache / f"{ticker}.csv", selected_cache / f"{ticker}.csv")
    shutil.copyfile(args.original_cache / "SPY.csv", selected_cache / "SPY.csv")
    selections.to_csv(args.output_dir / "screen.csv", index=False)


if __name__ == "__main__":
    main()
