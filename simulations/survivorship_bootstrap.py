"""Estimate survivorship-related return inflation from paired monthly backtests."""

import argparse
import csv
from datetime import date
import json
from pathlib import Path

import numpy as np


def read_returns(path):
    columns = ("survivor_return", "point_in_time_return")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"date", *columns}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires date,survivor_return,point_in_time_return columns.")
        rows = sorted(
            (date.fromisoformat(row["date"]), *(float(row[column]) for column in columns))
            for row in reader
        )
    months = [day.year * 12 + day.month for day, *_ in rows]
    if not months or any(second - first != 1 for first, second in zip(months, months[1:])):
        raise ValueError("Provide exactly one paired return per month with no gaps.")
    returns = np.array([values for _, *values in rows])
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Monthly returns must be finite decimals greater than -1.")
    return rows[0][0], rows[-1][0], np.log1p(returns)


def bootstrap(log_returns, paths, block_length, seed):
    months = len(log_returns)
    rng = np.random.default_rng(seed)
    blocks = (months + block_length - 1) // block_length
    offsets = np.arange(block_length)
    gaps = np.empty(paths)
    for path in range(paths):
        starts = rng.integers(0, months - block_length + 1, size=blocks)
        sample_indices = (starts[:, None] + offsets).ravel()[:months]
        survivor, point_in_time = np.expm1(12 * log_returns[sample_indices].mean(axis=0))
        gaps[path] = 100 * (survivor - point_in_time)
    return np.quantile(gaps, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="CSV columns: date (YYYY-MM-DD), survivor_return, point_in_time_return. "
        "Use non-overlapping monthly simple returns from the same strategy and dates. "
        "The point-in-time backtest must use historical membership and include delisting "
        "returns. Keep the strategy, costs and other inputs comparable across both runs.",
    )
    parser.add_argument("paired_returns", type=Path)
    parser.add_argument("--paths", type=int, default=10_000)
    parser.add_argument("--block-months", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.paths, args.block_months) < 1 or args.seed < 0:
        parser.error("Path count and block length must be positive, and seed must be nonnegative.")
    try:
        first, last, log_returns = read_returns(args.paired_returns)
        if len(log_returns) < 2 * args.block_months:
            raise ValueError("Provide at least twice the block length in paired monthly observations.")
        survivor, point_in_time = np.expm1(12 * log_returns.mean(axis=0))
        lower, upper = bootstrap(log_returns, args.paths, args.block_months, args.seed)
        print(json.dumps({
            "first_month": first.isoformat(),
            "last_month": last.isoformat(),
            "monthly_observations": len(log_returns),
            "paths": args.paths,
            "block_months": args.block_months,
            "seed": args.seed,
            "survivor_only_annualized_return": float(survivor),
            "point_in_time_annualized_return": float(point_in_time),
            "estimated_inflation_percentage_points": float(100 * (survivor - point_in_time)),
            "bootstrap_95_percent_interval_percentage_points": [float(lower), float(upper)],
        }, indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
