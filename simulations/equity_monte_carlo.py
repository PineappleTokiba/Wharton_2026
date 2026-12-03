"""Simulate the potential and stability equity phases using annual return assumptions."""

import argparse
import json
from pathlib import Path

import numpy as np


def phase(rng, paths, years, assumptions):
    mean = float(assumptions["annual_return"])
    volatility = float(assumptions["annual_volatility"])
    if not np.isfinite([mean, volatility]).all() or mean <= -1 or volatility < 0:
        raise ValueError("Annual return must exceed -100% and volatility must be nonnegative.")
    # Match the arithmetic mean and standard deviation of one-year simple returns.
    log_variance = np.log1p((volatility / (1 + mean)) ** 2)
    log_mean = np.log1p(mean) - log_variance / 2
    return rng.normal(log_mean, np.sqrt(log_variance), size=(paths, years))


def simulate(rng, paths, assumptions, initial, target, potential_years, stability_years, second_year_equity=0):
    potential = phase(rng, paths, potential_years, assumptions["potential"])
    stability = phase(rng, paths, stability_years, assumptions["stability"])
    potential_return = np.expm1(potential.sum(axis=1))
    value_at_transition = initial * (1 + potential_return)
    value_at_transition += second_year_equity * np.exp(potential[:, 1:].sum(axis=1))
    stability_return = np.expm1(stability.sum(axis=1))
    stability_annual_returns = np.expm1(stability)
    facility_value = value_at_transition * (1 + stability_return)
    facility_return = facility_value / (initial + second_year_equity) - 1
    return {
        "potential_inputs": assumptions["potential"],
        "stability_inputs": assumptions["stability"],
        "potential_cumulative_return_p05": float(np.quantile(potential_return, 0.05)),
        "stability_simulated_annual_return": float(stability_annual_returns.mean()),
        "stability_simulated_annual_volatility": float(stability_annual_returns.std()),
        "stability_cumulative_return_p05": float(np.quantile(stability_return, 0.05)),
        "stability_cumulative_return_median": float(np.quantile(stability_return, 0.50)),
        "stability_cumulative_return_p95": float(np.quantile(stability_return, 0.95)),
        "facility_date_cumulative_return_p05": float(np.quantile(facility_return, 0.05)),
        "facility_date_equity_value_p05": float(np.quantile(facility_value, 0.05)),
        "facility_date_equity_value_median": float(np.quantile(facility_value, 0.50)),
        "facility_date_equity_value_p95": float(np.quantile(facility_value, 0.95)),
        "facility_target_success_fraction": float(np.mean(facility_value >= target)),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            'JSON example with hypothetical inputs: {"potential":{"annual_return":0.08,'
            '"annual_volatility":0.22},"stability":{"annual_return":0.05,'
            '"annual_volatility":0.12},"stress":{"potential":{"annual_return":-0.02,'
            '"annual_volatility":0.30},"stability":{"annual_return":0.01,'
            '"annual_volatility":0.18}}}. The stress object is optional. Returns and '
            'volatilities are decimals. The facility target is a withdrawal from '
            'the entire ending equity sleeve, with no minimum balance reserved afterward.'
        ),
    )
    parser.add_argument("assumptions", type=Path, help="JSON file of annual price-return assumptions")
    parser.add_argument("--paths", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--initial-equity", type=float, default=115_000)
    parser.add_argument("--second-year-equity", type=float, default=0, help="Additional deposit at the start of year two")
    parser.add_argument("--facility-target", type=float, default=100_000)
    parser.add_argument("--potential-years", type=int, default=4, help="Default spans 2027 to 2031")
    parser.add_argument("--stability-years", type=int, default=2, help="Default spans 2031 to 2033")
    args = parser.parse_args()
    if min(args.paths, args.potential_years, args.stability_years) < 1 or args.seed < 0:
        parser.error("Path count and phase lengths must be positive, and seed must be nonnegative.")
    if not np.isfinite([args.initial_equity, args.facility_target]).all() or min(
        args.initial_equity, args.facility_target
    ) <= 0:
        parser.error("Initial equity and facility target must be positive and finite.")
    if not np.isfinite(args.second_year_equity) or args.second_year_equity < 0:
        parser.error("Second-year equity must be nonnegative and finite.")
    try:
        assumptions = json.loads(args.assumptions.read_text(encoding="utf-8"))
        rng = np.random.default_rng(args.seed)
        scenarios = {"baseline": assumptions}
        if "stress" in assumptions:
            scenarios["stress"] = assumptions["stress"]
        results = {
            name: simulate(
                rng, args.paths, scenario, args.initial_equity, args.facility_target,
                args.potential_years, args.stability_years, args.second_year_equity,
            )
            for name, scenario in scenarios.items()
        }
        print(json.dumps({
            "model": "Independent annual lognormal returns, without separately modeled dividends or bond coupons",
            "paths_per_scenario": args.paths,
            "seed": args.seed,
            "initial_equity": args.initial_equity,
            "second_year_equity": args.second_year_equity,
            "facility_target": args.facility_target,
            "potential_years": args.potential_years,
            "stability_years": args.stability_years,
            "scenarios": results,
        }, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
