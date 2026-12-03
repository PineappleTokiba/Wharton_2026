"""Project scheduled Treasury cash receipts and test coverage of dated payments."""

import argparse
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path


def money(value):
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise ValueError("Enter a decimal dollar amount.") from None
    if not amount.is_finite() or amount < 0 or amount != round(amount, 2):
        raise ValueError("Dollar amounts must be nonnegative and specified to the nearest cent.")
    return amount


def read_cash_flows(path, start):
    events = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"date", "type", "amount"}.issubset(reader.fieldnames or []):
            raise ValueError("Cash-flow CSV requires date,type,amount columns.")
        for row in reader:
            day = date.fromisoformat(row["date"])
            kind = row["type"].strip().lower()
            amount = money(row["amount"])
            if day < start or kind not in {"coupon", "principal", "payment"} or amount == 0:
                raise ValueError(f"Invalid cash-flow row at line {reader.line_num}.")
            events.append((day, kind, amount))
    if not events:
        raise ValueError("Provide at least one cash-flow row.")
    # Credit receipts before testing payments due on the same day.
    return sorted(events, key=lambda event: (event[0], event[1] == "payment"))


def project(events, horizon, opening_cash):
    cash = opening_cash
    totals = dict.fromkeys(("coupon", "principal", "payment"), Decimal(0))
    payments = []
    for day, kind, amount in events:
        if day > horizon:
            break
        totals[kind] += amount
        if kind != "payment":
            cash += amount
            continue
        paid = min(cash, amount)
        cash -= paid
        payments.append({"date": day.isoformat(), "due": amount, "paid": paid, "shortfall": amount - paid})
    return {
        "coupon_cash": totals["coupon"],
        "matured_principal": totals["principal"],
        "gross_cash_receipts": totals["coupon"] + totals["principal"],
        "payments_due": totals["payment"],
        "payments_paid": sum((payment["paid"] for payment in payments), Decimal(0)),
        "ending_cash": cash,
        "all_scheduled_payments_covered": all(not payment["shortfall"] for payment in payments) if payments else None,
        "payments": payments,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="CSV columns: date (YYYY-MM-DD), type (coupon, principal, or payment), and amount (positive USD). "
        "Enter each scheduled receipt and liability. Paid amounts leave the sleeve, cash earns zero, "
        "and receipts are credited before same-day payments. Run through the final obligation for coverage.",
    )
    parser.add_argument("cash_flows", type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--horizon", required=True, type=date.fromisoformat, help="Inclusive end date")
    parser.add_argument("--initial-bond-cost", required=True, type=money, help="Purchase cost, excluding opening cash")
    parser.add_argument("--opening-cash", default="0", type=money)
    parser.add_argument("--ending-bond-value", type=money, help="Market value of bonds remaining at horizon, excluding cash")
    args = parser.parse_args()
    if args.horizon <= args.start or args.initial_bond_cost == 0:
        parser.error("Horizon must follow start and initial bond cost must be positive.")
    try:
        result = project(read_cash_flows(args.cash_flows, args.start), args.horizon, args.opening_cash)
        result["cash_receipts_percent_of_initial_bond_cost"] = float(
            100 * result["gross_cash_receipts"] / args.initial_bond_cost
        )
        # Principal receipts include returned capital. Value the remaining bonds before reporting gain.
        if args.ending_bond_value is not None:
            gain = result["gross_cash_receipts"] + args.ending_bond_value - args.initial_bond_cost
            result["bond_gain_dollars"] = gain
            result["bond_gain_percent_of_initial_cost"] = float(100 * gain / args.initial_bond_cost)
        print(json.dumps({
            "start": args.start.isoformat(),
            "horizon": args.horizon.isoformat(),
            "initial_bond_cost": args.initial_bond_cost,
            "opening_cash": args.opening_cash,
            "ending_bond_value": args.ending_bond_value,
            **result,
        }, indent=2, default=str))
    except (OSError, TypeError, ValueError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
