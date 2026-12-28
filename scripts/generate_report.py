from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution as `python scripts/generate_report.py` from project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantfive.data import load_market_data
from quantfive.engine import build_signals
from quantfive.evaluation import evaluate_train_test, factor_ablation


def main():
    parser = argparse.ArgumentParser(
        description="Generate a chronological QuantFive assessment report."
    )
    parser.add_argument(
        "--source",
        choices=["Synthetic demo data", "Yahoo Finance"],
        default="Yahoo Finance",
    )
    parser.add_argument("--ticker", default="RELIANCE.NS")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--capital", type=float, default=500000)
    parser.add_argument("--commission-bps", type=float, default=10)
    parser.add_argument("--slippage-bps", type=float, default=5)
    parser.add_argument(
        "--daily-profit-target",
        type=float,
        default=0.01,
        help="Daily equity profit target as a fraction; default 0.01 = 1%%",
    )
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()

    data = load_market_data(args.ticker, args.years, args.source)
    signals = build_signals(data)

    params = {
        "initial_cash": args.capital,
        "commission_bps": args.commission_bps,
        "slippage_bps": args.slippage_bps,
        "daily_profit_target": args.daily_profit_target,
    }

    result = evaluate_train_test(signals, **params)
    ablation = factor_ablation(signals, **params)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "symbol": args.ticker if args.source == "Yahoo Finance" else "SYNTHETIC_DEMO",
        "source": args.source,
        "first_date": str(data["Date"].min().date()),
        "last_date": str(data["Date"].max().date()),
        "daily_observations": int(len(data)),
        "split": "chronological 80/20",
        "training_metrics": result["train"],
        "holdout_metrics": result["test"],
        "buy_and_hold_training_metrics": result["train_buy_hold"],
        "buy_and_hold_holdout_metrics": result["test_buy_hold"],
        "strategy_minus_buy_and_hold_return_pp": {
            "training": (
                result["train"]["total_return_pct"]
                - result["train_buy_hold"]["total_return_pct"]
            ),
            "holdout": (
                result["test"]["total_return_pct"]
                - result["test_buy_hold"]["total_return_pct"]
            ),
        },
        "costs": {
            "commission_bps_per_side": args.commission_bps,
            "slippage_bps_per_side": args.slippage_bps,
        },
        "risk_settings": {
            "daily_profit_target_fraction": args.daily_profit_target,
            "risk_fraction_per_trade": 0.01,
            "daily_loss_limit_fraction": 0.02,
            "max_drawdown_limit_fraction": 0.05,
            "max_exposure_fraction": 0.20,
        },
        "factor_scoring": {
            "trend": "bullish +1, bearish -1, mixed/unclear 0; BUY requires trend +1",
            "momentum": "RSI >= 55: +1; RSI <= 45: -1; otherwise 0",
            "macd": "MACD above signal and above zero: +1; below signal and below zero: -1; otherwise 0",
            "volatility": "ATR/close > 4%: -1; otherwise 0",
            "relative_volume": "volume ratio >= 1.1: +1; below 0.75: -1; otherwise 0",
        },
        "benchmark_methodology": (
            "Buy-and-hold buys at the first session open and liquidates at the "
            "last session close of each identical training/holdout partition. "
            "Entry and exit commission and slippage are included. The benchmark "
            "does not use QuantFive's position-sizing or risk-stop rules."
        ),
        "warning": (
            "Synthetic results are not historical market evidence."
            if args.source == "Synthetic demo data"
            else "Historical backtest is not a guarantee of future results."
        ),
    }

    (output_dir / "backtest_report.json").write_text(
        json.dumps(report, indent=2, default=float),
        encoding="utf-8",
    )

    trade_columns = [
        "entry_date",
        "exit_date",
        "entry_price",
        "exit_price",
        "quantity",
        "pnl",
        "return_pct",
        "entry_score",
        "entry_trend_score",
        "entry_momentum_score",
        "entry_macd_score",
        "entry_volatility_score",
        "entry_volume_score",
        "entry_reason",
        "exit_reason",
    ]

    for key, filename in [
        ("train_trades", "training_trades.csv"),
        ("test_trades", "holdout_trades.csv"),
    ]:
        trades = result[key].copy()
        for column in trade_columns:
            if column not in trades.columns:
                trades[column] = None
        trades[trade_columns].to_csv(output_dir / filename, index=False)

    ablation.to_csv(output_dir / "factor_ablation.csv", index=False)

    # Convenient side-by-side CSV for the dashboard/submission report.
    benchmark_rows = [
        {
            "Period": "Training",
            "QuantFive return (%)": result["train"]["total_return_pct"],
            "Buy-and-hold return (%)": result["train_buy_hold"]["total_return_pct"],
            "QuantFive max drawdown (%)": result["train"]["max_drawdown_pct"],
            "Buy-and-hold max drawdown (%)": result["train_buy_hold"]["max_drawdown_pct"],
            "QuantFive CAGR (%)": result["train"]["cagr_pct"],
            "Buy-and-hold CAGR (%)": result["train_buy_hold"]["cagr_pct"],
        },
        {
            "Period": "Holdout",
            "QuantFive return (%)": result["test"]["total_return_pct"],
            "Buy-and-hold return (%)": result["test_buy_hold"]["total_return_pct"],
            "QuantFive max drawdown (%)": result["test"]["max_drawdown_pct"],
            "Buy-and-hold max drawdown (%)": result["test_buy_hold"]["max_drawdown_pct"],
            "QuantFive CAGR (%)": result["test"]["cagr_pct"],
            "Buy-and-hold CAGR (%)": result["test_buy_hold"]["cagr_pct"],
        },
    ]
    import pandas as pd

    pd.DataFrame(benchmark_rows).to_csv(
        output_dir / "benchmark_comparison.csv",
        index=False,
    )

    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
