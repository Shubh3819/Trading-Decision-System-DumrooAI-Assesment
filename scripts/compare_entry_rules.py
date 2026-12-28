from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow direct execution from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantfive.data import load_market_data
from quantfive.engine import run_backtest, summarize_results, build_signals
from quantfive.evaluation import chronological_split


def evaluate_rule(
    training: pd.DataFrame,
    require_bullish_trend: bool,
    backtest_params: dict,
) -> tuple[dict, pd.DataFrame]:
    candidate = training.copy()

    if require_bullish_trend:
        # Keep the existing composite threshold, but reject BUYs without
        # a bullish trend vote. SELL signals and all risk controls stay intact.
        reject_buy = (candidate["action"] == "BUY") & (
            candidate["trend_score"] != 1
        )
        candidate.loc[reject_buy, "action"] = "STAY OUT"

    result = run_backtest(candidate, **backtest_params)
    metrics = summarize_results(result)
    return metrics, result.attrs["trades"].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the current and trend-confirmed entry rules using "
            "training data only. The holdout period is not evaluated."
        )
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
    parser.add_argument("--daily-profit-target", type=float, default=0.01)
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()

    market_data = load_market_data(args.ticker, args.years, args.source)
    signals = build_signals(market_data)

    # The final chronological 20% is deliberately excluded from this experiment.
    training, _reserved_holdout = chronological_split(signals, test_fraction=0.20)

    params = {
        "initial_cash": args.capital,
        "commission_bps": args.commission_bps,
        "slippage_bps": args.slippage_bps,
        "daily_profit_target": args.daily_profit_target,
    }

    variants = [
        ("Current entry rule", False),
        ("Require bullish trend", True),
    ]

    rows = []
    trade_frames = []

    for label, require_trend in variants:
        metrics, trades = evaluate_rule(training, require_trend, params)
        rows.append(
            {
                "Variant": label,
                "Training return (%)": metrics["total_return_pct"],
                "Training CAGR (%)": metrics["cagr_pct"],
                "Training max drawdown (%)": metrics["max_drawdown_pct"],
                "Training win rate (%)": metrics["win_rate_pct"],
                "Training trades": metrics["trades"],
                "Training profit factor": metrics["profit_factor"],
            }
        )
        if not trades.empty:
            trades.insert(0, "variant", label)
            trade_frames.append(trades)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(
        output_dir / "training_entry_rule_comparison.csv",
        index=False,
    )

    if trade_frames:
        pd.concat(trade_frames, ignore_index=True).to_csv(
            output_dir / "training_entry_rule_trades.csv",
            index=False,
        )

    print("TRAINING-ONLY ENTRY RULE COMPARISON")
    print("The final chronological 20% holdout was not evaluated.")
    print(comparison.to_string(index=False))
    print(
        f"\nSaved: {output_dir / 'training_entry_rule_comparison.csv'}"
    )
    if trade_frames:
        print(f"Saved: {output_dir / 'training_entry_rule_trades.csv'}")


if __name__ == "__main__":
    main()
