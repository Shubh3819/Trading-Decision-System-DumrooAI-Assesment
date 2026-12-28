from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import run_backtest, summarize_results


def chronological_split(
    signals: pd.DataFrame, test_fraction: float = 0.20
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the final contiguous block for final evaluation."""
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.50")
    cut = int(len(signals) * (1 - test_fraction))
    return (
        signals.iloc[:cut].copy().reset_index(drop=True),
        signals.iloc[cut:].copy().reset_index(drop=True),
    )


def _buy_and_hold_metrics(
    prices: pd.DataFrame,
    initial_cash: float = 500000,
    commission_bps: float = 10,
    slippage_bps: float = 5,
) -> dict:
    """
    Calculate a long-only buy-and-hold benchmark over exactly the supplied
    date range. Buy at the first session open and liquidate at the final
    session close. Entry and exit commission/slippage are included.
    """
    if prices.empty:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "buy_date": None,
            "sell_date": None,
            "quantity": 0,
            "initial_cash": float(initial_cash),
            "final_equity_after_exit_costs": float(initial_cash),
            "commission_bps_per_side": commission_bps,
            "slippage_bps_per_side": slippage_bps,
        }

    required = {"Date", "Open", "Close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Prices missing required columns: {sorted(missing)}")
    if initial_cash <= 0:
        raise ValueError("initial_cash must be positive")

    frame = prices.reset_index(drop=True).copy()
    commission = commission_bps / 10000.0
    slippage = slippage_bps / 10000.0

    first_open = float(frame.iloc[0]["Open"])
    last_close = float(frame.iloc[-1]["Close"])
    entry_fill = first_open * (1 + slippage)
    exit_fill = last_close * (1 - slippage)

    quantity = int(initial_cash / (entry_fill * (1 + commission)))
    entry_notional = quantity * entry_fill
    entry_fee = entry_notional * commission
    cash_after_entry = initial_cash - entry_notional - entry_fee

    # Mark the position to each daily close. On the final day, replace the
    # marked value with the net liquidation value after exit costs.
    equity = cash_after_entry + quantity * frame["Close"].astype(float)
    equity = equity.astype(float).reset_index(drop=True)

    exit_notional = quantity * exit_fill
    exit_fee = exit_notional * commission
    final_equity = cash_after_entry + exit_notional - exit_fee
    if len(equity):
        equity.iloc[-1] = final_equity

    total_return = final_equity / initial_cash - 1
    n = max(len(frame) - 1, 1)
    cagr = (
        (final_equity / initial_cash) ** (252 / n) - 1
        if final_equity > 0
        else -1.0
    )
    drawdown = equity / equity.cummax() - 1
    max_drawdown = abs(float(drawdown.min())) if len(drawdown) else 0.0

    return {
        "total_return_pct": float(total_return * 100),
        "cagr_pct": float(cagr * 100),
        "max_drawdown_pct": float(max_drawdown * 100),
        "buy_date": str(pd.Timestamp(frame.iloc[0]["Date"]).date()),
        "sell_date": str(pd.Timestamp(frame.iloc[-1]["Date"]).date()),
        "quantity": quantity,
        "initial_cash": float(initial_cash),
        "final_equity_after_exit_costs": float(final_equity),
        "commission_bps_per_side": float(commission_bps),
        "slippage_bps_per_side": float(slippage_bps),
    }


def evaluate_train_test(signals: pd.DataFrame, **kwargs) -> dict:
    """
    Evaluate the strategy on chronological training and holdout partitions.
    Also calculate a buy-and-hold benchmark on each identical partition.
    """
    train, test = chronological_split(signals)

    train_result = run_backtest(train, **kwargs)
    test_result = run_backtest(test, **kwargs)

    initial_cash = kwargs.get("initial_cash", 500000)
    commission_bps = kwargs.get("commission_bps", 10)
    slippage_bps = kwargs.get("slippage_bps", 5)

    train_buy_hold = _buy_and_hold_metrics(
        train,
        initial_cash=initial_cash,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
    )
    test_buy_hold = _buy_and_hold_metrics(
        test,
        initial_cash=initial_cash,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
    )

    return {
        "train": summarize_results(train_result),
        "test": summarize_results(test_result),
        "train_buy_hold": train_buy_hold,
        "test_buy_hold": test_buy_hold,
        "train_result": train_result,
        "test_result": test_result,
        "train_trades": train_result.attrs["trades"],
        "test_trades": test_result.attrs["trades"],
    }


def factor_ablation(
    signals: pd.DataFrame, threshold: int = 3, **kwargs
) -> pd.DataFrame:
    """
    Compare holdout performance after neutralizing one factor at a time.

    This is a sensitivity check, not proof that a factor adds alpha.
    The active engine's bullish-trend BUY confirmation is retained.
    """
    factors = [
        "trend_score",
        "momentum_score",
        "macd_score",
        "volatility_score",
        "volume_score",
    ]
    rows = []
    variants = [("All five factors", None)] + [
        (
            f"Without {name.replace('_score', '').replace('_', ' ').title()}",
            name,
        )
        for name in factors
    ]

    _, test_base = chronological_split(signals)

    for label, omitted in variants:
        candidate = test_base.copy()
        if omitted:
            candidate[omitted] = 0
        candidate["composite_score"] = candidate[factors].sum(axis=1)
        candidate["action"] = "STAY OUT"
        candidate.loc[
            (candidate["composite_score"] >= threshold)
            & (candidate["trend_score"] == 1),
            "action",
        ] = "BUY"
        candidate.loc[candidate["composite_score"] <= -threshold, "action"] = "SELL"

        result = run_backtest(candidate, **kwargs)
        metrics = summarize_results(result)
        rows.append(
            {
                "Variant": label,
                "Holdout return (%)": metrics["total_return_pct"],
                "Holdout max drawdown (%)": metrics["max_drawdown_pct"],
                "Holdout win rate (%)": metrics["win_rate_pct"],
                "Holdout trades": metrics["trades"],
                "Profit factor": metrics["profit_factor"],
            }
        )

    return pd.DataFrame(rows)
