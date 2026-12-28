from __future__ import annotations

import numpy as np
import pandas as pd


FACTOR_COLUMNS = {
    "trend_score": "trend",
    "momentum_score": "momentum",
    "macd_score": "MACD",
    "volatility_score": "volatility",
    "volume_score": "relative_volume",
}


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(
        alpha=1 / window, adjust=False, min_periods=window
    ).mean()
    loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / window, adjust=False, min_periods=window
    ).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def build_signals(prices: pd.DataFrame, threshold: int = 3) -> pd.DataFrame:
    """Calculate causal indicators and a five-factor decision using past/current bars only."""
    df = prices.copy().reset_index(drop=True)
    close, high, low = df["Close"], df["High"], df["Low"]

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema50_slope = ema50.diff(5)

    df["rsi14"] = _rsi(close)
    fast = close.ewm(span=12, adjust=False).mean()
    slow = close.ewm(span=26, adjust=False).mean()
    df["macd"] = fast - slow
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = true_range.rolling(14, min_periods=14).mean()
    df["atr_pct"] = df["atr14"] / close
    df["volume_ratio"] = (
        df["Volume"] / df["Volume"].rolling(20, min_periods=20).mean()
    )

    # Trend: bullish +1, bearish -1, mixed/unclear 0.
    bullish_trend = (close > ema50) & (ema20 > ema50) & (ema50_slope > 0)
    bearish_trend = (close < ema50) & (ema20 < ema50) & (ema50_slope < 0)
    df["trend_score"] = np.select(
        [bullish_trend, bearish_trend], [1, -1], default=0
    ).astype(int)

    # Momentum: retain a neutral RSI band between 45 and 55.
    df["momentum_score"] = np.select(
        [df["rsi14"] >= 55, df["rsi14"] <= 45],
        [1, -1],
        default=0,
    ).astype(int)

    # MACD: require both relative direction and position around zero.
    bullish_macd = (df["macd"] > df["macd_signal"]) & (df["macd"] > 0)
    bearish_macd = (df["macd"] < df["macd_signal"]) & (df["macd"] < 0)
    df["macd_score"] = np.select(
        [bullish_macd, bearish_macd], [1, -1], default=0
    ).astype(int)

    # Volatility is a risk filter, not a directional signal.
    # Normal/low volatility is neutral; unusually high ATR/price is penalised.
    df["volatility_score"] = np.where(df["atr_pct"] > 0.04, -1, 0).astype(int)

    # Relative volume: strong participation confirms; exceptionally weak volume penalises.
    df["volume_score"] = np.select(
        [df["volume_ratio"] >= 1.1, df["volume_ratio"] < 0.75],
        [1, -1],
        default=0,
    ).astype(int)

    votes = list(FACTOR_COLUMNS)
    df["composite_score"] = df[votes].sum(axis=1)
    df["action"] = np.select(
        [
            (df["composite_score"] >= threshold) & (df["trend_score"] == 1),
            df["composite_score"] <= -threshold,
        ],
        ["BUY", "SELL"],
        default="STAY OUT",
    )
    df["entry_stop_distance"] = 2.0 * df["atr14"]
    df["entry_target_distance"] = 3.0 * df["atr14"]

    return (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["atr14", "volume_ratio"])
        .reset_index(drop=True)
    )


def _metrics(
    equity: pd.Series, trades: pd.DataFrame, periods_per_year: int = 252
) -> dict:
    if equity.empty:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "trades": 0,
            "profit_factor": 0.0,
        }

    total = equity.iloc[-1] / equity.iloc[0] - 1
    n = max(len(equity) - 1, 1)
    cagr = (
        (equity.iloc[-1] / equity.iloc[0]) ** (periods_per_year / n) - 1
        if equity.iloc[-1] > 0
        else -1
    )
    peak = equity.cummax()
    drawdown = equity / peak - 1
    pnl = trades["pnl"] if not trades.empty else pd.Series(dtype=float)
    wins = pnl[pnl > 0].sum()
    losses = abs(pnl[pnl < 0].sum())

    return {
        "total_return_pct": total * 100,
        "cagr_pct": cagr * 100,
        "max_drawdown_pct": abs(drawdown.min()) * 100,
        "win_rate_pct": pnl.gt(0).mean() * 100 if len(pnl) else 0.0,
        "trades": int(len(pnl)),
        "profit_factor": (
            float(wins / losses)
            if losses
            else (float("inf") if wins else 0.0)
        ),
    }


def run_backtest(
    signals: pd.DataFrame,
    initial_cash: float = 500000,
    risk_fraction: float = 0.01,
    commission_bps: float = 10,
    slippage_bps: float = 5,
    daily_loss_limit: float = 0.02,
    daily_profit_target: float = 0.01,
    max_drawdown_limit: float = 0.05,
    max_exposure: float = 0.20,
) -> pd.DataFrame:
    """Long-only daily-bar simulator with next-open signal entries and exits."""
    required = {
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "action",
        "entry_stop_distance",
        "entry_target_distance",
    }
    missing = required - set(signals.columns)
    if missing:
        raise ValueError(f"Signals missing required columns: {sorted(missing)}")
    if initial_cash <= 0 or not 0 < risk_fraction <= 1:
        raise ValueError("initial_cash must be positive and risk_fraction must be in (0, 1].")
    if not 0 <= daily_loss_limit < 1 or daily_profit_target < 0:
        raise ValueError("Invalid daily profit/loss limits.")
    if not 0 < max_drawdown_limit < 1 or not 0 < max_exposure <= 1:
        raise ValueError("Invalid drawdown limit or exposure cap.")

    df = signals.copy().reset_index(drop=True)
    cash, qty, entry, stop, target = float(initial_cash), 0, 0.0, 0.0, 0.0
    entry_date, entry_fee = None, 0.0
    entry_score, entry_reason = None, ""
    entry_factors: dict[str, int] = {}
    trades, rows = [], []
    peak_equity = float(initial_cash)
    commission, slippage = commission_bps / 10000, slippage_bps / 10000
    halted, pending_entry, pending_exit = False, False, False
    previous_equity = float(initial_cash)
    current_day, day_start_equity, daily_halted = None, float(initial_cash), False

    for i, r in df.iterrows():
        date = pd.Timestamp(r["Date"])
        day = date.date()
        open_px, high, low, close = map(
            float, (r["Open"], r["High"], r["Low"], r["Close"])
        )

        if day != current_day:
            current_day = day
            day_start_equity = previous_equity
            daily_halted = False

        # A SELL signal from yesterday is filled at today's open.
        if pending_exit and qty > 0:
            fill = open_px * (1 - slippage)
            fee = qty * fill * commission
            pnl = qty * (fill - entry) - fee - entry_fee
            cash += qty * fill - fee
            trades.append(
                {
                    "entry_date": entry_date,
                    "exit_date": date,
                    "entry_price": entry,
                    "exit_price": fill,
                    "quantity": qty,
                    "pnl": pnl,
                    "return_pct": (fill / entry - 1) * 100,
                    "entry_score": entry_score,
                    "entry_reason": entry_reason,
                    **entry_factors,
                    "exit_reason": "factor_exit_next_open",
                }
            )
            qty, entry, stop, target, entry_fee, entry_date = (
                0, 0.0, 0.0, 0.0, 0.0, None
            )
            entry_score, entry_reason, entry_factors = None, "", {}
        pending_exit = False

        # A BUY signal from yesterday is filled at today's open.
        if pending_entry and qty == 0 and not halted:
            fill = open_px * (1 + slippage)
            stop_dist = max(float(df.iloc[i - 1]["entry_stop_distance"]), fill * 0.005)
            target_dist = max(
                float(df.iloc[i - 1]["entry_target_distance"]), stop_dist * 1.25
            )
            risk_budget = cash * risk_fraction
            shares_by_risk = int(risk_budget / stop_dist)
            shares_by_exposure = int((cash * max_exposure) / fill)
            shares_by_cash = int(cash / (fill * (1 + commission)))
            new_qty = max(
                0, min(shares_by_risk, shares_by_exposure, shares_by_cash)
            )

            if new_qty:
                entry_fee = new_qty * fill * commission
                cash -= new_qty * fill + entry_fee
                qty, entry, stop, target, entry_date = (
                    new_qty, fill, fill - stop_dist, fill + target_dist, date
                )
                signal_row = df.iloc[i - 1]
                entry_score = int(signal_row.get("composite_score", 0))
                entry_factors = {
                    f"entry_{column}": int(signal_row.get(column, 0))
                    for column in FACTOR_COLUMNS
                }
                entry_reason = "BUY signal: " + ", ".join(
                    f"{label}={entry_factors['entry_' + column]}"
                    for column, label in FACTOR_COLUMNS.items()
                )
        pending_entry = False

        # Intraday protective orders use a conservative stop-first convention.
        if qty > 0:
            exit_px, reason = None, None
            if low <= stop:
                exit_px, reason = stop, "stop_loss"
            elif high >= target:
                exit_px, reason = target, "take_profit"

            if exit_px is not None:
                fill = exit_px * (1 - slippage)
                fee = qty * fill * commission
                pnl = qty * (fill - entry) - fee - entry_fee
                cash += qty * fill - fee
                trades.append(
                    {
                        "entry_date": entry_date,
                        "exit_date": date,
                        "entry_price": entry,
                        "exit_price": fill,
                        "quantity": qty,
                        "pnl": pnl,
                        "return_pct": (fill / entry - 1) * 100,
                        "entry_score": entry_score,
                        "entry_reason": entry_reason,
                        **entry_factors,
                        "exit_reason": reason,
                    }
                )
                qty, entry, stop, target, entry_fee, entry_date = (
                    0, 0.0, 0.0, 0.0, 0.0, None
                )
                entry_score, entry_reason, entry_factors = None, "", {}

        equity_close = cash + qty * close
        peak_equity = max(peak_equity, equity_close)
        drawdown = equity_close / peak_equity - 1
        if drawdown <= -max_drawdown_limit:
            halted = True

        daily_return = (
            equity_close / day_start_equity - 1 if day_start_equity else 0.0
        )
        if daily_return >= daily_profit_target or daily_return <= -daily_loss_limit:
            daily_halted = True

        # Factor decisions are made at close and only filled at the next open.
        if qty > 0 and r["action"] == "SELL" and i + 1 < len(df):
            pending_exit = True
        elif (
            qty == 0
            and i + 1 < len(df)
            and not halted
            and not daily_halted
            and r["action"] == "BUY"
        ):
            pending_entry = True

        rows.append(
            {
                "date": date,
                "equity": equity_close,
                "cash": cash,
                "position": qty,
                "close": close,
                "action": r["action"],
                "composite_score": r.get("composite_score", np.nan),
                "halted": halted,
                "daily_halted": daily_halted,
                "daily_return_pct": daily_return * 100,
            }
        )
        previous_equity = equity_close

    if qty > 0:
        last_row = df.iloc[-1]
        fill = float(last_row["Close"]) * (1 - slippage)
        fee = qty * fill * commission
        pnl = qty * (fill - entry) - fee - entry_fee
        cash += qty * fill - fee
        trades.append(
            {
                "entry_date": entry_date,
                "exit_date": pd.Timestamp(last_row["Date"]),
                "entry_price": entry,
                "exit_price": fill,
                "quantity": qty,
                "pnl": pnl,
                "return_pct": (fill / entry - 1) * 100,
                "exit_reason": "end_of_test",
                "entry_score": entry_score,
                "entry_reason": entry_reason,
                **entry_factors,
            }
        )
        rows[-1]["equity"], rows[-1]["cash"], rows[-1]["position"] = (
            cash, cash, 0
        )

    out = pd.DataFrame(rows)
    out["drawdown_pct"] = (out["equity"] / out["equity"].cummax() - 1) * 100
    out["buy_hold_equity"] = initial_cash * (
        out["close"] / out["close"].iloc[0]
    )
    out.attrs["trades"] = pd.DataFrame(trades)
    out.attrs["metrics"] = _metrics(out["equity"], out.attrs["trades"])
    return out


def summarize_results(result: pd.DataFrame) -> dict:
    return result.attrs.get(
        "metrics",
        _metrics(result["equity"], result.attrs.get("trades", pd.DataFrame())),
    )
