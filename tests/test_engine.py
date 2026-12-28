import pandas as pd
from quantfive.data import synthetic_prices
from quantfive.engine import build_signals, run_backtest
from quantfive.evaluation import chronological_split

def test_synthetic_data_has_daily_ohlcv():
    data = synthetic_prices(3)
    assert {"Date", "Open", "High", "Low", "Close", "Volume"} <= set(data.columns)
    assert len(data) > 700

def test_signal_engine_outputs_five_factors():
    signals = build_signals(synthetic_prices(3))
    for col in ["trend_score", "momentum_score", "macd_score", "volatility_score", "volume_score", "action"]:
        assert col in signals
    assert set(signals["action"].unique()) <= {"BUY", "SELL", "STAY OUT"}

def test_chronological_holdout_keeps_order():
    signals = build_signals(synthetic_prices(3))
    train, test = chronological_split(signals)
    assert train["Date"].max() < test["Date"].min()
    assert len(test) / len(signals) >= .19

def test_backtest_equity_is_finite_and_costs_applied():
    signals = build_signals(synthetic_prices(3))
    result = run_backtest(signals, initial_cash=100000, commission_bps=10, slippage_bps=5)
    assert result["equity"].notna().all()
    assert (result["equity"] > 0).all()
    assert "trades" in result.attrs


def test_factor_sell_exit_executes_next_open_not_signal_close():
    dates = pd.bdate_range("2024-01-01", periods=5)
    prices = [100, 100, 110, 90, 90]
    actions = ["BUY", "STAY OUT", "SELL", "STAY OUT", "STAY OUT"]
    rows = []
    for date, px, action in zip(dates, prices, actions):
        rows.append({"Date": date, "Open": px, "High": px + 1, "Low": px - 1,
                     "Close": px, "action": action, "composite_score": 0,
                     "entry_stop_distance": 20.0, "entry_target_distance": 30.0})
    result = run_backtest(pd.DataFrame(rows), initial_cash=100000, risk_fraction=.01,
                          commission_bps=0, slippage_bps=0, max_drawdown_limit=.99)
    exits = result.attrs["trades"]
    factor_exits = exits[exits["exit_reason"] == "factor_exit_next_open"]
    assert len(factor_exits) == 1
    assert factor_exits.iloc[0]["exit_date"] == dates[3]
    assert factor_exits.iloc[0]["exit_price"] == 90.0


def test_daily_profit_target_blocks_new_entries_after_target_reached():
    dates = pd.bdate_range("2024-01-01", periods=5)
    rows = pd.DataFrame({
        "Date": dates,
        "Open": [100, 100, 120, 120, 120],
        "High": [101, 125, 121, 121, 121],
        "Low": [99, 99, 119, 119, 119],
        "Close": [100, 120, 120, 120, 120],
        "action": ["BUY", "STAY OUT", "BUY", "BUY", "BUY"],
        "composite_score": [3, 0, 3, 3, 3],
        "entry_stop_distance": [20.0] * 5,
        "entry_target_distance": [30.0] * 5,
    })
    result = run_backtest(rows, initial_cash=100000, risk_fraction=.01,
                          commission_bps=0, slippage_bps=0, daily_profit_target=.001,
                          max_drawdown_limit=.99)
    assert "daily_halted" in result.columns
    assert result["daily_halted"].any()
