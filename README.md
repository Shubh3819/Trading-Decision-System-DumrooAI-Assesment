# QuantFive — Five-Factor Trading Decision System

An independently implemented, educational research dashboard for the Dumroo Hackathon 2026
"5-Factor Trading Decision System" brief. It uses daily OHLCV observations, five transparent
factor votes, a BUY / SELL / STAY OUT decision, explicit risk controls, and a chronological
train/holdout evaluation.

> Simulation only. No brokerage integration or live orders. This software is not investment advice.

## Quick start (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Choose **Synthetic demo data** to run offline, or **Yahoo Finance** and enter a symbol such as
`RELIANCE.NS` to retrieve daily adjusted prices. Network availability and Yahoo Finance rate limits
may affect the latter.

## Five factors and rationale

| Factor | Vote | Rationale |
|---|---|---|
| Trend | +1 when close > EMA50, EMA20 > EMA50, and EMA50 rises over five sessions; otherwise -1 | Avoids entries against the broad trend |
| Momentum | +1 at RSI(14) >= 55; -1 at RSI <= 45; otherwise 0 | Separates positive/negative momentum from indecision |
| MACD | +1 when MACD > signal; otherwise -1 | Captures directional acceleration |
| Volatility regime | +1 when ATR(14)/close < 2.5%; -1 above 4%; otherwise 0 | Penalizes unusually volatile conditions |
| Relative volume | +1 when volume / 20-day average >= 1.1; -1 below 0.75; otherwise 0 | Checks participation behind price movement |

The composite score ranges from -5 to +5. A score at or above the threshold produces BUY.
A score at or below the negative threshold produces SELL (an exit signal for an existing long).
All other states are STAY OUT. Factor thresholds are transparent research choices, not optimized
claims. No parameter search is performed in this submission.

## Strategy and risk rules

- Long-only, at most one open position.
- Signal observed at session close; entry fill is the next session open, adjusted for slippage.
- Initial stop = 2 x ATR(14); target = 3 x ATR(14). A stop is checked before a target if both
  appear inside the same daily candle (conservative ordering).
- Quantity is the minimum of risk-budget sizing, 20% equity exposure cap, and available cash.
- Risk budget defaults to 1% of equity per trade.
- Default transaction costs: 10 bps commission and 5 bps slippage per side.
- Circuit breaker: stop initiating trades after 5% peak-to-trough equity drawdown.
- Daily profit target: stop initiating new positions for the session after a 1% daily equity gain. Daily loss limit: stop initiating new positions for the session after a 2% daily equity loss. These are configurable research defaults, not tuned values.
- Any open position is marked to market daily and liquidated at the final close for terminal reporting.

## Backtest and validation

The app computes a chronological 80/20 split with the final contiguous 20% reserved as holdout.
The evaluation helper runs both portions separately. There is no shuffle. The factor calculations
are causal (current and past observations only); entries execute on the next open rather than the
signal close. The demo app displays the full selected period for interactive exploration; use
`quantfive.evaluation.evaluate_train_test` for the formal split metrics.

Metrics include total return, CAGR, maximum drawdown, win rate, profit factor, and closed trade
count. Transaction costs are deducted from both entry and exit. Compare the strategy with the
buy-and-hold equity curve. A synthetic run is only a pipeline demonstration and must never be
presented as real market performance.

## Project structure

```text
app.py
quantfive/
  data.py          # Yahoo Finance and deterministic synthetic OHLCV loader
  engine.py        # indicator votes, decision engine, execution simulator, metrics
  evaluation.py    # chronological holdout split and separate train/test runs
tests/
  test_engine.py
requirements.txt
```

## Generate the assessment backtest report

For a real historical test (internet required):

```powershell
python scripts/generate_report.py --source "Yahoo Finance" --ticker RELIANCE.NS --years 5
```

For an offline pipeline check only:

```powershell
python scripts/generate_report.py --source "Synthetic demo data" --years 5
```

The script writes `reports/backtest_report.json`, `training_trades.csv`, and
`holdout_trades.csv`, and `factor_ablation.csv` (holdout sensitivity when each factor is neutralized). Use real historical results, note the exact data window and settings,
and do not submit synthetic results as actual-market performance.

## Tests

```powershell
pytest -q
```

## Known limitations and deliberately omitted work

- One symbol, one long position, daily bars, no shorting, leverage, options, futures, or intraday
  execution.
- No portfolio-wide multi-symbol allocation, corporate-action event modeling beyond adjusted
  Yahoo Finance input, borrow fees, taxes, or exchange-specific brokerage schedules.
- Daily OHLC bars cannot reveal the exact intraday order of stop/target touches. The simulator
  applies a conservative stop-first convention.
- The volatility and factor cutoffs are transparent hypotheses; they are not proven to add alpha.
- Yahoo Finance is a convenient public source, not a guaranteed institutional data feed.
- No hyperparameter optimization is included, reducing the risk of tuning to the evaluation sample.

## Ownership, provenance, and AI-use disclosure

This package is a clean-room implementation created for this assessment. The uploaded starter
archive was inspected to understand the existing dashboard's scope, but its Python implementation,
branding, strategy classes, and data files are not included in this package. The five-factor model,
decision logic, simulator, interface, tests, and documentation here are newly authored for this
submission with AI assistance. The submitter should review, run, understand, and adapt every file
before submission and should not claim authorship of third-party datasets, libraries, or market data.

This repository intentionally has no blanket ownership claim over third-party dependencies or
market data. Add a license only after deciding the terms under which you want to distribute your
own contributions.
