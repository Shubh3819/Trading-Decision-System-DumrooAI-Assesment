# Dumroo Hackathon 2026 — Design and Validation Note

## Design summary
QuantFive is a daily-bar, long-only trading research system. Five votes represent trend (EMA20/EMA50
and EMA50 slope), momentum (RSI14), MACD direction, ATR-based volatility regime, and relative
volume. The votes sum to a score from -5 to +5. A positive threshold produces BUY, a negative
threshold produces SELL, and the middle region produces STAY OUT. The UI displays each factor so
a decision can be audited rather than treated as a black box.

## Strategy and risk
Signals are evaluated at the close and filled at the following session's open. Initial stop and
target distances are 2 ATR and 3 ATR. Position size is constrained by a 1% equity risk budget,
20% exposure ceiling, and available cash. The simulator charges commission and slippage on both
sides, enforces a 2% initial-capital daily realized-loss threshold, and stops new entries after a
5% peak-to-trough drawdown. A conservative stop-first convention is used when both stop and target
are inside one daily candle.

## Validation and results
The project provides a chronological 80/20 split; the final contiguous 20% is reserved as the
holdout. Report train and holdout metrics separately using
`quantfive.evaluation.evaluate_train_test`. Metrics include return, CAGR, drawdown, win rate,
profit factor, and trade count. Do not report synthetic demo results as historical market results.
Before submission, run the holdout on a documented real symbol and date range, save the output,
and record the data source, download date, costs, and parameter settings here.

**Measured results:** Not populated in this source package. Results must be generated on the
candidate's chosen market data; no performance claim is fabricated here.

## Limits and omissions
This first version supports one NSE-listed equity, daily OHLCV bars, one long position, and no
leverage or short selling. It omits multi-asset allocation, intraday fills, taxes, borrow costs,
and broker-specific fee schedules. ATR and factor thresholds are hypotheses, not optimized or
validated alpha sources. Yahoo Finance data may be incomplete or revised.

## AI-use log
AI assistance was used to map the assessment requirements, draft/refine the five-factor architecture,
write and review code, prepare documentation, and debug local execution. During development, AI-assisted
review identified and corrected a mismatch between the Streamlit result unpacking and the stored result
structure, and helped diagnose a damaged Plotly installation in the local virtual environment. The
backtest review also identified that a factor-based SELL signal was being filled at the same close used
to generate it; this was changed to a next-session-open fill and covered by a regression test. A daily
profit-target control and trade-entry factor rationale were added. AI-generated code and suggestions were
not treated as verified until local tests and compilation passed. Synthetic report output is explicitly
labelled as synthetic and is not presented as observed market performance. The candidate should add the
exact AI tools/prompts used and any further manual changes before submission.

## What was deliberately left out
Live trading, broker credentials, automated execution, leveraged instruments, short positions,
and complex alternative data were excluded. The assessment explicitly permits historical or
simulated data only; a smaller, inspectable system is easier to validate and explain.
