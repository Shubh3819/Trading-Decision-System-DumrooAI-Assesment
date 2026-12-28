from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantfive.data import load_market_data
from quantfive.engine import build_signals, run_backtest, summarize_results
from quantfive.evaluation import evaluate_train_test, factor_ablation

st.set_page_config(
    page_title="QuantFive | Trading Research",
    page_icon="📈",
    layout="wide",
)

st.title("QuantFive — Five-Factor Trading Research")
st.caption(
    "A transparent, long-only research system for daily NSE equity data. "
    "Simulation only; not investment advice."
)

with st.sidebar:
    st.header("Research configuration")
    ticker = st.text_input("Yahoo Finance symbol", "RELIANCE.NS")
    source = st.radio(
        "Data source",
        ["Synthetic demo data", "Yahoo Finance"],
        help="Synthetic data is reproducible and works offline. Yahoo Finance requires internet.",
    )
    years = st.slider("History (years)", 2, 10, 5)
    initial_cash = st.number_input(
        "Starting capital (₹)", min_value=10000, value=500000, step=25000
    )
    risk_pct = st.slider("Risk per trade (%)", 0.25, 2.0, 1.0, 0.25)
    daily_target_pct = st.slider("Daily profit target (%)", 0.25, 3.0, 1.0, 0.25)
    commission_bps = st.slider("Transaction cost (bps per side)", 0, 50, 10, 1)
    slippage_bps = st.slider("Slippage (bps per side)", 0, 30, 5, 1)
    threshold = st.slider("Signal threshold", 1, 5, 3)
    run = st.button("Run research", type="primary", use_container_width=True)

st.markdown(
    """
    The system scores five independently interpretable signals: **trend, momentum,
    MACD direction, volatility regime, and relative volume**. A position is opened
    only when the score clears the threshold. Every entry has a volatility-scaled
    stop and reward target; position size is derived from a fixed fraction of
    current equity at risk.
    """
)

# Store a dictionary rather than a positional tuple. This prevents unpacking
# errors when the research result's structure changes between app versions.
if run or "research_result" not in st.session_state or not isinstance(
    st.session_state.get("research_result"), dict
):
    try:
        with st.spinner("Preparing daily prices and evaluating the strategy..."):
            raw = load_market_data(ticker, years, source)
            signals = build_signals(raw, threshold=threshold)

            params = {
                "initial_cash": float(initial_cash),
                "risk_fraction": float(risk_pct) / 100,
                "daily_profit_target": float(daily_target_pct) / 100,
                "commission_bps": float(commission_bps),
                "slippage_bps": float(slippage_bps),
            }

            # Full-period run is used for the dashboard's equity curve and ledger.
            result = run_backtest(signals, **params)

            # Chronological evaluation reserves the final 20% as unseen holdout.
            split = evaluate_train_test(signals, **params)

            # Factor ablation is calculated on the holdout using the same costs
            # and risk settings as the primary backtest.
            ablation = factor_ablation(
                signals, threshold=threshold, **params
            )

            st.session_state.research_result = {
                "raw": raw,
                "signals": signals,
                "result": result,
                "split": split,
                "ablation": ablation,
                "ticker_used": ticker,
                "source_used": source,
                "params": params,
                "threshold": threshold,
            }
    except Exception as exc:
        st.error(f"Could not run research: {exc}")
        st.stop()

research = st.session_state.research_result
raw = research["raw"]
signals = research["signals"]
result = research["result"]
split = research["split"]
ablation = research["ablation"]
ticker_used = research["ticker_used"]
source_used = research["source_used"]

metrics = summarize_results(result)

st.subheader(f"Results · {ticker_used} · {source_used}")

st.markdown("#### Chronological validation (final 20% held out)")
validation = pd.DataFrame(
    [
        {"Period": "Development / first 80%", **split["train"]},
        {"Period": "Unseen holdout / final 20%", **split["test"]},
    ]
)
st.dataframe(validation, use_container_width=True, hide_index=True)

st.markdown("#### Factor ablation on the holdout")
st.caption(
    "Each row neutralizes one vote and reruns the final 20%. "
    "This is a sensitivity check, not proof of causality."
)
st.dataframe(ablation, use_container_width=True, hide_index=True)

if source_used == "Synthetic demo data":
    st.info(
        "Synthetic data is for demonstrating the pipeline only. "
        "These performance numbers are not historical market evidence."
    )
else:
    st.caption(
        "Yahoo Finance data is third-party data and may contain revisions, "
        "missing observations, or corporate-action adjustments."
    )

cols = st.columns(5)
for col, (label, value) in zip(
    cols,
    [
        ("Strategy return", f"{metrics['total_return_pct']:.2f}%"),
        ("CAGR", f"{metrics['cagr_pct']:.2f}%"),
        ("Win rate", f"{metrics['win_rate_pct']:.1f}%"),
        ("Max drawdown", f"{metrics['max_drawdown_pct']:.2f}%"),
        ("Closed trades", str(metrics["trades"])),
    ],
):
    col.metric(label, value)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Equity & drawdown", "Five-factor signals", "Trade ledger", "Methodology"]
)

with tab1:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result["date"],
            y=result["equity"],
            name="Strategy equity",
            line=dict(width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result["date"],
            y=result["buy_hold_equity"],
            name="Buy & hold",
            line=dict(dash="dot"),
        )
    )
    fig.update_layout(
        height=420,
        yaxis_title="Portfolio value (₹)",
        xaxis_title="Date",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    dd = go.Figure(
        go.Scatter(
            x=result["date"],
            y=result["drawdown_pct"],
            fill="tozeroy",
            name="Drawdown",
        )
    )
    dd.update_layout(height=250, yaxis_title="Drawdown (%)")
    st.plotly_chart(dd, use_container_width=True)

with tab2:
    factor_cols = [
        "trend_score",
        "momentum_score",
        "macd_score",
        "volatility_score",
        "volume_score",
        "composite_score",
        "action",
    ]
    st.dataframe(
        signals[["Date", "Close"] + factor_cols].tail(100),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Positive factor score supports a long position; negative score argues against entry."
    )

    latest = signals.iloc[-1]
    factor_labels = {
        "trend_score": "Trend", "momentum_score": "Momentum",
        "macd_score": "MACD", "volatility_score": "Volatility",
        "volume_score": "Relative volume",
    }
    supportive = [label for col, label in factor_labels.items() if latest[col] > 0]
    opposing = [label for col, label in factor_labels.items() if latest[col] < 0]
    st.markdown("#### Latest decision explanation")
    st.write(
        f"**{latest['action']}** — composite score **{int(latest['composite_score'])}**. "
        f"Supportive factors: {', '.join(supportive) if supportive else 'none'}. "
        f"Opposing factors: {', '.join(opposing) if opposing else 'none'}."
    )

with tab3:
    trades = result.attrs.get("trades", pd.DataFrame())
    if trades.empty:
        st.warning("No trades met the configured entry conditions in this sample.")
    else:
        st.dataframe(trades, use_container_width=True, hide_index=True)
        st.download_button(
            "Download trade ledger (CSV)",
            trades.to_csv(index=False).encode(),
            "quantfive_trades.csv",
            "text/csv",
        )

with tab4:
    st.markdown(
        """
        **Five factors**

        1. **Trend:** close relative to 50-day EMA and EMA slope; avoids trading against the broad direction.
        2. **Momentum:** 14-day RSI; distinguishes positive, neutral, and weak price momentum.
        3. **MACD:** MACD line relative to signal line; measures directional acceleration.
        4. **Volatility regime:** ATR as a fraction of price; avoids unusually turbulent conditions.
        5. **Relative volume:** current volume relative to its 20-day average; checks whether participation confirms the move.

        **Decision:** factor votes are combined into a score from -5 to +5. BUY requires the configured
        positive threshold. SELL is an exit instruction for an open long position when the score is
        sufficiently negative or the risk controls are triggered. Otherwise the system stays out.

        **Risk controls:** 1% default equity risk per trade, ATR-based stop and target, 20% portfolio
        exposure cap, 5% peak-to-trough circuit breaker, 1% daily profit target, and a 2% daily loss limit.
        These are configurable research defaults, not claims of optimality.

        **Validation:** the engine reserves the last 20% of dates as a chronological holdout and reports
        in-sample and out-of-sample metrics separately. No random shuffle is used.
        """
    )

st.caption("For education and assessment demonstration only. No live orders are placed.")
