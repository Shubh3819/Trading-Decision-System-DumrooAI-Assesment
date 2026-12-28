# 3-minute demo script

1. Start with `streamlit run app.py`. Explain that the app is simulation-only.
2. Select Synthetic demo data and run the default configuration. Explain that this is a reproducible
   offline pipeline check, not evidence of trading profitability.
3. Open Five-factor signals. Explain each vote and the composite score; show a BUY, SELL, or STAY OUT
   row if one appears in the generated sample.
4. Open Equity & drawdown. Explain strategy equity versus buy-and-hold, costs, and drawdown.
5. Open Trade ledger. Explain next-open execution, ATR stop/target, quantity constraints, and fees.
6. In the methodology tab, explain the chronological holdout helper and limitations.
7. Close by showing `pytest -q` and the design/AI-use note. State that real market holdout results
   must be generated and reported separately before final submission.
