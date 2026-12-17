# Do News and Betting Markets Predict Oil Prices?

Tests whether crude oil news sentiment (GDELT) and Kalshi prediction-market odds can predict the next day's direction of WTI crude oil futures, or whether they only react to moves that have already happened.

Team project by Fernando Chiang Goldenhorn, Ethan Menezes, and Jack Whalen (Northeastern University, December 2026). The full write-up is in [`final_report.pdf`](final_report.pdf).

## Key findings

- **No out-of-sample edge.** On 80 held-out test days (May to August 2026), the news model hit 49% and Kalshi hit 52% (p = 0.37), compared with 51% for a "same direction as today" baseline. Neither signal was statistically distinguishable from chance.
- **Kalshi's accuracy depends on when you read it.** Read one hour after the prior day's 2:30 PM ET settlement, Kalshi was right 53% of the time. Read at 11:30 AM on settlement day, it was right 90% of the time, because the day's futures move was already underway.
- **News follows the market.** Oil news volume tracks the size of price moves, but news tone does not predict next-day direction.

![Model results](model_results.png)

## Data

| Source | What | Access |
|---|---|---|
| Yahoo Finance (`CL=F`) | WTI futures daily closes | `yfinance` |
| FRED (`DCOILWTICO`) | WTI spot prices, used as a cross-check | Public CSV |
| GDELT DOC 2.0 | Daily oil news tone and article counts | Public API |
| Kalshi (`KXWTI`) | Hourly prices for daily WTI markets | Public Trading API |

Sample period: August 1, 2025 to August 31, 2026 (270 trading days; Kalshi covers 118 of them). No API keys are needed.

## Method

- Every signal is aligned to the 2:30 PM ET futures settlement, so news and odds are only matched to price moves that happen after them (no look-ahead bias).
- Logistic regression on standardized news tone and log news share, with a time-based 70/30 train/test split.
- Kalshi is scored directly: a contract priced above 50% on the strike nearest the prior close counts as an "up" call.
- Every signal is compared with two naive baselines and a binomial test.

## How to run

```bash
pip install -r requirements.txt
python prices.py         # -> oil_prices_daily.csv
python gdelt_pull.py     # -> gdelt_raw.csv, gdelt_daily.csv
python kalshiPull.py     # -> kalshi_oil.csv, kalshi_daily.csv
python merge_sources.py  # -> oil_merged_daily.csv
python oil_model.py      # -> results CSVs and model_results.png
```

The CSVs in this repo are the exact data used in the report, so `merge_sources.py` and `oil_model.py` can be run without pulling the data again.

## Limitations

Small sample (118 Kalshi days, 80 test days), a single unusual year that includes the 2026 oil price spike, and GDELT tone measures how negative coverage sounds rather than whether news is bullish or bearish for oil. See the report for details.
