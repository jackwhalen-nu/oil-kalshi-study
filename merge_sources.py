"""
merge_sources.py
Joins the three daily tables into one row per trading day -> oil_merged_daily.csv

    oil_prices_daily.csv   futures prices and returns (from prices.py)
    gdelt_daily.csv        news tone and volume (from gdelt_pull.py)
    kalshi_daily.csv       Kalshi implied oil price (from kalshiPull.py)

Timing rule: news from each calendar day goes to the last trading day on or
before it, so weekend and holiday news goes into the previous trading day's row.
Each row's news therefore comes before the NEXT day's close, which is what
the model predicts, so nothing leaks from the future.
"""

import pandas as pd

PRICE_COLUMNS = ["date", "futures_price", "futures_return",
                 "next_day_return", "next_day_up", "extreme_day"]


def news_by_trading_day(news, trading_days):
    """Combine calendar-day news into trading-day rows."""
    news = news.sort_values("date")
    news = news[news["date"] <= trading_days.max()]   # nothing after the last price day

    # Trading days keep their own date; other days get the last trading day before them
    days = pd.DataFrame({"date": trading_days, "trading_day": trading_days})
    news = news.merge(days, on="date", how="left")
    news["trading_day"] = news["trading_day"].ffill()
    news = news.dropna(subset=["trading_day"])   # days before the first trading day

    # Add up each trading day's news. Tone is weighted by article count,
    # so a busy weekday counts more than a quiet Sunday.
    news["tone_x_articles"] = news["tone"] * news["n_articles"]
    daily = news.groupby("trading_day").agg(news_days=("date", "count"),
                                            n_articles=("n_articles", "sum"),
                                            n_total=("n_total", "sum"),
                                            tone_x_articles=("tone_x_articles", "sum"),
                                            missing_days=("missing", "sum"))
    daily["tone"] = daily["tone_x_articles"] / daily["n_articles"]
    daily["share"] = daily["n_articles"] / daily["n_total"]

    daily = daily.drop(columns="tone_x_articles").reset_index()
    return daily.rename(columns={"trading_day": "date"})


if __name__ == "__main__":
    prices = pd.read_csv("oil_prices_daily.csv", parse_dates=["date"])[PRICE_COLUMNS]
    news = news_by_trading_day(pd.read_csv("gdelt_daily.csv", parse_dates=["date"]),
                               prices["date"])
    kalshi = pd.read_csv("kalshi_daily.csv", parse_dates=["date"])
    kalshi = kalshi.rename(columns={"implied_price": "kalshi_price",
                                    "num_markets": "kalshi_markets"})

    # Prices decide which rows exist; news and Kalshi are matched onto them
    merged = prices.merge(news, on="date", how="left").merge(kalshi, on="date", how="left")
    merged.to_csv("oil_merged_daily.csv", index=False)

    print(f"{len(merged)} trading days, {merged['date'].min().date()} to {merged['date'].max().date()}")
    print("Days with news data:", merged["tone"].notna().sum())
    print("Days with Kalshi data:", merged["kalshi_price"].notna().sum())
