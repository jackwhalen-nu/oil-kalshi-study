"""
kalshiPull.py
Kalshi's daily WTI crude oil markets: "Will WTI close above $X today?"

1. Pull hourly prices for every market   -> kalshi_oil.csv
2. Clean them
3. One implied WTI price per day          -> kalshi_daily.csv
4. EDA: summary numbers and 3 charts      -> eda_*.png
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

KALSHI_URL = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = "KXWTI"          # Kalshi's daily WTI series
START = "2025-08-01"
END = "2026-08-31"
RAW_FILE = "kalshi_oil.csv"


# 1. Pull

def get_json(url, params=None):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(0.2)   # stay under Kalshi's rate limit
    return response.json()


def get_markets():
    """Every settled 'greater than' market in the date range.
    Older markets are under /historical, newer ones under /markets."""
    markets = []
    for historical in [True, False]:
        if historical:
            url = KALSHI_URL + "/historical/markets"
        else:
            url = KALSHI_URL + "/markets"
        params = {"series_ticker": SERIES, "limit": 1000}

        while True:   # results come in pages; "cursor" points to the next one
            data = get_json(url, params)
            for m in data["markets"]:
                if (START <= m["close_time"][:10] <= END
                        and m.get("strike_type") == "greater"
                        and m.get("result") in ("yes", "no")):
                    m["historical"] = historical
                    markets.append(m)
            if not data.get("cursor"):
                break
            params["cursor"] = data["cursor"]
    return markets


def get_candles(m):
    """Hourly prices for one market over the 24 hours before it closed."""
    if m["historical"]:
        url = f"{KALSHI_URL}/historical/markets/{m['ticker']}/candlesticks"
    else:
        url = f"{KALSHI_URL}/series/{SERIES}/markets/{m['ticker']}/candlesticks"
    close = int(pd.Timestamp(m["close_time"]).timestamp())
    params = {"start_ts": close - 86400, "end_ts": close, "period_interval": 60}
    return get_json(url, params).get("candlesticks", [])


def yes_price(candle):
    """Closing 'yes' price in dollars (0 to 1). Some data comes in cents."""
    price = candle.get("price", {})
    value = price.get("close_dollars", price.get("close"))
    if value is None:
        return None
    value = float(value)
    if value > 1:
        value = value / 100
    return value


def pull_kalshi():
    """One row per market per hour."""
    markets = get_markets()
    rows = []
    for i, m in enumerate(markets):
        if i % 100 == 0:
            print(f"Downloading market {i} of {len(markets)}")
        for c in get_candles(m):
            rows.append({"ticker": m["ticker"],
                         "strike_type": m.get("strike_type"),
                         "strike": m.get("floor_strike"),
                         "close_time": m["close_time"],
                         "result": m.get("result"),
                         "time": pd.to_datetime(c["end_period_ts"], unit="s"),
                         "yes_price": yes_price(c)})
    return pd.DataFrame(rows).drop_duplicates(["ticker", "time"])


#2. Clean

def clean_kalshi(raw):
    """Fix types, drop hours with no trades, keep settled 'greater than' markets.
    Also used by oil_model.py."""
    df = raw.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
    df["yes_price"] = pd.to_numeric(df["yes_price"], errors="coerce")
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")

    df = df.dropna(subset=["yes_price", "strike"])
    df = df[df["result"].isin(["yes", "no"]) & (df["strike_type"] == "greater")]

    df["date"] = pd.to_datetime(df["close_time"].dt.date)   # the day the market settles
    df["hours_before_close"] = (df["close_time"] - df["time"]).dt.total_seconds() / 3600
    return df


# 3. Condense to one day

def snapshot(df):
    """One price per market: the earliest one at least 12 hours before close."""
    early = df[df["hours_before_close"] >= 12].sort_values("time")
    return early.drop_duplicates("ticker")


def daily_implied_price(snap):
    """Each day, the strike where the 'yes' price crosses 50%:
    the market's best guess for WTI's close."""
    rows = []
    for date, day in snap.groupby("date"):
        # Need enough markets, with prices on both sides of 50%
        if len(day) < 5 or day["yes_price"].min() > 0.5 or day["yes_price"].max() < 0.5:
            continue
        day = day.sort_values("yes_price")
        price = np.interp(0.5, day["yes_price"], day["strike"])
        rows.append({"date": date, "implied_price": price, "num_markets": len(day)})
    return pd.DataFrame(rows)


# 4. EDA

def save_plot(title, xlabel, ylabel, filename):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def make_plots(snap, daily):
    # Price ladder on the day with the most markets
    busiest = snap["date"].value_counts().idxmax()
    day = snap[snap["date"] == busiest].sort_values("strike")
    plt.plot(day["strike"], day["yes_price"], marker="o")
    save_plot(f"Kalshi WTI price ladder, {busiest.date()}", "Strike price ($)",
              "Yes price (chance WTI closes above strike)", "eda_price_ladder.png")

    # Calibration: do markets priced at X% come true X% of the time?
    snap = snap.copy()
    snap["bucket"] = (snap["yes_price"] * 10).astype(int).clip(upper=9) / 10   # 0.0 to 0.9
    snap["won"] = snap["result"] == "yes"
    calib = snap.groupby("bucket").agg(yes_price=("yes_price", "mean"),
                                       won=("won", "mean"), count=("won", "size"))
    print("\nCalibration:\n", calib.round(3))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    plt.plot(calib["yes_price"], calib["won"], marker="o", label="Kalshi")
    plt.legend()
    save_plot("Kalshi WTI calibration", "Market price (implied probability)",
              "Share that resolved yes", "eda_calibration.png")

    # Implied price over time
    plt.plot(daily["date"], daily["implied_price"], marker="o")
    plt.xticks(rotation=45)
    save_plot("Kalshi implied WTI price by day", "Date", "Implied WTI price ($)",
              "eda_implied_price.png")


if __name__ == "__main__":
    pull_kalshi().to_csv(RAW_FILE, index=False)
    raw = pd.read_csv(RAW_FILE)

    clean = clean_kalshi(raw)
    snap = snapshot(clean)
    daily = daily_implied_price(snap)
    daily.to_csv("kalshi_daily.csv", index=False)

    print("Raw hourly rows:", len(raw))
    print("Rows after cleaning:", len(clean))
    print("Markets:", clean["ticker"].nunique(), "| days:", clean["date"].nunique())
    print("Days with an implied price:", len(daily))
    make_plots(snap, daily)
