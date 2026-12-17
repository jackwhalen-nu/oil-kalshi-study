"""
prices.py
Daily WTI crude oil prices: futures from Yahoo Finance (CL=F, what the
prediction markets settle on) and spot from FRED (DCOILWTICO, a cross-check).

    oil_prices_daily.csv   one row per trading day, with returns and flags
                           (read by merge_sources.py)
    prices_*.png           3 EDA charts

Needs an internet connection; no API key.
"""

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

START = "2025-08-01"
END = "2026-08-31"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO"

DIVERGE_LIMIT = 0.03   # futures/spot return gap that gets flagged
Z_LIMIT = 3            # |standardized return| above this is an extreme day
VOL_WINDOW = 20        # about one month of trading days


# Load

def load_futures():
    # yfinance leaves out the end date, so ask for one day past END
    end = pd.Timestamp(END) + pd.Timedelta(days=1)
    close = yf.download("CL=F", start=START, end=end, progress=False)["Close"]
    if isinstance(close, pd.DataFrame):   # newer yfinance: one column per ticker
        close = close.iloc[:, 0]
    return pd.DataFrame({"date": pd.to_datetime(close.index).normalize(),
                         "futures_price": close.values})


def load_spot():
    spot = pd.read_csv(FRED_CSV_URL)
    spot.columns = ["date", "spot_price"]   # FRED has renamed its date column before
    spot["date"] = pd.to_datetime(spot["date"])
    spot["spot_price"] = pd.to_numeric(spot["spot_price"], errors="coerce")   # holidays are "."
    return spot[(spot["date"] >= START) & (spot["date"] <= END)]


# Features 

def add_features(p):
    """Returns, flags, standardized returns, and the next-day target."""
    p = p.sort_values("date").reset_index(drop=True)
    p["futures_return"] = p["futures_price"].pct_change()   # blank on the first day
    p["spot_return"] = p["spot_price"].pct_change()

    # Futures and spot usually move together; a big gap means a contract roll or stress
    p["diverge_flag"] = (p["futures_return"] - p["spot_return"]).abs() > DIVERGE_LIMIT

    # How unusual each day's move is, in standard deviations
    returns = p["futures_return"]
    p["return_z"] = (returns - returns.mean()) / returns.std()
    p["extreme_day"] = p["return_z"].abs() > Z_LIMIT
    p["day_of_week"] = p["date"].dt.day_name()

    # Target: tomorrow's move, pulled into today's row (blank on the last day)
    p["next_day_return"] = p["futures_return"].shift(-1)
    p["next_day_up"] = (p["next_day_return"] > 0).astype("Int64")
    p.loc[p["next_day_return"].isna(), "next_day_up"] = pd.NA
    return p


# Summary and plots

def summarize(p):
    returns = p["futures_return"].dropna()
    print(f"Data: {p['date'].min().date()} to {p['date'].max().date()} ({len(p)} trading days)")
    print(f"Up days: {(returns > 0).mean():.1%}  <- baseline the model has to beat")
    print(f"Mean daily return: {returns.mean():.3%}, std: {returns.std():.3%}")
    print(f"Price range: ${p['futures_price'].min():.2f} to ${p['futures_price'].max():.2f}")
    print(f"Extreme days (|z| > {Z_LIMIT}): {p['extreme_day'].sum()}")
    print(f"Futures/spot divergence days: {p['diverge_flag'].sum()}")
    print(f"Futures vs spot return correlation: "
          f"{p['futures_return'].corr(p['spot_return']):.3f}")


def save_plot(title, xlabel, ylabel, filename):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def make_plots(p):
    plt.figure(figsize=(11, 5))
    plt.plot(p["date"], p["futures_price"], label="Futures (Yahoo, CL=F)", linewidth=1.5)
    plt.plot(p["date"], p["spot_price"], label="Spot (FRED)", linewidth=1, linestyle="--")
    save_plot("WTI Crude Oil: Futures vs. Spot Price", "Date",
              "Price (USD per barrel)", "prices_futures_vs_spot.png")

    returns = p["futures_return"].dropna() * 100
    plt.figure(figsize=(10, 5))
    plt.hist(returns, bins=40, edgecolor="white")
    plt.axvline(returns.mean(), color="red", linestyle="--", label=f"Mean: {returns.mean():.2f}%")
    save_plot("Daily WTI Futures Returns", "Daily return (%)",
              "Number of trading days", "prices_return_histogram.png")

    vol = p["futures_return"].rolling(VOL_WINDOW).std() * 100
    plt.figure(figsize=(11, 5))
    plt.plot(p["date"], vol, color="green", label=f"{VOL_WINDOW}-day rolling std. dev.")
    save_plot("WTI Futures Volatility Over Time", "Date",
              "Daily return std. dev. (%)", "prices_rolling_volatility.png")


if __name__ == "__main__":
    # Keep only days with both prices. Filling a holiday with yesterday's
    # price would create a fake 0% return.
    prices = load_futures().merge(load_spot(), on="date").dropna()
    prices = add_features(prices)

    summarize(prices)
    make_plots(prices)
    prices.to_csv("oil_prices_daily.csv", index=False)
    print("Saved oil_prices_daily.csv")