"""
oil_model.py
Does sentiment predict whether oil goes up tomorrow?

Inputs:  oil_merged_daily.csv, kalshi_oil.csv
Outputs: model_results.csv, same_days_results.csv, kalshi_timing_results.csv,
         news_correlations.csv, model_results.png
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from kalshiPull import clean_kalshi

TRAIN_SHARE = 0.7
SNAPSHOT_HOURS = 23            # read Kalshi 23 hours before close (3:30pm ET the day before)
TIMING_HOURS = [23, 21, 18, 15, 12, 9, 6, 3]
FEATURES = ["tone", "log_share"]
VOLUME_BREAK = "2026-03-01"    # news coverage jumped and prices turned volatile here


# Benchmarks

def coin_flip_chance(correct, days):
    """Chance that random coin flips get at least `correct` of `days` right.
    Small values mean the result is unlikely to be luck."""
    ways = sum(math.comb(days, k) for k in range(correct, days + 1))
    return ways / 2 ** days


def score(name, prediction, actual):
    if len(actual) == 0:
        print(f"  Note: no days to score for '{name}'.")
        return {"model": name, "correct": 0, "test_days": 0,
                "accuracy": np.nan, "p_vs_coin_flip": np.nan}
    correct = int((prediction == actual).sum())
    return {"model": name, "correct": correct, "test_days": len(actual),
            "accuracy": correct / len(actual),
            "p_vs_coin_flip": coin_flip_chance(correct, len(actual))}


# 1. Build the table

def build_table(merged):
    df = merged.sort_values("date").reset_index(drop=True)
    df["next_date"] = df["date"].shift(-1)
    df["next_price"] = df["futures_price"].shift(-1)
    df["up_tomorrow"] = (df["next_price"] > df["futures_price"]).astype(int)
    df["up_today"] = (df["futures_price"].diff() > 0).astype(int)
    df["log_share"] = np.log(df["share"].where(df["share"] > 0))   # share is skewed; 0 -> blank
    return df.dropna(subset=["next_price"] + FEATURES)            # last day has no tomorrow


# 2. Train/test model and compare

def run_models(df):
    split = int(len(df) * TRAIN_SHARE)
    train, test = df.iloc[:split], df.iloc[split:]
    print(f"Train: {train['date'].min().date()} to {train['date'].max().date()} ({len(train)} days)")
    print(f"Test:  {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} days)")

    guesses = test[["date", "up_tomorrow"]].copy()
    # Baseline 1: always guess whichever direction was more common in training
    guesses["Always most common"] = int(train["up_tomorrow"].mean() >= 0.5)
    # Baseline 2: tomorrow goes the same way as today
    guesses["Same as today"] = test["up_today"].values

    scaler = StandardScaler().fit(train[FEATURES])   # put both features on the same scale
    model = LogisticRegression().fit(scaler.transform(train[FEATURES]), train["up_tomorrow"])
    guesses["Logistic regression (news)"] = model.predict(scaler.transform(test[FEATURES]))

    print(f"\nThe model guessed 'up' on {guesses['Logistic regression (news)'].sum()} of "
          f"{len(test)} test days (oil went up on {test['up_tomorrow'].sum()})")
    print("Coefficients (per 1 standard deviation):",
          {f: round(float(c), 3) for f, c in zip(FEATURES, model.coef_[0])})

    rules = ["Always most common", "Same as today", "Logistic regression (news)"]
    results = pd.DataFrame([score(r, guesses[r].values, guesses["up_tomorrow"].values)
                            for r in rules])
    return results, guesses


# 3. Kalshi

def kalshi_chance_up(kalshi, df, hours):
    """For each day, Kalshi's chance that the NEXT close is higher: the price of
    the market whose strike is within $1 of today's close, read `hours` before close."""
    early = kalshi[kalshi["hours_before_close"] >= hours]
    snap = early.sort_values("time").groupby("ticker").tail(1)   # last price before that time

    chances = []
    for next_date, today_close in zip(df["next_date"], df["futures_price"]):
        ladder = snap[snap["date"] == next_date]
        gaps = (ladder["strike"] - today_close).abs()
        if len(ladder) > 0 and gaps.min() <= 1:
            chances.append(ladder["yes_price"].iloc[gaps.argmin()])
        else:
            chances.append(np.nan)

    out = df[["date", "up_tomorrow"]].copy()
    out["kalshi_chance_up"] = chances
    return out.dropna()


#4. Same days for everything

def compare_same_days(guesses, kalshi_days):
    both = guesses.merge(kalshi_days[["date", "kalshi_chance_up"]], on="date")
    both["Kalshi (chance up > 50%)"] = (both["kalshi_chance_up"] > 0.5).astype(int)
    rules = ["Always most common", "Same as today",
             "Logistic regression (news)", "Kalshi (chance up > 50%)"]
    return pd.DataFrame([score(r, both[r].values, both["up_tomorrow"].values) for r in rules])


# 5. Timing check

def timing_check(kalshi, df):
    """If accuracy keeps rising as the read time gets closer to the close,
    Kalshi is tracking a futures price that has already started moving."""
    by_hour = {h: kalshi_chance_up(kalshi, df, h) for h in TIMING_HOURS}
    common = set.intersection(*(set(d["date"]) for d in by_hour.values()))   # days with every time

    rows = []
    for h, d in by_hour.items():
        d = d[d["date"].isin(common)]
        rows.append(score(f"Kalshi read {h}h before close",
                          (d["kalshi_chance_up"] > 0.5).astype(int).values,
                          d["up_tomorrow"].values))
    return pd.DataFrame(rows)


# 6. News vs. price moves

def news_vs_moves(merged):
    """Spearman correlations between each day's news and the price move the same
    day (reacts) or the next day (predicts). Volume is compared with the size
    of the move, tone with its direction."""
    m = merged.dropna(subset=["tone", "share"]).copy()
    m["move_today"] = m["futures_return"].abs()
    m["move_tomorrow"] = m["next_day_return"].abs()
    periods = {"All days": m,
               "Before " + VOLUME_BREAK: m[m["date"] < VOLUME_BREAK],
               VOLUME_BREAK + " on": m[m["date"] >= VOLUME_BREAK]}
    pairs = {"News volume vs. size of today's move": ("share", "move_today"),
             "News volume vs. size of tomorrow's move": ("share", "move_tomorrow"),
             "Tone vs. today's return": ("tone", "futures_return"),
             "Tone vs. tomorrow's return": ("tone", "next_day_return")}
    table = pd.DataFrame({name: {label: part[a].corr(part[b], method="spearman")
                                 for label, (a, b) in pairs.items()}
                          for name, part in periods.items()})
    table.loc["Days"] = [len(part) for part in periods.values()]
    return table


if __name__ == "__main__":
    df = build_table(pd.read_csv("oil_merged_daily.csv", parse_dates=["date"]))
    kalshi = clean_kalshi(pd.read_csv("kalshi_oil.csv"))

    results, guesses = run_models(df)
    kalshi_days = kalshi_chance_up(kalshi, df, SNAPSHOT_HOURS)
    kalshi_result = score("Kalshi (chance up > 50%)",
                          (kalshi_days["kalshi_chance_up"] > 0.5).astype(int).values,
                          kalshi_days["up_tomorrow"].values)
    results = pd.concat([results, pd.DataFrame([kalshi_result])], ignore_index=True)
    same_days = compare_same_days(guesses, kalshi_days)
    timing = timing_check(kalshi, df)
    correlations = news_vs_moves(pd.read_csv("oil_merged_daily.csv", parse_dates=["date"]))

    print("\nAll rules (Kalshi scored on every day it has data):\n", results.round(3).to_string(index=False))
    print("\nSame test days for everything (the fair comparison):\n", same_days.round(3).to_string(index=False))
    print("\nKalshi read at different times (23h = ~1 hour after the previous settlement,"
          " 6h = ~8:30am ET the same day):\n", timing.round(3).to_string(index=False))
    print("\nNews vs. price moves (Spearman correlation):\n", correlations.round(3).to_string())

    results.to_csv("model_results.csv", index=False)
    same_days.to_csv("same_days_results.csv", index=False)
    timing.to_csv("kalshi_timing_results.csv", index=False)
    correlations.to_csv("news_correlations.csv")

    news_rows = results.iloc[:3]
    plt.figure(figsize=(8, 4))
    plt.bar(news_rows["model"], news_rows["accuracy"])
    plt.axhline(0.5, linestyle="--", color="gray", label="Coin flip")
    plt.ylabel("Share of test days called correctly")
    plt.title("Predicting next-day WTI direction")
    plt.xticks(rotation=10)
    plt.legend()
    plt.tight_layout()
    plt.savefig("model_results.png")
    plt.close()