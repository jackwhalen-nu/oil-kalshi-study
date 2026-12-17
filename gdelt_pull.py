"""
gdelt_pull.py
Daily tone and volume of crude oil news from the GDELT DOC 2.0 API.

    gdelt_raw.csv    untouched API output
    gdelt_daily.csv  one row per calendar day: tone, article counts, share of all news
    gdelt_eda.png    oil news share and tone over time

All dates are UTC days. No API key needed.
"""

import time

import matplotlib.pyplot as plt
import pandas as pd
import requests

API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
START = "2025-08-01"
END = "2026-08-31"
RAW_FILE = "gdelt_raw.csv"
SPLIT = "2026-03-01"   # war begins Feb 28, 2026; same split as oil_model.py

QUERY = ('("crude oil" OR "oil price" OR "oil prices" OR OPEC '
         'OR "Brent crude" OR "West Texas Intermediate") sourcelang:english')

# timelinetone: average tone of matching articles each day
# timelinevolraw: matching articles each day, plus all articles GDELT saw ("norm")
MODES = ["timelinetone", "timelinevolraw"]


# 1) Download

def fetch(mode):
    """One API call for the whole date range. If GDELT says
    'Too Many Requests' (429), wait 60 s and try again (up to 4 times)."""
    params = {"query": QUERY, "mode": mode, "format": "json",
              "startdatetime": START.replace("-", "") + "000000",
              "enddatetime": END.replace("-", "") + "235959"}

    response = requests.get(API_URL, params=params, timeout=60)
    for wait in [60, 60, 60, 60]:
        if response.status_code != 429:
            break
        print(f"Too many requests. Waiting {wait} s...")
        time.sleep(wait)
        response = requests.get(API_URL, params=params, timeout=60)

    response.raise_for_status()
    points = pd.DataFrame(response.json()["timeline"][0]["data"])
    points["mode"] = mode
    print(f"{mode}: {len(points)} days")
    time.sleep(10)   # GDELT allows one request every 5 seconds
    return points


# 2) Clean

def clean(raw):
    """One row per day, with tone and volume side by side."""
    raw["date"] = pd.to_datetime(raw["date"], format="%Y%m%dT%H%M%SZ")
    if (raw["date"] != raw["date"].dt.normalize()).any():
        raise ValueError("GDELT sent hourly data instead of daily.")

    tone = raw[raw["mode"] == "timelinetone"]
    tone = tone[["date", "value"]].rename(columns={"value": "tone"})

    volume = raw[raw["mode"] == "timelinevolraw"]
    volume = volume[["date", "value", "norm"]].rename(columns={"value": "n_articles",
                                                               "norm": "n_total"})

    # Start from every day in the range, so missing days show up as blanks
    daily = pd.DataFrame({"date": pd.date_range(START, END)})
    daily = daily.merge(tone, on="date", how="left")
    daily = daily.merge(volume, on="date", how="left")

    daily.loc[daily["n_total"] == 0, "n_total"] = None   # GDELT itself was down
    daily.loc[daily["n_articles"] == 0, "tone"] = None   # no oil news: tone is undefined, not 0
    daily["missing"] = daily["n_articles"].isna() | daily["n_total"].isna()

    # Share of all news about oil. Better than raw counts, because
    # GDELT's total coverage changes over time.
    daily["share"] = daily["n_articles"] / daily["n_total"]
    return daily


#3 EDA

def eda(daily):
    """Before vs. after the war, weekdays vs. weekends, and one chart."""
    df = daily.copy()
    df["period"] = (df["date"] >= SPLIT).map({False: "Before Mar 2026", True: "Mar 2026 on"})
    df["day_type"] = (df["date"].dt.dayofweek >= 5).map({False: "Weekday", True: "Weekend"})
    df["share_pct"] = df["share"] * 100

    columns = {"share_pct": "Oil share of news (%)", "tone": "Average tone",
               "n_articles": "Oil articles per day"}
    print("\nBefore vs. after the war:")
    print(df.groupby("period")[list(columns)].mean().rename(columns=columns).round(2).to_string())
    print("\nWeekdays vs. weekends:")
    print(df.groupby("day_type")[list(columns)].mean().rename(columns=columns).round(2).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(df["date"], df["share_pct"], color="tab:gray")
    axes[0].set_ylabel("Oil share of news (%)")
    axes[1].plot(df["date"], df["tone"], color="tab:purple")
    axes[1].set_ylabel("Average tone\n(more negative = gloomier)")
    for ax in axes:
        ax.axvline(pd.Timestamp(SPLIT), color="black", linestyle="--", label="War begins (late Feb 2026)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title("Oil news coverage and tone, Aug 2025 to Aug 2026 (GDELT)")
    plt.tight_layout()
    plt.savefig("gdelt_eda.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    pd.concat([fetch(mode) for mode in MODES]).to_csv(RAW_FILE, index=False)
    raw = pd.read_csv(RAW_FILE)

    daily = clean(raw)
    daily.to_csv("gdelt_daily.csv", index=False)

    print("Missing days:", daily["missing"].sum())
    print(daily[["tone", "n_articles", "share"]].describe())
    eda(daily)