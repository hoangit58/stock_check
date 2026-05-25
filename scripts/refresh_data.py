#!/usr/bin/env python3

"""
scripts/refresh_data.py
Compatible with vnstock >= 4.x
"""

import os
import sys
from datetime import datetime, timedelta
import pandas as pd

# =========================================================
# VNSTOCK IMPORT
# =========================================================

try:
    from vnstock import Vnstock

except ImportError:
    print("❌ vnstock is not installed")
    print("Run: pip install -U vnstock")
    sys.exit(1)

# =========================================================
# CONFIG
# =========================================================

VIETNAM_STOCKS = {
    "VN30": [
        "VCB",
        "HPG",
        "MSN",
        "FPT",
        "CTG",
        "BID",
        "TPB",
        "ACB",
        "TCB",
        "VPB",
        "MWG",
        "SSB",
        "GAS",
        "PLX",
        "SHB",
        "EIB",
        "VIB",
        "EVF",
        "GMD",
        "HAG",
        "KDH",
        "PNJ",
        "POW",
        "SAB",
        "BWE",
        "CEO",
        "DHG",
        "KBC",
    ]
}

OUTPUT_DIR = "data"
HISTORY_YEARS = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# FETCH DATA
# =========================================================

def fetch_vnstock(ticker: str, years: int = 5):

    try:

        start_date = (
            datetime.now() - timedelta(days=365 * years)
        ).strftime("%Y-%m-%d")

        end_date = datetime.now().strftime("%Y-%m-%d")

        # =================================================
        # VNSTOCK 4.x API
        # =================================================

        stock = Vnstock().stock(
            symbol=ticker,
            source="VCI"
        )

        df = stock.quote.history(
            start=start_date,
            end=end_date,
            interval="1D"
        )

        if df is None or df.empty:
            print("⚠️ Empty dataframe")
            return None

        # =============================================
        # STANDARDIZE COLUMNS
        # =============================================

        rename_map = {
            "time": "date",
            "open": "o",
            "high": "h",
            "low": "l",
            "close": "c",
            "volume": "v",
        }

        df = df.rename(columns=rename_map)

        required_cols = [
            "date",
            "o",
            "h",
            "l",
            "c",
            "v",
        ]

        existing_cols = [
            c for c in required_cols
            if c in df.columns
        ]

        df = df[existing_cols].copy()

        df["date"] = pd.to_datetime(df["date"])

        df = (
            df
            .sort_values("date")
            .drop_duplicates(subset=["date"])
            .reset_index(drop=True)
        )

        return df

    except Exception as e:

        print(f"❌ vnstock fetch failed for {ticker}: {e}")

        return None


# =========================================================
# SAVE PARQUET
# =========================================================

def save_parquet(ticker, df):

    if df is None or df.empty:
        print(f"⚠️ {ticker}: no data")
        return

    filename = os.path.join(
        OUTPUT_DIR,
        f"{ticker}_daily.parquet"
    )

    try:

        df.to_parquet(
            filename,
            engine="pyarrow",
            compression="snappy",
        )

        print(f"✅ Saved: {filename}")

    except Exception as e:

        print(f"❌ Save failed for {ticker}: {e}")


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 60)
    print("VNSTOCK DATA REFRESH")
    print("=" * 60)

    all_tickers = []

    for _, tickers in VIETNAM_STOCKS.items():
        all_tickers.extend(tickers)

    all_tickers = sorted(list(set(all_tickers)))

    success_count = 0
    fail_count = 0

    # =====================================================
    # FETCH STOCKS
    # =====================================================

    for ticker in all_tickers:

        print(f"\nFetching {ticker}...")

        df = fetch_vnstock(
            ticker=ticker,
            years=HISTORY_YEARS
        )

        if df is not None and not df.empty:

            save_parquet(ticker, df)

            success_count += 1

        else:

            print("⚠️ Skipped")

            fail_count += 1

    # =====================================================
    # FETCH VNINDEX
    # =====================================================

    try:

        print("\nFetching VNINDEX...")

        vnindex = Vnstock().stock(
            symbol="VNINDEX",
            source="VCI"
        )

        df_vnindex = vnindex.quote.history(
            start=(
                datetime.now()
                - timedelta(days=365 * HISTORY_YEARS)
            ).strftime("%Y-%m-%d"),

            end=datetime.now().strftime("%Y-%m-%d"),

            interval="1D"
        )

        if df_vnindex is not None and not df_vnindex.empty:

            save_parquet(
                "VNINDEX",
                df_vnindex
            )

            print("✅ VNINDEX done")

        else:

            print("⚠️ VNINDEX empty")

    except Exception as e:

        print(f"❌ VNINDEX failed: {e}")

    # =====================================================
    # SUMMARY
    # =====================================================

    print("\n" + "=" * 60)

    print(f"✅ Success: {success_count}")

    print(f"❌ Failed : {fail_count}")

    print(f"\nData folder:")
    print(os.path.abspath(OUTPUT_DIR))

    print("=" * 60)

    return 0


# =========================================================
# ENTRYPOINT
# =========================================================

if __name__ == "__main__":
    sys.exit(main())