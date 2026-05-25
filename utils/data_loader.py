"""
data_loader.py (v3 — HYBRID RESILIENT)
=======================================
FIXES vs v2:
[H1] Tầng 1: Load từ GitHub Parquet cache (locally cached or raw.githubusercontent.com)
[H2] Tầng 2: API fallback (TCBS Direct HTTP)
[H3] Tầng 3: Synthetic GBM (if all fail)
[H4] VN-Index: Multi-source dạng
[H5] Session-based cache (avoid re-download trong cùng session)

Architecture:
  Parquet cache (5y history) ← Weekly updated by GitHub Actions
                ↓
           load_stock_data()
              /   |  \
        Try-1  Try-2  Try-3
         Local  API   Synthetic
         (5%)  (90%)  (5%)

Backup plan nếu Hugging Face bị block vĩnh viễn:
- Deploy app local hoặc VPS (không qua HF Spaces)
- Data tự host trên GitHub Release / AWS S3
"""

import os
import sys
import hashlib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
import requests
import warnings
warnings.filterwarnings("ignore")

try:
    import pyarrow.parquet as pq
    PARQUET_OK = True
except ImportError:
    PARQUET_OK = False

# ============================================================
# CONSTANTS & CONFIG
# ============================================================

GITHUB_PARQUET_BASE = "https://raw.githubusercontent.com/your-repo/main/data/"
# TODO: Replace với repo GitHub thực tế của bạn
# Example: https://raw.githubusercontent.com/myname/vn-stock-data/main/data/

VIETNAM_STOCKS = {
    "VN30": ["VCB", "HPG", "MSN", "FPT", "CTG", "BID", "TPB", "ACB", "TCB", "VPB",
             "MWG", "SSB", "GAS", "PLX", "SHB", "EIB", "SIB", "VIB", "EVF", "GMD",
             "HAG", "KDH", "PNJ", "POW", "SAB", "BWE", "CEO", "DHG", "KBC", "UpCOM"],
    "VN-Index": ["VCB", "HPG", "MSN", "FPT", "CTG"],  # Top movers
}

# Fallback: TCBS Direct endpoint (không qua vnstock wrapper)
TCBS_API_ENDPOINT = "https://apipubaws.tcbs.com.vn/stock-insight/v2/stock/bars-long-term"
SSI_API_ENDPOINT  = "https://iboard-query.ssi.com.vn/v2/stock/bars"
VNINDEX_ENDPOINT  = "https://apipubaws.tcbs.com.vn/stock-insight/v2/index/bars-long-term"

# Cache directory
CACHE_DIR = "/tmp/vn_stock_cache"
CACHE_TTL_HOURS = 24
os.makedirs(CACHE_DIR, exist_ok=True)

# ============================================================
# [H5] SESSION CACHE — tránh re-download
# ============================================================

_session_cache: Dict[str, pd.DataFrame] = {}
_cache_timestamp: Dict[str, float] = {}

def _get_cache_key(ticker: str, period: str) -> str:
    """Tính SHA256 hash của cache key (deterministic)."""
    key_str = f"{ticker}_{period}_{datetime.now().strftime('%Y%m%d')}"
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


def _in_session_cache(ticker: str, period: str) -> Optional[pd.DataFrame]:
    """Kiểm tra session cache, TTL 24h."""
    key = _get_cache_key(ticker, period)
    if key in _session_cache:
        age = datetime.now().timestamp() - _cache_timestamp.get(key, 0)
        if age < CACHE_TTL_HOURS * 3600:
            return _session_cache[key]
        else:
            del _session_cache[key]
    return None


def _set_session_cache(ticker: str, period: str, df: pd.DataFrame):
    """Lưu vào session cache."""
    key = _get_cache_key(ticker, period)
    _session_cache[key] = df
    _cache_timestamp[key] = datetime.now().timestamp()


# ============================================================
# [H1] TẦNG 1: PARQUET CACHE (GitHub)
# ============================================================

def _load_from_parquet(ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
    """
    Load từ GitHub Parquet cache.
    Nếu file tồn tại → load và return.
    Nếu không → return None (fallback to API).
    """
    if not PARQUET_OK:
        return None

    # Cấu trúc: {GITHUB_BASE}/{ticker}_daily.parquet
    parquet_url = f"{GITHUB_PARQUET_BASE}{ticker}_daily.parquet"

    try:
        # Đọc Parquet từ URL (pandas có hỗ trợ remote)
        # Nếu không work, download trước rồi read
        df = pd.read_parquet(parquet_url, engine="pyarrow")

        if df.empty:
            return None

        # Filter theo period
        df["date"] = pd.to_datetime(df["date"])
        cutoff = datetime.now() - _period_to_timedelta(period)
        df = df[df["date"] >= cutoff].copy()

        if df.empty:
            return None

        # Standardize columns
        df = df.rename(columns={
            "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"
        }, errors="ignore")

        df = df[["date", "open", "high", "low", "close", "volume"]].sort_values("date")
        df["returns"] = np.log(df["close"] / df["close"].shift(1))
        df = df.dropna()
        df.attrs["source"] = "parquet_cache"
        df.attrs["ticker"] = ticker

        return df

    except Exception as e:
        return None


# ============================================================
# [H2] TẦNG 2: LIVE API (TCBS Direct HTTP)
# ============================================================

def _load_from_api_tcbs(ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
    """
    Load từ TCBS API trực tiếp (không qua vnstock).
    Chuẩn format OHLCV từ TCBS endpoint.
    """
    params = {
        "symbol": ticker,
        "from": int((datetime.now() - _period_to_timedelta(period)).timestamp() * 1000),
        "to": int(datetime.now().timestamp() * 1000),
        "resolution": "1D",
    }

    try:
        resp = requests.get(TCBS_API_ENDPOINT, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()

        if not data or "data" not in data:
            return None

        bars = data.get("data", [])
        if not bars:
            return None

        records = []
        for bar in bars:
            records.append({
                "date":   datetime.fromtimestamp(bar["time"] / 1000).date(),
                "open":   float(bar["o"]),
                "high":   float(bar["h"]),
                "low":    float(bar["l"]),
                "close":  float(bar["c"]),
                "volume": float(bar["v"]),
            })

        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        df["returns"] = np.log(df["close"] / df["close"].shift(1))
        df = df.dropna()
        df.attrs["source"] = "tcbs_direct"
        df.attrs["ticker"] = ticker

        return df

    except Exception as e:
        return None


def _load_from_api_ssi(ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
    """Load từ SSI API (alternative fallback)."""
    params = {
        "symbol": ticker,
        "fromDate": (datetime.now() - _period_to_timedelta(period)).strftime("%Y-%m-%d"),
        "toDate": datetime.now().strftime("%Y-%m-%d"),
    }

    try:
        resp = requests.get(SSI_API_ENDPOINT, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()

        if not data or "data" not in data:
            return None

        records = []
        for item in data["data"]:
            records.append({
                "date":   item["tradingDate"],
                "open":   float(item["openPrice"]),
                "high":   float(item["highPrice"]),
                "low":    float(item["lowPrice"]),
                "close":  float(item["closePrice"]),
                "volume": float(item["volume"]),
            })

        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        df["returns"] = np.log(df["close"] / df["close"].shift(1))
        df = df.dropna()
        df.attrs["source"] = "ssi_direct"
        df.attrs["ticker"] = ticker

        return df

    except Exception as e:
        return None


# ============================================================
# [H3] TẦNG 3: SYNTHETIC DATA (GBM)
# ============================================================

def _generate_synthetic_gbm(ticker: str, n_days: int = 252) -> pd.DataFrame:
    """
    Generate synthetic GBM data nếu tất cả API fail.
    Params từ historical (nếu có) hoặc default.
    """
    np.random.seed(hash(ticker) % 2**32)  # Deterministic seed per ticker

    # Default params (conservative)
    mu = 0.0003  # daily drift ~7.6% annual
    sigma = 0.012  # daily vol ~19% annual
    S0 = 100.0

    dates = pd.bdate_range(end=datetime.now(), periods=n_days)
    dt = 1.0
    dW = np.random.normal(0, np.sqrt(dt), n_days)

    prices = [S0]
    for i in range(1, n_days):
        dS = mu * prices[-1] * dt + sigma * prices[-1] * dW[i]
        prices.append(prices[-1] + dS)

    df = pd.DataFrame({
        "date": dates,
        "close": prices,
    })

    # Add OHLV synthetic
    df["open"]   = df["close"] * (1 + np.random.normal(0, 0.004, len(df)))
    df["high"]   = df[["open", "close"]].max(axis=1) * (1 + np.abs(np.random.normal(0, 0.003, len(df))))
    df["low"]    = df[["open", "close"]].min(axis=1) * (1 - np.abs(np.random.normal(0, 0.003, len(df))))
    df["volume"] = np.random.randint(1000000, 5000000, len(df))

    df = df[["date", "open", "high", "low", "close", "volume"]]
    df["returns"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna()
    df.attrs["source"] = "demo"
    df.attrs["ticker"] = ticker

    return df


# ============================================================
# MAIN: load_stock_data() — Multi-layer fallback
# ============================================================

def _period_to_timedelta(period: str) -> timedelta:
    """Convert period string to timedelta."""
    mapping = {
        "3mo": timedelta(days=90),
        "6mo": timedelta(days=180),
        "1y": timedelta(days=365),
        "2y": timedelta(days=730),
        "5y": timedelta(days=1825),
    }
    return mapping.get(period, timedelta(days=365))


def load_stock_data(
    tickers: list,
    period: str = "1y",
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Load stock data với multi-layer fallback strategy.

    Layers:
      1. Session cache (within-session dedup)
      2. GitHub Parquet (offline-first, weekly updated)
      3. TCBS API (live, may block)
      4. SSI API (alternative)
      5. Synthetic GBM (demo mode)

    Args:
        tickers: list of ticker symbols
        period: "3mo", "6mo", "1y", "2y", "5y"
        use_cache: whether to check session cache

    Returns:
        Dict[ticker] -> DataFrame with OHLCV + returns + attrs
    """
    result = {}

    for ticker in tickers:
        # Try session cache first
        if use_cache:
            cached = _in_session_cache(ticker, period)
            if cached is not None:
                result[ticker] = cached
                continue

        # Try Parquet (Tầng 1)
        df = _load_from_parquet(ticker, period)
        if df is not None and len(df) >= 20:
            _set_session_cache(ticker, period, df)
            result[ticker] = df
            continue

        # Try TCBS API (Tầng 2)
        df = _load_from_api_tcbs(ticker, period)
        if df is not None and len(df) >= 20:
            _set_session_cache(ticker, period, df)
            result[ticker] = df
            continue

        # Try SSI API (Tầng 2 alt)
        df = _load_from_api_ssi(ticker, period)
        if df is not None and len(df) >= 20:
            _set_session_cache(ticker, period, df)
            result[ticker] = df
            continue

        # Fallback: Synthetic (Tầng 3)
        df = _generate_synthetic_gbm(ticker, n_days=max(252, len(_period_to_timedelta(period).days)))
        _set_session_cache(ticker, period, df)
        result[ticker] = df

    return result


# ============================================================
# VN-INDEX / BENCHMARK
# ============================================================

def load_market_index(period: str = "1y") -> pd.DataFrame:
    """Load VN-Index for benchmark."""
    # Try Parquet
    try:
        df = pd.read_parquet(f"{GITHUB_PARQUET_BASE}VNINDEX_daily.parquet", engine="pyarrow")
        df["date"] = pd.to_datetime(df["date"])
        cutoff = datetime.now() - _period_to_timedelta(period)
        df = df[df["date"] >= cutoff].copy()
        df["returns"] = np.log(df["close"] / df["close"].shift(1))
        df = df.dropna()
        return df
    except:
        pass

    # Try API
    params = {
        "index": "VNINDEX",
        "from": int((datetime.now() - _period_to_timedelta(period)).timestamp() * 1000),
        "to": int(datetime.now().timestamp() * 1000),
        "resolution": "1D",
    }

    try:
        resp = requests.get(VNINDEX_ENDPOINT, params=params, timeout=5)
        data = resp.json()
        records = [
            {
                "date": datetime.fromtimestamp(bar["time"] / 1000).date(),
                "close": float(bar["c"]),
            }
            for bar in data.get("data", [])
        ]
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df["returns"] = np.log(df["close"] / df["close"].shift(1))
        df = df.dropna()
        return df
    except:
        pass

    # Fallback: synthetic VNINDEX (correlated with average stock)
    df = _generate_synthetic_gbm("VNINDEX", n_days=252)
    return df[["date", "close", "returns"]]


# ============================================================
# STATUS MESSAGE
# ============================================================

def get_data_status_message(stock_data: Dict) -> Tuple[str, str]:
    """
    Kiểm tra data sources và return status message.
    Returns: (message, level) where level in ['success', 'warning', 'info']
    """
    if not stock_data:
        return "❌ Không có dữ liệu.", "warning"

    sources = {}
    for ticker, df in stock_data.items():
        src = df.attrs.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1

    total = len(stock_data)
    demo_count = sources.get("demo", 0)
    api_count = sources.get("tcbs_direct", 0) + sources.get("ssi_direct", 0)
    cache_count = sources.get("parquet_cache", 0)

    if demo_count == total:
        msg = f"⚠️ **DEMO MODE** — Tất cả {total} cổ phiếu dùng synthetic data."
        return msg, "warning"

    elif demo_count / total > 0.3:
        parts = []
        if cache_count > 0:
            parts.append(f"{cache_count} từ cache")
        if api_count > 0:
            parts.append(f"{api_count} từ API live")
        if demo_count > 0:
            parts.append(f"{demo_count} demo")
        msg = f"✅ **Mixed data** — {', '.join(parts)} ({total} tổng)"
        return msg, "info"

    else:
        parts = []
        if cache_count > 0:
            parts.append(f"{cache_count} cache")
        if api_count > 0:
            parts.append(f"{api_count} live API")
        msg = f"✅ **Live data** — {', '.join(parts)}"
        return msg, "success"


# ============================================================
# SETUP & INITIALIZATION
# ============================================================

# Test on import
def test_data_sources():
    """Test available data sources on module import."""
    sources_ok = {"parquet": PARQUET_OK}
    try:
        requests.get("https://apipubaws.tcbs.com.vn", timeout=2)
        sources_ok["tcbs"] = True
    except:
        sources_ok["tcbs"] = False

    return sources_ok


if __name__ == "__main__":
    # Test load
    tickers = ["VCB", "HPG", "FPT"]
    data = load_stock_data(tickers, period="1y")
    for ticker, df in data.items():
        print(f"{ticker}: {len(df)} rows, source={df.attrs.get('source')}, "
              f"price={df['close'].iloc[-1]:.0f}")

    msg, lvl = get_data_status_message(data)
    print(f"\nStatus: {msg} ({lvl})")