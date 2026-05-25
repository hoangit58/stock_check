"""
ranking.py (v2 — FINANCIALLY CORRECT)
--------------------------------------
FIXES vs v1:
  [F1] 12-1 Momentum đúng chuẩn Jegadeesh & Titman 1993
       - Composite KHÔNG dùng 1M return (short-term reversal)
       - Chia thành segments 2-3M / 3-6M / 6-12M với weights riêng
       - mom_1m chỉ để display, không vào score
  [F2] normalize_to_percentile: rankdata CHỈ trên non-NaN values
       - NaN nhận 50.0 (neutral) SAU normalize, không trước
       - Tránh tạo cluster giả ở giữa distribution
  [F3] Liquidity dùng log1p transform trước percentile
       - Phân phối turnover rất lệch (VCB 500 tỷ vs GVR 15 tỷ)
       - Log compress range → percentile meaningful
  [F4] Volume confirmation penalty
       - Momentum tăng nhưng volume 5D < 50% avg 20D → -5 điểm
       - Tránh false breakout
  [F5] Annual return tính geometric (exp(log_return*252)-1) thay arithmetic
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from scipy import stats

# Số phiên giao dịch VN (~22/tháng, 252/năm)
_D = {"1m": 22, "3m": 66, "6m": 132, "12m": 252}

# Weights cho momentum segments (2-12M, bỏ 1M)
_SEG_W = {"2_3m": 0.15, "3_6m": 0.25, "6_12m": 0.60}


# ── Helpers ──────────────────────────────────────────────────

def _pret(cur: float, past) -> float:
    """Safe percent return. Trả NaN nếu past None/<=0."""
    if past is None or past <= 0 or cur <= 0:
        return np.nan
    return (cur / past - 1.0) * 100.0


# ============================================================
# MOMENTUM — 12-1 (Jegadeesh & Titman 1993)
# ============================================================

def calculate_momentum_score(price_series: pd.Series) -> Dict[str, float]:
    """
    12-1 Momentum: bỏ tháng gần nhất tránh short-term reversal.

    Composite = weighted avg của 3 overlapping segments:
        seg_2_3m  = price[-22]  / price[-66]  − 1   (weight 15%)
        seg_3_6m  = price[-66]  / price[-132] − 1   (weight 25%)
        seg_6_12m = price[-132] / price[-252] − 1   (weight 60%)

    mom_1m vẫn được trả về để hiển thị trong UI nhưng KHÔNG vào composite.
    """
    n = len(price_series)
    null = {k: np.nan for k in
            ["mom_1m","mom_3m","mom_6m","mom_12m","mom_signal","mom_composite"]}
    if n < _D["1m"] + 2:
        return null

    cur = float(price_series.iloc[-1])

    def _p(days: int):
        return float(price_series.iloc[-days]) if n >= days else None

    p1  = _p(_D["1m"])
    p3  = _p(_D["3m"])
    p6  = _p(_D["6m"])
    p12 = _p(_D["12m"])

    mom_1m  = _pret(cur, p1)
    mom_3m  = _pret(cur, p3)
    mom_6m  = _pret(cur, p6)
    mom_12m = _pret(cur, p12)

    # 12-1 signal: price tháng-1 vs price tháng-12
    mom_signal = _pret(p1 if p1 else 0, p12)

    # Segments
    segs = {
        "2_3m":  _pret(p1  if p1  else 0, p3),
        "3_6m":  _pret(p3  if p3  else 0, p6),
        "6_12m": _pret(p6  if p6  else 0, p12),
    }
    valid = {k: v for k, v in segs.items() if not np.isnan(v)}

    if valid:
        tw = sum(_SEG_W[k] for k in valid)
        composite = sum(_SEG_W[k] * v for k, v in valid.items()) / tw
    elif not np.isnan(mom_12m):
        composite = mom_12m   # fallback với period ngắn
    else:
        composite = np.nan

    return {
        "mom_1m": mom_1m, "mom_3m": mom_3m,
        "mom_6m": mom_6m, "mom_12m": mom_12m,
        "mom_signal": mom_signal,
        "mom_composite": composite,
    }


# ============================================================
# RISK-ADJUSTED — GEOMETRIC RETURN
# ============================================================

def calculate_risk_adjusted_score(
    returns: pd.Series, rf_rate: float = 0.045
) -> Dict[str, float]:
    """
    Sharpe & Sortino dùng geometric annualized return (log-return based).

    Geometric: annual_return = exp(mean_daily_log * 252) − 1
    Đúng hơn arithmetic (returns.mean()*252) cho holding period > 1 ngày.
    """
    clean = returns.dropna()
    null  = {"sharpe": np.nan, "sortino": np.nan,
             "annual_vol": np.nan, "annual_return": np.nan}
    if len(clean) < 30:
        return null

    rf_daily   = rf_rate / 252
    ann_vol    = float(clean.std() * np.sqrt(252))
    ann_ret    = float(np.exp(clean.mean() * 252) - 1)   # geometric
    excess     = clean - rf_daily

    sharpe  = (ann_ret - rf_rate) / ann_vol if ann_vol > 0 else np.nan

    down    = excess[excess < 0]
    if len(down) >= 5:
        down_vol = float(down.std() * np.sqrt(252))
        sortino  = (ann_ret - rf_rate) / down_vol if down_vol > 0 else np.nan
    else:
        sortino  = np.nan

    return {
        "sharpe":        round(sharpe,       4) if not np.isnan(sharpe)  else np.nan,
        "sortino":       round(sortino,      4) if not np.isnan(sortino) else np.nan,
        "annual_vol":    round(ann_vol*100,  2),
        "annual_return": round(ann_ret*100,  2),
    }


# ============================================================
# LIQUIDITY — LOG TRANSFORM + VOLUME CONFIRMATION
# ============================================================

def calculate_liquidity_score(
    volume: pd.Series, close: pd.Series
) -> Dict[str, float]:
    """
    Thanh khoản = log1p(avg_turnover_20d / 1e9).
    Volume confirmation: avg_vol_5d / avg_vol_20d >= 0.5
    """
    null = {"avg_volume": np.nan, "avg_turnover": np.nan,
            "log_turnover": np.nan, "volume_confirmed": True, "volume_ratio": 1.0}
    if len(volume) < 5:
        return null

    to     = (volume * close).replace(0, np.nan)
    t20    = float(to.tail(20).mean())
    v20    = float(volume.tail(20).mean())
    v5     = float(volume.tail(5).mean())

    log_t  = float(np.log1p(t20 / 1e9)) if t20 > 0 else np.nan
    v_ratio = v5 / v20 if v20 > 0 else 1.0
    confirmed = bool(v_ratio >= 0.5)

    return {
        "avg_volume":       round(v20, 0) if not np.isnan(v20) else np.nan,
        "avg_turnover":     round(t20 / 1e9, 2) if not np.isnan(t20) else np.nan,
        "log_turnover":     round(log_t, 4) if not np.isnan(log_t) else np.nan,
        "volume_confirmed": confirmed,
        "volume_ratio":     round(float(v_ratio), 3),
    }


# ============================================================
# NORMALIZE — FIX NaN HANDLING
# ============================================================

def normalize_to_percentile(series: pd.Series) -> pd.Series:
    """
    Percentile rank [0-100] CHỈ trên non-NaN values.
    NaN → 50.0 (neutral) AFTER ranking, không trước.
    """
    out  = pd.Series(50.0, index=series.index, dtype=float)
    mask = series.notna()
    vals = series[mask]
    if len(vals) >= 2:
        ranked = stats.rankdata(vals.values, method="average")
        out[mask] = (ranked / len(ranked)) * 100.0
    elif len(vals) == 1:
        out[mask] = 50.0
    return out


# ============================================================
# COMPOSITE RS SCORE
# ============================================================

def calculate_composite_rs_score(
    stock_data: Dict,
    tickers: List[str],
    rf_rate: float = 0.045,
) -> pd.DataFrame:
    """
    RS Score = 40% Momentum + 30% Risk-Adjusted + 30% Liquidity

    Momentum dùng mom_signal (12-1) — chuẩn học thuật.
    Liquidity dùng log_turnover — phân phối đều hơn.
    Volume penalty: -5 nếu không confirm.
    """
    records = []
    for ticker in tickers:
        df = stock_data.get(ticker)
        if df is None or df.empty:
            continue
        if not {"close","returns","volume"}.issubset(df.columns):
            continue

        mom  = calculate_momentum_score(df["close"])
        risk = calculate_risk_adjusted_score(df["returns"], rf_rate)
        liq  = calculate_liquidity_score(df["volume"], df["close"])

        rec = {"ticker": ticker}
        rec.update(mom)
        rec.update(risk)
        rec.update(liq)
        records.append(rec)

    if not records:
        return pd.DataFrame()

    res = pd.DataFrame(records).set_index("ticker")

    # Normalize
    mom_col = "mom_signal" if "mom_signal" in res.columns else "mom_composite"
    res["momentum_score"]  = normalize_to_percentile(res.get(mom_col, pd.Series(dtype=float)))
    res["risk_score"]      = normalize_to_percentile(res.get("sharpe", pd.Series(dtype=float)))
    liq_col = "log_turnover" if "log_turnover" in res.columns else "avg_turnover"
    res["liquidity_score"] = normalize_to_percentile(res.get(liq_col, pd.Series(dtype=float)))

    # Composite
    res["rs_score"] = (
        res["momentum_score"]  * 0.40 +
        res["risk_score"]      * 0.30 +
        res["liquidity_score"] * 0.30
    )

    # Volume penalty
    if "volume_confirmed" in res.columns:
        res.loc[~res["volume_confirmed"].fillna(True), "rs_score"] -= 5.0

    res["rs_score"] = res["rs_score"].clip(0, 100).round(1)
    res["rank"]     = res["rs_score"].rank(ascending=False, method="min").astype(int)

    # Backward compat
    if "mom_composite" not in res.columns:
        res["mom_composite"] = res.get("mom_signal", np.nan)

    return res.sort_values("rs_score", ascending=False)


# ============================================================
# SECTOR STRENGTH
# ============================================================

def calculate_sector_strength(
    stock_data: Dict,
    vietnam_stocks: Dict[str, List[str]],
    rf_rate: float = 0.045,
) -> pd.DataFrame:
    records = []
    for sector, tickers in vietnam_stocks.items():
        avail = [t for t in tickers if t in stock_data and not stock_data[t].empty]
        if not avail:
            continue
        sec_rs = calculate_composite_rs_score(stock_data, avail, rf_rate)
        if sec_rs.empty:
            continue
        records.append({
            "sector":       sector,
            "avg_rs_score": round(float(sec_rs["rs_score"].mean()), 1),
            "avg_momentum": round(float(sec_rs["mom_composite"].mean()), 2)
                            if "mom_composite" in sec_rs.columns else 0.0,
            "num_stocks":   len(sec_rs),
            "top_stock":    sec_rs["rs_score"].idxmax(),
        })
    if not records:
        return pd.DataFrame()
    res = (pd.DataFrame(records)
           .sort_values("avg_rs_score", ascending=False)
           .reset_index(drop=True))
    res["sector_rank"] = range(1, len(res)+1)
    return res