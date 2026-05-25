"""
portfolio.py (v2 — FINANCIALLY CORRECT)
-----------------------------------------
FIXES vs v1:
  [F1] Portfolio NAV: weighted sum of NORMALIZED prices (Base=1)
       - Cũ: (prices * w).sum(axis=1) → sai vì mix đơn vị (VCB 85k + HPG 26k)
       - Mới: norm_prices = prices / prices.iloc[0]; nav = (norm_prices * w).sum()
       - Ý nghĩa: NAV bắt đầu từ 1.0, tăng/giảm theo weighted return thật

  [F2] MDD tính trên NAV đúng (không phải portfolio_prices sai)
  
  [F3] Thêm Calmar ratio, Sortino, Max DD duration
  
  [F4] Correlation matrix: Pearson của log returns (đúng)
  
  [F5] optimize_portfolio: thêm Ledoit-Wolf shrinkage cho covariance
       ổn định hơn với portfolio nhỏ (N<30 assets)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

try:
    from pypfopt import EfficientFrontier, risk_models, expected_returns
    PYPFOPT_AVAILABLE = True
except ImportError:
    PYPFOPT_AVAILABLE = False


# ============================================================
# PORTFOLIO STATS — FIX NAV CALCULATION
# ============================================================

def calculate_portfolio_stats(
    price_df: pd.DataFrame,
    weights: Dict[str, float],
    rf_rate: float = 0.045,
) -> dict:
    """
    Tính performance stats của danh mục.

    NAV = weighted sum của NORMALIZED price series.
    Normalize: mỗi cổ phiếu / giá đầu kỳ → tất cả bắt đầu từ 1.0
    NAV(t) = sum_i [ w_i * price_i(t) / price_i(0) ]

    Điều này đúng về mặt kinh tế vì:
    - Giả định mua đều vào ngày đầu tiên theo tỷ lệ weights
    - NAV track P&L thực tế của danh mục

    Args:
        price_df: DataFrame close prices (Date × Ticker)
        weights : Dict {ticker: weight}, không cần phải tổng = 1 (tự normalize)
        rf_rate : Lãi suất phi rủi ro hàng năm

    Returns:
        dict với annual_return, annual_vol, sharpe, mdd, var_95, calmar, sortino
    """
    common = [t for t in weights if t in price_df.columns]
    if not common:
        return {"error": "Không có ticker chung giữa weights và price_df"}

    # Normalize weights
    w_arr = np.array([weights[t] for t in common], dtype=float)
    w_arr = w_arr / w_arr.sum()
    w_map = dict(zip(common, w_arr))

    prices  = price_df[common].dropna(how="all").ffill().dropna()
    if len(prices) < 10:
        return {"error": "Không đủ dữ liệu sau khi dropna"}

    # ── NAV đúng: normalized prices ──────────────────────────
    base         = prices.iloc[0]                    # giá tại t=0
    norm_prices  = prices / base                     # tất cả bắt đầu từ 1.0
    nav          = (norm_prices * w_arr).sum(axis=1) # weighted portfolio value

    # ── Returns từ NAV (đây mới là daily portfolio return thật) ──
    daily_rets   = nav.pct_change().dropna()

    # ── Performance metrics ───────────────────────────────────
    n_years = len(nav) / 252
    ann_ret  = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else np.nan
    ann_vol  = float(daily_rets.std() * np.sqrt(252))
    sharpe   = (ann_ret - rf_rate) / ann_vol if ann_vol > 0 else np.nan

    # Sortino
    rf_daily  = rf_rate / 252
    excess    = daily_rets - rf_daily
    down_rets = excess[excess < 0]
    if len(down_rets) >= 5:
        down_vol = float(down_rets.std() * np.sqrt(252))
        sortino  = (ann_ret - rf_rate) / down_vol if down_vol > 0 else np.nan
    else:
        sortino = np.nan

    # MDD (tính trên NAV đúng)
    try:
        from utils.risk_metrics import calculate_mdd, calculate_var
        mdd_res = calculate_mdd(nav)
        var_res = calculate_var(daily_rets)
        mdd_val      = mdd_res.get("mdd", np.nan)
        mdd_duration = mdd_res.get("duration_days", None)
        var_95       = var_res.get("var_1d", np.nan)
    except Exception:
        mdd_val      = float((nav / nav.cummax() - 1).min() * 100)
        mdd_duration = None
        var_95       = float(daily_rets.quantile(0.05) * 100)

    calmar = (ann_ret * 100) / abs(mdd_val) if mdd_val and mdd_val != 0 else np.nan

    return {
        "annual_return":   round(ann_ret * 100, 2),
        "annual_vol":      round(ann_vol * 100, 2),
        "sharpe":          round(sharpe,  3) if not np.isnan(sharpe)  else None,
        "sortino":         round(sortino, 3) if not np.isnan(sortino) else None,
        "calmar":          round(calmar,  3) if not np.isnan(calmar)  else None,
        "mdd":             round(mdd_val, 2) if not np.isnan(mdd_val) else None,
        "mdd_duration":    mdd_duration,
        "var_95":          round(var_95,  3) if not np.isnan(var_95)  else None,
        "tickers":         common,
        "weights":         {t: round(float(w), 4) for t, w in w_map.items()},
        "portfolio_prices": nav,        # NAV series (base = 1.0 tại t=0)
        "portfolio_returns": daily_rets,
    }


# ============================================================
# CORRELATION MATRIX
# ============================================================

def calculate_correlation_matrix(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pearson correlation của log daily returns.
    Dùng log returns (không simple returns) để stationary hơn.
    """
    log_rets = np.log(price_df / price_df.shift(1)).dropna()
    return log_rets.corr().round(3)


# ============================================================
# PORTFOLIO OPTIMIZATION — LEDOIT-WOLF SHRINKAGE
# ============================================================

def optimize_portfolio(
    price_df: pd.DataFrame,
    objective: str = "max_sharpe",
    rf_rate: float = 0.045,
) -> dict:
    """
    Markowitz optimization với Ledoit-Wolf shrinkage covariance.

    Tại sao Ledoit-Wolf?
        Sample covariance với N<50 assets và T<500 phiên → noisy, singular.
        Ledoit-Wolf shrinks sample cov về identity → stable inversion.
        Quan trọng: VN30 có 30 assets, data thường < 2 năm → luôn dùng LW.

    Args:
        price_df  : DataFrame close prices
        objective : "max_sharpe" | "min_volatility"
        rf_rate   : Risk-free rate

    Returns:
        dict với success, weights, expected_return, volatility, sharpe
    """
    if not PYPFOPT_AVAILABLE:
        return {
            "success": False,
            "error": "PyPortfolioOpt chưa cài. Chạy: pip install PyPortfolioOpt"
        }

    if len(price_df.columns) < 2:
        return {"success": False, "error": "Cần ít nhất 2 cổ phiếu"}

    prices = price_df.dropna(how="all").ffill().dropna()
    if len(prices) < 60:
        return {"success": False, "error": "Cần ít nhất 60 phiên dữ liệu"}

    try:
        # Expected returns: historical mean (annualized)
        mu = expected_returns.mean_historical_return(
            prices, returns_data=False, compounding=True
        )

        # Covariance: Ledoit-Wolf shrinkage (ổn định hơn sample_cov)
        try:
            S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
        except Exception:
            # Fallback sang sample_cov nếu shrinkage fail
            S = risk_models.sample_cov(prices)

        ef = EfficientFrontier(mu, S, weight_bounds=(0, 0.4))  # max 40% per asset

        if objective == "max_sharpe":
            ef.max_sharpe(risk_free_rate=rf_rate)
        elif objective == "min_volatility":
            ef.min_volatility()
        else:
            ef.max_sharpe(risk_free_rate=rf_rate)

        cleaned   = ef.clean_weights()
        perf      = ef.portfolio_performance(verbose=False, risk_free_rate=rf_rate)

        return {
            "success":          True,
            "weights":          {k: round(v, 4) for k, v in cleaned.items() if v > 0.001},
            "expected_return":  round(perf[0] * 100, 2),
            "volatility":       round(perf[1] * 100, 2),
            "sharpe":           round(perf[2], 3),
            "cov_method":       "ledoit_wolf",
        }

    except Exception as e:
        return {"success": False, "error": str(e)}