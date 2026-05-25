"""
risk_metrics.py
---------------
Module tính các chỉ số rủi ro: MDD, VaR, Rolling Volatility.

FINANCIAL INTUITION:
    MDD = "Bạn đã từng lỗ tối đa bao nhiêu % nếu mua đúng đỉnh?"
    VaR = "Với 95% xác suất, lỗ tối đa 1 ngày là bao nhiêu?"
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def calculate_mdd(price_series: pd.Series) -> dict:
    """
    Maximum Drawdown — Mức lỗ tối đa từ đỉnh xuống đáy.
    
    WHY: MDD là chỉ số rủi ro "cảm nhận" nhất.
         Investor có thể chịu được volatility 20% annual,
         nhưng không chịu được thấy tài khoản -50% dù tạm thời.
    
    Ví dụ:
        Giá tăng từ 10 → 20 → rồi giảm xuống 12
        → MDD = (20 - 12) / 20 = -40%
        → Nghĩa là: ai mua đúng đỉnh 20 đang lỗ 40%
    
    Returns:
        dict với mdd (%), peak_date, trough_date, recovery_date
    """
    if len(price_series) < 2:
        return {"mdd": np.nan, "peak_date": None, "trough_date": None}
    
    # Tính Cumulative Maximum (đỉnh cao nhất tính đến mỗi thời điểm)
    rolling_max = price_series.cummax()
    
    # Drawdown tại mỗi thời điểm = (Giá hiện tại - Đỉnh) / Đỉnh
    drawdown = (price_series - rolling_max) / rolling_max * 100
    
    # Maximum Drawdown = giá trị drawdown thấp nhất (âm nhất)
    mdd = drawdown.min()
    
    # Tìm ngày trough (đáy) và peak (đỉnh tương ứng)
    trough_date = drawdown.idxmin()
    
    # Peak là thời điểm giá cao nhất TRƯỚC trough
    peak_date = price_series[:trough_date].idxmax()
    
    # Recovery: ngày giá phục hồi về mức peak (nếu có)
    recovery_date = None
    prices_after_trough = price_series[trough_date:]
    peak_price = price_series[peak_date]
    recovered = prices_after_trough[prices_after_trough >= peak_price]
    if not recovered.empty:
        recovery_date = recovered.index[0]
    
    # Duration: số phiên từ peak đến trough
    if isinstance(peak_date, pd.Timestamp) and isinstance(trough_date, pd.Timestamp):
        duration_days = (trough_date - peak_date).days
    else:
        duration_days = None
    
    return {
        "mdd": round(mdd, 2),               # % (âm)
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": recovery_date,
        "duration_days": duration_days,
        "drawdown_series": drawdown,         # Series để vẽ chart
        "rolling_max": rolling_max,
    }


def calculate_rolling_mdd(price_series: pd.Series, window: int = 252) -> pd.Series:
    """
    Rolling Maximum Drawdown — MDD trong cửa sổ thời gian trượt.
    
    WHY: Cho thấy rủi ro MDD thay đổi theo thời gian.
         Giai đoạn 2022 (rising interest rates) sẽ có rolling MDD cao hơn 2021.
    """
    rolling_mdd = pd.Series(index=price_series.index, dtype=float)
    
    for i in range(window, len(price_series) + 1):
        window_prices = price_series.iloc[i - window:i]
        result = calculate_mdd(window_prices)
        rolling_mdd.iloc[i - 1] = result["mdd"]
    
    return rolling_mdd


def calculate_var(returns: pd.Series, confidence: float = 0.95,
                  method: str = "historical") -> dict:
    """
    Value at Risk (VaR) — Mức lỗ tối đa trong điều kiện bình thường.
    
    Args:
        returns: Log returns hàng ngày
        confidence: Mức tin cậy (0.95 = 95%, 0.99 = 99%)
        method: "historical" hoặc "parametric"
    
    WHY Historical VaR:
        VaR 95% 1-ngày = -2%: Nghĩa là trong điều kiện bình thường,
        95% các ngày sẽ không lỗ quá 2%. Chỉ 5% ngày (khoảng 12 ngày/năm)
        lỗ nhiều hơn 2%.
    
    WHY Parametric VaR:
        Giả định returns theo phân phối chuẩn → tính bằng z-score.
        Nhanh hơn nhưng kém chính xác với fat-tailed distributions.
    
    Returns:
        dict với var_1d (1-day VaR), var_annualized, cvar (Expected Shortfall)
    """
    clean_returns = returns.dropna()
    
    if len(clean_returns) < 20:
        return {"var_1d": np.nan, "cvar_1d": np.nan}
    
    if method == "historical":
        # Historical Simulation: dùng phân phối thực tế của returns
        var_1d = clean_returns.quantile(1 - confidence)
        # CVaR (Expected Shortfall): trung bình các ngày tệ hơn VaR
        cvar_1d = clean_returns[clean_returns <= var_1d].mean()
        
    else:  # parametric
        # Parametric: dùng z-score của phân phối chuẩn
        from scipy import stats
        z_score = stats.norm.ppf(1 - confidence)
        var_1d = clean_returns.mean() + z_score * clean_returns.std()
        cvar_1d = clean_returns.mean() - clean_returns.std() * stats.norm.pdf(z_score) / (1 - confidence)
    
    # Scale VaR lên khoảng thời gian dài hơn
    # WHY: VaR_n_ngày = VaR_1_ngày * sqrt(n) (Square-root-of-time rule)
    var_10d = var_1d * np.sqrt(10)
    
    return {
        "var_1d": round(var_1d * 100, 3),      # % 
        "var_10d": round(var_10d * 100, 3),     # % 10-ngày
        "cvar_1d": round(cvar_1d * 100, 3),     # % CVaR/ES
        "confidence": confidence,
        "method": method,
        "interpretation": (
            f"Với độ tin cậy {confidence*100:.0f}%, "
            f"lỗ 1 ngày tối đa {abs(var_1d*100):.2f}%"
        ),
    }


def calculate_rolling_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
    """
    Rolling Volatility (annualized) — Biến động trượt.
    
    WHY: Cho thấy cổ phiếu có giai đoạn nào biến động đặc biệt cao.
         Giai đoạn COVID (2020), Rising Rates (2022) rõ ràng hơn.
    """
    return returns.rolling(window=window).std() * np.sqrt(252) * 100  # Đơn vị %


def calculate_calmar_ratio(price_series: pd.Series) -> float:
    """
    Calmar Ratio = Annual Return / |MDD|.
    
    WHY: Calmar đánh giá lợi nhuận trên mỗi đơn vị drawdown risk.
         Calmar > 1 = tốt. Calmar > 3 = rất tốt.
         Tốt hơn Sharpe trong trường hợp strategy có fat tails.
    """
    if len(price_series) < 252:
        return np.nan
    
    # Annual return
    annual_return = (price_series.iloc[-1] / price_series.iloc[-252] - 1) * 100
    
    # MDD
    mdd_result = calculate_mdd(price_series)
    mdd = abs(mdd_result["mdd"])
    
    if mdd == 0:
        return np.nan
    
    return round(annual_return / mdd, 3)