"""
garch_model.py
--------------
Module ARCH/GARCH để phân tích và dự báo volatility.

INTUITION:
    Nếu hôm nay VCB biến động ±5%, khả năng cao ngày mai
    cũng sẽ biến động lớn. GARCH mô hình hóa điều này.
    
    GARCH(1,1): σ²_t = ω + α*ε²_{t-1} + β*σ²_{t-1}
    
    Trong đó:
        σ²_t = variance hôm nay (cần dự báo)
        ε²_{t-1} = shock ngày hôm qua (news impact)
        σ²_{t-1} = variance ngày hôm qua (persistence)
        ω, α, β = tham số cần ước lượng từ data
"""

import pandas as pd
import numpy as np
from arch import arch_model
from statsmodels.stats.diagnostic import het_arch
import warnings
warnings.filterwarnings("ignore")  # Tắt cảnh báo convergence không quan trọng


def test_arch_effect(returns: pd.Series, lags: int = 10) -> dict:
    """
    Kiểm định ARCH effect (Engle's ARCH test).
    
    WHY: Trước khi fit GARCH, cần xác nhận data thực sự có
         volatility clustering. Nếu không, GARCH không cần thiết.
    
    H0 (Null): Không có ARCH effect (variance không đổi)
    H1 (Alternative): Có ARCH effect (variance thay đổi theo thời gian)
    
    Nếu p-value < 0.05: Bác bỏ H0 → Có ARCH effect → Nên dùng GARCH
    
    Returns:
        dict với "has_arch_effect" (bool) và "p_value" (float)
    """
    clean_returns = returns.dropna() * 100  # Nhân 100 để scale (tránh numerical issues)
    
    if len(clean_returns) < 20:
        return {"has_arch_effect": False, "p_value": np.nan, "lm_stat": np.nan}
    
    try:
        # het_arch: Lagrange Multiplier test cho ARCH effect
        lm_stat, p_value, f_stat, f_pvalue = het_arch(clean_returns, nlags=lags)
        has_arch = p_value < 0.05  # Ngưỡng ý nghĩa thống kê 5%
        
        return {
            "has_arch_effect": has_arch,
            "p_value": round(p_value, 4),
            "lm_stat": round(lm_stat, 4),
            "interpretation": "✅ Có ARCH effect — GARCH phù hợp" if has_arch 
                             else "ℹ️ Không rõ ARCH effect",
        }
    except Exception as e:
        return {"has_arch_effect": False, "p_value": np.nan, 
                "lm_stat": np.nan, "error": str(e)}


def fit_garch(returns: pd.Series, p: int = 1, q: int = 1) -> dict:
    """
    Fit mô hình GARCH(p, q) và trả về kết quả.
    
    Args:
        returns: Log returns hàng ngày
        p: Bậc của GARCH term (persistence, thường = 1)
        q: Bậc của ARCH term (shock, thường = 1)
    
    WHY GARCH(1,1):
        Là mô hình đơn giản nhất nhưng hiệu quả nhất trong thực tế.
        α + β < 1 đảm bảo stationary (variance không "nổ tung").
        β cao (gần 1) = volatility có tính persistence cao (VN thị trường).
    
    Returns:
        dict với model results, parameters, và fitted values
    """
    clean_returns = returns.dropna() * 100  # Scale để tránh numerical issues
    
    if len(clean_returns) < 50:
        return {"success": False, "error": "Cần ít nhất 50 phiên dữ liệu"}
    
    try:
        # Tạo GARCH model
        # dist="normal": Giả định returns theo phân phối chuẩn
        # Nâng cao hơn: dist="t" (t-distribution, phù hợp hơn với fat tails)
        model = arch_model(
            clean_returns,
            vol="Garch",   # GARCH volatility process
            p=p,           # GARCH lag order
            q=q,           # ARCH lag order
            dist="normal", # Innovation distribution
            rescale=False, # Đã scale thủ công rồi
        )
        
        # Fit model
        result = model.fit(
            disp="off",        # Tắt output verbose
            show_warning=False,
        )
        
        # Lấy tham số ước lượng
        params = result.params
        
        # Conditional volatility (đã fit, nhân lại với 1/100 vì đã scale)
        conditional_vol = result.conditional_volatility / 100 * np.sqrt(252)  # Annualized
        
        return {
            "success": True,
            "result": result,
            "params": {
                "omega": round(params.get("omega", np.nan), 6),
                "alpha": round(params.get("alpha[1]", np.nan), 4),  # ARCH term
                "beta": round(params.get("beta[1]", np.nan), 4),   # GARCH term
                "persistence": round(  # α + β: gần 1 = rất persistent
                    params.get("alpha[1]", 0) + params.get("beta[1]", 0), 4
                ),
            },
            "conditional_vol": conditional_vol,
            "aic": round(result.aic, 2),
            "bic": round(result.bic, 2),
            "log_likelihood": round(result.loglikelihood, 2),
        }
    
    except Exception as e:
        return {"success": False, "error": str(e)}


def forecast_garch_volatility(
    returns: pd.Series,
    horizon: int = 30,
) -> dict:
    """
    Dự báo volatility trong tương lai bằng GARCH(1,1).
    
    Args:
        returns: Log returns lịch sử
        horizon: Số phiên cần dự báo (mặc định 30 phiên = ~6 tuần)
    
    WHY: Biết volatility tương lai giúp:
         - Định giá options
         - Điều chỉnh position size
         - Cài đặt stop loss phù hợp
    
    Returns:
        dict với forecast variance và annualized volatility
    """
    garch_result = fit_garch(returns)
    
    if not garch_result["success"]:
        return {"success": False, "error": garch_result.get("error")}
    
    try:
        result = garch_result["result"]
        
        # Dự báo
        forecasts = result.forecast(horizon=horizon, reindex=False)
        
        # forecast.variance: variance dự báo (đơn vị: (%)^2 vì đã scale *100)
        # Cần sqrt để ra volatility, /100 để scale về đơn vị decimal, *sqrt(252) annual
        forecast_var = forecasts.variance.values[-1]  # Array shape (horizon,)
        forecast_vol_annual = np.sqrt(forecast_var) / 100 * np.sqrt(252)
        
        # Tạo index ngày cho forecast
        last_date = returns.index[-1] if isinstance(returns.index, pd.DatetimeIndex) else None
        if last_date:
            # Tạo ngày giao dịch (bỏ weekend)
            forecast_dates = pd.bdate_range(start=last_date, periods=horizon + 1)[1:]
        else:
            forecast_dates = range(1, horizon + 1)
        
        return {
            "success": True,
            "forecast_vol": pd.Series(forecast_vol_annual, index=forecast_dates),
            "current_vol": garch_result["conditional_vol"].iloc[-1],
            "params": garch_result["params"],
        }
    
    except Exception as e:
        return {"success": False, "error": str(e)}