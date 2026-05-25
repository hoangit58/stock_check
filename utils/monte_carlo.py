"""
monte_carlo.py
--------------
Monte Carlo Simulation cho cổ phiếu và danh mục.

FINANCIAL INTUITION:
    Tương lai không chắc chắn. Thay vì dự báo 1 con số,
    Monte Carlo chạy 1000 "kịch bản thế giới song song"
    và cho thấy phân phối kết quả.
    
    Mô hình GBM:
        dS = μ*S*dt + σ*S*dW
        
        S = Giá cổ phiếu
        μ = Drift (xu hướng tăng trưởng trung bình)
        σ = Volatility
        dW = Wiener process (nhiễu ngẫu nhiên ~ N(0, dt))
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def run_monte_carlo(
    price_series: pd.Series,
    num_simulations: int = 500,
    forecast_days: int = 252,
    seed: Optional[int] = 42,
) -> dict:
    """
    Chạy Monte Carlo simulation cho một cổ phiếu.
    
    Args:
        price_series: Lịch sử giá đóng cửa
        num_simulations: Số kịch bản (500-1000 thường đủ)
        forecast_days: Số phiên dự báo (252 = 1 năm)
        seed: Random seed để kết quả tái lập được
    
    Returns:
        dict với simulation_paths, statistics, VaR
    """
    if seed is not None:
        np.random.seed(seed)
    
    returns = np.log(price_series / price_series.shift(1)).dropna()
    
    # Ước lượng tham số từ data lịch sử
    mu = returns.mean()       # Drift trung bình (hàng ngày)
    sigma = returns.std()     # Volatility (hàng ngày)
    S0 = price_series.iloc[-1]  # Giá hiện tại = điểm xuất phát
    
    # Ma trận chứa các paths
    # Shape: (forecast_days, num_simulations)
    simulation_matrix = np.zeros((forecast_days, num_simulations))
    simulation_matrix[0] = S0  # Tất cả paths bắt đầu từ giá hiện tại
    
    # dt = 1 ngày giao dịch (1/252 năm)
    dt = 1
    
    # Chạy simulation
    # WHY GBM formula: S(t+1) = S(t) * exp((μ - σ²/2)*dt + σ*√dt*Z)
    # Số hạng (μ - σ²/2) là Ito correction để đảm bảo unbiased
    # Z ~ N(0,1) là shock ngẫu nhiên
    for day in range(1, forecast_days):
        # Tạo ma trận random shocks N(0,1)
        # Shape: (num_simulations,) — mỗi simulation 1 shock riêng
        Z = np.random.standard_normal(num_simulations)
        
        # Cập nhật giá theo GBM
        simulation_matrix[day] = simulation_matrix[day - 1] * np.exp(
            (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
        )
    
    # Chuyển thành DataFrame để dễ xử lý
    sim_df = pd.DataFrame(simulation_matrix)
    
    # Tính return của từng path (từ S0 đến giá cuối)
    final_prices = sim_df.iloc[-1]
    final_returns = (final_prices / S0 - 1) * 100  # Đơn vị %
    
    # Thống kê kết quả
    stats = {
        "expected_price": round(final_prices.mean(), 2),
        "expected_return": round(final_returns.mean(), 2),
        "std_return": round(final_returns.std(), 2),
        "prob_positive": round((final_returns > 0).mean() * 100, 1),
        
        # Percentile scenarios
        "bull_case_price": round(final_prices.quantile(0.75), 2),  # 75th percentile
        "base_case_price": round(final_prices.quantile(0.50), 2),  # Median
        "bear_case_price": round(final_prices.quantile(0.25), 2),  # 25th percentile
        
        # VaR từ simulation
        "var_95": round(final_returns.quantile(0.05), 2),  # 5th percentile
        "var_99": round(final_returns.quantile(0.01), 2),  # 1st percentile
        
        "current_price": S0,
        "mu_annual": round(mu * 252 * 100, 2),       # Drift hàng năm %
        "sigma_annual": round(sigma * np.sqrt(252) * 100, 2),  # Vol hàng năm %
    }
    
    # Confidence interval bands
    ci_bands = {
        "p5":  sim_df.quantile(0.05, axis=1),   # 5th percentile path
        "p25": sim_df.quantile(0.25, axis=1),   # 25th percentile
        "p50": sim_df.quantile(0.50, axis=1),   # Median path
        "p75": sim_df.quantile(0.75, axis=1),   # 75th percentile
        "p95": sim_df.quantile(0.95, axis=1),   # 95th percentile
    }
    
    return {
        "success": True,
        "sim_df": sim_df,          # Tất cả paths (dùng để vẽ chart)
        "ci_bands": ci_bands,      # Confidence intervals
        "stats": stats,
        "num_simulations": num_simulations,
        "forecast_days": forecast_days,
        "initial_price": S0,
    }


def run_portfolio_monte_carlo(
    price_df: pd.DataFrame,
    weights: np.ndarray,
    num_simulations: int = 500,
    forecast_days: int = 252,
) -> dict:
    """
    Monte Carlo cho danh mục cổ phiếu (tính đến correlation).
    
    WHY Cholesky Decomposition:
        Cổ phiếu trong cùng ngành có tương quan (correlation) với nhau.
        Nếu bỏ qua correlation → simulation không thực tế.
        Cholesky decomposition biến ma trận independent randoms
        thành correlated randoms đúng với correlation matrix thực tế.
    """
    returns = np.log(price_df / price_df.shift(1)).dropna()
    
    n_assets = len(price_df.columns)
    
    # Tính ma trận hiệp phương sai (covariance matrix)
    cov_matrix = returns.cov() * 252  # Annualized
    mean_returns = returns.mean() * 252  # Annualized
    
    # Cholesky Decomposition: cov_matrix = L @ L.T
    # WHY: L là "căn bậc hai" của ma trận covariance
    #      Dùng L để tạo correlated random numbers
    try:
        L = np.linalg.cholesky(cov_matrix.values)
    except np.linalg.LinAlgError:
        # Nếu ma trận không positive definite, thêm regularization
        cov_reg = cov_matrix.values + np.eye(n_assets) * 1e-6
        L = np.linalg.cholesky(cov_reg)
    
    # Portfolio returns simulation
    portfolio_returns = np.zeros((forecast_days, num_simulations))
    
    for sim in range(num_simulations):
        # Tạo independent random vector
        Z = np.random.standard_normal((forecast_days, n_assets))
        
        # Chuyển thành correlated randoms: Z_correlated = Z @ L.T
        Z_corr = Z @ L.T
        
        # Daily asset returns (simple approximation)
        daily_returns = mean_returns.values / 252 + Z_corr * np.sqrt(1/252)
        
        # Portfolio return = weighted sum của asset returns
        portfolio_returns[:, sim] = daily_returns @ weights
    
    # Cumulative portfolio value (bắt đầu từ 1.0 = 100%)
    portfolio_value = np.cumprod(1 + portfolio_returns, axis=0)
    
    # Final portfolio values
    final_values = portfolio_value[-1, :]
    final_returns_pct = (final_values - 1) * 100
    
    stats = {
        "expected_return": round(final_returns_pct.mean(), 2),
        "std_return": round(final_returns_pct.std(), 2),
        "prob_positive": round((final_returns_pct > 0).mean() * 100, 1),
        "var_95": round(np.percentile(final_returns_pct, 5), 2),
        "var_99": round(np.percentile(final_returns_pct, 1), 2),
        "median_return": round(np.median(final_returns_pct), 2),
    }
    
    return {
        "success": True,
        "portfolio_paths": portfolio_value,
        "stats": stats,
    }