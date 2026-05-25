"""
risk_analysis.py
----------------
Trang phân tích rủi ro: MDD, VaR, GARCH, Monte Carlo.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from utils.data_loader import VIETNAM_STOCKS, load_stock_data
from utils.risk_metrics import calculate_mdd, calculate_var, calculate_rolling_volatility
from utils.garch_model import test_arch_effect, fit_garch, forecast_garch_volatility
from utils.monte_carlo import run_monte_carlo


def show_risk_analysis():
    st.title("⚠️ Risk Analysis")
    st.markdown("*Phân tích rủi ro chuyên sâu: MDD, VaR, GARCH, Monte Carlo*")
    
    # Chọn cổ phiếu
    all_tickers = [t for tickers in VIETNAM_STOCKS.values() for t in tickers]
    ticker = st.selectbox("Chọn cổ phiếu:", all_tickers, index=0)
    period = st.session_state.get("period", "1y")
    
    with st.spinner("Đang tải dữ liệu..."):
        stock_data = load_stock_data([ticker], period=period)
    
    if ticker not in stock_data:
        st.error(f"Không tải được dữ liệu cho {ticker}")
        return
    
    df = stock_data[ticker]
    returns = df["returns"]
    prices = df["close"]
    
    # ============================================================
    # TAB LAYOUT
    # ============================================================
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📉 MDD Analysis", "📊 VaR", "🔮 GARCH Volatility", "🎲 Monte Carlo"]
    )
    
    # ============================================================
    # TAB 1: MDD
    # ============================================================
    with tab1:
        st.markdown("### Maximum Drawdown Analysis")
        
        mdd_result = calculate_mdd(prices)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📉 Max Drawdown", f"{mdd_result['mdd']:.1f}%")
        col2.metric("🏔️ Peak Date", str(mdd_result.get("peak_date", "N/A"))[:10])
        col3.metric("🕳️ Trough Date", str(mdd_result.get("trough_date", "N/A"))[:10])
        col4.metric("⏱️ Duration", f"{mdd_result.get('duration_days', 'N/A')} ngày")
        
        # Underwater Chart
        drawdown_series = mdd_result.get("drawdown_series", pd.Series())
        if not drawdown_series.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=drawdown_series.index,
                y=drawdown_series.values,
                fill="tozeroy",
                fillcolor="rgba(255,68,68,0.3)",
                line=dict(color="#ff4444"),
                name="Drawdown %",
            ))
            fig.add_hline(y=mdd_result["mdd"], line_dash="dash",
                         line_color="darkred",
                         annotation_text=f"MDD: {mdd_result['mdd']:.1f}%")
            fig.update_layout(
                title=f"{ticker} — Underwater Chart (Drawdown)",
                yaxis_title="Drawdown (%)",
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # ============================================================
    # TAB 2: VaR
    # ============================================================
    with tab2:
        st.markdown("### Value at Risk (VaR)")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            var_95 = calculate_var(returns, confidence=0.95)
            var_99 = calculate_var(returns, confidence=0.99)
            
            st.metric("VaR 95% (1 ngày)", f"{var_95['var_1d']:.2f}%")
            st.metric("VaR 99% (1 ngày)", f"{var_99['var_1d']:.2f}%")
            st.metric("CVaR/ES 95%", f"{var_95['cvar_1d']:.2f}%")
            
            st.info(var_95["interpretation"])
        
        with col_b:
            # Histogram returns với VaR lines
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=returns.dropna() * 100,
                nbinsx=50,
                name="Daily Returns",
                marker_color="steelblue",
                opacity=0.7,
            ))
            fig_hist.add_vline(x=var_95["var_1d"], line_color="orange",
                              line_dash="dash", annotation_text="VaR 95%")
            fig_hist.add_vline(x=var_99["var_1d"], line_color="red",
                              line_dash="dash", annotation_text="VaR 99%")
            fig_hist.update_layout(
                title="Phân phối Returns hàng ngày",
                xaxis_title="Return (%)",
                height=300,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
    
    # ============================================================
    # TAB 3: GARCH
    # ============================================================
    with tab3:
        st.markdown("### GARCH Volatility Forecast")
        
        # ARCH Test
        arch_result = test_arch_effect(returns)
        if arch_result.get("has_arch_effect"):
            st.success(f"✅ {arch_result['interpretation']} (p-value: {arch_result['p_value']})")
        else:
            st.info(f"ℹ️ {arch_result.get('interpretation', 'Không rõ')} (p-value: {arch_result.get('p_value', 'N/A')})")
        
        horizon = st.slider("Số phiên dự báo:", 10, 60, 30)
        
        with st.spinner("Đang fit GARCH model..."):
            garch_result = fit_garch(returns)
            forecast_result = forecast_garch_volatility(returns, horizon=horizon)
        
        if garch_result["success"]:
            p = garch_result["params"]
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("ω (Omega)", f"{p['omega']:.6f}")
            col2.metric("α (ARCH)", f"{p['alpha']:.4f}")
            col3.metric("β (GARCH)", f"{p['beta']:.4f}")
            col4.metric("α+β (Persistence)", f"{p['persistence']:.4f}")
            
            if p["persistence"] > 0.95:
                st.warning("⚠️ Persistence > 0.95: Volatility rất persistent — cần thời gian dài để hồi về trung bình.")
        
        if forecast_result.get("success"):
            forecast_vol = forecast_result["forecast_vol"]
            
            fig_garch = go.Figure()
            
            # Historical conditional volatility
            if garch_result.get("conditional_vol") is not None:
                hist_vol = garch_result["conditional_vol"]
                fig_garch.add_trace(go.Scatter(
                    x=hist_vol.index, y=hist_vol.values * 100,
                    name="Historical Conditional Vol",
                    line=dict(color="steelblue"),
                ))
            
            # Forecast
            fig_garch.add_trace(go.Scatter(
                x=forecast_vol.index, y=forecast_vol.values * 100,
                name=f"Forecast ({horizon} phiên)",
                line=dict(color="orange", dash="dash"),
                mode="lines+markers",
            ))
            
            fig_garch.update_layout(
                title=f"{ticker} — GARCH(1,1) Volatility Forecast (Annualized %)",
                yaxis_title="Volatility (%/năm)",
                height=400,
            )
            st.plotly_chart(fig_garch, use_container_width=True)
    
    # ============================================================
    # TAB 4: Monte Carlo
    # ============================================================
    with tab4:
        st.markdown("### Monte Carlo Simulation")
        
        col_a, col_b = st.columns([1, 2])
        with col_a:
            num_sims = st.slider("Số simulations:", 100, 1000, 500, step=100)
            forecast_days = st.slider("Số phiên dự báo:", 30, 504, 252)
        
        with st.spinner(f"Đang chạy {num_sims} simulations..."):
            mc_result = run_monte_carlo(prices, num_simulations=num_sims,
                                        forecast_days=forecast_days)
        
        if mc_result["success"]:
            stats = mc_result["stats"]
            
            # Stats metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Giá kỳ vọng", f"{stats['expected_price']:,.0f}")
            c2.metric("Return kỳ vọng", f"{stats['expected_return']:.1f}%")
            c3.metric("Xác suất tăng", f"{stats['prob_positive']:.0f}%")
            c4.metric("VaR 95%", f"{stats['var_95']:.1f}%")
            
            # Monte Carlo Chart
            sim_df = mc_result["sim_df"]
            ci = mc_result["ci_bands"]
            
            fig_mc = go.Figure()
            
            # Vẽ một số paths mẫu (không vẽ hết để không chậm)
            sample_paths = min(50, num_sims)
            for i in range(sample_paths):
                fig_mc.add_trace(go.Scatter(
                    y=sim_df[i],
                    mode="lines",
                    line=dict(color="rgba(100,149,237,0.1)", width=0.5),
                    showlegend=False,
                ))
            
            # Confidence bands
            fig_mc.add_trace(go.Scatter(y=ci["p95"], name="95th percentile",
                                         line=dict(color="green", dash="dash")))
            fig_mc.add_trace(go.Scatter(y=ci["p50"], name="Median",
                                         line=dict(color="blue", width=2)))
            fig_mc.add_trace(go.Scatter(y=ci["p5"], name="5th percentile",
                                         line=dict(color="red", dash="dash")))
            
            # Giá hiện tại
            fig_mc.add_hline(y=stats["current_price"], line_color="white",
                            line_dash="dot", annotation_text="Giá hiện tại")
            
            fig_mc.update_layout(
                title=f"{ticker} — Monte Carlo Simulation ({num_sims} paths, {forecast_days} phiên)",
                yaxis_title="Giá (VND)",
                xaxis_title="Phiên giao dịch",
                height=500,
            )
            st.plotly_chart(fig_mc, use_container_width=True)
            
            # Scenario table
            st.markdown("#### 📋 Các kịch bản")
            scenarios = pd.DataFrame({
                "Kịch bản": ["🐂 Bull (75th %ile)", "📊 Base (Median)", "🐻 Bear (25th %ile)"],
                "Giá kỳ vọng": [stats["bull_case_price"], stats["base_case_price"], stats["bear_case_price"]],
                "Return (%)": [
                    (stats["bull_case_price"] / stats["current_price"] - 1) * 100,
                    (stats["base_case_price"] / stats["current_price"] - 1) * 100,
                    (stats["bear_case_price"] / stats["current_price"] - 1) * 100,
                ],
            })
            st.dataframe(scenarios.style.format({"Giá kỳ vọng": "{:,.0f}", "Return (%)": "{:.1f}%"}),
                        use_container_width=True)