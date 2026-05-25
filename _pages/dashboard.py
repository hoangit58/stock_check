"""
dashboard.py
------------
Trang chính: RS Ranking và Heatmap tổng quan.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from utils.data_loader import (
    VIETNAM_STOCKS, load_stock_data, load_market_index, get_closing_prices
)
from utils.ranking import calculate_composite_rs_score, calculate_sector_strength


def show_dashboard():
    """Hiển thị trang Dashboard chính."""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0; font-size:2rem;">📈 Stock Strength Analyzer</h1>
        <p style="margin:0.5rem 0 0; opacity:0.8;">
            Relative Strength Ranking — Vietnam Market
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Lấy settings từ sidebar
    period = st.session_state.get("period", "1y")
    
    # ============================================================
    # CHỌN NGÀNH VÀ CỔ PHIẾU
    # ============================================================
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_sector = st.selectbox(
            "🏭 Chọn ngành:",
            options=["Tất cả ngành"] + list(VIETNAM_STOCKS.keys()),
        )
    
    with col2:
        if selected_sector == "Tất cả ngành":
            all_tickers = [t for tickers in VIETNAM_STOCKS.values() for t in tickers]
        else:
            all_tickers = VIETNAM_STOCKS[selected_sector]
        
        selected_tickers = st.multiselect(
            "📌 Chọn cổ phiếu (bỏ trống = tất cả):",
            options=all_tickers,
            default=[],
        )
        
        if not selected_tickers:
            selected_tickers = all_tickers
    
    # ============================================================
    # TẢI DỮ LIỆU
    # ============================================================
    with st.spinner("⏳ Đang tải dữ liệu..."):
        stock_data = load_stock_data(selected_tickers, period=period)
    
    if not stock_data:
        st.error("❌ Không tải được dữ liệu. Kiểm tra kết nối internet.")
        return
    
    available_tickers = list(stock_data.keys())
    st.success(f"✅ Tải thành công {len(available_tickers)}/{len(selected_tickers)} cổ phiếu")
    
    # ============================================================
    # TÍNH RS SCORE
    # ============================================================
    with st.spinner("⚙️ Đang tính RS Score..."):
        rs_df = calculate_composite_rs_score(stock_data, available_tickers)
    
    if rs_df.empty:
        st.error("Không đủ dữ liệu để tính RS Score.")
        return
    
    # ============================================================
    # SUMMARY METRICS (4 ô thống kê nhanh)
    # ============================================================
    st.markdown("### 📊 Tổng quan thị trường")
    m1, m2, m3, m4 = st.columns(4)
    
    with m1:
        avg_score = rs_df["rs_score"].mean()
        st.metric("RS Score TB", f"{avg_score:.1f}", 
                  delta="Trung bình toàn nhóm")
    
    with m2:
        top_stock = rs_df.index[0]
        top_score = rs_df["rs_score"].iloc[0]
        st.metric("🥇 Cổ phiếu mạnh nhất", top_stock, 
                  delta=f"Score: {top_score:.1f}")
    
    with m3:
        mom_avg = rs_df["mom_composite"].mean() if "mom_composite" in rs_df else 0
        st.metric("📈 Momentum TB (12M)", f"{mom_avg:.1f}%")
    
    with m4:
        positive_pct = (rs_df["mom_composite"] > 0).mean() * 100 if "mom_composite" in rs_df else 0
        st.metric("✅ Cổ phiếu tăng", f"{positive_pct:.0f}%", 
                  delta=f"trên {len(rs_df)} cổ phiếu")
    
    st.divider()
    
    # ============================================================
    # RS RANKING TABLE
    # ============================================================
    st.markdown("### 🏆 Bảng xếp hạng RS Score")
    
    # Chuẩn bị bảng hiển thị
    display_cols = {
        "rank": "Hạng",
        "rs_score": "RS Score",
        "momentum_score": "Momentum",
        "risk_score": "Risk-Adj",
        "liquidity_score": "Liquidity",
        "mom_composite": "Momentum %",
        "annual_return": "Return/năm %",
        "sharpe": "Sharpe",
        "annual_vol": "Vol %",
    }
    
    cols_to_show = [c for c in display_cols.keys() if c in rs_df.columns]
    display_df = rs_df[cols_to_show].copy()
    display_df.columns = [display_cols[c] for c in cols_to_show]
    
    # Color formatting
    def color_rs_score(val):
        """Tô màu theo RS Score."""
        try:
            v = float(val)
            if v >= 70:
                return "background-color: #d4edda; color: #155724"
            elif v >= 40:
                return "background-color: #fff3cd; color: #856404"
            else:
                return "background-color: #f8d7da; color: #721c24"
        except:
            return ""
    
    styled_df = display_df.style.applymap(
        color_rs_score, subset=["RS Score"]
    ).format(precision=1)
    
    st.dataframe(styled_df, use_container_width=True, height=400)
    
    # ============================================================
    # RS SCORE BAR CHART
    # ============================================================
    st.markdown("### 📊 RS Score — Biểu đồ cột")
    
    fig = px.bar(
        rs_df.reset_index(),
        x="ticker",
        y="rs_score",
        color="rs_score",
        color_continuous_scale=["#ff4444", "#ff8800", "#00c851"],
        range_color=[0, 100],
        title="Relative Strength Score theo cổ phiếu",
        labels={"ticker": "Cổ phiếu", "rs_score": "RS Score"},
    )
    fig.add_hline(y=50, line_dash="dash", line_color="gray",
                  annotation_text="Ngưỡng trung bình (50)")
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # ============================================================
    # SECTOR HEATMAP (nếu xem tất cả ngành)
    # ============================================================
    if selected_sector == "Tất cả ngành":
        st.markdown("### 🌡️ Heatmap sức mạnh ngành")
        
        sector_df = calculate_sector_strength(stock_data, VIETNAM_STOCKS)
        
        if not sector_df.empty:
            fig_heat = px.bar(
                sector_df,
                x="avg_rs_score",
                y="sector",
                orientation="h",
                color="avg_rs_score",
                color_continuous_scale=["#ff4444", "#ff8800", "#00c851"],
                range_color=[0, 100],
                title="Sức mạnh theo ngành (RS Score trung bình)",
                labels={"avg_rs_score": "RS Score TB", "sector": "Ngành"},
                text="top_stock",
            )
            fig_heat.update_layout(height=400, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_heat, use_container_width=True)