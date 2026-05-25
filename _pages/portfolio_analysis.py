"""
portfolio_analysis.py
---------------------
Trang Portfolio Analysis — pages/portfolio_analysis.py

5 TABS:
    1. Portfolio Builder    — Nhập tay hoặc import danh mục, xem performance
    2. Optimization         — Markowitz Efficient Frontier (Max Sharpe / Min Vol)
    3. Correlation & Risk   — Heatmap tương quan, Contribution to Risk
    4. Backtesting          — Chạy RS Momentum Backtest và so sánh benchmark
    5. Stress Test          — Scenario analysis: COVID crash, rate hike, ...

FINANCIAL LOGIC:
    Portfolio analysis không chỉ là "cổ phiếu nào tốt" mà là
    "TỔ HỢP nào tốt". Một cổ phiếu xấu có thể CẢI THIỆN danh mục
    nếu nó có correlation thấp (diversification benefit).
    → Đây là nền tảng của Modern Portfolio Theory (Markowitz 1952).
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

from utils.data_loader import VIETNAM_STOCKS, load_stock_data, get_closing_prices
from utils.portfolio import (
    calculate_portfolio_stats,
    calculate_correlation_matrix,
    optimize_portfolio,
)
from utils.risk_metrics import calculate_mdd, calculate_var
from utils.backtesting import (
    run_backtest, BacktestConfig,
    walk_forward_analysis,
    compute_monthly_return_heatmap,
    compute_rolling_metrics,
)


# ── Theme ─────────────────────────────────────────────────────
T = {
    "green":  "#3fb950", "red":   "#f85149",
    "blue":   "#58a6ff", "amber": "#d29922",
    "purple": "#bc8cff", "text":  "#e6edf3",
    "muted":  "#8b949e", "border":"#30363d",
    "bg":     "#0d1117", "card":  "#161b22",
}
PLOTLY_TEMPLATE = "plotly_dark"


def _css():
    st.markdown(f"""
    <style>
    html, body, [class*="css"] {{ font-family: 'DM Sans', 'Inter', sans-serif; }}
    .pa-header {{
        background: linear-gradient(135deg, #0d1117 0%, #161b22 60%, #1c2128 100%);
        border: 1px solid {T['border']}; border-radius: 14px;
        padding: 1.8rem 2.4rem; margin-bottom: 1.5rem;
    }}
    .pa-header h1 {{ margin:0; font-size:1.8rem; color:{T['text']}; font-weight:600; }}
    .pa-header p  {{ margin:.3rem 0 0; color:{T['muted']}; font-size:.88rem; }}
    .pa-tag {{
        display:inline-block; font-size:.68rem; font-weight:500;
        background:rgba(88,166,255,.12); border:1px solid rgba(88,166,255,.25);
        color:{T['blue']}; padding:2px 10px; border-radius:20px;
        margin-right:6px; margin-bottom:10px;
    }}
    .sec-title {{
        font-size:.95rem; font-weight:600; color:{T['text']};
        border-left:3px solid {T['blue']}; padding-left:10px;
        margin:1.4rem 0 .9rem;
    }}
    .met-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin:.8rem 0; }}
    .met-card {{ background:{T['card']}; border:1px solid {T['border']}; border-radius:10px; padding:.9rem 1.1rem; }}
    .met-label {{ font-size:.68rem; text-transform:uppercase; letter-spacing:.07em; color:{T['muted']}; margin-bottom:5px; }}
    .met-value {{ font-size:1.4rem; font-weight:600; color:{T['text']}; }}
    .met-value.up   {{ color:{T['green']}; }}
    .met-value.down {{ color:{T['red']}; }}
    .met-value.mid  {{ color:{T['amber']}; }}
    .insight {{
        background:rgba(88,166,255,.06); border:1px solid rgba(88,166,255,.18);
        border-radius:8px; padding:.85rem 1.1rem; margin:.7rem 0;
        font-size:.86rem; color:{T['text']}; line-height:1.6;
    }}
    .insight strong {{ color:{T['blue']}; }}
    .stTabs [data-baseweb="tab-list"] {{
        gap:4px; background:{T['card']}; border-radius:8px;
        padding:4px; border:1px solid {T['border']};
    }}
    .stTabs [data-baseweb="tab"] {{ border-radius:6px; font-size:.84rem; color:{T['muted']}; }}
    .stTabs [aria-selected="true"] {{ background:rgba(88,166,255,.15)!important; color:{T['blue']}!important; }}
    </style>
    """, unsafe_allow_html=True)


def _mc(label, value, cls=""):
    return f"""<div class="met-card">
        <div class="met-label">{label}</div>
        <div class="met-value {cls}">{value}</div>
    </div>"""


# ============================================================
# TAB 1: PORTFOLIO BUILDER
# ============================================================

def _tab_builder(period: str, rf_rate: float):
    st.markdown("""
    <div class="insight">
        <strong>Hướng dẫn:</strong> Chọn cổ phiếu và nhập trọng số (%).
        Tổng phải bằng 100%. Để trống = equal weight tự động.
    </div>""", unsafe_allow_html=True)

    all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]

    col_sel, col_w = st.columns([2, 1])
    with col_sel:
        selected = st.multiselect(
            "Chọn cổ phiếu:",
            options=all_tickers,
            default=["VCB", "HPG", "FPT", "VHM", "GAS"],
            key="pb_tickers",
        )
    with col_w:
        equal_weight = st.checkbox("Equal weight tự động", value=True)

    if not selected:
        st.info("Chọn ít nhất 2 cổ phiếu.")
        return

    # Weight input
    weights_raw = {}
    if not equal_weight:
        st.markdown('<div class="sec-title">Nhập trọng số (%)</div>', unsafe_allow_html=True)
        cols = st.columns(min(len(selected), 5))
        for i, t in enumerate(selected):
            with cols[i % 5]:
                weights_raw[t] = st.number_input(
                    t, min_value=0.0, max_value=100.0,
                    value=round(100.0 / len(selected), 1),
                    step=1.0, key=f"w_{t}",
                )
        total = sum(weights_raw.values())
        if abs(total - 100) > 0.5:
            st.error(f"Tổng trọng số = {total:.1f}% — phải đúng 100%")
            return
        weights = {t: w / 100 for t, w in weights_raw.items()}
    else:
        weights = {t: 1 / len(selected) for t in selected}

    with st.spinner("Đang tính toán..."):
        stock_data = load_stock_data(selected, period=period)
        price_df   = get_closing_prices(stock_data)

    if price_df.empty:
        st.error("Không tải được dữ liệu.")
        return

    stats = calculate_portfolio_stats(price_df, weights, rf_rate)
    if "error" in stats:
        st.error(stats["error"])
        return

    # Metrics row
    def _cls(v, lo, hi):
        return "up" if v >= hi else ("down" if v <= lo else "mid")

    html = '<div class="met-grid">'
    html += _mc("Return/năm", f"{stats['annual_return']:+.1f}%",
                _cls(stats["annual_return"], 0, 15))
    html += _mc("Volatility", f"{stats['annual_vol']:.1f}%",
                _cls(-stats["annual_vol"], -40, -15))
    html += _mc("Sharpe", f"{stats['sharpe']:.2f}",
                _cls(stats["sharpe"], 0, 1))
    html += _mc("Max DD", f"{stats['mdd']:.1f}%",
                _cls(stats["mdd"], -40, -10))
    html += _mc("VaR 95%", f"{stats['var_95']:.2f}%", "down")
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # Portfolio value chart
    port_prices = stats.get("portfolio_prices")
    if port_prices is not None and not port_prices.empty:
        normalized = (port_prices / port_prices.iloc[0]) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=normalized.index, y=normalized.values,
            fill="tozeroy", fillcolor="rgba(88,166,255,0.08)",
            line=dict(color=T["blue"], width=2),
            name="Portfolio",
        ))
        fig.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,0.2)")
        fig.update_layout(
            template=PLOTLY_TEMPLATE, height=320,
            title="Tăng trưởng danh mục (Base = 100)",
            yaxis_title="NAV (Base 100)",
            margin=dict(l=10, r=10, t=45, b=30),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Pie chart weights
    col_p, col_t = st.columns([1, 2])
    with col_p:
        fig_pie = go.Figure(go.Pie(
            labels=list(weights.keys()),
            values=list(weights.values()),
            hole=0.5,
            textinfo="label+percent",
            textfont=dict(size=11),
        ))
        fig_pie.update_layout(
            template=PLOTLY_TEMPLATE, height=260,
            showlegend=False, margin=dict(l=0, r=0, t=20, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_t:
        detail = []
        for t in stats["tickers"]:
            w_pct = stats["weights"].get(t, 0) * 100
            t_data = stock_data.get(t, pd.DataFrame())
            if not t_data.empty and "returns" in t_data.columns:
                r = t_data["returns"].dropna()
                t_ret   = r.mean() * 252 * 100
                t_vol   = r.std() * np.sqrt(252) * 100
                t_sharpe = (t_ret / 100 - rf_rate) / (t_vol / 100) if t_vol > 0 else np.nan
            else:
                t_ret = t_vol = t_sharpe = np.nan
            detail.append({
                "Cổ phiếu": t, "Tỷ trọng %": round(w_pct, 1),
                "Return %": round(t_ret, 1) if not np.isnan(t_ret) else "—",
                "Vol %": round(t_vol, 1) if not np.isnan(t_vol) else "—",
                "Sharpe": round(t_sharpe, 2) if not np.isnan(t_sharpe) else "—",
            })
        st.dataframe(pd.DataFrame(detail), use_container_width=True, hide_index=True)


# ============================================================
# TAB 2: OPTIMIZATION (EFFICIENT FRONTIER)
# ============================================================

def _tab_optimization(period: str, rf_rate: float):
    st.markdown("""
    <div class="insight">
        <strong>Markowitz Optimization:</strong> Tìm bộ trọng số tối ưu trên
        Efficient Frontier. <em>Max Sharpe</em> = tối đa hóa return/risk.
        <em>Min Volatility</em> = tối thiểu hóa rủi ro (phù hợp giai đoạn Bear).
    </div>""", unsafe_allow_html=True)

    all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]
    selected = st.multiselect(
        "Cổ phiếu cho optimization (≥ 4):",
        options=all_tickers,
        default=["VCB", "HPG", "FPT", "VHM", "GAS", "TCB", "SSI"],
        key="opt_tickers",
    )

    if len(selected) < 4:
        st.warning("Cần ít nhất 4 cổ phiếu để chạy optimization.")
        return

    col_obj, col_btn = st.columns([2, 1])
    with col_obj:
        objective = st.selectbox(
            "Mục tiêu tối ưu:",
            ["max_sharpe", "min_volatility"],
            format_func=lambda x: {"max_sharpe": "Tối đa Sharpe Ratio",
                                   "min_volatility": "Tối thiểu Volatility"}[x],
        )

    with col_btn:
        run_opt = st.button("🚀 Chạy Optimization", type="primary")

    if not run_opt:
        return

    with st.spinner("Đang tối ưu hóa danh mục..."):
        stock_data = load_stock_data(selected, period=period)
        price_df   = get_closing_prices(stock_data)

        if price_df.empty or len(price_df.columns) < 4:
            st.error("Không đủ dữ liệu.")
            return

        opt_result = optimize_portfolio(price_df, objective=objective)

    if not opt_result.get("success"):
        st.error(f"Optimization thất bại: {opt_result.get('error')}")
        st.info("Thử thêm cổ phiếu hoặc dùng khoảng thời gian dài hơn.")
        return

    # Results
    col1, col2, col3 = st.columns(3)
    col1.metric("📈 Expected Return", f"{opt_result['expected_return']:.1f}%/năm")
    col2.metric("📊 Volatility", f"{opt_result['volatility']:.1f}%/năm")
    col3.metric("⚡ Sharpe Ratio", f"{opt_result['sharpe']:.3f}")

    # Optimal weights bar chart
    w_df = pd.Series(opt_result["weights"]).sort_values(ascending=False)
    w_df = w_df[w_df > 0.001]

    fig_w = go.Figure(go.Bar(
        x=w_df.index, y=w_df.values * 100,
        marker=dict(
            color=w_df.values * 100,
            colorscale=[[0, T["blue"]], [1, T["green"]]],
            line=dict(width=0),
        ),
        text=(w_df.values * 100).round(1),
        textposition="outside",
        textfont=dict(size=11, family="monospace"),
    ))
    fig_w.update_layout(
        template=PLOTLY_TEMPLATE, height=300,
        title="Trọng số tối ưu (%)",
        yaxis_title="Weight (%)",
        margin=dict(l=10, r=10, t=45, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_w, use_container_width=True)

    # Monte Carlo Efficient Frontier simulation
    st.markdown('<div class="sec-title">Efficient Frontier (Monte Carlo 2000 danh mục)</div>',
                unsafe_allow_html=True)

    n_mc = 2000
    n_assets = len(price_df.columns)
    rets_m   = np.log(price_df / price_df.shift(1)).dropna()
    mean_r   = rets_m.mean() * 252
    cov_r    = rets_m.cov()  * 252

    mc_returns, mc_vols, mc_sharpes = [], [], []
    for _ in range(n_mc):
        w = np.random.dirichlet(np.ones(n_assets))
        r = float(mean_r @ w)
        v = float(np.sqrt(w @ cov_r.values @ w))
        s = (r - rf_rate) / v if v > 0 else 0
        mc_returns.append(r * 100)
        mc_vols.append(v * 100)
        mc_sharpes.append(s)

    fig_ef = go.Figure()
    fig_ef.add_trace(go.Scatter(
        x=mc_vols, y=mc_returns,
        mode="markers",
        marker=dict(size=3, color=mc_sharpes,
                    colorscale=[[0, T["red"]], [0.5, T["amber"]], [1, T["green"]]],
                    opacity=0.5,
                    colorbar=dict(title="Sharpe", thickness=10)),
        name="Random portfolios",
        hovertemplate="Vol: %{x:.1f}%<br>Return: %{y:.1f}%<extra></extra>",
    ))
    # Mark optimal point
    fig_ef.add_trace(go.Scatter(
        x=[opt_result["volatility"]], y=[opt_result["expected_return"]],
        mode="markers+text",
        marker=dict(size=14, color=T["green"], symbol="star",
                    line=dict(color="white", width=1.5)),
        text=["⭐ Optimal"], textposition="top right",
        textfont=dict(color=T["green"], size=11),
        name="Optimal Portfolio",
    ))
    fig_ef.update_layout(
        template=PLOTLY_TEMPLATE, height=420,
        xaxis_title="Volatility (%/năm)", yaxis_title="Return (%/năm)",
        margin=dict(l=10, r=10, t=20, b=50),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_ef, use_container_width=True)


# ============================================================
# TAB 3: CORRELATION & RISK CONTRIBUTION
# ============================================================

def _tab_correlation(period: str):
    st.markdown("""
    <div class="insight">
        <strong>Diversification:</strong> Correlation thấp giữa các cổ phiếu
        = giảm được rủi ro mà không giảm return. Mục tiêu: không quá nhiều
        cổ phiếu cùng ngành (correlation > 0.7).
    </div>""", unsafe_allow_html=True)

    all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]
    selected = st.multiselect(
        "Cổ phiếu:",
        options=all_tickers,
        default=["VCB", "HPG", "FPT", "VHM", "GAS", "SSI", "VNM"],
        key="corr_tickers",
    )
    if len(selected) < 2:
        st.warning("Chọn ít nhất 2 cổ phiếu.")
        return

    with st.spinner("Đang tính..."):
        stock_data = load_stock_data(selected, period=period)
        price_df   = get_closing_prices(stock_data)
        if price_df.empty:
            st.error("Không tải được dữ liệu.")
            return
        corr_matrix = calculate_correlation_matrix(price_df)

    # Correlation heatmap
    fig_corr = px.imshow(
        corr_matrix,
        color_continuous_scale=[[0.0, T["red"]], [0.5, T["card"]], [1.0, T["green"]]],
        zmin=-1, zmax=1,
        text_auto=".2f",
        aspect="auto",
    )
    fig_corr.update_traces(textfont=dict(size=10, family="monospace"))
    fig_corr.update_layout(
        template=PLOTLY_TEMPLATE, height=420,
        title="Correlation Matrix (Log Returns)",
        margin=dict(l=10, r=10, t=45, b=10),
        coloraxis_colorbar=dict(title="ρ", thickness=12),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Risk contribution
    st.markdown('<div class="sec-title">Risk Contribution (Equal Weight Portfolio)</div>',
                unsafe_allow_html=True)

    rets_m  = np.log(price_df / price_df.shift(1)).dropna()
    w       = np.ones(len(price_df.columns)) / len(price_df.columns)
    cov     = rets_m.cov().values * 252
    port_vol = np.sqrt(w @ cov @ w)

    # Marginal contribution to risk = ∂σ/∂w_i = (Σw)_i / σ_p
    mctr = (cov @ w) / port_vol
    ctr  = w * mctr                 # Absolute contribution
    pct_ctr = ctr / port_vol * 100  # % contribution

    risk_df = pd.DataFrame({
        "Cổ phiếu": price_df.columns,
        "Tỷ trọng %": (w * 100).round(1),
        "Risk Contribution %": pct_ctr.round(1),
        "Marginal Risk": mctr.round(4),
    })
    risk_df["Diversification"] = risk_df["Risk Contribution %"] - risk_df["Tỷ trọng %"]

    col_l, col_r = st.columns(2)
    with col_l:
        fig_rc = go.Figure(go.Bar(
            x=risk_df["Cổ phiếu"],
            y=risk_df["Risk Contribution %"],
            marker=dict(color=risk_df["Risk Contribution %"],
                        colorscale=[[0, T["green"]], [1, T["red"]]]),
            text=risk_df["Risk Contribution %"].round(1),
            textposition="outside",
        ))
        fig_rc.add_hline(y=100 / len(selected), line_dash="dot",
                         line_color="rgba(255,255,255,0.3)",
                         annotation_text="Equal contribution")
        fig_rc.update_layout(
            template=PLOTLY_TEMPLATE, height=300,
            title="% Đóng góp vào rủi ro portfolio",
            yaxis_title="%", margin=dict(l=5, r=5, t=45, b=30),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
        )
        st.plotly_chart(fig_rc, use_container_width=True)

    with col_r:
        st.dataframe(
            risk_df.style
            .background_gradient(subset=["Risk Contribution %"], cmap="RdYlGn_r")
            .format({"Tỷ trọng %": "{:.1f}%", "Risk Contribution %": "{:.1f}%",
                     "Marginal Risk": "{:.4f}", "Diversification": "{:+.1f}%"}),
            use_container_width=True, height=280,
        )
        st.caption("Diversification (+) = đóng góp rủi ro ÍT hơn tỷ trọng → tốt cho portfolio")


# ============================================================
# TAB 4: BACKTESTING
# ============================================================

def _tab_backtesting(period: str, rf_rate: float):
    st.markdown("""
    <div class="insight">
        <strong>RS Momentum Strategy:</strong> Mỗi đầu tháng chọn Top-N cổ phiếu
        có RS Score cao nhất, nắm giữ equal weight, tái cơ cấu tháng sau.
        Bao gồm phí giao dịch và slippage thực tế.
    </div>""", unsafe_allow_html=True)

    # Config
    col1, col2, col3 = st.columns(3)
    with col1:
        top_n = st.slider("Top-N cổ phiếu:", 3, 15, 5)
    with col2:
        rebal = st.selectbox("Tần suất tái cơ cấu:",
                             ["ME", "QE"],
                             format_func=lambda x: {"ME": "Hàng tháng", "QE": "Hàng quý"}[x])
    with col3:
        commission = st.slider("Phí GD (basis points):", 10, 50, 25)

    all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]
    universe = st.multiselect(
        "Universe cổ phiếu (để trống = toàn bộ):",
        options=all_tickers, default=[],
        key="bt_universe",
    )
    if not universe:
        universe = all_tickers

    run_bt = st.button("▶️ Chạy Backtest", type="primary")
    if not run_bt:
        return

    cfg = BacktestConfig(
        top_n=top_n, rebal_freq=rebal,
        commission_bps=float(commission), rf_rate=rf_rate,
    )

    with st.spinner(f"Đang chạy backtest {len(universe)} cổ phiếu..."):
        stock_data = load_stock_data(universe, period="2y")
        price_df   = get_closing_prices(stock_data)
        if price_df.empty:
            st.error("Không tải được dữ liệu.")
            return

        result = run_backtest(price_df, config=cfg)

    if "error" in result.metrics:
        st.error(result.metrics["error"])
        return

    m = result.metrics

    # ── Performance summary ──
    html = '<div class="met-grid">'
    html += _mc("CAGR", f"{m.get('cagr', 0):+.1f}%", "up" if m.get("cagr", 0) > 0 else "down")
    html += _mc("Sharpe", f"{m.get('sharpe', 0):.2f}", "up" if m.get("sharpe", 0) > 1 else "mid")
    html += _mc("Max DD", f"{m.get('max_drawdown', 0):.1f}%", "down")
    html += _mc("Calmar", f"{m.get('calmar', 0):.2f}", "up" if m.get("calmar", 0) > 0.5 else "mid")
    if "alpha_%" in m or "alpha" in m:
        alpha_val = m.get("alpha") or m.get("alpha_%", 0)
        html += _mc("Alpha", f"{alpha_val:+.1f}%", "up" if alpha_val > 0 else "down")
    if m.get("monthly_win_rate"):
        html += _mc("Win Rate", f"{m['monthly_win_rate']:.0f}%", "up" if m["monthly_win_rate"] > 55 else "mid")
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # ── NAV Chart ──
    fig_nav = go.Figure()
    nav_norm = (result.portfolio_value / result.portfolio_value.iloc[0]) * 100
    fig_nav.add_trace(go.Scatter(
        x=nav_norm.index, y=nav_norm.values,
        name="RS Strategy", line=dict(color=T["green"], width=2),
    ))
    if not result.benchmark_value.empty:
        b_norm = (result.benchmark_value / result.benchmark_value.iloc[0]) * 100
        fig_nav.add_trace(go.Scatter(
            x=b_norm.index, y=b_norm.values,
            name="Benchmark (Buy&Hold)", line=dict(color=T["blue"], width=1.5, dash="dash"),
        ))
    fig_nav.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,0.15)")
    fig_nav.update_layout(
        template=PLOTLY_TEMPLATE, height=380,
        title="Tăng trưởng danh mục vs Benchmark (Base = 100)",
        yaxis_title="NAV (Base 100)",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=10, r=10, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_nav, use_container_width=True)

    # ── Monthly Return Heatmap ──
    if not result.monthly_returns.empty:
        st.markdown('<div class="sec-title">Monthly Return Heatmap</div>', unsafe_allow_html=True)
        heatmap = compute_monthly_return_heatmap(result.monthly_returns)
        if not heatmap.empty:
            fig_hm = px.imshow(
                heatmap,
                color_continuous_scale=[[0, T["red"]], [0.5, T["card"]], [1, T["green"]]],
                zmin=-15, zmax=15,
                text_auto=".1f",
                aspect="auto",
                labels=dict(color="Return %"),
            )
            fig_hm.update_traces(textfont=dict(size=10))
            fig_hm.update_layout(
                template=PLOTLY_TEMPLATE, height=max(200, len(heatmap) * 40 + 60),
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_hm, use_container_width=True)

    # ── Holdings History ──
    if result.holdings_history:
        st.markdown('<div class="sec-title">Holdings History (5 kỳ gần nhất)</div>',
                    unsafe_allow_html=True)
        recent = result.holdings_history[-5:]
        dates  = result.rebal_dates[-5:] if len(result.rebal_dates) >= 5 else result.rebal_dates
        hold_df = pd.DataFrame(
            recent,
            index=[str(d)[:10] for d in dates],
            columns=[f"#{i+1}" for i in range(top_n)],
        )
        st.dataframe(hold_df, use_container_width=True)


# ============================================================
# TAB 5: STRESS TEST
# ============================================================

def _tab_stress_test(period: str):
    st.markdown("""
    <div class="insight">
        <strong>Stress Testing:</strong> Mô phỏng danh mục hoạt động như thế nào
        trong các kịch bản thị trường cực đoan lịch sử.
        <em>Không predict tương lai — chỉ đo lường độ nhạy cảm.</em>
    </div>""", unsafe_allow_html=True)

    all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]
    selected = st.multiselect(
        "Cổ phiếu:", options=all_tickers,
        default=["VCB", "HPG", "FPT", "VHM", "GAS"],
        key="st_tickers",
    )
    if len(selected) < 2:
        st.warning("Chọn ít nhất 2 cổ phiếu.")
        return

    # Định nghĩa scenarios
    SCENARIOS = {
        "🦠 COVID Crash (Mar 2020)":
            {"shock_return": -35.0, "vol_multiplier": 3.5, "duration_days": 25,
             "description": "Sụt giảm nhanh 35% trong 25 phiên, vol tăng 3.5x"},
        "📈 Rate Hike Cycle (2022)":
            {"shock_return": -25.0, "vol_multiplier": 2.0, "duration_days": 180,
             "description": "FED tăng lãi suất aggressive, thị trường giảm chậm"},
        "🏦 Banking Crisis (-15%)":
            {"shock_return": -15.0, "vol_multiplier": 2.5, "duration_days": 15,
             "description": "Khủng hoảng thanh khoản ngân hàng, panic sell"},
        "⚡ Flash Crash (-10%)":
            {"shock_return": -10.0, "vol_multiplier": 5.0, "duration_days": 3,
             "description": "Cú giảm nhanh trong 3 phiên, phục hồi nhanh"},
        "🌍 Global Recession (-50%)":
            {"shock_return": -50.0, "vol_multiplier": 4.0, "duration_days": 252,
             "description": "Kịch bản suy thoái kéo dài 1 năm"},
    }

    col_s, col_btn = st.columns([3, 1])
    with col_s:
        scenario_name = st.selectbox("Chọn kịch bản:", list(SCENARIOS.keys()))
    with col_btn:
        run_stress = st.button("⚡ Chạy Stress Test")

    sc = SCENARIOS[scenario_name]
    st.markdown(f"""
    <div class="insight">
        📋 <strong>{scenario_name}</strong>: {sc['description']}
    </div>""", unsafe_allow_html=True)

    if not run_stress:
        return

    with st.spinner("Đang mô phỏng..."):
        stock_data = load_stock_data(selected, period="1y")
        price_df   = get_closing_prices(stock_data)
        if price_df.empty:
            st.error("Không tải được dữ liệu.")
            return

        weights = {t: 1 / len(selected) for t in selected}
        base_stats = calculate_portfolio_stats(price_df, weights, 0.045)

    # ── Estimate portfolio impact ──
    shock = sc["shock_return"] / 100
    # Approximate: account for beta and diversification
    rets_m  = np.log(price_df / price_df.shift(1)).dropna()
    w_arr   = np.array([weights.get(t, 0) for t in price_df.columns])
    port_rets = (rets_m * w_arr).sum(axis=1)

    # Simulate stressed portfolio value
    np.random.seed(42)
    n_sims  = 500
    base_vol = port_rets.std()
    stressed_vol = base_vol * sc["vol_multiplier"]
    duration = sc["duration_days"]

    daily_shock = shock / duration  # Distribute shock over duration
    sim_paths   = np.ones((duration + 1, n_sims))
    for d in range(1, duration + 1):
        z = np.random.standard_normal(n_sims)
        daily_ret = daily_shock + stressed_vol * z
        sim_paths[d] = sim_paths[d - 1] * (1 + daily_ret)

    final_rets = (sim_paths[-1] - 1) * 100
    p5  = np.percentile(final_rets, 5)
    p50 = np.percentile(final_rets, 50)
    p95 = np.percentile(final_rets, 95)

    # Metrics
    initial_val = 1_000_000_000  # 1 tỷ
    html = '<div class="met-grid">'
    html += _mc("P50 Impact", f"{p50:+.1f}%", "up" if p50 > 0 else "down")
    html += _mc("P5 (Worst)", f"{p5:+.1f}%", "down")
    html += _mc("P95 (Best)", f"{p95:+.1f}%", "up")
    html += _mc("VND P50", f"{initial_val * (1 + p50/100)/1e9:.2f}B", "mid")
    html += _mc("VND P5", f"{initial_val * (1 + p5/100)/1e9:.2f}B", "down")
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # Simulation chart
    fig_st = go.Figure()
    for i in range(min(100, n_sims)):
        fig_st.add_trace(go.Scatter(
            y=sim_paths[:, i] * 100 - 100,
            mode="lines",
            line=dict(color="rgba(248,81,73,0.08)", width=0.5),
            showlegend=False,
        ))
    # Percentile bands
    p5_path  = np.percentile(sim_paths, 5,  axis=1)
    p50_path = np.percentile(sim_paths, 50, axis=1)
    p95_path = np.percentile(sim_paths, 95, axis=1)
    for band, name, color in [
        (p5_path,  "5th Percentile",  T["red"]),
        (p50_path, "Median",          T["amber"]),
        (p95_path, "95th Percentile", T["green"]),
    ]:
        fig_st.add_trace(go.Scatter(
            y=band * 100 - 100, name=name,
            line=dict(color=color, width=2),
        ))
    fig_st.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    fig_st.update_layout(
        template=PLOTLY_TEMPLATE, height=380,
        title=f"Stress Test: {scenario_name}",
        xaxis_title=f"Phiên giao dịch (trong {duration} phiên)",
        yaxis_title="Portfolio Return (%)",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=10, r=10, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_st, use_container_width=True)

    # Per-stock impact estimate
    st.markdown('<div class="sec-title">Tác động ước tính theo cổ phiếu</div>',
                unsafe_allow_html=True)
    impact_rows = []
    for t in selected:
        df_t = stock_data.get(t, pd.DataFrame())
        if df_t.empty or "returns" not in df_t.columns:
            continue
        r = df_t["returns"].dropna()
        # Simple beta approximation using vol ratio
        t_vol = r.std()
        implied_beta = (t_vol / base_vol) if base_vol > 0 else 1.0
        t_impact = shock * implied_beta * 100
        impact_rows.append({
            "Cổ phiếu": t,
            "Vol (%/ngày)": round(t_vol * 100, 2),
            "Implied Beta": round(implied_beta, 2),
            "Ước tính impact %": round(t_impact, 1),
            "Giá trị mất (triệu VND)": round(
                abs(t_impact / 100) * initial_val / len(selected) / 1e6, 1
            ),
        })
    if impact_rows:
        impact_df = pd.DataFrame(impact_rows).sort_values("Ước tính impact %")
        st.dataframe(
            impact_df.style.background_gradient(
                subset=["Ước tính impact %"], cmap="RdYlGn"
            ).format({
                "Vol (%/ngày)": "{:.2f}%",
                "Implied Beta": "{:.2f}",
                "Ước tính impact %": "{:+.1f}%",
                "Giá trị mất (triệu VND)": "{:.1f}",
            }),
            use_container_width=True, hide_index=True,
        )


# ============================================================
# ENTRY POINT
# ============================================================

def show_portfolio_analysis():
    _css()

    st.markdown("""
    <div class="pa-header">
        <div style="margin-bottom:10px;">
            <span class="pa-tag">MARKOWITZ</span>
            <span class="pa-tag">EFFICIENT FRONTIER</span>
            <span class="pa-tag">BACKTESTING</span>
            <span class="pa-tag">STRESS TEST</span>
        </div>
        <h1>💼 Portfolio Analysis</h1>
        <p>Tối ưu danh mục · Phân tích tương quan · Backtesting chiến lược · Stress testing</p>
    </div>""", unsafe_allow_html=True)

    period  = st.session_state.get("period",  "1y")
    rf_rate = st.session_state.get("rf_rate", 0.045)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏗️ Portfolio Builder",
        "⚡ Optimization",
        "🔗 Correlation & Risk",
        "📈 Backtesting",
        "🔥 Stress Test",
    ])

    with tab1:
        try:
            _tab_builder(period, rf_rate)
        except Exception as e:
            st.error(f"Lỗi Portfolio Builder: {e}")
            st.exception(e)

    with tab2:
        try:
            _tab_optimization(period, rf_rate)
        except Exception as e:
            st.error(f"Lỗi Optimization: {e}")
            st.exception(e)

    with tab3:
        try:
            _tab_correlation(period)
        except Exception as e:
            st.error(f"Lỗi Correlation: {e}")
            st.exception(e)

    with tab4:
        try:
            _tab_backtesting(period, rf_rate)
        except Exception as e:
            st.error(f"Lỗi Backtesting: {e}")
            st.exception(e)

    with tab5:
        try:
            _tab_stress_test(period)
        except Exception as e:
            st.error(f"Lỗi Stress Test: {e}")
            st.exception(e)

    st.markdown("""
    <div style="text-align:center;color:#8b949e;font-size:.7rem;
                padding:1.5rem 0 .5rem;border-top:1px solid #30363d;margin-top:2rem;">
        ⚠️ Mọi kết quả đều dựa trên dữ liệu lịch sử.
        Không phải tư vấn đầu tư. Quá khứ không đảm bảo tương lai.
    </div>""", unsafe_allow_html=True)