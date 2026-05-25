"""
sector_analysis.py
------------------
Trang phân tích ngành (Sector Analysis) — pages/sector_analysis.py

TÍNH NĂNG:
    1. Sector Overview       — Bảng xếp hạng ngành theo RS Score trung bình
    2. Sector Heatmap        — Heatmap trực quan mạnh/yếu theo màu sắc
    3. Stock Comparison      — So sánh cổ phiếu trong cùng ngành
    4. Sector Rotation       — Xu hướng thay đổi sức mạnh ngành theo thời gian
    5. Best-in-Class Picker  — Chọn cổ phiếu đại diện tốt nhất mỗi ngành
    6. Intra-Sector Heatmap  — Heatmap các cổ phiếu trong một ngành cụ thể
    7. Return Distribution   — Phân phối lợi nhuận so sánh giữa ngành

FINANCIAL INTUITION:
    Sector rotation là một trong những chiến lược đầu tư hiệu quả nhất:
    - Theo chu kỳ kinh tế, tiền chảy vào/ra các ngành theo thứ tự nhất định.
    - Ngành đang "nóng" (momentum cao + RS Score cao) thường tiếp tục tốt
      trong 3-6 tháng tiếp theo.
    - So sánh trong ngành giúp tìm "best-in-class": cổ phiếu mạnh nhất
      trong ngành đang mạnh — đây là mục tiêu tối ưu nhất.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

from utils.data_loader import (
    VIETNAM_STOCKS,
    load_stock_data,
    get_closing_prices,
    get_returns_matrix,
)
from utils.ranking import (
    calculate_composite_rs_score,
    calculate_sector_strength,
    calculate_momentum_score,
    calculate_risk_adjusted_score,
)
from utils.risk_metrics import calculate_mdd, calculate_rolling_volatility
from utils.indicators import calculate_all_indicators


# ============================================================
# THEME & CSS
# ============================================================

THEME = {
    "green":       "#3fb950",
    "green_dim":   "#238636",
    "amber":       "#d29922",
    "red":         "#f85149",
    "blue":        "#58a6ff",
    "purple":      "#bc8cff",
    "text":        "#e6edf3",
    "text_muted":  "#8b949e",
    "border":      "#30363d",
    "bg":          "#0d1117",
    "bg_card":     "#161b22",
    "bg_card2":    "#1c2128",
}

SECTOR_COLORS = {
    "Ngân hàng":        "#58a6ff",
    "Bất động sản":     "#bc8cff",
    "Chứng khoán":      "#3fb950",
    "Thép":             "#f0883e",
    "Dầu khí":          "#d29922",
    "Hàng tiêu dùng":   "#ff7b72",
    "Công nghệ":        "#79c0ff",
    "Điện":             "#56d364",
    "Vận tải":          "#ffa657",
    "Y tế - Dược":      "#f778ba",
}

PLOTLY_TEMPLATE = "plotly_dark"


def _inject_css():
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'DM Sans', sans-serif;
        }}

        /* ── Page header ── */
        .sa-header {{
            background: linear-gradient(160deg, #0d1117 0%, #161b22 60%, #1c2128 100%);
            border: 1px solid {THEME['border']};
            border-radius: 14px;
            padding: 2rem 2.5rem;
            margin-bottom: 1.5rem;
            position: relative;
            overflow: hidden;
        }}
        .sa-header::after {{
            content: '';
            position: absolute;
            bottom: -60px; right: -60px;
            width: 240px; height: 240px;
            background: radial-gradient(circle, rgba(188,140,255,0.07) 0%, transparent 70%);
            border-radius: 50%;
        }}
        .sa-header h1 {{
            margin: 0 0 0.3rem;
            font-size: 1.85rem;
            font-weight: 600;
            color: {THEME['text']};
            letter-spacing: -0.5px;
        }}
        .sa-header p {{
            margin: 0;
            color: {THEME['text_muted']};
            font-size: 0.88rem;
        }}
        .sa-tag {{
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 500;
            font-family: 'DM Mono', monospace;
            letter-spacing: 0.06em;
            background: rgba(188,140,255,0.12);
            border: 1px solid rgba(188,140,255,0.25);
            color: {THEME['purple']};
            padding: 2px 10px;
            border-radius: 20px;
            margin-right: 6px;
            margin-bottom: 10px;
        }}

        /* ── Section titles ── */
        .sec-title {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {THEME['text']};
            border-left: 3px solid {THEME['purple']};
            padding-left: 11px;
            margin: 1.5rem 0 0.9rem;
            letter-spacing: 0.1px;
        }}

        /* ── Metric grid ── */
        .met-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 10px;
            margin: 0.8rem 0 1.2rem;
        }}
        .met-card {{
            background: {THEME['bg_card']};
            border: 1px solid {THEME['border']};
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
        }}
        .met-label {{
            font-size: 0.68rem;
            font-family: 'DM Mono', monospace;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {THEME['text_muted']};
            margin-bottom: 5px;
        }}
        .met-value {{
            font-size: 1.45rem;
            font-weight: 600;
            font-family: 'DM Mono', monospace;
            color: {THEME['text']};
            line-height: 1;
        }}
        .met-value.up   {{ color: {THEME['green']}; }}
        .met-value.down {{ color: {THEME['red']}; }}
        .met-value.mid  {{ color: {THEME['amber']}; }}
        .met-sub {{
            font-size: 0.7rem;
            color: {THEME['text_muted']};
            margin-top: 3px;
        }}

        /* ── Insight box ── */
        .insight {{
            background: rgba(188,140,255,0.06);
            border: 1px solid rgba(188,140,255,0.18);
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin: 0.8rem 0;
            font-size: 0.86rem;
            color: {THEME['text']};
            line-height: 1.6;
        }}
        .insight strong {{ color: {THEME['purple']}; }}

        /* ── Best-in-class card ── */
        .bic-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
            gap: 10px;
            margin: 0.8rem 0;
        }}
        .bic-card {{
            background: {THEME['bg_card']};
            border: 1px solid {THEME['border']};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            transition: border-color 0.18s;
        }}
        .bic-card:hover {{ border-color: {THEME['purple']}; }}
        .bic-sector {{
            font-size: 0.68rem;
            color: {THEME['text_muted']};
            margin-bottom: 4px;
            font-family: 'DM Mono', monospace;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .bic-ticker {{
            font-size: 1.3rem;
            font-weight: 600;
            font-family: 'DM Mono', monospace;
            color: {THEME['text']};
            margin-bottom: 3px;
        }}
        .bic-score {{
            font-size: 0.75rem;
            color: {THEME['text_muted']};
        }}
        .bic-score span {{
            font-weight: 600;
            font-family: 'DM Mono', monospace;
        }}

        /* ── Rotation strip ── */
        .rot-strip {{
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
            margin: 0.5rem 0 1rem;
        }}
        .rot-pill {{
            font-size: 0.75rem;
            font-family: 'DM Mono', monospace;
            padding: 4px 11px;
            border-radius: 99px;
            border: 1px solid;
            font-weight: 500;
        }}

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 4px;
            background: {THEME['bg_card']};
            border-radius: 8px;
            padding: 4px;
            border: 1px solid {THEME['border']};
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 6px;
            font-size: 0.84rem;
            color: {THEME['text_muted']};
            padding: 6px 14px;
        }}
        .stTabs [aria-selected="true"] {{
            background: rgba(188,140,255,0.15) !important;
            color: {THEME['purple']} !important;
        }}

        /* ── Disclaimer ── */
        .disclaimer {{
            text-align: center;
            color: {THEME['text_muted']};
            font-size: 0.7rem;
            padding: 1.5rem 0 0.5rem;
            border-top: 1px solid {THEME['border']};
            margin-top: 2rem;
        }}
    </style>
    """, unsafe_allow_html=True)


# ============================================================
# HELPER: Render metric card
# ============================================================

def _mc(label: str, value: str, sub: str = "", cls: str = "") -> str:
    return f"""
    <div class="met-card">
        <div class="met-label">{label}</div>
        <div class="met-value {cls}">{value}</div>
        {"" if not sub else f'<div class="met-sub">{sub}</div>'}
    </div>"""


def _color_score(score: float) -> str:
    """Trả về CSS class dựa trên RS Score."""
    if score >= 65:
        return "up"
    elif score >= 40:
        return "mid"
    return "down"


# ============================================================
# TAB 1 — SECTOR OVERVIEW (Bảng xếp hạng + Heatmap tổng)
# ============================================================

def _render_sector_overview(all_stock_data: Dict, period: str):
    """
    Hiển thị bảng xếp hạng ngành và heatmap tổng quan.

    WHY: Góc nhìn "từ trên xuống" (top-down) — biết ngành nào
         đang dẫn dắt thị trường trước, rồi mới zoom vào cổ phiếu.
         Đây là cách tiếp cận của fund manager chuyên nghiệp.
    """
    st.markdown('<div class="sec-title">Tổng quan sức mạnh ngành</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        <strong>Sector Rotation:</strong> Tiền tổ chức luân chuyển giữa các ngành
        theo chu kỳ kinh tế. Ngành có RS Score cao → đang được dòng tiền ưu tiên.
        Chọn cổ phiếu trong ngành mạnh nhất = tăng xác suất thắng.
    </div>
    """, unsafe_allow_html=True)

    # ── Tính sector strength ──
    with st.spinner("Đang tính RS Score các ngành..."):
        sector_df = calculate_sector_strength(all_stock_data, VIETNAM_STOCKS)

    if sector_df.empty:
        st.error("Không đủ dữ liệu để xếp hạng ngành.")
        return

    n_sectors = len(sector_df)
    top_sector = sector_df.iloc[0]["sector"]
    top_score = sector_df.iloc[0]["avg_rs_score"]
    bot_sector = sector_df.iloc[-1]["sector"]
    bot_score = sector_df.iloc[-1]["avg_rs_score"]
    avg_score = sector_df["avg_rs_score"].mean()

    # ── Summary metrics ──
    html = '<div class="met-grid">'
    html += _mc("Ngành mạnh nhất", top_sector.split(" ")[0],
                sub=f"RS Score {top_score:.1f}", cls="up")
    html += _mc("Ngành yếu nhất", bot_sector.split(" ")[0],
                sub=f"RS Score {bot_score:.1f}", cls="down")
    html += _mc("RS Score TB", f"{avg_score:.1f}",
                sub="Toàn thị trường", cls=_color_score(avg_score))
    html += _mc("Số ngành theo dõi", str(n_sectors), sub="HOSE + HNX")
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # ── Hai cột: Bảng + Horizontal bar ──
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="sec-title">Bảng xếp hạng ngành</div>',
                    unsafe_allow_html=True)

        # Chuẩn bị bảng
        display = sector_df[["sector_rank", "sector", "avg_rs_score",
                              "avg_momentum", "num_stocks", "top_stock"]].copy()
        display.columns = ["Hạng", "Ngành", "RS Score TB",
                           "Momentum %", "Số CP", "Best Stock"]
        display["RS Score TB"] = display["RS Score TB"].round(1)
        display["Momentum %"] = display["Momentum %"].round(2)

        def _style_row(row):
            score = row["RS Score TB"]
            if score >= 65:
                return [""] * len(row._fields if hasattr(row, "_fields") else row.index)
            return [""] * len(row.index)

        styled = (
            display.style
            .background_gradient(
                subset=["RS Score TB"],
                cmap="RdYlGn",
                vmin=0, vmax=100,
            )
            .background_gradient(
                subset=["Momentum %"],
                cmap="RdYlGn",
                vmin=-15, vmax=30,
            )
            .format({
                "RS Score TB": "{:.1f}",
                "Momentum %": "{:+.2f}%",
            })
        )
        st.dataframe(styled, use_container_width=True,
                     height=min(420, n_sectors * 38 + 40))

    with col_right:
        st.markdown('<div class="sec-title">RS Score — So sánh trực quan</div>',
                    unsafe_allow_html=True)

        # Màu từng ngành
        colors = [SECTOR_COLORS.get(s, THEME["blue"])
                  for s in sector_df["sector"]]

        fig_bar = go.Figure(go.Bar(
            x=sector_df["avg_rs_score"],
            y=sector_df["sector"],
            orientation="h",
            marker=dict(
                color=sector_df["avg_rs_score"],
                colorscale=[
                    [0.0, "#f85149"],
                    [0.4, "#d29922"],
                    [0.65, "#3fb950"],
                    [1.0, "#58a6ff"],
                ],
                cmin=0, cmax=100,
                line=dict(width=0),
            ),
            text=sector_df["avg_rs_score"].round(1),
            textposition="outside",
            textfont=dict(family="DM Mono", size=11, color=THEME["text"]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "RS Score: <b>%{x:.1f}</b><br>"
                "<extra></extra>"
            ),
        ))
        fig_bar.add_vline(x=50, line_dash="dot",
                          line_color="rgba(255,255,255,0.2)",
                          annotation_text="Trung lập",
                          annotation_font=dict(size=10))
        fig_bar.update_layout(
            template=PLOTLY_TEMPLATE,
            yaxis=dict(categoryorder="total ascending",
                       tickfont=dict(family="DM Sans", size=12)),
            xaxis=dict(title="RS Score", range=[0, 115]),
            height=max(360, n_sectors * 38 + 60),
            margin=dict(l=0, r=60, t=20, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Sector Heatmap (treemap style) ──
    st.markdown('<div class="sec-title">Heatmap ngành — Kích thước theo số cổ phiếu</div>',
                unsafe_allow_html=True)

    # Treemap: kích thước = số cổ phiếu, màu = RS Score
    fig_tree = px.treemap(
        sector_df,
        path=["sector"],
        values="num_stocks",
        color="avg_rs_score",
        color_continuous_scale=[
            [0.0, "#7f1d1d"],
            [0.35, "#f85149"],
            [0.5,  "#d29922"],
            [0.65, "#3fb950"],
            [1.0,  "#58a6ff"],
        ],
        range_color=[0, 100],
        custom_data=["avg_rs_score", "top_stock", "avg_momentum"],
    )
    fig_tree.update_traces(
        hovertemplate=(
            "<b>%{label}</b><br>"
            "RS Score: <b>%{customdata[0]:.1f}</b><br>"
            "Best stock: <b>%{customdata[1]}</b><br>"
            "Momentum: <b>%{customdata[2]:+.1f}%</b><br>"
            "<extra></extra>"
        ),
        textfont=dict(family="DM Sans", size=13),
        texttemplate="<b>%{label}</b><br>%{customdata[0]:.0f}",
    )
    fig_tree.update_layout(
        template=PLOTLY_TEMPLATE,
        height=380,
        margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(
            title=dict(text="RS Score", font=dict(size=11)),
            thickness=12, len=0.8,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_tree, use_container_width=True)


# ============================================================
# TAB 2 — INTRA-SECTOR COMPARISON (So sánh trong ngành)
# ============================================================

def _render_intra_sector(all_stock_data: Dict, period: str):
    """
    So sánh chi tiết các cổ phiếu trong một ngành cụ thể.

    WHY: Sau khi biết ngành nào mạnh (tab 1), bước tiếp theo
         là tìm cổ phiếu tốt nhất trong ngành đó.
         "Best-in-class" = ngành mạnh + cổ phiếu mạnh nhất trong ngành.
    """
    st.markdown('<div class="sec-title">Chọn ngành để phân tích sâu</div>',
                unsafe_allow_html=True)

    col_sel, col_period = st.columns([2, 1])
    with col_sel:
        sector = st.selectbox(
            "Ngành:",
            options=list(VIETNAM_STOCKS.keys()),
            key="intra_sector_select",
        )
    with col_period:
        show_chart = st.selectbox(
            "Chỉ số chính:",
            ["RS Score", "Momentum 12M", "Sharpe Ratio", "Volatility"],
            key="intra_main_metric",
        )

    tickers = VIETNAM_STOCKS[sector]
    sector_data = {t: all_stock_data[t]
                   for t in tickers if t in all_stock_data}

    if len(sector_data) < 2:
        st.warning(f"Không đủ dữ liệu cho ngành {sector}.")
        return

    # ── Tính RS Score từng cổ phiếu ──
    with st.spinner(f"Đang phân tích {sector}..."):
        rs_df = calculate_composite_rs_score(sector_data, list(sector_data.keys()))

    if rs_df.empty:
        st.error("Không tính được RS Score.")
        return

    # ── Summary ngành ──
    n = len(rs_df)
    best = rs_df.index[0]
    worst = rs_df.index[-1]
    avg_rs = rs_df["rs_score"].mean()
    positive_mom = (rs_df["mom_composite"] > 0).sum() if "mom_composite" in rs_df else 0

    html = '<div class="met-grid">'
    html += _mc("Tốt nhất", best, sub=f"RS {rs_df.loc[best, 'rs_score']:.1f}", cls="up")
    html += _mc("Yếu nhất", worst, sub=f"RS {rs_df.loc[worst, 'rs_score']:.1f}", cls="down")
    html += _mc("RS Score TB", f"{avg_rs:.1f}", sub=f"{sector}", cls=_color_score(avg_rs))
    html += _mc("Momentum +", f"{positive_mom}/{n}", sub="Cổ phiếu tăng")
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # ── Metric mapping ──
    metric_col_map = {
        "RS Score":      ("rs_score",       "RS Score",      0,   100),
        "Momentum 12M":  ("mom_12m",         "Momentum 12M (%)", -30, 60),
        "Sharpe Ratio":  ("sharpe",          "Sharpe Ratio",  -1,   3),
        "Volatility":    ("annual_vol",      "Volatility (%)", 0,  80),
    }
    col_key, col_label, vmin, vmax = metric_col_map[show_chart]

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown(f'<div class="sec-title">{col_label} — Xếp hạng trong ngành</div>',
                    unsafe_allow_html=True)

        if col_key in rs_df.columns:
            chart_data = rs_df[col_key].dropna().sort_values(ascending=False)

            # Màu xanh/đỏ theo trên/dưới median
            median_val = chart_data.median()
            bar_colors = [
                THEME["green"] if v >= median_val else THEME["red"]
                for v in chart_data.values
            ]

            fig_intra = go.Figure(go.Bar(
                x=chart_data.index,
                y=chart_data.values,
                marker=dict(color=bar_colors, line=dict(width=0)),
                text=chart_data.round(1).values,
                textposition="outside",
                textfont=dict(family="DM Mono", size=11),
                hovertemplate=f"<b>%{{x}}</b><br>{col_label}: <b>%{{y:.2f}}</b><extra></extra>",
            ))
            fig_intra.add_hline(
                y=median_val,
                line_dash="dot",
                line_color="rgba(255,255,255,0.25)",
                annotation_text=f"Median: {median_val:.1f}",
                annotation_position="right",
                annotation_font=dict(size=10),
            )
            fig_intra.update_layout(
                template=PLOTLY_TEMPLATE,
                height=340,
                xaxis=dict(tickfont=dict(family="DM Mono", size=11)),
                yaxis=dict(title=col_label, range=[
                    min(vmin, chart_data.min() * 1.15),
                    max(vmax, chart_data.max() * 1.15),
                ]),
                margin=dict(l=10, r=60, t=20, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.8)",
            )
            st.plotly_chart(fig_intra, use_container_width=True)
        else:
            st.info(f"Không có cột {col_key} trong dữ liệu.")

    with col_b:
        st.markdown('<div class="sec-title">RS Score — Radar Chart đa chiều</div>',
                    unsafe_allow_html=True)

        _render_radar_chart(rs_df)

    # ── Full detail table ──
    st.markdown('<div class="sec-title">Bảng chi tiết — Tất cả chỉ số</div>',
                unsafe_allow_html=True)

    show_cols = {
        "rank":          "Hạng",
        "rs_score":      "RS Score",
        "momentum_score":"Momentum Score",
        "risk_score":    "Risk-Adj Score",
        "liquidity_score":"Liquidity Score",
        "mom_1m":        "1M %",
        "mom_3m":        "3M %",
        "mom_6m":        "6M %",
        "mom_12m":       "12M %",
        "annual_return": "Return/năm %",
        "annual_vol":    "Vol %",
        "sharpe":        "Sharpe",
        "sortino":       "Sortino",
        "avg_turnover":  "Turnover (tỷ)",
    }
    exist_cols = [c for c in show_cols if c in rs_df.columns]
    detail_df = rs_df[exist_cols].copy()
    detail_df.columns = [show_cols[c] for c in exist_cols]

    fmt = {}
    for c in detail_df.columns:
        if "%" in c or "Return" in c or "Vol" in c or "M %" in c:
            fmt[c] = "{:+.1f}%"
        elif c in ["Sharpe", "Sortino"]:
            fmt[c] = "{:.3f}"
        elif c in ["RS Score", "Momentum Score", "Risk-Adj Score", "Liquidity Score"]:
            fmt[c] = "{:.1f}"

    styled_detail = (
        detail_df.style
        .background_gradient(subset=["RS Score"], cmap="RdYlGn", vmin=0, vmax=100)
        .format(fmt, na_rep="—")
    )
    st.dataframe(styled_detail, use_container_width=True, height=340)


def _render_radar_chart(rs_df: pd.DataFrame):
    """
    Radar chart đa chiều cho top 5 cổ phiếu trong ngành.

    WHY: So sánh nhiều chiều cùng lúc — cổ phiếu tốt toàn diện
         vs cổ phiếu chỉ mạnh 1-2 yếu tố cụ thể.
    """
    radar_cols = {
        "momentum_score": "Momentum",
        "risk_score":     "Risk-Adj",
        "liquidity_score":"Liquidity",
    }
    exist = [c for c in radar_cols if c in rs_df.columns]
    if len(exist) < 2:
        st.info("Không đủ chỉ số để vẽ Radar chart.")
        return

    categories = [radar_cols[c] for c in exist]
    categories_closed = categories + [categories[0]]  # Đóng vòng radar

    top_n = min(5, len(rs_df))
    def _hex_to_rgba(hex_color: str, alpha: float = 0.13) -> str:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    colors = [THEME["green"], THEME["blue"], THEME["purple"],
              THEME["amber"], THEME["red"]]

    fig_radar = go.Figure()

    for i, ticker in enumerate(rs_df.index[:top_n]):
        values = [rs_df.loc[ticker, c] for c in exist]
        values_closed = values + [values[0]]

        fig_radar.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor=_hex_to_rgba(colors[i], 0.13),
            line=dict(color=colors[i], width=1.8),
            name=ticker,
            hovertemplate=(
                f"<b>{ticker}</b><br>" +
                "<br>".join([f"{cat}: <b>%{{r:.1f}}</b>"
                             for cat in categories]) +
                "<extra></extra>"
            ),
        ))

    fig_radar.update_layout(
        template=PLOTLY_TEMPLATE,
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9, family="DM Mono"),
                gridcolor="rgba(255,255,255,0.1)",
                tickvals=[25, 50, 75, 100],
            ),
            angularaxis=dict(
                tickfont=dict(size=11, family="DM Sans"),
                gridcolor="rgba(255,255,255,0.1)",
            ),
            bgcolor="rgba(13,17,23,0.6)",
        ),
        legend=dict(
            orientation="v",
            x=1.0, y=0.5,
            font=dict(family="DM Mono", size=11),
        ),
        height=340,
        margin=dict(l=30, r=100, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ============================================================
# TAB 3 — SECTOR ROTATION (Xu hướng thay đổi theo thời gian)
# ============================================================

def _render_sector_rotation(all_stock_data: Dict):
    """
    Phân tích sector rotation — ngành nào đang tăng/giảm sức mạnh.

    WHY: Không chỉ biết ngành nào ĐANG mạnh, mà còn biết ngành nào
         ĐANG TĂNG sức mạnh (momentum of momentum).
         Ngành tăng nhanh nhất = cơ hội tốt nhất hiện tại.

    Phương pháp: Tính rolling momentum return của từng ngành
    theo 3 window: 1M, 3M, 6M. Nếu 1M > 3M > 6M → ngành đang tăng tốc.
    """
    st.markdown('<div class="sec-title">Sector Rotation — Xu hướng dòng tiền</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        <strong>Cách đọc:</strong> Ngành có momentum 1M > 3M > 6M = đang <strong>tăng tốc</strong>
        (dòng tiền đang đổ vào). Ngược lại = đang <strong>giảm tốc</strong> (dòng tiền rút ra).
        Đây là tín hiệu sớm của sector rotation.
    </div>
    """, unsafe_allow_html=True)

    rotation_records = []

    for sector, tickers in VIETNAM_STOCKS.items():
        sector_returns = []

        for ticker in tickers:
            df = all_stock_data.get(ticker)
            if df is None or df.empty or "returns" not in df.columns:
                continue
            sector_returns.append(df["returns"])

        if not sector_returns:
            continue

        # Returns trung bình ngành (equal weight)
        combined = pd.concat(sector_returns, axis=1).mean(axis=1).dropna()
        prices_proxy = (1 + combined).cumprod()

        # Momentum ở các khung thời gian
        def _safe_ret(n: int) -> float:
            if len(prices_proxy) < n:
                return np.nan
            return (prices_proxy.iloc[-1] / prices_proxy.iloc[-n] - 1) * 100

        m1  = _safe_ret(22)
        m3  = _safe_ret(66)
        m6  = _safe_ret(132)
        m12 = _safe_ret(252)

        # Acceleration: 1M - 3M (dương = đang tăng tốc)
        accel = (m1 - m3) if not np.isnan(m1) and not np.isnan(m3) else np.nan

        rotation_records.append({
            "Ngành":        sector,
            "1M %":         round(m1,  2) if not np.isnan(m1)  else None,
            "3M %":         round(m3,  2) if not np.isnan(m3)  else None,
            "6M %":         round(m6,  2) if not np.isnan(m6)  else None,
            "12M %":        round(m12, 2) if not np.isnan(m12) else None,
            "Acceleration": round(accel, 2) if not np.isnan(accel) else None,
            "Trend":        ("🚀 Tăng tốc" if accel > 2
                             else "📉 Giảm tốc" if accel < -2
                             else "➡️ Ổn định") if not np.isnan(accel) else "—",
        })

    if not rotation_records:
        st.warning("Không đủ dữ liệu để phân tích rotation.")
        return

    rot_df = pd.DataFrame(rotation_records).sort_values("1M %", ascending=False)

    # ── Phân loại ngành theo xu hướng ──
    accelerating = rot_df[rot_df["Acceleration"] > 2]["Ngành"].tolist()
    decelerating = rot_df[rot_df["Acceleration"] < -2]["Ngành"].tolist()

    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("""
        <div class="insight" style="border-color:rgba(63,185,80,0.3);background:rgba(63,185,80,0.06);">
            <strong style="color:#3fb950">🚀 Ngành đang tăng tốc</strong><br>
        """ + (
            " &nbsp;".join(
                f'<span style="font-family:DM Mono,monospace;font-size:0.8rem;">{s}</span>'
                for s in accelerating
            ) if accelerating else "<em>Không có</em>"
        ) + "</div>", unsafe_allow_html=True)
    with col_down:
        st.markdown("""
        <div class="insight" style="border-color:rgba(248,81,73,0.3);background:rgba(248,81,73,0.06);">
            <strong style="color:#f85149">📉 Ngành đang giảm tốc</strong><br>
        """ + (
            " &nbsp;".join(
                f'<span style="font-family:DM Mono,monospace;font-size:0.8rem;">{s}</span>'
                for s in decelerating
            ) if decelerating else "<em>Không có</em>"
        ) + "</div>", unsafe_allow_html=True)

    # ── Grouped bar chart: 1M / 3M / 6M / 12M ──
    st.markdown('<div class="sec-title">Momentum đa khung thời gian</div>',
                unsafe_allow_html=True)

    fig_rot = go.Figure()
    bar_styles = [
        ("1M %",  THEME["blue"],   0.9),
        ("3M %",  THEME["purple"], 0.75),
        ("6M %",  THEME["amber"],  0.6),
        ("12M %", THEME["green"],  0.5),
    ]

    for col, color, opacity in bar_styles:
        valid = rot_df.dropna(subset=[col])
        fig_rot.add_trace(go.Bar(
            name=col,
            x=valid["Ngành"],
            y=valid[col],
            marker=dict(color=color, opacity=opacity, line=dict(width=0)),
            hovertemplate=f"<b>%{{x}}</b><br>{col}: <b>%{{y:+.2f}}%</b><extra></extra>",
        ))

    fig_rot.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_width=1)
    fig_rot.update_layout(
        template=PLOTLY_TEMPLATE,
        barmode="group",
        xaxis=dict(tickangle=-25, tickfont=dict(family="DM Sans", size=11)),
        yaxis=dict(title="Return (%)", ticksuffix="%"),
        height=400,
        legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        margin=dict(l=10, r=10, t=50, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_rot, use_container_width=True)

    # ── Acceleration scatter ──
    st.markdown('<div class="sec-title">Acceleration Map — 1M vs 3M Momentum</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        Trục X = Momentum 3 tháng, Trục Y = Momentum 1 tháng.
        <strong>Góc trên-phải</strong> = mạnh cả ngắn lẫn dài hạn (Leading).
        <strong>Góc trên-trái</strong> = bắt đầu phục hồi sau giai đoạn yếu (Improving).
        <strong>Góc dưới-phải</strong> = đang mất đà dù vẫn dương dài hạn (Weakening).
        <strong>Góc dưới-trái</strong> = yếu cả 2 khung (Lagging).
    </div>
    """, unsafe_allow_html=True)

    accel_data = rot_df.dropna(subset=["1M %", "3M %"])
    if not accel_data.empty:
        dot_colors = [
            SECTOR_COLORS.get(s, THEME["blue"]) for s in accel_data["Ngành"]
        ]

        fig_accel = go.Figure()

        # Quadrant backgrounds
        med_x = accel_data["3M %"].median()
        med_y = accel_data["1M %"].median()

        for (x0, x1, y0, y1, label, clr, pos) in [
            (med_x, None, med_y, None,   "LEADING",   "rgba(63,185,80,0.06)",  (None, None)),
            (None,  med_x, med_y, None,  "IMPROVING", "rgba(88,166,255,0.06)", (None, None)),
            (med_x, None, None,  med_y,  "WEAKENING", "rgba(210,153,34,0.06)", (None, None)),
            (None,  med_x, None, med_y,  "LAGGING",   "rgba(248,81,73,0.06)",  (None, None)),
        ]:
            fig_accel.add_shape(
                type="rect",
                x0=x0 or accel_data["3M %"].min() * 1.3,
                x1=x1 or accel_data["3M %"].max() * 1.3,
                y0=y0 or accel_data["1M %"].min() * 1.3,
                y1=y1 or accel_data["1M %"].max() * 1.3,
                fillcolor=clr,
                line=dict(width=0),
                layer="below",
            )

        # Quadrant labels
        x_range = accel_data["3M %"].max() - accel_data["3M %"].min()
        y_range = accel_data["1M %"].max() - accel_data["1M %"].min()
        for (lx, ly, label, color) in [
            (accel_data["3M %"].max() * 0.85, accel_data["1M %"].max() * 0.85,
             "LEADING",   THEME["green"]),
            (accel_data["3M %"].min() * 0.85, accel_data["1M %"].max() * 0.85,
             "IMPROVING", THEME["blue"]),
            (accel_data["3M %"].max() * 0.85, accel_data["1M %"].min() * 0.85,
             "WEAKENING", THEME["amber"]),
            (accel_data["3M %"].min() * 0.85, accel_data["1M %"].min() * 0.85,
             "LAGGING",   THEME["red"]),
        ]:
            fig_accel.add_annotation(
                x=lx, y=ly, text=label,
                font=dict(size=9, color=color, family="DM Mono"),
                showarrow=False, opacity=0.6,
            )

        fig_accel.add_trace(go.Scatter(
            x=accel_data["3M %"],
            y=accel_data["1M %"],
            mode="markers+text",
            text=accel_data["Ngành"].apply(lambda s: s.split(" ")[0]),
            textposition="top center",
            textfont=dict(size=10, family="DM Sans"),
            marker=dict(
                color=dot_colors,
                size=14,
                line=dict(color=THEME["bg"], width=1.5),
                opacity=0.85,
            ),
            customdata=accel_data[["Ngành", "Acceleration", "Trend"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "3M: <b>%{x:+.1f}%</b><br>"
                "1M: <b>%{y:+.1f}%</b><br>"
                "Trend: <b>%{customdata[2]}</b><extra></extra>"
            ),
        ))

        # Crosshair median lines
        fig_accel.add_vline(x=med_x, line_dash="dash",
                            line_color="rgba(255,255,255,0.15)")
        fig_accel.add_hline(y=med_y, line_dash="dash",
                            line_color="rgba(255,255,255,0.15)")

        fig_accel.update_layout(
            template=PLOTLY_TEMPLATE,
            xaxis=dict(title="Momentum 3 tháng (%)", ticksuffix="%"),
            yaxis=dict(title="Momentum 1 tháng (%)", ticksuffix="%"),
            height=420,
            margin=dict(l=10, r=10, t=20, b=50),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.8)",
            showlegend=False,
        )
        st.plotly_chart(fig_accel, use_container_width=True)

    # ── Rotation table ──
    st.markdown('<div class="sec-title">Bảng chi tiết Rotation</div>',
                unsafe_allow_html=True)

    styled_rot = (
        rot_df.style
        .background_gradient(subset=["1M %"],  cmap="RdYlGn", vmin=-15, vmax=20)
        .background_gradient(subset=["3M %"],  cmap="RdYlGn", vmin=-20, vmax=30)
        .background_gradient(subset=["12M %"], cmap="RdYlGn", vmin=-30, vmax=60)
        .background_gradient(subset=["Acceleration"], cmap="RdYlGn", vmin=-10, vmax=10)
        .format({
            "1M %":  "{:+.2f}%",
            "3M %":  "{:+.2f}%",
            "6M %":  "{:+.2f}%",
            "12M %": "{:+.2f}%",
            "Acceleration": "{:+.2f}",
        }, na_rep="—")
        .hide(axis="index")
    )
    st.dataframe(styled_rot, use_container_width=True, height=360)


# ============================================================
# TAB 4 — BEST-IN-CLASS PICKER
# ============================================================

def _render_best_in_class(all_stock_data: Dict):
    """
    Chọn ra cổ phiếu đại diện tốt nhất cho mỗi ngành.

    WHY: Chiến lược đơn giản nhất từ Sector Analysis:
         1. Chọn 3 ngành có RS Score cao nhất
         2. Từ mỗi ngành, chọn 1 cổ phiếu RS Score cao nhất
         → Danh mục 3 cổ phiếu, đơn giản nhưng hiệu quả.

    Kết hợp với tab Sector Overview để biết ngành nào đang mạnh.
    """
    st.markdown('<div class="sec-title">Best-in-Class — Cổ phiếu đại diện mỗi ngành</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        <strong>Chiến lược Top-Down:</strong> Chọn ngành mạnh nhất (tab Sector Overview)
        → Chọn cổ phiếu mạnh nhất trong ngành đó = Best-in-Class.
        Đây là cách các fund manager chọn cổ phiếu theo momentum.
    </div>
    """, unsafe_allow_html=True)

    bic_records = []

    for sector, tickers in VIETNAM_STOCKS.items():
        sector_data = {t: all_stock_data[t]
                       for t in tickers if t in all_stock_data}
        if not sector_data:
            continue

        scores = calculate_composite_rs_score(sector_data, list(sector_data.keys()))
        if scores.empty:
            continue

        best_ticker = scores.index[0]
        best_score  = scores.iloc[0]["rs_score"]
        best_mom    = scores.iloc[0].get("mom_composite", np.nan)
        best_sharpe = scores.iloc[0].get("sharpe", np.nan)
        best_ret    = scores.iloc[0].get("annual_return", np.nan)

        bic_records.append({
            "sector":   sector,
            "ticker":   best_ticker,
            "rs_score": best_score,
            "momentum": best_mom,
            "sharpe":   best_sharpe,
            "annual_return": best_ret,
        })

    if not bic_records:
        st.error("Không đủ dữ liệu.")
        return

    bic_df = pd.DataFrame(bic_records).sort_values("rs_score", ascending=False)

    # ── Card grid ──
    cards_html = '<div class="bic-grid">'
    for _, row in bic_df.iterrows():
        score = row["rs_score"]
        score_class = ("up" if score >= 65
                        else "mid" if score >= 40 else "down")
        score_color = (THEME["green"] if score >= 65
                        else THEME["amber"] if score >= 40 else THEME["red"])

        mom_str = (f"{row['momentum']:+.1f}%" if not np.isnan(row["momentum"])
                   else "—")
        ret_str = (f"{row['annual_return']:+.1f}%" if not np.isnan(row["annual_return"])
                   else "—")

        cards_html += f"""
        <div class="bic-card">
            <div class="bic-sector">{row['sector']}</div>
            <div class="bic-ticker" style="color:{score_color}">{row['ticker']}</div>
            <div class="bic-score">
                RS <span>{score:.0f}</span> &nbsp;|&nbsp;
                Mom <span>{mom_str}</span>
            </div>
            <div class="bic-score" style="margin-top:2px">
                Ret <span>{ret_str}</span>
            </div>
        </div>"""

    cards_html += "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)

    # ── Bubble chart: RS Score vs Return, size = Sharpe ──
    st.markdown('<div class="sec-title">Bản đồ Best-in-Class — RS vs Return</div>',
                unsafe_allow_html=True)

    bic_valid = bic_df.dropna(subset=["rs_score", "annual_return"])
    if not bic_valid.empty:
        sharpe_vals = bic_valid["sharpe"].fillna(0).values
        size_min, size_max = 10, 35
        if sharpe_vals.max() != sharpe_vals.min():
            sizes = size_min + (sharpe_vals - sharpe_vals.min()) / \
                    (sharpe_vals.max() - sharpe_vals.min()) * (size_max - size_min)
        else:
            sizes = np.full(len(sharpe_vals), 20)

        dot_colors = [SECTOR_COLORS.get(s, THEME["blue"])
                      for s in bic_valid["sector"]]

        fig_bic = go.Figure()
        fig_bic.add_trace(go.Scatter(
            x=bic_valid["rs_score"],
            y=bic_valid["annual_return"],
            mode="markers+text",
            text=bic_valid["ticker"],
            textposition="top center",
            textfont=dict(size=11, family="DM Mono", color=THEME["text"]),
            marker=dict(
                size=sizes,
                color=dot_colors,
                line=dict(color=THEME["bg"], width=1.5),
                opacity=0.88,
            ),
            customdata=bic_valid[["sector", "rs_score", "sharpe", "momentum"]],
            hovertemplate=(
                "<b>%{text}</b> — %{customdata[0]}<br>"
                "RS Score: <b>%{customdata[1]:.1f}</b><br>"
                "Return/năm: <b>%{y:+.1f}%</b><br>"
                "Sharpe: <b>%{customdata[2]:.2f}</b><br>"
                "Momentum: <b>%{customdata[3]:+.1f}%</b><extra></extra>"
            ),
        ))

        # Crosshairs
        mid_rs  = bic_valid["rs_score"].median()
        mid_ret = bic_valid["annual_return"].median()
        fig_bic.add_vline(x=mid_rs, line_dash="dot",
                          line_color="rgba(255,255,255,0.15)",
                          annotation_text="Median RS")
        fig_bic.add_hline(y=mid_ret, line_dash="dot",
                          line_color="rgba(255,255,255,0.15)",
                          annotation_text="Median Return")
        fig_bic.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_width=1)

        fig_bic.update_layout(
            template=PLOTLY_TEMPLATE,
            xaxis=dict(title="RS Score", range=[0, 105]),
            yaxis=dict(title="Return/năm (%)", ticksuffix="%"),
            height=420,
            margin=dict(l=10, r=10, t=20, b=50),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.8)",
            showlegend=False,
        )
        st.plotly_chart(fig_bic, use_container_width=True)
        st.caption("Kích thước bong bóng = Sharpe Ratio (lớn = hiệu quả điều chỉnh rủi ro cao hơn)")

    # ── Danh mục gợi ý từ Top 3 ngành ──
    st.markdown('<div class="sec-title">💡 Gợi ý danh mục Top-Down đơn giản</div>',
                unsafe_allow_html=True)

    top3 = bic_df.head(3)
    cols = st.columns(3)
    for i, (_, row) in enumerate(top3.iterrows()):
        with cols[i]:
            score = row["rs_score"]
            color = (THEME["green"] if score >= 65
                     else THEME["amber"] if score >= 40 else THEME["red"])
            st.markdown(f"""
            <div style="
                background:{THEME['bg_card']};
                border:1px solid {color};
                border-radius:10px;
                padding:1rem;
                text-align:center;
            ">
                <div style="font-size:0.7rem;color:{THEME['text_muted']};
                            font-family:'DM Mono',monospace;margin-bottom:4px;">
                    #{i+1} PICK
                </div>
                <div style="font-size:1.6rem;font-weight:600;
                            font-family:'DM Mono',monospace;color:{color};">
                    {row['ticker']}
                </div>
                <div style="font-size:0.78rem;color:{THEME['text_muted']};margin-top:2px;">
                    {row['sector']}
                </div>
                <div style="font-size:0.82rem;color:{THEME['text']};margin-top:8px;">
                    RS Score <b style="color:{color}">{score:.0f}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# TAB 5 — PRICE COMPARISON (Tăng trưởng chuẩn hóa + Returns)
# ============================================================

def _render_price_comparison(all_stock_data: Dict):
    """
    So sánh hiệu suất giá của các cổ phiếu trong ngành.

    WHY: RS Score là chỉ số tổng hợp, nhưng nhà đầu tư muốn thấy
         trực tiếp đường giá tăng bao nhiêu %. Normalized price chart
         (Base = 100) là cách chuẩn để so sánh các cổ phiếu có mức giá
         tuyệt đối rất khác nhau (VCB 80k vs VPB 20k).
    """
    st.markdown('<div class="sec-title">So sánh hiệu suất giá trong ngành</div>',
                unsafe_allow_html=True)

    col_sec, col_ref = st.columns([2, 1])
    with col_sec:
        sector = st.selectbox(
            "Ngành để so sánh:",
            list(VIETNAM_STOCKS.keys()),
            key="price_compare_sector",
        )
    with col_ref:
        normalize_date = st.selectbox(
            "Chuẩn hóa từ:",
            ["Đầu giai đoạn", "3 tháng gần nhất", "6 tháng gần nhất"],
            key="price_norm",
        )

    tickers = VIETNAM_STOCKS[sector]
    available = [t for t in tickers if t in all_stock_data
                 and not all_stock_data[t].empty]

    if len(available) < 2:
        st.warning("Không đủ cổ phiếu để so sánh.")
        return

    # Gom giá đóng cửa
    price_dict = {}
    for t in available:
        df = all_stock_data[t]
        if "close" in df.columns:
            price_dict[t] = df["close"]

    if len(price_dict) < 2:
        st.warning("Không đủ dữ liệu giá.")
        return

    prices = pd.concat(price_dict, axis=1).dropna()

    # Chọn điểm chuẩn hóa
    if normalize_date == "3 tháng gần nhất":
        prices = prices.tail(66)
    elif normalize_date == "6 tháng gần nhất":
        prices = prices.tail(132)

    # Normalize về 100
    norm = (prices / prices.iloc[0]) * 100

    # ── Line chart chuẩn hóa ──
    fig_line = go.Figure()

    colors_list = [
        THEME["blue"], THEME["green"], THEME["purple"],
        THEME["amber"], THEME["red"], "#79c0ff", "#56d364",
        "#ffa657", "#ff7b72"], THEME["text_muted"]

    # Flatten color list
    all_colors = [
        THEME["blue"], THEME["green"], THEME["purple"], THEME["amber"],
        THEME["red"], "#79c0ff", "#56d364", "#ffa657", "#ff7b72",
        THEME["text_muted"],
    ]

    for i, ticker in enumerate(norm.columns):
        final_val = norm[ticker].iloc[-1]
        color = all_colors[i % len(all_colors)]

        fig_line.add_trace(go.Scatter(
            x=norm.index,
            y=norm[ticker],
            name=f"{ticker} ({final_val:+.1f}%)",
            line=dict(color=color, width=1.8),
            mode="lines",
            hovertemplate=(
                f"<b>{ticker}</b><br>"
                "Ngày: %{x|%d/%m/%Y}<br>"
                "Tăng trưởng: <b>%{y:.1f}</b><extra></extra>"
            ),
        ))

    fig_line.add_hline(y=100, line_dash="dot",
                       line_color="rgba(255,255,255,0.2)",
                       annotation_text="Base 100 (điểm bắt đầu)")
    fig_line.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{sector} — Tăng trưởng chuẩn hóa (Base = 100)",
        yaxis=dict(title="Tăng trưởng (Base 100)"),
        xaxis_title="Ngày",
        height=400,
        legend=dict(orientation="h", y=-0.25, font=dict(size=11)),
        margin=dict(l=10, r=10, t=50, b=90),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_line, use_container_width=True)

    # ── Return distribution violin ──
    st.markdown('<div class="sec-title">Phân phối Returns hàng ngày</div>',
                unsafe_allow_html=True)

    returns_df = (np.log(prices / prices.shift(1)) * 100).dropna()

    fig_violin = go.Figure()
    for i, ticker in enumerate(returns_df.columns):
        color = all_colors[i % len(all_colors)]
        r = returns_df[ticker].dropna()

        fig_violin.add_trace(go.Violin(
            y=r,
            name=ticker,
            line_color=color,
            fillcolor="rgba({},{},{},0.18)".format(*[int(color.lstrip("#")[i:i+2], 16) for i in (0,2,4)]),
            box_visible=True,
            meanline_visible=True,
            points=False,
            hoverinfo="y+name",
        ))

    fig_violin.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_dash="dot")
    fig_violin.update_layout(
        template=PLOTLY_TEMPLATE,
        title="Phân phối Log Returns hàng ngày (%)",
        yaxis=dict(title="Return (%)"),
        height=380,
        margin=dict(l=10, r=10, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.8)",
        showlegend=False,
    )
    st.plotly_chart(fig_violin, use_container_width=True)

    st.markdown("""
    <div class="insight">
        <strong>Đọc violin chart:</strong> Phần rộng = returns tập trung nhiều ở đó.
        Đường giữa = median. Hộp nhỏ = IQR (25%-75%). Đuôi dài phía dưới = tail risk cao (dễ có cú giảm mạnh).
    </div>
    """, unsafe_allow_html=True)

    # ── Bảng tóm tắt performance ──
    perf_records = []
    for ticker in available:
        df = all_stock_data.get(ticker)
        if df is None or df.empty or "returns" not in df.columns:
            continue
        r = df["returns"].dropna()
        p = df["close"].dropna()
        if len(r) < 5:
            continue

        mdd_r = calculate_mdd(p)
        perf_records.append({
            "Cổ phiếu":      ticker,
            "Return/năm %":  round(r.mean() * 252 * 100, 2),
            "Volatility %":  round(r.std() * np.sqrt(252) * 100, 2),
            "MDD %":         round(mdd_r["mdd"], 2),
            "Sharpe":        round((r.mean() * 252 - 0.045) /
                                   (r.std() * np.sqrt(252)), 3)
                             if r.std() > 0 else np.nan,
        })

    if perf_records:
        perf_df = pd.DataFrame(perf_records).sort_values("Return/năm %", ascending=False)
        styled_perf = (
            perf_df.style
            .background_gradient(subset=["Return/năm %"], cmap="RdYlGn", vmin=-30, vmax=60)
            .background_gradient(subset=["Volatility %"], cmap="RdYlGn_r", vmin=10, vmax=60)
            .background_gradient(subset=["Sharpe"], cmap="RdYlGn", vmin=-1, vmax=2.5)
            .format({
                "Return/năm %": "{:+.2f}%",
                "Volatility %": "{:.2f}%",
                "MDD %":        "{:.2f}%",
                "Sharpe":       "{:.3f}",
            }, na_rep="—")
            .hide(axis="index")
        )
        st.dataframe(styled_perf, use_container_width=True)


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def show_sector_analysis():
    """
    Hàm chính — được gọi từ app.py khi user click 'Sector Analysis'.
    """
    _inject_css()

    # ── Header ──
    st.markdown("""
    <div class="sa-header">
        <div style="margin-bottom:10px;">
            <span class="sa-tag">SECTOR ROTATION</span>
            <span class="sa-tag">RS RANKING</span>
            <span class="sa-tag">BEST-IN-CLASS</span>
            <span class="sa-tag">COMPARISON</span>
        </div>
        <h1>🏭 Sector Analysis</h1>
        <p>Phân tích sức mạnh ngành · So sánh cổ phiếu · Phát hiện cơ hội rotation</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Global settings từ sidebar ──
    period = st.session_state.get("period", "1y")

    # ── Tải toàn bộ dữ liệu 1 lần duy nhất ──
    all_tickers = [t for tickers in VIETNAM_STOCKS.values() for t in tickers]
    all_tickers = list(dict.fromkeys(all_tickers))  # Loại trùng, giữ thứ tự

    # Hiển thị trạng thái tải
    status_placeholder = st.empty()
    status_placeholder.info(
        f"⏳ Đang tải dữ liệu {len(all_tickers)} cổ phiếu "
        f"({period}) — có thể mất 15-30 giây..."
    )

    with st.spinner(""):
        all_stock_data = load_stock_data(all_tickers, period=period)

    available_count = len(all_stock_data)

    if available_count == 0:
        status_placeholder.error(
            "❌ Không tải được dữ liệu. "
            "Kiểm tra kết nối internet và thử lại."
        )
        return

    status_placeholder.success(
        f"✅ Đã tải **{available_count}/{len(all_tickers)}** cổ phiếu · "
        f"Giai đoạn: **{period}**"
    )

    # ── Tabs ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌍 Sector Overview",
        "🔬 Intra-Sector",
        "🔄 Sector Rotation",
        "🏆 Best-in-Class",
        "📈 Price Comparison",
    ])

    with tab1:
        try:
            _render_sector_overview(all_stock_data, period)
        except Exception as e:
            st.error(f"Lỗi Sector Overview: {e}")
            st.exception(e)

    with tab2:
        try:
            _render_intra_sector(all_stock_data, period)
        except Exception as e:
            st.error(f"Lỗi Intra-Sector: {e}")
            st.exception(e)

    with tab3:
        try:
            _render_sector_rotation(all_stock_data)
        except Exception as e:
            st.error(f"Lỗi Sector Rotation: {e}")
            st.exception(e)

    with tab4:
        try:
            _render_best_in_class(all_stock_data)
        except Exception as e:
            st.error(f"Lỗi Best-in-Class: {e}")
            st.exception(e)

    with tab5:
        try:
            _render_price_comparison(all_stock_data)
        except Exception as e:
            st.error(f"Lỗi Price Comparison: {e}")
            st.exception(e)

    # ── Footer ──
    st.markdown("""
    <div class="disclaimer">
        ⚠️ Phân tích dựa trên dữ liệu lịch sử. Không phải tư vấn đầu tư.
        Quá khứ không đảm bảo cho tương lai. Luôn kiểm tra lại trước khi ra quyết định.
    </div>
    """, unsafe_allow_html=True)