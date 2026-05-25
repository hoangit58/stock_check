"""
ml_analysis.py
--------------
pages/ml_analysis.py — Trang AI/ML Analysis cho Streamlit app.

HAI MODULE CHÍNH:
    Tab 1 — Stock Clustering  : K-Means phân cụm hành vi giá
    Tab 2 — Regime Detection  : HMM nhận diện trạng thái thị trường
    Tab 3 — Regime + RS Signal: Tổng hợp regime với RS Score → khuyến nghị
    Tab 4 — Feature Analysis  : Hiểu tại sao mỗi cổ phiếu vào cluster nào

QUAN HỆ VỚI CÁC MODULE KHÁC:
    ml_models.py  → core computation (K-Means, HMM)
    data_loader.py → load_stock_data, load_market_index
    ranking.py    → calculate_composite_rs_score (dùng cho tab Regime+RS)
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

# Utils
from utils.data_loader import (
    VIETNAM_STOCKS, load_stock_data, load_market_index, get_closing_prices
)
from utils.ml_models import (
    run_kmeans_clustering, detect_market_regime,
    get_regime_recommendation, interpret_cluster_profile,
    CLUSTER_PROFILES, REGIME_NAMES,
)
from utils.ranking import calculate_composite_rs_score


# ── Design tokens ─────────────────────────────────────────────
T = {
    "green":  "#3fb950", "red":    "#f85149",
    "blue":   "#58a6ff", "amber":  "#d29922",
    "purple": "#bc8cff", "teal":   "#39d353",
    "text":   "#e6edf3", "muted":  "#8b949e",
    "border": "#30363d", "bg":     "#0d1117",
    "card":   "#161b22", "card2":  "#1c2128",
}

CLUSTER_COLORS = ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff"]
REGIME_COLORS  = {0: "#3fb950", 1: "#f85149", 2: "#d29922"}
PT = "plotly_dark"


# ============================================================
# CSS
# ============================================================

def _inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}

    .ml-header {{
        background: linear-gradient(160deg, #0d1117 0%, #161b22 55%, #1c2128 100%);
        border: 1px solid {T['border']}; border-radius: 14px;
        padding: 1.8rem 2.4rem; margin-bottom: 1.5rem; position: relative; overflow: hidden;
    }}
    .ml-header::after {{
        content:''; position:absolute; bottom:-50px; right:-50px;
        width:200px; height:200px;
        background:radial-gradient(circle, rgba(88,166,255,.06) 0%, transparent 70%);
        border-radius:50%;
    }}
    .ml-header h1 {{ margin:0; font-size:1.8rem; font-weight:600; color:{T['text']}; }}
    .ml-header p  {{ margin:.3rem 0 0; color:{T['muted']}; font-size:.88rem; }}
    .ml-tag {{
        display:inline-block; font-size:.68rem; font-weight:500;
        font-family:'DM Mono',monospace; letter-spacing:.06em;
        background:rgba(88,166,255,.12); border:1px solid rgba(88,166,255,.25);
        color:{T['blue']}; padding:2px 10px; border-radius:20px;
        margin-right:6px; margin-bottom:10px;
    }}
    .sec-title {{
        font-size:.93rem; font-weight:600; color:{T['text']};
        border-left:3px solid {T['blue']}; padding-left:10px;
        margin:1.4rem 0 .8rem; letter-spacing:.1px;
    }}

    /* Metric grid */
    .met-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin:.7rem 0 1.2rem; }}
    .met-card {{ background:{T['card']}; border:1px solid {T['border']}; border-radius:10px; padding:.85rem 1rem; }}
    .met-lbl  {{ font-size:.67rem; font-family:'DM Mono',monospace; text-transform:uppercase; letter-spacing:.07em; color:{T['muted']}; margin-bottom:4px; }}
    .met-val  {{ font-size:1.4rem; font-weight:600; font-family:'DM Mono',monospace; color:{T['text']}; line-height:1; }}
    .met-val.up   {{ color:{T['green']}; }}
    .met-val.down {{ color:{T['red']}; }}
    .met-val.mid  {{ color:{T['amber']}; }}
    .met-sub  {{ font-size:.69rem; color:{T['muted']}; margin-top:3px; }}

    /* Insight box */
    .insight {{
        background:rgba(88,166,255,.06); border:1px solid rgba(88,166,255,.18);
        border-radius:8px; padding:.8rem 1rem; margin:.6rem 0;
        font-size:.85rem; color:{T['text']}; line-height:1.6;
    }}
    .insight strong {{ color:{T['blue']}; }}
    .insight.warn  {{ background:rgba(210,153,34,.06); border-color:rgba(210,153,34,.2); }}
    .insight.warn strong {{ color:{T['amber']}; }}
    .insight.success {{ background:rgba(63,185,80,.06); border-color:rgba(63,185,80,.2); }}
    .insight.success strong {{ color:{T['green']}; }}
    .insight.danger {{ background:rgba(248,81,73,.06); border-color:rgba(248,81,73,.2); }}
    .insight.danger strong {{ color:{T['red']}; }}

    /* Cluster cards */
    .cl-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:8px; margin:.7rem 0; }}
    .cl-card {{
        background:{T['card']}; border:1px solid {T['border']};
        border-radius:10px; padding:.8rem .9rem;
    }}
    .cl-name {{ font-size:.78rem; font-weight:500; color:{T['text']}; margin-bottom:3px; }}
    .cl-count {{ font-size:1.3rem; font-weight:600; font-family:'DM Mono',monospace; }}
    .cl-tickers {{ font-size:.68rem; color:{T['muted']}; margin-top:4px; line-height:1.5; font-family:'DM Mono',monospace; }}

    /* Regime banner */
    .regime-banner {{
        border-radius:10px; padding:1rem 1.4rem; margin:.8rem 0;
        display:flex; align-items:center; gap:1rem;
    }}
    .regime-icon {{ font-size:2rem; }}
    .regime-label {{ font-size:1.1rem; font-weight:600; }}
    .regime-sub {{ font-size:.82rem; opacity:.85; margin-top:2px; }}

    /* Signal table */
    .sig-row {{
        display:flex; align-items:center; gap:10px;
        padding:.55rem 0; border-bottom:0.5px solid {T['border']};
        font-size:.84rem;
    }}
    .sig-row:last-child {{ border-bottom:none; }}
    .sig-ticker {{ font-family:'DM Mono',monospace; font-weight:500; min-width:48px; color:{T['text']}; }}
    .sig-score  {{ font-family:'DM Mono',monospace; min-width:40px; font-size:.8rem; }}
    .sig-rec    {{ flex:1; font-size:.8rem; line-height:1.4; }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap:4px; background:{T['card']}; border-radius:8px;
        padding:4px; border:1px solid {T['border']};
    }}
    .stTabs [data-baseweb="tab"] {{ border-radius:6px; font-size:.84rem; color:{T['muted']}; padding:6px 14px; }}
    .stTabs [aria-selected="true"] {{ background:rgba(88,166,255,.15)!important; color:{T['blue']}!important; }}

    .disclaimer {{
        text-align:center; color:{T['muted']}; font-size:.7rem;
        padding:1.5rem 0 .5rem; border-top:1px solid {T['border']}; margin-top:2rem;
    }}
    </style>
    """, unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────

def _mc(label: str, value: str, sub: str = "", cls: str = "") -> str:
    return f"""<div class="met-card">
        <div class="met-lbl">{label}</div>
        <div class="met-val {cls}">{value}</div>
        {"" if not sub else f'<div class="met-sub">{sub}</div>'}
    </div>"""


def _insight(text: str, style: str = "") -> None:
    cls = f"insight {style}".strip()
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


# ============================================================
# TAB 1 — K-MEANS STOCK CLUSTERING
# ============================================================

def _tab_clustering(all_stock_data: Dict, index_df: pd.DataFrame):
    _insight(
        "<strong>K-Means Clustering</strong> nhóm cổ phiếu theo <em>hành vi giá thực tế</em>, "
        "không phải phân loại ngành cứng. Cổ phiếu cùng cluster có cùng momentum profile, "
        "risk level, và market sensitivity — insight quan trọng để diversify danh mục."
    )

    col_k, col_btn = st.columns([2, 1])
    with col_k:
        manual_k = st.slider(
            "Số cluster (0 = tự động tìm optimal k):",
            min_value=0, max_value=8, value=0, key="km_k",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        run_km = st.button("Chạy K-Means", type="primary", key="btn_km")

    if not run_km:
        st.info("Nhấn **Chạy K-Means** để phân cụm toàn bộ cổ phiếu.")
        return

    n_clusters = manual_k if manual_k > 0 else None

    with st.spinner("Đang tính features và fit K-Means..."):
        km_result = run_kmeans_clustering(
            all_stock_data,
            n_clusters=n_clusters,
            index_df=index_df if not index_df.empty else None,
        )

    if not km_result.get("success"):
        st.error(f"Lỗi K-Means: {km_result.get('error')}")
        return

    cluster_df = km_result["cluster_df"]
    pca_df     = km_result["pca_df"]
    k          = km_result["n_clusters"]
    sil        = km_result["silhouette"]

    # ── Summary metrics ───────────────────────────────────────
    sil_cls = "up" if sil > 0.4 else ("mid" if sil > 0.2 else "down")
    html = '<div class="met-grid">'
    html += _mc("Số cluster", str(k), sub="Optimal k")
    html += _mc("Silhouette Score", f"{sil:.3f}",
                sub="0.4+ = tốt, 0.2+ = chấp nhận",
                cls=sil_cls)
    html += _mc("Tổng cổ phiếu", str(len(cluster_df)), sub="phân tích được")
    pca_var = km_result.get("pca_variance", [0, 0])
    html += _mc("PCA variance", f"{sum(pca_var)*100:.0f}%",
                sub="2 principal components")
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    if sil < 0.15:
        _insight(
            "<strong>Silhouette thấp (&lt; 0.15)</strong>: Các cổ phiếu không tách biệt rõ ràng. "
            "Thử giảm số cluster hoặc dùng khoảng thời gian dài hơn (2y).",
            "warn",
        )

    # ── Cluster summary cards ─────────────────────────────────
    st.markdown('<div class="sec-title">Tổng quan các cluster</div>', unsafe_allow_html=True)
    html_cl = '<div class="cl-grid">'
    for cid in sorted(cluster_df["cluster_ranked"].unique()):
        subset  = cluster_df[cluster_df["cluster_ranked"] == cid]
        cname   = subset["cluster_name"].iloc[0]
        color   = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
        tickers = ", ".join(subset.index[:6].tolist())
        if len(subset) > 6:
            tickers += f" +{len(subset)-6}"
        avg_sharpe = subset["sharpe"].mean() if "sharpe" in subset else 0
        avg_mom    = subset["mom_3m"].mean()  if "mom_3m" in subset else 0
        html_cl += f"""<div class="cl-card" style="border-top:2px solid {color}">
            <div class="cl-name">{cname}</div>
            <div class="cl-count" style="color:{color}">{len(subset)}</div>
            <div class="cl-tickers">{tickers}</div>
            <div style="margin-top:6px;font-size:.7rem;color:{T['muted']}">
                Sharpe TB: <b style="color:{color}">{avg_sharpe:.2f}</b> &nbsp;
                Mom 3M: <b style="color:{color}">{avg_mom:+.1f}%</b>
            </div>
        </div>"""
    html_cl += "</div>"
    st.markdown(html_cl, unsafe_allow_html=True)

    # ── PCA Scatter ───────────────────────────────────────────
    st.markdown('<div class="sec-title">PCA Scatter — Bản đồ hành vi cổ phiếu</div>',
                unsafe_allow_html=True)
    _insight(
        "Mỗi điểm = 1 cổ phiếu. Khoảng cách gần = hành vi giá tương đồng. "
        "Trục X/Y là 2 Principal Components tổng hợp từ 12 features gốc — "
        f"giữ lại <strong>{sum(pca_var)*100:.0f}%</strong> variance thông tin gốc."
    )

    colors_list = [CLUSTER_COLORS[int(c) % len(CLUSTER_COLORS)]
                   for c in pca_df["cluster"].values]

    fig_pca = go.Figure()
    for cid in sorted(pca_df["cluster"].unique()):
        mask = pca_df["cluster"] == cid
        cname = pca_df.loc[mask, "cluster_name"].iloc[0]
        color = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]

        # Lấy thêm info từ cluster_df để hover
        hover_extra = []
        for ticker in pca_df[mask].index:
            row = cluster_df.loc[ticker] if ticker in cluster_df.index else {}
            s = row.get("sharpe", np.nan) if isinstance(row, pd.Series) else np.nan
            m = row.get("mom_3m", np.nan) if isinstance(row, pd.Series) else np.nan
            hover_extra.append(
                f"Sharpe: {s:.2f}<br>Mom 3M: {m:+.1f}%" if not np.isnan(s) else ""
            )

        fig_pca.add_trace(go.Scatter(
            x=pca_df.loc[mask, "PC1"],
            y=pca_df.loc[mask, "PC2"],
            mode="markers+text",
            name=cname,
            text=pca_df[mask].index.tolist(),
            textposition="top center",
            textfont=dict(size=9, family="DM Mono", color=color),
            marker=dict(
                size=12, color=color,
                line=dict(color=T["bg"], width=1.5), opacity=.85,
            ),
            customdata=hover_extra,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "PC1: %{x:.2f} &nbsp; PC2: %{y:.2f}<br>"
                "%{customdata}<extra></extra>"
            ),
        ))

    fig_pca.update_layout(
        template=PT, height=460,
        xaxis=dict(title=f"PC1 ({pca_var[0]*100:.0f}% variance)" if pca_var else "PC1",
                   gridcolor="rgba(255,255,255,.05)"),
        yaxis=dict(title=f"PC2 ({pca_var[1]*100:.0f}% variance)" if len(pca_var) > 1 else "PC2",
                   gridcolor="rgba(255,255,255,.05)"),
        legend=dict(orientation="h", y=1.1, font=dict(family="DM Sans", size=11)),
        margin=dict(l=10, r=10, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.85)",
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    # ── Feature importance ────────────────────────────────────
    col_fi, col_dt = st.columns([1, 1])

    with col_fi:
        st.markdown('<div class="sec-title">Feature Importance</div>', unsafe_allow_html=True)
        feat_imp = km_result.get("feature_importance")
        if feat_imp is not None and not feat_imp.empty:
            top_feats = feat_imp.head(8)
            fig_fi = go.Figure(go.Bar(
                x=top_feats.values,
                y=top_feats.index,
                orientation="h",
                marker=dict(
                    color=top_feats.values,
                    colorscale=[[0, T["muted"]], [1, T["blue"]]],
                    line=dict(width=0),
                ),
                text=top_feats.round(3).values,
                textposition="outside",
                textfont=dict(size=10, family="DM Mono"),
            ))
            fig_fi.update_layout(
                template=PT, height=280,
                xaxis_title="Std deviation (spread giữa clusters)",
                yaxis=dict(categoryorder="total ascending"),
                margin=dict(l=10, r=50, t=10, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.8)",
            )
            st.plotly_chart(fig_fi, use_container_width=True)

    with col_dt:
        st.markdown('<div class="sec-title">Chi tiết từng cổ phiếu</div>',
                    unsafe_allow_html=True)
        show_cols = ["cluster_name", "mom_3m", "annual_vol", "sharpe", "beta"]
        exist_cols = [c for c in show_cols if c in cluster_df.columns]
        dt = cluster_df[exist_cols].copy()
        dt.columns = [{"cluster_name": "Cluster", "mom_3m": "Mom 3M%",
                        "annual_vol": "Vol%", "sharpe": "Sharpe",
                        "beta": "Beta"}.get(c, c) for c in exist_cols]
        fmt = {}
        if "Mom 3M%" in dt.columns: fmt["Mom 3M%"] = "{:+.1f}"
        if "Vol%"    in dt.columns: fmt["Vol%"]    = "{:.1f}"
        if "Sharpe"  in dt.columns: fmt["Sharpe"]  = "{:.2f}"
        if "Beta"    in dt.columns: fmt["Beta"]    = "{:.2f}"
        styled = (
            dt.style
            .background_gradient(subset=["Sharpe"] if "Sharpe" in dt.columns else [],
                                  cmap="RdYlGn", vmin=-1, vmax=2)
            .format(fmt, na_rep="—")
        )
        st.dataframe(styled, use_container_width=True, height=280)


# ============================================================
# TAB 2 — HMM REGIME DETECTION
# ============================================================

def _tab_regime(all_stock_data: Dict, index_df: pd.DataFrame):
    _insight(
        "<strong>Hidden Markov Model</strong> phát hiện 3 trạng thái ẩn của thị trường "
        "từ chuỗi returns và volatility — không cần label thủ công. "
        "Trạng thái hiện tại = <em>context</em> để đưa ra quyết định đầu tư."
    )

    col_sel, col_r = st.columns([2, 1])
    with col_sel:
        index_source = st.selectbox(
            "Chạy HMM trên:",
            ["VN-Index (benchmark)", "Cổ phiếu cụ thể"],
            key="hmm_src",
        )
    with col_r:
        n_regimes = st.selectbox("Số trạng thái:", [2, 3, 4], index=1, key="hmm_n")

    ticker_for_hmm = None
    if index_source == "Cổ phiếu cụ thể":
        all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]
        ticker_for_hmm = st.selectbox("Chọn cổ phiếu:", all_tickers, key="hmm_ticker")

    run_hmm = st.button("Phát hiện Regime", type="primary", key="btn_hmm")
    if not run_hmm:
        st.info("Nhấn **Phát hiện Regime** để chạy HMM.")
        return

    # Lấy price series
    with st.spinner("Đang fit HMM model..."):
        if ticker_for_hmm and ticker_for_hmm in all_stock_data:
            price_s   = all_stock_data[ticker_for_hmm]["close"].dropna()
            label_src = ticker_for_hmm
        elif not index_df.empty and "close" in index_df.columns:
            price_s   = index_df["close"].dropna()
            label_src = "VN-Index"
        else:
            # Tổng hợp equal-weight từ blue chips
            blue = ["VCB", "HPG", "FPT", "VHM", "TCB"]
            prices_raw = {}
            for t in blue:
                if t in all_stock_data:
                    prices_raw[t] = all_stock_data[t]["close"]
            if not prices_raw:
                st.error("Không có dữ liệu để chạy HMM.")
                return
            price_s   = pd.concat(prices_raw, axis=1).mean(axis=1).dropna()
            label_src = "Tổng hợp blue-chips"

        hmm_result = detect_market_regime(price_s, n_regimes=n_regimes)

    if not hmm_result.get("success"):
        err = hmm_result.get("error", "Lỗi không xác định")
        if "hmmlearn" in err:
            st.error(err)
            st.code("pip install hmmlearn==0.3.2", language="bash")
        else:
            st.error(f"Lỗi HMM: {err}")
        return

    cur_regime     = hmm_result["current_regime"]
    cur_name       = hmm_result["current_regime_name"]
    cur_prob       = hmm_result["current_prob"]
    cur_duration   = hmm_result["current_duration"]
    regime_series  = hmm_result["regime_series"]
    state_probs_df = hmm_result.get("state_probs_df", pd.DataFrame())
    regime_stats   = hmm_result.get("regime_stats", {})

    # ── Current regime banner ─────────────────────────────────
    r_color = REGIME_COLORS.get(cur_regime, T["muted"])
    conf_str = "Rất cao" if cur_prob > .80 else ("Cao" if cur_prob > .60 else "Trung bình")
    st.markdown(f"""
    <div class="regime-banner" style="background:rgba({
        '63,185,80' if cur_regime==0 else ('248,81,73' if cur_regime==1 else '210,153,34')
    },.10); border:1.5px solid {r_color};">
        <div class="regime-icon">{'🐂' if cur_regime==0 else ('🐻' if cur_regime==1 else '↔️')}</div>
        <div>
            <div class="regime-label" style="color:{r_color}">{cur_name}</div>
            <div class="regime-sub" style="color:{T['text']}">
                Nguồn: <b>{label_src}</b> &nbsp;|&nbsp;
                Độ tin cậy: <b>{cur_prob*100:.0f}%</b> ({conf_str}) &nbsp;|&nbsp;
                Đã kéo dài: <b>{cur_duration} phiên</b>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Regime stats ──────────────────────────────────────────
    html = '<div class="met-grid">'
    for rid, rinfo in regime_stats.items():
        r_c = REGIME_COLORS.get(rid, T["muted"])
        html += f"""<div class="met-card" style="border-top:2px solid {r_c}">
            <div class="met-lbl">{rinfo['name']}</div>
            <div class="met-val" style="color:{r_c}">{rinfo['pct_time']:.0f}%</div>
            <div class="met-sub">{rinfo['n_days']} phiên · ret TB {rinfo['avg_daily_ret']:+.2f}%/ngày</div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # ── Regime timeline ───────────────────────────────────────
    st.markdown('<div class="sec-title">Timeline trạng thái thị trường</div>',
                unsafe_allow_html=True)

    fig_timeline = go.Figure()

    # Vẽ price nền
    aligned_price = price_s.reindex(regime_series.index).ffill()
    if not aligned_price.empty:
        fig_timeline.add_trace(go.Scatter(
            x=aligned_price.index,
            y=aligned_price.values,
            name=label_src,
            line=dict(color="rgba(255,255,255,0.3)", width=1),
            yaxis="y2",
            showlegend=True,
        ))

    # Tô màu nền theo regime
    prev_regime  = None
    start_date   = None
    for date, r in regime_series.items():
        if r != prev_regime:
            if prev_regime is not None and start_date is not None:
                rcolor = REGIME_COLORS.get(int(prev_regime), T["muted"])
                rname  = REGIME_NAMES.get(int(prev_regime), {}).get("name", "?")
                fig_timeline.add_vrect(
                    x0=start_date, x1=date,
                    fillcolor=rcolor, opacity=0.12,
                    line_width=0, annotation_text="",
                )
            prev_regime = r
            start_date  = date

    # Vẽ regime line (primary axis)
    regime_colors_map = [REGIME_COLORS.get(int(r), T["muted"]) for r in regime_series]
    for rid in sorted(regime_series.unique()):
        mask = regime_series == rid
        rcolor = REGIME_COLORS.get(int(rid), T["muted"])
        rname  = REGIME_NAMES.get(int(rid), {}).get("name", f"Regime {rid}")
        fig_timeline.add_trace(go.Scatter(
            x=regime_series[mask].index,
            y=[rid] * mask.sum(),
            mode="markers",
            marker=dict(size=4, color=rcolor, opacity=.7),
            name=rname,
            yaxis="y1",
        ))

    fig_timeline.update_layout(
        template=PT, height=380,
        title=f"Regime Detection — {label_src}",
        yaxis=dict(title="Regime State", tickvals=list(range(n_regimes)),
                   ticktext=[REGIME_NAMES.get(i, {}).get("name", str(i))
                             for i in range(n_regimes)],
                   domain=[0, 0.35], gridcolor="rgba(255,255,255,.05)"),
        yaxis2=dict(title="Giá", domain=[0.42, 1.0],
                    gridcolor="rgba(255,255,255,.05)"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=10, r=10, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.8)",
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

    # ── State probability ─────────────────────────────────────
    if not state_probs_df.empty:
        st.markdown('<div class="sec-title">Xác suất từng trạng thái theo thời gian</div>',
                    unsafe_allow_html=True)
        fig_prob = go.Figure()
        colors_prob = [T["green"], T["red"], T["amber"], T["purple"]]
        for i, col in enumerate(state_probs_df.columns):
            fig_prob.add_trace(go.Scatter(
                x=state_probs_df.index,
                y=state_probs_df[col],
                name=col,
                stackgroup="prob",
                fillcolor=f"rgba({','.join(str(int(c,16)) for c in [colors_prob[i][1:3], colors_prob[i][3:5], colors_prob[i][5:]])}, 0.4)",
                line=dict(color=colors_prob[i], width=0.5),
            ))
        fig_prob.update_layout(
            template=PT, height=220,
            yaxis=dict(title="Xác suất", range=[0, 1], tickformat=".0%",
                       gridcolor="rgba(255,255,255,.05)"),
            legend=dict(orientation="h", y=1.08),
            margin=dict(l=10, r=10, t=30, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.8)",
        )
        st.plotly_chart(fig_prob, use_container_width=True)

    # ── Transition matrix ─────────────────────────────────────
    trans = hmm_result.get("transition_matrix")
    if trans is not None:
        st.markdown('<div class="sec-title">Ma trận chuyển đổi trạng thái (%)</div>',
                    unsafe_allow_html=True)
        _insight(
            "Hàng = trạng thái hiện tại, Cột = trạng thái ngày mai. "
            "Số lớn trên đường chéo = trạng thái bền vững (persistent). "
            "<strong>Bull→Bear lớn</strong> = rủi ro đảo chiều đột ngột cao."
        )
        regime_labels = [REGIME_NAMES.get(i, {}).get("name", f"S{i}")
                         for i in range(n_regimes)]
        trans_df = pd.DataFrame(
            (trans * 100).round(1),
            index=regime_labels,
            columns=regime_labels,
        )
        fig_trans = px.imshow(
            trans_df,
            color_continuous_scale=[[0, T["card"]], [1, T["blue"]]],
            zmin=0, zmax=100,
            text_auto=".1f",
            aspect="auto",
        )
        fig_trans.update_traces(textfont=dict(size=13, family="DM Mono"))
        fig_trans.update_layout(
            template=PT, height=250,
            title="P(từ → đến) %",
            margin=dict(l=10, r=10, t=40, b=10),
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_trans, use_container_width=True)


# ============================================================
# TAB 3 — REGIME + RS SIGNAL (Tổng hợp actionable)
# ============================================================

def _tab_regime_rs(all_stock_data: Dict, index_df: pd.DataFrame):
    _insight(
        "<strong>Tổng hợp Regime × RS Score</strong>: Kết hợp trạng thái thị trường (HMM) "
        "với sức mạnh từng cổ phiếu (RS Score) để tạo ra khuyến nghị giao dịch "
        "rõ ràng — thay vì xem riêng lẻ từng chỉ số."
    )

    all_tickers = [t for tks in VIETNAM_STOCKS.values() for t in tks]
    selected = st.multiselect(
        "Chọn cổ phiếu để phân tích:",
        options=all_tickers,
        default=["VCB", "HPG", "FPT", "TCB", "SSI", "VHM", "GAS", "MBB"],
        key="rrs_tickers",
    )
    if len(selected) < 3:
        st.warning("Chọn ít nhất 3 cổ phiếu.")
        return

    run_rrs = st.button("Tạo Signal", type="primary", key="btn_rrs")
    if not run_rrs:
        st.info("Nhấn **Tạo Signal** để phân tích.")
        return

    with st.spinner("Đang tính RS Score và Regime..."):
        sel_data = {t: all_stock_data[t] for t in selected if t in all_stock_data}
        if not sel_data:
            st.error("Không có dữ liệu.")
            return

        # RS Score
        rs_df = calculate_composite_rs_score(sel_data, list(sel_data.keys()))

        # HMM trên index
        if not index_df.empty and "close" in index_df.columns:
            price_s = index_df["close"].dropna()
            src     = "VN-Index"
        else:
            blue = [t for t in ["VCB","HPG","FPT"] if t in sel_data]
            if not blue:
                blue = list(sel_data.keys())[:3]
            price_s = pd.concat(
                [sel_data[t]["close"] for t in blue], axis=1
            ).mean(axis=1).dropna()
            src = "Blue-chip avg"

        hmm_res = detect_market_regime(price_s)

    # Current regime
    if hmm_res.get("success"):
        cur_regime = hmm_res["current_regime"]
        cur_name   = hmm_res["current_regime_name"]
        cur_prob   = hmm_res["current_prob"]
    else:
        cur_regime, cur_name, cur_prob = 2, "Unknown", 0.5
        st.warning(f"HMM fallback: {hmm_res.get('error', '')}")

    r_color = REGIME_COLORS.get(cur_regime, T["muted"])

    col_reg, col_ctx = st.columns([1, 2])
    with col_reg:
        st.markdown(f"""
        <div style="background:rgba({'63,185,80' if cur_regime==0 else ('248,81,73' if cur_regime==1 else '210,153,34')},.1);
                    border:1.5px solid {r_color}; border-radius:10px; padding:1rem; text-align:center;">
            <div style="font-size:2.2rem">{'🐂' if cur_regime==0 else ('🐻' if cur_regime==1 else '↔️')}</div>
            <div style="font-weight:600;font-size:1rem;color:{r_color};margin:.3rem 0">{cur_name}</div>
            <div style="font-size:.78rem;color:{T['muted']}">Nguồn: {src}</div>
            <div style="font-size:.78rem;color:{T['muted']}">Xác suất: <b style="color:{r_color}">{cur_prob*100:.0f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

    with col_ctx:
        ctx_map = {
            0: ("success",
                "<strong>Bull Market</strong>: Mua các cổ phiếu có RS Score cao nhất (≥70). "
                "Đây là giai đoạn tốt nhất để tăng vị thế momentum."),
            1: ("danger",
                "<strong>Bear Market</strong>: Giảm exposure. Chỉ giữ cổ phiếu RS > 70 với stop loss chặt. "
                "Ưu tiên cổ phiếu defensive (thấp beta)."),
            2: ("warn",
                "<strong>Sideways</strong>: Thị trường không rõ xu hướng. "
                "Chỉ mua cổ phiếu RS > 70, position nhỏ hơn bình thường. Chờ breakout."),
        }
        style, msg = ctx_map.get(cur_regime, ("", ""))
        _insight(msg, style)

    # ── Signal table ──────────────────────────────────────────
    st.markdown('<div class="sec-title">Khuyến nghị từng cổ phiếu</div>',
                unsafe_allow_html=True)

    if rs_df.empty:
        st.error("Không tính được RS Score.")
        return

    signals_html = ""
    for ticker, row in rs_df.iterrows():
        rs = row.get("rs_score", 50)
        rec = get_regime_recommendation(cur_regime, rs)

        # Color by recommendation
        if "STRONG BUY" in rec:   dot_color = T["green"]
        elif "BUY" in rec:         dot_color = "#7EE787"
        elif "AVOID" in rec or "SELL" in rec: dot_color = T["red"]
        else:                      dot_color = T["amber"]

        rs_cls = "up" if rs >= 70 else ("mid" if rs >= 40 else "down")
        rs_color = {"up": T["green"], "mid": T["amber"], "down": T["red"]}[rs_cls]

        signals_html += f"""
        <div class="sig-row">
            <div class="sig-ticker">{ticker}</div>
            <div class="sig-score" style="color:{rs_color}">{rs:.0f}</div>
            <div style="width:6px;height:6px;border-radius:50%;
                        background:{dot_color};flex-shrink:0;margin-top:2px"></div>
            <div class="sig-rec">{rec}</div>
        </div>"""

    st.markdown(signals_html, unsafe_allow_html=True)

    # ── Bubble chart: RS Score vs Regime fit ─────────────────
    st.markdown('<div class="sec-title">Bản đồ vị thế RS × Regime</div>',
                unsafe_allow_html=True)

    if "annual_vol" in rs_df.columns and "annual_return" in rs_df.columns:
        vols  = rs_df["annual_vol"].fillna(20).values
        rets  = rs_df["annual_return"].fillna(0).values
        rscores = rs_df["rs_score"].values

        dot_colors = []
        for rs in rscores:
            rec = get_regime_recommendation(cur_regime, rs)
            if "STRONG BUY" in rec:  dot_colors.append(T["green"])
            elif "BUY" in rec:       dot_colors.append("#7EE787")
            elif "AVOID" in rec:     dot_colors.append(T["red"])
            else:                    dot_colors.append(T["amber"])

        fig_bub = go.Figure()
        fig_bub.add_trace(go.Scatter(
            x=rscores, y=rets,
            mode="markers+text",
            text=rs_df.index.tolist(),
            textposition="top center",
            textfont=dict(size=9, family="DM Mono"),
            marker=dict(
                size=(vols / vols.max() * 25 + 8).clip(8, 30),
                color=dot_colors,
                line=dict(color=T["bg"], width=1.5),
                opacity=.85,
            ),
            customdata=list(zip(rscores, rets, vols)),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "RS Score: <b>%{customdata[0]:.1f}</b><br>"
                "Return/năm: <b>%{customdata[1]:+.1f}%</b><br>"
                "Volatility: <b>%{customdata[2]:.1f}%</b><extra></extra>"
            ),
        ))
        fig_bub.add_vline(x=70, line_dash="dot", line_color="rgba(63,185,80,.4)",
                          annotation_text="RS=70 ngưỡng mua",
                          annotation_font=dict(size=9, color=T["green"]))
        fig_bub.add_vline(x=40, line_dash="dot", line_color="rgba(210,153,34,.4)",
                          annotation_text="RS=40 ngưỡng cảnh báo",
                          annotation_font=dict(size=9, color=T["amber"]))
        fig_bub.add_hline(y=0, line_color="rgba(255,255,255,.2)", line_width=1)
        fig_bub.update_layout(
            template=PT, height=400,
            xaxis=dict(title="RS Score", range=[0, 105],
                       gridcolor="rgba(255,255,255,.05)"),
            yaxis=dict(title="Return/năm (%)",
                       gridcolor="rgba(255,255,255,.05)"),
            margin=dict(l=10, r=10, t=20, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.85)",
            showlegend=False,
        )
        st.plotly_chart(fig_bub, use_container_width=True)
        st.caption("Kích thước bong bóng = Volatility. Màu xanh = BUY signal. Màu đỏ = AVOID.")


# ============================================================
# TAB 4 — FEATURE ANALYSIS (Cluster Profiles chi tiết)
# ============================================================

def _tab_features(all_stock_data: Dict, index_df: pd.DataFrame):
    _insight(
        "<strong>Cluster Profile Analysis</strong>: Hiểu sâu đặc điểm từng nhóm cổ phiếu. "
        "Dùng để xây dựng danh mục đa dạng — chọn cổ phiếu từ nhiều cluster khác nhau "
        "thay vì chỉ tập trung vào 1 cluster (dù cluster đó tốt nhất)."
    )

    with st.spinner("Đang phân tích..."):
        km_result = run_kmeans_clustering(
            all_stock_data, n_clusters=None,
            index_df=index_df if not index_df.empty else None,
        )

    if not km_result.get("success"):
        st.error(km_result.get("error"))
        return

    cluster_df = km_result["cluster_df"]

    col_sel, _ = st.columns([2, 2])
    with col_sel:
        cluster_ids = sorted(cluster_df["cluster_ranked"].unique())
        cnames = {cid: cluster_df[cluster_df["cluster_ranked"] == cid]["cluster_name"].iloc[0]
                  for cid in cluster_ids}
        selected_cluster = st.selectbox(
            "Chọn cluster để phân tích:",
            options=cluster_ids,
            format_func=lambda x: f"{cnames[x]} (#{x})",
            key="feat_cluster",
        )

    subset = cluster_df[cluster_df["cluster_ranked"] == selected_cluster]
    color  = CLUSTER_COLORS[int(selected_cluster) % len(CLUSTER_COLORS)]

    # Auto interpretation
    from utils.ml_models import interpret_cluster_profile
    interp = interpret_cluster_profile(cluster_df, int(selected_cluster))
    _insight(f"<strong>Cluster {selected_cluster} — {cnames[selected_cluster]}</strong>: {interp}",
             "success" if selected_cluster == 0 else "")

    # Radar chart so sánh cluster vs toàn thị trường
    radar_features = ["mom_3m", "mom_12m", "annual_vol", "sharpe", "beta", "avg_vol_20"]
    exist_feat = [f for f in radar_features if f in cluster_df.columns]

    if len(exist_feat) >= 3:
        col_radar, col_box = st.columns([1, 1])

        with col_radar:
            st.markdown('<div class="sec-title">Radar — Cluster vs Toàn thị trường</div>',
                        unsafe_allow_html=True)
            labels_nice = {
                "mom_3m": "Mom 3M", "mom_12m": "Mom 12M",
                "annual_vol": "Volatility", "sharpe": "Sharpe",
                "beta": "Beta", "avg_vol_20": "Liquidity",
            }

            # Normalize mỗi feature về 0-100 để radar có nghĩa
            def _norm_series(s: pd.Series) -> pd.Series:
                mn, mx = s.min(), s.max()
                return (s - mn) / (mx - mn) * 100 if mx > mn else s * 0 + 50

            cluster_vals = [_norm_series(cluster_df[f]).loc[subset.index].mean()
                            for f in exist_feat]
            market_vals  = [50.0] * len(exist_feat)  # market = median = 50 by definition

            cats = [labels_nice.get(f, f) for f in exist_feat]
            cats_closed = cats + [cats[0]]
            cv_closed   = cluster_vals + [cluster_vals[0]]
            mv_closed   = market_vals  + [market_vals[0]]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=cv_closed, theta=cats_closed, fill="toself",
                fillcolor="rgba({},{},{},0.13)".format(*[int(color.lstrip("#")[i:i+2], 16) for i in (0,2,4)]),
                line=dict(color=color, width=2),
                name=cnames[selected_cluster],
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=mv_closed, theta=cats_closed, fill="toself",
                fillcolor="rgba(255,255,255,0.04)",
                line=dict(color="rgba(255,255,255,0.3)", width=1.5, dash="dot"),
                name="Trung bình thị trường",
            ))
            fig_radar.update_layout(
                template=PT, height=320,
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100],
                                   tickfont=dict(size=9),
                                   gridcolor="rgba(255,255,255,.08)"),
                    angularaxis=dict(tickfont=dict(size=11),
                                     gridcolor="rgba(255,255,255,.08)"),
                    bgcolor="rgba(13,17,23,.6)",
                ),
                legend=dict(font=dict(size=11), x=1.05),
                margin=dict(l=20, r=120, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_box:
            st.markdown('<div class="sec-title">Phân phối returns — Cluster vs Market</div>',
                        unsafe_allow_html=True)

            fig_box = go.Figure()
            for cid in cluster_ids:
                sub = cluster_df[cluster_df["cluster_ranked"] == cid]
                c   = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
                ret_vals = sub["mom_3m"].dropna().values if "mom_3m" in sub.columns else []
                if len(ret_vals) == 0:
                    continue
                fig_box.add_trace(go.Box(
                    y=ret_vals, name=cnames[cid],
                    marker_color=c, line_color=c,
                    fillcolor="rgba({},{},{},0.13)".format(*[int(c.lstrip("#")[i:i+2], 16) for i in (0,2,4)]),
                    boxmean="sd",
                ))
            fig_box.add_hline(y=0, line_color="rgba(255,255,255,.2)", line_dash="dot")
            fig_box.update_layout(
                template=PT, height=320,
                yaxis_title="Momentum 3M (%)",
                margin=dict(l=10, r=10, t=10, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,.8)",
            )
            st.plotly_chart(fig_box, use_container_width=True)

    # Danh sách cổ phiếu trong cluster
    st.markdown(f'<div class="sec-title">Cổ phiếu trong cluster — {cnames[selected_cluster]}</div>',
                unsafe_allow_html=True)
    show_cols = ["mom_1m", "mom_3m", "mom_12m", "annual_vol", "annual_ret", "sharpe", "beta"]
    exist_c   = [c for c in show_cols if c in subset.columns]
    nice_names = {
        "mom_1m": "Mom 1M%", "mom_3m": "Mom 3M%", "mom_12m": "Mom 12M%",
        "annual_vol": "Vol%", "annual_ret": "Ret%", "sharpe": "Sharpe", "beta": "Beta",
    }
    sub_disp = subset[exist_c].copy()
    sub_disp.columns = [nice_names.get(c, c) for c in exist_c]
    fmt2 = {c: "{:+.1f}" for c in sub_disp.columns if "%" in c}
    fmt2.update({c: "{:.2f}" for c in sub_disp.columns if c in ["Sharpe", "Beta"]})
    styled2 = (
        sub_disp.style
        .background_gradient(subset=["Sharpe"] if "Sharpe" in sub_disp.columns else [],
                              cmap="RdYlGn", vmin=-1, vmax=2)
        .background_gradient(subset=["Mom 3M%"] if "Mom 3M%" in sub_disp.columns else [],
                              cmap="RdYlGn", vmin=-20, vmax=30)
        .format(fmt2, na_rep="—")
    )
    st.dataframe(styled2, use_container_width=True, height=min(400, len(subset) * 38 + 40))


# ============================================================
# ENTRY POINT
# ============================================================

def show_ml_analysis():
    """Hàm chính — được gọi từ app.py khi user chọn 'ML Analysis'."""

    _inject_css()

    st.markdown("""
    <div class="ml-header">
        <div style="margin-bottom:10px;">
            <span class="ml-tag">K-MEANS</span>
            <span class="ml-tag">HMM REGIME</span>
            <span class="ml-tag">PCA</span>
            <span class="ml-tag">SIGNAL</span>
        </div>
        <h1>🤖 ML / AI Analysis</h1>
        <p>Phân cụm hành vi cổ phiếu · Nhận diện trạng thái thị trường · Tổng hợp tín hiệu giao dịch</p>
    </div>
    """, unsafe_allow_html=True)

    period = st.session_state.get("period", "1y")

    # ── Load dữ liệu toàn bộ 1 lần ──────────────────────────
    all_tickers = list(dict.fromkeys(
        [t for tks in VIETNAM_STOCKS.values() for t in tks]
    ))

    ph = st.empty()
    ph.info(f"⏳ Đang tải {len(all_tickers)} cổ phiếu ({period})...")

    with st.spinner(""):
        all_stock_data = load_stock_data(all_tickers, period=period)
        index_df       = load_market_index(period=period)

    n_loaded = len(all_stock_data)
    if n_loaded == 0:
        ph.error("❌ Không tải được dữ liệu. Kiểm tra kết nối.")
        return

    ph.success(f"✅ Đã tải **{n_loaded}/{len(all_tickers)}** cổ phiếu · Giai đoạn: **{period}**")

    # ── Tabs ─────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔵 Stock Clustering",
        "🌊 Regime Detection",
        "⚡ Regime × RS Signal",
        "🔬 Feature Analysis",
    ])

    with tab1:
        try:
            _tab_clustering(all_stock_data, index_df)
        except Exception as e:
            st.error(f"Lỗi Clustering: {e}")
            st.exception(e)

    with tab2:
        try:
            _tab_regime(all_stock_data, index_df)
        except Exception as e:
            st.error(f"Lỗi Regime Detection: {e}")
            st.exception(e)

    with tab3:
        try:
            _tab_regime_rs(all_stock_data, index_df)
        except Exception as e:
            st.error(f"Lỗi Regime × RS: {e}")
            st.exception(e)

    with tab4:
        try:
            _tab_features(all_stock_data, index_df)
        except Exception as e:
            st.error(f"Lỗi Feature Analysis: {e}")
            st.exception(e)

    st.markdown("""
    <div class="disclaimer">
        ⚠️ Kết quả ML dựa trên dữ liệu lịch sử. Regime detection không phải dự báo —
        chỉ là quan sát trạng thái hiện tại. Không phải tư vấn đầu tư.
    </div>
    """, unsafe_allow_html=True)