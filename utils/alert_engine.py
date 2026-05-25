"""
alert_engine.py
---------------
Hệ thống cảnh báo tín hiệu RS — chạy mỗi lần user mở app.

LOẠI CẢNH BÁO:
    1. RS Movers     — Cổ phiếu vừa vào/ra Top 10 so với phiên trước
    2. Vol Spike     — GARCH conditional vol tăng > 2x trung bình 20 phiên
    3. Momentum Flip — Cổ phiếu chuyển từ momentum âm → dương (bullish cross)
    4. Sector Leader — Ngành thay đổi vị trí dẫn đầu

TỐI ƯU HIỆU NĂNG:
    - Dùng st.cache_data với TTL 1 giờ: chỉ tính lại 1 lần/giờ
    - Dùng vectorized numpy/pandas thay vì loop
    - Tính RS Score nhanh (chỉ momentum, bỏ qua GARCH nặng)
"""

import pandas as pd
import numpy as np
import streamlit as st
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# FAST RS SCORE — Phiên bản nhẹ cho alert (bỏ GARCH)
# ============================================================

def _fast_rs_score(prices: pd.Series) -> float:
    """
    Tính RS Score nhanh chỉ dùng momentum (không dùng GARCH/heavy models).

    WHY: Alert chạy cho toàn bộ universe (~60 cổ phiếu) mỗi lần load.
         Dùng full RS Score với GARCH sẽ mất 30-60s → UX tệ.
         Fast version chỉ mất ~1s cho toàn bộ universe.
    """
    if len(prices) < 22:
        return 50.0  # Neutral nếu không đủ data

    current = prices.iloc[-1]

    def mom(n: int) -> float:
        if len(prices) < n or prices.iloc[-n] <= 0:
            return np.nan
        return (current / prices.iloc[-n] - 1) * 100

    m1, m3, m6, m12 = mom(22), mom(66), mom(132), mom(252)

    vals = [(0.10, m1), (0.20, m3), (0.30, m6), (0.40, m12)]
    valid = [(w, v) for w, v in vals if v is not None and not np.isnan(v)]

    if not valid:
        return 50.0

    total_w = sum(w for w, _ in valid)
    return sum(w * v for w, v in valid) / total_w


def _detect_vol_spike(returns: pd.Series, spike_factor: float = 2.0) -> Optional[dict]:
    """
    Phát hiện volatility spike: Vol hiện tại > spike_factor × Vol trung bình.

    Args:
        returns: Log returns series
        spike_factor: Ngưỡng spike (mặc định 2.0 = vol tăng gấp 2 lần)

    Returns:
        dict thông tin spike hoặc None nếu không có spike
    """
    if len(returns) < 30:
        return None

    # Vol rolling 5 phiên (vol "hiện tại")
    recent_vol = returns.tail(5).std() * np.sqrt(252) * 100

    # Vol rolling 20 phiên (baseline)
    baseline_vol = returns.tail(20).std() * np.sqrt(252) * 100

    if baseline_vol <= 0:
        return None

    vol_ratio = recent_vol / baseline_vol

    if vol_ratio >= spike_factor:
        return {
            "current_vol": round(recent_vol, 1),
            "baseline_vol": round(baseline_vol, 1),
            "spike_ratio": round(vol_ratio, 2),
            "severity": "🔴 Critical" if vol_ratio >= 3 else "🟠 High",
        }
    return None


def _detect_momentum_flip(prices: pd.Series) -> Optional[str]:
    """
    Phát hiện Momentum Flip: MA20 vừa cắt qua MA50.

    WHY: Golden Cross (MA20 > MA50 sau khi từng MA20 < MA50) là tín hiệu
         momentum flip bullish được biết đến rộng rãi trong kỹ thuật.

    Returns:
        "bullish" | "bearish" | None
    """
    if len(prices) < 55:
        return None

    ma20 = prices.rolling(20).mean()
    ma50 = prices.rolling(50).mean()

    # Chỉ cần 2 phiên cuối để detect crossover
    if len(ma20.dropna()) < 2 or len(ma50.dropna()) < 2:
        return None

    prev_above = ma20.iloc[-2] > ma50.iloc[-2]
    curr_above = ma20.iloc[-1] > ma50.iloc[-1]

    if not prev_above and curr_above:
        return "bullish"   # Golden Cross
    elif prev_above and not curr_above:
        return "bearish"   # Death Cross
    return None


# ============================================================
# MAIN ALERT ENGINE
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def run_alert_engine(
    stock_data_snapshot: Dict[str, Dict],  # {ticker: {close: list, returns: list}}
    top_n: int = 10,
) -> Dict:
    """
    Chạy toàn bộ alert checks và trả về dict cảnh báo.

    Args:
        stock_data_snapshot: Snapshot data đơn giản (serializable để cache)
        top_n: Ngưỡng "Top N" để detect movers

    Returns:
        dict với các loại alert và summary stats

    NOTE: Nhận snapshot dict thay vì DataFrame trực tiếp để tương thích
          với st.cache_data (DataFrame không hashable tốt).
    """
    alerts = {
        "rs_movers_up":    [],  # Vào Top N
        "rs_movers_down":  [],  # Ra khỏi Top N
        "vol_spikes":      [],  # Vol spike
        "momentum_flips":  [],  # MA crossover
        "sector_leaders":  {},  # Ngành dẫn đầu
        "generated_at":    datetime.now().strftime("%H:%M %d/%m/%Y"),
        "universe_count":  0,
        "market_breadth":  {},  # % cổ phiếu tăng/giảm
    }

    if not stock_data_snapshot:
        return alerts

    # ── 1. Tính RS Score cho toàn bộ universe ──
    scores_today:    Dict[str, float] = {}
    scores_yesterday: Dict[str, float] = {}

    market_positives = 0
    market_total     = 0

    for ticker, snap in stock_data_snapshot.items():
        prices  = pd.Series(snap.get("close", []))
        returns = pd.Series(snap.get("returns", []))

        if len(prices) < 22:
            continue

        market_total += 1

        # RS Score hôm nay
        scores_today[ticker] = _fast_rs_score(prices)

        # RS Score "hôm qua" (dùng data bỏ phiên cuối)
        scores_yesterday[ticker] = _fast_rs_score(prices.iloc[:-1])

        # Market breadth: returns 5 phiên
        if len(returns) >= 5:
            recent_5d = (prices.iloc[-1] / prices.iloc[-5] - 1) * 100
            if recent_5d > 0:
                market_positives += 1

        # ── 2. Vol Spike Detection ──
        spike = _detect_vol_spike(returns)
        if spike:
            alerts["vol_spikes"].append({
                "ticker": ticker,
                **spike,
            })

        # ── 3. Momentum Flip Detection ──
        flip = _detect_momentum_flip(prices)
        if flip:
            alerts["momentum_flips"].append({
                "ticker": ticker,
                "signal": flip,
                "ma20": round(prices.rolling(20).mean().iloc[-1], 0),
                "ma50": round(prices.rolling(50).mean().iloc[-1], 0),
                "price": round(prices.iloc[-1], 0),
            })

    alerts["universe_count"] = market_total

    # ── 4. RS Movers: So sánh ranking hôm nay vs hôm qua ──
    if scores_today and len(scores_today) >= top_n:
        # Sort theo score
        rank_today     = sorted(scores_today,     key=scores_today.get,     reverse=True)
        rank_yesterday = sorted(scores_yesterday, key=scores_yesterday.get, reverse=True)

        top_today     = set(rank_today[:top_n])
        top_yesterday = set(rank_yesterday[:top_n])

        # Vừa vào Top N
        entered = top_today - top_yesterday
        for ticker in entered:
            score = scores_today.get(ticker, 0)
            alerts["rs_movers_up"].append({
                "ticker": ticker,
                "score": round(score, 1),
                "rank_today": rank_today.index(ticker) + 1,
                "message": f"📈 {ticker} vừa vào Top {top_n} (Score: {score:.1f})",
            })

        # Vừa ra khỏi Top N
        exited = top_yesterday - top_today
        for ticker in exited:
            score = scores_today.get(ticker, 0)
            alerts["rs_movers_down"].append({
                "ticker": ticker,
                "score": round(score, 1),
                "message": f"📉 {ticker} vừa rời Top {top_n} (Score: {score:.1f})",
            })

    # ── 5. Market Breadth ──
    breadth_pct = (market_positives / market_total * 100) if market_total > 0 else 0
    alerts["market_breadth"] = {
        "positive_count": market_positives,
        "total_count": market_total,
        "breadth_pct": round(breadth_pct, 1),
        "signal": (
            "🟢 Bullish Breadth" if breadth_pct >= 60 else
            "🔴 Bearish Breadth" if breadth_pct <= 40 else
            "⚪ Neutral"
        ),
    }

    # ── 6. Sort alerts by severity ──
    alerts["vol_spikes"].sort(key=lambda x: x.get("spike_ratio", 0), reverse=True)

    return alerts


def prepare_alert_snapshot(stock_data: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
    """
    Chuyển đổi stock_data DataFrame sang format serializable cho cache.

    WHY: st.cache_data yêu cầu input có thể hash được.
         DataFrame không hash được nhưng dict of lists thì được.
    """
    snapshot = {}
    for ticker, df in stock_data.items():
        if df is None or df.empty:
            continue
        snapshot[ticker] = {
            "close":   df["close"].tolist() if "close" in df.columns else [],
            "returns": df["returns"].tolist() if "returns" in df.columns else [],
        }
    return snapshot


# ============================================================
# STREAMLIT RENDER: Hiển thị alerts trong sidebar
# ============================================================

def render_alerts_sidebar(alerts: Dict) -> None:
    """
    Render Today's Alerts trong Streamlit sidebar.

    Style: Compact, dùng emoji và màu sắc để phân loại nhanh.
    Không dùng expander để tránh click thêm — user thấy ngay.
    """
    THEME_GREEN  = "#3fb950"
    THEME_RED    = "#f85149"
    THEME_AMBER  = "#d29922"
    THEME_PURPLE = "#bc8cff"
    THEME_BLUE   = "#58a6ff"
    THEME_BG     = "#0d1117"
    THEME_BORDER = "#30363d"

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"### 🔔 Today's Alerts"
        f"\n<small style='color:#8b949e'>Cập nhật: {alerts.get('generated_at','')}</small>",
        unsafe_allow_html=True,
    )

    # ── Market Breadth ──
    breadth = alerts.get("market_breadth", {})
    if breadth:
        signal = breadth.get("signal", "")
        pct    = breadth.get("breadth_pct", 0)
        color  = THEME_GREEN if pct >= 60 else (THEME_RED if pct <= 40 else "#8b949e")
        st.sidebar.markdown(
            f"<div style='background:{THEME_BG};border:1px solid {THEME_BORDER};"
            f"border-radius:8px;padding:8px 10px;margin-bottom:8px;'>"
            f"<span style='font-size:0.75rem;color:#8b949e;font-family:monospace;'>"
            f"MARKET BREADTH</span><br>"
            f"<span style='color:{color};font-weight:600;font-size:0.9rem;'>{signal}</span>"
            f"<span style='color:#8b949e;font-size:0.75rem;'> · {breadth.get('positive_count',0)}"
            f"/{breadth.get('total_count',0)} tăng</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── RS Movers Up ──
    movers_up = alerts.get("rs_movers_up", [])
    if movers_up:
        items_html = "".join(
            f"<div style='display:flex;justify-content:space-between;margin:2px 0;'>"
            f"<span style='font-family:monospace;font-weight:600;color:{THEME_GREEN}'>"
            f"↑ {m['ticker']}</span>"
            f"<span style='color:#8b949e;font-size:0.75rem;'>#{m['rank_today']} · {m['score']}</span>"
            f"</div>"
            for m in movers_up[:5]
        )
        st.sidebar.markdown(
            f"<div style='background:{THEME_BG};border:1px solid {THEME_BORDER};"
            f"border-left:3px solid {THEME_GREEN};"
            f"border-radius:8px;padding:8px 10px;margin-bottom:8px;'>"
            f"<span style='font-size:0.72rem;color:#8b949e;font-family:monospace;'>"
            f"MỚI VÀO TOP 10 ✅</span>"
            f"{items_html}</div>",
            unsafe_allow_html=True,
        )

    # ── RS Movers Down ──
    movers_down = alerts.get("rs_movers_down", [])
    if movers_down:
        items_html = "".join(
            f"<div style='display:flex;justify-content:space-between;margin:2px 0;'>"
            f"<span style='font-family:monospace;font-weight:600;color:{THEME_RED}'>"
            f"↓ {m['ticker']}</span>"
            f"<span style='color:#8b949e;font-size:0.75rem;'>{m['score']}</span>"
            f"</div>"
            for m in movers_down[:5]
        )
        st.sidebar.markdown(
            f"<div style='background:{THEME_BG};border:1px solid {THEME_BORDER};"
            f"border-left:3px solid {THEME_RED};"
            f"border-radius:8px;padding:8px 10px;margin-bottom:8px;'>"
            f"<span style='font-size:0.72rem;color:#8b949e;font-family:monospace;'>"
            f"RỜI TOP 10 ⚠️</span>"
            f"{items_html}</div>",
            unsafe_allow_html=True,
        )

    # ── Vol Spikes ──
    vol_spikes = alerts.get("vol_spikes", [])
    if vol_spikes:
        items_html = "".join(
            f"<div style='display:flex;justify-content:space-between;margin:2px 0;'>"
            f"<span style='font-family:monospace;font-weight:600;color:{THEME_AMBER}'>"
            f"⚡ {v['ticker']}</span>"
            f"<span style='color:#8b949e;font-size:0.75rem;'>"
            f"×{v['spike_ratio']} · {v['current_vol']:.0f}%</span>"
            f"</div>"
            for v in vol_spikes[:4]
        )
        st.sidebar.markdown(
            f"<div style='background:{THEME_BG};border:1px solid {THEME_BORDER};"
            f"border-left:3px solid {THEME_AMBER};"
            f"border-radius:8px;padding:8px 10px;margin-bottom:8px;'>"
            f"<span style='font-size:0.72rem;color:#8b949e;font-family:monospace;'>"
            f"VOL SPIKE 🔥</span>"
            f"{items_html}</div>",
            unsafe_allow_html=True,
        )

    # ── Momentum Flips ──
    flips = alerts.get("momentum_flips", [])
    bullish_flips = [f for f in flips if f.get("signal") == "bullish"]
    bearish_flips = [f for f in flips if f.get("signal") == "bearish"]

    if bullish_flips or bearish_flips:
        items_html = ""
        for f in (bullish_flips + bearish_flips)[:4]:
            color = THEME_GREEN if f["signal"] == "bullish" else THEME_RED
            icon  = "☀️" if f["signal"] == "bullish" else "🌙"
            items_html += (
                f"<div style='display:flex;justify-content:space-between;margin:2px 0;'>"
                f"<span style='font-family:monospace;font-weight:600;color:{color}'>"
                f"{icon} {f['ticker']}</span>"
                f"<span style='color:#8b949e;font-size:0.75rem;'>MA cross</span>"
                f"</div>"
            )
        st.sidebar.markdown(
            f"<div style='background:{THEME_BG};border:1px solid {THEME_BORDER};"
            f"border-left:3px solid {THEME_PURPLE};"
            f"border-radius:8px;padding:8px 10px;margin-bottom:8px;'>"
            f"<span style='font-size:0.72rem;color:#8b949e;font-family:monospace;'>"
            f"MOMENTUM FLIP 🔄</span>"
            f"{items_html}</div>",
            unsafe_allow_html=True,
        )

    # ── No alerts message ──
    total_alerts = (len(movers_up) + len(movers_down) +
                    len(vol_spikes) + len(bullish_flips) + len(bearish_flips))

    if total_alerts == 0:
        st.sidebar.markdown(
            f"<div style='background:{THEME_BG};border:1px solid {THEME_BORDER};"
            f"border-radius:8px;padding:8px 10px;text-align:center;'>"
            f"<span style='color:#8b949e;font-size:0.8rem;'>✅ Không có tín hiệu đặc biệt</span>"
            f"</div>",
            unsafe_allow_html=True,
        )