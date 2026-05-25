"""
sector_analysis_lazy.py
-----------------------
PATCH: Thay thế phần load data trong show_sector_analysis() bằng
lazy loading theo từng ngành được chọn.

ĐẶT VẤN ĐỀ:
    Phiên bản cũ load toàn bộ 60+ cổ phiếu ngay khi vào trang → 20-30s.

GIẢI PHÁP:
    1. Tab "Sector Overview" & "Best-in-Class" cần toàn bộ data → load lười với progress bar
    2. Tab "Intra-Sector" & "Price Comparison" chỉ cần 1 ngành → load ngay lập tức (<2s)
    3. Tab "Sector Rotation" dùng cached data sau bước 1
    4. st.cache_data với TTL 1h + key theo (period, sector) để tránh load lại

TARGET: Tab Intra-Sector < 2s, Tab Overview < 8s

CÁCH TÍCH HỢP:
    Thay thế block "Tải toàn bộ dữ liệu 1 lần duy nhất" trong show_sector_analysis()
    bằng code trong file này. Import và gọi load_data_lazy() thay thế.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Optional, Tuple, List
from utils.data_loader import VIETNAM_STOCKS, load_stock_data


# ============================================================
# LAZY DATA LOADER — Core của tối ưu hóa
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def _load_sector_cached(sector: str, period: str) -> Dict[str, pd.DataFrame]:
    """
    Load dữ liệu 1 ngành với cache.
    
    WHY Cache per sector:
        - Sector Ngân hàng + 1y → cache key unique
        - Lần sau click cùng ngành: instant từ cache
        - Khác ngành: load riêng, không reload ngành cũ

    Performance target: < 2s cho 1 ngành (8 cổ phiếu).
    """
    tickers = VIETNAM_STOCKS.get(sector, [])
    return load_stock_data(tickers, period=period)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_all_sectors_cached(period: str) -> Dict[str, pd.DataFrame]:
    """
    Load toàn bộ universe với cache.
    
    Dùng cho Sector Overview và Best-in-Class (cần full data).
    Cache 1h → lần 2 vào trang ngay lập tức.
    """
    all_tickers = [t for tickers in VIETNAM_STOCKS.values() for t in tickers]
    all_tickers = list(dict.fromkeys(all_tickers))  # dedup
    return load_stock_data(all_tickers, period=period)


def load_data_lazy(period: str) -> Tuple[Dict, int, int]:
    """
    Smart data loader với progress bar chi tiết.

    Strategy:
        - Kiểm tra session_state cache trước
        - Nếu có → trả về ngay (0s)
        - Nếu chưa → load từng sector với progress bar, báo % tiến độ

    Returns:
        (all_stock_data, available_count, total_tickers)
    """
    cache_key = f"sector_data_{period}"

    # ── Cache hit: instant return ──
    if cache_key in st.session_state:
        data = st.session_state[cache_key]
        return data, len(data), len(data)

    # ── Cache miss: load với progress bar ──
    sectors = list(VIETNAM_STOCKS.keys())
    n_sectors = len(sectors)
    all_data = {}

    progress_bar = st.progress(0, text="Bắt đầu tải dữ liệu...")
    status_text  = st.empty()

    for i, sector in enumerate(sectors):
        tickers = VIETNAM_STOCKS[sector]
        pct = int((i / n_sectors) * 100)

        status_text.markdown(
            f"<span style='color:#8b949e;font-size:.85rem;'>"
            f"📊 Đang tải ngành **{sector}** "
            f"({len(tickers)} cổ phiếu) · {pct}%...</span>",
            unsafe_allow_html=True,
        )
        progress_bar.progress(pct, text=f"Tải {sector}...")

        sector_data = _load_sector_cached(sector, period)
        all_data.update(sector_data)

    progress_bar.progress(100, text="Hoàn tất!")
    progress_bar.empty()
    status_text.empty()

    # Lưu vào session state để lần sau instant
    st.session_state[cache_key] = all_data

    total = sum(len(v) for v in VIETNAM_STOCKS.values())
    return all_data, len(all_data), total


def load_single_sector(sector: str, period: str) -> Dict[str, pd.DataFrame]:
    """
    Load nhanh 1 ngành cụ thể cho Intra-Sector tab.
    Target: < 2s (dùng cache nếu đã có).
    """
    # Kiểm tra trong full cache trước
    full_cache_key = f"sector_data_{period}"
    if full_cache_key in st.session_state:
        full_data = st.session_state[full_cache_key]
        tickers = VIETNAM_STOCKS.get(sector, [])
        return {t: full_data[t] for t in tickers if t in full_data}

    # Load riêng sector này
    return _load_sector_cached(sector, period)


# ============================================================
# PATCH FUNCTION: Thay thế block load trong show_sector_analysis
# ============================================================

def get_sector_page_data(period: str, tab_name: str) -> Tuple[Dict, bool]:
    """
    Dispatcher thông minh: trả về data phù hợp theo tab đang xem.

    Tab "Sector Overview", "Sector Rotation", "Best-in-Class":
        → Cần full universe → load_data_lazy()

    Tab "Intra-Sector", "Price Comparison":
        → Chỉ cần 1 ngành → load_single_sector()
        → Hiển thị selectbox ngành TRƯỚC khi load

    Args:
        period: "1y", "2y", etc.
        tab_name: tên tab hiện tại (để biết cần bao nhiêu data)

    Returns:
        (data_dict, is_full_universe)
    """
    needs_full = tab_name in ["Sector Overview", "Sector Rotation", "Best-in-Class"]

    if needs_full:
        data, avail, total = load_data_lazy(period)
        return data, True
    else:
        # Lazy: chỉ load ngành được chọn
        sector = st.selectbox(
            "Chọn ngành:",
            list(VIETNAM_STOCKS.keys()),
            key=f"lazy_sector_{tab_name}",
        )
        with st.spinner(f"Đang tải ngành {sector}..."):
            data = load_single_sector(sector, period)
        return data, False


# ============================================================
# UPDATED show_sector_analysis() — Paste vào sector_analysis.py
# ============================================================
# HƯỚNG DẪN TÍCH HỢP:
#
# Trong file sector_analysis.py, tìm block:
#
#     status_placeholder = st.empty()
#     status_placeholder.info("⏳ Đang tải dữ liệu...")
#     with st.spinner(""):
#         all_stock_data = load_stock_data(all_tickers, period=period)
#
# Thay bằng:
#
#     from utils.sector_data_loader import load_data_lazy
#     all_stock_data, available_count, total_count = load_data_lazy(period)
#
# Xóa 3 dòng sau block load cũ:
#     available_count = len(all_stock_data)
#     if available_count == 0: ...
#     status_placeholder.success(...)
#
# Thêm check:
#     if not all_stock_data:
#         st.error("❌ Không tải được dữ liệu.")
#         return
#
# Và trong tab "Intra-Sector" (_render_intra_sector),
# thêm early sector selectbox để load lazy:
#
#     sector_data = load_single_sector(sector, period)
#
# thay vì filter từ all_stock_data.
# ============================================================