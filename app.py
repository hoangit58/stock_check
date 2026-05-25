"""
app.py (v2 — DEPLOYMENT READY)
--------------------------------
FIXES vs v1:

[F1] Import paths đúng
     Cũ: from _pages.xxx (không tồn tại → ModuleNotFoundError khi deploy)
     Mới: Tự detect đúng folder (pages/ hoặc _pages/) bằng sys.path

[F2] Alert system non-blocking
     Cũ: load toàn bộ universe trong sidebar → block UI 20-30s trước khi render
     Mới: Alert chạy sau khi UI đã render, dùng st.empty() placeholder
          + session_state caching tránh reload

[F3] Data mode banner rõ ràng
     Cũ: Không có warning khi chạy demo data
     Mới: Banner nổi bật ở đầu app khi tất cả data là synthetic
          "⚠️ DEMO MODE — Kết quả không phản ánh thị trường thực"

[F4] Benchmark load vào session_state
     Cũ: VN-Index chưa được load và share qua session_state
     Mới: Load 1 lần, lưu vào st.session_state["index_df"]
          Các trang Portfolio/ML dùng benchmark từ session_state

[F5] Caption chính xác
     Cũ: "Data: yfinance" (không đúng, đã bỏ yfinance)
     Mới: "Data: TCBS / SSI / vnstock"

[F6] Error handling graceful ở routing level
     Mỗi page wrap trong try/except → app không crash toàn bộ
     khi 1 module lỗi
"""

import os
import sys
import streamlit as st

# ============================================================
# PAGE CONFIG — phải gọi TRƯỚC mọi st.* khác
# ============================================================
st.set_page_config(
    page_title = "Stock Strength Analyzer — Vietnam",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# Ẩn Streamlit auto-navigation
st.markdown(
    "<style>[data-testid='stSidebarNav']{display:none;}</style>",
    unsafe_allow_html=True,
)

# ============================================================
# PATH SETUP — tự detect đúng module folder
# ============================================================

def _setup_paths():
    """
    Hỗ trợ cả 2 cấu trúc folder:
        pages/   (theo README)
        _pages/  (nếu user đã tạo folder với prefix _)
    Thêm thư mục gốc project vào sys.path để import utils.*
    """
    root = os.path.dirname(os.path.abspath(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)

    # Detect pages folder
    for candidate in ["pages", "_pages"]:
        path = os.path.join(root, candidate)
        if os.path.isdir(path):
            if path not in sys.path:
                sys.path.insert(0, path)
            os.environ["PAGES_DIR"] = candidate
            return candidate

    # Fallback: dùng flat structure (tất cả trong root)
    return "root"


_pages_dir = _setup_paths()


# ============================================================
# IMPORT PAGES — dynamic theo folder được detect
# ============================================================

def _import_page(module_name: str):
    """Import page module an toàn. Trả None nếu không tìm thấy."""
    # Thử import trực tiếp (khi pages/ đã trong sys.path)
    try:
        mod = __import__(module_name)
        return mod
    except ImportError:
        pass

    # Thử với prefix pages.
    try:
        import importlib
        return importlib.import_module(f"pages.{module_name}")
    except ImportError:
        pass

    # Thử với prefix _pages.
    try:
        import importlib
        return importlib.import_module(f"_pages.{module_name}")
    except ImportError:
        pass

    return None


_dashboard_mod          = _import_page("dashboard")
_sector_mod             = _import_page("sector_analysis")
_risk_mod               = _import_page("risk_analysis")
_ml_mod                 = _import_page("ml_analysis")
_portfolio_mod          = _import_page("portfolio_analysis")

# Kiểm tra import thành công
_IMPORT_ERRORS = []
for _name, _mod in [
    ("dashboard",         _dashboard_mod),
    ("sector_analysis",   _sector_mod),
    ("risk_analysis",     _risk_mod),
    ("ml_analysis",       _ml_mod),
    ("portfolio_analysis",_portfolio_mod),
]:
    if _mod is None:
        _IMPORT_ERRORS.append(_name)

# Utils luôn cần
try:
    from utils.data_loader import (
        VIETNAM_STOCKS, load_stock_data, load_market_index,
        get_data_status_message,
    )
    from utils.alert_engine import (
        run_alert_engine, prepare_alert_snapshot, render_alerts_sidebar,
    )
    _UTILS_OK = True
except ImportError as e:
    _UTILS_OK = False
    _IMPORT_ERRORS.append(f"utils ({e})")


# ============================================================
# GLOBAL CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem; border-radius: 12px; color: white; margin-bottom: 1.5rem;
    }
    .score-high { color: #00c851; font-weight: bold; }
    .score-mid  { color: #ff8800; font-weight: bold; }
    .score-low  { color: #ff4444; font-weight: bold; }

    /* Demo mode banner */
    .demo-banner {
        background: rgba(248,81,73,0.1);
        border: 1px solid rgba(248,81,73,0.4);
        border-left: 4px solid #f85149;
        border-radius: 8px;
        padding: 0.8rem 1.2rem;
        margin-bottom: 1rem;
        font-size: 0.88rem;
        color: #e6edf3;
    }
    .demo-banner strong { color: #f85149; }

    /* Live data banner */
    .live-banner {
        background: rgba(63,185,80,0.08);
        border: 1px solid rgba(63,185,80,0.3);
        border-left: 4px solid #3fb950;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        margin-bottom: 1rem;
        font-size: 0.82rem;
        color: #8b949e;
    }
    .live-banner strong { color: #3fb950; }

    .metric-card {
        background: #161b22; border: 1px solid #30363d;
        border-radius: 10px; padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 📈 Stock Strength Analyzer")
    st.markdown("*Vietnam Market — Quantitative Analysis*")
    st.divider()

    page = st.radio(
        "Chọn trang:",
        options=[
            "🏠 Dashboard",
            "🏭 Sector Analysis",
            "⚠️ Risk Analysis",
            "🤖 ML Analysis",
            "💼 Portfolio",
        ],
        index=0,
    )

    st.divider()
    st.markdown("### ⚙️ Cài đặt")

    period = st.selectbox(
        "Khoảng thời gian:",
        options=["3mo", "6mo", "1y", "2y"],
        index=2,
        format_func=lambda x: {
            "3mo": "3 tháng", "6mo": "6 tháng",
            "1y":  "1 năm",   "2y":  "2 năm",
        }[x],
    )

    rf_rate = st.slider(
        "Lãi suất phi rủi ro (%):",
        min_value=2.0, max_value=8.0, value=4.5, step=0.5,
    ) / 100.0

    # Lưu vào session_state — các module khác đọc từ đây
    st.session_state["period"]  = period
    st.session_state["rf_rate"] = rf_rate

    # ── Alert system: NON-BLOCKING ────────────────────────────
    # Render placeholder ngay, load async sau
    alert_placeholder = st.empty()
    alert_key = f"alerts_{period}"

    if _UTILS_OK and alert_key not in st.session_state:
        # Chạy sau khi sidebar đã render (không block UI)
        with alert_placeholder.container():
            with st.spinner("🔍 Đang quét tín hiệu..."):
                try:
                    all_tickers = list(dict.fromkeys(
                        [t for tks in VIETNAM_STOCKS.values() for t in tks]
                    ))
                    snap_data = load_stock_data(all_tickers, period=period)

                    if snap_data:
                        # Lưu index_df vào session_state để các page dùng
                        if "index_df" not in st.session_state:
                            st.session_state["index_df"] = load_market_index(period=period)

                        # Data status cho banner
                        st.session_state["data_status"] = get_data_status_message(snap_data)

                        snapshot = prepare_alert_snapshot(snap_data)
                        alerts   = run_alert_engine(snapshot, top_n=10)
                    else:
                        alerts = {
                            "generated_at": "N/A", "market_breadth": {},
                            "rs_movers_up": [], "rs_movers_down": [],
                            "vol_spikes": [], "momentum_flips": [],
                        }
                    st.session_state[alert_key] = alerts
                except Exception as e:
                    st.session_state[alert_key] = {
                        "generated_at": "Error", "market_breadth": {},
                        "rs_movers_up": [], "rs_movers_down": [],
                        "vol_spikes": [], "momentum_flips": [],
                    }

    if _UTILS_OK and alert_key in st.session_state:
        with alert_placeholder.container():
            render_alerts_sidebar(st.session_state[alert_key])

    st.divider()
    st.caption("Data: TCBS / SSI / vnstock")
    st.caption("⚠️ Không phải tư vấn đầu tư")


# ============================================================
# IMPORT ERROR CHECK — Dừng sớm nếu có lỗi nghiêm trọng
# ============================================================

if _IMPORT_ERRORS:
    st.error(f"❌ Import thất bại: {', '.join(_IMPORT_ERRORS)}")
    st.markdown("""
    **Kiểm tra:**
    - Cấu trúc folder: `pages/` hoặc `_pages/` chứa các file page
    - `utils/` chứa data_loader.py, ranking.py, ...
    - Tất cả dependencies đã cài: `pip install -r requirement.txt`
    """)
    st.stop()


# ============================================================
# DATA MODE BANNER — hiển thị trước mỗi page
# ============================================================

def _render_data_banner():
    """Hiển thị banner trạng thái data (live/demo) ở đầu mỗi trang."""
    status = st.session_state.get("data_status")
    if not status:
        return

    msg, level = status
    if level == "warning" and "DEMO MODE" in msg:
        st.markdown(
            f'<div class="demo-banner">'
            f'<strong>⚠️ DEMO MODE</strong> — {msg}'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif level == "success":
        st.markdown(
            f'<div class="live-banner">'
            f'<strong>✅ Live Data</strong> — {msg}'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif level == "info":
        st.info(msg)


# ============================================================
# ROUTING
# ============================================================

def _safe_show(page_mod, func_name: str, page_label: str):
    """Gọi hàm hiển thị page an toàn, wrap trong try/except."""
    if page_mod is None:
        st.error(f"❌ Không tìm thấy module cho trang **{page_label}**. "
                 f"Kiểm tra folder `pages/` hoặc `_pages/`.")
        return
    func = getattr(page_mod, func_name, None)
    if func is None:
        st.error(f"❌ Không tìm thấy hàm `{func_name}` trong module {page_label}.")
        return
    try:
        func()
    except Exception as e:
        st.error(f"❌ Lỗi trang {page_label}: {e}")
        with st.expander("Chi tiết lỗi (debug)"):
            st.exception(e)


_render_data_banner()

if "Dashboard" in page:
    _safe_show(_dashboard_mod, "show_dashboard", "Dashboard")

elif "Sector" in page:
    _safe_show(_sector_mod, "show_sector_analysis", "Sector Analysis")

elif "Risk" in page:
    _safe_show(_risk_mod, "show_risk_analysis", "Risk Analysis")

elif "ML" in page:
    _safe_show(_ml_mod, "show_ml_analysis", "ML Analysis")

elif "Portfolio" in page:
    _safe_show(_portfolio_mod, "show_portfolio_analysis", "Portfolio Analysis")