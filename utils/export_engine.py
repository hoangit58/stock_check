"""
export_engine.py
----------------
Module xuất báo cáo PDF và Excel cho Portfolio Analysis và Risk Analysis.

THƯ VIỆN:
    - fpdf2 (fpdf): Tạo PDF nhẹ, không cần LaTeX/Pandoc
    - openpyxl: Excel .xlsx với format chuyên nghiệp
    - io.BytesIO: Trả về bytes để st.download_button dùng được

DESIGN:
    PDF: Tóm tắt executive summary (1-2 trang) — dành cho trình bày
    Excel: Chi tiết đầy đủ với nhiều sheet — dành cho phân tích sâu
"""

import io
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional

# ── PDF ──
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

# ── Excel ──
try:
    import openpyxl
    from openpyxl.styles import (
        PatternFill, Font, Alignment, Border, Side, numbers
    )
    from openpyxl.utils import get_column_letter
    from openpyxl.chart import BarChart, Reference
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False


# ============================================================
# PDF EXPORT
# ============================================================

class _VietnamesePDF(FPDF):
    """PDF class với header/footer tuỳ chỉnh và hỗ trợ Unicode."""

    def __init__(self, report_title: str = "Quantitative Analysis Report"):
        super().__init__()
        self.report_title = report_title
        self.set_auto_page_break(auto=True, margin=15)

    def header(self):
        # Logo / Brand
        self.set_fill_color(13, 17, 23)         # Dark background
        self.rect(0, 0, 210, 18, "F")
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(255, 255, 255)
        self.set_xy(10, 5)
        self.cell(0, 8, self.report_title, align="L")

        # Ngày giờ
        self.set_font("Helvetica", "", 8)
        self.set_text_color(150, 150, 150)
        self.set_xy(0, 5)
        ts = datetime.now().strftime("%d/%m/%Y %H:%M")
        self.cell(200, 8, ts, align="R")

        self.ln(14)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 6,
                  f"Trang {self.page_no()} | Stock Strength Analyzer — Vietnam Market | "
                  f"Khong phai tu van dau tu",
                  align="C")

    def section_title(self, title: str):
        """Tiêu đề section với đường kẻ xanh."""
        self.set_fill_color(22, 33, 62)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 9, f"  {title}", fill=True, ln=True)
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def metric_row(self, label: str, value: str, color_flag: str = "neutral"):
        """Hiển thị 1 metric label + value trên 1 hàng."""
        colors = {
            "positive": (0, 150, 80),
            "negative": (200, 50, 50),
            "neutral":  (50, 50, 50),
        }
        self.set_font("Helvetica", "", 9)
        self.set_text_color(80, 80, 80)
        self.cell(80, 7, label)
        self.set_font("Helvetica", "B", 9)
        r, g, b = colors.get(color_flag, colors["neutral"])
        self.set_text_color(r, g, b)
        self.cell(0, 7, value, ln=True)
        self.set_text_color(0, 0, 0)

    def simple_table(self, headers: List[str], rows: List[List[str]],
                     col_widths: Optional[List[float]] = None):
        """Vẽ bảng đơn giản."""
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)

        # Header
        self.set_fill_color(30, 50, 80)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 8)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, str(h), border=0, fill=True, align="C")
        self.ln()

        # Rows (alternating colors)
        self.set_font("Helvetica", "", 8)
        for row_idx, row in enumerate(rows):
            if row_idx % 2 == 0:
                self.set_fill_color(240, 242, 245)
                self.set_text_color(30, 30, 30)
            else:
                self.set_fill_color(255, 255, 255)
                self.set_text_color(30, 30, 30)

            for i, cell_val in enumerate(row):
                self.cell(col_widths[i], 6, str(cell_val), border=0, fill=True, align="C")
            self.ln()

        self.set_text_color(0, 0, 0)
        self.ln(3)


def export_portfolio_pdf(
    rs_df: pd.DataFrame,
    portfolio_stats: Optional[dict] = None,
    backtest_metrics: Optional[dict] = None,
    equity_curve: Optional[pd.Series] = None,
    report_title: str = "Portfolio Analysis Report",
) -> bytes:
    """
    Tạo PDF báo cáo Portfolio Analysis.

    Args:
        rs_df: DataFrame RS rankings (từ calculate_composite_rs_score)
        portfolio_stats: Dict stats danh mục (return, vol, sharpe, ...)
        backtest_metrics: Dict kết quả backtest
        equity_curve: Series equity curve để vẽ sparkline
        report_title: Tiêu đề báo cáo

    Returns:
        bytes PDF (dùng với st.download_button)
    """
    if not FPDF_AVAILABLE:
        raise ImportError("fpdf2 chua duoc cai. Chay: pip install fpdf2")

    pdf = _VietnamesePDF(report_title)
    pdf.add_page()

    # ─── COVER / SUMMARY ───────────────────────────────────────
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(13, 17, 23)
    pdf.cell(0, 12, "Stock Strength Analyzer", ln=True, align="C")
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, "Vietnam Market — Quantitative Analysis", ln=True, align="C")
    pdf.ln(5)

    # Metadata
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(130, 130, 130)
    pdf.cell(0, 6,
             f"Ngay phat hanh: {datetime.now().strftime('%d/%m/%Y %H:%M')}  |  "
             f"Universe: {len(rs_df)} co phieu  |  "
             f"Thi truong: HOSE + HNX",
             ln=True, align="C")
    pdf.ln(8)

    # ─── RS RANKINGS ───────────────────────────────────────────
    pdf.section_title("1. RS Score Rankings — Top Co Phieu")

    top20 = rs_df.head(20).copy()

    # Chuẩn bị headers + rows
    cols_map = {
        "rank": "Hang",
        "rs_score": "RS Score",
        "mom_composite": "Mom %",
        "annual_return": "Return%",
        "annual_vol": "Vol%",
        "sharpe": "Sharpe",
    }
    exist_cols = [c for c in cols_map if c in top20.columns]
    table_headers = ["Ticker"] + [cols_map[c] for c in exist_cols]
    col_widths = [25] + [27] * len(exist_cols)

    rows = []
    for ticker, row in top20.iterrows():
        r = [ticker]
        for c in exist_cols:
            val = row.get(c, "—")
            if isinstance(val, float):
                r.append(f"{val:.1f}")
            else:
                r.append(str(val))
        rows.append(r)

    pdf.simple_table(table_headers, rows, col_widths)

    # ─── PORTFOLIO STATS ────────────────────────────────────────
    if portfolio_stats:
        pdf.section_title("2. Portfolio Statistics")

        def _flag(val, positive_good=True):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return "neutral"
            v = float(val)
            if positive_good:
                return "positive" if v > 0 else "negative"
            return "negative" if v > 0 else "positive"

        stats_items = [
            ("Annual Return", f"{portfolio_stats.get('annual_return', 'N/A'):.1f}%",
             _flag(portfolio_stats.get('annual_return'))),
            ("Volatility / Nam", f"{portfolio_stats.get('annual_vol', 'N/A'):.1f}%",
             _flag(portfolio_stats.get('annual_vol'), positive_good=False)),
            ("Sharpe Ratio", f"{portfolio_stats.get('sharpe', 'N/A'):.3f}",
             _flag(portfolio_stats.get('sharpe'))),
            ("Max Drawdown", f"{portfolio_stats.get('mdd', 'N/A'):.1f}%",
             "negative"),
            ("VaR 95% (1 ngay)", f"{portfolio_stats.get('var_95', 'N/A'):.2f}%",
             "negative"),
        ]
        for label, val, flag in stats_items:
            pdf.metric_row(label, str(val), flag)
        pdf.ln(3)

    # ─── BACKTEST RESULTS ───────────────────────────────────────
    if backtest_metrics:
        pdf.section_title("3. Backtest Results")

        bt_items = [
            ("Total Return", f"{backtest_metrics.get('total_return', 'N/A'):.1f}%",
             _flag(backtest_metrics.get('total_return')) if portfolio_stats else "neutral"),
            ("CAGR", f"{backtest_metrics.get('cagr', 'N/A'):.1f}%", "positive"),
            ("Sharpe Ratio", f"{backtest_metrics.get('sharpe', 'N/A'):.3f}", "positive"),
            ("Max Drawdown", f"{backtest_metrics.get('mdd', 'N/A'):.1f}%", "negative"),
            ("Win Rate (thang)", f"{backtest_metrics.get('win_rate', 'N/A'):.1f}%", "positive"),
            ("Calmar Ratio", f"{backtest_metrics.get('calmar', 'N/A'):.2f}", "positive"),
            ("Alpha vs Benchmark",
             f"{backtest_metrics.get('alpha', 'N/A'):.1f}%" if backtest_metrics.get('alpha') else "N/A",
             "positive"),
            ("Beta", f"{backtest_metrics.get('beta', 'N/A'):.3f}" if backtest_metrics.get('beta') else "N/A",
             "neutral"),
            ("Phi GD (total)", f"{backtest_metrics.get('total_fees_pct', 'N/A'):.2f}%", "negative"),
        ]

        for label, val, flag in bt_items:
            pdf.metric_row(label, str(val), flag)

        # So sánh với benchmark
        if backtest_metrics.get('bench_return') is not None:
            pdf.ln(3)
            pdf.set_font("Helvetica", "I", 8)
            pdf.set_text_color(100, 100, 100)
            pdf.cell(0, 6,
                     f"Benchmark (VN-Index): Return {backtest_metrics['bench_return']:.1f}% | "
                     f"Sharpe {backtest_metrics.get('bench_sharpe', 'N/A'):.3f}",
                     ln=True)

    # ─── DISCLAIMER ─────────────────────────────────────────────
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 7)
    pdf.set_text_color(150, 150, 150)
    pdf.multi_cell(0, 4,
        "CANH BAO: Bao cao nay chi mang tinh tham khao, khong phai tu van dau tu. "
        "Ket qua qua khu khong dam bao cho ket qua tuong lai. "
        "Moi quyet dinh dau tu la trach nhiem cua ban than nha dau tu.")

    return bytes(pdf.output())


def export_risk_pdf(
    ticker: str,
    mdd_result: dict,
    var_result: dict,
    garch_params: Optional[dict] = None,
    mc_stats: Optional[dict] = None,
) -> bytes:
    """
    Tạo PDF báo cáo Risk Analysis cho 1 cổ phiếu.
    """
    if not FPDF_AVAILABLE:
        raise ImportError("fpdf2 chua duoc cai. Chay: pip install fpdf2")

    pdf = _VietnamesePDF(f"Risk Analysis — {ticker}")
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, f"Risk Analysis: {ticker}", ln=True, align="C")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(130, 130, 130)
    pdf.cell(0, 6, f"Thi truong Viet Nam | {datetime.now().strftime('%d/%m/%Y')}", ln=True, align="C")
    pdf.ln(8)

    # MDD
    pdf.section_title("1. Maximum Drawdown (MDD)")
    pdf.metric_row("Max Drawdown", f"{mdd_result.get('mdd', 'N/A'):.1f}%", "negative")
    pdf.metric_row("Ngay dinh (Peak)",
                   str(mdd_result.get('peak_date', 'N/A'))[:10])
    pdf.metric_row("Ngay day (Trough)",
                   str(mdd_result.get('trough_date', 'N/A'))[:10])
    pdf.metric_row("Thoi gian sut giam",
                   f"{mdd_result.get('duration_days', 'N/A')} ngay")
    pdf.ln(3)

    # VaR
    pdf.section_title("2. Value at Risk (VaR)")
    pdf.metric_row("VaR 95% (1 ngay)", f"{var_result.get('var_1d', 'N/A'):.2f}%", "negative")
    pdf.metric_row("VaR 95% (10 ngay)", f"{var_result.get('var_10d', 'N/A'):.2f}%", "negative")
    pdf.metric_row("CVaR / Expected Shortfall", f"{var_result.get('cvar_1d', 'N/A'):.2f}%", "negative")
    pdf.ln(3)

    # GARCH
    if garch_params:
        pdf.section_title("3. GARCH(1,1) Parameters")
        pdf.metric_row("Omega (w)", f"{garch_params.get('omega', 'N/A'):.6f}")
        pdf.metric_row("Alpha (a) — ARCH term", f"{garch_params.get('alpha', 'N/A'):.4f}")
        pdf.metric_row("Beta (b) — GARCH term", f"{garch_params.get('beta', 'N/A'):.4f}")
        pers = garch_params.get('persistence', 0)
        flag = "negative" if pers > 0.95 else "positive"
        pdf.metric_row("Persistence (a+b)", f"{pers:.4f}", flag)
        if pers > 0.95:
            pdf.set_font("Helvetica", "I", 8)
            pdf.set_text_color(200, 100, 50)
            pdf.cell(0, 5, "  Canh bao: Persistence cao — vol kho giam ve muc trung binh", ln=True)
        pdf.ln(3)

    # Monte Carlo
    if mc_stats:
        pdf.section_title("4. Monte Carlo Simulation Summary")
        pdf.metric_row("Gia ky vong",
                       f"{mc_stats.get('expected_price', 'N/A'):,.0f} VND")
        pdf.metric_row("Return ky vong", f"{mc_stats.get('expected_return', 'N/A'):.1f}%",
                       "positive" if mc_stats.get('expected_return', 0) > 0 else "negative")
        pdf.metric_row("Xac suat tang", f"{mc_stats.get('prob_positive', 'N/A'):.0f}%", "positive")
        pdf.metric_row("VaR 95% (simulation)", f"{mc_stats.get('var_95', 'N/A'):.1f}%", "negative")

    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 7)
    pdf.set_text_color(150, 150, 150)
    pdf.multi_cell(0, 4,
        "CANH BAO: Khong phai tu van dau tu. Phan tich chi mang tinh tham khao.")

    return bytes(pdf.output())


# ============================================================
# EXCEL EXPORT
# ============================================================

def _apply_header_style(ws, row: int, n_cols: int,
                         bg_color: str = "0D1117", font_color: str = "FFFFFF"):
    """Tô màu header row cho worksheet."""
    fill = PatternFill("solid", fgColor=bg_color)
    font = Font(bold=True, color=font_color, size=9)
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center")


def _write_df_to_sheet(ws, df: pd.DataFrame, start_row: int = 1,
                        header_bg: str = "1C2128") -> int:
    """
    Ghi DataFrame vào worksheet, trả về row tiếp theo.
    """
    # Header
    headers = ["Index"] + list(df.columns)
    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=start_row, column=col_idx, value=str(header))
        cell.fill = PatternFill("solid", fgColor=header_bg)
        cell.font = Font(bold=True, color="E6EDF3", size=9)
        cell.alignment = Alignment(horizontal="center")

    # Data rows
    for row_offset, (idx, row) in enumerate(df.iterrows(), 1):
        row_num = start_row + row_offset
        ws.cell(row=row_num, column=1, value=str(idx))

        for col_offset, val in enumerate(row, 2):
            cell = ws.cell(row=row_num, column=col_offset)
            if isinstance(val, (int, float)) and not np.isnan(val):
                cell.value = round(float(val), 4)
                cell.number_format = "0.00"
            else:
                cell.value = str(val) if val is not None else ""

            # Alternating row color
            if row_offset % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="161B22")
                cell.font = Font(color="E6EDF3", size=8)
            else:
                cell.fill = PatternFill("solid", fgColor="0D1117")
                cell.font = Font(color="C9D1D9", size=8)

    # Auto-fit column widths (ước tính)
    for col_idx in range(1, len(headers) + 1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = 14

    return start_row + len(df) + 2


def export_portfolio_excel(
    rs_df: pd.DataFrame,
    portfolio_stats: Optional[dict] = None,
    backtest_result: Optional[dict] = None,
    sector_df: Optional[pd.DataFrame] = None,
    filename: str = "portfolio_analysis",
) -> bytes:
    """
    Tạo Excel báo cáo với nhiều sheet.

    Sheets:
        1. Summary      — Tổng hợp nhanh các chỉ số key
        2. RS Rankings  — Bảng xếp hạng đầy đủ
        3. Backtest     — Equity curve và metrics
        4. Sector       — Xếp hạng ngành
        5. Trade Log    — Nhật ký giao dịch (nếu có backtest)

    Returns:
        bytes Excel (dùng với st.download_button)
    """
    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl chua duoc cai. Chay: pip install openpyxl")

    wb = openpyxl.Workbook()
    BG_DARK  = "0D1117"
    BG_CARD  = "161B22"
    BG_HEAD  = "1C2128"
    TEXT_MAIN = "E6EDF3"
    GREEN    = "3FB950"
    RED      = "F85149"

    # ═══════════════════════════════════════════════
    # SHEET 1: SUMMARY
    # ═══════════════════════════════════════════════
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_sum.sheet_view.showGridLines = False

    # Title
    ws_sum["A1"] = "Stock Strength Analyzer — Vietnam Market"
    ws_sum["A1"].font = Font(bold=True, size=14, color=TEXT_MAIN)
    ws_sum["A1"].fill = PatternFill("solid", fgColor=BG_DARK)
    ws_sum.merge_cells("A1:F1")

    ws_sum["A2"] = f"Generated: {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    ws_sum["A2"].font = Font(size=9, color="8B949E")
    ws_sum["A2"].fill = PatternFill("solid", fgColor=BG_DARK)
    ws_sum.merge_cells("A2:F2")

    row = 4

    # RS Overview
    ws_sum.cell(row, 1, "RS RANKINGS OVERVIEW").font = Font(bold=True, size=10, color=GREEN)
    ws_sum.cell(row, 1).fill = PatternFill("solid", fgColor=BG_CARD)
    ws_sum.merge_cells(f"A{row}:D{row}")
    row += 1

    if not rs_df.empty:
        top5 = rs_df.head(5)
        ws_sum.cell(row, 1, "Ticker").font = Font(bold=True, color=TEXT_MAIN, size=9)
        ws_sum.cell(row, 2, "RS Score").font = Font(bold=True, color=TEXT_MAIN, size=9)
        ws_sum.cell(row, 3, "Momentum %").font = Font(bold=True, color=TEXT_MAIN, size=9)
        ws_sum.cell(row, 4, "Sharpe").font = Font(bold=True, color=TEXT_MAIN, size=9)
        for c in range(1, 5):
            ws_sum.cell(row, c).fill = PatternFill("solid", fgColor=BG_HEAD)
        row += 1

        for ticker, r in top5.iterrows():
            ws_sum.cell(row, 1, ticker).font = Font(bold=True, color=TEXT_MAIN, size=9)
            ws_sum.cell(row, 2, round(r.get("rs_score", 0), 1)).number_format = "0.0"
            ws_sum.cell(row, 3, round(r.get("mom_composite", 0), 2)).number_format = "+0.00%"
            ws_sum.cell(row, 4, round(r.get("sharpe", 0), 3)).number_format = "0.000"
            for c in range(1, 5):
                ws_sum.cell(row, c).fill = PatternFill("solid", fgColor=BG_DARK)
                ws_sum.cell(row, c).font = Font(color=TEXT_MAIN, size=9)
            row += 1

    row += 1

    # Portfolio Stats
    if portfolio_stats:
        ws_sum.cell(row, 1, "PORTFOLIO PERFORMANCE").font = Font(bold=True, size=10, color=GREEN)
        ws_sum.cell(row, 1).fill = PatternFill("solid", fgColor=BG_CARD)
        ws_sum.merge_cells(f"A{row}:D{row}")
        row += 1

        stats_items = [
            ("Annual Return", portfolio_stats.get("annual_return"), "+0.00%"),
            ("Volatility/Year", portfolio_stats.get("annual_vol"), "0.00%"),
            ("Sharpe Ratio", portfolio_stats.get("sharpe"), "0.000"),
            ("Max Drawdown", portfolio_stats.get("mdd"), "+0.00%"),
        ]
        for label, val, fmt in stats_items:
            ws_sum.cell(row, 1, label).font = Font(color="8B949E", size=9)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                c = ws_sum.cell(row, 2, round(float(val), 4))
                c.number_format = fmt
                c.font = Font(
                    bold=True, size=9,
                    color=GREEN if float(val) > 0 else RED
                )
            for col in range(1, 3):
                ws_sum.cell(row, col).fill = PatternFill("solid", fgColor=BG_DARK)
            row += 1

    # ═══════════════════════════════════════════════
    # SHEET 2: RS RANKINGS
    # ═══════════════════════════════════════════════
    ws_rs = wb.create_sheet("RS Rankings")
    ws_rs.sheet_view.showGridLines = False
    _write_df_to_sheet(ws_rs, rs_df.round(3))

    # ═══════════════════════════════════════════════
    # SHEET 3: BACKTEST
    # ═══════════════════════════════════════════════
    if backtest_result and backtest_result.get("success"):
        ws_bt = wb.create_sheet("Backtest")
        ws_bt.sheet_view.showGridLines = False

        # Metrics
        ws_bt["A1"] = "BACKTEST METRICS"
        ws_bt["A1"].font = Font(bold=True, size=11, color=TEXT_MAIN)
        ws_bt["A1"].fill = PatternFill("solid", fgColor=BG_DARK)
        ws_bt.merge_cells("A1:C1")

        metrics = backtest_result.get("metrics", {})
        metric_rows = [
            ("Total Return %", metrics.get("total_return"), "+0.00"),
            ("CAGR %", metrics.get("cagr"), "+0.00"),
            ("Annual Volatility %", metrics.get("annual_vol"), "0.00"),
            ("Sharpe Ratio", metrics.get("sharpe"), "0.000"),
            ("Sortino Ratio", metrics.get("sortino"), "0.000"),
            ("Calmar Ratio", metrics.get("calmar"), "0.000"),
            ("Max Drawdown %", metrics.get("mdd"), "+0.00"),
            ("Win Rate %", metrics.get("win_rate"), "0.0"),
            ("Best Month %", metrics.get("best_month"), "+0.00"),
            ("Worst Month %", metrics.get("worst_month"), "+0.00"),
            ("Alpha %", metrics.get("alpha"), "+0.00"),
            ("Beta", metrics.get("beta"), "0.000"),
            ("Benchmark Return %", metrics.get("bench_return"), "+0.00"),
            ("Total Fees %", metrics.get("total_fees_pct"), "0.000"),
        ]

        for r_idx, (label, val, fmt) in enumerate(metric_rows, 2):
            ws_bt.cell(r_idx, 1, label).font = Font(color="8B949E", size=9)
            ws_bt.cell(r_idx, 1).fill = PatternFill("solid", fgColor=BG_DARK)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                cell = ws_bt.cell(r_idx, 2, round(float(val), 4))
                cell.number_format = fmt
                cell.font = Font(bold=True, size=9,
                                 color=GREEN if float(val) > 0 else RED)
                cell.fill = PatternFill("solid", fgColor=BG_DARK)

        # Equity Curve
        ec = backtest_result.get("equity_curve")
        if ec is not None and not ec.empty:
            ws_bt.cell(1, 5, "EQUITY CURVE").font = Font(bold=True, color=TEXT_MAIN)
            ws_bt.cell(1, 5).fill = PatternFill("solid", fgColor=BG_DARK)
            ws_bt.cell(2, 5, "Date").font = Font(bold=True, color=TEXT_MAIN, size=9)
            ws_bt.cell(2, 5).fill = PatternFill("solid", fgColor=BG_HEAD)
            ws_bt.cell(2, 6, "Portfolio Value").font = Font(bold=True, color=TEXT_MAIN, size=9)
            ws_bt.cell(2, 6).fill = PatternFill("solid", fgColor=BG_HEAD)

            for i, (date, val) in enumerate(ec.items(), 3):
                ws_bt.cell(i, 5, str(date)[:10]).font = Font(color=TEXT_MAIN, size=8)
                ws_bt.cell(i, 5).fill = PatternFill("solid", fgColor=BG_DARK)
                ws_bt.cell(i, 6, round(float(val), 0)).font = Font(color=TEXT_MAIN, size=8)
                ws_bt.cell(i, 6).fill = PatternFill("solid", fgColor=BG_DARK)

        # Trade Log
        trade_log = backtest_result.get("trade_log")
        if trade_log is not None and not trade_log.empty:
            ws_trades = wb.create_sheet("Trade Log")
            ws_trades.sheet_view.showGridLines = False
            _write_df_to_sheet(ws_trades, trade_log)

    # ═══════════════════════════════════════════════
    # SHEET 4: SECTOR
    # ═══════════════════════════════════════════════
    if sector_df is not None and not sector_df.empty:
        ws_sec = wb.create_sheet("Sector Analysis")
        ws_sec.sheet_view.showGridLines = False
        _write_df_to_sheet(ws_sec, sector_df.round(3))

    # ═══════════════════════════════════════════════
    # Điều chỉnh column widths
    # ═══════════════════════════════════════════════
    for ws in wb.worksheets:
        for col in ws.columns:
            max_len = max(
                (len(str(cell.value or "")) for cell in col), default=10
            )
            letter = get_column_letter(col[0].column)
            ws.column_dimensions[letter].width = min(max_len + 3, 30)

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# STREAMLIT HELPER: Nút download
# ============================================================

def render_export_buttons(
    rs_df: pd.DataFrame,
    portfolio_stats: Optional[dict] = None,
    backtest_result: Optional[dict] = None,
    sector_df: Optional[pd.DataFrame] = None,
    mdd_result: Optional[dict] = None,
    var_result: Optional[dict] = None,
    garch_params: Optional[dict] = None,
    mc_stats: Optional[dict] = None,
    ticker: str = "",
    mode: str = "portfolio",  # "portfolio" | "risk"
) -> None:
    """
    Render nút Export PDF và Excel trong Streamlit.

    Args:
        mode: "portfolio" = trang Portfolio, "risk" = trang Risk Analysis
    """
    import streamlit as st

    col_pdf, col_excel, _ = st.columns([1, 1, 3])

    with col_pdf:
        try:
            if mode == "portfolio":
                pdf_bytes = export_portfolio_pdf(
                    rs_df=rs_df,
                    portfolio_stats=portfolio_stats,
                    backtest_metrics=backtest_result.get("metrics") if backtest_result else None,
                )
                filename = f"portfolio_report_{datetime.now().strftime('%Y%m%d')}.pdf"
            else:
                if mdd_result is None or var_result is None:
                    st.button("📄 Export PDF", disabled=True)
                    return
                pdf_bytes = export_risk_pdf(
                    ticker=ticker,
                    mdd_result=mdd_result,
                    var_result=var_result,
                    garch_params=garch_params,
                    mc_stats=mc_stats,
                )
                filename = f"risk_{ticker}_{datetime.now().strftime('%Y%m%d')}.pdf"

            st.download_button(
                label="📄 Export PDF",
                data=pdf_bytes,
                file_name=filename,
                mime="application/pdf",
                help="Tải báo cáo PDF tóm tắt",
            )
        except ImportError as e:
            st.button("📄 PDF (cần fpdf2)", disabled=True, help=str(e))
        except Exception as e:
            st.error(f"Lỗi PDF: {e}")

    with col_excel:
        try:
            if mode == "portfolio":
                excel_bytes = export_portfolio_excel(
                    rs_df=rs_df,
                    portfolio_stats=portfolio_stats,
                    backtest_result=backtest_result,
                    sector_df=sector_df,
                )
                filename = f"portfolio_data_{datetime.now().strftime('%Y%m%d')}.xlsx"

                st.download_button(
                    label="📊 Export Excel",
                    data=excel_bytes,
                    file_name=filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    help="Tải dữ liệu chi tiết Excel (nhiều sheet)",
                )
            else:
                st.info("Excel: dùng Portfolio tab")
        except ImportError as e:
            st.button("📊 Excel (cần openpyxl)", disabled=True, help=str(e))
        except Exception as e:
            st.error(f"Lỗi Excel: {e}")