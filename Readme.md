# 📈 Stock Strength Analyzer — Vietnam Market

**Quantitative trading dashboard** cho thị trường chứng khoán Việt Nam (HOSE + HNX). Phân tích sức mạnh nội tại cổ phiếu dựa trên **Relative Strength (RS) Score**, kết hợp **momentum**, **risk-adjusted return**, và **liquidity**.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🎯 Tính năng chính

### 📊 Dashboard
- **RS Score Rankings** — Xếp hạng cổ phiếu theo điểm sức mạnh tổng hợp (0-100)
- **Heatmap ngành** — Bản đồ sức mạnh các ngành (Ngân hàng, BĐS, Thép, v.v.)
- **Candlestick Chart** — Biểu đồ nến với chỉ báo kỹ thuật (MA20, MA50, Bollinger Bands)

### 🏭 Sector Analysis (5 tabs)
1. **Sector Overview** — Xếp hạng ngành, treemap sức mạnh
2. **Intra-Sector** — So sánh cổ phiếu trong cùng ngành + Radar chart
3. **Sector Rotation** — Xu hướng thay đổi sức mạnh ngành (acceleration map)
4. **Best-in-Class** — Chọn cổ phiếu đại diện tốt nhất mỗi ngành
5. **Price Comparison** — So sánh hiệu suất giá chuẩn hóa + phân phối returns

### ⚠️ Risk Analysis (4 tabs)
1. **MDD Analysis** — Maximum Drawdown + underwater chart
2. **VaR** — Value at Risk (95%, 99%) + CVaR + distribution histogram
3. **GARCH Volatility** — Dự báo volatility với GARCH(1,1) + ARCH test
4. **Monte Carlo** — Mô phỏng 500+ kịch bản, VaR simulation, scenario table

### 💼 Portfolio Analysis (5 tabs)
1. **Portfolio Builder** — Chọn cổ phiếu, equal-weight / custom, xem stats
2. **Correlation** — Ma trận tương quan heatmap + risk contribution
3. **Optimization** — Efficient Frontier, Max Sharpe / Min Volatility
4. **Backtesting** — RS Momentum strategy backtest vs VN-Index benchmark
5. **Export** — Xuất PDF (executive summary) + Excel (chi tiết)

### 🔔 Today's Alerts (Sidebar)
- **RS Movers** — Cổ phiếu vừa vào/ra Top 10
- **Vol Spike** — Volatility tăng > 2x trung bình
- **Momentum Flip** — MA20 vừa cắt qua MA50 (bullish/bearish)
- **Market Breadth** — % cổ phiếu tăng/giảm trong 5 phiên

---

## 🛠️ Cài đặt

### Local Development

```bash
# Clone hoặc tải project
cd stock-strength-analyzer

# Tạo virtual environment (tùy chọn)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirement.txt

# Chạy app
streamlit run app.py
```

App sẽ mở tại `http://localhost:8501`

### Hugging Face Spaces Deployment

1. **Tạo Space mới:**
   - Vào https://huggingface.co/new-space
   - Space name: `stock-strength-analyzer`
   - License: MIT
   - Space SDK: **Streamlit**

2. **Upload files:**
   ```
   your-space/
   ├── app.py
   ├── requirement.txt
   ├── README.md (file này)
   ├── pages/
   │   ├── dashboard.py
   │   ├── sector_analysis.py
   │   ├── risk_analysis.py
   │   └── portfolio_analysis.py
   └── utils/
       ├── data_loader.py
       ├── ranking.py
       ├── risk_metrics.py
       ├── portfolio.py
       ├── indicators.py
       ├── garch_model.py
       ├── monte_carlo.py
       ├── backtesting.py
       ├── alert_engine.py
       ├── export_engine.py
       └── sector_data_loader.py
   ```

3. **Hugging Face tự động:**
   - Đọc `requirement.txt` → cài dependencies
   - Chạy `streamlit run app.py`
   - Public URL tạo động (ví dụ: `huggingface.co/spaces/username/stock-strength-analyzer`)

---

## 📋 Cấu trúc Project

```
.
├── app.py                      # Entry point - Navigation + Alert System
├── requirement.txt             # Dependencies (pip)
├── README.md                   # Documentation
│
├── pages/
│   ├── dashboard.py            # Tab 1: RS Ranking + Heatmap
│   ├── sector_analysis.py      # Tab 2: Sector rotation, best-in-class
│   ├── risk_analysis.py        # Tab 3: MDD, VaR, GARCH, Monte Carlo
│   └── portfolio_analysis.py   # Tab 4: Builder, optimization, backtest
│
└── utils/                      # Core logic (no UI)
    ├── data_loader.py          # yfinance + cache (TTL 1h)
    ├── ranking.py              # RS Score calculation
    ├── risk_metrics.py         # MDD, VaR, rolling vol
    ├── portfolio.py            # Portfolio stats, correlation, optimize
    ├── indicators.py           # MA, RSI, MACD, Bollinger Bands, ATR
    ├── garch_model.py          # ARCH test, GARCH(1,1), forecast
    ├── monte_carlo.py          # GBM simulation, portfolio MC
    ├── backtesting.py          # RS Momentum backtest engine
    ├── alert_engine.py         # Real-time signal detection
    ├── export_engine.py        # PDF + Excel export
    └── sector_data_loader.py   # Lazy loading optimization
```

### Kiến trúc 3 tầng

**Tầng 1: Data (data_loader.py)**
- Kết nối yfinance, cache 1 giờ
- Đơn vị duy nhất biết API bên ngoài

**Tầng 2: Logic (utils/*.py — ranking, risk, portfolio, etc.)**
- Hàm toán học thuần túy (không Streamlit)
- Dễ test, tái sử dụng, độc lập UI

**Tầng 3: UI (pages/*.py + app.py)**
- Gọi logic từ tầng 2
- Vẽ chart (Plotly), render table
- Quản lý session state

---

## 🎮 Cách sử dụng

### Global Settings (Sidebar)
- **Khoảng thời gian:** 3 tháng / 6 tháng / 1 năm / 2 năm
- **Lãi suất phi rủi ro:** 2-8% (Sharpe calculation)

### Workflow khuyên dùng

**1. Vào Dashboard**
- Xem RS Score Top 10 cổ phiếu hôm nay
- Kiểm tra Sector Heatmap → ngành nào mạnh nhất

**2. Vào Sector Analysis**
- Chọn ngành mạnh → xem Best-in-Class
- Phân tích Sector Rotation → detect trend changes

**3. Vào Risk Analysis** (cho cổ phiếu đã chọn)
- Xem MDD + VaR → hiểu rủi ro worst-case
- Chạy Monte Carlo → scenario planning

**4. Vào Portfolio Analysis**
- Xây dựng danh mục từ Top 3 ngành
- Chạy Backtest → validate chiến lược
- Export PDF để trình bày với cấp trên

---

## 📊 RS Score — Công thức

```
RS Score = 0.40 × Momentum Score + 0.30 × Risk-Adjusted Score + 0.30 × Liquidity Score

Momentum Score = weighted avg(1M: 10%, 3M: 20%, 6M: 30%, 12M: 40%)
Risk-Adjusted Score = Sharpe Ratio (CAGR - rf) / Annual Volatility
Liquidity Score = normalized (turnover trung bình 20 phiên)
```

**Interpretasi:**
- **RS ≥ 70:** 🟢 Cổ phiếu mạnh — nên theo dõi
- **40 ≤ RS < 70:** 🟡 Trung bình — cân bằng
- **RS < 40:** 🔴 Yếu — tránh hoặc chờ đảo chiều

---

## 🔄 Chiến lược Backtest

**Top-N RS Momentum Strategy**
- Mỗi tháng: rank cổ phiếu → chọn top-N (RS Score cao nhất)
- Equal weight: mỗi cổ phiếu = 1/N tổng vốn
- Phí giao dịch: 0.15% (phí sàn + slippage)
- Benchmark: Buy & Hold VN-Index

**Look-ahead bias: ✅ Loại bỏ hoàn toàn**
- Ranking tại rebal_date chỉ dùng data[:rebal_date]
- Không nhìn vào tương lai

**Metrics đánh giá:**
- CAGR, Sharpe, Calmar, Max Drawdown
- Alpha vs VN-Index, Win Rate hàng tháng
- Monthly Return Heatmap

---

## 📈 Chỉ báo kỹ thuật

| Chỉ báo | Công dụng | Giải thích |
|--------|----------|-----------|
| **MA20 / MA50** | Xu hướng ngắn/trung hạn | Giá > MA50 = uptrend |
| **RSI(14)** | Overbought / Oversold | RSI > 70 = cảnh báo giảm, RSI < 30 = cảnh báo tăng |
| **MACD** | Momentum crossover | MACD > Signal = bullish, MACD < Signal = bearish |
| **Bollinger Bands** | Volatility + support/resistance | Giá chạm upper = overbought, lower = oversold |
| **GARCH(1,1)** | Volatility forecast | Dự báo vol 30 phiên tới |

---

## 🚀 Performance Optimization

| Tính năng | Tốc độ | Kỹ thuật |
|----------|-------|---------|
| **Data load** | ~5-15s | `@st.cache_data(ttl=3600)` — cache 1 giờ |
| **Sector overview** | ~8-12s | Load từng ngành với progress bar |
| **Intra-sector** | ~2-3s | Lazy load 1 ngành thôi (8 cổ phiếu) |
| **Backtest** | ~10-20s | Vectorized numpy (không loop) |
| **Export PDF** | ~3-5s | fpdf2 (lightweight) |

**Lưu ý:** Lần đầu vào app → load cache → 20-30s. Lần 2+ → instant (cache hit).

---

## ⚙️ Cấu hình Hugging Face Spaces

**`.gitattributes`** (tùy chọn, tránh issue with large files):
```
*.pkl filter=lfs diff=lfs merge=lfs -text
```

**`app.py` tự động:** File này chạy khi Space khởi động. Không cần `streamlit.toml`.

---

## 🔐 Data Privacy

- **Dữ liệu:** Tải từ yfinance (public API) — không có dữ liệu cá nhân
- **Cache:** Lưu trên server Hugging Face, TTL 1 giờ tự xóa
- **Cảnh báo:** 
  > ⚠️ **Không phải tư vấn đầu tư.**
  > Phân tích là tham khảo, không đảm bảo lợi nhuận.
  > Luôn kiểm tra lại trước khi ra quyết định.

---

## 📚 Tài liệu tham khảo

- **yfinance:** https://github.com/ranaroussi/yfinance
- **Streamlit:** https://docs.streamlit.io/
- **GARCH Model:** Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of UK inflation
- **Relative Strength:** Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: implications for stock market efficiency
- **Modern Portfolio Theory:** Markowitz, H. M. (1952). Portfolio selection

---

## 🛠️ Troubleshooting

| Vấn đề | Nguyên nhân | Giải pháp |
|-------|-----------|---------|
| **ModuleNotFoundError** | Thiếu thư viện | Chạy `pip install -r requirement.txt` |
| **Timeout (>30s)** | yfinance chậm | Đợi, network có khi chậm. Lần 2 sẽ dùng cache |
| **NaN values** | Cổ phiếu thiếu data | Chọn cổ phiếu khác hoặc tăng period (2y) |
| **Export PDF fails** | Chưa cài fpdf2 | `pip install fpdf2==2.7.9` |
| **Alert không hiện** | stock_data rỗng | Chạy Dashboard trước (load cache) |

---

## 🤝 Đóng góp

Dự án mở cho cộng đồng. Nếu bạn muốn:
- Thêm chỉ báo kỹ thuật mới
- Optimize performance
- Sửa bug hoặc cải thiện UI

Hãy tạo issue hoặc pull request.

---

## 📄 License

MIT License — dùng tự do cho mục đích học tập / phi lợi nhuận.

---

## 👤 Author

**Stock Strength Analyzer** — Dành cho nhà đầu tư định lượng Việt Nam.

Phiên bản: **v1.0** (May 2026)

---

## 🎓 Học thêm

**Các khái niệm trong ứng dụng:**
- **Relative Strength:** Cổ phiếu mạnh hơn thị trường bao nhiêu %
- **Momentum:** Xu hướng tiếp tục hay đảo chiều?
- **Risk-Adjusted Return:** Lợi nhuận so với rủi ro
- **Sector Rotation:** Dòng tiền luân chuyển giữa các ngành theo chu kỳ kinh tế
- **Value at Risk (VaR):** Lỗ tối đa trong điều kiện bình thường
- **Maximum Drawdown:** Rủi ro tệ nhất từ đỉnh xuống đáy
- **Backtest:** Kiểm chứng chiến lược trên dữ liệu lịch sử

---

**Cảnh báo cuối:** Phân tích không đảm bảo lợi nhuận. Quá khứ không = tương lai. Luôn quản lý rủi ro.