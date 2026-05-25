"""
indicators.py
-------------
Module tính toán các chỉ báo kỹ thuật.
WHY: Tách riêng để có thể test độc lập và tái sử dụng ở nhiều nơi.
"""
import pandas as pd
import numpy as np
from typing import Tuple


def calculate_ma(prices: pd.Series, window: int) -> pd.Series:
    """
    Moving Average — Đường trung bình động.
    
    WHY: MA làm mịn biến động giá để thấy xu hướng rõ hơn.
         MA20 = xu hướng ngắn hạn, MA50 = trung hạn, MA200 = dài hạn.
    
    Args:
        prices: Series giá đóng cửa
        window: Số phiên (ví dụ 20, 50, 200)
    """
    return prices.rolling(window=window).mean()


def calculate_ema(prices: pd.Series, window: int) -> pd.Series:
    """
    Exponential Moving Average — MA có trọng số giảm dần.
    WHY: EMA nhạy hơn MA với biến động gần đây.
         MACD sử dụng EMA12 và EMA26.
    """
    return prices.ewm(span=window, adjust=False).mean()


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI).
    
    WHY: RSI đo lường tốc độ và biên độ thay đổi giá.
         RSI > 70 = overbought (có thể đảo chiều giảm).
         RSI < 30 = oversold (có thể đảo chiều tăng).
    
    Công thức:
        RSI = 100 - [100 / (1 + RS)]
        RS = Average Gain / Average Loss trong N phiên
    """
    # Tính mức thay đổi giá mỗi phiên
    delta = prices.diff()
    
    # Tách thành gains (tăng) và losses (giảm)
    gain = delta.clip(lower=0)   # Giữ giá trị dương, đặt âm = 0
    loss = -delta.clip(upper=0)  # Giữ giá trị âm (đổi dấu), đặt dương = 0
    
    # Tính trung bình gains và losses bằng EMA
    # WHY: Wilder dùng EWM với alpha = 1/period
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    
    # Tránh chia cho 0
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def calculate_macd(
    prices: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    MACD — Moving Average Convergence Divergence.
    
    WHY: MACD xác định xu hướng và tín hiệu mua/bán.
         - MACD Line cắt Signal Line từ dưới lên = tín hiệu mua.
         - Histogram dương = momentum tăng.
    
    Returns:
        macd_line: EMA_fast - EMA_slow
        signal_line: EMA(macd_line, signal)
        histogram: macd_line - signal_line
    """
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def calculate_bollinger_bands(
    prices: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Bollinger Bands — Dải biến động.
    
    WHY: Bollinger Bands đo độ biến động tương đối.
         Giá chạm Upper Band = có thể đảo chiều giảm.
         Giá chạm Lower Band = có thể đảo chiều tăng.
         Dải thu hẹp (squeeze) = sắp có biến động lớn.
    
    Returns:
        upper: Band trên (MA + 2*STD)
        middle: MA (đường giữa)
        lower: Band dưới (MA - 2*STD)
    """
    middle = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    
    upper = middle + (num_std * std)
    lower = middle - (num_std * std)
    
    return upper, middle, lower


def calculate_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """
    Average True Range (ATR) — Biên độ giao động trung bình.
    
    WHY: ATR đo lường volatility (biến động) của cổ phiếu.
         ATR cao = cổ phiếu biến động mạnh → rủi ro cao hơn.
         Dùng để đặt stop loss: stop = giá hiện tại - 2*ATR.
    
    True Range = max của:
        1. High - Low (biên độ phiên)
        2. |High - Close_trước| (gap lên)
        3. |Low - Close_trước| (gap xuống)
    """
    high_low = high - low
    high_close = (high - close.shift(1)).abs()
    low_close = (low - close.shift(1)).abs()
    
    # True Range là max của 3 giá trị trên
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # ATR = EMA của True Range
    atr = true_range.ewm(span=period, adjust=False).mean()
    
    return atr


def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính tất cả chỉ báo cho một cổ phiếu và thêm vào DataFrame.
    
    WHY: Wrapper tiện lợi để gọi 1 lần thay vì gọi từng hàm.
    
    Args:
        df: DataFrame có cột close, high, low, volume
    
    Returns:
        DataFrame với thêm các cột chỉ báo
    """
    result = df.copy()
    
    # Moving Averages
    result["ma20"] = calculate_ma(df["close"], 20)
    result["ma50"] = calculate_ma(df["close"], 50)
    result["ma200"] = calculate_ma(df["close"], 200)
    
    # RSI
    result["rsi"] = calculate_rsi(df["close"])
    
    # MACD
    result["macd"], result["macd_signal"], result["macd_hist"] = calculate_macd(df["close"])
    
    # Bollinger Bands
    result["bb_upper"], result["bb_mid"], result["bb_lower"] = calculate_bollinger_bands(df["close"])
    
    # ATR (cần high, low, close)
    if all(col in df.columns for col in ["high", "low", "close"]):
        result["atr"] = calculate_atr(df["high"], df["low"], df["close"])
    
    # Bandwidth: (Upper - Lower) / Middle → đo độ rộng của BB
    result["bb_width"] = (result["bb_upper"] - result["bb_lower"]) / result["bb_mid"]
    
    return result