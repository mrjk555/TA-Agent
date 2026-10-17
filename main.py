import os
import re
import sys
import time
import requests
import pandas as pd
import numpy as np
import ta
from google import genai

# ==================== 1. CẤU HÌNH BIẾN MÔI TRƯỜNG ====================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Danh sách cặp tài sản quét
SYMBOLS = ["BTC-USDT", "XAU-USDT"]
INTERVAL = "1h"

# ==================== 2. THAM SỐ CHIẾN LƯỢC TRADINGVIEW ====================
MFI_LENGTH = 14
HMA_SMOOTHING = 14
PIVOT_LEFT = 10
PIVOT_RIGHT = 4
MAX_PIVOT_DIST = 60
MIN_PIVOT_DIST = 5

WAIT_HOURS = 3              # Thời gian chờ: 3 nến
MAX_PULLBACK_PCT = 0.035    # 3.5%
ATR_MULT = 3.0              # 3x ATR
RR_RATIO = 2.0
SL_BUFFER = 0.002           # 0.2%

# ==================== 3. CÁC HÀM TÍNH TOÁN KỸ THUẬT (VECTOR HÓA) ====================
def calc_wma(series, length):
    """Tính WMA chuẩn xác và nhanh bằng Numpy"""
    weights = np.arange(1, length + 1)
    return series.rolling(length).apply(lambda s: np.dot(s, weights) / weights.sum(), raw=True)

def calc_hma(series, length):
    """Tính Hull Moving Average (HMA) chuẩn Pine Script"""
    half_length = int(length / 2)
    sqrt_length = int(np.sqrt(length))
    wma_half = calc_wma(series, half_length)
    wma_full = calc_wma(series, length)
    diff = 2.0 * wma_half - wma_full
    return calc_wma(diff, sqrt_length)

def pine_mfi(df, length=14):
    """Tính Money Flow Index theo chuẩn TradingView"""
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"]
    raw_flow = hlc3 * vol
    delta = hlc3.diff()
    
    pos_flow = np.where(delta > 0, raw_flow, 0.0)
    neg_flow = np.where(delta < 0, raw_flow, 0.0)
    
    pos_sum = pd.Series(pos_flow, index=df.index).rolling(window=length).sum()
    neg_sum = pd.Series(neg_flow, index=df.index).rolling(window=length).sum()
    
    # Tránh chia cho 0
    neg_sum = neg_sum.replace(0, 0.00001)
    mfr = pos_sum / neg_sum
    mfi = 100.0 - (100.0 / (1.0 + mfr))
    return mfi

def get_bingx_klines(symbol="BTC-USDT", interval="1h", limit=250):
    """Lấy dữ liệu nến: Tự động hỗ trợ cả Crypto và Vàng (XAU/GOLD) với cơ chế đa endpoint"""
    endpoints = [
        # Endpoint 1: Swap V3 (Chuẩn nhất cho BTC và hầu hết tài sản)
        ("https://open-api.bingx.com/openApi/swap/v3/quote/klines", symbol),
        # Endpoint 2: Swap V2 (Thường chứa XAU-USDT)
        ("https://open-api.bingx.com/openApi/swap/v2/quote/klines", symbol),
        # Endpoint 3: Standard Contract nếu symbol là Vàng
        ("https://open-api.bingx.com/openApi/market/v1/kline", "GOLD" if "XAU" in symbol or "GOLD" in symbol else symbol)
    ]
    
    data = None
    for url, sym in endpoints:
        try:
            params = {"symbol": sym, "interval": interval, "limit": limit}
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == 0 and res_json.get("data"):
                    data = res_json["data"]
                    break
        except Exception:
            continue
            
    if not data:
        raise ValueError(f"Không thể lấy dữ liệu cho {symbol} qua các API BingX.")

    df = pd.DataFrame(data)
    rename_map = {}
    for col in df.columns:
        c_low = col.lower()
        if "time" in c_low: rename_map[col] = "timestamp"
        elif "open" in c_low: rename_map[col] = "open"
        elif "high" in c_low: rename_map[col] = "high"
        elif "low" in c_low: rename_map[col] = "low"
        elif "close" in c_low: rename_map[col] = "close"
        elif "vol" in c_low: rename_map[col] = "volume"
        
    df = df.rename(columns=rename_map)
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = df[col].astype(float)
        else:
            df[col] = 1.0
            
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def calculate_strategy(df):
    """Tái hiện chiến lược HMA-MFI Divergence chuẩn TradingView"""
    df["mfi_raw"] = pine_mfi(df, length=MFI_LENGTH)
    df["mfi_hma"] = calc_hma(df["mfi_raw"], length=HMA_SMOOTHING)
    df["atr"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
    
    # Điền giá trị nếu HMA chưa đủ nến khởi động
    df["mfi_hma"] = df["mfi_hma"].bfill()
    
    highs = df["high"].values
    lows = df["low"].values
    mfis = df["mfi_hma"].values
    atrs = df["atr"].values
    n = len(df)
    
    last_ph_price = prev_ph_price = None
    last_ph_bar = prev_ph_bar = None
    last_mfi_ph = prev_mfi_ph = None
    
    last_pl_price = prev_pl_price = None
    last_pl_bar = prev_pl_bar = None
    last_mfi_pl = prev_mfi_pl = None
    
    signals = []
    
    for i in range(PIVOT_LEFT + PIVOT_RIGHT, n):
        p_idx = i - PIVOT_RIGHT
        
        # --- Tìm Pivot High ---
        is_ph = True
        for l in range(1, PIVOT_LEFT + 1):
            if highs[p_idx] < highs[p_idx - l]:
                is_ph = False
                break
        if is_ph:
            for r in range(1, PIVOT_RIGHT + 1):
                if highs[p_idx] <= highs[p_idx + r]:
                    is_ph = False
                    break
        if is_ph:
            prev_ph_price, prev_ph_bar, prev_mfi_ph = last_ph_price, last_ph_bar, last_mfi_ph
            last_ph_price, last_ph_bar, last_mfi_ph = highs[p_idx], p_idx, mfis[p_idx]
            
        # --- Tìm Pivot Low ---
        is_pl = True
        for l in range(1, PIVOT_LEFT + 1):
            if lows[p_idx] > lows[p_idx - l]:
                is_pl = False
                break
        if is_pl:
            for r in range(1, PIVOT_RIGHT + 1):
                if lows[p_idx] >= lows[p_idx + r]:
                    is_pl = False
                    break
        if is_pl:
            prev_pl_price, prev_pl_bar, prev_mfi_pl = last_pl_price, last_pl_bar, last_mfi_pl
            last_pl_price, last_pl_bar, last_mfi_pl = lows[p_idx], p_idx, mfis[p_idx]

        curr_price = df["close"].iloc[i]
        curr_atr = atrs[i]

        # --- Kiểm tra Bullish Divergence (LONG) ---
        if is_pl and last_pl_bar and prev_pl_bar:
            dist = last_pl_bar - prev_pl_bar
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                if (last_pl_price < prev_pl_price) and (last_mfi_pl > prev_mfi_pl):
                    pullback_pct = abs(curr_price - last_pl_price) / last_pl_price
                    atr_distance = abs(curr_price - last_pl_price)
                    if pullback_pct <= MAX_PULLBACK_PCT
