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

# Quét đồng thời BTC và Vàng (XAU)
SYMBOLS = ["BTC-USDT", "GOLD"]

def get_bingx_klines(symbol="BTC-USDT", interval="1h", limit=250):
    """
    Lấy dữ liệu nến OHLCV từ BingX:
    - Crypto (BTC, ETH...): Gọi Perpetual Swap API
    - Vàng (GOLD / XAU): Gọi Standard Futures API của BingX
    """
    # Nếu là Vàng (GOLD hoặc XAU)
    if "GOLD" in symbol.upper() or "XAU" in symbol.upper():
        url = "https://open-api.bingx.com/openApi/contract/v1/kline"
        params = {
            "symbol": "GOLD",
            "interval": interval,
            "limit": limit
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        # Nếu endpoint contract v1 không có, thử endpoint market v1
        if data.get("code") != 0 or not data.get("data"):
            url_alt = "https://open-api.bingx.com/openApi/market/v1/kline"
            resp = requests.get(url_alt, params={"symbol": "GOLD", "interval": interval, "limit": limit}, timeout=15)
            data = resp.json()
            
        if data.get("code") != 0 or not data.get("data"):
            # Fallback sang Swap V2 nếu tài khoản kích hoạt Swap Gold
            url_swap = "https://open-api.bingx.com/openApi/swap/v2/quote/klines"
            resp = requests.get(url_swap, params={"symbol": "XAU-USDT", "interval": interval, "limit": limit}, timeout=15)
            data = resp.json()

        if data.get("code") != 0 or not data.get("data"):
            raise ValueError(f"Không thể lấy dữ liệu Vàng từ BingX: {data}")

    else:
        # Đối với Crypto thông thường (BTC-USDT)
        url = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0 or not data.get("data"):
            raise ValueError(f"Lỗi lấy dữ liệu {symbol} từ BingX: {data}")

    # Chuẩn hóa DataFrame
    raw_data = data["data"]
    df = pd.DataFrame(raw_data)
    
    # Chuẩn hóa tên cột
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
            df[col] = 1.0  # Dự phòng nếu volume của Vàng trả về rỗng
            
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

# ==================== 2. THAM SỐ CHIẾN LƯỢC ====================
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

# ==================== 3. CÁC HÀM TÍNH TOÁN KỸ THUẬT ====================
def pine_wma(series, length):
    weights = np.arange(1, length + 1)
    return series.rolling(length).apply(lambda s: np.dot(s, weights) / weights.sum(), raw=True)

def pine_hma(series, length):
    half_len = int(length / 2)
    sqrt_len = int(np.sqrt(length))
    wma_half = pine_wma(series, half_len)
    wma_full = pine_wma(series, length)
    diff = 2.0 * wma_half - wma_full
    hma = pine_wma(diff, sqrt_len)
    return hma

def pine_mfi(df, length=14):
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"]
    raw_flow = hlc3 * vol
    delta = hlc3.diff()
    
    pos_flow = np.where(delta > 0, raw_flow, 0.0)
    neg_flow = np.where(delta < 0, raw_flow, 0.0)
    
    pos_sum = pd.Series(pos_flow, index=df.index).rolling(window=length).sum()
    neg_sum = pd.Series(neg_flow, index=df.index).rolling(window=length).sum()
    
    mfr = pos_sum / neg_sum
    mfi = 100.0 - (100.0 / (1.0 + mfr))
    return mfi

def get_bingx_klines(symbol="BTC-USDT", interval="1h", limit=250):
    url = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0 or "data" not in data:
        raise ValueError(f"Lỗi lấy dữ liệu {symbol} từ BingX: {data}")
    
    df = pd.DataFrame(data["data"])
    df = df.rename(columns={"time": "timestamp", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"})
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def calculate_strategy(df):
    df["mfi_raw"] = pine_mfi(df, length=MFI_LENGTH)
    df["mfi_hma"] = pine_hma(df["mfi_raw"], length=HMA_SMOOTHING)
    df["atr"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
    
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
        
        # Pivot High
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
            
        # Pivot Low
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

        # Bullish Divergence
        if is_pl and last_pl_bar and prev_pl_bar:
            dist = last_pl_bar - prev_pl_bar
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                if (last_pl_price < prev_pl_price) and (last_mfi_pl > prev_mfi_pl):
                    pullback_pct = abs(curr_price - last_pl_price) / last_pl_price
                    atr_distance = abs(curr_price - last_pl_price)
                    if pullback_pct <= MAX_PULLBACK_PCT and atr_distance <= (ATR_MULT * curr_atr):
                        sl = round(last_pl_price * (1 - SL_BUFFER), 2)
                        tp = round(curr_price + (curr_price - sl) * RR_RATIO, 2)
                        signals.append({
                            "bar": i,
                            "type": "LONG",
                            "price": curr_price,
                            "sl": sl,
                            "tp": tp
                        })

        # Bearish Divergence
        if is_ph and last_ph_bar and prev_ph_bar:
            dist = last_ph_bar - prev_ph_bar
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                if (last_ph_price > prev_ph_price) and (last_mfi_ph < prev_mfi_ph):
                    pullback_pct = abs(curr_price - last_ph_price) / last_ph_price
                    atr_distance = abs(curr_price - last_ph_price)
                    if pullback_pct <= MAX_PULLBACK_PCT and atr_distance <= (ATR_MULT * curr_atr):
                        sl = round(last_ph_price * (1 + SL_BUFFER), 2)
                        tp = round(curr_price - (sl - curr_price) * RR_RATIO, 2)
                        signals.append({
                            "bar": i,
                            "type": "SHORT",
                            "price": curr_price,
                            "sl": sl,
                            "tp": tp
                        })

    latest_signal = "NONE"
    setup = None
    
    if signals:
        last_sig = signals[-1]
        if (n - 1 - last_sig["bar"]) <= WAIT_HOURS:
            latest_signal = last_sig["type"]
            setup = last_sig

    current_mfi_val = round(df["mfi_hma"].iloc[-1], 1) if not pd.isna(df["mfi_hma"].iloc[-1]) else 50.0
    
    # Xác định vùng MFI
    if current_mfi_val >= 80:
        mfi_zone = "Quá mua"
    elif current_mfi_val <= 20:
        mfi_zone = "Quá bán"
    elif 40 <= current_mfi_val <= 60:
        mfi_zone = "Trung lập"
    else:
        mfi_zone = "Suy yếu"

    return {
        "current_price": round(df["close"].iloc[-1], 2),
        "current_mfi": current_mfi_val,
        "mfi_zone": mfi_zone,
        "signal": latest_signal,
        "setup": setup,
        "resistance": round(last_ph_price, 2) if last_ph_price else round(df["high"].tail(20).max(), 2),
        "support": round(last_pl_price, 2) if last_pl_price else round(df["low"].tail(20).min(), 2)
    }

# ==================== 4. GỌI GEMINI AI & GỬI TELEGRAM ====================
def ask_ai_agent(symbol, tf, data):
    pair_name = "VÀNG (GOLD / XAU)" if "GOLD" in symbol or "XAU" in symbol else "BTC/USDT"
    
    if data['signal'] == "LONG":
        signal_text = "PHÂN KỲ TĂNG (BULLISH DIVERGENCE)"
    elif data['signal'] == "SHORT":
        signal_text = "PHÂN KỲ GIẢM (BEARISH DIVERGENCE)"
    else:
        signal_text = "KHÔNG CÓ TÍN HIỆU"

    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = f"""
Bạn là hệ thống tạo báo cáo tín hiệu giao dịch tự động.
Dữ liệu:
- Cặp: {pair_name} | Khung: {tf}
- Giá hiện tại: {data['current_price']}
- MFI(14): {data['current_mfi']} ({data['mfi_zone']})
- Tín hiệu: {signal_text}
- Kháng cự: {data['resistance']}
- Hỗ trợ: {data['support']}
- Setup lệnh (nếu có): {data['setup']}

YÊU CẦU ĐỊNH DẠNG BẮT BUỘC (TUÂN THỦ 100%):
1. Độ dài: Tối đa 8 - 10 dòng. Sử dụng bullet points (•) và emoji trực quan.
2. TUYỆT ĐỐI KHÔNG dùng dấu sao (*). Dùng thẻ <b>từ khóa</b> để in đậm.
3. TUYỆT ĐỐI KHÔNG xưng hô chuyên gia hay viết bất kỳ câu mở đầu/kết luận nào.
4. Xuất CHÍNH XÁC theo cấu trúc khung mẫu sau:

⚡ <b>{pair_name}</b> | Khung <b>{tf}</b>
• <b>Giá:</b> {data['current_price']}
• <b>MFI(14):</b> {data['current_mfi']} ({data['mfi_zone']})
• <b>Tín hiệu:</b> {signal_text}

📊 <b>Mốc kỹ thuật:</b>
• <b>Kháng cự:</b> {data['resistance']}
• <b>Hỗ trợ:</b> {data['support']}

🎯 <b>Hành động nhanh:</b> [Viết đúng 1 câu duy nhất gợi ý hành động cụ thể, ví dụ nếu có tín hiệu thì đưa Entry/SL/TP ngắn gọn, nếu không có tín hiệu thì tóm tắt vùng giá cần chờ phản ứng].
"""

    models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
    for m in models:
        for _ in range(3):
            try:
                resp = client.models.generate_content(model=m, contents=prompt)
                return resp.text.replace('*', '')
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    time.sleep(3)
                else:
                    break

    # Fallback trực tiếp nếu AI bận
    action = f"Chờ phản ứng tại hỗ trợ {data['support']} hoặc kháng cự {data['resistance']}." if data['signal'] == "NONE" else f"Vào lệnh theo setup: Entry {data['setup']['price']}, SL {data['setup']['sl']}, TP {data['setup']['tp']}."
    return f"""⚡ <b>{pair_name}</b> | Khung <b>{tf}</b>
• <b>Giá:</b> {data['current_price']}
• <b>MFI(14):</b> {data['current_mfi']} ({data['mfi_zone']})
• <b>Tín hiệu:</b> {signal_text}

📊 <b>Mốc kỹ thuật:</b>
• <b>Kháng cự:</b> {data['resistance']}
• <b>Hỗ trợ:</b> {data['support']}

🎯 <b>Hành động nhanh:</b> {action}"""

def clean_and_format_message(text):
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*(.*?)\*', r'<b>\1</b>', text)
    return text.replace('*', '').strip()

def send_telegram_alert(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    cleaned = clean_and_format_message(message)
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": cleaned, "parse_mode": "HTML"}
    resp = requests.post(url, json=payload, timeout=10)
    if not resp.ok:
        payload["text"] = re.sub(r'<[^>]*>', '', cleaned)
        payload.pop("parse_mode", None)
        requests.post(url, json=payload, timeout=10)

def main():
    if not GEMINI_API_KEY or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Lỗi: Thiếu Secrets cấu hình!")
        sys.exit(1)
        
    for symbol in SYMBOLS:
        print(f"--- Đang phân tích {symbol} ---")
        try:
            df = get_bingx_klines(symbol, interval=INTERVAL, limit=250)
            data = calculate_strategy(df)
            
            message = ask_ai_agent(symbol, INTERVAL, data)
            send_telegram_alert(message)
            print(f"Đã gửi thông báo {symbol} thành công!")
            time.sleep(2)
        except Exception as e:
            print(f"Lỗi khi xử lý {symbol}: {e}")
            send_telegram_alert(f"⚠️ Lỗi quét {symbol}: {str(e)}")

if __name__ == "__main__":
    main()
