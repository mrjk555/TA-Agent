import os
import sys
import requests
import pandas as pd
import numpy as np
import ta
from google import genai

# 1. Cấu hình biến môi trường
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SYMBOL = os.getenv("SYMBOL", "BTC-USDT")

# Tham số từ Pine Script (Đã bỏ EMA 200)
MFI_LENGTH = 14
LEFT_BARS = 5
RIGHT_BARS = 5
MIN_PIVOT_DIST = 8
MAX_PIVOT_DIST = 40
RR_RATIO = 2.0
SL_BUFFER = 0.002  # 0.2%

def get_bingx_klines(symbol="BTC-USDT", interval="1h", limit=200):
    """Lấy dữ liệu nến OHLCV từ BingX"""
    url = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    
    if data.get("code") != 0 or "data" not in data:
        raise ValueError(f"Lỗi lấy dữ liệu BingX: {data}")
    
    df = pd.DataFrame(data["data"])
    df = df.rename(columns={
        "time": "timestamp",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume"
    })
    
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def calculate_mfi_divergence(df):
    """Tính toán phân kỳ MFI thuần túy dựa trên Pivot High / Pivot Low (Không lọc EMA)"""
    # 1. Tính MFI (hlc3, length=14)
    df["mfi"] = ta.volume.money_flow_index(
        high=df["high"], low=df["low"], close=df["close"], volume=df["volume"], window=MFI_LENGTH
    )
    
    highs = df["high"].values
    lows = df["low"].values
    mfis = df["mfi"].values
    n = len(df)
    
    # 2. Tìm Pivot High và Pivot Low (left=5, right=5)
    pivot_highs = [] # (bar_index, price, mfi)
    pivot_lows = []  # (bar_index, price, mfi)
    
    for i in range(LEFT_BARS, n - RIGHT_BARS):
        # Pivot High
        is_ph = True
        for l in range(1, LEFT_BARS + 1):
            if highs[i] <= highs[i - l]:
                is_ph = False
                break
        if is_ph:
            for r in range(1, RIGHT_BARS + 1):
                if highs[i] < highs[i + r]:
                    is_ph = False
                    break
        if is_ph:
            pivot_highs.append({"bar": i, "price": highs[i], "mfi": mfis[i]})
            
        # Pivot Low
        is_pl = True
        for l in range(1, LEFT_BARS + 1):
            if lows[i] >= lows[i - l]:
                is_pl = False
                break
        if is_pl:
            for r in range(1, RIGHT_BARS + 1):
                if lows[i] > lows[i + r]:
                    is_pl = False
                    break
        if is_pl:
            pivot_lows.append({"bar": i, "price": lows[i], "mfi": mfis[i]})

    current_price = df["close"].iloc[-1]
    current_mfi = df["mfi"].iloc[-1]
    current_bar = n - 1
    
    signal = "NONE"
    setup = None
    reason = ""

    # 3. Kiểm tra Bullish Divergence (LONG) - Không lọc EMA
    if len(pivot_lows) >= 2:
        last_pl = pivot_lows[-1]
        prev_pl = pivot_lows[-2]
        dist = last_pl["bar"] - prev_pl["bar"]
        
        # Kiểm tra nếu pivot vừa mới hình thành gần đây (trong vòng RIGHT_BARS + 3 nến)
        if (current_bar - (last_pl["bar"] + RIGHT_BARS)) <= 3:
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                # Giá tạo đáy thấp hơn, nhưng MFI tạo đáy cao hơn
                if (last_pl["price"] < prev_pl["price"]) and (last_pl["mfi"] > prev_pl["mfi"]):
                    signal = "LONG"
                    sl = round(last_pl["price"] * (1 - SL_BUFFER), 2)
                    risk = current_price - sl
                    tp = round(current_price + (risk * RR_RATIO), 2)
                    setup = {
                        "signal": "LONG",
                        "entry": current_price,
                        "sl": sl,
                        "tp": tp,
                        "rr": RR_RATIO,
                        "last_pivot_price": last_pl["price"],
                        "prev_pivot_price": prev_pl["price"],
                        "last_mfi": round(last_pl["mfi"], 2),
                        "prev_mfi": round(prev_pl["mfi"], 2),
                        "bar_distance": dist
                    }
                    reason = f"Xuất hiện Phân kỳ dương MFI (Giá tạo đáy thấp hơn: {prev_pl['price']} -> {last_pl['price']}, nhưng MFI tăng: {round(prev_pl['mfi'], 1)} -> {round(last_pl['mfi'], 1)})."

    # 4. Kiểm tra Bearish Divergence (SHORT) - Không lọc EMA
    if signal == "NONE" and len(pivot_highs) >= 2:
        last_ph = pivot_highs[-1]
        prev_ph = pivot_highs[-2]
        dist = last_ph["bar"] - prev_ph["bar"]
        
        if (current_bar - (last_ph["bar"] + RIGHT_BARS)) <= 3:
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                # Giá tạo đỉnh cao hơn, nhưng MFI tạo đỉnh thấp hơn
                if (last_ph["price"] > prev_ph["price"]) and (last_ph["mfi"] < prev_ph["mfi"]):
                    signal = "SHORT"
                    sl = round(last_ph["price"] * (1 + SL_BUFFER), 2)
                    risk = sl - current_price
                    tp = round(current_price - (risk * RR_RATIO), 2)
                    setup = {
                        "signal": "SHORT",
                        "entry": current_price,
                        "sl": sl,
                        "tp": tp,
                        "rr": RR_RATIO,
                        "last_pivot_price": last_ph["price"],
                        "prev_pivot_price": prev_ph["price"],
                        "last_mfi": round(last_ph["mfi"], 2),
                        "prev_mfi": round(prev_ph["mfi"], 2),
                        "bar_distance": dist
                    }
                    reason = f"Xuất hiện Phân kỳ âm MFI (Giá tạo đỉnh cao hơn: {prev_ph['price']} -> {last_ph['price']}, nhưng MFI giảm: {round(prev_ph['mfi'], 1)} -> {round(last_ph['mfi'], 1)})."

    return {
        "current_price": current_price,
        "current_mfi": round(current_mfi, 2),
        "signal": signal,
        "setup": setup,
        "reason": reason,
        "last_high": pivot_highs[-1]["price"] if pivot_highs else None,
        "last_low": pivot_lows[-1]["price"] if pivot_lows else None
    }

def ask_ai_agent(symbol, analysis_data):
    """Dùng Gemini thẩm định tín hiệu phân kỳ MFI thuần"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = f"""
Bạn là chuyên gia phân tích kỹ thuật phái sinh Crypto theo chiến lược "MFI Divergence".
Dữ liệu quét từ sàn BingX cặp {symbol} khung 1H:
- Giá hiện tại: {analysis_data['current_price']}
- Chỉ số dòng tiền MFI (14): {analysis_data['current_mfi']}
- Tín hiệu Script: {analysis_data['signal']}
- Chi tiết: {analysis_data['reason']}
- Kế hoạch Setup (nếu có): {analysis_data['setup']}

Nhiệm vụ của bạn:
1. Đánh giá trạng thái: Nếu có tín hiệu ({analysis_data['signal']}), phân tích xem phân kỳ này có rơi vào vùng quá mua (MFI > 80) hoặc quá bán (MFI < 20) không.
2. Nếu KHÔNG có tín hiệu ({analysis_data['signal']} == 'NONE'), tóm tắt ngắn gọn trạng thái MFI hiện tại và các mốc đỉnh/đáy gần nhất ({analysis_data['last_high']} / {analysis_data['last_low']}) cần theo dõi.
3. Nếu có tín hiệu, hãy trình bày rõ ràng:
   - TÍN HIỆU: {analysis_data['signal']}
   - Entry đề xuất
   - Stop Loss (SL)
   - Take Profit (TP)
   - Tỷ lệ R:R (2.0)
   - Cảnh báo rủi ro & quản lý vốn (1-2% tài khoản).

Trình bày ngắn gọn, súc tích bằng Tiếng Việt.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

def send_telegram_alert(message):
    """Gửi tin nhắn Telegram text thuần"""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message
    }
    resp = requests.post(url, json=payload, timeout=10)
    resp.raise_for_status()

def main():
    if not GEMINI_API_KEY or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Lỗi: Thiếu biến môi trường (Secrets)!")
        sys.exit(1)
        
    print(f"Đang quét tín hiệu MFI Divergence cho {SYMBOL} (Không lọc EMA)...")
    try:
        df = get_bingx_klines(SYMBOL, interval="1h", limit=200)
        data = calculate_mfi_divergence(df)
        print(f"Trạng thái: Tín hiệu = {data['signal']}. Đang yêu cầu AI thẩm định...")
        
        ai_review = ask_ai_agent(SYMBOL, data)
        
        status_icon = "🚀" if data["signal"] != "NONE" else "⏳"
        telegram_msg = f"{status_icon} MFI DIVERGENCE ALERT (BINGX - {SYMBOL})\n\n{ai_review}"
        send_telegram_alert(telegram_msg)
        print("Đã gửi báo cáo chiến lược về Telegram thành công!")
    except Exception as e:
        err_msg = f"⚠️ Lỗi hệ thống: {str(e)}"
        print(err_msg)
        send_telegram_alert(err_msg)

if __name__ == "__main__":
    main()
