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

# Tham số từ Pine Script
MFI_LENGTH = 14
EMA_LENGTH = 200
LEFT_BARS = 5
RIGHT_BARS = 5
MIN_PIVOT_DIST = 8
MAX_PIVOT_DIST = 40
RR_RATIO = 2.0
SL_BUFFER = 0.002  # 0.2%

def get_bingx_klines(symbol="BTC-USDT", interval="1h", limit=300):
    """Lấy dữ liệu nến OHLCV từ BingX (cần tối thiểu 250+ nến để tính EMA200 và Pivot)"""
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
    """Tái hiện chính xác Pine Script: EMA200, MFI(14), Pivot High/Low & Phân kỳ"""
    # 1. Tính EMA 200
    df["ema_200"] = ta.trend.ema_indicator(df["close"], window=EMA_LENGTH)
    
    # 2. Tính MFI (hlc3, length=14)
    df["mfi"] = ta.volume.money_flow_index(
        high=df["high"], low=df["low"], close=df["close"], volume=df["volume"], window=MFI_LENGTH
    )
    
    highs = df["high"].values
    lows = df["low"].values
    mfis = df["mfi"].values
    n = len(df)
    
    # 3. Tìm Pivot High và Pivot Low (left=5, right=5)
    # Pivot High: cao nhất trong khoảng [i - left, i + right]
    # Pivot Low: thấp nhất trong khoảng [i - left, i + right]
    pivot_highs = [] # (index, price, mfi)
    pivot_lows = []  # (index, price, mfi)
    
    for i in range(LEFT_BARS, n - RIGHT_BARS):
        # Kiểm tra Pivot High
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
            
        # Kiểm tra Pivot Low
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
    current_ema200 = df["ema_200"].iloc[-1]
    current_mfi = df["mfi"].iloc[-1]
    current_bar = n - 1
    
    signal = "NONE"
    setup = None
    reason = ""

    # 4. Kiểm tra Bullish Divergence (LONG)
    if len(pivot_lows) >= 2:
        last_pl = pivot_lows[-1]
        prev_pl = pivot_lows[-2]
        dist = last_pl["bar"] - prev_pl["bar"]
        
        # Chỉ kiểm tra nếu pivot vừa mới được xác nhận (trong vòng RIGHT_BARS + 3 nến gần nhất)
        if (current_bar - (last_pl["bar"] + RIGHT_BARS)) <= 3:
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                # Giá tạo đáy thấp hơn, nhưng MFI tạo đáy cao hơn
                if (last_pl["price"] < prev_pl["price"]) and (last_pl["mfi"] > prev_pl["mfi"]):
                    # Lọc xu hướng EMA 200
                    if current_price > current_ema200:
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
                            "prev_mfi": round(prev_pl["mfi"], 2)
                        }
                        reason = "Phân kỳ dương MFI (Bullish Divergence) xác nhận và giá nằm trên EMA 200."
                    else:
                        reason = "Có phân kỳ MFI tăng nhưng giá nằm DƯỚI EMA 200 (Bị lọc xu hướng chặn)."

    # 5. Kiểm tra Bearish Divergence (SHORT)
    if signal == "NONE" and len(pivot_highs) >= 2:
        last_ph = pivot_highs[-1]
        prev_ph = pivot_highs[-2]
        dist = last_ph["bar"] - prev_ph["bar"]
        
        if (current_bar - (last_ph["bar"] + RIGHT_BARS)) <= 3:
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
                # Giá tạo đỉnh cao hơn, nhưng MFI tạo đỉnh thấp hơn
                if (last_ph["price"] > prev_ph["price"]) and (last_ph["mfi"] < prev_ph["mfi"]):
                    # Lọc xu hướng EMA 200
                    if current_price < current_ema200:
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
                            "prev_mfi": round(prev_ph["mfi"], 2)
                        }
                        reason = "Phân kỳ âm MFI (Bearish Divergence) xác nhận và giá nằm dưới EMA 200."
                    else:
                        reason = "Có phân kỳ MFI giảm nhưng giá nằm TRÊN EMA 200 (Bị lọc xu hướng chặn)."

    return {
        "current_price": current_price,
        "ema_200": round(current_ema200, 2),
        "current_mfi": round(current_mfi, 2),
        "signal": signal,
        "setup": setup,
        "reason": reason,
        "last_high": pivot_highs[-1]["price"] if pivot_highs else None,
        "last_low": pivot_lows[-1]["price"] if pivot_lows else None
    }

def ask_ai_agent(symbol, analysis_data):
    """Dùng Gemini thẩm định tín hiệu phân kỳ và cấu trúc lệnh"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = f"""
Bạn là chuyên gia thẩm định chiến lược giao dịch định lượng theo trường phái "MFI Divergence + Trend Filter".
Dữ liệu quét từ sàn BingX cặp {symbol} khung 1H:
- Giá hiện tại: {analysis_data['current_price']}
- EMA 200: {analysis_data['ema_200']} (Giá {'TRÊN' if analysis_data['current_price'] > analysis_data['ema_200'] else 'DƯỚI'} EMA 200)
- MFI (14): {analysis_data['current_mfi']}
- Tín hiệu Script: {analysis_data['signal']}
- Chi tiết tín hiệu: {analysis_data['reason']}
- Kế hoạch Setup (nếu có): {analysis_data['setup']}

Nhiệm vụ của bạn:
1. Đánh giá trạng thái: Nếu có tín hiệu ({analysis_data['signal']}), hãy đánh giá độ tin cậy của phân kỳ này kết hợp với vùng hỗ trợ/kháng cự.
2. Nếu KHÔNG có tín hiệu ({analysis_data['signal']} == 'NONE'), hãy tóm tắt ngắn gọn thị trường đang ở pha nào (tích lũy/chờ phân kỳ) và cảnh báo mức giá cần theo dõi.
3. Nếu có tín hiệu hợp lệ, hãy trình bày rõ ràng:
   - HƯỚNG LỆNH: {analysis_data['signal']}
   - Entry đề xuất
   - Stop Loss (SL)
   - Take Profit (TP)
   - Tỷ lệ R:R
   - Lưu ý quản lý vốn (khuyến nghị 1-2% rủi ro tài khoản).

Trình bày ngắn gọn, rõ ràng, lịch sự bằng Tiếng Việt.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

def send_telegram_alert(message):
    """Gửi tin nhắn Telegram text thuần để tránh lỗi 400 Markdown"""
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
        
    print(f"Đang quét tín hiệu MFI Divergence cho {SYMBOL}...")
    try:
        # Lấy 300 nến 1H từ BingX để đủ tính EMA200 và các Pivot
        df = get_bingx_klines(SYMBOL, interval="1h", limit=300)
        data = calculate_mfi_divergence(df)
        print(f"Trạng thái quét: Tín hiệu = {data['signal']}. Đang yêu cầu AI phân tích...")
        
        ai_review = ask_ai_agent(SYMBOL, data)
        
        status_icon = "🚀" if data["signal"] != "NONE" else "⏳"
        telegram_msg = f"{status_icon} QUÉT CHIẾN LƯỢC MFI DIVERGENCE (BINGX - {SYMBOL})\n\n{ai_review}"
        send_telegram_alert(telegram_msg)
        print("Đã gửi báo cáo chiến lược về Telegram thành công!")
    except Exception as e:
        err_msg = f"⚠️ Lỗi hệ thống: {str(e)}"
        print(err_msg)
        send_telegram_alert(err_msg)

if __name__ == "__main__":
    main()
