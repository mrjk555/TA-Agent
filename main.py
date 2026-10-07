import os
import re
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

# Tham số Pine Script (Không lọc EMA)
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
    """Tính toán phân kỳ MFI dựa trên Pivot High / Pivot Low (Không lọc EMA)"""
    df["mfi"] = ta.volume.money_flow_index(
        high=df["high"], low=df["low"], close=df["close"], volume=df["volume"], window=MFI_LENGTH
    )
    
    highs = df["high"].values
    lows = df["low"].values
    mfis = df["mfi"].values
    n = len(df)
    
    pivot_highs = [] 
    pivot_lows = []  
    
    for i in range(LEFT_BARS, n - RIGHT_BARS):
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

    # Bullish Divergence (LONG)
    if len(pivot_lows) >= 2:
        last_pl = pivot_lows[-1]
        prev_pl = pivot_lows[-2]
        dist = last_pl["bar"] - prev_pl["bar"]
        
        if (current_bar - (last_pl["bar"] + RIGHT_BARS)) <= 3:
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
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
                        "prev_mfi": round(prev_pl["mfi"], 2)
                    }
                    reason = f"Phân kỳ dương MFI (Đáy giá giảm: {prev_pl['price']} -> {last_pl['price']}, nhưng MFI tăng: {round(prev_pl['mfi'], 1)} -> {round(last_pl['mfi'], 1)})."

    # Bearish Divergence (SHORT)
    if signal == "NONE" and len(pivot_highs) >= 2:
        last_ph = pivot_highs[-1]
        prev_ph = pivot_highs[-2]
        dist = last_ph["bar"] - prev_ph["bar"]
        
        if (current_bar - (last_ph["bar"] + RIGHT_BARS)) <= 3:
            if MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST:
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
                        "prev_mfi": round(prev_ph["mfi"], 2)
                    }
                    reason = f"Phân kỳ âm MFI (Đỉnh giá tăng: {prev_ph['price']} -> {last_ph['price']}, nhưng MFI giảm: {round(prev_ph['mfi'], 1)} -> {round(last_ph['mfi'], 1)})."

    return {
        "current_price": current_price,
        "current_mfi": round(current_mfi, 2),
        "signal": signal,
        "setup": setup,
        "reason": reason,
        "last_high": pivot_highs[-1]["price"] if pivot_highs else None,
        "last_low": pivot_lows[-1]["price"] if pivot_lows else None
    }

import time

def ask_ai_agent(symbol, analysis_data):
    """Gọi Gemini với cơ chế tự động thử lại (Retry) và chuyển model dự phòng (Fallback) nếu máy chủ Google quá tải (503)"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = f"""
Bạn là chuyên gia phân tích kỹ thuật phái sinh Crypto theo chiến lược "MFI Divergence".
Dữ liệu quét từ BingX cho {symbol} khung 1H:
- Giá hiện tại: {analysis_data['current_price']}
- MFI (14): {analysis_data['current_mfi']}
- Tín hiệu: {analysis_data['signal']}
- Chi tiết: {analysis_data['reason']}
- Kế hoạch Setup: {analysis_data['setup']}

QUY TẮC ĐỊNH DẠNG (BẮT BUỘC):
1. TUYỆT ĐỐI KHÔNG dùng dấu sao (*) hay markdown để định dạng.
2. Để bôi đậm các keyword quan trọng (như Tín hiệu, Giá, Entry, SL, TP, R:R, Cảnh báo), hãy dùng thẻ HTML <b>từ khóa</b>.
3. Trình bày nội dung xuống dòng rõ ràng, mạch lạc, dễ đọc trên điện thoại.

Nội dung phân tích gồm:
- Nhận định ngắn về trạng thái dòng tiền MFI hiện tại.
- Nếu có tín hiệu (LONG/SHORT):
  <b>TÍN HIỆU:</b> [LONG hoặc SHORT]
  <b>Điểm vào lệnh (Entry):</b> [giá]
  <b>Cắt lỗi (Stop Loss):</b> [giá]
  <b>Chốt lời (Take Profit):</b> [giá]
  <b>Tỷ lệ R:R:</b> 2.0
  <b>Khuyến nghị quản trị vốn:</b> [ngắn gọn]
- Nếu không có tín hiệu (NONE): Tóm tắt các mốc đỉnh/đáy ({analysis_data['last_high']} / {analysis_data['last_low']}) cần chú ý.
"""

    # Danh sách các model ưu tiên (nếu model đầu tiên quá tải 503 sẽ tự động chuyển sang model kế tiếp)
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash"
    ]
    
    last_error = None
    for model_name in models_to_try:
        # Thử lại tối đa 3 lần cho mỗi model nếu gặp 503
        for attempt in range(3):
            try:
                print(f"Đang gọi mô hình {model_name} (Lần thử {attempt + 1})...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response.text
            except Exception as e:
                err_str = str(e)
                last_error = e
                # Nếu là lỗi 503 quá tải, chờ 4 giây rồi thử lại
                if "503" in err_str or "UNAVAILABLE" in err_str or "high demand" in err_str:
                    print(f"Mô hình {model_name} đang bận (503). Đợi 4 giây thử lại...")
                    time.sleep(4)
                else:
                    # Nếu là lỗi khác (ví dụ sai prompt/quota), thử ngay model tiếp theo
                    break
                    
    # Nếu tất cả các model đều bận sau nhiều lần thử, trả về báo cáo thuần kỹ thuật thay vì để bot chết
    return (
        f"<b>THÔNG BÁO TÍN HIỆU KỸ THUẬT (AI TẠM THỜI BẬN)</b>\n\n"
        f"<b>Trạng thái:</b> {analysis_data['signal']}\n"
        f"<b>Giá hiện tại:</b> {analysis_data['current_price']}\n"
        f"<b>Chỉ số MFI:</b> {analysis_data['current_mfi']}\n"
        f"<b>Chi tiết:</b> {analysis_data['reason']}\n"
        f"<i>(Lưu ý: Máy chủ AI Google đang quá tải tạm thời nên xuất báo cáo số liệu gốc).</i>"
    )
def clean_and_format_message(text):
    """Chuẩn hóa tin nhắn: Chuyển đổi markdown còn sót lại sang HTML bôi đậm và xóa dấu * thừa"""
    # Đổi **text** hoặc *text* thành <b>text</b>
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*(.*?)\*', r'<b>\1</b>', text)
    # Xóa sạch các dấu * còn sót lại nếu có
    text = text.replace('*', '')
    return text

def send_telegram_alert(message):
    """Gửi tin nhắn Telegram bằng chế độ HTML an toàn"""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    
    cleaned_message = clean_and_format_message(message)
    
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": cleaned_message,
        "parse_mode": "HTML"
    }
    resp = requests.post(url, json=payload, timeout=10)
    
    # Nếu thẻ HTML có lỗi cú pháp bất thường, tự động gửi text thuần để không bao giờ bị mất tín hiệu
    if not resp.ok:
        plain_text = re.sub(r'<[^>]*>', '', cleaned_message)
        payload["text"] = plain_text
        payload.pop("parse_mode", None)
        resp = requests.post(url, json=payload, timeout=10)
        
    resp.raise_for_status()

def main():
    if not GEMINI_API_KEY or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Lỗi: Thiếu biến môi trường!")
        sys.exit(1)
        
    print(f"Đang quét tín hiệu MFI Divergence cho {SYMBOL}...")
    try:
        df = get_bingx_klines(SYMBOL, interval="1h", limit=200)
        data = calculate_mfi_divergence(df)
        print(f"Trạng thái: Tín hiệu = {data['signal']}. Đang yêu cầu AI phân tích...")
        
        ai_review = ask_ai_agent(SYMBOL, data)
        
        status_icon = "🚀" if data["signal"] != "NONE" else "⏳"
        telegram_msg = f"{status_icon} <b>MFI DIVERGENCE ALERT ({SYMBOL})</b>\n\n{ai_review}"
        send_telegram_alert(telegram_msg)
        print("Đã gửi tin nhắn định dạng bôi đậm đẹp mắt về Telegram!")
    except Exception as e:
        err_msg = f"⚠️ Lỗi hệ thống: {str(e)}"
        print(err_msg)
        send_telegram_alert(err_msg)

if __name__ == "__main__":
    main()
