import os
import requests
import pandas as pd
import ta
from google import genai
from google.genai import types

# 1. Cấu hình biến môi trường
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SYMBOL = os.getenv("SYMBOL", "BTC-USDT")

def get_bingx_klines(symbol="BTC-USDT", interval="1h", limit=100):
    """Lấy dữ liệu nến OHLCV từ BingX Perpetual Swap API công khai (không cần API key)"""
    url = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    
    if data.get("code") != 0 or "data" not in data:
        raise ValueError(f"Lỗi lấy dữ liệu BingX: {data}")
    
    # BingX trả về: [time, open, close, high, low, volume, ...]
    raw_candles = data["data"]
    df = pd.DataFrame(raw_candles)
    df = df.rename(columns={
        "time": "timestamp",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume"
    })
    
    # Ép kiểu dữ liệu số
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    # Đảm bảo sắp xếp nến từ cũ -> mới nhất
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def calculate_technical_indicators(df):
    """Tính toán các chỉ báo kỹ thuật: EMA, RSI, ATR"""
    # Tính EMA 20 và EMA 50
    df["EMA_20"] = ta.trend.ema_indicator(df["close"], window=20)
    df["EMA_50"] = ta.trend.ema_indicator(df["close"], window=50)
    
    # Tính RSI 14
    df["RSI_14"] = ta.momentum.rsi(df["close"], window=14)
    
    # Tính ATR 14
    df["ATR_14"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
    
    # Lấy nến hiện tại và nến trước đó
    curr = df.iloc[-1]
    prev = df.iloc[-2]
    
    ta_summary = {
        "current_price": curr["close"],
        "rsi_14": round(curr["RSI_14"], 2),
        "ema_20": round(curr["EMA_20"], 2),
        "ema_50": round(curr["EMA_50"], 2),
        "atr_14": round(curr["ATR_14"], 2),
        "prev_close": prev["close"],
        "trend_ema": "BULLISH" if curr["EMA_20"] > curr["EMA_50"] else "BEARISH",
        "recent_high": round(df["high"].tail(20).max(), 2),
        "recent_low": round(df["low"].tail(20).min(), 2)
    }
    return ta_summary

def ask_ai_agent(symbol, ta_data):
    """Gửi dữ liệu kỹ thuật tới Gemini để phân tích kế hoạch vào lệnh"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    prompt = f"""
Bạn là một chuyên gia phân tích kỹ thuật phái sinh Crypto chuyên nghiệp.
Dưới đây là thông số kỹ thuật khung 1H của cặp {symbol} lấy từ sàn BingX:
- Giá hiện tại: {ta_data['current_price']}
- RSI (14): {ta_data['rsi_14']}
- EMA 20: {ta_data['ema_20']} | EMA 50: {ta_data['ema_50']} (Xu hướng EMA: {ta_data['trend_ema']})
- ATR (14): {ta_data['atr_14']}
- Kháng cự gần nhất (20 nến): {ta_data['recent_high']}
- Hỗ trợ gần nhất (20 nến): {ta_data['recent_low']}

Yêu cầu phân tích:
1. Đánh giá trạng thái thị trường: Xu hướng chính, động lượng (RSI có quá mua/quá bán không).
2. Đưa ra khuyến nghị: LONG, SHORT, hoặc ĐỨNG NGOÀI (WAIT).
3. Nếu có tín hiệu (LONG/SHORT), hãy lập chiến lược cụ thể:
   - Điểm vào lệnh (Entry Zone)
   - Cắt lỗ (Stop Loss - dựa trên cấu trúc hỗ trợ/kháng cự hoặc ATR)
   - Chốt lời (Take Profit 1, Take Profit 2)
   - Tỷ lệ Risk/Reward (tối thiểu 1:1.5)
   - Cảnh báo rủi ro ngắn gọn.

Trình bày ngắn gọn, súc tích bằng Tiếng Việt dưới dạng Markdown để gửi qua Telegram.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

def send_telegram_alert(message):
    """Gửi thông điệp tới Telegram Bot an toàn, tránh lỗi 400 Markdown"""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    
    # 1. Thử gửi dạng text thuần trước (không kèm parse_mode để tránh lỗi cú pháp đặc biệt của AI)
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message
    }
    
    resp = requests.post(url, json=payload, timeout=10)
    if not resp.ok:
        print(f"Chi tiết lỗi từ Telegram API: {resp.text}")
    resp.raise_for_status()
def main():
    print(f"Đang phân tích {SYMBOL} từ sàn BingX...")
    try:
        df = get_bingx_klines(SYMBOL, interval="1h", limit=100)
        ta_data = calculate_technical_indicators(df)
        print("Đã tính toán xong chỉ báo kỹ thuật. Đang hỏi AI...")
        
        analysis = ask_ai_agent(SYMBOL, ta_data)
        
        telegram_msg = f"📊 TÍN HIỆU PHÂN TÍCH BINGX ({SYMBOL})*\n\n{analysis}"
        send_telegram_alert(telegram_msg)
        print("Đã gửi thông báo về Telegram thành công!")
    except Exception as e:
        err_msg = f"⚠️ Lỗi chạy BingX AI Agent: {str(e)}"
        print(err_msg)
        if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
            send_telegram_alert(err_msg)

if __name__ == "__main__":
    main()
